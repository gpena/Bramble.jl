# ext/BramblePolyesterExt/engine_hooks.jl: the band-engine hooks `_batch_run_bands!`,
# `_batch_mf_bands!`, `_batch_broadcast!`, `_batch_kron_lines!` and `_batch_csr_spmv!`.

# --- _batch_run_bands! (src/utils/threading.jl) ----------------------- #
#
# `CpuPolyester`'s `_run_bands!`: `f` is whichever band engine (`_difference_band!`, with its
# `_AddScaled` writer for the divergences and curls or without one for the difference
# engine, `_average_band!`, `_avg_backward_inplace!`, ...) the caller passed to
# `_run_bands!` itself, so this stays generic over `f` rather than naming one. The writer is
# isbits and crosses `@batch` by value. `out::AbstractVector` is always the first of
# `args...` at every `_run_bands!` call site (difference_engine.jl, average.jl, kronecker_kernels.jl,
# vector_calculus.jl, the ghost operators), the same constraint that
# makes this a genuine specialisation of the `src/` stub rather than a redefinition of its
# fully unconstrained signature. The jacobian
# refill (`_jf_values!`, `_jf_betas!`) splits its space and stencils itself. Its `f` comes
# in a 1-tuple, because a bare function in `rest` is not specialised on.
function Bramble._batch_run_bands!(f::F, nbands::Int, out::AbstractVector, rest::Vararg{Any, N}) where {F, N}
    Base.disable_sigint() do
        @batch for b in 1:nbands
            f(out, rest..., nbands, b)
        end
    end
    return nothing
end

# --- _batch_mf_bands! (src/assembly/matrix_free_threaded.jl) ---- #
#
# `CpuPolyester`'s fused matrix-free sweep runs one band per `@batch` task, each walking
# every unit over its band, as `_mf_band_task!` does. No plan, form or sink crosses whole,
# since each holds GC references (the spaces' meshes, the form's mutable cache), which put
# the argument box on the heap. `y` and `x` cross as top-level loop arguments, as the replay
# hooks' do (`_replay_parts`), the plan's band cut as its isbits fields, and the sink's `α`
# and mask with the form's walked parts and the plan's geometry as one `_batch_split`. Each
# task rebuilds them and walks `_mf_apply_parts!`. The form's regions are bound on the host
# (`_mf_host_ast`), because a `Symbol` region would not split and the task's rebuilt walk
# state has no label table to bind it against. The rebuilt geometry still names its mesh by
# the walk state's `uid` and version, so it answers the rebuilt space (`_mf_evaluator`). A
# single-iteration `@batch` runs its body inline on the plain `Vector`s, which the rebuild
# accepts as well. The caller (`_mf_product!`) has checked on the host that the plan is the
# product's form's. Parts that do not split cross whole, the host-bound AST among them
# (`_split_or_whole`, as in `replay_sweeps.jl`). The walk each unit is cut to (`_WalkCut`, a
# colour's `_ColourRows`, or `nothing`) crosses with them, a cut walk's line ranges as
# `PtrArray`s and a colour as it is.
@_task function _mf_band!(skel, arrays, y, x, len, nbands, b, omin, omax)
    (α, mask), Wu, Wv, ast, geom, walk = _rejoin(skel, arrays)
    own = _band_range(1:len, nbands, b)
    _mf_apply_parts!(_MFPass(_MF_BAND, own, omin, omax, _MF_NO_COLLECT),
        ActionSink(y, x, α, mask, geom), Wu, Wv, ast, walk)
    return nothing
end

function Bramble._batch_mf_bands!(
        s::ActionSink, form::Tuple, plan::_MFFusedPlan, nbands::Int, walk)
    Wu, Wv, ast = form
    y, x = s.y, s.x
    parts = ((s.α, s.mask), Wu, Wv, _mf_host_ast(Wu, Wv, ast), plan.geom, walk)
    skel, arrays = _split_or_whole(parts, y, x)
    len, omin, omax = last(plan.dims), plan.omin, plan.omax
    failed = false
    Base.sigatomic_begin()
    GC.@preserve parts begin
        @batch reduction=((|, failed),) for b in 1:nbands
            failed |= _mf_band_threw(skel, arrays, y, x, len, nbands, b, omin, omax)
        end
    end
    Base.sigatomic_end()
    failed && _rerun_on_host(1:nbands) do b
        _mf_apply_parts!(
            _MFPass(_MF_BAND, _band_range(1:len, nbands, b), omin, omax, _MF_NO_COLLECT),
            ActionSink(y, x, s.α, s.mask, plan.geom), Wu, Wv, _mf_host_ast(Wu, Wv, ast), walk)
    end
    return nothing
end

# --- _batch_broadcast! (src/space/vectorelement.jl) --------------------------------- #
#
# `CpuPolyester`'s counterpart of `_threaded_broadcast!`: one `_broadcast_band!` per band
# under `@batch`, exactly the shape of the engine hooks above. `v::AbstractVector` (matching
# the `CpuThreaded` reference body), the same reasoning as those hooks, so this is a genuine
# specialisation of the `src/` stub rather than a redefinition of its fully unconstrained
# signature.
#
# Only plain arrays and isbits values cross `@batch`, the tree's leaves as `_bc_host_raw`
# gives them, which each task rebuilds into a `Broadcasted` with `_bc_host_rebuild`
# (vectorelement.jl), so a warm broadcast allocates 0 B. Capturing `bc` whole fails, since
# `@batch` gc-preserves every free variable through `StrideArraysCore.object_and_preserve`,
# whose `Broadcast.Broadcasted` method rebuilds the tree through the 3-argument
# `Broadcasted(f, args, axes)` constructor, and that recomputes the style over the
# already-`preprocess`ed args, where an `Extruded` leaf has no `BroadcastStyle`
# (`MethodError: no method matching ndims(::Type{Extruded{...}})`). A `Ref` box around `bc`
# works but puts Polyester's box on the heap (128 B per call), so it was rejected.
function Bramble._batch_broadcast!(v::AbstractVector, bc, ax)
    n = Threads.nthreads()
    raw = _bc_host_raw(bc)
    Base.disable_sigint() do
        @batch for b in 1:n
            _broadcast_band!(v, _bc_host_rebuild(raw), ax, n, b)
        end
    end
    return nothing
end

# --- _batch_kron_lines! (src/assembly/kronecker_kernels.jl) ------------------- #
#
# `CpuPolyester`'s host `KroneckerLinearOperator` product: one grid line along axis 1 per
# `@batch` iteration, each line `_kron_line_init!` then `_kron_line_terms!`, exactly the
# serial `_kron_fused!` loop.
#
# Only plain arrays and isbits values cross `@batch`. Those are `y`, `x`, the coefficients,
# `β`, the strides, the line indices, `m`, and each term's factors as `_kron_host_raw`
# gives them (nested tuples of diagonals, CSC `colptr`/`rowval`/`nzval`, `_KronSweep` bands,
# and `_KronBand` or `_KronTridiag` bands with their masks). `@batch` turns each array into a
# `PtrArray` under its own `GC.@preserve`, so its argument box holds no GC reference and
# stays on the stack, and a warm product allocates 0 B. Each task rebuilds the light structs
# (`Diagonal`, `_KronCSC`, `_KronSweep`, `_KronBand`, `_KronTridiag`) around the
# `PtrArray`s with `_kron_host_rebuild`. Rejected: a `Ref` box around the terms (it put
# Polyester's box on the heap, 272 B per call), and capturing the terms whole (the kernels
# ran at half speed on a struct-wrapped `PtrArray`, benchmark/batch_survey.jl candidate 1). `y::AbstractVector` and
# `lines::CartesianIndices` make this a genuine specialisation of the `src/` stub, the same
# reasoning as the hooks above.
function Bramble._batch_kron_lines!(
        y::AbstractVector, terms::Tuple, cs::Tuple, x::AbstractVector, β, ss::Tuple,
        lines::CartesianIndices, m::Int
)
    raw = map(_kron_host_raw, terms)
    Base.disable_sigint() do
        @batch for o in 1:length(lines)
            off = (o - 1) * m
            _kron_line_init!(y, β, off, m)
            _kron_line_terms!(y, map(_kron_host_rebuild, raw), cs, x, Tuple(lines[o]), ss, off,
                m)
        end
    end
    return nothing
end

# --- _batch_csr_spmv! (src/problems/semidiscrete_rhs.jl) ---------------------------- #
#
# `SemidiscretizeRHS`'s product under `CpuPolyester`: row `i` sums
# `nzval[perm[k]] * u[colval[k]]` over its compressed-row slice and subtracts it from `du[i]`,
# so each iteration writes one entry of `du` and none races. `nzval` is `nonzeros(A)` itself,
# gathered through `perm`, so the values are always `A`'s current ones. The arrays are plain arguments, captured directly: `@batch`
# turns each into a `PtrArray`, and with no struct to rebuild around them the row loop runs
# at full speed (benchmark/batch_survey.jl, candidate 3). The accumulator starts from
# `z`, the zero of the promoted element type, computed outside the loop so the sum is
# type-stable for `Dual` and other element types.
function Bramble._batch_csr_spmv!(
        du::AbstractVector, rowptr::AbstractVector{<:Integer},
        colval::AbstractVector{<:Integer}, perm::AbstractVector{<:Integer},
        nzval::AbstractVector, u::AbstractVector
)
    z = zero(promote_type(eltype(du), eltype(nzval), eltype(u)))
    Base.disable_sigint() do
        @batch for i in 1:(length(rowptr) - 1)
            acc = z
            @inbounds for k in rowptr[i]:(rowptr[i + 1] - 1)
                acc += nzval[perm[k]] * u[colval[k]]
            end
            @inbounds du[i] -= acc
        end
    end
    return nothing
end
