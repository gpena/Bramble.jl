# ext/BramblePolyesterExt/replay_sweeps.jl: the bilinear replay and the bilinear and linear
# sweeps (`_batch_bilinear_*_replay!`, `_batch_linear_*_sweep!`) and their shared band walk.

# --- _batch_bilinear_band_replay!/_batch_bilinear_colour_replay! ---- #
# (src/assembly/bilinear_sweep.jl)
#
# `target::_ReplayTarget` -- rather than the stub's unconstrained `target` -- is what makes
# each of these a genuine specialisation of its `src/` stub, so a redefinition of the stub's
# own signature cannot abort the module body partway. A matrix-free product
# (`MatrixFreeOperator`, src/assembly/matrix_free.jl) sweeps through
# the same two hooks with an `_ActionTarget`, the sink adding `α * w * x[col]` into
# `y[row]`: the colouring and the per-point step (`_replay_point!`) are the same.
#
# Neither hook lets `@batch` capture the target, the space or the term whole: each holds GC
# references (a mesh, a sink's vectors), which put the argument box on the heap. The target's
# storage, `nzval` for a replay target and `y`, `x` for an action target, crosses as
# top-level loop arguments (`_replay_parts`). A `PtrArray` wrapped in a struct ran 1.11×
# slower. The target's other fields cross with `sp`, `term` and `mesh_markers` as one
# `_batch_split`, and each task rebuilds the four (`_batch_rebuild`) and joins the target
# back around its storage (`_replay_join`). A single-iteration `@batch` runs its body
# inline on the plain `Vector`s, which the rebuild and the join accept as well. The caller
# (`_sweep_bilinear!`) has already bound the term and checked the weights on the host.
#
# A value `_batch_split` cannot take apart (a `BigFloat` coefficient, an array of
# `BigFloat`s) does not throw: `_split_or_whole` decides from the types, at compile time,
# that the split does not apply, and the loop captures the parts whole, which boxes. The
# storage vectors join the test (`hot`), so a `BigFloat` matrix or vector falls back too.
# Which target type `_replay_join` rebuilds, an isbits tag the split keeps as it is.
struct _Hot{K} end

# A target as its storage vectors (the second `nothing` for a replay target) and the tuple
# of its other fields, led by its tag.
@inline function _replay_parts(t::ReplaySink)
    return t.nzval, nothing, (_Hot{:replay}(), t.point_ptr, t.positions, t.α)
end
@inline function _replay_parts(t::_PairReplaySink)
    cold = (_Hot{:pair}(), t.point_ptr, t.positions, t.positions_t, t.α1, t.α2, t.half)
    return t.nzval, nothing, cold
end
@inline function _replay_parts(t::_DiagonalReplayTarget)
    cold = (_Hot{:diagonal}(), t.point_ptr, t.positions, t.base, t.stride, t.interior, t.α)
    return t.nzval, nothing, cold
end
@inline _replay_parts(s::ActionSink) = s.y, s.x, (_Hot{:action}(), s.α, s.mask, s.geom)
@inline function _replay_parts(s::_PairActionSink)
    cold = (_Hot{:pair_action}(), s.α1, s.α2, s.mask, s.dr, s.dc, s.half, s.geom)
    return s.y, s.x, cold
end

# The inverse of `_replay_parts`, around the arrays a task received.
@inline function _replay_join(h1, _, c::Tuple{_Hot{:replay}, Vararg})
    _, pp, pos, α = c
    return ReplaySink{typeof(h1), typeof(pp), typeof(α)}(h1, pp, pos, α)
end
@inline function _replay_join(h1, _, c::Tuple{_Hot{:pair}, Vararg})
    _, pp, pos, pos_t, α1, α2, half = c
    return _PairReplaySink{typeof(h1), typeof(pp), typeof(α1), typeof(α2)}(
        h1, pp, pos, pos_t, α1, α2, half)
end
@inline _replay_join(h1, _, c::Tuple{_Hot{:diagonal}, Vararg}) = _DiagonalReplayTarget(
    h1, Base.tail(c)...)
@inline _replay_join(y, x, c::Tuple{_Hot{:action}, Vararg}) = ActionSink(
    y, x, Base.tail(c)...)
@inline _replay_join(y, x, c::Tuple{_Hot{:pair_action}, Vararg}) = _PairActionSink(
    y, x, Base.tail(c)...)

# The sweep hooks' shared body. A replay and a right-hand-side scatter differ only in the
# step each task runs per point, `_point(kind, ...)`, which each task builds around the
# arrays it received. So one `@batch` body walks bands and one walks a colour's points, for
# all four hooks, as `_sweep_coloured!` and its loops (bilinear_sweep.jl) do for
# `CpuThreaded`. `h1`, `h2` are the storage vectors crossing as top-level loop arguments,
# `cold` the parts crossing as one `_batch_split`, and `lin_indices`, `k1`, `k2` the step's
# isbits rest (`row_offset`, `col_offset` for a replay, `offset`, `α` for a scatter). They
# cross one by one: as one tuple, a 401² `CpuPolyester` right-hand side ran 1.1x slower.
#
# The steps are callable structs rather than closures: a closure was not inlined into the
# band loop, which ran a 401² `CpuPolyester` assembly 1.57x slower.
struct _Replay end
struct _Scatter end

struct _ReplayStep{T, M, S, L, K}
    target::T
    term::M
    sp::S
    lin_indices::L
    mesh_markers::K
    row_offset::Int
    col_offset::Int
end
@inline (p::_ReplayStep)(I) = _replay_point!(
    p.target, p.term, p.sp, I, p.lin_indices, p.mesh_markers, p.row_offset, p.col_offset)

struct _ScatterStep{B, S, M, L, K, A}
    b::B
    sp::S
    term::M
    lin_indices::L
    mesh_markers::K
    offset::Int
    α::A
end
@inline (p::_ScatterStep)(I) = _scatter_linear_point!(
    p.b, p.sp, p.term, I, p.lin_indices, p.mesh_markers, p.offset, p.α)

@inline _point(::_Replay, h1, h2, (c, s, tm, mm), lin_indices, ro, co) = _ReplayStep(
    _replay_join(h1, h2, c), tm, s, lin_indices, mm, ro, co)
@inline _point(::_Scatter, b, _, (s, tm, mm), lin_indices, offset, α) = _ScatterStep(
    b, s, tm, lin_indices, mm, offset, α)

@_task function _sweep_band!(kind, skel, arrays, h1, h2, lin_indices, k1, k2, rest, ax,
        nbands, b)
    point = _point(kind, h1, h2, _rejoin(skel, arrays), lin_indices, k1, k2)
    for I in CartesianIndices((rest..., _band_range(ax, nbands, b)))
        point(I)
    end
    return nothing
end

function _batch_bands!(kind, h1, h2, cold, lin_indices, k1, k2, ax, bidx, nbands, rest)
    skel, arrays = _split_or_whole(cold, h1, h2)
    failed = false
    Base.sigatomic_begin()
    GC.@preserve cold begin
        @batch reduction=((|, failed),) for b in _ascending(bidx)
            failed |= _sweep_band_threw(kind, skel, arrays, h1, h2, lin_indices, k1, k2,
                rest, ax, nbands, b)
        end
    end
    Base.sigatomic_end()
    failed && _rerun_on_host(bidx) do b
        point = _point(kind, h1, h2, cold, lin_indices, k1, k2)
        for I in CartesianIndices((rest..., _band_range(ax, nbands, b)))
            point(I)
        end
    end
    return nothing
end

@_task function _sweep_one!(kind, skel, arrays, h1, h2, lin_indices, k1, k2, I)
    _point(kind, h1, h2, _rejoin(skel, arrays), lin_indices, k1, k2)(I)
    return nothing
end

function _batch_points!(kind, h1, h2, cold, lin_indices, k1, k2, idxs)
    skel, arrays = _split_or_whole(cold, h1, h2)
    failed = false
    Base.sigatomic_begin()
    GC.@preserve cold begin
        @batch reduction=((|, failed),) for I in _ascending(idxs)
            failed |= _sweep_one_threw(kind, skel, arrays, h1, h2, lin_indices, k1, k2, I)
        end
    end
    Base.sigatomic_end()
    failed && _rerun_on_host(I -> _point(kind, h1, h2, cold, lin_indices, k1, k2)(I), idxs)
    return nothing
end

function Bramble._batch_bilinear_band_replay!(
        target::Union{_ReplayTarget, _ActionTarget}, sp, term, ax, bidx, nbands, rest,
        lin_indices, mesh_markers, row_offset, col_offset
)
    h1, h2, c = _replay_parts(target)
    return _batch_bands!(_Replay(), h1, h2, (c, sp, term, mesh_markers), lin_indices,
        row_offset, col_offset, ax, bidx, nbands, rest)
end

function Bramble._batch_bilinear_colour_replay!(
        target::Union{_ReplayTarget, _ActionTarget}, sp, term, idxs, lin_indices, mesh_markers,
        row_offset, col_offset
)
    h1, h2, c = _replay_parts(target)
    return _batch_points!(_Replay(), h1, h2, (c, sp, term, mesh_markers), lin_indices,
        row_offset, col_offset, idxs)
end

# --- _batch_linear_colour_sweep!/_batch_linear_band_sweep! (src/assembly/linear_sweeps.jl) ---- #
#
# As above, for the right-hand-side sweep: `_scatter_linear_point!` is the shared entry rule
# with the `CpuThreaded` sweep's `_LinearPoint`, and the bodies are the replay's own
# (`_batch_bands!`, `_batch_points!`).
#
# `b::AbstractVector` (matching the `CpuThreaded` reference signature in linear_sweeps.jl), for the
# same reason the bilinear pair above is now constrained on `A`.
#
# As the replay hooks do, neither captures the space or the term whole: `b` crosses as a
# top-level loop argument, and `sp`, `term` and `mesh_markers` as one `_batch_split` that
# each task rebuilds (`_batch_rebuild`), so the box stays on the stack. The caller
# (`_sweep_parallel!`) has already bound the term to its leaf's marker ids and checked the
# weights on the host (`_bind_walk`), so no `Symbol` region reaches the split. A
# single-iteration `@batch` runs its body inline on the plain `Vector`s, which the rebuild
# accepts as well. Parts that do not split cross whole (`_split_or_whole` above).

function Bramble._batch_linear_colour_sweep!(b::AbstractVector, sp, term, idxs, lin_indices, mesh_markers, offset, α)
    return _batch_points!(
        _Scatter(), b, nothing, (sp, term, mesh_markers), lin_indices, offset, α, idxs)
end

function Bramble._batch_linear_band_sweep!(
        b::AbstractVector, sp, term, ax, bidx, nbands, rest, lin_indices, mesh_markers, offset, α
)
    return _batch_bands!(_Scatter(), b, nothing, (sp, term, mesh_markers), lin_indices,
        offset, α, ax, bidx, nbands, rest)
end
