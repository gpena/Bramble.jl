# eval/BrambleThreadTeams: the S5.2 prototype of `BrambleThreadTeamsExt` (gpena/Bramble.jl#1125).
#
# The seventeen `_batch_*` hooks `BramblePolyesterExt` fills, filled instead from
# ThreadTeams 2.0.0's worker team. It stands in for the extension: a package of its own, so it
# precompiles without a change to the root `Project.toml`. Load it in place of Polyester; the
# two define the same methods. `CpuPolyester()` then runs on the team.
#
# Every loop goes through `ThreadTeams.run_chunks` or `ThreadTeams.run_fold`, the two calls
# ThreadTeams' EnzymeCore extension has rules for (`foreach_range` and `foreach_chunk` have
# none). A `StaticSchedule` takes at most `nworkers()` chunks, so a loop of more items splits
# them into `nworkers()` contiguous blocks first (`_each!`). `busy = :serial` runs a call
# made while the team is held, or nested in a team loop or a `Threads.@threads` loop, in order
# on the caller, as `CpuThreaded`'s `_static_or_serial` does; no call spawns a task.
#
# A chunk captures what it needs as an ordinary closure: forms, spaces, sinks, kernels. The
# team stores each closure in a slot typed on it, so none of the splitting, raw pointers or
# argument slots of `BramblePolyesterExt` appear here. The bands and the band bodies are
# `CpuThreaded`'s own (`_dot_band`, `_dot_masked_band`, `_difference_band!`, ...), so the
# reductions return `CpuThreaded`'s value bitwise.
module BrambleThreadTeams

using Bramble
using Bramble: MarkedIndicesUnion, SeparableWeights, _throw_dot_dim_error, _mask_length,
               _mask_nwords, _write_components!, _band_range, _scatter_linear_point!,
               _ReplayTarget, _ActionTarget, _replay_point!, _difference_band!,
               _average_band!, _centered_average_band!, _broadcast_band!, _kron_line_init!,
               _kron_line_terms!, ActionSink, _MFFusedPlan, _MFPass, _MF_BAND,
               _MF_NO_COLLECT, _mf_apply_parts!, _mf_host_ast, _dot_band, _dot_masked_band,
               _threaded_dot, _last_axis_chunks, _separable_line_band, _separable_block_band
using ThreadTeams: ThreadTeams, run_chunks, run_fold, StaticSchedule, nworkers

const _SCHED = StaticSchedule(; busy = :serial)

# Block `c` of `p` blocks of `m` items, applying `g` to each item in order.
struct _Blocks{G}
    g::G
    m::Int
    p::Int
end
@inline function (b::_Blocks)(c::Int)
    for k in _band_range(1:(b.m), b.p, c)
        b.g(k)
    end
    return nothing
end

# `g(k)` for every `k in 1:m`: one chunk per item when `m ≤ nworkers()`, else `nworkers()`
# contiguous blocks.
@inline function _each!(g::G, m::Int) where {G}
    m <= 0 && return nothing
    p = nworkers()
    if m <= p
        run_chunks(g, m, _SCHED)
    else
        run_chunks(_Blocks(g, m, p), p, _SCHED)
    end
    return nothing
end

# `band(k)` summed over `k in 1:nb` (`nb ≤ nworkers()`), left to right as `sum` adds a
# vector of fewer than 16 partial sums, so the value is `CpuThreaded`'s bitwise.
@inline _fold(band::B, nb::Int) where {B} = run_fold(band, +, nb, _SCHED)

# --- `src/utils/linear_algebra.jl`: sweeps and reductions --------------------------------- #

# The `k`-th index of `idxs`, for the iterables the sweeps receive (ranges, vectors of
# indices, `CartesianIndices`).
@inline _nth(idxs::AbstractArray, k::Int) = @inbounds idxs[k]

function Bramble._batch_for!(v::AbstractArray, idxs, f::F) where {F}
    _each!(k -> (@inbounds v[_nth(idxs, k)] = f(_nth(idxs, k)); nothing), length(idxs))
    return nothing
end

# A unit range sweeps in `Threads.nthreads()` contiguous slabs, as `@batch` splits it: one
# chunk per slab, each a plain loop the compiler can vectorise.
function Bramble._batch_for!(v::AbstractArray, idxs::AbstractUnitRange, f::F) where {F}
    n = Threads.nthreads()
    _each!(n) do b
        for i in _band_range(idxs, n, b)
            @inbounds v[i] = f(i)
        end
        return nothing
    end
    return nothing
end

# `src/` unwraps a kernel behind a `Ref` with a method as specific as the one above in its
# third argument: this one settles the ambiguity.
Bramble._batch_for!(v::AbstractArray, idxs::AbstractUnitRange, r::Base.RefValue) = Bramble._batch_for!(
    v, idxs, r[])

# A `CartesianIndices` sweep in slabs of its last axis, as `@batch` splits it.
function Bramble._batch_axis_for!(v::AbstractArray, idxs::CartesianIndices, f::F) where {F}
    ax = idxs.indices
    inner = CartesianIndices(Base.front(ax))
    _each!(length(last(ax))) do k
        j = last(ax)[k]
        for J in inner
            I = CartesianIndex(J, j)
            @inbounds v[I] = f(I)
        end
        return nothing
    end
    return nothing
end

function Bramble._batch_scatter_for!(mats::Tuple, idxs::AbstractRange, g::G) where {G}
    n = Threads.nthreads()
    _each!(n) do b
        for k in _band_range(1:length(idxs), n, b)
            i = _nth(idxs, k)
            @inbounds _write_components!(mats, g(i), i)
        end
        return nothing
    end
    return nothing
end
function Bramble._batch_scatter_for!(mats::Tuple, idxs::AbstractArray, g::G) where {G}
    _each!(k -> (i = _nth(idxs, k); @inbounds _write_components!(mats, g(i), i); nothing),
        length(idxs))
    return nothing
end

function Bramble._batch_dot(u::AbstractVector, w::AbstractVector, v::AbstractVector)
    (length(u) == length(w) == length(v)) ||
        _throw_dot_dim_error(length(u), length(w), length(v))
    nb = Threads.nthreads()
    nb == 1 && return _threaded_dot(u, w, v)
    ax = 1:length(u)
    return _fold(k -> _dot_band(u, w, v, ax, nb, k), nb)
end

function Bramble._batch_dot(u::AbstractVector, w::SeparableWeights{D}, v::AbstractVector) where {D}
    n = length(w)
    (length(u) == n == length(v)) || _throw_dot_dim_error(length(u), n, length(v))
    nb = Threads.nthreads()
    nb == 1 && return _threaded_dot(u, w, v)
    if D == 1
        ax = 1:first(w.dims)
        return _fold(k -> _separable_line_band(u, w, v, ax, nb, k), nb)
    end
    # `CpuThreaded` clamps the blocks to the last axis and leaves the surplus partials zero.
    T = promote_type(eltype(u), eltype(w), eltype(v))
    tail = Base.tail(w.dims)
    lin = LinearIndices(tail)
    blocks = _last_axis_chunks(CartesianIndices(tail), nb)
    nk = length(blocks)
    return _fold(k -> k <= nk ? _separable_block_band(u, w, v, lin, blocks, k) : zero(T), nb)
end

function Bramble._batch_dot_masked(
        u::AbstractVector, w::AbstractVector, v::AbstractVector,
        mask::Union{BitVector, MarkedIndicesUnion}
)
    (length(u) == length(w) == length(v) == _mask_length(mask)) ||
        _throw_dot_dim_error(length(u), length(w), length(v), _mask_length(mask))
    nb = Threads.nthreads()
    ax = 1:_mask_nwords(mask)
    return _fold(k -> _dot_masked_band(u, w, v, mask, ax, nb, k), nb)
end

function Bramble._batch_dot_masked(
        u::AbstractVector, w::SeparableWeights, v::AbstractVector,
        mask::Union{BitVector, MarkedIndicesUnion}
)
    n = length(w)
    (length(u) == n == length(v) == _mask_length(mask)) ||
        _throw_dot_dim_error(length(u), n, length(v), _mask_length(mask))
    nb = Threads.nthreads()
    ax = 1:_mask_nwords(mask)
    return _fold(k -> _dot_masked_band(u, w, v, mask, ax, nb, k), nb)
end

# --- `src/assembly/`: bilinear replay and linear sweeps ---------------------------------- #

# The per-point work of a replay and of a linear sweep, as callable structs (the shape of
# `BramblePolyesterExt`'s `_ReplayStep` and `_ScatterStep`).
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

# One band of a colour: every point of the band's slab of the last axis.
@inline function _band_points!(point::P, ax, rest, nbands::Int, b::Int) where {P}
    for I in CartesianIndices((rest..., _band_range(ax, nbands, b)))
        point(I)
    end
    return nothing
end

function Bramble._batch_bilinear_band_replay!(
        target::Union{_ReplayTarget, _ActionTarget}, sp, term, ax, bidx, nbands, rest,
        lin_indices, mesh_markers, row_offset, col_offset
)
    point = _ReplayStep(target, term, sp, lin_indices, mesh_markers, row_offset, col_offset)
    _each!(k -> _band_points!(point, ax, rest, nbands, _nth(bidx, k)), length(bidx))
    return nothing
end

function Bramble._batch_bilinear_colour_replay!(
        target::Union{_ReplayTarget, _ActionTarget}, sp, term, idxs, lin_indices, mesh_markers,
        row_offset, col_offset
)
    point = _ReplayStep(target, term, sp, lin_indices, mesh_markers, row_offset, col_offset)
    _each!(k -> (point(_nth(idxs, k)); nothing), length(idxs))
    return nothing
end

function Bramble._batch_linear_colour_sweep!(b::AbstractVector, sp, term, idxs, lin_indices,
        mesh_markers, offset, α)
    point = _ScatterStep(b, sp, term, lin_indices, mesh_markers, offset, α)
    _each!(k -> (point(_nth(idxs, k)); nothing), length(idxs))
    return nothing
end

function Bramble._batch_linear_band_sweep!(
        b::AbstractVector, sp, term, ax, bidx, nbands, rest, lin_indices, mesh_markers, offset, α
)
    point = _ScatterStep(b, sp, term, lin_indices, mesh_markers, offset, α)
    _each!(k -> _band_points!(point, ax, rest, nbands, _nth(bidx, k)), length(bidx))
    return nothing
end

# --- `src/operators/`: stencil engines and vector calculus ------------------------------- #

function Bramble._batch_difference_engine!(out::AbstractVector, in_ref, h, dims, dir, dim_val)
    n = Threads.nthreads()
    _each!(b -> _difference_band!(out, in_ref, h, dims, dir, dim_val, n, b), n)
    return nothing
end

function Bramble._batch_average_engine!(out::AbstractVector, in_ref, dims, dir, dim_val)
    n = Threads.nthreads()
    _each!(b -> _average_band!(out, in_ref, dims, dir, dim_val, n, b), n)
    return nothing
end

function Bramble._batch_centered_average_engine!(out::AbstractVector, in_ref, dims, dim_val)
    n = Threads.nthreads()
    _each!(b -> _centered_average_band!(out, in_ref, dims, dim_val, n, b), n)
    return nothing
end

function Bramble._batch_run_bands!(f::F, nbands::Int, out::AbstractVector,
        rest::Vararg{Any, N}) where {F, N}
    _each!(b -> f(out, rest..., nbands, b), nbands)
    return nothing
end

# --- matrix-free product, broadcast, Kronecker lines, explicit right-hand side ----------- #

function Bramble._batch_mf_bands!(s::ActionSink, plan::_MFFusedPlan, nbands::Int, walk)
    a = plan.form
    sink = ActionSink(s.y, s.x, s.α, s.mask, plan.geom)
    Wu, Wv, ast = a.trial_space, a.test_space, _mf_host_ast(a)
    len, omin, omax = last(plan.dims), plan.omin, plan.omax
    _each!(nbands) do b
        own = _band_range(1:len, nbands, b)
        _mf_apply_parts!(_MFPass(_MF_BAND, own, omin, omax, _MF_NO_COLLECT), sink, Wu, Wv,
            ast, walk)
        return nothing
    end
    return nothing
end

function Bramble._batch_broadcast!(v::AbstractVector, bc, ax)
    n = Threads.nthreads()
    _each!(b -> _broadcast_band!(v, bc, ax, n, b), n)
    return nothing
end

function Bramble._batch_kron_lines!(
        y::AbstractVector, terms::Tuple, cs::Tuple, x::AbstractVector, β, ss::Tuple,
        lines::CartesianIndices, m::Int
)
    _each!(length(lines)) do o
        off = (o - 1) * m
        _kron_line_init!(y, β, off, m)
        _kron_line_terms!(y, terms, cs, x, Tuple(lines[o]), ss, off, m)
        return nothing
    end
    return nothing
end

function Bramble._batch_csr_spmv!(
        du::AbstractVector, rowptr::AbstractVector{<:Integer},
        colval::AbstractVector{<:Integer}, perm::AbstractVector{<:Integer},
        nzval::AbstractVector, u::AbstractVector
)
    z = zero(promote_type(eltype(du), eltype(nzval), eltype(u)))
    _each!(length(rowptr) - 1) do i
        acc = z
        @inbounds for k in rowptr[i]:(rowptr[i + 1] - 1)
            acc += nzval[perm[k]] * u[colval[k]]
        end
        @inbounds du[i] -= acc
        return nothing
    end
    return nothing
end

function __init__()
    nworkers() == Threads.nthreads() ||
        @warn "ThreadTeams has $(nworkers()) workers but Julia $(Threads.nthreads()) threads"
    return nothing
end

end # module
