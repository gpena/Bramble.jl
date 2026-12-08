# bilinear_replay_targets.jl

# The replay targets the threaded sweeps hand to `_replay_point!` (`_ReplayTarget`), the
# split-term and walk-line helpers that feed them, and `_sweep_unit!`, which sweeps one
# (term, block) unit through a target. The record/replay cache that builds the `Segment`s is
# in bilinear_execution.jl; the sweeps themselves are in bilinear_sweep.jl.

# --- Threaded: band-coloured sweeps ------------------------------------------------ #
#
# The sweeps below take a replay *target* as their first argument: a replay sink over one
# unit's `Segment` (or an action sink), which each point reads its positions from
# (`_replay_point!`). `_sweep_point!` is the per-point step; the band and colour logic is
# written once.

# The interior of a diagonal `Segment` (1D only, `_diagonal_replay`) for one point: tap `k`
# (zero-based `slot`) of the point of rank `n` lands at `base[k + 1] + stride[k + 1] * n`.
# `DiagonalReplaySink` derives `n` from a counter, which only a serial walk in `interior`'s
# own order can keep; this carries `n` itself, one fresh immutable sink per point, so any
# thread can replay any point.
struct _StrideReplaySink{V <: AbstractArray, P <: AbstractVector{Int}, S}
    nzval::V
    base::P
    stride::P
    n::Int
    α::S
    # Inner for the same reason as `ReplaySink`'s.
    function _StrideReplaySink{V, P, S}(nzval, base, stride, n, α) where {V, P, S}
        return new{V, P, S}(nzval, base, stride, n, α)
    end
end
function _StrideReplaySink(A::AbstractMatrix, base::P, stride::P, n::Int, α::S) where {P, S}
    nzval = _scatter_storage(A)
    return _StrideReplaySink{typeof(nzval), P, S}(nzval, base, stride, n, α)
end
@inline _sink_needs_coordinates(::_StrideReplaySink) = false
Base.@propagate_inbounds function _sink_entry!(
        sink::_StrideReplaySink, ::Int, ::Int, weight, slot::Int
)
    @inbounds _replay_add!(
        sink.nzval, sink.base[slot + 1] + sink.stride[slot + 1] * sink.n, sink.α * weight
    )
    return nothing
end

# A diagonal `Segment` as a threaded replay target: interior points through
# `_StrideReplaySink`, the boundary shell through the segment's own (shell-only)
# `point_ptr`/`positions`, exactly as `_replay_segment!` splits them serially.
struct _DiagonalReplayTarget{V <: AbstractArray, P <: AbstractVector{Int}, D, S}
    nzval::V
    point_ptr::P
    positions::P
    base::P
    stride::P
    interior::CartesianIndices{D, NTuple{D, UnitRange{Int}}}
    α::S
end
function _DiagonalReplayTarget(A::AbstractMatrix, s::Segment, α)
    _DiagonalReplayTarget(
        _scatter_storage(A), s.point_ptr, s.positions, s.base, s.stride, s.interior, α)
end

"""
    _ReplayTarget

What a threaded replay sweep writes through, one per (term, block) unit: a
[`ReplaySink`](@ref) (flat segment), a `_PairReplaySink` (transposed pair) or a
`_DiagonalReplayTarget` (1D diagonal segment). Each is immutable and only reads its
recording, so one value is shared by every thread of the sweep.

See also: [`_replay_point!`](@ref).
"""
const _ReplayTarget = Union{ReplaySink, _PairReplaySink, _DiagonalReplayTarget}

"""
    _replay_point!(target, term, sp, I::CartesianIndex, lin_indices, mesh_markers, row_offset::Int, col_offset::Int) -> Nothing

Replay one grid point `I` of one unit: evaluate `term`'s stencil there (weights are live)
and add each entry at the position `target`'s recording holds for it, with no search.

The per-point step of the threaded replay, which a threaded sweep
calls once per point of its band or colour. Correct in any visit order and from any thread,
since the recording is addressed by `lin_indices[I]`, and race-free under the caller's
colouring, which keeps two concurrently-replayed points off the same entry. The guarded
entry walk (`_stencil_entries`) keeps exactly the entries the recording pass kept, interior
points included.

See also: [`_ReplayTarget`](@ref), [`_batch_bilinear_band_replay!`](@ref).
"""
@inline function _replay_point!(
        sink::SINK, term::TERM, sp, I::CartesianIndex, lin_indices, mesh_markers,
        row_offset::Int, col_offset::Int
) where {SINK, TERM}
    @inbounds begin
        lin_idx = lin_indices[I]
        # A product walked factor by factor, as the serial walk does (`_factored_walk`).
        if _factored_walk(typeof(sink), typeof(term), typeof(sp))
            slot = _sink_point!(sink, lin_idx, I)
            _factored_point!(
                sink, term, sp, I, mesh_markers, lin_indices, lin_idx, row_offset,
                col_offset, slot, Val(true)
            )
            return nothing
        end
        stencil = local_stencil(term, sp, I, mesh_markers, lin_idx)
        slot = _sink_point!(sink, lin_idx, I)
        _stencil_entries(
            sink, stencil, (), lin_indices, I, row_offset, col_offset, slot, Val(true)
        )
    end
    return nothing
end

@inline function _replay_point!(
        t::_DiagonalReplayTarget{V, P, D, S}, term::TERM, sp, I::CartesianIndex, lin_indices,
        mesh_markers, row_offset::Int, col_offset::Int
) where {V, P, D, S, TERM}
    @inbounds begin
        lin_idx = lin_indices[I]
        stencil = local_stencil(term, sp, I, mesh_markers, lin_idx)
        if I in t.interior
            # Rank in `interior`'s own (column-major) order, zero-based. Taken from `I`'s
            # offset to the box's first corner: `LinearIndices(t.interior)[I]` would read `I`
            # as a position within the box, not as a grid index.
            rel = Tuple(I) .- Tuple(first(t.interior)) .+ 1
            n = LinearIndices(size(t.interior))[rel...] - 1
            sink = _StrideReplaySink{V, P, S}(t.nzval, t.base, t.stride, n, t.α)
            _stencil_entries(
                sink, stencil, (), lin_indices, I, row_offset, col_offset, 0, Val(true)
            )
        else
            shell = ReplaySink{V, P, S}(t.nzval, t.point_ptr, t.positions, t.α)
            slot = _sink_point!(shell, lin_idx, I)
            _stencil_entries(
                shell, stencil, (), lin_indices, I, row_offset, col_offset, slot, Val(true)
            )
        end
    end
    return nothing
end

# A term under the facet rule, as a threaded replay walks it (#813). The recording walked it
# unmarked inside its interior box and marked outside (`_coord_walk!`), and a replay target
# writes the recording's positions point by point, so each point takes the same one.
struct _SplitTerm{F, U, R <: CartesianIndices}
    marked::F
    unmarked::U
    interior::R
end

# `bound` (`term` bound to the walked leaf) for a sweep of `target` over `grid_inds`: split
# when `target` replays a recording and `bound` holds a mark (`_has_marks`), else itself.
# Callers reach it only for a marked `bound`: an unmarked one compiles no instance (#763).
@inline _split_term(target, bound, term, grid_inds) = bound
@inline function _split_term(target::_ReplayTarget, bound::B, term, grid_inds) where {B}
    _has_marks(B) || return bound
    ax = axes(grid_inds)
    margins = _face_margins(term, ax)
    interior = _peelable(ax, margins) ? _interior_box(ax, margins) :
               CartesianIndices(map(r -> first(r):(first(r) - 1), ax))
    return _SplitTerm(bound, _interior_term(bound), interior)
end

@inline function _replay_point!(
        t::Union{ReplaySink, _PairReplaySink}, term::_SplitTerm, sp, I::CartesianIndex,
        lin_indices, mesh_markers, row_offset::Int, col_offset::Int
)
    return _replay_split_point!(
        t, term, sp, I, lin_indices, mesh_markers, row_offset, col_offset)
end
@inline function _replay_point!(
        t::_DiagonalReplayTarget, term::_SplitTerm, sp, I::CartesianIndex, lin_indices,
        mesh_markers, row_offset::Int, col_offset::Int
)
    return _replay_split_point!(
        t, term, sp, I, lin_indices, mesh_markers, row_offset, col_offset)
end
@inline function _replay_split_point!(
        t, term::_SplitTerm, sp, I, lin_indices, mesh_markers, row_offset, col_offset)
    if I in term.interior
        _replay_point!(
            t, term.unmarked, sp, I, lin_indices, mesh_markers, row_offset, col_offset)
    else
        _replay_point!(
            t, term.marked, sp, I, lin_indices, mesh_markers, row_offset, col_offset)
    end
    return nothing
end

# A cut walk (`_RowRestricted`, #884) as a `CpuPolyester` band hook takes it
# (`_batch_bilinear_band_replay!`), whose band loop calls `_replay_point!` once per index of
# `CartesianIndices((rest..., _band_range(ax, nbands, b)))`. The caller (`_batch_walk`)
# passes a band axis of `nbands` blocks of `len` virtual slices, block `b` mapped onto
# balanced band `b` (`starts`, `_cut_slices`) and its slices past that band skipped, or,
# with `starts` empty, the last axis itself. From 2D up it narrows `rest`'s first axis to
# one index, so an index names a line along axis 1 and its replay walks the walk's pieces
# of that line, in order; in 1D the line is the band's own axis, so an index names a point
# and its replay keeps it only if the walk does. The hook's loop thus visits the walk's
# points in the order the `CpuThreaded` band does (`_each_walked`).
struct _WalkLines{S, G <: _GridLines, V <: AbstractVector{Int}}
    space::S
    points::G
    starts::V
    len::Int
end

# `sp`, the band axis `ax` and `rest` as a `CpuPolyester` band hook takes them: themselves,
# or a cut walk's lines and its bands for `nbands`.
@inline _batch_walk(sp, ax, rest::Tuple, ::Int) = sp, ax, rest
@inline function _batch_walk(rsp::_RowRestricted, ax::_CutAxis, rest::Tuple, nbands::Int)
    len = last(size(rsp.walk.points.grid))
    starts = _cut_starts(rsp.walk, nbands, ax.span)
    w = _WalkLines(rsp.space, rsp.walk.points, starts, len)
    band = isempty(starts) ? (1:len) : (1:(nbands * len))
    isempty(rest) && return w, band, rest
    i = first(first(rest))
    return w, band, (i:i, Base.tail(rest)...)
end

# A call of its own per line, so that each point's stencil is compiled into its loop as the
# whole grid's band compiles it (the matrix-free cut walk ran 2 times slower inlined).
@noinline function _replay_walk_line!(
        t, term, w::_WalkLines, I0::CartesianIndex, lin_indices, mesh_markers,
        row_offset::Int, col_offset::Int
)
    g = w.points
    v = last(Tuple(I0))
    if !isempty(w.starts)
        b, o = divrem(v - 1, w.len)
        v = @inbounds w.starts[b + 1] + o
        v < @inbounds(w.starts[b + 2]) || return nothing
    end
    I = CartesianIndex(Base.front(Tuple(I0))..., v)
    J = Base.tail(Tuple(I))
    r1 = isempty(J) ? (first(Tuple(I)):first(Tuple(I))) : _full_range(first(g.grid.indices))
    l = @inbounds g.lines[J...]
    for s in @inbounds(g.ptr[l]:(g.ptr[l + 1] - 1))
        for i in max(first(r1), @inbounds g.lo[s]):min(last(r1), @inbounds g.hi[s])
            _replay_point!(t, term, w.space, CartesianIndex(i, J...), lin_indices,
                mesh_markers, row_offset, col_offset)
        end
    end
    return nothing
end

# One method per signature of the point methods above, typed as each is, so no call is
# ambiguous.
@inline _replay_point!(
    t::SINK, term::TERM, w::_WalkLines, I::CartesianIndex, lin_indices, mesh_markers,
    row_offset::Int, col_offset::Int) where {SINK, TERM} = _replay_walk_line!(
    t, term, w, I, lin_indices, mesh_markers, row_offset, col_offset)
@inline _replay_point!(
    t::_DiagonalReplayTarget{V, P, D, S}, term::TERM, w::_WalkLines, I::CartesianIndex,
    lin_indices, mesh_markers, row_offset::Int,
    col_offset::Int) where {V, P, D, S, TERM} = _replay_walk_line!(
    t, term, w, I, lin_indices, mesh_markers, row_offset, col_offset)
@inline _replay_point!(
    t::Union{ReplaySink, _PairReplaySink}, term::_SplitTerm, w::_WalkLines,
    I::CartesianIndex, lin_indices, mesh_markers, row_offset::Int,
    col_offset::Int) = _replay_walk_line!(
    t, term, w, I, lin_indices, mesh_markers, row_offset, col_offset)
@inline _replay_point!(
    t::_DiagonalReplayTarget, term::_SplitTerm, w::_WalkLines, I::CartesianIndex,
    lin_indices, mesh_markers, row_offset::Int, col_offset::Int) = _replay_walk_line!(
    t, term, w, I, lin_indices, mesh_markers, row_offset, col_offset)

# One point of a sweep: the target replays. The replay target carries its own `α`.
@inline _sweep_point!(
    t::_ReplayTarget, term, sp, I, lin_indices, mesh_markers, row_offset, col_offset) = _replay_point!(
    t, term, sp, I, lin_indices, mesh_markers, row_offset, col_offset)

# The threaded leaves: one unit swept band by band (`_sweep_bilinear!`), coloured by the
# unit's own row reach. A unit whose rows are not a fixed reach from its point (a test-side
# interpolation) replays on one thread (`_sweep_bilinear_serial!`). A diagonal segment gets
# its own target type, so its own sweep instance (1D only, `_diagonal_replay`). Host weights
# only: `sp` already went through `host_weights`.
@noinline function _replay_unit!(
        ::_ThreadedReplay, A::AbstractMatrix, term::TERM, sp, row_offset::Int,
        col_offset::Int, segment::Segment{D}, α
) where {TERM, D}
    if _diagonal_replay(Val(D)) && segment.is_diagonal
        _sweep_unit!(_DiagonalReplayTarget(A, segment, α), sp, term, row_offset, col_offset)
    else
        _sweep_unit!(
            ReplaySink(A, segment.point_ptr, segment.positions, α), sp, term, row_offset,
            col_offset
        )
    end
    return nothing
end

# The replay target carries its own `α`.
@inline function _sweep_unit!(
        target, sp, term::TERM, row_offset::Int, col_offset::Int
) where {TERM}
    if _has_test_interp(term)
        _sweep_bilinear_serial!(target, sp, term, row_offset, col_offset)
    else
        _sweep_bilinear!(target, sp, term, _term_colour_strides(term), row_offset, col_offset)
    end
    return nothing
end

# A pair's unit writes each entry twice, the second time at its transpose, whose row is the
# first term's column. Its colouring therefore takes both terms' row reaches -- `p2`'s rows
# are exactly those transposed ones -- so two concurrently-swept points can meet on neither
# write. Absolute rows on either side (test-side interpolation in `p1` or `p2`, or a
# trial-side one in `p1`, which becomes a transposed row) fall back to one thread.
@noinline function _replay_pair_unit!(
        ::_ThreadedReplay, A::AbstractMatrix, p1::P1, p2::P2, sp, row_offset::Int,
        col_offset::Int, segment::Segment, α1, α2, half::Int
) where {P1, P2}
    target = _PairReplaySink(
        A, segment.point_ptr, segment.positions, segment.positions_t, α1, α2, half
    )
    if _has_test_interp(p1) || _has_trial_interp(p1) || _has_test_interp(p2)
        _sweep_bilinear_serial!(target, sp, p1, row_offset, col_offset)
    else
        _sweep_bilinear!(target, sp, p1, _term_colour_strides(p1, p2), row_offset, col_offset)
    end
    return nothing
end
