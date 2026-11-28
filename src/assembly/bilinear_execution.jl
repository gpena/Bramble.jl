# bilinear_execution.jl: the strategies that scatter a `BilinearForm`'s values into an
# already-allocated matrix -- the record/replay cache (`_assemble_bilinear_core_cached!`),
# replayed either serially or across threads, and the band-coloured threaded sweep
# (`_sweep_bilinear!`) the threaded replay runs. The threaded sweep owns its own grid loop so
# threads can be handed disjoint bands; per point it replays recorded positions
# (`_replay_point!`).

# --- Record once, replay thereafter ------------------------------------------------ #
#
# A form's first serial fill is a replay: the coordinate walk (`_form_coordinates`,
# bilinear_pattern.jl) gives every entry's `(row, col)`, which searched in `A` become the
# recorded `nzval` positions, one `Segment` per (term, block) unit, and `_replay_segment!`
# reads them back instead of searching. `allocate_system_matrix` stores that recording for
# the matrix it builds; `_assemble_bilinear_core_cached!` records afresh when `A` is not the
# exact matrix object the form's cache was last built against.
#
# The threaded refill (`assemble!` under `Parallel()`, and `assemble_parallel!` from any
# policy) reads the same recording. Recording is one serial pass over
# the coordinates, done once per matrix object; every fill after it, the recording one
# included, sweeps bands and colours and writes through the recorded positions. One shared recording serves every band because `ReplaySink`
# addresses each point through `point_ptr[lin_idx]`, not a running counter, and colouring
# keeps two concurrently-swept points off the same entry, so no per-band copy is needed.
# `_ReplayMode` selects the serial (`_SerialReplay`) or threaded (`_ThreadedReplay`) replay
# of each unit; the unit walk, which matches units to segments, is the same code for both.

# How each (term, block) unit of a recording is replayed. Singletons, so the choice is made
# by dispatch in `_replay_unit!`/`_replay_pair_unit!` and nothing else in the walk changes.
abstract type _ReplayMode end
struct _SerialReplay <: _ReplayMode end
struct _ThreadedReplay <: _ReplayMode end

# Whether a `D`-dimensional form records diagonal segments at all. Only in 1D: from 2D up a
# difference term's interior has no constant per-tap stride (a boundary column between two
# interior rows holds fewer entries), so every such segment came back flat and the diagonal
# replay was compiled per term for nothing. Decided from `D` alone, so the branch folds away.
@inline _diagonal_replay(::Val{1}) = true
@inline _diagonal_replay(::Val) = false

# Attempts to repackage a unit's flat positions as a diagonal `Segment`, restricted to the
# unit's own interior/boundary split: the coordinate walk visits the
# interior box before any boundary slab, pushing every interior point's `P` entries in
# `LinearIndices(interior)` order, so `positions[1:n_interior*P]` already *is* the interior
# in that order, with no need to touch `point_ptr` to find it.
#
# Validated against the actual positions, not assumed from the term's own margin: a form
# summing terms of different margins into the same block records one segment per summand,
# and a narrower term's own "interior" can still include columns whose true `nzval`
# footprint -- set by every segment sharing that column, not just this one -- varies where
# a wider-margin sibling still adds taps. That shows up here as a non-constant per-tap
# stride; any mismatch, or too little interior to bother, falls back to the plain flat
# segment unchanged, which `ReplaySink` already handles.
#
# Every early return builds a `Segment{D}` via `_flat_segment`, never a bare tuple: the
# return type must stay the single concrete `Segment{D}` on every path, not a `Union` with
# some other flat representation.
function _try_diagonal_segment(
        margins::NTuple{D, NTuple{2, Int}}, grid_inds::CartesianIndices{D},
        point_ptr::Vector{Int}, positions::Vector{Int}
) where {D}
    ax = axes(grid_inds)
    _diagonal_replay(Val(D)) || return _flat_segment(Val(D), point_ptr, positions)
    _peelable(ax, margins) || return _flat_segment(Val(D), point_ptr, positions)

    interior = _interior_box(ax, margins)
    n_interior = length(interior)
    n_interior < 2 && return _flat_segment(Val(D), point_ptr, positions)

    first_lin = LinearIndices(grid_inds)[first(interior)]
    @inbounds point_ptr[first_lin] == 1 || return _flat_segment(Val(D), point_ptr, positions)
    @inbounds P = point_ptr[first_lin + 1] - point_ptr[first_lin]
    P == 0 && return _flat_segment(Val(D), point_ptr, positions)

    total_interior = n_interior * P
    total_interior > length(positions) && return _flat_segment(Val(D), point_ptr, positions)
    _uniform_interior_width(grid_inds, interior, point_ptr, P) ||
        return _flat_segment(Val(D), point_ptr, positions)

    base = positions[1:P]
    stride = Vector{Int}(undef, P)
    @inbounds for k in 1:P
        stride[k] = positions[P + k] - base[k]
    end
    @inbounds for n in 2:(n_interior - 1)
        off = n * P
        prev = off - P
        for k in 1:P
            positions[off + k] - positions[prev + k] == stride[k] ||
                return _flat_segment(Val(D), point_ptr, positions)
        end
    end

    boundary_positions = positions[(total_interior + 1):end]
    boundary_point_ptr = point_ptr .- total_interior
    return Segment{D}(
        true, boundary_point_ptr, boundary_positions, base, stride, P, interior, Int[]
    )
end

# Whether every interior point recorded exactly `P` entries, the fixed width the diagonal
# replay's stride arithmetic assumes (`DiagonalReplaySink`, `_StrideReplaySink`). The stride
# check alone does not see this: a restricted term fused into a sum,
# `innerₕ(u, v) + Ref(s) * innerₕ(u, restrict_to(m, v))`, writes 2 entries per point inside
# `m` and 1 outside, and with `m` covering only the last interior points the first
# `n_interior * P` positions still step at a constant stride. The replay then reads past
# `base`/`stride` there and hands the boundary shell the wrong slice. Read from `point_ptr`:
# interior point `n` (one-based, in `interior`'s order) must start at `(n - 1) * P + 1`, and
# the first slice after the interior (the earliest-starting point outside it, or the end
# sentinel) at `n_interior * P + 1`, which fixes the last interior point's width too.
function _uniform_interior_width(
        grid_inds::CartesianIndices, interior::CartesianIndices, point_ptr::Vector{Int}, P::Int
)
    lin = LinearIndices(grid_inds)
    total_interior = length(interior) * P
    n = 0
    @inbounds for I in interior
        point_ptr[lin[I]] == n * P + 1 || return false
        n += 1
    end
    next_start = @inbounds point_ptr[end]
    @inbounds for I in grid_inds
        I in interior && continue
        next_start = min(next_start, point_ptr[lin[I]])
    end
    return next_start == total_interior + 1
end

# One term into one block: the walk, a fresh stencil evaluation (weights may be live -- only
# positions are fixed), and each entry's nzval index read from `segment` instead of searched.
# `point_ptr[lin_idx]` addresses each point's own slice of `positions` directly, so this
# stays correct regardless of what order grid points are visited in.
#
# One method branching on `segment.is_diagonal`, not two dispatching on the segment's type:
# both branches are fully concrete (`Segment{D}` has one shape, not a Union). Flat replays
# through `ReplaySink`; diagonal (1D only, `_diagonal_replay`) replays the interior core
# through `DiagonalReplaySink`'s stride arithmetic and the boundary shell through an
# ordinary `ReplaySink`, the two-sink walk (`_visit_stencil!`, the body of
# `visit_bilinear_stencil`) running both in the one walk.
function _replay_segment!(
        A::AbstractMatrix,
        term::TERM,
        sp,
        row_offset::Int,
        col_offset::Int,
        segment::Segment{D},
        α
) where {TERM, D}
    if _diagonal_replay(Val(D)) && segment.is_diagonal
        _visit_stencil!(
            DiagonalReplaySink(
                A, segment.interior, segment.base, segment.stride, segment.P, α
            ),
            ReplaySink(A, segment.point_ptr, segment.positions, α),
            term,
            sp,
            row_offset,
            col_offset
        )
    else
        rs = ReplaySink(A, segment.point_ptr, segment.positions, α)
        _visit_stencil!(
            rs,
            rs,
            term,
            sp,
            row_offset,
            col_offset
        )
    end
    return nothing
end

# `segments::Vector{Segment{D}}` throughout this file: `D` is fixed per call (the form's own
# dimension) and `Segment{D}` is the single concrete element
# type regardless of whether a given element is flat or diagonal (`is_diagonal` selects the
# shape at the value level, not the type level).
#
# A composite space on either side is assembled block by block, the scalar side (if any) as
# a one-leaf composite. `_walked_leaf` on a mixed pair would pick one whole space and drop the
# component the term names on the composite side. Decided from the types alone, so the branch
# folds away.
@inline _is_block_pair(::Any, ::Any) = false
@inline _is_block_pair(::CompositeGridSpace, ::Any) = true
@inline _is_block_pair(::Any, ::CompositeGridSpace) = true
@inline _is_block_pair(::CompositeGridSpace, ::CompositeGridSpace) = true

# A cache miss: the recording `allocate_system_matrix` would have stored, built against `A`,
# then replayed (`mode`: serially, or across threads). Its positions search reports an entry
# `A`'s pattern cannot hold. The search itself is serial either way; only the replay threads.
# `walk` (`_WalkRows`, a scalar form on ghost spaces) cuts the recording and the replay to
# its points alike; `nothing` walks the whole grid.
function _record_bilinear_core!(
        mode::_ReplayMode, A::AbstractMatrix, trial_space, test_space, ast::AST_TYPE,
        ::Val{D}, α, walk = nothing
) where {AST_TYPE, D}
    p = _form_coordinates(trial_space, test_space, ast, walk)
    _coordinates_to_positions!(A, p, ast)
    segments = _segments_from_positions(Val(D), p)
    _replay_bilinear_core!(mode, A, trial_space, test_space, ast, segments, α, walk)
    return segments
end

function _replay_bilinear_core!(
        mode::_ReplayMode, A::AbstractMatrix, trial_space, test_space, ast::AST_TYPE,
        segments::Vector{Segment{D}}, α, walk = nothing
) where {AST_TYPE, D}
    if _is_block_pair(trial_space, test_space)
        _replay_blocks!(
            mode,
            A,
            ast,
            leaf_spaces_offsets(trial_space),
            leaf_spaces_offsets(test_space),
            segments,
            0,
            α
        )
        return nothing
    end
    bound = _bind_interp_spaces(ast, trial_space, test_space)
    _check_block_meshes(bound, trial_space, test_space)
    # `host_weights` once per fill for each leaf the summands walk, never once per unit: on a
    # device leaf it rebuilds a host mesh and weights, which per unit made a multi-term refill
    # slower than the search it replaces. A no-op on a host leaf.
    trs, tes = _summand_leaves(
        s -> _restrict_walk(host_weights(s), walk), bound, trial_space, test_space)
    _replay_summands!(mode, A, bound, trs, tes, segments, 0, α)
    return nothing
end

# The leaves a scalar sum's summands walk, each prepared by `prep` once: the trial leaf if
# some summand interpolates on the test side, the test leaf if some summand does not, and
# `nothing` for a leaf no summand walks. Each summand then takes its own (`_walked_leaf`), as
# a block unit does: one leaf for the whole sum walked `⟨πₕu, v⟩ + ⟨u, πₕv⟩` between a fine
# and a coarse space on the fine grid, rows past the coarse space's count (#398). A sum
# whose summands agree prepares the one leaf it prepared before. Decided by type alone.
@inline function _summand_leaves(prep::P, bound, trial_space, test_space) where {P}
    trs = _has_test_interp(bound) ? prep(trial_space) : nothing
    tes = _all_test_interp(bound) ? nothing : prep(test_space)
    return trs, tes
end

# Whether every summand (split at `OperatorAdd`, as `_has_test_interp` recurses) interpolates
# on the test side.
_all_test_interp(op::OperatorAdd) = _all_test_interp(op.left_op) && _all_test_interp(op.right_op)
_all_test_interp(op) = _has_test_interp(op)

# --- The (term, block) units, in segment order ---------------------------------------- #
#
# `_foreach_unit` (setup: the coordinate walk) and `_replay_summands!`/`_replay_blocks!`
# (every fill) visit the same units in the same order, so segment `k` of the one is unit `k`
# of the other. A sum's terms are walked as `_summands(op)` (`stencil_eval.jl`), not by
# recursing left/right, for the reason given there. Every method is `@noinline`, so each
# term's block loop stays its own method instance instead of inlining into the walk (3D
# `innerₕ(εcₕ(u), εcₕ(v))`, first assemble: 13.0–13.5 s with the barrier, 14.2–14.4 s
# without). One call per term per assembly is what it costs at run time.
#
# A scalar form's top-level sum is one unit per summand, as a composite form's blocks
# already are, never one fused stencil: fused, every grid-point walk inlines the whole sum's
# stencil, and optimising that body grows superlinearly with the term count (3D scalar form
# of N distinct `innerₕ` difference terms: recording inference 0.64 s at N = 9, 11.0 s at
# N = 27; first assemble at N = 27 went from 44.4 s to 16.0 s).
#
# A transposed pair ⟨Au, Bv⟩ + ⟨Bu, Av⟩ among the summands (`_pair_plan`, symmetry.jl)
# is one unit, not two: ⟨Au, Bv⟩ is walked once and each entry is also added, with the second
# term's scaling, at its transpose (`_PairReplaySink`). First assemble of a 3D scalar form of
# 9 such pairs: 11.9 s unpaired, 4.9 s paired; 3D `innerₕ(εcₕ(u), εcₕ(v))` (3 pairs among 15
# summands) 14.8 s to 13.0 s, and its warm `assemble!` on 24³ 5.0 ms to 3.65 ms.
#
# `f(term, sp, row_offset, col_offset, dr, dc, half)` is called once per unit: `half` is `-1`
# for a term walked alone, and for a pair's unit `0`, `1` or `2` as `_PairReplaySink` reads
# it, `dr`/`dc` moving an entry from the first term's block to the second's.
function _foreach_unit(f::F, trial_space, test_space, ast) where {F}
    if _is_block_pair(trial_space, test_space)
        _foreach_block_unit(
            f, ast, leaf_spaces_offsets(trial_space), leaf_spaces_offsets(test_space)
        )
        return nothing
    end
    bound = _bind_interp_spaces(ast, trial_space, test_space)
    _check_block_meshes(bound, trial_space, test_space)
    trs, tes = _summand_leaves(identity, bound, trial_space, test_space)
    _foreach_summand_unit(f, bound, trs, tes)
    return nothing
end

@noinline function _foreach_summand_unit(f::F, op::OperatorAdd, trs, tes) where {F}
    _foldl_pairs(
        (_, t) -> _foreach_summand_unit(f, t, trs, tes),
        (_, t1, t2) -> f(_bare_product(t1), _walked_leaf(t1, trs, tes), 0, 0, 0, 0, 0),
        nothing,
        _summands(op)
    )
    return nothing
end

@noinline function _foreach_summand_unit(f::F, term::TERM, trs, tes) where {F, TERM}
    f(term, _walked_leaf(term, trs, tes), 0, 0, 0, 0, -1)
    return nothing
end

@noinline function _foreach_block_unit(
        f::F, op::OperatorAdd, trial_leaves, test_leaves
) where {F}
    _foldl_pairs(
        (_, t) -> _foreach_block_unit(f, t, trial_leaves, test_leaves),
        (_, t1, t2) -> _foreach_pair_block_unit(f, t1, t2, trial_leaves, test_leaves),
        nothing,
        _summands(op)
    )
    return nothing
end

# `blocks(term, …)` and the folds over it are called as `_component_blocks` and, for a
# homogeneous result (`_block_run`), as a plain loop here and in the walks below: `blocks`,
# `block_of` and the folds `_foldl_blocks`/`_foldl_block_pairs` each compiled once per term
# type, and a component index or a block loop is all they add.
@noinline function _foreach_block_unit(
        f::F, term::TERM, trial_leaves, test_leaves
) where {F, TERM}
    unit = (_, blk) -> begin
        bound = _bind_interp_spaces(term, blk.trial_leaf, blk.test_leaf)
        _check_block_meshes(bound, blk.trial_leaf, blk.test_leaf)
        sp = _walked_leaf(bound, blk.trial_leaf, blk.test_leaf)
        f(bound, sp, blk.row_offset, blk.col_offset, 0, 0, -1)
        return nothing
    end
    bs = _component_blocks(
        trial_component_or_nothing(term), test_component_or_nothing(term), trial_leaves,
        test_leaves
    )
    _block_run(bs) || return _foldl_blocks(unit, nothing, bs)
    for blk in bs
        unit(nothing, blk)
    end
    return nothing
end

# The replay counterpart, `next` threaded by value and returned, rather than via a mutable
# `Ref`, so this stays allocation-free: the segment index the *next* unit should consume.
# `mode` reaches only the leaves (`_replay_unit!`/`_replay_pair_unit!`), so the serial and
# the threaded replay match units to segments by the very same walk.
@noinline function _replay_summands!(
        mode::_ReplayMode, A::AbstractMatrix, op::OperatorAdd, trs, tes,
        segments::Vector{Segment{D}}, next::Int, α
) where {D}
    return _foldl_pairs(
        (n, t) -> _replay_summands!(mode, A, t, trs, tes, segments, n, α),
        (n, t1, t2) -> _replay_pair!(
            mode, A, t1, t2, _walked_leaf(t1, trs, tes), segments, n, α),
        next,
        _summands(op)
    )
end

@noinline function _replay_summands!(
        mode::_ReplayMode, A::AbstractMatrix, term::TERM, trs, tes,
        segments::Vector{Segment{D}}, next::Int, α
) where {TERM, D}
    next += 1
    _replay_unit!(mode, A, term, _walked_leaf(term, trs, tes), 0, 0, segments[next], α)
    return next
end

@noinline function _replay_blocks!(
        mode::_ReplayMode,
        A::AbstractMatrix,
        op::OperatorAdd,
        trial_leaves,
        test_leaves,
        segments::Vector{Segment{D}},
        next::Int,
        α
) where {D}
    return _foldl_pairs(
        (n, t) -> _replay_blocks!(mode, A, t, trial_leaves, test_leaves, segments, n, α),
        (n, t1, t2) -> _replay_pair_blocks!(
            mode, A, t1, t2, trial_leaves, test_leaves, segments, n, α
        ),
        next,
        _summands(op)
    )
end

@noinline function _replay_blocks!(
        mode::_ReplayMode,
        A::AbstractMatrix,
        term::TERM,
        trial_leaves,
        test_leaves,
        segments::Vector{Segment{D}},
        next::Int,
        α
) where {TERM, D}
    unit = (n, blk) -> begin
        bound = _bind_interp_spaces(term, blk.trial_leaf, blk.test_leaf)
        _check_block_meshes(bound, blk.trial_leaf, blk.test_leaf)
        # `host_weights` per block: a device leaf's weights cannot be read point by point.
        sp = host_weights(_walked_leaf(bound, blk.trial_leaf, blk.test_leaf))
        n += 1
        _replay_unit!(
            mode, A, bound, sp, blk.row_offset, blk.col_offset, segments[n], α
        )
        return n
    end
    bs = _component_blocks(
        trial_component_or_nothing(term), test_component_or_nothing(term), trial_leaves,
        test_leaves
    )
    _block_run(bs) || return _foldl_blocks(unit, next, bs)
    for blk in bs
        next = unit(next, blk)
    end
    return next
end

# --- Transposed pairs: one kernel for ⟨Au, Bv⟩ + ⟨Bu, Av⟩ ---------------------------- #
#
# `_pair_plan` pairs two summands by type, and only product types whose values carry
# nothing but component indices (`_pairable_type`), so at every grid point of one leaf the
# second term's stencil is the first's with trial and test offsets exchanged. Component
# indices only route a term to its block, and the second term's own blocks give the offsets
# of its entries. On a composite space whose two blocks sit on different leaf objects,
# ⟨Au, Bv⟩ is walked once on each leaf, the first term's half on its own leaf and the
# transposed half on the second's: the same kernel, so nothing new is compiled when the
# leaves share a type, and nothing is dispatched at run time.

# The serial leaves: one unit, one walk (`_visit_stencil!`). `p2`, the pair's second
# bare product, and `offsets2`, its block's `(row_offset, col_offset)`, are unused here; the
# threaded leaf needs `p2`'s reach to colour the sweep.
@inline _replay_unit!(::_SerialReplay, A, term, sp, row_offset, col_offset, segment, α) = _replay_segment!(
    A, term, sp, row_offset, col_offset, segment, α)
@inline function _replay_pair_unit!(
        ::_SerialReplay, A::AbstractMatrix, p1, _p2, sp, row_offset::Int, col_offset::Int,
        _offsets2, segment::Segment, α1, α2, half::Int
)
    sink = _PairReplaySink(
        A, segment.point_ptr, segment.positions, segment.positions_t, α1, α2, half
    )
    _visit_stencil!(sink, sink, p1, sp, row_offset, col_offset)
    return nothing
end

@noinline function _replay_pair!(
        mode::_ReplayMode, A::AbstractMatrix, t1, t2, sp, segments::Vector{Segment{D}},
        next::Int, α
) where {D}
    next += 1
    _replay_pair_unit!(
        mode, A, _bare_product(t1), _bare_product(t2), sp, 0, 0, (0, 0), segments[next],
        α * _term_scale(t1), α * _term_scale(t2), 0
    )
    return next
end

# Block `k` of the second term holds the transposes of block `k` of the first. Decided by the
# tuple types, so the fallback folds away.
@inline _pair_blocks_ok(b1::Tuple, b2::Tuple) = length(b1) == length(b2)

# Entry `(row, col)` of the first term's block moves to `(col + dr, row + dc)` in the second's.
@inline _pair_shift(blk, blk2) = (blk2.row_offset - blk.col_offset, blk2.col_offset - blk.row_offset)

@noinline function _foreach_pair_block_unit(
        f::F, t1, t2, trial_leaves, test_leaves
) where {F}
    p1 = _bare_product(t1)
    p2 = _bare_product(t2)
    b1 = _component_blocks(
        trial_component_or_nothing(p1), test_component_or_nothing(p1), trial_leaves,
        test_leaves
    )
    b2 = _component_blocks(
        trial_component_or_nothing(p2), test_component_or_nothing(p2), trial_leaves,
        test_leaves
    )
    if _pair_blocks_ok(b1, b2)
        unit = (_, blk, blk2) -> begin
            bound = _bind_interp_spaces(p1, blk.trial_leaf, blk.test_leaf)
            _check_block_meshes(bound, blk.trial_leaf, blk.test_leaf)
            _check_block_meshes(p2, blk2.trial_leaf, blk2.test_leaf)
            sp = _walked_leaf(bound, blk.trial_leaf, blk.test_leaf)
            dr, dc = _pair_shift(blk, blk2)
            ro, co = blk.row_offset, blk.col_offset
            if sp === blk2.test_leaf
                f(bound, sp, ro, co, dr, dc, 0)
            else
                f(bound, sp, ro, co, dr, dc, 1)
                f(bound, blk2.test_leaf, ro, co, dr, dc, 2)
            end
            return nothing
        end
        _block_run(b1) && _block_run(b2) || return _foldl_block_pairs(unit, nothing, b1, b2)
        for (blk, blk2) in zip(b1, b2)
            unit(nothing, blk, blk2)
        end
    else
        Base.inferencebarrier(_foreach_block_unit)(f, t1, trial_leaves, test_leaves)
        Base.inferencebarrier(_foreach_block_unit)(f, t2, trial_leaves, test_leaves)
    end
    return nothing
end

@noinline function _replay_pair_blocks!(
        mode::_ReplayMode,
        A::AbstractMatrix,
        t1,
        t2,
        trial_leaves,
        test_leaves,
        segments::Vector{Segment{D}},
        next::Int,
        α
) where {D}
    p1 = _bare_product(t1)
    p2 = _bare_product(t2)
    b1 = _component_blocks(
        trial_component_or_nothing(p1), test_component_or_nothing(p1), trial_leaves,
        test_leaves
    )
    b2 = _component_blocks(
        trial_component_or_nothing(p2), test_component_or_nothing(p2), trial_leaves,
        test_leaves
    )
    if _pair_blocks_ok(b1, b2)
        α1 = α * _term_scale(t1)
        α2 = α * _term_scale(t2)
        unit = (n, blk, blk2) -> begin
            bound = _bind_interp_spaces(p1, blk.trial_leaf, blk.test_leaf)
            _check_block_meshes(bound, blk.trial_leaf, blk.test_leaf)
            sp = _walked_leaf(bound, blk.trial_leaf, blk.test_leaf)
            ro, co = blk.row_offset, blk.col_offset
            off2 = (blk2.row_offset, blk2.col_offset)
            # The identity test on the leaves themselves, as `_foreach_pair_block_unit`
            # records it; only the walk takes `host_weights`.
            if sp === blk2.test_leaf
                n += 1
                _replay_pair_unit!(
                    mode, A, bound, p2, host_weights(sp), ro, co, off2, segments[n],
                    α1, α2, 0
                )
            else
                _replay_pair_unit!(
                    mode, A, bound, p2, host_weights(sp), ro, co, off2,
                    segments[n + 1], α1, α2, 1
                )
                _replay_pair_unit!(
                    mode, A, bound, p2, host_weights(blk2.test_leaf), ro, co, off2,
                    segments[n + 2], α1, α2, 2
                )
                n += 2
            end
            return n
        end
        _block_run(b1) && _block_run(b2) || return _foldl_block_pairs(unit, next, b1, b2)
        for (blk, blk2) in zip(b1, b2)
            next = unit(next, blk, blk2)
        end
        return next
    end
    next = Base.inferencebarrier(_replay_blocks!)(
        mode, A, t1, trial_leaves, test_leaves, segments, next, α
    )::Int
    return Base.inferencebarrier(_replay_blocks!)(
        mode, A, t2, trial_leaves, test_leaves, segments, next, α
    )::Int
end

# Picks recording (cache miss: a fresh `A`, a changed `ast`, or the first call ever) or replay
# (cache hit) and keeps `cache` in step with whichever one ran. `ast` is checked as well as
# `A`: the cache's positions are only valid for the exact stencil shape they were recorded
# against, and a different `ast` can visit a different number of entries per point.
#
# `mode` is how the replay runs; the recording is the same for both, so a matrix recorded by
# a serial fill replays threaded and the other way round. The five-argument form is the
# serial fill every serial caller (`assemble!`, `assemble_add!`) makes. `walk` cuts the
# recording and the replay to its points (`_WalkRows`) and keys the recording by its stamp;
# the threaded replay's bands walk its points too (`_sweep_bilinear!`).
@inline _assemble_bilinear_core_cached!(
    A::AbstractMatrix, trial_space, test_space, ast, cache::_AssemblyCache, α = true
) = _assemble_bilinear_core_cached!(
    _SerialReplay(), A, trial_space, test_space, ast, cache, α
)

function _assemble_bilinear_core_cached!(
        mode::_ReplayMode,
        A::AbstractMatrix,
        trial_space,
        test_space,
        ast::AST_TYPE,
        cache::_AssemblyCache{D, CACHED_AST},
        α = true,
        walk = nothing
) where {AST_TYPE, D, CACHED_AST}
    stamp = _walk_stamp(_pattern_stamp(trial_space, test_space), walk)
    if cache.valid && cache.A_id === objectid(A) && cache.ast === ast &&
       cache.stamp === stamp && cache.stored == _pattern_length(A)
        _replay_bilinear_core!(
            mode, A, trial_space, test_space, ast, cache.segments, α, walk)
    else
        # A fresh vector, never `empty!` on whatever `cache.segments` currently references.
        #
        # Replayed with `α`: the cache is keyed on `(A, ast)` and the marker stamp, never on
        # `α`, since nzval *positions* never depend on it: an `assemble_add!` caller is free
        # to change `α` (a `Ref`'s current value, say) on every call and still replay.
        #
        # A stamp mismatch (`markers!` since the recording) re-records against the same `A`:
        # a shrunk pattern refills correctly, a grown one throws the missing-entry error.
        # So does a stored-entry count that moved (an inserted diagonal, #534), once; the
        # fills after it replay again.
        segments = _record_bilinear_core!(
            mode, A, trial_space, test_space, ast, Val(D), α, walk
        )
        _store_recording!(cache, ast, segments, A, stamp)
    end
    return A
end

# Keeps `cache` in step with a recording that just ran, but only for an `ast` of the type the
# cache was built around -- `form.ast`'s type, since `form` constructs the two together.
@inline function _store_recording!(
        cache::_AssemblyCache{D, AST}, ast::AST, segments::Vector{Segment{D}}, A,
        stamp::UInt64
) where {D, AST}
    cache.segments = segments
    cache.A_id = objectid(A)
    cache.stamp = stamp
    cache.stored = _pattern_length(A)
    cache.ast = ast
    cache.valid = true
    # The recording may be against another pattern than the one `assemble` kept.
    cache.has_pattern = false
    return nothing
end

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
entry walk (`_visit_entries`) keeps exactly the entries the recording pass kept, interior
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
        _visit_entries(sink, stencil, lin_indices, I, row_offset, col_offset, slot)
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
            _visit_entries(sink, stencil, lin_indices, I, row_offset, col_offset, 0)
        else
            shell = ReplaySink{V, P, S}(t.nzval, t.point_ptr, t.positions, t.α)
            slot = _sink_point!(shell, lin_idx, I)
            _visit_entries(shell, stencil, lin_indices, I, row_offset, col_offset, slot)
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

# One point of a sweep: the target replays. `α` is unused, as the replay target carries its
# own.
@inline _sweep_point!(
    t::_ReplayTarget, term, sp, I, lin_indices, mesh_markers, row_offset, col_offset, _) = _replay_point!(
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
        col_offset::Int, _offsets2::Tuple{Int, Int}, segment::Segment, α1, α2, half::Int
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

# --- One band-then-colour sweep, bilinear and linear -------------------------------- #
#
# A threaded sweep runs its assembly's per-point step over a band-then-colour walk of the
# grid. The step is a functor, `_BilinearPoint` below and `_LinearPoint` (linear.jl) for a
# right-hand side, so the walk (`_sweep_coloured!`) and its `Threads.@threads` loops
# (`_static_band_colour!`, `_static_colour!` and their serial pairs) are written once. Each
# assembly keeps its own policy entries, `_sweep_band_colour!`/`_sweep_bilinear_colour!`
# here and `_sweep_linear_band_colour!`/`_sweep_colour!` in linear.jl, which the driver
# reaches through `_sweep_bands!`/`_sweep_points!`: the matrix-free product extends the
# bilinear pair, and under `CpuPolyester` each pair calls its own `_batch_*` hooks.

# One point of a bilinear sweep: `_sweep_point!` through `target` at `I`. `sp` is the walked
# leaf, or a cut walk of it (`_RowRestricted`), whose bands visit its points alone
# (`_each_walked`); each point reads the leaf.
struct _BilinearPoint{T, S, M, L, K, A}
    target::T
    sp::S
    term::M
    lin_indices::L
    mesh_markers::K
    row_offset::Int
    col_offset::Int
    α::A
end
@inline (p::_BilinearPoint)(I) = _sweep_point!(
    p.target, p.term, _unwalk(p.sp), I, p.lin_indices, p.mesh_markers, p.row_offset,
    p.col_offset, p.α)

@inline _sweep_bands!(policy, p::_BilinearPoint, ax, bidx, nbands::Int, rest) = _sweep_band_colour!(
    policy, p.target, p.sp, p.term, ax, bidx, nbands, rest, p.lin_indices, p.mesh_markers,
    p.row_offset, p.col_offset, p.α)
@inline _sweep_points!(policy, p::_BilinearPoint, idxs) = _sweep_bilinear_colour!(
    policy, p.target, p.sp, p.term, idxs, p.lin_indices, p.mesh_markers, p.row_offset,
    p.col_offset, p.α)

# The `Threads.@threads :static` loop over the slabs of one band colour and the same bands
# run in order on the calling task, the pair `_static_or_serial` picks between. `point` is
# the sweep's per-point functor.
#
# Each threaded runner hands its loop to a `_launch_*` function of the same arguments.
# `BrambleEnzymeExt` rules the runner and marks the launch inactive: a differentiated call
# meets the runner's rule, and an inactive one (a ghost form's constant `A_pad` replay)
# lets Enzyme clone the runner without frees, stopping at the launch rather than in Base's
# scheduler, whose runtime calls it cannot clone (gpena/Bramble.jl#1157).
@noinline _static_band_colour!(point::P, ax, bidx, nbands, rest) where {P} = _launch_band_colour!(
    point, ax, bidx, nbands, rest)
@noinline function _launch_band_colour!(point::P, ax, bidx, nbands, rest) where {P}
    Threads.@threads :static for b in bidx
        for I in CartesianIndices((rest..., _band_range(ax, nbands, b)))
            point(I)
        end
    end
    return nothing
end

@noinline function _serial_band_colour!(point::P, ax, bidx, nbands, rest) where {P}
    for b in bidx
        for I in CartesianIndices((rest..., _band_range(ax, nbands, b)))
            point(I)
        end
    end
    return nothing
end

# The same pair over the points of one colour.
@noinline _static_colour!(point::P, idxs) where {P} = _launch_colour!(point, idxs)
@noinline function _launch_colour!(point::P, idxs) where {P}
    Threads.@threads :static for I in idxs
        point(I)
    end
    return nothing
end

@noinline function _serial_colour!(point::P, idxs) where {P}
    for I in idxs
        point(I)
    end
    return nothing
end

# One band colour, or one point colour, under `CpuThreaded`. The point crosses
# `_static_or_serial` behind a `Ref` on both sides (`_threaded_bands_ref!` before its
# `try`, `_static_band_colour_ref!` after), each unwrapped inline so a plain call allocates
# nothing. `BrambleEnzymeExt` rules both: Enzyme's calling convention refuses a by-value
# point holding an active `α`, and compiling the `try` puts the point in a volatile slot
# whose `Bool` padding Enzyme cannot type (gpena/Bramble.jl#1179).
@inline _threaded_bands!(point::P, ax, bidx, nbands::Int, rest) where {P} = _threaded_bands_ref!(
    Ref(point), ax, bidx, nbands, rest)
@inline _threaded_bands_ref!(r::Base.RefValue, ax, bidx, nbands::Int, rest) = _static_or_serial(
    _static_band_colour_ref!, _serial_band_colour!, r[], ax, bidx, nbands, rest)
@inline _static_band_colour_ref!(point::P, ax, bidx, nbands, rest) where {P} = _static_band_colour!(
    Ref(point), ax, bidx, nbands, rest)
@inline _static_band_colour!(r::Base.RefValue, ax, bidx, nbands, rest) = _static_band_colour!(
    r[], ax, bidx, nbands, rest)

# A cut walk's band colour (#884): each band balanced (`_cut_slices`), its slab visiting
# the walk's points in it alone (`_each_walked`). Its tasks take the band from the walk the
# point holds and `span`, rather than capture the axes or the band starts: the
# `Threads.@threads` closure is then no larger than a whole walk's.
@inline function _threaded_bands!(point::_BilinearPoint{T, <:_RowRestricted},
        ax::_CutAxis, bidx, nbands::Int, _) where {T}
    return _static_or_serial(
        _static_cut_band_colour_ref!, _serial_cut_band_colour!, point, ax.span, bidx, nbands)
end
@inline _static_cut_band_colour_ref!(point::P, span, bidx, nbands) where {P} = _static_cut_band_colour!(
    Ref(point), span, bidx, nbands)
@inline _static_cut_band_colour!(r::Base.RefValue, span, bidx, nbands) = _static_cut_band_colour!(
    r[], span, bidx, nbands)

@noinline _static_cut_band_colour!(point::P, span, bidx, nbands) where {P} = _launch_cut_band_colour!(
    point, span, bidx, nbands)
@noinline function _launch_cut_band_colour!(point::P, span, bidx, nbands) where {P}
    Threads.@threads :static for b in bidx
        _cut_band!(point, nbands, span, b)
    end
    return nothing
end

@noinline function _serial_cut_band_colour!(point::P, span, bidx, nbands) where {P}
    for b in bidx
        _cut_band!(point, nbands, span, b)
    end
    return nothing
end

# The point reads the leaf as the walk does (`_walk_space`), built here in the task: through
# its walk state, or the space itself for a term reading a component. Held in the point,
# the state's meshes grew the closure of an L-shaped 13×13 refill to 1008 bytes.
@inline function _cut_band!(point, nbands::Int, span::Int, b::Int)
    ax = axes(point.lin_indices)
    slices = _cut_slices(point.sp.walk, length(last(ax)), nbands, span, b)
    band = CartesianIndices((Base.front(ax)..., slices))
    rsp = _RowRestricted(_walk_space(point.sp.space, typeof(point.term)), point.sp.walk)
    p = _BilinearPoint(point.target, rsp, point.term, point.lin_indices, point.mesh_markers,
        point.row_offset, point.col_offset, point.α)
    _each_walked(p, rsp, band)
    return nothing
end
@inline _threaded_colour!(point::P, idxs) where {P} = _static_or_serial(
    _static_colour_ref!, _serial_colour!, point, idxs)
@inline _static_colour_ref!(point::P, idxs) where {P} = _static_colour!(Ref(point), idxs)
@inline _static_colour!(r::Base.RefValue, idxs) = _static_colour!(r[], idxs)

# The same three runners under `CpuThreadTeams`, each loop a team region (`_team_bands!`).
# The point crosses behind a `Ref`, unwrapped inline, as under `CpuThreaded`, with no `try`:
# a held team, or a call nested in a threaded loop, runs the region in order on the caller.
# Each runner hands its region to a `CpuThreadTeams` method of its `_launch_*`, which the
# launch's `EnzymeRules.inactive` already covers (#1157). `_team_bands_colour!` picks the
# band or the cut runner, as `_threaded_bands!` does.
@inline _team_bands_colour!(point::P, ax, bidx, nbands::Int, rest) where {P} = _team_band_colour!(
    Ref(point), ax, bidx, nbands, rest)
@inline _team_bands_colour!(point::_BilinearPoint{T, <:_RowRestricted}, ax::_CutAxis, bidx,
    nbands::Int, _) where {T} = _team_cut_band_colour!(Ref(point), ax.span, bidx, nbands)

@inline _team_band_colour!(r::Base.RefValue, ax, bidx, nbands, rest) = _team_band_colour!(
    r[], ax, bidx, nbands, rest)
@noinline _team_band_colour!(point::P, ax, bidx, nbands, rest) where {P} = _launch_band_colour!(
    CpuThreadTeams(), point, ax, bidx, nbands, rest)
@noinline function _launch_band_colour!(::CpuThreadTeams, point::P, ax, bidx, nbands,
        rest) where {P}
    _team_bands!(length(bidx)) do _, k
        for I in CartesianIndices((rest..., _band_range(ax, nbands, @inbounds bidx[k])))
            point(I)
        end
    end
    return nothing
end

@inline _team_cut_band_colour!(r::Base.RefValue, span, bidx, nbands) = _team_cut_band_colour!(
    r[], span, bidx, nbands)
@noinline _team_cut_band_colour!(point::P, span, bidx, nbands) where {P} = _launch_cut_band_colour!(
    CpuThreadTeams(), point, span, bidx, nbands)
@noinline function _launch_cut_band_colour!(::CpuThreadTeams, point::P, span, bidx,
        nbands) where {P}
    _team_bands!((_, k) -> _cut_band!(point, nbands, span, @inbounds bidx[k]), length(bidx))
    return nothing
end

# A point colour in `nthreads()` slabs of its points, as `Threads.@threads :static` cuts it.
@inline _team_colour!(r::Base.RefValue, idxs) = _team_colour!(r[], idxs)
@noinline _team_colour!(point::P, idxs) where {P} = _launch_colour!(CpuThreadTeams(), point,
    idxs)
@noinline function _launch_colour!(::CpuThreadTeams, point::P, idxs) where {P}
    _team_bands!(Threads.nthreads()) do n, b
        for j in _band_range(Base.OneTo(length(idxs)), n, b)
            point(@inbounds idxs[j])
        end
    end
    return nothing
end

"""
    _sweep_coloured!(policy, point, grid_inds::CartesianIndices, strides) -> Nothing

Call `point(I)` once for every `I` in `grid_inds`, across threads, so that no two points
closer than `strides` run at once. `policy` is the *effective* policy
([`_effective_parallel_policy`](@ref)), and `point` a `_BilinearPoint` or a `_LinearPoint`,
whose `_sweep_bands!` and `_sweep_points!` methods pick the mechanism.

Bands come first: a colour is then a slab of whole rows, walked contiguously, and there are
two of them however wide the stencil is. Point colouring strides every axis and costs
`prod(strides)` barriers, which on a nine-colour form was slower than not threading at all
(`Dcₓ + Dcᵧ` at 1000x1000: 16.6 ms threaded against 16.4 ms serial, and 8.1 ms banded). A
grid too short to band (a small grid, or a stencil reaching most of the last axis) is point
coloured, which has no width requirement.
"""
function _sweep_coloured!(policy, point::P, grid_inds, strides) where {P}
    inds = grid_inds.indices
    D = length(strides)
    ax = inds[D]
    nbands = _band_count(length(ax), strides[D], Threads.nthreads())

    if nbands != 0
        rest = Base.front(inds)
        # A term reaching only its own point cannot collide, so one pass takes every band:
        # contiguous slabs without the second barrier, which such a term would otherwise
        # pay for nothing (it doubled `assemble_parallel!`'s task allocations). The colour
        # is a `StepRange` either way, odd bands before even, so its type never depends on
        # the runtime test (a tuple of one or two ranges would be a Union, #549).
        step = prod(strides) == 1 ? 1 : 2
        for start in 1:step
            _sweep_bands!(policy, point, ax, start:step:nbands, nbands, rest)
        end
        return nothing
    end

    if prod(strides) == 1
        _sweep_points!(policy, point, grid_inds)
        return nothing
    end

    for c in CartesianIndices(strides)
        _sweep_points!(policy, point, _colour_subgrid(grid_inds, c, strides))
    end
    return nothing
end

# One colour, threaded, writing through `A` (a `_ReplayTarget` or an action target, see
# `_sweep_point!`). Dispatches on the *effective* execution policy (`_sweep_bilinear!`
# computes it): `CpuThreaded` runs the shared `Threads.@threads` loop, `CpuThreadTeams` the
# same loop on its team; `CpuPolyester` reaches its own hook instead, so it never silently
# threads with the wrong mechanism. `CpuSerial` never reaches this function --
# `_effective_parallel_policy` hands it any policy but `CpuSerial`.
@noinline function _sweep_bilinear_colour!(
        ::CpuThreaded,
        A,
        sp,
        term::TERM,
        idxs,
        lin_indices,
        mesh_markers,
        row_offset::Int,
        col_offset::Int,
        α
) where {TERM}
    point = _BilinearPoint(A, sp, term, lin_indices, mesh_markers, row_offset, col_offset, α)
    return _threaded_colour!(point, idxs)
end

@noinline function _sweep_bilinear_colour!(
        ::CpuThreadTeams, A, sp, term::TERM, idxs, lin_indices, mesh_markers,
        row_offset::Int, col_offset::Int, α
) where {TERM}
    point = _BilinearPoint(A, sp, term, lin_indices, mesh_markers, row_offset, col_offset, α)
    return _team_colour!(Ref(point), idxs)
end

@noinline function _sweep_bilinear_colour!(
        ::CpuPolyester,
        target::_ReplayTarget,
        sp,
        term::TERM,
        idxs,
        lin_indices,
        mesh_markers,
        row_offset::Int,
        col_offset::Int,
        _
) where {TERM}
    return _late(
        _batch_bilinear_colour_replay!,
        Ref(target), Ref((sp, term, mesh_markers)), idxs, lin_indices, row_offset, col_offset
    )
end

"""
    _batch_bilinear_colour_replay!(target, sp, term, idxs, lin_indices, mesh_markers, row_offset, col_offset) -> Nothing

[`CpuPolyester`](@ref)'s counterpart of the `Threads.@threads` body in
`_sweep_bilinear_colour!` when it replays: the same loop over `idxs`,
calling [`_replay_point!`](@ref)`(target, term, sp, I, lin_indices, mesh_markers, row_offset,
col_offset)` per point. `target` is a [`_ReplayTarget`](@ref) or an action target. The
loop captures none of them whole: the target's storage vector (`nzval`, or `y` and `x`)
crosses as a top-level argument, the rest of `target`, `sp`, `term` and `mesh_markers` as one
[`_batch_split`](@ref), rebuilt in each task. Its `src/` method only throws, naming
Polyester; `BramblePolyesterExt` defines the one that runs.
"""
@noinline function _batch_bilinear_colour_replay!(
        target, sp, term, idxs, lin_indices, mesh_markers, row_offset, col_offset
)
    return _throw_cpubatch_without_polyester(:_batch_bilinear_colour_replay!)
end

# Both replay hooks take the target and the parts `(sp, term, mesh_markers)` behind a `Ref`
# from their `CpuPolyester` callers. An Enzyme rule cannot take a by-value struct that mixes
# arrays with plain values (the target, the term's functor): the call fails Enzyme's calling
# convention before the rule runs, and a `Ref` passes it (BrambleEnzymePolyesterExt). These
# methods unwrap them for `BramblePolyesterExt`'s sweep. They inline, so a plain call builds
# no `Ref` and allocates nothing; Enzyme does not inline a call that has a rule, so a
# differentiated call reaches the rule with the `Ref`s.
@inline function _batch_bilinear_colour_replay!(
        target::Base.RefValue, parts::Base.RefValue{<:Tuple}, idxs, lin_indices,
        row_offset, col_offset
)
    sp, term, mesh_markers = parts[]
    return _launch_colour_replay!(target[], sp, term, idxs, lin_indices, mesh_markers,
        row_offset, col_offset)
end

# The hook's call into `BramblePolyesterExt`'s sweep, out of line for the reason the
# `CpuThreaded` launches are (`_launch_band_colour!`): `BrambleEnzymePolyesterExt` marks it
# inactive, so where the replay is inactive Enzyme's clone without frees stops here, not in
# the `@batch` scheduler (gpena/Bramble.jl#1157). Its arguments are the unwrapped values,
# each typed so the method specializes on it and `_late` keeps its static call.
@noinline function _launch_colour_replay!(target::T, sp::S, term::M, idxs::I,
        lin_indices::L, mesh_markers::K, row_offset, col_offset) where {T, S, M, I, L, K}
    return _late(_batch_bilinear_colour_replay!, target, sp, term, idxs, lin_indices,
        mesh_markers, row_offset, col_offset)
end

"""
    _sweep_band_colour!(policy, A, sp, term, ax, bidx, nbands, rest, lin_indices, mesh_markers, row_offset, col_offset, α) -> Nothing

Scatter one band colour of `term` into `A` across threads. `A` is a [`_ReplayTarget`](@ref),
whose recorded positions are written, or an action target.

Each thread takes one slab of the last axis and walks it whole. Two grid points can only
reach the same matrix entry when they are closer than `strides[D]` along that axis -- their
stencil footprints cannot meet otherwise -- so slabs of at least that width, taken every
other one, never write the same entry concurrently, whatever the remaining axes do. A term
that reaches only its own point cannot collide at all, and then `bidx` is every band at
once.
"""
@noinline function _sweep_band_colour!(
        ::CpuThreaded,
        A,
        sp,
        term::TERM,
        ax,
        bidx,
        nbands::Int,
        rest,
        lin_indices,
        mesh_markers,
        row_offset::Int,
        col_offset::Int,
        α
) where {TERM}
    point = _BilinearPoint(A, sp, term, lin_indices, mesh_markers, row_offset, col_offset, α)
    return _threaded_bands!(point, ax, bidx, nbands, rest)
end

@noinline function _sweep_band_colour!(
        ::CpuThreadTeams, A, sp, term::TERM, ax, bidx, nbands::Int, rest, lin_indices,
        mesh_markers, row_offset::Int, col_offset::Int, α
) where {TERM}
    point = _BilinearPoint(A, sp, term, lin_indices, mesh_markers, row_offset, col_offset, α)
    return _team_bands_colour!(point, ax, bidx, nbands, rest)
end

@noinline function _sweep_band_colour!(
        ::CpuPolyester,
        target::_ReplayTarget,
        sp,
        term::TERM,
        ax,
        bidx,
        nbands::Int,
        rest,
        lin_indices,
        mesh_markers,
        row_offset::Int,
        col_offset::Int,
        _
) where {TERM}
    wsp, wax, wrest = _batch_walk(sp, ax, rest, nbands)
    return _late(
        _batch_bilinear_band_replay!,
        Ref(target), Ref((wsp, term, mesh_markers)), wax, bidx, nbands, wrest, lin_indices,
        row_offset, col_offset
    )
end

"""
    _batch_bilinear_band_replay!(target, sp, term, ax, bidx, nbands, rest, lin_indices, mesh_markers, row_offset, col_offset) -> Nothing

[`CpuPolyester`](@ref)'s counterpart of the `Threads.@threads` body in
[`_sweep_band_colour!`](@ref) when it replays: for each band `b` in
`bidx`, every `I` in `CartesianIndices((rest..., _band_range(ax, nbands, b)))` gets
[`_replay_point!`](@ref)`(target, term, sp, I, lin_indices, mesh_markers, row_offset,
col_offset)`. `target` is a [`_ReplayTarget`](@ref) or an action target, crossing `@batch`
as [`_batch_bilinear_colour_replay!`](@ref) describes. Its `src/` method only throws,
naming Polyester; `BramblePolyesterExt` defines the one that runs.
"""
@noinline function _batch_bilinear_band_replay!(
        target, sp, term, ax, bidx, nbands, rest, lin_indices, mesh_markers, row_offset,
        col_offset
)
    return _throw_cpubatch_without_polyester(:_batch_bilinear_band_replay!)
end

# The `Ref` method, as `_batch_bilinear_colour_replay!`'s above.
@inline function _batch_bilinear_band_replay!(
        target::Base.RefValue, parts::Base.RefValue{<:Tuple}, ax, bidx, nbands, rest,
        lin_indices, row_offset, col_offset
)
    sp, term, mesh_markers = parts[]
    return _launch_band_replay!(target[], sp, term, ax, bidx, nbands, rest, lin_indices,
        mesh_markers, row_offset, col_offset)
end

# The band hook's launch, as `_launch_colour_replay!`.
@noinline function _launch_band_replay!(target::T, sp::S, term::M, ax::A, bidx::B, nbands,
        rest::R, lin_indices::L, mesh_markers::K, row_offset, col_offset
) where {T, S, M, A, B, R, L, K}
    return _late(_batch_bilinear_band_replay!, target, sp, term, ax, bidx, nbands, rest,
        lin_indices, mesh_markers, row_offset, col_offset)
end

# The serial fallback for a term whose rows are not a fixed reach from the point being
# visited.
#
# Colouring keeps two concurrently-swept points from writing the same row, and it decides
# which points may run together from the term's own offsets (`_colour_strides` over
# `stencil_offsets`). A test-side interpolation names its rows
# absolutely, through `locate_cell`, so no offset set describes them and two points in
# different colours can land on the same row. The term is swept on one thread instead, which
# is correct at the cost of the threading, and `_has_test_interp` decides it from the type,
# so an ordinary term pays nothing for the choice.
function _sweep_bilinear_serial!(
        A, sp, term::TERM, row_offset::Int, col_offset::Int, α = true
) where {TERM}
    Ωₕ = mesh(sp)
    grid_inds = indices(Ωₕ)
    lin_indices = LinearIndices(grid_inds)
    bound, mesh_markers = _bind_walk(term, sp)
    walked = _has_marks(typeof(bound)) ? _split_term(A, bound, term, grid_inds) : bound

    @inbounds for I in grid_inds
        _sweep_point!(
            A, walked, sp, I, lin_indices, mesh_markers, row_offset, col_offset, α
        )
    end
    return nothing
end

# The same over the points of a cut walk (`_RowRestricted`), line piece by line piece.
function _sweep_bilinear_serial!(
        A, rsp::_RowRestricted, term::TERM, row_offset::Int, col_offset::Int, α = true
) where {TERM}
    sp = rsp.space
    grid_inds = indices(mesh(sp))
    lin_indices = LinearIndices(grid_inds)
    bound, mesh_markers = _bind_walk(term, sp)
    walked = _has_marks(typeof(bound)) ? _split_term(A, bound, term, grid_inds) : bound
    wrsp = _RowRestricted(_walk_space(sp, typeof(walked)), rsp.walk)
    point = _BilinearPoint(
        A, wrsp, walked, lin_indices, mesh_markers, row_offset, col_offset, α)
    _each_walked(point, wrsp, grid_inds)
    return nothing
end

# Every colour in turn (`_sweep_coloured!`). `policy` is the *effective* policy
# (`_effective_parallel_policy(sp)`, computed once here): `CpuSerial` is coerced to
# `CpuThreaded` since every call into this function is already on the forced-threaded path
# (`_assemble_bilinear_parallel_cached!`, always entered from a non-`CpuSerial` branch, or
# from `assemble_parallel!`'s own "regardless of policy" contract); `CpuPolyester` and
# `CpuThreadTeams` pass through unchanged so the colour/band sweeps reach their own runners
# instead of `Threads.@threads`.
function _sweep_bilinear!(
        A, sp, term::TERM, strides, row_offset::Int, col_offset::Int, α = true
) where {TERM}
    grid_inds = indices(mesh(sp))
    bound, mesh_markers = _bind_walk(term, sp)
    walked = _has_marks(typeof(bound)) ? _split_term(A, bound, term, grid_inds) : bound
    point = _BilinearPoint(
        A, sp, walked, LinearIndices(grid_inds), mesh_markers, row_offset, col_offset, α)
    _sweep_coloured!(_effective_parallel_policy(sp), point, grid_inds, strides)
    return A
end

# The bands of a cut walk (`_RowRestricted`, #884): the bands and colours of the whole grid,
# each band walking only the walk's points in it (`_each_walked`) and reading the leaf as
# the serial cut walk does (`_cut_band!`): through its walk state, or the space itself for
# a term reading a component. Bands still own whole slices of the last axis, each holding
# about as many points (`_cut_slices`). A grid too short to band walks its points on one
# thread, because a point colour is strided and the walk's line pieces do not cut it.
function _sweep_bilinear!(
        A, rsp::_RowRestricted, term::TERM, strides, row_offset::Int, col_offset::Int,
        α = true
) where {TERM}
    sp = rsp.space
    grid_inds = indices(mesh(sp))
    ax = last(grid_inds.indices)
    nbands = _band_count(length(ax), last(strides), Threads.nthreads())
    if nbands == 0
        _sweep_bilinear_serial!(A, rsp, term, row_offset, col_offset, α)
        return A
    end
    bound, mesh_markers = _bind_walk(term, sp)
    walked = _has_marks(typeof(bound)) ? _split_term(A, bound, term, grid_inds) : bound
    point = _BilinearPoint(
        A, rsp, walked, LinearIndices(grid_inds), mesh_markers, row_offset, col_offset, α)
    policy = _effective_parallel_policy(sp)
    rest = Base.front(grid_inds.indices)
    cut = _CutAxis(last(strides))
    step = prod(strides) == 1 ? 1 : 2
    for start in 1:step
        _sweep_bands!(policy, point, cut, start:step:nbands, nbands, rest)
    end
    return A
end

# The threaded refill's entry point (`assemble!` under a non-serial policy,
# `assemble_parallel!` from any policy). Replays the form's recording across threads,
# recording first when `cache` does not hold one for this exact `A` and `ast` (the recording
# is serial; its own first fill already replays threaded). Under `CpuPolyester` without
# Polyester loaded the replay hooks throw naming it. A device matrix replays too:
# its recording holds positions in its own `mirror`'s CSR layout, so
# only the recording fill searches the mirror, and each fill ends in one bulk flush of the
# mirror to the device.
function _assemble_bilinear_parallel_cached!(
        A::AbstractMatrix, trial_space, test_space, ast, cache::_AssemblyCache, α = true
)
    _assemble_bilinear_core_cached!(
        _ThreadedReplay(), A, trial_space, test_space, ast, cache, α
    )
    _flush_device_scatter!(A)
    return A
end
