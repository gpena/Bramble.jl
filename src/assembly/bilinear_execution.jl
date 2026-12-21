# bilinear_execution.jl: the strategies that scatter a `BilinearForm`'s values into an
# already-allocated matrix -- the record/replay cache (`_assemble_bilinear_core_cached!`),
# replayed either serially or across threads. The replay targets the threaded replay reads
# its positions through (`_replay_point!`) live in bilinear_replay_targets.jl; the
# band-coloured threaded sweep (`_sweep_bilinear!`) and the refill entry
# (`_assemble_bilinear_cached!`) live in bilinear_sweep.jl.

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

# The replay mode of a policy. `CpuSerial` replays serially and every other policy but
# `CpuThreadTeams` threaded. A team gets `_TeamReplay`, which picks at the call
# (`_assemble_bilinear_cached!` below), serial at one thread (`_team_serial`) and threaded
# otherwise. The mode carries no policy, and each unit's sweep reads its own from the walked
# leaf (`_effective_parallel_policy`). A third singleton rather than a run-time choice between
# the two, since `_replay_mode` keeps one concrete return type, which Enzyme's reverse
# through `assemble!` needs, and the branch sits where both sides are concrete calls.
struct _TeamReplay <: _ReplayMode end
@inline _replay_mode(::CpuSerial) = _SerialReplay()
@inline _replay_mode(::CpuThreadTeams) = _TeamReplay()
@inline _replay_mode(::ExecutionPolicy) = _ThreadedReplay()

function _assemble_bilinear_cached!(
        ::_TeamReplay, A::AbstractMatrix, trial_space, test_space, ast,
        cache::_AssemblyCache, α = true, walk = nothing
)
    if _team_serial()
        return _assemble_bilinear_cached!(
            _SerialReplay(), A, trial_space, test_space, ast, cache, α, walk)
    end
    return _assemble_bilinear_cached!(
        _ThreadedReplay(), A, trial_space, test_space, ast, cache, α, walk)
end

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
    _fold_units(_ReplayUnits(mode, A, segments, α), 0, trial_space, test_space, ast, walk)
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

# The leaf `term` walks among `_summand_leaves`' two, never their `nothing`: the leaf a
# summand takes is one some summand walks, but inference loses that once `term` is untyped.
@inline _summand_leaf(term, trs, tes) = something(_walked_leaf(term, trs, tes))

# Whether every summand (split at `OperatorAdd`, as `_has_test_interp` recurses) interpolates
# on the test side.
_all_test_interp(op::OperatorAdd) = _all_test_interp(op.left_op) && _all_test_interp(op.right_op)
_all_test_interp(op) = _has_test_interp(op)

# --- The (term, block) units, in segment order ---------------------------------------- #
#
# One fold, `_fold_units`, walks the units for the recording (`_foreach_unit`, setup: the
# coordinate walk), the replay (`_replay_bilinear_core!`, every fill) and the matrix-free
# product (`_mf_apply_parts!`, matrix_free.jl), so segment `k` of the recording is unit `k`
# of the replay by construction. A sum's terms are walked as `_summands(op)`
# (`ast/traits.jl`), not by recursing left/right, for the reason given there. Every walk
# method is `@noinline`, so each term's block loop stays its own method instance instead of
# inlining into the walk (3D `innerₕ(εcₕ(u), εcₕ(v))`, first assemble: 13.0–13.5 s with the
# barrier, 14.2–14.4 s without). One call per term per assembly is what it costs at run time.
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
# `f`, the units object, is an immutable struct holding what its walk needs (`_RecordUnits`,
# `_ReplayUnits`, `_MFUnits` in matrix_free.jl). `acc` goes into and comes out of every
# method by return value, never through a captured `Ref`, so no closure boxes it: the
# replay's segment index `next`, `nothing` for the other two walks. Each walk answers
#   `_summand_prep(f, walk)`  the function preparing a scalar sum's leaves once per walk
#                          (`walk` cuts them); it captures `walk` alone, never `f`;
#   `_block_leaf(f, s)`    a block unit's leaf, prepared after the leaves' identity test;
#   `_fuses_pairs(f)`      whether a transposed pair is one unit (`true` unless overridden):
#                          unfused, its two terms are walked in turn, in that order;
#   `_unit(f, acc, term, sp, ro, co)` and
#   `_pair_unit(f, acc, t1, t2, p1, p2, sp, ro, co, dr, dc, half)`, each returning `acc`.
# `half` is `0`, `1` or `2` as `_PairReplaySink` reads it, and `dr`/`dc` move an entry from
# the first term's block to the second's.
@inline _fuses_pairs(_) = true
# Every walked leaf is a `ScalarGridSpace` (a device leaf's `host_weights` returns one): the
# assertion keeps an untyped leaf from reaching `host_weights(::SeparableWeights)`.
@inline _host_walk(walk) = s -> _restrict_walk(host_weights(s::ScalarGridSpace), walk)

# The recording's entry: `f(term, sp, row_offset, col_offset, dr, dc, half)` once per unit.
function _foreach_unit(f::F, trial_space, test_space, ast) where {F}
    _fold_units(_RecordUnits(f), nothing, trial_space, test_space, ast, nothing)
    return nothing
end

# `walk` cuts a scalar form's units to its points (`_WalkRows`), or is `nothing`; a block
# form drops it, as a walk names one space's points.
@noinline function _fold_units(f::F, acc, trial_space, test_space, ast, walk = nothing) where {F}
    if _is_block_pair(trial_space, test_space)
        return _fold_blocks(
            f, acc, ast, leaf_spaces_offsets(trial_space), leaf_spaces_offsets(test_space))
    end
    bound = _bind_interp_spaces(ast, trial_space, test_space)
    _check_block_meshes(bound, trial_space, test_space)
    trs, tes = _summand_leaves(_summand_prep(f, walk), bound, trial_space, test_space)
    return _fold_summands(f, acc, bound, trs, tes)
end

@noinline function _fold_summands(f::F, acc, op::OperatorAdd, trs, tes) where {F}
    return _foldl_pairs(
        (a, t) -> _fold_summands(f, a, t, trs, tes),
        (a, t1, t2) -> _fold_pair(f, a, t1, t2, _summand_leaf(t1, trs, tes)),
        acc,
        _summands(op)
    )
end

@noinline function _fold_summands(f::F, acc, term::TERM, trs, tes) where {F, TERM}
    return _unit(f, acc, term, _summand_leaf(term, trs, tes), 0, 0)
end

@noinline function _fold_pair(f::F, acc, t1, t2, sp) where {F}
    _fuses_pairs(f) ||
        return _fold_summands(f, _fold_summands(f, acc, t1, sp, sp), t2, sp, sp)
    return _pair_unit(
        f, acc, t1, t2, _bare_product(t1), _bare_product(t2), sp, 0, 0, 0, 0, 0)
end

@noinline function _fold_blocks(
        f::F, acc, op::OperatorAdd, trial_leaves, test_leaves
) where {F}
    return _foldl_pairs(
        (a, t) -> _fold_blocks(f, a, t, trial_leaves, test_leaves),
        (a, t1, t2) -> _fold_pair_blocks(f, a, t1, t2, trial_leaves, test_leaves),
        acc,
        _summands(op)
    )
end

# `blocks(term, …)` and the folds over it are called as `_component_blocks` and, for a
# homogeneous result (`_block_run`), as a plain loop here and in `_fold_pair_blocks`:
# `blocks`, `block_of` and the folds `_foldl_blocks`/`_foldl_block_pairs` each compiled once
# per term type, and a component index or a block loop is all they add.
@noinline function _fold_blocks(
        f::F, acc, term::TERM, trial_leaves, test_leaves
) where {F, TERM}
    unit = (a, blk) -> begin
        bound = _bind_interp_spaces(term, blk.trial_leaf, blk.test_leaf)
        _check_block_meshes(bound, blk.trial_leaf, blk.test_leaf)
        sp = _block_leaf(f, _walked_leaf(bound, blk.trial_leaf, blk.test_leaf))
        return _unit(f, a, bound, sp, blk.row_offset, blk.col_offset)
    end
    bs = _component_blocks(
        trial_component_or_nothing(term), test_component_or_nothing(term), trial_leaves,
        test_leaves
    )
    _block_run(bs) || return _foldl_blocks(unit, acc, bs)
    for blk in bs
        acc = unit(acc, blk)
    end
    return acc
end

# Block `k` of the second term holds the transposes of block `k` of the first, walked on one
# leaf when both blocks share it (`half = 0`) and once per leaf, one half each, when they do
# not. Unequal block counts walk each term alone, through a barrier so the fallback compiles
# only where it is reached; `::ACC` keeps `acc` concrete (`Int` for the replay).
@noinline function _fold_pair_blocks(
        f::F, acc::ACC, t1, t2, trial_leaves, test_leaves
) where {F, ACC}
    _fuses_pairs(f) || return _fold_blocks(
        f, _fold_blocks(f, acc, t1, trial_leaves, test_leaves), t2, trial_leaves,
        test_leaves)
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
        unit = (a, blk, blk2) -> begin
            bound = _bind_interp_spaces(p1, blk.trial_leaf, blk.test_leaf)
            _check_block_meshes(bound, blk.trial_leaf, blk.test_leaf)
            _check_block_meshes(p2, blk2.trial_leaf, blk2.test_leaf)
            sp = _walked_leaf(bound, blk.trial_leaf, blk.test_leaf)
            dr, dc = _pair_shift(blk, blk2)
            ro, co = blk.row_offset, blk.col_offset
            # The identity test on the leaves themselves; `_block_leaf` only after it.
            sp === blk2.test_leaf && return _pair_unit(
                f, a, t1, t2, bound, p2, _block_leaf(f, sp), ro, co, dr, dc, 0)
            a = _pair_unit(f, a, t1, t2, bound, p2, _block_leaf(f, sp), ro, co, dr, dc, 1)
            return _pair_unit(
                f, a, t1, t2, bound, p2, _block_leaf(f, blk2.test_leaf), ro, co, dr, dc, 2)
        end
        _block_run(b1) && _block_run(b2) || return _foldl_block_pairs(unit, acc, b1, b2)
        for (blk, blk2) in zip(b1, b2)
            acc = unit(acc, blk, blk2)
        end
        return acc
    end
    acc = Base.inferencebarrier(_fold_blocks)(f, acc, t1, trial_leaves, test_leaves)::ACC
    return Base.inferencebarrier(_fold_blocks)(f, acc, t2, trial_leaves, test_leaves)::ACC
end

# The recording's units: `f` is the coordinate pass (`_CoordPass`, bilinear_pattern.jl), a
# callback `f(term, sp, row_offset, col_offset, dr, dc, half)` with `half = -1` for a term
# walked alone. The pass takes `host_weights` and its own walk per unit itself.
struct _RecordUnits{F}
    f::F
end
@inline _summand_prep(::_RecordUnits, _walk) = identity
@inline _block_leaf(::_RecordUnits, s) = s
@inline _unit(r::_RecordUnits, ::Nothing, term, sp, ro::Int, co::Int) = (
    r.f(term, sp, ro, co, 0, 0, -1); nothing)
@inline _pair_unit(r::_RecordUnits, ::Nothing, _t1, _t2, p1, _p2, sp, ro::Int, co::Int,
    dr::Int, dc::Int, half::Int) = (r.f(p1, sp, ro, co, dr, dc, half); nothing)

# The replay's units: `next`, the segment index the next unit consumes, is the fold's `acc`.
# `mode` reaches only the leaves (`_replay_unit!`/`_replay_pair_unit!`), so the serial and
# the threaded replay match units to segments by the very same walk.
struct _ReplayUnits{M <: _ReplayMode, AM <: AbstractMatrix, D, T}
    mode::M
    A::AM
    segments::Vector{Segment{D}}
    α::T
end
# `host_weights` once per fill for each leaf the summands walk, never once per unit: on a
# device leaf it rebuilds a host mesh and weights, which per unit made a multi-term refill
# slower than the search it replaces. A no-op on a host leaf.
@inline _summand_prep(::_ReplayUnits, walk) = _host_walk(walk)
# `host_weights` per block: a device leaf's weights cannot be read point by point.
@inline _block_leaf(::_ReplayUnits, s) = host_weights(s::ScalarGridSpace)
@inline function _unit(r::_ReplayUnits, n::Int, term, sp, ro::Int, co::Int)
    n += 1
    _replay_unit!(r.mode, r.A, term, sp, ro, co, r.segments[n], r.α)
    return n
end
@inline function _pair_unit(
        r::_ReplayUnits, n::Int, t1, t2, p1, p2, sp, ro::Int, co::Int, _dr::Int, _dc::Int,
        half::Int
)
    n += 1
    _replay_pair_unit!(
        r.mode, r.A, p1, p2, sp, ro, co, r.segments[n], r.α * _term_scale(t1),
        r.α * _term_scale(t2), half
    )
    return n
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

# The serial leaves: one unit, one walk (`_visit_stencil!`). `p2`, the pair's second bare
# product, is unused here; the threaded leaf needs its reach to colour the sweep.
@inline _replay_unit!(::_SerialReplay, A, term, sp, row_offset, col_offset, segment, α) = _replay_segment!(
    A, term, sp, row_offset, col_offset, segment, α)
@inline function _replay_pair_unit!(
        ::_SerialReplay, A::AbstractMatrix, p1, _p2, sp, row_offset::Int, col_offset::Int,
        segment::Segment, α1, α2, half::Int
)
    sink = _PairReplaySink(
        A, segment.point_ptr, segment.positions, segment.positions_t, α1, α2, half
    )
    _visit_stencil!(sink, sink, p1, sp, row_offset, col_offset)
    return nothing
end

# Block `k` of the second term holds the transposes of block `k` of the first. Decided by the
# tuple types, so the fallback folds away.
@inline _pair_blocks_ok(b1::Tuple, b2::Tuple) = length(b1) == length(b2)

# Entry `(row, col)` of the first term's block moves to `(col + dr, row + dc)` in the second's.
@inline _pair_shift(blk, blk2) = (blk2.row_offset - blk.col_offset, blk2.col_offset - blk.row_offset)

# Picks recording (cache miss: a fresh `A`, a changed `ast`, or the first call ever) or replay
# (cache hit) and keeps `cache` in step with whichever one ran. `ast` is checked as well as
# `A`: the cache's positions are only valid for the exact stencil shape they were recorded
# against, and a different `ast` can visit a different number of entries per point.
#
# `mode` is how the replay runs; the recording is the same for both, so a matrix recorded by
# a serial fill replays threaded and the other way round. `walk` cuts the recording and the
# replay to its points (`_WalkRows`) and keys the recording by its stamp; the threaded
# replay's bands walk its points too (`_sweep_bilinear!`).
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
