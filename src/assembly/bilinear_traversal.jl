# bilinear_traversal.jl: one shared walk over a term's local stencils
# (`visit_bilinear_stencil`), the products walked factor by factor, and the interior and
# boundary geometry. The walk and the sinks it feeds are a tightly coupled design for
# allocation-free inner loops (gpena/Bramble.jl#50), kept in one file by #116. The rest now
# sits in three neighbours: the scatter seam (`scatter_seam.jl`, included just before this
# file), the walk over some of the grid's points (`walk_rows.jl`) and the sinks
# (`bilinear_sinks.jl`), the last two included right after it.

# Whether an earlier entry already named the same pair of offsets. `entries` is anything
# whose `k`-th element starts with `(off_u, off_v)`. The callers are the two pattern
# builders in jacobian_pattern.jl, which pass the raw stencil and never read a weight;
# `entry_offsets(stencil)` (ast/common.jl), which keeps offsets and weights in separate
# containers for Enzyme's sake, is the other accepted shape.
@inline function _offsets_seen_before(entries, k::Int, off_u, off_v)
    @inbounds for l in 1:(k - 1)
        entries[l][1] == off_u && entries[l][2] == off_v && return true
    end
    return false
end

"""
    _trial_column(lin_indices, I::CartesianIndex, off_u) -> Int

Which column of the trial block a stencil entry's trial slot names, or `0` for none.

An ordinary offset is bounds-checked against the grid and answers `0` on a boundary, so the
entry is dropped. An interpolation entry carries an [`AbsoluteColumn`](@ref) instead, naming
a source column outright, because the trial degrees of freedom it reaches live on a
different mesh and which ones depends on where the point falls.
"""
Base.@propagate_inbounds function _trial_column(lin_indices, I::CartesianIndex, off_u)
    Iu = I + CartesianIndex(off_u)
    return checkbounds(Bool, lin_indices, Iu) ? lin_indices[Iu] : 0
end

@inline _trial_column(lin_indices, I::CartesianIndex, off_u::AbsoluteColumn) = off_u.col

"""
    _trial_inbounds(lin_indices, I::CartesianIndex, off_u) -> Bool

Whether `off_u`'s trial index survives, without computing the linear index
[`_trial_column`](@ref) would return -- for sinks that only need to know whether the entry
lands, not where ([`_sink_needs_coordinates`](@ref)). An [`AbsoluteColumn`](@ref) always
survives, matching `_trial_column`: it names a source column directly and is never `0`.
"""
Base.@propagate_inbounds function _trial_inbounds(lin_indices, I::CartesianIndex, off_u)
    Iu = I + CartesianIndex(off_u)
    return checkbounds(Bool, lin_indices, Iu)
end
@inline _trial_inbounds(lin_indices, I::CartesianIndex, off_u::AbsoluteColumn) = true

"""
    _test_row(lin_indices, I::CartesianIndex, off_v) -> Int

Which row of the test block a stencil entry's test slot names, or `0` for none.

The mirror of [`_trial_column`](@ref). An ordinary offset is bounds-checked against the grid
and answers `0` outside it; a test-side interpolation carries an [`AbsoluteRow`](@ref)
instead, naming a row of the other mesh outright (gpena/Bramble.jl#263).
"""
Base.@propagate_inbounds function _test_row(lin_indices, I::CartesianIndex, off_v)
    Iv = I + CartesianIndex(off_v)
    return checkbounds(Bool, lin_indices, Iv) ? lin_indices[Iv] : 0
end

@inline _test_row(lin_indices, I::CartesianIndex, off_v::AbsoluteRow) = off_v.row

"""
    _test_inbounds(lin_indices, I::CartesianIndex, off_v) -> Bool

Whether `off_v`'s test index survives, without computing the row [`_test_row`](@ref) would
return. An [`AbsoluteRow`](@ref) always survives, matching `_test_row`.
"""
Base.@propagate_inbounds function _test_inbounds(lin_indices, I::CartesianIndex, off_v)
    return checkbounds(Bool, lin_indices, I + CartesianIndex(off_v))
end
@inline _test_inbounds(lin_indices, I::CartesianIndex, off_v::AbsoluteRow) = true

"""
    _test_row_unguarded(lin_indices, I::CartesianIndex, off_v) -> Int

[`_test_row`](@ref), without the bounds check: the interior-core counterpart, matching
[`_trial_column_unguarded`](@ref).
"""
Base.@propagate_inbounds _test_row_unguarded(lin_indices, I::CartesianIndex, off_v) = lin_indices[I + CartesianIndex(off_v)]
@inline _test_row_unguarded(lin_indices, I::CartesianIndex, off_v::AbsoluteRow) = off_v.row

"""
    _trial_column_unguarded(lin_indices, I::CartesianIndex, off_u) -> Int

[`_trial_column`](@ref), without the bounds check.

Only called from the interior core of [`visit_bilinear_stencil`](@ref), where
[`_stencil_margin`](@ref) has already guaranteed `I + CartesianIndex(off_u)` lands inside
`lin_indices` for every entry the term's stencil can produce. An `AbsoluteColumn` names a
source column outright either way, matching `_trial_column`.
"""
Base.@propagate_inbounds _trial_column_unguarded(lin_indices, I::CartesianIndex, off_u) = lin_indices[I + CartesianIndex(off_u)]
@inline _trial_column_unguarded(lin_indices, I::CartesianIndex, off_u::AbsoluteColumn) = off_u.col

# --- one traversal, pluggable sinks (gpena/Bramble.jl#50) -------------------------- #

#=
Every traversal that builds or fills a matrix is this one walk: `mesh` -> `markers` ->
`LinearIndices`, loop the grid, evaluate `local_stencil`, decide each entry's (row, col),
guard it, act. Recording the sparsity pattern and writing values into it share the walk, so
the property that matters -- *every (row, col) the scatter touches is present in the
pattern* -- holds by construction, not because independently written traversals agree.

A sink says what to do per entry; repeated offsets within one point's stencil are all
delivered, because value sinks must accumulate them.

The rules live here once: which entries are dropped (out-of-range rows, and `_trial_column`
answering 0), that `off_u` may be an `AbsoluteColumn` while `off_v` never is, and that the
fifth argument to `local_stencil` is the *leaf's* linear index -- the wrong leaf reads the
wrong `SourceVector`, silently.
=#

"""
    _sink_needs_coordinates(sink) -> Bool

Whether `sink` reads the `(row, col)` an entry computes, rather than discarding it.

The default is `true`. [`ReplaySink`](@ref) answers `false`: its [`_sink_entry!`](@ref)
ignores `row` and `col` entirely, since the `nzval` position is already recorded in
`sink.positions`. `false` lets [`_step_entry!`](@ref) skip the linear-index lookups and
offset additions that would only be discarded, while still running the bounds checks that
decide whether the entry survives at all -- dropped entries must match the record pass
exactly, or `slot` drifts out of step with `positions`.

See also: [`_step_entry!`](@ref), [`_trial_inbounds`](@ref).
"""
@inline _sink_needs_coordinates(::Any) = true

"""
    _sink_point!(sink, lin_idx::Int, I::CartesianIndex) -> Int

Announce grid point `lin_idx` (at cartesian index `I`) to `sink`, and answer the base slot
for its entries.

The default answers `0`. `_CoordSink` uses the call to open that point's slice of the
position list; [`ReplaySink`](@ref) answers the start of that slice, which the traversal
then adds the entry ordinal to. Addressing each point from its own base is what lets a
replay stay correct regardless of the order grid points are visited in, without any sink
having to carry a mutable cursor. `I` is passed alongside `lin_idx` for
[`DiagonalReplaySink`](@ref), which addresses a point by its rank in `LinearIndices(interior)`
rather than by `lin_idx` -- every other sink ignores it.

See also: [`visit_bilinear_stencil`](@ref), [`_sink_entry!`](@ref).
"""
@inline _sink_point!(::Any, ::Int, ::CartesianIndex) = 0

"""
    _step_entry!(sink, lin_indices, I, off_u, off_v, weight, row_offset::Int, col_offset::Int, slot::Int) -> Bool

One entry: guard it, and hand it to the sink if it lands inside. Answers whether it did, so
the caller can advance the slot.

Fused rather than "compute the target, then act on it" because returning a `(row, col)`
sentinel tuple has to be merged from three return points: measured against the hand-written loop it cost 5 extra
phi nodes, 4 integer adds and 3 comparisons per entry, with identical loads, stores and calls.
"""
Base.@propagate_inbounds function _step_entry!(
        sink::SINK,
        lin_indices,
        I,
        off_u,
        off_v,
        weight,
        row_offset::Int,
        col_offset::Int,
        slot::Int
) where {SINK}
    if _sink_needs_coordinates(sink)
        row = _test_row(lin_indices, I, off_v)
        row == 0 && return false
        col = _trial_column(lin_indices, I, off_u)
        col == 0 && return false
        _sink_entry!(sink, row + row_offset, col + col_offset, weight, slot)
    else
        _test_inbounds(lin_indices, I, off_v) || return false
        _trial_inbounds(lin_indices, I, off_u) || return false
        _sink_entry!(sink, 0, 0, weight, slot)
    end
    return true
end

"""
    _step_entry_unguarded!(sink, lin_indices, I, off_u, off_v, weight, row_offset::Int, col_offset::Int, slot::Int) -> Nothing

[`_step_entry!`](@ref), without the guard: the interior-core counterpart, called only where
[`_stencil_margin`](@ref) already guarantees every offset lands inside the grid. Always
accepts its entry, so it has nothing to answer back and the caller advances `slot`
unconditionally rather than being told to.
"""
Base.@propagate_inbounds function _step_entry_unguarded!(
        sink::SINK,
        lin_indices,
        I,
        off_u,
        off_v,
        weight,
        row_offset::Int,
        col_offset::Int,
        slot::Int
) where {SINK}
    if _sink_needs_coordinates(sink)
        row = _test_row_unguarded(lin_indices, I, off_v)
        col = _trial_column_unguarded(lin_indices, I, off_u)
        _sink_entry!(sink, row + row_offset, col + col_offset, weight, slot)
    else
        _sink_entry!(sink, 0, 0, weight, slot)
    end
    return nothing
end

# --- products walked factor by factor (gpena/Bramble.jl#765) ----------------------- #
#
# A product's stencil is the outer product of its two factor stencils. `local_stencil`
# (operators/inner.jl) builds every `(off_u, off_v, l * r * vol)` entry into one tuple, which
# `_stencil_entries` then splits into offsets and weights and walks by index. For two factors
# of 8 entries (the 3D `inner₊(divₘₕ(u), divₘₕ(v))` blocks) that tuple has 64 entries, built
# and stored at every grid point before one of them is added. Walking the two factors in a
# double loop forms each entry where it is added and stores nothing. The entries are the
# same, in the same order (left-major, as `multiply_stencils_bilinear` lays them out), with
# the same arithmetic, `(l * r) * vol` and then each scale above the product, innermost
# first, as `scale_stencil` applies them. A symmetric product (`_same_operator_shape` with
# `_SameStencil()`) evaluates its one factor once, as `multiply_stencils_bilinear_symmetric`
# does, and its mirrored entry `r * l` is `l * r` bit for bit, since floating-point
# multiplication commutes. So the matrix is the same as the stencil walk gives, bit for bit.
#
# Taken by the recording and the value replays only (`_factored_walk`): the coordinate walk
# and the replays must enumerate one unit's entries identically, and they do either way, but
# a walk that compiles one path for both compiles the product stencil for neither.
# `matrix_free_operator`'s sinks keep the stencil walk, so the two stay independent checks
# of each other. Off for a term that may restrict (a restriction's stencil length varies by
# point) and an interpolating term (absolute rows or columns): each keeps the stencil walk.
# On a ghost space each product makes the absent-read check its stencil method makes
# (`_check_product_reads`, `ghost_stencil_rules.jl`), at the same points and before the same
# reads, so a refused read throws on either walk (#876).

# Whether `T` is products of factor stencils under constant or pointwise scales and sums,
# which `_factored_point!` walks: decided from the type alone, one compiled instance.
Base.@nospecializeinfer Base.@assume_effects :foldable function _factored_type(
        @nospecialize(T))
    return !_type_any(_unfactored_node, T, true)
end
# A product ends the walk, a scale or a sum looks in its operands, anything else is not one.
function _unfactored_node(@nospecialize(T))
    T <: BilinearProduct && return nothing
    return !(T <: Union{_Scale, OperatorAdd})
end

# Whether `T` holds no interpolation, which would name rows or columns absolutely.
Base.@nospecializeinfer Base.@assume_effects :foldable function _interp_free_type(
        @nospecialize(T))
    return !_type_any(_is_interpolation, T, true)
end
_is_interpolation(@nospecialize(T)) = T <: InterpolationNode

# Whether a walk with a sink of type `S` over a term of type `T` skips the absent-read check
# (#876). The check at a point reads the term's scales and the space's weights; the
# recording walk (`_CoordSink`) makes it at every point, and the replays of the same form
# (`cache.ast === ast`, the markers unchanged or it re-records) read the same weights'
# zeros: the padded indices are fixed, and moving a mesh's points stales the weights. So a
# value replay of a term whose every scale is a Base number (`_constant_scales`), fixed
# since the recording, would make the same checks and pass them all. Any other scale (a
# `Ref`, a grid function, a `Real` reading memory of its own) is checked on every walk.
Base.@nospecializeinfer Base.@assume_effects :foldable function _replays_unchecked(
        @nospecialize(S), @nospecialize(T))
    return S <: Union{ReplaySink, _PairReplaySink} && _constant_scales(T)
end

# The scale types whose value cannot change once recorded: Base's own numbers, not a
# subtype a user can define (an `isbits` `Real` may still read a global or a pointer), and
# of the irrationals only `Base.MathConstants`' five, as `Irrational` takes any symbol.
const _ConstantReal = Union{Bool, Int8, Int16, Int32, Int64, Int128, UInt8, UInt16, UInt32,
    UInt64, UInt128, Float16, Float32, Float64}
const _ConstantNumber = Union{_ConstantReal, Rational{<:_ConstantReal},
    Complex{<:_ConstantReal}, Complex{<:Rational{<:_ConstantReal}}, Irrational{:π},
    Irrational{:ℯ}, Irrational{:γ}, Irrational{:φ}, Irrational{:catalan}}

# Whether every scale in a term of type `T` is a `_ConstantNumber`, walking its operator
# fields and tuples of them; a grid-function scale, or a field of abstract type, is not.
Base.@nospecializeinfer Base.@assume_effects :foldable function _constant_scales(
        @nospecialize(T))
    T isa DataType || return false
    T <: GridFunctionScale && return false
    T <: OperatorScale && !(fieldtype(T, :scalar) <: _ConstantNumber) && return false
    for F in fieldtypes(T)
        (F <: LazyOp || F <: Tuple) && !_constant_scales(F) && return false
    end
    return true
end

# Whether a walk with a sink of type `S` over a term of type `T` on a leaf of type `P` is
# factored. Types, not values, and one compiled instance for every walk: each answer folds
# where the walk is compiled.
Base.@nospecializeinfer Base.@assume_effects :foldable function _factored_walk(
        @nospecialize(S), @nospecialize(T), @nospecialize(P))
    S <: Union{_CoordSink, ReplaySink, _PairReplaySink} || return false
    isconcretetype(P) || return false
    return !_may_restrict(T) && _factored_type(T) && _interp_free_type(T)
end

# The products of a factored term of type `T`, read at generation time: each as the
# expression reaching it from `path` and the expressions reaching the scales above it,
# innermost first, a sum's summands left to right as `_summands` flattens them.
function _factored_products!(acc::Vector{Any}, @nospecialize(T), path, scales::Vector{Any})
    if T <: _Scale
        _factored_products!(
            acc, fieldtype(T, :inner_op), :($path.inner_op), Any[path, scales...])
    elseif T <: OperatorAdd
        _factored_products!(acc, fieldtype(T, :left_op), :($path.left_op), scales)
        _factored_products!(acc, fieldtype(T, :right_op), :($path.right_op), scales)
    else
        push!(acc, (path, scales))
    end
    return acc
end

# One point's entries of a factored term from base slot `slot`, answering the next slot:
# each product in turn, under the values its scales take at the point. Generated, so a term
# is one compiled body whatever its depth: a method recursing down the tree would meet
# itself at a deeper type at every scale, which inference widens.
#
# Each product first makes its absent-read check (`_check_product_reads`, a no-op off a
# ghost space), except in a value replay of a term of constant scales
# (`_replays_unchecked`).
@generated function _factored_point!(
        sink, term, sp, I, markers, lin_indices, lin_idx::Int, row_offset::Int,
        col_offset::Int, slot::Int, g::Val
)
    body = Expr(:block, Expr(:meta, :inline), Expr(:meta, :propagate_inbounds))
    # Decided in the body, where it folds: the generator may run before the sinks exist.
    push!(body.args, :(check = !_replays_unchecked(typeof(sink), typeof(term))))
    for (p, scales) in _factored_products!(Any[], term, :term, Any[])
        push!(body.args, :(check && _check_product_reads($p, sp, I, lin_idx)))
        values = Expr(:tuple, (:(_scale_value($sc, lin_idx)) for sc in scales)...)
        push!(body.args,
            :(slot = _factored_product!(sink, $p, $values, sp, I, markers, lin_indices,
                lin_idx, row_offset, col_offset, slot, g)))
    end
    push!(body.args, :(return slot))
    return body
end

Base.@propagate_inbounds function _factored_product!(
        sink, op::BilinearProduct{D, InnerType}, scales::Tuple, sp, I, markers,
        lin_indices, lin_idx::Int, row_offset::Int, col_offset::Int, slot::Int, g::Val
) where {D, InnerType}
    vol = compute_weight(op.inner, sp, I, lin_idx)
    left = local_stencil(op.left_op, sp, I, markers, lin_idx)
    if _same_operator_shape(op.left_op, op.right_op, _SameStencil())
        _loops_symmetric(left) && return _product_entries_walk(
            sink, left, left, vol, scales, lin_indices, I, row_offset, col_offset, slot, g)
        return _stencil_entries(sink, multiply_stencils_bilinear_symmetric(left, vol),
            scales, lin_indices, I, row_offset, col_offset, slot, g)
    end
    right = local_stencil(op.right_op, sp, I, markers, lin_idx)
    _uniform_weights(left) && _uniform_weights(right) &&
        return _product_entries_walk(
            sink, left, right, vol, scales, lin_indices, I, row_offset, col_offset, slot, g)
    return _stencil_entries(sink, multiply_stencils_bilinear(left, right, vol), scales,
        lin_indices, I, row_offset, col_offset, slot, g)
end

# The double loop over two factors, unrolled in the interior core below the cap
# (`_unrolls_product`, #874).
Base.@propagate_inbounds function _product_entries_walk(
        sink, left, right, vol, scales::Tuple, lin_indices, I, row_offset::Int,
        col_offset::Int, slot::Int, g::Val
)
    g isa Val{false} && _unrolls_product(left, right) && return _product_entries_unrolled(
        sink, left, right, vol, scales, lin_indices, I, row_offset, col_offset, slot)
    return _product_entries(
        sink, left, right, vol, scales, lin_indices, I, row_offset, col_offset, slot, g)
end

# Whether a symmetric product walks its factor in the double loop. It forms all `N²`
# weights where `multiply_stencils_bilinear_symmetric` forms `N(N + 1)/2` and stores them,
# which for a short factor is the cheaper of the two: warm `assemble!` of the 3D vector
# Laplacian on 31x30x29 points, two-entry factors, 1.735 ms looped against 1.672 ms through
# the symmetric stencil (#765). Elasticity's four- and eight-entry factors win looped: 71 ms
# with both looped, 83 ms with the four-entry ones through the symmetric stencil. The
# length is in the type, so the choice folds.
@inline _loops_symmetric(stencil::Tuple) = length(stencil) >= _MIN_LOOPED_FACTOR &&
                                           _uniform_weights(stencil)
const _MIN_LOOPED_FACTOR = 3

# Whether a factor's weights share one bits type. Mixed ones (an `Int` beside a `Float64`)
# would be indexed by a loop variable in `_product_entries` and boxed at every point, and
# a `BigFloat` is not bits, so such a product is built as `local_stencil` builds it, its
# weights multiplied by `vol` into one type first, and walked entry by entry
# (`_stencil_entries`). Decided by the type.
@inline function _uniform_weights(stencil::Tuple)
    T = eltype(typeof(entry_weights(stencil)))
    return isconcretetype(T) && isbitstype(T)
end

# A stencil's entries under `scales` (`()` for none), answering the next slot. Every bilinear
# entry visit goes through here: guarded (`Val(true)`) a surviving entry advances `slot` on
# `_step_entry!`'s answer; unguarded (`Val(false)`, the interior core) every entry survives
# and `slot` advances unconditionally, as `_step_entry_unguarded!` has no answer to give.
# Two instances rather than a branch per entry, which would reintroduce exactly the
# per-entry branch peeling exists to remove.
#
# The offsets and the weights are read from two separate containers ([`entry_offsets`](@ref)
# /[`entry_weights`](@ref), ast/common.jl) rather than from the stencil's own mixed
# `Int`/`Float64` tuples. That is what lets `Enzyme` differentiate assembly with respect to
# an operator's own coefficient (gpena/Bramble.jl#249): this function reads both halves of
# every entry and is inlined into `_visit_guarded_region!` rather than into whatever closure
# is being differentiated, which is exactly the combination Enzyme's type analysis cannot
# handle on the entries as they come out of `local_stencil`.
#
# The loop indexes by `k`, where the value-sink branch used to iterate the stencil tuple
# directly: indexing a *heterogeneous* tuple by a loop variable cost 8% on the stiffness
# replay and 17% on the mass one (measured, gpena/Bramble.jl#50), because it defeats the
# unrolling direct iteration gets. `entry_offsets`/`entry_weights` are homogeneous, which is
# what makes indexing them affordable -- re-measured on the same replay benchmarks, not
# assumed.
Base.@propagate_inbounds function _stencil_entries(
        sink, stencil, scales::Tuple, lin_indices, I, row_offset::Int, col_offset::Int,
        slot::Int, ::Val{G}
) where {G}
    offs = entry_offsets(stencil)
    wts = entry_weights(stencil)
    for k in eachindex(wts)
        off_u, off_v = offs[k]
        w = _apply_scales(wts[k], scales)
        if G
            _step_entry!(
                sink, lin_indices, I, off_u, off_v, w, row_offset, col_offset, slot
            ) && (slot += 1)
        else
            _step_entry_unguarded!(
                sink, lin_indices, I, off_u, off_v, w, row_offset, col_offset, slot
            )
            slot += 1
        end
    end
    return slot
end

@inline _apply_scales(w, ::Tuple{}) = w
@inline _apply_scales(w, scales::Tuple) = _apply_scales(w * first(scales), Base.tail(scales))

# The double loop over two factor stencils, guarded (`Val(true)`) or not
# (`Val(false)`), as `_stencil_entries`. Offsets and weights read apart, for Enzyme's sake
# as there. A guarded entry survives when its column and its row both land
# (`_step_entry!`); a sink that reads no coordinates asks each factor entry once, a left
# one per row of the loop and the right ones before it, not both per entry.
Base.@propagate_inbounds function _product_entries(
        sink, left, right, vol, scales::Tuple, lin_indices, I, row_offset::Int,
        col_offset::Int, slot::Int, ::Val{G}
) where {G}
    loffs = entry_offsets(left)
    lwts = entry_weights(left)
    roffs = entry_offsets(right)
    rwts = entry_weights(right)
    if G && !_sink_needs_coordinates(sink)
        rows_in = _each_entry(o -> _test_inbounds(lin_indices, I, o[1]), roffs)
        for i in eachindex(lwts)
            _trial_inbounds(lin_indices, I, loffs[i][1]) || continue
            wl = lwts[i]
            for j in eachindex(rwts)
                rows_in[j] || continue
                _sink_entry!(sink, 0, 0, _apply_scales(wl * rwts[j] * vol, scales), slot)
                slot += 1
            end
        end
        return slot
    end
    for i in eachindex(lwts)
        off_u = loffs[i][1]
        wl = lwts[i]
        for j in eachindex(rwts)
            off_v = roffs[j][1]
            w = _apply_scales(wl * rwts[j] * vol, scales)
            if G
                _step_entry!(
                    sink, lin_indices, I, off_u, off_v, w, row_offset, col_offset, slot
                ) && (slot += 1)
            else
                _step_entry_unguarded!(
                    sink, lin_indices, I, off_u, off_v, w, row_offset, col_offset, slot
                )
                slot += 1
            end
        end
    end
    return slot
end

# Whether an interior product of factors `left` and `right` walks unrolled
# (`_product_entries_unrolled`): at most `_MAX_UNROLLED_PRODUCT` entries, so the 3D
# elasticity blocks (8 x 8) do, while Δₕ² on both sides (36 x 36, 1296 entries) keeps the
# loop, as unrolling it would multiply the compiled body by its entry count (#874). The
# lengths are in the types, so the choice folds.
@inline _unrolls_product(left::Tuple, right::Tuple) = length(left) * length(right) <=
                                                     _MAX_UNROLLED_PRODUCT
const _MAX_UNROLLED_PRODUCT = 64

# `_product_entries` unguarded, its double loop unrolled (#874): entry `k` is left entry `i`
# times right entry `j`, left-major, at slot `slot + k - 1`, under the same arithmetic, so
# the matrix keeps its bits. One `ntuple` over the `N₁N₂` entries, which Base expands in a
# single method; a fold threading the slot through recursion compiled about 180 more
# instances on the elasticity assemble (compile_scaling.jl). The guarded shell keeps the
# loop: there a dropped entry holds the slot back, so the slots are not known up front.
# The core already guarantees every entry lands, so the unguarded step runs `@inbounds`.
Base.@propagate_inbounds function _product_entries_unrolled(
        sink, left, right, vol, scales::Tuple, lin_indices, I, row_offset::Int,
        col_offset::Int, slot::Int
)
    loffs = entry_offsets(left)
    lwts = entry_weights(left)
    roffs = entry_offsets(right)
    rwts = entry_weights(right)
    n = length(rwts)
    ntuple(Val(length(lwts) * n)) do k
        i, j = divrem(k - 1, n) .+ 1
        w = _apply_scales(lwts[i] * rwts[j] * vol, scales)
        @inbounds _step_entry_unguarded!(sink, lin_indices, I, loffs[i][1], roffs[j][1], w,
            row_offset, col_offset, slot + k - 1)
    end
    return slot + length(lwts) * n
end

# --- interior/boundary geometry (gpena/Bramble.jl#160) ----------------------------- #
#
# Guarding every point alike, with a `checkbounds` and a `_trial_column` lookup per entry,
# is wasted work: on a 200x200 grid 98% of points (every one at least
# `_stencil_margin(term)` cells from every face) can never fail either guard. The checks
# thrash the branch predictor and stop LLVM from unrolling the inner accumulation, for a
# test whose answer is "yes" almost everywhere it runs.
#
# The remedy is geometric, not a per-point shortcut: split `indices(Ωₕ)` into a rectangular
# interior box, `margin` cells in from every face, where every offset the term can produce is
# statically guaranteed in bounds, and a boundary shell outside it, where the guarded path
# runs. `margin` is `_stencil_margin(term)` (`stencil_pattern.jl`), the widest offset the
# term's whole AST can reach (a marked function aside, whose margin is its function's), with
# trial and test sides combined. It is not a hardcoded 1: a nested difference or a
# multi-cell `Shift` reaches further than a single tap, and treating a 1-cell rim as always
# safe for those would silently corrupt the boundary rows instead of merely running slower.
#
# The shell is walked as `2D` axis-aligned slabs, one per `(dimension, low/high face)` pair.
# Slab `2d-1`/`2d` covers dimension `d`'s low/high margin, at the box's full extent in every
# dimension not yet peeled and the box's own interior range in every dimension an
# earlier-numbered slab already claimed. That is what keeps a corner from being visited
# twice: dimension 1's slabs claim the corner outright, dimension 2's slabs skip the range
# dimension 1 already spoke for, and so on -- together with the interior box, the slabs cover
# `indices(Ωₕ)` exactly once.
#
# Peeling only happens when it is geometrically sound: `_peelable` requires every axis to be
# at least `2 * margin` points wide, or a term's own margin could make its low and high rim
# overlap (a 3-point axis with a margin-2 term has no way to keep them apart) and a shared
# point would be scattered into twice. A term or grid that fails this takes the one guarded
# loop over the whole grid, which is correct at every size and only slower.

@inline _interior_range(r::AbstractUnitRange{Int}, margin::Int) = (first(r) + margin):(last(r) - margin)
# A margin per face, `(low, high)` (`_face_margins`), today the term's one margin on every
# face: the facet rule widens none (#902). The `Int` forms are the one margin on every face.
@inline _interior_range(r::AbstractUnitRange{Int}, m::NTuple{2, Int}) = (first(r) + m[1]):(last(r) - m[2])
@inline _interior_box(ax::NTuple{D, AbstractUnitRange{Int}}, margin::Int) where {D} = CartesianIndices(
    map(r -> _interior_range(r, margin), ax))
@inline _interior_box(ax::NTuple{D, AbstractUnitRange{Int}}, M::NTuple{D, NTuple{2, Int}}) where {D} = CartesianIndices(
    map(_interior_range, ax, M))
@inline _low_rim(r::AbstractUnitRange{Int}, margin::Int) = first(r):(first(r) + margin - 1)
@inline _high_rim(r::AbstractUnitRange{Int}, margin::Int) = (last(r) - margin + 1):last(r)
# The unrestricted case in `_boundary_shell_slabs` below, normalized to the same
# `UnitRange{Int}` the three range-builders above already return: `ax[k]` on its own is
# whatever concrete range type the mesh's `CartesianIndices` axes happen to carry (typically
# `Base.OneTo{Int}`), and mixing that with `UnitRange{Int}` across an `ntuple`'s branches
# makes the tuple's element type a `Union` -- which is exactly what made the first version of
# this function allocate 672 B per call instead of 0.
@inline _full_range(r::AbstractUnitRange{Int}) = first(r):last(r)

@inline _peelable(ax::NTuple{D, AbstractUnitRange{Int}}, margin::Int) where {D} = all(r -> 2 * margin <= length(r), ax)
@inline _peelable(ax::NTuple{D, AbstractUnitRange{Int}}, M::NTuple{D, NTuple{2, Int}}) where {D} = all(
    map((r, m) -> m[1] + m[2] <= length(r), ax, M))

# The `2D` non-overlapping slabs partitioning `indices(Ωₕ)`'s rim, described above. `Val(2D)`
# and the inner `Val(D)` are both resolved from `term`/`sp`'s own type parameters, so both
# `ntuple`s unroll at compile time -- no closure captures a runtime dimension count the way
# `_vectorial_expr`'s comment (`operators/stencil.jl`) warns a `Val(i)` built
# from a loop variable would.
@inline _boundary_shell_slabs(ax::NTuple{D, AbstractUnitRange{Int}}, margin::Int) where {D} = _boundary_shell_slabs(
    ax, ntuple(_ -> (margin, margin), Val(D)))
@inline function _boundary_shell_slabs(
        ax::NTuple{D, AbstractUnitRange{Int}}, M::NTuple{D, NTuple{2, Int}}
) where {D}
    return ntuple(Val(2D)) do s
        d = (s + 1) >>> 1
        ranges = ntuple(Val(D)) do k
            if k < d
                _interior_range(ax[k], M[k])
            elseif k > d
                _full_range(ax[k])
            else
                isodd(s) ? _low_rim(ax[k], M[k][1]) : _high_rim(ax[k], M[k][2])
            end
        end
        CartesianIndices(ranges)
    end
end

# One point's stencil, guarded -- shared by the whole-grid fallback, every boundary slab and
# the coordinate walk's interior box. `@noinline`, and every region passed as the same
# `CartesianIndices` of `UnitRange{Int}`s, so all of them and every sink pairing that shares
# this `(sink, term)` compile one copy of the term's stencil between them; the call happens
# once per region, never per point.
@noinline function _visit_guarded_region!(
        sink::SINK,
        term::TERM,
        sp,
        mesh_markers,
        lin_indices,
        region,
        row_offset::Int,
        col_offset::Int
) where {SINK, TERM}
    if _factored_walk(typeof(sink), typeof(term), typeof(sp))
        @inbounds for I in region
            lin_idx = lin_indices[I]
            slot = _sink_point!(sink, lin_idx, I)
            _factored_point!(
                sink, term, sp, I, mesh_markers, lin_indices, lin_idx, row_offset,
                col_offset, slot, Val(true)
            )
        end
        return nothing
    end
    @inbounds for I in region
        lin_idx = lin_indices[I]
        stencil = local_stencil(term, sp, I, mesh_markers, lin_idx)
        slot = _sink_point!(sink, lin_idx, I)
        _stencil_entries(
            sink, stencil, (), lin_indices, I, row_offset, col_offset, slot, Val(true)
        )
    end
    return nothing
end

# One point's stencil, unguarded -- the interior core, safe only where `_peelable` held.
@inline function _visit_interior!(
        sink::SINK,
        term::TERM,
        sp,
        mesh_markers,
        lin_indices,
        interior,
        row_offset::Int,
        col_offset::Int
) where {SINK, TERM}
    if _factored_walk(typeof(sink), typeof(term), typeof(sp))
        @inbounds for I in interior
            lin_idx = lin_indices[I]
            slot = _sink_point!(sink, lin_idx, I)
            _factored_point!(
                sink, term, sp, I, mesh_markers, lin_indices, lin_idx, row_offset,
                col_offset, slot, Val(false)
            )
        end
        return nothing
    end
    @inbounds for I in interior
        lin_idx = lin_indices[I]
        stencil = local_stencil(term, sp, I, mesh_markers, lin_idx)
        slot = _sink_point!(sink, lin_idx, I)
        _stencil_entries(
            sink, stencil, (), lin_indices, I, row_offset, col_offset, slot, Val(false)
        )
    end
    return nothing
end

"""
    visit_bilinear_stencil(sink, term, sp, row_offset::Int, col_offset::Int) -> sink

Walk every grid point of `sp`, evaluate `term`'s local stencil there, and hand each entry
that lands inside the matrix to a sink.

The walk that five separate sweeps used to re-derive: mesh, markers, linear indices, the
loop over grid points, the stencil evaluation, and the decision of where each entry lands
([`_step_entry!`](@ref)). A sink supplies only what to do with an entry, so the pattern
passes and the value passes share one traversal instead of agreeing by coincidence.

The fifth argument handed to `local_stencil` is the *leaf's* linear index. A term routed to
the wrong leaf reads the wrong `SourceVector` without complaint, which is why the index is
derived here rather than by each caller.

Splits into an interior core and a boundary shell when the margins of
[`_face_margins`](@ref) and the grid size allow it (see the comment above `_peelable`), so
most points skip the bounds guard entirely; every point still gets exactly one visit either
way, so a sink sees the same set of entries regardless of which path ran, in a possibly
different order. The one exception is a term under the facet rule: the core walks it
unmarked (`_interior_term`), without the zero-weight entries of the marked
function's extra stencil parts. The same values land, and the recording
(`_coord_walk!`) and every replay split the same way, so their entries still agree.
[`ReplaySink`](@ref) is unaffected by that: it addresses each point by its own linear
index, not by visit order (see its docstring).

For the recording and replay sinks a product term is walked factor by factor, never built
into its product stencil (`_factored_walk`): the same entries, in the same order and to
the bit, handed to the sink as they are formed.

# Arguments
- `sink`: What to do per entry. The sinks are
  `_CoordSink` (pattern and positions), [`ReplaySink`](@ref), `_PairReplaySink` and
  [`DiagonalReplaySink`](@ref) (values); the
  contract is in [`_sink_entry!`](@ref) and [`_sink_point!`](@ref).
- `term`: The AST node whose stencil is evaluated at each point.
- `sp`: The test leaf. Its grid is walked, and the stencil sees its markers.
- `row_offset`, `col_offset`: The block's origin in the assembled matrix, `0` for a scalar
  space.

# Returns
- `sink` itself, so a caller can read what it collected.

See also: [`allocate_system_matrix`](@ref), [`_scatter_position`](@ref).
"""
@inline visit_bilinear_stencil(sink, term, sp, row_offset::Int, col_offset::Int) = _visit_stencil!(
    sink, sink, term, sp, row_offset, col_offset)

# The space the walk reads: a ghost space around its mesh's walk state (`_walk_mesh`), whose
# padded mesh is a field and not the version check `_padded(::GhostMesh)` makes at each tap
# (#876), built after `weights(sp)` brings the weights up to date. Any other space is its
# own.
@inline _walk_space(sp) = sp
@inline function _walk_space(sp::ScalarGridSpace{D, T, VT, <:GhostMesh}) where {D, T, VT}
    s = _walk_mesh(mesh(sp))
    return ScalarGridSpace{D, T, VT, typeof(s)}(s, sp.weights)
end

# The space a walk of a term of type `T` reads: its walk space, whatever `T`. A component
# leaf (`u(i)`) reads it too: its taps relabel inline, as a scalar leaf's do (#995). `T` is
# not specialized on, so the method infers once per space, not once per term type (21
# instances of the 3D elasticity's first `assemble`, #855).
Base.@nospecializeinfer @inline _walk_space(sp, @nospecialize(T::Type)) = _walk_space(sp)

# The walk itself, which the replay calls directly, with one sink for the interior core and
# one for the boundary shell: one method instance per (sink, term) where
# `visit_bilinear_stencil` above, calling it, compiled two. The recording walks through it
# too (`_coord_walk!`). A cut leaf (`_RowRestricted`) walks the same regions, each cut into
# the walk's pieces by `_visit_pieces!`. A whole leaf's region goes to its visit in one
# call, written out at each site, since a helper would add one method instance per (sink,
# term) to the first `assemble`.
# This one body replaced four copies (plain and cut, replay and recording; #1042). Results
# stayed bitwise. The merge costs 23 instances at the first `assemble` of 3D elasticity
# (2753 to 2776, bound 2800 in test/form/compile_assembly.jl); a separate region-walk
# helper had cost 105 (2858). In a six-launch A/B at 4 threads, 31 of 36 rows fell inside
# the old code's spread. Of the five outside, three were faster; a `CpuPolyester` replay
# was 0.3% slower and the ghost space's first `CpuThreaded` `assemble` (compile included)
# 1.5% slower (docs/notes/simplification-v4.4.0-part3.md, S5.7).
@inline function _visit_stencil!(
        interior_sink::SINK1,
        boundary_sink::SINK2,
        term::TERM,
        rsp,
        row_offset::Int,
        col_offset::Int
) where {SINK1, SINK2, TERM}
    sp = _unwalk(rsp)
    pts = _walk_points(rsp)
    Ωₕ = mesh(sp)
    # `_bind_walk(term, sp)`, its mesh method reached only by a term that may restrict:
    # a term type fewer to compile it for (`_may_restrict`).
    weights(sp)
    bound, mesh_markers = _may_restrict(typeof(term)) ? _bind_walk(term, mesh(sp)) :
                          (term, nothing)
    wsp = _read_space(boundary_sink, sp, TERM)
    grid_inds = indices(Ωₕ)
    lin_indices = LinearIndices(grid_inds)
    ax = axes(grid_inds)
    # Per-face margins only for a term with a mark: an unmarked one keeps the one margin
    # and walks itself inside, compiling none of the facet machinery (`_has_marks`, #763).
    margins = _has_marks(TERM) ? _face_margins(term, ax) : _stencil_margin(term)

    # `@inbounds` here (and inside `_visit_guarded_region!`/`_visit_interior!`) is what the
    # hand-written sweeps had wrapping their whole nested loop. It does not cross a function
    # call on its own, so `_stencil_entries`, `_step_entry!` and
    # `_trial_column` are `Base.@propagate_inbounds` to inherit it -- without that, the bounds
    # checks come back and the replay path costs 8-17% more.
    if _peelable(ax, margins)
        interior = _interior_box(ax, margins)
        visit = _interior_visit(interior_sink)
        # The term unmarked inside, which `margins` keeps off every marked ghost (#813).
        inner = _has_marks(TERM) ? _interior_term(bound) : bound
        pts === nothing ?
        visit(interior_sink, inner, wsp, mesh_markers, lin_indices, interior, row_offset,
            col_offset) :
        _visit_pieces!(visit, interior_sink, inner, wsp, mesh_markers, lin_indices,
            interior, pts, row_offset, col_offset)
        @inbounds for slab in _boundary_shell_slabs(ax, margins)
            pts === nothing ?
            _visit_guarded_region!(boundary_sink, bound, wsp, mesh_markers, lin_indices, slab,
                row_offset, col_offset) :
            _visit_pieces!(_visit_guarded_region!, boundary_sink, bound, wsp, mesh_markers,
                lin_indices, slab, pts, row_offset, col_offset)
        end
    else
        whole = CartesianIndices(map(_full_range, ax))
        pts === nothing ?
        _visit_guarded_region!(boundary_sink, bound, wsp, mesh_markers, lin_indices, whole,
            row_offset, col_offset) :
        _visit_pieces!(_visit_guarded_region!, boundary_sink, bound, wsp, mesh_markers,
            lin_indices, whole, pts, row_offset, col_offset)
    end
    return boundary_sink
end

# The interior core's walk, unguarded, and the space the walk reads (`_walk_space`), for
# every sink but the recording's (`_CoordSink`, bilinear_pattern.jl). Not specialized on the
# term type, as `_walk_space` is not (#855).
@inline _interior_visit(_) = _visit_interior!
Base.@nospecializeinfer @inline _read_space(_, sp, @nospecialize(T::Type)) = _walk_space(
    sp, T)
