# form_lowering.jl

# Source lowering and restricted source typing (#639), moved out of `linear.jl`. Retained
# code calls it at run time only.

# Two node types `_lower_sources` (ast/common.jl) needs its own method for, defined here
# rather than alongside the rest of the family there because both are included after
# common.jl -- a type named in a method *signature* has to already exist (bramble-performance
# skill, "include-order rule"), unlike a name used only in a body.

# `LinearProduct`'s left side is always a source (`_is_source_only`), its right side never
# is, so only the left needs lowering.
function _lower_sources(op::LinearProduct{D, W}, space) where {D, W}
    left = _lower_sources(op.left_op, space)
    return left === op.left_op ? op :
           LinearProduct{D, W}(op.inner, left, op.right_op)
end

function _lower_sources(op::ShiftNode{D, Dim}, space) where {D, Dim}
    inner = _lower_sources(op.inner_op, space)
    return inner === op.inner_op ? op : ShiftNode{D, Dim, typeof(inner)}(op.shift_amount, inner)
end

# Every other one-operand node (scales, differences, averages, jumps) lowers its operand,
# as `_lower_scalars` does: the node reads its operand at the same points either way.
_lower_sources(op::UnaryWrapper, space) = _rewrap_inner(op, _lower_sources(op.inner_op, space))

# Two exceptions. A restricted source is called only at the points its region reaches, on
# every assembly (`_typed_restrictions`, below): it may be undefined outside the region, and
# `markers!` can move the region after `form`, so sampling it once here would break both.
# An interpolation node keeps its operand as built.
_lower_sources(op::RegionRestriction, space) = op
_lower_sources(op::InterpolationNode, space) = op

# --- Eager source lowering across a CompositeGridSpace's leaves --- #
#
# A non-composite space has exactly one leaf -- itself -- so `_lower_sources` (ast/common.jl,
# and the methods above) runs directly against `Wₕ`, unambiguous. A composite space's terms
# follow the routing rule the assembly walks use (`_routed_target`, below): a term naming one
# component lowers against that leaf's own space; a term naming none goes to *every* leaf,
# which may have different meshes, so there is no single space to sample against and lowering
# is skipped for it -- the same `SourceFunction` it already was, evaluated fresh per leaf at
# assembly time.
# Missing this optimisation for that one shape is the safe choice: sampling against the wrong
# leaf's mesh would silently assemble the wrong numbers, not merely run slower. A component
# outside the space throws here, at `form`, through `_routed_target`'s check; returning the
# term unchanged for it made the result a Union and deferred the error to assembly.
# On a non-composite space a term can still name a component, by re-indexing its one leaf
# (`v(1)(2)`, ast/component.jl), and nothing downstream reads it, so it is checked against
# the space's one component here too (gpena/Bramble.jl#638).
function _lower_sources_for_space(ast, Wₕ)
    _check_scalar_components(ast, test_component_or_nothing, "test")
    return _lower_term(ast, Wₕ)
end

# Each term's component on one side, read by `side_component`, against the one component a
# non-composite space has. `bilinear.jl`'s `form` runs it for a non-composite side, too.
function _check_scalar_components(op::OperatorAdd, side_component::F, side) where {F}
    _check_scalar_components(op.left_op, side_component, side)
    _check_scalar_components(op.right_op, side_component, side)
    return nothing
end

_check_scalar_components(term, side_component::F, side) where {F} = _check_component(
    side_component(term), 1, side)

function _lower_sources_for_space(ast, Wₕ::CompositeGridSpace)
    return _lower_sources_over_leaves(ast, leaf_spaces_offsets(Wₕ))
end

function _lower_sources_over_leaves(op::OperatorAdd, leaves)
    left = _lower_sources_over_leaves(op.left_op, leaves)
    right = _lower_sources_over_leaves(op.right_op, leaves)
    return left === op.left_op && right === op.right_op ? op : OperatorAdd(left, right)
end

function _lower_sources_over_leaves(term::TERM, leaves) where {TERM}
    target = _routed_target(term, length(leaves))
    target === nothing && return term
    return _at_leaf(leaf -> _lower_term(term, first(leaf)), leaves, target)
end

# A term's sources lowered against the leaf `sp` it assembles on, then its restricted
# sources typed against the same leaf. Host spaces only: the probe reads a point and a
# source value one at a time, a scalar read a device array refuses.
_lower_term(term, sp) = _typed_restrictions(
    locality(backend(sp)), _lower_sources(term, sp), sp)
function _typed_restrictions(::HostLocality, op, sp)
    _any_restriction(op) || return op
    return _typed_restrictions(op, sp, trues(length(indices(mesh(sp)))))
end
_typed_restrictions(::DeviceLocality, op, sp) = op

# Whether `_typed_restrictions` below would reach a `RegionRestriction`: without one, `form`
# allocates no point mask (the `form (linear, 2D)` allocation bound in benchmark/).
@inline _any_restriction(::RegionRestriction) = true
@inline _any_restriction(op::OperatorAdd) = _any_restriction(op.left_op) ||
                                            _any_restriction(op.right_op)
@inline _any_restriction(op::LinearProduct) = _any_restriction(op.left_op)
@inline _any_restriction(op::UnaryWrapper) = _any_restriction(op.inner_op)
@inline _any_restriction(::Any) = false

# --- A restricted source keeps one stencil type (gpena/Bramble.jl#639) --- #
#
# Outside its region a `RegionRestriction` answers `()` and inside it its operand's stencil,
# so a restricted source's `local_stencil` infers a `Union` of the two, and every node above
# it inherits it. Here, once, at `form`, each restriction of a source-only operand
# (`_is_source_only`) is evaluated at one point of its region, on the space it assembles on,
# and stores a zero stencil of what it found there (`_zero_entries`): outside the region it
# answers that instead of `()` (`_outside_stencil`, operators/region_restriction.jl), so its
# stencil has one length and one type at every point. No inference is run on the source.
# The type is decided by `form`, not per walk, so a walk's bound term has one type whatever
# the regions hold when it runs; region membership itself is still read live, per walk.
#
# The source is called only at a point where an assembly calls it anyway: `reach` marks the
# points (linear indices) at which the walk evaluates the node, narrowed by every enclosing
# restriction and moved by every enclosing `ShiftNode`, so a source undefined outside its
# region, or outside an enclosing one, is never called there. No such point (an empty
# region, a label the mesh lacks yet) leaves the node as it was, answering `()`. The source
# itself is not sampled: it is called again at every point of its region on every assembly.
# Nested restrictions are typed inner first, so an outer probe outside an inner region reads
# the inner zero stencil.
_typed_restrictions(op, sp, reach) = op

function _typed_restrictions(op::UnaryWrapper, sp, reach)
    return _rewrap_inner(op, _typed_restrictions(op.inner_op, sp, reach))
end

# A shift evaluates its operand at `I + shift` for each `I` it is evaluated at.
function _typed_restrictions(op::ShiftNode{D, Dim}, sp, reach) where {D, Dim}
    step = _stencil_step(Val(Dim), Val(D)) * op.shift_amount
    moved = _shift_reach(CartesianIndices(indices(mesh(sp))), step, reach)
    return _rewrap_inner(op, _typed_restrictions(op.inner_op, sp, moved))
end

@noinline function _shift_reach(cart::CartesianIndices, step::CartesianIndex, reach::BitVector)
    lin_of = LinearIndices(cart)
    moved = falses(length(reach))
    for lin in findall(reach)
        J = cart[lin] + step
        checkbounds(Bool, lin_of, J) && (moved[lin_of[J]] = true)
    end
    return moved
end

function _typed_restrictions(op::OperatorAdd{D}, sp, reach) where {D}
    left = _typed_restrictions(op.left_op, sp, reach)
    right = _typed_restrictions(op.right_op, sp, reach)
    return left === op.left_op && right === op.right_op ? op :
           OperatorAdd{D, typeof(left), typeof(right)}(left, right)
end

function _typed_restrictions(op::LinearProduct{D, W}, sp, reach) where {D, W}
    left = _typed_restrictions(op.left_op, sp, reach)
    return left === op.left_op ? op :
           LinearProduct{D, W}(op.inner, left, op.right_op)
end

function _typed_restrictions(op::RegionRestriction, sp, reach)
    Ωₕ = mesh(sp)
    inside = _probe_reach(_marker_words(Ωₕ), _probe_ids(op.region, Ωₕ), reach)
    inner = _typed_restrictions(op.inner_op, sp, inside)
    _is_source_only(inner) || return _rebuild_restriction(op, op.region, inner)
    lin = findfirst(inside)
    lin === nothing && return _rebuild_restriction(op, op.region, inner)
    I = CartesianIndices(indices(Ωₕ))[lin]
    bound, mk = _bind_walk(inner, Ωₕ)
    z = _zero_entries(local_stencil(bound, sp, I, mk, lin))
    return RegionRestriction{_dim(op), typeof(op.region), typeof(inner), typeof(z)}(
        op.region, inner, z)
end

# The points of `reach` inside the region: out of line, typed by the region and the word
# matrix only, so a new source does not compile it again.
@noinline function _probe_reach(words::AbstractMatrix{UInt64}, ids, reach::BitVector)
    inside = falses(length(reach))
    for lin in findall(reach)
        _in_probe_region(words, ids, lin) && (inside[lin] = true)
    end
    return inside
end

@inline _dim(::LazyOp{D}) where {D} = D

# The zero of every coefficient, offsets kept: `zero` rather than a `false` scale, so the
# zero is `+0.0` whatever the sign of the probed value.
# `_each_entry` rather than `map`, which boxes past 32 entries.
@inline _zero_entries(s::Tuple) = _each_entry(t -> (Base.front(t)..., zero(t[end])), s)

# A label's column in the word matrix, or 0 for a label the mesh lacks: the walk reports
# that one (`_validate_term_markers`), not `form`.
@inline _probe_ids(label::Symbol, Ωₕ) = get(_marker_ids(Ωₕ), label, 0)
@inline _probe_ids(labels::NTuple{N, Symbol}, Ωₕ) where {N} = map(l -> _probe_ids(l, Ωₕ), labels)

# Whether point `lin` is in the region; a label the mesh lacks (id 0) marks no point.
@inline _in_probe_region(words, id::Int, lin::Int) = id != 0 && _is_marked(words, id, lin)
@inline _in_probe_region(words, ids::Tuple, lin::Int) = any(id -> _in_probe_region(words, id, lin), ids)
