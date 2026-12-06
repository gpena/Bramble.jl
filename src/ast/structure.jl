# structure.jl

# What the AST passes share about the nodes that wrap one operand: the union that names them,
# the queries that answer through the operand, and the rebuild around a new one. It follows
# `operators/interpolation.jl`, whose `InterpolationNode` the union names, and precedes the
# passes (component.jl, stencil_pattern.jl, simplifier.jl) and the assembly files that read it.

# The trial function of a mixed difference on a composite constrained as a whole, read at a
# ghost of a facet of `facets` (`facets[d][s]`, `s` 1 the minimum) by extrapolation from
# the nodes inward: the facet rule (below the corner rule), which `form` builds
# (ghost_composite.jl).
struct _FacetExtrapolated{D, OpType <: LazyOp{D}} <: LazyOp{D}
    inner_op::OpType
    facets::NTuple{D, NTuple{2, Bool}}
end

"""
    UnaryWrapper{D}

The AST nodes that wrap exactly one operand in an `inner_op` field.

Fourteen node types, and the reason they are worth naming together: a query about a term
usually has the same answer for a wrapper as for the operand inside it, so each such query
used to be registered against all fourteen by hand -- one line apiece, per query
(gpena/Bramble.jl#52). A query that forgot one inherited a fallback instead, and every
fallback in this family is a plausible wrong answer rather than an error:
`test_component_or_nothing` answering `nothing` sends a term to every block.

Written as a union of concrete types rather than reached through a generic child accessor,
deliberately. Dispatch resolves it at compile time and each method still reads `op.inner_op`
directly, so nothing on the assembly path pays for the generality.

Products and sums are not members. `BilinearProduct` and `LinearProduct` hold two operands
with different roles -- trial on the left, test on the right -- so a query about the test
component reads `right_op` alone, and `OperatorAdd` has to reconcile both sides. Those stay
written out, which is the point: what is left explicit is what genuinely differs.

The stencil nodes are a member as `StencilNode{D}`, not one by one: a method on
`StencilNode` (`_widened`, bilinear.jl) must stay more specific than one on this union,
and a list of the eleven nodes outranks the abstract type (gpena/Bramble.jl#930).
"""
const UnaryWrapper{D} = Union{
    StencilNode{D},
    OperatorScale{D},
    GridFunctionScale{D},
    RegionRestriction{D},
    InterpolationNode{D},
    _FacetExtrapolated{D}
}

# The queries that answer for a wrapper whatever they answer for its operand. One method
# each, where every one of these was previously registered against all fourteen wrapper
# types by hand (gpena/Bramble.jl#52).
#
# They live here rather than beside their own ladders because `UnaryWrapper` names
# `InterpolationNode`, which `operators/interpolation.jl` defines -- so the union, and
# anything dispatching on it, has to come after every operator file. The node-specific
# overrides stay in their own files; `InterpolationNode` deviates from three of these and
# says so there.
#
# Two of these override a fallback declared on the *abstract* type rather than filling a
# gap: `stencil_shift_trait(::LazyOp)` answers translation-invariant and
# `_all_interpolated(side, ::LazyOp)` answers false, so a wrapper reaching either default
# is a wrong answer, not a missing one. That is the shape of mistake this collapse is meant
# to make impossible: there is now one method to get right per query, not fourteen.
stencil_shift_trait(op::UnaryWrapper) = stencil_shift_trait(op.inner_op)
_all_interpolated(side::_InterpSide, op::UnaryWrapper) = _all_interpolated(side, op.inner_op)
_has_interp(side::_InterpSide, op::UnaryWrapper) = _has_interp(side, op.inner_op)
_is_dirac(op::UnaryWrapper) = _is_dirac(op.inner_op)

# A `UnaryWrapper` rebuilt around `inner`: the type parameter its `inner_op` field is declared
# with is replaced by `typeof(inner)`, every other field and parameter kept. The expression
# is built from the types alone, so one method serves every wrapper.
function _rewrap_call(T, I)
    wrapper = Base.typename(T).wrapper
    decl = fieldtype(Base.unwrap_unionall(wrapper), :inner_op)
    params = Any[T.parameters...]
    params[findfirst(p -> p === decl, Base.unwrap_unionall(wrapper).parameters)] = I
    args = map(fieldnames(T)) do f
        f === :inner_op ? :inner : :(getfield(op, $(QuoteNode(f))))
    end
    return :($(wrapper{params...})($(args...)))
end

# `op` rebuilt around `inner`, or `op` itself when `inner` has the operand's own type. A pass
# that changes values without changing types (`_retarget`, `_rebind`, `component`) needs
# `_rewrap_value` instead.
@generated function _rewrap_inner(op::T, inner::I) where {T, I}
    return fieldtype(T, :inner_op) === I ? :op : _rewrap_call(T, I)
end

# `op` rebuilt around `inner`, or `op` itself when `inner` is its operand (`===`). Both
# branches have one type, so inference is the same as for the rebuild alone.
@generated function _rewrap_value(op::T, inner::I) where {T, I}
    fieldtype(T, :inner_op) === I || return _rewrap_call(T, I)
    return :(inner === op.inner_op ? op : $(_rewrap_call(T, I)))
end
