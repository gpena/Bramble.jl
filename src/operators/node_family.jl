##############################################################################
#                                                                            #
#                  Declarative AST node families for the form layer          #
#                                                                            #
##############################################################################

#=
# node_family.jl

The form layer's counterpart of `operators/stencil.jl`'s `@operator_family`.

Every directional AST node is the same shape: a `struct Node{D, Dim, OpType}` holding one
`inner_op`, built by a per-coordinate alias, gathered by a tuple-valued one, and rebuilt by
`resolve_ast`. `difference.jl`, `average.jl` and `jump.jl` wrote those four things out by
hand, eight times over -- around forty one-line methods whose only variation was which
struct name appeared in them, and six `resolve_ast` methods that differed in nothing else at
all. `@node_family` is that text, once (gpena/Bramble.jl#74).

The aliases themselves are not generated here. `@node_family` puts the node constructor on
the family's base function, `backward_finite_difference(op::LazyOp{D}, ::Val{Dim})`, beside
the grid methods, and the untyped aliases `@operator_family` writes, `D₋ₓ(arg)` and
`∇ₕ(arg)`, call that function. One method per alias then serves a grid function and a
`LazyOp` alike, as `jump` and the shifts already did (gpena/Bramble.jl#1065).

What stays hand-written is what actually differs per family: `_stencil_taps` and
`_stencil_weights`, which are the arithmetic, and `ShiftNode`, which carries a second field
and so is not this shape, though it subtypes `StencilNode` (below) like every family here.

The dimensional entry point is the reason the collapse happens here rather than in its own
issue. `Dim` is a type parameter, so a node's direction has to be known to the compiler:
`D₋(op, 1)` and `D₋(op, 2)` return different types, and an `Int` argument would make the
return a `Union`. The form layer therefore takes the `Val` form alone, while the space layer
also accepts an `Int` or a `Symbol` -- there, the direction picks a value out of an array
rather than a type, so branching over literal `Val`s recovers a single return type. Both
halves reach the same function: `D₋(uₕ, Val(1))` differences a grid function and
`D₋(U, Val(1))` builds a node, both through `backward_finite_difference`, and the argument
says which.
=#

# The supertype of every stencil node: the differences, averages and jump this macro
# generates, and the hand-written `ShiftNode`. A method or union meaning every stencil node
# names it, so a new node is one supertype declaration (gpena/Bramble.jl#930).
abstract type StencilNode{D, Dim, OpType <: LazyOp{D}} <: LazyOp{D} end

"""
    TappedNode{D, Dim, OpType}

The nodes whose stencil is ordered taps from {+1, 0, -1} along `Dim` with per-node weights:
the one-sided, extended and second differences, the three averages, and the jump.
`ShiftNode` is not one of them: it relabels its child's whole stencil rather than combining
taps, so it subtypes `StencilNode` directly. Every list of these ten nodes dispatches on
this type or on one of its two families, so a new tapped node is one supertype declaration
(gpena/Bramble.jl#805).
"""
abstract type TappedNode{D, Dim, OpType <: LazyOp{D}} <: StencilNode{D, Dim, OpType} end

# The six differences: backward, forward, centered, star, cross-weighted and second. The
# family a method names when it must tell a difference from an average or the jump.
abstract type _DifferenceNode{D, Dim, OpType <: LazyOp{D}} <: TappedNode{D, Dim, OpType} end

# The three averages and the jump, which a restricted product keeps whole when both sides
# are restricted (`_summands_of`, bilinear.jl). The jump is no average, but it is kept whole
# the same way, so it sits with them.
abstract type _AverageJumpNode{D, Dim, OpType <: LazyOp{D}} <: TappedNode{D, Dim, OpType} end

# The `LazyOp` half of `_op_dim` (`operators/stencil.jl`): a symbolic operand's dimension is
# its type parameter, so a tuple-valued alias unrolls over a literal (gpena/Bramble.jl#146).
@inline _op_dim(::LazyOp{D}) where {D} = D

"""
    _node_dimensional_expr(node_name, base_name, alias_name, alias_stem, what;
                           source = nothing)

Returns the expressions defining a node family's constructor,
`base_name(op::LazyOp{D}, ::Val{Dim})`, and its docstring, as a `Vector{Expr}`.

The method goes on the base function, so the per-coordinate and tuple aliases, which call
it, build the node with no method of their own. The docstring goes on `alias_name`, the
name a user writes, as a signature with no method behind it: `@operator_family` widened
that name's `Val` method to forward a `LazyOp` here. When the two names are one, as for
`jump`, the docstring is attached to the method itself.

`Val` only, and deliberately: `Dim` lands in the node's type, so an `Int` direction would
make the return type a `Union` of the three nodes it could be. The space layer's `Int` and
`Symbol` forms have no counterpart here.
"""
function _node_dimensional_expr(
        node_name, base_name, alias_name, alias_stem, what; source = nothing
)
    forwards = alias_name === base_name ? "" :
               " Both reach `$base_name`, as [`$(alias_stem)ₓ`](@ref) and its siblings do."
    doc_string = """
        $alias_name(op::LazyOp{D}, ::Val{Dim})

    The symbolic $what of `op` along direction `Dim`, as a `$node_name` node.

    The same function the space layer applies to a grid function: `$alias_name(uₕ, Val(1))`
    computes values, `$alias_name(U, Val(1))` builds the node that will compute them during
    assembly.$forwards

    Takes a `Val` and not an `Int`, unlike its space-layer namesake: `Dim` is a type
    parameter of the node, so a runtime direction would make the return type a `Union`.
    """

    method = :(@inline function $(base_name)(op::LazyOp{D}, ::Val{Dim}) where {D, Dim}
        _check_stencil_dim(Dim, D)
        # an `Int32` or `UInt` direction builds the `Int` node, the one assembly knows
        return $(node_name){D, Int(Dim), typeof(op)}(op)
    end)

    doc(target) = _relocate!(
        Expr(:macrocall, GlobalRef(Core, Symbol("@doc")), source, doc_string, target),
        source
    )
    alias_name === base_name && return Expr[doc(method)]
    signature = :($(alias_name)(op::LazyOp{D}, ::Val{Dim}) where {D, Dim})
    return Expr[_relocate!(method, source), doc(signature)]
end

"""
    _node_componentwise_expr(alias_name; source = nothing)

Returns the expression defining `alias_name(ops::Tuple)`, which maps the tuple-valued
alias over a tuple of scalar symbolic functions, how a composite space's components reach
it. Only the two gradients carry it; nothing calls `Mₕ((u1, u2))`.
"""
function _node_componentwise_expr(alias_name; source = nothing)
    tuple_doc = """
        $alias_name(ops::Tuple)

    Applies $alias_name component-wise to a tuple of scalar symbolic functions, such as
    the velocity components `(u1, u2)` of a composite space. Returns a tuple of results,
    one per component.
    """
    tuple_method = :($(alias_name)(ops::Tuple) = map($(alias_name), ops))
    return _relocate!(
        Expr(:macrocall, GlobalRef(Core, Symbol("@doc")), source, tuple_doc, tuple_method),
        source
    )
end

"""
    _node_resolve_expr(node_name; source = nothing)

Returns the expression defining `resolve_ast` for one node family: resolve the inner
operator once and rebuild the node around it.
"""
function _node_resolve_expr(node_name; source = nothing)
    return _relocate!(
        :(function resolve_ast(op::$(node_name){D, Dim}) where {D, Dim}
            inner = resolve_ast(op.inner_op)
            return $(node_name){D, Dim, typeof(inner)}(inner)
        end),
        source
    )
end

"""
    _node_bind_expr(node_name; source = nothing)

Returns the expression defining `_bind_interp_spaces` for one node family.

The interpolation binding pass (`operators/interpolation.jl`) walks a term the way
`resolve_ast` does, and a directional node's share of that walk is the same line per family
as its `resolve_ast`: rebuild with the bound operand inside.
"""
function _node_bind_expr(node_name; source = nothing)
    return _relocate!(
        :(function _bind_interp_spaces(
                op::$(node_name){D, Dim}, trial_leaf, test_leaf
        ) where {D, Dim}
            inner = _bind_interp_spaces(op.inner_op, trial_leaf, test_leaf)
            return $(node_name){D, Dim, typeof(inner)}(inner)
        end),
        source
    )
end

# --- The family macro ---------------------------------------------------------------- #

"""
    @node_family(kwargs...)

Defines one AST node family's constructor and its `resolve_ast`, declaratively.

Keywords, all optional except `node`, `base`, `stem` and `what`:

| Keyword | Meaning |
|:--|:--|
| `node` | the node struct, e.g. `BackwardDifference` |
| `base` | the base function the constructor goes on, e.g. `backward_finite_difference`; the family's `@operator_family` call names the same one |
| `stem` | the alias stem, e.g. `D₋`, which the docstring cross-references as `D₋ₓ` |
| `what` | names the quantity in the generated prose, e.g. `"backward finite difference"` |
| `dispatch_alias` | the name documented as `f(op, ::Val{Dim})`; defaults to `stem` |
| `vectorial_alias` | the tuple-valued alias, e.g. `∇ₕ`; needed only with `componentwise` |
| `componentwise` | `true` adds `vectorial_alias(ops::Tuple)`; only the two gradients use it |

The per-coordinate and tuple aliases come from `@operator_family` alone: they call the
base function, which builds the node when handed a `LazyOp`.

`_bind_interp_spaces` is generated beside `resolve_ast`: it is the same rebuild with the
bound operand inside.

The space-layer counterpart is `@operator_family` in `operators/stencil.jl`, and the line
attribution both share is its `_relocate!`.
"""
macro node_family(kwargs...)
    opts = Dict{Symbol, Any}()
    for kw in kwargs
        (kw isa Expr && kw.head === :(=)) ||
            error("@node_family takes `key = value` arguments, got $(kw)")
        opts[kw.args[1]] = kw.args[2]
    end

    node_name = opts[:node]
    base_name = opts[:base]
    stem = opts[:stem]
    what = _macro_string(opts[:what])
    dispatch_alias = get(opts, :dispatch_alias, stem)

    exprs = _node_dimensional_expr(
        node_name, base_name, dispatch_alias, stem, what; source = __source__
    )

    if get(opts, :componentwise, false) === true
        push!(exprs, _node_componentwise_expr(opts[:vectorial_alias]; source = __source__))
    end

    push!(exprs, _node_resolve_expr(node_name; source = __source__))

    push!(exprs, _node_bind_expr(node_name; source = __source__))

    return esc(Expr(:block, exprs...))
end
