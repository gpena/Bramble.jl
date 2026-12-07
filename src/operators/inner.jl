# inner.jl
# What is left of the inner products in the lazy AST: the stencil evaluators of the two
# product nodes, their AST resolution, the empty-tuple `inner₊` method and the expression
# rendering. The rest sits in files included before this one: the weights in
# `inner_weights.jl`, the `innerₕ` and `inner_Γ` builders in `inner_builders.jl`, the label
# resolution in `inner_labels.jl` and the `inner₊` builders in `inner_plus_builders.jl`.
#
# `inner₊` and `innerₕ` mean something different here than they do in
# `src/space/inner_product.jl`. Here they take operators and build an **AST node**; there
# they take grid functions and compute a **number**. CONTEXT.md draws that line at the
# domain level: a form is symbolic, a grid function is data.
#
# What keeps the two families from colliding is the `Tuple{Vararg{Tuple}}` restriction on
# the tuple overload in `inner_plus_builders.jl`: a tuple of grid functions is not a tuple
# of tuples, so it cannot reach that file's method. Widen it, or add a `VectorElement`-shaped
# overload there, and the collision is real. The constraint is asserted in
# `test/form/inner_products.jl`, testset "Symbolic and numeric families stay apart"
# (gpena/Bramble.jl#60), rather than living only in the comment on that overload.

# ==============================================================================
# Zero-Allocation Stencil Evaluators
# ==============================================================================

# When both sides give the same stencil (`_same_operator_shape` with `_SameStencil()`,
# assembly/symmetry.jl), the symmetric product computes each of the `N(N+1)/2` distinct
# products once. The test is structural only and holds whatever spaces the trial and test
# range over.
@inline function local_stencil(
        op::BilinearProduct{D, InnerType}, space, I::CartesianIndex{D}, markers, lin_idx::Int
) where {D, InnerType}
    vol = _stencil_weight(op.inner, space, I, lin_idx)
    if _same_operator_shape(op.left_op, op.right_op, _SameStencil())
        stencil = local_stencil(op.left_op, space, I, markers, lin_idx)
        return multiply_stencils_bilinear_symmetric(stencil, vol)
    end
    left_stencil = local_stencil(op.left_op, space, I, markers, lin_idx)
    right_stencil = local_stencil(op.right_op, space, I, markers, lin_idx)
    return multiply_stencils_bilinear(left_stencil, right_stencil, vol)
end

# The left factor of a linear product is contracted to a scalar.
# `multiply_stencils_linear` keeps only the *right* operand's offsets and multiplies the
# coefficients, so the assembly sums the left stencil's coefficients and discards where each
# one sat. That is exact only when the left stencil is a single entry, at offset zero,
# carrying the factor's true value at this point: an invariant the code relies on, and which
# a source under an operator breaks, since `D₋ₓ(f)` stencils as the same value at two offsets with
# opposite signs, so the sum is zero.
#
# Fixed by reading the source-only subtree's own `local_stencil` and discarding its offsets
# (`sum_stencil_values`). That reads correctly via `stencil_shift_trait`:
# a source is `PointDependentStencil`, so every neighbour a wrapping operator reaches is
# obtained by re-evaluating the subtree at that neighbour's own point
# (`shifted_inner_stencil`) rather than by relabelling the offset.
@noinline function _throw_source_not_point_dependent(op)
    throw(
        ArgumentError(
        "`_is_source_only` accepted $(typeof(op)) as a source, but `stencil_shift_trait` " *
        "does not mark it (or a node it wraps) `PointDependentStencil`. Contracting it would " *
        "relabel offsets instead of re-reading the source at each neighbour. " *
        "Add the missing `stencil_shift_trait` method next to the node's definition.",
    ),
    )
end

# Called only on a `LinearProduct`'s own `left_op`, which is source-only by construction:
# every constructor in `inner_builders.jl` and `inner_plus_builders.jl` chooses `LinearProduct`
# over `BilinearProduct` precisely by checking `_is_source_only(left)` first. So the contraction below is unconditional.
@inline function _contracted_left_stencil(
        op, space, I::CartesianIndex{D}, markers, lin_idx::Int
) where {D}
    stencil_shift_trait(op) isa PointDependentStencil ||
        _throw_source_not_point_dependent(op)
    stencil = local_stencil(op, space, I, markers, lin_idx)
    return ((zero_offset(Val(D)), sum_stencil_values(stencil)),)
end

@inline _is_dirac(::DiracSource) = true
@inline _is_dirac(op::OperatorScale) = _is_dirac(op.inner_op)
@inline _is_dirac(op::GridFunctionScale) = _is_dirac(op.inner_op)
@inline _is_dirac(::LazyOp) = false
@inline _is_dirac(::Any) = false

@inline function local_stencil(
        op::LinearProduct{D, InnerType}, space, I::CartesianIndex{D}, markers, lin_idx::Int
) where {D, InnerType}
    left_stencil = _contracted_left_stencil(op.left_op, space, I, markers, lin_idx)
    right_stencil = local_stencil(op.right_op, space, I, markers, lin_idx)
    vol = _is_dirac(op.left_op) ? 1 : compute_weight(op.inner, space, I, lin_idx)
    return multiply_stencils_linear(left_stencil, right_stencil, vol)
end

# ==============================================================================
# AST Resolution
# ==============================================================================

# Each side resolved once, as `resolve_ast(::OperatorAdd)` explains.
function resolve_ast(op::BilinearProduct{D, InnerType}) where {D, InnerType}
    left = resolve_ast(op.left_op)
    right = resolve_ast(op.right_op)
    return BilinearProduct{D, InnerType}(op.inner, left, right)
end
function resolve_ast(op::LinearProduct{D, InnerType}) where {D, InnerType}
    left = resolve_ast(op.left_op)
    right = resolve_ast(op.right_op)
    return LinearProduct{D, InnerType}(op.inner, left, right)
end

# Disambiguation for the empty tuple.
#
# The `inner₊` overloads (`inner_plus_builders.jl`, `space/inner_product.jl`) are written
# over `NTuple{D, …}` for several element types: LazyOp nodes, VectorElements, Functions,
# Numbers; any two of them overlap at `D = 0`, where `Tuple{}` satisfies both and neither
# signature is more specific. That is ten ambiguous pairs, which Aqua fails on.
#
# One method for `Tuple{}` settles all of them. It throws rather than returning zero: an
# empty tuple carries no direction to integrate over, so reaching here means a caller
# built a form with no components, and a silent zero would hide that.
#
# It takes `markers` too: keyword-call dispatch ties at `D = 0` the same way.
@noinline function inner₊(
        ::Tuple{}, ::Tuple{}; markers::NTuple{M, Symbol} = NTuple{0, Symbol}()
) where {M}
    throw(ArgumentError("inner₊ needs at least one component; got two empty tuples"))
end

# ==============================================================================
# Expression rendering (gpena/Bramble.jl#274)
# ==============================================================================

# One name per weight type. `InnerGammaNormal` adds its own method to this same generic
# function in normal.jl, which is included after this file -- no forward declaration needed.
# `InnerGammaNormal` itself is defined in `inner_weights.jl`.
_inner_name(::InnerH) = "innerₕ"
_inner_name(::InnerPlus{Dim}) where {Dim} = "inner₊" * _BRAMBLE_var2symbol[Dim]
_inner_name(::InnerPlusSet{S}) where {S} = "inner₊"
_inner_name(::InnerGamma{MASK}) where {MASK} = "inner_Γ"

# Shared by BilinearProduct/LinearProduct below. `InnerPlusSet` additionally names its
# direction set as a third argument; every other weight renders as a plain two-argument call.
function _product_expression(inner::AbstractInnerProduct, left, right)
    "$(_inner_name(inner))($(expression(left)), $(expression(right)))"
end
function _product_expression(inner::InnerPlusSet{S}, left, right) where {S}
    "$(_inner_name(inner))($(expression(left)), $(expression(right)), $(S))"
end

function expression(op::BilinearProduct{D, InnerType}) where {D, InnerType}
    _product_expression(op.inner, op.left_op, op.right_op)
end
function expression(op::LinearProduct{D, InnerType}) where {D, InnerType}
    _product_expression(op.inner, op.left_op, op.right_op)
end
