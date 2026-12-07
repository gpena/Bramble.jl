# traits.jl: the symbolic traits (`is_symbolic`, `_SymbolicNode`, `_is_source_only`) and the
# walk over an `OperatorAdd` tree. It sits right after `ast/structure.jl`: its callers use
# it at run time only.

# ==============================================================================
# 3. Symbolic AST Traits
# ==============================================================================

# Note: is_symbolic base function is declared in ast.jl

# One method for every node that wraps a single operand, instead of one registration per
# node type (gpena/Bramble.jl#52); see [`UnaryWrapper`](@ref).
is_symbolic(op::UnaryWrapper) = is_symbolic(op.inner_op)

# The nodes `is_symbolic` answers `true` for outright: the four function leaves, the four
# sources and the two products. Everything else is the `LazyOp` fallback (`false`), a
# wrapper (its operand) or a sum (either side).
const _SymbolicNode = Union{
    TrialFunction, TestFunction, IndexedTrialFunction, IndexedTestFunction,
    SourceFunction, SourceVector, SourceConstant, DiracSource,
    BilinearProduct, LinearProduct
}

is_symbolic(::_SymbolicNode) = true

# A wrapper is source-only when what it wraps is. One method instead of one registration
# per node type (gpena/Bramble.jl#52); `InterpolationNode` overrides it below, since it
# carries a trial function however it is wrapped.
"""
    _is_source_only(op::LazyOp) -> Bool

Whether a `LazyOp` subtree is source-only: built entirely from sources
(`SourceFunction`, `SourceVector`, `SourceConstant`, `DiracSource`) and the plain
operators that wrap them, never bottoming out in a `TrialFunction`/`IndexedTrialFunction`
leaf.

`innerₕ`'s `l::Union{Function, Number, VectorElement}` overload (`operators/inner_builders.jl`)
never needs this: those three types are never anything but a source, so wrapping them in a
`LinearProduct` is unconditional. The question only exists for an argument that already
arrived as a `LazyOp`: `πₕ(uₕ)` ([`interpolate_at`](@ref)) or `D₋ₓ(πₕ(uₕ))` are
sources too, just already wrapped, and the generic `innerₕ(::LazyOp, ::LazyOp)` used to build
a `BilinearProduct` regardless, which is the wrong AST shape for a `LinearForm`'s assembly
walk, since a `BilinearProduct`'s stencil carries a pair of offsets (trial and test), where
`_scatter_term!` (`assembly/linear.jl`) expects one.

A missing case defaults to `false` (the fallback `::LazyOp` method below), which is conservative,
since that is exactly the behavior every node had before this predicate existed (always
`BilinearProduct`) for anything not explicitly listed as source-only.
"""
_is_source_only(op::UnaryWrapper) = _is_source_only(op.inner_op)
_is_source_only(::SourceFunction) = true
_is_source_only(::SourceVector) = true
_is_source_only(::SourceConstant) = true
_is_source_only(::DiracSource) = true

function _is_source_only(op::OperatorAdd)
    return _is_source_only(op.left_op) && _is_source_only(op.right_op)
end

# Function leaves and products (a product is its own thing, not a bare source to route
# again) fall through to here.
_is_source_only(::LazyOp) = false

# The value of a source-only subtree at a grid point: `_contracted_left_stencil`
# (operators/inner.jl) reads it from the subtree's own `local_stencil`, correctly
# re-evaluated at every neighbour because a source is `PointDependentStencil`
# (operators/interpolation.jl).

# ==============================================================================
# 4. Walking an OperatorAdd tree: shared by every router in linear.jl/bilinear.jl
# ==============================================================================

# Functions across `linear.jl`/`bilinear.jl`/`jacobian_pattern.jl` (`_check_block_meshes`,
# `_route_terms!`, `_route_terms_parallel!`, `_pattern_blocks_jacobian!`) walk a form's
# `OperatorAdd` tree to send each summand where it belongs, all with the same shape: recurse left, recurse right, done. Recursing the tree
# rather than flattening it into a vector of terms first preserves concrete types: a
# flattened vector is `Vector{Any}` and makes every term a dynamic read, whereas recursing
# keeps each term concretely typed at its own call and costs nothing.
#
# They differ only in how many arguments sit before `op` and what (if anything) the caller
# reads back; nothing does: every call site above these six is a bare statement, the
# return value always discarded. The three shapes below return whatever the six already
# return unread today. Three separate names rather than one overloaded on argument count:
# with `rest...`/untyped leading arguments, overloads sharing a name are genuinely ambiguous
# to the compiler (a call whose second and third arguments both happen to be `OperatorAdd`
# matches two of the three signatures at once). Aqua's ambiguity check catches this even
# though no real call here ever hits it, and three names sidesteps the question rather than
# resolving it with a disambiguating method nothing calls. Each is still picked at its call
# site by hand; what moves out is only the recursion body, and
# `@code_warntype` still sees ordinary calls to `f`, specialized on `F = typeof(f)` like any
# other higher-order call in Julia.

# The summands of a sum, left to right, in one flat tuple. A splat `(left..., right...)`
# past `_INLINED_ENTRIES` entries stops unrolling and allocates: 17504 B per warm
# `assemble!` of a 40-term sum, whose tuple is built twice (`_check_block_meshes`,
# `_fold_summands`). `concatenate_stencils` builds the longer tuples out of line
# instead (gpena/Bramble.jl#992).
@inline _summands(op::OperatorAdd) = concatenate_stencils(
    _summands(op.left_op), _summands(op.right_op))
@inline _summands(op) = (op,)

# `acc = f(t, acc)` for each summand `t` in `ts`, left to right, from one generated body
# with a literal index per summand: no method instance per suffix, as a `Base.tail`
# recursion compiles, and no generic splat past `_INLINED_ENTRIES`, where `foldl` over a
# tuple stops being type-stable. Not `@inline`: inlined, the unrolled body repeats at
# every caller (`_each_entry`, ast/common.jl). The eltype, unit and mesh-check walks of a
# sum all fold through it (gpena/Bramble.jl#1054).
@generated function _foldl_summands(f::F, ts::Tuple, acc) where {F}
    body = Expr(:block)
    for i in 1:fieldcount(ts)
        push!(body.args, :(acc = f(ts[$i], acc)))
    end
    push!(body.args, :(return acc))
    return body
end

# The three walks below visit `_summands(op)` with `_map_entries`, not by recursing
# left and right. Recursing, every `OperatorAdd` node is its own method instance whose
# type carries its whole subtree, so a left-deep `a + b + c + ...` (what `foldl(+, terms)`
# and a hand-written sum build) is inferred over types of total size quadratic in the term
# count. For 3D `innerₕ(εcₕ(u), εcₕ(v))` built with `foldl(+, ...)` the first assemble took
# 18.6 to 21.0 s recursing and 16.6 to 17.6 s over `_summands`. Only leaves reach `f`, in
# order.

# `op` first, nothing to mutate: `_check_block_meshes`.
@inline function _visit_operator_add1(f::F, op::OperatorAdd, rest...) where {F}
    _map_entries(t -> f(t, rest...), _summands(op))
    return nothing
end

# `op` second, one mutated argument returned unchanged: `_route_terms!`,
# `_route_terms_parallel!`.
@inline function _visit_operator_add2(f::F, first_arg, op::OperatorAdd, rest...) where {F}
    _map_entries(t -> f(first_arg, t, rest...), _summands(op))
    return first_arg
end

# `op` third, two mutated arguments, nothing returned: `_pattern_blocks_jacobian!`.
@inline function _visit_operator_add3(f::F, a1, a2, op::OperatorAdd, rest...) where {F}
    _map_entries(t -> f(a1, a2, t, rest...), _summands(op))
    return nothing
end
