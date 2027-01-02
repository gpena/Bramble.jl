# restricted_split.jl

# The restricted-product split, type-level scales, widening and grouping. It sits before
# `linear.jl`: the generators there call its helpers.

# The type of the weights the stencil of `T` holds. A constant, `Ref` or grid function
# scale multiplies its operand's by its value type, a difference, average or jump by an `E`
# (the spaces' element type, as `1/h` and `1/2` are), a linear product its test side's by
# its source's and the `E` volume, and a test or trial function's weight is an `L`. `Any`
# where a value type is not known from the type (a function thunk, a point source), and
# nothing is then rewritten or regrouped. With `L = E` it is the type the weights join to
# once each is multiplied by an `E` volume, the target the widening converts scales to
# (`π * 1f0` is a `Float32`); `_type_weight` is the type they have. Defined here, before
# the generators that read it, `_needs_rewrite` below in restricted_split.jl and
# `_values_differ` in assembly/linear.jl.
function _type_value(T, E, L = E)
    T isa DataType || return Any
    if T <: OperatorAdd
        return promote_type(
            _type_value(T.parameters[2], E, L), _type_value(T.parameters[3], E, L))
    elseif T <: OperatorScale
        S = T.parameters[2]
        S isa DataType && S <: Base.RefValue && (S = S.parameters[1])
        return Base.promote_op(*, S, _type_value(T.parameters[3], E, L))
    elseif T <: GridFunctionScale
        V = T.parameters[2]
        S = V <: Number ? V : V <: AbstractArray ? eltype(V) : Any
        return Base.promote_op(*, S, _type_value(T.parameters[3], E, L))
    elseif T <: LinearProduct
        return Base.promote_op(
            *, Base.promote_op(*, _type_value(T.parameters[3], E, L),
                _type_value(T.parameters[4], E, L)), E)
    elseif T <: TappedNode
        # every stencil node but a shift, which moves its operand's weights and scales none
        return Base.promote_op(*, E, _type_value(fieldtype(T, :inner_op), E, L))
    elseif T <: UnaryWrapper
        return _type_value(fieldtype(T, :inner_op), E, L)
    elseif T <: SourceVector
        return eltype(T.parameters[2])
    elseif T <: SourceConstant
        return T.parameters[2]
    elseif T <: Union{SourceFunction, DiracSource}
        return Any
    elseif T <: Union{TestFunction, TrialFunction, IndexedTestFunction,
        IndexedTrialFunction, IdentityOperator}
        return L
    end
    return E
end
# The type of `T`'s weights once multiplied by an `E` volume: a test function's weight is
# the `Int` `1`, so `π * v` has `Float64` weights on a Float32 mesh beside the `Float32` of
# `3 * D₋ₓ(v)`.
_type_weight(T, E) = Base.promote_op(*, _type_value(T, E, Int), E)

# A product's test side holding three or more restricted summands is split as a bilinear
# product's is (`_split_restricted_products`, gpena/Bramble.jl#727): grouped
# by type, at most two a piece, every piece one `LinearProduct` with the same source. Its
# source is left as it is, since a restricted source keeps one stencil type once
# `_typed_restrictions` (above) has typed it. The test side's summands, when their weights
# differ in type, are widened as a bilinear operand's are (`_uniform_scales`), to the type
# their weights join to and never narrowed below an `E` weight. Without a restriction that
# happens only when the type is bits (`_widened_product`, 14112 B before for `0.1 * v +
# 3 * D₋ₓ(v)` on a Float32 mesh), and a form whose test sides' weights agree folds to
# itself at compile time (`_needs_rewrite`, which reads the test side through the method
# below, defined before the generator that calls it).
_type_mixed_scales(T::Type{<:LinearProduct}, E) = T isa DataType &&
                                                  _type_scales_differ(T.parameters[4], E)

function _split_restricted_products(op::LinearProduct{D, W}, ::Type{E}) where {D, W, E}
    _needs_rewrite(op, Val(E)) || return op
    _holds_restriction(op.right_op) || return _widened_product(op, E)
    r = _uniform_scales(op.right_op, E)
    rs = _operand_groups(_expanded_summands(r), Val(2))
    length(rs) > 16 && return op
    if length(rs) == 1 || _mixed_scales(r)
        _mixed_scales(r) || (r = _hoisted(r, rs))
        return r === op.right_op ? op :
               LinearProduct{D, W}(op.inner, op.left_op, r)
    end
    return _linear_product_sum(op, rs)
end

# A linear form's sum split one summand at a time, each out of line, from one generated body
# (`_lowered_sum_expr`, common.jl). bilinear.jl's walk compiles one method per partial sum
# and inlines them into each other, 3.0 s of `form` at n = 65 restricted products
# (gpena/Bramble.jl#1419). A sum `_needs_rewrite` lets through is returned as it was, as
# there, and a sum whose type is not concrete takes that walk.
function _split_linear_sum(op::OperatorAdd, e::Val{E}) where {E}
    _needs_rewrite(op, e) || return op
    return _split_summands(op, e)
end
_split_linear_sum(op, ::Val{E}) where {E} = _split_restricted_products(op, E)

function _split_summands(op::OperatorAdd, e::Val{E}) where {E}
    if @generated
        return _lowered_sum_expr(:_split_summand, :e, op, :op)
    else
        return _split_restricted_products(op, E)
    end
end
@noinline _split_summand(op, ::Val{E}) where {E} = _split_restricted_products(op, E)

function _widened_product(op::LinearProduct{D, W}, ::Type{E}) where {D, W, E}
    r = _bits_uniform_scales(op.right_op, E)
    return LinearProduct{D, W}(op.inner, op.left_op, r)
end

# One `LinearProduct` per group, summed left to right; recursive on the tuple's type, so the
# sum infers concretely.
@inline _linear_product_sum(op::LinearProduct, rs::Tuple{Any}) = _linear_piece(op, rs[1])
@inline _linear_product_sum(op::LinearProduct, rs::Tuple) = OperatorAdd(
    _linear_product_sum(op, Base.front(rs)), _linear_piece(op, rs[end]))
@inline _linear_piece(op::LinearProduct{D, W}, r) where {D, W} = LinearProduct{D, W}(
    op.inner, op.left_op, r)

# --- At most two restricted summands per product (gpena/Bramble.jl#727) ------------- #
#
# An unprobed `RegionRestriction` answers `()` outside its region and its operand's stencil
# inside, so a summand reaching one has two stencil shapes, and a product whose operands
# hold `k` such summands has `2^k`. The walk splits that `Union` for `k <= 2`. Past that
# every grid point boxes (30528 B on a 7x9 grid for `innerₕ(u, v + Rₕ(:l, v) + Rₕ(:r, v) +
# Rₕ(:b, v))`, what `simplify_ast` folds four terms into). So such a product is split back
# here into products of at most two each, one walk unit apiece (`_foreach_unit`,
# bilinear_execution.jl). Their entries land where the one product's did and the sparsity
# pattern is the same; each extra product costs one walk. Zero entries padded into the
# restriction would also keep one shape, but the coordinate walk puts them in the pattern.
#
# Every method first asks whether `op`'s type holds a `RegionRestriction` or a product
# operand whose scales differ in type (`_needs_rewrite`, read off the type once), so a form
# with neither is returned as it was built and compiles nothing past that question. A
# product holding no restriction only has its operands' scales widened (`_uniform_scales`).
_split_restricted_products(op, ::Type) = op

function _split_restricted_products(op::OperatorAdd, ::Type{E}) where {E}
    _needs_rewrite(op, Val(E)) || return op
    l = _split_restricted_products(op.left_op, E)
    r = _split_restricted_products(op.right_op, E)
    return l === op.left_op && r === op.right_op ? op : OperatorAdd(l, r)
end

# A scale over a split product is distributed over the products, so each stays its own
# unit. A grid function scale inside a product's operand is distributed only as the
# product is split (`_product_summands`).
function _split_restricted_products(
        op::_Scale, ::Type{E}) where {E}
    _needs_rewrite(op, Val(E)) || return op
    inner = _split_restricted_products(op.inner_op, E)
    inner === op.inner_op || return _distribute_scale(op, inner)
    return _scales_restricted_sum(op) ? _distribute_scale(op, inner) : op
end
_distribute_scale(op, inner) = _rewrap_inner(op, inner)

# A constant scale over a sum of two or more restricted products, linear or bilinear, is
# distributed too, so `x + 2.0 * (a + b)` is walked as `x + 2.0 * a + 2.0 * b`, the shape
# the point paths take summand by summand. Left whole, the scale's stencil was one call's
# `Union` of four shapes: every point boxed (96672 B per linear `assemble!` on 9x11,
# gpena/Bramble.jl#1577, where Enzyme also failed its type analysis, and 21888 B per
# bilinear one, gpena/Bramble.jl#1591). A scale over at most one restricted summand is
# left as it was, so no other form changes type.
function _type_restricted_product_summands(T)
    T isa DataType || return 0
    T <: OperatorAdd && return _type_restricted_product_summands(T.parameters[2]) +
           _type_restricted_product_summands(T.parameters[3])
    T <: OperatorScale && return _type_restricted_product_summands(T.parameters[3])
    return Int(_type_product_term(T) && _may_restrict(T))
end
function _type_product_term(T)
    T isa DataType || return false
    T <: Union{LinearProduct, BilinearProduct} && return true
    return T <: UnaryWrapper && _type_product_term(fieldtype(T, :inner_op))
end
precompile(_type_restricted_product_summands, (Any,))
precompile(_type_product_term, (Any,))
@generated _scales_restricted_sum(::T) where {T} = T <: OperatorScale &&
                                                   _type_restricted_product_summands(T) > 1
function _distribute_scale(op, inner::OperatorAdd)
    OperatorAdd(
        _distribute_scale(op, inner.left_op), _distribute_scale(op, inner.right_op))
end

# Both sides' shapes multiply, so with restricted summands on both sides each piece takes
# at most one from each; with them on one side only, at most two from it. The counts are
# read off the operand types, so a product with at most two folds to its early return.
function _split_restricted_products(op::BilinearProduct{D, W}, ::Type{E}) where {D, W, E}
    _needs_rewrite(op, Val(E)) || return op
    _holds_restriction(op) || return _widened_product(op, E)
    l = _uniform_scales(op.left_op, E)
    r = _uniform_scales(op.right_op, E)
    nl = _vanishing_count(l)
    nr = _vanishing_count(r)
    capl = Val(nr == 0 ? 2 : 1)
    capr = Val(nl == 0 ? 2 : 1)
    paired = Val(nl > 0 && nr > 0)
    # A grid function scale over a restricted sum is distributed over it
    # (`_product_summands`), but with such sums on both sides only while the product splits
    # into at most four pieces: each piece then carries two grid functions' types and costs
    # the first `assemble` about 0.25 s to infer, and sixteen took 4.0 s against 0.51 s for
    # the product left whole.
    sl = _scaled_sum(l, paired)
    sr = _scaled_sum(r, paired)
    if sl || sr
        ls, rs = _capped_groups(
            _product_summands, paired, l, r, capl, capr, Val(true), Val(true))
        length(ls) * length(rs) <= (sl && sr ? 4 : 16) &&
            return _split_product(op, l, r, ls, rs)
    end
    # Left whole, such a scaled sum boxes whatever the other side's grouping, so a plain
    # summand there joins a restricted one rather than adding a boxing product of its own
    # (55232 B against 41792 B for `innerₕ(u + Rₕ(:l, D₋ₓ(u)), g * (v + Rₕ(:t, D₋ₓ(v)) +
    # Rₕ(:b, v)))` on a 7x9 grid before the scale was distributed). With such a sum on
    # both sides each plain summand keeps its own group: joined, `innerₕ(u + g * (Rₕ(:l, u)
    # + Rₕ(:r, u) + Rₕ(:c, u)), v + g * (…))` refilled 135520 B against 71792 B.
    ls, rs = _capped_groups(_summands_of, paired, l, r, capl, capr, Val(!sr || sl),
        Val(!sl || sr))
    return _split_product(op, l, r, ls, rs)
end

# A plain summand's own group (`_joins_restriction`) is one more per side; where that takes
# the product past the cap in `_split_product`, the plain summands join the first group
# rather than the product being left whole (1205744 B against 82848 B for a plain and four
# restricted differences against three).
function _capped_groups(summands::F, paired, l, r, capl, capr, sepl, sepr) where {F}
    ls = _operand_groups(summands(l, paired), capl, sepl)
    rs = _operand_groups(summands(r, paired), capr, sepr)
    length(ls) * length(rs) > 16 || return ls, rs
    return _operand_groups(summands(l, paired), capl, Val(false)),
    _operand_groups(summands(r, paired), capr, Val(false))
end

function _split_product(op::BilinearProduct{D, W}, l, r, ls, rs) where {D, W}
    # Each product is a walk of its own and a type to compile, and restrictions on both
    # sides multiply them: past 16 (six distinct types a side made 36, a first assemble
    # up to 15 times slower and more bytes than the unsplit product), it stays as built.
    length(ls) * length(rs) > 16 && return op
    if _mixed_scales(l) || _mixed_scales(r)
        return l === op.left_op && r === op.right_op ? op :
               BilinearProduct{D, W}(op.inner, l, r)
    end
    if length(ls) == 1 && length(rs) == 1
        l = _hoisted(l, ls)
        r = _hoisted(r, rs)
        return l === op.left_op && r === op.right_op ? op :
               BilinearProduct{D, W}(op.inner, l, r)
    end
    return _product_sum(op, ls, rs)
end

# An operand left as one group is kept as written, unless a constant scale sits between a
# stencil node and a restriction: its one group is then the operand distributed through the
# node and the scale (`_summands_of`), as `D₋ₓ(2.0 * (Rₕ(:l, v) + Rₕ(:r, v)))` boxed
# (16704 B on a 7x9 grid) where `D₋ₓ(2.0 * Rₕ(:l, v)) + D₋ₓ(2.0 * Rₕ(:r, v))` does not.
@inline _hoisted(op, groups::Tuple{Any}) = _scale_in_node(op) ? groups[1] : op
@inline _hoisted(op, groups) = op
function _type_scale_in_node(T, under::Bool = false)
    T isa DataType || return false
    under && T <: OperatorScale &&
        _may_restrict(fieldtype(T, :inner_op)) && return true
    T <: StencilNode && return _type_scale_in_node(fieldtype(T, :inner_op), true)
    T <: UnaryWrapper && return _type_scale_in_node(fieldtype(T, :inner_op), under)
    T <: OperatorAdd && return _type_scale_in_node(T.parameters[2], under) ||
           _type_scale_in_node(T.parameters[3], under)
    return false
end

# Whether a `RegionRestriction` appears anywhere in `T`: `_may_restrict` (block_extract.jl),
# which the generator runs in the world it was defined in.
@generated _holds_restriction(::T) where {T} = _may_restrict(T)
@generated _scale_in_node(::T) where {T} = _type_scale_in_node(T)

# Whether two or more of the sum `T`'s summands (`_summands` order, the `OperatorAdd` tree
# flattened) hold a restriction. Each such summand's stencil is `()` or a full tuple by the
# point's marker, so two concatenated give up to four stencil types, more than inference
# keeps apart; linear.jl's point scatter and contraction then walk the summands one at a
# time (gpena/Bramble.jl#1289). Every other sum keeps the one concatenated pass, which is
# 3x faster on `innerₕ(f, v) + innerₕ(g, D₋ₓ(v))`.
function _type_restricted_summands(T)
    T isa DataType && T <: OperatorAdd ?
    _type_restricted_summands(T.parameters[2]) +
    _type_restricted_summands(T.parameters[3]) :
    Int(_may_restrict(T))
end
precompile(_type_restricted_summands, (Any,))
@generated _scatters_apart(::T) where {T} = _type_restricted_summands(T) > 1

# Whether a product in the form type `T`, reached as `_split_restricted_products` descends,
# has an operand whose summands' weights differ in type once multiplied by a weight of the
# spaces' element type `E` (`_type_scales_differ`, read off the types): `0.1 * v +
# 3 * D₋ₓ(v)`, `g * v + 0.5 * D₋ₓ(v)` on a Float32 mesh. Asked with
# `_holds_restriction` as one question, so a form with uniform weights and no
# restriction folds to itself (+17–26% on the first `form` of the 3D elasticity form when
# every product was rewritten).
function _type_mixed_scales(T, E)
    T isa DataType || return false
    T <: BilinearProduct && return _type_scales_differ(T.parameters[3], E) ||
                                   _type_scales_differ(T.parameters[4], E)
    T <: OperatorAdd && return _type_mixed_scales(T.parameters[2], E) ||
                               _type_mixed_scales(T.parameters[3], E)
    T <: _Scale &&
        return _type_mixed_scales(T.parameters[3], E)
    return false
end

# Whether a sum in `T`, at its top or under any wrapper, has a summand whose weights'
# type (`_type_weight`) is not the type they all join to: an unscaled summand
# beside a scaled one, a grid function or `Ref` scale beside a constant one, a scale nested
# in another, a sum under a restriction or a difference (`Rₕ(:c, 0.1 * v + 3 * D₋ₓ(v))`,
# `D₋ₓ(0.1 * v + 3 * D₊ᵧ(v))`).
function _type_scales_differ(T, E)
    T isa DataType || return false
    if T <: OperatorAdd
        S = _type_value(T, E)
        isconcretetype(S) || return false
        return _type_summands_differ(T, S, _type_scalar_join(T), E)
    elseif T <: StencilNode && _type_taps_differ(fieldtype(T, :inner_op), E)
        return true
    elseif T <: UnaryWrapper
        return _type_scales_differ(fieldtype(T, :inner_op), E)
    end
    return false
end

# Whether a stencil node's operand `T` holds, through sums, restrictions and scales, a
# constant scale over a restriction whose scalar (`_type_tap_scalar`) gives the node's
# taps weights of two types: its tap 0 scales a leaf's `Int` weight, a shifted tap the
# restriction zeroed in `E`, and on a Float32 mesh `π * 1` is a `Float64` where `π * 1f0`
# is a `Float32`. `D₋ₓ(π * Rₕ(:l, v)) + D₋ₓ(π * Rₕ(:r, v))` then had four stencil types
# and boxed (29952 B on a 7x9 grid).
function _type_taps_differ(T, E)
    T isa DataType || return false
    T <: OperatorAdd && return _type_taps_differ(T.parameters[2], E) ||
                               _type_taps_differ(T.parameters[3], E)
    T <: Union{RegionRestriction, OperatorScale, GridFunctionScale} || return false
    T <: OperatorScale && _type_tap_scalar(T, E) !== Union{} && return true
    return _type_taps_differ(fieldtype(T, :inner_op), E)
end
# The type a constant scale over a restriction is converted to under a stencil node, the
# one its scalar times an `E` has, or `Union{}` where an `Int` leaf weight and an `E` one
# give the node's weights the same type (an `Int`, a `Rational`, a `Float64`).
function _type_tap_scalar(T, E)
    K = _type_constant_scalar(T)
    K === Union{} && return Union{}
    _may_restrict(fieldtype(T, :inner_op)) || return Union{}
    S = Base.promote_op(*, K, E)
    return Base.promote_op(*, E, Base.promote_op(*, K, Int)) ===
           Base.promote_op(*, E, S) ? Union{} : S
end
function _type_summands_differ(T, S, C, E)
    T <: OperatorAdd && return _type_summands_differ(T.parameters[2], S, C, E) ||
           _type_summands_differ(T.parameters[3], S, C, E)
    return _type_weight(T, E) !== S || _type_scalar_off(T, C) || _type_scales_differ(T, E)
end
# The scalars of a sum's summands, outermost only, joined, a `Ref`'s by its value type:
# their weights may agree and their types still not (`2 * Rₕ(:l, v)` beside
# `(1 // 2) * Rₕ(:r, v)` on a Float64 mesh, `3` beside `Ref(2.0)`), and two restricted
# summands share a product only when their types agree (`_type_groups`). `Union{}` with
# none.
function _type_scalar_join(T)
    T <: OperatorAdd && return promote_type(
        _type_scalar_join(T.parameters[2]), _type_scalar_join(T.parameters[3]))
    T <: OperatorScale || return Union{}
    C = T.parameters[2]
    return C isa DataType && C <: Base.RefValue ? C.parameters[1] : C
end
function _type_constant_scalar(T)
    T <: OperatorScale || return Union{}
    C = T.parameters[2]
    return C isa DataType && C <: Base.RefValue ? Union{} : C
end
# Whether `T` is a constant scale whose scalar is not of type `C`.
function _type_scalar_off(T, C)
    K = _type_constant_scalar(T)
    return K !== Union{} && K !== C
end
precompile(_type_mixed_scales, (Any, Any))
precompile(_type_taps_differ, (Any, Any))
precompile(_type_tap_scalar, (Any, Any))
# Julia 1.14 does not run a generator while inferring a call with a `Type{E}` argument if
# the generator reads `E`: the call inferred `Any`, and so did `_split_restricted_products`
# (gpena/Bramble.jl#1282). It does run one for a `Val{E}`, so every caller of these, of
# `_normalisable` (above) and of linear.jl's `_values_differ` and `_value_groups` passes
# its static types as `Val(E)`.
@generated _needs_rewrite(::T, ::Val{E}) where {T, E} = _may_restrict(T) ||
                                                        _type_mixed_scales(T, E)
@generated _value_type(::T, ::Val{E}) where {T, E} = _type_value(T, E)
# Whether the summand `T` already has weights of type `S` and no constant scalar off it.
@generated _on_target(::T, ::Val{S}, ::Val{E}) where {T, S, E} = (
    _type_weight(T, E) === S && !_type_scalar_off(T, S))
@generated _sum_differs(::T, ::Val{E}) where {T, E} = _type_scales_differ(T, E)

# A summed operand whose summands' weights differ in type (`2.0 * Rₕ(:l, v) +
# 3 * Rₕ(:r, v)`, `g * v + 0.5 * D₋ₓ(v)` with `g` a Float32 grid function) has a stencil
# whose weights differ in type from summand to summand, and the walk boxes it at every
# point even with two restricted summands. Each summand is brought to the type the
# summands' weights join to (`_type_value`), never narrowed below a weight of
# the spaces' element type `E`: `Int` with `Rational` on a `Float64` mesh go to `Float64`
# as `Int * Float64` does, `π` beside an `Int` on a Float32 mesh go to `Float32` as
# `π * 1f0` does, and a `Float64` literal beside an `Int` on a Float32 mesh takes the `Int`
# to `Float64`, so the entries keep the `Float64` they had and move only by the order of
# the products' rounding (39680 B before on a 7x9 grid for `0.1 * Rₕ(:l, v) + 3 * D₋ₓ(v) +
# Rₕ(:r, v) + Rₕ(:b, v)`). A summand's outermost constant scale is converted; any other
# summand off that type (unscaled, under a grid function or a `Ref` scale, both read live)
# takes a unit scale of it, `1.0 * (g * v)`, exact for every weight. A sum under a wrapper
# (`Rₕ(:c, 0.1 * v + 3 * D₋ₓ(v))`, a scale or a difference over one) is made uniform
# first, in place. A product gets here only if it holds a restriction or such an operand
# (`_needs_rewrite`), and an operand whose weights and scalars agree is returned untouched.
# Without a restriction the weights are widened the same way (9072 B before for `0.1 * v +
# 3 * D₋ₓ(v)` on a Float32 mesh, 9072 B for `g * v + 0.5 * D₋ₓ(v)`). `simplify_ast` keeps
# the literals (its folding reads them). A summand beside Float64 ones is computed in
# Float64, so on a Float32 mesh its entries differ from the summand assembled alone by up
# to about one Float32 eps relative (1.35e-7 for `D₋ₓ(2.0 * (Rₕ + Rₕ)) - D₋ₓ(3 * (Rₕ +
# Rₕ))` in 2D), and on a Float64 mesh by at most 3e-16; the element type is unchanged.
@inline _uniform_scales(op, ::Type{E}) where {E} = _sum_differs(op, Val(E)) ?
                                                   _widened(op, E) : op
@inline _widened(op, ::Type) = op
@inline _widened(op::UnaryWrapper, ::Type{E}) where {E} = _rewrap_inner(
    op, _uniform_scales(op.inner_op, E))
# Under a stencil node such a scale is converted to `_type_tap_scalar`'s type: `π` to
# `Float32(π)` on a Float32 mesh, the value `π * x` takes for every `Float32` `x`, so only
# an entry once computed in `Float64` from a leaf's `Int` weight moves, by about one
# Float32 rounding, and the matrix keeps its element type.
@inline _widened(op::StencilNode, ::Type{E}) where {E} = _rewrap_inner(
    op, _tap_scales(_uniform_scales(op.inner_op, E), E))
@inline _tap_scales(op, ::Type) = op
@inline _tap_scales(op::OperatorAdd, ::Type{E}) where {E} = OperatorAdd(
    _tap_scales(op.left_op, E), _tap_scales(op.right_op, E))
@inline _tap_scales(
    op::Union{RegionRestriction, GridFunctionScale}, ::Type{E}) where {E} = _rewrap_inner(
    op, _tap_scales(op.inner_op, E))
@inline _tap_scales(op::OperatorScale, ::Type{E}) where {E} = _tap_scaled(
    op, _tap_scalar(op, Val(E)), E)
@inline _tap_scaled(op, ::Type{Union{}}, ::Type{E}) where {E} = _rewrap_inner(
    op, _tap_scales(op.inner_op, E))
@inline _tap_scaled(op, ::Type{S}, ::Type{E}) where {S, E} = OperatorScale(
    convert(S, op.scalar), _tap_scales(op.inner_op, E))
@generated _tap_scalar(::T, ::Val{E}) where {T, E} = _type_tap_scalar(T, E)
@inline _widened(op::OperatorAdd, ::Type{E}) where {E} = _widen_summands(
    op, _joined_value_type(op, E), E)
# `_value_type` is read off the types in the world Bramble was loaded in, which has no `*`
# for a number type defined by a package loaded later (a `ForwardDiff.Dual`): it took
# `β * u + ∂ₙ(u)` to `Float64` and `convert` then failed. Julia's `@generated` does this,
# not Enzyme: no upstream issue. An outermost scalar whose type `promote_type`, read at
# run time, does not take to that type widens it, so the scale keeps its value; `π` beside
# an `Int` on a Float32 mesh fits `Float32` and keeps it.
@inline _joined_value_type(op, ::Type{E}) where {E} = _join_scalars(
    _value_type(op, Val(E)), op)
@inline _join_scalars(::Type{S}, op::OperatorAdd) where {S} = _join_scalars(
    _join_scalars(S, op.left_op), op.right_op)
@inline _join_scalars(::Type{S}, op::OperatorScale) where {S} = promote_type(
    _scalar_type(op.scalar), S)
@inline _join_scalars(::Type{S}, ::Any) where {S} = S
@inline _widen_summands(op::OperatorAdd, ::Type{S}, ::Type{E}) where {S, E} = OperatorAdd(
    _widen_summands(op.left_op, S, E), _widen_summands(op.right_op, S, E))
@inline function _widen_summands(op, ::Type{S}, ::Type{E}) where {S, E}
    x = _uniform_scales(op, E)
    return _on_target(x, Val(S), Val(E)) || !isbitstype(S) ? x : _to_value_type(x, S)
end
@inline _to_value_type(x::OperatorScale, ::Type{S}) where {S} = OperatorScale(
    convert(S, x.scalar), x.inner_op)
@inline _to_value_type(
    x::OperatorScale{D, <:Base.RefValue}, ::Type{S}) where {D, S} = OperatorScale(one(S), x)
@inline _to_value_type(x, ::Type{S}) where {S} = OperatorScale(one(S), x)

# With no restriction there is no split to gain, so weights joining to a type that is not
# bits are left as they are. Every product with a `BigFloat` allocates anyway, and an `Int`
# converted to one only adds allocations (56688 -> 106368 B for `big(0.1) * v +
# 3 * D₋ₓ(v)`). With a restriction a sum whose weights join to such a type keeps its
# summands' scalars (`_widen_summands`), while a sum under it is still made uniform:
# `D₋ₓ(big(2.0) * (Rₕ(:l, v) + Rₕ(:r, v))) + (1 // 3) * Rₕ(:c, v)` refilled 71808 B with
# `1 // 3` converted, 45888 B without, and `M₊ᵧ(big(2.0) * (2.0 * Rₕ(:l, v) +
# 3 * Rₕ(:r, v)))` 78144 B left whole, 42864 B made uniform.
function _widened_product(op::BilinearProduct{D, W}, ::Type{E}) where {D, W, E}
    l = _bits_uniform_scales(op.left_op, E)
    r = _bits_uniform_scales(op.right_op, E)
    return BilinearProduct{D, W}(op.inner, l, r)
end
_bits_uniform_scales(op, ::Type{E}) where {E} = isbitstype(_joined_value_type(op, E)) ?
                                                _uniform_scales(op, E) : op
# Scales still of several types after that would keep the walk boxing whatever the split
# does, and a split then only adds walks (45648 B against 39680 B on a Float32 mesh when it
# narrowed nothing and widened nothing), so it is skipped.
@inline _mixed_scales(op) = _scales_differ(op, _scale_type(op))

@inline _scale_type(op::OperatorScale) = _scalar_type(op.scalar)
@inline _scale_type(op::OperatorAdd) = promote_type(
    _scale_type(op.left_op), _scale_type(op.right_op))
@inline _scale_type(::Any) = Union{}
@inline _scalar_type(x) = typeof(x)
@inline _scalar_type(::Base.RefValue{S}) where {S} = S

@inline _scales_differ(op::OperatorScale, T) = _scalar_differs(op.scalar, T)
@inline _scales_differ(op::OperatorAdd, T) = _scales_differ(op.left_op, T) ||
                                             _scales_differ(op.right_op, T)
@inline _scales_differ(::Any, T) = false
@inline _scalar_differs(x, T) = typeof(x) !== T
@inline _scalar_differs(::Base.RefValue, T) = false

# How many restricted summands `op` holds, under any wrapper, as a bound on the stencil
# shapes it brings (at most `2^bits`). A restriction nested in another adds no shape: both
# answer `()` or the same full tuple. `g * (Rₕ(:l, v) + Rₕ(:r, v))` counts two.
@inline _shape_bits(op::RegionRestriction) = op.zero_stencil === nothing ?
                                             max(1, _shape_bits(op.inner_op)) :
                                             _shape_bits(op.inner_op)
@inline _shape_bits(op::UnaryWrapper) = _shape_bits(op.inner_op)
@inline _shape_bits(op::OperatorAdd) = _shape_bits(op.left_op) + _shape_bits(op.right_op)
@inline _shape_bits(::Any) = 0

# An operand's summands with every unprobed restriction over a sum holding a restriction
# distributed over it: `Rₕ(:c, v + Rₕ(:l, v))` is `Rₕ(:c, v) + Rₕ(:c, Rₕ(:l, v))`, entry for
# entry. Left whole, the restriction would be one summand of too many shapes to group. One
# over a sum holding none is one summand of one bit, and distributed it was two
# (`Rₕ(:c, 0.1 * v + 0.3 * D₋ₓ(v))` refilled 3600 B on a 7x9 grid).
@inline _expanded_summands(op) = _summands_of(op, Val(false))
@inline _summands_of(op::OperatorAdd, paired) = (
    _summands_of(op.left_op, paired)..., _summands_of(op.right_op, paired)...)
@inline function _summands_of(op::RegionRestriction, paired)
    op.zero_stencil === nothing && _holds_restriction(op.inner_op) || return (op,)
    return map(x -> _rewrap_inner(op, x), _summands_of(op.inner_op, paired))
end
# A difference, average, jump or shift is linear in its operand entry for entry, so one
# over a sum holding a restriction distributes the same way: `D₋ₓ(Rₕ(:c, v + Rₕ(:l, v)))`
# is `D₋ₓ(Rₕ(:c, v)) + D₋ₓ(Rₕ(:c, Rₕ(:l, v)))`, and `Mₓ(D₊ᵧ(Rₕ(:l, v) + Rₕ(:r, v)))` is
# `Mₓ(D₊ᵧ(Rₕ(:l, v))) + Mₓ(D₊ᵧ(Rₕ(:r, v)))` (gpena/Bramble.jl#759). An operand with no
# restriction is left whole, so an unrestricted one compiles nothing new. The node list,
# `StencilNode`, is the simplifier's too (node_family.jl). A scale between the node
# and the sum is distributed with it, so `D₋ₓ(2.0 * (Rₕ(:l, v) + Rₕ(:r, v)))` is
# `D₋ₓ(2.0 * Rₕ(:l, v)) + D₋ₓ(2.0 * Rₕ(:r, v))`. Left whole, the scaled sum boxed the
# fixed-length stencil of a difference over a restriction (16704 B on a 7x9 grid, 53424 B
# for `D₋ᵧ(D₊ᵧ(…))`, 52560 B for `Mₓ(D₊ᵧ(…))`; `D₋ₓ(g * (Rₕ(:l, u) + Rₕ(:r, u)))` on both
# sides 21600 B).
@inline function _summands_of(op::StencilNode, paired)
    _holds_restriction(op.inner_op) && !_whole_shift(op) || return (op,)
    return map(x -> _rewrap_inner(op, x), _scaled_summands(op.inner_op, paired))
end
# A shift whose operand holds a restriction directly over another (through scales) is kept
# whole: each piece is then a shift over that chain, whose restriction rule boxes past two
# levels (`S₊ₓ(Rₕ(:c, Rₕ(:c, Rₕ(:l, v))))` 13824 B on 7x9), so `S₊ₓ(Rₕ(:c, Rₕ(:c, v +
# Rₕ(:l, v))))` refilled 13824 B distributed and 0 B whole. A shift over one level of
# restriction still distributes.
@inline _whole_shift(op) = false
@inline _whole_shift(op::ShiftNode) = _nested_restriction(op.inner_op)
function _type_nested_restriction(T)
    T isa DataType || return false
    if T <: RegionRestriction
        I = fieldtype(T, :inner_op)
        while I isa DataType && I <: _Scale
            I = fieldtype(I, :inner_op)
        end
        I isa DataType && I <: RegionRestriction && return true
    end
    for p in T.parameters
        p isa Type && _type_nested_restriction(p) && return true
    end
    return false
end
precompile(_type_nested_restriction, (Any,))
@generated _nested_restriction(::T) where {T} = _type_nested_restriction(T)

# A constant scale over a sum holding a restriction distributes over it as a stencil node
# does, at an operand's top too: `g * (2.0 * (Rₕ(:l, v) + Rₕ(:r, v)))` on both sides
# refilled 7920 B with the constant scale left whole. A scalar that is not bits (a
# `BigFloat`, a `Ref`) is left whole: each piece then allocates its own products
# (`D₋ₓ(big(2) * (Rₕ(:l, v) + Rₕ(:r, v)))` 40704 B whole, 77856 B distributed).
@inline function _summands_of(op::OperatorScale, paired)
    isbits(op.scalar) && _holds_restriction(op.inner_op) || return (op,)
    return map(x -> _rewrap_inner(op, x), _summands_of(op.inner_op, paired))
end
# A `Ref` to a bits value distributes under a stencil node only, each piece reading it live:
# `D₋ₓ(r * (Rₕ(:l, v) + Rₕ(:r, v))) + 0.5 * v` refilled 29088 B whole, and fixed whole
# took its first `assemble` 0.66 s against 0.53 s distributed. Under a restriction
# (`Rₕ(:c, r * (Rₕ(:l, v) + Rₕ(:r, v) + v))`) the pieces boxed more than the whole.
@inline function _scaled_summands(op::OperatorScale{D, <:Base.RefValue}, paired) where {D}
    _bits_weight(op) && _holds_restriction(op.inner_op) || return (op,)
    return map(x -> _rewrap_inner(op, x), _summands_of(op.inner_op, paired))
end
# A grid function scale distributes only under a stencil node; at an operand's top it is
# `_product_summands`'s to distribute, with its own cap on the pieces.
@inline function _scaled_summands(op::GridFunctionScale, paired)
    _holds_restriction(op.inner_op) || return (op,)
    return map(x -> _rewrap_inner(op, x), _scaled_summands(op.inner_op, paired))
end
@inline _scaled_summands(op::OperatorAdd, paired) = (
    _scaled_summands(op.left_op, paired)..., _scaled_summands(op.right_op, paired)...)
@inline _scaled_summands(op, paired) = _summands_of(op, paired)
# With restricted summands on both sides (`paired`) an average or jump is left whole: each
# piece meets the other side's in a product of its own, and where those box anyway the
# split only adds walks. `innerₕ(Mₓ(D₊ᵧ(Rₕ(:l, u) + Rₕ(:r, u))), Mₓ(D₊ᵧ(Rₕ(:b, v) +
# Rₕ(:t, v))) + v)` refilled 157600 B against 130512 B.
@inline _summands_of(op::_AverageJumpNode, ::Val{true}) = (op,)
@inline _summands_of(op, paired) = (op,)

# A product's operand expanded as above, and a grid function scale over a sum holding a
# restriction distributed over its summands: `g * (Rₕ(:l, v) + Rₕ(:r, v))` is
# `g * Rₕ(:l, v) + g * Rₕ(:r, v)`, entry for entry. Left whole it is one summand of two
# bits, and on both sides four bits in one product boxed (11872 B on a 7x9 grid). Each
# scaled summand is rewrapped once, here, as a flat tuple the type-level grouping then
# sums: distributing it over the split products' nested sums instead took `form` 12.8 s
# to compile for `g * (Rₕ + Rₕ) + Rₕ`, and LLVM never finished over four summands.
@inline _product_summands(op::OperatorAdd, paired) = (
    _product_summands(op.left_op, paired)..., _product_summands(op.right_op, paired)...)
@inline function _product_summands(op::GridFunctionScale, paired)
    _holds_restriction(op.inner_op) || return (op,)
    return map(x -> _rewrap_inner(op, x), _product_summands(op.inner_op, paired))
end
@inline _product_summands(op, paired) = _summands_of(op, paired)
# Whether `_product_summands` distributes a scale in `op`, read off the tuple lengths.
@inline _scaled_sum(op, paired) = length(_product_summands(op, paired)) !=
                                  length(_summands_of(op, paired))

# The bits of `_expanded_summands(op)` summed, read off the types alone so the count folds
# to a constant.
@inline _vanishing_count(op::OperatorAdd) = _vanishing_count(op.left_op) +
                                            _vanishing_count(op.right_op)
@inline _vanishing_count(op::RegionRestriction) = op.zero_stencil === nothing ?
                                                  _restricted_bits(op.inner_op) :
                                                  _shape_bits(op)
@inline _vanishing_count(op) = _shape_bits(op)

# Each expanded summand of a restricted operand brings at least the restriction's bit.
@inline _restricted_bits(op::OperatorAdd) = _restricted_bits(op.left_op) +
                                            _restricted_bits(op.right_op)
@inline _restricted_bits(op::RegionRestriction) = op.zero_stencil === nothing ?
                                                  _restricted_bits(op.inner_op) :
                                                  max(1, _shape_bits(op))
@inline _restricted_bits(op) = max(1, _shape_bits(op))

# The grouping is decided by the summand types alone, at compile time, so the split infers
# its concrete result. Two restricted summands share a sum only when their types are the
# same: a scaled and an unscaled restriction have different stencil types, and a sum of the
# two boxes as three restricted summands do (`0.3 * Rₕ(:b, v) + Rₕ(:t, v)`). Summands of one
# type are paired in the order they come, up to `cap` bits a sum, and a summand of more bits
# takes a sum of its own; the summands with no bits join the first sum. Which sums come out
# depends on the types, not on the order the summands were written in.
#
# A difference reads its operand at two points, so one over a restricted difference has
# more stencil shapes than its restriction's bit says: `D₋ₓ(D₊ᵧ(Rₕ(:l, v)))` and its `:r`
# twin, paired in one sum, boxed (62496 B, gpena/Bramble.jl#759). An average or a jump
# reads several points too: `Mₓ(D₊ᵧ(Rₕ(:l, v)))` and `D₋ₓ(M₊ᵧ(Rₕ(:l, v)))` with their twins
# boxed 38304 B. Each such level over a restricted one adds a bit, so such a summand takes a
# sum of its own at any depth. A shift is a stencil node too (`StencilNode`, node_family.jl) and
# counts the same way.
#
# A restriction over such a summand adds a bit as well, as its `()` outside the region is
# one shape more. `Rₕ(:c, D₋ₓ(Rₕ(:l, v)))` and its `:r` twin in one sum boxed (32400 B on
# a 7x9 grid).
function _type_shape_bits(T, nested::Bool = true)
    if T <: RegionRestriction
        I = fieldtype(T, :inner_op)
        inner = _type_shape_bits(I, nested)
        fieldtype(T, :zero_stencil) === Nothing || return inner
        nested && inner > 0 && _type_restricted_stencil(I) && return inner + 1
        return max(1, inner)
    elseif nested && T <: StencilNode
        I = fieldtype(T, :inner_op)
        inner = _type_shape_bits(I)
        return inner > 0 && _type_restricted_stencil(I) ? inner + 1 : inner
    elseif T <: UnaryWrapper
        return _type_shape_bits(fieldtype(T, :inner_op), nested)
    elseif T <: OperatorAdd
        return _type_shape_bits(fieldtype(T, :left_op), nested) +
               _type_shape_bits(fieldtype(T, :right_op), nested)
    end
    return 0
end

# Whether `T` holds, under any wrapper or sum, a difference, average, jump or shift over a
# restriction.
function _type_restricted_stencil(T)
    if T <: StencilNode
        return _type_shape_bits(fieldtype(T, :inner_op)) > 0
    elseif T <: UnaryWrapper
        return _type_restricted_stencil(fieldtype(T, :inner_op))
    elseif T <: OperatorAdd
        return _type_restricted_stencil(fieldtype(T, :left_op)) ||
               _type_restricted_stencil(fieldtype(T, :right_op))
    end
    return false
end
# The same count at run time, read off the type, so a linear form walks two such summands
# apart (`_unit_bits`): walked as one, `D₋ₓ(D₊ᵧ(Rₕ(:l, v) + Rₕ(:r, v)))` boxed.
@generated _shape_bits(::T) where {T <: StencilNode} = _type_shape_bits(T)

# `T` with every scale and restriction around it peeled off: what a summand's full stencil
# is built from, entry for entry, so two summands with the same core have stencils of the
# same length.
function _type_core(T)
    while T <: Union{OperatorScale, GridFunctionScale, RegionRestriction}
        T = fieldtype(T, :inner_op)
    end
    return T
end

# With restricted summands on both sides (`cap == 1`), every product's stencil length is
# one of a left length times a right one, and past three distinct lengths the walk's
# `Union` widens to `Tuple{Vararg}` and boxes at every point. A restricted summand alone
# brings `0` or `q` entries; a plain summand of `p` entries beside it brings `p` or `p + q`,
# and only `q == p` keeps the lengths on both sides at `n` and `2n`, three products in all.
# So a lone plain summand joins a restriction of its own core (`u + Rₕ(:l, u)`, a scale on
# either allowed), and otherwise the plain summands take a sum of their own:
# `v + Rₕ(:t, D₋ₓ(v))`, `D₋ₓ(u) + D₋ₓ(Rₕ(:l, u))` and `u + D₋ₓ(u) + Rₕ(:l, u)` boxed
# 11152 B to 16704 B (gpena/Bramble.jl#759).
function _joins_restriction(P, K)
    while K <: _Scale
        K = fieldtype(K, :inner_op)
    end
    return K <: RegionRestriction && _type_core(K) === _type_core(P)
end

# The summands of `Ts` (indices) as groups: one per sum, the plain summands (no bits)
# joining the first group, or, both sides restricted and `separate` set, as
# `_joins_restriction` allows.
function _type_groups(Ts::Vector{Any}, cap::Int, separate::Bool, nested::Bool = true)
    # Plain loops over plain vectors: compiled once into the package image (`precompile`
    # below), with no closure or generator of its own left to compile per session.
    plain = Int[]
    kinds = Any[]
    members = Vector{Int}[]
    for i in 1:length(Ts)
        if _type_shape_bits(Ts[i], nested) == 0
            push!(plain, i)
            continue
        end
        k = findfirst(isequal(Ts[i]), kinds)
        if k === nothing
            push!(kinds, Ts[i])
            push!(members, [i])
        else
            push!(members[k], i)
        end
    end
    groups = Vector{Int}[]
    firsts = Int[]
    for k in 1:length(kinds)
        per = max(1, cap ÷ _type_shape_bits(kinds[k], nested))
        same = members[k]
        push!(firsts, length(groups) + 1)
        for j in 1:per:length(same)
            push!(groups, same[j:min(j + per - 1, length(same))])
        end
    end
    isempty(groups) && return [plain]
    if isempty(plain) || cap > 1 || !separate
        groups[1] = vcat(plain, groups[1])
        return groups
    end
    if length(plain) == 1
        for k in 1:length(kinds)
            if _joins_restriction(Ts[plain[1]], kinds[k])
                groups[firsts[k]] = vcat(plain, groups[firsts[k]])
                return groups
            end
        end
    end
    return pushfirst!(groups, plain)
end

function _sum_expr(name::Symbol, idx::Vector{Int})
    ex = :($name[$(idx[1])])
    for i in idx[2:end]
        ex = :(OperatorAdd($ex, $name[$i]))
    end
    return ex
end

# A one-sided operand's nested-difference bits (`_type_shape_bits`) can give it more than
# the 16 sums a product splits into (seventeen `D₋ₓ(D₊ᵧ(Rₕ(s, v)))`), and the product would
# then stay whole (3413584 B against 673104 B paired); it is then paired as before them.
function _groups_expr(Ts::Vector{Any}, cap::Int, separate::Bool)
    groups = _type_groups(Ts, cap, separate)
    length(groups) > 16 && (groups = _type_groups(Ts, cap, separate, false))
    ex = Expr(:tuple)
    for g in groups
        push!(ex.args, _sum_expr(:ts, g))
    end
    return ex
end

# The products are summed as a balanced tree, in the same order: a left-deep sum's node
# types hold their whole subtree, of total size quadratic in the product count, and every
# walk over the form is inferred over them. A grid function scale's type is long, and
# sixteen scaled pieces summed left-deep took the first `assemble` 4.6 s.
function _product_sum_expr(D::Int, W, Ls::Vector{Any}, Rs::Vector{Any})
    exs = Any[:(BilinearProduct{$D, $W, $(Ls[i]), $(Rs[j])}(op.inner, ls[$i], rs[$j]))
              for i in 1:length(Ls) for j in 1:length(Rs)]
    while length(exs) > 1
        exs = Any[k < length(exs) ? :(OperatorAdd($(exs[k]), $(exs[k + 1]))) : exs[k]
                  for k in 1:2:length(exs)]
    end
    return exs[1]
end

# The generators below run this Julia code at compile time; compiled into the package
# image, it does not cost the first restricted `form` of a session its own compilation.
precompile(_type_groups, (Vector{Any}, Int, Bool, Bool))
precompile(_type_shape_bits, (Any, Bool))
precompile(_type_restricted_stencil, (Any,))
precompile(_type_core, (Any,))
precompile(_joins_restriction, (Any, Any))
precompile(_sum_expr, (Symbol, Vector{Int}))
precompile(_groups_expr, (Vector{Any}, Int, Bool))
precompile(_product_sum_expr, (Int, Any, Vector{Any}, Vector{Any}))

# `ts`'s summands regrouped into the sums `_type_groups` gives, as a tuple of operands.
@generated _operand_groups(ts::Tuple, ::Val{cap}, ::Val{separate}) where {cap, separate} = _groups_expr(
    collect(ts.parameters), cap, separate)
# A linear form's one side has a cap of 2, where `separate` changes nothing.
@inline _operand_groups(ts::Tuple, cap::Val) = _operand_groups(ts, cap, Val(false))

# The sum of one product per pair of a left and a right group.
@generated _product_sum(op::BilinearProduct{D, W}, ls::Tuple, rs::Tuple) where {D, W} = _product_sum_expr(
    D, W, collect(ls.parameters), collect(rs.parameters))
