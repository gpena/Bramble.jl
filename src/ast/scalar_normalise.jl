# scalar_normalise.jl

# Real coefficients converted once (#912), moved out of `bilinear.jl`.

# --- Real coefficients converted once (gpena/Bramble.jl#912) ------------------------ #
#
# On a Float64 space a constant scale whose scalar is a Base `AbstractFloat`, `Irrational`
# or `Rational` is stored as a `Float64`: `2.0f0`, `π`, `1 // 2` and `2.0` give one AST
# type and `assemble` compiles once for them. That keeps the matrix bit for bit only where
# the scalar's first product is with a `Float64`, which holds in a form where
#
#   - every leaf of both spaces is a `Float64` one (a Float32 component of `W × Wf` meets
#     `1 // 3` as a `Float32`): on a Float32 mesh `1 // 3` beside a `2.0` (the term
#     widened to `Float64`) and `π` on a transposed pair (`_term_scale`, symmetry.jl, forms
#     `π * true` in `Float64`) were each rounded once, in `Float64`;
#   - no product meets two constant scales, an `Int` or a `Ref` among them: the scalars
#     then multiply each other first (`2.0f0 * (1 // 3)` is a `Float32`), and two nested
#     `Rational`s, which `simplify_ast` never folds (#633), partner a transposed term by
#     their exact product (`_same_scalings`), `(A / 3) / 3` with `A' / 9`;
#   - every scalar promotes with `Float64` to `Float64` (no `BigFloat`, complex or dual
#     one) and every data value is a `Float64` (no function thunk, whose type is unknown):
#     a `Float32` grid function times `π` is a `Float32`.
#
# Any other form is kept as built, its scalars of every type. `form` runs this after
# `simplify_ast`, whose folding is then as it was, and before
# `_split_restricted_products`, whose type questions then see one scalar type. All of it
# is read off the type, so a form left as built comes back as itself and compiles nothing
# past the question.
#
# Only Base's own fixed numbers convert, the set `_ConstantNumber` (bilinear_traversal.jl)
# trusts for #876: an `Irrational` takes any symbol and a user's may read a global
# (test/ghost/allocations.jl), and a user's `AbstractFloat` may too, so freezing either at
# `form` would hide a later change of its value.
const _LooseScalar = Union{Float16, Float32,
    Rational{<:Union{Int8, Int16, Int32, Int64, Int128, UInt8, UInt16, UInt32, UInt64,
        UInt128}}, Irrational{:π}, Irrational{:ℯ}, Irrational{:γ}, Irrational{:φ},
    Irrational{:catalan}}

# Whether `T` holds a constant scale whose scalar is a `_LooseScalar` other than `Float64`.
function _type_loose_scalars(T)
    T isa DataType || return false
    if T <: OperatorScale
        S = T.parameters[2]
        S isa Type && S <: _LooseScalar && S !== Float64 && return true
    end
    for p in T.parameters
        p isa Type && _type_loose_scalars(p) && return true
    end
    return false
end

# The most constant scales any product of `T` meets: those around it and on its two sides.
function _type_scale_depth(T)
    T isa DataType || return 0
    T <: OperatorScale && return 1 + _type_scale_depth(T.parameters[3])
    T <: Union{BilinearProduct, LinearProduct} && return _type_scale_depth(T.parameters[3]) +
           _type_scale_depth(T.parameters[4])
    return maximum(p -> p isa Type ? _type_scale_depth(p) : 0, T.parameters; init = 0)
end

# Whether every scalar of `T` promotes with `Float64` to `Float64` and every data value
# of `T` is a `Float64`. A sign `_MinusOne` counts as the `Int` `-1` it is lowered to.
function _float64_scalar(S)
    S === _MinusOne && return true
    S isa DataType || return false
    S <: Base.RefValue && return _float64_scalar(S.parameters[1])
    return S <: Real && promote_type(Float64, S) === Float64
end
function _float64_data(V)
    V === Float64 && return true
    return V isa DataType && V <: AbstractArray && eltype(V) === Float64
end
function _type_float64_values(T)
    T isa DataType || return true
    T <: Union{SourceFunction, DiracSource} && return false
    T <: OperatorScale && !_float64_scalar(T.parameters[2]) && return false
    T <: GridFunctionScale && !_float64_data(T.parameters[2]) && return false
    T <: SourceVector && !_float64_data(T.parameters[2]) && return false
    T <: SourceConstant && !_float64_data(T.parameters[2]) && return false
    for p in T.parameters
        p isa Type && !_type_float64_values(p) && return false
    end
    return true
end
precompile(_type_loose_scalars, (Any,))
precompile(_type_scale_depth, (Any,))
precompile(_type_float64_values, (Any,))
@generated _normalisable(::T, ::Val{E}) where {T, E} = E === Float64 &&
                                                       _type_loose_scalars(T) &&
                                                       _type_scale_depth(T) <= 1 &&
                                                       _type_float64_values(T)

# The element type every leaf space of `Wₕ` has, `Nothing` where two differ: a composite's
# `eltype` is its first leaf's, so `W × Wf` answers `Float64` for its Float32 component.
@inline _leaf_eltype(Wₕ) = eltype(Wₕ)
@inline _leaf_eltype(Wₕ::CompositeGridSpace) = _join_eltype(map(_leaf_eltype, Wₕ.spaces)...)
@inline _join_eltype(T) = T
@inline _join_eltype(T, U, rest...) = T === U ? _join_eltype(T, rest...) : Nothing

# `ast` with its signs lowered and its loose scalars converted where that keeps the matrix
# (above), in one walk (`_lower_scalars`, simplifier.jl), for spaces whose every leaf has
# element type `E` (`Nothing` where two leaves' differ). Decided on the tree before its
# signs are lowered, which `_float64_scalar` counts as the `Int` `-1` they become. `::Bool`:
# JET saw a runtime dispatch on an `Any` operand here (#913); every method is `Bool`.
@inline _normalise_scalars(ast, ::Type{E}) where {E} = _lower_scalars(
    ast, Val(_normalisable(ast, Val(E))::Bool))
@inline _lowered_scalar(c::_LooseScalar, ::Val{true}) = Float64(c)

