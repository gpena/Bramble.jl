# inner_plus_builders.jl

# The `inner₊` builders, moved out of `inner.jl`. It sits before `inner.jl`.

# There is deliberately no `innerₕ` over gradient tuples. `inner₊` has one because its
# weights are directional and the tuple is what supplies the directions; `InnerH` carries a
# single weight, so summing the components is a plain sum with nothing to infer, and it is
# written out at the call site rather than hidden behind the same spelling as the scalar
# product.

"""
    inner₊(left::LazyOp{1}, right::LazyOp{1}; markers = ())
    inner₊(left::NTuple{D,LazyOp{D}}, right::NTuple{D,LazyOp{D}}; markers = ()) where D

Constructs a symbolic modified \$L^2_+\$ inner product between `left` and `right`.

`markers` restricts the sum as it does for [`innerₕ`](@ref).
"""
function inner₊(
        left::NTuple{D, LazyOp{D}},
        right::NTuple{D, LazyOp{D}};
        markers::NTuple{N, Symbol} = NTuple{0, Symbol}()
) where {D, N}
    return inner_plus(left, right; markers = markers)
end

"""
    inner₊(left::BackwardDifference{D,Dim}, right::BackwardDifference{D,Dim}) -> LazyOp{D}

`inner₊` of two backward differences taken along the same direction, which is the weight
the product carries: `InnerPlus{Dim}`.

In one dimension there is only one direction, so `inner₊(left, right)` already answers.
Above one dimension a bare `inner₊` of two operators names no direction, and the
weights are directional: the direction is read off the nodes. This is what makes
`inner₊(D₋ₓ(u), D₋ₓ(v))` mean what it reads as.

Backward differences only, as everywhere `inner₊` meets a difference: the weights are those
of the summation-by-parts identity, which pairs them with a backward difference.

Constructs a `LinearProduct` (source × test) if `left` is source-only ([`_is_source_only`](@ref)),
or a `BilinearProduct` otherwise, matching [`innerₕ`](@ref).

`markers` restricts the sum as it does for [`innerₕ`](@ref).
"""
function inner₊(
        left::BackwardDifference{D, Dim},
        right::BackwardDifference{D, Dim};
        markers::NTuple{N, Symbol} = NTuple{0, Symbol}()
) where {D, Dim, N}
    return _inner(InnerPlus{Dim}(), left, right, markers)
end

"""
    inner₊(left::LazyOp{D}, right::LazyOp{D}) -> LazyOp{D}

Symbolic `inner₊` of two operators neither of which names a direction.

In one dimension there is only one direction to name, so this is the product, with weight
`InnerPlus{1}`. Above one dimension the weights are directional and nothing here supplies
the direction, so it throws an `ArgumentError`.

`markers` restricts the sum as it does for [`innerₕ`](@ref).
"""
function inner₊(
        left::LazyOp{D}, right::LazyOp{D}; markers::NTuple{N, Symbol} = NTuple{0, Symbol}()
) where {D, N}
    return _inner₊_same_dim(Val(D), left, right, markers)
end

# Split on `Val(D)`: an `inner₊(::LazyOp{1}, ::LazyOp{1})` method would be ambiguous at
# `D = 1` with the `BackwardDifference{D,Dim}` pair above.
function _inner₊_same_dim(::Val{1}, left, right, markers::NTuple{N, Symbol}) where {N}
    return _inner(InnerPlus{1}(), left, right, markers)
end

function _inner₊_same_dim(::Val{D}, left, right, markers::NTuple{N, Symbol}) where {D, N}
    return _inner₊_no_direction(left, right, D)
end

@noinline function _inner₊_no_direction(left, right, D::Int)
    throw(
        ArgumentError(
        "inner₊ of two symbolic operators in $D dimensions names no direction, and its " *
        "weights are directional. Write inner₊ₓ, inner₊ᵧ or inner₊₂ for a specific one, " *
        "pass gradient tuples such as inner₊(∇ₕ(u), ∇ₕ(v)) to sum over all of them, or " *
        "difference both sides along the same direction as in inner₊(D₋ₓ(u), D₋ₓ(v)). " *
        "Got $(typeof(left)) and $(typeof(right)).",
    ),
    )
end

"""
    inner₊(left::LazyOp{D}, right::BackwardDifference{D,Dim}) -> LazyOp{D}
    inner₊(left::BackwardDifference{D,Dim}, right::LazyOp{D}) -> LazyOp{D}

`inner₊` where one side is a backward difference and the other is not: the difference names
the direction, so the product carries `InnerPlus{Dim}`.

This is what `inner₊(u, D₋ₓ(v))` means: the common form, and the one the coupled
pressure-velocity terms are written in, `inner₊(p, D₋ₓ(v[1]))` with `p` a symbolic scalar
field. It is not restricted to indexed leaves: a plain `TrialFunction` reads the
direction off the difference just as an `IndexedTrialFunction` does.

Backward differences only, as everywhere `inner₊` meets a difference.

A `Function`, `Number` or `VectorElement` on the left is the source it stands for and reads
its direction the same way, so above one dimension `inner₊(f, v)` throws.

A `LinearProduct` if `left` is source-only ([`_is_source_only`](@ref)), a `BilinearProduct`
otherwise, matching [`innerₕ`](@ref).

`markers` restricts the sum as it does for [`innerₕ`](@ref).
"""
function inner₊(
        left::LazyOp{D},
        right::BackwardDifference{D, Dim};
        markers::NTuple{N, Symbol} = NTuple{0, Symbol}()
) where {D, Dim, N}
    return _inner(InnerPlus{Dim}(), left, right, markers)
end
function inner₊(
        left::BackwardDifference{D, Dim},
        right::LazyOp{D};
        markers::NTuple{N, Symbol} = NTuple{0, Symbol}()
) where {D, Dim, N}
    return _inner(InnerPlus{Dim}(), left, right, markers)
end

"""
    inner₊(left::BackwardDifference{D,Dim1}, right::BackwardDifference{D,Dim2}) where {D,Dim1,Dim2}

Rejects `inner₊` of two backward differences taken along *different* directions.

Each side names a direction and they disagree, so there is no one weight the product
carries. This also has to be written out rather than left to dispatch: with a difference on
either side, the two single-sided methods above tie, and the pair would be an ambiguity
rather than an error the caller can read.
"""
@noinline function inner₊(
        left::BackwardDifference{D, Dim1},
        right::BackwardDifference{D, Dim2};
        markers::NTuple{M, Symbol} = NTuple{0, Symbol}()
) where {D, Dim1, Dim2, M}
    throw(
        ArgumentError(
        "inner₊ of backward differences along different directions ($Dim1 and $Dim2) " *
        "names no single weight. Difference both sides along the same direction, or " *
        "write inner₊ₓ, inner₊ᵧ or inner₊₂ for the one you mean.",
    ),
    )
end

"""
    inner₊(left::Tuple{Vararg{Tuple}}, right::Tuple{Vararg{Tuple}}; markers = ())

Vector-field `inner₊`: sums per-component inner products.
Used when `left` and `right` are **tuples of gradient tuples**, e.g.
`inner₊(∇ₕ(components(u)), ∇ₕ(components(v)))` where `u` is a velocity.
Each element pair `(left[k], right[k])` is a `D`-tuple of `LazyOp` (a gradient),
which dispatches to the existing `inner₊(::NTuple{D,LazyOp}, ::NTuple{D,LazyOp})`.

`inner₊(∇ₕ(u), ∇ₕ(v))` on a composite `u` and `v` builds the same sum, in the same order.
There `∇ₕ` returns its rows in a `Bramble._GradientRows`, which takes this method too, as
does one side in it and the other a plain tuple.

The rows may differ in type (`∇ₕ((u(1) + u(2), u(2)))`), but both sides need the same
number of them, or it throws a `DimensionMismatch` naming both counts.

This overload is intentionally restricted to tuples of tuples so it does **not**
interfere with `inner₊(NTuple{D,VectorElement}, NTuple{D,VectorElement})` handled by
the `@generated` method in `inner_product.jl`. That restriction is what separates this
file's symbolic family from that file's numeric one; it is asserted in
`test/form/inner_products.jl`, testset "Symbolic and numeric families stay apart".

`markers` restricts the whole sum, not each component separately, as it does for
[`innerₕ`](@ref).
"""
function inner₊(
        left::Tuple{Vararg{Tuple}},
        right::Tuple{Vararg{Tuple}};
        markers::NTuple{M, Symbol} = NTuple{0, Symbol}()
) where {M}
    length(left) == length(right) || _inner₊_row_count_mismatch(length(left), length(right))
    return _restrict_by_markers(foldl(+, map(inner₊, left, right)), markers)
end

@noinline function _inner₊_row_count_mismatch(nl::Int, nr::Int)
    throw(
        DimensionMismatch(
        "inner₊ of tuples of gradient tuples needs as many rows on each side, got " *
        "$nl on the left and $nr on the right.",
    ),
    )
end

# The gradients of a composite trial and test function (difference.jl) are the tuple they
# hold, so they give the sum above.
function inner₊(
        left::_GradientRows, right::_GradientRows;
        markers::NTuple{M, Symbol} = NTuple{0, Symbol}()
) where {M}
    return inner₊(Tuple(left), Tuple(right); markers)
end
function inner₊(
        left::_GradientRows, right::Tuple; markers::NTuple{M, Symbol} = NTuple{0, Symbol}()
) where {M}
    return inner₊(Tuple(left), right; markers)
end
function inner₊(
        left::Tuple, right::_GradientRows; markers::NTuple{M, Symbol} = NTuple{0, Symbol}()
) where {M}
    return inner₊(left, Tuple(right); markers)
end

# ==============================================================================
# The general staggered-set entry point, inner₊(u, v, Val(S))
# ==============================================================================

"""
    inner₊(left::LazyOp{D}, right::LazyOp{D}, ::Val{S}; markers = ()) where {D, S}

Constructs the symbolic modified \$L^2_+\$ inner product staggered in the direction set
`S ⊆ 1:D` (gpena/Bramble.jl#115, #234): the weight at grid index `I` is
``\\prod_{d \\in S} h_d(I_d) \\cdot \\prod_{d \\notin S} h_d(I_d + 1/2)``, matching
[`weights`](@ref)`(Wₕ, Val(S))`.

This is the general entry point [`innerₕ`](@ref) (`S = ()`) and
[`inner₊ₓ`](@ref)/[`inner₊ᵧ`](@ref)/[`inner₊₂`](@ref) (`S` a singleton) are aliases of: for
those two shapes it builds exactly the same [`InnerH`](@ref)/[`InnerPlus`](@ref) node they
do, not a new node under a shared name, so a term written either way folds the same way in
the simplifier and resolves to the same `which(inner₊, ...).file`. Every other `S`
(`|S| ≥ 2`) builds an [`InnerPlusSet`](@ref) node, whose weight at assembly comes from the
lazy `SeparableWeights` [`weights`](@ref)`(Wₕ, Val(S))` returns for those sets.

`S` must be a subset of `1:D` with no axis repeated, and is accepted in any order --
`Val((1,2))` and `Val((2,1))` build the identical node. Its entries may be any integer type
but `Bool` (`Val((Int32(1), Int32(2)))` builds the node `Val((1, 2))` does); a `Bool` entry
throws an `ArgumentError`.

Constructs a `LinearProduct` if `left` is source-only ([`_is_source_only`](@ref)), a
`BilinearProduct` otherwise, matching [`innerₕ`](@ref).

`markers` restricts the sum as it does for [`innerₕ`](@ref).

# Examples

```julia
inner₊(u, v, Val((1, 2)))      # xy-edge centres in 3D, an ε_{12}-style placement
inner₊(u, v, Val((1, 2, 3)))   # cell centres in 3D, a divₕ-style placement
inner₊(u, v, Val(()))          # what innerₕ(u, v) is
inner₊(u, v, Val((1,)))        # what inner₊ₓ(u, v) is
```
"""
@inline function inner₊(
        left::LazyOp{D}, right::LazyOp{D}, ::Val{S};
        markers::NTuple{N, Symbol} = NTuple{0, Symbol}()
) where {D, S, N}
    return _inner₊_val(left, right, Val(D), Val(S), markers)
end

# `S = ()` is innerₕ's own weight -- routed to InnerH rather than InnerPlusSet{()}, so the
# two spellings are the same node (see InnerPlusSet's docstring for why that matters).
@inline _inner₊_val(left, right, ::Val{D}, ::Val{()}, markers) where {D} = _inner(InnerH(), left, right, markers)

# `map(Int, S)` after the check makes `Val((Int32(1), Int32(2)))` the node `Val((1, 2))`
# builds, as `Int(Dim)` does for every other direction (gpena/Bramble.jl#689).
@inline function _inner₊_val(left, right, ::Val{D}, ::Val{S}, markers) where {D, S}
    _check_staggered_set(Val(D), Val(S))
    Sᵢ = map(Int, S)
    return _inner₊_val(left, right, Val(D), Val(Sᵢ), Val(length(Sᵢ)), markers)
end

# A singleton `S` is inner₊ₓ/ᵧ/₂'s own weight -- routed to InnerPlus{only(S)} rather than
# InnerPlusSet{S}, for the same reason as the `S = ()` case above.
@inline _inner₊_val(left, right, ::Val{D}, ::Val{S}, ::Val{1}, markers) where {D, S} = _inner(
    InnerPlus{only(S)}(), left, right, markers
)

# `|S| >= 2`: genuinely a new node, since neither InnerH nor InnerPlus{Dim} names more than
# one (or zero) directions. `_canonical_set` sorts `S` so the node built from `Val((1,2))`
# and `Val((2,1))` is the same type.
@inline function _inner₊_val(left, right, ::Val{D}, ::Val{S}, ::Val{K}, markers) where {D, S, K}
    return _inner(InnerPlusSet{_canonical_set(S)}(), left, right, markers)
end

# Each entry's type is checked first: `true == 1`, so `Val((true,))` would pass the range
# check alone and stand for the first axis (gpena/Bramble.jl#861).
@inline function _check_staggered_set(::Val{D}, ::Val{S}) where {D, S}
    foreach(_check_direction_type, S)
    (allunique(S) && all(d -> 1 <= d <= D, S)) || _throw_invalid_staggered_set(S, D)
    return nothing
end

@noinline function _throw_invalid_staggered_set(S, D)
    throw(
        ArgumentError(
        "inner₊(u, v, Val(S)) got S = $S, which is not a subset of 1:$D with no repeated " *
        "axes: every entry of S must be between 1 and the space's dimension ($D), and name " *
        "each axis at most once.",
    ),
    )
end

# `D <= 3` everywhere in this package (`dim(Wₕ)` is documented 1, 2 or 3), so a valid `S`
# (checked above: distinct entries, each in `1:D`) never has more than 3 entries -- these
# two are the only arities `_canonical_set` needs, both allocation-free sorting networks
# rather than a generic `sort`, since this runs once per `form(...)` call, not per point,
# but still on the same "no unnecessary allocation" footing as the rest of this file.
@inline _canonical_set(S::NTuple{2, Int}) = S[1] < S[2] ? S : (S[2], S[1])

@inline function _canonical_set(S::NTuple{3, Int})
    a, b, c = S
    a, b = a < b ? (a, b) : (b, a)
    b, c = b < c ? (b, c) : (c, b)
    a, b = a < b ? (a, b) : (b, a)
    return (a, b, c)
end

"""
    inner₊ₓ(left::LazyOp{D}, right::LazyOp{D}) where D
    inner₊ᵧ(left::LazyOp{D}, right::LazyOp{D}) where D
    inner₊₂(left::LazyOp{D}, right::LazyOp{D}) where D

Constructs directional modified \$L^2_+\$ inner products in x, y, and z directions.

A `LinearProduct` if `left` is *source-only* ([`_is_source_only`](@ref)), a `BilinearProduct`
otherwise, exactly as [`innerₕ`](@ref) decides.

`markers` restricts the sum as it does for [`innerₕ`](@ref).

A direction beyond `D` throws an `ArgumentError` at the call: `inner₊ᵧ` in 1D, `inner₊₂`
below 3D.
"""
function inner₊ₓ(
        left::LazyOp{D}, right::LazyOp{D}; markers::NTuple{N, Symbol} = NTuple{0, Symbol}()
) where {D, N}
    return _inner(InnerPlus{1}(), left, right, markers)
end
function inner₊ᵧ(
        left::LazyOp{D}, right::LazyOp{D}; markers::NTuple{N, Symbol} = NTuple{0, Symbol}()
) where {D, N}
    return _inner(InnerPlus{2}(), left, right, markers)
end
function inner₊₂(
        left::LazyOp{D}, right::LazyOp{D}; markers::NTuple{N, Symbol} = NTuple{0, Symbol}()
) where {D, N}
    return _inner(InnerPlus{3}(), left, right, markers)
end

"""
    inner₊(left::LazyOp{D}, right::LazyOp{D}, d; markers = ()) where D

Constructs [`inner₊ₓ`](@ref)/[`inner₊ᵧ`](@ref)/[`inner₊₂`](@ref)`(left, right; markers)`,
selected by `d`: an `Integer` (`1`, `2` or `3`) or a `Symbol` (`:x`, `:y` or `:z`)
(gpena/Bramble.jl#341).

This is the preferred spelling: `inner₊(D₋ₓ(u), D₋ₓ(v), :x)` over
`inner₊ₓ(D₋ₓ(u), D₋ₓ(v))`, which stays reachable as a plain alias.

An `Integer` outside `1:3` throws a `BoundsError`; a `Bool`, or a `Symbol` that is not
`:x`/`:y`/`:z`, throws an `ArgumentError`, as does a direction beyond `D` (`inner₊(u, v, 2)`
in 1D).

The numeric twin, for the same selector against grid functions rather than operators, is
[`inner₊`](@ref)`(uₕ, vₕ, d)` (`src/space/inner_product.jl`), which also documents how
`inner₊` destructures and indexes (`ix, iy, iz = inner₊`, `inner₊[:x]`) into the same three
aliases this method dispatches to.
"""
@inline function inner₊(
        left::LazyOp{D}, right::LazyOp{D}, d::Integer;
        markers::NTuple{N, Symbol} = NTuple{0, Symbol}()
) where {D, N}
    _check_direction_type(d)   # `true == 1` would otherwise build InnerPlus{1} (#861)
    d == 1 && return _inner(InnerPlus{1}(), left, right, markers)
    d == 2 && return _inner(InnerPlus{2}(), left, right, markers)
    d == 3 && return _inner(InnerPlus{3}(), left, right, markers)
    _throw_inner_plus_bounds(d)
end

@inline function inner₊(
        left::LazyOp{D}, right::LazyOp{D}, s::Symbol;
        markers::NTuple{N, Symbol} = NTuple{0, Symbol}()
) where {D, N}
    return inner₊(left, right, _dim_index(s); markers = markers)
end

@inline function source_number(l::Number, ::Val{D}) where {D}
    return SourceConstant{D, typeof(l)}(l)
end

# Linear forms (e.g. innerₕ(f, v) where f is a Function, Number, or VectorElement and v is
# TestFunction), one method per product. `markers` restricts each the same way it does the
# bilinear forms above: a mask on which grid points the source term contributes to at all.
# `inner_Γ`'s names faces instead, held in its weight, so nothing is restricted there. The
# composite `VectorElement` methods (ast/component.jl) are more specific and take theirs.
for (f, w, typed) in (
    (:innerₕ, :(InnerH()), true),
    (:inner₊ₓ, :(InnerPlus{1}()), true),
    (:inner₊ᵧ, :(InnerPlus{2}()), true),
    (:inner₊₂, :(InnerPlus{3}()), true),
    (:inner_Γ, :(InnerGamma{_label_set(markers)}()), false)
)
    kw = typed ? Expr(:kw, :(markers::NTuple{N, Symbol}), :(NTuple{0, Symbol}())) :
         Expr(:kw, :markers, :(()))
    params = typed ? (:D, :N) : (:D,)
    restrict = typed ? :markers : :(())
    @eval function $f(
            l::Union{Function, Number, VectorElement}, r::LazyOp{D}; $kw
    ) where {$(params...)}
        return _inner_source($w, l, r, $restrict)
    end
end

# A bare source is the source node it stands for, so the direction comes from the same
# LazyOp methods that spelling uses: a backward difference on the right names it, and
# above one dimension nothing else does.
function inner₊(
        l::Union{Function, Number, VectorElement}, r::LazyOp{D};
        markers::NTuple{N, Symbol} = NTuple{0, Symbol}()
) where {D, N}
    return inner₊(_as_source(l, Val(D)), r; markers = markers)
end

function inner₊(
        l::NTuple{D, Function},
        r::NTuple{D, LazyOp{D}};
        markers::NTuple{N, Symbol} = NTuple{0, Symbol}()
) where {D, N}
    return _inner_source_tuple(l, r, markers)
end
function inner₊(
        l::NTuple{D, Number},
        r::NTuple{D, LazyOp{D}};
        markers::NTuple{N, Symbol} = NTuple{0, Symbol}()
) where {D, N}
    return _inner_source_tuple(l, r, markers)
end
@inline function inner₊(
        l::NTuple{D, VectorElement},
        r::NTuple{D, LazyOp{D}};
        markers::NTuple{N, Symbol} = NTuple{0, Symbol}()
) where {D, N}
    if all(is_symbolic, r)
        return _inner_source_tuple(l, r, markers)
    else
        return _inner₊_numeric_tuple_unsupported(r)
    end
end

# The right-hand side in this branch carries no trial or test function, so there is
# nothing for the product to be a form in: `∇ₕ(IdentityOperator(Wₕ))` has no argument to
# differentiate.
@noinline function _inner₊_numeric_tuple_unsupported(r)
    throw(
        ArgumentError(
        "inner₊ of a tuple of grid functions against a tuple of non-symbolic operators " *
        "has no definition: the right-hand side carries no trial or test function, so " *
        "there is nothing for the product to be a form in. Got $(typeof(r)). Pair the " *
        "grid functions with a symbolic gradient such as ∇ₕ(u), or take the numeric " *
        "inner₊ of two grid functions directly.",
    ),
    )
end

