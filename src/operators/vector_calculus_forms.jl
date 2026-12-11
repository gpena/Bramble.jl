# vector_calculus_forms.jl

# Vector calculus over symbolic arguments: `∇ₕ`, `∇₊ₕ`, `εₕ`, `divₕ`, `divₘₕ` on composite
# trial/test functions, built on the difference nodes in `difference_nodes.jl`, and the
# expression rendering of every node family. The families themselves stay in `difference.jl`.

# ==============================================================================
# Composite trial/test functions: ∇ₕ, ∇₊ₕ, εₕ, divₕ, divₘₕ over several leaves at once
# ==============================================================================
#
# `form(Wₕ, Vₕ, f)` (bilinear.jl) already hands `f` the space's own `TrialFunction{D,N}`/
# `TestFunction{D,N}`, and that object is already tuple-like: `u(i)` and `components(u)`
# (ast/component.jl) address its `N` immediate subspaces, and `TrialFunction`/`TestFunction`
# already answer `iterate`/`getindex`/`length`. What is missing is passing `u` itself,
# unindexed, straight to a vectorial operator. `∇ₕ(u)` on a composite `u` would hit the
# untyped `∇ₕ(arg)` method `@operator_family` generates, differencing the whole composite as
# if it were one scalar function, rather than each of its `N` components in turn. The two
# methods below intercept `TrialFunction{D,N}`/`TestFunction{D,N}` ahead of that generic
# method (a concrete struct is always more specific than an untyped argument, whatever `N`
# is) and, only when `N` is a genuine composite leaf count, forward to `∇ₕ`'s/`∇₊ₕ`'s own
# `componentwise` tuple method (`@node_family`'s `vectorial_alias`, `node_family.jl`) over
# `components(u)`, an `N`-tuple of `D`-tuples, the gradient tensor. A scalar space
# (`N === nothing` or `N == 1`) has to keep exactly what the generic method already gave it,
# reproduced in `_∇ₕ_noncomposite`/`_∇₊ₕ_noncomposite` below rather than falling through to
# it, since our own method is the more specific one for every `N` and would otherwise shadow
# the scalar case too.
#
# The tensor comes back in a `_GradientRows`. Indexing, `length`, iteration,
# `map`, broadcasting and `Tuple(g)` act on the tuple it holds; nothing else does. It
# marks the rows as the gradient of one composite (gpena/Bramble.jl#958). `inner₊` of two
# of them (inner_plus_builders.jl) builds the sum a plain tuple of gradient tuples builds, as the
# component of each leaf is in its type.
# #1229 upstream: not filed, draft in docs/notes/internals/ad_reductions/1281_upstream.md

"""
    Bramble._GradientRows{D, N, T}

The `N`-tuple of `D`-tuples [`∇ₕ`](@ref) and [`∇₊ₕ`](@ref) return for a composite trial or
test function, held so that [`inner₊`](@ref) can name the component of each row. Indexing
`g[c][d]`, `length`, iteration, `map` and broadcasting give what the tuple it holds gives,
and `Tuple(g)` is that tuple; anything else tuple-like needs `Tuple(g)`. `map` takes only
these containers: with a plain tuple among its arguments, pass `Tuple(g)`. It is not a
`LazyOp` and never reaches assembly: `inner₊` on two of them builds the sum of the rows'
products.
"""
struct _GradientRows{D, N, T <: NTuple{N, NTuple{D, LazyOp{D}}}}
    rows::T
end

@inline Base.Tuple(g::_GradientRows) = g.rows
@inline Base.getindex(g::_GradientRows, i::Integer) = g.rows[i]
@inline Base.length(::_GradientRows{D, N}) where {D, N} = N
@inline Base.firstindex(::_GradientRows) = 1
@inline Base.lastindex(::_GradientRows{D, N}) where {D, N} = N
@inline Base.iterate(g::_GradientRows, state...) = iterate(g.rows, state...)
# A form may scale the rows before `inner₊` (`map(r -> κ * r, ∇ₕ(u))`, `κ .* ∇ₕ(u)`); both
# give the plain tuple, as on the tuple `∇ₕ(components(u))`.
@inline function Base.map(f, g::_GradientRows, rest::_GradientRows...)
    return map(f, g.rows, map(Tuple, rest)...)
end
@inline Base.Broadcast.broadcastable(g::_GradientRows) = g.rows

# Rows of `D`-tuples come in a `_GradientRows`. In 1D `∇ₕ` of a component is the bare `D₋ₓ`, so
# `_as_dtuple` wraps it in a 1-tuple first: the rows then sum per leaf like any other
# (gpena/Bramble.jl#965), rather than reaching `inner₊` as one `N`-tuple of differences.
# A plain 1D tuple gets the same 1-tuple rows, in a plain tuple, so both spellings meet the
# tuple-of-tuples `inner₊` and mix (gpena/Bramble.jl#1096).
@inline _as_dtuple(op::LazyOp{1}) = (op,)
@inline _as_dtuple(row::Tuple) = row
@inline ∇ₕ(ops::Tuple{LazyOp{1}, Vararg{LazyOp{1}}}) = map(_as_dtuple ∘ ∇ₕ, ops)
@inline ∇₊ₕ(ops::Tuple{LazyOp{1}, Vararg{LazyOp{1}}}) = map(_as_dtuple ∘ ∇₊ₕ, ops)
@inline function _gradient_rows(
        rows::Tuple{NTuple{D, LazyOp{D}}, Vararg{NTuple{D, LazyOp{D}}}}
) where {D}
    return _GradientRows{D, length(rows), typeof(rows)}(rows)
end

@inline _∇ₕ_noncomposite(op::LazyOp{1}) = D₋ₓ(op)
@inline _∇ₕ_noncomposite(op::LazyOp{D}) where {D} = ntuple(
    dim -> backward_finite_difference(op, Val(dim)), Val(D)
)

"""
    ∇ₕ(u::Union{TrialFunction, TestFunction})

The backward gradient tensor of a composite trial or test function `u`: `N` rows (one per
component of `u`) of `D`-tuples (one per spatial direction), `∇ₕ(u)[c][d]` the backward
difference of component `c` along direction `d`.

The rows come in a `Bramble._GradientRows`, which is not a `Tuple`.
`∇ₕ(u)[c][d]`, `length`, iteration, `map` and broadcasting give what they give on
`∇ₕ(components(u))`. `Tuple(∇ₕ(u))` is that tuple, and anything else tuple-like needs it.
`map` needs every argument to be such a container, so with a plain tuple among them, pass
`Tuple(∇ₕ(u))`. [`inner₊`](@ref) of two of these containers builds the
same sum as `inner₊` of the plain tuples `∇ₕ(components(u))` and `∇ₕ(components(v))`. In 1D each row is the 1-tuple `(D₋ₓ(u(c)),)`, as in `∇ₕ(components(u))`,
so `∇ₕ(u)[c][1]` is that difference and the two spellings mix. On a scalar space
(one component) this is the same `D`-tuple `∇ₕ` already returns for any
operator.
"""
@inline function ∇ₕ(op::Union{TrialFunction{D, N}, TestFunction{D, N}}) where {D, N}
    (N isa Integer && N > 1) && return _gradient_rows(map(_as_dtuple ∘ ∇ₕ, components(op)))
    return _∇ₕ_noncomposite(op)
end

@inline _∇₊ₕ_noncomposite(op::LazyOp{1}) = D₊ₓ(op)
@inline _∇₊ₕ_noncomposite(op::LazyOp{D}) where {D} = ntuple(
    dim -> forward_finite_difference(op, Val(dim)), Val(D)
)

"""
    ∇₊ₕ(u::Union{TrialFunction, TestFunction})

The forward twin of [`∇ₕ`](@ref)`(u::Union{TrialFunction,TestFunction})`.
"""
@inline function ∇₊ₕ(op::Union{TrialFunction{D, N}, TestFunction{D, N}}) where {D, N}
    (N isa Integer && N > 1) && return _gradient_rows(map(_as_dtuple ∘ ∇₊ₕ, components(op)))
    return _∇₊ₕ_noncomposite(op)
end

# --- εₕ, divₕ, divₘₕ: strain and divergences over composite functions ------------------ #
#
# Placement (gpena/Bramble.jl#234): ε_ii on the face
# centre normal to axis `i` (a bare backward difference, no averaging), ε_ij for `i != j` on
# the edge centre the pair `{i,j}` shares (each side's cross difference averaged once, onto
# that edge), and the staggered div u (`divₘₕ`) on the cell centre every axis shares. No
# collocation choice is exposed: these are the only placements `εₕ`/`divₘₕ` build. `divₕ(u)`
# is the unstaggered sum D₋ᵢ(uᵢ) of the runtime `divₕ`, placed where that one is.
#
# All three are builder-only: `εₕ(u)`/`divₕ(u)`/`divₘₕ(u)` return a small struct holding the
# `D`-many (or `D×D`-many) `LazyOp`s the formula above names, and the *only* thing that
# consumes it is the `inner₊` method beside each struct, which expands immediately -- inside
# the closure `form` resolves, before `simplify_ast` ever runs -- into the sum of ordinary
# single-block `BilinearProduct`s a user would write by hand
# (`test/form/vector_calculus.jl`'s hand-expanded reference is exactly that sum), (gpena/Bramble.jl#939).
# Nothing here is a `LazyOp`, so nothing here ever reaches assembly, `local_stencil` or `block_of`
# directly: the architecture stays "every `LazyOp` is scalar-valued, expansion happens at
# the builder" (gpena/Bramble.jl#234).
# `_GradientRows` above is built the same way for `∇ₕ`/`∇₊ₕ` (gpena/Bramble.jl#958), but
# indexes, iterates, maps and broadcasts as the tuple it holds, since `∇ₕ(u)[c][d]` is a
# documented spelling.
#
# `divₕ(u)` of a trial or test function is the symbolic twin of the *runtime* `divₕ` of
# `operators/vector_calculus.jl` (gpena/Bramble.jl#158): the same formula, so `inner₊(divₕ(u),
# divₕ(v))` assembles `inner₊(divₕ(w), divₕ(w), Val(S))` of the runtime operator
# (gpena/Bramble.jl#694). The staggered divergence has no runtime twin, hence its own name.

# The `d`-th axis node of a node family, `family` being its base function
# (`backward_finite_difference`, `backward_average`, `centered_difference`,
# `cross_weighted_difference`), which builds the node itself: going through the dispatch
# alias (`D₋`, `Mₕ`) would compile one more forwarding method per operand type
# (gpena/Bramble.jl#1065). Every `d ≥ 3` maps to the third axis, as the subscripted aliases
# stop there. The branches keep each call's node type known to inference for a literal `d`,
# which a runtime `Val(min(d, 3))` would not (gpena/Bramble.jl#921).
@inline function _vc_axis(family::F, op, d::Int) where {F}
    d == 1 && return family(op, Val(1))
    d == 2 && return family(op, Val(2))
    return family(op, Val(3))
end

@inline _stagger_set(i::Int, j::Int) = i == j ? (i,) : (min(i, j), max(i, j))

# The additive pieces of one entry εᵢⱼ(u) of the strain tensor, kept apart rather than
# summed into one node. `ε_ii` is a single piece; `ε_ij` (`i != j`) is the two half-averaged
# cross differences the definition adds together. Keeping them apart is what lets
# `inner₊(::_StrainTensor, ::_StrainTensor)` below expand their cross product into clean
# single-component terms at the builder: a *summed* `ε_ij(u)` mixes trial (or test)
# components `i` and `j` in one subtree, and `simplify_ast`'s component-distribution rule
# only compares one node's class against its sibling's -- once a scale wraps the whole
# tensor's sum and two already-mixing siblings meet, both report the same "mixed" marker and
# the rule cannot tell them apart, leaving the scale over a term `block_of` cannot route.
# Building the four cross terms directly, the way a user would expand `(a+b)*(c+d)` by hand,
# means no node here ever mixes components in the first place.
@inline function _strain_pieces(u, i::Int, j::Int)
    i == j && return (_vc_axis(backward_finite_difference, u(i), i),)
    return (
        (1 // 2) * _vc_axis(backward_average, _vc_axis(backward_finite_difference, u(i), j), i),
        (1 // 2) * _vc_axis(backward_average, _vc_axis(backward_finite_difference, u(j), i), j)
    )
end

# One term of the staggered divergence: D_{-i}(u_i), averaged onto the shared cell centre by
# every other axis, in ascending order (the order fixes the floating-point sums). `i` and the
# axes are type parameters and the generated body unrolls the averages, so each term's node
# type is known to inference: a `foldl` over a filtered `1:D` builds the same node, but
# constant propagation does not reach through it and the elasticity `form` inferred `Any`
# (gpena/Bramble.jl#921).
@generated function _div_term(u, ::Val{i}, ::Val{D}) where {i, D}
    ex = :(_vc_axis(backward_finite_difference, u($i), $i))
    for d in 1:D
        d == i || (ex = :(_vc_axis(backward_average, $ex, $d)))
    end
    return :(@inline; $ex)
end

"""
    Bramble._StrainTensor{D}

Builder-only container for [`εₕ`](@ref)'s `D × D` entries, each held as its additive pieces
(`Bramble._strain_pieces`) rather than their sum. Never reaches assembly or an AST walker:
[`inner₊`](@ref) on two of these expands immediately into the sum of single-block products a
user would write out by hand.
"""
struct _StrainTensor{D, T}
    entries::T
end

"""
    εₕ(u) -> Bramble._StrainTensor

The symbolic small-strain tensor \$\\varepsilon(u) = \\tfrac12(\\nabla u + \\nabla u^{T})\$ of
a composite trial or test function `u` with one component per spatial dimension.

`u` is whatever `form`'s trial or test argument already is: `u(i)` addresses its `i`-th
component exactly as it does everywhere else in the form layer (gpena/Bramble.jl#74). Every
entry is placed the way the discrete energy form needs it, with no collocation choice
exposed -- see this section's header comment for the placement.

The only supported use is `inner₊(εₕ(u), εₕ(v))`, which expands to
``\\sum_{i,j} (\\varepsilon_{ij}(u), \\varepsilon_{ij}(v))_{S_{ij}}`` with
``S_{ii} = \\{i\\}`` and ``S_{ij} = \\{i,j\\}`` for `i != j`, through
[`inner₊`](@ref)`(left, right, Val(S))`.

See also: [`divₘₕ`](@ref), [`∇ₕ`](@ref).
"""
function εₕ(u::LazyOp{D}) where {D}
    entries = ntuple(Val(D)) do i
        ntuple(Val(D)) do j
            _strain_pieces(u, i, j)
        end
    end
    return _StrainTensor{D, typeof(entries)}(entries)
end

# The cross product of two entries' additive pieces, each pair expanded into its own
# `inner₊(..., Val(S))` term -- the builder-time equivalent of multiplying out `(a+b)*(c+d)`
# by hand, so that every term reaching `inner₊` already carries one component per side and
# `simplify_ast` is never asked to untangle a mixing sum (see `_strain_pieces` above).
@inline _cross_terms(lu::Tuple, lv::Tuple, ::Val{S}) where {S} = _flatten_tuples(
    map(a -> map(b -> inner₊(a, b, Val(S)), lv), lu)
)

@inline function inner₊(left::_StrainTensor{D}, right::_StrainTensor{D}) where {D}
    terms = _flatten_tuples(
        ntuple(Val(D)) do i
        _flatten_tuples(
            ntuple(Val(D)) do j
            _cross_terms(
                left.entries[i][j], right.entries[i][j], Val(_stagger_set(i, j))
            )
        end
        )
    end
    )
    return foldl(+, terms)
end

"""
    Bramble._DivergenceTerms{D}

Builder-only container for the `D` per-component terms of [`divₕ`](@ref) and
[`divₘₕ`](@ref): the symbolic twin of
[`Bramble._StrainTensor`](@ref) for the divergence, and with the same lifetime -- consumed
immediately by [`inner₊`](@ref), never part of an assembled AST.
"""
struct _DivergenceTerms{D, T}
    terms::T
end

"""
    divₕ(u) -> Bramble._DivergenceTerms

The symbolic divergence of a composite trial or test function `u` with one component per
spatial dimension: term `i` is ``D_{-,i}(u_i)``, with no averaging. It is the symbolic twin
of the *runtime* [`divₕ`](@ref) over grid functions (`operators/vector_calculus.jl`,
gpena/Bramble.jl#158), so `inner₊(divₕ(u), divₕ(v))` assembles the runtime
`inner₊(divₕ(w), divₕ(w), Val(S))`, and `∇ₕ ⋅ u` inside a form is this operator.

The only supported use is `inner₊(divₕ(u), divₕ(v))`, which expands to
``\\sum_{i,j} (D_{-,i}(u_i), D_{-,j}(v_j))_{\\{1,\\dots,D\\}}``
through [`inner₊`](@ref)`(left, right, Val(S))`.

See also: [`divₘₕ`](@ref), [`εₕ`](@ref).
"""
function divₕ(u::LazyOp{D}) where {D}
    terms = ntuple(i -> _vc_axis(backward_finite_difference, u(i), i), Val(D))
    return _DivergenceTerms{D, typeof(terms)}(terms)
end

"""
    divₘₕ(u) -> Bramble._DivergenceTerms

The symbolic staggered divergence of a composite trial or test function `u` with one
component per spatial dimension, placed at the cell centre every axis shares: term `i` is
``D_{-,i}(u_i)`` averaged onto that centre by every axis other than `i`.

It is form-only: it has no runtime twin, so no operator over grid functions computes it.
Use [`divₕ`](@ref) where the form must match the runtime divergence.

The only supported use is `inner₊(divₘₕ(u), divₘₕ(v))`, which expands to
``\\sum_{i,j} (\\mathrm{div}_h^{(i)}(u), \\mathrm{div}_h^{(j)}(v))_{\\{1,\\dots,D\\}}``
through [`inner₊`](@ref)`(left, right, Val(S))`.

See also: [`divₕ`](@ref), [`εₕ`](@ref).
"""
function divₘₕ(u::LazyOp{D}) where {D}
    terms = ntuple(i -> _div_term(u, Val(i), Val(D)), Val(D))
    return _DivergenceTerms{D, typeof(terms)}(terms)
end

@inline function inner₊(left::_DivergenceTerms{D}, right::_DivergenceTerms{D}) where {D}
    S = Val(ntuple(identity, Val(D)))
    sum = foldl(
        +, ntuple(Val(D)) do i
            foldl(+, ntuple(Val(D)) do j
                inner₊(left.terms[i], right.terms[j], S)
            end)
        end
    )
    return sum
end

# --- divcₕ, εcₕ: centered divergence and strain over composite functions ---------------- #
#
# The centered difference is collocated: every `Dc` term sits on the grid point itself, so
# neither builder averages or staggers anything. `divcₕ(u)` is therefore an ordinary scalar
# `LazyOp` sum usable anywhere a test or trial expression is. `εcₕ(u)` keeps its entries'
# additive pieces apart, for the reason `_strain_pieces` above gives, and is consumed only by
# the `innerₕ` method beside it. Both methods take `LazyOp{D}`, which is more specific than
# the runtime `divcₕ(uₕ)`/`εcₕ(uₕ)` over grid functions (untyped) and disjoint from any grid
# function, so the symbolic and numeric families never meet.

"""
    divcₕ(u::LazyOp{D}) -> LazyOp

The symbolic centered divergence of a trial or test function `u` with one component per
spatial dimension,

```math
\\textrm{div}_{c,h}(u) = \\sum_{i=1}^{D} \\textrm{Dc}_{x_i}(u_i).
```

Every term is collocated at the grid point, so the result is a plain operator sum usable
wherever an operator is, e.g. `innerₕ(p, divcₕ(v))`. Shares its name with the runtime
[`divcₕ`](@ref) over grid functions (`operators/vector_calculus_variants.jl`).

See also: [`εcₕ`](@ref), [`divₕ`](@ref).
"""
function divcₕ(u::LazyOp{D}) where {D}
    return foldl(+, ntuple(i -> _vc_axis(centered_difference, u(i), i), Val(D)))
end

"""
    Bramble._CenteredStrainTensor{D}

Builder-only container for [`εcₕ`](@ref)'s and [`ε̽ₕ`](@ref)'s `D × D` entries, each held
as its additive pieces. Consumed only by [`innerₕ`](@ref) on two of these, never part of an
assembled AST.
"""
struct _CenteredStrainTensor{D, T}
    entries::T
end

# `diff(op, d)` is the family's difference along `d`: `_vc_axis(centered_difference, ...)`
# for `εcₕ`, `_vc_axis(cross_weighted_difference, ...)` for `ε̽ₕ`.
@inline function _centered_strain_pieces(diff::F, u, i::Int, j::Int) where {F}
    i == j && return (diff(u(i), i),)
    return ((1 // 2) * diff(u(i), j), (1 // 2) * diff(u(j), i))
end

"""
    εcₕ(u::LazyOp{D}) -> Bramble._CenteredStrainTensor

The symbolic centered small-strain tensor of a composite trial or test function `u`,

```math
\\varepsilon^{ii}_{c,h}(u) = \\textrm{Dc}_{x_i}(u_i), \\qquad
\\varepsilon^{ij}_{c,h}(u) = \\tfrac{1}{2}\\left(\\textrm{Dc}_{x_j}(u_i)
    + \\textrm{Dc}_{x_i}(u_j)\\right), \\quad i \\neq j.
```

The only supported use is `innerₕ(εcₕ(u), εcₕ(v))`, which expands to
``\\sum_{i,j} (\\varepsilon^{ij}_{c,h}(u), \\varepsilon^{ij}_{c,h}(v))_h``. Shares its name
with the runtime [`εcₕ`](@ref) over grid functions.

See also: [`divcₕ`](@ref), [`εₕ`](@ref).
"""
function εcₕ(u::LazyOp{D}) where {D}
    entries = ntuple(Val(D)) do i
        ntuple(j -> _centered_strain_pieces(Base.Fix1(_vc_axis, centered_difference), u, i, j), Val(D))
    end
    return _CenteredStrainTensor{D, typeof(entries)}(entries)
end

# The upper triangle only: `ε^{ij} = ε^{ji}`, so each off-diagonal pair enters once, doubled
# (27 terms in 3D become 15). The diagonal's `1 // 1` is not a no-op for the compiler. A
# non-`Integer` scale is kept (`_wrap_scale`), so a diagonal `Dcₓ(u(1)) Dcₓ(v(1))` term shares
# its type with the off-diagonal `Dcₓ(u(2)) Dcₓ(v(2))` one, and 12 distinct term types become
# 9. The scales here and in `_centered_strain_pieces` are `Rational`, not `Float64`, since a rational
# times a `Float32` weight stays `Float32`, so the form keeps the mesh's element type.
@inline function _centered_strain_products(left, right, i::Int, j::Int)
    products = _flatten_tuples(
        map(a -> map(b -> innerₕ(a, b), right.entries[i][j]), left.entries[i][j])
    )
    return map(p -> (i == j ? 1 // 1 : 2 // 1) * p, products)
end

@inline function innerₕ(left::_CenteredStrainTensor{D}, right::_CenteredStrainTensor{D}) where {D}
    terms = _flatten_tuples(
        ntuple(Val(D)) do i
        _flatten_tuples(
            ntuple(j -> j < i ? () : _centered_strain_products(left, right, i, j), Val(D))
        )
    end
    )
    return foldl(+, terms)
end

# --- div̽ₕ, ε̽ₕ: cross-weighted divergence and strain over composite functions (#349) ------ #
#
# The cross-weighted difference is co-located too, so these are `divcₕ`/`εcₕ` with `D̽` in
# place of `Dc`: an ordinary operator sum, and a `_CenteredStrainTensor` consumed by the same
# `innerₕ` method. No form curl, matching the centered family. The same `LazyOp{D}` versus
# untyped split keeps them apart from the runtime `div̽ₕ(uₕ)`/`ε̽ₕ(uₕ)`.

"""
    div̽ₕ(u::LazyOp{D}) -> LazyOp

The symbolic cross-weighted divergence of a trial or test function `u` with one component
per spatial dimension,

```math
\\overset{\\times}{\\textrm{div}}_h(u) = \\sum_{i=1}^{D} \\overset{\\times}{\\textrm{D}}_{x_i}(u_i).
```

Every term is co-located at the grid point, so the result is a plain operator sum usable
wherever an operator is, e.g. `innerₕ(p, div̽ₕ(v))`. Shares its name with the runtime
[`div̽ₕ`](@ref) over grid functions (`operators/vector_calculus_variants.jl`).

See also: [`ε̽ₕ`](@ref), [`divcₕ`](@ref).
"""
function div̽ₕ(u::LazyOp{D}) where {D}
    return foldl(+, ntuple(i -> cross_weighted_difference(u(i), Val(i)), Val(D)))
end

"""
    ε̽ₕ(u::LazyOp{D}) -> Bramble._CenteredStrainTensor

The symbolic cross-weighted small-strain tensor of a composite trial or test function `u`,

```math
\\overset{\\times}{\\varepsilon}^{ii}_h(u) = \\overset{\\times}{\\textrm{D}}_{x_i}(u_i), \\qquad
\\overset{\\times}{\\varepsilon}^{ij}_h(u) = \\tfrac{1}{2}\\left(
    \\overset{\\times}{\\textrm{D}}_{x_j}(u_i) + \\overset{\\times}{\\textrm{D}}_{x_i}(u_j)\\right),
    \\quad i \\neq j.
```

The only supported use is `innerₕ(ε̽ₕ(u), ε̽ₕ(v))`, which expands to
``\\sum_{i,j} (\\overset{\\times}{\\varepsilon}^{ij}_h(u),
\\overset{\\times}{\\varepsilon}^{ij}_h(v))_h``. Shares its name with the runtime
[`ε̽ₕ`](@ref) over grid functions.

See also: [`div̽ₕ`](@ref), [`εcₕ`](@ref).
"""
function ε̽ₕ(u::LazyOp{D}) where {D}
    entries = ntuple(Val(D)) do i
        ntuple(j -> _centered_strain_pieces(Base.Fix1(_vc_axis, cross_weighted_difference), u, i, j), Val(D))
    end
    return _CenteredStrainTensor{D, typeof(entries)}(entries)
end

# ==============================================================================
# Expression rendering (gpena/Bramble.jl#274)
# ==============================================================================

# One rendering for every node family whose text is `<stem><axis>(inner)`: each family names
# its stem in its own file, beside its struct. `SecondDifference` and `ShiftNode` render
# differently and keep their own methods.
function expression(op::StencilNode{D, Dim}) where {D, Dim}
    "$(_expression_stem(op))$(_BRAMBLE_var2symbol[Dim])($(expression(op.inner_op)))"
end

_expression_stem(::BackwardDifference) = "D₋"
_expression_stem(::ForwardDifference) = "D₊"
_expression_stem(::CenteredDifference) = "Dc"
_expression_stem(::StarDifference) = "D̃"
_expression_stem(::CrossWeightedDifference) = "D̽"
function expression(op::SecondDifference{D, Dim}) where {D, Dim}
    s = _BRAMBLE_var2symbol[Dim]
    "D̃$(s)(D₋$(s)($(expression(op.inner_op))))"
end
