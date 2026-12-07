# inner_builders.jl

# `inner_builders.jl` holds the `innerₕ` and `inner_Γ` builders, moved out of `inner.jl`. It sits
# before `inner.jl`.

# ==============================================================================
# User-Facing API & Overloads
# ==============================================================================

#=
`markers`, on every `innerₕ`/`inner₊`/`inner₊ₓ`/`inner₊ᵧ`/`inner₊₂` below and in
`inner_plus_builders.jl` (both bilinear and linear forms), restricts the product to the union of the labelled regions: a mask on
which grid points the assembled term contributes to at all, the symbolic counterpart of the
numeric `markers` keyword on `space/inner_product.jl`'s versions of the same names.

Implemented by wrapping the built `BilinearProduct`/`LinearProduct` in `RegionRestriction`
(`restrict_to`). That node returns an empty stencil off-region and the term's own stencil on
it, which is the mask required, and is supported by all existing AST walkers: block routing
(`trial_component_or_nothing`/`test_component_or_nothing`), `resolve_ast`, `is_symbolic`.
=#

@inline _restrict_by_markers(prod::LazyOp{D}, ::NTuple{0, Symbol}) where {D} = prod

# A single marker unwraps to a bare `Symbol` region rather than a one-element tuple, so it
# matches `restrict_to`'s own convention exactly, including `:interior`, which is a keyword
# `RegionRestriction` special-cases only when `region` is literally a `Symbol`, not a tuple
# containing one.
@inline function _restrict_by_markers(prod::LazyOp{D}, markers::NTuple{1, Symbol}) where {D}
    RegionRestriction{D, Symbol, typeof(prod)}(markers[1], prod)
end

@inline function _restrict_by_markers(
        prod::LazyOp{D}, markers::NTuple{N, Symbol}
) where {D, N}
    RegionRestriction{D, typeof(markers), typeof(prod)}(markers, prod)
end

#=
Every public spelling below and in `inner_plus_builders.jl` differs from its neighbours in exactly two ways: which weight
the product carries, and how a bare left operand becomes a source node. The weight is
already a type -- `InnerH`, `InnerPlus{Dim}` -- and already the second parameter of the node
being built, so it is passed as its own singleton rather than encoded a second time in a
function name and then hand-written once per name (gpena/Bramble.jl#58).

`_product` decides linear-versus-bilinear; `_inner` adds the marker restriction on top.
`_linear_source` wraps a `Function`/`Number`/`VectorElement` left operand and is always
linear, since a bare source is never a trial function; `_inner_source` adds the restriction.
Each pair is split that way because the tuple forms fold several terms and have to restrict
the sum once rather than each term separately.
=#

# `InnerPlus{Dim}` names a direction, which must be one of the space's (gpena/Bramble.jl#692):
# checked here, when the node is built, rather than at assembly, where the weight lookup
# would throw a `BoundsError` far from the call. Same message as the numeric twin's.
@inline _check_direction(::AbstractInnerProduct, ::Val{D}) where {D} = nothing
@inline function _check_direction(::InnerPlus{Dim}, ::Val{D}) where {Dim, D}
    Dim <= D || _throw_invalid_staggered_set((Dim,), D)
    return nothing
end

# Only a surface weight checks its source, refusing a Dirac term (`_refuse_surface_dirac`,
# ast/simplifier.jl).
@inline _check_surface_source(::AbstractInnerProduct, left) = nothing
@inline _check_surface_source(::AbstractInnerGamma, left) = _refuse_surface_dirac(left)

# A source on the left makes the product linear; anything else makes it bilinear.
@inline function _product(
        w::W, left::LazyOp{D}, right::LazyOp{D}
) where {W <: AbstractInnerProduct, D}
    _check_direction(w, Val(D))
    _check_surface_source(w, left)
    return if _is_source_only(left)
        LinearProduct{D, W}(w, left, right)
    else
        _check_one_interpolated_side(left, right)
        BilinearProduct{D, W}(w, left, right)
    end
end

# A term may interpolate one side or the other, never both (gpena/Bramble.jl#10, restated in
# #263). Whichever side stays native is the one supplying the mesh with the quadrature
# weights and the grid the sweep walks; with both sides interpolated there is no such mesh,
# and the operators are pure nodal blends carrying no quadrature of their own to stand in for
# one. Decided by type, so an ordinary product pays nothing for the check.
@inline function _check_one_interpolated_side(left, right)
    if _has_trial_interp(left) && _has_test_interp(right)
        _throw_both_sides_interpolated(left, right)
    end
    return nothing
end

@noinline function _throw_both_sides_interpolated(left, right)
    throw(
        ArgumentError(
        "a bilinear term cannot interpolate both sides: got πₕ on the trial side " *
        "($(typeof(left))) and on the test side ($(typeof(right))). One side has to stay " *
        "native, since it is the side whose mesh carries the quadrature weight the product " *
        "integrates against; the interpolation operators are nodal blends and have no " *
        "quadrature of their own. Interpolate the trial side or the test side, not both.",
    ),
    )
end

@inline _inner(w::AbstractInnerProduct, left::LazyOp, right::LazyOp, markers) = _restrict_by_markers(_product(w, left, right), markers)

@inline _as_source(l::Function, ::Val{D}) where {D} = SourceFunction{D, typeof(l)}(l)
@inline _as_source(l::Number, ::Val{D}) where {D} = source_number(l, Val(D))
# The VectorElement itself, not its `parent` storage: its space names the mesh it lives on,
# which `form` checks against the leaf it is read on (`_check_source_meshes`,
# assembly/form_checks.jl). It is an AbstractVector, so `op.vec[lin_idx]` reads it unchanged.
@inline _as_source(l::VectorElement, ::Val{D}) where {D} = SourceVector{D, typeof(l)}(l)
@inline _as_source(d::DiracSource{D}, ::Val{D}) where {D} = d

@inline function _linear_source(w::W, l, r::LazyOp{D}) where {W <: AbstractInnerProduct, D}
    _check_direction(w, Val(D))
    sf = _as_source(l, Val(D))
    return LinearProduct{D, W}(w, sf, r)
end

@inline _inner_source(w::AbstractInnerProduct, l, r::LazyOp, markers) = _restrict_by_markers(_linear_source(w, l, r), markers)

# One directional source term per dimension, summed, with the sum restricted once. `Val(D)`
# is what keeps `dim` a compile-time literal, so `InnerPlus{dim}` stays a type instead of
# becoming a runtime value -- the same reason `inner_plus` below builds its weights on `Val`.
@inline function _inner_source_tuple(l, r::NTuple{D, LazyOp{D}}, markers) where {D}
    terms = ntuple(Val(D)) do dim
        _linear_source(InnerPlus{dim}(), l[dim], r[dim])
    end
    return _restrict_by_markers(foldl(+, terms), markers)
end

"""
    inner_plus(left::NTuple{D, LazyOp{D}}, right::NTuple{D, LazyOp{D}}; markers = ()) -> LazyOp{D}

Constructs the sum of directional modified \$L^2_+\$ inner products across all dimensions.

Each dimension's term is a `LinearProduct` or a `BilinearProduct` independently, following
[`_is_source_only`](@ref) on `left[dim]` exactly as [`innerₕ`](@ref) does: a gradient tuple
of interpolated sources (`πₕ(u1), πₕ(u2)`) is source-only dimension by dimension.
"""
function inner_plus(
        left::NTuple{D, LazyOp{D}},
        right::NTuple{D, LazyOp{D}};
        markers::NTuple{N, Symbol} = NTuple{0, Symbol}()
) where {D, N}
    terms = map(_product, _inner_plus_weights(Val(D)), left, right)
    return _restrict_by_markers(foldl(+, terms), markers)
end

# `(InnerPlus{1}(), …, InnerPlus{D}())`, built by recursion on `Val` so each weight is a type.
# `inner_plus` maps over it with `left` and `right`: an `ntuple` closure indexing
# `left[dim]` loses the element type when the tuple is heterogeneous (`κ * ∇ₕ(u)` in 2D),
# and the sum then infers as an abstract `OperatorAdd` (gpena/Bramble.jl#708).
@inline _inner_plus_weights(::Val{0}) = ()
@inline _inner_plus_weights(::Val{D}) where {D} = (_inner_plus_weights(Val(D - 1))..., InnerPlus{D}())

# Support both scalar and NTuple combinations in standard inner products:

"""
    innerₕ(left::LazyOp{D}, right::LazyOp{D}; markers = ()) -> LazyOp{D}

Constructs a symbolic \$L^2\$ inner product between `left` and `right`: a `LinearProduct`
(source × test) if `left` is source-only ([`_is_source_only`](@ref): a source, or a source
wrapped in differences/averages/shifts/jumps/restrictions/scales, never a trial function),
or a `BilinearProduct` (trial × test) otherwise.

This applies specifically when `left` is a `LazyOp`: a bare `Function`/`Number`/`VectorElement`
is unconditionally a source, so those overloads build a `LinearProduct` directly. When
`left` arrives already wrapped (`πₕ(uₕ)` or `D₋ₓ(πₕ(uₕ))`), this check ensures the correct
linear AST node is constructed.

A composite `VectorElement` source (or a tuple of sources, one per component) with an
unindexed composite test function `v` expands per component: `innerₕ(fₕ, v)` is
`Σᵢ innerₕ(fₕ(i), v(i))`. An indexed `v(i)` in that position throws an `ArgumentError`, as
it names one component while the call sums over all of them. For a single component write
`innerₕ(fₕ(i), v(i))`. `inner₊`, `inner₊ₓ`, `inner₊ᵧ` and `inner₊₂` take both the
`VectorElement` and the tuple source; [`inner_Γ`](@ref) takes the composite `VectorElement`
source only. All of them refuse the indexed `v(i)`.

`markers` restricts the assembled term to the union of the labelled regions: a mask on
which grid points it contributes to at all.
"""
function innerₕ(
        left::LazyOp{D}, right::LazyOp{D}; markers::NTuple{N, Symbol} = NTuple{0, Symbol}()
) where {D, N}
    return _inner(InnerH(), left, right, markers)
end

"""
    inner_Γ(left::LazyOp{D}, right::LazyOp{D}; markers) -> LazyOp{D}
    inner_Γ(g::Union{Function, Number, VectorElement}, v::LazyOp{D}; markers) -> LazyOp{D}

Constructs a symbolic ``(D-1)``-dimensional surface integral over the grid faces `markers`
names, the term a natural boundary condition is written with:

```math
\\int_{\\Gamma_N} g\\, v \\, ds \\qquad\\text{and}\\qquad \\int_{\\Gamma_R} \\beta\\, u\\, v \\, ds
```

A source on the left gives a [`LinearForm`](@ref) contribution (the Neumann flux vector); a
trial function gives a [`BilinearForm`](@ref) one (the Robin boundary mass). The weight is the
same lumped surface weight the numeric [`inner_Γ`](@ref) uses, so `uᵀ A v` equals
`inner_Γ(uₕ, vₕ, markers...)` for the bilinear mass term and real data. The numeric
`inner_Γ` conjugates its first argument, so for complex data `uᴴ A v` is the match.

`markers` is a keyword here, matching [`innerₕ`](@ref), where the numeric twin takes its
labels positionally. A label is read from its definition when `form` is called, as the
numeric one reads it: one the mesh holds as a marker selects the whole coordinate faces its
points mark, and any other label is a face name (`:boundary`, `:xmin`…`:zmax`, or a
viewpoint alias). Markers that are not whole faces, and an unknown label, throw an
`ArgumentError` at `form`. Unlike the numeric one, it accepts a face set holding both faces of
an axis with two points or fewer, and assembles every face selected: on an axis with one
point, a marker covers both faces of it, and so selects what `:boundary` does.

The assembled block carries a structural entry at every point the surrounding operators
reach, not only on `Γ`: the weight is zero off the surface rather than the entry being
absent. For a Robin term added to a Laplacian, which is what this is for, those entries are
in the pattern already.

# Examples

```julia
# -Δu = f with a Neumann flux g on the right edge and Robin data on the top one
a = form(Wₕ, Wₕ, (u, v) -> inner₊(∇ₕ(u), ∇ₕ(v)) + inner_Γ(β * u, v; markers = (:ymax,)))
l = form(Wₕ, v -> innerₕ(fₕ, v) + inner_Γ(g, v; markers = (:xmax,)))
```

See also: [`innerₕ`](@ref), [`inner₊`](@ref)
"""
function inner_Γ(left::LazyOp{D}, right::LazyOp{D}; markers = ()) where {D}
    _refuse_surface_dirac(left)
    return _product(InnerGamma{_label_set(markers)}(), left, right)
end

