# inner_weights.jl

# `inner_weights.jl` holds the inner-product weights and the `InnerGamma*` types. It sits
# before `inner.jl`, which uses them.

# ==============================================================================
# Struct Definitions
# ==============================================================================

"""
    AbstractInnerProduct

Abstract base type for inner product quadrature weights.
"""
abstract type AbstractInnerProduct end

"""
    InnerH <: AbstractInnerProduct

Quadrature weights for the standard \$L^2\$ inner product using trapezoidal integration.
"""
struct InnerH <: AbstractInnerProduct end

"""
    InnerPlus{Dim} <: AbstractInnerProduct

Quadrature weights for the modified \$L^2_+\$ inner product in a specific coordinate dimension `Dim`.
"""
struct InnerPlus{Dim} <: AbstractInnerProduct end

"""
    InnerPlusSet{S} <: AbstractInnerProduct

Quadrature weights for the modified \$L^2_+\$ inner product staggered in every direction the
set `S` names at once, for `|S| \\geq 2` (gpena/Bramble.jl#115, #234).

The empty set is [`InnerH`](@ref) and a one-element set is [`InnerPlus`](@ref): those two
keep their own node types rather than becoming a special case of this one, because other
code matches on their literal types (`src/assembly/kronecker.jl`'s separability match, and the
`typeof(inner₊ₓ(id, id)).parameters[2] === InnerPlus{1}`-style pin in
`test/form/inner_products.jl`) and widening what they resolve to would change what those
match. [`inner₊`](@ref)`(u, v, Val(S))` is what builds this node; it is never constructed
for `S` shorter than 2.

`S` is stored sorted (`_canonical_set`, `inner_plus_builders.jl`) so two callers naming the
same set in a different order -- `Val((1,2))` and `Val((2,1))` -- produce the identical singleton type,
which is what lets `which(inner₊, ...)` resolve one way regardless of the order the caller
wrote `S` in.
"""
struct InnerPlusSet{S} <: AbstractInnerProduct end

"""
    AbstractInnerGamma{M} <: AbstractInnerProduct

The surface weights [`InnerGamma`](@ref), `InnerGammaNormal` and
`InnerGammaFacet`. `M` is the type of their `mask` field: the labels
`_SurfaceLabels{L}` from the builder until `form` resolves them, then the face mask.
"""
abstract type AbstractInnerGamma{M} <: AbstractInnerProduct end

"""
    InnerGamma{M} <: AbstractInnerGamma{M}

Quadrature weights for the \$(D-1)\$-dimensional surface integral over the grid faces `mask`
names (gpena/Bramble.jl#157).

Building the node holds the labels, `mask::_SurfaceLabels{L}`; `form` resolves them once,
against the mesh of the test space (`_resolve_surfaces`), into the per-axis `(min, max)`
face mask `_surface_mask` (mesh/queries.jl) answers, `mask::NTuple{D, NTuple{2, Bool}}`.
The mask is a field, not a type parameter, so the resolved type is fixed by `D` and `form`
infers whatever faces the labels name (gpena/Bramble.jl#895).
"""
struct InnerGamma{M} <: AbstractInnerGamma{M}
    mask::M
end

# The weight of the labels type or face mask `M`, written as a type parameter:
# `InnerGamma{_SurfaceLabels{L}}()` holds the labels, `InnerGamma{((true, false),)}()`
# the mask.
# `InnerGammaNormal` and `InnerGammaFacet` (below, in `inner_weights.jl`) are built the same way.
@inline _mask_instance(::Type{M}) where {M} = M()
@inline _mask_instance(m) = m
@inline (::Type{InnerGamma{M}})() where {M} = InnerGamma(_mask_instance(M))

"""
    BilinearProduct{D,InnerType,LeftType,RightType} <: LazyOp{D}

An AST node representing a bilinear integration term \$(u, v)\$ in a bilinear form.

`inner` is the weight, an instance of `InnerType`; the walks read it, and `InnerType` stays
the type parameter dispatch reads.
"""
struct BilinearProduct{
    D, InnerType <: AbstractInnerProduct, LeftType <: LazyOp{D}, RightType <: LazyOp{D}
} <: LazyOp{D}
    inner::InnerType
    left_op::LeftType
    right_op::RightType
end

# The node types follow from the operands, so a rebuild names only `D` and the weight type.
@inline function BilinearProduct{D, W}(w, left, right) where {D, W}
    return BilinearProduct{D, W, typeof(left), typeof(right)}(w, left, right)
end

"""
    LinearProduct{D,InnerType,LeftType,RightType} <: LazyOp{D}

An AST node representing a linear integration term \$(f, v)\$ in a linear form.

`inner` is the weight, an instance of `InnerType`, as for [`BilinearProduct`](@ref).
"""
struct LinearProduct{
    D, InnerType <: AbstractInnerProduct, LeftType <: LazyOp{D}, RightType <: LazyOp{D}
} <: LazyOp{D}
    inner::InnerType
    left_op::LeftType
    right_op::RightType
end

@inline function LinearProduct{D, W}(w, left, right) where {D, W}
    return LinearProduct{D, W, typeof(left), typeof(right)}(w, left, right)
end

# ==============================================================================
# Weight Helpers
# ==============================================================================

# Every family `weights` returns today is a lazy `SeparableWeights`, read here by `I`: its
# `Int` getindex would rebuild `I` from `lin_idx` with D-1 integer divisions per point per
# term. No current `weights` method reaches the `AbstractVector` method: it is the fallback
# for a dense weight vector, or a `CartesianIndex` of another dimension, read by `lin_idx`.
# `compute_weight` reads them through `_stored_weights`, unchecked, since the walk calling
# it checked the space's staleness once, where it started (`_bind_walk`,
# gpena/Bramble.jl#437).
@inline _weight_at(w::SeparableWeights{D}, I::CartesianIndex{D}, ::Int) where {D} = w[I]
@inline _weight_at(w::AbstractVector, ::CartesianIndex, lin_idx::Int) = w[lin_idx]

@inline compute_weight(
    ::InnerH, space, I::CartesianIndex{D}, lin_idx::Int
) where {D} = _weight_at(_stored_weights(space, Innerh()), I, lin_idx)

@inline compute_weight(
    ::InnerPlus{ActiveDim}, space, I::CartesianIndex{D}, lin_idx::Int
) where {ActiveDim, D} = _weight_at(_stored_weights(space, Innerplus(), ActiveDim), I, lin_idx)

# `_stored_weights(space, Val(S))` for `length(S) >= 2` is a `SeparableWeights`
# (scalar_gridspace.jl), a lazy per-axis product with no full-grid vector behind it. It
# answers a `CartesianIndex` directly, at whatever point this is called for -- the
# currently-visited one, or a shifted neighbour, whichever `local_stencil` passes in -- with
# no linear-index division/modulo, so `I` is used here rather than `lin_idx`, as
# `_weight_at` above does for `InnerH` and `InnerPlus{Dim}`.
@inline compute_weight(
    ::InnerPlusSet{S}, space, I::CartesianIndex{D}, lin_idx::Int
) where {S, D} = _stored_weights(space, Val(S))[I]

# The surface weight is computed from the mesh's live half-spacings rather than read from a
# stored vector, so `SpaceWeights` grows no family for it and there is no staleness token to
# keep: the whole contract a weight owes the assembly layer is this one scalar per point, and
# `_surface_weight` (mesh/queries.jl) answers it in a few multiplies. The same function
# answers for the numeric `inner_Γ`, so the two layers agree by construction rather than by
# two implementations being written to match.
#
# The mask is a field, read per point (gpena/Bramble.jl#895). Off the grid's boundary the
# walk returns zero before reading the mask or any spacing: with the mask a type parameter
# the compiler folded it, and reading it in `_surface_weight`'s `&&` chain at every point
# made plain `inner_Γ` `assemble!` 0.25 of the Laplacian's time, against 0.165 with the mask
# a parameter. Zero is what `_surface_weight`'s sum of unselected terms gives there, so the
# bits are the same.
@inline function compute_weight(
        w::InnerGamma, space, I::CartesianIndex{D}, lin_idx::Int
) where {D}
    Ωₕ = mesh(space)
    _on_grid_boundary(Ωₕ, I) || return zero(eltype(Ωₕ))
    return _surface_weight(Ωₕ, w.mask, I)
end

# Whether `I` lies on any face of the grid, whatever the mask selects. A ghost mesh's padded
# index is left to `_surface_weight` (mesh/ghost_mesh.jl).
@inline function _on_grid_boundary(Ωₕ::AbstractMeshType{D}, I::CartesianIndex{D}) where {D}
    np = npoints(Ωₕ, Tuple)
    on = false
    for d in 1:D
        on |= (I[d] == 1) | (I[d] == np[d])
    end
    return on
end
@inline _on_grid_boundary(::_GhostMeshLike, ::CartesianIndex) = true

# Whether `I` lies on the face of axis `d` that `mask` selects: `_surface_weight_dir`'s test
# (mesh/queries.jl) as integer compares with no branch. An unselected side's index is `0`,
# which no point of a plain mesh has.
@inline _on_face(mask, I, np, d) = (I[d] == ifelse(mask[d][1], 1, 0)) |
                                   (I[d] == ifelse(mask[d][2], np[d], 0))

# The weight `local_stencil` multiplies a product's stencil by: `compute_weight`, except for
# the surface weight, whose test is `_on_face`'s, with no branch. The matrix-free sweep
# evaluates it along whole lines, where plain `inner_Γ` `mul!` took 0.81 of the Laplacian's
# time through `compute_weight`'s early return, 0.65 through `_surface_weight`'s `&&`
# chain, and 0.44 with the mask a parameter; the factored assembly walk calls
# `compute_weight` directly. The terms are `_surface_weight_dir`'s, summed in its
# order, so the bits are the same.
@inline _stencil_weight(w, space, I, lin_idx) = compute_weight(w, space, I, lin_idx)
@inline function _stencil_weight(w::InnerGamma, space, I::CartesianIndex{D}, lin_idx) where {D}
    Ωₕ = mesh(space)
    Ωₕ isa _GhostMeshLike && return compute_weight(w, space, I, lin_idx)
    return _selected_weight(Ωₕ, w.mask, I, npoints(Ωₕ, Tuple), Val(D), Val(D))
end

@inline function _selected_weight(Ωₕ, mask, I, np, ::Val{d}, ::Val{D}) where {d, D}
    m = _transverse_measure(Ωₕ, I, Val(d), Val(D))
    return ifelse(_on_face(mask, I, np, d), m, zero(m)) +
           _selected_weight(Ωₕ, mask, I, np, Val(d - 1), Val(D))
end
@inline _selected_weight(Ωₕ, mask, I, np, ::Val{0}, ::Val{D}) where {D} = zero(eltype(Ωₕ))

"""
    InnerGammaNormal{M, DIM} <: AbstractInnerGamma{M}

The quadrature weight of the faces whose normal points along `DIM`, signed by which side of
the axis the point sits on: `-∏_{e ≠ DIM} ĥ_e` on the `min` face, `+` on the `max` one, and
zero anywhere else.

The directional counterpart of [`InnerGamma`](@ref), which lumps every incident face into one
number. Both hold their labels in `mask` until `form` resolves them, once, into the face
mask, a field as `InnerGamma`'s is.
"""
struct InnerGammaNormal{M, DIM} <: AbstractInnerGamma{M}
    mask::M
end

# Built from the labels type or face mask `M`, as `InnerGamma{M}()` is (above, in `inner_weights.jl`).
@inline function (::Type{InnerGammaNormal{M, DIM}})() where {M, DIM}
    m = _mask_instance(M)
    return InnerGammaNormal{typeof(m), DIM}(m)
end

@inline function compute_weight(
        w::InnerGammaNormal{M, DIM}, space, I::CartesianIndex{D}, lin_idx::Int
) where {M, DIM, D}
    Ωₕ = mesh(space)
    mask = w.mask
    mask[DIM][1] && _on_facet(Ωₕ, I, DIM, 1) && return -_facet_measure(Ωₕ, I, Val(DIM))
    mask[DIM][2] && _on_facet(Ωₕ, I, DIM, 2) && return _facet_measure(Ωₕ, I, Val(DIM))
    return zero(eltype(Ωₕ))
end

# Whether the point `I` of the walked mesh is a node of facet `(d, s)`, `s` 1 for the
# minimum and 2 for the maximum, and the facet's transverse measure there. On a ghost mesh
# the facet is the physical one, inside the padded index space: a ghost is on no facet, and
# the measure is the physical mesh's (the padded mesh gives the end node a whole cell).
@inline function _on_facet(Ωₕ::AbstractMeshType, I::CartesianIndex, d::Int, s::Int)
    return I[d] == (s == 1 ? 1 : npoints(Ωₕ, Tuple)[d])
end
@inline function _on_facet(G::_GhostMeshLike, J::CartesianIndex, d::Int, s::Int)
    J in physical_indices(G) || return false
    return _on_facet(G.physical, J - CartesianIndex(G.lo), d, s)
end

@inline function _facet_measure(Ωₕ::AbstractMeshType{D}, I, ::Val{d}) where {D, d}
    return _transverse_measure(Ωₕ, I, Val(d), Val(D))
end
@inline function _facet_measure(G::_GhostMeshLike{D}, J, ::Val{d}) where {D, d}
    return _transverse_measure(G.physical, J - CartesianIndex(G.lo), Val(d), Val(D))
end

# `compute_weight`'s test as `ifelse`, for the matrix-free sweep, as `InnerGamma`'s
# `_stencil_weight` above: the `min` face is tested before the `max` one, so a mesh of one
# point along `DIM` keeps `compute_weight`'s sign and the bits are the same.
@inline function _stencil_weight(
        w::InnerGammaNormal{M, DIM}, space, I::CartesianIndex{D}, lin_idx
) where {M, DIM, D}
    Ωₕ = mesh(space)
    Ωₕ isa _GhostMeshLike && return compute_weight(w, space, I, lin_idx)
    m = _facet_measure(Ωₕ, I, Val(DIM))
    on_min = w.mask[DIM][1] & (I[DIM] == 1)
    on_max = w.mask[DIM][2] & (I[DIM] == npoints(Ωₕ, Tuple)[DIM])
    return ifelse(on_min, -m, ifelse(on_max, m, zero(m)))
end

"""
    InnerGammaFacet{M, DIM, SIDE, G} <: AbstractInnerGamma{M}

The quadrature weight of one facet: the transverse measure `∏_{e ≠ DIM} ĥ_e` at the nodes of
the facet of normal axis `DIM`, side `SIDE` (1 the minimum, 2 the maximum), when `mask`
selects it, and zero anywhere else. Unsigned, since a `FacetOperator` carries its
outward sign. `G[e]` says whether the term may read the ghosts along axis `e` (the facet's
own for `e == DIM`, both `e` facets' at its corners otherwise): the facet operator's
structural reach, which no weight reads. `form` checks it on the product's operands,
skipping an axis `e ≠ DIM` that each conormal term there reads through a zero `K[DIM, e]`.
`mask` holds the labels, then the face mask, as `InnerGamma`'s does.
"""
struct InnerGammaFacet{M, DIM, SIDE, G} <: AbstractInnerGamma{M}
    mask::M
end

# Built from the labels type or face mask `M`, as `InnerGamma{M}()` is (above, in `inner_weights.jl`).
@inline function (::Type{InnerGammaFacet{M, DIM, SIDE, G}})() where {M, DIM, SIDE, G}
    m = _mask_instance(M)
    return InnerGammaFacet{typeof(m), DIM, SIDE, G}(m)
end

@inline function compute_weight(
        w::InnerGammaFacet{M, DIM, SIDE}, space, I::CartesianIndex{D}, lin_idx::Int
) where {M, DIM, SIDE, D}
    Ωₕ = mesh(space)
    w.mask[DIM][SIDE] && _on_facet(Ωₕ, I, DIM, SIDE) &&
        return _facet_measure(Ωₕ, I, Val(DIM))
    return zero(eltype(Ωₕ))
end

# `compute_weight`'s test as `ifelse`, as `InnerGammaNormal`'s `_stencil_weight` above.
@inline function _stencil_weight(
        w::InnerGammaFacet{M, DIM, SIDE}, space, I::CartesianIndex{D}, lin_idx
) where {M, DIM, SIDE, D}
    Ωₕ = mesh(space)
    Ωₕ isa _GhostMeshLike && return compute_weight(w, space, I, lin_idx)
    m = _facet_measure(Ωₕ, I, Val(DIM))
    side = SIDE == 1 ? 1 : npoints(Ωₕ, Tuple)[DIM]
    return ifelse(w.mask[DIM][SIDE] & (I[DIM] == side), m, zero(m))
end
