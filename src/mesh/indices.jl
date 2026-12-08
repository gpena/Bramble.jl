# indices.jl
#
# Cartesian index generation and boundary/interior facet predicates shared by every mesh
# type in Bramble.
#
# - `is_boundary_index`, `boundary_indices`, `interior_indices`: facet and interior
#   predicates over `CartesianIndices` directly, or over an `AbstractMeshType` by
#   delegating to its own indices.
#
# See also: `Mesh1D`, `MeshnD`

#------------------------------------------------------------------------------------------#
# Cartesian Index Generation & Boundary Queries
#------------------------------------------------------------------------------------------#

"""
    is_boundary_index(idxs::CartesianIndices{D}, idx) -> Bool
    is_boundary_index(Ωₕ::AbstractMeshType, idx) -> Bool

Determine whether index `idx` lies on the boundary of `idxs` or mesh `Ωₕ`.

An axis of length 1 is skipped: a point on it is not a boundary point for that axis. [`boundary_indices`](@ref) does not skip it, so it returns the facets of such an axis too.
"""
function is_boundary_index(idxs::CartesianIndices{D}, idx) where {D}
    _idx = CartesianIndex(idx)
    @inbounds for i in 1:D
        axis = idxs.indices[i]
        if length(axis) > 1 && (_idx[i] == first(axis) || _idx[i] == last(axis))
            return true
        end
    end
    return false
end

"""
    boundary_indices(idxs::CartesianIndices{D}) -> NTuple{2D, CartesianIndices{D}}
    boundary_indices(Ωₕ::AbstractMeshType{D}) -> NTuple{2D, CartesianIndices{D}}

Return all boundary facets of a `CartesianIndices` domain or mesh `Ωₕ` as a tuple of `CartesianIndices`.

Unlike [`is_boundary_index`](@ref), a length-1 axis is not skipped: its two facets are the whole axis, so each facet covers every point along it.
"""
@inline function boundary_indices(idxs::CartesianIndices{D}) where {D}
    sz = size(idxs)
    return ntuple(Val(2 * D)) do k
        axis = (k + 1) >> 1
        ranges = ntuple(Val(D)) do d
            d == axis ? (isodd(k) ? (1:1) : (sz[d]:sz[d])) : (1:sz[d])
        end
        idxs[ranges...]
    end
end

"""
    interior_indices(indices::CartesianIndices{D}) -> CartesianIndices{D}
    interior_indices(Ωₕ::AbstractMeshType{D}) -> CartesianIndices{D}

Compute the `CartesianIndices` representing the interior of a domain or mesh, excluding
all boundary points. Dimensions with a length of one or less remain unchanged.
"""
@inline function interior_indices(indices::CartesianIndices{D}) where {D}
    original_ranges = indices.indices

    interior_ranges_tuple = ntuple(Val(D)) do i
        @inbounds r = original_ranges[i]
        length(r) <= 1 ? UnitRange(r) : (first(r) + 1):(last(r) - 1)
    end

    return CartesianIndices(interior_ranges_tuple)
end

#------------------------------------------------------------------------------------------#
# Mesh-Level Delegation
#------------------------------------------------------------------------------------------#

@inline is_boundary_index(Ωₕ::AbstractMeshType, idx) = is_boundary_index(indices(Ωₕ), idx)
@inline boundary_indices(Ωₕ::AbstractMeshType) = boundary_indices(indices(Ωₕ))
@inline interior_indices(Ωₕ::AbstractMeshType) = interior_indices(indices(Ωₕ))
