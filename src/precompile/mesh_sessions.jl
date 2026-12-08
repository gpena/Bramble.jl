# precompile/mesh_sessions.jl: one full pass over the mesh interface (src/mesh/) --
# construction, indexed queries, iteration, mutation and display. Ordinary methods, so
# PrecompileTools caches them along with everything they call.

# 1D meshes are indexed by a scalar, nD meshes by the index tuple.
function _pc_indexed(Ωₕ::AbstractMeshType{1}, idx_tup)
    i = idx_tup[1]
    point(Ωₕ, i)
    spacing(Ωₕ, i)
    forward_spacing(Ωₕ, i)
    half_spacing(Ωₕ, i)
    half_point(Ωₕ, i)
    cell_measure(Ωₕ, i)
    return nothing
end

function _pc_indexed(Ωₕ::AbstractMeshType, idx_tup)
    point(Ωₕ, idx_tup)
    spacing(Ωₕ, idx_tup)
    forward_spacing(Ωₕ, idx_tup)
    half_spacing(Ωₕ, idx_tup)
    half_point(Ωₕ, idx_tup)
    cell_measure(Ωₕ, idx_tup)
    return nothing
end

# One full pass over the mesh interface: construction, queries, iteration and display
# (mutation is `_pc_mesh_mutation`). One method per dimension, so the mesh type and the
# index tuple of the `_pc_indexed` calls stay correlated; `_pc_mesh_queries` takes the rest.
function _pc_mesh_session(Ω::Domain{<:CartesianProduct{1}}, npts::Int, unif::Bool, be::Backend, label::Symbol)
    Ωₕ = mesh(Ω, npts, unif; backend = be)::Mesh1D
    idx = first(indices(Ωₕ))
    _pc_indexed(Ωₕ, Tuple(idx))
    _pc_indexed(_walk_mesh(Ωₕ), Tuple(idx))
    return _pc_mesh_queries(Ωₕ, idx, label)
end

function _pc_mesh_session(
        Ω::Domain{<:CartesianProduct{2}}, npts::NTuple{2, Int}, unif::NTuple{2, Bool}, be::Backend, label::Symbol
)
    Ωₕ = mesh(Ω, npts, unif; backend = be)::MeshnD{2}
    idx = first(indices(Ωₕ))
    _pc_indexed(Ωₕ, Tuple(idx))
    _pc_indexed(_walk_mesh(Ωₕ), Tuple(idx))
    return _pc_mesh_queries(Ωₕ, idx, label)
end

function _pc_mesh_queries(Ωₕ::AbstractMeshType{D}, idx::CartesianIndex{D}, label::Symbol) where {D}
    point(Ωₕ, idx)
    spacing(Ωₕ, idx)
    forward_spacing(Ωₕ, idx)

    dim(Ωₕ)
    dim(typeof(Ωₕ))
    eltype(Ωₕ)
    eltype(typeof(Ωₕ))
    topo_dim(Ωₕ)
    set(Ωₕ)
    backend(Ωₕ)
    markers(Ωₕ)
    npoints(Ωₕ)
    npoints(Ωₕ, Tuple)
    size(Ωₕ)
    length(Ωₕ)
    axes(Ωₕ)
    points(Ωₕ)
    half_points(Ωₕ)
    half_spacings(Ωₕ)
    hₘₐₓ(Ωₕ)
    hₘᵢₙ(Ωₕ)
    spacings(Ωₕ)
    cell_measures(Ωₕ)
    is_uniform(Ωₕ)
    is_collapsed(Ωₕ(1))

    indices(Ωₕ)
    boundary_indices(Ωₕ)
    interior_indices(Ωₕ)
    is_boundary_index(Ωₕ, idx)
    index_in_marker(Ωₕ, label)

    # The immutable state the assembly walk reads (gpena/Bramble.jl#437), and the same
    # queries through it.
    s = _walk_mesh(Ωₕ)
    points(s)
    spacings(s)
    half_spacings(s)
    cell_measures(s)
    npoints(s)
    is_uniform(s)
    _mesh_version(s)
    _marker_words(s)
    _marker_id(Ωₕ, label)

    # gpena/Bramble.jl#75: warms the plain accessors and the mesh's own iteration
    # protocol, not the deprecated `*_iterator` aliases these replace.
    for iter in (
        points(Ωₕ),
        half_points(Ωₕ),
        spacings(Ωₕ),
        half_spacings(Ωₕ),
        (cell_measure(Ωₕ, idx) for idx in indices(Ωₕ))
    )
        isempty(iter) || first(iter)
    end
    for p in Ωₕ
        p
    end

    Ωₕ[idx]
    sprint(show, Ωₕ)
    sprint(show, MIME"text/plain"(), Ωₕ)

    return Ωₕ
end

# Mesh mutation is a separate pass so the queries above stay on a pristine mesh. One method
# per mesh kind with the same body, so `Ωₕ` and `points(Ωₕ)` stay correlated: a 1D mesh
# takes a vector of points, an nD mesh a tuple.
function _pc_mesh_mutation(
        Ωₕ::Mesh1D{<:Backend, <:CartesianIndices{1}, <:AbstractVector, Float64}, dm::DomainMarkers
)
    # The one-argument path is for a mesh with no custom labels to begin with; every
    # `Ωₕ` reaching this function carries `dm`'s own, so calling it directly would throw
    # (correctly) rather than drop them on precompilation. Rebuild the mesh from scratch
    # through the public constructor instead, over the same geometric set, sizes and
    # uniformity: `mesh(X::CartesianProduct, ...)` provisions only the default
    # `:boundary`/`:interior` markers, so this exercises the intended no-custom-labels
    # case; the two-argument call right below already exercises the marked-mesh path.
    bare = mesh(
        set(Ωₕ),
        npoints(Ωₕ, Tuple),
        ntuple(i -> is_uniform(Ωₕ(i)), Val(1));
        backend = backend(Ωₕ)
    )
    iterative_refinement!(bare)
    iterative_refinement!(deepcopy(Ωₕ), dm)
    pts = points(Ωₕ)
    change_points!(deepcopy(bare), points(bare))
    change_points!(deepcopy(Ωₕ), dm, pts)
    markers!(deepcopy(Ωₕ), copy(markers(Ωₕ)))
    return nothing
end

function _pc_mesh_mutation(
        Ωₕ::MeshnD{2, <:Backend, <:CartesianIndices{2}, <:Tuple, Float64}, dm::DomainMarkers
)
    bare = mesh(
        set(Ωₕ),
        npoints(Ωₕ, Tuple),
        ntuple(i -> is_uniform(Ωₕ(i)), Val(2));
        backend = backend(Ωₕ)
    )
    iterative_refinement!(bare)
    iterative_refinement!(deepcopy(Ωₕ), dm)
    pts = points(Ωₕ)
    change_points!(deepcopy(bare), points(bare))
    change_points!(deepcopy(Ωₕ), dm, pts)
    markers!(deepcopy(Ωₕ), copy(markers(Ωₕ)))
    return nothing
end
