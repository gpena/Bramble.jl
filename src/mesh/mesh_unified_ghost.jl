# mesh_unified_ghost.jl
#
# The ghost mesh over a unified `Mesh` (gpena/Bramble.jl#787): a `GhostMesh` whose padded
# mesh is a `Mesh{D}` built from the padded axis vectors in one step. A stale padded mesh is
# refreshed by one `change_points!` on the padded parent, so its version moves once per
# refresh, where the old layout moved it once per axis. The physical and the padded state
# are then one type, `MeshState`, and the walk state of the ghost mesh holds two of them.
#
# The ghost mesh stays the wrapper of `ghost_mesh.jl`: its accessors, facet queries, ghost
# numbering and `_walk_mesh` are written on `GhostMesh{D}` and are untouched. The state types
# are parameters of `Mesh`, so `_batch_state_type(GhostMesh{D, M, P})` needs no method of its
# own (`mesh_unified_consumers.jl` gives `Mesh` its state).
#
# See also: `mesh_unified.jl`, `ghost_mesh.jl`, `GhostMesh`

#------------------------------------------------------------------------------------------#
# Construction
#------------------------------------------------------------------------------------------#

# The padded axis over `p`, which it keeps. A padded axis is checked as `set_points!` would
# check it: a tight valid `p` can tie in floating point, and the metrics of an unchecked one
# would be wrong. An axis with no ghost is a copy of the physical one.
function _padded_unified_axis(ax::_Axis, p::AbstractVector, padded::Bool)
    padded || return _copy_axis(ax)
    _check_axis_points(ax, p)
    return _build_axis(p, false)
end

# The set of the padded mesh: the physical interval on an axis with no ghost, the interval
# spanned by the padded points on the others. The element type stays the physical set's.
function _padded_set(s::CartesianProduct{D, T}, axes::NTuple{D, _Axis}, active) where {D, T}
    ivs = ntuple(Val(D)) do d
        a = projection(s, d)
        active[d][1] || active[d][2] ? interval(T(first(axes[d].pts)), T(last(axes[d].pts))) :
        a
    end
    return D == 1 ? only(ivs) : foldl(×, ivs)
end

function GhostMesh(Ωₕ::Mesh{D}; ghosts = :boundary) where {D}
    active = _ghost_facets(Val(D), ghosts)
    n = npoints(Ωₕ, Tuple)
    for d in 1:D
        (active[d][1] || active[d][2]) && n[d] < 2 && _throw_ghost_axis_too_short(d, n[d])
    end
    lo = ntuple(d -> Int(active[d][1]), Val(D))
    psize = ntuple(d -> n[d] + Int(active[d][1]) + Int(active[d][2]), Val(D))
    counts = [active[d][s] ? prod(_ghost_transverse(n, d)) : 0 for s in 1:2, d in 1:D]
    starts = cumsum([0; vec(counts)])
    offset = ntuple(d -> (starts[2d - 1], starts[2d]), Val(D))
    idxs = CartesianIndices(psize)

    s = _st(Ωₕ)
    axes = ntuple(Val(D)) do d
        p = _padded_axis_points(_host_array(s.axes[d].pts), active[d]...)
        _padded_unified_axis(s.axes[d], p, active[d][1] || active[d][2])
    end
    state = MeshState(_padded_set(s.set, axes, active), s.backend, axes,
        _no_marker_words(prod(psize)), 0, _next_mesh_uid())
    padded = Mesh(state, MeshMarkers(), Dict{Symbol, Int}())

    G = GhostMesh{D, typeof(Ωₕ), typeof(padded)}(
        Ωₕ, padded, idxs, n, lo, active, offset, starts[end],
        _mesh_version(Ωₕ), _marker_stamp(Ωₕ))
    _store_markers!(padded, _padded_markers(G))
    return G
end

#------------------------------------------------------------------------------------------#
# Staleness
#------------------------------------------------------------------------------------------#

# The padded points of every axis from the physical mesh `p`, as `change_points!` takes them:
# a vector in 1D, a tuple of vectors from 2D on.
@inline function _padded_points(G::GhostMesh{D}) where {D}
    x = ntuple(d -> _padded_axis_points(_host_array(_axes(G.physical)[d].pts), G.active[d]...),
        Val(D))
    return D == 1 ? only(x) : x
end

# One `change_points!` on the padded mesh moves every axis, so its version goes up once. A
# point count the physical mesh no longer has (`set_points!(Ωₕ, d, pts)` with another count)
# is stale, as after a refinement of the old layout.
@noinline function _refresh!(G::GhostMesh{D, <:Mesh, <:Mesh}) where {D}
    p = G.physical
    npoints(p, Tuple) == G.n || _throw_ghost_mesh_stale(G, npoints(p, Tuple))
    if _mesh_version(p) != G.version
        change_points!(G.padded, _padded_points(G))
        G.version = _mesh_version(p)
    end
    if _marker_stamp(p) != G.marker_stamp
        _store_markers!(G.padded, _padded_markers(G))
        G.marker_stamp = _marker_stamp(p)
    end
    return nothing
end

#------------------------------------------------------------------------------------------#
# The ghost space
#------------------------------------------------------------------------------------------#

# `gridspace(Ωₕ; ghosts)` on a unified mesh: the method of `ghost_gridspace.jl` for a
# `Mesh1D` or `MeshnD`, on a `Mesh`.
function _gridspace_ghosts(Ωₕ::Mesh,
        ghosts::Union{Symbol, Tuple{Symbol, Vararg{Symbol}}})
    G = GhostMesh(Ωₕ; ghosts = ghosts)
    P = _gridspace(G, _ghost_space_weights(G))
    T = eltype(P)
    be = backend(Ωₕ)
    d = fill!(_backend_vector(be, T, npoints(G)), zero(T))
    return GhostGridSpace(P, _closure_matrix(be, T, _ghost_selection(G, T)), d)
end
