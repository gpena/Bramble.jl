# mesh_unified_fitted.jl
#
# The fitted grid of a polygon or level-set domain on a unified `Mesh` (gpena/Bramble.jl#787):
# the grid lines are closed on plain vectors before the mesh exists, through a method of
# `_close_axes` for a non-empty tuple of regions.
#
# See also: `mesh_unified.jl`, `polygon_spaces`

#------------------------------------------------------------------------------------------#
# Grid closure on the seed vectors
#------------------------------------------------------------------------------------------#

# The lines of a domain with polygon or level-set markers, and the polygon fitted to each
# region, as `_close_grid!` (meshnd.jl) gives them, but on the seed vectors: the axes are
# built from the result once, so no half-built mesh is mutated and the point counts the
# closure chose are the counts the mesh is born with. Polygon markers close the seeds
# (`_grid_closure`), with `nothing` as each fitted region; one level-set marker, with no
# polygon beside it, fits them to its curve (`_levelset_grid`) and the polygon it returns
# labels the nodes.
function _close_axes(regs::Tuple{Any, Vararg}, seeds::NTuple{2, AbstractVector})
    ids = map(identifier, regs)
    nls = count(P -> P isa LevelSet, ids)
    if nls == 0
        xs, ys = _grid_closure(ids, seeds[1], seeds[2])
        return (xs, ys), map(_ -> nothing, regs)
    end
    (nls == 1 && length(ids) == 1) || _throw_levelset_markers(nls, length(ids) - nls)
    X, Y, P = _levelset_grid(only(ids).φ, seeds[1], seeds[2])
    return (X, Y), (P,)
end

#------------------------------------------------------------------------------------------#
# Polygon spaces
#------------------------------------------------------------------------------------------#

# `polygon_spaces` (polygon_space.jl) on a unified mesh: the same checks, then the shared
# `_polygon_spaces` over the ghost mesh with no ghosts, whose padded indices are the mesh's.
function polygon_spaces(Ωₕ::Mesh{2}, label::Symbol, g)
    labels = _region_marker_labels(label)
    m = markers(Ωₕ)
    all(L -> haskey(m, L), labels) || _throw_polygon_label(label)
    inn, Γ = BitVector(m[labels[1]]), BitVector(m[labels[2]])
    ext = .!(inn .| Γ)
    n = npoints(Ωₕ, Tuple)
    car, lin = CartesianIndices(n), LinearIndices(n)
    _check_polygon_fit(inn, Γ, ext, car, label)
    any(inn) || _throw_polygon_empty(label)

    G = GhostMesh(Ωₕ; ghosts = ())
    return _polygon_spaces(Ωₕ, _gridspace(G, _ghost_space_weights(G)), label, g, inn, Γ,
        ext, car, lin)
end
