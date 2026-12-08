# region_markers.jl: region labelling for polygon and level-set markers, moved out of
# `marker.jl`, which keeps the marker table, the symbol and condition markers, and `set_markers!`.

#=
A polygon marker classifies each node by its signed distance s to the polygon's boundary:
on the boundary when |s| <= τ, inside when s < -τ, outside when s > τ. The tolerance
τ = max(√ε hₘᵢₙ, 10³ ε L) + 4 ε M follows the mesh spacing hₘᵢₙ, so a node a rounding error
off an edge (a moved point, a refined grid) is still on it, and scales with the polygon's
extent L. The 10³ ε L term keeps τ above the rounding of `signed_distance` itself when a
sliver cell makes hₘᵢₙ tiny, where √ε hₘᵢₙ alone falls below it and boundary nodes are lost.

ε is the larger machine epsilon of the points' and the vertices' types. A `Float32` node
meant to sit on a `Float64` edge, or a `Float64` node on a `Float32` edge, is a `Float32`
rounding off it, which a `Float64` ε would not cover. That rounding is up to ε |x| / 2 and
grows with the coordinates, not with hₘᵢₙ or L: on [1000, 1001]² it reaches 3e-5 against
10³ ε L ≈ 2.4e-5 for an extent of 0.2. The 4 ε M term, M the largest coordinate magnitude of
the polygon's vertices, covers it; on that grid it is 5e-4, far below the spacing 0.01. M
leaves out the grid: a node within τ of an edge has coordinates about the vertices' size,
and a far grid corner would widen τ around a small polygon and swallow its nodes.
=#

"""
    _set_markers_regions!(mesh_markers::MeshMarkers, regions, fitted::Tuple, Ωₕ::AbstractMeshType) -> Nothing

Mark the interior, boundary and exterior nodes of every polygon and level-set marker in
`regions`. `fitted` holds, per region, the polygon `mesh` inscribed in a level-set curve
(`nothing` for a polygon marker, which labels by its own polygon).
"""
function _set_markers_regions!(mesh_markers::MeshMarkers, regions, fitted::Tuple, Ωₕ)
    isempty(regions) && return nothing
    length(fitted) == length(regions) || throw(DimensionMismatch("one fitted polygon per region"))
    pts = host_points(Ωₕ)
    # `map` over the two tuples unrolls, keeping each region with its own fitted polygon.
    map(regions, fitted) do marker, fit
        Li, Lb, Le = _region_marker_labels(marker)
        inside, on, outside = mesh_markers[Li], mesh_markers[Lb], mesh_markers[Le]
        _label_region!(inside, on, outside, identifier(marker), fit, Ωₕ, pts, label(marker))
    end
    return nothing
end

# A polygon labels the nodes by the signed distance to it.
function _label_region!(inside, on, outside, P::Polygon, ::Nothing, Ωₕ, pts, _)
    linear_indices = LinearIndices(npoints(Ωₕ, Tuple))
    τ = _polygon_tolerance(P, pts)
    @inbounds for idx in indices(Ωₕ)
        k = linear_indices[idx]
        s = signed_distance(P, _condition_point(pts, idx))
        if abs(s) <= τ
            on[k] = true
        elseif s < 0
            inside[k] = true
        else
            outside[k] = true
        end
    end
    return nothing
end

# A level set labels the nodes by the polygon fitted to it.
_label_region!(inside, on, outside, ::LevelSet, P::Polygon, _, pts, _) = _label_fitted!(
    inside, on, outside, P, pts)

@noinline function _label_region!(_, _, _, ::LevelSet, ::Nothing, _, _, label)
    return _throw_levelset_refusal(label)
end

@noinline function _throw_levelset_refusal(label)
    throw(ArgumentError("the level-set marker :$label labels the nodes by the polygon that " *
                        "mesh(Ω, npts, unif) fits to its curve together with the grid lines, " *
                        "and no mesh keeps that polygon: build the mesh with mesh(Ω, npts, " *
                        "unif) instead of set_markers!, change_points! or iterative_refinement!."))
end

# Refuses a level-set marker before a caller mutates its mesh: `iterative_refinement!` and
# `change_points!` refine or move the points first and mark them after, so the refusal of
# `_label_region!` would come too late and leave the mesh changed (#866, #891).
function _check_no_levelset_regions(domain_markers)
    for m in regions(domain_markers)
        identifier(m) isa LevelSet && _throw_levelset_refusal(label(m))
    end
    return nothing
end

# The node (i, j) of the lines `X`, `Y` that is the point `v`, or `nothing` when `v` is none.
function _fitted_node(X, Y, v)
    i, j = searchsortedfirst(X, v[1]), searchsortedfirst(Y, v[2])
    return i <= length(X) && j <= length(Y) && X[i] == v[1] && Y[j] == v[2] ? (i, j) : nothing
end

# Labels of the nodes of the lines `X`, `Y` by the closed polygon whose vertices are the nodes
# `ij` in order: 0 at a vertex, -1 inside, 1 outside. A vertical ray up from a node of column
# `i` crosses (half-open: one end at a larger x) only edges with an end on column `i`, so the
# parity of those edges above a node says which side it is on. Consecutive vertices must be
# corners of one cell. Linear in the nodes and vertices, where the signed distance is their
# product. The matrix is `length(X) * length(Y)` bytes, and a bit matrix of the same shape is
# the scratch.
function _fitted_labels(X, Y, ij::AbstractVector{NTuple{2, Int}})
    nx, ny = length(X), length(Y)
    toggle = falses(nx, ny)
    for k in eachindex(ij)
        (i, j), (i₂, j₂) = ij[k], ij[mod1(k + 1, length(ij))]
        i == i₂ && continue
        iₑ, jₑ = i < i₂ ? (i, j) : (i₂, j₂)
        toggle[iₑ, jₑ] = !toggle[iₑ, jₑ]
    end
    lbl = Matrix{Int8}(undef, nx, ny)
    @inbounds for i in 1:nx
        above = false
        for j in ny:-1:1
            lbl[i, j] = above ? Int8(-1) : Int8(1)
            above ⊻= toggle[i, j]
        end
    end
    for (i, j) in ij
        lbl[i, j] = Int8(0)
    end
    return lbl
end

# Labels the nodes of the lines `pts` by the polygon `P` whose vertices are nodes: a vertex
# is a boundary node, any other node is inside or outside (see `_fitted_labels`).
function _label_fitted!(inside, on, outside, P::Polygon, pts::NTuple{2, AbstractVector})
    X, Y = pts
    V = P.vertices
    ij = Vector{NTuple{2, Int}}(undef, length(V))
    for (k, v) in enumerate(V)
        n = _fitted_node(X, Y, v)
        n === nothing && _throw_fitted_off_node(v)
        ij[k] = n
    end
    lbl = _fitted_labels(X, Y, ij)
    @inbounds for k in eachindex(lbl)
        l = lbl[k]
        if l == 0
            on[k] = true
        elseif l < 0
            inside[k] = true
        else
            outside[k] = true
        end
    end
    return nothing
end

@noinline function _throw_fitted_off_node(v)
    throw(ArgumentError("the polygon fitted to the level set has the vertex $v, which is not " *
                        "a node of the mesh's lines."))
end

# The boundary tolerance of polygon `P` on a grid with axis points `pts`: see the note above.
# An axis with a single point has no spacing; with none at all, hₘᵢₙ is the extent.
function _polygon_tolerance(P::Polygon, pts::NTuple{2, AbstractVector})
    T = float(promote_type(eltype(pts[1]), eltype(pts[2]), eltype(eltype(P.vertices))))
    ε = T(max(eps(float(eltype(pts[1]))), eps(float(eltype(pts[2]))),
        eps(float(eltype(eltype(P.vertices))))))
    V = P.vertices
    L = T(_polygon_extent(V))
    h = typemax(T)
    for x in pts
        for i in 2:length(x)
            h = min(h, T(x[i] - x[i - 1]))
        end
    end
    isinf(h) && (h = L)
    M = T(maximum(v -> max(abs(v[1]), abs(v[2])), V))
    return max(sqrt(ε) * h, 1000 * ε * L) + 4 * ε * M
end
