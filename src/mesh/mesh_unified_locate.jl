#------------------------------------------------------------------------------------------#
# Cell location on a unified mesh
#------------------------------------------------------------------------------------------#

# `locate_cell` on a `Mesh`, its walk state and its axis view, with the answer of the old
# layout's `Mesh1D` and `MeshnD` (gpena/Bramble.jl#787). One 1D body serves a `Mesh{1}`, a
# `MeshState{1}` and a view; the nD method runs it on every stored axis. The arithmetic is
# that of `mesh1d.jl`'s `_locate_uniform` and `_locate_search`, written on the axis points.

const _UnifiedLine = Union{Mesh{1}, MeshState{1}, _AxisView}

# The 1D set of axis `d`, read only by the device path.
@inline _line_set(Ωₕ::_MeshLike{1}, ::Int) = set(Ωₕ)
@inline _line_set(Ωₕ::_MeshLike, d::Int) = projection(set(Ωₕ), d)
@inline _line_set(v::_AxisView, ::Int) = set(v)

# The cell of `x` on the axis with points `pts`: `Ωₕ` and `d` name the axis's set and the
# mesh version, which the device path reads instead of the points.
@inline function _locate_line(pts::AbstractVector, unif::Bool, Ωₕ, d::Int, x::Real)
    n = length(pts)
    n <= 1 && return 1
    unif && return _locate_line_uniform(locality(typeof(pts)), pts, Ωₕ, d, x, n)
    return _locate_line_search(_host_array(pts), x, n)
end

# Host: estimate from the axis's own end points, then walk to the `searchsortedlast` answer.
# The ends are answered before `floor(Int, ...)`, which throws on ±Inf, NaN and on a quotient
# past `typemax(Int)`; NaN takes the last cell, as the search does.
function _locate_line_uniform(::HostLocality, pts::AbstractVector, Ωₕ, d::Int, x::Real,
        n::Int)
    a = pts[1]
    b = pts[n]
    x <= a && return 1
    (x >= b || isnan(x)) && return n - 1
    h = (b - a) / (n - 1)
    idx = clamp(floor(Int, (x - a) / h) + 1, 1, n - 1)

    # here a < x < b, so the walk stops inside 1:n-1 with pts[idx] <= x < pts[idx + 1]
    while idx < n - 1 && pts[idx + 1] <= x
        idx += 1
    end
    while idx > 1 && pts[idx] > x
        idx -= 1
    end
    return idx
end

# Device: no scalar reads. At version 0 the points are the ones built from the set, so the
# closed form on its end points holds, with one correction step against the closed-form
# neighbours of the estimate; once the points moved, search a host copy of them.
function _locate_line_uniform(::DeviceLocality, pts::AbstractVector, Ωₕ, d::Int, x::Real,
        n::Int)
    _mesh_version(Ωₕ) == 0 || return _locate_line_search(_host_array(pts), x, n)

    a, b = convert.(eltype(pts), extrema(_line_set(Ωₕ, d)))
    x <= a && return 1
    (x >= b || isnan(x)) && return n - 1
    h = (b - a) / (n - 1)
    idx = floor(Int, (x - a) / h) + 1

    # `(x - a) / h` can round either side of an integer at a node, so compare against the
    # two closed-form neighbours of `idx` and shift by one; at most one branch fires
    upper = a + idx * h
    if x >= upper
        idx += 1
    else
        lower = a + (idx - 1) * h
        if x < lower
            idx -= 1
        end
    end

    return clamp(idx, 1, n - 1)
end

function _locate_line_search(pts::AbstractVector, x::Real, n::Int)
    if x <= pts[1]
        return 1
    elseif x >= pts[n]
        return n - 1
    end
    return clamp(searchsortedlast(pts, x), 1, n - 1)
end

# A view reads its parent's current axis through the public accessors only.
@inline function locate_cell(Ωₕ::_UnifiedLine, x::Real)
    return _locate_line(points(Ωₕ), is_uniform(Ωₕ), Ωₕ, 1, x)
end

@inline function locate_cell(Ωₕ::_MeshLike{D}, x::NTuple{D, Real}) where {D}
    axes = _axes(Ωₕ)
    return CartesianIndex(ntuple(d -> _locate_line(points(axes[d]), is_uniform(axes[d]),
            Ωₕ, d, x[d]), Val(D)))
end

# Disambiguates against `locate_cell(::AbstractMeshType{1}, ::Tuple{Real})` (`queries.jl`),
# with the `Int` a `Mesh1D` answers for a 1-tuple.
@inline locate_cell(Ωₕ::_MeshLike{1}, x::NTuple{1, Real}) = locate_cell(Ωₕ, x[1])
