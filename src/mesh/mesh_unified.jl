# mesh_unified.jl
#
# One mesh struct for every dimension (gpena/Bramble.jl#787): `Mesh{D}` holds its `D` axes
# as immutable `_Axis` values inside one immutable `MeshState`, which the mesh stores and
# `_walk_mesh` returns as it is. It sits beside `Mesh1D` and `MeshnD` and replaces them if
# the prototype is adopted, so it answers the same accessors with the same shapes: a vector
# per quantity in 1D, a tuple of vectors from 2D on.
#
# See also: `Mesh1D`, `MeshnD`, `AbstractMeshType`

#------------------------------------------------------------------------------------------#
# Types
#------------------------------------------------------------------------------------------#

"""
    _Axis{VT <: AbstractVector}

The geometry of one coordinate axis of a `Mesh`, plain arrays and bits
only, so it can cross a task boundary.

# Fields

  - `pts`: grid points ``x_i``, ``i = 1, \\dots, N``.
  - `half_pts`: cell boundaries ``x_{i+1/2}``, ``i = 1, \\dots, N+1``.
  - `half_spacings`: cell widths ``h_{i+1/2}``, ``i = 1, \\dots, N``.
  - `spacings`: backward spacings ``h_i = x_i - x_{i-1}``, with ``h_1 = x_2 - x_1``.
  - `collapsed`: whether the interval is degenerate (a single point).
  - `uniform`: the default-tolerance `is_uniform` answer for these points.
"""
struct _Axis{VT <: AbstractVector}
    pts::VT
    half_pts::VT
    half_spacings::VT
    spacings::VT
    collapsed::Bool
    uniform::Bool
end

"""
    MeshState{D, BT, T, AX, WT} <: AbstractMeshType{D}

The immutable state of a `Mesh`: the set, backend, one `_Axis` per coordinate, the marker words, the geometry version and the identity of
the mesh. It holds plain arrays and isbits values only (gpena/Bramble.jl#437), so the
assembly walk can pass it to a task where a mutable mesh holding a `Dict` cannot go.
[`_walk_mesh`](@ref)`(Ωₕ)` returns the stored state, and `s(d)` the axis `d` of a state `s`.

It has no `indices` field: the indices follow from the point counts of the axes
(gpena/Bramble.jl#1073). Like a `Mesh1DState`, a state taken before a point change with an
unchanged count still aliases the mutated arrays, and only its `version` tells it is stale.

# Fields

  - `set`: the `D`-dimensional [`CartesianProduct`](@ref) the mesh discretises.
  - `backend`: the linear algebra [`Backend`](@ref).
  - `axes`: the tuple of `D` axes.
  - `words`: one column of `BitVector` chunks per marker label, a `Matrix{UInt64}` on a mesh.
  - `version`: the geometry version; see [`_mesh_version`](@ref).
  - `uid`: an identity unique to the owning mesh, kept across its mutations.
"""
struct MeshState{D, BT <: Backend, T, AX <: NTuple{D, _Axis}, WT <: AbstractMatrix{UInt64}} <:
       AbstractMeshType{D}
    set::CartesianProduct{D, T}
    backend::BT
    axes::AX
    words::WT
    version::Int
    uid::UInt64
end

"""
    Mesh{D, S <: MeshState{D}, A} <: AbstractMeshType{D}

Structured tensor-product mesh of dimension `D`, one type for 1D, 2D and 3D.

The geometry lives in the immutable `MeshState` the mesh stores.
Every mutation of the points or the marker labels stores a new state, so the mesh holds no
function type and no per-problem parameter: two domains that differ only in a predicate
marker give the same type (gpena/Bramble.jl#762). The geometry version counts point
changes only, as that of a `Mesh1D` does: a marker store rebuilds the marker words and
redraws `marker_stamp` and leaves the version alone.

From 2D on the mesh keeps one internal `Mesh{1}` per axis, built with the mesh and sharing
its axis arrays, as a `MeshnD` keeps its submeshes. A mutator refreshes in place the axis
meshes of the axes it moves, so no move builds one. The view `Ωₕ(d)` and the Kronecker
factors read them. Their points move with the parent's alone, since they refuse the public
mutators.

# Fields

  - `state`: the `MeshState`.
  - `markers`: [`MeshMarkers`](@ref) dictionary mapping symbols to `BitVector` indicators.
  - `marker_ids`: `Dict{Symbol, Int}`, the column of each label in the state's marker words.
  - `marker_stamp`: a counter value drawn afresh at construction and at every marker
    replacement, so a cached marker read can tell the markers changed.
  - `predicate_labels`: the labels defined by a predicate of position, whose sets a point
    change leaves stale (see [`change_points!`](@ref)).
  - `axis_meshes`: the `D` axis meshes from 2D on; `()` on a 1D mesh, which is its own
    axis, and `nothing` on an axis mesh.
"""
mutable struct Mesh{D, S <: MeshState{D}, A <: Union{Nothing, Tuple}} <: AbstractMeshType{D}
    state::S
    markers::MeshMarkers
    marker_ids::Dict{Symbol, Int}
    marker_stamp::UInt64
    predicate_labels::Vector{Symbol}
    axis_meshes::A
end

# An axis mesh of a `Mesh`: internal, refreshed by its parent's mutators only.
const _AxisMesh = Mesh{1, <:MeshState{1}, Nothing}

# The mesh over `state` with a fresh marker stamp, and from 2D on its axis meshes.
function Mesh(state::MeshState{D}, markers::MeshMarkers, marker_ids::Dict{Symbol, Int},
        predicate_labels::Vector{Symbol} = Symbol[]) where {D}
    ms = D == 1 ? () : ntuple(d -> _new_axis_mesh(state, d, state.backend), Val(D))
    return Mesh{D, typeof(state), typeof(ms)}(state, markers, marker_ids, _next_mesh_uid(),
        predicate_labels, ms)
end

# The geometric markers of the axis mesh `m`, for its current point count.
function _store_axis_markers!(m::_AxisMesh)
    mm = MeshMarkers()
    _ensure_geometric_markers!(mm, m)
    _store_markers!(m, mm)
    return nothing
end

# An axis mesh over axis `d` of the state `s`, sharing its arrays, on the backend `be`, with
# the geometric markers and an identity of its own.
function _new_axis_mesh(s::MeshState, d::Int, be::Backend)
    ax = s.axes[d]
    st = MeshState(projection(s.set, d), be, (ax,), _no_marker_words(length(ax.pts)), 0,
        _next_mesh_uid())
    m = Mesh{1, typeof(st), Nothing}(st, MeshMarkers(), Dict{Symbol, Int}(), _next_mesh_uid(),
        Symbol[], nothing)
    _store_axis_markers!(m)
    return m
end

# The mesh axis `d` of `Ωₕ` is read from: a 1D mesh is its own.
@inline _axis_mesh(Ωₕ::Mesh{1}, ::Integer) = Ωₕ
@inline _axis_mesh(Ωₕ::Mesh, d::Integer) = (getfield(Ωₕ, :axis_meshes)::Tuple)[d]

# Brings the axis mesh of axis `d` to the parent's axis, one version on; a new point count
# rebuilds its geometric markers, which redraws its marker stamp. A 1D mesh has none.
_refresh_axis_mesh!(::Mesh{1}, ::Integer) = nothing
function _refresh_axis_mesh!(Ωₕ::Mesh, d::Integer)
    m = _axis_mesh(Ωₕ, d)
    s = _st(m)
    ax = _axes(Ωₕ)[d]
    recount = length(ax.pts) != npoints(m)
    _set_state!(m, _updated(s; axes = (ax,), version = s.version + 1))
    recount && _store_axis_markers!(m)
    return nothing
end

# Both a `Mesh` and its state answer the geometric accessors below.
const _MeshLike{D} = Union{Mesh{D}, MeshState{D}}

@inline _st(Ωₕ::Mesh) = getfield(Ωₕ, :state)
@inline _st(s::MeshState) = s
@inline _axes(Ωₕ::_MeshLike) = _st(Ωₕ).axes

@inline _walk_mesh(Ωₕ::Mesh) = _st(Ωₕ)
@inline _walk_mesh(s::MeshState) = s

@inline _set_state!(Ωₕ::Mesh, s::MeshState) = (setfield!(Ωₕ, :state, s); return nothing)

# `s` with the named fields replaced. The mesh stores the result in a field typed by `s`, so
# the new fields must keep its type.
@inline function _updated(s::MeshState; axes = s.axes, words = s.words,
        version = s.version, uid = s.uid)
    return MeshState(s.set, s.backend, axes, words, version, uid)
end

@inline (s::MeshState{D})(d::Integer) where {D} = _axis(s, d)

@inline function _axis(s::MeshState{D}, d::Integer) where {D}
    @boundscheck 1 <= d <= D || throw(BoundsError(s.axes, d))
    return @inbounds s.axes[d]
end

@inline _mesh_version(Ωₕ::_MeshLike) = _st(Ωₕ).version

@inline set(Ωₕ::_MeshLike) = _st(Ωₕ).set
@inline backend(Ωₕ::_MeshLike) = _st(Ωₕ).backend

# The indices follow from the axes (gpena/Bramble.jl#1073), so no field can disagree.
@inline indices(Ωₕ::_MeshLike) = CartesianIndices(npoints(Ωₕ, Tuple))

@inline eltype(::MeshState{D, BT}) where {D, BT} = eltype(BT)
@inline eltype(::Type{<:MeshState{D, BT}}) where {D, BT} = eltype(BT)
@inline eltype(::Mesh{D, <:MeshState{D, BT}}) where {D, BT} = eltype(BT)
@inline eltype(::Type{<:Mesh{D, <:MeshState{D, BT}}}) where {D, BT} = eltype(BT)

#------------------------------------------------------------------------------------------#
# Marker plumbing
#------------------------------------------------------------------------------------------#

@inline _marker_words(Ωₕ::_MeshLike) = _st(Ωₕ).words
@inline _marker_ids(Ωₕ::Mesh) = getfield(Ωₕ, :marker_ids)
@inline _marker_stamp(Ωₕ::Mesh) = getfield(Ωₕ, :marker_stamp)
@inline _predicate_labels(Ωₕ::Mesh) = getfield(Ωₕ, :predicate_labels)

# A `Mesh` is nobody's submesh: no labels, and no vector built to say so.
@inline _parent_predicate_labels(::Mesh) = ()

# Replaces the marker dictionary, its label table and the state's words together. A label set
# may change after construction; the word matrix is rebuilt, never resized.
function _store_markers!(Ωₕ::Mesh, mesh_markers, predicate_labels = Symbol[])
    mm = convert(MeshMarkers, mesh_markers)
    ids, words = _marker_table(mm, npoints(Ωₕ))
    setfield!(Ωₕ, :markers, mm)
    setfield!(Ωₕ, :marker_ids, ids)
    setfield!(Ωₕ, :predicate_labels, Symbol[predicate_labels...])
    _set_state!(Ωₕ, _updated(_st(Ωₕ); words))
    setfield!(Ωₕ, :marker_stamp, _next_mesh_uid())
    return nothing
end

# Re-marks in place when the label set is unchanged (`_remark_markers!`, marker.jl).
_remark_in_place!(Ωₕ::Mesh, domain_markers, fitted::Tuple) = _remark_markers!(
    Ωₕ, domain_markers, fitted)

#------------------------------------------------------------------------------------------#
# Axis geometry on plain vectors
#------------------------------------------------------------------------------------------#

# The quantities of an axis derived from its points, written into `h` (backward spacings),
# `xh` (cell boundaries) and `hh` (cell widths). The expressions are those of `spacing!`,
# `half_points!` and `half_spacing!` (mesh1d.jl), so a unified axis matches a `Mesh1D`'s to
# the bit. Spacings come first because the cell widths read them.
function _axis_metrics!(h::Vector, xh::Vector, hh::Vector, pts::Vector, collapsed::Bool)
    n = length(pts)
    if collapsed || n < 2
        fill!(h, zero(eltype(h)))
    else
        @inbounds begin
            h[1] = pts[2] - pts[1]
            @simd for i in 2:n
                h[i] = pts[i] - pts[i - 1]
            end
        end
    end

    @inbounds begin
        xh[1] = pts[1]
        xh[n + 1] = pts[n]
        @simd ivdep for i in 2:n
            xh[i] = (pts[i] + pts[i - 1]) * 0.5
        end

        hh[1] = h[1] * 0.5
        hh[n] = h[n] * 0.5
        @simd ivdep for i in 2:(n - 1)
            hh[i] = (h[i] + h[i + 1]) * 0.5
        end
    end
    return nothing
end

# The default-tolerance uniformity of an axis, what `_Axis.uniform` stores. `mag` comes from
# the points, which `change_points!` keeps current, not from the set.
function _uniform_flag(pts::Vector, h::Vector)
    n = length(h)
    n <= 1 && return true
    mag = max(abs(first(pts)), abs(last(pts)))
    h_ref = h[1]
    return _uniform_scan(h, h_ref, _default_is_uniform_tol(eltype(pts), h_ref, n, mag), n)
end

# The axis over the points `pts`, which it keeps.
function _build_axis(pts::Vector, collapsed::Bool)
    n = length(pts)
    h, xh, hh = similar(pts, n), similar(pts, n + 1), similar(pts, n)
    _axis_metrics!(h, xh, hh, pts, collapsed)
    return _Axis(pts, xh, hh, h, collapsed, _uniform_flag(pts, h))
end

# Points `pts` written into the arrays of `ax`, and the axis over them. The arrays stay where
# they are, so a state taken earlier aliases them, as in `Mesh1D`.
function _store_axis!(ax::_Axis, pts)
    ax.pts .= pts
    _axis_metrics!(ax.spacings, ax.half_pts, ax.half_spacings, ax.pts, ax.collapsed)
    return _Axis(ax.pts, ax.half_pts, ax.half_spacings, ax.spacings, ax.collapsed,
        _uniform_flag(ax.pts, ax.spacings))
end

# Refuse, before any mutation, points that would turn into a wrong geometry: the checks of
# `_check_set_points` (mesh1d.jl) on an axis, with the same messages.
function _check_axis_points(ax::_Axis, pts)
    n = length(pts)
    n == 0 && _throw_set_points_empty()
    ax.collapsed && n > 1 && _throw_collapsed_set_points(n, first(ax.pts), last(ax.pts))
    x = _host_array(pts)
    T = eltype(ax.pts)
    k₀ = firstindex(x)
    @inbounds for k in eachindex(x)
        xₖ = convert(T, x[k])
        isfinite(xₖ) || _throw_set_points_not_finite(k, xₖ)
        k > k₀ || continue
        xₖ₋₁ = convert(T, x[k - 1])
        xₖ <= xₖ₋₁ && _throw_set_points_not_increasing(k, xₖ, xₖ₋₁, T)
        hₖ = xₖ - xₖ₋₁
        isfinite(hₖ) || _throw_set_points_overflow("spacing", k, x, T)
        isfinite(convert(T, (xₖ + xₖ₋₁) * 0.5)) ||
            _throw_set_points_overflow("half-point", k, x, T)
        k > k₀ + 1 || continue
        hₖ₋₁ = xₖ₋₁ - convert(T, x[k - 2])
        isfinite(convert(T, (hₖ₋₁ + hₖ) * 0.5)) ||
            _throw_set_points_overflow("cell measure", k - 1, x, T)
    end
    return nothing
end

#------------------------------------------------------------------------------------------#
# Constructor
#------------------------------------------------------------------------------------------#

@noinline function _throw_unified_host_only(be)
    throw(ArgumentError("the unified mesh prototype stores host arrays; the backend $(typeof(be)) " *
                        "gives a vector that is not an Array"))
end

# The seed points of an axis: the draw `_mesh` (mesh1d.jl) makes, on a plain vector.
function _seed_axis(I::CartesianProduct{1}, n::Int, unif::Bool, be)
    n >= 1 || _throw_no_mesh_points(n)
    x = vector(be, n)
    x isa Array || _throw_unified_host_only(be)
    _points!(x, I, unif)
    unif && n >= 2 && _check_uniform_distinct(x, I)
    return x
end

# The finite checks of `_mesh` (mesh1d.jl) on a built axis.
function _check_axis_finite(ax::_Axis, I::CartesianProduct{1})
    n = length(ax.pts)
    a, b = extrema(I)
    all(isfinite, ax.half_pts) || _throw_mesh_overflow("half-point", n, a, b, eltype(ax.pts))
    all(isfinite, ax.spacings) || _throw_mesh_overflow("spacing", n, a, b, eltype(ax.pts))
    all(isfinite, ax.half_spacings) ||
        _throw_mesh_overflow("cell measure", n, a, b, eltype(ax.pts))
    return nothing
end

# The grid lines of a domain without polygon or level-set markers are the seeds, and no region
# is fitted. A domain with such markers closes the lines first (`mesh_unified_fitted.jl`), by a
# method of this function for a non-empty tuple.
@inline _close_axes(::Tuple{}, seeds::Tuple) = (seeds, ())

"""
    _unified_mesh(Ω::Domain, npts::NTuple{D, Int}, unif::Union{Bool, NTuple{D, Bool}}; backend = backend(eltype(Ω)), warn_marker_mismatch = true) -> Mesh{D}
    _unified_mesh(Ω::Domain, npts::NTuple{D, Int}; uniform = true, backend = backend(eltype(Ω)), warn_marker_mismatch = true) -> Mesh{D}
    _unified_mesh(Ω::Domain{<:CartesianProduct{D}}, npts::Int[, unif]; ...) -> Mesh{D}

Build the unified `Mesh` of the domain `Ω`, with the positional forms and
keywords of [`mesh`](@ref). The points of each axis are drawn by the routine a `Mesh1D` uses,
in axis order, so a seeded non-uniform mesh has the points `mesh` gives, and the derived
quantities are computed by the same arithmetic on plain vectors.

The prototype stores host arrays. On a domain with polygon or level-set markers the seed
points are closed (or fitted to the curve) as plain vectors first, as `mesh` closes them, and
the axes are built from the closed lines, so the point counts can differ from `npts`.

# Throws

  - `ArgumentError`: the same refusals as [`mesh`](@ref), and a backend whose vectors are not
    `Array`s.
"""
function _unified_mesh(Ω::Domain, npts::NTuple{D, Int}, unif::Union{Bool, NTuple{D, Bool}};
        backend = backend(eltype(Ω)), warn_marker_mismatch::Bool = true) where {D}
    return _build_mesh(Ω, npts, _expand_uniform(unif, Val(D)),
        _coordinate_backend(backend, eltype(Ω)); warn_marker_mismatch)
end

function _unified_mesh(Ω::Domain, npts::NTuple{D, Int};
        uniform::Union{Bool, NTuple{D, Bool}} = true, backend = backend(eltype(Ω)),
        warn_marker_mismatch::Bool = true) where {D}
    return _unified_mesh(Ω, npts, uniform; backend, warn_marker_mismatch)
end

function _unified_mesh(Ω::Domain{<:CartesianProduct{D}}, npts::Int,
        unif::Union{Bool, NTuple{D, Bool}}; backend = backend(eltype(Ω)),
        warn_marker_mismatch::Bool = true) where {D}
    return _unified_mesh(Ω, ntuple(_ -> npts, Val(D)), unif; backend, warn_marker_mismatch)
end

function _unified_mesh(Ω::Domain{<:CartesianProduct{D}}, npts::Int;
        uniform::Union{Bool, NTuple{D, Bool}} = true, backend = backend(eltype(Ω)),
        warn_marker_mismatch::Bool = true) where {D}
    return _unified_mesh(Ω, ntuple(_ -> npts, Val(D)), uniform; backend, warn_marker_mismatch)
end

function _build_mesh(Ω::Domain, npts::NTuple{D, Int}, unif::NTuple{D, Bool}, be;
        warn_marker_mismatch::Bool) where {D}
    dim(Ω) == D || _throw_domain_dim_mismatch(dim(Ω), D)
    _set = set(Ω)
    D == 2 && _has_levelset(regions(markers(Ω))) &&
        _levelset_box_bounds(_set(1)..., _set(2)...)
    intervals = ntuple(d -> projection(_set, d), Val(D))

    # A collapsed axis (a degenerate interval) is a single point, judged in the storage
    # eltype as `mesh` judges it.
    collapsed = ntuple(d -> _storage_collapsed(extrema(intervals[d])..., be), Val(D))
    seeds = ntuple(d -> _seed_axis(intervals[d], collapsed[d] ? 1 : npts[d], unif[d], be),
        Val(D))
    lines, fitted = _close_axes(regions(markers(Ω)), seeds)

    axes = ntuple(d -> _build_axis(lines[d], collapsed[d]), Val(D))
    map(_check_axis_finite, axes, intervals)

    words = _no_marker_words(prod(map(a -> length(a.pts), axes)))
    state = MeshState(_set, be, axes, words, 0, _next_mesh_uid())
    Ωₕ = Mesh(state, MeshMarkers(), Dict{Symbol, Int}())
    _set_markers!(Ωₕ, markers(Ω), fitted; warn_marker_mismatch)
    return Ωₕ
end

#------------------------------------------------------------------------------------------#
# Accessors
#------------------------------------------------------------------------------------------#

# One axis in 1D answers a vector or a scalar, `D` axes from 2D on a tuple of them: the shapes
# of `Mesh1D` and `MeshnD`. Dispatching on the tuple's length keeps both inferable.
@inline _peraxis(f::F, axes::NTuple{1, _Axis}) where {F} = f(axes[1])
@inline _peraxis(f::F, axes::NTuple{D, _Axis}) where {F, D} = map(f, axes)

# The same at an index: an `Int` or `CartesianIndex{1}` in 1D, a tuple or `CartesianIndex` from 2D on.
@inline _peraxis_at(f::F, axes::NTuple{1, _Axis}, idx) where {F} = f(axes[1],
    _extract_linear_index(idx))
@inline function _peraxis_at(f::F, axes::NTuple{D, _Axis}, idx) where {F, D}
    return ntuple(d -> f(axes[d], idx[d]), Val(D))
end

@inline points(Ωₕ::_MeshLike) = _peraxis(a -> a.pts, _axes(Ωₕ))
@inline half_points(Ωₕ::_MeshLike) = _peraxis(a -> a.half_pts, _axes(Ωₕ))
@inline half_spacings(Ωₕ::_MeshLike) = _peraxis(a -> a.half_spacings, _axes(Ωₕ))
@inline spacings(Ωₕ::_MeshLike) = _peraxis(a -> a.spacings, _axes(Ωₕ))
@inline host_points(Ωₕ::_MeshLike) = _peraxis(a -> _host_array(a.pts), _axes(Ωₕ))
@inline cell_measures(Ωₕ::_MeshLike) = _peraxis(_axis_cell_measures, _axes(Ωₕ))

# As `cell_measures` of a `Mesh1D`: a one-point axis has a zero cell width, read as one.
@inline function _axis_cell_measures(ax::_Axis)
    hs = ax.half_spacings
    return length(hs) == 1 ? (similar(hs) .= _apply_hs_logic.(hs)) : hs
end

@inline npoints(ax::_Axis) = length(ax.pts)
@inline npoints(Ωₕ::_MeshLike, ::Type{Tuple}) = map(npoints, _axes(Ωₕ))
@inline npoints(Ωₕ::_MeshLike) = prod(npoints(Ωₕ, Tuple))

@inline is_collapsed(ax::_Axis) = ax.collapsed
@inline is_collapsed(Ωₕ::_MeshLike{1}) = _axes(Ωₕ)[1].collapsed

@inline function topo_dim(Ωₕ::_MeshLike)
    return sum(a -> Int(length(a.pts) > 1), _axes(Ωₕ))
end

# An axis bounds-checks its own index: a tuple index of a mesh holds one per axis.
@inline function _axis_check(ax::_Axis, i::Int, extra::Int = 0)
    @boundscheck 1 <= i <= length(ax.pts) + extra || _throw_mesh_bounds_error(ax, i)
    return nothing
end

@inline function point(ax::_Axis, i::Int)
    _axis_check(ax, i)
    return @inbounds ax.pts[i]
end

@inline function half_point(ax::_Axis, i::Int)
    _axis_check(ax, i, 1)
    return @inbounds ax.half_pts[i]
end

@inline function spacing(ax::_Axis, i::Int)
    _axis_check(ax, i)
    return @inbounds ax.spacings[i]
end

# The repeated final interval at the last point is what the cached vector already holds.
@inline function forward_spacing(ax::_Axis, i::Int)
    _axis_check(ax, i)
    n = length(ax.pts)
    return @inbounds ax.spacings[i == n ? n : i + 1]
end

@inline function half_spacing(ax::_Axis, i::Int)
    _axis_check(ax, i)
    return @inbounds ax.half_spacings[i]
end

@inline point(Ωₕ::_MeshLike, idx) = _peraxis_at(point, _axes(Ωₕ), idx)
@inline half_point(Ωₕ::_MeshLike, idx) = _peraxis_at(half_point, _axes(Ωₕ), idx)
@inline spacing(Ωₕ::_MeshLike, idx) = _peraxis_at(spacing, _axes(Ωₕ), idx)
@inline forward_spacing(Ωₕ::_MeshLike, idx) = _peraxis_at(forward_spacing, _axes(Ωₕ), idx)

# A single axis, queried without building the other `D - 1` entries (gpena/Bramble.jl#111).
@inline spacing(Ωₕ::_MeshLike{1}, idx, ::Int) = spacing(Ωₕ, idx)
@inline spacing(Ωₕ::_MeshLike, idx, dim::Int) = spacing(_axes(Ωₕ)[dim], idx[dim])
@inline forward_spacing(Ωₕ::_MeshLike{1}, idx, ::Int) = forward_spacing(Ωₕ, idx)
@inline forward_spacing(Ωₕ::_MeshLike, idx, dim::Int) = forward_spacing(_axes(Ωₕ)[dim],
    idx[dim])

# From 2D on the cell widths are coerced, so a collapsed axis's zero width does not make
# the whole cell measure zero; in 1D the raw width, as `Mesh1D` answers it.
@inline half_spacing(Ωₕ::_MeshLike{1}, idx) = _peraxis_at(half_spacing, _axes(Ωₕ), idx)
@inline function half_spacing(Ωₕ::_MeshLike, idx)
    return _peraxis_at((a, i) -> _apply_hs_logic(half_spacing(a, i)), _axes(Ωₕ), idx)
end

@inline cell_measure(Ωₕ::_MeshLike{1}, idx) = _apply_hs_logic(half_spacing(Ωₕ, idx))
@inline cell_measure(Ωₕ::_MeshLike, idx) = prod(half_spacing(Ωₕ, idx))

# The diagonal of the largest and smallest cell: `hypot` is increasing in each argument, so
# the extremes over the index set sit at the per-axis extremes (see `hₘₐₓ` of a `MeshnD`).
@inline hₘₐₓ(Ωₕ::_MeshLike{1}) = maximum(_axes(Ωₕ)[1].spacings)
@inline hₘₐₓ(Ωₕ::_MeshLike) = hypot(map(a -> maximum(a.spacings), _axes(Ωₕ))...)
@inline hₘᵢₙ(Ωₕ::_MeshLike{1}) = minimum(_axes(Ωₕ)[1].spacings)
@inline hₘᵢₙ(Ωₕ::_MeshLike) = hypot(map(a -> minimum(a.spacings), _axes(Ωₕ))...)

# The default-tolerance answer is stored; an explicit `tol` rescans the spacings, as for `Mesh1D`.
function _axis_is_uniform(ax::_Axis, tol)
    tol === nothing && return ax.uniform
    h = _host_array(ax.spacings)
    n = length(h)
    n <= 1 && return true
    return _uniform_scan(h, h[1], tol, n)
end

is_uniform(ax::_Axis; tol = nothing) = _axis_is_uniform(ax, tol)
is_uniform(Ωₕ::_MeshLike{1}; tol = nothing) = _axis_is_uniform(_axes(Ωₕ)[1], tol)
is_uniform(Ωₕ::_MeshLike; tol = nothing) = all(a -> _axis_is_uniform(a, tol), _axes(Ωₕ))

# The 1D queries of a `Mesh1D` that a stencil reads, on a 1D mesh, its state, and through
# them on the axis view and the ghost mesh. The first point has no backward stencil and the
# last no forward one, which the scalar forms answer with a zero and the vector forms leave
# to the stencil to skip.
@inline host_spacings(Ωₕ::_MeshLike{1}) = _host_array(spacings(Ωₕ))
@inline host_half_spacings(Ωₕ::_MeshLike{1}) = _host_array(half_spacings(Ωₕ))

@inline function spacing_for_derivative(Ωₕ::_MeshLike{1}, idx)
    i = idx isa CartesianIndex{1} ? _extract_linear_index(idx) : idx
    return i == 1 ? zero(eltype(Ωₕ)) : spacing(Ωₕ, i)
end

@inline function forward_spacing_for_derivative(Ωₕ::_MeshLike{1}, idx)
    i = idx isa CartesianIndex{1} ? _extract_linear_index(idx) : idx
    return i == npoints(Ωₕ) ? zero(eltype(Ωₕ)) : forward_spacing(Ωₕ, i)
end

# `Mesh1D` has `star_spacings` on the mesh, not on its state; the axis view's is in
# `mesh_unified_consumers.jl`.
@inline star_spacings(Ωₕ::Mesh{1}) = StarSpacings(spacings(Ωₕ))

@inline backward_spacings_for_derivative(Ωₕ::_MeshLike{1}) = spacings(Ωₕ)

@inline function forward_spacings_for_derivative(Ωₕ::_MeshLike{1})
    h = spacings(Ωₕ)
    return @inbounds @view h[min(2, length(h)):end]
end

# `Ωₕ[i]` is the point at `i`: an `Int` or `CartesianIndex{1}` in 1D, an index tuple or a
# `CartesianIndex` from 2D on, as `Mesh1D` and `MeshnD` answer. Written on `point`, so a walk
# state answers it too.
@inline Base.getindex(Ωₕ::_MeshLike, idx::CartesianIndex) = point(Ωₕ, idx)
@inline Base.getindex(Ωₕ::_MeshLike, idx...) = point(Ωₕ, idx)
@inline Base.getindex(Ωₕ::_MeshLike{1}, i::Int) = point(Ωₕ, i)

# The geometry of an axis, as the accessors answer a state or a mesh.
@inline points(ax::_Axis) = ax.pts
@inline half_points(ax::_Axis) = ax.half_pts
@inline half_spacings(ax::_Axis) = ax.half_spacings
@inline spacings(ax::_Axis) = ax.spacings

#------------------------------------------------------------------------------------------#
# Mutation
#------------------------------------------------------------------------------------------#

# The points of every axis as a tuple: a bare vector is the only axis of a 1D mesh.
@inline _axis_points(::Val{1}, pts::AbstractVector) = (pts,)
@inline _axis_points(::Val{D}, pts::NTuple{D, AbstractVector}) where {D} = pts

@inline function _check_axis_count(ax::_Axis, pts)
    n = length(ax.pts)
    n == length(pts) || _throw_point_count_mismatch(n, length(pts))
    return nothing
end

# Moves the points of every axis to `pts`, a vector in 1D and a tuple of vectors from 2D on,
# keeping the point counts. Every axis is checked, for its count and for its values, before
# any is mutated, so a refusal leaves the mesh and its version as they were. The new state is
# one version on. Markers are left as they are.
function change_points!(Ωₕ::Mesh, pts)
    _check_no_predicate_labels(Ωₕ,
        "change_points!(Ωₕ, pts) was asked to move",
        "change_points!(Ωₕ, markers(Ω), pts)")
    return _change_points!(Ωₕ, pts)
end

# The geometry alone, with markers left as they are: what the three-argument form moves the
# points with before it re-evaluates every marker.
function _change_points!(Ωₕ::Mesh{D}, pts) where {D}
    p = _axis_points(Val(D), pts)
    s = _st(Ωₕ)
    map(_check_axis_count, s.axes, p)
    map(_check_axis_points, s.axes, p)
    _set_state!(Ωₕ, _updated(s; axes = map(_store_axis!, s.axes, p), version = s.version + 1))
    for d in 1:D
        _refresh_axis_mesh!(Ωₕ, d)
    end
    return nothing
end

# The axes with axis `d` replaced by `ax`.
@inline function _with_axis(axes::NTuple{D, _Axis}, ax::_Axis, d::Integer) where {D}
    return ntuple(i -> i == d ? ax : axes[i], Val(D))
end

# Moves the points of axis `d` to `pts`, and bumps the version. The same point count keeps
# every marker, as `set_points!` does on a `Mesh1D`, and a predicate label is refused as a
# whole-mesh `change_points!` refuses it. A new count rebuilds `:boundary` and `:interior`,
# and refuses any other label, which has no domain here to be re-evaluated from.
function set_points!(Ωₕ::Mesh{D}, d::Integer, pts) where {D}
    s = _st(Ωₕ)
    1 <= d <= D || throw(BoundsError(s.axes, d))
    ax = s.axes[d]
    _check_axis_points(ax, pts)
    if length(pts) == length(ax.pts)
        _check_no_predicate_labels(Ωₕ,
            "set_points!(Ωₕ, d, pts) was asked to move",
            "change_points!(Ωₕ, markers(Ω), pts)")
        axes = _with_axis(s.axes, _store_axis!(ax, pts), d)
        _set_state!(Ωₕ, _updated(s; axes, version = s.version + 1))
        _refresh_axis_mesh!(Ωₕ, d)
        return nothing
    end

    _check_only_geometric_labels(Ωₕ,
        "set_points!(Ωₕ, d, pts) was asked to change the point count of",
        "Build mesh(Ω, npts) and call change_points!(Ωₕ, markers(Ω), pts) instead.")
    x = similar(ax.pts, length(pts))
    x .= pts
    axes = _with_axis(s.axes, _build_axis(x, ax.collapsed), d)
    _set_state!(Ωₕ, _updated(s; axes, version = s.version + 1))
    _refresh_axis_mesh!(Ωₕ, d)
    fresh_markers = MeshMarkers()
    _ensure_geometric_markers!(fresh_markers, Ωₕ)
    markers!(Ωₕ, fresh_markers)
    return nothing
end

#------------------------------------------------------------------------------------------#
# Axis view
#------------------------------------------------------------------------------------------#

"""
    _AxisView{M <: Mesh} <: AbstractMeshType{1}

What `Ωₕ(d)` returns on a [`Mesh`](@ref): a read-only view of the axis `d` of `Ωₕ`, as a 1D
mesh answers its accessors.

The view holds the parent and the axis number and reads, at every call, the axis mesh the
parent keeps for axis `d` (itself in 1D), which every mutator of the parent refreshes. So a
view taken before [`set_points!`](@ref)`(Ωₕ, d, pts)` sees the new points: a snapshot would
bring back the staleness a unified mesh removes. A mutator called on it throws an
`ArgumentError` that names the parent call. `_walk_mesh(Ωₕ(d))` is the state of the axis
mesh, and `_walk_mesh(Ωₕ)(d)` the immutable `_Axis`, which is what a loop reads.

Its `markers` are `:boundary` and `:interior` of the axis, derived from the point count on
every call, so what it returns is a copy that no edit reaches the parent through.

# Fields

  - `parent`: the `Mesh` the axis belongs to.
  - `axis`: the coordinate number, in `1:D`.
"""
struct _AxisView{M <: Mesh} <: AbstractMeshType{1}
    parent::M
    axis::Int
end

# `Ωₕ(d)` is checked, so on a `Mesh{1}` only `d = 1` is an axis. A `Mesh1D` answers itself for
# any integer, which `difference.jl` guards with `_check_stencil_dim`; here the call fails.
@inline function (Ωₕ::Mesh{D})(d::Integer) where {D}
    @boundscheck 1 <= d <= D || throw(BoundsError(_st(Ωₕ).axes, d))
    return _AxisView(Ωₕ, Int(d))
end

# The axis of a view is itself, as `Ωₕ(1)` of a 1D mesh is.
@inline function (v::_AxisView)(d::Integer)
    @boundscheck d == 1 || throw(BoundsError(_axes(v), d))
    return v
end

# The axis mesh the view reads, refreshed by every mutator of the parent.
@inline _axis_mesh(v::_AxisView) = _axis_mesh(v.parent, v.axis)
@inline _ax(v::_AxisView) = @inbounds _axes(_axis_mesh(v))[1]
@inline _axes(v::_AxisView) = (_ax(v),)
@inline _walk_mesh(v::_AxisView) = _walk_mesh(_axis_mesh(v))

@inline set(v::_AxisView) = projection(set(v.parent), v.axis)
@inline backend(v::_AxisView) = backend(v.parent)
@inline indices(v::_AxisView) = CartesianIndices(npoints(v, Tuple))
@inline _mesh_version(v::_AxisView) = _mesh_version(v.parent)

@inline eltype(v::_AxisView) = eltype(v.parent)
@inline eltype(::Type{<:_AxisView{M}}) where {M} = eltype(M)

# The two geometric markers of the axis, which is all a view carries.
function markers(v::_AxisView)
    mm = MeshMarkers()
    _ensure_geometric_markers!(mm, v)
    return mm
end

# The 1D geometry, as the axis mesh answers it.
for f in (:points, :half_points, :half_spacings, :spacings, :host_points, :host_spacings,
    :host_half_spacings, :cell_measures, :npoints, :is_collapsed, :topo_dim, :hₘₐₓ, :hₘᵢₙ,
    :backward_spacings_for_derivative, :forward_spacings_for_derivative)
    @eval @inline $f(v::_AxisView) = $f(_axis_mesh(v))
end
for f in (:point, :half_point, :spacing, :forward_spacing, :half_spacing, :cell_measure,
    :spacing_for_derivative, :forward_spacing_for_derivative)
    @eval @inline $f(v::_AxisView, idx) = $f(_axis_mesh(v), idx)
end
@inline npoints(v::_AxisView, ::Type{Tuple}) = (npoints(v),)
@inline spacing(v::_AxisView, idx, ::Int) = spacing(v, idx)
@inline forward_spacing(v::_AxisView, idx, ::Int) = forward_spacing(v, idx)
is_uniform(v::_AxisView; tol = nothing) = is_uniform(_axis_mesh(v); tol)
@inline Base.getindex(v::_AxisView, i::Int) = point(v, i)
@inline Base.getindex(v::_AxisView, i::CartesianIndex{1}) = point(v, i)

# Every mutator refuses and says which call on the parent does the job.
@noinline function _throw_axis_view_mutation(called::String, remedy::String)
    throw(ArgumentError("$called is refused: Ωₕ(d) is a read-only view of one axis of a " *
                        "mesh. $remedy"))
end

const _MOVE_FROM_PARENT = "Move the points of the parent mesh with " *
                          "set_points!(Ωₕ, d, pts) for the axis d, or change_points!(Ωₕ, pts) for every axis."
const _LABEL_FROM_PARENT = "The view's markers follow its point count, and the labels " *
                           "belong to the parent: change them with markers!(Ωₕ, mesh_markers) or " *
                           "set_markers!(Ωₕ, domain_markers) on it."

set_points!(::_AxisView, pts) = _throw_axis_view_mutation("set_points!(Ωₕ(d), pts)",
    _MOVE_FROM_PARENT)
change_points!(::_AxisView, pts) = _throw_axis_view_mutation("change_points!(Ωₕ(d), pts)",
    _MOVE_FROM_PARENT)
function change_points!(::_AxisView, ::DomainMarkers, pts; warn_marker_mismatch::Bool = true)
    return _throw_axis_view_mutation("change_points!(Ωₕ(d), domain_markers, pts)",
        _MOVE_FROM_PARENT)
end
iterative_refinement!(::_AxisView) = _throw_axis_view_mutation("iterative_refinement!(Ωₕ(d))",
    _MOVE_FROM_PARENT)
function iterative_refinement!(::_AxisView, ::DomainMarkers; warn_marker_mismatch::Bool = true)
    return _throw_axis_view_mutation("iterative_refinement!(Ωₕ(d), domain_markers)",
        _MOVE_FROM_PARENT)
end
markers!(::_AxisView, mesh_markers) = _throw_axis_view_mutation("markers!(Ωₕ(d), mesh_markers)",
    _LABEL_FROM_PARENT)
function set_markers!(::_AxisView, domain_markers; warn_marker_mismatch::Bool = true)
    return _throw_axis_view_mutation("set_markers!(Ωₕ(d), domain_markers)", _LABEL_FROM_PARENT)
end

# An axis mesh is internal, but a space built on it hands it out through `mesh`: it refuses
# as the view does, so its points and labels move only with its parent's.
set_points!(::_AxisMesh, ::Integer, pts) = _throw_axis_view_mutation(
    "set_points!(Ωₕ(d), 1, pts)", _MOVE_FROM_PARENT)
change_points!(::_AxisMesh, pts) = _throw_axis_view_mutation("change_points!(Ωₕ(d), pts)",
    _MOVE_FROM_PARENT)
function change_points!(::_AxisMesh, ::DomainMarkers, pts; warn_marker_mismatch::Bool = true)
    return _throw_axis_view_mutation("change_points!(Ωₕ(d), domain_markers, pts)",
        _MOVE_FROM_PARENT)
end
markers!(::_AxisMesh, mesh_markers) = _throw_axis_view_mutation(
    "markers!(Ωₕ(d), mesh_markers)", _LABEL_FROM_PARENT)
function set_markers!(::_AxisMesh, domain_markers; warn_marker_mismatch::Bool = true)
    return _throw_axis_view_mutation("set_markers!(Ωₕ(d), domain_markers)", _LABEL_FROM_PARENT)
end

function Base.show(io::IO, v::_AxisView)
    print(io, "Ωₕ(", v.axis, ") of Mesh{", dim(v.parent), "}(", npoints(v), " pts)")
    return nothing
end

#------------------------------------------------------------------------------------------#
# Copies and display
#------------------------------------------------------------------------------------------#

function _copy_axis(ax::_Axis)
    _Axis(copy(ax.pts), copy(ax.half_pts), copy(ax.half_spacings),
        copy(ax.spacings), ax.collapsed, ax.uniform)
end

# An independent mesh: its own arrays, markers and identity, and the version kept.
function Base.copy(Ωₕ::Mesh)
    s = _st(Ωₕ)
    c = MeshState(s.set, s.backend, map(_copy_axis, s.axes), copy(s.words), s.version,
        _next_mesh_uid())
    return Mesh(c, _copy_markers(Ωₕ), copy(_marker_ids(Ωₕ)), copy(_predicate_labels(Ωₕ)))
end

# A deepcopy is an independent mutable mesh, so it gets a fresh identity: with the uid
# copied, the original and the copy would share (uid, version) after one point change each
# while holding different points. Its marker stamp is fresh too, as `copy`'s is.
function Base.deepcopy_internal(Ωₕ::Mesh, dict::IdDict)
    haskey(dict, Ωₕ) && return dict[Ωₕ]::typeof(Ωₕ)
    c = invoke(Base.deepcopy_internal, Tuple{Any, IdDict}, Ωₕ, dict)::typeof(Ωₕ)
    _set_state!(c, _updated(_st(c); uid = _next_mesh_uid()))
    setfield!(c, :marker_stamp, _next_mesh_uid())
    return c
end

function Base.show(io::IO, Ωₕ::Mesh{D}) where {D}
    print(io, "Mesh{", D, "}(", join(npoints(Ωₕ, Tuple), "×"), " pts)")
    return nothing
end
