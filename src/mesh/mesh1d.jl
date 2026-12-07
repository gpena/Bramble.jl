# mesh1d.jl: the 1D mesh type: `Mesh1DState`, `Mesh1D`, their markers and the geometric
# accessors. Random point generation moved to `mesh1d_points.jl`, spacings and metrics to
# `mesh1d_metrics.jl`, building, refining, copying and printing to `mesh1d_build.jl`.

"""
    Mesh1DState{BT, CI, VT, T, WT} <: AbstractMeshType{1}

The immutable state of a [`Mesh1D`](@ref): its geometry, version, uniformity flag and
marker words, held as plain arrays and isbits values only (gpena/Bramble.jl#437), so it can
cross a task boundary (`Polyester.@batch`) where a mutable mesh holding a `Dict` cannot.

[`_walk_mesh`](@ref)`(Ωₕ)` returns it. It implements every geometric accessor a `Mesh1D`
does (`points`, `point`, `spacing`, `half_spacing`, `cell_measure`, `npoints`,
`_mesh_version`, `is_uniform`, ...), reading the same arrays: a state taken before
[`set_points!`](@ref) with an unchanged point count still aliases the mutated arrays, and
only its `version` tells it is stale. The marker `Dict` stays on the `Mesh1D`
([`markers`](@ref)); the state carries the same bits as one word matrix
([`_marker_words`](@ref)), column [`_marker_id`](@ref)`(Ωₕ, label)` per label.

# Fields

  - `set`: the 1D [`CartesianProduct`](@ref) interval the mesh discretises.
  - `indices`: `CartesianIndices{1}` of the grid points.
  - `backend`: the linear algebra [`Backend`](@ref).
  - `pts`: grid points ``x_i``, ``i = 1, \\dots, N``.
  - `half_pts`: cell boundaries ``x_{i+1/2}``, ``i = 1, \\dots, N+1``.
  - `half_spacings`: cell widths ``h_{i+1/2}``, ``i = 1, \\dots, N``.
  - `spacings`: backward spacings ``h_i = x_i - x_{i-1}``, with ``h_1 = x_2 - x_1``.
  - `collapsed`: whether the interval is degenerate (a single point).
  - `version`: the mesh version when this state was built (gpena/Bramble.jl#221); see
    [`_mesh_version`](@ref).
  - `uniform`: the default-tolerance [`is_uniform`](@ref) answer for these points,
    computed whenever the points change (gpena/Bramble.jl#332).
  - `words`: one column of `BitVector` chunks per marker label, a `Matrix{UInt64}` on a
    mesh; its type `WT` is a parameter so a rebuilt state can hold another array type
    ([`_batch_rebuild`](@ref)).
  - `uid`: an identity unique to the owning mesh, kept across its mutations.
"""
struct Mesh1DState{BT <: Backend, CI <: CartesianIndices{1}, VT <: AbstractVector, T,
    WT <: AbstractMatrix{UInt64}} <: AbstractMeshType{1}
    "the geometric domain, a 1D CartesianProduct (interval), over which the mesh is defined."
    set::CartesianProduct{1, T}
    "the `CartesianIndices` of the grid, for array-like iteration and indexing over the points."
    indices::CI
    "the computational backend used for linear algebra operations."
    backend::BT
    "a vector holding the coordinates of the grid points, ``x_i``."
    pts::VT
    "a vector of pre-computed cell boundaries (midpoints between grid points), ``x_{i+1/2}``."
    half_pts::VT
    "a vector of pre-computed cell widths, ``h_{i+1/2}``."
    half_spacings::VT
    "a vector of pre-computed backward spacings, ``h_i = x_i - x_{i-1}``, with `h_1 = x_2 - x_1`."
    spacings::VT
    "a boolean flag indicating if the domain is degenerate (a single point)."
    collapsed::Bool
    "the mesh version this state was built at; see `_mesh_version`."
    version::Int
    "the default-tolerance `is_uniform` answer for these points."
    uniform::Bool
    "the marker bits, one column of `BitVector` chunks per label (`_marker_id`)."
    words::WT
    "an identity unique to the owning mesh, kept across its mutations."
    uid::UInt64
end

"""
    Mesh1D{BT, CI, VT, T} <: AbstractMeshType{1}

One-dimensional grid discretizing a 1D [`CartesianProduct`](@ref) interval.

The geometry lives in an immutable [`Mesh1DState`](@ref) (points, cell boundaries
`half_pts`, cell measures `half_spacings`, backward `spacings`, indices, set, backend,
version, uniformity flag and marker words); every mutation (`set_points!`,
`set_markers!`, refinement) replaces it whole, except a `set_markers!` that keeps the label
set, which rewrites the marker words in place. The mesh itself keeps the public marker
dictionary and the label-to-column table of the state's marker words.

# Fields

  - `markers`: [`MeshMarkers`](@ref) dictionary mapping symbols to `BitVector` indicators.
  - `marker_ids`: `Dict{Symbol, Int}`, the column of each label in the state's word matrix.
  - `state`: the [`Mesh1DState`](@ref) holding everything else, read through the
    accessors ([`points`](@ref), [`spacings`](@ref), ...).
  - `marker_stamp`: a counter value drawn afresh at construction and at every marker
    replacement, so a cached marker read can tell the markers changed.
  - `predicate_labels`: the labels `set_markers!` defined by a predicate of position, whose
    sets a point change leaves stale (see [`change_points!`](@ref)).
  - `parent_predicate_labels`: the same labels of the [`MeshnD`](@ref) this mesh is a
    submesh of, stamped by the parent's `set_markers!`; the parent's sets depend on this
    axis, so moving it alone is refused.

See also: [`MeshnD`](@ref), [`mesh`](@ref), [`AbstractMeshType`](@ref).
"""
mutable struct Mesh1D{BT <: Backend, CI <: CartesianIndices{1}, VT <: AbstractVector, T} <:
               AbstractMeshType{1}
    "a dictionary mapping `Symbol` labels to `BitVector`s, marking specific points on the mesh."
    markers::MeshMarkers
    "the column of each marker label in the state's word matrix."
    marker_ids::Dict{Symbol, Int}
    "the immutable geometry, version, uniformity flag and marker words."
    state::Mesh1DState{BT, CI, VT, T, Matrix{UInt64}}
    "a fresh counter value at construction and at every marker replacement."
    marker_stamp::UInt64
    "the labels defined by a predicate of position, which moving the points leaves stale."
    predicate_labels::Vector{Symbol}
    "the predicate labels of the parent mesh, when this is one of its submeshes."
    parent_predicate_labels::Vector{Symbol}
end

# The mesh over `state` with a fresh marker stamp, and the predicate labels given or none.
function Mesh1D(markers::MeshMarkers, marker_ids::Dict{Symbol, Int}, state::Mesh1DState,
        predicate_labels::Vector{Symbol} = Symbol[])
    return Mesh1D(markers, marker_ids, state, _next_mesh_uid(), predicate_labels, Symbol[])
end

# The mesh over `s` with `markers`, the label table and the state's words built together.
function _mesh1d_with_markers(markers::MeshMarkers, s::Mesh1DState,
        predicate_labels::Vector{Symbol} = Symbol[])
    ids, words = _marker_table(markers, length(s.pts))
    return Mesh1D(markers, ids, _restate(s; words), predicate_labels)
end

"""
    _rebackend(Ωₕ::Mesh1D, be::Backend, f) -> Mesh1D

A mesh over the same markers, label table, version and uniformity flag as `Ωₕ`, on backend
`be`, with `f` applied to each of its four arrays (`Array` for a host mirror, `identity` to
share them), and an identity of its own.
"""
function _rebackend(Ωₕ::Mesh1D, be::Backend, f::F) where {F}
    s = _st(Ωₕ)
    r = _restate(s; backend = be, pts = f(s.pts), half_pts = f(s.half_pts),
        half_spacings = f(s.half_spacings), spacings = f(s.spacings), uid = _next_mesh_uid())
    m = Mesh1D(markers(Ωₕ), _marker_ids(Ωₕ), r, copy(_predicate_labels(Ωₕ)))
    setfield!(m, :parent_predicate_labels, _parent_predicate_labels(Ωₕ))
    return m
end

# Both a `Mesh1D` and its state answer the geometric accessors below, reading the state.
const _Mesh1DLike{BT} = Union{Mesh1D{BT}, Mesh1DState{BT}}

@inline _st(Ωₕ::Mesh1D) = getfield(Ωₕ, :state)
@inline _st(s::Mesh1DState) = s

"""
    _walk_mesh(Ωₕ::AbstractMeshType) -> AbstractMeshType

The immutable state the assembly walk reads `Ωₕ` through: a [`Mesh1D`](@ref)'s stored
[`Mesh1DState`](@ref), or for a [`MeshnD`](@ref) a [`MeshnDState`](@ref) built on demand
from its submeshes' states. A state is its own walk state.
"""
@inline _walk_mesh(Ωₕ::Mesh1D) = _st(Ωₕ)
@inline _walk_mesh(s::Mesh1DState) = s

# The walk state type of a `Mesh1D` for the split of a walk argument (`_batch_split`). The
# method names the mesh's parameters so `Type{Union{}}` cannot reach its `fieldtype`.
function _batch_state_type(::Type{Mesh1D{BT, CI, VT, T}}) where {BT, CI, VT, T}
    return fieldtype(Mesh1D{BT, CI, VT, T}, :state)
end
_batch_state_type(::Type{T}) where {T <: Mesh1DState} = T

@inline _set_state!(Ωₕ::Mesh1D, s::Mesh1DState) = (setfield!(Ωₕ, :state, s); return nothing)

# `s` with the named fields replaced; `set` and `collapsed` never change. The type parameters
# follow the new fields, so a `backend` of another type gives a state of another type.
@inline function _restate(
        s::Mesh1DState;
        indices = s.indices,
        backend = s.backend,
        pts = s.pts,
        half_pts = s.half_pts,
        half_spacings = s.half_spacings,
        spacings = s.spacings,
        version = s.version,
        uniform = s.uniform,
        words = s.words,
        uid = s.uid
)
    return Mesh1DState(s.set, indices, backend, pts, half_pts, half_spacings, spacings,
        s.collapsed, version, uniform, words, uid)
end

# The default-tolerance uniformity of `s`'s current spacings: what `uniform` stores. `mag`
# is read from the points, which `change_points!` keeps current, not from the stale set.
@inline function _computed_uniform(s::Mesh1DState)
    p = host_points(s)
    mag = max(abs(first(p)), abs(last(p)))
    h = host_spacings(s)
    n = length(h)
    n <= 1 && return true
    h_ref = h[1]
    return _uniform_scan(h, h_ref, _default_is_uniform_tol(eltype(s), h_ref, n, mag), n)
end

@inline _marker_words(Ωₕ::_Mesh1DLike) = _st(Ωₕ).words
@inline _marker_ids(Ωₕ::Mesh1D) = getfield(Ωₕ, :marker_ids)

# The stamp of `Ωₕ`'s marker words: redrawn by every `_store_markers!`, never by a geometry
# change, and never equal across meshes or across two stores.
@inline _marker_stamp(Ωₕ::Mesh1D) = getfield(Ωₕ, :marker_stamp)

# The labels `set_markers!` defined by a predicate of position; every other store clears them.
@inline _predicate_labels(Ωₕ::Mesh1D) = getfield(Ωₕ, :predicate_labels)

# The predicate labels of the parent a submesh was stamped with, empty for any other mesh.
@inline _parent_predicate_labels(Ωₕ::Mesh1D) = getfield(Ωₕ, :parent_predicate_labels)

# Replaces the marker dictionary, its label table and the state's words together. A label
# set may change after construction; the word matrix is rebuilt, never resized.
function _store_markers!(Ωₕ::Mesh1D, mesh_markers, predicate_labels = Symbol[])
    mm = convert(MeshMarkers, mesh_markers)
    ids, words = _marker_table(mm, npoints(Ωₕ))
    setfield!(Ωₕ, :markers, mm)
    setfield!(Ωₕ, :marker_ids, ids)
    setfield!(Ωₕ, :predicate_labels, Symbol[predicate_labels...])
    _set_state!(Ωₕ, _restate(_st(Ωₕ); words))
    setfield!(Ωₕ, :marker_stamp, _next_mesh_uid())
    return nothing
end

@inline set(Ωₕ::Mesh1D) = _st(Ωₕ).set
@inline indices(Ωₕ::Mesh1D) = _st(Ωₕ).indices
@inline backend(Ωₕ::Mesh1D) = _st(Ωₕ).backend
@inline set_indices!(Ωₕ::Mesh1D, idxs) = _set_state!(Ωₕ, _restate(_st(Ωₕ); indices = idxs))

@noinline _throw_point_count_mismatch(expected::Int, got::Int) = throw(
    DimensionMismatch(
    "change_points! keeps the point count: the mesh has $expected points and $got were given",
),
)

@inline is_collapsed(Ωₕ::_Mesh1DLike) = _st(Ωₕ).collapsed

"""
    _mesh_version(Ωₕ::AbstractMeshType) -> Int

The monotone counter `set_points!` bumps every in-place point mutation
(gpena/Bramble.jl#221) -- what a [`ScalarGridSpace`](@ref)'s [`SpaceWeights`](@ref) records
at construction and every discrete inner product/norm re-checks against, to catch weights
computed from a mesh that has since been mutated underneath them.

A `Mesh1D` reads the counter stored in its [`Mesh1DState`](@ref). A `MeshnD` has no
coordinates of its own -- only [`submeshes`](@ref), each independently mutated by
`change_points!(Ωₕ::MeshnD, ...)` -- so its version is the sum of theirs: strictly
increasing whenever any one axis changes, regardless of which, with no second counter of
its own to keep in sync. A state answers the version it was built at.
"""
@inline _mesh_version(Ωₕ::_Mesh1DLike) = _st(Ωₕ).version

@inline points(Ωₕ::_Mesh1DLike) = _st(Ωₕ).pts

# `point` is the choke point every mesh iteration (`Base.iterate`, `Ωₕ[i]`, and `MeshnD`'s
# per-submesh `point`) goes through one index at a time. A host-backed mesh reads straight
# off `points(Ωₕ)`; a device-backed one throws a named error instead of attempting `N`
# sequential scalar reads that its own scalar-indexing guard would refuse one at a time
# anyway (gpena/Bramble.jl#308) -- call [`host_points`](@ref) once and index or iterate that
# `Array` instead.
@inline function point(Ωₕ::_Mesh1DLike, i)
    idx = _extract_linear_index(i)
    _check_point_bounds(Ωₕ, idx)
    return _point(locality(typeof(points(Ωₕ))), Ωₕ, idx)
end

@inline _point(::HostLocality, Ωₕ::_Mesh1DLike, idx) = @inbounds points(Ωₕ)[idx]
@noinline _point(::DeviceLocality, Ωₕ::_Mesh1DLike, idx) = _throw_no_scalar_point()

# Kept out of `point` itself so its success path -- one type-level `locality` check the
# compiler folds away -- is all that is ever compiled inline there, matching
# `_throw_device_scalar_weights` (`space/scalar_gridspace.jl`).
@noinline _throw_no_scalar_point() = error(
    "point(Ωₕ, i) scalar-indexes a device-backed mesh's coordinates one point at a time, " *
    "which its own scalar-indexing guard refuses -- and iterating the mesh (`for p in Ωₕ`, " *
    "`Ωₕ[i]`, `collect(Ωₕ)`) goes through this same call once per point. Call " *
    "host_points(Ωₕ) once to bring every coordinate to the host in a single transfer, then " *
    "index or iterate that Array as many times as needed.",
)

"""
    host_points(Ωₕ::Mesh1D) -> Vector

Return [`points`](@ref)`(Ωₕ)` as a host-resident `Array`, in one bulk transfer regardless
of where `Ωₕ`'s storage lives, the same way [`host_spacings`](@ref) does for
[`spacings`](@ref) (gpena/Bramble.jl#308).

[`point`](@ref)`(Ωₕ, i)` throws outright on a device-backed mesh rather than scalar-reading
it one point at a time. Call this once instead to bring every coordinate to the host in a
single transfer, then index the `Array` it returns as many times as needed --
[`locate_cell`](@ref)'s non-uniform search does exactly that.

On a host-backed mesh, `points(Ωₕ)` already is an `Array`, so this returns it directly with
no copy -- `host_points(Ωₕ) === points(Ωₕ)`; only a device-backed mesh pays the one bulk
`Array(...)` transfer.

See also: [`host_spacings`](@ref), [`points`](@ref), [`point`](@ref).
"""
@inline host_points(Ωₕ::_Mesh1DLike) = _host_array(points(Ωₕ))

"""
    locate_cell(Ωₕ::Mesh1D, x::Real) -> Int

See [`locate_cell`](@ref)'s generic docstring (`mesh/queries.jl`) for the contract: the
largest node index `i` with `pts[i] <= x`, clamped to `1:n-1` -- exactly what
`searchsortedlast` on the point array answers, and what this method must keep answering,
uniform or not.

A uniform host-backed mesh reads its own end points `pts[1]` and `pts[n]`, an O(1) read,
and takes a first estimate `clamp(floor(Int, (x - pts[1]) / h) + 1, 1, n - 1)` with
`h = (pts[n] - pts[1]) / (n - 1)`; it then walks against `pts` until
`pts[idx] <= x < pts[idx + 1]`, one step at most in practice. That is exactly
`searchsortedlast`, with no allocation, whatever the points are: [`change_points!`](@ref)
accepts points that are uniform only within tolerance and need not lie on the domain's set,
so neither the set nor a closed form `a + (i - 1) * h` may stand in for them
(gpena/Bramble.jl#495).

A uniform device-backed mesh refuses scalar reads (gpena/Bramble.jl#308). While its version
is still 0 its points are the ones `_mesh` built from the set, so it answers with no array
read: the same estimate on the set's endpoints `a`, `b`, then one correction step against
the closed-form coordinates of that estimate's neighbouring nodes (`a + idx * h`,
`a + (idx - 1) * h`), since `(x - a) / h` rounds to either side of an integer at a node
coordinate -- worse in `Float32` (Metal's only type) than in `Float64`. Once
[`set_points!`](@ref) has replaced its points (version above 0), it searches
[`host_points`](@ref)`(Ωₕ)` as a non-uniform device mesh does: one bulk transfer, exact.

A point at or past either endpoint, `±Inf` included, returns the boundary cell before any
division, and `NaN` returns `n - 1` as the search does, so no path throws.

A non-uniform mesh has no formula to fall back on and searches [`host_points`](@ref)`(Ωₕ)`
instead of the raw, possibly device-resident `points(Ωₕ)`.
"""
function locate_cell(Ωₕ::_Mesh1DLike, x::Real)
    n = npoints(Ωₕ)
    n <= 1 && return 1
    is_uniform(Ωₕ) && return _locate_uniform(locality(typeof(points(Ωₕ))), Ωₕ, x, n)
    return _locate_search(Ωₕ, x, n)
end

# Host: estimate from the mesh's own end points, then walk against `pts` to the exact
# `searchsortedlast` answer; the set is never read, so moved points cannot mislead it.
function _locate_uniform(::HostLocality, Ωₕ::_Mesh1DLike, x::Real, n::Int)
    pts = points(Ωₕ)
    a = pts[1]
    b = pts[n]
    # answer the ends before `floor(Int, ...)`, which throws on a quotient past
    # `typemax(Int)`, on ±Inf and on NaN; NaN takes the last cell, as the search
    # path does (`searchsortedlast` sorts NaN last)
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

# Device: no scalar reads. A version-0 mesh still holds the points `_mesh` built from the
# set, so the closed form on `extrema(set)` is valid; after `set_points!` (the only writer
# that bumps the version) the points may have left the set, so search them exactly.
function _locate_uniform(::DeviceLocality, Ωₕ::_Mesh1DLike, x::Real, n::Int)
    _mesh_version(Ωₕ) == 0 || return _locate_search(Ωₕ, x, n)

    # the fill's own arithmetic: endpoints and step in the storage eltype
    a, b = convert.(eltype(Ωₕ), extrema(_st(Ωₕ).set))
    x <= a && return 1
    (x >= b || isnan(x)) && return n - 1
    h = (b - a) / (n - 1)
    idx = floor(Int, (x - a) / h) + 1

    # `idx` is a candidate for the largest node index with node <= x, built from
    # `(x - a) / h` alone; that division can round either side of an integer at an
    # exact node coordinate, so re-derive both of `idx`'s neighbouring nodes the same
    # closed-form way (never by reading `pts`) and shift by one if `x` actually sits
    # past the upper one or short of the lower one. At most one of the two branches
    # below can fire, since they move `idx` in opposite directions.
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

function _locate_search(Ωₕ::_Mesh1DLike, x::Real, n::Int)
    pts = host_points(Ωₕ)
    if x <= pts[1]
        return 1
    elseif x >= pts[n]
        return n - 1
    end
    idx = searchsortedlast(pts, x)
    return clamp(idx, 1, n - 1)
end

@inline half_points(Ωₕ::_Mesh1DLike) = _st(Ωₕ).half_pts
@inline half_spacings(Ωₕ::_Mesh1DLike) = _st(Ωₕ).half_spacings

"""
    spacings(Ωₕ::Mesh1D) -> AbstractVector

Return the cached vector of backward spacings, where `spacings(Ωₕ)[i]` is
[`spacing`](@ref)`(Ωₕ, i)`. Recomputed by [`set_points!`](@ref) whenever the
grid points change.
"""
@inline spacings(Ωₕ::_Mesh1DLike) = _st(Ωₕ).spacings

"""
    host_spacings(Ωₕ::Mesh1D) -> Vector

Return [`spacings`](@ref)`(Ωₕ)` as a host-resident `Array`, in one bulk transfer regardless
of where `Ωₕ`'s storage lives (gpena/Bramble.jl#94).

[`spacing`](@ref)`(Ωₕ, i)` and [`forward_spacing`](@ref)`(Ωₕ, i)` read `spacings(Ωₕ)` one
element at a time, which a device-backed mesh (Metal.jl, ...) refuses outright: its scalar-
indexing guard throws before a per-point loop over either accessor gets anywhere. Call this
once instead to bring every spacing to the host in a single transfer, then index the `Array`
it returns as many times as needed -- `stencil_matrix.jl`'s dense stencil-matrix builder does exactly
that.

On a host-backed mesh, `spacings(Ωₕ)` already is an `Array`, so this returns it directly with
no copy; only a device-backed mesh pays the one bulk `Array(...)` transfer.

See also: [`spacings`](@ref), [`spacing`](@ref), [`forward_spacing`](@ref).
"""
@inline host_spacings(Ωₕ::_Mesh1DLike) = _host_array(spacings(Ωₕ))

"""
    host_half_spacings(Ωₕ::Mesh1D) -> Vector

Return [`half_spacings`](@ref)`(Ωₕ)` as a host-resident `Array`, in one bulk transfer
regardless of where `Ωₕ`'s storage lives, the same way [`host_spacings`](@ref) does for
[`spacings`](@ref) (gpena/Bramble.jl#307).

On a host-backed mesh, `half_spacings(Ωₕ)` already is an `Array`, so this returns it
directly with no copy; only a device-backed mesh pays the one bulk `Array(...)` transfer.

See also: [`host_spacings`](@ref), [`half_spacings`](@ref), [`half_spacing`](@ref).
"""
@inline host_half_spacings(Ωₕ::_Mesh1DLike) = _host_array(half_spacings(Ωₕ))

# A one-point mesh's raw half-spacing is zero, which collapse detection reads. As a measure
# it is coerced to one by `_apply_hs_logic` (#89), into `similar(hs)` by broadcast so a
# device vector stays one and `hs[1]` is never read as a scalar (#497).
@inline function cell_measures(Ωₕ::_Mesh1DLike)
    hs = half_spacings(Ωₕ)
    return length(hs) == 1 ? (similar(hs) .= _apply_hs_logic.(hs)) : hs
end

"""
    set_points!(Ωₕ::Mesh1D, pts::AbstractVector) -> Nothing

Override the grid coordinates in `Ωₕ`. Recalculates cached [`spacings`](@ref),
[`half_points`](@ref), and [`half_spacings`](@ref), in place when the point count is
unchanged, then replaces the mesh's [`Mesh1DState`](@ref) with one carrying the new version
and the uniformity of the new points.

The points must be finite, strictly increasing once converted to the mesh's element type
and at least one, and a collapsed mesh (a degenerate interval) takes a single point;
anything else throws an `ArgumentError` naming the first offending point, before anything
changes.

A new point count also rebuilds the `:boundary` and `:interior` markers (and the marker
words assembly reads) for the new grid. A mesh carrying any other label has no domain here
to re-evaluate it onto the new points. Nor does a mesh whose `:boundary` or `:interior` is
not the geometric set (a predicate label of either name, or a stored set that differs from
the one the mesh gives): the resize would replace it. Such a resize throws an
`ArgumentError` before anything changes. Build `mesh(Ω, length(pts))` and call
[`change_points!`](@ref)`(Ωₕ, markers(Ω), pts)` instead. A call that keeps the point count
leaves every marker alone, so a label defined by a predicate of position would keep the set
the old points gave it: a mesh carrying one is refused with an `ArgumentError`, again naming
`change_points!(Ωₕ, markers(Ω), pts)`. Face labels are index-based and stay valid.

Bumps `Ωₕ`'s mesh version (gpena/Bramble.jl#221): every [`ScalarGridSpace`](@ref) already
built on `Ωₕ` -- via [`gridspace`](@ref), directly or as a leaf of a
[`CompositeGridSpace`](@ref) -- keeps its own weights, precomputed from the mesh *before*
this call. Its `innerₕ`/`inner₊*`/norms now throw naming the mismatch instead of silently
computing against stale weights; call `gridspace(Ωₕ)` again for a space that reads the
mutated mesh. This is also what [`change_points!`](@ref) goes through, so the same applies
to it.
"""
function set_points!(Ωₕ::Mesh1D, pts)
    _check_set_points(Ωₕ, pts)
    _check_not_submesh_of_predicate_parent(Ωₕ, "set_points!(Ωₕ, pts) was asked to move")
    length(_st(Ωₕ).pts) == length(pts) && _check_no_predicate_labels(Ωₕ,
        "set_points!(Ωₕ, pts) was asked to move",
        "change_points!(Ωₕ, markers(Ω), pts)")
    return _set_points!(Ωₕ, pts)
end

# `set_points!` after its checks: the geometry, with every marker left as it is unless the
# point count changes. What `change_points!` moves the points with, since it has its own
# checks and re-evaluates the markers or refuses them itself.
function _set_points!(Ωₕ::Mesh1D, pts)
    n = length(pts)
    if length(_st(Ωₕ).pts) == n
        _set_points_geometry!(Ωₕ, pts)
        return nothing
    end

    # A resize leaves every marker sized for the old grid. `:boundary`/`:interior` are
    # rebuilt below; any other label has no domain to be re-evaluated from, so it is
    # refused before the geometry changes, as `iterative_refinement!(Ωₕ)` refuses it
    # (gpena/Bramble.jl#19).
    _check_only_geometric_labels(Ωₕ,
        "set_points!(Ωₕ, pts) was asked to change the point count of",
        "Build mesh(Ω, length(pts)) and call change_points!(Ωₕ, markers(Ω), pts) instead.")

    # The new state stores what `convert` returns; when that is the caller's own vector it
    # is copied, so mutating `pts` later cannot move the mesh (gpena/Bramble.jl#983).
    owned = convert(typeof(_st(Ωₕ).pts), pts)
    owned === pts && (owned = copy(pts))
    _set_points_geometry!(Ωₕ, owned)
    fresh_markers = MeshMarkers()
    _ensure_geometric_markers!(fresh_markers, Ωₕ)
    markers!(Ωₕ, fresh_markers)
    return nothing
end

# Refuse, before any mutation, points `set_points!` would turn into a wrong geometry: no
# points at all; several points on a collapsed mesh, whose spacings stay zero
# (gpena/Bramble.jl#696); points that are not finite and strictly increasing once
# converted to `T`, which give negative or zero weights and a wrong `locate_cell` (#698,
# #969); points whose value, spacing `x[k] - x[k-1]`, half-point `(x[k] + x[k-1]) * 0.5`
# or cell measure `(h[k-1] + h[k]) * 0.5` overflows the storage eltype (#867). One O(n)
# scan of one host copy at most, as the constructor. `MeshnD` calls it per axis before
# mutating any.
function _check_set_points(Ωₕ::Mesh1D, pts)
    n = length(pts)
    n == 0 && _throw_set_points_empty()
    if is_collapsed(Ωₕ) && n > 1
        a, b = extrema(set(Ωₕ))
        _throw_collapsed_set_points(n, a, b)
    end
    x = _host_array(pts)
    T = eltype(points(Ωₕ))
    k₀ = firstindex(x)
    # every value is the one the commit stores or computes, in `T`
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

@noinline function _throw_set_points_empty()
    throw(ArgumentError("set_points! needs at least one point; the mesh is left unchanged"))
end

@noinline function _throw_collapsed_set_points(n, a, b)
    msg = "set_points! was given $n points for a mesh of the degenerate interval " *
          "[$a, $b], which holds a single point; the mesh is left unchanged"
    throw(ArgumentError(msg))
end

@noinline function _throw_set_points_not_finite(k, v)
    msg = "set_points! needs finite points, but point $k is $v; the mesh is left unchanged"
    throw(ArgumentError(msg))
end

@noinline function _throw_set_points_overflow(what, k, x, T)
    msg = "set_points! needs points whose spacings, half-points and cell measures fit " *
          "$T, but the $what at point $k overflows; the mesh is left unchanged"
    throw(ArgumentError(msg))
end

@noinline function _throw_set_points_not_increasing(k, xₖ, xₖ₋₁, T)
    msg = "set_points! needs points strictly increasing once stored as $T, but point " *
          "$k, stored as $xₖ, does not exceed point $(k - 1), stored as $xₖ₋₁; the mesh " *
          "is left unchanged"
    throw(ArgumentError(msg))
end

# The geometry of `set_points!` alone, with markers left untouched: the public setter adds
# the marker rebuild for a new point count, and `_refine_indices!` calls this directly
# because both refinement forms rebuild markers themselves.
@inline function _set_points_geometry!(Ωₕ::Mesh1D, pts)
    s = _st(Ωₕ)
    n = length(pts)

    if length(s.pts) == n
        # Same length: the arrays are updated in place, so a state taken earlier still
        # aliases them and only its `version` tells it is stale.
        s.pts .= pts
    else
        be = s.backend
        _set_state!(Ωₕ,
            _restate(s; indices = CartesianIndices((n,)), pts, half_pts = vector(be, n + 1),
                half_spacings = vector(be, n), spacings = vector(be, n)))
    end

    _fill_metrics!(Ωₕ)

    # The new state: one version on, with the uniformity of the new spacings.
    s = _st(Ωₕ)
    _set_state!(Ωₕ, _restate(s; version = s.version + 1, uniform = _computed_uniform(s)))
    return nothing
end

@inline eltype(::_Mesh1DLike{BT}) where {BT} = eltype(BT)
@inline eltype(::Type{<:Mesh1D{BT}}) where {BT} = eltype(BT)
@inline eltype(::Type{<:Mesh1DState{BT}}) where {BT} = eltype(BT)

"""
    (Ωₕ::Mesh1D)(i::Integer) -> Mesh1D

Return the `i`-th submesh of `Ωₕ`. A 1D mesh is its own only submesh, returning
`Ωₕ` itself; provided for uniform indexing in multi-dimensional generic algorithms.
"""
@inline (Ωₕ::Mesh1D)(::Integer) = Ωₕ
@inline (s::Mesh1DState)(::Integer) = s

@inline npoints(Ωₕ::_Mesh1DLike) = length(points(Ωₕ))
@inline npoints(Ωₕ::_Mesh1DLike, ::Type{Tuple}) = (npoints(Ωₕ),)

@inline hₘₐₓ(Ωₕ::_Mesh1DLike) = maximum(spacings(Ωₕ))
@inline hₘᵢₙ(Ωₕ::_Mesh1DLike) = minimum(spacings(Ωₕ))

# On a device-backed mesh, indexing `spacings(Ωₕ)` here scalar-indexes a device array and
# is refused by that array type's own scalar-indexing guard (gpena/Bramble.jl#94) -- left as
# the raw upstream error deliberately, the same one every other GPU array in the ecosystem
# raises for the same mistake. Catching it here to redirect to `host_spacings` would put a
# locality check in the single most-called accessor in this file for a message this array
# type already gives; a caller that hits it once should stop calling this per point and call
# `host_spacings(Ωₕ)` once instead, as `stencil_matrix.jl` now does.
@inline function spacing(Ωₕ::_Mesh1DLike, i::Int)
    _check_point_bounds(Ωₕ, i)
    return @inbounds spacings(Ωₕ)[i]
end

@inline spacing(Ωₕ::_Mesh1DLike, i::CartesianIndex{1}) = spacing(Ωₕ, _extract_linear_index(i))

# D == 1, so dim is always 1: a plain passthrough matching the MeshnD 3-arg accessor
# (gpena/Bramble.jl#111), so mesh-generic callers can use one signature regardless of D.
@inline spacing(Ωₕ::_Mesh1DLike, i, dim::Int) = spacing(Ωₕ, i)
"""
    spacing_for_derivative(Ωₕ::Mesh1D, idx) -> eltype(Ωₕ)

Return the spacing that a backward finite difference divides by at `idx`, which is
[`spacing`](@ref)`(Ωₕ, idx)` everywhere except the first point, where the difference has
no stencil and this is zero.

See also: [`forward_spacing_for_derivative`](@ref), [`spacings`](@ref).
"""
@inline function spacing_for_derivative(Ωₕ::_Mesh1DLike, idx)
    i = idx isa CartesianIndex{1} ? _extract_linear_index(idx) : idx
    if i == 1
        zero(eltype(Ωₕ))
    else
        spacing(Ωₕ, i)
    end
end

"""
    backward_spacings_for_derivative(Ωₕ::Mesh1D) -> AbstractVector

Return a vector `h` with `h[i] == `[`spacing_for_derivative`](@ref)`(Ωₕ, i)` for every
`i > 1`. Entry 1 holds [`spacing`](@ref)`(Ωₕ, 1)`, which no backward stencil reads; the
scalar [`spacing_for_derivative`](@ref)`(Ωₕ, 1)` is zero.
"""
@inline backward_spacings_for_derivative(Ωₕ::_Mesh1DLike) = spacings(Ωₕ)

"""
    forward_spacings_for_derivative(Ωₕ::Mesh1D) -> AbstractVector

Return a vector `h` with `h[i] == `[`forward_spacing_for_derivative`](@ref)`(Ωₕ, i)` for
every `i < npoints(Ωₕ)`, as a view onto cached spacings. The last entry is omitted because
the forward difference has no stencil at the right boundary.
"""
@inline function forward_spacings_for_derivative(Ωₕ::_Mesh1DLike)
    h = spacings(Ωₕ)
    return @inbounds @view h[min(2, length(h)):end]
end

# Same device-mesh tradeoff as `spacing` above, and the same choice: this scalar-indexes
# `spacings(Ωₕ)` and is left to throw the array type's own raw scalar-indexing error rather
# than a redirect added here. Use `host_spacings(Ωₕ)` for a per-point loop instead.
@inline function forward_spacing(Ωₕ::_Mesh1DLike, i::Int)
    _check_point_bounds(Ωₕ, i)
    # forward_spacing(i) is spacing(i + 1) away from the last point, and repeats the
    # final interval at it, which is exactly what the cached vector already holds.
    n = npoints(Ωₕ)
    return @inbounds spacings(Ωₕ)[i == n ? n : i + 1]
end

@inline forward_spacing(Ωₕ::_Mesh1DLike, i::CartesianIndex{1}) = forward_spacing(Ωₕ, _extract_linear_index(i))

@inline forward_spacing(Ωₕ::_Mesh1DLike, i, dim::Int) = forward_spacing(Ωₕ, i)
"""
    forward_spacing_for_derivative(Ωₕ::Mesh1D, idx) -> eltype(Ωₕ)

Return the spacing that a forward finite difference divides by at `idx`, which is
[`forward_spacing`](@ref)`(Ωₕ, idx)` everywhere except the last point, where the
difference has no stencil and this is zero.

See also: [`spacing_for_derivative`](@ref), [`spacings`](@ref).
"""
@inline function forward_spacing_for_derivative(Ωₕ::_Mesh1DLike, idx)
    i = idx isa CartesianIndex{1} ? _extract_linear_index(idx) : idx

    if i == npoints(Ωₕ)
        zero(eltype(Ωₕ))
    else
        forward_spacing(Ωₕ, i)
    end
end

@inline function half_point(Ωₕ::_Mesh1DLike, i::Int)
    _check_half_point_bounds(Ωₕ, i)
    return _st(Ωₕ).half_pts[i]
end

@inline function half_spacing(Ωₕ::_Mesh1DLike, i::Int)
    _check_point_bounds(Ωₕ, i)
    return _st(Ωₕ).half_spacings[i]
end

@inline half_spacing(Ωₕ::_Mesh1DLike, idx::CartesianIndex{1}) = half_spacing(Ωₕ, _extract_linear_index(idx))

@inline function cell_measure(Ωₕ::_Mesh1DLike, i)
    idx = _extract_linear_index(i)
    _check_point_bounds(Ωₕ, idx)
    return _apply_hs_logic(half_spacing(Ωₕ, idx))
end



