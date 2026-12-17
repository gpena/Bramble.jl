# constructors.jl
#
# Top-level `mesh(Ω, npts, ...)` factory dispatch: the user-facing entry points that parse
# positional and keyword arguments and route to each concrete mesh type's `_mesh`
# constructor.
#
# See also: `Mesh1D`, `MeshnD`, `Domain`

#------------------------------------------------------------------------------------------#
# High-Level Mesh Constructor Dispatch
#------------------------------------------------------------------------------------------#

@inline _expand_uniform(u::Bool, ::Val{D}) where {D} = ntuple(_ -> u, Val(D))
@inline _expand_uniform(u::NTuple{D, Bool}, ::Val{D}) where {D} = u

# A coordinate type the backend's eltype cannot hold without dropping data (a
# `ForwardDiff.Dual`, which is no `AbstractFloat`) rebuilds the backend's storage types for
# it through `similar`, as `element(W, T)` does, keeping the policy. Any float coordinate
# keeps the backend as given, so a Float32 backend still stores a Float64 domain in Float32.
# The test is on types alone: the float branch folds to `return b`.
@inline function _coordinate_backend(b::Backend{VT, MT, EP}, ::Type{T}) where {VT, MT, EP, T}
    S = promote_type(eltype(b), T)
    (S === eltype(b) || S <: AbstractFloat) && return b
    v = similar(vector(b, 0), S, 0)
    m = similar(matrix(b, 0, 0), S)
    return Backend{typeof(v), typeof(m), EP}()
end

# The backend defaults to one over the domain's own element type rather than always to
# Float64, so a Float32 domain gives a Float32 mesh. The element type is a property of the
# storage, and the storage should follow the geometry it is built on; passing `backend`
# explicitly still overrides it, which is how a mesh gets a type the domain does not have.
"""
    mesh(Ω::Domain, npts::NTuple{D, Int}, unif::Union{Bool, NTuple{D, Bool}}; backend = backend(eltype(Ω)), warn_marker_mismatch = true) -> AbstractMeshType{D}
    mesh(Ω::Domain{<:CartesianProduct{D}}, npts::Int, unif::Union{Bool, NTuple{D, Bool}} = true; backend = backend(eltype(Ω)), warn_marker_mismatch = true) -> AbstractMeshType{D}
    mesh(Ω::Domain, npts::NTuple{D, Int}; uniform = true, backend = backend(eltype(Ω)), warn_marker_mismatch = true) -> MeshnD
    mesh(X::CartesianProduct, npts, args...; warn_marker_mismatch = true, kwargs...) -> AbstractMeshType

Return a [`Mesh1D`](@ref) or [`MeshnD`](@ref) (``D=2,3``) discretizing the [`Domain`](@ref) `Ω` or [`CartesianProduct`](@ref) `X`.

When passing a [`CartesianProduct`](@ref) `X` directly, `mesh` automatically constructs `domain(X)`, provisioning default `:boundary` and `:interior` geometric markers.
Passing a single integer `npts::Int` constructs an isotropic grid with `npts` points along every coordinate axis.

When `Ω` carries polygon markers (`:L => polygon(V)`), the grid is fitted to the polygons:
the lines drawn from `npts` and `unif` are seeds, every vertex coordinate becomes a grid
line up to the merge tolerance, and each crossing of a grid line with an oblique edge adds
the crossing's other coordinate as a line, until every crossing is a grid node. The number
of points along an axis may therefore exceed `npts`. Lines closer than the merge tolerance
``\\max(10^{-10}, 64\\varepsilon) L`` are one line (``L`` the polygons' extent,
``\\varepsilon`` the larger epsilon of the mesh's and the vertices' element types). A seed
that close to a vertex or closure line is dropped, and polygon detail finer than the
tolerance is merged, so every crossing is on a node up to the merge tolerance. `mesh` throws
an `ArgumentError` when the oblique edges do not share one slope magnitude, or when the
closure exceeds a number of lines proportional to the input. Equal slopes are necessary, not
sufficient: the closure of some polygons grows without bound or beyond that cap.

When `Ω` carries a level-set marker (`:L => levelset(φ)`, 2D, one per domain and no polygon
marker beside it), the lines drawn from `npts` and `unif` are seeds again, and the grid is
fitted to the curve ``φ = 0`` so that the scheme of Ferreira and Grigorieff applies: the
mesh holds the vertices of a polygon inscribed in the curve as nodes, every polygon edge a
cell side or a cell diagonal, and the labels `L`, `L_boundary` (the vertices) and
`L_exterior` come from that polygon. The curve must lie strictly inside the seeds' box, be
orthogonally convex (every grid line meets it at most twice) and star-shaped about the
minimum of `φ`. When the crossings of the grid lines close into finite orbits (a disk, an
ellipse along the axes) every seed is kept and the lines grow; otherwise the lines are
fitted anew, and their number is of the order of `npts` times a modest factor. See
[`levelset`](@ref). `set_markers!`, `change_points!` and `iterative_refinement!` refuse such
a mesh, as the polygon is not kept.

# Arguments

  - `Ω`: Continuous domain to discretize.
  - `X`: Continuous geometric set to discretize directly.
  - `npts`: Number of grid points along each coordinate direction, or a single integer for an isotropic grid.
  - `unif`: Boolean flag or tuple of flags specifying whether the point distribution along each axis is uniform.

# Keywords

  - `uniform`: Convenience keyword alternative to positional `unif`. Accepts a `Bool` or an `NTuple{D, Bool}`. Defaults to `true` across all axes.
  - `backend`: Linear algebra and memory storage [`Backend`](@ref). Defaults to `backend(eltype(Ω))`.
    A domain whose coordinates are not floats the backend can hold (a `ForwardDiff.Dual`)
    gets the backend's vector and matrix types rebuilt for that type, under the same policy.
  - `warn_marker_mismatch::Bool = true`: warn if `Ω` carries a custom `:boundary`/`:interior`
    marker that disagrees with this mesh's own geometric one. The custom marker is kept
    either way; set to `false` for a deliberate redefinition you don't want flagged.

# Throws

  - `ArgumentError`: on a domain with polygon markers, if the oblique edges do not share one
    slope magnitude, or if the closure exceeds a number of lines proportional to the input.
    Far from the origin the closure's rounding can exceed the merge tolerance, so a polygon
    small relative to its offset may hit that cap.
  - `ArgumentError`: on a domain with a level-set marker, if it holds a second level-set
    marker or a polygon marker; if the curve is outside the class above, touches the box, or
    is nearly or exactly phase-locked; if `npts` is too coarse to resolve it or the fit
    needs too many lines; if the fitted grid fails its check (the message names which).

# Examples

```julia
I = interval(0.0, 1.0)
Ωₕ = mesh(domain(I), 10)                      # uniform by default
Ωₕ_nonunif = mesh(domain(I), 10, false)       # explicit non-uniform

# Direct CartesianProduct input
X = interval(0, 1) × interval(4, 5)
Ωₕ_2d = mesh(X, (10, 15))                     # uniform by default
Ωₕ_iso = mesh(X, 20)                          # isotropic 20x20 grid
Ωₕ_mixed = mesh(X, (10, 15), (true, false))
```
"""
@inline mesh(X::CartesianProduct, args...; kwargs...) = mesh(domain(X), args...; kwargs...)

@inline mesh(
    Ω::Domain,
    npts::NTuple{D, Int},
    unif::Union{Bool, NTuple{D, Bool}};
    backend = backend(eltype(Ω)),
    warn_marker_mismatch::Bool = true
) where {D} = _mesh(
    Ω, npts, _expand_uniform(unif, Val(D)), _coordinate_backend(backend, eltype(Ω)); warn_marker_mismatch)

@inline mesh(
    Ω::Domain,
    npts::NTuple{D, Int};
    uniform::Union{Bool, NTuple{D, Bool}} = true,
    backend = backend(eltype(Ω)),
    warn_marker_mismatch::Bool = true
) where {D} = _mesh(
    Ω, npts, _expand_uniform(uniform, Val(D)), _coordinate_backend(backend, eltype(Ω)); warn_marker_mismatch)

# jetls: disable-next=call/no-method -- 1.14 pairs a 1D `Ω` with a 2-tuple `unif`; `D` ties them
@inline mesh(
    Ω::Domain{<:CartesianProduct{D}},
    npts::Int,
    unif::Union{Bool, NTuple{D, Bool}};
    backend = backend(eltype(Ω)),
    warn_marker_mismatch::Bool = true
) where {D} = mesh(Ω, ntuple(_ -> npts, Val(D)), _expand_uniform(unif, Val(D)); backend, warn_marker_mismatch)

@inline mesh(
    Ω::Domain{<:CartesianProduct{D}},
    npts::Int;
    uniform::Union{Bool, NTuple{D, Bool}} = true,
    backend = backend(eltype(Ω)),
    warn_marker_mismatch::Bool = true
) where {D} = mesh(
    Ω, ntuple(_ -> npts, Val(D)); uniform = _expand_uniform(uniform, Val(D)), backend, warn_marker_mismatch)
