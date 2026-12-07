# inner_gamma.jl

# The numeric `inner_Γ` of `inner_gamma.jl`: the boundary integral of a product over labelled grid
# faces, with its surface sums for host and device. Moved out of `inner_product.jl`.

"""
    inner_Γ(uₕ::VectorElement, vₕ::VectorElement, labels::Symbol...) -> Number

Returns the ``(D-1)``-dimensional boundary integral of `uₕ * vₕ` over the grid faces `labels`
name,

```math
(\\textrm{u}_h, \\textrm{v}_h)_\\Gamma \\vcentcolon =
\\int_\\Gamma \\textrm{u}_h \\textrm{v}_h \\, ds
\\approx \\sum_{I \\in \\Gamma_h} \\omega(I) \\textrm{u}_h(I) \\textrm{v}_h(I)
```

with the lumped surface weight ``\\omega`` described in `mesh/queries.jl`: the sum, over the
normal directions of the surface pieces through a point, of the product of the *transverse*
half-spacings. In 1D a face is a point of measure 1, so `inner_Γ(uₕ, vₕ, :boundary)` is
`u(x₀)v(x₀) + u(x_N)v(x_N)`, with no spacing anywhere -- the correct pairing for a 1D Neumann
term, and not comparable dimensionally with the 2D and 3D cases.

A complex `uₕ` is conjugated and the result has the data's element type, as for
[`innerₕ`](@ref).

**Not the same quantity as `innerₕ(uₕ, vₕ; markers = labels)`.** That is a masked sum of the
existing cell measures (a ``D``-dimensional quantity restricted to a set of points), and it
scales like `h`, vanishing under refinement: 0.125 on a 5×5 mesh of the unit square restricted
to `:bottom`, against 1.0 here on the same mesh and region, on every mesh.

A label is read from its definition. One the mesh holds as a marker is read off its marked
points. It selects each coordinate face whose points off its edges and corners are all
marked, and several markers select the union of their faces. A user-named whole face
(`:inflow => :xmin`), an open face (`x -> x[1] == 1 && 0 < x[2] < 1`) and two markers that
each cover half of a face all qualify. So does `:boundary`, which a mesh holds by default; a
domain that redefines it integrates its definition, as the mesh warns when it is built. A
label the mesh does not hold is a face name (the canonical `:xmin`…`:zmax`, `:boundary`, or
a viewpoint alias). Under `domain(S, :left => :ymin)`, `:left` is therefore the bottom edge.
[`normal_vector`](@ref)`(Wₕ, label)` resolves a label by this same rule.
On an axis with one point, a label's marked points cover both faces of that axis, so such a
label throws here (see the refusals below); the face name (`:ymin`) is the way to name one of
them.

Markers that select no face, or that mark a point on no selected face, throw an
`ArgumentError`: part of a face, an interior interface or a staircase is a genuinely more
general surface -- the weight stops factorising where the surface is cut at an interior
transverse index, and needs the explicit one-sided face sum -- and is refused rather than
silently given the factorised weight. So is a face set holding both faces of an axis with two
points or fewer, since every grid point lies on it. A `DimensionMismatch` is thrown when the
storage of `uₕ` or `vₕ` does not hold one value per point of the mesh of `space(uₕ)`, and an
`ArgumentError` when the two live on different meshes, as for [`innerₕ`](@ref).

The symbolic twin, for use inside a form, is `inner_Γ(g, v; markers = …)`
(`operators/inner_builders.jl`). It takes its regions as a keyword, to sit beside `innerₕ`; this
one keeps the positional labels it has always had. It does not refuse a face set holding both
faces of an axis with two points or fewer: it assembles every face selected.

# Examples

```jldoctest
Ωₕ = mesh(domain(interval(0.0, 1.0) × interval(0.0, 1.0)), (5, 5), (true, true))
Wₕ = gridspace(Ωₕ)
uₕ = Rₕ(Wₕ, x -> 1.0)

# the length of the bottom edge, on this mesh and on every refinement of it
inner_Γ(uₕ, uₕ, :bottom)

# output

1.0
```

See also: [`innerₕ`](@ref)
"""
function inner_Γ(
        uₕ::VectorElement{<:ScalarGridSpace{D}},
        vₕ::VectorElement{<:ScalarGridSpace{D}},
        labels::Vararg{Symbol, N}
) where {D, N}
    _check_inner_meshes(uₕ, vₕ)
    Ωₕ = mesh(space(uₕ))
    mask = _surface_mask(Ωₕ, labels)
    _no_faces(mask) && _throw_no_surface_labels()
    _check_surface_is_thin(Ωₕ, mask)
    u, v, n = parent(uₕ), parent(vₕ), npoints(Ωₕ)
    (length(u) == length(v) == n) || _throw_dot_dim_error(length(u), length(v), n)
    policy = execution_policy(space(uₕ))
    return _surface_sum(policy, Ωₕ, mask, u, v)
end

@noinline function _throw_no_surface_labels()
    throw(
        ArgumentError(
        "inner_Γ needs at least one surface to integrate over; name `:boundary` or a " *
        "coordinate face such as `:xmin`.",
    ),
    )
end

# Walks the whole grid rather than the marked points alone: `ω` is zero off the surface, the
# grid walk is the one every other inner product here does, and the boundary is a vanishing
# fraction of the points, so the arithmetic saved by a marked-index walk is not worth a
# second traversal shape. The same weight is read per point by the symbolic path
# (`compute_weight(::InnerGamma, …)`, operators/inner_weights.jl), from the mask the same
# `_surface_mask` resolves, so the two layers compute the same number by construction.
@inline function _surface_sum(Ωₕ, mask, u, v)
    acc = zero(eltype(u)) * zero(eltype(v)) * zero(eltype(Ωₕ))
    lin = LinearIndices(indices(Ωₕ))
    @inbounds for I in indices(Ωₕ)
        w = _surface_weight(Ωₕ, mask, I)
        iszero(w) && continue
        k = lin[I]
        acc += w * conj(u[k]) * v[k]
    end
    return acc
end

# Policy-dispatched entry point (gpena/Bramble.jl#311), the same shape as `_dot`/`_dot_masked`
# (src/space/dot_kernels.jl): a `CpuPolicy` reaches the host loop above unchanged, whatever
# its concrete flavour, since `_surface_sum` above does no threading of its own; a `GpuPolicy`
# reaches the device method below instead of scalar-indexing `u`/`v` and `half_spacings`.
@inline _surface_sum(::CpuSerial, Ωₕ, mask, u, v) = _surface_sum(Ωₕ, mask, u, v)
@inline _surface_sum(::CpuThreaded, Ωₕ, mask, u, v) = _surface_sum(Ωₕ, mask, u, v)
@inline _surface_sum(::CpuPolyester, Ωₕ, mask, u, v) = _surface_sum(Ωₕ, mask, u, v)
@inline _surface_sum(::CpuThreadTeams, Ωₕ, mask, u, v) = _surface_sum(Ωₕ, mask, u, v)

"""
    _surface_sum(::GpuPolicy, Ωₕ, mask, u, v) -> Number

Device counterpart of [`_surface_sum`](@ref) above: a canonical face (or a union of them) is
a set of at most `2D` axis-aligned `(D-1)`-dimensional slices of the grid, so the CPU walk
over every grid point -- reading `half_spacings` and `u`/`v` one scalar at a time -- becomes,
per active face, one broadcasted reduction over that slice.

`u` and `v` are reshaped to the grid's own `dims` (a view, not a copy). For each axis `d` and
side (`min`/`max`) the mask marks, `selectdim` takes the boundary slice directly -- no mask
array is built or walked here, unlike [`_dot_masked`](@ref)'s device path, since a coordinate
face is already a contiguous slice rather than an arbitrary marked set. The transverse surface
measure for that slice is built once from [`host_half_spacings`](@ref) (never read on the
device), then copied onto `u`'s own device in one transfer via
[`_transverse_weight_device`](@ref); the reduction itself is `sum(conj.(su) .* sv .* w)`, no
`@kernel`.

Faces are summed independently rather than through one shared mask, exactly as the host
`_surface_weight_dir` recursion does: a corner point on two active faces receives both
faces' contributions, which is the intended, non-double-counting definition documented above
`_face_mask`.
"""
@noinline function _surface_sum(
        ::GpuPolicy, Ωₕ::AbstractMeshType{D}, mask,
        u::AbstractVector, v::AbstractVector
) where {D}
    dims = npoints(Ωₕ, Tuple)
    ur = reshape(u, dims)
    vr = reshape(v, dims)
    return _surface_sum_dirs(Ωₕ, mask, ur, vr, u, dims, Val(D), Val(D))
end

@inline _surface_sum_dirs(Ωₕ, mask, ur, vr, u, dims, ::Val{0}, ::Val{D}) where {D} = zero(eltype(ur)) *
                                                                                     zero(eltype(vr)) * zero(eltype(Ωₕ))

# One direction per rung, recursing on `Val(d)` for the same reason `_surface_weight_dir`
# does: a closure over a runtime `d` would box it (gpena/Bramble.jl#146), and while this is
# called `2D` times rather than once per grid point, there is no reason to give up the idiom
# the host recursion already uses right next to it.
@inline function _surface_sum_dirs(Ωₕ, mask, ur, vr, u, dims, ::Val{d}, ::Val{D}) where {d, D}
    s = zero(eltype(ur)) * zero(eltype(vr)) * zero(eltype(Ωₕ))
    mask[d][1] && (s += _boundary_face_sum(Ωₕ, ur, vr, u, Val(d), 1, Val(D)))
    mask[d][2] && (s += _boundary_face_sum(Ωₕ, ur, vr, u, Val(d), dims[d], Val(D)))
    return s + _surface_sum_dirs(Ωₕ, mask, ur, vr, u, dims, Val(d - 1), Val(D))
end

# `su`/`sv` and `w` share the same `(D-1)`-dimensional shape (the grid's `dims` with axis `d`
# dropped), so the masked sum from `_surface_weight_dir` becomes one broadcasted reduction
# over the slice instead of a per-point lookup.
@inline function _boundary_face_sum(Ωₕ, ur, vr, u, ::Val{d}, idx::Int, ::Val{D}) where {d, D}
    su = selectdim(ur, d, idx)
    sv = selectdim(vr, d, idx)
    w = _transverse_weight_device(Ωₕ, u, Val(d), Val(D))
    return sum(conj.(su) .* sv .* w)
end

# 1D has no transverse axis at all -- a face is a point of measure 1 (see the note above
# `_face_of_symbol`) -- so this returns the same scalar `_transverse_measure` does, with no
# device array built or transferred.
@inline _transverse_weight_device(Ωₕ::AbstractMeshType{1}, u, ::Val{d}, ::Val{1}) where {d} = one(eltype(Ωₕ))

"""
    _transverse_weight_device(Ωₕ::AbstractMeshType{D}, u, ::Val{d}, ::Val{D}) -> AbstractArray

The `(D-1)`-dimensional transverse surface measure for the face normal to axis `d`, as a
device array matching `u`'s own backend.

Built the way `_separable_weights_full` builds the full weight tensor -- one
reshape per transverse axis so broadcasting multiplies them out to the full transverse shape
-- except every factor here comes from [`host_half_spacings`](@ref) rather than a
`SeparableWeights` factor that is already device-resident, since this is a fresh geometric
quantity with nothing cached to read. The host tensor is built once, from vectors of length
`O(n^{1/D})`, then copied onto `u`'s device in a single transfer -- never read back scalar by
scalar the way `half_spacing` would on the host path.
"""
@inline function _transverse_weight_device(
        Ωₕ::AbstractMeshType{D}, u, ::Val{d}, ::Val{D}
) where {d, D}
    factors = ntuple(Val(D - 1)) do k
        e = k < d ? k : k + 1
        _apply_hs_logic.(host_half_spacings(Ωₕ(e)))
    end
    hostw = _outer_product(factors)
    devw = similar(u, eltype(hostw), length(hostw))
    copyto!(devw, vec(hostw))
    return reshape(devw, size(hostw))
end
