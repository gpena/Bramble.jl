################################################################################
#                      Discrete L² Inner Product and Norm                      #
################################################################################

#=
Which argument each product accepts, and why they differ.

  innerₕ, normₕ, norm₁ₕ, snorm₁ₕ   a grid function on a scalar or a composite space
  inner₊, norm₊                    a tuple of grid functions, one per direction

The cell-measure product weights one value per grid point, so it is defined for a
scalar grid function. A component of a composite grid function is itself a scalar
grid function -- `components(uₕ)[i]` has a ScalarGridSpace -- so those are accepted
and are the way to take the product of one component.

The staggered product weights a different direction per entry, so its argument is a
tuple with one grid function per direction: the gradient ∇ₕ(uₕ) is exactly that
shape. In one dimension a one-tuple and the grid function coincide, so the scalar
form is accepted there.

`inner₊` and `innerₕ` are each spelled twice in this package, and the two meanings do not
live in the same layer. Here they take grid functions and return a **number**. In
`src/operators/inner.jl` they take operators and return an **AST node** for a form to
be assembled from. CONTEXT.md draws that line at the domain level. A form is symbolic. A
grid function is data.

The two families are kept from colliding by the `NTuple{N,<:Tuple}` restriction on the
symbolic tuple overload. A tuple of grid functions is not a tuple of tuples, so it cannot
reach the symbolic method, and the `@generated` methods below stay reachable. Widening
either side makes the two collide. The constraint is asserted in
`test/form/inner_products.jl`, testset "Symbolic and numeric families stay apart", so a
change to either signature fails a test rather than silently returning the wrong kind of
thing.

A composite grid function is deliberately not accepted by the tuple products: it is a
stack of scalar functions with no single directional weighting of its own. The
cell-measure products take it as the product space does, summing over its components.
The operators are the other way round: Rₕ, avgₕ and every difference, jump and
average apply componentwise and take any grid function.
=#

#=
`markers`, on `innerₕ` and the directional products, follows the `Rₕ!`/`avgₕ!`
`markers::NTuple{N,Symbol} = NTuple{0,Symbol}()` precedent exactly: the default empty tuple
is a zero-cost, compile-time-known branch to the original unmasked sum, and a non-empty tuple
restricts the sum to the union of the labelled regions' points.

This is a *masked sum of the existing cell measures*, not a surface integral; the two are
not interchangeable and differ by a factor of `h`. Measured on a 5×5 uniform mesh of the unit
square, restricted to `:bottom`: the masked sum here gives 0.125, which scales like `h` and
vanishes under refinement, where the true boundary integral `∫_Γ u v ds` gives 1.0 and is
mesh-independent. See `inner_Γ` below (gpena/Bramble.jl#157).
=#

@inline function _combined_mask(Ωₕ, markers::NTuple{1, Symbol})
    return index_in_marker(Ωₕ, markers[1])
end

# `N > 1`: the stored per-marker masks are combined by union into a fresh `BitVector`, since
# a sum (unlike `Rₕ!`'s per-marker write) must not double-count a point two markers both
# cover. `N == 1` above skips this allocation, since the mesh's own stored mask can be read
# directly without being unioned with anything.
#
# `dirichlet_bc!` (assembly/dirichlet_constraints.jl) is the other caller of this exact function,
# and its `SparseMatrixCSC` path needs random-access `getindex` on the result (`index_in_marker[j]`
# for an arbitrary column `j`, not a walk), which a lazy union can't offer without also
# duplicating `BitVector`'s own bit-indexing math. So this stays eager; `_combined_marked_indices`
# below is the allocation-free replacement (gpena/Bramble.jl#149) for its two callers,
# `inner₊(..., ::Val{S})` and `_reaction_marked` (postprocessing/reaction.jl), which only walk
# the result instead of indexing into it.
function _combined_mask(Ωₕ, markers::NTuple{N, Symbol}) where {N}
    mask = copy(index_in_marker(Ωₕ, markers[1]))
    for k in 2:N
        mask .|= index_in_marker(Ωₕ, markers[k])
    end
    return mask
end

# The same union written into `dest`, a `BitVector` the caller keeps between calls (the
# Dirichlet scratch of a form's cache, assembly/bilinear.jl), so a warm call builds
# nothing (gpena/Bramble.jl#994). Word by word over the stored masks' chunks: they share
# `dest`'s length, and a `BitVector`'s unused tail bits are zero, so the OR keeps them so.
function _combined_mask!(dest::BitVector, Ωₕ, markers::NTuple{N, Symbol}) where {N}
    masks = map(m -> index_in_marker(Ωₕ, m), markers)
    d = dest.chunks
    @inbounds for k in eachindex(d)
        d[k] = mapreduce(m -> m.chunks[k], |, masks)
    end
    return dest
end

@inline function _combined_marked_indices(Ωₕ, markers::NTuple{1, Symbol})
    return index_in_marker(Ωₕ, markers[1])
end

# `N > 1`: both callers, `inner₊(..., ::Val{S})` below and `_reaction_marked`
# (postprocessing/reaction.jl), only walk the result and never index into it, so the union
# can stay a lazy `MarkedIndicesUnion` (utils/linear_algebra.jl) instead of a freshly
# allocated `BitVector` -- unlike `_combined_mask` above (gpena/Bramble.jl#149).
@inline function _combined_marked_indices(Ωₕ, markers::NTuple{N, Symbol}) where {N}
    return MarkedIndicesUnion(ntuple(k -> index_in_marker(Ωₕ, markers[k]), Val(N)))
end

"""
    innerₕ(uₕ::VectorElement, vₕ::VectorElement; markers = ()) -> Number

Returns the discrete ``L^2`` inner product of the grid functions `uₕ` and `vₕ`, weighting each point by its cell measure.

  - 1D case

```math
(\\textrm{u}_h, \\textrm{v}_h)_h \\vcentcolon = \\sum_{i=1}^N |\\square_{i}| \\textrm{u}_h(x_i) \\textrm{v}_h(x_i)
```

  - 2D case

```math
(\\textrm{u}_h, \\textrm{v}_h)_h \\vcentcolon = \\sum_{i=1}^{N_x} \\sum_{j=1}^{N_y} |\\square_{i,j}| \\textrm{u}_h(x_i,y_j) \\textrm{v}_h(x_i,y_j)
```

  - 3D case

```math
(\\textrm{u}_h, \\textrm{v}_h)_h \\vcentcolon = \\sum_{i=1}^{N_x} \\sum_{j=1}^{N_y}  \\sum_{l=1}^{N_z}  |\\square_{i,j,l}| \\textrm{u}_h(x_i,y_j,z_l) \\textrm{v}_h(x_i,y_j,z_l)
```

On a [`CompositeGridSpace`](@ref) it is the inner product of the product space, the sum of
the component-wise products:

```math
(\\textrm{u}_h, \\textrm{v}_h)_h = \\sum_{c=1}^{N_c} (\\textrm{u}_h^{(c)}, \\textrm{v}_h^{(c)})_h
```

which is the only meaning it can have, so there is nothing ambiguous about accepting one.
The two grid functions must have the same number of components.

`uₕ` and `vₕ` must live on the same mesh, the same object or one with the same points (two
`gridspace` calls over one mesh qualify); otherwise an `ArgumentError` is thrown, since the
weights are read from `space(uₕ)`. The same holds for every inner product in this file.

`markers` restricts the sum to the union of the labelled regions' points (a masked sum of
the same cell measures, not a surface integral; see the note above `_combined_mask`).

A complex `uₕ` is conjugated, as in every inner product in this file
(gpena/Bramble.jl#644): each term is
``\\overline{\\textrm{u}_h(x_i)} \\textrm{v}_h(x_i)``, so `innerₕ(uₕ, uₕ)` is real and
non-negative. The result has the element type of the data promoted with the mesh's: complex
for complex data, a `Dual` for `ForwardDiff.Dual` data.

# Examples

```jldoctest
using Bramble
Wₕ = gridspace(mesh(domain(interval(0.0, 1.0)), 101))
uₕ = Rₕ(Wₕ, x -> 1.0)
isapprox(innerₕ(uₕ, uₕ), 1.0; atol = 1.0e-12) && isapprox(normₕ(uₕ), 1.0; atol = 1.0e-12)

# output
true
```
"""
@inline function innerₕ(
        uₕ::VectorElement{<:ScalarGridSpace},
        vₕ::VectorElement{<:ScalarGridSpace};
        markers::NTuple{N, Symbol} = NTuple{0, Symbol}()
) where {N}
    return inner₊(uₕ, vₕ, Val(()); markers = markers)
end

# Summed over the leaves (`components` flattens any nesting), so the leaf counts are
# compared at run time: a nested composite's type parameter `N` counts top-level
# sub-spaces, not leaves. `markers` restricts each leaf to the same regions.
@inline function innerₕ(
        uₕ::VectorElement{<:CompositeGridSpace},
        vₕ::VectorElement{<:CompositeGridSpace};
        markers::NTuple{N, Symbol} = NTuple{0, Symbol}()
) where {N}
    uc = components(_checked_length(:innerₕ, uₕ))
    vc = components(_checked_length(:innerₕ, vₕ))
    length(uc) == length(vc) || _throw_innerh_leaf_mismatch(length(uc), length(vc))
    return sum(map((u, v) -> innerₕ(u, v; markers = markers), uc, vc))
end

@noinline function _throw_innerh_leaf_mismatch(n::Int, m::Int)
    throw(
        DimensionMismatch(
        "innerₕ needs the same number of leaf components on both sides; got $n and $m"
    ),
    )
end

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
(`operators/inner.jl`). It takes its regions as a keyword, to sit beside `innerₕ`; this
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
# (`compute_weight(::InnerGamma, …)`, operators/inner.jl), from the mask the same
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
# (src/utils/linear_algebra.jl): a `CpuPolicy` reaches the host loop above unchanged, whatever
# its concrete flavour, since `_surface_sum` above does no threading of its own; a `GpuPolicy`
# reaches the device method below instead of scalar-indexing `u`/`v` and `half_spacings`.
@inline _surface_sum(policy::ExecutionPolicy, Ωₕ, mask, u, v) = _surface_sum(
    locality(policy), policy, Ωₕ, mask, u, v)

@inline _surface_sum(::HostLocality, ::CpuSerial, Ωₕ, mask, u, v) = _surface_sum(Ωₕ, mask, u, v)
@inline _surface_sum(::HostLocality, ::CpuThreaded, Ωₕ, mask, u, v) = _surface_sum(Ωₕ, mask, u, v)
@inline _surface_sum(::HostLocality, ::CpuPolyester, Ωₕ, mask, u, v) = _surface_sum(Ωₕ, mask, u, v)
@inline _surface_sum(::HostLocality, ::CpuThreadTeams, Ωₕ, mask, u, v) = _surface_sum(Ωₕ, mask, u, v)

@noinline _surface_sum(loc::Locality, policy, Ωₕ, mask, u, v) = _throw_locality_mismatch(loc, policy)

"""
    _surface_sum(::DeviceLocality, ::GpuPolicy, Ωₕ, mask, u, v) -> Number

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
        ::DeviceLocality, ::GpuPolicy, Ωₕ::AbstractMeshType{D}, mask,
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

"""
    normₕ(uₕ::VectorElement) -> Number

Returns the discrete ``L^2`` norm of the grid function `uₕ`, defined as

```math
\\Vert \\textrm{u}_h \\Vert_h \\vcentcolon = \\sqrt{(\\textrm{u}_h, \\textrm{u}_h)_h}
```

On a [`CompositeGridSpace`](@ref) it is the norm of the product space, which follows from
the inner product there: the square root of the sum of the components' squared norms.

The result has the real type of the element type (gpena/Bramble.jl#644): a `Float64` for
`Float64` or `ComplexF64` data on a `Float64` mesh, a `Dual` for `ForwardDiff.Dual` data.
The inner product of a complex `uₕ` with itself is real up to a zero imaginary part, which
is dropped before the square root.

On a [`GhostGridSpace`](@ref) it is the norm over the physical nodes, the first
`npoints(Ωₕ)` degrees of freedom: the ghost values never enter, whatever they hold. That
holds for `gridspace(Ωₕ; ghosts)` and for a [`constrained`](@ref) space whose relations
carry no data and fix no node. A constrained space whose degrees of freedom omit the fixed
nodes or whose relations carry data has no grid function in a vector of its degrees of
freedom: `normₕ` throws an `ArgumentError`, and `normₕ(Bramble.lift(Cₕ, u))` is the norm
of the lifted grid function. On a composite of ghost spaces it is the square root of the sum
of the components' squared norms over their physical nodes.

On the trial space `U` of [`Bramble.polygon_spaces`](@ref) it is the norm over Ω̄ₕ of the
grid function that is `uₕ` at the interior nodes, its degrees of freedom, and 0 at the
boundary nodes: each interior node weighs its dual cell, and no exterior node enters. The
error of a solve is `normₕ(element(U, u) - Rₕ(U, u_exact))`; the norm of
`Bramble.lift(U, u)` would sum the (3.2) extension at the exterior nodes, which holds no
value of the solution. The test space `W` throws an `ArgumentError`.
"""
@inline normₕ(uₕ::VectorElement{<:ScalarGridSpace}) = sqrt(real(innerₕ(uₕ, uₕ)))
@inline function normₕ(uₕ::VectorElement{<:CompositeGridSpace})
    _checked_length(:normₕ, uₕ)
    return sqrt(real(innerₕ(uₕ, uₕ)))
end

# A ghost space reads its physical nodes only, the first `npoints` degrees of freedom, with
# the weights of the padded space, which are 0 at every ghost: the ghost values never enter.
# A space whose degrees of freedom are not a grid function refuses (`_physical_values`).
# A polygon trial space measures its grid function on Ω̄ₕ (`_polygon_element`).
# A composite of ghost spaces sums the components' squares, as `norm₁ₕ` does.
normₕ(uₕ::VectorElement{<:GhostGridSpace}) = sqrt(real(_normₕ_sq(uₕ)))
normₕ(uₕ::VectorElement{<:_GhostCompositeSpace}) = sqrt(real(sum(
    _normₕ_sq, components(_checked_length(:normₕ, uₕ)))))

# A composite or ghost element is sliced into components or cut to its physical values by
# offsets alone, so a coefficient vector of another length than `ndofs` is refused first.
# `op` names the operation the refusal reports.
@inline function _checked_length(op::Symbol, uₕ::VectorElement)
    n = ndofs(space(uₕ))
    length(parent(uₕ)) == n || _throw_coefficient_length(op, length(parent(uₕ)), n)
    return uₕ
end

@noinline _throw_coefficient_length(op::Symbol, L::Integer, n::Integer) = throw(
    DimensionMismatch(
    "$op got a coefficient vector of length $L, but the space has $n degrees of freedom.",
))

function _normₕ_sq(uₕ::VectorElement{<:GhostGridSpace})
    _checked_length(:normₕ, uₕ)
    locality(typeof(parent(uₕ))) isa DeviceLocality && _throw_no_scalar_ghost_norm(parent(uₕ))
    if _is_polygon_trial(uₕ.space)
        e = _polygon_element(uₕ)
        return innerₕ(e, e)
    end
    u = _physical_values(:normₕ, uₕ)
    w = weights(uₕ.space.padded, Innerh())   # throws once the mesh has moved
    acc = zero(promote_type(eltype(uₕ), eltype(w)))
    for (k, J) in enumerate(physical_indices(mesh(uₕ.space)))
        @inbounds acc += conj(u[k]) * u[k] * w[J]
    end
    return acc
end

@noinline function _throw_no_scalar_ghost_norm(x)
    throw(
        ArgumentError(
        "normₕ of a ghost-space element sums its physical nodes one at a time, which a " *
        "device-backed element's scalar-indexing guard refuses; got a " *
        "$(nameof(typeof(x))): bring the element to the host first.",
    ),
    )
end

"""
    norminf(uₕ::VectorElement) -> Real
    norminf(uₕ::NTuple{D, VectorElement}) -> Real

Returns the discrete maximum norm of the grid function `uₕ`, defined as

```math
\\Vert \\textrm{u}_h \\Vert_{h,\\infty} \\vcentcolon = \\max_{I} \\vert \\textrm{u}_h(I) \\vert
```

Unlike the ``L^2``-type norms, this one carries no quadrature weight, so the same expression
serves a [`ScalarGridSpace`](@ref) and a [`CompositeGridSpace`](@ref): the maximum over a
composite's degrees of freedom is the maximum over its components. On an `NTuple` of grid
functions -- what the vectorial aliases such as [`∇ₕ`](@ref) return -- it is the maximum over
every entry of every component.

The element type comes from the data, not from the space, so a `ForwardDiff.Dual`-valued grid
function returns a `Dual`.

On a [`GhostGridSpace`](@ref) it is the maximum over the physical nodes, the first
`npoints(Ωₕ)` degrees of freedom: the ghost values never enter, and a space whose degrees of
freedom are no grid function throws an `ArgumentError`, as for [`normₕ`](@ref), and so does
an element of a constrained composite, `constrained(Cₕ × Cₕ, relations)`, whose error
names `Bramble.lift(Vₕ, parent(uₕ))`. The lifted grid function `Bramble.lift(Cₕ, u)` lives
on the padded space, so `norminf` of it reads the whole padded box, ghosts included. On a
composite of ghost spaces, `Cₕ × Cₕ` or `Cₕ^N`, it is the maximum over the components, each
read so. On the trial space of
[`Bramble.polygon_spaces`](@ref) it is the maximum over the interior nodes, the degrees of
freedom, as for [`normₕ`](@ref).

See also: [`normₕ`](@ref), [`norm₁ₕ`](@ref)
"""
@inline function norminf(uₕ::VectorElement)
    data = parent(uₕ)
    return mapreduce(abs, max, data; init = abs(zero(eltype(data))))
end

@inline function norminf(uₕ::VectorElement{<:GhostGridSpace})
    _checked_length(:norminf, uₕ)
    u = _is_polygon_trial(uₕ.space) ? parent(uₕ) : _physical_values(:norminf, uₕ)
    return mapreduce(abs, max, u; init = abs(zero(eltype(u))))
end

# A flat composite of ghost spaces, `Cₕ × Cₕ` or `Cₕ^N`: its norms go component by component,
# since the generic composite methods would read the ghosts of the concatenated vector.
@inline norminf(uₕ::VectorElement{<:_GhostCompositeSpace}) = maximum(norminf, components(_checked_length(:norminf, uₕ)))

@inline norminf(uₕ::NTuple{<:Any, VectorElement}) = maximum(norminf, uₕ)

"""
    norm(uₕ::VectorElement, kind::AbstractString) -> Number

Returns the discrete norm of `uₕ` that `kind` names: `"h"` is [`normₕ`](@ref), `"1h"` is
[`norm₁ₕ`](@ref) and `"∞"` is [`norminf`](@ref). Any other `kind` throws an `ArgumentError`.

Every kind returns the real type of the data's element type promoted with the mesh's, so
the result type does not depend on `kind`: for `"∞"` this converts [`norminf`](@ref), which
keeps the data's own type, so a `Float32` or `Int` element on a `Float64` mesh gives a
`Float64` for every kind, and so does a `ComplexF64` element. On a composite the mesh's
type is the one promoted over every leaf.

The one-argument `norm(uₕ)` is unchanged: a [`VectorElement`](@ref) is an `AbstractVector`,
so it is still `LinearAlgebra`'s Euclidean norm of the values, which carries no quadrature
weight.
"""
function norm(uₕ::VectorElement, kind::AbstractString)
    kind == "h" && return normₕ(uₕ)
    kind == "1h" && return norm₁ₕ(uₕ)
    kind == "∞" && return convert(real(promote_type(eltype(uₕ), _storage_eltype(space(uₕ)))), norminf(uₕ))
    throw(ArgumentError("the norm must be \"h\", \"1h\" or \"∞\", got \"$kind\""))
end

################################################################################
#                 Discrete Modified L² Inner Product and Norm                  #
################################################################################

# Weight-side specializations of `_dot`/`_dot_masked` (utils/linear_algebra.jl) for a
# lazy `SeparableWeights` (scalar_gridspace.jl): `weights(Wₕ, Val(S))` returns one of these
# for every staggered set `S` that is neither `()` nor a singleton (gpena/Bramble.jl#115,
# #234).
#
# The unmasked `_dot` walks the grid one axis-1 line at a time. The outer loop runs over
# `CartesianIndices(w.dims[2:D])`; for each line it forms the scalar
# `c = ∏_{d ≥ 2} factors[d][I_d]` once, and the inner `@inbounds @simd` loop walks the
# line's contiguous `dims[1]` entries, accumulating `conj(u[k]) * v[k] * factors[1][i₁]` with
# a `muladd` per entry. The line sum is then folded in as
# `s = muladd(c, line_sum, s)`. For D = 1 there is one line and `c = one(T)`. Nothing is
# allocated and the weight tensor is never formed.
#
# The masked methods only visit marked indices, so they convert each linear index to a
# `CartesianIndex` and read `w` through its `CartesianIndex` `getindex`, which multiplies
# the per-axis factors directly instead of dividing by each axis length in turn.
#
# `CpuSerial` and `CpuThreaded` reach these methods by dispatch on the weight type;
# `CpuPolyester` goes to `_batch_dot`/`_batch_dot_masked` before the weight is consulted, and
# `CpuThreadTeams` to its own `_dot`/`_dot_masked` methods (`src/utils/linear_algebra.jl`
# and below).
@inline function _dot(
        u::AbstractVector, w::SeparableWeights{D, <:Any, VT}, v::AbstractVector
) where {D, VT}
    # The factors are indexed directly below, so repeat `getindex`'s device guard (#310).
    locality(VT) isa DeviceLocality && _throw_device_scalar_weights()
    n = length(w)
    (length(u) == n == length(v)) || _throw_dot_dim_error(length(u), n, length(v))
    T = promote_type(eltype(u), eltype(w), eltype(v))
    s = zero(T)
    f₁ = first(w.factors)
    n₁ = first(w.dims)
    offset = 0
    @inbounds for J in CartesianIndices(Base.tail(w.dims))
        c = one(T)
        for d in 2:D
            c *= T(w.factors[d][J[d - 1]])
        end
        line_sum = zero(T)
        @simd for i₁ in 1:n₁
            k = offset + i₁
            line_sum = muladd(conj(T(u[k])) * T(v[k]), T(f₁[i₁]), line_sum)
        end
        s = muladd(c, line_sum, s)
        offset += n₁
    end
    return s
end

@inline function _dot_masked(
        u::AbstractVector, w::SeparableWeights{D}, v::AbstractVector, mask::BitVector
) where {D}
    n = length(w)
    (length(u) == n == length(v) == length(mask)) ||
        _throw_dot_dim_error(length(u), n, length(v), length(mask))
    T = promote_type(eltype(u), eltype(w), eltype(v))
    s = zero(T)
    cart = CartesianIndices(w.dims)
    @inbounds for i in MarkedIndices(mask)
        s = muladd(conj(T(u[i])) * T(v[i]), T(w[cart[i]]), s)
    end
    return s
end

@inline function _dot_masked(
        u::AbstractVector, w::SeparableWeights{D}, v::AbstractVector, mask::MarkedIndicesUnion
) where {D}
    n = length(w)
    (length(u) == n == length(v) == mask.len) ||
        _throw_dot_dim_error(length(u), n, length(v), mask.len)
    T = promote_type(eltype(u), eltype(w), eltype(v))
    s = zero(T)
    cart = CartesianIndices(w.dims)
    @inbounds for i in mask
        s = muladd(conj(T(u[i])) * T(v[i]), T(w[cart[i]]), s)
    end
    return s
end

# `CpuThreaded` counterparts of the three methods above, reached by dispatch on the weight
# type, so a `SeparableWeights` is never read through its linear `getindex`.
#
# The dense method splits `CartesianIndices(Base.tail(w.dims))` along its last axis into
# `Threads.nthreads()` static bands via `_last_axis_chunks` (`src/utils/linear_algebra.jl`,
# already used by `_threaded_axis_for!` to split the same way), each band's task
# walking its lines with the serial line-sum structure -- the trailing-factor product `c`
# and a line sum over axis 1, in a fixed order (`_separable_block_band` below) -- and
# landing one partial sum in a fixed `Threads.nthreads()`-length buffer, summed serially at
# the end (the same shape `_threaded_dot` in `src/utils/linear_algebra.jl` uses). A line's
# offset into `u`/`v` is `(LinearIndices(tail_dims)[J] - 1) * n₁`, computed directly from
# `J` rather than accumulated across iterations as the serial loop does, since bands are
# visited out of order. `D == 1` has no tail axis to split -- `Base.tail((n₁,))` is `()` --
# so that case instead splits the single line itself (`1:n₁`) into bands via `_band_range`,
# with the trailing product `c` fixed at `one(T)`. At one thread both return the serial
# `_dot` above, as the vector-weight method does.
#
# The masked reduction is `_threaded_dot_masked` (`src/utils/linear_algebra.jl`) itself: its
# band reads `w` through a `CartesianIndex` (`w[cart[i]]`), never the linear `Int` `getindex`
# this specialization exists to avoid.
@noinline function _threaded_dot(
        u::AbstractVector, w::SeparableWeights{D, <:Any, VT}, v::AbstractVector
) where {D, VT}
    # The factors are indexed directly below, so repeat `getindex`'s device guard (#310).
    locality(VT) isa DeviceLocality && _throw_device_scalar_weights()
    n = length(w)
    (length(u) == n == length(v)) || _throw_dot_dim_error(length(u), n, length(v))
    T = promote_type(eltype(u), eltype(w), eltype(v))
    n₁ = first(w.dims)
    nchunks = Threads.nthreads()
    nchunks == 1 && return _dot(u, w, v)
    partials = zeros(T, nchunks)

    if D == 1
        _static_or_serial(_static_partials!, _serial_partials!, partials, nchunks,
            _separable_line_band, u, w, v, 1:n₁, nchunks)
    else
        tail_dims = Base.tail(w.dims)
        lin = LinearIndices(tail_dims)
        blocks = _last_axis_chunks(CartesianIndices(tail_dims), nchunks)
        _static_or_serial(_static_partials!, _serial_partials!, partials, length(blocks),
            _separable_block_band, u, w, v, lin, blocks)
    end
    return sum(partials)
end

# The per-band partial sums of the dense `SeparableWeights` `_threaded_dot` above: one band
# of the single line when `D == 1`, one block of lines otherwise. Each is one compiled body
# shared by the threaded loop and the serial one `_static_or_serial`
# (src/utils/linear_algebra.jl) falls back to, so both return the same partial sums bitwise.
# `BramblePolyesterExt`'s `_batch_dot` runs them too, one band per `@batch` iteration, which
# is what makes a `CpuPolyester` reduction equal `CpuThreaded`'s bitwise
# (gpena/Bramble.jl#473): a change here changes both policies. They sum through
# `_fixed_order_sum` (src/utils/linear_algebra.jl, gpena/Bramble.jl#942).
@noinline function _separable_line_band(u, w::SeparableWeights, v, ax, nchunks::Int, b::Int)
    T = promote_type(eltype(u), eltype(w), eltype(v))
    f₁ = first(w.factors)
    rng = _band_range(ax, nchunks, b)
    return _fixed_order_sum(rng, T) do s, i₁
        return @inbounds _band_madd(s, conj(T(u[i₁])) * T(v[i₁]), T(f₁[i₁]))
    end
end

@noinline function _separable_block_band(
        u, w::SeparableWeights{D}, v, lin, blocks, b::Int
) where {D}
    T = promote_type(eltype(u), eltype(w), eltype(v))
    block = blocks[b]
    f₁ = first(w.factors)
    n₁ = first(w.dims)
    s = zero(T)
    @inbounds for J in block
        c = one(T)
        for d in 2:D
            c *= T(w.factors[d][J[d - 1]])
        end
        offset = (lin[J] - 1) * n₁
        line_sum = _fixed_order_sum(1:n₁, T) do t, i₁
            k = offset + i₁
            return @inbounds _band_madd(t, conj(T(u[k])) * T(v[k]), T(f₁[i₁]))
        end
        s = _band_madd(s, c, line_sum)
    end
    return s
end

# `CpuThreadTeams`' dense `SeparableWeights` reduction: `_threaded_dot` above with its bands
# on the team (`_team_partials!`) and its sums in `_partials(T)` (src/utils/linear_algebra.jl).
# `_last_axis_chunks` can return fewer blocks than threads, so the surplus sums are zeroed
# first, as `CpuThreaded`'s fresh buffer has them.
@noinline function _dot(
        ::HostLocality, ::CpuThreadTeams, u::AbstractVector, w::SeparableWeights{D, <:Any, VT},
        v::AbstractVector
) where {D, VT}
    locality(VT) isa DeviceLocality && _throw_device_scalar_weights()
    n = length(w)
    (length(u) == n == length(v)) || _throw_dot_dim_error(length(u), n, length(v))
    T = promote_type(eltype(u), eltype(w), eltype(v))
    n₁ = first(w.dims)
    nchunks = Threads.nthreads()
    nchunks == 1 && return _dot(u, w, v)
    partials = _partials(T)

    if D == 1
        _team_partials!(partials, nchunks, _separable_line_band, u, w, v, 1:n₁, nchunks)
    else
        tail_dims = Base.tail(w.dims)
        lin = LinearIndices(tail_dims)
        blocks = _last_axis_chunks(CartesianIndices(tail_dims), nchunks)
        fill!(partials, zero(T))
        _team_partials!(partials, length(blocks), _separable_block_band, u, w, v, lin, blocks)
    end
    return sum(partials)
end

# The masked `SeparableWeights` reduction is `_threaded_dot_masked` itself
# (`src/utils/linear_algebra.jl`), whose band reads `w` through `_masked_cart`. These two are
# the only methods of both, as no other weight reaches a masked reduction. The term is
# the one `_separable_masked_band` in `BramblePolyesterExt` keeps a copy of, so a change
# here must be made there too (gpena/Bramble.jl#473).
@inline _masked_cart(w::SeparableWeights) = CartesianIndices(w.dims)

@inline function _masked_term(s, u, w, v, i, ::Type{T}, cart::CartesianIndices) where {T}
    return muladd(conj(T(u[i])) * T(v[i]), T(w[cart[i]]), s)
end

# Device counterparts of the specializations above (gpena/Bramble.jl#94, #174).
# A device-backed space's `SeparableWeights.factors` are themselves device arrays, so the
# `CartesianIndices`/scalar-`getindex` walk above would scalar-index the device once per
# grid point -- not merely slow, an error under `GPUArrays`' default scalar-indexing guard.
#
# `_separable_weights_full` materializes the D-dimensional weight tensor instead, one
# reshape-and-broadcast per axis rather than a `@kernel`. Each `factors[d]` is reshaped to
# broadcast only along its own axis (singleton elsewhere), and multiplying the D reshaped
# factors together broadcasts out to the full `dims` shape, exactly `SeparableWeights`'s own
# `__prod`, computed once for the whole grid instead of once per point. `reshape(u, dims)`
# is a view, not a copy, so the reduction below is one `GPUArrays` `sum` over a broadcasted
# expression, so the reductions need no kernel.
# The tensor product of `K` factors as one broadcast array: factor `k` is reshaped to run
# along axis `k` alone (singleton elsewhere), so multiplying them broadcasts out to the
# full shape. The three device reductions share it.
@inline function _outer_product(fs::NTuple{K, AbstractVector}) where {K}
    shaped = ntuple(k -> reshape(fs[k], ntuple(j -> j == k ? length(fs[k]) : 1, Val(K))), Val(K))
    return reduce((a, b) -> a .* b, shaped)
end

@inline function _separable_weights_full(w::SeparableWeights{D}) where {D}
    return _outer_product(w.factors)
end

"""
    _dot(::DeviceLocality, ::GpuPolicy, u, w::SeparableWeights, v) -> Number

The device counterpart of [`_dot`](@ref)`(u, w::SeparableWeights, v)` above: the weight
tensor is materialized once via `_separable_weights_full`, then the product with
`u` and `v` (reshaped to the grid's own `dims`, not copied) is one broadcasted reduction.
"""
@noinline function _dot(
        ::DeviceLocality, ::GpuPolicy, u::AbstractVector, w::SeparableWeights{D}, v::AbstractVector
) where {D}
    n = length(w)
    (length(u) == n == length(v)) || _throw_dot_dim_error(length(u), n, length(v))
    dims = w.dims
    wfull = _separable_weights_full(w)
    return sum(conj.(reshape(u, dims)) .* reshape(v, dims) .* wfull)
end

"""
    _dot_masked(::DeviceLocality, ::GpuPolicy, u, w::SeparableWeights, v, mask::BitVector) -> Number

The device counterpart of the `BitVector`-masked specialization above: `mask` (always host
memory, gpena/Bramble.jl#298) is copied onto `u`'s own device once, reshaped to `dims`
alongside `u` and `v`, and the masked sum is one broadcasted reduction.
"""
@noinline function _dot_masked(
        ::DeviceLocality, ::GpuPolicy, u::AbstractVector, w::SeparableWeights{D},
        v::AbstractVector, mask::BitVector
) where {D}
    n = length(w)
    (length(u) == n == length(v) == length(mask)) ||
        _throw_dot_dim_error(length(u), n, length(v), length(mask))
    dims = w.dims
    wfull = _separable_weights_full(w)
    md = similar(u, Bool)
    copyto!(md, Vector{Bool}(mask))
    return sum(conj.(reshape(u, dims)) .* reshape(v, dims) .* wfull .* reshape(md, dims))
end

"""
    _dot_masked(::DeviceLocality, ::GpuPolicy, u, w::SeparableWeights, v, mask::MarkedIndicesUnion) -> Number

The multi-marker counterpart: `mask` is walked once, on the host, into a plain `BitVector`,
then handled exactly as the `BitVector` method above.
"""
@noinline function _dot_masked(
        ::DeviceLocality, ::GpuPolicy, u::AbstractVector, w::SeparableWeights{D},
        v::AbstractVector, mask::MarkedIndicesUnion
) where {D}
    n = length(w)
    (length(u) == n == length(v) == mask.len) ||
        _throw_dot_dim_error(length(u), n, length(v), mask.len)
    hostmask = falses(mask.len)
    @inbounds for i in mask
        hostmask[i] = true
    end
    dims = w.dims
    wfull = _separable_weights_full(w)
    md = similar(u, Bool)
    copyto!(md, Vector{Bool}(hostmask))
    return sum(conj.(reshape(u, dims)) .* reshape(v, dims) .* wfull .* reshape(md, dims))
end

"""
    inner₊(uₕ::VectorElement, vₕ::VectorElement, ::Val{S}; markers = ()) -> Number

Returns the discrete inner product of the grid functions `uₕ` and `vₕ` weighted by the
staggered set `S ⊆ 1:D`, [`weights`](@ref)`(space(uₕ), Val(S))`: entry `I` weighs
``\\prod_{d \\in S} h_d(I_d) \\cdot \\prod_{d \\notin S} h_d(I_d + 1/2)`` (gpena/Bramble.jl#115,
#234).

`Val(())` is [`innerₕ`](@ref), and `Val((1,))`/`Val((2,))`/`Val((3,))` are
[`inner₊ₓ`](@ref)/[`inner₊ᵧ`](@ref)/[`inner₊₂`](@ref) respectively -- those four functions
are aliases of this one, sharing its implementation, and return the identical number to it
because [`weights`](@ref)`(Wₕ, Val(S))` returns the very same stored `SeparableWeights` for
those four `S`, not a recomputed one. Every other `S` -- a pair, or the full `1:D` combination --
reduces against a lazily-computed [`SeparableWeights`](@ref) instead, through the
`_dot`/`_dot_masked` specializations above, so no `O(n^D)` vector is ever materialised for
it.

An `S` that is not a repeat-free subset of `1:D` throws an `ArgumentError`, as the symbolic
`inner₊(p, q, Val(S))` does.

`markers` restricts the sum to the union of the labelled regions' points, as it does for
[`innerₕ`](@ref) (a masked sum of the weight above, not a surface integral).

A complex `uₕ` is conjugated and the result has the data's element type, as for
[`innerₕ`](@ref).

Defined for grid functions of a [`ScalarGridSpace`](@ref) only, the same restriction every
other `inner₊*` in this file has: a composite grid function has no single weighting of its
own; take a scalar component of it with [`components`](@ref) first, which is itself a
scalar grid function and is accepted.

# Examples

```jldoctest
using Bramble
Ωₕ = mesh(domain(interval(0.0, 1.0) × interval(0.0, 1.0)), (6, 5), (true, true))
Wₕ = gridspace(Ωₕ)
uₕ = Rₕ(Wₕ, x -> 1.0)
inner₊(uₕ, uₕ, Val(())) == innerₕ(uₕ, uₕ)

# output
true
```

See also: [`inner₊`](@ref), [`weights`](@ref), [`SeparableWeights`](@ref).
"""
@inline function inner₊(
        uₕ::VectorElement{<:ScalarGridSpace},
        vₕ::VectorElement{<:ScalarGridSpace},
        ::Val{S};
        markers::NTuple{N, Symbol} = NTuple{0, Symbol}()
) where {S, N}
    _check_inner_meshes(uₕ, vₕ)
    w = weights(space(uₕ), Val(S))
    policy = execution_policy(space(uₕ))
    N == 0 && return _dot(policy, uₕ.data, w, vₕ.data)
    mask = _combined_marked_indices(mesh(space(uₕ)), markers)
    return _dot_masked(policy, uₕ.data, w, vₕ.data, mask)
end

# Every numeric inner product of two scalar grid functions reaches the one above, so the
# mesh is checked there: once per call, once per leaf of a composite and once per entry of
# a tuple. The weights are those of `space(uₕ)`, so a `vₕ` on another mesh of the same
# size would be read at the wrong points (gpena/Bramble.jl#701). The rule is `form`'s
# (`_same_mesh`): two `gridspace` calls over one mesh pass, unlike a broadcast (#181).
@inline function _check_inner_meshes(uₕ::VectorElement, vₕ::VectorElement)
    Ωu, Ωv = mesh(space(uₕ)), mesh(space(vₕ))
    _same_mesh(Ωu, Ωv) || _throw_inner_mesh_mismatch(Ωu, Ωv)
    return nothing
end

@noinline function _throw_inner_mesh_mismatch(Ωu, Ωv)
    nu, nv = npoints(Ωu, Tuple), npoints(Ωv, Tuple)
    # Equal counts would print two equal tuples, which show no reason for the refusal.
    which = nu == nv ? "another mesh of the same shape, $(nu) points" :
            "meshes of $(nu) and $(nv) points"
    throw(
        ArgumentError(
        "an inner product needs both grid functions on the same mesh; they live on " *
        "$(which).",
    ),
    )
end

"""
    inner₊ₓ(uₕ::VectorElement, vₕ::VectorElement; markers = ()) -> Number

Returns the discrete modified ``L^2`` inner product of the grid functions `uₕ` and `vₕ` associated with the first variable.

For [`VectorElement`](@ref)s, it is defined as

  - 1D case

```math
(\\textrm{u}_h, \\textrm{v}_h)_+ \\vcentcolon = \\sum_{i=1}^{N_x} h_{i} \\textrm{u}_h(x_i) \\textrm{v}_h(x_i)
```

  - 2D case

```math
(\\textrm{u}_h, \\textrm{v}_h)_{+x} \\vcentcolon = \\sum_{i=1}^{N_x}\\sum_{j=1}^{N_y}  h_{x,i} h_{y,j+1/2}  \\textrm{u}_h(x_i,y_j) \\textrm{v}_h(x_i,y_j)
```

  - 3D case

```math
(\\textrm{u}_h, \\textrm{v}_h)_{+x} \\vcentcolon = \\sum_{i=1}^{N_x}\\sum_{j=1}^{N_y}\\sum_{l=1}^{N_z}   h_{x,i} h_{y,j+1/2} h_{z,l+1/2}  \\textrm{u}_h(x_i,y_j,z_l) \\textrm{v}_h(x_i,y_j,z_l).
```

Defined for grid functions of a [`ScalarGridSpace`](@ref) only. A grid function of a
composite grid space is rejected at dispatch; take a scalar component of it with
[`components`](@ref) first, which is itself a scalar grid function and is accepted.

`markers` restricts the sum as it does for [`innerₕ`](@ref) (a masked sum, not a surface
integral).
"""
@inline inner₊ₓ(
    uₕ::VectorElement{<:ScalarGridSpace},
    vₕ::VectorElement{<:ScalarGridSpace};
    markers::NTuple{N, Symbol} = NTuple{0, Symbol}()
) where {N} = inner₊(uₕ, vₕ, Val((1,)); markers = markers)

"""
    inner₊ᵧ(uₕ::VectorElement, vₕ::VectorElement; markers = ()) -> Number

Returns the discrete modified ``L^2`` inner product of the grid functions `uₕ` and `vₕ`
associated with the second variable, the ``y`` direction.

For [`VectorElement`](@ref)s, it is defined as

  - 2D case

```math
(\\textrm{u}_h, \\textrm{v}_h)_{+y} \\vcentcolon = \\sum_{i=1}^{N_x}\\sum_{j=1}^{N_y}   h_{x,i+1/2} h_{y,j}   \\textrm{u}_h(x_i,y_j) \\textrm{v}_h(x_i,y_j)
```

  - 3D case

```math
(\\textrm{u}_h, \\textrm{v}_h)_{+y} \\vcentcolon = \\sum_{i=1}^{N_x}\\sum_{j=1}^{N_y}\\sum_{l=1}^{N_z}   h_{x,i+1/2} h_{y,j} h_{z,l+1/2} \\textrm{u}_h(x_i,y_j,z_l) \\textrm{v}_h(x_i,y_j,z_l).
```

Defined for grid functions of a [`ScalarGridSpace`](@ref) only. A grid function of a
composite grid space is rejected at dispatch; take a scalar component of it with
[`components`](@ref) first, which is itself a scalar grid function and is accepted.

`markers` restricts the sum as it does for [`innerₕ`](@ref) (a masked sum, not a surface
integral).
"""
@inline inner₊ᵧ(
    uₕ::VectorElement{<:ScalarGridSpace},
    vₕ::VectorElement{<:ScalarGridSpace};
    markers::NTuple{N, Symbol} = NTuple{0, Symbol}()
) where {N} = inner₊(uₕ, vₕ, Val((2,)); markers = markers)

"""
    inner₊₂(uₕ::VectorElement, vₕ::VectorElement; markers = ()) -> Number

Returns the discrete modified ``L^2`` inner product of the grid functions `uₕ` and `vₕ` associated with the `z` variable

```math
(\\textrm{u}_h, \\textrm{v}_h)_{+z} \\vcentcolon = \\sum_{i=1}^{N_x}\\sum_{j=1}^{N_y}\\sum_{l=1}^{N_z}  h_{x,i+1/2} h_{y,j+1/2} h_{z,l} \\textrm{u}_h(x_i,y_j,z_l) \\textrm{v}_h(x_i,y_j,z_l).
```

Defined for grid functions of a [`ScalarGridSpace`](@ref) only. A grid function of a
composite grid space is rejected at dispatch; take a scalar component of it with
[`components`](@ref) first, which is itself a scalar grid function and is accepted.

`markers` restricts the sum as it does for [`innerₕ`](@ref) (a masked sum, not a surface
integral).
"""
@inline inner₊₂(
    uₕ::VectorElement{<:ScalarGridSpace},
    vₕ::VectorElement{<:ScalarGridSpace};
    markers::NTuple{N, Symbol} = NTuple{0, Symbol}()
) where {N} = inner₊(uₕ, vₕ, Val((3,)); markers = markers)

@noinline _throw_inner_plus_bounds(d) = throw(BoundsError(inner₊, d))

# Selects between literal `Val`s, one arm per direction -- the same shape as
# `_dispatch_dim` (stencil.jl): a runtime `Integer` never reaches `Val` directly, since
# `Val(d)` built from a non-constant `d` boxes it and nothing downstream can constant-fold
# (gpena/Bramble.jl#146). Always three arms regardless of the mesh a caller eventually
# applies the result to, exactly as the vectorial operator aliases' `getindex` is -- an out-of-range
# direction is caught downstream, by the operator the index yields.
@inline function _inner_plus_val(d::Integer)
    d == 1 && return Val(1)
    d == 2 && return Val(2)
    d == 3 && return Val(3)
    _throw_inner_plus_bounds(d)
end

"""
    inner₊(uₕ::VectorElement, vₕ::VectorElement, d; markers = ()) -> Number

Returns [`inner₊ₓ`](@ref)/[`inner₊ᵧ`](@ref)/[`inner₊₂`](@ref)`(uₕ, vₕ; markers)`, selected by
`d`: an `Integer` (`1`, `2` or `3`) or a `Symbol` (`:x`, `:y` or `:z`) (gpena/Bramble.jl#341).

This is the preferred spelling: `inner₊(uₕ, vₕ, :x)` over `inner₊ₓ(uₕ, vₕ)`, which stays
reachable as a plain alias.

An `Integer` outside `1:3` throws a `BoundsError`; a `Symbol` that is not `:x`/`:y`/`:z`
throws an `ArgumentError`.

`inner₊` also destructures and indexes like the vectorial operator aliases
(gpena/Bramble.jl#340): `ix, iy, iz = inner₊` binds `inner₊ₓ`, `inner₊ᵧ`, `inner₊₂` (the
very same function objects, not copies), and `inner₊[1]`/`inner₊[:x]` (through
`length`/`firstindex`/`lastindex`/`getindex`/iteration) index into that same triple.

# Examples

```jldoctest
using Bramble
Ωₕ = mesh(domain(interval(0.0, 1.0) × interval(0.0, 1.0)), (6, 5), (true, true))
Wₕ = gridspace(Ωₕ)
uₕ = Rₕ(Wₕ, x -> 1.0)
inner₊(uₕ, uₕ, :x) == inner₊(uₕ, uₕ, 1)

# output
true
```

See also: [`inner₊ₓ`](@ref), [`inner₊ᵧ`](@ref), [`inner₊₂`](@ref).
"""
@inline function inner₊(
        uₕ::VectorElement{<:ScalarGridSpace},
        vₕ::VectorElement{<:ScalarGridSpace},
        d::Integer;
        markers::NTuple{N, Symbol} = NTuple{0, Symbol}()
) where {N}
    return inner₊(uₕ, vₕ, _inner_plus_val(d); markers = markers)
end

@inline function inner₊(
        uₕ::VectorElement{<:ScalarGridSpace},
        vₕ::VectorElement{<:ScalarGridSpace},
        s::Symbol;
        markers::NTuple{N, Symbol} = NTuple{0, Symbol}()
) where {N}
    return inner₊(uₕ, vₕ, _dim_index(s); markers = markers)
end

# --- Iteration and indexing protocol ------------------------------------------------- #
# `inner₊ₓ`/`inner₊ᵧ`/`inner₊₂` are spliced in as literals, so `inner₊[2]` is a call to a
# `@inline` function of a literal `Int` against literal comparisons -- the compiler
# constant-folds it to the concrete function. Written by hand, following the vectorial
# operator aliases `@operator_family` builds, `Tuple` and `collect` included. No
# `Base.eltype` method, as there: it would be an invalidation root (#1416).
@inline Base.iterate(::typeof(inner₊)) = (inner₊ₓ, 2)
@inline Base.iterate(::typeof(inner₊), state::Int) = state == 2 ? (inner₊ᵧ, 3) :
                                                     state == 3 ? (inner₊₂, 4) : nothing
@inline Base.length(::typeof(inner₊)) = 3
@inline Base.firstindex(::typeof(inner₊)) = 1
@inline Base.lastindex(::typeof(inner₊)) = 3
@inline Base.Tuple(::typeof(inner₊)) = (inner₊ₓ, inner₊ᵧ, inner₊₂)
@inline Base.collect(::typeof(inner₊)) = Union{
    typeof(inner₊ₓ), typeof(inner₊ᵧ), typeof(inner₊₂)}[inner₊ₓ, inner₊ᵧ, inner₊₂]
@inline function Base.getindex(::typeof(inner₊), i::Integer)
    i == 1 && return inner₊ₓ
    i == 2 && return inner₊ᵧ
    i == 3 && return inner₊₂
    throw(BoundsError(inner₊, i))
end
@inline function Base.getindex(::typeof(inner₊), s::Symbol)
    s === :x && return inner₊ₓ
    s === :y && return inner₊ᵧ
    s === :z && return inner₊₂
    throw(ArgumentError("the coordinate direction must be :x, :y or :z, got :$s"))
end

get_dimension_from_type(::Type{<:NTuple{D, Any}}) where {D} = D
get_dimension_from_type(::Type{<:VectorElement{S}}) where {S} = dim(mesh_type(S))
get_dimension_from_type(::Type) = nothing

# The spatial dimension of a tuple's *elements*, which is not the tuple's arity: a mixed
# term such as (Dx*u, Mx*u) on a one-dimensional mesh is a 2-tuple whose elements are 1D.
#
# Read through `fieldtypes`, which a 1-tuple also supports.
function _tuple_element_dim(::Type{T}) where {T <: Tuple}
    ft = fieldtypes(T)
    return isempty(ft) ? nothing : get_dimension_from_type(first(ft))
end

# `@generated` is load-bearing here, not just this file's house style (bramble-verification
# §1). An ordinary function computing `D`/`mesh_dim` this same way and passing them on as
# `Val(D)`/`Val(mesh_dim)` inferred to `Any` and allocated (112–592 B across 1D/2D/3D,
# scalar and tuple inputs), where the `@generated` version below infers concretely and
# allocates 0. The difference is constant propagation, not type stability. `D`/`mesh_dim`
# come out of a several-branch `if`/`something` chain, and while that chain's return type is
# already concrete (`Tuple{Int,Int}`), Julia's inliner does not reliably fold it down to the
# *specific* compile-time value `Val(D)` needs from inside a caller. A plain `map` or `sum`
# over an already concretely-sized `Tuple` is unrolled and specialized by Julia on its own
# (the stencil primitives, which do not need `@generated`).
function _generate_inner_plus_body(u_type, v_type, result_kind::Symbol)
    dim_u = get_dimension_from_type(u_type)
    dim_v = get_dimension_from_type(v_type)

    # Every `Tuple`, not only an `NTuple`: a tuple whose entries differ in type, such as
    # ∇ₕ(u) in 2D or a composite component beside a plain grid function, is no `NTuple`.
    u_is_tuple = u_type <: Tuple
    v_is_tuple = v_type <: Tuple

    # Two tuples must have the same arity; otherwise the extra entries would be dropped
    # silently. The message is spliced in as a String, as in the scalar branch below.
    if u_is_tuple && v_is_tuple && fieldcount(u_type) != fieldcount(v_type)
        len_u, len_v = fieldcount(u_type), fieldcount(v_type)
        return :(throw(DimensionMismatch($("Tuple lengths $len_u and $len_v do not match"))))
    end

    # The entries of one tuple must live on meshes of one dimension: the direction count
    # below is read off the first entry only, so a mix would be summed along the wrong
    # directions, or fail deep inside, depending on the order of the entries.
    for (is_tuple, T) in ((u_is_tuple, u_type), (v_is_tuple, v_type))
        is_tuple || continue
        dims = unique(filter(!isnothing, map(get_dimension_from_type, fieldtypes(T))))
        if length(dims) > 1
            msg = "Tuple entries live on meshes of dimensions $(join(dims, ", "))"
            return :(throw(DimensionMismatch($msg)))
        end
    end

    # Prefer tuple arity when tuples are provided (e.g., inner₊((a,b), (c,d)) even in 1D).
    D = if u_is_tuple
        dim_u
    elseif v_is_tuple
        dim_v
    elseif !isnothing(dim_u) && !isnothing(dim_v)
        if dim_u == dim_v
            dim_u
        else
            # The message is built here and spliced in as a String. Writing the
            # interpolation inside the quoted string would defer it to run time,
            # where dim_u and dim_v do not exist, and the call would raise
            # UndefVarError instead of the intended error.
            return :(throw(DimensionMismatch($("Dimensions $dim_u and $dim_v do not match"))))
        end
    elseif !isnothing(dim_u)
        dim_u
    elseif !isnothing(dim_v)
        dim_v
    else
        return :(throw(
            ArgumentError(
            $("Could not determine dimension from input types $u_type and $v_type")
        ),
        ))
    end

    # Direction count for the underlying space (fallback to 1 if unknown).
    # For tuple inputs we want the *spatial* dimension of the element type, not
    # the tuple arity (which can exceed the mesh dimension in mixed terms such as
    # `(Dx*u, Mx*u)` on 1D meshes).
    u_elem_dim = u_is_tuple ? _tuple_element_dim(u_type) : nothing
    v_elem_dim = v_is_tuple ? _tuple_element_dim(v_type) : nothing
    mesh_dim = something(
        u_elem_dim,
        v_elem_dim,
        (!u_is_tuple && !isnothing(dim_u)) ? dim_u : nothing,
        (!v_is_tuple && !isnothing(dim_v)) ? dim_v : nothing,
        1
    )

    terms = map(1:D) do i
        u_component = u_is_tuple ? :(uₕ[$i]) : :uₕ
        v_component = v_is_tuple ? :(vₕ[$i]) : :vₕ
        dir = min(i, mesh_dim) # avoid out-of-bounds when tuples are longer than spatial dim
        return :(inner₊($u_component, $v_component, Val(($dir,))))
    end

    if result_kind === :sum
        return :(+($(terms...)))
    else
        return :($(Expr(:tuple, terms...)))
    end
end

"""
    inner₊(uₕ::VectorElement, vₕ::VectorElement) -> Number
    inner₊(uₕ::VectorElement, vₕ::VectorElement, ::Type{Tuple}) -> Tuple
    inner₊(uₕ::NTuple{D, VectorElement}, vₕ::NTuple{D, VectorElement}) -> Number

Returns the discrete modified ``L^2`` inner product of the grid functions `uₕ` and `vₕ`.

If the `Tuple` argument is given, it returns a `D`-tuple of all ``\\textrm{inner}_{x_i,+}`` applied to its input arguments, where `D` is the topological dimension of the mesh associated with the elements.

If `NTuple`s of [`VectorElement`](@ref) are passed as input arguments, it returns the sum of all inner products ``(\\textrm{u}_h[i],\\textrm{v}_h[i])_{+x_i}``.

For [`VectorElement`](@ref)s, the definition is given by

  - 1D case

```math
(\\textrm{u}_h, \\textrm{v}_h)_+ \\vcentcolon = \\sum_{i=1}^{N_x} h_{i} \\textrm{u}_h(x_i) \\textrm{v}_h(x_i)
```

  - 2D case

```math
(\\textrm{u}_h, \\textrm{v}_h)_+ \\vcentcolon = (\\textrm{u}_h, \\textrm{v}_h)_{+x} + (\\textrm{u}_h, \\textrm{v}_h)_{+y}
```

  - 3D case

```math
(\\textrm{u}_h, \\textrm{v}_h)_+ \\vcentcolon = (\\textrm{u}_h, \\textrm{v}_h)_{+x} + (\\textrm{u}_h, \\textrm{v}_h)_{+y} + (\\textrm{u}_h, \\textrm{v}_h)_{+z}.
```

See the definitions of [`inner₊ₓ`](@ref), [`inner₊ᵧ`](@ref), and [`inner₊₂`](@ref) for more details.

Defined for grid functions of a [`ScalarGridSpace`](@ref) only, and for tuples whose
entries are such grid functions. A grid function of a composite grid space raises a
`MethodError`; take a scalar component of it with [`components`](@ref) first, which is
itself a scalar grid function and is accepted.
"""
@generated inner₊(uₕ, vₕ) = :($(_generate_inner_plus_body(uₕ, vₕ, :sum)))
@generated inner₊(uₕ, vₕ, ::Type{Tuple}) = :($(_generate_inner_plus_body(uₕ, vₕ, :tuple)))

"""
    norm₊(uₕ::VectorElement) -> Number
    norm₊(uₕ::NTuple{D, VectorElement}) -> Number

Returns the discrete modified ``L^2`` norm of the grid function `uₕ`. It also accepts an `NTuple` of [`VectorElement`](@ref)s.

For [`VectorElement`](@ref)s `uₕ`, it is defined as

```math
\\Vert \\textrm{u}_h \\Vert_+ = \\sqrt{(\\textrm{u}_h,\\textrm{u}_h)_+}.
```

and for `NTuple`s of [`VectorElement`](@ref)s it returns

```math
\\Vert \\textrm{u}_h \\Vert_+ \\vcentcolon = \\sqrt{ \\sum_{i=1}^D(\\textrm{u}_h[i],\\textrm{u}_h[i])_{+,x_i}}.
```

Defined for grid functions of a [`ScalarGridSpace`](@ref) only, and for tuples whose
entries are such grid functions. A grid function of a composite grid space raises a
`MethodError`; take a scalar component of it with [`components`](@ref) first, which is
itself a scalar grid function and is accepted.

The result has the real type of the element type, as for [`normₕ`](@ref).
"""
@inline norm₊(uₕ::Union{VectorElement, NTuple{<:Any, VectorElement}}) = sqrt(real(inner₊(uₕ, uₕ)))

################################################################################
#                        Discrete H¹ Norm and Seminorm                         #
################################################################################
# The squared seminorm along one direction. `d` arrives as a `Val` so the backward-neighbour
# offset and the loop shape are fixed at compile time, and the spacing and weight are read
# once per direction rather than once per grid point.
#
# The loop mirrors `_dot`'s `SeparableWeights` specialization above. The outer loop runs
# over the axis-1 lines (`CartesianIndices` of `dims[2:D]`), and the inner `@inbounds @simd`
# loop walks each line's contiguous entries. The boundary slice contributes nothing (the
# backward difference is truncated to zero there, so its square is zero), so only the
# interior is walked.
#   - d = 1, the line runs over `i₁ ∈ 2:n₁`, reading the weight factor `factors[1][i₁]` and
#     dividing by the spacing `h[i₁]` per point; the backward neighbour is the previous entry.
#     The division is kept, since on 2D 1000² this pass took 1.21x a dense `_dot` (a method
#     since removed), and 1.07x with a multiplication in its place, so it does not limit the
#     speed.
#   - d ≥ 2, lines with `I_d = 1` are skipped. Along a line the spacing `h[I_d]` and every
#     weight factor but the first are constant, so the line sum is `Σ factors[1][i₁] δ²`
#     over the undivided differences `δ = u[k] - u[k - stride_d]`, and it is scaled once by
#     `c · inv(h[I_d])²`, where `c` is the product of the other axes' factors and
#     `stride_d = n₁ ⋯ n_{d-1}`.
# The weight factors are read directly, so `getindex`'s device guard is repeated.
# On non-uniform 1000² and 100³ grids, snorm₁ₕ takes 2.56x (2D) and 3.82x (3D) the time of a
# dense `_dot` over the collected `innerₕ` weights (a method since removed), about 1.3x per
# direction.
@inline function _seminorm_sq_along(data, space, Ωₕ, li, ::Val{d}, ::Val{D}) where {d, D}
    h = backward_spacings_for_derivative(Ωₕ(d))
    w = weights(space, Innerplus(), d)
    locality(typeof(first(w.factors))) isa DeviceLocality && _throw_device_scalar_weights()
    dims = size(li)
    T = promote_type(eltype(data), eltype(w), eltype(h))
    f₁ = first(w.factors)
    n₁ = first(dims)
    stride = d == 1 ? 1 : prod(ntuple(k -> dims[k], Val(d - 1)))
    lines = CartesianIndices(ntuple(
        k -> k + 1 == d ? (2:dims[k + 1]) : (1:dims[k + 1]), Val(D - 1)))

    s = zero(T)
    @inbounds for J in lines
        c = one(T)
        for k in 2:D
            c *= T(w.factors[k][J[k - 1]])
        end
        offset = li[CartesianIndex(1, Tuple(J)...)] - 1
        line_sum = zero(T)
        if d == 1
            @simd for i₁ in 2:n₁
                k = offset + i₁
                δ = (T(data[k]) - T(data[k - 1])) / T(h[i₁])
                line_sum = muladd(T(f₁[i₁]), abs2(δ), line_sum)
            end
        else
            @simd for i₁ in 1:n₁
                k = offset + i₁
                δ = T(data[k]) - T(data[k - stride])
                line_sum = muladd(T(f₁[i₁]), abs2(δ), line_sum)
            end
            ih = inv(T(h[J[d - 1]]))
            c *= ih * ih
        end
        s = muladd(c, line_sum, s)
    end

    return s
end

# `D` is taken from the space's type parameter rather than from `dim(Ωₕ)`: building a
# `Val` out of a value returned at run time is a dynamic dispatch, which cost 224 bytes
# per call on a 2D grid.
# Summed by recursion on `Val(d)` rather than through `ntuple`: the closure `ntuple`
# needs captures four locals, and capturing them cost a small allocation per call.
@inline _sum_dirs(data, space, Ωₕ, li, ::Val{0}, ::Val{D}) where {D} = zero(eltype(data))
@inline _sum_dirs(data, space, Ωₕ, li, ::Val{d}, ::Val{D}) where {d, D} = _seminorm_sq_along(
    data, space, Ωₕ, li, Val(d), Val(D)) +
                                                                          _sum_dirs(
    data, space, Ωₕ, li, Val(d - 1), Val(D))

# Device counterpart of `_seminorm_sq_along`/`_sum_dirs` above (gpena/Bramble.jl#94, #174):
# `data`, `h` and `w`'s factors are all device arrays for a device-backed space, so
# the scalar `@inbounds @simd` walk above would scalar-index the device once per grid
# point. `_seminorm_sq_along_device` reshapes `data` to the grid's own `dims` and takes the
# backward difference along axis `d` as one strided slice minus another -- exactly the
# `interior` the host version walks, since truncating the first index along `d` is the same
# set of points the host loop's `interior` range already restricts to -- divides by `h`
# reshaped to broadcast along that axis alone, and weights the result by the same
# `SeparableWeights` tensor `_dot`'s device path builds, restricted along axis `d` to match.
# One broadcasted `sum`, no `@kernel`.
@inline function _seminorm_sq_along_device(
        data, w::SeparableWeights{D}, h::AbstractVector, dims::NTuple{D, Int}, ::Val{d}
) where {D, d}
    datar = reshape(data, dims)
    lo = selectdim(datar, d, 1:(dims[d] - 1))
    hi = selectdim(datar, d, 2:dims[d])
    hinterior = @view h[2:dims[d]]
    hr = reshape(hinterior, ntuple(k -> k == d ? length(hinterior) : 1, D))
    δ = (hi .- lo) ./ hr
    factors = ntuple(k -> k == d ? (@view w.factors[k][2:dims[k]]) : w.factors[k], Val(D))
    wfull = _outer_product(factors)
    return sum(wfull .* conj.(δ) .* δ)
end

@inline _sum_dirs_device(data, space, Ωₕ, dims, ::Val{0}, ::Val{D}) where {D} = zero(eltype(data))
@inline function _sum_dirs_device(data, space, Ωₕ, dims, ::Val{d}, ::Val{D}) where {d, D}
    h = backward_spacings_for_derivative(Ωₕ(d))
    w = weights(space, Innerplus(), d)
    return _seminorm_sq_along_device(data, w, h, dims, Val(d)) +
           _sum_dirs_device(data, space, Ωₕ, dims, Val(d - 1), Val(D))
end

@inline function _snorm₁ₕ_sq(uₕ::VectorElement{<:ScalarGridSpace{D}}) where {D}
    (; data, space) = uₕ
    Ωₕ = mesh(space)
    dims = npoints(Ωₕ, Tuple)
    n = prod(dims)
    length(data) == n || _throw_coefficient_length(:snorm₁ₕ, length(data), n)
    locality(typeof(data)) isa DeviceLocality &&
        return _sum_dirs_device(data, space, Ωₕ, dims, Val(D), Val(D))
    li = LinearIndices(dims)
    return _sum_dirs(data, space, Ωₕ, li, Val(D), Val(D))
end

"""
    snorm₁ₕ(uₕ::VectorElement) -> Number

Returns the discrete ``H^1`` seminorm of the grid function `uₕ`,

```math
|\\textrm{u}_h|_{1h} \\vcentcolon = \\Vert \\nabla_h \\textrm{u}_h \\Vert_+
```

so that `snorm₁ₕ(uₕ) == norm₊(∇ₕ(uₕ))` in one, two and three dimensions. The argument is
the grid function itself; the backward gradient is taken internally, and without
materialising it, so this allocates nothing.

See also: [`norm₁ₕ`](@ref), [`norm₊`](@ref), [`∇ₕ`](@ref).

On a [`CompositeGridSpace`](@ref) it is the seminorm of the product space, as for
[`normₕ`](@ref): the square root of the sum of the components' squared seminorms.

The result has the real type of the element type, as for [`normₕ`](@ref): each difference
`δ` contributes `abs2(δ)`.

On a [`GhostGridSpace`](@ref) it is the seminorm of the physical grid function, the first
`npoints(Ωₕ)` degrees of freedom on the physical mesh `Ωₕ`: the ghost values never enter,
and a space whose degrees of freedom are no grid function throws, as for [`normₕ`](@ref).
On a composite of ghost spaces it is the seminorm of the product space of those grid
functions. On the trial space of [`Bramble.polygon_spaces`](@ref) it is the seminorm of the
grid function on Ω̄ₕ that [`normₕ`](@ref) reads, `uₕ` at the interior nodes and 0 at the
boundary nodes: it sums every grid edge with both ends interior or on the boundary, and no
edge joins an interior node to an exterior one.
"""
@inline snorm₁ₕ(uₕ::VectorElement{<:ScalarGridSpace}) = sqrt(real(_snorm₁ₕ_sq(uₕ)))
@inline snorm₁ₕ(uₕ::VectorElement{<:CompositeGridSpace}) = sqrt(real(_snorm₁ₕ_sq(_checked_length(:snorm₁ₕ, uₕ))))
snorm₁ₕ(uₕ::VectorElement{<:GhostGridSpace}) = sqrt(real(_snorm₁ₕ_sq(uₕ)))

# Squared seminorm summed over the leaves, so the composite never takes a root per
# component.
@inline _snorm₁ₕ_sq(uₕ::VectorElement{<:CompositeGridSpace}) = sum(
    _snorm₁ₕ_sq, components(uₕ))
_snorm₁ₕ_sq(uₕ::VectorElement{<:GhostGridSpace}) = _snorm₁ₕ_sq(_physical_element(:snorm₁ₕ, uₕ))

"""
    norm₁ₕ(uₕ::VectorElement) -> Number

Returns the discrete version of the standard ``H^1`` norm of [`VectorElement`](@ref) `uₕ`.

```math
\\Vert \\textrm{u}_h \\Vert_{1h} \\vcentcolon = \\sqrt{ \\Vert \\textrm{u}_h \\Vert_h^2 + |\\textrm{u}_h|_{1h}^2 }
```

with ``|\\textrm{u}_h|_{1h} = \\Vert \\nabla_h \\textrm{u}_h \\Vert_+`` (see [`snorm₁ₕ`](@ref)).

Built from the squared quantities directly: taking `normₕ` and `snorm₁ₕ` and squaring
them back up would compute two square roots only to undo them.

On a [`CompositeGridSpace`](@ref) it is the norm of the product space, as for
[`normₕ`](@ref): the square root of the sum of the components' squared norms.

The result has the real type of the element type, as for [`normₕ`](@ref).

On a [`GhostGridSpace`](@ref) it is the norm of the physical grid function, as for
[`snorm₁ₕ`](@ref): the ghost values never enter. On a composite of ghost spaces it is the
norm of the product space of those grid functions. On the trial space of
[`Bramble.polygon_spaces`](@ref) it reads the nodes of Ω̄ₕ, as `normₕ` and `snorm₁ₕ` do.
"""
@inline norm₁ₕ(uₕ::VectorElement{<:ScalarGridSpace}) = sqrt(real(innerₕ(uₕ, uₕ) + _snorm₁ₕ_sq(uₕ)))
@inline function norm₁ₕ(uₕ::VectorElement{<:CompositeGridSpace})
    _checked_length(:norm₁ₕ, uₕ)
    return sqrt(real(innerₕ(uₕ, uₕ) + _snorm₁ₕ_sq(uₕ)))
end
norm₁ₕ(uₕ::VectorElement{<:GhostGridSpace}) = sqrt(real(_norm₁ₕ_sq(uₕ)))
function norm₁ₕ(uₕ::VectorElement{<:_GhostCompositeSpace})
    sqrt(real(sum(
        _norm₁ₕ_sq, components(_checked_length(:norm₁ₕ, uₕ)))))
end

function _norm₁ₕ_sq(uₕ::VectorElement{<:GhostGridSpace})
    e = _physical_element(:norm₁ₕ, uₕ)
    return innerₕ(e, e) + _snorm₁ₕ_sq(e)
end

# The physical grid function of a ghost element: its first `npoints` degrees of freedom, a
# view, on a plain space of the physical mesh, which builds its weights afresh. The padded
# space's weights are read first, so a moved mesh throws as in `normₕ`. A polygon trial
# space gives its grid function on Ω̄ₕ, 0 on the boundary nodes (`_polygon_element`).
function _physical_element(op::Symbol, uₕ::VectorElement{<:GhostGridSpace})
    _checked_length(op, uₕ)
    _is_polygon_trial(uₕ.space) && return _polygon_element(uₕ)
    u = _physical_values(op, uₕ)
    weights(uₕ.space.padded)   # throws once the mesh has moved
    return VectorElement(u, gridspace(physical_mesh(mesh(uₕ.space))))
end
