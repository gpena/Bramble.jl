# norms.jl

# The discrete norms of `norms.jl` (`normₕ`, `norm₁ₕ`, `snorm₁ₕ`, `norm₊`, `norminf`,
# `norm(uₕ, kind)`) and the seminorm sums they use. Moved out of `inner_product.jl`.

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
@inline normₕ(uₕ::VectorElement) = sqrt(real(sum(_innerₕ_self, _measured_leaves(:normₕ, uₕ))))

@inline _innerₕ_self(uₕ::VectorElement) = innerₕ(uₕ, uₕ)

# What the weighted norms read of `uₕ`: one scalar grid function per leaf of its space,
# depth-first (`components` flattens any nesting). A composite is sliced by offsets, so its
# length is checked first. `op` names the norm in a refusal.
@inline function _measured_leaves(op::Symbol, uₕ::VectorElement)
    return map(leaf -> _measured(op, leaf), _norm_leaves(op, uₕ))
end

@inline _norm_leaves(op::Symbol, uₕ::VectorElement{<:CompositeGridSpace}) = components(_checked_length(op, uₕ))
@inline _norm_leaves(::Symbol, uₕ::VectorElement) = (uₕ,)

# The grid function a norm measures for one leaf. A plain leaf is itself. A ghost leaf is its
# physical grid function on the plain space the ghost space stores (`_physical_element`), so
# the ghost values never enter and its norms are those of the plain space, under any policy.
# A space whose degrees of freedom are not a grid function refuses (`_physical_values`), a
# moved mesh throws, and a polygon trial space gives its grid function on Ω̄ₕ
# (`_polygon_element`). `normₕ` refuses a ghost element on device storage.
@inline _measured(::Symbol, uₕ::VectorElement{<:ScalarGridSpace}) = uₕ
@inline function _measured(op::Symbol, uₕ::VectorElement{<:GhostGridSpace})
    op === :normₕ && locality(typeof(parent(_checked_length(op, uₕ)))) isa DeviceLocality &&
        _throw_no_scalar_ghost_norm(parent(uₕ))
    return _physical_element(op, uₕ)
end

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

@noinline function _throw_no_scalar_ghost_norm(x)
    throw(
        ArgumentError(
        "normₕ of a ghost-space element reads its physical nodes through a view, which " *
        "the norm walks as host storage, one entry at a time, and a device-backed " *
        "element's scalar-indexing guard refuses that; got a " *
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
read so. It reads no weights, so after `change_points!` of `Ωₕ` a ghost element keeps its
value, as a plain one does. On the trial space of [`Bramble.polygon_spaces`](@ref) it is the
maximum over the interior nodes, the degrees of freedom, as for [`normₕ`](@ref).

See also: [`normₕ`](@ref), [`norm₁ₕ`](@ref)
"""
@inline norminf(uₕ::VectorElement) = maximum(_leaf_maxabs, _norm_leaves(:norminf, uₕ))

# The maximum of one leaf. It reads no weights, so a ghost leaf takes its physical values
# without `_physical_element`, whose weights read throws once the mesh has moved. A polygon
# trial space is 0 off the interior nodes, so its maximum is that over the degrees of freedom.
@inline _leaf_maxabs(uₕ::VectorElement{<:ScalarGridSpace}) = _maxabs(parent(uₕ))
@inline function _leaf_maxabs(uₕ::VectorElement{<:GhostGridSpace})
    _checked_length(:norminf, uₕ)
    _is_polygon_trial(uₕ.space) && return _maxabs(parent(uₕ))
    return _maxabs(_physical_values(:norminf, uₕ))
end

@inline _maxabs(data) = mapreduce(abs, max, data; init = abs(zero(eltype(data))))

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
# The loop mirrors `_dot`'s `SeparableWeights` specialization (`dot_kernels.jl`). The outer loop runs
# over the axis-1 lines (`CartesianIndices` of `dims[2:D]`), and each line's contiguous
# entries are summed in the fixed order of `_fixed_order_sum`, as `_dot`'s bands are
# (gpena/Bramble.jl#942). Each term and each line's share of the total is added with `fma`,
# which is always fused and rounded once, so it rounds the same at every optimisation level
# (`_seminorm_fma` below). Base has no complex `fma`, so a complex element type takes
# `_band_madd`'s plain multiply and add, which also rounds the same at every level. A
# `@simd` loop with `muladd` rounded differently in the `-O2` package image than when
# compiled at run time at `-O1`, on about one mesh in seven (gpena/Bramble.jl#1486). On a
# non-uniform 1000² grid `fma` took 1.18x (d = 1) and 1.22x (d = 2) the old loop's time,
# against 1.48x and 1.51x for `_band_madd`'s plain multiply and add. The boundary slice
# contributes nothing (the backward difference is truncated to zero there, so its square is
# zero), so only the interior is walked.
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
@inline _seminorm_fma(a::Real, b::Real, s::Real) = fma(a, b, s)
@inline _seminorm_fma(a, b, s) = _band_madd(s, a, b)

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
        if d == 1
            line_sum = _fixed_order_sum(2:n₁, T) do t, i₁
                k = offset + i₁
                δ = @inbounds (T(data[k]) - T(data[k - 1])) / T(h[i₁])
                return @inbounds _seminorm_fma(T(f₁[i₁]), abs2(δ), t)
            end
        else
            line_sum = _fixed_order_sum(1:n₁, T) do t, i₁
                k = offset + i₁
                δ = @inbounds T(data[k]) - T(data[k - stride])
                return @inbounds _seminorm_fma(T(f₁[i₁]), abs2(δ), t)
            end
            ih = inv(T(h[J[d - 1]]))
            c *= ih * ih
        end
        s = _seminorm_fma(c, line_sum, s)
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
# the scalar walk above would scalar-index the device once per grid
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
@inline snorm₁ₕ(uₕ::VectorElement) = sqrt(real(sum(_snorm₁ₕ_sq, _measured_leaves(:snorm₁ₕ, uₕ))))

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
@inline function norm₁ₕ(uₕ::VectorElement)
    # Every leaf's squared norm, then every leaf's squared seminorm: the order of the plain
    # composite's `innerₕ(uₕ, uₕ)` and seminorm, which a ghost composite now matches.
    e = _measured_leaves(:norm₁ₕ, uₕ)
    return sqrt(real(sum(_innerₕ_self, e) + sum(_snorm₁ₕ_sq, e)))
end

# The physical grid function of a ghost element: its first `npoints` degrees of freedom, a
# view, on the plain space of the physical mesh the ghost space stores. The padded
# space's weights are read first, so a moved mesh throws as in `normₕ`. A polygon trial
# space gives its grid function on Ω̄ₕ, 0 on the boundary nodes (`_polygon_element`).
function _physical_element(op::Symbol, uₕ::VectorElement{<:GhostGridSpace})
    _checked_length(op, uₕ)
    _is_polygon_trial(uₕ.space) && return _polygon_element(uₕ)
    u = _physical_values(op, uₕ)
    weights(uₕ.space.padded)   # throws once the mesh has moved
    return VectorElement(u, uₕ.space.physical)
end
