# vector_calculus_variants.jl

# The centered, tilde and cross-weighted vector calculus families and the `⋅`/`×` contractions,
# moved out of `vector_calculus.jl`, which keeps the base operators and the engines they share.

# --- Centered vector calculus ------------------------------------- #
#
# The centered family of `vector_calculus_variants.jl` reuses the accumulating machinery of
# `vector_calculus.jl` with `Centered()` as the direction: `_accumulate_one!` runs the centered
# difference band, and `divcₕ`/`curlcₕ` go through `_divergence!`/`_curl!` unchanged. The strain
# tensor needs no averaging, since every centered difference sits on the grid point itself.
#
# There is no device kernel for any of them yet. Each entry point checks the locality of its
# destination (or, for the allocating forms, of its input) before any scalar indexing, and
# throws a named error rather than `ScalarIndexingDisallowed` partway through.

# `family` is the tag `_throw_no_device_kernel` names: `:centered` for the centered and
# cross-weighted operators, `:star` for the tilde ones and the forward strain.
@inline _check_host_only(v::VectorElement, family::Symbol, fname) = _check_host_only(
    locality(typeof(parent(v))), family, fname)
@inline _check_host_only(::HostLocality, family::Symbol, fname) = nothing
@inline _check_host_only(::DeviceLocality, family::Symbol, fname) = _throw_no_device_kernel(family, fname)
@inline _check_host_only(v::Tuple, family::Symbol, fname) = _check_host_only(first(v), family, fname)

"""
    ∇cₕ(uₕ::VectorElement) -> VectorElement or NTuple{D, VectorElement}

Returns the centered discrete gradient of the grid function `uₕ`, one centered difference
per direction:

```math
\\nabla_{c,h}(\\textrm{u}_h) = \\left(\\textrm{Dc}_{x_1}(\\textrm{u}_h), \\ldots,
    \\textrm{Dc}_{x_D}(\\textrm{u}_h)\\right), \\qquad
\\textrm{Dc}_{x_d}(\\textrm{u}_h)(i) = \\frac{u_{i+1} - u_{i-1}}{h_i + h_{i+1}}.
```

The same function as [`Dcₕ`](@ref), under the name the centered vector calculus family
shares. In 1D it returns the bare grid function, above a `D`-tuple. Each difference is
truncated to zero on the first and last slice of its direction.

[`∇cₕ!`](@ref) writes into a destination instead, and allocates nothing.

See also: [`divcₕ`](@ref), [`curlcₕ`](@ref), [`εcₕ`](@ref), [`∇ₕ`](@ref)
"""
const ∇cₕ = Dcₕ

"""
    ∇cₕ!(dest, uₕ::VectorElement) -> dest

The in-place form of [`∇cₕ`](@ref): the centered gradient of `uₕ`, written into `dest` --
a grid function in 1D, a `D`-tuple of them above, the shape `∇cₕ` returns.

A composite `uₕ` is differenced one leaf at a time, each leaf on its own mesh, as `∇cₕ`
does. Allocates nothing. No destination may alias `uₕ` or another destination.
"""
function ∇cₕ!(dest, uₕ::VectorElement)
    _check_gradient(dest, uₕ, Centered(), :centered, "∇cₕ!")
    _gradient_unchecked!(dest, uₕ, Centered())
    return dest
end

∇cₕ!(dest, uₕ::VectorElement{<:CompositeGridSpace}) = _gradient_componentwise!(
    dest, uₕ, Centered(), :centered, "∇cₕ!")

# The checks `∇cₕ!`, `∇̽ₕ!` and `∇̃ₕ!` run on a scalar `uₕ` before they write, every
# direction's point check included. A composite runs them on every leaf before writing any.
# `family` and `op` name the operator in the errors.
@inline function _check_gradient(dest, uₕ, dir, family::Symbol, op::String)
    _check_host_only(dest, family, op)
    Ωₕ = mesh(space(uₕ))
    D = dim(Ωₕ)
    outs = dest isa VectorElement ? (dest,) : dest
    length(outs) == D || _throw_field_arity(length(outs), D, op)
    _check_dest_distinct(outs, op)
    _check_dest_grid(dest, uₕ)
    _check_dest_alias(dest, (uₕ,))
    _precheck_all(dir, Ωₕ, Val(D))
    return nothing
end

@inline function _gradient_unchecked!(dest, uₕ, dir)
    Ωₕ = mesh(space(uₕ))
    outs = dest isa VectorElement ? (dest,) : dest
    _centered_gradient!(
        execution_policy(space(uₕ)), outs, parent(uₕ), Ωₕ, npoints(Ωₕ, Tuple), dir, Val(dim(Ωₕ))
    )
    return nothing
end

# Shared by `∇cₕ!`, `∇̽ₕ!` and `∇̃ₕ!`: `dir` is `Centered()`, `CrossWeighted()` or `Star()`,
# all over the raw spacings. `_check_gradient` has run the point checks.
@inline function _centered_gradient!(pol, outs, u, Ωₕ, dims, dir, ::Val{d}) where {d}
    _difference_engine!(pol, parent(outs[d]), u, spacings(Ωₕ(d)), dims, dir, Val(d))
    _centered_gradient!(pol, outs, u, Ωₕ, dims, dir, Val(d - 1))
    return nothing
end

@inline _centered_gradient!(pol, outs, u, Ωₕ, dims, dir, ::Val{0}) = nothing

# A composite's leaves may sit on different meshes, so `mesh(space(uₕ))`, the first leaf's,
# cannot difference the whole parent. The parents are checked here, then each leaf, with
# the matching leaf of every destination, goes through the scalar method's checks, which
# check the leaf grids and every direction of each leaf's own mesh (gpena/Bramble.jl#79).
# Only once every leaf has passed is the first one written, so a call that throws leaves
# every destination as it was (gpena/Bramble.jl#1430).
@inline function _gradient_componentwise!(dest, uₕ, dir, family::Symbol, op::String)
    outs = dest isa VectorElement ? (dest,) : dest
    D = dim(mesh(space(uₕ)))
    length(outs) == D || _throw_field_arity(length(outs), D, op)
    _check_dest_distinct(outs, op)
    _check_dest_grid(dest, uₕ)
    _check_dest_alias(dest, (uₕ,))
    us, vss = components(uₕ), map(components, outs)
    all(vs -> length(vs) == length(us), vss) || _throw_grid_mismatch_error(
        length(parent(first(outs))), _grid_dims(first(outs)), length(parent(uₕ)), _grid_dims(uₕ)
    )
    map(us, vss...) do u, vs...
        _check_gradient(dest isa VectorElement ? first(vs) : vs, u, dir, family, op)
    end
    map(us, vss...) do u, vs...
        _gradient_unchecked!(dest isa VectorElement ? first(vs) : vs, u, dir)
    end
    return dest
end

"""
    divcₕ(uₕ) -> VectorElement
    divcₕ!(vₕ::VectorElement, uₕ) -> vₕ

Returns the centered discrete divergence of the vector field `uₕ`:

```math
\\textrm{div}_{c,h}(\\textrm{u}_h)(I) = \\sum_{d=1}^{D} \\textrm{Dc}_{x_d}(\\textrm{u}_{h,d})(I)
```

`uₕ` is spelled as for [`divₕ`](@ref): an `NTuple{D, VectorElement}`, or a grid function of a
[`CompositeGridSpace`](@ref) with one leaf per spatial dimension (in 1D, a scalar grid
function), its components on one mesh. Each centered difference is zero on the first and
last slice of its direction.

For fields vanishing on the boundary it is minus the adjoint of [`∇cₕ`](@ref),
``(\\textrm{div}_{c,h} \\textrm{F}, \\textrm{u})_h = -\\sum_d (\\textrm{F}_d,
\\textrm{Dc}_{x_d} \\textrm{u})_h``, on any mesh.

`divcₕ!` writes into `vₕ`, which must not be one of the components, and allocates nothing.

`∇cₕ ⋅ uₕ == divcₕ(uₕ)`.

See also: [`divₕ`](@ref), [`curlcₕ`](@ref), [`εcₕ`](@ref)
"""
function divcₕ(uₕ)
    _check_host_only(first(_field_components(uₕ)), :centered, "divcₕ")
    return divcₕ!(_field_similar(_field_components(uₕ)), uₕ)
end

@doc (@doc divcₕ)
function divcₕ!(vₕ::VectorElement, uₕ)
    _check_host_only(vₕ, :centered, "divcₕ!")
    return _divergence_entry!(vₕ, uₕ, Centered(), "divcₕ!")
end

"""
    curlcₕ(uₕ) -> VectorElement or NTuple{3, VectorElement}
    curlcₕ!(vₕ, uₕ) -> vₕ

Returns the centered discrete curl of the vector field `uₕ`. In 2D it is the scalar

```math
\\textrm{curl}_{c,h}(\\textrm{u}_h) =
    \\textrm{Dc}_{x}(\\textrm{u}_{h,2}) - \\textrm{Dc}_{y}(\\textrm{u}_{h,1})
```

and in 3D the three-component field
``(\\partial_y u_3 - \\partial_z u_2,\\; \\partial_z u_1 - \\partial_x u_3,\\;
\\partial_x u_2 - \\partial_y u_1)``, each derivative a centered difference. There is no 1D
curl, and asking for one is an `ArgumentError`.

`curlcₕ!` takes a destination -- a grid function in 2D, a 3-tuple of them in 3D -- and
allocates nothing. No destination may alias a component of `uₕ` or another destination.

`∇cₕ × uₕ == curlcₕ(uₕ)`.

See also: [`curlₕ`](@ref), [`divcₕ`](@ref), [`∇cₕ`](@ref)
"""
function curlcₕ(uₕ)
    _check_host_only(first(_field_components(uₕ)), :centered, "curlcₕ")
    return _curl(uₕ, Centered(), "curlcₕ")
end

@doc (@doc curlcₕ)
function curlcₕ!(vₕ, uₕ)
    _check_host_only(vₕ, :centered, "curlcₕ!")
    _check_dest_grid(vₕ, first(_field_components(uₕ)))
    _check_dest_alias(vₕ, _field_components(uₕ))
    return _curl!(vₕ, uₕ, Centered(), "curlcₕ!")
end

"""
    εcₕ(uₕ) -> NTuple{D, NTuple{D, VectorElement}}
    εcₕ!(dest::NTuple{D, NTuple{D, VectorElement}}, uₕ) -> dest

Returns the centered discrete strain tensor of the vector field `uₕ`, entry by entry

```math
\\varepsilon^{ii}_{c,h}(\\textrm{u}_h) = \\textrm{Dc}_{x_i}(\\textrm{u}_{h,i}), \\qquad
\\varepsilon^{ij}_{c,h}(\\textrm{u}_h) = \\tfrac{1}{2}\\left(
    \\textrm{Dc}_{x_j}(\\textrm{u}_{h,i}) + \\textrm{Dc}_{x_i}(\\textrm{u}_{h,j})\\right),
    \\quad i \\neq j.
```

Every centered difference sits on the grid point itself, so unlike [`εₕ`](@ref) no average
relocates the shear terms. `uₕ` is spelled as for [`divcₕ`](@ref). The result is symmetric
by construction: `dest[i][j]` and `dest[j][i]` hold the same values.

`εcₕ!` writes into a preallocated `D`-by-`D` nested tuple and allocates nothing.
No destination may alias a component of `uₕ` or another destination.

See also: [`εₕ`](@ref), [`∇cₕ`](@ref), [`divcₕ`](@ref)
"""
function εcₕ(uₕ)
    comps = _field_components(uₕ)
    _check_host_only(first(comps), :centered, "εcₕ")
    D = dim(mesh(_field_space(uₕ)))
    _check_field_arity(comps, Val(D), "εcₕ")
    _check_field_grid(comps)
    return εcₕ!(_strain_alloc(comps, Val(D)), uₕ)
end

@doc (@doc εcₕ)
function εcₕ!(dest::NTuple{D, NTuple{D, VectorElement}}, uₕ) where {D}
    _check_host_only(dest[1], :centered, "εcₕ!")
    return _strain_entry!(dest, uₕ, Centered(), "εcₕ!")
end

# The pair `_strain_rows!` runs for `εcₕ!` and `ε̽ₕ!`, with `dir` `Centered()` or
# `CrossWeighted()`: both differences are co-located, so the strain is the symmetric part of
# the gradient as is. `ε_ij`, `i != j`: `D_j(u_i)` into `dest[i][j]`, `D_i(u_j)` into
# `dest[j][i]`, then their mean into both, so the two entries are equal bit for bit.
@inline function _strain_pair!(
        pol, dest, comps, Ωₕ, dims, dir::Union{Centered, CrossWeighted}, ::Val{i}, ::Val{j}
) where {i, j}
    dij, dji = dest[i][j], dest[j][i]
    _difference_engine!(pol, parent(dij), parent(comps[i]), spacings(Ωₕ(j)), dims, dir, Val(j))
    _difference_engine!(pol, parent(dji), parent(comps[j]), spacings(Ωₕ(i)), dims, dir, Val(i))
    dij .= (dij .+ dji) ./ 2
    dji .= dij
    return nothing
end

# --- Tilde vector calculus and the forward strain ------------------- #
#
# `D̃` is a forward difference over the averaged spacing, not over the forward spacing: the
# direction `Star()`, whose traversal is `Forward()`'s. `_accumulate_one!` runs its
# difference band, and `diṽₕ`/`curl̃ₕ` go through `_divergence!`/`_curl!` unchanged.
#
# As for the centered family, there is no device kernel yet, and each entry point checks
# locality before any scalar indexing.

"""
    ∇̃ₕ(uₕ::VectorElement) -> VectorElement or NTuple{D, VectorElement}

Returns the tilde discrete gradient of the grid function `uₕ`, one tilde forward
difference per direction:

```math
\\tilde{\\nabla}_h(\\textrm{u}_h) = \\left(\\tilde{\\textrm{D}}_{x_1}(\\textrm{u}_h),
    \\ldots, \\tilde{\\textrm{D}}_{x_D}(\\textrm{u}_h)\\right), \\qquad
\\tilde{\\textrm{D}}_{x_d}(\\textrm{u}_h)(i) = \\frac{u_{i+1} - u_i}{(h_i + h_{i+1})/2}.
```

The same function as [`D̃ₕ`](@ref), under the name the tilde vector calculus family shares.
In 1D it returns the bare grid function, above a `D`-tuple. Each difference is truncated to
zero on the last slice of its direction.

[`∇̃ₕ!`](@ref) writes into a destination instead, and allocates nothing.

See also: [`diṽₕ`](@ref), [`curl̃ₕ`](@ref), [`∇ₕ`](@ref)
"""
const ∇̃ₕ = D̃ₕ

"""
    ∇̃ₕ!(dest, uₕ::VectorElement) -> dest

The in-place form of [`∇̃ₕ`](@ref): the tilde gradient of `uₕ`, written into `dest` -- a
grid function in 1D, a `D`-tuple of them above, the shape `∇̃ₕ` returns.

A composite `uₕ` is differenced one leaf at a time, each leaf on its own mesh, as `∇̃ₕ`
does. Allocates nothing. No destination may alias `uₕ` or another destination.
"""
function ∇̃ₕ!(dest, uₕ::VectorElement)
    _check_gradient(dest, uₕ, Star(), :star, "∇̃ₕ!")
    _gradient_unchecked!(dest, uₕ, Star())
    return dest
end

∇̃ₕ!(dest, uₕ::VectorElement{<:CompositeGridSpace}) = _gradient_componentwise!(
    dest, uₕ, Star(), :star, "∇̃ₕ!")

"""
    diṽₕ(uₕ) -> VectorElement
    diṽₕ!(vₕ::VectorElement, uₕ) -> vₕ

Returns the tilde discrete divergence of the vector field `uₕ`:

```math
\\tilde{\\textrm{div}}_h(\\textrm{u}_h)(I) =
    \\sum_{d=1}^{D} \\tilde{\\textrm{D}}_{x_d}(\\textrm{u}_{h,d})(I)
```

`uₕ` is spelled as for [`divₕ`](@ref): an `NTuple{D, VectorElement}`, or a grid function of a
[`CompositeGridSpace`](@ref) with one leaf per spatial dimension (in 1D, a scalar grid
function), its components on one mesh. Each tilde difference is zero on the last slice of
its direction.

For fields vanishing on the boundary it pairs with the backward difference by summation by
parts, ``(\\tilde{\\textrm{div}}_h \\textrm{F}, \\textrm{v})_h =
-\\sum_d (\\textrm{F}_d, \\textrm{D}_{-,x_d} \\textrm{v})_{+,d}``.

`diṽₕ!` writes into `vₕ`, which must not be one of the components, and allocates nothing.

`∇̃ₕ ⋅ uₕ == diṽₕ(uₕ)`.

See also: [`divₕ`](@ref), [`curl̃ₕ`](@ref), [`∇̃ₕ`](@ref)
"""
function diṽₕ(uₕ)
    _check_host_only(first(_field_components(uₕ)), :star, "diṽₕ")
    return diṽₕ!(_field_similar(_field_components(uₕ)), uₕ)
end

@doc (@doc diṽₕ)
function diṽₕ!(vₕ::VectorElement, uₕ)
    _check_host_only(vₕ, :star, "diṽₕ!")
    return _divergence_entry!(vₕ, uₕ, Star(), "diṽₕ!")
end

"""
    curl̃ₕ(uₕ) -> VectorElement or NTuple{3, VectorElement}
    curl̃ₕ!(vₕ, uₕ) -> vₕ

Returns the tilde discrete curl of the vector field `uₕ`. In 2D it is the scalar

```math
\\tilde{\\textrm{curl}}_h(\\textrm{u}_h) =
    \\tilde{\\textrm{D}}_{x}(\\textrm{u}_{h,2}) -
    \\tilde{\\textrm{D}}_{y}(\\textrm{u}_{h,1})
```

and in 3D the three-component field
``(\\partial_y u_3 - \\partial_z u_2,\\; \\partial_z u_1 - \\partial_x u_3,\\;
\\partial_x u_2 - \\partial_y u_1)``, each derivative a tilde forward difference. There is
no 1D curl, and asking for one is an `ArgumentError`.

`curl̃ₕ!` takes a destination -- a grid function in 2D, a 3-tuple of them in 3D -- and
allocates nothing. No destination may alias a component of `uₕ` or another destination.

`∇̃ₕ × uₕ == curl̃ₕ(uₕ)`.

See also: [`curlₕ`](@ref), [`diṽₕ`](@ref), [`∇̃ₕ`](@ref)
"""
function curl̃ₕ(uₕ)
    _check_host_only(first(_field_components(uₕ)), :star, "curl̃ₕ")
    return _curl(uₕ, Star(), "curl̃ₕ")
end

@doc (@doc curl̃ₕ)
function curl̃ₕ!(vₕ, uₕ)
    _check_host_only(vₕ, :star, "curl̃ₕ!")
    _check_dest_grid(vₕ, first(_field_components(uₕ)))
    _check_dest_alias(vₕ, _field_components(uₕ))
    return _curl!(vₕ, uₕ, Star(), "curl̃ₕ!")
end

# The forward average, in place: `out[I] = (out[I] + out[I + eᵢ]) / 2` along `DIM`, zero on
# the last slice, the mirror of `_avg_backward_inplace!` (`vector_calculus.jl`). Traversed in forward order,
# so `out[I + eᵢ]` still holds its pre-averaged value when `I` is visited, and the last
# slice is zeroed only after the interior pass has read it. Not `@simd`, for the same
# carried-dependency reason.
@inline function _avg_forward_inplace!(
        out::AbstractVector, dims::NTuple{D, Int}, ::Val{DIM}, nbands::Int, b::Int
) where {D, DIM}
    li = LinearIndices(dims)
    step = _stencil_step(Val(DIM), Val(D))
    interior, boundary = _stencil_ranges(axes(li), Val(DIM), Forward())
    A = _inplace_band_axis(Val(DIM), Val(D))
    band = _band_range(axes(li, A), nbands, b)
    interior, boundary = _slab_on_axis(interior, band, Val(A)), _slab_on_axis(boundary, band, Val(A))

    @inbounds for I in CartesianIndices(interior)
        idx = li[I]
        out[idx] = (out[idx] + out[li[I + step]]) / 2
    end

    @inbounds for I in CartesianIndices(boundary)
        out[li[I]] = zero(eltype(out))
    end
    return nothing
end

# `ε_ij = (M₊ᵢ(D₊ⱼ(uᵢ)) + M₊ⱼ(D₊ᵢ(uⱼ))) / 2`, `i != j`: each half written into its own slot
# and averaged in place, then their mean copied into both, so the entries are equal bit for bit.
@inline function _strain_pair!(pol, dest, comps, Ωₕ, dims, ::Forward, ::Val{i}, ::Val{j}) where {i, j}
    dij, dji = dest[i][j], dest[j][i]
    _difference_engine!(
        pol, parent(dij), parent(comps[i]), forward_spacings_for_derivative(Ωₕ(j)), dims, Forward(), Val(j)
    )
    _run_bands!(pol, _avg_forward_inplace!, parent(dij), dims, Val(i))
    _difference_engine!(
        pol, parent(dji), parent(comps[j]), forward_spacings_for_derivative(Ωₕ(i)), dims, Forward(), Val(i)
    )
    _run_bands!(pol, _avg_forward_inplace!, parent(dji), dims, Val(j))
    dij .= (dij .+ dji) ./ 2
    dji .= dij
    return nothing
end

"""
    ε₊ₕ(uₕ) -> NTuple{D, NTuple{D, VectorElement}}
    ε₊ₕ!(dest::NTuple{D, NTuple{D, VectorElement}}, uₕ) -> dest

Returns the forward discrete strain tensor of the vector field `uₕ`, the forward twin of
[`εₕ`](@ref), entry by entry

```math
\\varepsilon^{ii}_{+,h}(\\textrm{u}_h) = \\textrm{D}_{+,x_i}(\\textrm{u}_{h,i}), \\qquad
\\varepsilon^{ij}_{+,h}(\\textrm{u}_h) = \\tfrac{1}{2}\\left(
    \\textrm{M}_{+,x_i}\\big(\\textrm{D}_{+,x_j}(\\textrm{u}_{h,i})\\big) +
    \\textrm{M}_{+,x_j}\\big(\\textrm{D}_{+,x_i}(\\textrm{u}_{h,j})\\big)\\right), \\quad i \\neq j.
```

`uₕ` is spelled as for [`divₕ`](@ref). Every difference and average is truncated to zero on
the last slice of its direction. The result is symmetric by construction: `dest[i][j]` and
`dest[j][i]` hold the same values.

`ε₊ₕ!` writes into a preallocated `D`-by-`D` nested tuple and allocates nothing.
No destination may alias a component of `uₕ` or another destination.

See also: [`εₕ`](@ref), [`∇₊ₕ`](@ref), [`div₊ₕ`](@ref)
"""
function ε₊ₕ(uₕ)
    comps = _field_components(uₕ)
    _check_host_only(first(comps), :star, "ε₊ₕ")
    D = dim(mesh(_field_space(uₕ)))
    _check_field_arity(comps, Val(D), "ε₊ₕ")
    _check_field_grid(comps)
    return ε₊ₕ!(_strain_alloc(comps, Val(D)), uₕ)
end

@doc (@doc ε₊ₕ)
function ε₊ₕ!(dest::NTuple{D, NTuple{D, VectorElement}}, uₕ) where {D}
    _check_host_only(dest[1], :star, "ε₊ₕ!")
    return _strain_entry!(dest, uₕ, Forward(), "ε₊ₕ!")
end

# --- Cross-weighted vector calculus --------------------------------- #
#
# The cross-weighted family goes through the centered family's machinery with
# `CrossWeighted()` as the direction. `_accumulate_one!` runs its difference band, end
# slices included, so `div̽ₕ`/`curl̽ₕ` reach `_divergence!`/`_curl!` unchanged, and
# `∇̽ₕ!`/`ε̽ₕ!` share `∇cₕ!`'s and `εcₕ!`'s traversals. Every cross-weighted difference sits
# on the grid point itself, so, as for the centered family, nothing is averaged. Unlike it,
# nothing is truncated either. Each end slice takes the one-sided difference its near side
# still defines, exactly as `D̽ₓ` does. The device story is the centered family's too, with no
# kernel yet and the same named error before any scalar indexing.

"""
    ∇̽ₕ(uₕ::VectorElement) -> VectorElement or NTuple{D, VectorElement}

Returns the cross-weighted discrete gradient of the grid function `uₕ`, one cross-weighted
centered difference per direction:

```math
\\overset{\\times}{\\nabla}_h(\\textrm{u}_h) = \\left(
    \\overset{\\times}{\\textrm{D}}_{x_1}(\\textrm{u}_h), \\ldots,
    \\overset{\\times}{\\textrm{D}}_{x_D}(\\textrm{u}_h)\\right), \\qquad
\\overset{\\times}{\\textrm{D}}_{x_d}(\\textrm{u}_h)(i) =
    \\frac{h_i}{h_i + h_{i+1}}\\, \\textrm{D}_{-}\\textrm{u}_h(x_{i+1}) +
    \\frac{h_{i+1}}{h_i + h_{i+1}}\\, \\textrm{D}_{-}\\textrm{u}_h(x_i).
```

The same function as [`D̽ₕ`](@ref), under the `∇` notation the other vectorial gradients
share. The stem that takes the direction is [`D̽`](@ref). In 1D it returns the bare grid function,
above a `D`-tuple. The first and last point along each direction have no truncated-boundary
convention of their own and fall back to the one-sided difference the near side still
defines, unlike [`∇cₕ`](@ref).

See also: [`D̽ₓ`](@ref), [`∇ₕ`](@ref), [`∇₊ₕ`](@ref)
"""
const ∇̽ₕ = D̽ₕ

"""
    ∇̽ₕ!(dest, uₕ::VectorElement) -> dest

The in-place form of [`∇̽ₕ`](@ref): the cross-weighted gradient of `uₕ`, written into
`dest` -- a grid function in 1D, a `D`-tuple of them above, the shape `∇̽ₕ` returns.

A composite `uₕ` is differenced one leaf at a time, each leaf on its own mesh, as `∇̽ₕ`
does. Allocates nothing. No destination may alias `uₕ` or another destination.
"""
function ∇̽ₕ!(dest, uₕ::VectorElement)
    _check_gradient(dest, uₕ, CrossWeighted(), :centered, "∇̽ₕ!")
    _gradient_unchecked!(dest, uₕ, CrossWeighted())
    return dest
end

function ∇̽ₕ!(dest, uₕ::VectorElement{<:CompositeGridSpace})
    _gradient_componentwise!(
        dest, uₕ, CrossWeighted(), :centered, "∇̽ₕ!")
end

"""
    div̽ₕ(uₕ) -> VectorElement
    div̽ₕ!(vₕ::VectorElement, uₕ) -> vₕ

Returns the cross-weighted discrete divergence of the vector field `uₕ`:

```math
\\overset{\\times}{\\textrm{div}}_h(\\textrm{u}_h)(I) =
    \\sum_{d=1}^{D} \\overset{\\times}{\\textrm{D}}_{x_d}(\\textrm{u}_{h,d})(I)
```

`uₕ` is spelled as for [`divₕ`](@ref): an `NTuple{D, VectorElement}`, or a grid function of a
[`CompositeGridSpace`](@ref) with one leaf per spatial dimension (in 1D, a scalar grid
function), its components on one mesh. Each cross-weighted difference is second order on a
non-uniform grid and is not truncated: on the first and last slice of its direction it is
the one-sided difference the near side still defines, as for [`D̽ₓ`](@ref).

`div̽ₕ!` writes into `vₕ`, which must not be one of the components, and allocates nothing.

`∇̽ₕ ⋅ uₕ == div̽ₕ(uₕ)`.

See also: [`divcₕ`](@ref), [`curl̽ₕ`](@ref), [`ε̽ₕ`](@ref), [`∇̽ₕ`](@ref)
"""
function div̽ₕ(uₕ)
    _check_host_only(first(_field_components(uₕ)), :centered, "div̽ₕ")
    return div̽ₕ!(_field_similar(_field_components(uₕ)), uₕ)
end

@doc (@doc div̽ₕ)
function div̽ₕ!(vₕ::VectorElement, uₕ)
    _check_host_only(vₕ, :centered, "div̽ₕ!")
    return _divergence_entry!(vₕ, uₕ, CrossWeighted(), "div̽ₕ!")
end

"""
    curl̽ₕ(uₕ) -> VectorElement or NTuple{3, VectorElement}
    curl̽ₕ!(vₕ, uₕ) -> vₕ

Returns the cross-weighted discrete curl of the vector field `uₕ`. In 2D it is the scalar

```math
\\overset{\\times}{\\textrm{curl}}_h(\\textrm{u}_h) =
    \\overset{\\times}{\\textrm{D}}_{x}(\\textrm{u}_{h,2}) -
    \\overset{\\times}{\\textrm{D}}_{y}(\\textrm{u}_{h,1})
```

and in 3D the three-component field
``(\\partial_y u_3 - \\partial_z u_2,\\; \\partial_z u_1 - \\partial_x u_3,\\;
\\partial_x u_2 - \\partial_y u_1)``, each derivative a cross-weighted centered difference.
There is no 1D curl, and asking for one is an `ArgumentError`.

`curl̽ₕ!` takes a destination -- a grid function in 2D, a 3-tuple of them in 3D -- and
allocates nothing. No destination may alias a component of `uₕ` or another destination.

`∇̽ₕ × uₕ == curl̽ₕ(uₕ)`.

See also: [`curlcₕ`](@ref), [`div̽ₕ`](@ref), [`∇̽ₕ`](@ref)
"""
function curl̽ₕ(uₕ)
    _check_host_only(first(_field_components(uₕ)), :centered, "curl̽ₕ")
    return _curl(uₕ, CrossWeighted(), "curl̽ₕ")
end

@doc (@doc curl̽ₕ)
function curl̽ₕ!(vₕ, uₕ)
    _check_host_only(vₕ, :centered, "curl̽ₕ!")
    _check_dest_grid(vₕ, first(_field_components(uₕ)))
    _check_dest_alias(vₕ, _field_components(uₕ))
    return _curl!(vₕ, uₕ, CrossWeighted(), "curl̽ₕ!")
end

"""
    ε̽ₕ(uₕ) -> NTuple{D, NTuple{D, VectorElement}}
    ε̽ₕ!(dest::NTuple{D, NTuple{D, VectorElement}}, uₕ) -> dest

Returns the cross-weighted discrete strain tensor of the vector field `uₕ`, entry by entry

```math
\\overset{\\times}{\\varepsilon}^{ii}_h(\\textrm{u}_h) =
    \\overset{\\times}{\\textrm{D}}_{x_i}(\\textrm{u}_{h,i}), \\qquad
\\overset{\\times}{\\varepsilon}^{ij}_h(\\textrm{u}_h) = \\tfrac{1}{2}\\left(
    \\overset{\\times}{\\textrm{D}}_{x_j}(\\textrm{u}_{h,i}) +
    \\overset{\\times}{\\textrm{D}}_{x_i}(\\textrm{u}_{h,j})\\right), \\quad i \\neq j.
```

Every cross-weighted difference sits on the grid point itself, so, as for [`εcₕ`](@ref), no
average relocates the shear terms. `uₕ` is spelled as for [`div̽ₕ`](@ref). The result is
symmetric by construction: `dest[i][j]` and `dest[j][i]` hold the same values.

`ε̽ₕ!` writes into a preallocated `D`-by-`D` nested tuple and allocates nothing.
No destination may alias a component of `uₕ` or another destination.

See also: [`εcₕ`](@ref), [`∇̽ₕ`](@ref), [`div̽ₕ`](@ref)
"""
function ε̽ₕ(uₕ)
    comps = _field_components(uₕ)
    _check_host_only(first(comps), :centered, "ε̽ₕ")
    D = dim(mesh(_field_space(uₕ)))
    _check_field_arity(comps, Val(D), "ε̽ₕ")
    _check_field_grid(comps)
    return ε̽ₕ!(_strain_alloc(comps, Val(D)), uₕ)
end

@doc (@doc ε̽ₕ)
function ε̽ₕ!(dest::NTuple{D, NTuple{D, VectorElement}}, uₕ) where {D}
    _check_host_only(dest[1], :centered, "ε̽ₕ!")
    return _strain_entry!(dest, uₕ, CrossWeighted(), "ε̽ₕ!")
end

# --- ⋅ and × contract a gradient alias to its divergence/curl ------- #
#
# `uₕ` is narrowed to `_DivCurlOperand`: an `NTuple{D, VectorElement}` or a composite
# `VectorElement`, both handled by `_field_components`. An untyped second argument is
# ambiguous with ChainRulesCore's `dot(::Any, ::NoTangent)`/`dot(::Any, ::ZeroTangent)`/
# `dot(::Any, ::NotImplemented)` (and the `×` counterparts) once BrambleChainRulesCoreExt is
# loaded, since neither method is more specific than the other on the second argument;
# narrowing to a type disjoint from those ChainRulesCore singletons resolves the ambiguity
# without changing what `∇ₕ ⋅ u` computes.
#
# The form-side case -- `uₕ` a `LazyOp` trial/test-function expression -- gets its own methods
# below.
const _DivCurlOperand = Union{Tuple{Vararg{VectorElement}}, VectorElement}

@inline dot(::typeof(∇ₕ), uₕ::_DivCurlOperand) = divₕ(uₕ)
@inline ×(::typeof(∇ₕ), uₕ::_DivCurlOperand) = curlₕ(uₕ)

@inline dot(::typeof(∇₊ₕ), uₕ::_DivCurlOperand) = div₊ₕ(uₕ)
@inline ×(::typeof(∇₊ₕ), uₕ::_DivCurlOperand) = curl₊ₕ(uₕ)

@inline dot(::typeof(∇cₕ), uₕ::_DivCurlOperand) = divcₕ(uₕ)
@inline ×(::typeof(∇cₕ), uₕ::_DivCurlOperand) = curlcₕ(uₕ)

@inline dot(::typeof(∇̃ₕ), uₕ::_DivCurlOperand) = diṽₕ(uₕ)
@inline ×(::typeof(∇̃ₕ), uₕ::_DivCurlOperand) = curl̃ₕ(uₕ)

@inline dot(::typeof(∇̽ₕ), uₕ::_DivCurlOperand) = div̽ₕ(uₕ)
@inline ×(::typeof(∇̽ₕ), uₕ::_DivCurlOperand) = curl̽ₕ(uₕ)

# --- ⋅ and × over a form-side trial/test function ------------------ #
#
# Only `∇ₕ ⋅ u`, `∇cₕ ⋅ u` and `∇̽ₕ ⋅ u` contract over a symbolic `u`: `divₕ`, `divcₕ` and
# `div̽ₕ` have `LazyOp` methods (src/operators/vector_calculus_forms.jl). No curl and neither `div₊ₕ`
# nor `diṽₕ` has one, so the other seven throw an `ArgumentError` naming the missing
# operator here, at `form`, instead of a `MethodError` on internal types at `assemble`.
# `LazyOp` (ast/ast.jl) is included before this file, the AST core preceding
# src/operators/difference.jl, so these methods sit beside their `_DivCurlOperand`-typed
# numeric-`uₕ` siblings above.
@noinline function _no_symbolic_contraction(expr::String, op::String)
    throw(
        ArgumentError(
        "$expr inside a form needs a symbolic $op, which does not exist: only `∇ₕ ⋅ u`, " *
        "`∇cₕ ⋅ u` and `∇̽ₕ ⋅ u` contract over a trial or test function"
    ),
    )
end

@inline dot(::typeof(∇ₕ), uₕ::LazyOp) = divₕ(uₕ)
×(::typeof(∇ₕ), ::LazyOp) = _no_symbolic_contraction("`∇ₕ × u`", "`curlₕ`")

dot(::typeof(∇₊ₕ), ::LazyOp) = _no_symbolic_contraction("`∇₊ₕ ⋅ u`", "`div₊ₕ`")
×(::typeof(∇₊ₕ), ::LazyOp) = _no_symbolic_contraction("`∇₊ₕ × u`", "`curl₊ₕ`")

@inline dot(::typeof(∇cₕ), uₕ::LazyOp) = divcₕ(uₕ)
×(::typeof(∇cₕ), ::LazyOp) = _no_symbolic_contraction("`∇cₕ × u`", "`curlcₕ`")

dot(::typeof(∇̃ₕ), ::LazyOp) = _no_symbolic_contraction("`∇̃ₕ ⋅ u`", "`diṽₕ`")
×(::typeof(∇̃ₕ), ::LazyOp) = _no_symbolic_contraction("`∇̃ₕ × u`", "`curl̃ₕ`")

@inline dot(::typeof(∇̽ₕ), uₕ::LazyOp) = div̽ₕ(uₕ)
×(::typeof(∇̽ₕ), ::LazyOp) = _no_symbolic_contraction("`∇̽ₕ × u`", "`curl̽ₕ`")
