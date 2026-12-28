# vector_calculus.jl
# The higher-level discrete vector calculus operators: divergence, curl and the Laplacian.
# Each is a contraction of the directional differences `operators/difference.jl` already
# provides.
#
# Three things are deliberate here.
#
# `divₕ`/`curlₕ` are backward and `div₊ₕ`/`curl₊ₕ` forward, as `∇ₕ`/`∇₊ₕ` are; `Δₕ` composes
# the two.
#
# Each operator accumulates into its destination in one traversal per direction rather than
# composing the public aliases, which would need a temporary per direction. That is what lets
# every `!` form allocate nothing without a caller-supplied scratch buffer.
#
# The vector field is an `NTuple{D, VectorElement}` -- what `∇ₕ` returns -- or a composite
# grid function with `D` leaves. Both spellings reach the same kernels. Either way the
# components must be grid functions of one mesh, which every entry point checks.
#
# This file holds the device dispatch, the accumulating engines, the field accessors and the base
# families: divergence, curl, Laplacian and the backward strain tensor. The centered, tilde and
# cross-weighted variants and the `⋅`/`×` contractions are in `operators/vector_calculus_variants.jl`.

# --- Device dispatch for the fused vector-calculus kernels ---------------------------------------------------- #
#
# On the host the operators below add each direction into their destination with
# `_difference_band!` and the writer `_AddScaled` (operators/difference_engine.jl), which
# scalar-indexes it. On a device destination every entry point launches one fused
# `KernelAbstractions` kernel instead (`ext/BrambleKernelAbstractionsExt.jl`); without the
# extension the launcher throws a named error.
"""
    _launch_fused_divergence!(out, comps::Tuple, hs::Tuple, dims::Tuple, dir::GridDirection) -> Nothing

Fills `out` with the discrete divergence of the `D`-component vector field `comps`
(`divₕ`/`div₊ₕ`'s `Backward`/`Forward` forms), one fused device kernel reading every
component once per grid point, filled by `ext/BrambleKernelAbstractionsExt.jl`.
"""
_launch_fused_divergence!(out, comps, hs, dims, dir) = _throw_no_device_kernel(:vector_calculus, "divₕ!/div₊ₕ!")

"""
    _launch_fused_curl2d!(out, u1, u2, h1, h2, dims::Tuple, dir::GridDirection) -> Nothing

Fills `out` with the 2D scalar curl `D_{dir,x}(u2) - D_{dir,y}(u1)`, one fused device
kernel, filled by `ext/BrambleKernelAbstractionsExt.jl`.
"""
_launch_fused_curl2d!(out, u1, u2, h1, h2, dims, dir) = _throw_no_device_kernel(:vector_calculus, "curlₕ!/curl₊ₕ!")

"""
    _launch_fused_curl3d!(out1, out2, out3, u1, u2, u3, h1, h2, h3, dims::Tuple, dir::GridDirection) -> Nothing

Fills the three components of the 3D curl, one fused device kernel reading `u1`, `u2` and
`u3` once per grid point, filled by `ext/BrambleKernelAbstractionsExt.jl`.
"""
function _launch_fused_curl3d!(out1, out2, out3, u1, u2, u3, h1, h2, h3, dims, dir)
    _throw_no_device_kernel(:vector_calculus, "curlₕ!/curl₊ₕ!")
end

"""
    _launch_fused_laplacian!(out, u, hbs::Tuple, hss::Tuple, dims::Tuple) -> Nothing

Fills `out` with the conservative discrete Laplacian of `u`, one fused device kernel
summing every direction's flux difference per grid point, filled by
`ext/BrambleKernelAbstractionsExt.jl`.
"""
_launch_fused_laplacian!(out, u, hbs, hss, dims) = _throw_no_device_kernel(:vector_calculus, "Δₕ!")

"""
    _launch_fused_strain_offdiag!(out, ui, uj, hi, hj, dims::Tuple, dim_i::Val, dim_j::Val) -> Nothing

Fills `out` with the off-diagonal strain tensor entry
`(M₋ᵢ(D₋ⱼ(uᵢ)) + M₋ⱼ(D₋ᵢ(uⱼ))) / 2`, one fused device kernel composing the difference and
the average in a single pass rather than two, filled by
`ext/BrambleKernelAbstractionsExt.jl`.
"""
function _launch_fused_strain_offdiag!(out, ui, uj, hi, hj, dims, dim_i, dim_j)
    _throw_no_device_kernel(
        :vector_calculus, "εₕ!"
    )
end

# --- The accumulating engines ------------------------------------------------------- #
#
# `_difference_engine!` (operators/difference_engine.jl) *writes* its result, one direction at a
# time. A divergence and a curl sum several directions into one array, so they add
# instead, and each band zeroes its slab of the destination once, not per direction. The
# adding engine is the difference band itself, `_difference_band!` with the writer
# `_AddScaled(s)`: each term is exactly the value the difference writes, and the boundary
# slices, where every family but `CrossWeighted` reads zero, receive nothing
# (`_writes_boundary`). The Laplacian below is fused and keeps an engine of its own.
#
# One direction of the conservative Laplacian, fused: `D̃(D₋(u))` without the intermediate
# grid function. Reading the composition off the two engines rather than re-deriving it is
# what keeps the boundary conventions identical -- `D₋` is zero on the first slice, so the
# term it would contribute is simply absent there, and `D̃` is zero on the last, so nothing
# is written on it at all.
@inline function _accumulate_laplacian!(
        out, u, hb::HB, hs::HS, dims::NTuple{D, Int}, ::Val{DIM}
) where {HB, HS, D, DIM}
    li = LinearIndices(dims)
    step = _stencil_step(Val(DIM), Val(D))
    interior, _ = _stencil_ranges(axes(li), Val(DIM), Forward())

    @inbounds @simd for I in CartesianIndices(interior)
        idx, fwd = li[I], li[I + step]
        i = I[DIM]
        forward_flux = (u[fwd] - u[idx]) / _get_h_val(hb, i + 1)
        backward_flux = i == 1 ? zero(forward_flux) :
                        (u[idx] - u[li[I - step]]) / _get_h_val(hb, i)
        out[idx] += (forward_flux - backward_flux) / _get_h_val(hs, i)
    end
    return nothing
end

# --- The vector field, however it is spelled ---------------------------------------- #

@inline _field_components(uₕ::NTuple{D, VectorElement}) where {D} = uₕ

# `components` already answers for both kinds of grid function: the leaves of a composite,
# and the one-tuple of a scalar one -- which is the 1D case, where `∇ₕ` returns the bare
# element rather than a 1-tuple.
@inline _field_components(uₕ::VectorElement) = components(uₕ)

@inline _field_space(uₕ) = space(first(_field_components(uₕ)))

# The output of an allocating form: a grid function on the first component's space whose
# element type promotes the components' own, so a Float32 component beside a Float64 one,
# or a Dual beside a Float64, gives the wider type. It is not promoted against the space's
# type: like `similar(::VectorElement)`, an all-Float32 field on a Float64 mesh stays
# Float32. `promote_type` over a tuple constant-folds, so this infers.
@inline function _field_similar(comps::Tuple)
    T = promote_type(map(eltype, comps)...)
    v = similar(parent(first(comps)), T)
    return VectorElement(v, space(first(comps)))
end

@noinline function _throw_field_arity(got::Int, D::Int, op::String)
    throw(
        DimensionMismatch(
        "$op needs one component per spatial dimension: got $got components on a $(D)D mesh."
    ),
    )
end

@inline function _check_field_arity(comps, ::Val{D}, op::String) where {D}
    length(comps) == D || _throw_field_arity(length(comps), D, op)
    return nothing
end

# Every engine takes its shape and its spacings from the first component's mesh, so each
# other component must be a grid function of that mesh. Equal point counts are not enough:
# on another non-uniform mesh of the same shape the differences use the wrong spacings and
# the answer is silently wrong. The same mesh object, or one with the same points, as
# `_same_mesh_or_throw` (assembly/jacobian_pattern.jl) accepts. `===` decides the common
# case, and `host_points` does not copy on a host mesh, so the `!` forms allocate nothing.
@noinline function _throw_field_grid(k::Int, ck, c1)
    msg = if _grid_dims(ck) == _grid_dims(c1) && length(parent(ck)) == length(parent(c1))
        "component $k is on another mesh of the same shape: its points differ from " *
        "component 1's"
    else
        "component $k has $(length(parent(ck))) entries on a grid of $(_grid_dims(ck)) " *
        "points, component 1 has $(length(parent(c1))) entries on $(_grid_dims(c1)), and " *
        "the two must share the same mesh points"
    end
    throw(
        ArgumentError(
        "the components of a vector field must be grid functions of one mesh: " * msg
    ),
    )
end

@inline function _check_component_grid(c1, ck, k::Int)
    (_grid_dims(ck) == _grid_dims(c1) && length(parent(ck)) == length(parent(c1))) ||
        _throw_field_grid(k, ck, c1)
    Ω1, Ωk = mesh(space(c1)), mesh(space(ck))
    Ωk === Ω1 || host_points(Ωk) == host_points(Ω1) || _throw_field_grid(k, ck, c1)
    return nothing
end

# Recursion over the tuple rather than a loop, so a field whose components differ in type
# still checks each one with a concrete type.
@inline _check_field_grid(comps::Tuple) = _check_field_grid(first(comps), Base.tail(comps), 2)
@inline _check_field_grid(c1, ::Tuple{}, k::Int) = nothing
@inline function _check_field_grid(c1, rest::Tuple, k::Int)
    _check_component_grid(c1, first(rest), k)
    return _check_field_grid(c1, Base.tail(rest), k + 1)
end

# Every destination leaf must be a grid function of the source's grid:
# the engines index each one under `@inbounds` with the source's shape. Checked at each
# public entry point rather than in the shared engines, so host and device refuse alike and
# a destination is checked once, not once per direction. `uₕ` is the scalar source or the
# first field component; the tuple method walks a gradient, 3D curl or strain destination.
@inline _check_dest_grid(vₕ::VectorElement, uₕ::VectorElement) = _check_same_grid(vₕ, uₕ)
@inline function _check_dest_grid(vₕ::Tuple, uₕ::VectorElement)
    map(v -> _check_dest_grid(v, uₕ), vₕ)
    return nothing
end

# No destination leaf may share storage with a source component: every stencil reads a
# neighbour, so a leaf that is also a source would be read after it was overwritten.
# `_check_no_alias` uses `mightalias`, so a fresh view over a component's data is caught as
# well as the component itself. `comps` is the field's components, or `(uₕ,)` for a
# gradient; the tuple method walks a gradient, 3D curl or strain destination with `map`.
# Destination leaves may not alias each other either: `_check_dest_distinct` below, which names `op`.
@inline function _check_dest_alias(vₕ::VectorElement, comps::Tuple)
    map(c -> _check_no_alias(vₕ, c), comps)
    return nothing
end
@inline function _check_dest_alias(vₕ::Tuple, comps::Tuple)
    map(v -> _check_dest_alias(v, comps), vₕ)
    return nothing
end

# No two leaves of a gradient, 3D curl or strain destination may share storage: each leaf
# is written by its own pass, so with a shared leaf the last pass wins (a gradient), two
# components are summed into it (a 3D curl), or one half of a shear term is lost (a strain,
# whose `(i, j)` and `(j, i)` slots hold the two halves before they are averaged). Checked
# with `mightalias`, so a fresh view is caught while disjoint views of one parent (the
# leaves of `components(w)`) pass. The destination is flattened into its leaves and every
# pair compared by tuple recursion, so mixed leaf types stay concrete and nothing allocates.
@noinline function _throw_dest_dest_alias(op::String, i::Int, j::Int)
    throw(
        ArgumentError(
        "$op: destinations $i and $j share storage; each leaf of the destination must be " *
        "its own array",
    ),
    )
end

@inline _dest_leaves(vₕ::VectorElement) = (vₕ,)
@inline _dest_leaves(::Tuple{}) = ()
@inline _dest_leaves(t::Tuple) = (_dest_leaves(first(t))..., _dest_leaves(Base.tail(t))...)

@inline _check_leaf_against(a, ::Tuple{}, op::String, i::Int, j::Int) = nothing
@inline function _check_leaf_against(a, rest::Tuple, op::String, i::Int, j::Int)
    Base.mightalias(a, parent(first(rest))) && _throw_dest_dest_alias(op, i, j)
    return _check_leaf_against(a, Base.tail(rest), op, i, j + 1)
end

@inline _check_distinct_leaves(::Tuple{}, op::String, i::Int) = nothing
@inline function _check_distinct_leaves(t::Tuple, op::String, i::Int)
    rest = Base.tail(t)
    _check_leaf_against(parent(first(t)), rest, op, i, i + 1)
    return _check_distinct_leaves(rest, op, i + 1)
end

@inline _check_dest_distinct(dest, op::String) = _check_distinct_leaves(_dest_leaves(dest), op, 1)

# --- Divergence ---------------------------------------------------------------------- #

"""
    divₕ(uₕ) -> VectorElement
    divₕ!(vₕ, uₕ) -> vₕ

Returns the discrete divergence of the vector field `uₕ`, built from the backward
differences:

```math
\\textrm{div}_h(\\textrm{u}_h)(I) = \\sum_{d=1}^{D} \\textrm{D}_{-,x_d}(\\textrm{u}_{h,d})(I)
```

`uₕ` is an `NTuple{D, VectorElement}` -- what [`∇ₕ`](@ref) returns -- or a grid function of a
[`CompositeGridSpace`](@ref) with one leaf per spatial dimension. Its components
must be grid functions of one mesh, or an `ArgumentError` is thrown.

The backward difference is truncated to zero on the first slice of each direction, exactly as
[`D₋ₓ`](@ref) is, so the divergence there is the sum of the directions that still have a
stencil.

[`divₕ!`](@ref) writes into a destination instead, and allocates nothing.

`∇ₕ ⋅ uₕ` is the same call written with `⋅` (`LinearAlgebra.dot`, exported from Bramble)
in place of the function name: `∇ₕ ⋅ uₕ == divₕ(uₕ)`. It needs `⋅` in scope (`using
LinearAlgebra: ⋅` or Bramble's own re-export). `∇cₕ`, `∇̽ₕ`, `∇̃ₕ` and `∇₊ₕ` contract to
[`divcₕ`](@ref), [`div̽ₕ`](@ref), [`diṽₕ`](@ref) and [`div₊ₕ`](@ref) the same way.

See also: [`div₊ₕ`](@ref), [`curlₕ`](@ref), [`Δₕ`](@ref)
"""
@inline divₕ(uₕ) = divₕ!(_field_similar(_field_components(uₕ)), uₕ)

"""
    divₕ!(vₕ::VectorElement, uₕ) -> VectorElement

The in-place form of [`divₕ`](@ref): the discrete divergence of `uₕ`, written into `vₕ`.

Allocates nothing, where the allocating form allocates its result. Returns `vₕ`, so it
composes: `normₕ(divₕ!(vₕ, uₕ))`.

`vₕ` is a grid function of the *scalar* space the components live on, and must not be one of
them: every stencil reads a neighbour, and aliasing would read values already overwritten.
"""
divₕ!(vₕ::VectorElement, uₕ) = _divergence_entry!(vₕ, uₕ, Backward(), "divₕ!")

"""
    div₊ₕ(uₕ) -> VectorElement
    div₊ₕ!(vₕ::VectorElement, uₕ) -> VectorElement

The forward-difference discrete divergence, ``\\sum_d \\textrm{D}_{+,x_d}(\\textrm{u}_{h,d})``.

The forward twin of [`divₕ`](@ref), standing to it as [`∇₊ₕ`](@ref) stands to [`∇ₕ`](@ref),
and truncated to zero on the *last* slice of each direction rather than the first.

`∇₊ₕ ⋅ uₕ == div₊ₕ(uₕ)`.
"""
@inline div₊ₕ(uₕ) = div₊ₕ!(_field_similar(_field_components(uₕ)), uₕ)

@doc (@doc div₊ₕ)
div₊ₕ!(vₕ::VectorElement, uₕ) = _divergence_entry!(vₕ, uₕ, Forward(), "div₊ₕ!")

# The checks every `div*!` runs before it writes, then the divergence itself. `op` is the
# public bang name, so an arity error names the function the caller reached.
function _divergence_entry!(vₕ, uₕ, dir, op::String)
    comps = _field_components(uₕ)
    Wₕ = _field_space(uₕ)
    D = dim(mesh(Wₕ))
    _check_field_arity(comps, Val(D), op)
    _check_field_grid(comps)
    _check_dest_grid(vₕ, first(comps))
    _check_dest_alias(vₕ, comps)
    _precheck_all(dir, mesh(Wₕ), Val(D))
    _divergence!(vₕ, comps, Wₕ, dir, Val(D))
    return vₕ
end

@inline _divergence!(vₕ, comps, Wₕ, dir, vD::Val) = _divergence!(locality(typeof(parent(vₕ))), vₕ, comps, Wₕ, dir, vD)

function _divergence!(::DeviceLocality, vₕ, comps, Wₕ, dir, ::Val{D}) where {D}
    Ωₕ = mesh(Wₕ)
    hs = ntuple(d -> _derivative_spacings(dir, Ωₕ(d)), Val(D))
    _launch_fused_divergence!(parent(vₕ), map(parent, comps), hs, npoints(Ωₕ, Tuple), dir)
    return nothing
end

function _divergence!(::HostLocality, vₕ, comps, Wₕ, dir, ::Val{D}) where {D}
    Ωₕ = mesh(Wₕ)
    terms = _divergence_terms(comps, Ωₕ, dir, Val(D))
    _fused_run!(execution_policy(Wₕ), parent(vₕ), (), terms, npoints(Ωₕ, Tuple), dir, Val(true))
    return nothing
end

# The divergence's terms for `_fused_band!`, direction `D` first, as the per-direction sweeps
# added them. Recursion on `Val(d)` rather than a loop over `1:D`, because `Val(d)` captured
# in a closure boxes.
@inline _divergence_terms(comps, Ωₕ, dir, ::Val{0}) = ()
@inline function _divergence_terms(comps, Ωₕ, dir, ::Val{d}) where {d}
    term = (Val(1), parent(comps[d]), _derivative_spacings(dir, Ωₕ(d)), Val(d), _AddScaled(1))
    return (term, _divergence_terms(comps, Ωₕ, dir, Val(d - 1))...)
end

# --- The fused band ---------------------------------------------------------------- #
#
# A divergence, a curl or a gradient runs as one `_run_bands!` call, so it opens one
# threaded region under every policy rather than one per direction (gpena/Bramble.jl#1549).
# Band `b` zeroes its slab of the last axis in every destination, when the operator adds
# into them, then runs each term's `_difference_band!` over that slab. A term is
# `(Val(k), u, h, Val(d), w)`: the difference of `u` along `d`, over the spacing `h`,
# written into destination `k` by the writer `w`. The destinations are `out`, then `more`.
# A band writes only its own slab and reads only the sources, so the bands stay disjoint,
# and each point takes the same terms in the same order as the serial sweep gives it.
#
# `out` is the first argument and appears nowhere else: the `_run_bands!` Enzyme rules
# treat it as the written array, whose one shadow every band shares, and name the arrays of
# `more` as written too (`_more_outs`, ext/BrambleEnzymeExt/threaded_driver.jl).
@inline function _fused_band!(out, more::Tuple, terms::Tuple, dims::NTuple{D, Int}, dir,
        ::Val{Z}, nbands::Int, b::Int) where {D, Z}
    outs = (out, more...)
    Z && _zero_slabs!(outs, dims, nbands, b)
    _run_terms!(outs, terms, dims, dir, nbands, b)
    return nothing
end

@inline _zero_slabs!(::Tuple{}, ::NTuple{D, Int}, nbands::Int, b::Int) where {D} = nothing
@inline function _zero_slabs!(outs::Tuple, dims::NTuple{D, Int}, nbands::Int, b::Int) where {D}
    out = first(outs)
    band = _band_range(Base.OneTo(dims[D]), nbands, b)
    stride = prod(Base.front(dims))
    z = zero(eltype(out))
    @inbounds @simd for i in ((first(band) - 1) * stride + 1):(last(band) * stride)
        out[i] = z
    end
    return _zero_slabs!(Base.tail(outs), dims, nbands, b)
end

@inline _run_terms!(outs, ::Tuple{}, dims, dir, nbands::Int, b::Int) = nothing
@inline function _run_terms!(outs, terms::Tuple, dims, dir, nbands::Int, b::Int)
    _run_term!(outs, first(terms)..., dims, dir, nbands, b)
    return _run_terms!(outs, Base.tail(terms), dims, dir, nbands, b)
end

@inline function _run_term!(outs, ::Val{k}, u, h::H, dim_val::Val, w::W, dims, dir,
        nbands::Int, b::Int) where {k, H, W}
    return _difference_band!(outs[k], u, h, dims, dir, dim_val, w, nbands, b)
end

# `_fused_band!` over the bands of `pol`. Every point check has run at the entry point,
# before anything was written. A host destination on a device space is refused, as
# `_stencil_on!` refuses it (#1070): the host bands have no `GpuPolicy` method.
@inline _fused_run!(pol, args::Vararg{Any, N}) where {N} = _run_bands!(pol, _fused_band!, args...)
@inline _fused_run!(::GpuPolicy, args::Vararg{Any, N}) where {N} = _throw_host_on_device(
    "a divergence, curl or gradient operator (divₕ!, div₊ₕ!, curlₕ!, curl₊ₕ!, ∇cₕ!, ...)")

# One direction's term `s * D(u)`, added into `out` over the bands of `pol`. Its point
# check has been run by `_precheck_all` at the entry point, before anything was written.
@inline function _accumulate_one!(
        pol, out, u, Ωₕ, dims, dir::GridDirection, ::Val{d}, s) where {d}
    return _run_bands!(pol, _difference_band!, out, u, _derivative_spacings(dir, Ωₕ(d)), dims,
        dir, Val(d), _AddScaled(s))
end
# A host destination on a device space, as `_stencil_on!` refuses it (#1070): the host
# bands have no `GpuPolicy` method.
@inline _accumulate_one!(::GpuPolicy, out, u, Ωₕ, dims, ::GridDirection, ::Val, s) = _throw_host_on_device(
    "a divergence or curl operator (divₕ!, div₊ₕ!, curlₕ!, curl₊ₕ!, ...)")

# The point check of every direction of `Ωₕ`, run where the scalar-source operators enter,
# beside their destination checks and before any `fill!` or engine call: checking a
# direction only on reaching it left the directions before it written, or the destination
# zeroed, when it threw (gpena/Bramble.jl#1430). Only `Centered` and `CrossWeighted` have a
# check (`_precheck`). Recursion on `Val(d)`, as in `_divergence_terms`.
@inline function _precheck_all(dir, Ωₕ, ::Val{d}) where {d}
    _precheck(dir, Ωₕ(d), d)
    _precheck_all(dir, Ωₕ, Val(d - 1))
    return nothing
end

@inline _precheck_all(dir, Ωₕ, ::Val{0}) = nothing

# --- Curl ----------------------------------------------------------------------------- #

"""
    curlₕ(uₕ) -> VectorElement or NTuple{3, VectorElement}
    curlₕ!(vₕ, uₕ) -> vₕ

Returns the discrete curl of the vector field `uₕ`, built from the backward differences.

In 2D it is the scalar

```math
\\textrm{curl}_h(\\textrm{u}_h) =
    \\textrm{D}_{-,x}(\\textrm{u}_{h,2}) - \\textrm{D}_{-,y}(\\textrm{u}_{h,1})
```

and in 3D the three-component field
``(\\partial_y u_3 - \\partial_z u_2,\\; \\partial_z u_1 - \\partial_x u_3,\\;
\\partial_x u_2 - \\partial_y u_1)``, each derivative a backward difference. There is no 1D
curl, and asking for one is an error rather than a zero.

`curlₕ!` takes a destination -- a grid function in 2D, a 3-tuple of them in 3D -- and
allocates nothing. No destination may alias a component of `uₕ` or another destination.
[`curl₊ₕ`](@ref) is the forward twin.

`∇ₕ × uₕ` is the same call written with `×` (`LinearAlgebra.cross`) in place of the
function name: `∇ₕ × uₕ == curlₕ(uₕ)`, needing `×` in scope. `∇cₕ`, `∇̽ₕ` and `∇̃ₕ`
contract to [`curlcₕ`](@ref), [`curl̽ₕ`](@ref) and [`curl̃ₕ`](@ref) the same way.

See also: [`divₕ`](@ref), [`∇ₕ`](@ref)
"""
@inline curlₕ(uₕ) = _curl(uₕ, Backward(), "curlₕ")

"""
    curl₊ₕ(uₕ) -> VectorElement or NTuple{3, VectorElement}
    curl₊ₕ!(vₕ, uₕ) -> vₕ

The forward-difference discrete curl, the twin of [`curlₕ`](@ref).

`∇₊ₕ × uₕ == curl₊ₕ(uₕ)`.
"""
@inline curl₊ₕ(uₕ) = _curl(uₕ, Forward(), "curl₊ₕ")

# `op` is the public name the caller was reached by, so an arity error names it.
@inline function _curl(uₕ, dir, op::String)
    comps = _field_components(uₕ)
    D = dim(mesh(_field_space(uₕ)))
    _check_field_arity(comps, Val(D), op)
    _check_field_grid(comps)
    return _curl_alloc(uₕ, comps, dir, op, Val(D))
end

@inline _curl_alloc(uₕ, comps, dir, op, ::Val{2}) = _curl!(_field_similar(comps), uₕ, dir, op)
@inline _curl_alloc(uₕ, comps, dir, op, ::Val{3}) = _curl!(
    ntuple(_ -> _field_similar(comps), Val(3)), uₕ, dir, op
)
@noinline _curl_alloc(uₕ, comps, dir, op, ::Val{D}) where {D} = throw(
    ArgumentError("the discrete curl is defined in 2D and 3D; this mesh is $(D)D.")
)

@doc (@doc curlₕ)
function curlₕ!(vₕ, uₕ)
    return _curl_entry!(vₕ, uₕ, Backward(), "curlₕ!")
end

@doc (@doc curl₊ₕ)
function curl₊ₕ!(vₕ, uₕ)
    return _curl_entry!(vₕ, uₕ, Forward(), "curl₊ₕ!")
end

# The checks every `curl*!` runs before it writes, then the curl itself. `op` is the public
# bang name, so an arity error names the function the caller reached.
function _curl_entry!(vₕ, uₕ, dir, op::String)
    _check_dest_grid(vₕ, first(_field_components(uₕ)))
    _check_dest_alias(vₕ, _field_components(uₕ))
    return _curl!(vₕ, uₕ, dir, op)
end

function _curl!(vₕ::VectorElement, uₕ, dir, op::String)
    comps = _field_components(uₕ)
    Wₕ = _field_space(uₕ)
    Ωₕ = mesh(Wₕ)
    dims = npoints(Ωₕ, Tuple)
    _check_field_arity(comps, Val(2), op)
    _check_field_grid(comps)
    _precheck_all(dir, Ωₕ, Val(2))

    out = parent(vₕ)
    _curl_into!(locality(typeof(out)), out, comps, Wₕ, Ωₕ, dims, dir)
    return vₕ
end

function _curl_into!(::DeviceLocality, out::AbstractVector, comps, Wₕ, Ωₕ, dims, dir)
    h1 = _resolve_device_spacing(_derivative_spacings(dir, Ωₕ(1)))
    h2 = _resolve_device_spacing(_derivative_spacings(dir, Ωₕ(2)))
    _launch_fused_curl2d!(out, parent(comps[1]), parent(comps[2]), h1, h2, dims, dir)
    return nothing
end

function _curl_into!(::HostLocality, out::AbstractVector, comps, Wₕ, Ωₕ, dims, dir)
    terms = (_curl_term(Val(1), comps, 2, Ωₕ, dir, Val(1), 1),
        _curl_term(Val(1), comps, 1, Ωₕ, dir, Val(2), -1))
    _fused_run!(execution_policy(Wₕ), out, (), terms, dims, dir, Val(true))
    return nothing
end

# A `_fused_band!` term of a curl: `s` times the difference of component `c` along `d`,
# added into destination `k`.
@inline function _curl_term(k::Val, comps, c::Int, Ωₕ, dir, ::Val{d}, s::Int) where {d}
    return (k, parent(comps[c]), _derivative_spacings(dir, Ωₕ(d)), Val(d), _AddScaled(s))
end

function _curl!(vₕ::NTuple{3, VectorElement}, uₕ, dir, op::String)
    _check_dest_distinct(vₕ, op)
    comps = _field_components(uₕ)
    Wₕ = _field_space(uₕ)
    Ωₕ = mesh(Wₕ)
    dims = npoints(Ωₕ, Tuple)
    _check_field_arity(comps, Val(3), op)
    _check_field_grid(comps)
    _precheck_all(dir, Ωₕ, Val(3))

    outs = map(parent, vₕ)
    _curl_into!(locality(typeof(outs[1])), outs, comps, Wₕ, Ωₕ, dims, dir)
    return vₕ
end

function _curl_into!(::DeviceLocality, outs::NTuple{3, AbstractVector}, comps, Wₕ, Ωₕ, dims, dir)
    hs = ntuple(d -> _resolve_device_spacing(_derivative_spacings(dir, Ωₕ(d))), Val(3))
    _launch_fused_curl3d!(
        outs[1], outs[2], outs[3], parent(comps[1]), parent(comps[2]), parent(comps[3]),
        hs[1], hs[2], hs[3], dims, dir
    )
    return nothing
end

function _curl_into!(::HostLocality, outs::NTuple{3, AbstractVector}, comps, Wₕ, Ωₕ, dims, dir)
    # (∂₂u₃ - ∂₃u₂, ∂₃u₁ - ∂₁u₃, ∂₁u₂ - ∂₂u₁), written out rather than looped over
    # cyclic index triples: the directions have to stay compile-time literals.
    terms = (_curl_term(Val(1), comps, 3, Ωₕ, dir, Val(2), 1),
        _curl_term(Val(1), comps, 2, Ωₕ, dir, Val(3), -1),
        _curl_term(Val(2), comps, 1, Ωₕ, dir, Val(3), 1),
        _curl_term(Val(2), comps, 3, Ωₕ, dir, Val(1), -1),
        _curl_term(Val(3), comps, 2, Ωₕ, dir, Val(1), 1),
        _curl_term(Val(3), comps, 1, Ωₕ, dir, Val(2), -1))
    _fused_run!(execution_policy(Wₕ), outs[1], Base.tail(outs), terms, dims, dir, Val(true))
    return nothing
end

# --- Laplacian -------------------------------------------------------------------------- #

"""
    Δₕ(uₕ::VectorElement) -> VectorElement
    Δₕ!(vₕ::VectorElement, uₕ::VectorElement) -> vₕ
    Δₕ(u::LazyOp{D}) -> LazyOp{D}

Returns the conservative discrete Laplacian of the grid function `uₕ`, matrix-free:

```math
\\Delta_h(\\textrm{u}_h)(I) = \\sum_{d=1}^{D}
    \\tilde{\\textrm{D}}_{+,x_d}\\big(\\textrm{D}_{-,x_d}(\\textrm{u}_h)\\big)(I)
```

which on a non-uniform mesh is the flux-difference form

```math
\\frac{1}{h^{*}_{i}}\\left(
    \\frac{u_{i+1} - u_i}{h_{i+1}} - \\frac{u_i - u_{i-1}}{h_i}\\right),
\\qquad h^{*}_i = \\frac{h_i + h_{i+1}}{2}
```

per direction. This is the composition whose summation-by-parts identity with
[`inner₊`](@ref) holds, `innerₕ(Δₕ(uₕ), vₕ) = -inner₊(∇ₕ(uₕ), ∇ₕ(vₕ))` for grid functions
vanishing on the boundary, which is what makes it *the* discrete Laplacian rather than one of
several plausible five-point stencils.

Evaluated in a single traversal per direction rather than as two nested operator calls, so
`Δₕ!` needs no scratch grid function and allocates nothing. It agrees with the composition
`D̃ₓ(D₋ₓ(uₕ))` entry for entry, truncation at the two ends of each axis included.

On a composite element `Δₕ` is the Laplacian of each component, each on its own mesh.

In a form, `Δₕ(u)` of a trial or test function, or of any operator over one, builds the
same operator as nodes: the sum over the `D` axes of one three-point second difference
each, entry for entry `D̃ₓ(D₋ₓ(u)) + D̃ᵧ(D₋ᵧ(u)) + …`, so the identity above reads
`innerₕ(Δₕ(u), v) = -inner₊(∇ₕ(u), ∇ₕ(v))` in a bilinear form on functions vanishing on
the boundary. One node per axis, not the nested pair: the pair evaluates its inner
difference again at each outer tap.

See also: [`divₕ`](@ref), [`∇ₕ`](@ref), [`D̃ₓ`](@ref)
"""
@inline Δₕ(uₕ::VectorElement) = Δₕ!(similar(uₕ), uₕ)

@inline Δₕ(op::LazyOp{1}) = _second_difference(op, Val(1))
@inline Δₕ(op::LazyOp{D}) where {D} = +(ntuple(d -> _second_difference(op, Val(d)), Val(D))...)

# The engine walks each parent as one grid, so on composite elements the totals agreeing is
# not enough: a destination whose leaves sit on a permuted grid has the same length. Each
# destination leaf is checked against the source leaf it pairs with.
@inline _check_laplacian_grid(vₕ, uₕ) = _check_same_grid(vₕ, uₕ)
@inline function _check_laplacian_grid(
        vₕ::VectorElement{<:CompositeGridSpace}, uₕ::VectorElement{<:CompositeGridSpace}
)
    _check_same_grid(vₕ, uₕ)
    vs, us = components(vₕ), components(uₕ)
    length(vs) == length(us) || _throw_grid_mismatch_error(
        length(parent(vₕ)), _grid_dims(vₕ), length(parent(uₕ)), _grid_dims(uₕ)
    )
    map(_check_same_grid, vs, us)
    return nothing
end

@doc (@doc Δₕ)
function Δₕ!(vₕ::VectorElement, uₕ::VectorElement)
    _check_no_alias(vₕ, uₕ)
    _check_laplacian_grid(vₕ, uₕ)
    Ωₕ = mesh(space(uₕ))
    dims = npoints(Ωₕ, Tuple)
    out = parent(vₕ)
    _laplacian_into!(locality(typeof(out)), execution_policy(space(uₕ)), out, parent(uₕ), Ωₕ, dims)
    return vₕ
end

function _laplacian_into!(::DeviceLocality, pol, out, u, Ωₕ, dims)
    D = dim(Ωₕ)
    hbs = ntuple(d -> _resolve_device_spacing(backward_spacings_for_derivative(Ωₕ(d))), Val(D))
    hss = ntuple(d -> _resolve_device_spacing(star_spacings(Ωₕ(d))), Val(D))
    _launch_fused_laplacian!(out, u, hbs, hss, dims)
    return nothing
end

function _laplacian_into!(::HostLocality, pol, out, u, Ωₕ, dims)
    fill!(out, zero(eltype(out)))
    _laplacian_direction!(out, u, Ωₕ, dims, Val(dim(Ωₕ)), Val(dim(Ωₕ)))
    return nothing
end
# The serial host loop would run over device memory: refuse the host destination by name.
_laplacian_into!(::HostLocality, ::GpuPolicy, out, u, Ωₕ, dims) = _throw_host_on_device(
    "the Laplacian (Δₕ!)")

# Component-wise vector Laplacian: each leaf pair goes through the scalar method, so each leaf
# keeps its own mesh, spacings and device branch.
function Δₕ!(
        vₕ::VectorElement{<:CompositeGridSpace}, uₕ::VectorElement{<:CompositeGridSpace}
)
    _check_no_alias(vₕ, uₕ)
    _check_laplacian_grid(vₕ, uₕ)
    map(Δₕ!, components(vₕ), components(uₕ))
    return vₕ
end

@inline function _laplacian_direction!(out, u, Ωₕ, dims, ::Val{d}, ::Val{D}) where {d, D}
    _accumulate_laplacian!(
        out, u, backward_spacings_for_derivative(Ωₕ(d)), star_spacings(Ωₕ(d)), dims, Val(d)
    )
    _laplacian_direction!(out, u, Ωₕ, dims, Val(d - 1), Val(D))
    return nothing
end

@inline _laplacian_direction!(out, u, Ωₕ, dims, ::Val{0}, ::Val{D}) where {D} = nothing

# --- Strain tensor -------------------------------------------------------------------- #
#
# `εₕ(uₕ) = (∇ₕuₕ + ∇ₕuₕᵀ)/2`, with each shear half averaged onto the edge centre the two
# share: `ε_ii = D₋ᵢ(uᵢ)`, `ε_ij = (M₋ᵢ(D₋ⱼ(uᵢ)) + M₋ⱼ(D₋ᵢ(uⱼ)))/2`. The form-level `divₕ(u)`
# (vector_calculus_forms.jl) is the same operator as `divₕ` above; the staggered divergence of a form
# is `divₘₕ(u)`, which has no runtime twin (gpena/Bramble.jl#694).

# The backward average, in place: `out[I] = (out[I] + out[I - eᵢ]) / 2` along `DIM`, zero on
# the first slice, exactly `_average_engine!`'s `Backward()` case (operators/average.jl)
# computes out of place. `_stencil_ranges`/`_stencil_step` are the same shared traversal
# helpers `_difference_engine!` (difference_engine.jl) and the accumulating engines above build the
# in-place, `@inbounds @simd` engines out of; this one cannot join them, because it needs the
# *reverse* of their order.
#
# Reversed, because `out[I - eᵢ]` must still hold its pre-averaged value when `I` is visited.
# Two points that differ only along `DIM` keep their relative order under a full reversal of
# `CartesianIndices` (their linear indices differ by a fixed positive multiple of `step`
# alone, so whichever is smaller stays smaller, just later in the reversed sequence) even
# though the reversed traversal interleaves points from other lines (other coordinates)
# between them -- irrelevant here, since those touch different memory. That is what lets the
# strain tensor's off-diagonal entries average a freshly-written difference into its own
# destination without a scratch array of their own. Not `@simd`: consecutive iterations can be
# the very two points this loop's own carried dependency links.
#
# Banded like `_difference_band!` and its `_AddScaled` writer (`nbands, b`, run by
# `_run_bands!`), but never along `DIM` itself: a band there would read `out[I - eᵢ]` from
# the band before it while that band overwrites it. `_inplace_band_axis` picks the last
# axis, or the first when `DIM` is the last (only the strain tensor's off-diagonal entries
# reach these, so `D >= 2`), and every line along `DIM` then lies whole in one band and
# keeps its serial order.
@inline _inplace_band_axis(::Val{DIM}, ::Val{D}) where {DIM, D} = DIM == D ? 1 : D

@inline _clip_to_band(r, band) = max(first(r), first(band)):min(last(r), last(band))

@inline _slab_on_axis(ranges::NTuple{D, Any}, band, ::Val{D}) where {D} = _band_slab(ranges, band)
@inline _slab_on_axis(ranges::Tuple, band, ::Val{1}) = (_clip_to_band(ranges[1], band), Base.tail(ranges)...)
@inline _slab_on_axis(ranges::NTuple{1, Any}, band, ::Val{1}) = _band_slab(ranges, band)

# The average along `DIM`, in place: `out[I] = (out[I] + out[I ∓ eᵢ]) / 2` (`Backward()` reads
# `I - eᵢ`, `Forward()` reads `I + eᵢ`), zero on the one boundary slice. The loop walks away
# from the neighbour it reads (`Backward()` in reverse, `Forward()` in order), so that
# neighbour still holds its pre-averaged value when `I` is visited. Not `@simd`, for the
# same carried-dependency reason.
@inline _avg_visit(::Backward, r) = Iterators.reverse(r)
@inline _avg_visit(::Forward, r) = r
@inline _avg_neighbour(::Backward, I, step) = I - step
@inline _avg_neighbour(::Forward, I, step) = I + step

@inline function _avg_inplace!(
        out::AbstractVector, dims::NTuple{D, Int}, dir::Union{Backward, Forward}, ::Val{DIM}, nbands::Int, b::Int
) where {D, DIM}
    li = LinearIndices(dims)
    step = _stencil_step(Val(DIM), Val(D))
    interior, boundary = _stencil_ranges(axes(li), Val(DIM), dir)
    A = _inplace_band_axis(Val(DIM), Val(D))
    band = _band_range(axes(li, A), nbands, b)
    interior, boundary = _slab_on_axis(interior, band, Val(A)), _slab_on_axis(boundary, band, Val(A))

    # The interior's slice next to the boundary (`I[DIM] == 2` backward, `I[DIM] == n - 1`
    # forward) reads the boundary slice as its neighbour, so the boundary is zeroed *after*
    # the interior pass has read it, not before -- zeroing it first would feed the interior
    # loop's last read a value the average operator itself put there, not the field's own.
    @inbounds for I in _avg_visit(dir, CartesianIndices(interior))
        idx = li[I]
        out[idx] = (out[idx] + out[li[_avg_neighbour(dir, I, step)]]) / 2
    end

    @inbounds for I in CartesianIndices(boundary)
        out[li[I]] = zero(eltype(out))
    end
    return nothing
end

# An all-host destination takes the fused band below, one with any device leaf the rows
# here: the diagonal entries, then the off-diagonal pairs, each on its own leaf's side.
# Only the backward family has device kernels, so only `εₕ!` reaches these rows. The forward,
# centered and cross-weighted strains (vector_calculus_variants.jl) refuse any device leaf.
#
# `ε_ii = D₋ᵢ(uᵢ)`, written straight into its destination's own storage: no averaging, so no
# in-place hazard to work around. On device this is exactly the same one-sided finite
# difference `D₋ₓ!`/`D₋ᵧ!`/`D₋₂!` already apply, so it reuses that launcher rather than a
# new kernel of its own.
@inline function _strain_diag!(pol, dest, comps, Ωₕ, dims, ::Backward, ::Val{i}) where {i}
    out = parent(dest[i][i])
    h = backward_spacings_for_derivative(Ωₕ(i))
    _strain_diag_on!(locality(typeof(out)), pol, out, parent(comps[i]), h, dims, Backward(), Val(i))
    return nothing
end

# The diagonal goes through `_stencil_on!`, whose host fork is the host engine, but a host
# destination on a device space is refused under the strain tensor's name, as `_strain_run!`
# refuses it on the host route.
const _STRAIN_LABEL = "the strain tensor (εₕ!, εcₕ!, ε₊ₕ!, ε̽ₕ!)"
@inline _strain_diag_on!(loc, pol, out, u, h, dims, dir, dim_val) = _stencil_on!(
    loc, pol, out, u, h, dims, dir, dim_val)
@inline _strain_diag_on!(::HostLocality, ::GpuPolicy, out, u, h, dims, dir, dim_val) = _throw_host_on_device(
    _STRAIN_LABEL)

# `ε_ij = (M₋ᵢ(D₋ⱼ(uᵢ)) + M₋ⱼ(D₋ᵢ(uⱼ))) / 2`, `i != j`, computed once by the fused kernel
# into `dest[i][j]` and copied into `dest[j][i]`: symmetric by construction, rather than by
# two equal but independent computations that would only agree to floating-point rounding.
@inline function _strain_pair!(pol, dest, comps, Ωₕ, dims, ::Backward, ::Val{i}, ::Val{j}) where {i, j}
    dij = dest[i][j]
    _strain_pair_into!(locality(typeof(parent(dij))), pol, dij, dest[j][i], comps, Ωₕ, dims, Val(i), Val(j))
    return nothing
end

@inline function _strain_pair_into!(::DeviceLocality, pol, dij, dji, comps, Ωₕ, dims, ::Val{i}, ::Val{j}) where {i, j}
    out_ij = parent(dij)
    hj = backward_spacings_for_derivative(Ωₕ(j))
    hi = backward_spacings_for_derivative(Ωₕ(i))
    _launch_fused_strain_offdiag!(
        out_ij, parent(comps[i]), parent(comps[j]), _resolve_device_spacing(hi),
        _resolve_device_spacing(hj), dims, Val(i), Val(j)
    )
    copyto!(parent(dji), out_ij)
    return nothing
end

# A host pair on the device route, which a destination mixing host and device leaves takes.
@inline function _strain_pair_into!(::HostLocality, pol, dij, dji, comps, Ωₕ, dims, ::Val{i}, ::Val{j}) where {i, j}
    out_ij = parent(dij)
    hj = backward_spacings_for_derivative(Ωₕ(j))
    hi = backward_spacings_for_derivative(Ωₕ(i))
    _difference_engine!(pol, out_ij, parent(comps[i]), hj, dims, Backward(), Val(j))
    _run_bands!(pol, _avg_inplace!, out_ij, dims, Backward(), Val(i))

    _difference_engine!(pol, parent(dji), parent(comps[j]), hi, dims, Backward(), Val(i))
    _run_bands!(pol, _avg_inplace!, parent(dji), dims, Backward(), Val(j))

    dij .= (dij .+ dji) ./ 2
    dji .= dij
    return nothing
end
@inline function _strain_pair_into!(
        ::HostLocality, ::GpuPolicy, dij, dji, comps, Ωₕ, dims, ::Val, ::Val)
    return _throw_host_on_device(_STRAIN_LABEL)
end

# One row (fixed `i`) of the tensor: the diagonal entry, then every off-diagonal pair
# `(i, j)` with `j > i` (the mirror `(j, i)` is filled by the same call, `_strain_pair!`
# writing both). Recursion on `Val(d)` rather than a loop over `1:D`, for the same boxing
# reason `_divergence_terms` above is written this way.
@inline function _strain_offdiag!(pol, dest, comps, Ωₕ, dims, dir, ::Val{i}, ::Val{j}) where {i, j}
    j > i && _strain_pair!(pol, dest, comps, Ωₕ, dims, dir, Val(i), Val(j))
    _strain_offdiag!(pol, dest, comps, Ωₕ, dims, dir, Val(i), Val(j - 1))
    return nothing
end

@inline _strain_offdiag!(pol, dest, comps, Ωₕ, dims, dir, ::Val{i}, ::Val{0}) where {i} = nothing

@inline function _strain_rows!(pol, dest, comps, Ωₕ, dims, dir, ::Val{i}, ::Val{D}) where {i, D}
    _strain_diag!(pol, dest, comps, Ωₕ, dims, dir, Val(i))
    _strain_offdiag!(pol, dest, comps, Ωₕ, dims, dir, Val(i), Val(D))
    _strain_rows!(pol, dest, comps, Ωₕ, dims, dir, Val(i - 1), Val(D))
    return nothing
end

@inline _strain_rows!(pol, dest, comps, Ωₕ, dims, dir, ::Val{0}, ::Val{D}) where {D} = nothing

# --- The fused strain band ---------------------------------------------------------- #
#
# On the host the whole tensor runs as one `_run_bands!` call, so it opens one threaded
# region under every policy (gpena/Bramble.jl#1549). Band `b` takes its slab of the last
# axis in every destination and fills it row by row, as `_strain_rows!` orders the
# entries: the diagonal `ε_ii`, then each pair `j > i`. A one-sided pair (`Backward()`,
# `Forward()`) differences `uᵢ` along `j` into `dest[i][j]` and averages it in place along
# `i`, does the same for `uⱼ` along `i` into `dest[j][i]` averaged along `j`, then stores
# the mean of the two into both. A centered pair has no averages.
#
# Every step stays inside the slab but one. Since `i < j`, the average along `i` never runs
# along the banded axis, and its neighbour lies in the same slab. The average along `j`
# does when `j == D`: the slab's first row (`Backward()`, its last for `Forward()`) needs
# the difference on the row next to it, which the neighbouring band writes and averages
# concurrently. That row's difference is recomputed from `uⱼ` instead
# (`_strain_halo_avg!`), with the very expression the difference band stores, so the value
# is bit for bit the one it would have read. A band reads its own slab of the destinations
# and the sources anywhere, so the bands stay disjoint.
#
# The destinations are flattened row by row, `dest[i][j]` at `(i - 1) * D + j`; the first
# is `out`, the rest `more`, as `_fused_band!` takes them.
@inline function _strain_band!(out, more::Tuple, comps::Tuple, hs::Tuple, dims::NTuple{D, Int},
        dir, nbands::Int, b::Int) where {D}
    outs = (out, more...)
    _strain_band_rows!(outs, comps, hs, dims, dir, Val(D), nbands, b)
    return nothing
end

@inline _strain_band_rows!(outs, comps, hs, dims::NTuple{D, Int}, dir, ::Val{0}, nbands::Int,
    b::Int) where {D} = nothing
@inline function _strain_band_rows!(outs, comps, hs, dims::NTuple{D, Int}, dir, ::Val{i},
        nbands::Int, b::Int) where {D, i}
    _difference_band!(outs[(i - 1) * D + i], comps[i], hs[i], dims, dir, Val(i), nbands, b)
    _strain_band_pairs!(outs, comps, hs, dims, dir, Val(i), Val(D), nbands, b)
    _strain_band_rows!(outs, comps, hs, dims, dir, Val(i - 1), nbands, b)
    return nothing
end

@inline function _strain_band_pairs!(outs, comps, hs, dims::NTuple{D, Int}, dir, ::Val{i}, ::Val{j},
        nbands::Int, b::Int) where {D, i, j}
    j > i || return nothing
    dij, dji = outs[(i - 1) * D + j], outs[(j - 1) * D + i]
    _strain_band_halves!(dij, dji, comps[i], comps[j], hs[i], hs[j], dims, dir, Val(i), Val(j),
        nbands, b)
    _strain_band_mean!(dij, dji, dims, nbands, b)
    _strain_band_pairs!(outs, comps, hs, dims, dir, Val(i), Val(j - 1), nbands, b)
    return nothing
end

# The two halves of a pair, before their mean: averaged for a one-sided family, the plain
# co-located differences for a centered one. The averaged halves stay out of line: inlined into
# the band, Enzyme's reverse of the 3D `Backward()` strain under `CpuThreaded` crashes or hangs
# LLVM on x86-64 Linux, with Enzyme 0.13.234 and 0.13.238 (test/ext/enzyme_3d_store.jl).
@noinline function _strain_band_halves!(dij, dji, ui, uj, hi::Hi, hj::Hj, dims, dir::Union{Backward, Forward},
        ::Val{i}, ::Val{j}, nbands::Int, b::Int) where {Hi, Hj, i, j}
    _difference_band!(dij, ui, hj, dims, dir, Val(j), nbands, b)
    _avg_inplace!(dij, dims, dir, Val(i), nbands, b)
    _difference_band!(dji, uj, hi, dims, dir, Val(i), nbands, b)
    _strain_avg_along!(dji, uj, hi, dims, dir, Val(i), Val(j), nbands, b)
    return nothing
end

@inline function _strain_band_halves!(dij, dji, ui, uj, hi::Hi, hj::Hj, dims, dir, ::Val{i}, ::Val{j},
        nbands::Int, b::Int) where {Hi, Hj, i, j}
    _difference_band!(dij, ui, hj, dims, dir, Val(j), nbands, b)
    _difference_band!(dji, uj, hi, dims, dir, Val(i), nbands, b)
    return nothing
end

# The average of `dji` along `j`: in the slab when `j` is not the banded axis, with the
# recomputed neighbour row when it is.
@inline function _strain_avg_along!(dji, uj, hi::H, dims::NTuple{D, Int}, dir, ::Val{i}, ::Val{j},
        nbands::Int, b::Int) where {H, D, i, j}
    return _avg_inplace!(dji, dims, dir, Val(j), nbands, b)
end
@inline function _strain_avg_along!(dji, uj, hi::H, dims::NTuple{D, Int}, dir, ::Val{i}, ::Val{D},
        nbands::Int, b::Int) where {H, D, i}
    return _strain_halo_avg!(dji, uj, hi, dims, dir, Val(i), nbands, b)
end

# Row `k` of the banded axis, and the edge row that has no neighbour along it.
@inline _strain_row(I::CartesianIndex, k::Int) = CartesianIndex(I, k)
@inline _avg_edge(::Backward, n::Int) = 1
@inline _avg_edge(::Forward, n::Int) = n
@inline _avg_halo(::Backward, band) = first(band)
@inline _avg_halo(::Forward, band) = last(band)

# The difference of `u` along `K` at `J`, as `_difference_band!` computes it there; the
# caller converts it to the destination's element type, as the store does.
@inline @propagate_inbounds function _raw_difference(u, h, li, J::CartesianIndex, dir, ::Val{K},
        n::Int) where {K}
    idx = li[J]
    _has_neighbour(dir, J[K], n) || return _compute_difference(dir, Val(true), u[idx], h, J[K])
    other = li[_neighbour(dir, J, _stencil_step(Val(K), Val(length(J))))]
    return _compute_difference(dir, Val(false), u[idx], u[other], h, J[K])
end

# `_avg_inplace!` along the banded axis `D`, over band `b`'s slab of it: `out` holds the
# difference of `u` along `K` there. Rows are visited away from the neighbour they read,
# so each still holds its difference when read. The halo row reads the row outside the
# slab, recomputed from `u`; the edge row is zeroed after the row next to it has read it.
@inline function _strain_halo_avg!(out, u, h::H, dims::NTuple{D, Int}, dir, ::Val{K}, nbands::Int,
        b::Int) where {H, D, K}
    li = LinearIndices(dims)
    band = _band_range(axes(li, D), nbands, b)
    isempty(band) && return nothing
    front = CartesianIndices(Base.front(axes(li)))
    edge, halo = _avg_edge(dir, dims[D]), _avg_halo(dir, band)
    @inbounds for k in _avg_visit(dir, band)
        k == edge && continue
        kn = _avg_neighbour(dir, k, 1)
        if k == halo
            for I in front
                idx = li[_strain_row(I, k)]
                v = convert(eltype(out), _raw_difference(u, h, li, _strain_row(I, kn), dir, Val(K), dims[K]))
                out[idx] = (out[idx] + v) / 2
            end
        else
            for I in front
                idx = li[_strain_row(I, k)]
                out[idx] = (out[idx] + out[li[_strain_row(I, kn)]]) / 2
            end
        end
    end
    if edge in band
        @inbounds for I in front
            out[li[_strain_row(I, edge)]] = zero(eltype(out))
        end
    end
    return nothing
end

# The pair's mean, stored into both entries over the slab.
@inline function _strain_band_mean!(dij, dji, dims::NTuple{D, Int}, nbands::Int, b::Int) where {D}
    band = _band_range(Base.OneTo(dims[D]), nbands, b)
    stride = prod(Base.front(dims))
    @inbounds @simd for k in ((first(band) - 1) * stride + 1):(last(band) * stride)
        m = (dij[k] + dji[k]) / 2
        dij[k] = m
        dji[k] = m
    end
    return nothing
end

# The derivative spacings of every direction, as `_strain_rows!` reads them per entry.
@inline _strain_spacings(dir, Ωₕ, ::Val{0}) = ()
@inline _strain_spacings(dir, Ωₕ, ::Val{d}) where {d} = (
    _strain_spacings(dir, Ωₕ, Val(d - 1))..., _derivative_spacings(dir, Ωₕ(d)))

# The route a tensor takes: the device rows when any destination leaf lives on a device, so
# a leaf that needs a kernel reaches its launcher; the fused band when every leaf is host.
@inline _strain_locality(::Tuple{}) = HostLocality()
@inline _strain_locality(t::Tuple) = _strain_either(locality(typeof(first(t))), _strain_locality(Base.tail(t)))
@inline _strain_either(::DeviceLocality, _) = DeviceLocality()
@inline _strain_either(::HostLocality, l) = l

# Only `εₕ!` (`Backward()`) has device rows: the other strains have refused any device leaf by
# now, so their route is the host's by type.
@inline _strain_route(::Backward, dest) = _strain_locality(map(parent, _dest_leaves(dest)))
@inline _strain_route(dir, dest) = HostLocality()

# The host route runs the fused band; a host destination on a device space is refused.
@inline _strain_run!(::DeviceLocality, pol, dest, comps, Ωₕ, dims, dir::Backward, vD::Val) = _strain_rows!(
    pol, dest, comps, Ωₕ, dims, dir, vD, vD)
@inline function _strain_run!(::HostLocality, pol, dest, comps, Ωₕ, dims, dir, vD::Val)
    flat = map(parent, _dest_leaves(dest))
    _run_bands!(pol, _strain_band!, first(flat), Base.tail(flat), map(parent, comps),
        _strain_spacings(dir, Ωₕ, vD), dims, dir)
    return nothing
end
@inline _strain_run!(::HostLocality, ::GpuPolicy, dest, comps, Ωₕ, dims, dir, vD::Val) = _throw_host_on_device(
    _STRAIN_LABEL)

@inline _strain_alloc(comps, ::Val{D}) where {D} = ntuple(
    _ -> ntuple(_ -> _field_similar(comps), Val(D)), Val(D)
)

"""
    εₕ(uₕ) -> NTuple{D, NTuple{D, VectorElement}}

Returns the discrete strain tensor of the vector field `uₕ`,

```math
\\varepsilon_h(\\textrm{u}_h) = \\tfrac{1}{2}\\left(\\nabla_h \\textrm{u}_h +
    (\\nabla_h \\textrm{u}_h)^{T}\\right),
```

entry by entry

```math
\\varepsilon^{ii}_h(\\textrm{u}_h) = \\textrm{D}_{-,x_i}(\\textrm{u}_{h,i}), \\qquad
\\varepsilon^{ij}_h(\\textrm{u}_h) = \\tfrac{1}{2}\\left(
    \\textrm{M}_{-,x_i}\\big(\\textrm{D}_{-,x_j}(\\textrm{u}_{h,i})\\big) +
    \\textrm{M}_{-,x_j}\\big(\\textrm{D}_{-,x_i}(\\textrm{u}_{h,j})\\big)\\right), \\quad i \\neq j.
```

`uₕ` is an `NTuple{D, VectorElement}` -- what [`∇ₕ`](@ref) returns -- or a grid function of a
[`CompositeGridSpace`](@ref) with one leaf per spatial dimension, exactly as [`divₕ`](@ref)
takes it, its components on one mesh.

`ε_ii` sits on the face centre a backward difference along `xᵢ` alone reaches; `ε_ij`
(`i != j`) sits on the edge centre the two averages bring the two halves of the shear term
to. The result is a `D`-by-`D` nested tuple of grid functions, symmetric by construction:
`εₕ(uₕ)[i][j]` and `εₕ(uₕ)[j][i]` are separate grid functions holding the same values.

[`εₕ!`](@ref) writes into a preallocated `D`-by-`D` nested tuple of destinations instead, and
allocates nothing.

See also: [`∇ₕ`](@ref), [`divₕ`](@ref)
"""
function εₕ(uₕ)
    comps = _field_components(uₕ)
    Wₕ = _field_space(uₕ)
    D = dim(mesh(Wₕ))
    _check_field_arity(comps, Val(D), "εₕ")
    _check_field_grid(comps)
    dest = _strain_alloc(comps, Val(D))
    return εₕ!(dest, uₕ)
end

"""
    εₕ!(dest::NTuple{D, NTuple{D, VectorElement}}, uₕ) -> dest

The in-place form of [`εₕ`](@ref): the discrete strain tensor of `uₕ`, written into `dest`.

Allocates nothing, where the allocating form allocates its `D * D` results. Returns `dest`,
so it composes.

`dest[i][j]` and `dest[j][i]` end up holding the same values for `i != j` (`εₕ` is symmetric
by construction); both are written, so either may be read. No destination may alias a
component of `uₕ` or another destination.
"""
εₕ!(dest::NTuple{D, NTuple{D, VectorElement}}, uₕ) where {D} = _strain_entry!(dest, uₕ, Backward(), "εₕ!")

# The checks every `ε*!` runs before it writes, then the tensor itself. `op` is the public
# bang name the errors carry.
function _strain_entry!(dest::NTuple{D, NTuple{D, VectorElement}}, uₕ, dir, op::String) where {D}
    comps = _field_components(uₕ)
    Wₕ = _field_space(uₕ)
    Ωₕ = mesh(Wₕ)
    dim(Ωₕ) == D || throw(DimensionMismatch("$op destination is $(D)x$D but the mesh is $(dim(Ωₕ))D"))
    _check_field_arity(comps, Val(D), op)
    _check_field_grid(comps)
    _check_dest_grid(dest, first(comps))
    _check_dest_alias(dest, comps)
    _check_dest_distinct(dest, op)
    _precheck_all(dir, Ωₕ, Val(D))
    loc = _strain_route(dir, dest)
    _strain_run!(loc, execution_policy(Wₕ), dest, comps, Ωₕ, npoints(Ωₕ, Tuple), dir, Val(D))
    return dest
end
