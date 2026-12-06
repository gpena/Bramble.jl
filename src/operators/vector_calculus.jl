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

# --- Device dispatch for the fused vector-calculus kernels ---------------------------------------------------- #
#
# On the host the operators below add each direction into their destination with
# `_difference_band!` and the writer `_AddScaled` (operators/difference.jl), which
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
# `_difference_engine!` (operators/difference.jl) *writes* its result, one direction at a
# time. A divergence and a curl sum several directions into one array, so they add
# instead, and the destination is zeroed once by the caller rather than per direction. The
# adding engine is the difference band itself, `_difference_band!` with the writer
# `_AddScaled(s)`: each term is exactly the value the difference writes, and the boundary
# slices, where every family but `CrossWeighted` reads zero, receive nothing
# (`_writes_boundary`). The Laplacian below is fused and keeps an engine of its own.
#
# `CpuThreadTeams`'s `_run_bands!` (the others are in utils/linear_algebra.jl) runs
# `CpuThreaded`'s bands on the team, one per chunk (`_team_bands!`, utils/team.jl).
@noinline function _run_bands!(::CpuThreadTeams, f::F, args::Vararg{Any, N}) where {F, N}
    return _team_bands!(f, Threads.nthreads(), args...)
end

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
    dims = npoints(Ωₕ, Tuple)
    out = parent(vₕ)
    fill!(out, zero(eltype(out)))
    _accumulate_direction!(execution_policy(Wₕ), vₕ, comps, Ωₕ, dims, dir, Val(D), Val(D))
    return nothing
end

# One direction per rung. Recursion on `Val(d)` rather than a loop over `1:D`, because
# `Val(d)` captured in a closure boxes and this is the whole reason
# the vectorial aliases are written out the way they are.
@inline function _accumulate_direction!(
        pol, vₕ, comps, Ωₕ, dims, dir, ::Val{d}, ::Val{D}
) where {d, D}
    _accumulate_one!(pol, parent(vₕ), parent(comps[d]), Ωₕ, dims, dir, Val(d), 1)
    _accumulate_direction!(pol, vₕ, comps, Ωₕ, dims, dir, Val(d - 1), Val(D))
    return nothing
end

@inline _accumulate_direction!(pol, vₕ, comps, Ωₕ, dims, dir, ::Val{0}, ::Val{D}) where {D} = nothing

# One direction's term `s * D(u)`, added into `out` over the bands of `pol`. Its point
# check has been run by `_precheck_all` at the entry point, before anything was written.
@inline function _accumulate_one!(
        pol, out, u, Ωₕ, dims, dir::GridDirection, ::Val{d}, s) where {d}
    return _run_bands!(pol, _difference_band!, out, u, _derivative_spacings(dir, Ωₕ(d)), dims,
        dir, Val(d), _AddScaled(s))
end

# The point check of every direction of `Ωₕ`, run where the scalar-source operators enter,
# beside their destination checks and before any `fill!` or engine call: checking a
# direction only on reaching it left the directions before it written, or the destination
# zeroed, when it threw (gpena/Bramble.jl#1430). Only `Centered` and `CrossWeighted` have a
# check (`_precheck`). Recursion on `Val(d)`, as in `_accumulate_direction!`.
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
    _check_dest_grid(vₕ, first(_field_components(uₕ)))
    _check_dest_alias(vₕ, _field_components(uₕ))
    return _curl!(vₕ, uₕ, Backward(), "curlₕ!")
end

@doc (@doc curl₊ₕ)
function curl₊ₕ!(vₕ, uₕ)
    _check_dest_grid(vₕ, first(_field_components(uₕ)))
    _check_dest_alias(vₕ, _field_components(uₕ))
    return _curl!(vₕ, uₕ, Forward(), "curl₊ₕ!")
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
    fill!(out, zero(eltype(out)))
    pol = execution_policy(Wₕ)
    _accumulate_one!(pol, out, parent(comps[2]), Ωₕ, dims, dir, Val(1), 1)
    _accumulate_one!(pol, out, parent(comps[1]), Ωₕ, dims, dir, Val(2), -1)
    return nothing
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
    for k in 1:3
        fill!(outs[k], zero(eltype(outs[k])))
    end
    pol = execution_policy(Wₕ)
    _accumulate_one!(pol, outs[1], parent(comps[3]), Ωₕ, dims, dir, Val(2), 1)
    _accumulate_one!(pol, outs[1], parent(comps[2]), Ωₕ, dims, dir, Val(3), -1)
    _accumulate_one!(pol, outs[2], parent(comps[1]), Ωₕ, dims, dir, Val(3), 1)
    _accumulate_one!(pol, outs[2], parent(comps[3]), Ωₕ, dims, dir, Val(1), -1)
    _accumulate_one!(pol, outs[3], parent(comps[2]), Ωₕ, dims, dir, Val(1), 1)
    _accumulate_one!(pol, outs[3], parent(comps[1]), Ωₕ, dims, dir, Val(2), -1)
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
    _laplacian_into!(locality(typeof(out)), out, parent(uₕ), Ωₕ, dims)
    return vₕ
end

function _laplacian_into!(::DeviceLocality, out, u, Ωₕ, dims)
    D = dim(Ωₕ)
    hbs = ntuple(d -> _resolve_device_spacing(backward_spacings_for_derivative(Ωₕ(d))), Val(D))
    hss = ntuple(d -> _resolve_device_spacing(star_spacings(Ωₕ(d))), Val(D))
    _launch_fused_laplacian!(out, u, hbs, hss, dims)
    return nothing
end

function _laplacian_into!(::HostLocality, out, u, Ωₕ, dims)
    fill!(out, zero(eltype(out)))
    _laplacian_direction!(out, u, Ωₕ, dims, Val(dim(Ωₕ)), Val(dim(Ωₕ)))
    return nothing
end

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
# (difference.jl) is the same operator as `divₕ` above; the staggered divergence of a form
# is `divₘₕ(u)`, which has no runtime twin (gpena/Bramble.jl#694).

# The backward average, in place: `out[I] = (out[I] + out[I - eᵢ]) / 2` along `DIM`, zero on
# the first slice, exactly `_average_engine!`'s `Backward()` case (operators/average.jl)
# computes out of place. `_stencil_ranges`/`_stencil_step` are the same shared traversal
# helpers `_difference_engine!` (difference.jl) and the accumulating engines above build the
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

@inline function _avg_backward_inplace!(
        out::AbstractVector, dims::NTuple{D, Int}, ::Val{DIM}, nbands::Int, b::Int
) where {D, DIM}
    li = LinearIndices(dims)
    step = _stencil_step(Val(DIM), Val(D))
    interior, boundary = _stencil_ranges(axes(li), Val(DIM), Backward())
    A = _inplace_band_axis(Val(DIM), Val(D))
    band = _band_range(axes(li, A), nbands, b)
    interior, boundary = _slab_on_axis(interior, band, Val(A)), _slab_on_axis(boundary, band, Val(A))

    # The interior's first slice (`I[DIM] == 2`) reads the boundary slice
    # (`I[DIM] == 1`) as its neighbour, so the boundary is zeroed *after* the interior
    # pass has read it, not before -- zeroing it first would feed the interior loop's
    # last read a value the average operator itself put there, not the field's own.
    @inbounds for I in Iterators.reverse(CartesianIndices(interior))
        idx = li[I]
        out[idx] = (out[idx] + out[li[I - step]]) / 2
    end

    @inbounds for I in CartesianIndices(boundary)
        out[li[I]] = zero(eltype(out))
    end
    return nothing
end

# The strain tensor is computed one row at a time by `_strain_rows!` below, whatever the
# family; `dir` picks the diagonal and the off-diagonal pair. Only the backward family has
# device kernels and averages onto edge centres, so its `_strain_diag!` and `_strain_pair!`
# are methods of their own. The forward pair sits with the tilde family, and the co-located
# one with the centered family.
#
# `ε_ii = D₋ᵢ(uᵢ)`, written straight into its destination's own storage: no averaging, so no
# in-place hazard to work around. On device this is exactly the same one-sided finite
# difference `D₋ₓ!`/`D₋ᵧ!`/`D₋₂!` already apply, so it reuses that launcher rather than a
# new kernel of its own.
@inline function _strain_diag!(pol, dest, comps, Ωₕ, dims, ::Backward, ::Val{i}) where {i}
    out = parent(dest[i][i])
    h = backward_spacings_for_derivative(Ωₕ(i))
    _stencil_on!(locality(typeof(out)), pol, out, parent(comps[i]), h, dims, Backward(), Val(i))
    return nothing
end

# `ε_ii = D_i(u_i)` for the host-only families. `_strain_entry!` has run every direction's
# point check.
@inline function _strain_diag!(pol, dest, comps, Ωₕ, dims, dir, ::Val{i}) where {i}
    _difference_engine!(
        pol, parent(dest[i][i]), parent(comps[i]), _derivative_spacings(dir, Ωₕ(i)), dims, dir, Val(i)
    )
    return nothing
end

# `ε_ij = (M₋ᵢ(D₋ⱼ(uᵢ)) + M₋ⱼ(D₋ᵢ(uⱼ))) / 2`, `i != j`, computed once and copied into both
# `dest[i][j]` and `dest[j][i]` -- symmetric by construction, rather than by two equal but
# independent computations that would only agree to floating-point rounding. Each half of the
# sum is written into its own destination slot (`dest[i][j]` and `dest[j][i]` in turn), then
# averaged into itself in place, so the pair needs no scratch array beyond the two
# destinations the caller already owns.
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

@inline function _strain_pair_into!(::HostLocality, pol, dij, dji, comps, Ωₕ, dims, ::Val{i}, ::Val{j}) where {i, j}
    out_ij = parent(dij)
    hj = backward_spacings_for_derivative(Ωₕ(j))
    hi = backward_spacings_for_derivative(Ωₕ(i))
    _difference_engine!(pol, out_ij, parent(comps[i]), hj, dims, Backward(), Val(j))
    _run_bands!(pol, _avg_backward_inplace!, out_ij, dims, Val(i))

    _difference_engine!(pol, parent(dji), parent(comps[j]), hi, dims, Backward(), Val(i))
    _run_bands!(pol, _avg_backward_inplace!, parent(dji), dims, Val(j))

    dij .= (dij .+ dji) ./ 2
    dji .= dij
    return nothing
end

# One row (fixed `i`) of the tensor: the diagonal entry, then every off-diagonal pair
# `(i, j)` with `j > i` (the mirror `(j, i)` is filled by the same call, `_strain_pair!`
# writing both). Recursion on `Val(d)` rather than a loop over `1:D`, for the same boxing
# reason `_accumulate_direction!` above is written this way.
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
    _strain_rows!(execution_policy(Wₕ), dest, comps, Ωₕ, npoints(Ωₕ, Tuple), dir, Val(D), Val(D))
    return dest
end

# --- Centered vector calculus ------------------------------------- #
#
# The centered family reuses the accumulating machinery above with `Centered()` as the
# direction: `_accumulate_one!` runs the centered difference band, and `divcₕ`/`curlcₕ` go
# through `_divergence!`/`_curl!` unchanged. The strain tensor needs no averaging, since
# every centered difference sits on the grid point itself.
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
# the last slice, the mirror of `_avg_backward_inplace!` above. Traversed in forward order,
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
# `div̽ₕ` have `LazyOp` methods (src/operators/difference.jl). No curl and neither `div₊ₕ`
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
