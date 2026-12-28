# difference_engine.jl
#
# The difference stencil engine (`difference_engine.jl`) shared by the families in `difference.jl`:
# the direction types (`Centered`, `CrossWeighted`), the per-point spacing readers, the one-sided and
# centered traversals, the averaged-spacing `D̃` engine, the precondition checks on a leaf's
# submesh, and the launcher hooks the device extensions fill in. It is included right before
# `difference.jl`, which builds the matrices and `@operator_family` aliases on top of it; the
# AST nodes are in `difference_nodes.jl` and the vector calculus forms in
# `vector_calculus_forms.jl`.

# --- Type System for Dispatch ---
# A centered stencil reads both neighbours rather than one, so it is truncated on two
# boundary slices rather than one. `_average_engine!` and the shared `_stencil_ranges`
# take a one-sided direction only; the centered traversal is separate, below, and both
# centered operators share it.
abstract type CenteredStencil <: GridDirection end

# Divides by the whole span the stencil covers, xᵢ₊₁ - xᵢ₋₁.
struct Centered <: CenteredStencil end

# Weights the two one-sided differences by the *opposite* spacings, which is what makes
# it second order on a non-uniform grid where `Centered` is first.
struct CrossWeighted <: CenteredStencil end

# --- Core Difference Computation ---
# @boundscheck rather than @assert: this runs once per grid point and the engine's
# loops are marked @inbounds, which elides the former and cannot elide the latter.
@inline function _get_h_val(h::AbstractVector, i::Int)
    @boundscheck 1 <= i <= length(h) || throw(BoundsError(h, i))
    return @inbounds h[i]
end
@inline _get_h_val(h::F, i::Int) where {F <: Function} = h(i)
# A ghost facet's padded spacings, an `NTuple{3, T}` (ghost_vector_operators.jl).
@inline _get_h_val(h::Tuple, i::Int) = h[i]

# The device kernels in `ext/BrambleKernelAbstractionsExt.jl` need, per grid point, exactly
# the boundary test `_stencil_ranges` (operators/stencil.jl) already encodes as index
# ranges: a forward stencil has no neighbour at the last point along the direction, a
# backward one at the first. Read here as a single index comparison instead of re-deriving a
# `CartesianIndices` split inside the kernel body. Shared by the difference and average
# engines, since both stencils are one-sided in exactly the same sense.
@inline _stencil_boundary_dim(::Forward, n::Int) = n
@inline _stencil_boundary_dim(::Backward, n::Int) = 1
@inline _stencil_boundary_dim(::Star, n::Int) = n

# The kernels take the point and its neighbour in that order, whichever direction the
# stencil runs, so that the engine can hand them `(cur, other)` without knowing which
# is which. `Val{false}` is an interior point, which has a neighbour; `Val{true}` is
# the one boundary slice that does not, where the stencil is truncated.
#
# Unscaled, h === nothing: the plain difference.
@inline @propagate_inbounds _compute_difference(
    ::Forward, ::Val{false}, cur, other, ::Nothing, i
) = other - cur
@inline @propagate_inbounds _compute_difference(
    ::Backward, ::Val{false}, cur, other, ::Nothing, i
) = cur - other
@inline @propagate_inbounds _compute_difference(::Forward, ::Val{true}, cur, ::Nothing, i) = -cur
@inline @propagate_inbounds _compute_difference(
    ::Backward, ::Val{true}, cur, ::Nothing, i
) = cur

@inline @propagate_inbounds _compute_difference(::Forward, ::Val{false}, cur, other, h, i) = (other - cur) /
                                                                                             _get_h_val(h, i)
@inline @propagate_inbounds _compute_difference(
    ::Backward, ::Val{false}, cur, other, h, i
) = (cur - other) / _get_h_val(h, i)

# The averaged spacing `(h_i + h_{i+1}) / 2` that `D̃` divides by and `Dc` twice, read off
# raw spacings `h` (the mesh's, or a ghost facet's tuple), written as `StarSpacings`
# computes it so both agree bit for bit. `i + 1` is in range on the interiors both read it
# on.
@inline @propagate_inbounds _star_h(h, i) = (_get_h_val(h, i) + _get_h_val(h, i + 1)) / 2

@inline @propagate_inbounds _compute_difference(::Star, ::Val{false}, cur, other, h, i) = (other - cur) /
                                                                                          _star_h(h, i)

# The finite-difference boundary case (zero) is the one `GridDirection` method below; the
# centered families' is the `CenteredStencil` method after it, which `CrossWeighted`
# overrides.

# The centered kernels take the three points of their stencil in grid order, rather than
# a point and its neighbour. `Centered` does not read the middle one; it is passed anyway
# so that both centered operators can share one traversal.
#
# `h` is the mesh's raw spacings, and the denominator twice the averaged spacing `D̃`
# divides by, because
#
#     x_{i+1} - x_{i-1} = h_i + h_{i+1} = 2 h*_i
@inline @propagate_inbounds _compute_difference(
    ::Centered, ::Val{false}, back, _, fwd, h, i
) = (fwd - back) / (2 * _star_h(h, i))

# The cross-weighted kernel needs the two spacings separately rather than their sum, so
# its `h` is the raw spacings themselves, the mesh's cached ones or a ghost facet's tuple:
#
#     D̽ₕ(u)(i) = [h_i (u_{i+1} - u_i) / h_{i+1} + h_{i+1} (u_i - u_{i-1}) / h_i]
#                / (h_i + h_{i+1})
#
# which is the backward differences at x_{i+1} and at x_i weighted by h_i and h_{i+1}
# respectively. Reading h[i+1] is in range because the interior stops at the last point
# that has a forward neighbour.
@inline @propagate_inbounds function _compute_difference(
        ::CrossWeighted, ::Val{false}, back, cur, fwd, h, i
)
    hᵢ = _get_h_val(h, i)
    hᵢ₊₁ = _get_h_val(h, i + 1)
    return (hᵢ * (fwd - cur) / hᵢ₊₁ + hᵢ₊₁ * (cur - back) / hᵢ) / (hᵢ + hᵢ₊₁)
end

# The one boundary method for every direction: Forward, Backward, Star or CenteredStencil alike
# have no stencil on a truncated slice, so all read zero there. `zero(cur)` rather than a
# literal keeps the element type of the grid. No ambiguity against the `::Nothing` methods
# above (the unscaled boundary case): those are more specific in both the direction and the
# `h` slot.
@inline @propagate_inbounds _compute_difference(::GridDirection, ::Val{true}, cur, h, i) = zero(cur)

# The two-sided (centred) engine's boundary call carries the one neighbour still on the
# grid, in addition to `cur` -- `Centered`/`D̃` (the latter, `Star`, routed through the
# one-sided engine and the fallback above; only `Centered` reaches this one) still have no
# stencil at a truncated end and read zero regardless, ignoring it. `CrossWeighted` overrides this
# below to use it (gpena/Bramble.jl#183).
@inline @propagate_inbounds _compute_difference(
    ::CenteredStencil, ::Val{true}, cur, neighbour, h, i
) = zero(cur)

# `D̽ₕ` has no missing-neighbour convention of its own to truncate to: with only one side
# of the stencil still on the grid, it collapses to the one-sided difference that side
# still defines -- the forward difference at the first point (`neighbour` is `u_2`) and
# the backward difference at the last (`neighbour` is `u_{n-1}`). The engine only ever
# calls this at `i == 1` or `i == n` (`_check_centered_points` guarantees they differ), so
# that comparison alone tells the two apart (gpena/Bramble.jl#183).
@inline @propagate_inbounds function _compute_difference(
        ::CrossWeighted, ::Val{true}, cur, neighbour, h, i
)
    hᵢ = _get_h_val(h, i)
    return i == 1 ? (neighbour - cur) / hᵢ : (cur - neighbour) / hᵢ
end

# --- The forward difference over the averaged spacing (D̃) ------------------------- #
#
#   D̃(uₕ)(i) = (u(xᵢ₊₁) - u(xᵢ)) / ((hᵢ + hᵢ₊₁) / 2)
#
# The forward difference divided by the averaged spacing rather than by the forward
# spacing. Away from the boundary that denominator is the width of the cell around xᵢ,
# so this and `D₊` differ only in what they scale by, but the averaged form is what makes
# the discrete integration-by-parts identity close.
#
# The denominator is read lazily off the mesh's cached spacings rather than stored: entry
# i needs `spacings[i]` and `spacings[i+1]`, so a vector of its own would be a third copy
# of the axis to keep in step with refinement, for two loads it already has.

"""
    StarSpacings(h)

Lazy view of the averaged spacings ``(h_i + h_{i+1})/2`` over a mesh's cached backward
spacings `h`, which is what [`D̃ₓ`](@ref) divides by.

Entry `i` reads `h[i]` and `h[i+1]`, so it is defined for `i < length(h)`. That is exactly
the range the forward stencil's interior covers; the last point has no forward neighbour
and the engine truncates it to zero without consulting this.
"""
struct StarSpacings{T, V <: AbstractVector{T}} <: AbstractVector{T}
    h::V
end

@inline Base.size(s::StarSpacings) = (length(s.h) - 1,)
@inline Base.@propagate_inbounds function Base.getindex(s::StarSpacings, i::Int)
    @boundscheck 1 <= i < length(s.h) || throw(BoundsError(s, i))
    return @inbounds (s.h[i] + s.h[i + 1]) / 2
end

"""
    star_spacings(Ωₕ::Mesh1D)

Returns the averaged spacings ``(h_i + h_{i+1})/2`` of `Ωₕ` as a [`StarSpacings`](@ref)
view over its cached backward spacings. Allocates nothing.

Away from the first point this equals [`half_spacing`](@ref)`(Ωₕ, i)`. At `i = 1` it does
not: the cached `h₁` repeats the first interval, so this gives ``x_2 - x_1`` where the cell
width gives half of it, the boundary cell being a half cell.
"""
@inline star_spacings(Ωₕ::Mesh1D) = StarSpacings(spacings(Ωₕ))

# Device kernels take `h` as a plain array or `nothing`, never a wrapper struct (a struct
# nesting a device array fails kernel compilation; see the module comment of
# `ext/BrambleKernelAbstractionsExt.jl`). `StarSpacings` is materialized here; every
# other `h` passes through.
@inline _resolve_device_spacing(::Nothing) = nothing
@inline _resolve_device_spacing(h::AbstractVector) = h
@inline function _resolve_device_spacing(h::StarSpacings)
    hv = h.h
    return (@view(hv[1:(end - 1)]) .+ @view(hv[2:end])) ./ 2
end

# The device kernels divide `D̃` and `Dc` by the materialised averaged spacing, `D̃` as a
# forward difference (gpena/Bramble.jl#1004), while the host engines take the raw spacings
# with `Star()` or `Centered()` and average them per point.
@inline _device_stencil(h, dir::GridDirection) = (_resolve_device_spacing(h), dir)
@inline _device_stencil(h::AbstractVector, ::Star) = (_resolve_device_spacing(StarSpacings(h)), Forward())
@inline _device_stencil(h::AbstractVector, dir::Centered) = (_resolve_device_spacing(StarSpacings(h)), dir)

# A centered stencil reads both neighbours, so it needs a point on each side and is
# undefined on a mesh with fewer than three points along the direction it differences.
# Without this the operator returns all zeros (every point being truncated), which is a
# plausible-looking answer to a question that has none, and the kind of silent result that
# halves a measured convergence order without failing anything. Thrown rather than
# asserted: this checks a caller argument, and an @assert reports a size mismatch as an
# AssertionError, which is not what a caller should have to catch.
@noinline function _throw_centered_too_few_points(dim::Int, n::Int)
    throw(
        ArgumentError(
        "a centered difference along direction $dim needs at least 3 points there, got $n",
    ),
    )
end

@inline function _apply_stencil!(
        vₕ::VectorElement{<:ScalarGridSpace},
        uₕ::VectorElement{<:ScalarGridSpace},
        h,
        dir::GridDirection,
        dim_val::Val
)
    out = vₕ.data
    _stencil_on!(locality(typeof(out)), execution_policy(space(uₕ)), out, uₕ.data, h, _grid_dims(uₕ), dir, dim_val)
    return nothing
end

# The device fork asks where the destination's storage lives (#1070): a device array takes
# the kernel launcher, which reads its device off that array, and anything else the host
# engine under the space's policy.
@inline function _stencil_on!(::DeviceLocality, pol, out, in_ref, h, dims, dir, dim_val)
    hd, dird = _device_stencil(h, dir)
    return _launch_stencil_engine!(out, in_ref, hd, dims, dird, dim_val)
end
@inline _stencil_on!(::HostLocality, pol, out, in_ref, h, dims, dir, dim_val) = _difference_engine!(
    pol, out, in_ref, h, dims, dir, dim_val)
# A host destination on a device space has neither a host engine for the policy nor a kernel
# that could write host memory: refuse it by name rather than with a `MethodError`.
@inline _stencil_on!(::HostLocality, ::GpuPolicy, out, in_ref, h, dims, dir, dim_val) = _throw_host_on_device(
    "a difference operator (D₋ₓ, D₊ₓ, D̃ₓ, Dcₓ, D̽ₓ, jumpₓ, ...)")

# Shared with the average operators' `_average_on!` (operators/average.jl).
@noinline function _throw_host_on_device(what::String)
    throw(
        ArgumentError(
        "$what was given a host-backed destination on a device-backed space: its storage " *
        "and the space's must both live on the device. Allocate the destination with " *
        "`similar` or `element` on the space instead.",
    ),
    )
end

# --- Deriving h and checking preconditions from a leaf's own submesh -------------- #
#
# Every scaled family of `difference.jl` (finite differences, D̃, Dc, D̽ₕ) shares one shape: derive `h`
# from the direction's submesh, check the direction's precondition on it, then apply the
# stencil. The direction alone says what `h` is and whether there is a precondition, so
# both are methods on it rather than functions threaded through as arguments: each call
# site still specializes to its own zero-allocation method, and `h` reaches the engine as
# the spacings array itself, never a callable (gpena/Bramble.jl#1062). The unscaled
# differences share `Forward()`/`Backward()` with `D₊`/`D₋` but divide by nothing, so they
# have an applicator of their own, `_apply_unscaled!`, rather than a direction of their own.

@inline _derivative_spacings(::Forward, sub) = forward_spacings_for_derivative(sub)
@inline _derivative_spacings(::Backward, sub) = backward_spacings_for_derivative(sub)
# `D̃` and `Dc` average the raw spacings per point; `D̽ₕ` weights by them.
@inline _derivative_spacings(::Union{Star, CenteredStencil}, sub) = spacings(sub)::AbstractVector

# A centered stencil needs a point on each side; shared by Dc and D̽ₕ, the two families that
# check it.
@inline function _check_centered_points(sub, dim::Int)
    npoints(sub) >= 3 || _throw_centered_too_few_points(dim, npoints(sub))
    return nothing
end

@inline _precheck(::GridDirection, sub, dim::Int) = nothing
@inline _precheck(::Union{Centered, CrossWeighted}, sub, dim::Int) = _check_centered_points(
    sub, dim)

# Each applicator is its checks, then `_apply_stencil!`, which checks nothing itself. The
# checks are functions of their own so that a composite runs them on every leaf before it
# writes any (`_apply_componentwise!`), and the scalar and composite paths share them.
@inline function _check_spaced(vₕ, uₕ, dir::GridDirection, ::Val{DIM}) where {DIM}
    # The direction check matters because a `Val` past the mesh dimension would otherwise
    # reach the stencil and fault or return all zeros. It comes before `_op_mesh(uₕ)(DIM)`:
    # on a 1D mesh `Ωₕ(2) === Ωₕ` passes, and the index `I[DIM]` faults only later.
    _check_stencil_dim(DIM, length(_grid_dims(uₕ)))
    _precheck(dir, _op_mesh(uₕ)(DIM), DIM)
    _check_no_alias(vₕ, uₕ)
    _check_same_grid(vₕ, uₕ)
    return nothing
end

@inline function _spaced_unchecked!(vₕ, uₕ, dir::GridDirection, dim_val::Val{DIM}) where {DIM}
    _apply_stencil!(vₕ, uₕ, _derivative_spacings(dir, _op_mesh(uₕ)(DIM)), dir, dim_val)
    return vₕ
end

@inline function _apply_spaced!(
        vₕ::VectorElement{<:ScalarGridSpace},
        uₕ::VectorElement{<:ScalarGridSpace},
        dir::GridDirection,
        dim_val::Val
)
    _check_spaced(vₕ, uₕ, dir, dim_val)
    return _spaced_unchecked!(vₕ, uₕ, dir, dim_val)
end

# The unscaled differences: the same stencil with `h = nothing`, so no submesh to read.
@inline function _check_unscaled(vₕ, uₕ, ::Val{DIM}) where {DIM}
    _check_stencil_dim(DIM, length(_grid_dims(uₕ)))
    _check_no_alias(vₕ, uₕ)
    _check_same_grid(vₕ, uₕ)
    return nothing
end

@inline function _apply_unscaled!(
        vₕ::VectorElement{<:ScalarGridSpace},
        uₕ::VectorElement{<:ScalarGridSpace},
        dir::GridDirection,
        dim_val::Val
)
    _check_unscaled(vₕ, uₕ, dim_val)
    _apply_stencil!(vₕ, uₕ, nothing, dir, dim_val)
    return vₕ
end

# A composite grid function is differenced one component at a time. A leaf's mesh is not
# necessarily the whole composite's, so `sub` (and whatever it derives) has to be
# re-evaluated per leaf rather than once from `uₕ` -- checking or fetching it once only
# validated leaf 1, and reused its value on every other leaf (gpena/Bramble.jl#79).
# The scalar methods' checks and writes do that for free, since each leaf is itself a
# scalar space; every leaf is checked before the first is written (gpena/Bramble.jl#1430).
@inline function _apply_spaced!(
        vₕ::VectorElement{<:CompositeGridSpace},
        uₕ::VectorElement{<:CompositeGridSpace},
        dir::GridDirection,
        dim_val::Val
)
    _apply_componentwise!(
        (v, u) -> _check_spaced(v, u, dir, dim_val),
        (v, u) -> _spaced_unchecked!(v, u, dir, dim_val), vₕ, uₕ
    )
    return vₕ
end

@inline function _apply_unscaled!(
        vₕ::VectorElement{<:CompositeGridSpace},
        uₕ::VectorElement{<:CompositeGridSpace},
        dir::GridDirection,
        dim_val::Val
)
    _apply_componentwise!(
        (v, u) -> _check_unscaled(v, u, dim_val),
        (v, u) -> _apply_stencil!(v, u, nothing, dir, dim_val), vₕ, uₕ
    )
    return vₕ
end

# --- Unified Difference Engine ---
# The serial engine, one-sided or centered, is `_difference_band!` (below) run as a single
# band, so the serial and banded sweeps are the same loops. `h` carries a type parameter on
# purpose. Julia does not specialise on an argument of function type unless the body calls
# it directly, and this body only forwards it. Without `H` the spacing callable stays boxed
# and each element pays a dynamic dispatch: measured 13768 us and 6.4 MB against 29 us and
# no allocation on a 100000-point 1D grid.
function _difference_engine!(
        out, in_ref, h::H, dims::NTuple{D, Int}, dir::GridDirection, dim_val::Val
) where {H, D}
    return _difference_band!(out, in_ref, h, dims, dir, dim_val, 1, 1)
end

# --- Centered traversal ---------------------------------------------------------- #
# A centered stencil reaches both ways, so its interior is the slice with a neighbour on
# each side and it truncates on two boundary slices rather than one. That is a different
# shape from `_stencil_ranges`, whose two-value result the one-sided engines and the
# average engine destructure, so it is written separately rather than folded in.
@inline function _centered_stencil_ranges(
        full_axes::NTuple{D, Any}, ::Val{DIM}
) where {D, DIM}
    interior = ntuple(
        d -> d == DIM ? ((first(full_axes[d]) + 1):(last(full_axes[d]) - 1)) : full_axes[d],
        Val(D)
    )
    lo = ntuple(
        d -> d == DIM ? (first(full_axes[d]):first(full_axes[d])) : full_axes[d], Val(D)
    )
    hi = ntuple(
        d -> d == DIM ? (last(full_axes[d]):last(full_axes[d])) : full_axes[d], Val(D)
    )
    return interior, lo, hi
end

#------------------------------------------------------------------------------------------#
# Policy-dispatched CPU stencil engines (gpena/Bramble.jl#356)
#
# `CpuSerial` runs the engine above, a single band. `CpuThreaded` cuts the grid into
# `Threads.nthreads()` static bands along its last axis (the single axis in 1D) and runs,
# per band, the same interior and boundary loops restricted to that slab. The
# interior/boundary split is along the differencing axis `DIM`, which is the banded axis
# only when `DIM == D`: a band's slab then still reads its neighbour across the band edge,
# which is safe because only the writes need to be disjoint, and each boundary slice falls
# in exactly one band. `CpuPolyester` reaches `_batch_run_bands!`, which
# `BramblePolyesterExt` fills by running the same `_difference_band!` per band.
# `CpuThreadTeams` runs `CpuThreaded`'s bands on the team (`_team_bands!`, utils/team.jl).
#------------------------------------------------------------------------------------------#

# `ranges` with its last axis cut down to `band`. Built from `first`/`last` rather than
# `intersect` so every slab has one concrete `UnitRange` type; an empty slab (a band
# missing the boundary slice, or a band of a grid shorter than the thread count) is an
# empty range and its loop does nothing.
@inline function _band_slab(ranges::NTuple{D, Any}, band::AbstractUnitRange) where {D}
    r = ranges[D]
    return (Base.front(ranges)..., max(first(r), first(band)):min(last(r), last(band)))
end

# How a band writes its value `v` at `idx`. `_Store()` writes it, as every difference
# engine does. `_AddScaled(s)` adds `s * v`, as the divergences and curls sum their
# directions into one array (operators/vector_calculus.jl); `s` is the `Int` sign `±1`, so
# `s * v` is `v` or `-v` exactly and an accumulated term is the very value a store writes.
struct _Store end
struct _AddScaled{S}
    s::S
end

@inline @propagate_inbounds _write!(::_Store, out, idx, v) = (out[idx] = v; nothing)
@inline @propagate_inbounds function _write!(w::_AddScaled, out, idx, v)
    out[idx] += w.s * v
    return nothing
end

# Whether a band runs its boundary pass. A store must, to write the truncated slices. An
# accumulation skips them: it always carries a spacing, and with one every family but
# `CrossWeighted` reads zero there (the unscaled `h === nothing` difference does not, but
# nothing accumulates it). Adding that zero would turn a stored `-0.0` into `0.0`.
# `CrossWeighted` takes a real one-sided difference at each end (gpena/Bramble.jl#183), so
# it accumulates there too.
@inline _writes_boundary(::_Store, ::GridDirection) = true
@inline _writes_boundary(::_AddScaled, ::GridDirection) = false
@inline _writes_boundary(::_AddScaled, ::CrossWeighted) = true

# Whether the boundary slices of `dir` over the spacing `h` are a constant zero, which a store
# leaves to `_zero_slice!`. The unscaled differences and `CrossWeighted` read the source there.
@inline _zero_boundary(::GridDirection, h) = true
@inline _zero_boundary(::Union{Forward, Backward}, ::Nothing) = false
@inline _zero_boundary(::CrossWeighted, h) = false

"""
    _zero_slice!(out, dims::NTuple{D, Int}, dim_val::Val, k::Int, band::AbstractUnitRange) -> Nothing

Zeroes the slice `I[DIM] == k` of the grid `dims`, restricted to `band` along the last axis.

It walks linear index ranges, with no `@simd` and no `CartesianIndices`. Enzyme's reverse of
a `@simd` loop that stores a constant over 3D `CartesianIndices` clears the shadow of part of
the slice only, and the gradient is silently wrong wherever `out` held active values
(gpena/Bramble.jl#1657).
"""
@inline function _zero_slice!(
        out, dims::NTuple{D, Int}, ::Val{DIM}, k::Int, band::AbstractUnitRange
) where {D, DIM}
    # The slice is one run of `stride` entries in each block of `stride * dims[DIM]`. `DIM`
    # may be any `Integer`, and `ntuple` takes an `Int` length only.
    dim = Int(DIM)
    stride = prod(ntuple(d -> dims[d], Val(dim - 1)))
    block = stride * dims[dim]
    if dim == D
        blocks = first(band) <= k <= last(band) ? (0:0) : (0:-1)
    else
        per = prod(ntuple(d -> dims[dim + d], Val(D - dim - 1)))
        blocks = ((first(band) - 1) * per):(last(band) * per - 1)
    end
    z = zero(eltype(out))
    @inbounds for o in blocks
        base = o * block + (k - 1) * stride
        for i in (base + 1):(base + stride)
            out[i] = z
        end
    end
    return nothing
end

"""
    _difference_band!(out, in_ref, h, dims::NTuple{D, Int}, dir::GridDirection, dim_val::Val, [w,] nbands::Int, b::Int) -> Nothing

Runs the difference loops for `dir` on the `b`-th of `nbands` slabs of the grid
cut along its last axis ([`_band_range`](@ref)). The slabs partition the grid, so running
every band, in any order or concurrently, writes every point of `out` exactly once with the
value the serial engine gives it.

The writer `w` (`_Store()` when omitted) says how each value lands in `out`: `_Store()`
writes it, `_AddScaled(s)` adds `s` times it, and then only where
`_writes_boundary` says the boundary slices take a value.
"""
@inline function _difference_band!(
        out, in_ref, h::H, dims::NTuple{D, Int}, dir::GridDirection, dim_val::Val,
        nbands::Int, b::Int
) where {H, D}
    return _difference_band!(out, in_ref, h, dims, dir, dim_val, _Store(), nbands, b)
end

@inline function _difference_band!(
        out, in_ref, h::H, dims::NTuple{D, Int}, dir::GridDirection, ::Val{DIM}, w::W,
        nbands::Int, b::Int
) where {H, D, DIM, W}
    li = LinearIndices(dims)
    step = _stencil_step(Val(DIM), Val(D))
    band = _band_range(axes(li, D), nbands, b)
    interior, slice = _stencil_ranges(axes(li), Val(DIM), dir)
    interior, boundary = _band_slab(interior, band), _band_slab(slice, band)

    @inbounds @simd for I in CartesianIndices(interior)
        idx, other = li[I], li[_neighbour(dir, I, step)]
        _write!(w, out, idx, _compute_difference(
            dir, Val(false), in_ref[idx], in_ref[other], h, I[DIM]
        ))
    end

    _writes_boundary(w, dir) || return nothing
    if w isa _Store && _zero_boundary(dir, h)
        _zero_slice!(out, dims, Val(DIM), first(slice[DIM]), band)
        return nothing
    end
    @inbounds @simd for I in CartesianIndices(boundary)
        idx = li[I]
        _write!(w, out, idx, _compute_difference(dir, Val(true), in_ref[idx], h, I[DIM]))
    end

    return nothing
end

@inline function _difference_band!(
        out, in_ref, h::H, dims::NTuple{D, Int}, dir::CenteredStencil, ::Val{DIM}, w::W,
        nbands::Int, b::Int
) where {H, D, DIM, W}
    li = LinearIndices(dims)
    step = _stencil_step(Val(DIM), Val(D))
    band = _band_range(axes(li, D), nbands, b)
    interior, lo, hi = _centered_stencil_ranges(axes(li), Val(DIM))
    interior, lo, hi = _band_slab(interior, band), _band_slab(lo, band), _band_slab(hi, band)

    @inbounds @simd for I in CartesianIndices(interior)
        idx = li[I]
        back, fwd = li[I - step], li[I + step]
        _write!(w, out, idx, _compute_difference(
            dir, Val(false), in_ref[back], in_ref[idx], in_ref[fwd], h, I[DIM]
        ))
    end

    _writes_boundary(w, dir) || return nothing
    if w isa _Store && _zero_boundary(dir, h)
        _zero_slice!(out, dims, Val(DIM), 1, band)
        _zero_slice!(out, dims, Val(DIM), dims[DIM], band)
        return nothing
    end
    @inbounds @simd for I in CartesianIndices(lo)
        idx, fwd = li[I], li[I + step]
        _write!(w, out, idx,
            _compute_difference(dir, Val(true), in_ref[idx], in_ref[fwd], h, I[DIM]))
    end

    @inbounds @simd for I in CartesianIndices(hi)
        idx, back = li[I], li[I - step]
        _write!(w, out, idx,
            _compute_difference(dir, Val(true), in_ref[idx], in_ref[back], h, I[DIM]))
    end

    return nothing
end

#------------------------------------------------------------------------------------------#
# Transposed and linearised band kernels
#
# `_difference_band!` is linear in `in_ref`: `out = A(h) in_ref`. A reverse-mode derivative
# rule needs `Aᵀ` applied to the cotangent of `out` and, when the spacing is differentiated
# too, the cotangent of `h`; a forward-mode rule needs the tangent through `h`. The three
# kernels below are plain loops over the bands `_difference_band!` cuts, each in gather form:
# every entry of the result is written by one band, so all bands may run concurrently.
#
# The weights of `A` are read off `_compute_difference` itself, evaluated on unit values.
# The kernel is linear in the grid values it takes, so `_compute_difference(dir, Val(false),
# 1, 0, h, k)` is the weight of `cur` in the output at index `k` along `DIM`, and so on. No
# family (one-sided, unscaled, `D̃`, `Dc`, `D̽ₕ`) needs a transposed formula of its own.
#------------------------------------------------------------------------------------------#

# The offsets along `DIM`, in grid points, at which `out[m]` reads `in_ref`.
@inline _difference_taps(::Forward) = (0, 1)
@inline _difference_taps(::Backward) = (0, -1)
@inline _difference_taps(::Star) = (0, 1)
@inline _difference_taps(::CenteredStencil) = (-1, 0, 1)

# Whether the point at index `k` of `n` along `DIM` has the neighbour a one-sided stencil
# reads: the interior of `_stencil_ranges`.
@inline _has_neighbour(::Forward, k::Int, n::Int) = k < n
@inline _has_neighbour(::Backward, k::Int, n::Int) = k > 1
@inline _has_neighbour(::Star, k::Int, n::Int) = k < n

# Whether `out[m]`, at index `k` of `n` along `DIM`, reads the spacing `h(k)`; the
# interiors of `D̃`, `Dc` and `D̽ₕ` read `h(k + 1)` as well.
@inline _reads_spacing(dir::Union{Forward, Backward, Star}, k::Int, n::Int) = _has_neighbour(
    dir, k, n)
@inline _reads_spacing(::CenteredStencil, k::Int, n::Int) = 1 < k < n
@inline _reads_spacing(::CrossWeighted, k::Int, n::Int) = true
@inline _reads_next_spacing(::GridDirection, k::Int, n::Int) = false
@inline _reads_next_spacing(dir::Star, k::Int, n::Int) = _has_neighbour(dir, k, n)
@inline _reads_next_spacing(::CenteredStencil, k::Int, n::Int) = 1 < k < n

# The weight of `in_ref[m + t * step]` in `out[m]`, with `m` at index `k` of `n` along `DIM`.
@inline @propagate_inbounds function _difference_weight(
        dir::Union{Forward, Backward, Star}, h, k::Int, n::Int, t::Int, ::Type{T}
) where {T}
    o, z = one(T), zero(T)
    if _has_neighbour(dir, k, n)
        t == 0 && return _compute_difference(dir, Val(false), o, z, h, k)
        t == last(_difference_taps(dir)) &&
            return _compute_difference(dir, Val(false), z, o, h, k)
        return z
    end
    t == 0 && return _compute_difference(dir, Val(true), o, h, k)
    return z
end

# A centred stencil's end point keeps the one neighbour still on the grid (`side`).
@inline @propagate_inbounds function _difference_weight(
        dir::CenteredStencil, h, k::Int, n::Int, t::Int, ::Type{T}
) where {T}
    o, z = one(T), zero(T)
    if 1 < k < n
        t == -1 && return _compute_difference(dir, Val(false), o, z, z, h, k)
        t == 0 && return _compute_difference(dir, Val(false), z, o, z, h, k)
        return _compute_difference(dir, Val(false), z, z, o, h, k)
    end
    side = k == 1 ? 1 : -1
    t == 0 && return _compute_difference(dir, Val(true), o, z, h, k)
    t == side && return _compute_difference(dir, Val(true), z, o, h, k)
    return z
end

"""
    _difference_band_adjoint!(d_in, d_out, h, dims::NTuple{D, Int}, dir::GridDirection, dim_val::Val, nbands::Int, b::Int) -> Nothing

The transpose of [`_difference_band!`](@ref), in gather form. For every point `j` of the
`b`-th of `nbands` slabs, adds to `d_in[j]` what `d_out` carries back through each output
that reads `in_ref[j]`: the one at `j` and its neighbours along `DIM`. Only the band owning
`j` writes `d_in[j]`, so every band may run concurrently. `d_out` is read, never cleared.
"""
@inline function _difference_band_adjoint!(
        d_in, d_out, h::H, dims::NTuple{D, Int}, dir::GridDirection, ::Val{DIM},
        nbands::Int, b::Int
) where {H, D, DIM}
    li = LinearIndices(dims)
    step = _stencil_step(Val(DIM), Val(D))
    n = dims[DIM]
    T = eltype(d_out)
    slab = _band_slab(axes(li), _band_range(axes(li, D), nbands, b))

    @inbounds for J in CartesianIndices(slab)
        k = J[DIM]
        acc = zero(T)
        for t in _difference_taps(dir)
            1 <= k - t <= n || continue
            acc += _difference_weight(dir, h, k - t, n, t, T) * d_out[li[J - t * step]]
        end
        d_in[li[J]] += acc
    end

    return nothing
end

# `out[m]` at the point `I`, index `k` of `n` along `DIM`, recomputed from `in_ref`, gives
# its partial derivatives in the spacings it reads, `(∂/∂h(k), ∂/∂h(k + 1))`. Called only
# where `_reads_spacing` holds. A one-sided stencil divides by the single spacing `h(k)`,
# so its partial is `-out[m] / h(k)`.
@inline @propagate_inbounds function _difference_spacing_partials(
        dir::Union{Forward, Backward}, in_ref, li, I, step, h, k::Int, n::Int
)
    v = _compute_difference(
        dir, Val(false), in_ref[li[I]], in_ref[li[_neighbour(dir, I, step)]], h, k)
    return (-v / _get_h_val(h, k), zero(v))
end

# `D̃` divides by `(h(k) + h(k + 1)) / 2` and `Dc` by twice that, so `out[m]` moves with
# either spacing as `-out[m] / (h(k) + h(k + 1))`.
@inline @propagate_inbounds function _difference_spacing_partials(
        dir::Star, in_ref, li, I, step, h, k::Int, n::Int
)
    v = _compute_difference(
        dir, Val(false), in_ref[li[I]], in_ref[li[_neighbour(dir, I, step)]], h, k)
    p = -v / (2 * _star_h(h, k))
    return (p, p)
end

@inline @propagate_inbounds function _difference_spacing_partials(
        dir::Centered, in_ref, li, I, step, h, k::Int, n::Int
)
    v = _compute_difference(dir, Val(false), in_ref[li[I - step]], in_ref[li[I]],
        in_ref[li[I + step]], h, k)
    p = -v / (2 * _star_h(h, k))
    return (p, p)
end

# `D̽ₕ`'s interior is `(hᵢ Δ₊ / hᵢ₊₁ + hᵢ₊₁ Δ₋ / hᵢ) / (hᵢ + hᵢ₊₁)` with `Δ₊ = u_{i+1} - u_i`
# and `Δ₋ = u_i - u_{i-1}`; its end points are one-sided differences over `h(k)`.
@inline @propagate_inbounds function _difference_spacing_partials(
        dir::CrossWeighted, in_ref, li, I, step, h, k::Int, n::Int
)
    cur = in_ref[li[I]]
    if 1 < k < n
        hᵢ, hᵢ₊₁ = _get_h_val(h, k), _get_h_val(h, k + 1)
        Δ₊, Δ₋ = in_ref[li[I + step]] - cur, cur - in_ref[li[I - step]]
        s = hᵢ + hᵢ₊₁
        v = (hᵢ * Δ₊ / hᵢ₊₁ + hᵢ₊₁ * Δ₋ / hᵢ) / s
        return ((Δ₊ / hᵢ₊₁ - hᵢ₊₁ * Δ₋ / hᵢ^2 - v) / s,
            (Δ₋ / hᵢ - hᵢ * Δ₊ / hᵢ₊₁^2 - v) / s)
    end
    neighbour = in_ref[li[k == 1 ? I + step : I - step]]
    v = _compute_difference(dir, Val(true), cur, neighbour, h, k)
    return (-v / _get_h_val(h, k), zero(v))
end

@inline function _dim_slice(full::NTuple{D, Any}, ::Val{DIM}, k::Int) where {D, DIM}
    return ntuple(d -> d == DIM ? (k:k) : UnitRange(full[d]), Val(D))
end

"""
    _difference_spacing_adjoint!(d_h, in_ref, d_out, h, dims::NTuple{D, Int}, dir::GridDirection, dim_val::Val, nbands::Int, b::Int) -> Nothing

The cotangent of the spacing values that [`_difference_band!`](@ref) reads, in gather form.
For every `q` of the `b`-th of `nbands` bands of `eachindex(d_h)`, adds to `d_h[q]` the sum,
over the outputs reading `h(q)` (the slice at `q` along `DIM`, and for `D̃`, `Dc` and `D̽ₕ`
the interior slice at `q - 1`), of `d_out` times the output's partial derivative in `h(q)`. `d_h` is
indexed as `h` is. Only the band owning `q` writes `d_h[q]`.
"""
@inline function _difference_spacing_adjoint!(
        d_h, in_ref, d_out, h::H, dims::NTuple{D, Int}, dir::GridDirection, ::Val{DIM},
        nbands::Int, b::Int
) where {H, D, DIM}
    li = LinearIndices(dims)
    step = _stencil_step(Val(DIM), Val(D))
    n = dims[DIM]

    @inbounds for q in _band_range(Base.OneTo(length(d_h)), nbands, b)
        acc = zero(eltype(d_h))
        if q <= n && _reads_spacing(dir, q, n)
            for I in CartesianIndices(_dim_slice(axes(li), Val(DIM), q))
                p = first(_difference_spacing_partials(dir, in_ref, li, I, step, h, q, n))
                acc += p * d_out[li[I]]
            end
        end
        if q > 1 && _reads_next_spacing(dir, q - 1, n)
            for I in CartesianIndices(_dim_slice(axes(li), Val(DIM), q - 1))
                p = last(_difference_spacing_partials(dir, in_ref, li, I, step, h, q - 1, n))
                acc += p * d_out[li[I]]
            end
        end
        d_h[q] += acc
    end

    return nothing
end

"""
    _difference_band_spacing_tangent!(d_out, in_ref, h, d_h, dims::NTuple{D, Int}, dir::GridDirection, dim_val::Val, nbands::Int, b::Int) -> Nothing

Adds to `d_out`, on the `b`-th of `nbands` slabs of the grid, the tangent of
[`_difference_band!`](@ref)'s output along the spacing tangent `d_h`, read as `h` is
(`_get_h_val`). Each point is written by the band owning it.
"""
@inline function _difference_band_spacing_tangent!(
        d_out, in_ref, h::H, d_h, dims::NTuple{D, Int}, dir::GridDirection, ::Val{DIM},
        nbands::Int, b::Int
) where {H, D, DIM}
    li = LinearIndices(dims)
    step = _stencil_step(Val(DIM), Val(D))
    n = dims[DIM]
    slab = _band_slab(axes(li), _band_range(axes(li, D), nbands, b))

    @inbounds for I in CartesianIndices(slab)
        k = I[DIM]
        _reads_spacing(dir, k, n) || continue
        p, p₊ = _difference_spacing_partials(dir, in_ref, li, I, step, h, k, n)
        δ = p * _get_h_val(d_h, k)
        _reads_next_spacing(dir, k, n) && (δ += p₊ * _get_h_val(d_h, k + 1))
        d_out[li[I]] += δ
    end

    return nothing
end

# `h::H` for the reason the engines above carry it: a spacing callable that is only
# forwarded is otherwise not specialised on.
@inline _difference_engine!(::CpuSerial, out, in_ref, h::H, dims, dir, dim_val) where {H} = _difference_engine!(
    out, in_ref, h, dims, dir, dim_val)
@inline _difference_engine!(
    pol::CpuThreaded, out, in_ref, h::H, dims, dir, dim_val) where {H} = _run_bands!(
    pol, _difference_band!, out, in_ref, h, dims, dir, dim_val)
@noinline _difference_engine!(
    pol::CpuPolyester, out, in_ref, h::H, dims, dir, dim_val) where {H} = _run_bands!(
    pol, _difference_band!, out, in_ref, h, dims, dir, dim_val)
@noinline _difference_engine!(
    pol::CpuThreadTeams, out, in_ref, h::H, dims, dir, dim_val) where {H} = _run_bands!(
    pol, _difference_band!, out, in_ref, h, dims, dir, dim_val)

#------------------------------------------------------------------------------------------#
# Device kernel launch stubs (gpena/Bramble.jl#94, #174)
#
# `_apply_stencil!` reaches these for a device-backed destination (`_stencil_on!`), instead of
# `_difference_engine!`'s scalar-indexing CPU sweep above, which a device array refuses.
# `ext/BrambleKernelAbstractionsExt.jl` fills in the two launchers with a
# `KernelAbstractions.@kernel` that calls the `_compute_difference` methods above at the
# boundary points and for every unscaled or cross-weighted difference. The scaled one-sided
# and centered interiors (`D₋ₓ`, `D₊ₓ`, `D̃ₓ`, `Dcₓ`) instead multiply by a reciprocal spacing
# computed once per launch, so on the device they can differ from the host's division in the
# last bit (the extension's "Reciprocal spacing" note). Without that extension loaded, the
# launcher throws a named diagnostic instead of failing several frames later on a scalar
# index.
#------------------------------------------------------------------------------------------#

# Deliberately untyped, matching the `_launch_restriction!`/`_launch_refine_indices!`
# fallback idiom (`operators/restriction.jl`, `src/mesh/mesh1d_metrics.jl`): the extension's
# methods are typed on `AbstractVector`/`Tuple`, and a fallback with the same signature
# would overwrite them instead of adding a genuinely more specific dispatch.
"""
    _launch_difference_onesided!(out::AbstractVector, in_ref, h, dims::Tuple, dir::GridDirection, dim_val::Val) -> Nothing

Fills `out` with the one-sided (`Forward`/`Backward`) difference of `in_ref` along the axis
`dim_val`, scaled by `h` when given (`nothing` for the unscaled difference), truncating the
one boundary slice with no neighbour to zero, matching `_compute_difference`'s
`GridDirection` methods. Runs via a `KernelAbstractions.@kernel` launch on `out`'s own device
(`get_backend(out)`), filled by `ext/BrambleKernelAbstractionsExt.jl`. The device counterpart of the one-sided branch of
`_difference_engine!`'s CPU sweep above.

# Throws
- `ErrorException`: no `KernelAbstractions` extension is loaded, so there is no device
  kernel to reach (`_throw_no_device_kernel`).
"""
function _launch_difference_onesided!(out, in_ref, h, dims, dir, dim_val)
    _throw_no_device_kernel(:difference, "_launch_difference_onesided!")
end

"""
    _launch_difference_centered!(out::AbstractVector, in_ref, h, dims::Tuple, dir::CenteredStencil, dim_val::Val) -> Nothing

Fills `out` with the centered (`Centered`/`CrossWeighted`) difference of `in_ref` along the
axis `dim_val`, scaled by `h`. At the two boundary slices it defers to `dir`'s own
`CenteredStencil` boundary rule in `_compute_difference` -- zero for `Centered`, the
one-sided difference the near side still defines for `CrossWeighted`. Runs via a
`KernelAbstractions.@kernel` launch on `out`'s own device. The device counterpart of the centered branch
of `_difference_engine!`'s CPU sweep above.

# Throws
- `ErrorException`: no `KernelAbstractions` extension is loaded (`_throw_no_device_kernel`).
"""
function _launch_difference_centered!(out, in_ref, h, dims, dir, dim_val)
    _throw_no_device_kernel(:difference, "_launch_difference_centered!")
end

# One-sided (`Forward`/`Backward`) and centered (`Centered`/`CrossWeighted`) stencils reach
# different launchers, the same split `_difference_engine!` itself makes above.
@inline function _launch_stencil_engine!(out, in_ref, h, dims, dir::GridDirection, dim_val)
    return _launch_difference_onesided!(out, in_ref, h, dims, dir, dim_val)
end
@inline function _launch_stencil_engine!(out, in_ref, h, dims, dir::CenteredStencil, dim_val)
    return _launch_difference_centered!(out, in_ref, h, dims, dir, dim_val)
end
