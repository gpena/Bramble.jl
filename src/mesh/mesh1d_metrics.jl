# mesh1d_metrics.jl: the points, half points, spacings and half spacings of a 1D mesh, with
# the device kernel launch stubs behind them. The mesh type and its accessors stay in
# `mesh1d.jl`; point generation is in `mesh1d_points.jl`, building and refining in
# `mesh1d_build.jl`.

#------------------------------------------------------------------------------------------#
# Device kernel launch stubs (gpena/Bramble.jl#94, #174)
#
# A device-backed mesh (e.g. `MtlVector` storage) reaches a kernel only through the
# launchers below: the two fused metric kernels, from `_mesh` and `_fill_metrics!`, and
# `_refine_indices_fill!`'s non-`Array` method. Each launcher, implemented by
# `ext/BrambleKernelAbstractionsExt.jl` as a `KernelAbstractions.@kernel`, takes its device
# from the array it fills (`get_backend`). Without that extension loaded, the launcher
# throws a named diagnostic instead of failing several frames later on a scalar index.
#------------------------------------------------------------------------------------------#

@noinline function _throw_no_ka_mesh_kernel(fname::String)
    return error(
        "$fname requires KernelAbstractions.jl to fill a device-backed mesh vector. Add " *
        "`using KernelAbstractions` (and the package providing this backend's device, e.g. " *
        "`using Metal`) before constructing or refining a mesh on this backend.",
    )
end

# Deliberately untyped (matching the `ka_device(be)`/`metal_backend`/`_metal_backend`
# fallback idiom, `src/utils/device_kernels.jl`): the extension's method for each of these
# is typed on `AbstractVector`, and a fallback with the same signature would overwrite it
# instead of adding a genuinely more specific dispatch (method overwriting is an error during
# precompilation).
"""
    _launch_uniform_mesh1d_init!(pts, half_pts, spacings, half_spacings, a, b, h, n::Int) -> Nothing

Fills all four of a uniform mesh's arrays -- `pts`, `half_pts`, `spacings` and
`half_spacings` -- in a single `KernelAbstractions.@kernel` launch on `pts`'s own device,
over `1:(n + 1)` work items: `pts[i] = a + (i - 1) * h` except `pts[n] = b`, `spacings[i] = h`,
`half_spacings[i] = h / 2` at `i = 1` or `i = n` and `h` elsewhere, and `half_pts[i] = a`
at `i = 1`, `b` at `i = n + 1`, and the midpoint formula in between. The last point is `b`
itself, since `a + (n - 1) * h` can miss it by an ulp (gpena/Bramble.jl#695). Every entry
comes from `a`, `b`, `h` and `n` alone, with no read of `pts` itself: the point fill and
all three metric passes in one kernel for a uniform device mesh (gpena/Bramble.jl#303).

# Throws
- `ErrorException`: no `KernelAbstractions` extension is loaded, so there is no device
  kernel to reach (`_throw_no_ka_mesh_kernel`).
"""
function _launch_uniform_mesh1d_init!(pts, half_pts, spacings, half_spacings, a, b, h, n)
    _throw_no_ka_mesh_kernel("_launch_uniform_mesh1d_init!")
end

"""
    _launch_nonuniform_mesh1d_metrics!(half_pts, spacings, half_spacings, pts, n::Int) -> Nothing

Fills a non-uniform mesh's three derived arrays -- `spacings`, `half_pts` and
`half_spacings` -- in a single `KernelAbstractions.@kernel` launch on `half_pts`'s own
device, over `1:(n + 1)` work items, from `pts` alone: `spacings[i] = pts[i] - pts[i - 1]` (`pts[2] -
pts[1]` at `i = 1`); `half_pts[i] = (pts[i] + pts[i - 1]) / 2` for `2 <= i <= n`, with
boundary entries `pts[1]` at `i = 1` and `pts[n]` at `i = n + 1`; and `half_spacings[i] =
spacing(i) / 2` at `i = 1` or `i = n`, and, with `back = pts[i] - pts[i - 1]` and
`fwd = pts[i + 1] - pts[i]`, `half_spacings[i] = (back + fwd) / 2` elsewhere -- the same
association `half_spacing!` uses on its own already-rounded spacings, not the cheaper
two-point difference `(pts[i + 1] - pts[i - 1]) / 2`, so a device mesh matches the CPU one
bit for bit. It serves every device mesh with at least two points, uniform or not, once its
points are filled (gpena/Bramble.jl#305). Each thread reads only its own 3-point
local stencil of `pts`, so `spacings` never has to be written to device memory before
`half_spacings` can be computed from it.

# Throws
- `ErrorException`: no `KernelAbstractions` extension is loaded, so there is no device
  kernel to reach (`_throw_no_ka_mesh_kernel`).
"""
function _launch_nonuniform_mesh1d_metrics!(half_pts, spacings, half_spacings, pts, n)
    _throw_no_ka_mesh_kernel("_launch_nonuniform_mesh1d_metrics!")
end

"""
    _launch_refine_indices!(new_points::AbstractVector, old_points, N_old::Int) -> Nothing

Fills `new_points` (length `2 * N_old - 1`) with the refined mesh: `new_points[2i - 1] =
old_points[i]` copies each old point to its odd slot, and `new_points[2i] = (old_points[i] +
old_points[i + 1]) / 2` inserts the midpoint at the even slot for `i < N_old`, via a
`KernelAbstractions.@kernel` launch on `new_points`'s own device. The device counterpart of
`_refine_indices_fill!`'s CPU loop.

# Throws
- `ErrorException`: no `KernelAbstractions` extension is loaded (`_throw_no_ka_mesh_kernel`).
"""
_launch_refine_indices!(new_points, old_points, N_old) = _throw_no_ka_mesh_kernel("_launch_refine_indices!")

# Internal function to populate a vector `x` with grid point coordinates over a 1D interval `I`.
@inline function _points!(x, I::CartesianProduct{1}, unif::Bool)
    npts = length(x)
    T = eltype(I)
    a, b = extrema(I)

    # Handle the trivial case of a single point mesh. The point sits at the lower
    # bound of the interval (for a collapsed interval a == b, so this is the point itself).
    if npts == 1
        x .= a
        return nothing
    end

    if unif
        # For a uniform grid, calculate the constant step size `h`. The arithmetic runs in
        # the wider of the set and storage eltypes, then rounds once into `x`: a narrower
        # set eltype would tie neighbours that `eltype(x)` keeps apart, and a narrower
        # storage eltype would drift from the correctly rounded nodes and lose symmetry.
        # The device kernel computes in the storage eltype instead, since Metal has no
        # Float64: its nodes may differ from these by about 1-2 eps of the largest
        # endpoint in absolute terms (many ulp near 0), and a symmetric interval need
        # not give a symmetric device mesh.
        S = promote_type(T, eltype(x))
        aₛ, bₛ = convert(S, a), convert(S, b)
        h = (bₛ - aₛ) / (npts - 1)
        @simd ivdep for i in eachindex(x)
            x[i] = aₛ + (i - 1) * h
        end
        # `aₛ + (npts - 1) * h` can miss `b` by an ulp, so an equality marker such as
        # `x -> x == b` would mark nothing: pin the last node (gpena/Bramble.jl#695).
        x[npts] = bₛ
    else
        # For a non-uniform grid, first generate points in the canonical interval [0, 1].
        x[1] = zero(T)
        x[npts] = one(T)

        v = view(x, 2:(npts - 1))
        _generate_random_points!(v)

        @. x = a + x * (b - a)

        # `a + 1 * (b - a)` can miss `b` by an ulp: pin both ends (gpena/Bramble.jl#695).
        x[1] = a
        x[npts] = b

        # Redraw any interior point the draw or the map left equal to a neighbour.
        _redraw_tied_points!(x, a, b)
    end
    return nothing
end

@inline function half_points!(x::Array, Ωₕ)
    n = npoints(Ωₕ)
    pts = points(Ωₕ)

    # The first and last half-points are set to the boundary points. This is a common
    # convention in finite volume methods for defining boundary control volumes.
    x[1] = pts[1]
    x[n + 1] = pts[n]

    @simd ivdep for i in 2:n
        x[i] = (pts[i] + pts[i - 1]) * 0.5
    end

    return nothing
end

# Fills `x` with the backward spacings of `Ωₕ`. Must run before half_spacing!, which
# reads them back through `spacing`.
@inline function spacing!(x::Array, Ωₕ::_Mesh1DLike)
    pts = points(Ωₕ)
    n = length(pts)
    T = eltype(Ωₕ)

    if is_collapsed(Ωₕ) || n < 2
        fill!(x, zero(T))
        return nothing
    end

    # The boundary convention: the first point has no interval behind it, so it repeats
    # the first interval instead. Hoisted out of the loop, as `half_points!` and `half_spacing!`
    # do for their own boundary entries.
    @inbounds begin
        x[1] = pts[2] - pts[1]
        @simd for i in 2:n
            x[i] = pts[i] - pts[i - 1]
        end
    end

    return nothing
end

@inline function half_spacing!(x::Array, Ωₕ)
    n = npoints(Ωₕ)

    # The boundary cell widths are defined as half of the spacing of the first/last interval.
    x[1] = spacing(Ωₕ, 1) * 0.5
    x[n] = spacing(Ωₕ, n) * 0.5

    # For interior points, the cell width is the average of the spacings of the two adjacent intervals.
    # This corresponds to the distance between the cell's half-points.
    @simd ivdep for i in 2:(n - 1)
        x[i] = (spacing(Ωₕ, i) + spacing(Ωₕ, i+1)) * 0.5
    end

    return nothing
end

# Fused device counterpart of `spacing!` + `half_points!` + `half_spacing!` together
# (gpena/Bramble.jl#305): one kernel launch fills `spacings`, `half_pts` and
# `half_spacings` from `pts` alone, over `1:(n + 1)` work items, reading only each thread's
# own 3-point local stencil of `pts`. Reached through `_fill_metrics!` for any device-backed
# mesh with at least two points -- the formula is correct whether or not the points happen
# to be evenly spaced.
@inline function _nonuniform_mesh1d_metrics!(Ωₕ::_Mesh1DLike)
    n = npoints(Ωₕ)
    pts = points(Ωₕ)
    _launch_nonuniform_mesh1d_metrics!(half_points(Ωₕ), spacings(Ωₕ), half_spacings(Ωₕ), pts, n)
    return nothing
end

# Fills the three derived arrays of `Ωₕ` from its points; the one place the host, fused and
# constant cases are chosen, for `_mesh` and `_set_points_geometry!`. Host storage runs the
# CPU loops, spacings first since `half_spacing!` reads them. A device mesh with one point
# needs no kernel: its spacings and cell widths are 0 and both half points are the point.
# Any other device mesh takes the fused kernel.
@inline function _fill_metrics!(Ωₕ::_Mesh1DLike)
    pts = points(Ωₕ)
    if pts isa Array
        spacing!(spacings(Ωₕ), Ωₕ)
        half_points!(half_points(Ωₕ), Ωₕ)
        half_spacing!(half_spacings(Ωₕ), Ωₕ)
    elseif length(pts) <= 1
        fill!(spacings(Ωₕ), 0)
        fill!(half_spacings(Ωₕ), 0)
        half_points(Ωₕ) .= pts
    else
        _nonuniform_mesh1d_metrics!(Ωₕ)
    end
    return nothing
end
