# ext/BrambleKernelAbstractionsExt.jl: the home for every device kernel in Bramble.
#
# Every `@kernel` lives here, and every one of them is
# written against `KernelAbstractions.Backend` alone -- never against `Metal.MtlVector` or
# any other concrete device array type. That is what makes them GPU-agnostic: a new GPU
# backend (CUDA, ROCm, oneAPI, ...) inherits every kernel in this file for free, simply by
# supplying one `ka_device` method (`src/utils/device_kernels.jl`) that names its own
# `KernelAbstractions.Backend`. `BrambleMetalExt` does exactly that for `Metal.MtlVector`.
#
# KernelAbstractions' own CPU backend is out of scope on purpose: the CPU sweeps in
# `src/utils/linear_algebra.jl` stay `@simd`/`Threads.@threads`/`Polyester.@batch`, untouched
# by this file.
#
# Mesh coordinate kernels. Every kernel below fills a
# device-backed `Mesh1D` vector (`pts`, `half_pts`, `spacings`, `half_spacings`, or the
# refined-points buffer) with exactly the arithmetic the CPU loop in `src/mesh/mesh1d.jl`
# already performs -- with one deliberate exception: every `* 0.5` becomes `/ 2`, since a
# `Float64` literal would force `Float64` arithmetic inside the kernel, and Apple Silicon
# GPUs do not support double precision at all (`metal_backend`'s own docstring). Dividing by
# the `Int` literal `2` promotes to the array's own float type instead, matching what the
# CPU path computes to within rounding, never forcing `Float64`.
#
# No `@compile_workload` here or in `BrambleMetalExt`: a kernel needs a device at precompile
# time, and `Metal.functional()` is `false` while precompiling (gpena/Bramble.jl#711).
module BrambleKernelAbstractionsExt

using Bramble: Bramble
using KernelAbstractions: KernelAbstractions, @kernel, @index, @Const, synchronize, get_backend

import Bramble:
                _launch_uniform_mesh1d_init!,
                _launch_half_points!,
                _launch_spacing!,
                _launch_half_spacing!,
                _launch_nonuniform_mesh1d_metrics!,
                _launch_refine_indices!,
                _gpu_for!,
                _gpu_scatter_for!,
                _launch_restriction!,
                _launch_restriction_scatter!,
                _launch_restriction_nd!,
                _launch_restriction_scatter_nd!,
                _launch_cell_average!,
                _launch_cell_average_scatter!,
                _launch_cell_average_nd!,
                _launch_cell_average_scatter_nd!,
                _launch_difference_onesided!,
                _launch_difference_centered!,
                _launch_average_engine!,
                _launch_spmv_csr!,
                _launch_spmm_csr!,
                _launch_dirichlet_rows_csr!,
                _launch_kron_fused!,
                _launch_fused_divergence!,
                _launch_fused_curl2d!,
                _launch_fused_curl3d!,
                _launch_fused_laplacian!,
                _launch_fused_strain_offdiag!,
                ka_synchronize

# ---------------------------------------------------------------------------
# Fused uniform mesh init: one kernel over `1:(n + 1)` fills
# points, spacings, half points and half spacings together, replacing a uniform point fill
# plus the three sequential launches below (`_launch_spacing!`, `_launch_half_points!`,
# `_launch_half_spacing!`) for a uniform device mesh. Every entry is closed-form arithmetic
# on `a`, `b`, `h` and `n` alone -- unlike `_half_points_kernel!`/`_half_spacing_kernel!` below,
# which read `pts`/`h` back from global memory, this kernel reads nothing. `src/mesh/mesh1d.jl`
# dispatches only the uniform, non-collapsed, device-backed, `n >= 2` case here; a
# non-uniform or host-backed mesh keeps going through the three kernels below.
# ---------------------------------------------------------------------------

@kernel function _uniform_mesh1d_init_kernel!(pts, half_pts, spacings, half_spacings, a, b, h, n)
    i = @index(Global)
    @inbounds begin
        if i <= n
            # the last node is `b` itself, not `a + (n - 1) * h` (gpena/Bramble.jl#695)
            pts[i] = i == n ? b : a + (i - 1) * h
            spacings[i] = h
            half_spacings[i] = (i == 1 || i == n) ? h / 2 : h
        end
        if i == 1
            half_pts[i] = a
        elseif i == n + 1
            half_pts[i] = b
        else
            half_pts[i] = a + (2i - 3) * h / 2
        end
    end
end

function _launch_uniform_mesh1d_init!(
        pts::AbstractVector, half_pts::AbstractVector, spacings::AbstractVector,
        half_spacings::AbstractVector, a, b, h, n::Int, dev
)
    _uniform_mesh1d_init_kernel!(dev)(pts, half_pts, spacings, half_spacings, a, b, h, n; ndrange = n + 1)
    return nothing
end

# ---------------------------------------------------------------------------
# `half_points!` (the CPU original is `half_points!(x::Array, Ωₕ)` in src/mesh/mesh1d.jl)
# ---------------------------------------------------------------------------

@kernel function _half_points_kernel!(x, @Const(pts), n)
    i = @index(Global)
    @inbounds if i == 1
        x[i] = pts[1]
    elseif i == n + 1
        x[i] = pts[n]
    else
        x[i] = (pts[i] + pts[i - 1]) / 2
    end
end

function _launch_half_points!(x::AbstractVector, pts, n::Int, dev)
    _half_points_kernel!(dev)(x, pts, n; ndrange = n + 1)
    return nothing
end

# ---------------------------------------------------------------------------
# `spacing!` (the CPU original is `spacing!(x::Array, Ωₕ)` in src/mesh/mesh1d.jl)
# ---------------------------------------------------------------------------

@kernel function _spacing_kernel!(x, @Const(pts), n)
    i = @index(Global)
    @inbounds if i == 1
        x[i] = pts[2] - pts[1]
    else
        x[i] = pts[i] - pts[i - 1]
    end
end

function _launch_spacing!(x::AbstractVector, pts, n::Int, dev)
    _spacing_kernel!(dev)(x, pts, n; ndrange = n)
    return nothing
end

# ---------------------------------------------------------------------------
# `half_spacing!` (CPU original: `half_spacing!(x::Array, Ωₕ)`, src/mesh/mesh1d.jl)
# ---------------------------------------------------------------------------

@kernel function _half_spacing_kernel!(x, @Const(h), n)
    i = @index(Global)
    @inbounds if i == 1
        x[i] = h[1] / 2
    elseif i == n
        x[i] = h[n] / 2
    else
        x[i] = (h[i] + h[i + 1]) / 2
    end
end

function _launch_half_spacing!(x::AbstractVector, h, n::Int, dev)
    _half_spacing_kernel!(dev)(x, h, n; ndrange = n)
    return nothing
end

# ---------------------------------------------------------------------------
# Fused non-uniform mesh metrics: one kernel over `1:(n + 1)` work
# items fills `spacings`, `half_pts` and `half_spacings` together from `pts` alone,
# replacing the three sequential launches above (`_launch_spacing!`, `_launch_half_points!`,
# `_launch_half_spacing!`) for a non-uniform device mesh. Each thread reads only its own
# 3-point local stencil of `pts` -- unlike `_half_spacing_kernel!` above, which reads
# `spacings` back from global memory, the interior half spacing here recomputes both
# adjacent spacings from `pts` directly, so `spacings` never has to be written to memory
# before this kernel can read it back. `src/mesh/mesh1d.jl` dispatches a non-uniform,
# non-collapsed, device-backed, `n >= 2` mesh here, at both construction and
# `set_points!`; the formula is correct for any coordinates, not only genuinely
# non-uniform ones, which is what lets `set_points!` (with no uniformity flag to branch
# on) use it unconditionally for a device destination.
# ---------------------------------------------------------------------------

@kernel function _nonuniform_mesh1d_metrics_kernel!(half_pts, spacings, half_spacings, @Const(pts), n)
    i = @index(Global)
    @inbounds begin
        if i <= n
            if i == 1
                h = pts[2] - pts[1]
                spacings[i] = h
                half_spacings[i] = h / 2
                half_pts[i] = pts[1]
            elseif i == n
                h = pts[i] - pts[i - 1]
                spacings[i] = h
                half_spacings[i] = h / 2
                half_pts[i] = (pts[i] + pts[i - 1]) / 2
            else
                # Sum the two already-rounded adjacent spacings and halve, the same
                # association `half_spacing!` (src/mesh/mesh1d.jl) uses --
                # `(spacing(i) + spacing(i + 1)) * 0.5` -- rather than the cheaper,
                # marginally more accurate two-point difference `(pts[i + 1] - pts[i - 1]) / 2`
                # this kernel used before. A fused kernel that changes results is not a
                # fusion: cross-backend bit-reproducibility is worth more here than the
                # half-ULP it costs.
                back = pts[i] - pts[i - 1]
                fwd = pts[i + 1] - pts[i]
                spacings[i] = back
                half_spacings[i] = (back + fwd) / 2
                half_pts[i] = (pts[i] + pts[i - 1]) / 2
            end
        end
        if i == n + 1
            half_pts[i] = pts[n]
        end
    end
end

function _launch_nonuniform_mesh1d_metrics!(
        half_pts::AbstractVector, spacings::AbstractVector, half_spacings::AbstractVector,
        pts::AbstractVector, n::Int, dev
)
    _nonuniform_mesh1d_metrics_kernel!(dev)(half_pts, spacings, half_spacings, pts, n; ndrange = n + 1)
    return nothing
end

# ---------------------------------------------------------------------------
# `_refine_indices!` (CPU original: `_refine_indices_fill!(::Array, ...)`, mesh/mesh1d.jl)
# ---------------------------------------------------------------------------

@kernel function _refine_indices_kernel!(new_points, @Const(old_points), N_old)
    i = @index(Global)
    @inbounds begin
        new_points[2i - 1] = old_points[i]
        if i < N_old
            new_points[2i] = (old_points[i] + old_points[i + 1]) / 2
        end
    end
end

function _launch_refine_indices!(new_points::AbstractVector, old_points, N_old::Int, dev)
    _refine_indices_kernel!(dev)(new_points, old_points, N_old; ndrange = N_old)
    return nothing
end

# ---------------------------------------------------------------------------
# The `GpuPolicy` device sweep seam
# (`src/utils/linear_algebra.jl`), and the two operators that evaluate a
# user-supplied function on the device -- `Rₕ!` (`src/operators/restriction.jl`) and
# `avgₕ!` (`src/operators/cell_average.jl`).
#
# Every kernel below takes its arrays -- the destination(s), the mesh's coordinate vector,
# a fixed-size `NTuple` of quadrature nodes/weights -- as separate, top-level kernel
# arguments, and the caller's function `f`/`g` as another top-level argument of its own.
# None of them are ever nested inside a wrapper struct passed as a single argument: checked
# against a real Metal device while designing this, a struct holding an `MtlVector` field
# fails to compile with `GPUCompiler.KernelError: passing non-bitstype argument` the moment
# it is a kernel argument, however small the wrapper -- only a *direct* array argument (or
# a `Tuple` of them, which `Adapt.jl` does convert element-wise) is adapted to the device's
# own array type before the kernel runs. This is why `_rule_kernel`'s `_RₕKernel`/
# `_AvgKernel` (wrapper structs over the `points`/`half_points` vectors and the indices)
# are CPU-only, and the device paths below are written from scratch against the mesh's own
# arrays instead.
# ---------------------------------------------------------------------------

# The context every launch of a user-supplied function (`_gpu_for!`, `_gpu_scatter_for!`,
# `Rₕ!`, `avgₕ!`) adds to whatever the compiler actually raised, so a closure that boxes a
# capture or allocates unexpectedly gets pointed at the reason rather than a bare wall of
# `GPUCompiler`/`KernelAbstractions` frames. Launchers with no user function (difference,
# average, divergence, curl, Laplacian, strain, SpMV, SpMM, Kronecker) let their errors
# surface as themselves: there the message would blame a function nobody supplied. Confirmed
# against a real Metal device: a closure boxing a `mutable struct` field fails to compile
# with a `GPUCompiler.InvalidIRError` reading "unsupported use of an undefined name" /
# "unsupported dynamic function invocation" for each offending call.
@noinline function _wrap_device_kernel_error(err, opname::String)
    return error(
        "$opname could not compile the supplied function to run on the device. A GPU " *
        "kernel evaluates it directly, so it must be free of heap allocation, dynamic " *
        "dispatch and boxed captures (a value from a Ref, a mutable struct field, or a " *
        "global variable) -- this is inherent to GPU compilation, not specific to " *
        "$opname. The underlying compiler error is:\n\n$(sprint(showerror, err))",
    )
end

# Launches `kernel(args...; ndrange)`, rewording any error through
# `_wrap_device_kernel_error`. `Vararg{Any, N}` and `K` force specialisation. A launch
# through it allocates a few dozen bytes more than the inline `try` it replaces (about
# 32-112 B on a ~2 KB Metal launch); positional `ndrange`, a tuple and `@noinline` all
# measured the same.
@inline function _guarded_launch(opname::String, kernel::K, args::Vararg{Any, N}; ndrange) where {K, N}
    try
        kernel(args...; ndrange = ndrange)
    catch err
        _wrap_device_kernel_error(err, opname)
    end
    return nothing
end

# --- the generic `_sweep_for!`/`_sweep_scatter_for!` seam ------------------ #
#
# `_sweep_for!`/`_sweep_scatter_for!` (`src/utils/linear_algebra.jl`)
# check locality before reaching here: only a `DeviceLocality` destination paired with a
# `GpuPolicy` dispatches to `_gpu_for!`/`_gpu_scatter_for!` below.

@kernel function _generic_for_kernel!(v, @Const(idxs), f)
    i = @index(Global)
    idx = @inbounds idxs[i]
    @inbounds v[idx] = f(idx)
end

function _gpu_for!(policy, v::AbstractArray, idxs, f)
    dev = get_backend(v)
    _guarded_launch("_gpu_for!", _generic_for_kernel!(dev), v, idxs, f; ndrange = length(idxs))
    return nothing
end

@kernel function _generic_scatter_kernel!(mats, @Const(idxs), g)
    i = @index(Global)
    idx = @inbounds idxs[i]
    vals = g(idx)
    Bramble._write_components!(mats, vals, idx)
end

function _gpu_scatter_for!(policy, mats::Tuple, idxs, g)
    dev = get_backend(mats[1])
    _guarded_launch(
        "_gpu_scatter_for!", _generic_scatter_kernel!(dev), mats, idxs, g; ndrange = length(idxs))
    return nothing
end

# --- the marker index list of a masked projection ----------------- #
#
# Every projection kernel below takes one more top-level argument, `sel`: `nothing` for an
# unmasked call, or a device `Int32` vector holding the linear grid indices of the marked
# points (gathered on the host from the mesh's own `BitVector`s by `project!`,
# `src/operators/projection.jl`). Thread `j` then writes grid index `sel[j]` instead
# of `j`, and the launch covers `length(sel)` threads rather than the whole grid, so the body
# of each kernel is the unmasked one unchanged. `nothing` is a singleton, so the unmasked
# specialisation compiles to exactly the kernel it was before. Off-region entries are zeroed
# by the caller before launch, not here.
@inline _selected(::Nothing, j) = j
@inline _selected(sel, j) = Int(@inbounds sel[j])

@inline _launch_range(::Nothing, n) = n
@inline _launch_range(sel, n) = length(sel)

# --- `Rₕ!` (src/operators/restriction.jl is the CPU original) --------------------- #

@kernel function _restriction_kernel!(v, @Const(pts), f, sel)
    i = _selected(sel, @index(Global))
    @inbounds v[i] = f(pts[i])
end

function _launch_restriction!(v::AbstractVector, pts::AbstractVector, f, dev, sel)
    _guarded_launch("Rₕ!", _restriction_kernel!(dev), v, pts, f, sel; ndrange = _launch_range(sel, length(v)))
    return nothing
end

@kernel function _restriction_scatter_kernel!(mats, @Const(pts), f, sel)
    i = _selected(sel, @index(Global))
    vals = f(@inbounds pts[i])
    Bramble._write_components!(mats, vals, i)
end

function _launch_restriction_scatter!(mats::Tuple, pts::AbstractVector, f, dev, sel)
    _guarded_launch(
        "Rₕ!", _restriction_scatter_kernel!(dev), mats, pts, f, sel; ndrange = _launch_range(sel, length(pts)))
    return nothing
end

# `D >= 2` counterparts: `pts` is a `Tuple` of `D`
# per-axis coordinate vectors (`points(Ωₕ::MeshnD)`), passed whole as one top-level kernel
# argument -- `Adapt.jl` converts a `Tuple` of arrays element-wise, unlike a struct nesting the same arrays. `idxs`
# (`indices(Ωₕ)`) is a bits `CartesianIndices`, so `idxs[i]` and `pts[d][I[d]]` are both
# ordinary arithmetic, not scalar array indexing. `f` still receives an `NTuple{D}`, per
# `Rₕ!`'s own docstring.
@kernel function _restriction_nd_kernel!(v, @Const(pts::NTuple{D}), @Const(idxs), f, sel) where {D}
    i = _selected(sel, @index(Global))
    I = @inbounds idxs[i]
    pt = ntuple(d -> (@inbounds pts[d][I[d]]), Val(D))
    @inbounds v[i] = f(pt)
end

function _launch_restriction_nd!(v::AbstractVector, pts::Tuple, idxs, f, dev, sel)
    _guarded_launch("Rₕ!", _restriction_nd_kernel!(dev), v, pts, idxs, f, sel; ndrange = _launch_range(sel, length(v)))
    return nothing
end

@kernel function _restriction_scatter_nd_kernel!(mats, @Const(pts::NTuple{D}), @Const(idxs), f, sel) where {D}
    i = _selected(sel, @index(Global))
    I = @inbounds idxs[i]
    pt = ntuple(d -> (@inbounds pts[d][I[d]]), Val(D))
    vals = f(pt)
    Bramble._write_components!(mats, vals, i)
end

function _launch_restriction_scatter_nd!(mats::Tuple, pts::Tuple, idxs, f, dev, sel)
    _guarded_launch(
        "Rₕ!", _restriction_scatter_nd_kernel!(dev), mats, pts, idxs, f, sel;
        ndrange = _launch_range(sel, length(idxs)))
    return nothing
end

# --- `avgₕ!` (src/operators/cell_average.jl is the CPU original) ------------------ #
#
# `Bramble._cell_average` is the exact quadrature the CPU sweep runs -- called here rather
# than duplicated, so the device and host answers stay identical by construction, not by
# two implementations agreeing.

@kernel function _cell_average_kernel!(v, @Const(x), nodes, wts, f, sel)
    i = _selected(sel, @index(Global))
    @inbounds v[i] = Bramble._cell_average(f, x, i, nodes, wts)
end

function _launch_cell_average!(v::AbstractVector, x::AbstractVector, nodes, wts, f, dev, sel)
    _guarded_launch(
        "avgₕ!", _cell_average_kernel!(dev), v, x, nodes, wts, f, sel; ndrange = _launch_range(sel, length(v)))
    return nothing
end

@kernel function _cell_average_scatter_kernel!(mats, @Const(x), nodes, wts, f, sel)
    i = _selected(sel, @index(Global))
    vals = Bramble._cell_average(f, x, i, nodes, wts)
    Bramble._write_components!(mats, vals, i)
end

function _launch_cell_average_scatter!(mats::Tuple, x::AbstractVector, nodes, wts, f, dev, sel)
    n = length(x) - 1
    _guarded_launch(
        "avgₕ!", _cell_average_scatter_kernel!(dev), mats, x, nodes, wts, f, sel; ndrange = _launch_range(sel, n))
    return nothing
end

# `D >= 2` counterparts: `half_points(Ωₕ::MeshnD) -> NTuple{D,AbstractVector}` is exactly
# the `x` shape `Bramble._cell_average`'s 2D/3D methods already take, so the kernel calls
# it unchanged with `x` (a `Tuple` of top-level device arrays) and `I` (a `CartesianIndex{D}`
# read from the bits `idxs` argument) -- same non-nesting rule as `_restriction_nd_kernel!`.
@kernel function _cell_average_nd_kernel!(v, @Const(x::NTuple{D}), @Const(idxs), nodes, wts, f, sel) where {D}
    i = _selected(sel, @index(Global))
    I = @inbounds idxs[i]
    @inbounds v[i] = Bramble._cell_average(f, x, I, nodes, wts)
end

function _launch_cell_average_nd!(v::AbstractVector, x::Tuple, idxs, nodes, wts, f, dev, sel)
    _guarded_launch(
        "avgₕ!", _cell_average_nd_kernel!(dev), v, x, idxs, nodes, wts, f, sel;
        ndrange = _launch_range(sel, length(v)))
    return nothing
end

@kernel function _cell_average_scatter_nd_kernel!(
        mats, @Const(x::NTuple{D}), @Const(idxs), nodes, wts, f, sel) where {D}
    i = _selected(sel, @index(Global))
    I = @inbounds idxs[i]
    vals = Bramble._cell_average(f, x, I, nodes, wts)
    Bramble._write_components!(mats, vals, i)
end

function _launch_cell_average_scatter_nd!(mats::Tuple, x::Tuple, idxs, nodes, wts, f, dev, sel)
    _guarded_launch(
        "avgₕ!", _cell_average_scatter_nd_kernel!(dev), mats, x, idxs, nodes, wts, f, sel;
        ndrange = _launch_range(sel, length(idxs)))
    return nothing
end

# --- Difference, jump and average operators (src/operators/difference.jl and
# src/operators/average.jl are the CPU originals) ---------------------------------- #
#
# `jump.jl` needs nothing of its own here: `jump_dim!`/`jump!` forward straight into
# `forward_difference_dim!`/`forward_difference!`, so the one-sided launcher below already
# covers it.
#
# Every kernel here launches over a flat linear `ndrange = length(out)`. It takes the
# *scalar* stride along `DIM` (`_axis_stride`, computed once on the host before the launch
# from `dims` and `DIM`, both compile-time `Val`s) and derives the point's own coordinate
# along `DIM` from one `fld`/`mod` pair, never a `CartesianIndex`. The boundary test is one
# index comparison, and the branch is an `ifelse` (a predicated select, not a divergent
# instruction stream): both the interior and boundary values are computed unconditionally,
# reading a clamped, always-in-bounds neighbour index when the true one would fall off the
# grid, and `ifelse` picks the one that matters. A data-dependent `if` on the axis
# coordinate splits Metal's memory transactions at the boundary, so every SIMD-group thread
# runs the identical instruction sequence regardless of where it sits on the grid.
#
# Every kernel calls the very `Bramble._compute_difference`/`Bramble._compute_average`
# methods the CPU sweep calls, so the device and host answers stay identical by construction
# for every family except the reciprocal-spacing case below. `h` arrives already resolved to
# either `nothing` or a plain top-level array by `Bramble._resolve_device_spacing`
# (`difference.jl`), never the `StarSpacings` wrapper, which, like any struct nesting a
# device array, fails kernel compilation.
#
# --- Launch shape ------------------------------------------------------------------------
#
# The flat `ndrange` with the default `workgroupsize` is the shipped launch. An explicit
# `workgroupsize` of 256, 512 or 1024 measures the same, and a 2D `ndrange = dims` with
# `workgroupsize` (16, 16), (32, 8) or the default is about 1.8x slower on Metal. `@index(Global)`
# under a 2D `ndrange` returns the same column-major linear index a flat `ndrange` gives, so
# only the launch differs. `benchmark/gpu_stencils.jl` reruns the workgroup-shape comparison.
#
# --- 32-bit index arithmetic -------------------------------------------------------------
#
# Apple GPUs are 32-bit native, so the `i_dim = mod(fld(idx - 1, s), n) + 1` recovery is
# done in `Int32`: `idx` is converted once at kernel entry, the launcher passes `n` and `s`
# as `Int32` so nothing widens back inside the kernel, and the result is converted to `Int`
# only where array indexing needs it. On a 3000x3000 non-uniform mesh this runs about four
# times faster than the default `Int` (`Int64`) version and is bitwise identical to it. A plain
# KernelAbstractions copy kernel of the same size shows that launch overhead and the flat
# `@index(Global)` pattern are not the cost. `benchmark/gpu_stencils.jl` reruns the
# comparison in its `_run_int32_index` section.
#
# Every launcher of an `Int32`-index kernel calls `Bramble._check_int32_extent` once on
# the host first: past `typemax(Int32)` entries the device-side conversion would fail where
# the host cannot see it, so the host refuses the launch with an `ArgumentError` instead.
#
# A "fraction of peak" figure anywhere in this file or its benchmarks uses the peak measured
# on this host (a plain KA copy kernel), not the hardware spec figure. Even that is a floor,
# because a stencil whose neighbour reads overlap between adjacent threads can measure above
# it when a read hits a cache line an adjacent thread already pulled. Read the ratios as how
# close a kernel gets to what a copy achieves, not as a fraction of a DRAM ceiling.
#
# --- Reciprocal spacing ------------------------------------------------------------------
#
# The one-sided differences (`D₋ₓ`/`D₊ₓ`) and `Centered` (`Dcₓ`) multiply by a reciprocal,
# `(cur - other) * invh[i_dim]`, rather than dividing by `h[i_dim]`: one multiply instead of
# one divide, same memory traffic. `invh` is a bulk `inv.(h)` recomputed fresh, once per
# launch, from whatever `h` the call was given (`_reciprocal_spacing` below), and never
# cached on the mesh: `h` is a per-*axis* array, and a mesh-level cache would not reach
# `D₊`'s or `Dc`'s `h`, which are not the mesh's own cached `spacings` field.
# `CrossWeighted` (`D̽`) reads two distinct raw spacings and combines them in a weighted
# average that is not a single reciprocal multiply, so its interior branch keeps calling
# `_compute_difference` (still a division). The average engine has no spacing at all (it
# divides by the literal constant 2) and needs none of this.
# ---------------------------------------------------------------------------

@inline _reciprocal_spacing(::Nothing) = nothing
@inline _reciprocal_spacing(h::AbstractVector) = inv.(h)

# The linear stride along axis `DIM` of a column-major `dims::NTuple{D,Int}` array: 1 for
# `DIM == 1`, `dims[1]` for `DIM == 2`, `dims[1] * dims[2]` for `DIM == 3`. `D` and `DIM` are both `Val`s here, so this loop unrolls
# to a handful of multiplications at compile time; it runs once on the host before a launch,
# never per thread inside a kernel. Returned as `Int32` directly (see the file-level note
# above): every kernel below takes `n`/`s` already narrowed, so nothing widens them back.
#
# `Int32(s)` throws (an ordinary `InexactError`, not a cryptic on-device one) once the
# stride itself -- the product of every axis before `DIM`, which for a 3D mesh's third axis
# is `dims[1] * dims[2]` -- exceeds `typemax(Int32)` (~2.1 billion): a mesh that large is far
# past anything this milestone's hardware (or a Float32 field's memory footprint) supports
# today, so this is a real but currently unreachable limit, named here rather than left to
# surface as an unexplained conversion error deep in a kernel launch.
@inline function _axis_stride(dims::NTuple{D, Int}, ::Val{DIM}) where {D, DIM}
    s = 1
    for d in 1:(DIM - 1)
        s *= dims[d]
    end
    s <= typemax(Int32) || error(
        "mesh too large for the Int32 device-index fast path: the linear stride along " *
        "axis $DIM is $s, past typemax(Int32) = $(typemax(Int32))",
    )
    return Int32(s)
end

# A compile-time choice between the two neighbour steps a one-sided stencil can take,
# resolved from `dir`'s own (concrete, zero-field) type -- never a per-thread branch on
# data, unlike the boundary test below.
@inline _signed_stride(::Bramble.Forward, s::Int32) = s
@inline _signed_stride(::Bramble.Backward, s::Int32) = -s

# The point's own coordinate along `DIM`, recovered from the flat `idx` in `Int32`
# arithmetic (the file-level note above this section is the why): `idx` itself stays
# whatever type `@index(Global)` gives (used for array indexing, where its width is not the
# bottleneck), only the division/modulo operands are narrowed. Returns an `Int32`; callers
# convert to `Int` only where `Bramble._compute_difference`/`_compute_average` (typed on a
# plain `Int` index, and never actually reading it in the boundary methods -- see below)
# need one.
@inline function _axis_coord32(idx, n::Int32, s::Int32)
    idx32 = Int32(idx)
    return mod(fld(idx32 - Int32(1), s), n) + Int32(1)
end

@kernel function _difference_onesided_kernel!(
        out, @Const(in_ref), h, invh, n::Int32, s::Int32, boundary_idx::Int32, dir, ::Val{DIM}
) where {DIM}
    idx = @index(Global)
    @inbounds begin
        i_dim32 = _axis_coord32(idx, n, s)
        is_boundary = i_dim32 == boundary_idx
        other_idx = ifelse(is_boundary, idx, idx + Int(_signed_stride(dir, s)))
        cur = in_ref[idx]
        other = in_ref[other_idx]
        i_dim = Int(i_dim32)
        interior_val = _onesided_interior(dir, cur, other, h, invh, i_dim)
        boundary_val = Bramble._compute_difference(dir, Val(true), cur, h, i_dim)
        out[idx] = ifelse(is_boundary, boundary_val, interior_val)
    end
end

# Unscaled (`h === nothing`, so `invh === nothing` too, `_reciprocal_spacing` below):
# no division ever appeared here, so this falls straight back to `_compute_difference`.
@inline _onesided_interior(
    dir::Bramble.GridDirection, cur, other, ::Nothing, ::Nothing, i) = Bramble._compute_difference(
    dir, Val(false), cur, other, nothing, i)
# Scaled: multiply by the reciprocal instead of dividing by `h` (see the file-level note
# above this kernel's definitions).
@inline _onesided_interior(::Bramble.Forward, cur, other, h, invh::AbstractVector, i) = (other - cur) *
                                                                                        (@inbounds invh[i])
@inline _onesided_interior(::Bramble.Backward, cur, other, h, invh::AbstractVector, i) = (cur - other) *
                                                                                         (@inbounds invh[i])

function _launch_difference_onesided!(
        out::AbstractVector, in_ref, h, dims::Tuple, dir, dim_val::Val{DIM}, dev) where {DIM}
    Bramble._check_int32_extent(length(out), "difference")
    n = dims[DIM]
    s = _axis_stride(dims, dim_val)
    invh = _reciprocal_spacing(h)
    boundary_idx = Int32(Bramble._stencil_boundary_dim(dir, n))
    _difference_onesided_kernel!(dev)(
        out, in_ref, h, invh, Int32(n), s, boundary_idx, dir, dim_val; ndrange = length(out)
    )
    return nothing
end

@kernel function _difference_centered_kernel!(
        out, @Const(in_ref), h, invh, n::Int32, s::Int32, dir, ::Val{DIM}
) where {DIM}
    idx = @index(Global)
    @inbounds begin
        i_dim32 = _axis_coord32(idx, n, s)
        is_lo = i_dim32 == Int32(1)
        is_hi = i_dim32 == n
        sInt = Int(s)
        back_idx = ifelse(is_lo, idx, idx - sInt)
        fwd_idx = ifelse(is_hi, idx, idx + sInt)
        cur = in_ref[idx]
        back = in_ref[back_idx]
        fwd = in_ref[fwd_idx]
        i_dim = Int(i_dim32)
        # `CrossWeighted`'s interior formula reads `h[i]` *and* `h[i + 1]`
        # (`_compute_difference`, difference.jl): at `i_dim == n` that second read is out of
        # bounds, even though the result is about to be discarded by the `ifelse` below --
        # every thread still evaluates it speculatively, branch-free. `i_interior` clamps to
        # `n - 1` only for that speculative read; `i_dim` itself (unclamped) is still what
        # `lo_val`/`hi_val` and the destination index use.
        i_interior = ifelse(is_hi, Int(n) - 1, i_dim)
        interior_val = _centered_interior(dir, back, cur, fwd, h, invh, i_interior)
        lo_val = Bramble._compute_difference(dir, Val(true), cur, fwd, h, i_dim)
        hi_val = Bramble._compute_difference(dir, Val(true), cur, back, h, i_dim)
        out[idx] = ifelse(is_lo, lo_val, ifelse(is_hi, hi_val, interior_val))
    end
end

# `Centered` (`Dc`) divides by `2 * h[i]`, `h` here already the averaged *star* spacing
# (`_device_stencil`, resolved before this launch): one multiply by `invh[i] / 2` replaces it.
@inline _centered_interior(dir::Bramble.Centered, back, cur, fwd, h, invh::AbstractVector, i) = (fwd - back) *
                                                                                                (@inbounds invh[i]) / 2
# `CrossWeighted` (`D̽`) reads two distinct raw spacings and combines them in a weighted
# average that is not a single reciprocal multiply (see the file-level note above); kept on
# `_compute_difference`, unchanged.
@inline _centered_interior(dir::Bramble.CrossWeighted, back, cur, fwd, h, invh, i) = Bramble._compute_difference(
    dir, Val(false), back, cur, fwd, h, i)

function _launch_difference_centered!(
        out::AbstractVector, in_ref, h, dims::Tuple, dir, dim_val::Val{DIM}, dev) where {DIM}
    Bramble._check_int32_extent(length(out), "difference")
    n = dims[DIM]
    s = _axis_stride(dims, dim_val)
    invh = _reciprocal_spacing(h)
    _difference_centered_kernel!(dev)(out, in_ref, h, invh, Int32(n), s, dir, dim_val; ndrange = length(out))
    return nothing
end

@kernel function _average_kernel!(
        out, @Const(in_ref), n::Int32, s::Int32, boundary_idx::Int32, dir, ::Val{DIM}) where {DIM}
    idx = @index(Global)
    @inbounds begin
        i_dim32 = _axis_coord32(idx, n, s)
        is_boundary = i_dim32 == boundary_idx
        other_idx = ifelse(is_boundary, idx, idx + Int(_signed_stride(dir, s)))
        cur = in_ref[idx]
        other = in_ref[other_idx]
        interior_val = Bramble._compute_average(dir, Val(false), cur, other)
        boundary_val = Bramble._compute_average(dir, Val(true), cur)
        out[idx] = ifelse(is_boundary, boundary_val, interior_val)
    end
end

function _launch_average_engine!(out::AbstractVector, in_ref, dims::Tuple, dir, dim_val::Val{DIM}, dev) where {DIM}
    Bramble._check_int32_extent(length(out), "average")
    n = dims[DIM]
    s = _axis_stride(dims, dim_val)
    boundary_idx = Int32(Bramble._stencil_boundary_dim(dir, n))
    _average_kernel!(dev)(out, in_ref, Int32(n), s, boundary_idx, dir, dim_val; ndrange = length(out))
    return nothing
end

# --- Row-parallel SpMV/SpMM for a device CSR matrix -- #
#
# `BrambleMetalExt`'s `mul!` methods for `MetalSparseMatrixCSR` call `_launch_spmv_csr!`/
# `_launch_spmm_csr!` with the matrix's raw `rowPtr`/`colVal`/`nzVal` arrays -- never the
# struct itself, per this file's own header comment -- so these kernels are written against
# `KernelAbstractions.Backend` alone and never see `Metal.MtlVector`. One work item owns one
# output row (SpMV) or one output entry of a row (SpMM), so there are no write conflicts and
# no atomics; the device is read off the destination array with `get_backend`, the same
# idiom `_gpu_for!` above uses, rather than threaded through as its own argument.

@kernel function _spmv_csr_kernel!(y, @Const(rowPtr), @Const(colVal), @Const(nzVal), @Const(x), α, β)
    row = @index(Global)
    @inbounds begin
        acc = zero(eltype(y))
        for k in rowPtr[row]:(rowPtr[row + 1] - 1)
            acc += nzVal[k] * x[colVal[k]]
        end
        y[row] = iszero(β) ? α * acc : α * acc + β * y[row]
    end
end

function _launch_spmv_csr!(y::AbstractVector, rowPtr, colVal, nzVal, x::AbstractVector, α, β)
    dev = get_backend(y)
    _spmv_csr_kernel!(dev)(y, rowPtr, colVal, nzVal, x, α, β; ndrange = length(y))
    return nothing
end

# Dirichlet rows of a device CSR matrix: `_dirichlet_bc_device!`
# (`src/assembly/dirichlet_constraints.jl`) hands over the raw arrays and the constrained
# rows, already checked there to store their diagonal where they have a diagonal column (a
# row past the last column matches no `colVal` and is only zeroed). One work item per
# constrained row; a row's entries are contiguous, so there are no write conflicts. The host
# `rows` is uploaded once, and the launch is synchronised because that upload reads host
# memory.

@kernel function _dirichlet_rows_csr_kernel!(nzVal, @Const(rowPtr), @Const(colVal), @Const(rows))
    i = @index(Global)
    @inbounds begin
        r = rows[i]
        for k in rowPtr[r]:(rowPtr[r + 1] - one(r))
            nzVal[k] = colVal[k] == r ? one(eltype(nzVal)) : zero(eltype(nzVal))
        end
    end
end

function _launch_dirichlet_rows_csr!(rowPtr, colVal, nzVal, rows::Vector)
    dev = get_backend(nzVal)
    rows_d = KernelAbstractions.allocate(dev, eltype(rows), length(rows))
    copyto!(rows_d, rows)
    _dirichlet_rows_csr_kernel!(dev)(nzVal, rowPtr, colVal, rows_d; ndrange = length(rows))
    synchronize(dev)
    return nothing
end

# `KroneckerLinearOperator` `mul!` as one fused kernel
# (`src/assembly/kronecker.jl`). One work item per entry `g` of `y`: it recovers its grid index
# from `dims`/`strides`, then sums every term's contribution -- the product of the term's
# diagonal entries at that index times, for its one sparse factor (if any) on axis `e`, the
# factor's row `i_e` against `x` along axis `e`, or `x[g]` itself for the mass term. Every
# 1D factor is symmetric, so row `i_e` is read from CSC column `i_e`. No write conflicts and
# no atomics. The per-term tuples are peeled recursively, so the term structure is resolved
# at compile time from the factor types (a vector is a diagonal, a tuple is CSC storage).

@inline _kron_pt_split(d::AbstractVector, i, ::Any) = (d[i], nothing)
@inline _kron_pt_split(sp::Tuple, i, stride) = (one(eltype(sp[3])), (sp, i, stride))

@inline _kron_pt_pick(::Nothing, ::Nothing) = nothing
@inline _kron_pt_pick(a, ::Nothing) = a
@inline _kron_pt_pick(::Nothing, b) = b

@inline _kron_pt_fold(::Tuple{}, ::Tuple{}, ::Tuple{}) = (true, nothing)
@inline function _kron_pt_fold(fs::Tuple, idx::Tuple, ss::Tuple)
    w, sp = _kron_pt_split(fs[1], idx[1], ss[1])
    wr, spr = _kron_pt_fold(Base.tail(fs), Base.tail(idx), Base.tail(ss))
    return (w * wr, _kron_pt_pick(sp, spr))
end

@inline _kron_pt_apply(::Nothing, x, g) = @inbounds x[g]
@inline function _kron_pt_apply(nb::Tuple, x, g)
    (colptr, rowval, nzval), i, stride = nb
    acc = zero(eltype(nzval))
    @inbounds for p in colptr[i]:(colptr[i + 1] - Int32(1))
        acc += nzval[p] * x[g + (rowval[p] - i) * stride]
    end
    return acc
end

@inline _kron_pt_terms(::Tuple{}, ::Tuple{}, x, g, idx, ss, acc) = acc
@inline function _kron_pt_terms(facs::Tuple, cs::Tuple, x, g, idx, ss, acc)
    w, nb = _kron_pt_fold(facs[1], idx, ss)
    acc += cs[1] * (w * _kron_pt_apply(nb, x, g))
    return _kron_pt_terms(Base.tail(facs), Base.tail(cs), x, g, idx, ss, acc)
end

@kernel function _kron_fused_kernel!(y, @Const(x), dims, strides, cs, facs, β, βzero)
    g = @index(Global) % Int32
    @inbounds begin
        idx = map((s, m) -> (g - Int32(1)) ÷ s % m + Int32(1), strides, dims)
        acc = _kron_pt_terms(facs, cs, x, g, idx, strides, zero(eltype(y)))
        y[g] = βzero ? acc : acc + β * y[g]
    end
end

function _launch_kron_fused!(y::AbstractVector, x::AbstractVector, dims, strides, cs, facs, β, βzero)
    # `Int32` index arithmetic, since 64-bit integer division is emulated on Apple GPUs:
    # `@index(Global) % Int32` wraps silently past `typemax(Int32)` entries, so the host
    # refuses that many first, with an `ArgumentError`. `length(y)` is `prod(dims)`.
    Bramble._check_int32_extent(length(y), "Kronecker mul!")
    dev = get_backend(y)
    dims32 = map(Int32, dims)
    strides32 = map(Int32, strides)
    _kron_fused_kernel!(dev)(y, x, dims32, strides32, cs, facs, β, βzero; ndrange = length(y))
    return nothing
end

@kernel function _spmm_csr_kernel!(C, @Const(rowPtr), @Const(colVal), @Const(nzVal), @Const(B), α, β)
    I = @index(Global, Cartesian)
    row = I[1]
    col = I[2]
    @inbounds begin
        acc = zero(eltype(C))
        for k in rowPtr[row]:(rowPtr[row + 1] - 1)
            acc += nzVal[k] * B[colVal[k], col]
        end
        C[row, col] = iszero(β) ? α * acc : α * acc + β * C[row, col]
    end
end

function _launch_spmm_csr!(C::AbstractMatrix, rowPtr, colVal, nzVal, B::AbstractMatrix, α, β)
    dev = get_backend(C)
    _spmm_csr_kernel!(dev)(C, rowPtr, colVal, nzVal, B, α, β; ndrange = size(C))
    return nothing
end

# --- Fused vector-calculus kernels -------------- #
#
# `src/operators/vector_calculus.jl`'s CPU engines accumulate one spatial direction
# (or, for the strain tensor's off-diagonal entries, one difference and the average composed
# onto it) per pass over the whole grid, scalar-indexing `out[idx] += ...` as they go -- which
# a device array refuses outright, and which even where it would not throw would round-trip
# global memory once per direction instead of once. Every kernel below instead reads each
# component array exactly once per grid point and accumulates every direction's contribution
# in registers before the one write to `out`, using the same direct-stride, branch-free-select
# idiom the difference/average kernels above do: `_onesided_term` is that idiom's shared
# building block (one truncatable one-sided term, scaled by a reciprocal spacing), and every
# kernel here is a small, explicit composition of it -- never a generic `NTuple{D}` loop
# hidden behind an extra abstraction, since `D` is always 1, 2 or 3.
#
# `h`/`hs`/`hbs`/`hss` arrive already resolved to plain top-level arrays by
# `Bramble._resolve_device_spacing`, exactly as the difference kernels' `h` does; the
# reciprocal is computed once per launch, from whatever array arrives, for the same reason
# and with the same measured payoff as the difference kernels' own reciprocal-spacing note
# above (this array is per-*axis*, not per-*grid-point*, so the extra broadcast is tiny next
# to the kernel it feeds). `n`/`s` are `Int32` throughout, for the same reason and with the
# same measured payoff as the difference kernels' own 64-bit-index-arithmetic note above:
# every one of these kernels does the identical `fld`/`mod` recovery per direction, so the
# fix is not specific to the two-array difference kernel it was isolated on.

@inline function _onesided_term(dir, u, invh, n::Int32, s::Int32, idx)
    @inbounds begin
        i_dim32 = _axis_coord32(idx, n, s)
        is_boundary = i_dim32 == Int32(Bramble._stencil_boundary_dim(dir, Int(n)))
        other_idx = ifelse(is_boundary, idx, idx + Int(_signed_stride(dir, s)))
        cur = u[idx]
        other = u[other_idx]
        return ifelse(is_boundary, zero(cur), _onesided_pure(dir, cur, other) * invh[Int(i_dim32)])
    end
end

@inline _onesided_pure(::Bramble.Forward, cur, other) = other - cur
@inline _onesided_pure(::Bramble.Backward, cur, other) = cur - other

# --- Divergence: divₕ (Backward) / div₊ₕ (Forward) --------------------------------------- #

@kernel function _fused_divergence1d_kernel!(out, @Const(u1), invh1, n1::Int32, s1::Int32, dir)
    idx = @index(Global)
    @inbounds out[idx] = _onesided_term(dir, u1, invh1, n1, s1, idx)
end

@kernel function _fused_divergence2d_kernel!(
        out, @Const(u1), @Const(u2), invh1, invh2, n1::Int32, n2::Int32, s1::Int32, s2::Int32, dir
)
    idx = @index(Global)
    @inbounds out[idx] = _onesided_term(dir, u1, invh1, n1, s1, idx) +
                         _onesided_term(dir, u2, invh2, n2, s2, idx)
end

@kernel function _fused_divergence3d_kernel!(
        out, @Const(u1), @Const(u2), @Const(u3), invh1, invh2, invh3, n1::Int32, n2::Int32, n3::Int32,
        s1::Int32, s2::Int32, s3::Int32, dir
)
    idx = @index(Global)
    @inbounds out[idx] = _onesided_term(dir, u1, invh1, n1, s1, idx) +
                         _onesided_term(dir, u2, invh2, n2, s2, idx) +
                         _onesided_term(dir, u3, invh3, n3, s3, idx)
end

function _launch_fused_divergence!(out::AbstractVector, comps::Tuple, hs::Tuple, dims::Tuple, dir, dev)
    Bramble._check_int32_extent(length(out), "divergence")
    D = length(dims)
    strides = ntuple(d -> _axis_stride(dims, Val(d)), Val(D))
    ns32 = ntuple(d -> Int32(dims[d]), Val(D))
    invhs = map(h -> inv.(h), hs)
    if D == 1
        _fused_divergence1d_kernel!(dev)(out, comps[1], invhs[1], ns32[1], strides[1], dir; ndrange = length(out))
    elseif D == 2
        _fused_divergence2d_kernel!(dev)(
            out, comps[1], comps[2], invhs[1], invhs[2], ns32[1], ns32[2], strides[1], strides[2], dir;
            ndrange = length(out)
        )
    else
        _fused_divergence3d_kernel!(
            dev)(
            out, comps[1], comps[2], comps[3], invhs[1], invhs[2], invhs[3], ns32[1], ns32[2], ns32[3],
            strides[1], strides[2], strides[3], dir; ndrange = length(out)
        )
    end
    return nothing
end

# --- Curl: curlₕ (Backward) / curl₊ₕ (Forward) -------------------------------------------- #

@kernel function _fused_curl2d_kernel!(
        out, @Const(u1), @Const(u2), invh1, invh2, n1::Int32, n2::Int32, s1::Int32, s2::Int32, dir
)
    idx = @index(Global)
    @inbounds out[idx] = _onesided_term(dir, u2, invh1, n1, s1, idx) -
                         _onesided_term(dir, u1, invh2, n2, s2, idx)
end

function _launch_fused_curl2d!(out::AbstractVector, u1, u2, h1, h2, dims::Tuple, dir, dev)
    Bramble._check_int32_extent(length(out), "curl")
    s1 = _axis_stride(dims, Val(1))
    s2 = _axis_stride(dims, Val(2))
    invh1 = inv.(h1)
    invh2 = inv.(h2)
    _fused_curl2d_kernel!(dev)(
        out, u1, u2, invh1, invh2, Int32(dims[1]), Int32(dims[2]), s1, s2, dir; ndrange = length(out)
    )
    return nothing
end

@kernel function _fused_curl3d_kernel!(
        out1, out2, out3, @Const(u1), @Const(u2), @Const(u3), invh1, invh2, invh3,
        n1::Int32, n2::Int32, n3::Int32, s1::Int32, s2::Int32, s3::Int32, dir
)
    idx = @index(Global)
    @inbounds begin
        out1[idx] = _onesided_term(dir, u3, invh2, n2, s2, idx) - _onesided_term(dir, u2, invh3, n3, s3, idx)
        out2[idx] = _onesided_term(dir, u1, invh3, n3, s3, idx) - _onesided_term(dir, u3, invh1, n1, s1, idx)
        out3[idx] = _onesided_term(dir, u2, invh1, n1, s1, idx) - _onesided_term(dir, u1, invh2, n2, s2, idx)
    end
end

function _launch_fused_curl3d!(out1, out2, out3, u1, u2, u3, h1, h2, h3, dims::Tuple, dir, dev)
    Bramble._check_int32_extent(length(out1), "curl")
    s1 = _axis_stride(dims, Val(1))
    s2 = _axis_stride(dims, Val(2))
    s3 = _axis_stride(dims, Val(3))
    invh1, invh2, invh3 = inv.(h1), inv.(h2), inv.(h3)
    _fused_curl3d_kernel!(dev)(
        out1, out2, out3, u1, u2, u3, invh1, invh2, invh3, Int32(dims[1]), Int32(dims[2]), Int32(dims[3]),
        s1, s2, s3, dir; ndrange = length(out1)
    )
    return nothing
end

# --- Laplacian: Δₕ ------------------------------------------------------------------------ #
#
# One direction's flux-difference term, speculatively evaluated at every point and masked
# rather than branched: `mask_hi` truncates the whole term to zero at the last slice along
# this direction (matching `_accumulate_laplacian!`'s CPU sweep, which never visits it at
# all), and every neighbour index and every `h`/`hs` index used only by a speculative read is
# clamped to a safe in-bounds value with `ifelse` when the true one would fall outside its
# own array -- `hs` (`star_spacings`, resolved) has `n - 1` entries, one fewer than `hb`, so
# it needs its own clamp at `i_dim == n`, not just `hb`'s.
#
# Division, not the reciprocal-multiply the difference/average/divergence/curl kernels above
# use: measured directly on a mildly non-uniform 1D mesh (spacing ratio ~2.8, nothing
# pathological), multiplying by `1 ./ hb` and `1 ./ hs` disagreed with the CPU (dividing)
# reference by up to 0.85% relative -- two orders of magnitude past `rtol = 1f-5` -- at
# ordinary interior points, not just where a spacing happens to be tiny. The Laplacian
# subtracts two flux terms that are individually much larger than their difference (a
# forward and a backward first difference, each divided by a spacing on the order of `1/n`,
# so each flux is `O(n)` while a smooth field's second difference is `O(1)`): that is
# catastrophic cancellation by construction, and it amplifies the one-ULP disagreement
# between `x / h` and `x * (1 / h)` into a difference orders of magnitude larger than either
# value alone. The difference/average/divergence/curl kernels have no such cancellation (each
# writes one first difference, not the difference of two comparably-sized ones), which is
# where their own reciprocal-spacing note's measurement actually applies -- it does not
# transfer here, and re-measuring on the Laplacian's own shape says so.
@inline function _laplacian_term(u, cur, hb, hs, n::Int32, s::Int32, idx)
    @inbounds begin
        i_dim32 = _axis_coord32(idx, n, s)
        mask_hi = i_dim32 != n
        mask_lo = i_dim32 != Int32(1)
        sInt = Int(s)
        fwd_idx = ifelse(mask_hi, idx + sInt, idx)
        back_idx = ifelse(mask_lo, idx - sInt, idx)
        i_dim = Int(i_dim32)
        hb_fwd_i = ifelse(mask_hi, i_dim + 1, i_dim)
        hs_i = ifelse(mask_hi, i_dim, Int(n) - 1) # `hs` has n - 1 entries; clamp only matters when discarded
        fwd_val = u[fwd_idx]
        back_val = u[back_idx]
        forward_flux = (fwd_val - cur) / hb[hb_fwd_i]
        backward_flux = mask_lo * (cur - back_val) / hb[i_dim]
        return mask_hi * (forward_flux - backward_flux) / hs[hs_i]
    end
end

@kernel function _fused_laplacian1d_kernel!(out, @Const(u), hb1, hs1, n1::Int32, s1::Int32)
    idx = @index(Global)
    @inbounds begin
        cur = u[idx]
        out[idx] = _laplacian_term(u, cur, hb1, hs1, n1, s1, idx)
    end
end

@kernel function _fused_laplacian2d_kernel!(
        out, @Const(u), hb1, hs1, hb2, hs2, n1::Int32, n2::Int32, s1::Int32, s2::Int32
)
    idx = @index(Global)
    @inbounds begin
        cur = u[idx]
        out[idx] = _laplacian_term(u, cur, hb1, hs1, n1, s1, idx) +
                   _laplacian_term(u, cur, hb2, hs2, n2, s2, idx)
    end
end

@kernel function _fused_laplacian3d_kernel!(
        out, @Const(u), hb1, hs1, hb2, hs2, hb3, hs3,
        n1::Int32, n2::Int32, n3::Int32, s1::Int32, s2::Int32, s3::Int32
)
    idx = @index(Global)
    @inbounds begin
        cur = u[idx]
        out[idx] = _laplacian_term(u, cur, hb1, hs1, n1, s1, idx) +
                   _laplacian_term(u, cur, hb2, hs2, n2, s2, idx) +
                   _laplacian_term(u, cur, hb3, hs3, n3, s3, idx)
    end
end

function _launch_fused_laplacian!(out::AbstractVector, u, hbs::Tuple, hss::Tuple, dims::Tuple, dev)
    Bramble._check_int32_extent(length(out), "Laplacian")
    D = length(dims)
    strides = ntuple(d -> _axis_stride(dims, Val(d)), Val(D))
    ns32 = ntuple(d -> Int32(dims[d]), Val(D))
    if D == 1
        _fused_laplacian1d_kernel!(dev)(
            out, u, hbs[1], hss[1], ns32[1], strides[1]; ndrange = length(out)
        )
    elseif D == 2
        _fused_laplacian2d_kernel!(
            dev)(
            out, u, hbs[1], hss[1], hbs[2], hss[2], ns32[1], ns32[2], strides[1], strides[2];
            ndrange = length(out)
        )
    else
        _fused_laplacian3d_kernel!(
            dev)(
            out, u, hbs[1], hss[1], hbs[2], hss[2], hbs[3], hss[3],
            ns32[1], ns32[2], ns32[3], strides[1], strides[2], strides[3]; ndrange = length(out)
        )
    end
    return nothing
end

# --- Strain tensor: εₕ, off-diagonal entries ---------------------------------------------- #
#
# `ε_ij = (M₋ᵢ(D₋ⱼ(uᵢ)) + M₋ⱼ(D₋ᵢ(uⱼ))) / 2`, `i != j` (the CPU docstring on `εₕ`,
# `src/operators/vector_calculus.jl`, has the full derivation). Composed directly
# rather than as a difference kernel followed by an average kernel: `D₋ⱼ(uᵢ)` truncates to
# zero exactly when its own `j`-coordinate is 1 (`mask_j`), and that truncation is shared by
# both points the backward average at `i`-coordinate reads (shifting along `i` never changes
# the `j`-coordinate, since `i != j`) -- so the average's own truncation (`mask_i`, at
# `i`-coordinate 1) and the difference's (`mask_j`) combine into the single product
# `mask_i & mask_j` gating the whole term, with no separate pass needed. `shift_i`/`shift_j`
# zero out (rather than branch away) whichever neighbour offset a mask disallows, so every
# one of `ui`/`uj`'s four reads stays in bounds regardless of where `idx` sits on the grid.
# `ε_ii` (the diagonal) needs none of this: it is exactly `D₋ᵢ(uᵢ)`, so it reuses
# `_launch_difference_onesided!` above rather than a kernel of its own
# (`vector_calculus.jl`'s `_strain_diag!`).

@kernel function _fused_strain_offdiag_kernel!(
        out, @Const(ui), @Const(uj), invh_i, invh_j, ni::Int32, nj::Int32, si::Int32, sj::Int32
)
    idx = @index(Global)
    @inbounds begin
        i_i32 = _axis_coord32(idx, ni, si)
        i_j32 = _axis_coord32(idx, nj, sj)
        mask_i = i_i32 != Int32(1)
        mask_j = i_j32 != Int32(1)
        together = mask_i & mask_j
        siInt, sjInt = Int(si), Int(sj)
        shift_i = ifelse(mask_i, siInt, 0)
        shift_j = ifelse(mask_j, sjInt, 0)
        idx_mi = idx - shift_i
        idx_mj = idx - shift_j
        idx_mimj = idx - shift_i - shift_j
        i_i, i_j = Int(i_i32), Int(i_j32)

        ui_00 = ui[idx]
        ui_mi = ui[idx_mi]
        ui_mj = ui[idx_mj]
        ui_mimj = ui[idx_mimj]
        uj_00 = uj[idx]
        uj_mi = uj[idx_mi]
        uj_mj = uj[idx_mj]
        uj_mimj = uj[idx_mimj]

        term1 = ifelse(together, ((ui_00 - ui_mj) + (ui_mi - ui_mimj)) * invh_j[i_j] / 2, zero(ui_00))
        term2 = ifelse(together, ((uj_00 - uj_mi) + (uj_mj - uj_mimj)) * invh_i[i_i] / 2, zero(uj_00))
        out[idx] = (term1 + term2) / 2
    end
end

function _launch_fused_strain_offdiag!(
        out::AbstractVector, ui, uj, hi, hj, dims::Tuple, dim_i::Val{I}, dim_j::Val{J}, dev
) where {I, J}
    Bramble._check_int32_extent(length(out), "strain")
    si = _axis_stride(dims, dim_i)
    sj = _axis_stride(dims, dim_j)
    invh_i = inv.(hi)
    invh_j = inv.(hj)
    _fused_strain_offdiag_kernel!(dev)(
        out, ui, uj, invh_i, invh_j, Int32(dims[I]), Int32(dims[J]), si, sj; ndrange = length(out)
    )
    return nothing
end

# --- Device-write synchronisation -- #
#
# No launcher above calls `synchronize(dev)` after launching: a kernel launch only enqueues
# onto the device's own command queue and returns, so a chain of them (`D₋ₓ` into `D₋ᵧ` into
# a sum, say) pipelines instead of blocking after each step. Kernels enqueued on the same
# queue still run in that queue's order, so one kernel reading what an earlier one wrote
# (the entire point of chaining operators) needs no synchronisation between them. Only code
# that leaves the queue and touches the array some other way needs a barrier first.
#
# `GpuKernel` is the only `GpuPolicy` that exists, and no `_launch_*!` here is ever reached
# under anything else, so no policy argument is threaded through to branch on.
# `ka_synchronize` below is that barrier, for the two kinds of caller that need one:
#
#   - a genuine host boundary, such as converting a device array to a host one
#     (`Array(...)`, `host_points`, ...), a host-side reduction or assertion, or anything
#     else that reads the array outside the device's own command queue;
#   - a write that reaches device memory through something other than a `@kernel` launch on
#     that queue, such as a plain `copyto!`, which queues a transfer like a kernel launch
#     does.
#     `_flush_device_scatter!` and `_zero_stored!` (`src/assembly/bilinear_traversal.jl`) are
#     this second kind: `_flush_device_scatter!` ends a device-resident matrix's assembly
#     with `copyto!(A.nzVal, mirror.nzval)` and calls `ka_synchronize` right after. That call
#     keeps `assemble`/`assemble!` from returning before the write lands, a race that shows
#     only at larger sizes over repeated assemblies.
#
# A host reduction is a boundary of the first kind without any extra call needed: `_dot`'s
# device method (`src/utils/linear_algebra.jl`) is `sum(conj.(u) .* v .* w)`, and fetching a
# `GPUArrays` reduction's result to a host scalar already forces the device to finish
# everything queued before it -- `innerₕ`/`normₕ` synchronise by returning a plain number,
# not by this file calling anything.
function ka_synchronize(x::AbstractArray)
    synchronize(get_backend(x))
    return nothing
end

end # module BrambleKernelAbstractionsExt
