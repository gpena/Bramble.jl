#===========================================================================#
# The restriction operator Rₕ.
#
# Evaluates a function at the grid points. It lives with the other operators rather
# than with the element it produces, alongside the stencil families and avgₕ.
#===========================================================================#

########################
#                      #
# Restriction operator #
#                      #
########################

"""
    Rₕ!(uₕ::VectorElement, f; markers = ()) -> VectorElement

In-place version of the restriction operator [`Rₕ`](@ref). Evaluates `f` at the
grid points and writes the result into `uₕ`. Returns `uₕ`.

# Arguments

  - `uₕ::VectorElement`: pre-allocated element to write into.
  - `f`: function of one grid point. It receives a scalar on a 1D mesh and an
    `NTuple{D}` on a `D`-dimensional one, never an `SVector`.

# Keywords

  - `markers::NTuple{N,Symbol}`: restrict evaluation to the named marked
    regions, leaving every other entry zero. Several markers act as a union.

# Examples

```julia
Rₕ!(uₕ, x -> sin(x))                  # 1D: x is a Float64
Rₕ!(uₕ, x -> sin(x[1]) * cos(x[2]))   # 2D: x is a Tuple{Float64,Float64}

# only the points carrying the :left marker; the rest stay zero
Rₕ!(uₕ, x -> 1.0; markers = (:left,))
```

On a Metal (or other device) backend, `f` runs *on the device*, evaluated once per grid
point inside a compiled kernel (gpena/Bramble.jl#94, #174). It must therefore be
GPU-compilable: `x -> sin(x[1])` is, but a closure boxing a captured value (a `Ref`, a
`mutable struct` field, a global variable) or calling a function the device compiler cannot
inline is not, and fails at kernel-compile time with a `GPUCompiler.InvalidIRError` naming
the offending call -- inherent to GPU execution, not specific to `Rₕ!`. A masked call
(`markers` non-empty) runs the same kernel over just the marked points, after zeroing `uₕ`
on the device (gpena/Bramble.jl#297).

For an `N`-component element either shape of `f` works and both give the same result;
the single vector-valued function is evaluated once per grid point when every
component shares the same mesh, whereas the tuple always evaluates each component
function separately. On a heterogeneous composite, components built over different
meshes, the single-function form is instead re-evaluated once per component, since
there is no grid point shared by every component to evaluate it at only once:

```julia
Rₕ!(uₕ, (f₁, f₂))                     # one function per component
Rₕ!(uₕ, x -> (f₁(x), f₂(x)))          # one function returning all components
```

A tuple holds one function per leaf component (depth-first on a nested composite); any
other length throws a `DimensionMismatch`. A single function returns one value per leaf,
and any other count throws a `DimensionMismatch` too.

See also: [`Rₕ`](@ref), [`avgₕ!`](@ref), [`element`](@ref)
"""
@inline Rₕ!(uₕ::VectorElement{<:ScalarGridSpace}, f::F) where {F} = project!(uₕ, PointValue(f))
@inline Rₕ!(uₕ::VectorElement{<:CompositeGridSpace}, f::F) where {F} = project!(uₕ, PointValue(f))
@inline Rₕ!(uₕ::VectorElement{<:CompositeGridSpace}, f::Tuple) = project!(uₕ, map(PointValue, f))

# A named kernel rather than a closure over `f`, `x`, `idxs` (gpena/Bramble.jl#64). It holds
# `points(Ωₕ)` rather than the mesh so `CpuPolyester` can split it (gpena/Bramble.jl#503);
# `_condition_point` builds the point.
# Device paths never build it (`_launch_restriction!` below).
struct _RₕKernel{F, X, IX}
    f::F
    x::X
    idxs::IX
end
_splits_kernel(::Type{<:_RₕKernel{F}}) where {F} = isbitstype(F)

@inline (k::_RₕKernel)(i) = k.f(_condition_point(k.x, k.idxs[i]))

# The plain methods above ensure that unmasked restriction calls (the primary path during
# time stepping) resolve directly without invoking Julia's keyword argument dispatch
# machinery. They take precedence over the generic `uₕ::VectorElement` keyword method for
# concrete scalar and composite elements.
#
# `PointValue`'s side of the `project!` contract (`operators/projection.jl`). The same
# kernel serves the scalar and the scattered case: `f` returns a scalar on a scalar space
# and the leaves' tuple on a composite one, which is exactly what each sweep wants.
@inline _rule_kernel(rule::PointValue, sp) = _RₕKernel(rule.f, points(mesh(sp)), indices(mesh(sp)))

@inline _rule_component(rule::PointValue, k) = PointValue(pt -> rule.f(pt)[k])

#------------------------------------------------------------------------------------------#
# Device kernel launch stubs (gpena/Bramble.jl#94, #174)
#
# `PointValue`'s side of the `_device_project!` contract (`operators/projection.jl`),
# keyed on `DeviceLocality` so `project!`'s locality-based dispatch reaches it: `rule.f` is
# evaluated directly against the mesh's own coordinate arrays `points(Ωₕ)`, through the
# launcher below, which `ext/BrambleKernelAbstractionsExt.jl` implements as a
# `KernelAbstractions.@kernel`. Without that extension loaded, the launcher throws a named
# diagnostic instead of failing several frames later on a scalar index.
#------------------------------------------------------------------------------------------#

# The one refusal every launcher fallback and device guard of `operators/` throws, in the
# message and exception type of its family (`what`; `fname` names the operator or launcher
# that was reached). The `KernelAbstractions` messages (`_NO_KA_ACTIONS`) say the extension
# is missing, the `no device kernel yet` ones that the operator has no device path at all.
# Only the shift throws an `ArgumentError`.
@noinline function _throw_no_device_kernel(what::Symbol, fname::AbstractString = "")
    haskey(_NO_KA_ACTIONS, what) && throw(_no_ka_error(what, fname))
    throw(_no_device_kernel_error(Val(what), fname))
end

# What each launcher fallback was asked to do, and what the message tells the caller to
# call: the two halves of its sentence, the first ending in the article.
const _NO_KA_ACTIONS = (
    projection = ("fill a", "Rₕ!/Rₕ"),
    average = ("apply an average operator to a", "it"),
    difference = ("apply a difference operator to a", "it"),
    vector_calculus = ("apply a vector-calculus operator to a", "it")
)

function _no_ka_error(what::Symbol, fname)
    action, callee = _NO_KA_ACTIONS[what]
    return ErrorException(
        "$fname requires KernelAbstractions.jl to $action device-backed VectorElement. " *
        "Add `using KernelAbstractions` (and the package providing this backend's device, " *
        "e.g. `using Metal`) before calling $callee on this backend.",
    )
end

function _no_device_kernel_error(::Val{:centered}, fname)
    return ErrorException(
        "$fname has no device kernel yet: the centered vector-calculus operators run on " *
        "host arrays only. Apply it to a host-backed grid function instead.",
    )
end
function _no_device_kernel_error(::Val{:star}, fname)
    return ErrorException(
        "$fname has no device kernel yet: the tilde vector-calculus operators and the " *
        "forward strain run on host arrays only. Apply it to a host-backed grid function " *
        "instead.",
    )
end
function _no_device_kernel_error(::Val{:centered_average}, fname)
    return ErrorException(
        "the centered average (Mcₓ, Mcᵧ, Mc₂, Mcₕ) has no device kernel yet; apply it to " *
        "a host-backed VectorElement instead.",
    )
end
function _no_device_kernel_error(::Val{:shift}, fname)
    return ArgumentError(
        "the index shifts (S₊ₓ, S₊ᵧ, S₊₂, S₋ₓ, S₋ᵧ, S₋₂, S₊ₕ, S₋ₕ) have no device kernel: " *
        "one is tracked at https://github.com/gpena/Bramble.jl/milestone/38. Apply them to a host-backed VectorElement.",
    )
end

# Deliberately untyped on the array/kernel arguments (matching the `ka_device`/
# `_gpu_for!` fallback idiom): the extension's method is typed on the destination, and a
# fallback with the same signature would overwrite it instead of adding a genuinely more
# specific dispatch.
"""
    _launch_restriction!(dest, pts, idxs, f, sel) -> Nothing

Fills the destination with `f` evaluated at every point of a mesh, via one
`KernelAbstractions.@kernel` launch on `dest`'s device, filled by
`ext/BrambleKernelAbstractionsExt.jl`. `dest` is a device vector, or a tuple of them that
`f`'s value at each point is scattered into one component per leaf. `pts` is `points(Ωₕ)`:
a coordinate vector in 1D, read at linear index `i`, or a tuple of `D` per-axis vectors,
from which the point at Cartesian index `idxs[i]` is built (`idxs = indices(Ωₕ)`). `sel` is
`nothing` to fill every point, or a device index vector naming the only linear indices to
fill (a masked call, see [`project!`](@ref)). `f` runs on the device. It must be
GPU-compilable as [`Rₕ!`](@ref) describes.

# Throws
- `ErrorException`: no `KernelAbstractions` extension is loaded, so there is no device
  kernel to reach (`_throw_no_device_kernel`).
"""
_launch_restriction!(dest, pts, idxs, f, sel) = _throw_no_device_kernel(:projection, "_launch_restriction!")

"""
    _device_project!(::DeviceLocality, rule::PointValue, raw, sp, sel = nothing) -> Bool

Fills `raw` with `rule.f` evaluated at every point of the mesh `mesh(sp)`, via a device
kernel (gpena/Bramble.jl#94, #174). `raw` is a scalar space's coefficient vector, or the
tuple of leaf vectors of a composite space whose leaves share one mesh, in which case
`rule.f` is evaluated once per point and its components scattered into the leaves in the
same kernel. The mesh's own coordinate arrays reach the kernel as top-level arguments,
whatever its dimension. `rule.f` runs on the device: see [`_gpu_for!`](@ref) for what that
requires of it. A device index vector `sel` (a masked call, see [`project!`](@ref))
restricts the fill to those linear indices, leaving the rest untouched.
"""
@inline function _device_project!(::DeviceLocality, rule::PointValue, raw, sp, sel = nothing)
    Ωₕ = mesh(sp)
    _launch_restriction!(raw, _on_device(_first_leaf(raw), points(Ωₕ)), indices(Ωₕ), rule.f, sel)
    return true
end

# A one-component space is a scalar space, so generic code that builds an
# NC-tuple of functions still works when NC == 1.
@inline Rₕ!(uₕ::VectorElement{<:ScalarGridSpace{D}}, f::Tuple{Any}) where {D} = Rₕ!(uₕ, f[1])
@inline Rₕ!(
    uₕ::VectorElement{<:ScalarGridSpace},
    f::Tuple{Any};
    markers::NTuple{N, Symbol} = NTuple{0, Symbol}()
) where {N} = Rₕ!(uₕ, f[1]; markers = markers)

# The general keyword method, typed as broadly as `VectorElement` so it stays less specific
# than every plain method above, matching the split `avgₕ!` uses. The `N == 0` case never
# actually runs (the plain methods intercept a no-kwarg call before this method is even
# looked up), but is kept as a fallback for an explicit `markers = ()`.
Base.@constprop :aggressive function Rₕ!(
        uₕ::VectorElement, f::F; markers::NTuple{N, Symbol} = NTuple{0, Symbol}()
) where {F, N}
    if N > 0
        @debug "Using marker-based restriction" markers
    end

    if N == 0
        return Rₕ!(uₕ, f)
    end

    return project!(uₕ, _point_rule(f), markers)
end

# A tuple of functions is a rule per leaf; anything else is one rule.
@inline _point_rule(f::Tuple) = map(PointValue, f)
@inline _point_rule(f) = PointValue(f)

# The coefficient type of a restriction is the one `f` returns, promoted against the
# backend's. Promoted rather than taken outright so that an integer-valued `f` still gives
# a Float64 element on a Float64 backend, while a ForwardDiff.Dual-valued one gives a Dual
# element over the same, undifferentiated, Float64 mesh.
#
# The type is read from one evaluation at the first grid point. That is one extra call to
# `f` per restriction, against inferring it, which would have to guess at a return type
# the compiler may not know.
@inline _scalar_value_type(::Type{T}) where {T} = T
# The `eltype` of a tuple type is the join of its field types, so `eltype(Tuple{Float64, Int})`
# is `Real` (abstract), which would cause `element(Wₕ, Real)` to allocate boxed pointers
# lacking memory contiguity and SIMD optimization. An integer literal among the components
# is enough to trigger it: `Rₕ(Vₕ, x -> (1.0, 2))` would infer `eltype = Real`.
#
# Calling `promote_type` across the component field types preserves concrete numeric types
# (e.g. `Float64`), consistent with scalar arithmetic, and is unchanged for homogeneous tuples.
@inline _scalar_value_type(::Type{T}) where {T <: Tuple} = promote_type(fieldtypes(T)...)

@inline _restricted_value_type(f, p) = _scalar_value_type(typeof(f(p)))
@inline _restricted_value_type(f::Tuple, p) = promote_type(map(g -> _scalar_value_type(typeof(g(p))), f)...)

# Selects a sample point where `f` is evaluated to determine its coefficient return type.
# When markers are specified, the point must reside within the marked region because `f`
# may be undefined outside this domain (e.g., functions valid only on a specific boundary).
#
# If no index is marked, nothing is written and the element type cannot matter, so the
# first grid point is as good as any.
@inline _probe_point(Ωₕ, ::NTuple{0, Symbol}) = _probe_point_value(Ωₕ, first(indices(Ωₕ)))

function _probe_point(Ωₕ, markers::NTuple{N, Symbol}) where {N}
    idxs = indices(Ωₕ)
    for m in markers
        # `findfirst` on a `BitVector` already scans a word (64 bits) at a time via
        # `trailing_zeros`, rather than testing one Cartesian index per iteration.
        i = findfirst(index_in_marker(Ωₕ, m))
        i === nothing || return _probe_point_value(Ωₕ, idxs[i])
    end
    return _probe_point_value(Ωₕ, first(idxs))
end

# `point(Ωₕ, idx)` (src/mesh/mesh1d.jl) is `points(Ωₕ)[idx]`, a scalar read that
# `GPUArraysCore` disallows outside a kernel once `points(Ωₕ)` is device-backed
# (gpena/Bramble.jl#94, #174).
# `Rₕ`/`avgₕ` (never `Rₕ!`/`avgₕ!`) reach this once per call, on the host, purely to sample
# `f`'s return type -- not a hot path -- so the fix is a single-element array-to-array copy
# rather than teaching `point` itself about the backend.
@inline _probe_point_value(Ωₕ, idx) = point(Ωₕ, idx)
@inline function _probe_point_value(Ωₕ::AbstractMeshType{1}, idx)
    return _probe_point_value(points(Ωₕ), Ωₕ, idx)
end
@inline _probe_point_value(::Array, Ωₕ, idx) = point(Ωₕ, idx)
@inline function _probe_point_value(pts::AbstractVector, Ωₕ, idx)
    i = _extract_linear_index(idx)
    return @inbounds Array(view(pts, i:i))[1]
end

# `points` on a 1D mesh reached through the `MeshnD{D}` ntuple method (`points(::_MeshnDLike{D})`
# in `mesh/meshnd.jl`) comes back as a 1-tuple, `(points(Ωₕ(1)),)`, rather than the bare
# vector `points(::Mesh1D)` returns directly -- the two shapes JET's union split on `points(Ωₕ)`
# flags for `AbstractMeshType{1}`. Both name the same single coordinate vector, so unwrap and
# re-dispatch instead of duplicating the `Array`/`AbstractVector` cases above.
@inline _probe_point_value(pts::Tuple, Ωₕ, idx) = _probe_point_value(only(pts), Ωₕ, idx)

# `MeshnD` (`D >= 2`): `point(Ωₕ, idx)` (src/mesh/meshnd.jl) combines each axis's own
# scalar read via the ntuple method `point(::_MeshnDLike{D}, idx)`, one `getindex` per axis on
# that axis's own coordinate vector -- the identical failure the method above fixes for a
# 1D mesh. Rather than a second array-copy implementation, this probes each submesh (a
# `Mesh1D`, so `Ωₕ(d)` reaches the very method above) with its own share of `idx`. Coexists
# with the `AbstractMeshType{1}` method without ambiguity: that one is strictly more
# specific and wins dispatch whenever `D == 1`.
@inline function _probe_point_value(Ωₕ::AbstractMeshType{D}, idx) where {D}
    return ntuple(d -> _probe_point_value(Ωₕ(d), idx[d]), Val(D))
end

@inline function _restriction_eltype(
        Wₕ::AbstractSpaceType, f, markers::NTuple{N, Symbol} = NTuple{0, Symbol}()
) where {N}
    Ωₕ = mesh(Wₕ)
    return promote_type(
        _storage_eltype(Wₕ), _restricted_value_type(f, _probe_point(Ωₕ, markers))
    )
end

"""
    Rₕ(Wₕ::AbstractSpaceType, f; markers = ()) -> VectorElement

Standard nodal restriction operator. Evaluates `f` at the grid points of `mesh(Wₕ)`
and returns the result as a [`VectorElement`](@ref).

# Arguments

  - `Wₕ::AbstractSpaceType`: grid space on which to restrict `f`.
  - `f`: function of one grid point. It receives a scalar on a 1D mesh and an
    `NTuple{D}` on a `D`-dimensional one, never an `SVector`.

# Keywords

  - `markers::NTuple{N,Symbol}`: restrict evaluation to the named marked
    regions, leaving every other entry zero.

# Examples

```julia
Rₕ(Wₕ, x -> sin(x))                # 1D: x is a Float64
Rₕ(Wₕ, x -> sin(x[1]) * x[2])      # 2D: x is a Tuple{Float64,Float64}

# Vector-valued spaces:
Rₕ(Vₕ, (f₁, f₂))                   # one function per component
Rₕ(Vₕ, x -> (f₁(x), f₂(x)))        # one function returning all components
```

Prefer `x -> (f₁(x), f₂(x))` when components share computation, as it evaluates once
per grid point on a space whose components share one mesh, whereas `(f₁, f₂)` always
evaluates each component function separately. On a heterogeneous composite (components
built over different meshes), the single-function form gives up that advantage, since
there is no grid point shared by every component to evaluate it at only once.

A tuple holds one function per leaf component and a single function returns one value per
leaf; any other count throws a `DimensionMismatch`.

See also: [`Rₕ!`](@ref), [`avgₕ`](@ref).
"""
function Rₕ(
        Wₕ::AbstractSpaceType, f; markers::NTuple{N, Symbol} = NTuple{0, Symbol}()
) where {N}
    uₕ = element(Wₕ, _restriction_eltype(Wₕ, f, markers))
    return Rₕ!(uₕ, f; markers = markers)
end
