# threading.jl

# The execution-policy sweep seam of `threading.jl`: `_sweep_for!`, the `_batch_*` hooks,
# `_run_bands!` and `_in_threaded_region`. Renamed from `linear_algebra.jl`; `MarkedIndices` moved to
# `marked_indices.jl` and the `_dot` kernels to `space/dot_kernels.jl`.

"""
    _sweep_for!(loc::Locality, policy::ExecutionPolicy, v::AbstractArray, idxs, f::Function) -> Nothing
    _sweep_for!(policy::ExecutionPolicy, v::AbstractArray, idxs, f::Function) -> Nothing

Apply `f` across indices `idxs` and write the result into `v` in place.

Legality first, strategy second (gpena/Bramble.jl#298): a [`HostLocality`](@ref) destination
paired with a [`CpuPolicy`](@ref) dispatches to sequential iteration for [`CpuSerial`](@ref)
or static work partitioning across threads for [`CpuThreaded`](@ref) (on the ThreadTeams team
for [`CpuThreadTeams`](@ref)); a
[`DeviceLocality`](@ref) destination paired with a [`GpuPolicy`](@ref) reaches
[`_gpu_for!`](@ref). Any other pairing -- a host `v` under a `GpuPolicy`, or a device `v`
under a `CpuPolicy` -- throws via [`_throw_locality_mismatch`](@ref) rather than indexing `v`
element by element or reaching for a device sweep that does not exist.

The five-argument method is the seam; the four-argument method is the thin wrapper every
caller actually uses, deriving `loc` from the destination array itself
(`locality(typeof(v))`) so callers pass a policy alone and never compute a locality.

# Arguments
- `loc`: [`Locality`](@ref) of the destination array (derived, not passed by callers).
- `policy`: Execution policy ([`CpuSerial`](@ref), [`CpuThreaded`](@ref), [`CpuPolyester`](@ref),
  [`CpuThreadTeams`](@ref) or a [`GpuPolicy`](@ref)).
- `v`: Destination array mutated in place.
- `idxs`: Iterable collection of linear or Cartesian indices.
- `f`: Kernel mapping each index `idx` to the scalar value stored in `v[idx]`.
"""
@inline _sweep_for!(::HostLocality, ::CpuSerial, v, idxs, f::F) where {F} = _serial_for!(v, idxs, f)
@inline _sweep_for!(::HostLocality, ::CpuThreaded, v, idxs, f::F) where {F} = _threaded_for!(v, idxs, f)
@inline _sweep_for!(::HostLocality, ::CpuPolyester, v, idxs, f::F) where {F} = _late(
    _batch_for!, v, idxs, Ref(f))
# The team's kernels cross the runner behind a `Ref`, as `CpuThreaded`'s `_static_for_ref!`
# and `_static_scatter_ref!` do: by value, a closure that captures an array and a plain value
# fails Enzyme's calling convention at the widened rule. `_team_for!` and `_team_scatter_for!`
# unwrap it before the region.
@inline _sweep_for!(::HostLocality, ::CpuThreadTeams, v, idxs, f::F) where {F} = _team_for!(
    v, idxs, Ref(f))
@noinline _sweep_for!(::DeviceLocality, policy::GpuPolicy, v, idxs, f::F) where {F} = _gpu_for!(policy, v, idxs, f)
@noinline _sweep_for!(loc::Locality, policy, v, idxs, f::F) where {F} = _throw_locality_mismatch(loc, policy)

@inline _sweep_for!(policy::ExecutionPolicy, v, idxs, f::F) where {F} = _sweep_for!(
    locality(typeof(v)), policy, v, idxs, f)

# `Threads.@threads` needs an indexable collection, so a `CartesianIndices` would be indexed
# linearly and pay an index conversion per point. Splitting the last axis gives each thread a
# `CartesianIndices` block of its own, iterated as the serial loop iterates the whole.
@inline _sweep_for!(::HostLocality, ::CpuThreaded, v, idxs::CartesianIndices, f::F) where {F} = _threaded_axis_for!(
    v, idxs, f)
@inline _sweep_for!(::HostLocality, ::CpuPolyester, v, idxs::CartesianIndices, f::F) where {F} = _late(
    _batch_axis_for!, v, idxs, Ref(f))
@inline function _sweep_for!(::HostLocality, ::CpuThreadTeams, v, idxs::CartesianIndices, f::F) where {F}
    blocks = _last_axis_chunks(idxs, Threads.nthreads())
    return _team_bands!(_FillBlock(v, blocks, f), length(blocks))
end

"""
    _throw_locality_mismatch(loc::Locality, policy)

Throw the `ArgumentError` [`_sweep_for!`](@ref)/[`_sweep_scatter_for!`](@ref) give when the
destination's locality and the execution policy's locality disagree, in either direction
(gpena/Bramble.jl#191, #298).

Stated here rather than left to a `MethodError`, which would name `_sweep_for!` and not say
which half disagreed. Dispatched on the destination's own locality so each direction names
what actually disagreed -- the destination's locality and the policy's -- rather than
assuming a [`GpuPolicy`](@ref) is always the one out of place. Neither method advises
building the backend with a [`CpuPolicy`](@ref) as a fix for device storage: that
combination is itself rejected at construction (gpena/Bramble.jl#296), and is not a route
this message may point to.

# Arguments
- `loc`: [`Locality`](@ref) of the destination array.
- `policy`: The execution policy whose locality disagrees with `loc`.

# Throws
- `ArgumentError`: always.
"""
@noinline function _throw_locality_mismatch(::HostLocality, policy)
    throw(
        ArgumentError(
        "the destination array has host locality, but execution policy $(typeof(policy)) " *
        "claims device locality: a sweep cannot mix the two. Reach for a kernel that runs " *
        "on the device, or pass a policy whose locality matches the destination -- " *
        "CpuSerial(), CpuThreaded(), CpuPolyester() or CpuThreadTeams().",
    ),
    )
end
@noinline function _throw_locality_mismatch(::DeviceLocality, policy)
    throw(
        ArgumentError(
        "the destination array has device locality, but execution policy $(typeof(policy)) " *
        "claims host locality: a sweep cannot mix the two. A host loop cannot scalar-index " *
        "device memory; pass a GpuPolicy (GpuKernel()) instead, with the device extension " *
        "that recognises the destination's array type loaded.",
    ),
    )
end

"""
    _throw_no_device_sweep(policy)

Throw the `ArgumentError` [`_gpu_for!`](@ref)/[`_gpu_scatter_for!`](@ref) give when no device
sweep implementation is available at all -- a case [`_throw_locality_mismatch`](@ref) never
reaches, since it is only called once locality has already been checked to agree.

# Arguments
- `policy`: The [`GpuPolicy`](@ref) with no device sweep loaded for it.

# Throws
- `ArgumentError`: always.
"""
@noinline function _throw_no_device_sweep(policy)
    throw(
        ArgumentError(
        "execution policy $(typeof(policy)) is a GpuPolicy, but no device sweep is loaded " *
        "for it. Add `using KernelAbstractions` and the package providing the destination " *
        "array's device (e.g. `using Metal`) before calling this.",
    ),
    )
end

#===========================================================================#
# The GpuPolicy device sweep seam (gpena/Bramble.jl#94, #174, #298).
#
# `_sweep_for!`/`_sweep_scatter_for!` hand a `(DeviceLocality, GpuPolicy)` pair to
# `_gpu_for!`/`_gpu_scatter_for!` rather than refusing it outright. Both are declared here
# with their array/index/kernel arguments deliberately untyped -- matching the `ka_device`/
# `_launch_refine_indices!` fallback idiom (`src/utils/device_kernels.jl`,
# `src/mesh/mesh1d_metrics.jl`) -- so `ext/BrambleKernelAbstractionsExt.jl` can add a strictly more
# specific method (typed on `AbstractArray`) instead of overwriting this one. Without that
# extension loaded, both fall straight through to the same `_throw_no_device_sweep` message
# CPU callers have always seen, so the diagnostic never regresses into a bare `MethodError`.
#===========================================================================#

"""
    _gpu_for!(policy::GpuPolicy, v::AbstractArray, idxs, f::Function) -> Nothing

The [`GpuPolicy`](@ref) counterpart of [`_serial_for!`](@ref)/[`_threaded_for!`](@ref):
fills `v[idx]` with `f(idx)` across `idxs` with a `KernelAbstractions.@kernel` launch on
`v`'s own device, filled by `ext/BrambleKernelAbstractionsExt.jl`.

`f` runs on the device, so it must be GPU-compilable: no heap allocation, no boxed
captures (a `Ref`, a `mutable struct` field, a global), and every function it calls must
itself compile for the device. A closure over a plain number or over another device array
works; one that allocates or calls a non-inlineable function fails at kernel-compile time
with a `GPUCompiler.InvalidIRError`, not a Bramble-specific message -- this is inherent to
GPU execution.

# Throws
- `ArgumentError`: no `KernelAbstractions` extension is loaded, so there is no device sweep
  to reach ([`_throw_no_device_sweep`](@ref)).
"""
@noinline _gpu_for!(policy, v, idxs, f) = _throw_no_device_sweep(policy)

"""
    _gpu_scatter_for!(policy::GpuPolicy, mats::Tuple, idxs, g::Function) -> Nothing

The [`GpuPolicy`](@ref) counterpart of [`_threaded_scatter_for!`](@ref): evaluates
tuple-valued `g` across `idxs` and scatters the results into `mats` with a
`KernelAbstractions.@kernel` launch, filled by `ext/BrambleKernelAbstractionsExt.jl`. Same
GPU-compilability requirement on `g` as [`_gpu_for!`](@ref).

# Throws
- `ArgumentError`: no `KernelAbstractions` extension is loaded ([`_throw_no_device_sweep`](@ref)).
"""
@noinline _gpu_scatter_for!(policy, mats, idxs, g) = _throw_no_device_sweep(policy)

# The message every `CpuPolyester` hook gives without `Polyester` loaded (gpena/Bramble.jl#190).
# `CpuPolyester`'s own sweeps have no `src/` implementation -- `BramblePolyesterExt` adds
# it -- so a `CpuPolyester` backend used without that extension loaded stops here, named, rather
# than silently falling through to `CpuThreaded`'s `Threads.@threads` code (which would
# defeat the whole point of choosing `CpuPolyester`) or a bare `MethodError`. Mirrors
# `_throw_no_device_sweep` above and `_metal_backend` (`src/utils/backend.jl`).
@noinline function _throw_cpubatch_without_polyester(fname::Symbol)
    throw(
        ArgumentError(
        "CpuPolyester requires Polyester.jl. Add `using Polyester` before calling $(fname) " *
        "under a CpuPolyester backend.",
    ),
    )
end

# Every `src/` call into a `_batch_*` hook goes through `_late` (gpena/Bramble.jl#414). The
# precompile workload infers some `CpuPolyester` branches with abstract argument types, and
# an abstract call into a hook records a backedge that `BramblePolyesterExt`'s narrower
# method later fires, invalidating the caller. For abstract, non-Union argument types `_late`
# hides `f` behind `Base.inferencebarrier`, so no edge is recorded; for concrete ones it emits
# the plain call, keeping static dispatch and zero allocation. A small Union is split before it
# gets here, so its concrete arms record edges unprotected; the Polyester invalidation snoop
# (test/quality/invalidations_polyester_snoop.jl) is what catches such a caller.
@generated function _late(f, args...)
    Base.isdispatchtuple(Tuple{f, args...}) && return :(f(args...))
    return :(Base.inferencebarrier(f)(args...))
end

"""
    _batch_for!(v::AbstractArray, idxs, f::Function) -> Nothing

[`CpuPolyester`](@ref)'s counterpart of [`_threaded_for!`](@ref), filled by
`BramblePolyesterExt` (gpena/Bramble.jl#190). Its `src/` method only throws, naming
Polyester; `BramblePolyesterExt` defines the one that runs.
"""
@noinline function _batch_for!(v, idxs, f)
    return _throw_cpubatch_without_polyester(:_batch_for!)
end

# `_sweep_for!` hands `_batch_for!` its kernel behind a `Ref`. An Enzyme rule cannot take a
# by-value closure that mixes arrays with plain numbers (`i -> a * p[i]`, `a::Float64`). The
# call fails Enzyme's calling convention before the rule runs (EnzymeAD/Enzyme.jl#3875), and
# a `Ref` passes it (BrambleEnzymePolyesterExt). This method unwraps it for
# `BramblePolyesterExt`'s sweep. It inlines, so a plain call builds no `Ref` and allocates
# nothing; Enzyme does not inline a call that has a rule, so a differentiated call reaches
# the rule with the `Ref`.
# The `CpuPolyester` methods of `_sweep_for!` and `_sweep_scatter_for!` inline too, so the
# `Ref` is built in their caller. Built inside a non-inlined method that took the closure by
# value, a closure capturing a `Float32` beside an array stops Enzyme's compiler ("Illegal
# replace ficticious phi"), or loses its derivative: `Rₕ!`'s kernel on a `Float32` space
# got a zero reverse gradient through the scatter and `CartesianIndices` methods.
# Float32 closure upstream: not filed, draft in docs/notes/internals/ad_reductions/1281_upstream.md
@inline _batch_for!(v::AbstractArray, idxs, r::Base.RefValue) = _late(_batch_for!, v, idxs, r[])

"""
    _batch_axis_for!(v::AbstractArray, idxs::CartesianIndices, f::Function) -> Nothing

[`CpuPolyester`](@ref)'s counterpart of [`_threaded_axis_for!`](@ref), filled by
`BramblePolyesterExt`. Its `src/` method only throws, naming Polyester;
`BramblePolyesterExt` defines the one that runs.
"""
@noinline function _batch_axis_for!(v, idxs::CartesianIndices, f)
    return _throw_cpubatch_without_polyester(:_batch_axis_for!)
end

# The kernel behind a `Ref`, as `_batch_for!` takes it (see there): the Enzyme rules see the
# `Ref`, and this method unwraps it for `BramblePolyesterExt`'s method, so the primal is the
# same call.
@inline _batch_axis_for!(v::AbstractArray, idxs::CartesianIndices, r::Base.RefValue) = _late(
    _batch_axis_for!, v, idxs, r[])

"""
    _effective_parallel_policy(sp) -> CpuPolicy

The policy a forced-threaded sweep (`assemble_parallel!`, or the non-serial branch of
`assemble!`/`assemble_add!`) actually runs under: [`CpuSerial`](@ref) is coerced to
[`CpuThreaded`](@ref) -- a threaded sweep threads even from a serially configured backend,
which is the entire point of forcing it -- while [`CpuThreaded`](@ref) and [`CpuPolyester`](@ref)
keep their own policy, so a `CpuPolyester` backend still runs its own (Polyester) sweep, or
errors clearly without it, rather than silently substituting `Threads.@threads`. A
[`GpuPolicy`](@ref) is coerced to [`CpuThreaded`](@ref) as well (`bilinear_traversal.jl`): the
colour-banded sweep is storage-generic, so a device backend runs the same `Threads.@threads`
sweep.
"""
@inline _effective_parallel_policy(sp) = _coerce_serial_to_threaded(execution_policy(sp))
@inline _coerce_serial_to_threaded(::CpuSerial) = CpuThreaded()
@inline _coerce_serial_to_threaded(policy::CpuPolicy) = policy

"""
    _in_threaded_region() -> Bool

Whether a threaded region is running, so that a `Threads.@threads :static` loop started now
would throw "`@threads :static` cannot be used concurrently or nested". This is exactly the
condition `Base.Threads` itself tests before a `:static` loop
(`ccall(:jl_in_threaded_region, Cint, ()) != 0`, `base/threadingconstructs.jl`): `true`
inside a user's `Threads.@threads` loop, `false` at top level. The counter behind it is
process-wide, so it is also `true` in a `Threads.@spawn`ed task while some other task's
threaded region runs -- and can turn `true` between this check and Base's own, which is why
[`_static_or_serial`](@ref) also catches Base's error.
"""
@inline _in_threaded_region() = ccall(:jl_in_threaded_region, Cint, ()) != 0

"""
    _is_static_nesting_error(err) -> Bool

Whether `err` is the error `Threads.@threads :static` raises when a threaded region is
already running: an `ErrorException` carrying exactly Base's message. Base raises it before
it creates or schedules a single task, so no iteration of the loop has run.
"""
@inline function _is_static_nesting_error(err)
    err isa ErrorException || return false
    msg = err.msg
    return msg isa String && msg == "`@threads :static` cannot be used concurrently or nested"
end

"""
    _static_or_serial(threaded!, serial!, args...) -> Nothing

Run `threaded!(args...)`, a function whose only work is one `Threads.@threads :static`
loop, or `serial!(args...)`, the same loop body run over the same chunks or bands in order
on the calling task, when a `:static` loop cannot start here.

Every [`CpuThreaded`](@ref) sweep goes through it. [`_in_threaded_region`](@ref) is checked
first, so a call from inside a user's `Threads.@threads` loop goes straight to `serial!`.
Because that counter is process-wide, a concurrent task can still enter its own threaded
region between this check and Base's; Base then throws before running any iteration, and
exactly that error ([`_is_static_nesting_error`](@ref)) is caught and answered by
`serial!`. Anything else is rethrown. Either way the caller gets what a top-level call
returns: reductions fill the same partial sums in the same order, so match it bitwise.

`threaded!` and `serial!` are isolated functions rather than closures, so no closure is
boxed on the path that runs serially.

The `try` lives in `_static_or_serial_out`, which must stay out of line. Inlined into a
caller that unwraps its point from a `Ref` (`_threaded_bands_ref!`), Julia 1.13 and
1.14.0-beta1 pass garbage for every argument of the `serial!` call after the `catch`: a zero
band count, then a segfault (gpena/Bramble.jl#1243). The arguments reach it as one tuple, so
it specialises on a kernel closure among them, which a `Vararg` would widen to `Function`.
"""
@inline function _static_or_serial(
        threaded!::F, serial!::G, args::Vararg{Any, N}
) where {F, G, N}
    _in_threaded_region() && return serial!(args...)
    return _static_or_serial_out(threaded!, serial!, args)
end

@noinline function _static_or_serial_out(threaded!::F, serial!::G, args::A) where {F, G, A <: Tuple}
    try
        return threaded!(args...)
    catch err
        _is_static_nesting_error(err) || rethrow()
    end
    return serial!(args...)
end

"""
    _static_partials!(partials, n::Int, band, args...) -> Nothing
    _serial_partials!(partials, n::Int, band, args...) -> Nothing

Fill `partials[k] = band(args..., k)` for `k in 1:n`: one `k` per thread under
`Threads.@threads :static`, or in order on the calling task. The pair every threaded
reduction hands to [`_static_or_serial`](@ref); both call the same `@noinline` `band`, so
their partial sums agree bitwise.
"""
@noinline function _static_partials!(partials, n::Int, band::F, args::Vararg{Any, N}) where {F, N}
    Threads.@threads :static for k in 1:n
        @inbounds partials[k] = band(args..., k)
    end
    return nothing
end

@noinline function _serial_partials!(partials, n::Int, band::F, args::Vararg{Any, N}) where {F, N}
    for k in 1:n
        @inbounds partials[k] = band(args..., k)
    end
    return nothing
end

"""
    _static_bands!(f, nbands::Int, args...) -> Nothing
    _serial_bands!(f, nbands::Int, args...) -> Nothing

Run `f(args..., nbands, b)` for every band `b in 1:nbands`: one band per thread under
`Threads.@threads :static`, or in order on the calling task. The pair the banded stencil
engines hand to [`_static_or_serial`](@ref).
"""
@noinline function _static_bands!(f::F, nbands::Int, args::Vararg{Any, N}) where {F, N}
    Threads.@threads :static for b in 1:nbands
        f(args..., nbands, b)
    end
    return nothing
end

@noinline function _serial_bands!(f::F, nbands::Int, args::Vararg{Any, N}) where {F, N}
    for b in 1:nbands
        f(args..., nbands, b)
    end
    return nothing
end

"""
    _spawn_bands!(f, nbands::Int, args...) -> Nothing

Run `f(args..., nbands, b)` for every band `b in 1:nbands` in one region under `@sync`:
bands `2:nbands` as spawned tasks sharing one `Ref(args)`, band 1 on the calling task.
`@sync` blocks rather than spins, so the region starts inside a user's threaded loop too.
The `CpuThreaded` ghost matrix-free product's runner (`_ghost_mf_bands!`).
"""
@noinline function _spawn_bands!(f::F, nbands::Int, args::Vararg{Any, N}) where {F, N}
    shared = Ref(args)
    @sync begin
        for b in 2:nbands
            Threads.@spawn f(shared[]..., nbands, b)
        end
        f(args..., nbands, 1)
    end
    return nothing
end

# `_run_bands!` picks how the bands run from the execution policy:
# `CpuThreaded` runs one band per thread under `Threads.@threads :static` (every band in turn
# where a `:static` loop cannot start, `_static_or_serial`), `CpuPolyester` one band per
# `Polyester.@batch` task (`_batch_run_bands!`, filled by `BramblePolyesterExt`),
# `CpuThreadTeams` `CpuThreaded`'s bands on the ThreadTeams team (`_team_bands!`; its method
# is in utils/team.jl), every other CPU policy the single band serially. Each engine writes `out[idx]` only at its own point and
# reads `out` nowhere else, so the bands' writes are disjoint whatever the differencing axis,
# and each point receives the very same sum, in the same order of directions, as serially.
@inline _run_bands!(::CpuPolicy, f::F, args::Vararg{Any, N}) where {F, N} = f(args..., 1, 1)

@noinline function _run_bands!(::CpuThreaded, f::F, args::Vararg{Any, N}) where {F, N}
    return _static_or_serial(_static_bands!, _serial_bands!, f, Threads.nthreads(), args...)
end

"""
    _batch_run_bands!(f, nbands::Int, args...) -> Nothing

[`CpuPolyester`](@ref)'s `_run_bands!`, filled by `BramblePolyesterExt` (one `f(args...,
nbands, b)` per band under `Polyester.@batch`).
Its `src/` method only throws, naming Polyester; `BramblePolyesterExt` defines the one that
runs.
"""
@noinline function _batch_run_bands!(f, nbands::Int, args::Vararg{Any, N}) where {N}
    return _throw_cpubatch_without_polyester(:_batch_run_bands!)
end

# `_run_bands!` hands `_batch_run_bands!` its kernel behind a `Ref`, as `_sweep_for!` does
# `_batch_for!`'s (above): an Enzyme rule cannot take a by-value kernel
# that mixes arrays with plain numbers (BrambleEnzymePolyesterExt). Every argument after
# `out` that may mix them, an immutable value that is not isbits and not an array (a
# closure, a struct, a tuple of arrays), crosses as `Ref(_BandArg(a))` (`_band_box`): the
# `_BandArg` marks the box as this method's, so a caller's own `Ref` passes untouched. The
# method below unwraps them all for `BramblePolyesterExt`'s sweep; the two inline, so a
# plain call allocates no `Ref`.
@inline function _run_bands!(::CpuPolyester, f::F, args::Vararg{Any, N}) where {F, N}
    return _late(_batch_run_bands!, Ref(f), Threads.nthreads(), map(_band_box, args)...)
end

struct _BandArg{T}
    x::T
end

@inline function _band_boxed(::Type{T}) where {T}
    return !(isbitstype(T) || ismutabletype(T) || T <: AbstractArray)
end
@inline _band_box(a::T) where {T} = _band_boxed(T) ? Ref(_BandArg(a)) : a
@inline _band_unbox(a) = a
@inline _band_unbox(a::_BandArg) = a.x
@inline _band_unbox(r::Base.RefValue{<:_BandArg}) = r[].x

@inline function _batch_run_bands!(
        r::Base.RefValue, nbands::Int, out::AbstractVector, rest::Vararg{Any, N}) where {N}
    return _late(_batch_run_bands!, r[], nbands, out, map(_band_unbox, rest)...)
end

"""
    _threaded_for!(v::AbstractArray, idxs, f::Function) -> Nothing

Fill `v[idx]` with `f(idx)` across threads, statically partitioning `idxs`, or serially
where a `:static` loop cannot start ([`_static_or_serial`](@ref)).

The `Threads.@threads` loop is kept in an isolated function to prevent closure boxing
allocations on paths that execute serially. The threaded branch hands the kernel to
`_static_for!` behind a `Ref`, as `_sweep_for!` hands it to `_batch_for!`:
`BrambleEnzymeExt`'s rule for `_static_for!` cannot take a by-value closure that captures an
array and a plain value (Enzyme's calling convention).
"""
@noinline _threaded_for!(v, idxs, f::F) where {F} = _static_or_serial(
    _static_for_ref!, _serial_for!, v, idxs, f)

# The `Ref` is built inside the threaded branch, past `_static_or_serial`'s `try`, and the
# `Ref` method unwraps it, both inlined: built before the `try`, it cost 8 bytes a call.
@inline _static_for_ref!(v, idxs, f::F) where {F} = _static_for!(v, idxs, Ref(f))
@inline _static_for!(v, idxs, r::Base.RefValue) = _static_for!(v, idxs, r[])

@noinline function _static_for!(v, idxs, f::F) where {F}
    Threads.@threads :static for idx in idxs
        @inbounds v[idx] = f(idx)
    end
    return nothing
end

"""
    _serial_for!(v::AbstractArray, idxs, f::Function) -> Nothing

Iterate sequentially over `idxs`, writing `v[idx] = f(idx)` in place.

# Arguments
- `v`: Destination array mutated in place.
- `idxs`: Iterable collection of indices.
- `f`: Kernel evaluating values at each index.
"""
@inline function _serial_for!(v, idxs, f)
    @inbounds for idx in idxs
        v[idx] = f(idx)
    end
    return nothing
end

"""
    _band_range(ax::AbstractRange, nbands::Int, b::Int) -> AbstractRange

The `b`-th of `nbands` contiguous slabs of `ax`.

Slabs differ in length by at most one, the remainder spread over the first of them rather
than left on the last. `b` indexes positions within `ax`, not values, so an axis carrying a
stride keeps it, and so does a descending one.

The positions are `Int` whatever `length(ax)` returns: a `UInt64` range has a `UInt64`
length, and Base indexes a descending `StepRange` by a `UnitRange{UInt64}` with a wrapped,
unsigned step (`(UInt(9):-1:UInt(1))[UInt(1):UInt(5)]` is empty).
"""
@inline function _band_range(ax::AbstractRange, nbands::Int, b::Int)
    q, r = divrem(Int(length(ax)), nbands)
    lo = (b - 1) * q + min(b - 1, r) + 1
    hi = lo + q - 1 + (b <= r ? 1 : 0)
    return @inbounds ax[lo:hi]
end

"""
    _band_count(len::Int, span::Int, nthreads::Int) -> Int

How many slabs to cut an axis of `len` points into for a stencil reaching `span` along it.

Enough for every thread to hold one slab per colour, never so many that a slab falls below
`span` (which is what keeps alternate slabs free of each other's stencil footprints), and
always even so the two colours are balanced. Returns `0` when the axis is too short to band
at all, leaving the caller on its point-coloured path.
"""
@inline function _band_count(len::Int, span::Int, nthreads::Int)
    span < 1 && return 0
    nbands = min(2 * nthreads, div(len, span))
    isodd(nbands) && (nbands -= 1)
    return nbands < 2 ? 0 : nbands
end

"""
    _LastAxisChunks(rest::Tuple, ax::AbstractRange, n::Int)

Splits a `CartesianIndices` into `n` blocks along its last axis, each block itself a
`CartesianIndices` over the leading axes `rest`. Indexable and lazy, so the split allocates
nothing and `Threads.@threads` can partition it directly.

Blocks differ in length by at most one slice: the remainder is spread over the first of
them rather than left on the last, so no thread receives a double-sized tail.
"""
struct _LastAxisChunks{R <: Tuple, A <: AbstractRange}
    rest::R
    ax::A
    n::Int
end

"""
    _last_axis_chunks(idxs::CartesianIndices{D}, n::Integer) -> _LastAxisChunks

Return `idxs` split into at most `n` blocks along its last axis, clamped to the length of
that axis so no block is empty.
"""
@inline function _last_axis_chunks(idxs::CartesianIndices{D}, n::Integer) where {D}
    inds = idxs.indices
    ax = inds[D]
    nblocks = max(1, min(Int(n), length(ax)))
    rest = Base.front(inds)
    return _LastAxisChunks{typeof(rest), typeof(ax)}(rest, ax, nblocks)
end

@inline Base.length(c::_LastAxisChunks) = c.n
@inline Base.firstindex(::_LastAxisChunks) = 1
@inline Base.lastindex(c::_LastAxisChunks) = c.n

@inline function Base.getindex(c::_LastAxisChunks, k::Int)
    return CartesianIndices((c.rest..., _band_range(c.ax, c.n, k)))
end

"""
    _threaded_axis_for!(v::AbstractArray, idxs::CartesianIndices, f::Function) -> Nothing

As [`_threaded_for!`](@ref), for a `CartesianIndices`: each thread takes one block of
whole last-axis slices and walks it natively, never converting a linear index.
"""
@noinline function _threaded_axis_for!(v, idxs::CartesianIndices, f::F) where {F}
    blocks = _last_axis_chunks(idxs, Threads.nthreads())
    return _static_or_serial(_static_bands!, _serial_bands!, _FillBlock(v, blocks, f), length(blocks))
end

# The `b`-th block of `_threaded_axis_for!`, in the `f(args..., nbands, b)` shape
# `_static_bands!` calls with no `args`. A callable struct carries the kernel in its type,
# where a function passed with `v, blocks, f` through the `args...` Vararg would compile
# the band helpers with a `Function` kernel (gpena/Bramble.jl#459).
struct _FillBlock{V, B, F}
    v::V
    blocks::B
    f::F
end

@inline function (k::_FillBlock)(_, b::Int)
    v, f = k.v, k.f
    @inbounds for I in k.blocks[b]
        v[I] = f(I)
    end
    return nothing
end

# Scatters tuple-valued kernel outputs into separate component arrays in a single pass,
# evaluating multi-component evaluations once per index instead of per component.

"""
    _write_components!(mats::Tuple, vals::Tuple, idx) -> Nothing

Recursively unpack and write elements of `vals` into destination arrays `mats` at index `idx`.

Recursion on tuples unrolls at compile time with zero heap allocations.
"""
@inline _write_components!(::Tuple{}, ::Tuple, idx) = nothing
@inline function _write_components!(mats::Tuple, vals::Tuple, idx)
    @inbounds mats[1][idx] = vals[1]
    return _write_components!(Base.tail(mats), Base.tail(vals), idx)
end

"""
    _sweep_scatter_for!(loc::Locality, policy::ExecutionPolicy, mats::Tuple, idxs, g::Function) -> Nothing
    _sweep_scatter_for!(policy::ExecutionPolicy, mats::Tuple, idxs, g::Function) -> Nothing

Evaluate tuple-valued kernel `g` across `idxs` and scatter results into destination arrays `mats`.

Legality first, strategy second (gpena/Bramble.jl#298), the same shape as [`_sweep_for!`](@ref):
a [`HostLocality`](@ref) destination paired with a [`CpuPolicy`](@ref) dispatches to sequential
execution for [`CpuSerial`](@ref) or static multithreaded execution for [`CpuThreaded`](@ref)
(on the ThreadTeams team for [`CpuThreadTeams`](@ref));
a [`DeviceLocality`](@ref) destination paired with a [`GpuPolicy`](@ref) reaches
[`_gpu_scatter_for!`](@ref). Any other pairing throws via [`_throw_locality_mismatch`](@ref).

The five-argument method is the seam; the four-argument method is the thin wrapper every
caller actually uses, deriving `loc` from the first destination array (`locality(typeof(mats[1]))`)
so callers pass a policy alone and never compute a locality.

# Arguments
- `loc`: [`Locality`](@ref) of the destination arrays (derived, not passed by callers).
- `policy`: Execution policy ([`CpuSerial`](@ref), [`CpuThreaded`](@ref), [`CpuPolyester`](@ref),
  [`CpuThreadTeams`](@ref) or a [`GpuPolicy`](@ref)).
- `mats`: Tuple of destination arrays mutated in place.
- `idxs`: Iterable collection of indices.
- `g`: Kernel mapping each index to a tuple of values matching `length(mats)`.
"""
@inline function _sweep_scatter_for!(::HostLocality, ::CpuSerial, mats::Tuple, idxs, g::G) where {G}
    @inbounds for idx in idxs
        _write_components!(mats, g(idx), idx)
    end
    return nothing
end
@inline _sweep_scatter_for!(::HostLocality, ::CpuThreaded, mats::Tuple, idxs, g::G) where {G} = _threaded_scatter_for!(
    mats, idxs, g)
@inline _sweep_scatter_for!(::HostLocality, ::CpuPolyester, mats::Tuple, idxs, g::G) where {G} = _late(
    _batch_scatter_for!, mats, idxs, Ref(g))
@inline _sweep_scatter_for!(::HostLocality, ::CpuThreadTeams, mats::Tuple, idxs, g::G) where {G} = _team_scatter_for!(
    mats, idxs, Ref(g))
@noinline _sweep_scatter_for!(
    ::DeviceLocality, policy::GpuPolicy, mats::Tuple, idxs, g::G) where {G} = _gpu_scatter_for!(
    policy, mats, idxs, g)
@noinline _sweep_scatter_for!(loc::Locality, policy, mats::Tuple, idxs, g::G) where {G} = _throw_locality_mismatch(
    loc, policy)

@inline _sweep_scatter_for!(policy::ExecutionPolicy, mats::Tuple, idxs, g::G) where {G} = _sweep_scatter_for!(
    locality(typeof(mats[1])), policy, mats, idxs, g)

"""
    _threaded_scatter_for!(mats::Tuple, idxs, g::Function) -> Nothing

Evaluate tuple-valued `g` across `idxs` and scatter the results into `mats`, statically
partitioning `idxs` across threads.

Kept in an isolated function to prevent `Threads.@threads` closure boxing allocations on
paths that execute serially. The threaded branch hands the kernel to `_static_scatter_for!`
behind a `Ref`, as [`_threaded_for!`](@ref) does.
"""
@noinline _threaded_scatter_for!(mats::Tuple, idxs, g::G) where {G} = _static_or_serial(
    _static_scatter_ref!, _serial_scatter_for!, mats, idxs, g)

@inline _static_scatter_ref!(mats::Tuple, idxs, g::G) where {G} = _static_scatter_for!(
    mats, idxs, Ref(g))
@inline _static_scatter_for!(mats::Tuple, idxs, r::Base.RefValue) = _static_scatter_for!(
    mats, idxs, r[])

@noinline function _static_scatter_for!(mats::Tuple, idxs, g::G) where {G}
    Threads.@threads :static for idx in idxs
        @inbounds _write_components!(mats, g(idx), idx)
    end
    return nothing
end

@noinline function _serial_scatter_for!(mats::Tuple, idxs, g)
    @inbounds for idx in idxs
        _write_components!(mats, g(idx), idx)
    end
    return nothing
end

"""
    _batch_scatter_for!(mats::Tuple, idxs, g::Function) -> Nothing

[`CpuPolyester`](@ref)'s counterpart of `_threaded_scatter_for!`, filled by
`BramblePolyesterExt`. Its `src/` method only throws, naming Polyester;
`BramblePolyesterExt` defines the one that runs.
"""
@noinline function _batch_scatter_for!(mats::Tuple, idxs, g)
    return _throw_cpubatch_without_polyester(:_batch_scatter_for!)
end

# The kernel behind a `Ref` (see `_batch_for!`), for the two index shapes the extension's
# methods take: a range (`project!`'s `1:n`) and any array, a `CartesianIndices` included.
# Each has the index type of one extension method and is narrower in the kernel argument, so
# neither is ambiguous with it.
@inline _batch_scatter_for!(mats::Tuple, idxs::AbstractRange, r::Base.RefValue) = _late(
    _batch_scatter_for!, mats, idxs, r[])
@inline _batch_scatter_for!(mats::Tuple, idxs::AbstractArray, r::Base.RefValue) = _late(
    _batch_scatter_for!, mats, idxs, r[])
