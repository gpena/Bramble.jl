"""
    Locality

Abstract supertype for where an array's storage lives: [`HostLocality`](@ref) for memory a
CPU loop can index element by element, [`DeviceLocality`](@ref) for memory an accelerator
schedules against instead.

Never declared directly -- [`locality`](@ref) derives it from an array type, an
[`ExecutionPolicy`](@ref), or a [`Backend`](@ref). So a `Backend`'s storage and its
execution policy answer the same question and can be checked against each other, rather
than each independently claiming a locality that need not agree.

See also: [`locality`](@ref), [`HostLocality`](@ref), [`DeviceLocality`](@ref).
"""
abstract type Locality end

"""
    HostLocality() <: Locality

Storage a CPU loop can index element by element: `Vector`, `Matrix`, `SparseMatrixCSC`, and,
by default, any array type [`locality`](@ref) has not been taught otherwise about.

See also: [`Locality`](@ref), [`DeviceLocality`](@ref), [`locality`](@ref).
"""
struct HostLocality <: Locality end

"""
    DeviceLocality() <: Locality

Storage an accelerator schedules against rather than a CPU loop indexing it directly:
`MtlVector`/`MtlMatrix` and any future GPU array type. Scalar indexing such storage from a
host loop is the failure this trait exists to catch before it happens.

See also: [`Locality`](@ref), [`HostLocality`](@ref), [`locality`](@ref).
"""
struct DeviceLocality <: Locality end

"""
    locality(x) -> Locality

Return the [`Locality`](@ref) of `x` -- an array type, an [`ExecutionPolicy`](@ref), or a
[`Backend`](@ref).

Locality is derived from storage, never declared. The fallback method,
`locality(::Type{<:AbstractArray}) = HostLocality()`, treats any array type this package has
not been taught otherwise about as host memory. Any array type subtyping
`GPUArraysCore.AbstractGPUArray` answers `DeviceLocality()` generically, so a
GPU package extension need not add its own method for that to hold -- Metal's
`MtlVector`/`MtlMatrix` already subtype it, and any future CUDA/ROCm/oneAPI array type gets
the right answer the same way, for free. `BrambleMetalExt` adds methods only for its sparse
matrix types, which are not `AbstractGPUArray` -- the same idiom as [`ka_device`](@ref): a
method a package extension supplies for its own type, picked up automatically once loaded.

For an [`ExecutionPolicy`](@ref), `locality` answers what the policy claims. A
[`CpuPolicy`](@ref) claims [`HostLocality`](@ref) and a [`GpuPolicy`](@ref) claims
[`DeviceLocality`](@ref). For a [`Backend`](@ref), it answers the locality of the backend's
vector type `VT` alone, because `VT` is the storage a sweep actually indexes. The matrix
type `MT` is not consulted here, since `Backend`'s constructor checks `MT` against `VT`
separately.

# Examples
```jldoctest
using Bramble
const B = Bramble
B.locality(Vector{Float64}) === B.HostLocality() &&
    B.locality(B.CpuSerial()) === B.HostLocality() &&
    B.locality(B.GpuKernel()) === B.DeviceLocality()

# output
true
```

See also: [`Locality`](@ref), [`HostLocality`](@ref), [`DeviceLocality`](@ref),
[`ka_device`](@ref).
"""
function locality end

@inline locality(::Type{<:AbstractArray}) = HostLocality()

# GPUArraysCore is a direct dependency for exactly this: its
# `AbstractGPUArray` is the abstract supertype every GPU array type subtypes -- Metal.jl's
# `MtlArray` among them -- so this one generic method answers `DeviceLocality()` for any
# device array type without that backend's extension needing to redeclare it. Kept more
# specific than the `AbstractArray` fallback above. `BrambleMetalExt` adds `locality`
# methods only for the sparse types that are not `AbstractGPUArray`.

@inline locality(::Type{<:GPUArraysCore.AbstractGPUArray}) = DeviceLocality()

"""
    ExecutionPolicy

Abstract supertype for backend execution policies.

Two regimes sit under it: [`CpuPolicy`](@ref) for work a CPU loop drives, [`GpuPolicy`](@ref)
for work a device schedules. A policy says *where* the work runs: `CpuSerial` walks the array
element by element on one CPU thread, the one thing a device array refuses.
"""
abstract type ExecutionPolicy end

"""
    CpuPolicy <: ExecutionPolicy

Abstract supertype for the policies a CPU loop executes: [`CpuSerial`](@ref),
[`CpuThreaded`](@ref) and [`CpuPolyester`](@ref).

The CPU sweeps dispatch on this rather than on each concrete policy, so a `GpuPolicy` reaching
one is a method error with a message rather than a scalar-indexing failure several frames in.
"""
abstract type CpuPolicy <: ExecutionPolicy end

# The policy half of the locality trait: every `CpuPolicy` claims
# host memory, checked against what the backend's vector type actually is.
@inline locality(::CpuPolicy) = HostLocality()

"""
    CpuSerial() <: CpuPolicy

Sequential execution policy.

Directs grid operations and form assembly to execute via single-threaded loops.
This is the default execution policy.

Also spelled `Serial()`: `const Serial = CpuSerial`.

The grid sizes at which [`CpuThreaded`](@ref) and [`CpuPolyester`](@ref) start beating this policy
were measured per workload rather than assumed -- see their own docstrings for the numbers.

See also: [`CpuThreaded`](@ref), [`ExecutionPolicy`](@ref).
"""
struct CpuSerial <: CpuPolicy end

"""
    CpuThreaded() <: CpuPolicy

Multithreaded execution policy.

Directs grid operations and form assembly to execute across CPU threads via static partitioning.
Execution is unconditional: no per-call size thresholds are imposed. For workloads dominated
by small, frequently repeated calls, use [`CpuSerial`](@ref).

Also spelled `Parallel()`: `const Parallel = CpuThreaded`.

A call made from inside another threaded region, such as the body of a user's own
`Threads.@threads` loop, or from a spawned task while another task's threaded region runs,
executes serially on the calling task instead of throwing, and returns exactly what the same
call returns at top level.

`Base.Threads.@threads` is the primitive, and naming it that way leaves room for the others
that are not this one -- Polyester's `@batch` and MPI. [`CpuPolyester`](@ref)
is that Polyester-backed sibling: the policy type ships here, but the sweeps it selects live
in the `BramblePolyesterExt` package extension, and requesting one without `using Polyester`
errors the way [`metal_backend`](@ref) does without `using Metal`.

Where "small" ends differs widely between workloads (restriction, cell averaging, the
`innerₕ`/`normₕ` reductions, `D₋ₓ!`, broadcasts), so a size from one does not transfer to
another, and it depends on the machine. `benchmark/policy_crossover.jl` measures it per
workload. `innerₕ`/`normₕ` (`_dot`/`_dot_masked`, `src/utils/linear_algebra.jl`), `D₋ₓ!` and
the warmed broadcast axpy `vₕ .= a .* uₕ .+ wₕ` into a `VectorElement` thread under this
policy.

A warm call allocates a fixed number of bytes per call. At four threads
(Julia 1.13.4, Apple M2), a stencil such as `D₋ₓ!` takes about 1.6 kB, a vector operator
such as `divₕ!` about 3.2 kB, and `assemble!` of a bilinear form about 8.2 kB. The count
does not depend on the grid size. It scales with the number of threaded regions: each
`Threads.@threads` loop creates one `Task` per thread, so the count grows with the thread
count (about 0.9 kB for a stencil at two threads). A multigrid V-cycle also grows with its
number of levels. Zero bytes is out of reach under this policy, since a `Task` is a heap
object. For a threaded policy that allocates nothing, use [`CpuThreadTeams`](@ref), which
allocates 0 B on every operation in the zero-allocation table, or [`CpuPolyester`](@ref),
which allocates 0 B on most of them.

See also: [`CpuSerial`](@ref), [`CpuPolyester`](@ref), [`CpuThreadTeams`](@ref),
[`ExecutionPolicy`](@ref).
"""
struct CpuThreaded <: CpuPolicy end

"""
    CpuPolyester() <: CpuPolicy

Polyester-batched execution policy.

Named for the provider, matching [`CpuSerial`](@ref) and [`CpuThreaded`](@ref), so the name
makes the `using Polyester` requirement self-evident.

Directs grid operations and form assembly through `Polyester.jl`'s `@batch`, a primitive
whose per-call overhead is low enough to pay off on grids where [`CpuThreaded`](@ref)'s
`Threads.@threads` does not. The sweeps this policy selects are
implemented in the `BramblePolyesterExt` package extension, not here: `using Polyester` must
be loaded before this policy reaches one of them, or the call errors naming the package,
matching [`metal_backend`](@ref)'s precedent. `Parallel()` means `Threads.@threads`.

Its crossover against `CpuSerial` falls at smaller sizes than [`CpuThreaded`](@ref)'s for
every workload measured, `D₋ₓ!` and the warmed broadcast axpy `vₕ .= a .* uₕ .+ wₕ`
included. `benchmark/policy_crossover.jl`
measures both on your machine.

Its reductions, `innerₕ`, `normₕ` and `inner₊` with or without `markers`, split the sum
into `Threads.nthreads()` fixed bands and add the band sums with `sum`, exactly as
[`CpuThreaded`](@ref) does, and return [`CpuThreaded`](@ref)'s value bitwise. The value
depends only on the data and `Threads.nthreads()`, never on how many threads are free, so a
reduction nested in another sweep, as in `Rₕ!(uₕ, x -> innerₕ(vₕ, vₕ) * x[1])`, returns
exactly the top-level value. It agrees with [`CpuSerial`](@ref) to rounding, since the bands
add the terms in another order, and on one thread it is [`CpuSerial`](@ref)'s value bitwise.
A task's first reduction allocates its band sums once.

A warm call under this policy allocates 0 bytes, on any grid, when the storage is a `Vector`
or a contiguous view of one; storage that is not, such as a strided view, allocates on every
call. Differences, shifts, averages,
divergence, curl, `εₕ!`, `Rₕ!`, `avgₕ!` (masked and composite too), `innerₕ`, `inner₊`, the
broadcasts (a 0-dimensional array leaf too), the weight build, linear and bilinear assembly
and refill, the matrix-free product, a multigrid V-cycle, the explicit right-hand side
([`SemidiscretizeRHS`](@ref)) and the [`KroneckerLinearOperator`](@ref) product all allocate
0 B. Polyester copies what a loop captures into an argument box, and the box stays on the
stack when it holds only plain arrays and isbits values. So the loops never capture a form, a
space or a mesh: Bramble splits them into an isbits skeleton and their arrays, and each task
rebuilds them. No call reaches `Threads.@threads` or `Threads.@spawn`.

A function you supply that captures an array, as in an `avgₕ!` whose source is a closure
over a `Vector`, allocates nothing either, and sees its own objects: the loop holds a handle
to a slot that stores the function, not the function. Only a function of a type beyond the
256 that have slots, a call that finds all 64 slots of its type taken (or retired by an
interrupted call, for the session), and data the split cannot take apart, such as a
`BigFloat` coefficient or a `Dict`, fall back to a heap-allocated box. That costs an amount
per call that does not grow with the grid, and never changes the result. A task that throws
rethrows on the caller with the exception type and text [`CpuSerial`](@ref) gives.

See also: [`CpuThreaded`](@ref), [`CpuSerial`](@ref), [`CpuThreadTeams`](@ref),
[`ExecutionPolicy`](@ref).
"""
struct CpuPolyester <: CpuPolicy end

"""
    CpuThreadTeams() <: CpuPolicy

ThreadTeams-backed execution policy.

Runs the operations [`CpuThreaded`](@ref) threads on a worker team from `ThreadTeams.jl`,
and returns [`CpuThreaded`](@ref)'s results bitwise. The sweeps live in the
`BrambleThreadTeamsExt` package extension, so `using ThreadTeams` must be loaded before
this policy reaches one of them. Without it the call errors naming the package.

A warm call allocates 0 B on every operation in Bramble's zero-allocation test table:
stencils, vector operators, assembly, matrix-free and Kronecker products, multigrid, and
semidiscrete right-hand sides with coefficients. This holds on 1D, 2D and 3D grids, with
ghost cells and long stencils, and no storage type is excluded.

Idle workers spin for 100 µs after a region, then sleep. A call that follows a longer gap
pays a wake-up: in one measurement, a 65 × 65 stencil after a 1 ms gap took 7 to 20 µs
longer. `ThreadTeams.set_spin_time!(seconds)` lengthens the spin and removes that cost, at
the price of busy cores between calls: a 2 ms spin kept three cores busy. Bramble leaves
the default alone, so each caller decides.

See also: [`CpuThreaded`](@ref), [`CpuPolyester`](@ref), [`CpuSerial`](@ref),
[`ExecutionPolicy`](@ref).
"""
struct CpuThreadTeams <: CpuPolicy end

"""
    GpuPolicy <: ExecutionPolicy

Abstract supertype for the policies a device executes, currently [`GpuKernel`](@ref).

See also: [`CpuPolicy`](@ref), [`ExecutionPolicy`](@ref).
"""
abstract type GpuPolicy <: ExecutionPolicy end

# The other half of the locality trait: every `GpuPolicy` claims device memory,
# checked against what the backend's vector type actually is.
@inline locality(::GpuPolicy) = DeviceLocality()

"""
    GpuKernel() <: GpuPolicy

Device execution policy: work is dispatched to the accelerator rather than to a host loop.

What [`metal_backend`](@ref) carries by default. A GPU is massively parallel and cannot execute
serially, so `Serial()` would be a false statement about the hardware and would send CPU
assembly loops at device arrays.

The name states the launch mechanism only: work is dispatched to a device kernel. A kernel
launch only enqueues onto the device's queue; a host read of the result, or
[`ka_synchronize`](@ref), is the barrier. There is no handle to wait on. Kernels on one queue
run in its order, so a chain of operators needs no synchronise between its steps. The memory
locality lives in the `Locality` trait, which this policy claims through
[`locality`](@ref).

See also: [`GpuPolicy`](@ref), [`ExecutionPolicy`](@ref).
"""
struct GpuKernel <: GpuPolicy end

"""
    Serial

Alias for [`CpuSerial`](@ref), the spelling the package's call sites, tests and benchmark
baseline keys use.
"""
const Serial = CpuSerial

"""
    Parallel

Alias for [`CpuThreaded`](@ref).
"""
const Parallel = CpuThreaded

# The one message a Backend gives when its storage locality and its policy locality disagree:
# device storage under a CpuPolicy is memory a CPU loop cannot
# index element by element, and host storage under a GpuPolicy has no device to schedule
# against, so neither combination can execute anything. Lives in the inner constructor below
# rather than in `backend`'s keyword functions, so a direct `Backend{VT, MT, EP}()` spelling
# is caught too, not only the keyword paths. Kept distinct from `_throw_no_device_sweep`
# (`src/utils/linear_algebra.jl`), which is thrown when no device sweep is loaded, not for a
# backend that should never have been constructed.
@noinline function _throw_backend_locality_mismatch(VT, EP)
    throw(
        ArgumentError(
        "Backend vector type $VT has locality $(locality(VT)), but execution policy $EP has " *
        "locality $(locality(EP())): a Backend's storage and its execution policy must agree " *
        "on locality, or the combination cannot execute anything.",
    ),
    )
end

# The one message a Backend gives when its vector and matrix storage disagree on locality:
# a backend is meant to be wholly host or wholly device, and a
# device VT with a host MT (or the reverse) is not a configuration anyone means to build.
# Kept as its own helper rather than folded into `_throw_backend_locality_mismatch` above --
# that message is already VERIFIED and asserted on by a test, and this one names a different
# pair of arguments (VT, MT rather than VT, EP), so sharing a helper would mean branching on
# which pair to print rather than just calling the right one.
@noinline function _throw_backend_matrix_locality_mismatch(VT, MT)
    throw(
        ArgumentError(
        "Backend vector type $VT has locality $(locality(VT)), but matrix type $MT has " *
        "locality $(locality(MT)): a Backend's vector and matrix storage must agree on " *
        "locality, or the combination cannot execute anything.",
    ),
    )
end

# The one message a Backend gives when a `GpuOffload` policy's requested element type cannot
# be represented on the device backend it wraps (e.g. `Float64` on a Metal device backend,
# which only supports `Float32`/`Float16`). Checked here, in the `Backend` inner constructor,
# rather than in `GpuOffload`'s own constructor (`GpuOffload(device_backend)` alone must
# succeed regardless of what element type is later requested through `backend(T; policy)`).
@noinline function _throw_gpu_offload_eltype_mismatch(requested, device)
    throw(
        ArgumentError(
        "GpuOffload backend requested element type $requested, but its wrapped device " *
        "backend only supports $device: $requested cannot be represented on the device.",
    ),
    )
end

# No-op for every policy but `GpuOffload`, whose method is added once `GpuOffload` itself is
# defined below (it wraps a `Backend`, so it cannot be declared before `Backend` is).
@inline _check_gpu_offload_eltype(::Type{VT}, ::Type{EP}) where {VT, EP} = nothing

"""
    Backend{VT, MT, EP}()

Compile-time descriptor specifying vector type `VT`, matrix type `MT`, and execution policy `EP`.

# Type parameters
- `VT<:DenseVector`: Concrete dense vector type (for CPU or GPU).
- `MT<:AbstractMatrix`: Concrete matrix type (e.g. `SparseMatrixCSC{Float64, Int}` or `Matrix{Float64}`).
- `EP<:ExecutionPolicy`: An [`ExecutionPolicy`](@ref), for example [`Serial`](@ref), [`Parallel`](@ref),
  [`CpuPolyester`](@ref), [`CpuThreadTeams`](@ref) or [`GpuKernel`](@ref).

All three parameters must agree on [`locality`](@ref): a backend is meant to be wholly host --
a `Vector` alongside a CPU sparse or dense matrix, run under a [`CpuPolicy`](@ref) -- or wholly
device -- once a vendor is chosen, `VT`, `MT` and the policy are all that vendor's. Any other
combination (a device `VT` with a host `MT`, a device `VT` with a `CpuPolicy`, or a host `VT`
with a `GpuPolicy`) is rejected at construction rather than accepted and left to fail on first
use.

# Throws
- `ArgumentError`: `locality(VT) != locality(EP())`.
- `ArgumentError`: `locality(MT) != locality(VT)`.
- `ArgumentError`: `EP` is a [`GpuOffload`](@ref) whose wrapped device backend only supports
  an element type other than `eltype(VT)`.

See also: [`backend`](@ref), [`vector_type`](@ref), [`matrix_type`](@ref), [`execution_policy`](@ref), [`locality`](@ref).
"""
struct Backend{VT <: DenseVector, MT <: AbstractMatrix, EP <: ExecutionPolicy}
    function Backend{VT, MT, EP}() where {
            VT <: DenseVector, MT <: AbstractMatrix, EP <: ExecutionPolicy}
        locality(VT) === locality(EP()) || _throw_backend_locality_mismatch(VT, EP)
        locality(MT) === locality(VT) || _throw_backend_matrix_locality_mismatch(VT, MT)
        _check_gpu_offload_eltype(VT, EP)
        return new{VT, MT, EP}()
    end
end

"""
    vector_type(backend::Backend{VT}) -> Type{VT}
    vector_type(::Type{<:Backend{VT}}) -> Type{VT}

Return the vector type `VT` configured for `backend`.
"""
@inline vector_type(::Backend{VT, MT, EP}) where {VT, MT, EP} = VT
@inline vector_type(::Type{<:Backend{VT, MT, EP}}) where {VT, MT, EP} = VT

# `Backend`'s half of the locality trait: reads `VT` alone, since `VT`
# is the storage a sweep actually indexes. `MT` is not consulted here: the `Backend`
# constructor checks `MT` against `VT` separately.
@inline locality(be::Backend) = locality(vector_type(be))
@inline locality(::Type{BT}) where {BT <: Backend} = locality(vector_type(BT))

"""
    matrix_type(backend::Backend{<:Any, MT}) -> Type{MT}
    matrix_type(::Type{<:Backend{<:Any, MT}}) -> Type{MT}

Return the matrix type `MT` configured for `backend`.
"""
@inline matrix_type(::Backend{VT, MT, EP}) where {VT, MT, EP} = MT
@inline matrix_type(::Type{<:Backend{VT, MT, EP}}) where {VT, MT, EP} = MT

"""
    execution_policy(backend::Backend{<:Any, <:Any, EP}) -> EP
    execution_policy(::Type{<:Backend{<:Any, <:Any, EP}}) -> EP

Return the [`ExecutionPolicy`](@ref) instance configured for `backend`.

For a [`GpuOffload`](@ref) backend this is the wrapped inner policy `I()`, not the `GpuOffload`
wrapper, so every concrete-policy dispatch site sees the policy that runs the host work.
"""
@inline execution_policy(::Backend{VT, MT, EP}) where {VT, MT, EP} = EP()
@inline execution_policy(::Type{<:Backend{VT, MT, EP}}) where {VT, MT, EP} = EP()

"""
    backend(; vector_type = Vector{Float64}, matrix_type = SparseMatrixCSC{Float64, Int}, policy::ExecutionPolicy = Serial()) -> Backend

Construct a [`Backend`](@ref) configuration.

# Keywords
- `vector_type`: Dense vector type (default: `Vector{Float64}`).
- `matrix_type`: Matrix type (`SparseMatrixCSC{Float64, Int}` by default).
- `policy`: An [`ExecutionPolicy`](@ref) instance (default: `Serial()`).

# Returns
- `Backend`: Singleton instance parameterized by `(vector_type, matrix_type, typeof(policy))`.

# Throws
- `ArgumentError`: `vector_type`, `matrix_type` and `policy` disagree on [`locality`](@ref) --
  see [`Backend`](@ref).

# Examples
```jldoctest
using Bramble, SparseArrays
b = backend()
b isa Backend{Vector{Float64}, SparseMatrixCSC{Float64, Int}, Serial}

# output
true
```
"""
@inline backend(;
    vector_type = Vector{Float64},
    matrix_type = SparseMatrixCSC{Float64, Int},
    policy::ExecutionPolicy = Serial()
) = Backend{vector_type, matrix_type, typeof(policy)}()

"""
    backend(::Type{T}; policy::ExecutionPolicy = Serial()) -> Backend{Vector{T}, SparseMatrixCSC{T, Int}, typeof(policy)}

Construct the default dense-vector, sparse-matrix backend over scalar coordinate type `T`.

Allows meshes to inherit their scalar coordinate type from the underlying geometric domain.

# Arguments
- `T`: Coordinate and scalar element type (e.g. `Float64`, `Float32`).

# Keywords
- `policy`: An [`ExecutionPolicy`](@ref) instance (default: `Serial()`).

# Examples
```jldoctest
using Bramble, SparseArrays
using Bramble: vector_type, matrix_type
b = backend(Float32)
vector_type(b) === Vector{Float32} && matrix_type(b) === SparseMatrixCSC{Float32, Int}

# output
true
```
"""
@inline backend(::Type{T}; policy::ExecutionPolicy = Serial()) where {T} = Backend{
    Vector{T}, SparseMatrixCSC{T, Int}, typeof(policy)}()

"""
    GpuOffload{I, DB}() <: CpuPolicy
    GpuOffload(device_backend::Backend, inner::CpuPolicy = CpuSerial()) -> GpuOffload

A [`CpuPolicy`](@ref) that wraps a host `inner` policy alongside a device [`Backend`](@ref)
`device_backend`, for host-side [`Backend`](@ref)s that offload individual calls (`Rₕ!`,
`avgₕ!`) to the device rather than running them on the host.

Carries no runtime fields: `I` and `DB` are type parameters only, so a
`Backend{VT, MT, GpuOffload{I, DB}}` still rebuilds `EP()` the way every other
[`ExecutionPolicy`](@ref) does. [`locality`](@ref) answers [`HostLocality`](@ref) for it, as
for any [`CpuPolicy`](@ref): the `Backend` it configures is a host backend, and `device_backend`
is only where the offloaded calls are dispatched, not this backend's own storage.
[`execution_policy`](@ref) on a `Backend` configured with a `GpuOffload` policy returns `I()`,
the wrapped inner policy instance, not the `GpuOffload` itself -- every existing
concrete-policy dispatch site sees the inner policy and behaves exactly as it does without a
`GpuOffload` in play.

# Throws
- `ArgumentError`: `GpuOffload(device_backend, ...)` with a `device_backend` whose
  [`locality`](@ref) is [`HostLocality`](@ref) -- nothing would be offloaded.
- `ArgumentError`: constructing a `Backend` with a `GpuOffload{I, DB}` policy whose requested
  vector element type cannot be represented by `device_backend`'s own vector element type
  (e.g. `Float64` requested against a Metal `device_backend`, which only supports `Float32`
  and `Float16`).

See also: [`CpuPolicy`](@ref), [`Backend`](@ref), [`metal_backend`](@ref), [`execution_policy`](@ref).
"""
struct GpuOffload{I <: CpuPolicy, DB <: Backend} <: CpuPolicy end

# A host `device_backend` would make every offloaded call fall back to the host silently, so
# it is refused here, where the backend is named, rather than left to a first call.
@inline function GpuOffload(device_backend::Backend, inner::CpuPolicy = CpuSerial())
    locality(device_backend) === DeviceLocality() ||
        _throw_gpu_offload_host_device_backend(device_backend)
    return GpuOffload{typeof(inner), typeof(device_backend)}()
end

@noinline function _throw_gpu_offload_host_device_backend(device_backend)
    throw(
        ArgumentError(
        "GpuOffload needs a device backend to offload to, but $(typeof(device_backend)) " *
        "has locality $(locality(device_backend)): every offloaded call would run on the host.",
    ),
    )
end

# `GpuOffload`'s half of the `execution_policy` contract: a `Backend` configured with a
# `GpuOffload` policy hands every concrete-policy dispatch site the wrapped inner policy
# instance instead of the `GpuOffload` wrapper itself.
@inline execution_policy(::Backend{VT, MT, GpuOffload{I, DB}}) where {VT, MT, I, DB} = I()
@inline execution_policy(::Type{<:Backend{VT, MT, GpuOffload{I, DB}}}) where {VT, MT, I, DB} = I()

# The `GpuOffload` half of the eltype check declared as a no-op above: refuses at `Backend`
# construction when the requested vector eltype cannot be represented by the wrapped device
# backend's own vector eltype.
@inline function _check_gpu_offload_eltype(::Type{VT}, ::Type{GpuOffload{I, DB}}) where {
        VT, I, DB}
    requested = eltype(VT)
    device = eltype(vector_type(DB))
    requested === device || _throw_gpu_offload_eltype_mismatch(requested, device)
    return nothing
end

"""
    backend_types(backend::Backend{VT, MT, EP}) -> Tuple{Type, Type{VT}, Type{MT}, Type{Backend{VT, MT, EP}}}
    backend_types(::Type{<:Backend{VT, MT, EP}}) -> Tuple{Type, Type{VT}, Type{MT}, Type{Backend{VT, MT, EP}}}

Return a 4-tuple containing `(eltype(VT), VT, MT, Backend{VT, MT, EP})`.
"""
@inline backend_types(backend::Backend{VT, MT, EP}) where {VT, MT, EP} = eltype(VT), VT, MT, typeof(backend)
@inline backend_types(::Type{<:Backend{VT, MT, EP}}) where {VT, MT, EP} = eltype(VT), VT, MT, Backend{VT, MT, EP}

"""
    supports_undef_construction(::Type{AT}) -> Bool

Whether an array type builds from an `undef` initializer, `AT(undef, dims...)`, rather than
from its dimensions alone, `AT(dims...)`.

The contract a custom array type opts into to be usable as a backend's `vector_type` or
`matrix_type`. `true` by default, which is what every `AbstractArray` in `Base` and in every
GPU package this repository has seen answers; a type constructed from its size alone
declares otherwise:

```julia
Bramble.supports_undef_construction(::Type{<:MySizedArray}) = false
```

Read at compile time from the type, so the branch it guards folds away and the compiler sees
through the allocation path. The three shipped backends never reach it -- `Vector`,
`DenseMatrix` and `SparseMatrixCSC` each have their own `@inline` method below -- so it is
the stated contract for the types that do.
"""
supports_undef_construction(::Type{<:AbstractArray}) = true

@noinline function _throw_sized_error(AT, dims, undef_form::Bool)
    kind = length(dims) == 1 ? "vector" : "matrix"
    size = length(dims) == 1 ? "$(dims[1])" : "$(dims)"
    args = join(("n", "m")[1:length(dims)], ", ")
    tried = undef_form ? "$AT(undef, $args)" : "$AT($args)"
    other = undef_form ? "supports_undef_construction($AT) = false" :
            "supports_undef_construction($AT) = true"
    error(
        "Cannot create $kind of type $AT with size $size: $tried is not defined. Define it, or, if this type constructs the other way, declare Bramble.$other.",
    )
end

# The one place either constructor is chosen, for a vector (`dims` of length 1) or a matrix
# (length 2). `hasmethod` catches a type that declares the trait it does not honour, which
# is the only failure left once the choice itself is static.
@inline function _undef_or_sized(::Type{AT}, dims::Vararg{Integer, N}) where {AT, N}
    if supports_undef_construction(AT)
        hasmethod(AT, Tuple{UndefInitializer, Vararg{Int, N}}) || _throw_sized_error(AT, dims, true)
        return AT(undef, dims...)
    end
    hasmethod(AT, Tuple{Vararg{Int, N}}) || _throw_sized_error(AT, dims, false)
    return AT(dims...)
end

"""
    vector(backend::Backend{VT}, n::Integer) -> VT

Allocate an uninitialized vector of length `n` using vector type `VT` configured in `backend`.

# Arguments
- `backend`: Target backend instance.
- `n`: Number of vector elements.

Which constructor is used is decided by [`supports_undef_construction`](@ref)`(VT)`, from
the type alone.

# Throws
- `ErrorException`: If `VT` does not define the constructor its trait declares.
"""
function vector(::Backend{VT, MT, EP}, n::Integer) where {VT, MT, EP}
    return _undef_or_sized(VT, n)
end

# Specialized zero-overhead method for standard Vector{T}
@inline vector(::Backend{VT, MT, EP}, n::Integer) where {MT, T, VT <: Vector{T}, EP} = VT(undef, n)

"""
    matrix(backend::Backend{<:Any, MT}, n::Integer, m::Integer) -> MT

Allocate a matrix of dimensions `n × m` using matrix type `MT` configured in `backend`.

For dense matrix types, allocates uninitialized storage via `MT(undef, n, m)`.
For sparse matrix types (`SparseMatrixCSC`), allocates an empty sparse matrix via `spzeros(T, Ti, n, m)`.

# Arguments
- `backend`: Target backend instance.
- `n`: Number of rows.
- `m`: Number of columns.

Which constructor is used is decided by [`supports_undef_construction`](@ref)`(MT)`, from
the type alone.

# Throws
- `ErrorException`: If `MT` does not define the constructor its trait declares.
"""
function matrix(::Backend{VT, MT, EP}, n::Integer, m::Integer) where {VT, MT, EP}
    return _undef_or_sized(MT, n, m)
end

# Specialized zero-overhead methods for `Matrix{T}` and sparse matrix types. Other
# `DenseMatrix` types go through `_undef_or_sized`, which honours their
# `supports_undef_construction`; `MtlMatrix` and `SparseMatrixCSR` have their own methods.
@inline matrix(
    ::Backend{VT, MT, EP}, n::Integer, m::Integer
) where {VT, T, MT <: Matrix{T}, EP} = MT(undef, n, m)
@inline matrix(
    ::Backend{VT, MT, EP}, n::Integer, m::Integer
) where {VT, T, Ti, MT <: SparseMatrixCSC{T, Ti}, EP} = spzeros(T, Ti, n, m)

"""
    backend_eye(backend::Backend, n::Integer) -> AbstractMatrix

Construct an ``n \\times n`` identity matrix matching the matrix type configured in `backend`.
"""
@inline backend_eye(backend::Backend, n::Integer) = _backend_eye(matrix_type(backend), n)
@inline _backend_eye(::Type{<:SparseMatrixCSC{T, Ti}}, n::Integer) where {T, Ti} = SparseMatrixCSC{T, Ti}(I, n, n)
@inline _backend_eye(::Type{<:Matrix{T}}, n::Integer) where {T} = Matrix{T}(I, n, n)
function _backend_eye(::Type{MT}, n::Integer) where {T, MT <: AbstractMatrix{T}}
    A = _backend_zeros(MT, n)
    for i in 1:n
        A[i, i] = one(T)
    end
    return A
end

"""
    backend_zeros(backend::Backend, n::Integer) -> AbstractMatrix

Construct an ``n \\times n`` zero matrix matching the matrix type configured in `backend`.
"""
@inline backend_zeros(backend::Backend, n::Integer) = _backend_zeros(matrix_type(backend), n)
@inline _backend_zeros(::Type{<:SparseMatrixCSC{T, Ti}}, n::Integer) where {T, Ti} = spzeros(T, Ti, n, n)
function _backend_zeros(::Type{MT}, n::Integer) where {T, MT <: AbstractMatrix{T}}
    return fill!(_undef_or_sized(MT, n, n), zero(T))
end

"""
    eltype(backend::Backend{VT}) -> Type
    eltype(::Type{<:Backend{VT}}) -> Type

Return the coordinate and scalar element type of vector type `VT` configured in `backend`.
"""
@inline Base.eltype(::Type{<:Backend{VT, MT, EP}}) where {VT, MT, EP} = eltype(VT)

function Base.show(io::IO, be::Backend{VT, MT, EP}) where {VT, MT, EP}
    if get(io, :compact, false)
        print(io, "Backend{$(eltype(be))}")
    else
        print(io, "Backend(vector = $VT, matrix = $MT, policy = $EP)")
    end
end

"""
    metal_backend(::Type{T} = Float32; policy::ExecutionPolicy = GpuKernel()) -> Backend

Construct a Metal GPU [`Backend`](@ref) backed by `Metal.jl` arrays.

Requires `using Metal` in the caller environment. Apple Silicon GPUs support `Float32`
and `Float16`, but do not support 64-bit floating point arithmetic.

**A function projected on this backend has to be GPU-compilable.** `Rₕ(W, f)` on a
`metal_backend` space compiles `f` into a device kernel rather than calling it from a host
loop, so `f` must be device-compilable: no `Float64` literals (a bare literal like `0.5`
forces double precision, which Apple Silicon GPUs do not support -- write `x[1] / 2`, not
`x[1] * 0.5`), no allocations, and no calls to a non-inlineable or host-only function.
`x -> sin(x[1])` compiles; anything capturing a boxed value or calling out to the host does
not, and fails at compile time with a dynamic-invocation error rather than at the call site.

# Arguments
- `T`: Floating-point element type (`Float32` or `Float16`, default: `Float32`).

# Keywords
- `policy`: Execution policy instance (default: [`GpuKernel`](@ref)). A [`CpuPolicy`](@ref) is
  rejected at construction, not accepted and left to fail on first use: Metal's device arrays
  answer [`DeviceLocality`](@ref) to [`locality`](@ref), a `CpuPolicy` answers
  [`HostLocality`](@ref), and [`Backend`](@ref)'s inner constructor requires the two to agree.

# Throws
- `ErrorException`: If `Metal.jl` is not loaded.
- `ArgumentError`: If `policy` is a [`CpuPolicy`](@ref) (locality mismatch), or if `T` is a
  numeric type other than `Float16` and `Float32` (with `Metal.jl` loaded), such as `Float64`.
"""
function metal_backend(T::Type = Float32; policy::ExecutionPolicy = GpuKernel())
    return _metal_backend(T, policy)
end
function _metal_backend(::Type, ::ExecutionPolicy)
    return error(
        "metal_backend requires Metal.jl. Add `using Metal` before calling this function."
    )
end

"""
    metal_sparse_csr(A::SparseMatrixCSC) -> MetalSparseMatrixCSR

Convert a host `SparseMatrixCSC` to a sparse matrix in compressed sparse row (CSR) format,
stored in Metal device memory.

Requires `using Metal` in the caller environment. The conversion is sparse-to-sparse
throughout -- `A` is never densified.

# Arguments
- `A`: The host sparse matrix to convert.

# Throws
- `ErrorException`: If `Metal.jl` is not loaded.
"""
function metal_sparse_csr(A)
    return error(
        "metal_sparse_csr requires Metal.jl. Add `using Metal` before calling this function."
    )
end

"""
    metal_sparse_csc(A::SparseMatrixCSC) -> MetalSparseMatrixCSC

Convert a host `SparseMatrixCSC` to a sparse matrix in compressed sparse column (CSC) format,
stored in Metal device memory.

Requires `using Metal` in the caller environment. `SparseMatrixCSC`'s own storage already is
CSC, so no format conversion happens -- its fields are placed in device memory as-is.

# Arguments
- `A`: The host sparse matrix to convert.

# Throws
- `ErrorException`: If `Metal.jl` is not loaded.
"""
function metal_sparse_csc(A)
    return error(
        "metal_sparse_csc requires Metal.jl. Add `using Metal` before calling this function."
    )
end

# Test/mock hook: when set to a Bool, `gpu_backend` uses it in place of `_gpu_functional`,
# for testing device failure without method overwriting (which emits compiler warnings).
const _gpu_functional_override = Ref{Union{Nothing, Bool}}(nothing)

"""
    _gpu_functional(::Val{name}) -> Bool

Whether the GPU extension named by `name` (a `Symbol`, e.g. `:metal`) has a functional
device, not merely that the corresponding package loaded.

Defaults to `false` for every name: loading a GPU package extension (`using Metal`, and
in future `using CUDA`/`using AMDGPU`) succeeds on any platform, whether or not that
host actually has the accelerator's hardware and drivers -- it degrades gracefully
rather than erroring. `ext/BrambleMetalExt.jl` adds a method for `Val(:metal)` that answers
`Metal.functional()`, the one call that actually probes the device. A method returns only
its backend's own answer: [`gpu_backend`](@ref) reads the test hook
`_gpu_functional_override` before it calls this. It requires both this and the extension
being loaded.

It is declared with the generic `::Val` signature (rather than `::Val{:metal}` itself) so that
`BrambleMetalExt`'s own `Val(:metal)` method is strictly more specific than this stub --
otherwise the extension's method would silently overwrite this one instead of adding to
it, which precompilation reports as method overwriting.
"""
_gpu_functional(::Val) = false

"""
    gpu_backend(::Type{T} = Float32; policy::ExecutionPolicy = GpuKernel()) -> Backend

Construct a GPU [`Backend`](@ref) for whichever accelerator extension is loaded **and**
has a functional device.

Detects a loaded GPU package extension with `Base.get_extension`, checks
`_gpu_functional` for that device, and forwards to the backend's own constructor:
currently [`metal_backend`](@ref), under `using Metal` with `Metal.functional()` true. A
CUDA or AMDGPU extension joins this dispatch once it exists.

# Arguments
- `T`: Floating-point element type (default: `Float32`).

# Keywords
- `policy`: Execution policy instance (default: [`GpuKernel`](@ref)).

# Throws
- `ErrorException`: two distinct diagnoses, deliberately not sharing a message. If no GPU
  extension is loaded at all, the message names the package to load, chosen from the host
  architecture: Metal on Apple Silicon, CUDA on Linux/Windows, and a generic "no GPU
  hardware" message otherwise. If a GPU extension *is* loaded but its device is not
  functional (e.g. `using Metal` on a host without working Metal drivers), the message
  says so instead -- that is a driver, hardware or virtualisation problem, not a missing
  `using`.

See also: [`metal_backend`](@ref), [`backend`](@ref).
"""
function gpu_backend(T::Type = Float32; policy::ExecutionPolicy = GpuKernel())
    if Base.get_extension(Bramble, :BrambleMetalExt) !== nothing
        override = _gpu_functional_override[]
        functional = override === nothing ? _gpu_functional(Val(:metal)) : override
        functional || return _throw_metal_not_functional()
        return metal_backend(T; policy)
    end
    return _throw_no_gpu_backend()
end

# Kept distinct from `_throw_no_gpu_backend` below on purpose:
# a functional-device failure is a driver, hardware or virtualisation problem, which no
# `using` statement fixes, so it must not share a message with the "nothing loaded" case.
@noinline function _throw_metal_not_functional()
    return error(
        "gpu_backend found Metal.jl loaded, but Metal.functional() is false: no functional " *
        "Metal device was found. This is a driver, hardware or virtualisation problem, not " *
        "a missing `using Metal`.",
    )
end

# `BrambleMetalExt` is the only GPU extension this package has today; a `BrambleCUDAExt`/
# `BrambleAMDGPUExt` check joins the chain above the same way once those extensions and
# their own `cuda_backend`/`amdgpu_backend` constructors exist.
# `Base.get_extension` on a name nothing declares simply never returns non-`nothing`,
# so there is nowhere to hook a check in today without calling a constructor this package
# does not yet define.
@noinline function _throw_no_gpu_backend()
    if Sys.isapple() && Sys.ARCH === :aarch64
        return error(
            "gpu_backend found no loaded GPU extension. Apple Silicon GPU detected: add " *
            "`using Metal` before calling this function to activate the Metal backend.",
        )
    elseif Sys.islinux() || Sys.iswindows()
        return error(
            "gpu_backend found no loaded GPU extension. Add `using CUDA` before calling " *
            "this function to activate the CUDA backend.",
        )
    else
        return error(
            "gpu_backend found no loaded GPU extension, and no supported GPU hardware was " *
            "found on this host.",
        )
    end
end

"""
    csr_backend(::Type{T} = Float64; policy::ExecutionPolicy = Serial()) -> Backend

Construct a `SparseMatrixCSR` [`Backend`](@ref) backed by `SparseMatricesCSR.jl`.

Requires `using SparseMatricesCSR` in the caller environment. A finite-difference stencil
is assembled row by row, which compressed sparse row storage reaches without the column
scatter a `SparseMatrixCSC` assembly needs.

# Arguments
- `T`: Coordinate and scalar element type (default: `Float64`).

# Keywords
- `policy`: Execution policy instance (default: [`Serial`](@ref)).

# Throws
- `ErrorException`: If `SparseMatricesCSR.jl` is not loaded.
"""
function csr_backend(T::Type = Float64; policy::ExecutionPolicy = Serial())
    return _csr_backend(T, policy)
end
function _csr_backend(::Type, ::ExecutionPolicy)
    return error(
        "csr_backend requires SparseMatricesCSR.jl. Add `using SparseMatricesCSR` before calling this function."
    )
end
