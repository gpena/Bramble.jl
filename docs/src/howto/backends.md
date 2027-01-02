```@meta
CurrentModule = Bramble
```

# [Assemble on several threads](@id howto_backends)

**Goal.** Make `assemble` use several threads, and check that it returns what the serial
path returns.

**You need.** A mesh and a form ([forms tutorial](@ref tutorial_form)). Start Julia with
more than one thread, for example `julia --threads=4`, or the threaded policy runs on one.

## The backend carries the policy

A [`Backend`](@ref) fixes the vector type, the matrix type and an
[`ExecutionPolicy`](@ref). The mesh holds it, and every grid space and form made from the
mesh inherits it. The default policy is [`Serial`](@ref), so nothing threads until you ask.

```@example backends
using Bramble
using Bramble: execution_policy

Ω = domain(interval(0.0, 1.0))

@assert execution_policy(mesh(Ω, 33)) === Serial()
@assert execution_policy(gridspace(mesh(Ω, 33))) === Serial()
@assert execution_policy(mesh(Ω, 33)) !== Parallel()

execution_policy(mesh(Ω, 33)), execution_policy(gridspace(mesh(Ω, 33)))
```

## Ask for threads

Pass a backend built with [`Parallel`](@ref) when you create the mesh:

```@example backends
Ωₛ = mesh(Ω, 33; backend = backend(policy = Serial()))
Ωₚ = mesh(Ω, 33; backend = backend(policy = Parallel()))

@assert execution_policy(gridspace(Ωₛ)) === Serial()
@assert execution_policy(gridspace(Ωₚ)) === Parallel()
@assert execution_policy(gridspace(Ωₛ)) !== execution_policy(gridspace(Ωₚ))

execution_policy(gridspace(Ωₛ)), execution_policy(gridspace(Ωₚ))
```

The same works in any dimension. [`Serial`](@ref) and [`Parallel`](@ref) are the short names
of [`CpuSerial`](@ref) and [`CpuThreaded`](@ref), which use `Base.Threads.@threads`. The
call sites do not change: `assemble`, `assemble!`, `Rₕ!`, `avgₕ!`, `innerₕ` and the other
operations that can thread read the policy from the space.

## Check that threads change nothing

Assemble one form under both policies and compare. The form needs a two-dimensional mesh
large enough that every thread has rows to fill:

```@example backends
using SparseArrays

Ω² = domain(interval(0.0, 1.0) × interval(0.0, 1.0))

function assemble_pair(policy)
    Ωₕ = mesh(Ω², (65, 65); backend = backend(policy = policy))
    Wₕ = gridspace(Ωₕ)
    fₕ = Rₕ(Wₕ, x -> sin(π * x[1]) * cos(π * x[2]))
    a = form(Wₕ, Wₕ, (u, v) -> inner₊(∇ₕ(u), ∇ₕ(v)) + innerₕ(u, v))
    l = form(Wₕ, v -> innerₕ(fₕ, v))
    return assemble(a), assemble(l)
end

Aₛ, bₛ = assemble_pair(Serial())
Aₚ, bₚ = assemble_pair(Parallel())

# 65 × 65 nodes, a five-point stencil: 5 entries per row, minus 4 · 65 at the edges
@assert size(Aₛ) == (65^2, 65^2) && length(bₛ) == 65^2
@assert nnz(Aₛ) == 5 * 65^2 - 4 * 65
@assert sum(abs, bₛ) > 0    # control: the load is nonzero
@assert Aₚ == Aₛ
@assert bₚ ≈ bₛ

nnz(Aₚ), length(bₚ)
```

The matrix has one row per node, ``65^2 = 4225``, and the five-point stencil gives it ``5 \cdot 65^2 - 4 \cdot 65 = 20865`` stored entries. It is identical entry by entry under both policies. Reductions such as `innerₕ` add their terms in
another order under a threaded policy, so compare vectors and scalars built from them with
`≈`.

## Use the Polyester policy

[`CpuPolyester`](@ref) is a threaded policy built on `Polyester.jl`'s `@batch`. The type
ships with Bramble, but its sweeps live in an extension that loads with `using Polyester`.
Without it, the first threaded call throws an error that names the package.

```julia
using Bramble, Polyester
using Bramble: CpuPolyester, execution_policy

be = backend(policy = CpuPolyester())
Ωₕ = mesh(domain(interval(0.0, 1.0)), 100_000; backend = be)
execution_policy(gridspace(Ωₕ))   # CpuPolyester()
```

## Use the ThreadTeams policy

[`CpuThreadTeams`](@ref) runs the same threaded operations on a worker team from
`ThreadTeams.jl`. Like `CpuPolyester`, the type ships with Bramble and its sweeps live in an
extension, here one that loads with `using ThreadTeams`. Without it, the first threaded call
throws an error that names the package. Results match `CpuThreaded` bit for bit.

```julia
using Bramble, ThreadTeams
using Bramble: CpuThreadTeams, execution_policy

be = backend(policy = CpuThreadTeams())
Ωₕ = mesh(domain(interval(0.0, 1.0)), 100_000; backend = be)
execution_policy(gridspace(Ωₕ))   # CpuThreadTeams()
```

Idle workers spin for 100 µs after a call, then sleep. A call that comes after a longer gap
pays a wake-up. `ThreadTeams.set_spin_time!(seconds)` lengthens the spin, which removes
the wake-up at the price of busy cores between calls. Bramble leaves the default alone:

```julia
ThreadTeams.set_spin_time!(0.002)   # spin for 2 ms before sleeping
```

That setting holds for the whole Julia session. To keep the workers awake only during a
loop with serial work between its threaded calls, wrap the loop in
`ThreadTeams.parallel_phase`:

```julia
uₕ = element(gridspace(Ωₕ))
ThreadTeams.parallel_phase() do
    for t in 0.1:0.1:1.0
        Rₕ!(uₕ, x -> sin(t * x))   # threaded
        # serial work: write a file, update a parameter
    end
end
```

Either way, a waiting worker keeps its core busy, which slows anything else that needs the
core, such as BLAS threads or another program.

## Choose between the policies

There is no size threshold. A `Parallel()` backend threads every call that can thread, small
ones included, so starting threads can cost more than the work it saves.

- Keep `Serial()` for small calls that repeat, such as an operator inside a time loop.
- Use `Parallel()` when one call is large, such as assembling over a fine mesh, and you
  want no extra package. It spawns a task per thread on every call, so each call
  allocates a little.
- Use `CpuPolyester()` or `CpuThreadTeams()` when allocations matter, as in a threaded
  call inside a loop. Both need their package. `CpuThreadTeams()` allocates nothing on a
  warm call, on every operation Bramble's zero-allocation tests cover. `CpuPolyester()`
  allocates nothing on nearly all of them.
- Prefer `CpuThreadTeams()` to `CpuPolyester()` if you also use Metal. Loading
  `ThreadTeams` is light and leaves Metal's first launch alone, which `Polyester` slows.

[`Bramble.profile_backends`](@ref) times a sweep kernel under each policy on your machine
and lists the size from which each one stays ahead. It does not time assembly, so treat
its answer as a first guess. Call it once per session, by hand.

!!! warning "Use `assemble`, not `assemble_parallel!`"
    [`assemble_parallel!`](@ref) threads whatever the backend says. It exists for a
    deliberate comparison. Build the backend you want and call `assemble`.

## See also

- [`backend`](@ref), [`Backend`](@ref) and [`execution_policy`](@ref) for the full
  signatures, including the storage types.
- [Utilities reference](@ref "Linear algebra backends") for the policy hierarchy.
