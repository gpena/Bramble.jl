```@meta
CollapsedDocStrings = false
CurrentModule = Bramble
```

# GPU acceleration

The [backend tutorial](../tutorials/backend.md) covers how to *choose* a GPU backend
([`metal_backend`](@ref), [`gpu_backend`](@ref)) and what it changes about calling
`Rₕ!`/`avgₕ!`/`assemble`. This page covers the machinery underneath: how a device kernel
gets from one source file to every backend, how a form gets assembled into device memory,
and the traps that machinery sprang while it was being built
([gpena/Bramble.jl#94](https://github.com/gpena/Bramble.jl/issues/94),
[#174](https://github.com/gpena/Bramble.jl/issues/174),
[#250](https://github.com/gpena/Bramble.jl/issues/250)).

**No general performance claim is made on this page.** The comparisons below were measured
on one Apple M2 host with the scripts they name; rerun those scripts before relying on them
for another machine.

## Storage decides locality; nothing declares it

A [`Backend`](@ref) is `Backend{VT, MT, EP}`: a vector type, a matrix type and an
[`ExecutionPolicy`](@ref), carried as type parameters alone. What decides whether a piece
of work can run on a device is not the policy -- it is [`locality`](@ref), and locality is
derived from the array type, never declared by a caller or a policy's name:

```julia
Bramble.locality(::Type{<:AbstractArray}) = Bramble.HostLocality()   # the fallback
Bramble.locality(::Type{<:GPUArraysCore.AbstractGPUArray}) = Bramble.DeviceLocality()
```

`MtlVector` and `MtlMatrix` subtype `AbstractGPUArray`, so the second method covers them
and `BrambleMetalExt` adds no vector or matrix method of its own. Only the Metal sparse
types, which are not `AbstractGPUArray`, get one each.

[`CpuPolicy`](@ref) claims [`HostLocality`](@ref); [`GpuPolicy`](@ref) claims
[`DeviceLocality`](@ref). [`Backend`](@ref)'s inner constructor requires the vector type,
the matrix type and the policy to all agree on locality, and rejects the combination
outright otherwise
([gpena/Bramble.jl#298](https://github.com/gpena/Bramble.jl/issues/298)): a `GpuPolicy`
paired with host storage, or a `CpuPolicy` paired with device storage, is refused at
`Backend{...}()` rather than accepted and left to fail the first time a sweep scalar-indexes
device memory several frames later.

**This is the single most load-bearing rule for anyone adding a device method.** Every
device-specific method in the package keys on `::DeviceLocality`, never on `::GpuPolicy`:

```julia
using Bramble: GpuPolicy

@noinline _sweep_for!(::DeviceLocality, policy::GpuPolicy, v, idxs, f) = _gpu_for!(policy, v, idxs, f)
```

A method written `f(::GpuPolicy, ...)` instead of `f(::DeviceLocality, ::GpuPolicy, ...)`
is silently unreachable: `locality` is checked on the *storage*, and the dispatch tables
this package builds (`_sweep_for!`/`_sweep_scatter_for!` in
`src/utils/linear_algebra.jl`, `_scatter_position`/`_scatter_add!`/`_flush_device_scatter!`/
`_zero_stored!` in `src/assembly/bilinear_traversal.jl`) all branch on locality first, policy
second. Keying on the policy alone skips that branch and never gets called.

## The extension-contract idiom

A package extension cannot introduce a new binding into the parent module -- it can only
add methods to names the parent already declared. Every device seam in this package
follows the same shape because of that constraint: `src/` binds a stub function that
raises a helpful error naming the package to load, and the extension supplies the real
method once loaded. This is the same idiom `metal_backend`/`_metal_backend` and
`export_vtk`/`_export_vtk` already used before this milestone; [`ka_device`](@ref) (listed
in the [API reference](../api.md)) and [`ka_synchronize`](@ref) below are the two new
stubs it adds, and `_gpu_for!`/`_gpu_scatter_for!` and the `_launch_*!` family (declared
throughout `src/operators/` and `src/Bramble.jl`) follow the identical pattern for
the individual kernels.

```@autodocs
Modules = [Bramble]
Public = false
Filter = x -> x == Bramble.ka_synchronize
Pages = ["utils/device_kernels.jl", ]
```

## What a new GPU backend has to implement

This is the entire return on building this milestone on `KernelAbstractions.jl` rather
than directly on `Metal.jl`, and it is what v3.5.0's CUDA/ROCm/oneAPI extensions
(gpena/Bramble.jl#11) depend on: **a new backend inherits every kernel in
`ext/BrambleKernelAbstractionsExt.jl` through its own array type**. Each `@kernel` there
is written against `KernelAbstractions.Backend` alone and launched as
`some_kernel!(get_backend(out))(args...; ndrange = ...)`, so the launcher reads the device
off the array it fills (gpena/Bramble.jl#1070). The GPU package defines `get_backend` for its
own arrays. So a `CuVector` destination picks up the mesh, grid-space, difference, average,
vector-calculus and sparse SpMV/SpMM kernels with no further wiring. The operators pick
their path from the same array, forking on `locality(typeof(dest))`. Device storage goes to
the launcher, anything else to the host loop.

A backend still supplies one [`ka_device`](@ref) method, the public answer to "which
`KernelAbstractions.Backend` is this `Backend`'s device". `ext/BrambleMetalExt.jl`'s is one
line:

```julia
ka_device(::Backend{<:MtlVector, MT, EP}) where {MT, EP} = MetalBackend()
```

A backend also needs a `_gpu_functional(::Val{name})` method for its device probe
(`BrambleMetalExt` supplies it, alongside `ka_device`; it returns the backend's own answer
only, `gpu_backend` handles the test override), a `locality` method for any storage type
that is not an `AbstractGPUArray`, and typically its own
`vector`/`matrix`/`_backend_eye`/`_backend_zeros` allocation methods and a
`metal_backend`-style constructor -- but none of that touches the kernels themselves.
Once `get_backend` answers for a storage type, every `@kernel` in the extension is already
available on it.

**What a device sparse type must provide.** A device-resident CSR matrix that wants to
plug into bilinear form assembly (gpena/Bramble.jl#313) carries a field named `mirror`,
holding `rowptr`/`colval`/`nzval` host-side `Vector`s: `rowptr`/`colval` are host copies of
the matrix's own CSR structure, carried in the matrix's own index type `Ti` rather than
widened to `Int` -- on hardware where the device and host share physical memory (Apple
Silicon's unified DRAM), an `Int`-hardcoded mirror would cost more host memory than the
device arrays it stages for the moment `Ti` is narrower than `Int` -- and `nzval` is what a
scatter into the matrix actually accumulates into (the device array itself is left alone
until the sweep finishes). `src/assembly/bilinear_traversal.jl`'s `_scatter_position`/
`_scatter_add!` read `A.mirror` straight off the matrix under `::DeviceLocality`, duck-typed
rather than dispatched on a concrete type -- this file has no dependency on Metal or
`GPUArrays` and cannot name `MetalSparseMatrixCSR` -- so any type providing this one field,
of this shape, is a sparsity-search-and-scatter-ready backend with no further code in
`src/assembly/` at all. `MetalSparseMatrixCSR` (`ext/BrambleMetalExt.jl`) builds its `mirror`
once, when the matrix itself is built, straight from the host `Vector{Ti}`s already on hand
before they are uploaded to the device -- no conversion, no separate transfer.

## Where the kernels live, and where they do not

Every `@kernel` in the package lives in `ext/BrambleKernelAbstractionsExt.jl`. The file's
own header states the rule it holds itself to: written against
`KernelAbstractions.Backend` alone, never against `Metal.MtlVector` or any other concrete
device array type. The file mentions `Mtl`/`Metal` only inside comments stating this
agnosticism rule -- there is no executable reference to Metal anywhere in it. It carries:

- Mesh coordinate kernels: the fused `_uniform_mesh1d_init_kernel!` and
  `_nonuniform_mesh1d_metrics_kernel!`, which fill a device mesh's points and metrics, and
  `_refine_indices_kernel!`, which mirrors its `src/mesh/mesh1d.jl` CPU loop.
- The generic `_gpu_for!`/`_gpu_scatter_for!` seam that `_sweep_for!`/`_sweep_scatter_for!`
  (`src/utils/linear_algebra.jl`) dispatch into for any `DeviceLocality` destination under
  a `GpuPolicy`.
- [`Rₕ!`](@ref)'s and `avgₕ!`'s device kernels, one per rule covering every dimension,
  scalar or scattered into a composite's leaves, masked or not. The points argument (a
  vector in 1D, an `NTuple{D}` of axis vectors otherwise) picks how a point is built, and
  the destination (a vector or a tuple of leaf vectors) picks how it is stored. Each
  launches on `get_backend` of its destination.
- The difference, jump and average operator kernels, one body each covering every
  dimension via a bits `NTuple{D,Int}` and `@index(Global, Cartesian)`.
- The fused vector-calculus kernels. Divergence and Laplacian have one kernel each for
  every dimension: the per-axis arrays arrive as tuples and the per-axis terms are summed
  by a recursive left fold that unrolls at compile time. Curl keeps a 2D and a 3D kernel.
- The row-parallel sparse SpMV/SpMM kernels (below).
- [`ka_synchronize`](@ref)'s real method, `synchronize(get_backend(x))`.

`ext/BrambleMetalExt.jl` holds only what is genuinely Metal-specific: the `ka_device` and
`_gpu_functional` methods above, the `locality` methods for the sparse types, the
Metal-side `vector`/`matrix`/`_backend_eye`/`_backend_zeros` allocators, the `MetalSparseMatrixCSR`/`MetalSparseMatrixCSC` types
(placeholders behind an `isdefined(Metal, :MtlSparseMatrixCSR)` alias hook, since tagged
Metal.jl does not yet ship them -- JuliaGPU/Metal.jl#982 is open), their `mul!` methods, and
`_allocate_from_pattern` for a Metal matrix type. None of these are `@kernel`s: they are
ordinary Julia methods that construct Metal-specific storage and forward the array
fields into the backend-agnostic kernels above.

## A struct nesting a device array will not compile

Every kernel above takes its arrays -- destinations, mesh coordinate vectors, an `NTuple`
of quadrature nodes/weights -- as separate, top-level kernel arguments, or as a `Tuple` of
them, and never nested inside a wrapper struct passed as one argument. Checked against a
real Metal device while designing this: a struct holding an `MtlVector` field fails to
compile the moment it is a kernel argument, with

```
GPUCompiler.KernelError: passing non-bitstype argument
```

however small the wrapper. A `Tuple` of genuine arrays is fine -- `Adapt.jl` converts it
element-wise -- which is why the restriction and cell-average kernels take a `D >= 2`
mesh's axes as `pts::NTuple{D}`/`x::NTuple{D}` rather than the mesh itself, and why the difference
kernels take `h` already resolved to a plain array or `nothing`
(`Bramble._resolve_device_spacing`) rather than the `StarSpacings` wrapper that holds it
on the host.

## Sparse device matrices: row-parallel SpMV and SpMM

A device CSR matrix (`MetalSparseMatrixCSR` today) is multiplied with two kernels,
`_launch_spmv_csr!` and `_launch_spmm_csr!`, both in the KernelAbstractions extension and
both written against the matrix's raw `rowPtr`/`colVal`/`nzVal` arrays -- never the struct
itself, for the same non-bitstype reason as above. Each work item owns one output row
(SpMV) or one entry of a row (SpMM):

```julia
@kernel function _spmv_csr_kernel!(y, @Const(rowPtr), @Const(colVal), @Const(nzVal), @Const(x), α, β)
    row = @index(Global)
    acc = zero(eltype(y))
    for k in rowPtr[row]:(rowPtr[row + 1] - 1)
        acc += nzVal[k] * x[colVal[k]]
    end
    y[row] = iszero(β) ? α * acc : α * acc + β * y[row]
end
```

One work item never writes an entry another work item also writes, so there are no
atomics anywhere in either kernel. `ext/BrambleMetalExt.jl`'s `mul!(y, A::MetalSparseMatrixCSR, x, α, β)`
does the dimension checks and forwards `A.rowPtr`, `A.colVal`, `A.nzVal` into
`_launch_spmv_csr!`; `MetalSparseMatrixCSC` has no `mul!` at all, since a
row-parallel kernel needs row-major storage
-- its `mul!` methods raise, naming `metal_sparse_csr` as the fix.

`_allocate_from_pattern` for a Metal matrix type (`ext/BrambleMetalExt.jl`) builds the
system matrix's sparsity host-side with `SparseArrays.sparse!` -- the same combiner the
`SparseMatrixCSC` method already uses -- and transfers it once with `metal_sparse_csr`.
The matrix is *born* device-resident; nothing scatters into it element by element on the
device. `metal_sparse_csr` also builds the matrix's `mirror` field at this point (below),
straight from the host CSR arrays already in hand.

## Form assembly on a device

The sparsity pattern is discovered host-side, exactly as for any other backend, and a
refill sweep runs afterward for every subsequent `assemble!`. Both walks evaluate the
form's AST through `local_stencil`, which reads a leaf space's weights and its mesh's
spacings one grid point at a time -- reading `MtlVector` element by element is exactly the
`Scalar indexing is disallowed` failure this milestone hit repeatedly elsewhere. Both
walks route around it the same way: `host_weights` returns a `ScalarGridSpace` that
mirrors the *whole* space -- mesh and weights together -- to the host in one bulk transfer
per call, and the walk reads that mirror instead of the device space. On a host backend
`host_weights` is a no-op (`host_weights(Wc) === Wc`, not a copy).

Scatter never writes a device array element by element either. `_scatter_add!` for a
`DeviceLocality` matrix accumulates into `A`'s own `mirror` field
(`src/assembly/bilinear_traversal.jl`) -- read straight off the matrix, never resolved from a
cache -- and `_flush_device_scatter!` ends the sweep with one
`copyto!(A.nzVal, A.mirror.nzval)`, a single bulk transfer, not one write per nonzero. See
"What a device sparse type must provide" above for the field's shape.

**Read the mirror for what it is. The fill step performs no device compute.**
Every scatter-add above happens on the CPU, into the mirror's plain `Vector` storage, on
every backend. The device sparse matrix's own storage is touched exactly once per
assembly, by the bulk `copyto!` at the end. "Assembling on a device-backed space" is CPU
assembly plus an upload -- there is no device-side fill step to have sped up or slowed
down. Measured on this host (`innerₕ(D₋ₓ(U), D₋ₓ(V))`), device `assemble`/`assemble!` are
slower than the host path in 1D, 2D and 3D, both forms, with no offsetting benefit, because
the device never does anything the host wasn't already going to do. Full detail is in
[gpena/Bramble.jl#317](https://github.com/gpena/Bramble.jl/issues/317#issuecomment-5764380143).
Treat this path as a correctness fallback -- something that produces *a* device-resident
matrix for a consumer that needs entries, not a performance path. #317 has decided that the
fill stays on the host and is not moved to the device ("The device architecture decision",
below).

**What now assembles on a Metal-backed space.** Composite bilinear forms
([gpena/Bramble.jl#361](https://github.com/gpena/Bramble.jl/issues/361)), every linear form
-- scalar and composite (gpena/Bramble.jl#361), Dirichlet conditions through `assemble`,
`assemble!`, `dirichlet_bc!` and the combined `assemble(a, l)` (gpena/Bramble.jl#361), `πₕ`
across two device meshes and a composite with a cross-mesh block
([gpena/Bramble.jl#363](https://github.com/gpena/Bramble.jl/issues/363)), a grid-function
coefficient in a bilinear or linear form, live across a device-side mutation
([gpena/Bramble.jl#364](https://github.com/gpena/Bramble.jl/issues/364)),
`assemble_add!`/`assemble_parallel!` on a linear form, and `dirac` sources all assemble on
Metal and match the host. Each fix routed around the same wall the scalar case already went
around: the element-type probe (`_probed_eltype`, `src/assembly/linear.jl`), the linear
sweep, the interpolation node's source binding and the grid-function coefficient binding all
read a `host_weights` mirror or a host copy rather than scalar-index device storage.

Dirichlet rows are rewritten by one `KernelAbstractions` kernel that reads a constrained
row's entries directly off the matrix's own `rowPtr`/`colVal`/`nzVal` -- a row's stored
entries are contiguous, so the kernel zeroes them and sets the stored diagonal to one -- and
the same rows are rewritten in the host mirror too; the mirror is never flushed over the
device values, so values a caller changed on the device since the last assembly survive. A
constrained row with no
stored diagonal throws an `ArgumentError` naming it, since a device CSR cannot insert an
entry the way `SparseMatrixCSC` does; the host path still inserts one. A constrained row with
no diagonal column at all (a matrix with more rows than columns) is zeroed, on the device as
on the host. `symmetrize!` and
`symmetrize = true` are refused outright on a device matrix, with a clear `ArgumentError`:
eliminating a constrained *column* scatters across every row of a CSR, a separate design
this milestone did not build.

A grid-function coefficient (`GridFunctionScale`) in device storage is bound as a fresh host
copy at the same site every walk already takes `host_weights` from, on every fill -- never
cached across calls, so `parent(cₕ) .= ...` or `Rₕ!(cₕ, ...)` on the device shows up in the
next `assemble!` exactly as it does on the host. This is why the bilinear `assemble!`
docstring's "0 allocations" claim for live grid-function coefficients holds on the host
only: on a device space each fill copies the coefficient to the host anew.

**What still doesn't assemble, or doesn't assemble on a device.**
- **`l(vₕ)`, a linear form contracted against a device element, is out of scope.** It
  fails because `_contract_linear_core` contracts against device storage point by point, a
  different code path from the linear sweep's sweep-into-a-host-buffer shape above; nothing
  above fixes it.
- **`symmetrize!` on a Metal matrix is out of scope**, refused as stated above rather
  than silently wrong.
- **A constrained row with no stored diagonal throws on a device CSR** (the device
  Dirichlet kernel's designed limit, above), where the host path inserts one.

**Cost.** The device paths above allocate on every call: a host mirror of the space's
weights (`host_weights`), a host copy of every device-storage coefficient, and one upload,
none of which the host path pays. Rebuilding `host_weights(W)` is most of it, plus one host
copy per grid-function coefficient in the form.

**`dirac` on a device space.** A Float32 host space now gets a Float32 vector out of
`dirac` (gpena/Bramble.jl#361; previously always Float64, which then failed to assemble
on a Float32/Metal space). `dirac`'s default strength is the integer `1`, which takes the
space's element type (gpena/Bramble.jl#634). An explicit Float64 strength (`dirac(x0, 1.0)`)
still widens the vector to Float64 -- the same rule as any other Float64 coefficient
(`innerₕ(1.0, v)` is refused on Metal too) -- so write `1f0` there. In 1D, a vector
of several source points must be written as 1-tuples, `dirac([(0.2f0,), (0.7f0,)], ...)`: a
plain vector of numbers is read as one multi-dimensional point instead.

**Known open gaps**, each filed as its own issue: a nested grid-function scale
(`u * (w * v)`) is fused by the simplifier into a new array when the form is built
(`(u .* w) * v`), so a later in-place change to `u` or `w` never reaches it -- on the host
too, not only on a device ([#365](https://github.com/gpena/Bramble.jl/issues/365));
`assemble_add!` on a Metal matrix
can overwrite device-side changes from a stale mirror
([#366](https://github.com/gpena/Bramble.jl/issues/366)); a `πₕ` source mesh does not refill
correctly after `change_points!` ([#367](https://github.com/gpena/Bramble.jl/issues/367));
`jacobian_pattern` on a mixed composite/scalar form, and on a device space at all, is wrong
or throws ([#368](https://github.com/gpena/Bramble.jl/issues/368)); and the one-point
element-type probe some of these fixes lean on has its own gap
([#370](https://github.com/gpena/Bramble.jl/issues/370)).

## The device architecture decision

[gpena/Bramble.jl#317](https://github.com/gpena/Bramble.jl/issues/317) asked whether large
problems on a device should get full device assembly (a form's stencil traversal compiled to
a device kernel, filling the matrix in device memory) or matrix-free operators. Its second
amendment reframed the question for a second-order finite-difference package: a five-point
apply and the assembled SpMV do about the same arithmetic on about the same data, so there
is no high-order sum-factorisation gain to collect, and matrix-free buys memory rather than
flops. The question is therefore a memory question: at what grid size does storing the
matrix stop being affordable, what still needs matrix entries, and does the assembled path
need any device-assembly machinery below that size?

**Decision.** Host assembly plus one upload stays the path for everything that needs
matrix entries. Matrix-free [`KroneckerLinearOperator`](@ref) covers the operator applies it
can express (the separable forms below). Full device assembly -- the atomic-scatter,
warp-interleaved-table architecture recorded on #317 -- is **not built**. The rule was fixed
before the numbers came in: if the assembled matrix fits device memory at every size the
measurement reaches, and a consumer of entries assembles at most once per nonlinear solve,
this is the direction; otherwise the decision would name the size where the matrix stops
fitting and select a device scatter instead. The matrix fitted at every size measured, so
the first branch holds. The evidence follows.

### What needs matrix entries rather than an operator's action

Four kinds of Bramble algorithm read the entries of a matrix instead of applying an
operator:

- **AlgebraicMultigrid** ([`amg_preconditioner`](@ref), `BrambleAlgebraicMultigridExt`):
  the hierarchy's setup coarsens from the graph and values of `A`. The `BilinearForm`
  method assembles the full form it is given; the `AbstractMatrix` method accepts any matrix,
  so a coarser or lower-order proxy could be passed in, but Bramble builds no such proxy
  today and none has been measured.
- **ILU(0)** ([`ilu_preconditioner`](@ref)): ILU(0) factors reuse
  `A`'s own sparsity pattern, so it needs that pattern and its values. The same two methods
  as for AMG, the same absence of a proxy.
- **The sparse direct solvers** (`sparse_factorize`, `pde_solve`, `refactor!`): the default CHOLMOD/UMFPACK
  wrapper, MUMPS and Apple Accelerate, which is `pde_solve`'s macOS default for a symmetric
  system once `AppleAccelerate.jl` is loaded (`_default_wants_accelerate`,
  `src/solvers/pde_solve.jl`). A direct factorisation needs the exact operator being solved,
  so no proxy applies, and it has no matrix-free fallback at all. MUMPS and Accelerate
  are pinned to a host `SparseMatrixCSC` ([CSR in the solvers](csr_solvers.md)), so
  both consume a host matrix whichever backend the form was built on.
- **Eigenvalue work.** Bramble has no eigenvalue solver of its own. The one eigensolve in the
  package is [`fdm_solve`](@ref)'s per-axis `LAPACK` call on the 1D Kronecker factors
  (below), which needs only those small factors, never the assembled matrix. An eigenvalue
  computation a user runs on an assembled matrix is an entries consumer like the others.

All four build their object -- a hierarchy, incomplete factors, a factorisation -- once at
setup and then apply it many times. That is the assembly frequency the decision rule asks
about: the entries path runs when a preconditioner or factorisation is (re)built, not on
every operator apply.

### What each design covers, and what the host path stays responsible for

**Matrix-free Kronecker** (`src/assembly/kronecker.jl`) covers exactly what
[`is_separable`](@ref) accepts: a non-composite [`ScalarGridSpace`](@ref) on a mesh of
dimension `D >= 2`, trial and test sharing one mesh, and a sum of mass terms `innerₕ(u, v)`
and one-axis backward-difference stiffness terms `inner₊(D₋ₓ(u), D₋ₓ(v))` (what
`inner₊(∇ₕ(u), ∇ₕ(v))` expands to), each under at most a constant or `Ref` scalar. Everything
else is refused rather than approximated: grid-function coefficients, region restrictions
(so Dirichlet rows), interpolation across meshes, surface (`InnerGamma`) weights, composite
spaces, 1D meshes, and every other difference, average or jump family. The operator has no
boundary constraint of its own; [`fdm_solve`](@ref)'s `dirichlet = :boundary` branch
restricts to the interior around it (below).

**Host assembly plus upload** stays responsible for everything else: every non-separable
form, every Dirichlet-constrained system (`apply_dirichlet_labels!` runs as its own pass
after the scatter), every composite space, and every matrix an entries consumer above
needs, separable or not. It is also the correctness reference for the Kronecker path.
Composite forms, every linear form, and Dirichlet rows now all assemble on a Metal-backed
space too (gpena/Bramble.jl#361); "Form assembly on a device" above states what works and
what still doesn't.

### The evidence

**Memory and throughput: assembled CSR against Kronecker on Metal.**
`benchmark/assembled_vs_matrixfree.jl --full` (v3.14.0, commit `9051ac58`) compared, for
the same separable operator `innerₕ(u, v) + inner₊(∇ₕ(u), ∇ₕ(v))`, a host `assemble`
uploaded once with `metal_sparse_csr` against a Metal-backed `kronecker_operator`, both
`Float32`, after checking host-against-device agreement for both at every size, in 2D up
to 3000² and 3D up to 200³ (8,000,000 dofs).

- **There is no memory crossover in the measured range.** The assembled matrix stayed a
  small fraction of the device's recommended working set at every size, including the host
  mirror the fill path accumulates into, which at most doubles it. The Kronecker factors
  are orders of magnitude smaller than the matrix.
- **Matrix-free costs no throughput.** The Kronecker apply was faster than the assembled
  SpMV at every size measured.

**Assembly frequency: assemble once against re-assemble every step.** The same run compared
both regimes over 100 steps. The CSR build grows with the problem while the Kronecker build
stays small and nearly constant, so re-assembling every step is where an assembled operator
hurts most, and for a separable operator the Kronecker path removes that cost outright. The
CSR "build" there is a full `assemble` plus upload, not a refill: an `assemble!` into an
existing matrix replays recorded positions (below) and costs a small fraction of a first
assembly.

**The scatter-position table.**
[gpena/Bramble.jl#318](https://github.com/gpena/Bramble.jl/issues/318) asked for scatter
positions to be recorded once and indexed on every refill instead of searched. That is now
true on every backend, as a host-side record/replay rather than a device table:
`CpuSerial`/`CpuThreaded` since gpena/Bramble.jl#338, `CpuPolyester` since commit
`d47d3376`, and Metal since commit `208b23de`, where the first `assemble` searches the
mirror's CSR layout once and every later `assemble!` (and `assemble_add!`) replays the
recorded positions into the mirror before the single bulk flush -- no device scatter
kernel. `benchmark/scatter_table.jl` measures the refill on every policy against a first
assembly, and the size of the recorded positions against the matrix.

This is a host-side refill speedup, largely orthogonal to the device-assembly question: it
makes the entries path cheaper to re-run, which is the path this decision keeps. Two parts of
#318 were not built. The negative sentinel for constrained entries has nothing to remove:
Dirichlet conditions already run as a separate pass after the scatter
(`apply_dirichlet_labels!`), so no scatter carries a boundary branch. And the measurement of
atomic accumulation against a colour-partitioned scatter asked for in #318's comment
compares two *device* scatter kernels, neither of which exists or is being built.

### Shared Metal storage is abandoned

[gpena/Bramble.jl#316](https://github.com/gpena/Bramble.jl/issues/316) proposed allocating
`MetalSparseMatrixCSR`'s buffers in `Metal.SharedStorage` so the host scatter writes device
values in place and the mirror disappears. It is abandoned. The step it removes, the one bulk
upload at the end of a fill, is a small fraction of the gap between Metal and serial
`assemble!`, because every scatter-add already runs on the CPU whatever the storage mode. Its memory argument (one copy
of the values instead of two) is weaker too: #317's own reframing, and this decision, leave
the assembled device matrix as a setup-time object for an entries consumer, and the
measurements above show it fitting with a wide margin. #316 stays open until its owner
decides whether to close it as not planned.

### If the direction needs revisiting

Two measured facts would change this decision. One is a workload whose assembled matrix stops
fitting device memory at a size beyond those above. The other is a workload that needs a large
device-resident matrix held continuously and rebuilt often (the scenario #316's own
abandonment names as the one where its memory argument returns). Either should be recorded
as a fresh issue with its own numbers, rather than by reopening #317. A broader matrix-free path
is also recorded on #317 without being scoped. It would have `assemble` on a device-backed form return
a matrix-free operator for any form the already-fused device kernels can express, not only
the separable ones, with host assembly plus upload as the fallback for the rest. The architecture that
would then be weighed is kept below, in "Appendix: device assembly, if this decision is ever
revisited".

## Matrix-free Kronecker operators on a device

[gpena/Bramble.jl#323](https://github.com/gpena/Bramble.jl/issues/323) is the first
concrete step toward the matrix-free-on-device direction the previous section selects for
separable applies: a [`KroneckerLinearOperator`](@ref) built from a device-backed form, and
[`fdm_solve`](@ref) on top of it, both apply on the device with no host round trip once
built. The split below is decided and built, not a target. What the Kronecker operator is, and
what it saves, is told on the [memory scaling](../examples/memory_scaling.jl) page; this
section keeps only how it runs on a device.

**The operator.** [`kronecker_operator`](@ref) always builds the 1D mass and
difference factors on the host mirror of the mesh (`_host_mirror_mesh`), the same way it
does for a host-backed form -- a device-backed axis space cannot be scalar-indexed to
assemble a 1D factor. Each factor is then moved to the backend's storage once, by
`_kron_to_storage`. A `Diagonal` mass factor becomes a `_KronDeviceDiagonal` holding one
device vector, and a `SparseMatrixCSC` difference factor becomes a `_KronDeviceSparse`
holding its `colptr`/`rowval`/`nzval` as three separate device arrays -- never the matrix
struct itself, for the same non-bitstype-kernel-argument reason as "A struct nesting a
device array will not compile" above. `mul!` no longer sweeps the grid once per axis per
term ([gpena/Bramble.jl#323](https://github.com/gpena/Bramble.jl/issues/323) shipped that
version, and a later change replaced it). Every term `kronecker_operator` builds has at most
one non-diagonal factor, so `mul!` now applies the whole operator in a single fused pass,
writing each entry of `y` once. On the host that pass walks grid lines along axis 1,
folding the other axes' diagonal entries into one scalar per line, and a term whose
non-diagonal factor sits on axis 1 runs as one `@simd` sweep along the line
(`_KronTridiag`, since the `inner₊(D₋ₓ(u), D₋ₓ(v))` factor `kronecker_operator` builds is
always tridiagonal). On the device the whole operator runs as one `KernelAbstractions`
kernel, one work item per entry of `y` and no write conflicts or atomics
(`_launch_kron_fused!`, which replaced the earlier per-axis-mode kernel), using `Int32`
index arithmetic to recover each work item's grid index from `dims`/
`strides` -- 64-bit integer division is emulated on Apple GPUs. Neither path leaves the
device between terms, and `src/assembly/kronecker.jl` names no GPU package anywhere in this
machinery -- the stub `_launch_kron_fused!` in `src/` throws unless
`BrambleKernelAbstractionsExt` has supplied the real method, the same extension-contract
idiom as everywhere else on this page. `mul!` allocates nothing on the host either way, and
the `scratch` keyword some callers still pass is accepted and ignored: the fused pass needs
no work buffers.

**`fdm_solve`.** The 1D factors' generalised eigendecomposition (`_fdm_eigendecompose`)
stays on the host, being a small per-axis LAPACK call regardless of `K`'s own storage. So
a device-backed `K`'s factors are copied back to the host first (`_kron_host_factor`) before
the eigensolve runs. Everything downstream of that eigensolve follows the storage of the
right-hand side `F` instead: `_fdm_apply` copies the eigenvector matrices `Q_d`, their
transposes and the combined eigenvalue grid `Λ` to `F`'s storage once per call
(`_fdm_to_storage`), then runs the sum-factorisation as dense device matmuls
(`_fdm_apply_mode`, `mul!` against a `(m, pre * post)` matricisation, with `permutedims` to
bring the contracted axis to the front when it is not already axis 1) and a device
broadcast for the division by `Λ`. This holds for both `dirichlet` branches:
`dirichlet = nothing` runs the sum-factorisation over the whole grid, and
`dirichlet = :boundary` first restricts `F` to the interior with a view and a broadcast
(not `getindex` on a range, which would scalar-index a device array) before the
eigensolve, then embeds the interior solution back into a zero-filled `K.n`-length result
with the same view-and-broadcast pattern afterward -- no scalar indexing appears on either
branch's device path.

**Throughput.** `benchmark/kronecker_device.jl` times the host and Metal backends back to
back on uniform meshes (2D 3000x3000 and 3D 200x200x200, `Float32`). The fused pass turns
the device `mul!` from roughly break-even (2D) or slower-on-device (3D) into a device win,
and that carries through to an iterative solve: 30 CG-shaped iterations through `K` and
`fdm_solve` are faster on Metal in both cases, and the CG loop through `K` beats #323's
hand-rolled matrix-free CG loop. The `fdm_solve` host eigendecomposition (the LAPACK call
above) is unaffected by backend. For `mul!` itself, the one cause measured is the switch
to `Int32` index arithmetic in the device kernel; no other cause was measured, so none is
claimed.

## Traps worth knowing before touching any of this

- **A struct nesting a device array fails kernel compilation.** Covered above; pass plain
  arrays or a `Tuple` of them, never a mesh or a wrapper struct.
- **Write `/ 2`, not `* 0.5`.** A `Float64` literal forces double-precision arithmetic
  inside a kernel, and Apple Silicon GPUs do not support `Float64` at all. Dividing by the
  `Int` literal `2` promotes to the array's own float type instead.
- **`copyto!(::MtlArray{Bool}, ::BitVector)` trips the scalar-indexing guard** -- a
  `BitVector`'s packed storage is not a bulk-copyable source for Metal. Convert with
  `Vector{Bool}(mask)` first.
- **A host-side accessor left alone when the layer below it moved to device storage blocks
  the layer above it.** This shape bit the milestone four times: `_probe_point` (which
  `Rₕ`'s multi-dimensional probe called through `point(::MeshnD, ...)`), `spacing`/
  `forward_spacing` (called from `_stencil_weights` while building operator matrices), and
  `SeparableWeights`'s `__prod` (reached from both the pattern walk and the assembly
  sweep). Each fix was the same: replace the per-element read with one bulk transfer per
  call -- never one per grid point.
- **An asynchronous device write with nothing ordering it against a later write to the
  same buffer.** `assemble` returned before a device write had actually landed, and no
  test in the milestone caught it: its 33-point test grid was too small and
  too fast to lose the race, and the bug only surfaced when a much larger, repeated
  full-stack assembly hit it (`n = 513`, then `n = 1025`). The first diagnosis -- the
  scatter flush's `copyto!` was unsynchronized -- was wrong; adding `ka_synchronize` there
  did not fix it, and neither did an extra `Metal.synchronize()` right after `assemble`
  returned. The actual second writer was `_zero_stored!`'s generic `fill!(nonzeros(A), 0)`,
  which is an asynchronous kernel on a device matrix with nothing ordering it against the
  later scatter flush; a late-landing zero-fill silently wiped entries the flush had
  already written. The fix removed the second writer instead of ordering the two:
  `_zero_stored!` for a `DeviceLocality` matrix now zeroes `A`'s own mirror alone
  (`fill!(A.mirror.nzval, zero(...))`) rather than `A.nzVal` itself, since
  `_flush_device_scatter!` already overwrites every stored entry from the mirror
  unconditionally. Any future device write needs the same discipline: order it against
  whatever else touches the same buffer, or remove the second writer, and do not trust a
  small, single-run test to have exercised the timing at all.

## Masked projection

A masked [`Rₕ!`](@ref)/`avgₕ!` call (`markers` non-empty) on a device backend runs the same
projection kernel as the unmasked call, launched over an index list rather than the whole
grid ([gpena/Bramble.jl#297](https://github.com/gpena/Bramble.jl/issues/297)). The host
path folds the mask into its kernel, but that kernel closes over the mesh's `BitVector`s,
and a struct nesting an array is not a kernel argument (see above). So each call gathers
the marked linear indices on the host from the mesh's own masks (the union, for several
markers), uploads them one way as an `Int32` vector, and passes that vector to the kernel as
a top-level argument of its own: thread `j` fills grid index `sel[j]`. The destination is
zeroed on the device first, so off-region entries end up zero, as on the host. A marker
holding no point launches nothing.

Nothing is cached on the device. A persistent device copy of the markers would need
invalidating in `set_markers!`: the staleness hazard gpena/Bramble.jl#313 removed along
with the mirror cache. Launching over the list rather than over every point with a
predicate is also the cheaper choice for the usual case, a `:boundary` marker, which covers
a vanishing fraction of the grid.

## Per-call device routing without a device-typed space

[`GpuOffload`](@ref), one of the [execution policies](@ref backend_policies) ([gpena/Bramble.jl#324](https://github.com/gpena/Bramble.jl/issues/324))
is a different shape from everything above: a [`CpuPolicy`](@ref) -- `locality` answers
[`HostLocality`](@ref) for it, and the `Backend` it configures keeps host storage -- that
wraps an inner `CpuPolicy` alongside a device `Backend`. It routes only `Rₕ!`/`avgₕ!`'s fill
step through that device backend (`_offload_project!`,
`src/operators/projection.jl`); every other operation on the space runs under the
wrapped inner policy exactly as it would without `GpuOffload` in play, since
[`execution_policy`](@ref) on a `GpuOffload`-configured `Backend` returns the inner policy
instance, not the wrapper. There is deliberately no persistent device state: each call
uploads the mesh axis it needs and copies the result back, with nothing cached between
calls (see "Masked projection" above for why a persistent device copy of anything
mesh-derived is a staleness hazard this package has already removed once, #313).

**Not a universal speedup.** `benchmark/gpu_offload.jl` measures `CpuThreaded()` against
`GpuOffload(metal_backend(), CpuThreaded())` back to back, correctness gated before timing
(`rtol = atol = 1f-5`, `Float64` host vs `Float32` device), on `Rₕ!` and `avgₕ!` in 1D and
2D. `GpuOffload` pays a mesh-axis upload and a full result copy-back on every call, with
nothing cached. `avgₕ!`'s per-cell quadrature dwarfs that round trip, so it gains most.
`Rₕ!` does not: one cheap function evaluation per point is already fast on four CPU
threads, and on a 1D grid it cannot amortise the transfer. Read this policy as a win for expensive per-point/per-cell work on a large grid,
not as something to reach for by default: measure the specific call before choosing it
over the wrapped inner policy alone.

## A device kernel launch perturbs the global RNG stream

Any code that mixes `rand()`/a seeded RNG with a device kernel launch -- Metal today, a
future CUDA/ROCm/oneAPI backend later -- has to reckon with a hazard that has nothing to
do with Bramble's own logic: **launching a kernel consumes a draw from Julia's global RNG
as a side effect of the launch itself.** Seeding `Random.default_rng()` immediately before
code that both calls `rand()` and launches a device kernel does not leave the stream in
the state that code might expect afterward, even though nothing the caller wrote touched
`Random` at all. Confirmed empirically while investigating
[gpena/Bramble.jl#320](https://github.com/gpena/Bramble.jl/issues/320): seed, draw twice as
a control; seed again, launch a device kernel, draw once more -- the post-kernel draw does
not match the control's second draw.

**Source, pinned down by reading the installed package code (not by launching a real
kernel):** it is Metal.jl, not KernelAbstractions.jl. KernelAbstractions.jl 0.9.42's own
source has no `Random`/`rand` use anywhere in its launch path -- the only hit anywhere in
its `src/` is a `rand(1024)` inside a docstring example. Metal.jl does the drawing itself,
unconditionally, on every kernel dispatch:

```julia
# Metal.jl src/compiler/execution.jl, function `launch`
kernel_state = KernelState(Random.rand(UInt32), buf_ptr, exc_ptr)
```

`Random.rand(UInt32)` here has no explicit RNG argument, so it reads
`Random.default_rng()` -- Julia's global stream. The draw happens before the function's
first branch (the `kernel.loggingEnabled` / `precompiling` check a few lines below), so it
is not conditional on logging, precompilation, or anything about the kernel body: **every
launch costs exactly one `UInt32` draw, a fixed amount, not a variable one.** The result
seeds `KernelState.random_seed` (`src/device/runtime.jl`), which is what Metal.jl's
on-device `rand()` support (`src/device/random.jl`) uses to seed each thread's own
generator -- the global-stream draw is not accidental leakage, it is how Metal.jl gives
every kernel launch an unpredictable device-side seed by default. Checked across the three
Metal.jl releases installed on this host (`~/.julia/packages/Metal/`) -- v1.9.3, v1.10.0
(what this repository's `Manifest.toml` resolves to) and v1.11.1 -- and the same
`Random.rand(UInt32)` call sits in the same spot in `launch` in all three, so this is a
stable, versioned design choice, not a fluke of one release. Every kernel `Metal.jl`'s
`KernelAbstractions.jl` backend launches (`MetalKernels.jl`'s `(::KA.Kernel{MetalBackend})`
method) goes through this same `HostKernel` call and therefore this same `launch` function
-- there is no path through `MetalBackend` that avoids it.

Because the behaviour is consistent and clearly intentional (seeding a documented
on-device RNG feature) rather than an oversight, it is not obviously a defect
KernelAbstractions.jl or Metal.jl would want to change on request; this section only
identifies where the draw happens; it does not file anything upstream, and no one should
read this as Bramble's assessment of whether an issue is warranted -- that's a judgment
call for a human maintainer with the exact file/line above in hand
(`Metal.jl` `src/compiler/execution.jl`, function `launch`, the `KernelState(...)` line).

**What Bramble provides, and its limits.** `_seed_mesh1d_rng!`/`_unseed_mesh1d_rng!`
in `src/mesh/mesh1d.jl` exist so Bramble's own non-uniform mesh generation can opt out of
the global stream entirely and draw from an isolated package-local `Xoshiro` instead,
immune to whatever a device kernel launch does to `Random.default_rng()`. These are
internal functions, not public API: they are not something user code is meant to call
directly today. They were added for Bramble's own reproducibility needs (a host and device
build of the "same" non-uniform mesh producing the same interior coordinates for a given
seed) and for the test suite that checks it, not as a general-purpose answer to this
hazard.

Outside that one internal use, this is a general hazard for *any* code mixing `rand()`
with a device kernel launch, Bramble's own or not, and Bramble cannot fix it on the
user's behalf: the perturbation originates a layer below Bramble, in the backend package
that actually launches kernels. A seeded cross-backend comparison written against
Bramble's public API -- or against any other package that launches device kernels -- needs
its own isolated RNG (seeded independently of `Random.default_rng()`) for any `rand()` call
whose result must not depend on what kernel launches happened to run first.

## Appendix: device assembly, if this decision is ever revisited

**Nothing in this appendix is being acted on.** "The device architecture decision" above
selects host assembly plus upload and does not build device assembly. What follows is the
architecture recorded on [gpena/Bramble.jl#317](https://github.com/gpena/Bramble.jl/issues/317)
(the comment "Stated target architecture for the GPU path", 2026-09-21), kept because the
engineering knowledge in it would still apply if a fresh issue ever reopened the question.

Across Metal, CUDA and ROCm, device assembly would follow the architecture
[cuda-dolfinx](https://github.com/bpachev/cuda-dolfinx) uses for DOLFINx:

1. Mesh geometry, coefficients, constraint markers and the CSR structure would live
   entirely on the device once uploaded; the host would never read or write matrix values
   during assembly. The current mirror path deliberately keeps that structure
   host-readable instead.
2. Scatter positions would be precomputed into a table and indexed by a device scatter
   kernel. The host-side half of this exists already as the record/replay described under
   "The scatter-position table" above; a device version would lay the table out
   warp-interleaved, as cuda-dolfinx does, to keep its accesses coalesced.
3. Constrained entries would be carried in that table as a negative sentinel, so the
   scatter kernel has no boundary-condition branch. Bramble's Dirichlet pass already runs
   after the scatter, so this would only matter to a device scatter that folded the
   constraint in.
4. Accumulation would be atomic, or colour-partitioned -- which one is a measurement
   #318's comment asks for, since on a tensor-product grid with a fixed-width stencil the
   colouring is a small strided partition fixed at compile time, not a graph algorithm.

Four qualifications travel with the architecture, each one a defect if it were copied
without them:

- **The table's interleave stride is a backend property, not the literal `32`.**
  cuda-dolfinx hardcodes `warpSize` to keep the table's accesses coalesced. Apple
  SIMD-groups and NVIDIA warps are both 32 wide, but AMD wavefronts are 64 on CDNA and 32
  on RDNA -- hardcoding 32 would silently lose the coalescing on exactly the backend most
  likely to need it.
- **Metal's `Float32` atomic support has to be verified before any design leans on it.**
  The atomic scatter rests entirely on a `Float32` atomic add; CUDA and ROCm have had it
  for years, but what Metal.jl and Atomix expose through KernelAbstractions for Metal is
  narrower and arrived later. If it turns out to be missing or slow, the design does not
  degrade gracefully on its own -- the fallback is cuda-dolfinx's own rowwise variant,
  which inverts the map so each thread owns a row and gathers its contributions by
  recomputing them, avoiding atomics entirely.
- **The runtime source generation cuda-dolfinx relies on is a workaround for its own
  toolchain, and must not be copied.** cuda-dolfinx templates CUDA C into strings and
  compiles them with NVRTC because FFCx hands it C kernels to wrap. Bramble does not have
  that problem: one `@kernel` written against `KernelAbstractions.Backend` already covers
  every device ("Where the kernels live, and where they do not", above) -- the thing
  cuda-dolfinx's code generation works hardest for, this package already has for free.
- **The diagonal/off-diagonal block split waits for v3.6.0.** It exists in cuda-dolfinx
  only because PETSc matrices are MPI-distributed; Bramble has no MPI-distributed matrix
  yet, so there is nothing for that split to do until one lands.

Following this end to end would also mean compiling a form's AST, user coefficient
functions included, to device code -- the largest single piece of the work, and the reason
#317 asked for the measurement before building any of it.
