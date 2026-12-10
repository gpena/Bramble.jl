# Backends, exporters, time integration and solvers

Part of the `bramble` skill. Names written `Bramble.name` are `public` but not exported.

## Execution policies and backends

```julia
b = backend()                          # default: Vector{Float64}, SparseMatrixCSC, CpuSerial
b = backend(Float32; policy = Bramble.CpuThreaded())
# public only (write Bramble.vector_type or import):
Bramble.vector_type(b), Bramble.matrix_type(b), Bramble.backend_types(b)
Bramble.execution_policy(b)                    # the EP instance the backend carries
Bramble.locality(b)                            # HostLocality() or DeviceLocality()
```

`ExecutionPolicy` (`public`, like every policy type here except the exported `Serial` and
`Parallel`) splits into `CpuPolicy` (`CpuSerial`, `CpuThreaded`, `CpuPolyester`, which needs
`using Polyester`, and `CpuThreadTeams`, which needs `using ThreadTeams`) and `GpuPolicy`
(`GpuKernel`). `Serial`/`Parallel` alias `CpuSerial`/`CpuThreaded`.
`GpuOffload(device_backend, inner)` is a `CpuPolicy` for a host backend that sends `Rₕ!` and
`avgₕ!` to `device_backend`. `metal_backend`/`gpu_backend` build a device backend (need
`using Metal`); `csr_backend` selects a CSR sparse matrix type.

Vector-type locality and policy locality must agree, or construction raises (`SKILL.md`, rule 9).

`Bramble.profile_backends()` times one sweep kernel under each policy this session can run
and prints where each overtakes `Serial()`, with the `backend(policy = ...)` to use. Call it
once by hand; it times a kernel, not assembly or matrix storage.

## Exporters

```julia
export_vtk(filename, Ωₕ, :u => uₕ, :v => vₕ)
export_pgfplots(filename, Ωₕ, :u => uₕ)
```

## Time integration and solvers (SciML stack)

Detail in the documentation's SciML API page; each needs the named package loaded.

```julia
sd = semidiscretize(a, l; dirichlet = bcs)   # M uₕ' = F(t) - A uₕ  (needs SciMLBase)
Bramble.mass_matrix(sd), Bramble.operator_matrix(sd), Bramble.jacobian_prototype(sd)
prob = ode_problem(sd, u₀, tspan), fn = Bramble.ode_function(sd)   # hand off to OrdinaryDiffEq; ode_function public only

linear_problem(a, l; kwargs...)              # steady linear system, to LinearSolve
nonlinear_problem(residual, u0; kwargs...)   # steady nonlinear residual, to NonlinearSolve
```

Each `accelerate_solve` and `mumps_solve` below also takes `(a::BilinearForm, l::LinearForm; dirichlet,
dirichlet_components, symmetrize, kwargs...)`, assembling and solving in one call
(`accelerate_solve(a, l; dirichlet = bcs)`).

```julia
pde_solve(A, F)                              # A \ F with a ChainRulesCore adjoint rule
pde_solve(A, F; mean_zero = w)               # pure Neumann: solution with wᵀu = 0 (w: cell measures)
pde_solve(K, F)                              # K a Bramble.RankOneUpdate: bordered system, not A + σwwᵀ
amg_preconditioner(A), ilu_preconditioner(A) # multigrid / ILU(0), each its own package
ilu_preconditioner(A; policy = Bramble.CpuPolyester())  # CSC or CSR; threaded levels under CpuPolyester/CpuThreadTeams, serial otherwise
ic_preconditioner(A)                         # IC(0) for CG: A symmetric (symmetrize = true), SparseMatrixCSC, serial
# Pl = ic_preconditioner(A) in solve(LinearProblem(A, F), KrylovJL_CG(); Pl); ic0!(P, A) refactors in place

Bramble.sparse_factorize(A; solver = :default, sym = :auto)   # dispatches to a backend below
Bramble.refactor!(fact, A)                           # reuse a factorization's symbolic structure
# :default needs no package: CHOLMOD/UMFPACK, SPQR for a rectangular A
# (keywords sym, perm, q, control)
accelerate_factorize(A)                      # macOS libSparse
mumps_factorize(A)                           # parallel multifrontal
# accelerate_ and mumps_ each have a matching *_solve and *_refactor!

Bramble.type_cached_assemble!(...)                   # one sparsity pattern per coefficient element type
```

A pure-Neumann ghost problem is singular: give `pde_solve(A, F; mean_zero = w)` the compatible
load (`1ᵀF = 0`), or add a rank-one penalty (`forms-assembly.md`). On ghost spaces
`matrix_free_operator`, `gmg_solve`, `gmg_preconditioner` (Neumann, Robin, mixed, pure
Neumann), and the `jacobi_`, `chebyshev_`, `ilu_` and `amg_preconditioner`s work on a
scalar constrained space; device backends and the composite-space paths the support table
marks refuse with an `ArgumentError`.

`Bramble.neumann_compatibility(problem, Ωₕ)` (public, not exported) checks a pure-Neumann
datum: `problem(Ωₕ)` returns `(A, F, w)`, and the check rebuilds it on twice-refined copies
of the mesh. An incompatible datum logs a warning and returns `compatible = false`; it
throws nothing, and a small defect or a flux singular at a boundary point can be misjudged.
A form that differences the ghosts (`innerₕ(Δₕ(u), Δₕ(v))`) leaves ghost-only kernel
vectors: `pde_solve(A, F; gauge = Bramble.ghost_kernel(A, Wₕ))` fixes them.
`ghost_kernel` misses a kernel vector spread over the ghosts of several nodes, and a gauge
that spans part of the kernel is not detected.

For a Laplacian-like form on a tensor mesh, the `fdm_*` solvers skip assembly
(`reference/forms-assembly.md`, Kronecker path).
