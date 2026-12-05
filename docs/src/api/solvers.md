```@meta
CollapsedDocStrings = false
CurrentModule = Bramble
```

# Solvers and preconditioners

The linear solve `pde_solve`, the sparse direct solvers, and the preconditioners and
geometric multigrid that serve iterative solves. Time integration and the SciML interface
are in [Scientific computing](../api_sciml.md).

The default direct solver needs no package. The others load with theirs: `AlgebraicMultigrid`
for `amg_preconditioner`, `ILUZero` for `ilu_preconditioner`, and `AppleAccelerate` or `MUMPS`
for the matching direct solver.

## Linear solve

```@docs
pde_solve
Bramble.ghost_kernel
Bramble.neumann_compatibility
```

`ghost_kernel` and `neumann_compatibility` serve the pure-Neumann problems of a ghost space.
Both are `public` and not exported: write `Bramble.ghost_kernel`.

## Algebraic multigrid preconditioning

```@docs
amg_preconditioner
```

## Zero-fill ILU preconditioning

```@docs
ilu_preconditioner
```

## Matrix-free preconditioners

```@docs
Bramble.AbstractMatrixFreePreconditioner
jacobi_preconditioner
Bramble.JacobiPreconditioner
chebyshev_preconditioner
Bramble.ChebyshevPreconditioner
fdm_preconditioner
Bramble.FDMPreconditioner
Bramble.max_eigenvalue_estimate
```

## Geometric multigrid

### Mesh hierarchy and transfers

```@docs
GeometricMeshHierarchy
prolongate!
coarsen!
```

### Smoothers

```@docs
Bramble.AbstractSmoother
Bramble.JacobiSmoother
Bramble.ChebyshevSmoother
Bramble.RedBlackGaussSeidel
jacobi_smoother
chebyshev_smoother
red_black_gauss_seidel
smooth!
```

### Cycles and solve

```@docs
gmg_preconditioner
Bramble.GMGPreconditioner
gmg_solve
Bramble.v_cycle!
Bramble.w_cycle!
Bramble.fmg!
```

## Sparse direct solvers and factorization reuse

Three backends provide sparse direct solvers:

- `:default` is the CHOLMOD Cholesky and UMFPACK LU factorization that `SparseArrays` ships
  (SPQR sparse QR for a rectangular `A`). It needs no package and takes the keywords `sym`,
  `perm`, `q` and `control`: a fill-reducing `perm` for CHOLMOD, or a column ordering `q` and a
  `control` vector (as `SparseArrays.UMFPACK.get_umfpack_control` returns) for UMFPACK.
  `sparse_factorize(A)` returns its factorization, and [`refactor!`](@ref) updates it.
- Apple Accelerate gives the native `libSparse` Cholesky, ``\mathrm{LDL}^T``, LUTPP
  and sparse QR, on macOS.
- MUMPS is a parallel multifrontal direct solver for large 2D and 3D systems.

All three factor in machine floating point. `BigFloat`, `Float16` and `Rational` matrices have
no direct sparse factorization: solve them with `A \ F`. With `ForwardDiff` loaded,
[`pde_solve`](@ref) solves a `Dual` matrix or load on every backend: it factors the `Float64`
values once, by the route the `Float64` solve takes, and solves each partial against that
factor. A `Dual` matrix passed to the Accelerate or MUMPS factorization directly still fails.

`sparse_factorize(A; solver = :default)` never picks Accelerate. `pde_solve(A, F)` keeps its
macOS routing to Accelerate for a symmetric `A` and falls back to `A \ F` elsewhere.

All three support symbolic reuse through the [`refactor!`](@ref) driver, for transient time
loops and Newton iterations.

Of the names documented below, `AccelerateFactorization`, `MUMPSFactorization`,
`sparse_factorize`, `refactor!` and `sparse_refactor!` are `public`. The `accelerate_*` and `mumps_*` functions are neither
exported nor `public`: call them as `Bramble.accelerate_solve` and so on.

```@docs
sparse_factorize
refactor!
sparse_refactor!
```

### Apple Accelerate solver

Accelerate serves the symmetric factorizations (Cholesky and LDLᵀ); the
[`pde_solve`](@ref) docstring states the dispatch. `:default` never routes an unsymmetric
system to it (gpena/Bramble.jl#246). The extension is used only when `Sys.isapple()` and
`Base.get_extension(Bramble, :BrambleAppleAccelerateExt) !== nothing`, so `using
AppleAccelerate` on Linux or Windows still resolves `:default` to `A \ F`.

vecLib reorders floating-point reductions, so two calls into the same factorization are not
always bit-identical: compare with `isapprox`.

Under `:default`, an unrecognised `sym` (anything other than `:auto`, `:spd`, `:definite`,
`:symmetric`, `:unsymmetric` and their integer aliases) falls back to `A \ F` without
raising. `solver = :accelerate` validates `sym` and throws on an unrecognised value.

```@docs
AccelerateFactorization
accelerate_factorize
accelerate_solve
accelerate_refactor!
```

### MUMPS sparse direct solver

```@docs
MUMPSFactorization
mumps_factorize
mumps_solve
mumps_refactor!
```
