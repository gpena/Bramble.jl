# Changelog

User-visible changes to Bramble.jl, newest first, in the format of
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/). Versions follow
[Semantic Versioning](https://semver.org/spec/v2.0.0.html). Releases up to v4.3.0 are
described in their [GitHub release notes](https://github.com/gpena/Bramble.jl/releases).

A pull request that changes what users see adds a line under `Unreleased`. Tests, CI and
refactors that keep behaviour do not.

## [Unreleased]

### Changed

- Serial `assemble!` of a source takes about 0.6 of the old time at 129² and 0.4 at 33³ (M4), with
  bitwise the same result; a source plus a `D₋ₓ` term at 129² takes 1.18 (#1597).
- Warm serial `assemble!` of long forms at 129² takes 2.6 ms, down from 9.5 ms, for a sum of 40
  products and 9.2 ms, down from 24.9 ms, for `innerₕ(Δₕ(Δₕ(Δₕ(u))), v)` (M2). The first call on
  a 729-entry stencil takes about 20% longer (#1688).
- Loading Enzyme no longer invalidates compiled `CpuThreadTeams` code: with it, first team calls
  take 1.54 s, down from 2.19 s (M4, 2 threads). EnzymeCore is a new dependency (#1617).
- The AppleAccelerate extension supports AppleAccelerate 0.9 (#1573).
- The autodiff tutorial no longer warns against summing a form over two indices under Enzyme reverse:
  the gradient is right at the 0.13.226 floor (#1537).
- Compat floors raised: Enzyme 0.13.226, whose forward mode no longer segfaults on ghost
  spaces, and AppleAccelerate 0.8.2, which works on Julia 1.14.
- 100 Dirac sources at 257² points assemble in 6 µs, down from 198 ms; a node several sources
  share may round differently in the last bit (#993).
- `innerₕ(Δₕ(Δₕ(u)), Δₕ(Δₕ(v)))` assembles in 1.7 GB at 257² points, down from 4.2 GB (#1542).
- Matrix-free products through `πₕ` run about 10× faster from the second call (#999).
- Host `inner_Γ` products are 30–36% faster, and masked separable dot products 4–12% faster
  on most mask shapes (#1002, #872).
- Kronecker operators whose axis-1 factor has bandwidth at most two on each side multiply
  1.4–5× faster (#871).
- `semidiscretize_rhs` checks a CSR mass matrix for a diagonal in O(nnz) (#1008).
- On AppleAccelerate, `:auto` factorizes an indefinite matrix in about 1.7× the time of `:ldlt`,
  down from about 1.95× (#1191).
- Linear forms whose restricted summands have different stencil shapes, and 40-term composite
  linear forms, refill without allocating (#1289, #1329).
- The same holds when those summands sit under a constant scale or a minus sign,
  `x + 2.0 * (a + b)` or `x - (a + b)`, and Enzyme now differentiates such forms (#1577).
- Bilinear forms with such a scale or minus sign over two or more restricted products also refill
  without allocating, in `assemble!` and matrix-free `mul!` (#1591).
- Chains of five or more alternating differences applied to a `restrict_to` term refill without
  allocating (six of them took 2.3 MB per call), and Enzyme reverse no longer crashes on them (#1594).
- `jacobian!` refuses a `u` its state cannot hold (a `ForwardDiff.Dual`) with an
  `ArgumentError` naming the element type, instead of failing inside `copyto!`.
- `CpuThreadTeams` at one thread runs the serial algorithm, and the row-wise ILU sweep walks
  rows in natural order when no level threads (#1555, #1546).
- Divergence, gradient-variant, curl and strain operators open one region per call under
  `CpuThreaded`, `CpuPolyester` and `CpuThreadTeams` (#1549).
- The cached `CpuThreadTeams` assembly sweep is as fast as one compiled in the session, and
  3D linear assembly and `evaluate!` run within 10% of `CpuPolyester` on the team (#1547, #1548).
- `CpuThreadTeams` has fixed Enzyme reverse rules for the dot, CSR, Kronecker, fill, linear
  band and ILU hooks, close to `CpuPolyester`'s in time and bytes (#1551, #1552, #1492).
- Ghost matrix-free products under `CpuThreadTeams` are 2 to 6% faster on polygon spaces, and
  their Enzyme reverse gradients take about half the time and memory (#1613).
- Enzyme reverse through threaded assembly and in-place operators is faster and allocates less:
  that of a source on 641² points takes 6.5 ms under `CpuThreaded`, down from 67, and 6.2 ms under
  `CpuThreadTeams`, down from 56 (M4, 2 threads) (#1612).
- Enzyme's reverse of a fill under `CpuThreadTeams` allocates 58 kB, down from 183 kB, and of a
  scatter 102 kB, down from 241 kB (2 threads); `CpuPolyester` gains as much (#1660).
- The first Enzyme reverse gradient through a ghost matrix-free operator built in the loss
  compiles in 225 s under `CpuThreadTeams`, down from 406 s on an M-series Mac at 2 threads (#1543).
- The reverse gradient through a ghost matrix-free product under `CpuThreadTeams` allocates no
  more than under `CpuPolyester` (#1613).
- On x86, small Kronecker products under `CpuThreadTeams` take at most 1.11 times the faster of
  `CpuThreaded` and `CpuPolyester`, down from up to 1.20; at 4 threads the timed `lift!` is 17 to
  29% faster and `prolongate!` 21 to 27% faster on the smaller grids (#1550).
- `innerₕ(Δₕ(Δₕ(u)), Δₕ(Δₕ(v)))` in 2D reassembles under `CpuThreadTeams` in at most 1.06 times
  `CpuPolyester`'s time on an iMac M4, down from up to 1.29 (#1395).
- On x86, `jacobian!` of a 3D form under `CpuThreadTeams` takes at most 1.05 times
  `CpuPolyester`'s time, down from up to 1.32 (#1395).
- `Rₕ!` and `project!` in 2D under `CpuThreadTeams` take at most 1.09 times `CpuPolyester`'s time
  on an iMac M4, down from up to 1.37 (#1395).
- Filling a composite with one function for all components under `CpuThreadTeams` takes at most
  1.03 times `CpuPolyester`'s time on an iMac M4, down from up to 1.84, and 1.13 on x86. A
  function that returns no tuple now throws a clear `ArgumentError` (#1395).
- These in-place calls no longer allocate under `CpuThreadTeams`, whichever caller compiles them
  first: red-black smoothers, composite gradients, `Rₕ!` on polygon spaces, and `ldiv!` or
  `smooth!` of a real solver on complex or `Dual` vectors (#1651, #1649, #1628).

### Fixed

- A ghost matrix-free `πₕ` product between different meshes no longer returns wrong values in
  2D or reads out of bounds in 3D (#1576).
- Enzyme reverse mode works through stencils of more than 32 entries, such as
  `innerₕ(Δₕ(Δₕ(u)), Δₕ(Δₕ(v)))`, under `CpuPolyester`, `CpuThreaded` and `CpuThreadTeams` (#1575).
- Enzyme differentiates a Kronecker operator built inside the differentiated function under
  `CpuPolyester` (#1583).
- Enzyme's reverse and batch reverse modes differentiate a composite Kronecker operator built
  inside the function, with number and `Ref` scales and grid-function coefficients that may
  depend on the parameters (#1599, #1653, #1654).
- Enzyme reverse through `jacobian!` no longer loses the cotangent into a coefficient the
  band writes next to another array, under `CpuThreaded` and `CpuThreadTeams` (#1405).
- Enzyme reverse through a scatter sweep over `CartesianIndices` reaches the scattered array
  under `CpuThreaded` and `CpuThreadTeams` (#1584).
- Enzyme reverse mode no longer fails on a Kronecker operator whose terms carry different
  numbers of scale factors (#1593), nor on a `Float32` product with a `Float64` one (#1624).
- Enzyme returns the derivative in `β` of a five-argument `mul!` at `β = 0` (#1595, #1622),
  and in `α` of a `RankOneUpdate` product at `α = 0` (#1623); both came back as zero.
- Enzyme's plain modes refuse a Kronecker `mul!` into a constant `y` instead of returning zero
  (#1630), and the rules for row-wise ILU and for `ldiv!` into a grid function handle a
  constant destination (#1631).
- Enzyme's reverse differentiates a scalar times a Kronecker product with constant `y` and `x`
  under every CPU policy, block operators included; it failed under the threaded ones (#1634).
- `εcₕ!`, `ε₊ₕ!` and `ε̽ₕ!` refuse a destination with a device array in any entry (#1626).
- Enzyme reverse through a threaded band with a constant output no longer loses the derivative
  of the second array it writes, under `CpuThreaded` and `CpuThreadTeams` (#1640).
- Enzyme reverse under `CpuThreaded` and `CpuThreadTeams` is right when a band's output and an
  input it passes to BLAS are views of one vector (#1645).
- Enzyme reverse no longer fails on a 3D source plus gradient term, or on a boundary-marked
  source plus one-sided derivative terms, under any CPU policy (#1638).
- Enzyme reverse through the one-sided corner under `CpuThreaded` peaks below 9 GB; it was
  killed at 11 GB before returning a gradient (#1507).
- Enzyme reverse through 3D in-place differences, averages, shifts, gradients and strains gave
  a wrong gradient when their destinations held values of the parameters (#1657).
- A fill or scatter into `ForwardDiff.Dual` elements under `CpuThreadTeams` and `CpuPolyester`
  no longer gives a silent zero gradient when the loss depends on the partials (#1660).
- Compiling Enzyme's reverse of the 3D `εₕ!` under `CpuThreaded` no longer crashes or hangs
  on x86-64 Linux.
- `semidiscretize(build, l)` no longer throws at a `Dual` time after a call with a `Dual` `du`
  and a plain time, and a plain time no longer builds a second operator there (#1673).

## [4.4.0] - 2026-12-16

### Added

- `export_vtk(filename, Wₕ, sol, fields...; name, times)` writes an ODE solution as a ParaView
  time series, with extra fixed or per-step fields and per-component names (#1458).
- `ilu_preconditioner` threads its factors and solves under `CpuPolyester` and `CpuThreadTeams`
  and takes a `SparseMatrixCSR` as stored, returning an `ILU0RowPreconditioner` bit for bit
  equal to the serial `ILU0Preconditioner`; `:ilu0` follows the policy of the trial space (#1462).
- `ic_preconditioner(A)` builds a zero-fill incomplete Cholesky preconditioner for CG on a
  symmetric positive definite matrix, with `IC0Preconditioner` and `ic0!` (#1463).

### Removed

- **Breaking.** `:suitesparse`, `:spqr` and `:sparspak` are gone from `pde_solve` and
  `sparse_factorize`, with every `suitesparse_*` and `sparspak_*` function. Use `:default`,
  `:accelerate` or `:mumps`. `BigFloat` matrices lose direct sparse factorization; `:default`
  converts a `Float16`, integer or `Rational` matrix to a machine float before factoring it.

### Changed

- `sparse_factorize` and `refactor!` work without loading SuiteSparse.
- `ilu_preconditioner` no longer needs ILUZero.jl: the zero-fill ILU is part of Bramble, as
  `ILU0Preconditioner` with `ilu0!` to refactor in place, and the ILUZero extension is gone.
- The AppleAccelerate extension loads with AppleAccelerate 0.8 as well as 0.7.
- The red-black Gauss-Seidel sweep updates each colour inside its product when the form has
  cached geometry, and in threaded bands otherwise: a sweep takes 0.70 to 0.98 of the time on
  two threads. The V-cycle of a live-weights form is no faster (#875).
- `norminf` of a composite element whose coefficient vector has the wrong length throws a
  `DimensionMismatch`, as `normₕ` already did (#1069).
- `normₕ` of a ghost-space element is the plain norm on its physical space, bit for bit, and
  threads under `CpuThreaded`, where it now allocates a small per-call buffer (#1069).
- `dm(t)` and `dm(t, p)` on `DomainMarkers` return a `DomainMarkers` with the conditions
  fixed at that time, so `typeof(Ω(t))` changes; no exported or public name changes (#1051).
- Under `CpuThreadTeams`, the first operator, inner product, assembly, matrix-free or Kronecker
  product on a 3D mesh takes 40 to 115 ms where it took 0.3 to 6.9 s, and the first
  `semidiscretize_rhs` call takes 0.19 s in 3D and 0.29 s in 2D where it took 5.1 s and 0.59 s.
  First calls in 1D are unchanged (2.6 to 4.6 s for assembly, the matrix-free product and the
  right-hand side). The extension now precompiles those calls, so `using ThreadTeams` after
  Bramble takes 88 ms instead of 55 ms, its precompile 29 s instead of 18 s and its image 71 MB
  instead of 43 MB (#1444).
- Ctrl-C during a `CpuPolyester` sweep now waits for the sweep to finish and then raises an
  `InterruptException`, where it could leave Polyester's worker reserved for the rest of the
  session or end in an `ErrorException` after a serial rerun (#1066).
- Difference, average and vector-calculus operators choose the device path by where the
  destination array lives, not by the space's policy. A host array on a device space gets an
  `ArgumentError` naming the operator, and a device array handed to a host-mesh space now
  errors (#1070).
- A GMG W-cycle solves the coarsest level once per visit instead of twice (#1190), and
  restriction runs an unrolled interior loop (#870). A 2D W-cycle on 4 levels runs 1.6 times
  faster. The red-black Gauss-Seidel smoother updates each colour from a colour-restricted
  product (#875), 1.5 to 2.8 times faster on operators with Dirichlet rows.
- The AppleAccelerate extension precompiles one `Float64` `accelerate_solve`, so the first
  `accelerate_solve(A, F)` in a session takes about 0.2 ms instead of about 300 ms, for about
  0.27 s more extension precompile (#1563).
- The Enzyme compat floor is 0.13.221, the version the Enzyme extension was checked on.

### Fixed

- `ldiv!` on the default UMFPACK factorization allocates 0 B after warm-up on Julia 1.14
  again, because the factorization keeps its solve workspace (SparseArrays.jl#1222).
- Enzyme's reverse mode differentiates through a one-sided corner of a ghost relation instead
  of throwing an `ArgumentError`: the relation rows are reserved once, so the entry count no
  longer changes under the pass (#1336, #1317). Not checked under `CpuThreaded`.
- Enzyme's reverse mode differentiates `SparseMatrixCSC(K)` of a `kronecker_operator`, scalar
  or block, instead of throwing an `IllegalTypeAnalysisException` (#1509).
- Enzyme's reverse mode differentiates `kronecker_operator` built inside the differentiated
  function, on plain and ghost forms, with the form's coefficients as the parameters. It used
  to throw an `IllegalTypeAnalysisException` on a plain form and abort the process on a
  ghost one or a mixed derivative (#1524).
- Enzyme reverse differentiates `kronecker_operator` for forms mixing `Ref` and number
  coefficients and for forms of more than 32 `Ref`-scaled terms (#1529).
- Enzyme reverse differentiates `kronecker_operator` for a form with a `Ref` coefficient inside
  one side of a term, on scalar, composite and ghost spaces (#1530).
- `export_vtk(filename, Wₕ, "u" => uₕ)` with a space in place of the mesh writes the snapshot
  instead of failing with a `FieldError` (#1472).
- `pde_solve` takes a complex load of the other precision on a real symmetric matrix, and a
  `ComplexF64` load on a `Float16` matrix (#1467, #1474).
- `ldiv!` on a kept CHOLMOD factorization takes `Float32`, `Int`, complex and strided loads
  (#1468, #1475).
- `fact \ F` with a `Dual` load works on kept default, Accelerate and MUMPS factorizations,
  and Enzyme differentiates it on the default one (#1469, #1470, #1478).
- With AppleAccelerate loaded, `pde_solve` takes an empty system and an empty load (#1477).
- Enzyme reverse mode gives the right gradient through 2D `avgₕ` on x86_64 Linux, where it
  was off by about 6%.
- `normₕ`, `snorm₁ₕ` and `norm₁ₕ` of a ghost-space element equal the plain norm bit for bit at
  every optimisation level, where a last-bit difference showed on about 1 mesh in 7 (#1486).
- `pde_solve(A, F)` with a `Dual` matrix off macOS throws `SingularException` for a singular
  `A`, as the `Float64` solve does, and solves a nonsingular indefinite one such as `[0 1; 1 0]`
  instead of throwing `ZeroPivotException` (#1498).
- Enzyme's reverse mode through `constrained` on a three-component space such as
  `W × W × W` runs and matches ForwardDiff, where it threw `EnzymeInternalError` (#1508).
- Enzyme's reverse mode through `constrained` with a Robin coefficient or Dirichlet datum
  that depends on the parameter runs and matches ForwardDiff, on two and three components,
  where it threw `EnzymeInternalError` (#1515).
- Enzyme's reverse mode through `deepcopy` of a matrix-free operator matches ForwardDiff under
  every policy, where it threw `MethodError` (#1506).
- Enzyme's reverse mode through a ghost-space `matrix_free_operator` product runs and matches
  ForwardDiff when the operator or vector is held in a non-const global or a boxed capture,
  where it threw "Illegal calling convention fixup" (#1525).
- `sparse_factorize(A; sym = nothing)` with `:default` or `:mumps` means `sym = :auto`, as it
  already did with Accelerate, instead of throwing "Unknown symmetry option: nothing", and a
  symmetric positive definite matrix keeps the Cholesky route. `pde_solve(A, F; sym = nothing)`
  sends a symmetric matrix to Accelerate as `:auto` does (#1559).
- `divₕ!`, `curlₕ!`, `Δₕ!` and the strain tensor refuse a host-backed destination on a device
  space with an `ArgumentError` naming the operator.
- `deepcopy` of a matrix-free operator keeps aliasing, so `deepcopy((op, op))` returns one
  operator twice, and the copy keeps the cached geometry instead of evaluating weights live.
- `fact \ b` on a kept CHOLMOD factorization takes a complex load of the other precision
  (`ComplexF32` on a `Float64` factor, or the reverse) where it threw an `InexactError`.
- `ilu_preconditioner` refuses integer matrices with an `ArgumentError` (use `float` first)
  where it threw an `InexactError`; `Rational` matrices still factor exactly.
- Enzyme's forward mode through `pde_solve(::RankOneUpdate, F)` with a constant load no longer
  adds `K⁻¹F` to the tangent, which gave a wrong derivative with no error.
- A one-based `SparseMatrixCSR` whose `rowptr` starts past slot 1 factors with
  `ilu_preconditioner` on every engine, where `CpuPolyester` and `CpuThreadTeams` threw.
- `pde_solve`, the sparse factorizations and the ODE path read a one-based `SparseMatrixCSR`
  whose rows start past slot 1 correctly, where they shifted its columns (#1564).
- Enzyme 0.13.223: reverse mode through ghost spaces, ghost `kronecker_operator` and composite
  ghost loads, under coverage and with solver keywords such as `solver = :default`, runs again.

## [4.3.3] - 2026-12-04

### Added

- `CpuThreadTeams`, a third CPU execution policy built on ThreadTeams.jl, loaded as an
  extension (#1348).
- Documentation comparing the four CPU execution policies (#1370).
- `D̽` is a public direction-taking stem like `Dc` and `D̃`; `D̽ₕ(u, d)` still works (#951, #1326).
- On a composite with leaves of different element types, `element`, `Rₕ` and `avgₕ` store the
  promoted type, so a `Float64` leaf beside a `Float32` one is no longer rounded (#1400).

### Changed

- `max_eigenvalue_estimate` uses 10 Lanczos steps instead of 20 power iterations, except on
  operators with Dirichlet rows. `iterations` now defaults to `nothing` (#395).

### Fixed

- Loading SciMLBase or AlgebraicMultigrid no longer invalidates compiled Bramble code.
  `eltype(∇ₕ)` and the other vectorial operators is now `Any`, so `collect(∇ₕ)` is no longer
  a `Vector{Function}`; `collect(Function, ∇ₕ)` still is (#1416).
- Chebyshev and Jacobi smoothers, the Chebyshev preconditioner and multigrid work on complex
  Hermitian operators (#1189).
- `gmg_solve` and `gmg_preconditioner` handle pure-Neumann forms on plain spaces, and
  `gmg_preconditioner` infers a concrete type on a ghost `build` (#960, #962).
- Element-type and NaN fixes from the v4.3.0 review (#1349).
- Docstrings that had come loose from their methods are attached again (#1367).
- Enzyme differentiates the ghost-space matrix-free product under `CpuThreaded` in forward and
  reverse mode; forward mode used to abort (#1345).
- Two tasks semidiscretising the same ghost pair no longer get wrong residuals: each
  semidiscretisation owns its buffers. It serves one task at a time, as the docstrings now say
  (#1352, #1414).
- `v_cycle!`, `w_cycle!`, `fmg!` and `smooth!` accept complex vectors on a real operator.
- Real Chebyshev and multigrid preconditioners and the Jacobi, Chebyshev and red-black
  smoothers accept ForwardDiff `Dual` vectors, so `ForwardDiff.jacobian(x -> P \ x, x0)` works.
  This path allocates (#1413).
- More first calls are precompiled: `v_cycle!`, shifts on a grid function and
  `suitesparse_solve`. `v_cycle!` on a 1D or `Parallel()` preconditioner still compiles on
  first use (#1415, #1435).
- A bilinear block coupling two meshes with the same point count throws an `ArgumentError`. It
  used to assemble a wrong coupling.
- `∇cₕ!`, `∇̃ₕ!` and `∇̽ₕ!` write every leaf of a composite grid function; later leaves kept
  stale values.
- `norm(u, "∞")` on a composite with mixed element types returns the promoted type.
- Three lower bounds raised after a new Weekly job tested the lowest versions: PrecompileTools
  1.3.3, Sparspak 0.3.10, MUMPS 1.7.
- An in-place operator that throws an `ArgumentError` leaves its destination unchanged (#1430).

[Unreleased]: https://github.com/gpena/Bramble.jl/compare/v4.4.0...HEAD
[4.4.0]: https://github.com/gpena/Bramble.jl/compare/v4.3.3...v4.4.0
[4.3.3]: https://github.com/gpena/Bramble.jl/compare/v4.3.0...v4.3.3
