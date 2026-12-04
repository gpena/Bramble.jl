# Changelog

User-visible changes to Bramble.jl, newest first, in the format of
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/). Versions follow
[Semantic Versioning](https://semver.org/spec/v2.0.0.html). Releases up to v4.3.0 are
described in their [GitHub release notes](https://github.com/gpena/Bramble.jl/releases).

A pull request that changes what users see adds a line under `Unreleased`. Tests, CI and
refactors that keep behaviour do not.

## [Unreleased]

## [4.3.3] - 2026-12-04

### Added

- `CpuThreadTeams`, a third CPU execution policy built on ThreadTeams.jl, loaded as a
  package extension (#1348).
- Documentation comparing the four CPU execution policies (#1370).
- `D̽` is a public direction-taking stem like `Dc` and `D̃`; `D̽ₕ(u, d)` still works and
  forwards to it (#951, #1326).
- On a composite whose leaves differ in element type, `element`, `Rₕ` and `avgₕ` store the
  coefficients in the promoted type, so a `Float64` leaf beside a `Float32` one is no longer
  rounded (#1400).

### Changed

- `max_eigenvalue_estimate` runs 10 Lanczos steps instead of 20 power iterations on
  operators without Dirichlet rows, so each multigrid level's smoother costs half the
  products to set up, and the Jacobi-scaled estimate sits within 5% of `λmax` instead of 10%.
  Operators with Dirichlet rows keep the power iteration. `iterations` now defaults to
  `nothing` (#395).

### Fixed

- Loading SciMLBase or AlgebraicMultigrid after Bramble no longer invalidates compiled
  Bramble code. `eltype(∇ₕ)`, and the same for `Mₕ`, `jumpₕ`, `inner₊` and the other
  vectorial operators, is now `Any` instead of `Function`. `Tuple(∇ₕ)` and `collect(∇ₕ)`
  keep the operator types (#1416). This changes behaviour: `collect(∇ₕ)` is typed by the
  union of the three operators instead of `Vector{Function}`, so `push!`, `setindex!` or
  `append!` of any other operator throws a `MethodError`, and `Set(∇ₕ)`,
  `collect(zip(∇ₕ, Mₕ))`, `collect(enumerate(∇ₕ))` and `collect(Iterators.take(∇ₕ, 2))`
  have element type `Any`. `collect(Function, ∇ₕ)` still returns a `Vector{Function}`.
- The Chebyshev and Jacobi smoothers, the Chebyshev preconditioner and multigrid work on
  complex Hermitian operators: the eigenvalue bound and the smoother scalars are real (#1189).
- `gmg_solve` and `gmg_preconditioner` handle pure-Neumann forms on plain spaces by bordering
  the coarsest matrix, and `gmg_preconditioner` on a ghost `build` infers a concrete type
  (#960, #962).
- Element-type and NaN fixes found in the v4.3.0 review (#1349).
- Docstrings that had come loose from their methods are attached again (#1367).
- Enzyme differentiates the ghost-space matrix-free product under `CpuThreaded` in forward
  and reverse mode; forward mode used to abort (#1345).
- The docstrings of `semidiscretize` and `semidiscretize_rhs` say that a semidiscretisation
  serves one task at a time, and what each task must own. Tasks may share the forms and the
  space of a plain pair or of a ghost pair (#1352, #1414).
- Two tasks that each semidiscretise the same ghost pair no longer get wrong residuals. The
  semidiscretisation keeps its own copies of the padded matrix, the padded load and the
  assembly cache, and its own buffer for the data at `t`, so it no longer writes buffers
  that belong to the forms or the space. An `assemble(a)` called afterwards no longer
  reaches a semidiscretisation built without `reassemble` (#1414).
- `v_cycle!`, `w_cycle!`, `fmg!` and `smooth!` accept complex vectors on a real operator,
  splitting them into real and imaginary parts as `ldiv!` does. The real path still
  allocates nothing.
- `\`, `ldiv!`, `v_cycle!`, `w_cycle!`, `fmg!` and `smooth!` on a real Chebyshev or
  multigrid preconditioner and on the Jacobi, Chebyshev and red-black smoothers take a
  ForwardDiff `Dual` vector, so `ForwardDiff.jacobian(x -> P \ x, x0)` returns the matrix of
  `P⁻¹`. The vector is split into its value and partials, each run on the real hierarchy;
  this path allocates. A real iterate with a `Dual` right-hand side throws an
  `ArgumentError` (#1413).
- The first calls of `v_cycle!`, of a shift on a grid function (`S₊ₕ[1](uₕ)`) and of
  `suitesparse_solve(A, F)` without keywords are precompiled (#1415).
- The remaining shifts on a grid function (`S₊ₕ[2]` and `S₋ₕ[1]` in 2D, `S₊ₕ[1]` in 1D and
  3D) and `suitesparse_solve(A, fₕ)` with a grid function on the right are precompiled too.
  `v_cycle!` on a 1D or `Parallel()` multigrid preconditioner still compiles on first use:
  caching it would add 0.5 to 4 s to `using Bramble` (#1435).
- A bilinear block that couples two different meshes with the same number of points is
  refused with an `ArgumentError`. It used to assemble a wrong coupling, because only the
  point counts were compared.
- `∇cₕ!`, `∇̃ₕ!` and `∇̽ₕ!` write every leaf of a composite grid function. Later leaves
  used to keep stale values.
- `norm(u, "∞")` on a composite with leaves of different element types returns the type
  promoted over every leaf.
- Three lower bounds were too low, found by a new Weekly job that tests the lowest versions.
  PrecompileTools needs 1.3.3, since earlier versions reach for `Base.StaticData`, which
  Julia 1.13 renamed. The Sparspak extension needs Sparspak 0.3.10, the first with the
  `allow_pattern_change` keyword it passes, and the MUMPS extension needs MUMPS 1.7, the
  first whose `Mumps` type has the three parameters it names.
- An in-place operator that throws an `ArgumentError` leaves its destination as it was.
  On a composite, the difference, average and shift operators and `∇cₕ!`, `∇̃ₕ!` and `∇̽ₕ!`
  used to write the leaves before the one that failed its check. On a mesh with 2 points
  along a direction, `∇cₕ!`, `∇̽ₕ!`, `divcₕ!`, `div̽ₕ!`, `curlcₕ!`, `curl̽ₕ!`, `εcₕ!` and
  `ε̽ₕ!` used to write the other directions, or zero the destination, before throwing
  (#1430).

[Unreleased]: https://github.com/gpena/Bramble.jl/compare/v4.3.3...HEAD
[4.3.3]: https://github.com/gpena/Bramble.jl/compare/v4.3.0...v4.3.3
