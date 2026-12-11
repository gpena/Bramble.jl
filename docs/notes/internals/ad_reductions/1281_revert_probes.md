# #1281: do the Bramble-only AD workarounds still hold on Enzyme 0.13.221?

Julia 1.13.4, Enzyme 0.13.221 (the version in the `test` environment's temp Enzyme env).
Probed 2026-12-09 for S9.1 of the v4-4-2-enzyme-shared plan.

Each workaround was reverted in a scratch worktree (`v4-4-2-s91-scratch`, not the branch)
and the smallest test that exercises it was run. PASS means the reverted code gives the
right gradient, so the workaround can go (S9.4 removes it). FAIL means the revert breaks
AD, so the workaround stays; the evidence column holds the error and the Bramble-free
reduction, or "not reduced" with what was tried.

How the runs were made:

- A "cell" is one case of the `ad_coverage` suite, run in its own child process
  (`BRAMBLE_AD_COVERAGE_CHILD=policy:group:cell:kind`) in reverse and forward mode against a
  finite-difference or ForwardDiff reference. `ok` rows give the relative error.
- Everything ran at 1 thread (the slot budget). CpuThreaded cells therefore compile the
  threaded code, but the runtime may take a different branch than at 2 threads. This matters
  for the #1179 and Float32 closure rows.
- A reduction is Bramble-free when it loads only Enzyme from a temp environment. The
  reductions are not committed; their shape is described in the evidence column.

| item | sites | test run | result | evidence |
|---|---|---|---|---|
| #1126 | `_face_indices` in `src/mesh/interface.jl`: tuple indexing reverted to `boundary_indices(Ωₕ)[2axis - 2 + side]` | cell `assemble_dirichlet_2d`, CpuSerial and CpuThreaded, reverse and forward | PASS | relerr 8.3e-16 (reverse), 6.2e-16 (forward) under both policies |
| #1127 `_ghost_facet_slab!` loop | `ntuple(k -> ..., Val(F))` in `src/operators/ghost_vector_operators.jl` reverted to `for f in fixes` | cell `ghost_runtime`, CpuSerial and CpuPolyester, reverse and forward | PASS | relerr 4.3e-16 in all four runs |
| #1127 `_refresh!` inactive rule | `EnzymeRules.inactive(::typeof(Bramble._refresh!), args...)` in `ext/BrambleEnzymeExt.jl` removed | cell `ghost_load`, CpuSerial, reverse and forward | FAIL | reverse: `EnzymeNoDerivativeError: No create nofree of empty function (ejlptr$strcmp$0)`; forward passes (relerr 3.5e-16). Not reduced: two Enzyme-only shapes (an inactive-call path with `@warn` in a branch, and a stale-check that rebuilds a `Dict` of markers through a non-inlined helper, both under `Enzyme.gradient`) differentiate correctly in reverse and forward. The strcmp comes from a call Bramble reaches that the reductions do not |
| #1127 `_joined_value_type` | `_joined_value_type(op, E)` reverted to `_value_type(op, Val(E))` (2 sites in `src/ast/restricted_split.jl`) | file `test/form/ghost_assembly.jl` (no AD) | FAIL | 3 `MethodError: no method matching Float64(::ForwardDiff.Dual{Nothing, Float64, 1})` (Dual Robin coefficient, Dual Robin β Kronecker, Load alone with a Dual closure); unpatched file is 202 pass, 0 fail. Not an Enzyme bug: reduced to Julia. A `@generated` function calling `promote_op(*, T, E)` runs it in the world where the method was defined, so a number type defined later gets `Union{}` while `promote_op` in the caller's world gives the right type |
| #1152 walk | `_visit_pieces!` for `_GridLines` in `src/assembly/walk_rows.jl` reverted to the `_each_piece(...) do` form | cell `ghost_assemble`, CpuSerial, reverse and forward | PASS | relerr 6.8e-16 (reverse), 8.5e-16 (forward); the reverted site is hit 30 times by the cell's primal run (`test/form/ghost_assembly.jl` has 202 pass, 0 fail) |
| #1152 pair scales | 222edebb reverted in `src/assembly/bilinear_execution.jl` and `src/assembly/matrix_free.jl` (the `stencil_eval.jl` part of that commit is a comment) | cell `ghost_assemble`, CpuSerial, reverse and forward | PASS | relerr 6.8e-16 (reverse), 8.5e-16 (forward) |
| #1177 | flat tail loop in `src/assembly/walk_rows.jl` reverted to `for J in tail` (2 sites) | cell `ghost_assemble_3d`, CpuSerial | FAIL | LLVM verifier `Instruction does not dominate all uses!` on `%2728 = load i64 ... !enzyme_type` used by `%_unwrap1733 = sub i64 %2728, %2732`, then abort (exit 134). Not reduced: a nested `CartesianIndices` tail loop with piece ranges per line, over `Enzyme.gradient` and over `autodiff` with a `Duplicated` output, with and without runtime activity, gives the same gradient as the flat loop. The Bramble walk carries more state than the reduction |
| #1179 | `_threaded_bands!` calls `_static_or_serial` directly instead of `_static_band_colour_ref!` (`src/assembly/bilinear_sweep.jl`), and the `_ThreadedBandsRef` rule removed from `ext/BrambleEnzymeExt/threaded_rules.jl` | cell `ghost_data`, CpuThreaded at 1 thread, reverse and forward | PASS | relerr 0.0 (reverse), 1.2e-16 (forward). Caveat: at 1 thread the runtime may skip the band path that holds the `try`; the compile still sees it. A 2-thread rerun is the stronger check before S9.4 removes it |
| #1229 | `component_idx` moved from the leaf type back to a field (revert of 69031b94, hand-resolved: `src/ast/common.jl`, `component.jl`, `simplifier.jl`, `ghost_relations.jl`, `block_extract.jl`, `rank_one.jl`, `symmetry.jl`) | cell `ghost_composite`, CpuSerial | FAIL | reverse: `IllegalTypeAnalysisException: Enzyme compilation failed due to illegal type analysis`. The forward run was cut by the slot's 40 minute limit (exit 143) after the reverse failure, so forward is not measured. Reduced, 40 lines, Enzyme only: a `Leaf` that stores its index as a field, a `mixes(a, b) = a.i != b.i` gate that picks `Sum(Scaled(c, a), Scaled(c, b))` or `Scaled(c, s)`, evaluated by a method per return type. Reverse and forward throw the same `IllegalTypeAnalysisException`, for a mixing and a same-index pair. With the index in the type (`Leaf{I}`, `mixes` on `I != J`) all four runs pass |
| Float32 closure | three CpuPolyester sweep methods (`_sweep_for!` twice, `_sweep_scatter_for!`) in `src/utils/threading.jl`: `@inline` reverted to `@noinline` | standalone `Rₕ!` reverse cases (`:scalar`, `:composite`, `:axis`) in Float32 vs ForwardDiff; the polyester test file needs 2 threads | FAIL | with `@inline`: relerr 6e-8 to 2.4e-7. With `@noinline`: relerr 1.0 in all three cases, the gradient is silently `0.0` (no error). Reduced, 25 lines, Enzyme only: a `@noinline` method that wraps a closure in `Ref(f)` and hands it to a kernel, closure capturing a `Float32` scalar and a `Vector{Float32}`. Reverse gives `Float32[0.0]` for the expected `Float32[29.4]`. Fixes: `@inline` instead of `@noinline` (29.4), passing the closure by value (29.4), a closure capturing only the scalar (22.4, correct for that closure), or Float64 (29.4). Silent wrong gradient: this is the one to file upstream |
