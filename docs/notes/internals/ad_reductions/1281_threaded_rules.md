# #1281: do the `Threads.@threads` rules still hold on Enzyme 0.13.221?

Julia 1.13.4, Enzyme 0.13.221 (the temp Enzyme environment the harness builds), imac (Apple
M4, 16 GB, macOS arm64), 2 threads, `--check-bounds=yes`. Correctness runs at `--optimize=1`
like the gates, timing runs at the default `-O`. Probed 2026-12-09 for S9.2 of the
v4-4-2-enzyme-shared plan, on `main` at f5afe98c in a scratch worktree
(`v4-4-2-s92-scratch`, not the branch).

`ext/BrambleEnzymeExt/threaded.jl` gives Enzyme rules to the `CpuThreaded` runners because
Enzyme once aborted on their `Threads.@threads :static` loops. The pins file records a bare
`@threads` loop passing on 0.13.219 while Bramble's entries still aborted. This note asks
which entries still need a rule.

## Method

The scratch worktree changes only `test/ext/enzyme_policy_cases.jl`: each child process
deletes the `EnzymeRules.forward`, `augmented_primal`, `reverse` and `inactive` methods
whose signature names the entry (`Base.delete_method`, the pins-file approach), then runs
the entry's `EnzymePolicyCases.THREADED` case under `CpuThreaded`, one child per mode. A
rule deleted this way leaves the entry for Enzyme to differentiate on its own. The table
reads the child's status and relative error against ForwardDiff, not the entered counter:
without a rule `entered` is false, as expected. Each row was also run with its rule in
place (control), where `entered` is true and the error is of the same size.

PASS means the case matches ForwardDiff with the rule deleted, so the rule is not needed
for correctness. FAIL means it does not, so the rule stays. S9.4 decides removals from the
table and its timings.

Two couplings decided what had to be deleted together:

- A replay's rule and its `EnzymeRules.inactive` launch mark (`_launch_band_colour!`,
  `_launch_colour!`, `_launch_cut_band_colour!`, threaded.jl lines 97 to 100) go as a pair.
  Deleting only the rule left the mark in force: the launch is then never differentiated
  and the gradient is silently wrong (relerr 1.0 for the band replay, 1.6e-4 for the colour
  replay, `status=wrong`, no error). That is the marks' design, not an Enzyme fault, but
  reverting a rule without its mark looks like a failure of Enzyme.
- Rules are shared through unions: `_StaticBands` serves `_static_bands!`, `_team_bands!`
  and `_spawn_bands!`, so deleting one deletes all three. The band replay's
  `_threaded_bands_ref!` rule shadows `_static_band_colour!` (the case reaches the replay
  through `_threaded_bands_ref!`), so the band row deletes both.

Timings are the median of 30 warm gradients (12 for the diffusion and matrix-free
cases, 15 for the cut case), in microseconds, rule in place against rule deleted, run alone with
`BRAMBLE_JULIA_TIMING=1`. The harness cases are small, tens of microseconds for the vector
entries and 0.3 to 2.6 ms for the assembly entries, so a few percent is within the spread
and one process each does not show build-to-build variation of short rows.

| entry | sites | test run | result | evidence |
|---|---|---|---|---|
| `_run_bands!` | `src/operators/{average,difference_engine,vector_calculus,vector_calculus_variants,shift}.jl`, `src/assembly/{walk_rows,ghost_assembly_bilinear}.jl` (52 references) | case `_run_bands!` (`_build_difference`, fixed kernels), reverse and forward | PASS | relerr 8.1e-16 both modes, rule deleted (control 8.1e-16 and 6.1e-16, entered). Rule in place against deleted, reverse 82.5 vs 92.8 us (rule 11% faster), forward 66.6 vs 47.6 us (rule 40% slower). Other sites with the rule deleted: `_threaded_ghost_star` relerr 1.9e-16 reverse, 3.7e-16 forward; `_threaded_ghost_backward` 3.7e-16 and 5.1e-16; `_threaded_nested_shift` (inside a user's `@threads` loop) 1.7e-15 nested reverse, 1.6e-15 nested forward, status `bypassed` (the rule's counter, not a wrong value). The closure route was not run without the rule. |
| `_static_for!` | `src/utils/threading.jl` (`_static_for_ref!`), team twin in `src/utils/team.jl` | case `_static_for!` (`_build_for`), reverse and forward | PASS | relerr 1.1e-15 reverse, 7.1e-16 forward (control 1.3e-15, 7.1e-16). Rule against deleted: reverse 85.9 vs 65.3 us, forward 33.2 vs 30.8 us (rule slower). |
| `_static_scatter_for!` | `src/utils/threading.jl` (`_static_scatter_ref!`), team twin in `src/utils/team.jl` | case `_static_scatter_for!` (`_build_scatter_for`), reverse and forward | PASS | relerr 9.3e-16 reverse, 3.9e-17 forward (control 1.5e-15, 3.9e-17). Rule against deleted: reverse 112.6 vs 80.7 us (rule slower), forward 39.9 vs 41.0 us (equal). |
| `_static_partials!` | `src/space/dot_kernels.jl`, `src/utils/threading.jl`, `src/precompile/parallel_sessions.jl` | case `_static_partials!` (`_build_dot`), reverse and forward | PASS | relerr 3.5e-16 reverse, 2.8e-16 forward (control 2.8e-16 both). Rule against deleted: reverse 93.4 vs 58.1 us (rule 61% slower), forward 39.6 vs 39.7 us (equal). |
| `_static_bands!` (with `_spawn_bands!`) | `src/space/vectorelement.jl`, `src/utils/threading.jl`, `src/assembly/ghost_matrix_free.jl` (`_spawn_bands!`) | cases `_threaded_broadcast_overwrite` (`_static_bands!`) and `_threaded_ghost_mf` (`_spawn_bands!`), reverse and forward | FAIL | `_static_bands!`: PASS, relerr 2.8e-16 reverse, 3.7e-16 forward; rule against deleted 104.3 vs 73.9 us reverse (rule slower), 59.6 vs 62.2 us forward. `_spawn_bands!`: reverse PASS (relerr 1.3e-15), forward aborts the child (signal 6; control with the rule, forward 9.1e-16), the same abort as the `_mf_run_bands!` row below, here in `preprocess_julia__spawn_bands_`. The union deletes both, so the entry stays for its `@spawn` runner. |
| `_static_band_colour!` (the band replay, with `_threaded_bands_ref!`, `_launch_band_colour!`) | `src/assembly/bilinear_sweep.jl` | case `_static_band_colour!` (`_build_diffusion`, 2D), reverse and forward | PASS | relerr 3.4e-16 reverse, 1.0e-15 forward with `_static_band_colour!`, `_threaded_bands_ref!`, `_static_bands!` and the launch mark deleted (`entered` false); the rule in place gives the same errors. Deleting only `_threaded_bands_ref!`, only the launch mark, or the replay and its mark but not `_threaded_bands_ref!` (still entered through it) also gives 3.4e-16 and 1.0e-15. Rule in place against deleted: reverse 2336 vs 1892 us (rule 23% slower), forward 546 vs 516 us (6% slower). Rule deleted without the launch mark: `wrong`, relerr 1.0. |
| `_static_cut_band_colour!` (the cut band replay, with `_launch_cut_band_colour!`) | `src/assembly/walk_rows.jl`, `src/assembly/bilinear_sweep.jl` | the harness case never takes the cut walk (its rectangle has no `_RowRestricted` leaf), so a polygon-space form (`polygon_spaces`, octagon, `c * innerₕ(u, v) + p[3] * inner₊(∇ₕ(u), ∇ₕ(v))`, 19 by 19) with the rule's entry counter read, reverse and forward | PASS | rule entered 3 times (reverse) and 6 (forward), so the walk reaches it. relerr 7.3e-16 reverse and 1.8e-16 forward both with the rule and with it and its launch mark deleted. Rule against deleted: reverse 2592 vs 2105 us (rule 23% slower), forward 298 vs 281 us (6% slower). |
| `_static_colour!` (the colour replay, with `_launch_colour!`) | `src/assembly/bilinear_sweep.jl` | case `_static_colour!` (`_build_colour`, thin mesh), reverse and forward | PASS | relerr 5.6e-16 both modes with the rule and launch mark deleted (control 5.6e-16). Rule against deleted: reverse 775 vs 660 us (rule 17% slower), forward 285 vs 257 us (11% slower). Rule deleted without the launch mark: `wrong`, relerr 1.6e-4. |
| `_kron_fused!` | `src/assembly/{kronecker,kronecker_apply,kronecker_kernels}.jl` | case `_kron_fused!` (`_build_kron`), reverse and forward | PASS | relerr 7.3e-16 reverse, 5.9e-16 forward (control 7.3e-16, 5.9e-16). Rule against deleted: reverse 126.8 vs 115.2 us (rule 10% slower), forward 50.6 vs 51.1 us (equal). |
| `_mf_run_bands!` | `src/assembly/matrix_free_threaded.jl`, `src/assembly/walk_rows.jl` | case `_mf_run_bands!` (`_build_mf`), reverse and forward | FAIL | reverse passes (relerr 5.9e-16, control 5.9e-16), forward aborts the child: `Assertion failed: (invertedReturn->getType() == gutils->getShadowType(call.getType())), AdjointGenerator.h, line 7136`, signal 6, at the `ijl_new_task` of `_mf_spawn_bands!` (the dual phi is `[4 x ptr addrspace(10)]` and the rewritten call returns `ptr addrspace(10)`, through `ejl_enz_runtime_newtask_fwd`). Not reduced, see below. Rule against deleted, reverse: 148.7 vs 173.4 us (rule 14% faster); the forward needs the rule (43.7 us with it). |

## Reduction of the `@spawn` abort

The forward abort sits in `_mf_spawn_bands!` and `_spawn_bands!`, the two runners that start
their bands with `Threads.@spawn` under `@sync` rather than with `@threads :static`. Bramble
free reductions (Enzyme only, 2 threads, forward and reverse each) all differentiate
correctly, relerr 0.0:

- one `Threads.@spawn band!(y, x, 1, 1)` and `wait`;
- the `@sync` loop `for b in 2:nb; Threads.@spawn band!(y, x, nb, b); end; band!(y, x, nb, 1)`;
- the shape of `_spawn_bands!`, a variadic `f(args...)` with the arguments behind one
  `shared = Ref(args)` and `f(shared[]..., nbands, b)` in each task;
- the shape of `_mf_spawn_bands!`: a `Ref((sink, plan))` of a mutable struct and an
  immutable struct, plus a walk tuple, taken by a named function inside each task.

None reproduces the assertion, so the reduction is not done. The trigger is probably in what
the real runner's closure captures (its `sink`, `plan` and `walk`), which the four shapes do
not copy. A reduction would start from the closure type that Enzyme shadows as
`[4 x ptr addrspace(10)]` at that `ijl_new_task`.

## Reading the table

- Every `@threads :static` runner passes without its rule on 0.13.221, in both modes: the
  entries `_run_bands!`, `_static_for!`, `_static_scatter_for!`, `_static_partials!`,
  `_static_bands!`, `_kron_fused!`, and the three replays once their launch marks go with
  them. The pins file's 0.13.219 observation for a bare `@threads` loop now holds for them.
- Only the `@spawn` runners (`_mf_run_bands!`, and `_spawn_bands!` inside `_static_bands!`)
  still need a rule, and only in forward mode.
- Where a rule passes without it, the rule is faster than Enzyme's own derivative only for
  `_run_bands!` reverse (11%) and `_mf_run_bands!` reverse (14%); in every other row it is
  equal or 6% to 61% slower. The `_run_bands!` forward row is 40% slower with the rule.
- The replays' launch marks (`inactive` on `_launch_*`) exist for #1157, the ghost form's
  constant `A_pad` replay. This note did not test a ghost replay with the marks removed, so
  S9.4 must keep the marks until that case is checked.

## Addendum: batch modes (S9.4)

The table above ran reverse and forward only. When S9.4 removed the rules, the batch modes
(`ReverseSplitWidth` and `BatchDuplicated` forward) of the same cases told a different story:

- Without `_static_for!` and `_static_scatter_for!`, five of six capture shapes abort in LLVM
  verification with "Store operand must be a pointer".
- Without the band-colour family, `_kron_fused!` and the `Ref` wrappers and launch marks of
  #1179 (`_threaded_bands_ref!`, `bilinear_sweep.jl`), batch reverse aborts in the same way.
- Only `_run_bands!` and `_static_partials!` under `CpuThreaded` pass in every mode, so S9.4
  removed those two rules and kept the others. The `CpuThreadTeams` rules were never in the
  table and stay.

So "every `@threads :static` runner passes without its rule" holds for reverse and forward,
not for batch. The abort reduces to Enzyme alone: a `@threads :static` loop whose closure
captures two arrays and a scalar, in reverse mode at width 2. The draft is section 12 of
[1281_upstream.md](1281_upstream.md), not posted.
