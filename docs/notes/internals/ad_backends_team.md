```@meta
CurrentModule = Bramble
CollapsedDocStrings = false
```

# Enzyme, Zygote and Mooncake on `CpuThreadTeams` (gpena/Bramble.jl#1346)

Bramble differentiates its threaded policies with Enzyme only. This page asks whether a
second backend could do the same job, and compares Enzyme, Zygote and Mooncake under
`CpuSerial`, `CpuThreaded` and `CpuThreadTeams`. Every figure is read from
`benchmark/results/ad_backends_team_macbook-macos_2t_run.toml`, written by
`benchmark/ad_backends_team.jl`. The earlier evaluation of the backends is
`docs/notes/internals/ad_backend_evaluation.md` (2026-10-31).

The figures below are older than gpena/Bramble.jl#1618. The script that produced them timed
each cell on its own, while the one in the tree times a case's policies paired, in rotating
order, and counts team regions in a child process. `first gradient s` depends on the order in
which the policies compile. The script records that order as `first_rank`. On the tree of
2026-12-23, `_threaded_dot_line` opens 3 regions where the table below has 4, and
`_team_csr_spmv` 3 where it has 2.

## What was measured

The harness runs 15 cases, the distinct builders of `THREADED_CASES` in
`test/ext/enzyme_policy_cases.jl`: band engines, reductions, sweeps with captured scalars,
the matrix-free, Kronecker and ghost-point products and the CSR right-hand side. Each is a
function `f(p)` of 4 parameters on a seeded non-uniform mesh of 41 x 41 nodes (or smaller),
so a gradient is a few microseconds to a few milliseconds of work. A case is differentiated
by DifferentiationInterface's reverse-mode `gradient`, prepared once, under each policy and
each backend. The 45 cells of a backend are one row each: 133 rows in all.

- `status` is `ok` when the gradient matches ForwardDiff under `CpuSerial` to 1e-10
  relative, `wrong` when it does not, and `throws` when the backend errors. The error's
  first line is stored; nothing is retried.
- `regions` counts the calls to `Bramble._team_chunks!` during one warm gradient, the hook
  every team runner and every Enzyme rule on the team goes through. The run behind this page
  wrapped that method with a counter, so every team timing carries one atomic add per region.
  The count is 0 off the team by construction.
- `warm µs` is the minimum over at least 5 batches of 0.3 s, `warm bytes` the allocation of
  one call, `first gradient s` the preparation plus the first gradient, compilation
  included.

Zygote and Mooncake load from a temporary environment on `LOAD_PATH`, as Enzyme does; no
`Project.toml` gains a dependency. The versions are Enzyme 0.13.225, Zygote 0.7.22,
Mooncake 0.5.75, DifferentiationInterface 0.7.22 and ThreadTeams
2.0.1, on Julia 1.13.5, an Apple M2, 2 threads. The timing figures are from this
machine, which was shared: its 1-minute load average was 7.3 when the run began. They
order the backends and the policies roughly, and are not figures to quote. The statuses do
not depend on the load.

## Result

Cells that give a correct gradient, of the 15 cases:

| backend | CpuSerial | CpuThreaded | CpuThreadTeams |
|:--|--:|--:|--:|
| Enzyme | 15 of 15 | 15 of 15 | 15 of 15 |
| Zygote | 0 of 15 | 0 of 15 | 0 of 15 |
| Mooncake | 14 of 15 | 0 of 14 | 0 of 14 |

Two cells are missing, Mooncake under `CpuThreaded` and under `CpuThreadTeams` on
`_team_csr_spmv`. The full run's process received signal 15 when it reached the first of
them, and the pool was too busy to repeat the two cells. Every other Mooncake cell under
those two policies throws.

Enzyme is correct on all 45 cells, the worst relative error being 9.3e-16, and the team
opened 2 to 12 regions in each of its gradients. Zygote gives no gradient on any cell:
it refuses the mutation of an array already under `CpuSerial`, so the threaded policies
never get far enough to matter. Mooncake differentiates `CpuSerial` and neither threaded
policy.

Mooncake is what the 2026-10-31 evaluation found, with one difference. It threw under both
threaded policies there and does here. It was 5 times slower than Enzyme under `CpuSerial`
there; on these cases its warm gradient is 1.8 times Enzyme's at the median (0.5 to 3.9
times over the 14 cases it differentiates), and its first gradient 1.6 times.

The two threaded policies fail for different reasons. Mooncake's `src/rules/threads.jl`
defines the reverse rule of the threading primitives (`jl_new_task`,
`jl_enter_threaded_region` and the others) to throw "Differentiating through threading is
not safe and is unsupported in reverse mode. Use forward mode instead.", which is the error
under `CpuThreaded`. The team does not reach those primitives. A full print of one case
(`_team_scatter_capture`) shows Mooncake failing to build a rule for
`ThreadTeams.run_chunks`, with "try/catch/finally blocks are not supported by Mooncake.jl in
reverse mode", and suggesting a custom `rrule!!`. The harness keeps only the first line of
an error, which names the Bramble method that contains the failing call. A second case
printed in the same process (`_threaded_dot_line`) gave a `TypeError` inside Mooncake instead,
so the text of a Mooncake error under the team depends on what the process compiled before.

Enzyme's own numbers say how much the team gains. At this problem size the serial gradient
is faster than both threaded ones in 13 of 15 cases, as expected for loops of a few thousand
points. The exceptions are `_team_csr_spmv`, where `CpuThreaded` keeps the product serial and
ties it, and `_threaded_mf_scalar_param`, where both threaded policies are faster than serial.
Of the two threaded policies the team is faster than `CpuThreaded` in 14 of 15 cases, by up
to 7.7 times (`_threaded_ghost_star`), and slower in `_team_csr_spmv`, where it opens 2
regions around a product `CpuThreaded` does not thread.

## Tables

One table per backend and policy. A cell that throws has no timing, so the cases that throw
are grouped by the first line of their error, cut at 400 characters. Zygote's "compiling
`_static_or_serial_out`" lines are cut before their cause; the two cases printed in full
(`_threaded_dot_line` and `_team_scatter_capture`) end in `ArgumentError: array must be
non-empty`. For Mooncake the first line names the method it failed on, not the reason.

### Enzyme under CpuSerial

15 cases: 15 ok.

| case | status | relerr | warm µs | warm bytes | first gradient s |
|:--|:--|--:|--:|--:|--:|
| `_team_broadcast_scalar` | ok | 3.3e-16 | 17.3 | 86432 | 0.6 |
| `_team_csr_spmv` | ok | 6.5e-16 | 168 | 660384 | 2.6 |
| `_team_for_const_capture` | ok | 1.1e-16 | 0.6 | 96 | 0.1 |
| `_team_for_mixed_capture` | ok | 2.8e-17 | 0.6 | 96 | 0.1 |
| `_team_scatter_capture` | ok | 1.4e-16 | 1.2 | 96 | 0.2 |
| `_threaded_broadcast_overwrite` | ok | 3.7e-16 | 34.2 | 144032 | 3.9 |
| `_threaded_dot_line` | ok | 1.6e-16 | 0.9 | 3296 | 0.5 |
| `_threaded_dot_masked` | ok | 2.9e-16 | 16.5 | 57696 | 1.0 |
| `_threaded_ghost_backward` | ok | 7.4e-16 | 3.7 | 6112 | 8.5 |
| `_threaded_ghost_mf` | ok | 3.6e-16 | 268 | 248112 | 91.6 |
| `_threaded_ghost_star` | ok | 2.3e-16 | 3.8 | 6112 | 7.6 |
| `_threaded_kron_scaled` | ok | 1.6e-16 | 63.8 | 89184 | 6.0 |
| `_threaded_mf_scalar_param` | ok | 1.5e-16 | 912 | 1425472 | 17.5 |
| `_threaded_nested_shift` | ok | 1.7e-16 | 16.6 | 86496 | 0.6 |
| `_threaded_unit_overwrite_x` | ok | 1.5e-16 | 295 | 397088 | 5.8 |

### Enzyme under CpuThreaded

15 cases: 15 ok.

| case | status | relerr | warm µs | warm bytes | first gradient s |
|:--|:--|--:|--:|--:|--:|
| `_team_broadcast_scalar` | ok | 3.3e-16 | 78.8 | 186192 | 2.4 |
| `_team_csr_spmv` | ok | 6.5e-16 | 166 | 660384 | 1.7 |
| `_team_for_const_capture` | ok | 1.1e-16 | 43.5 | 15040 | 1.6 |
| `_team_for_mixed_capture` | ok | 2.8e-17 | 43.5 | 15312 | 1.2 |
| `_team_scatter_capture` | ok | 8.7e-18 | 54.7 | 25344 | 2.6 |
| `_threaded_broadcast_overwrite` | ok | 3.7e-16 | 128 | 308640 | 16.8 |
| `_threaded_dot_line` | ok | 1.6e-16 | 33.3 | 6752 | 6.4 |
| `_threaded_dot_masked` | ok | 2.9e-16 | 52.1 | 76800 | 3.2 |
| `_threaded_ghost_backward` | ok | 7.4e-16 | 125 | 46304 | 9.8 |
| `_threaded_ghost_mf` | ok | 3.6e-16 | 717 | 1223040 | 589.3 |
| `_threaded_ghost_star` | ok | 2.3e-16 | 142 | 46304 | 7.1 |
| `_threaded_kron_scaled` | ok | 1.6e-16 | 133 | 274848 | 9.5 |
| `_threaded_mf_scalar_param` | ok | 9.3e-16 | 794 | 1826720 | 67.7 |
| `_threaded_nested_shift` | ok | 1.7e-16 | 103 | 166256 | 1.8 |
| `_threaded_unit_overwrite_x` | ok | 3.1e-16 | 1944 | 4721136 | 22.0 |

### Enzyme under CpuThreadTeams

15 cases: 15 ok.

| case | status | relerr | warm µs | warm bytes | first gradient s | regions |
|:--|:--|--:|--:|--:|--:|--:|
| `_team_broadcast_scalar` | ok | 3.3e-16 | 46.9 | 184336 | 4.5 | 2 |
| `_team_csr_spmv` | ok | 6.5e-16 | 335 | 1096320 | 5.5 | 2 |
| `_team_for_const_capture` | ok | 1.1e-16 | 12.5 | 13168 | 2.1 | 2 |
| `_team_for_mixed_capture` | ok | 2.8e-17 | 12.6 | 13168 | 1.3 | 2 |
| `_team_scatter_capture` | ok | 8.7e-18 | 23.7 | 23088 | 4.7 | 2 |
| `_threaded_broadcast_overwrite` | ok | 3.7e-16 | 72.8 | 306720 | 15.6 | 2 |
| `_threaded_dot_line` | ok | 1.6e-16 | 7.4 | 15232 | 3.6 | 4 |
| `_threaded_dot_masked` | ok | 2.9e-16 | 27.3 | 140320 | 4.1 | 3 |
| `_threaded_ghost_backward` | ok | 7.4e-16 | 17.8 | 38800 | 10.8 | 7 |
| `_threaded_ghost_mf` | ok | 3.6e-16 | 696 | 1217488 | 683.5 | 3 |
| `_threaded_ghost_star` | ok | 2.3e-16 | 18.2 | 38800 | 7.9 | 7 |
| `_threaded_kron_scaled` | ok | 1.6e-16 | 93.2 | 270768 | 14.3 | 3 |
| `_threaded_mf_scalar_param` | ok | 9.3e-16 | 702 | 1823952 | 90.2 | 2 |
| `_threaded_nested_shift` | ok | 1.7e-16 | 16.8 | 86736 | 5.2 | 3 |
| `_threaded_unit_overwrite_x` | ok | 3.1e-16 | 1716 | 4709904 | 28.4 | 12 |

### Zygote under CpuSerial

15 cases: 15 throws.

| cases that throw | first line of the error |
|:--|:--|
| `_team_broadcast_scalar`, `_threaded_broadcast_overwrite`, `_threaded_dot_line`, `_threaded_dot_masked`, `_threaded_unit_overwrite_x` | Mutating arrays is not supported -- called copyto!(...) |
| `_team_csr_spmv`, `_team_for_const_capture`, `_team_for_mixed_capture`, `_team_scatter_capture`, `_threaded_ghost_backward`, `_threaded_ghost_mf`, `_threaded_ghost_star`, `_threaded_kron_scaled`, `_threaded_mf_scalar_param`, `_threaded_nested_shift` | Mutating arrays is not supported -- called setindex!(...) |

### Zygote under CpuThreaded

15 cases: 15 throws.

| cases that throw | first line of the error |
|:--|:--|
| `_team_broadcast_scalar`, `_threaded_broadcast_overwrite` | Mutating arrays is not supported -- called copyto!(...) |
| `_team_csr_spmv` | Mutating arrays is not supported -- called setindex!(...) |
| `_team_for_const_capture`, `_team_for_mixed_capture`, `_team_scatter_capture` | compiling `_static_or_serial_out` over `_static_for_ref!` failed |
| `_threaded_dot_line`, `_threaded_dot_masked` | compiling `_static_or_serial_out` over `_static_partials!` failed |
| `_threaded_ghost_backward`, `_threaded_ghost_star`, `_threaded_kron_scaled`, `_threaded_nested_shift` | compiling `_static_or_serial_out` over `_static_bands!` failed |
| `_threaded_ghost_mf`, `_threaded_mf_scalar_param` | MethodError: no method matching rrule(::typeof(minimum), ::Vector{Int64}; init::Int64) |
| `_threaded_unit_overwrite_x` | compiling `_static_or_serial_out` over `_static_band_colour_ref!` failed |

### Zygote under CpuThreadTeams

15 cases: 15 throws.

| cases that throw | first line of the error |
|:--|:--|
| `_team_broadcast_scalar`, `_threaded_broadcast_overwrite`, `_threaded_unit_overwrite_x` | Mutating arrays is not supported -- called copyto!(...) |
| `_team_csr_spmv`, `_team_for_const_capture`, `_team_for_mixed_capture`, `_team_scatter_capture`, `_threaded_dot_line`, `_threaded_dot_masked`, `_threaded_ghost_backward`, `_threaded_ghost_star`, `_threaded_kron_scaled`, `_threaded_nested_shift` | Can't differentiate gc_preserve_end expression $(Expr(:gc_preserve_end, %56)). |
| `_threaded_ghost_mf`, `_threaded_mf_scalar_param` | MethodError: no method matching rrule(::typeof(minimum), ::Vector{Int64}; init::Int64) |

### Mooncake under CpuSerial

15 cases: 14 ok, 1 throws.

| case | status | relerr | warm µs | warm bytes | first gradient s |
|:--|:--|--:|--:|--:|--:|
| `_team_broadcast_scalar` | ok | 3.3e-16 | 26.2 | 145648 | 0.7 |
| `_team_csr_spmv` | ok | 6.5e-16 | 346 | 555568 | 3.6 |
| `_team_for_const_capture` | ok | 1.1e-16 | 1.0 | 896 | 0.5 |
| `_team_for_mixed_capture` | ok | 2.8e-17 | 1.1 | 896 | 0.3 |
| `_team_scatter_capture` | ok | 1.4e-16 | 2.0 | 1696 | 0.4 |
| `_threaded_broadcast_overwrite` | ok | 3.7e-16 | 60.1 | 260752 | 10.4 |
| `_threaded_dot_line` | ok | 1.6e-16 | 1.9 | 6784 | 2.2 |
| `_threaded_dot_masked` | ok | 2.9e-16 | 15.4 | 116848 | 1.2 |
| `_threaded_ghost_backward` | ok | 7.4e-16 | 13.5 | 13648 | 9.6 |
| `_threaded_ghost_star` | ok | 2.3e-16 | 14.0 | 13648 | 2.1 |
| `_threaded_kron_scaled` | ok | 4.7e-16 | 247 | 145648 | 9.7 |
| `_threaded_mf_scalar_param` | ok | 6.2e-16 | 493 | 75984 | 16.5 |
| `_threaded_nested_shift` | ok | 1.7e-16 | 28.7 | 145648 | 0.9 |
| `_threaded_unit_overwrite_x` | ok | 1.5e-16 | 552 | 73840 | 83.0 |

| cases that throw | first line of the error |
|:--|:--|
| `_threaded_ghost_mf` | failed to differentiate `mul!` |

### Mooncake under CpuThreaded

14 cases: 14 throws.

| cases that throw | first line of the error |
|:--|:--|
| `_team_broadcast_scalar`, `_team_for_const_capture`, `_team_for_mixed_capture`, `_team_scatter_capture`, `_threaded_broadcast_overwrite`, `_threaded_dot_line`, `_threaded_dot_masked`, `_threaded_ghost_backward`, `_threaded_ghost_star`, `_threaded_kron_scaled`, `_threaded_mf_scalar_param`, `_threaded_nested_shift`, `_threaded_unit_overwrite_x` | Differentiating through threading is not safe and is unsupported in reverse mode. Use forward mode instead. |
| `_threaded_ghost_mf` | failed to differentiate `mul!` |

### Mooncake under CpuThreadTeams

14 cases: 14 throws.

| cases that throw | first line of the error |
|:--|:--|
| `_team_broadcast_scalar` | failed to differentiate the closure built by `_build_broadcast` |
| `_team_for_const_capture`, `_team_for_mixed_capture` | failed to differentiate the closure built by `_capture` |
| `_team_scatter_capture` | failed to differentiate the closure built by `_build_scatter_capture` |
| `_threaded_broadcast_overwrite` | failed to differentiate the closure built by `_build_broadcast_overwrite` |
| `_threaded_dot_line` | failed to differentiate `_dot` |
| `_threaded_dot_masked` | failed to differentiate `_dot_masked` |
| `_threaded_ghost_backward`, `_threaded_ghost_star`, `_threaded_kron_scaled`, `_threaded_nested_shift` | failed to differentiate `_run_bands!` |
| `_threaded_ghost_mf` | failed to differentiate `mul!` |
| `_threaded_mf_scalar_param` | failed to differentiate `_mf_product!` |
| `_threaded_unit_overwrite_x` | failed to differentiate `_launch_band_colour!` |

## Rule code Bramble would maintain

This is counted from the repository, not measured; nobody wrote a Zygote or Mooncake rule.

- Enzyme. The rules of the `CpuThreaded` entries and the `CpuThreadTeams` runners are
  1,041 lines in `ext/BrambleEnzymeExt/` (`threaded.jl` 253, `threaded_driver.jl` 177,
  `threaded_rules.jl` 308, `threaded_tasks.jl` 303), 25 rule definitions in `threaded_rules.jl`, plus 135
  lines of fixed adjoints. The team shares them: a team method is the `CpuThreaded` task
  under one rule, and its own hook, `_team_chunks!`, is 96 lines in
  `ext/BrambleThreadTeamsExt.jl`, none of it differentiation.
- Zygote. `BrambleChainRulesExt` has the one rule Zygote uses today (`pde_solve`, 85 lines
  for the file). Every one of the 15 cases throws already under `CpuSerial`, on `setindex!`
  or `copyto!` into an array, so a Zygote path would need a pullback for every mutating
  kernel Bramble has, serial ones included, or a non-mutating rewrite of them. That is a
  larger body of code than Enzyme's, and none of it is a threaded-policy rule.
- Mooncake. `CpuSerial` needs no Bramble rule code for 14 of 15 cases. Under the team the
  failing function is `ThreadTeams.run_chunks`, so one primitive rule there is where its
  error points, but the rule would have to reverse the closure each chunk runs, on the
  worker that runs it, with the tangent bookkeeping Enzyme's 1,041 lines do for Enzyme.
  Under `CpuThreaded` the threading primitives throw by design, and the rules would sit at
  the entries instead. Either way it is a second implementation of the same rules over
  Mooncake's tangent types. The ghost-point product `mul!` fails under every policy,
  serial included, and would need its own rule. Nothing here measures how many lines that
  is.

## Recommendation

Keep Enzyme only. It is the only one of the three that gives a correct gradient under either
threaded policy, and it does on all 15 cases of both.

Zygote adds nothing: it does not differentiate `CpuSerial`. Mooncake would give a second
backend under `CpuSerial` at no code cost, and none under the threaded policies. There
Bramble would write a second copy of Enzyme's rules, against an upstream that refuses
reverse-mode threading and does not differentiate the `try`/`finally` in the team's
`run_chunks`. Switching to Mooncake would give up both threaded policies. Revisit it if its
reverse mode learns the threading primitives and `try`/`finally`.

Not tested here: Mooncake's forward mode, which its message recommends for threading, and
Zygote on an input that avoids mutation. The harness runs reverse mode only, the mode
Bramble's rules target.
