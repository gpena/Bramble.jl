# A map to CpuThreadTeams as the default CPU policy (gpena/Bramble.jl#1554)

The file keeps the name it had when the aim was one CPU policy. The aim changed: the user
ruled that "serial is always a ground truth. Better stay that way". The CPU end state drops
only `CpuPolyester` and keeps `CpuSerial`, `CpuThreaded` and `CpuThreadTeams`. This note lists
what stands between `CpuThreadTeams` and the role `CpuPolyester` has today: which gaps block
that, in what order they were closed, and what has to hold before `CpuPolyester` is deprecated.
It was revised after the v4.5.1 fixes were measured again on the macbook (the imac run did
not happen and sauron was dropped), so each row below says what closed and what did not.

Every figure carries its source. "Sauron baseline" is the harness run of
`docs/notes/policy_parity.md` (gpena/Bramble.jl#1395): 2× Xeon E5-2630, 24 threads, Julia
1.13.5, taken on d4d2f5e0 before v4.4.x and v4.5.0 landed, so the code it timed is older
than the code on this branch. "M2 planning probe" is a probe at planning time on a MacBook
with an Apple M2, 2 threads, load 2.4 to 2.7, on merged main e1f174ac, paired ratio r over
5 runs. "Macbook after the fixes" is the v451 run of the same note, Apple M2, 1, 2 and 4
threads, commits 86654f7d and c501342b. A row counts as a time gap when the median and the
minimum of r both exceed 1.10 (1.03 at one thread); byte rows within 64 B of the reference
count as matched. Neither machine's figure is an absolute time to compare with the other's;
compare ratios.

Two questions stay open and this note does not decide them: which major release removes
`CpuPolyester`, and how the default thread count is chosen. Whether the tests keep an
independent serial reference is decided: they do, because `CpuSerial` stays.

ThreadTeams is a third-party package (Valentin Churavy). A limit found inside it, such as
the cost of one region, cannot be fixed here: it means an upstream request, and the map
treats such a row as open until upstream answers or the cost is accepted.

## What each issue takes

"Blocks" means the switch should wait for the issue, by the criteria given below. The switch
is making `CpuThreadTeams` the default threaded policy and deprecating `CpuPolyester`. Sizes are
rough: small is a change in one file with a local check, medium is several files or a
measurement that needs both machines, large is new rule code or a compile that takes tens
of minutes.

| Issue | What it is | Blocks the switch | What closing it takes | Size | After the fixes (macbook) |
|---|---|---|---|---|
| #1555 | Team of one against `CpuSerial`. Sauron baseline: 209 of 669 rows above 1.03, 127 above 1.10, 45 above 1.5, 12 above 2; the large ones are assembly at 1.5 to 2.6. M2 planning probe, `assemble!` 2D 129²: serial 103 µs, Polyester 144, `CpuThreaded` 178 to 212, team 232. | Not for dropping `CpuPolyester`: `CpuSerial` stays. A team of one should still cost no more than serial wherever a program runs the team at every thread count. | A fix. `run_chunks` already runs serially with one worker, so the cost is the algorithm chosen above it: the replay with every stencil entry guarded, two colour passes, the parallel linear core, the gather CSR product and the level-ordered ILU sweep. Route the one-worker case where the algorithm is picked, not at each entry point, and keep AD working at one and two threads. | Medium | In: S1.1, S1.2, S4.1. 101 gaps at 1 thread against 214, 37 above 1.10 (was 127), 3 above 1.5 (was 45), none above 2 (was 12). The rest are the shared banded path (`normₕ`, `dot`), `Rₕ!` and sub-0.1 µs calls. Still blocks the claim that a team of one matches serial. |
| #1547 | Bilinear assembly and `jacobian!` form, 83 rows. Sauron baseline: medians 1.10 to 1.99 at 4 threads. M2 planning probe: `assemble!` 2D at 1.72, 1.85, 1.83 (33², 129², 513²), bilinear 3D at 1.09, 1.10, 1.21 (17³, 33³, 65³), `jacobian! form` 3D no gap. | Yes. | A fix. Measured cause on the M2: the precompiled instance of `_launch_band_colour!` for the team is slow. Redefining it with the same source forces a fresh compile and takes `assemble!` 2D 129² from 127 to 64 µs (Polyester 66) and 3D 33³ from 299 to 224 µs (Polyester 273), results bitwise equal. The extension's precompile workload has to cache the fast instance and still cover 2D and 3D. Sauron has to confirm. | Small to medium | In: S2.1. No plain `assemble!`, bilinear, `assemble_add!` or `jacobian! form` row is a gap at 2 or 4 threads. Left: `type_cached_assemble!` 1.11 to 1.24 and `assemble! Δₕ² both 2D` 1.25 to 1.27, no cause measured. |
| #1548 | Linear assembly and `evaluate!`, 35 rows, mostly 3D. Sauron baseline: medians 1.15 to 1.39 on the 3D linear rows. M2 planning probe: `assemble! linear` 3D 1.38, 1.34, 1.47, `evaluate!` 3D 1.29, 1.38. | Yes. | A fix. After a fresh compile `assemble! linear` 33³ stays at 1.33 to 1.40, so this is a real difference in the band loop: Polyester walks nested axis loops over raw arrays, the team walks one `CartesianIndices` in a closure, a shape `ext/BramblePolyesterExt/batch_for.jl` measured 1.3× slower. | Medium | In: S2.2. No linear or `evaluate!` row is a gap at 2 or 4 threads. |
| #1549 | Small stencil and face operators, 59 rows, almost all at 33² and 17³. Sauron baseline: medians 1.15 to 1.46 at 4 threads. M2 planning probe: `D₋ₓ!` 2D, `S₊ᵧ!` 3D, `divₕ!` 3D, `πₕ!` 2D, `update_ghosts! scaled` 2D at 0.83 to 1.05, no gap. | Yes while rows remain above 1.10 after the fixes. | Two parts. Divergence, gradient variants, curl and strain open one region per component where one would do, and fusing them is a fix. The single-region rows are per-region launch cost: region counts are equal across the three threaded policies on every operator path (code reading), and the gap showed on sauron and not on the M2. The launch cost has to be measured on both machines; if it is a property of ThreadTeams' regions the next step is an upstream request. | Small for the fusion, open for the rest | In: S3.1, S3.3 (one region per call), S3.2 (launch harness). A team region costs about 3% of a `CpuThreaded` region and is level with Polyester's back to back; only the first region after a 1 ms idle costs more (1.38 against 0.54 µs at 2 threads, 3.0 against 0.83 at 4). Rows left at 2 and 4 threads include some within that wake-up excess and some with no cause measured. Not closed. |
| #1550 | Kronecker products, grid transfer, ghost updates, 18 rows, mostly small sizes. Sauron baseline only. M2 planning probe: `mul! Kronecker 3D` 1.02 to 1.08, `πₕ!` and `update_ghosts! scaled` inside the no-gap range above. | Yes while rows remain. | No fix is planned yet: the rows did not reproduce on the M2 and region counts match Polyester's. Closing it takes the launch-cost measurement of #1549 and the after-fix sauron and imac runs; the cause is then either the same per-region cost or nothing. | Measurement only | No fix subplan. Rows left: `mul! Kronecker 2D` 513×513 (1.45, 1.98, 1.86), `mul! kron stiffness`, `mul! Kronecker 3D` 17×17×17, and sub-0.1 µs 1 thread calls on `lift!`, `update_ghosts!`, `prolongate!`. Their causes are the launch measurement (`wake`), process-to-process swings and `open`. |
| #1546 | Row-wise ILU and `ilu0!`, 17 rows. Sauron baseline: `ldiv! ilu rows` 2D 33² at 4.11 (5.82 at 2 threads), `ilu0! rows` 1.57; the row engine opens one region per level, 118 per `ldiv!` and 59 per `ilu0!` at 33², 502 per `ldiv!` at 129². M2 planning probe: `ldiv! ilu0` 2D 129² and 513² at 1.07 and 1.05; `ldiv! ilu rows` 2D 33², 129² at 2.33 and 1.14. | Not by itself: see the cause. | Two parts. A level with no threaded rows should walk in natural order, which is a fix. The larger ratios are against `CpuThreaded`, which runs that case serially: the case sets `grain = 2` to force threading, and Polyester pays the same regions (sauron, 2 threads, 33²: Polyester 129 µs, team 107 µs, serial 18 µs). One region for all levels with a barrier is not an option as written: the caller steals unclaimed chunks, so a barrier between levels can deadlock. What remains is the grain, which is machine dependent (the row engine beats serial 1.7× at 129² on the M2 and loses 1.6× on sauron) and left to the user once the after-fix crossover figures exist. | Small for the order, open for the grain | In: S4.1. Natural order when no level threads: 513×513 `ldiv!` at 1 thread 4.06 ms by levels, 3.66 in natural order, serial 3.39 to 3.58. Left: `ldiv! ilu rows` and `ilu0! rows` 2D 33×33 (1.14 to 2.13, against a reference that runs inline), `ilu0! 2D` 513×513 at 1 thread (1.38). Grain table in the note; the choice is open. |
| #1551 | AD time under the team, 70 rows, 60 of them `enzyme_reverse` or `di_reverse`. Sauron baseline at 4 threads: `_batch_csr_spmv!` 7.0, `_threaded_dot_line` 7.1, `_team_csr_spmv` 3.5, `_batch_kron_lines!` 2.9, `_threaded_kron_scaled` 2.5, `_batch_dot` 2.4; forward-mode gaps 1.1 to 1.3. | Yes: "AD no slower than Polyester" is a criterion. | A fix. Polyester has dedicated reverse rules for the dot, CSR and Kronecker hooks; the team takes the generic closure route (a tape copy, shadow copies per lane, a `Vector{Any}` and thunks, per call). The kernels contain no Polyester code but live in an extension the team's Enzyme extension cannot load, so they move into `src/` first, then the team gets fixed rules. The CSR row kernel is an anonymous closure under the team, so a rule cannot match it by type until it is named. | Large | In: S6.1, S6.2, S6.6, S6.7, S6.8. `:time` gaps 16 and 15 against 33 and 31; the dot, CSR and Kronecker rows are gone. Left: gpena/Bramble.jl#1612 (reverse 1.11 to 1.99), #1613 (`_threaded_ghost_mf` 2.24 and 2.57), #1614. |
| #1552 | AD allocations under the team, 127 rows. Sauron baseline at 2 threads, team against Polyester: `_batch_dot` 119744 against 54512 B, `_batch_csr_spmv!` 549440 against 120776 B, `_batch_kron_lines!` 220360 against 98880 B. | Yes: 0 B and no more bytes than the other policies are criteria. | The same rules as #1551, then a check that the generic closure route allocates no more under the team than the leaner policy. | Large, shared with #1551 | In, with S6.3 abandoned. 45 and 45 rows over 64 B (63 and 59 under the strict rule). Left: #1612, #1613, #1614. |
| #1553 | The `newton` workload at 4 threads on 17³, sauron baseline: 80921040 B under the team against 80921024 B, 16 B more. | Yes: the 0 B and no-extra-bytes criterion, however small. | An allocation profile at 4 threads (the 16 B shows only there) and a fix of the step that allocates under the team. Closed once the after-fix run shows the row gone. | Small | Abandoned in S2.3: not a team allocation (UMFPACK `refactor!`). 16 B at 2 threads, none at 4; within 64 B, matched. The issue stays open. |
| #1543 | The first Enzyme gradient of the threaded ghost matrix-free product compiles for 90 to 120 minutes and 8 to 9 GB per policy set (sauron baseline, 4 threads: 5273 s forward, 7205 s reverse). | Only if the team's share is larger than the others'. | Compile one policy at a time to see whether the cost is per policy or shared, measure the typed IR Enzyme differentiates, and try a function barrier or custom rule. The goal is under 10 minutes, or a recorded cause why that is not possible. It may end as a recorded cause. | Large | Not measured after the fixes. The per-branch change merged to main (#1596). S6.5 abandoned. Run time: #1613. |
| #1507 | Reverse through the one-sided corner under `CpuThreaded` is unverified: the child process was killed at 11 GB and again at 14 GB. | Not for the switch: it concerns `CpuThreaded`. Whether the team has the same memory problem is not known. | Find what reaches that memory, run the gradient under 10 GB and compare it with ForwardDiff or a finite difference, pin it in `test/ext/enzyme_relations_corner_reverse.jl`. If the memory is Enzyme's, reduce it to a reproducer for an upstream note. | Medium, may end as an upstream note | S5.3 abandoned; open. The cut drops the serial corner reverse from 7.34 to 5.54 GB; under `CpuThreaded` it still projects to about 11.7 GB. |
| #1492 | The reverse tape of the level-scheduled ILU(0) grows as levels × n, not O(nnz), under both `CpuPolyester` and the team. Correct gradients, memory that runs out on a 3D mesh or a fine 2D one. | Not for the switch: Polyester pays the same cost. | A reverse rule for `ilu0!` and `ldiv!` on the row engine with an O(nnz) tape. A prototype has to decide between a push-form pass over a column mirror and serial accumulation, because the adjoint of a pull-form level can write one entry from two rows of the same level. | Large | In: S6.4. Team reverse at 129² 609 ms and 1289 MB became 36 ms and 60 MB. |
| #1405 | Enzyme reverse through `jacobian!` is wrong under `CpuThreaded` and, on current code, under the team: `_tasks_reverse!` zeroes every non-holder shadow per task, so the cotangent into `values` is lost when a band writes two arrays. | Yes: a wrong gradient breaks "AD correct under the team". | A fix of the holder logic in `_tasks_reverse!` and a test against finite differences under both policies. | Small to medium | In: S5.1. Reverse through `jacobian!` agrees with ForwardDiff under `CpuThreaded` and the team. |
| #1584 | The Enzyme band route misses the arrays of `_ScatterTo` in `_sweep_scatter_for!`: the same lost cotangent through `_written(::Val{:bands}, ::_FillBlock)`. Latent: no `src/` caller passes `CartesianIndices` today. | Not in practice; the fix is cheap enough to do before the switch. | Add the `_written` method for the wrapper's arrays, or refuse `CartesianIndices` by method error, with an AD case in `test/ext/enzyme_policy_cases.jl`. | Small | In: S5.2. A scatter over `CartesianIndices` passes in reverse and forward under both policies. |
| #1346 | A comparison of Enzyme, Zygote and Mooncake on the team. | No. It informs how much rule code the team has to carry. | A report with coverage, agreement with ForwardDiff, speed, bytes, first-gradient compile time and the rule code each backend would need, with a recommendation: Enzyme only, a second backend, or a switch. | Medium | In: S7.1, `docs/notes/internals/ad_backends_team.md`. |

The 1.10 threshold and the 3% threshold at one thread are the criteria of #1395; the issues
above that are timing rows close only when a median ratio of at most 1.10 holds at 2 and 4
threads, or when the row has a measured cause recorded. No timing issue meets the first
condition after the fixes, since the run is one machine and rows remain, so none is closed
by the run. The causes found, and the rows that have none, are in `docs/notes/policy_parity.md`,
"Remaining gaps".

## Order

Shared causes go first, because each closes parts of several issues.

1. The team of one (#1555). It is the most rows, it shares its cause with the assembly
   gap (#1547), and it decides whether the team can stand in for `CpuSerial` at all. The
   serial ILU order of #1546 belongs here because it is the same routing question.
2. Assembly (#1547, then #1548). The slow precompiled instance is the largest single cause
   found and is cheap to remove. The linear band loop is the part that survives a fresh
   compile.
3. AD correctness (#1405, #1584, #1507). Fixed reverse rules for the team sit on the same
   shadow logic as #1405 and #1584, so these come before the rules, not after.
4. Region counts and the launch-cost measurement (#1549, #1550, #1546). Fuse the operators
   that open more than one region, then measure one region's launch and join cost under
   each policy. What the measurement shows decides whether #1549, #1550 and the ILU grain
   are closable here or become an upstream request.
5. AD cost (#1551, #1552, #1553, #1492). Move the shared adjoint kernels into `src/`, give
   the team its fixed rules, then bring the closure route's bytes down. #1553 is
   independent of the rules and can go at any point. #1492 follows the rules because both
   change how a threaded region is differentiated.
6. Independent of the rest: the ghost matrix-free compile (#1543) and the backend
   comparison (#1346).
7. The runs. After 1 to 5 the harness ran again, on the macbook only: sauron was dropped as
   too slow and there was no imac run. The criteria below are checked against those files,
   not against the sauron baseline. Steps 1 to 6 are done except where the table says
   otherwise (#1553, #1543 and #1507 were abandoned in this plan and stay open).

## The paths that run serially everywhere

121 rows at 2 and 4 threads (the same families at both) are serial under the team and
under the other policies: `Δₕ!`, `dirichlet_bc!` (four variants), `symmetrize!`,
`reaction!` and `reaction_density!`, `jacobian! semidiscrete`, `πₕ! matrix`, `fdm_solve!`,
`ldiv! jacobi`, `ldiv! ic`, `ic0!`, and `ilu0!` and `ldiv! ilu0` at 33×33 (sauron baseline).
Their times match across all policies. They are not a team regression: no policy threads
them, and the team is not behind one that does. The baseline note said the team "cannot match
a policy that threads them"; that was wrong and the note now says so. The macbook run after
the fixes lists the same 121 rows at 2 and 4 threads (41 cases).

The switch does not need these paths threaded, because no policy threads them today and
the team leaves them where they are. The criterion "threads everything `CpuThreaded` or
`CpuPolyester` threads" holds without them. Threading them would be new work with its own
0 B and AD requirements per path, so the recommendation of this draft is to keep it out of
the switch and track it separately. That is a recommendation, not a decision.

## Criteria for the switch

These are the conditions of #1395 and #1554, applied to the after-fix run. There is one
machine, the macbook, so a gap may belong to that machine: a second run on Linux is the check
the figures below lack. "After the fixes" under a criterion is what that run shows.

- Time against threaded policies: no path row, short rows included, has a median paired
  ratio above 1.10 against the faster of `CpuThreaded` and `CpuPolyester` at 2 and 4
  threads, and the workloads show none. After the fixes: not met. 52 rows at 2 threads and 38
  at 4 are `:time` gaps (209 at 1 thread, 76 and 125 at baseline), the workloads show none.
- Time against serial: every row at one thread has a median ratio at most 1.03 against
  `CpuSerial`. After the fixes: not met, 101 rows (79 in every run) against 214 at baseline.
  This no longer decides whether `CpuSerial` stays, since it does.
- Bytes: 0 B warm on every path under the team, no bytes added to the serial loops, and no
  AD row that allocates more than the better of the other two policies. The zero-allocation
  guarantees `CpuPolyester` has today (0 B, except 96 B on the coefficient refill, M2 figures
  of `threadteams_policy.md`) are kept. After the fixes: 0 B on every paths row at 1, 2 and 4
  threads; AD has 45 rows over 64 B per thread count, gpena/Bramble.jl#1612 to #1614.
- AD: Enzyme and DifferentiationInterface differentiate the threaded path in forward and
  reverse and agree with ForwardDiff, with no fallback and no refusal, at 1, 2 and 4
  threads, and reverse is no slower and no heavier than Polyester's. After the fixes: correct
  at 1 and 2 threads in every case tested; 31 Enzyme and DI forward rows crash on macOS
  (gpena/Bramble.jl#1611, predates this plan); reverse is slower on 16 and 15 rows.
- Threading: every path `CpuThreaded` or `CpuPolyester` threads is threaded under the team
  with no serial fallback through a generic `::CpuPolicy` method. After the fixes: met; the 121
  serial rows are serial under every policy.
- Precompile workload: it covers 1D to 3D as `BramblePolyesterExt`'s does. When #1395's
  checklist was written it was 2D only. After the fixes: not re-measured here.
- Dependency cost: ThreadTeams as a hard dependency has its load time and image size
  measured. On the M2 (`threadteams_policy.md`) it loaded in 0.091 s with 0 invalidations,
  against Polyester's 0.194 s and 3345; those figures are not sauron's and are measured
  again. After the fixes (macbook): ThreadTeams loads in 0.144 s with 0 invalidations,
  Polyester in 0.198 s with 3280; the team's first call costs 0.398 s against Polyester's 0.044 s.
  After a pause the team burns about as much CPU as Polyester (25 and 23 ms per second asleep
  at 2 threads), not the 0.7 ms of `threadteams_policy.md`.
- Reproducibility: bitwise results and deterministic summation order that tests rely on are
  kept or replaced by a stated tolerance. Under the team, assembly adds terms in colour
  order and serial uses mesh order, so tests that compare the team bitwise with
  `CpuThreaded` have to compare with `CpuSerial` at one thread or use a tolerance.
- Decided: the tests keep `CpuSerial` as the independent reference. The user ruled that
  serial is always a ground truth, so threaded results stay checked against code that is not
  the threaded path run on one thread.

## Deprecation path

Removing `CpuPolyester` from the public API is a breaking change. `CpuSerial` and
`CpuThreaded` stay, with `CpuThreadTeams`. Nothing here fixes the release.

- Open, not decided: the major release `CpuPolyester` is removed in. The alternative to
  removal is keeping the name as a deprecated alias of the team.
- Open, not decided: how the default thread count is chosen, the size of the team or
  `Threads.nthreads()`. `CpuSerial` is the default policy almost everywhere and stays so;
  the team becomes the policy a user picks for threads, and the default threaded one.
- If the criteria hold, the order would be: a release that leaves the policies as they are
  and documents the team as the threaded policy to use; then a release whose
  `CpuPolyester` constructor warns once and forwards to the team; then the major release that
  removes it or keeps the alias, whichever is chosen. The warning text and the number of
  releases in between are not settled.
- ThreadTeams: `CpuThreaded` needs no extra package and stays, so ThreadTeams can stay a weak
  dependency with its extension, or become a hard one with `ext/BrambleThreadTeamsExt.jl`
  moved into `src/`. Which is open. Either way its compat bound has to follow ThreadTeams'
  releases, which are not Bramble's to schedule.

## What users lose

- `BramblePolyesterExt` and `BrambleEnzymePolyesterExt`, with their reverse rules, and
  Polyester itself. Users who relied on Polyester's behaviour directly (spinning workers
  that answer a call within microseconds, about 47 ms of spin after the last call, M2
  figures) get the team's instead: about 0.7 ms of CPU after the last call in that note, but 25 ms
  per second asleep at 2 threads in the v451 macbook run, level with Polyester's 23 ms, and
  a first call after idle of about the same 1.1 ms. The loss is paid back
  elsewhere: no invalidations on loading and no slowdown of Metal's first operation (0.70 s
  against 5.35 s, M2 figures, an upstream effect of Polyester).
- Nothing of `CpuSerial` or `CpuThreaded`: both stay. Bitwise agreement of the team with
  `CpuThreaded` is lost at more than one thread, because the team assembles in colour order.
- Control over an upstream dependency. A limit in ThreadTeams, such as the cost of a region
  or a deadlock, is fixed by its maintainers, and the answer to such a row is an upstream
  request. That is why the criteria above ask for a measured cause on every gap that
  stays.
- The code that goes: the Polyester extensions and the Polyester paths in `src/utils/` and
  `src/assembly/`, once nothing dispatches to them. `CpuThreaded`'s paths stay. The list is
  checked against the tree when the removal is planned.
