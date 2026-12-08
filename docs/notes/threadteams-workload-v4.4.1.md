## CpuThreadTeams workload, second look (#1451)

Verdict: closed

The test files for `CpuThreadTeams` compile far longer than their Polyester twins. The issue
asked whether a fuller workload in `ext/BrambleThreadTeamsExt.jl` would cache what they
compile. I tried the one addition that fits the 2026-11-11 rule: a matrix-free operator with
`dirichlet = :boundary` and its `mul!`, in 2D and 3D, the call Polyester's workload makes and
`test/ext/threadteams_ext.jl` reaches (`_fused_op`, `_unfused_op`). It cuts the compile of
the two files by 3 s in 436 and leaves a warm `assemble!` of the 2D Laplacian under
`CpuThreadTeams` 29% slower. So the extension stays as it is at the branch tip.

### Conditions

| | |
|---|---|
| Date | 2026-12-08 |
| Machine | imac, Apple M4, AC power, load under 2 at each launch |
| Julia | 1.13.4, default `-O`, `--startup-file=no` |
| Base | branch tip `06cbd8f1` (workload in 2D and 3D, #1444) |
| Pool | all four slots held (`BRAMBLE_JULIA_TIMING=1`, `julia_slot.sh hold`), nothing else running; `julia_slot.sh` reported every run clean |
| Compile runs | `--threads=3`, `BRAMBLE_TEST_GROUP=ext`, cold include of the file after `TestUtils` in a fresh process, compile time from `Base.cumulative_compile_time_ns` |
| Assemble runs | `--threads=4`, `timing_laplace.jl` (401 x 401 non-uniform mesh, five array placements, median) |
| Order | before and after alternated, three rounds for the compile, two each for the assemble |
| Depot | a copy of the sources of `~/.julia` (packages, artifacts, registries), then precompiled once untimed. Each build removes only the compiled cache of `BrambleThreadTeamsExt`, so a build figure is the extension's own precompile, not a precompile of every dependency |
| OneDrive | not quit; the preflight passed with it running |

### Figures

Spread is max minus min over three runs. Compile figures are seconds.

| | before | after | change |
|---|---|---|---|
| extension build | 26.0 (spread 0.7) | 32.8 (0.1) | +6.8 |
| compile `threadteams_ext.jl` | 350.2 (1.4) | 346.4 (1.5) | -3.8 |
| compile `zero_allocations_threadteams.jl` | 85.5 (1.1) | 86.2 (0.3) | +0.7 |
| both files | 435.7 | 432.6 | -3.1 |

The drop in `threadteams_ext.jl` clears both spreads (the fastest before run, 349.5, is above
the slowest after run, 347.0), and the second file does not move. The saving repays the
extra build, 31 s over ten runs against 6.8 s. By those two rules alone the change would
stay.

Warm `assemble!` at 401 x 401, microseconds, median over five array placements. Two fresh
builds each, in the order before, after, after, before:

| | before | after |
|---|---|---|
| `CpuThreadTeams` | 400.7, 401.3 | 513.9, 518.4 |
| `CpuPolyester` | 310.9, 310.0 | 309.9, 309.3 |
| matrix-free `mul!`, `CpuThreadTeams` | 60.5, 60.1 | 60.0, 60.1 |

The spread within a build is 5 us or less; the gap between the builds is 113 to 118 us. Both
after builds show it, so it is not noise. It is the effect part 4 found (37% there): a
workload call can leave in the image an instance of the assembly sweep that a user's
`assemble!` of a lone `inner₊(∇ₕ(u), ∇ₕ(v))` reuses and that runs slower than the instance
it would compile itself. Here the added matrix-free call with Dirichlet markers did it.
That breaks the last condition, that a kept change is not slower outside spread, so the
extension is back at the tip.

### Left open

This one call took 3 s out of the 350 s that `threadteams_ext.jl` compiles, a file that
compiles far longer than its Polyester twin. The census in the issue puts most of the gap in `Base` methods specialised on
structs that carry `CpuThreadTeams`, which a workload call does not obviously reach. I did
not test other calls.

One of the six cold runs of `zero_allocations_threadteams.jl` (the first, before side) failed
`v_cycle! 2D` with 80 B instead of 0. The other five passed with the same file on the same
build. It is on the branch tip, not on the candidate, and the final `ext` gate shows whether
it recurs.

Logs: `~/bramble-scratch/v441-logs/s7-phaseB.log` (compile) and `s7-phaseC.log` (assemble).
