# The four CPU policies compared (gpena/Bramble.jl#1293)

Bramble has four CPU execution policies:

- `CpuSerial` runs every loop on one thread.
- `CpuThreaded` uses `Threads.@threads` and `Threads.@spawn`.
- `CpuPolyester` uses `Polyester.@batch` through `BramblePolyesterExt`.
- `CpuThreadTeams`, added in gpena/Bramble.jl#1348, runs `CpuThreaded`'s band bodies on a
  ThreadTeams.jl team through `BrambleThreadTeamsExt`.

This note compares them on Bramble's own paths and on four whole workloads. It covers
results, allocations, speed, automatic differentiation, idle cost and load cost, and it ends
with whether the new policy should replace one of the others. The prototype that came before
the policy is in `threadteams_evaluation.md`.

## Setup

- Machine: Apple M2 (4 performance and 4 efficiency cores), 16 GB, Julia 1.13.4.
- Threads: 4 unless a table says 2.
- Code: the merge of `main` into `threadteams`, a1f72750, for every table except the AD
  matrix. Those cells were measured on the branch before the merge (086a36ca, 224052a1,
  46f327cc), after the fixes that made every case pass under the team.
- Meshes are graded: axis d has nodes t^(1 + d/4) on [0, 1]. Nothing here is on a uniform
  grid.
- Each timing phase ran with no other Julia process on the machine (`julia_slot.sh` timing
  tickets, which also wait for the load average to drop below 2). Three runs per cell, with
  the order of the policies rotated between runs. A cell shows the median of the three, with
  the minimum and maximum in brackets.
- The scripts are `paths.jl`, `workloads.jl`, `load.jl` and `tables.py`, kept outside the
  repository. These are single-machine figures, not tracked baselines: re-measure before
  relying on one.

## Summary

| | `CpuSerial` | `CpuThreaded` | `CpuPolyester` | `CpuThreadTeams` |
|---|---|---|---|---|
| Extra dependency | none | none | Polyester | ThreadTeams |
| Warm allocations per call | 0 B | 1.6 to 104 kB | 0 B, except 96 B on the coefficient refill | 0 B |
| Kernel speed, 4 threads | slow on large meshes | slower than serial on small meshes | reference | median 1.02 to 1.04× Polyester, from 0.37× to 3.4× |
| Enzyme, every mode | yes | yes | yes | yes |
| ForwardDiff | yes | yes | yes | yes |
| CPU after the last call | none | about 0.1 ms | about 47 ms of spinning | about 0.7 ms |
| Invalidations on loading | – | – | 3345 | 0 |
| First Metal broadcast | 0.70 s | 0.70 s | 5.35 s | 0.70 s |

## Results and warm allocations

Each path ran once per policy and was compared with `CpuSerial`: "bitwise" means the same
bits, "ok" means within a relative error of 1e-12 (the reductions and the assembled values
sum in a different order). Bytes are the median of 11 warm calls after 3 warm-ups. The last
column counts the team regions one call opens, from a counting `_team_chunks!` (measured on
086a36ca), so a nonzero count shows the call really ran on the team.

The ghost row ran only under the serial and threaded policies here. The ghost paths under
the team are in `test/ext/zero_allocations_threadteams.jl`, where every ghost case is 0 B
whether a direct call or a closure compiles it first.

| Path | Mesh | serial | threaded | polyester | team | team regions per call |
|---|---|---|---|---|---|---|
| `D₋ₓ!` | 2D 65² | bitwise, 0 B | bitwise, 1584 B | bitwise, 0 B | bitwise, 0 B | 1 |
| `D₋ₓ!` | 2D 513² | bitwise, 0 B | bitwise, 1584 B | bitwise, 0 B | bitwise, 0 B | 1 |
| `D₋ₓ!` | 3D 17³ | bitwise, 0 B | bitwise, 1584 B | bitwise, 0 B | bitwise, 0 B | 1 |
| `D₋ₓ!` | 3D 65³ | bitwise, 0 B | bitwise, 1584 B | bitwise, 0 B | bitwise, 0 B | 1 |
| `Mcₓ!` | 2D 65² | bitwise, 0 B | bitwise, 1568 B | bitwise, 0 B | bitwise, 0 B | 1 |
| `Mcₓ!` | 2D 513² | bitwise, 0 B | bitwise, 1568 B | bitwise, 0 B | bitwise, 0 B | 1 |
| `Mcₓ!` | 3D 17³ | bitwise, 0 B | bitwise, 1584 B | bitwise, 0 B | bitwise, 0 B | 1 |
| `Mcₓ!` | 3D 65³ | bitwise, 0 B | bitwise, 1584 B | bitwise, 0 B | bitwise, 0 B | 1 |
| `∇cₕ!` | 2D 65² | bitwise, 0 B | bitwise, 3168 B | bitwise, 0 B | bitwise, 0 B | 2 |
| `∇cₕ!` | 2D 513² | bitwise, 0 B | bitwise, 3168 B | bitwise, 0 B | bitwise, 0 B | 2 |
| `∇cₕ!` | 3D 17³ | bitwise, 0 B | bitwise, 4752 B | bitwise, 0 B | bitwise, 0 B | 3 |
| `∇cₕ!` | 3D 65³ | bitwise, 0 B | bitwise, 4752 B | bitwise, 0 B | bitwise, 0 B | 3 |
| `divₕ!` | 2D 65² | bitwise, 0 B | bitwise, 3232 B | bitwise, 0 B | bitwise, 0 B | 2 |
| `divₕ!` | 2D 513² | bitwise, 0 B | bitwise, 3232 B | bitwise, 0 B | bitwise, 0 B | 2 |
| `divₕ!` | 3D 17³ | bitwise, 0 B | bitwise, 4896 B | bitwise, 0 B | bitwise, 0 B | 3 |
| `divₕ!` | 3D 65³ | bitwise, 0 B | bitwise, 4896 B | bitwise, 0 B | bitwise, 0 B | 3 |
| `v .= 2u + u*u` | 2D 65² | bitwise, 0 B | bitwise, 1664 B | bitwise, 0 B | bitwise, 0 B | 1 |
| `v .= 2u + u*u` | 2D 513² | bitwise, 0 B | bitwise, 1664 B | bitwise, 0 B | bitwise, 0 B | 1 |
| `v .= 2u + u*u` | 3D 17³ | bitwise, 0 B | bitwise, 1664 B | bitwise, 0 B | bitwise, 0 B | 1 |
| `v .= 2u + u*u` | 3D 65³ | bitwise, 0 B | bitwise, 1664 B | bitwise, 0 B | bitwise, 0 B | 1 |
| `innerₕ(u, w)` | 2D 65² | bitwise, 0 B | bitwise, 1712 B | bitwise, 0 B | bitwise, 0 B | 1 |
| `innerₕ(u, w)` | 2D 513² | bitwise, 0 B | ok, 1712 B | ok, 0 B | ok, 0 B | 1 |
| `innerₕ(u, w)` | 3D 17³ | bitwise, 0 B | ok, 1744 B | ok, 0 B | ok, 0 B | 1 |
| `innerₕ(u, w)` | 3D 65³ | bitwise, 0 B | ok, 1744 B | ok, 0 B | ok, 0 B | 1 |
| `normₕ(u)` | 2D 65² | bitwise, 0 B | bitwise, 1712 B | bitwise, 0 B | bitwise, 0 B | 1 |
| `normₕ(u)` | 2D 513² | bitwise, 0 B | ok, 1712 B | ok, 0 B | ok, 0 B | 1 |
| `normₕ(u)` | 3D 17³ | bitwise, 0 B | bitwise, 1744 B | bitwise, 0 B | bitwise, 0 B | 1 |
| `normₕ(u)` | 3D 65³ | bitwise, 0 B | ok, 1744 B | ok, 0 B | ok, 0 B | 1 |
| `Rₕ!(u, closure)` | 2D 65² | bitwise, 0 B | bitwise, 1584 B | bitwise, 0 B | bitwise, 0 B | 1 |
| `Rₕ!(u, closure)` | 2D 513² | bitwise, 0 B | bitwise, 1584 B | bitwise, 0 B | bitwise, 0 B | 1 |
| `Rₕ!(u, closure)` | 3D 17³ | bitwise, 0 B | bitwise, 1600 B | bitwise, 0 B | bitwise, 0 B | 1 |
| `Rₕ!(u, closure)` | 3D 65³ | bitwise, 0 B | bitwise, 1600 B | bitwise, 0 B | bitwise, 0 B | 1 |
| `assemble! linear` | 2D 65² | bitwise, 0 B | bitwise, 1648 B | bitwise, 0 B | bitwise, 0 B | 1 |
| `assemble! linear` | 2D 513² | bitwise, 0 B | bitwise, 1648 B | bitwise, 0 B | bitwise, 0 B | 1 |
| `assemble! linear` | 3D 17³ | bitwise, 0 B | bitwise, 1664 B | bitwise, 0 B | bitwise, 0 B | 1 |
| `assemble! linear` | 3D 65³ | bitwise, 0 B | bitwise, 1664 B | bitwise, 0 B | bitwise, 0 B | 1 |
| `assemble! bilinear` | 2D 65² | bitwise, 0 B | ok, 8368 B | ok, 0 B | ok, 0 B | 5 |
| `assemble! bilinear` | 2D 513² | bitwise, 0 B | ok, 8368 B | ok, 0 B | ok, 0 B | 5 |
| `assemble! bilinear` | 3D 17³ | bitwise, 0 B | ok, 11840 B | ok, 0 B | ok, 0 B | 7 |
| `assemble! bilinear` | 3D 65³ | bitwise, 0 B | ok, 11840 B | ok, 0 B | ok, 0 B | 7 |
| `jacobian!` | 2D 65² | bitwise, 0 B | ok, 13184 B | ok, 0 B | ok, 0 B | 8 |
| `jacobian!` | 2D 513² | bitwise, 0 B | ok, 13184 B | ok, 0 B | ok, 0 B | 8 |
| `jacobian!` | 3D 17³ | bitwise, 0 B | ok, 16640 B | ok, 0 B | ok, 0 B | 10 |
| `jacobian!` | 3D 65³ | bitwise, 0 B | ok, 16640 B | ok, 0 B | ok, 0 B | 10 |
| `mul! matrix-free` | 2D 65² | bitwise, 0 B | bitwise, 1600 B | bitwise, 0 B | bitwise, 0 B | 1 |
| `mul! matrix-free` | 2D 513² | bitwise, 0 B | bitwise, 1600 B | bitwise, 0 B | bitwise, 0 B | 1 |
| `mul! matrix-free` | 3D 17³ | bitwise, 0 B | bitwise, 1632 B | bitwise, 0 B | bitwise, 0 B | 1 |
| `mul! matrix-free` | 3D 65³ | bitwise, 0 B | bitwise, 1632 B | bitwise, 0 B | bitwise, 0 B | 1 |
| `mul! kronecker` | 2D 65² | bitwise, 0 B | bitwise, 1952 B | bitwise, 0 B | bitwise, 0 B | 1 |
| `mul! kronecker` | 2D 513² | bitwise, 0 B | bitwise, 1952 B | bitwise, 0 B | bitwise, 0 B | 1 |
| `mul! kronecker` | 3D 17³ | bitwise, 0 B | bitwise, 2240 B | bitwise, 0 B | bitwise, 0 B | 1 |
| `mul! kronecker` | 3D 65³ | bitwise, 0 B | bitwise, 2240 B | bitwise, 0 B | bitwise, 0 B | 1 |
| `explicit rhs` | 2D 65² | bitwise, 0 B | ok, 1648 B | ok, 0 B | ok, 0 B | 2 |
| `explicit rhs` | 2D 513² | bitwise, 0 B | ok, 1648 B | ok, 0 B | ok, 0 B | 2 |
| `explicit rhs` | 3D 17³ | bitwise, 0 B | ok, 1664 B | ok, 0 B | ok, 0 B | 2 |
| `explicit rhs` | 3D 65³ | bitwise, 0 B | ok, 1664 B | ok, 0 B | ok, 0 B | 2 |
| `rhs, coefficient refill` | 2D 65² | bitwise, 0 B | ok, 9968 B | ok, 96 B | ok, 0 B | 6 |
| `rhs, coefficient refill` | 2D 513² | bitwise, 0 B | ok, 9968 B | ok, 96 B | ok, 0 B | 6 |
| `rhs, coefficient refill` | 3D 17³ | bitwise, 0 B | ok, 13456 B | ok, 96 B | ok, 0 B | 8 |
| `rhs, coefficient refill` | 3D 65³ | bitwise, 0 B | ok, 13456 B | ok, 96 B | ok, 0 B | 8 |
| `v_cycle!` | 2D 65² | bitwise, 0 B | ok, 41440 B | ok, 0 B | ok, 0 B | 26 |
| `v_cycle!` | 2D 513² | bitwise, 0 B | ok, 103600 B | ok, 0 B | ok, 0 B | 65 |
| `v_cycle!` | 3D 17³ | bitwise, 0 B | ok, 22624 B | ok, 0 B | ok, 0 B | 14 |
| `v_cycle!` | 3D 65³ | bitwise, 0 B | ok, 67872 B | ok, 0 B | ok, 0 B | 42 |
| `ghost update + difference` | 2D 65² | bitwise, 0 B | bitwise, 3280 B | not run | not run | 2 |

`CpuThreaded` allocates on every call: `Threads.@threads` boxes its closure and spawns tasks.
That is 1.6 kB for a stencil and up to 104 kB for a V-cycle, which opens one region per level
and sweep. `CpuPolyester` allocates 96 B on the coefficient refill only (gpena/Bramble.jl#1351).
The team allocates nothing on any path.

## A stray 80 B, once per process (gpena/Bramble.jl#1651)

The team's allocation test now and then read 80 B on a warm call. The bytes come from
Julia's runtime, which builds the main thread's work queue the first time a task is queued
on that thread. ThreadTeams 2.0.1 calls `yield()` from `wait_idle` (`pool.jl`, line 1007)
after every 1024 spins of the caller waiting for a worker, so the first team call that waits
that long pays for the queue, whichever call that is. The cost comes once per process, and
later calls don't pay it again.

`internals/threadteams_first_yield.jl` shows it. Without an argument it loads no package:

```bash
julia --startup-file=no --threads=2 docs/notes/internals/threadteams_first_yield.jl
```

The first `yield()` of the main thread allocates 80 B and the second nothing
(`YIELD first=80 second=0`). Printing through a pipe queues a task too, so the script
measures before it prints. Worker threads build their queue when they start: a first sticky
task on threads 2 to 5 cost no extra bytes.

With a number of seconds the script runs ThreadTeams alone, the loop of the issue, with every
warm region under `Profile.Allocs`:

```bash
julia --startup-file=no --project=test --threads=2 \
    docs/notes/internals/threadteams_first_yield.jl 300
```

On the imac (M4, 16 GB, Julia 1.13.5) a 300 s run found 1 stray in 2,095 region types. It was
made of three objects, 80 B together:

| Object | Size |
|---|---:|
| `IntrusiveLinkedList{Task}` | 32 B |
| `SpinLock` | 16 B |
| `IntrusiveLinkedListSynchronized{Task}` | 32 B |

All three were allocated in `workqueue_for`, reached from `wait_idle` through `yield()` and
`enq_work`. The control, the same run with `warm` as a second argument so that the main
thread yields once before the first region, found no stray in 2,090 types. An earlier guess,
that a worker going to sleep and waking caused the bytes, was wrong: 12,000 regions with the
caller spinning 0 to 2 ms before each one allocated nothing.

The allocation test (`test/ext/zero_allocations_threadteams.jl`) warms the queue with one
`yield()` before it measures. Nothing in `src/` changes. A `yield()` in the extension's
`__init__` would hide a runtime cost from every user to make a test simpler.

This does not explain every stray. Two readings of 112 B in the `ext` test group came before
the `yield()` was added: 80 B would be this queue, the other 32 B are unaccounted for. On
2026-12-30, with the `yield()` in place, one `ext` run on the macbook read 112 B on
`curl̽ₕ! 3D` and 288 B on `semidiscrete residual, hidden face in time 2D`, in the direct order.
The next run read 0 B on both, and so did three passes over all 291 cases with
`Profile.Allocs` recording, two of them in the full group. The source is unknown. The test
still measures once, so a stray fails it.

The bytes of every case of the allocation table, per policy and compile order, are in
`benchmark/results/zero_allocation_orders_imac-macos_2t.toml` and
`benchmark/results/zero_allocation_orders_imac-macos_4t.toml`.
There each case runs in a process of its own. Of the 291 cases, only the two CHOLMOD solves
allocate under the team, 3792 B in either order at both thread counts (gpena/Bramble.jl#1671).

## Speed of single calls

BenchmarkTools minimum per call, in µs, at 4 threads. "team / polyester" divides the two
medians. The last column divides team/threaded in a process that loaded ThreadTeams by
poly/threaded in a process that loaded Polyester, so each policy is compared with a
`CpuThreaded` control from its own process. Where the two ratio columns agree, the gap is
real and not a matter of which process ran.

| Path | Mesh | serial | threaded | polyester | team | team / polyester | same-process (team/thr) / (poly/thr) |
|---|---|---:|---:|---:|---:|---:|---:|
| `D₋ₓ!` | 2D 65² | 0.758 (0.758–0.795) | 6.71 (6.54–7.62) | 0.407 (0.406–0.412) | 0.403 (0.395–0.404) | 0.99 | 0.88 |
| `D₋ₓ!` | 2D 513² | 203 (200–203) | 63.0 (58.1–64.2) | 53.4 (53.4–54.5) | 53.7 (53.7–53.8) | 1.01 | 0.97 |
| `D₋ₓ!` | 3D 17³ | 1.03 (0.997–1.14) | 6.92 (6.79–6.96) | 0.446 (0.44–0.457) | 0.458 (0.451–0.468) | 1.03 | 1.03 |
| `D₋ₓ!` | 3D 65³ | 190 (190–190) | 61.3 (60.2–61.4) | 51.3 (50.7–54.2) | 52.3 (52.0–52.5) | 1.02 | 1.08 |
| `Mcₓ!` | 2D 65² | 0.861 (0.839–0.873) | 7.04 (6.58–7.50) | 0.398 (0.396–0.4) | 0.4 (0.398–0.406) | 1.00 | 1.04 |
| `Mcₓ!` | 2D 513² | 95.2 (94.8–95.3) | 52.5 (52.4–52.6) | 35.2 (34.9–37.0) | 36.8 (34.5–38.2) | 1.04 | 1.00 |
| `Mcₓ!` | 3D 17³ | 1.61 (1.60–1.61) | 8.79 (7.00–15.6) | 0.683 (0.681–0.687) | 0.599 (0.593–0.601) | 0.88 | 1.01 |
| `Mcₓ!` | 3D 65³ | 287 (287–290) | 67.3 (67.1–69.2) | 59.1 (59.0–61.2) | 59.0 (58.7–59.6) | 1.00 | 0.99 |
| `∇cₕ!` | 2D 65² | 1.92 (1.90–2.00) | 43.7 (41.0–48.4) | 0.953 (0.931–0.958) | 0.932 (0.914–0.937) | 0.98 | 0.98 |
| `∇cₕ!` | 2D 513² | 761 (755–761) | 257 (252–259) | 221 (219–221) | 221 (217–222) | 1.00 | 0.98 |
| `∇cₕ!` | 3D 17³ | 3.86 (3.84–3.94) | 94.3 (80.6–104) | 1.76 (1.75–1.78) | 1.77 (1.74–1.80) | 1.01 | 1.11 |
| `∇cₕ!` | 3D 65³ | 517 (515–518) | 225 (223–227) | 126 (120–127) | 120 (76.3–125) | 0.95 | 1.00 |
| `divₕ!` | 2D 65² | 2.08 (2.07–2.08) | 42.7 (42.6–45.6) | 1.40 (1.39–1.40) | 2.22 (2.20–2.22) | 1.59 | 1.70 |
| `divₕ!` | 2D 513² | 211 (192–243) | 172 (152–218) | 72.4 (72.2–72.7) | 102 (74.1–103) | 1.41 | 1.66 |
| `divₕ!` | 3D 17³ | 4.22 (4.20–4.30) | 82.0 (70.5–97.5) | 2.32 (2.31–2.34) | 3.34 (3.34–3.35) | 1.44 | 1.17 |
| `divₕ!` | 3D 65³ | 253 (253–254) | 172 (167–174) | 90.2 (89.9–90.3) | 309 (95.2–311) | 3.43 | 1.65 |
| `v .= 2u + u*u` | 2D 65² | 0.668 (0.662–0.695) | 7.71 (6.67–7.75) | 0.428 (0.426–0.428) | 0.426 (0.423–0.427) | 1.00 | 1.14 |
| `v .= 2u + u*u` | 2D 513² | 48.9 (48.9–50.2) | 39.9 (38.2–42.7) | 20.9 (17.5–26.5) | 23.6 (22.8–25.2) | 1.13 | 1.17 |
| `v .= 2u + u*u` | 3D 17³ | 0.769 (0.769–0.779) | 7.08 (6.79–7.29) | 0.408 (0.406–0.414) | 0.409 (0.407–0.422) | 1.00 | 0.97 |
| `v .= 2u + u*u` | 3D 65³ | 52.3 (51.2–52.4) | 43.1 (42.8–45.6) | 18.2 (16.8–22.9) | 21.2 (21.2–25.9) | 1.17 | 1.18 |
| `innerₕ(u, w)` | 2D 65² | 0.717 (0.716–0.719) | 7.96 (7.62–8.79) | 0.486 (0.484–0.49) | 0.497 (0.494–0.508) | 1.02 | 0.86 |
| `innerₕ(u, w)` | 2D 513² | 70.6 (70.6–70.8) | 45.4 (44.7–45.5) | 22.8 (22.8–23.0) | 21.9 (21.8–24.4) | 0.96 | 1.01 |
| `innerₕ(u, w)` | 3D 17³ | 0.917 (0.915–0.925) | 16.9 (16.5–17.3) | 0.605 (0.588–0.608) | 0.549 (0.545–0.557) | 0.91 | 0.69 |
| `innerₕ(u, w)` | 3D 65³ | 74.1 (74.1–76.0) | 42.0 (41.1–42.2) | 21.0 (20.9–21.0) | 20.8 (20.8–21.1) | 0.99 | 1.00 |
| `normₕ(u)` | 2D 65² | 0.479 (0.479–0.491) | 9.58 (7.54–15.0) | 0.497 (0.496–0.512) | 0.502 (0.498–0.517) | 1.01 | 1.57 |
| `normₕ(u)` | 2D 513² | 36.9 (36.9–37.9) | 39.5 (39.2–39.8) | 20.2 (20.1–20.6) | 21.2 (20.5–21.2) | 1.05 | 1.04 |
| `normₕ(u)` | 3D 17³ | 0.777 (0.777–0.796) | 9.04 (8.42–17.0) | 0.589 (0.585–0.611) | 0.557 (0.551–0.563) | 0.95 | 0.99 |
| `normₕ(u)` | 3D 65³ | 39.1 (39.1–39.1) | 37.3 (37.2–37.4) | 18.8 (18.7–19.1) | 19.4 (19.2–19.5) | 1.04 | 1.01 |
| `Rₕ!(u, closure)` | 2D 65² | 4.99 (4.99–4.99) | 17.2 (17.0–17.2) | 1.72 (1.60–1.75) | 1.68 (1.67–1.72) | 0.97 | 0.98 |
| `Rₕ!(u, closure)` | 2D 513² | 311 (310–313) | 112 (112–112) | 93.7 (93.5–93.7) | 101 (93.8–101) | 1.08 | 1.08 |
| `Rₕ!(u, closure)` | 3D 17³ | 7.39 (7.36–7.39) | 18.7 (17.8–19.8) | 2.27 (2.26–2.27) | 2.42 (2.42–2.43) | 1.07 | 1.07 |
| `Rₕ!(u, closure)` | 3D 65³ | 404 (404–404) | 139 (137–140) | 113 (111–116) | 128 (128–129) | 1.14 | 1.15 |
| `assemble! linear` | 2D 65² | 2.77 (2.75–2.77) | 14.2 (8.96–17.7) | 2.48 (2.46–2.49) | 2.26 (2.18–2.27) | 0.91 | 0.76 |
| `assemble! linear` | 2D 513² | 176 (172–179) | 76.2 (75.9–76.8) | 62.0 (60.5–64.9) | 59.3 (54.4–59.3) | 0.96 | 0.96 |
| `assemble! linear` | 3D 17³ | 6.82 (6.82–6.83) | 19.8 (18.0–20.4) | 2.43 (2.25–2.59) | 2.99 (2.96–2.99) | 1.23 | 1.17 |
| `assemble! linear` | 3D 65³ | 385 (381–385) | 156 (154–159) | 101 (97.1–101) | 147 (146–154) | 1.46 | 1.50 |
| `assemble! bilinear` | 2D 65² | 28.4 (28.3–28.5) | 164 (162–166) | 12.1 (12.1–12.1) | 15.7 (15.7–16.0) | 1.30 | 1.30 |
| `assemble! bilinear` | 2D 513² | 1761 (1757–1812) | 1109 (1099–1110) | 744 (737–746) | 1000 (977–1008) | 1.34 | 1.35 |
| `assemble! bilinear` | 3D 17³ | 61.5 (61.5–61.6) | 251 (238–279) | 23.8 (23.8–23.9) | 31.2 (31.2–31.3) | 1.31 | 1.35 |
| `assemble! bilinear` | 3D 65³ | 3189 (3172–3190) | 1933 (1925–1948) | 1627 (1600–1643) | 1802 (1775–1836) | 1.11 | 1.10 |
| `jacobian!` | 2D 65² | 51.7 (51.7–51.8) | 344 (288–357) | 34.7 (34.6–34.8) | 41.2 (41.0–41.2) | 1.19 | 1.08 |
| `jacobian!` | 2D 513² | 3277 (3273–3295) | 2406 (2383–2408) | 2156 (2150–2174) | 2715 (2644–2952) | 1.26 | 1.27 |
| `jacobian!` | 3D 17³ | 92.5 (92.5–92.6) | 451 (384–455) | 68.5 (68.2–68.5) | 60.3 (60.2–60.5) | 0.88 | 0.91 |
| `jacobian!` | 3D 65³ | 5062 (5015–5136) | 3996 (3978–4018) | 3860 (3805–3894) | 3694 (3692–3930) | 0.96 | 0.95 |
| `mul! matrix-free` | 2D 65² | 16.8 (16.8–17.5) | 7.49 (7.39–7.61) | 7.50 (7.50–7.50) | 6.28 (6.28–6.30) | 0.84 | 0.85 |
| `mul! matrix-free` | 2D 513² | 698 (686–994) | 223 (222–311) | 717 (716–731) | 266 (266–266) | 0.37 | 0.29 |
| `mul! matrix-free` | 3D 17³ | 78.9 (78.8–78.9) | 32.1 (31.9–32.3) | 24.9 (24.9–25.0) | 31.2 (31.0–31.3) | 1.25 | 1.25 |
| `mul! matrix-free` | 3D 65³ | 2893 (2889–2895) | 941 (919–943) | 805 (800–805) | 688 (685–692) | 0.85 | 1.01 |
| `mul! kronecker` | 2D 65² | 5.51 (5.50–5.53) | 19.4 (16.2–20.2) | 1.88 (1.84–1.88) | 1.98 (1.96–1.99) | 1.06 | 1.16 |
| `mul! kronecker` | 2D 513² | 344 (341–678) | 123 (121–204) | 193 (101–196) | 125 (103–126) | 0.65 | 0.89 |
| `mul! kronecker` | 3D 17³ | 15.1 (14.7–15.2) | 20.5 (18.7–21.1) | 4.44 (4.29–4.50) | 4.73 (4.73–4.77) | 1.07 | 0.96 |
| `mul! kronecker` | 3D 65³ | 597 (586–624) | 194 (190–201) | 270 (269–272) | 196 (175–196) | 0.73 | 0.95 |
| `explicit rhs` | 2D 65² | 18.6 (18.6–18.9) | 38.2 (27.7–38.6) | 8.04 (7.93–8.08) | 8.01 (8.01–8.08) | 1.00 | 0.99 |
| `explicit rhs` | 2D 513² | 1791 (1788–1794) | 1170 (1167–1232) | 732 (732–732) | 744 (739–744) | 1.02 | 0.87 |
| `explicit rhs` | 3D 17³ | 29.5 (29.4–29.6) | 47.9 (47.6–51.0) | 11.3 (11.2–11.3) | 12.7 (12.5–12.8) | 1.13 | 1.08 |
| `explicit rhs` | 3D 65³ | 2294 (1910–2295) | 2111 (2104–2112) | 1012 (1005–1017) | 1066 (1065–1070) | 1.05 | 1.05 |
| `rhs, coefficient refill` | 2D 65² | 60.5 (60.5–60.9) | 281 (245–282) | 49.4 (49.4–49.5) | 56.1 (56.0–56.2) | 1.14 | 1.05 |
| `rhs, coefficient refill` | 2D 513² | 3769 (3736–3780) | 3544 (3478–3779) | 3271 (3266–3271) | 3202 (3199–3247) | 0.98 | 1.07 |
| `rhs, coefficient refill` | 3D 17³ | 121 (121–121) | 413 (350–419) | 85.0 (84.8–85.2) | 95.0 (93.7–95.1) | 1.12 | 1.36 |
| `rhs, coefficient refill` | 3D 65³ | 6690 (6162–6990) | 5463 (5332–5603) | 4696 (4678–4742) | 5583 (5034–5587) | 1.19 | 1.10 |
| `v_cycle!` | 2D 65² | 264 (264–267) | 622 (620–625) | 171 (170–171) | 156 (155–156) | 0.91 | 0.78 |
| `v_cycle!` | 2D 513² | 12148 (10839–13315) | 7071 (6583–7666) | 7120 (6932–7721) | 5494 (5187–5856) | 0.77 | 0.74 |
| `v_cycle!` | 3D 17³ | 854 (853–854) | 636 (630–645) | 382 (380–382) | 444 (443–445) | 1.16 | 1.16 |
| `v_cycle!` | 3D 65³ | 27195 (25125–29542) | 11766 (10974–12463) | 11792 (11033–12126) | 14609 (10308–15267) | 1.24 | 1.25 |
| `ghost update + difference` | 2D 65² | 1.46 (1.41–1.47) | 40.1 (25.6–44.2) | 0.736 (0.731–0.742) | 0.855 (0.844–0.86) | 1.16 | 1.26 |
| `ghost update + difference` | 2D 513² | 132 (55.8–208) | 72.9 (68.4–76.5) | 55.5 (24.2–55.5) | 26.8 (22.1–28.8) | 0.48 | 0.55 |
| `mul! ghost matrix-free` | 2D 65² | 39.3 (39.1–39.4) | 18.9 (18.9–18.9) | 13.8 (13.7–13.9) | 17.9 (17.9–17.9) | 1.30 | 1.30 |
| `mul! ghost matrix-free` | 2D 513² | 3251 (3228–4020) | 1505 (1497–1943) | 1256 (1246–1269) | 1501 (1499–1502) | 1.19 | 1.18 |

Across all 68 rows the median of team / polyester is 1.04 for the 37 short rows (under 50 µs
under Polyester) and 1.02 for the 31 long ones. Short rows move by 8 to 19% between rebuilds
of the same code, so only gaps that both ratio columns show are worth reading:

- The team is slower on `divₕ!` (1.4 to 3.4×), on `assemble!` of a bilinear form (1.1 to
  1.35×) and of a linear form in 3D (1.2 to 1.5×), on `Rₕ!` in 3D (1.1×), on the 3D
  V-cycle (1.16 to 1.24×), and on the ghost matrix-free product (1.2 to 1.3×).
- The team is faster on the large Kronecker product (0.65 to 0.73×), the 2D V-cycle
  (0.77 to 0.91×), the large ghost update (0.48×) and the matrix-free product on the 2D 513²
  mesh (0.37×). That last figure comes from Polyester being slow there: 717 µs against
  `CpuThreaded`'s 223 µs.
- `CpuThreaded` pays 6 to 40 µs per call to spawn its tasks, so on the small meshes it is
  slower than `CpuSerial`. It catches up only on the large ones.

## Whole workloads

The workloads, on graded meshes:

- `implicit`: backward Euler for u_t = div(κ ∇u) + f with κ = 1 + |x|². A = M + Δt K is
  built once as a multigrid hierarchy. Each step does a matrix-free mass product, an element
  broadcast and 3 V-cycles.
- `newton`: −Δu + α(u) u = g with α(u) = 3 + 1/(1 + u²) and Dirichlet conditions. Five
  Newton steps, each an element broadcast, `assemble!`, `jacobian!` and a sparse direct
  solve.
- `explicit`: u_t = div(c(u) ∇u) + 1, with c refilled from u at every call, run through
  Tsit5 at a fixed step with M⁻¹ applied to the semidiscrete right-hand side.

"wall s" is one whole run, "MB" what it allocated, and "threaded part" the share of the wall
time spent inside Bramble's threaded calls.

| Workload | Mesh | Threads | Policy | wall s | MB | GC s | threaded part |
|---|---|---:|---|---:|---:|---:|---:|
| implicit | 2D 513^2 | 4 | serial | 3.03 (2.72–3.63) | 0 | 0 | 100% |
| implicit | 2D 513^2 | 4 | threaded | 0.946 (0.882–1.24) | 6.39 | 0 | 100% |
| implicit | 2D 513^2 | 4 | polyester | 0.984 (0.981–0.984) | 0 | 0 | 100% |
| implicit | 2D 513^2 | 4 | team | 0.675 (0.648–1.25) | 0 | 0 | 100% |
| implicit | 3D 65^3 | 4 | serial | 5.33 (4.59–5.34) | 0 | 0 | 100% |
| implicit | 3D 65^3 | 4 | threaded | 1.83 (1.75–1.88) | 4.23 | 0 | 100% |
| implicit | 3D 65^3 | 4 | polyester | 1.46 (1.46–1.68) | 0 | 0 | 100% |
| implicit | 3D 65^3 | 4 | team | 1.71 (1.70–1.74) | 0 | 0 | 100% |
| newton | 2D 257^2 | 4 | serial | 0.5 (0.497–0.502) | 526 | 0.0022 | 2% |
| newton | 2D 257^2 | 4 | threaded | 0.499 (0.498–0.501) | 526 | 0.00246 | 2% |
| newton | 2D 257^2 | 4 | polyester | 0.504 (0.502–0.513) | 526 | 0.00337 | 1% |
| newton | 2D 257^2 | 4 | team | 0.501 (0.498–0.502) | 530 | 0.00303 | 1% |
| newton | 3D 33^3 | 4 | serial | 3.54 (3.53–3.55) | 1948 | 0.00448 | 0% |
| newton | 3D 33^3 | 4 | threaded | 3.58 (3.57–3.60) | 1948 | 0.00469 | 0% |
| newton | 3D 33^3 | 4 | polyester | 3.59 (3.57–3.61) | 1931 | 0.00507 | 0% |
| newton | 3D 33^3 | 4 | team | 3.61 (3.57–3.61) | 1922 | 0.00617 | 0% |
| explicit | 2D 129^2 | 4 | serial | 0.523 (0.519–0.524) | 2.07 | 0 | 39% |
| explicit | 2D 129^2 | 4 | threaded | 1.01 (0.875–1.02) | 14.0 | 0 | 68% |
| explicit | 2D 129^2 | 4 | polyester | 0.475 (0.474–0.476) | 2.19 | 0 | 29% |
| explicit | 2D 129^2 | 4 | team | 0.531 (0.523–0.559) | 2.07 | 0 | 37% |
| explicit | 3D 25^3 | 4 | serial | 0.646 (0.638–0.651) | 1.84 | 0 | 51% |
| explicit | 3D 25^3 | 4 | threaded | 1.22 (1.08–1.26) | 18.0 | 0 | 74% |
| explicit | 3D 25^3 | 4 | polyester | 0.517 (0.514–0.517) | 1.96 | 0 | 36% |
| explicit | 3D 25^3 | 4 | team | 0.581 (0.566–0.592) | 1.84 | 0 | 44% |
| implicit | 2D 513^2 | 2 | serial | 2.73 (2.57–3.61) | 0 | 0 | 100% |
| implicit | 2D 513^2 | 2 | threaded | 1.41 (1.25–1.42) | 3.57 | 0 | 100% |
| implicit | 2D 513^2 | 2 | polyester | 1.61 (1.54–1.68) | 0 | 0 | 100% |
| implicit | 2D 513^2 | 2 | team | 1.10 (1.07–1.10) | 0 | 0 | 100% |
| implicit | 3D 65^3 | 2 | serial | 5.28 (4.59–5.31) | 0 | 0 | 100% |
| implicit | 3D 65^3 | 2 | threaded | 2.69 (2.66–2.97) | 2.38 | 0 | 100% |
| implicit | 3D 65^3 | 2 | polyester | 2.35 (2.32–2.37) | 0 | 0 | 100% |
| implicit | 3D 65^3 | 2 | team | 2.67 (2.59–2.95) | 0 | 0 | 100% |
| newton | 2D 257^2 | 2 | serial | 0.496 (0.495–0.499) | 530 | 0.00283 | 2% |
| newton | 2D 257^2 | 2 | threaded | 0.499 (0.497–0.5) | 526 | 0.00238 | 2% |
| newton | 2D 257^2 | 2 | polyester | 0.501 (0.496–0.501) | 526 | 0.00406 | 1% |
| newton | 2D 257^2 | 2 | team | 0.497 (0.496–0.508) | 530 | 0.00275 | 2% |
| newton | 3D 33^3 | 2 | serial | 3.52 (3.51–3.52) | 1948 | 0.00425 | 0% |
| newton | 3D 33^3 | 2 | threaded | 3.56 (3.55–3.58) | 1948 | 0.00427 | 0% |
| newton | 3D 33^3 | 2 | polyester | 3.56 (3.56–3.66) | 1931 | 0.00473 | 0% |
| newton | 3D 33^3 | 2 | team | 3.55 (3.54–3.56) | 1948 | 0.00591 | 0% |
| explicit | 2D 129^2 | 2 | serial | 0.52 (0.519–0.529) | 2.07 | 0 | 39% |
| explicit | 2D 129^2 | 2 | threaded | 0.644 (0.644–0.645) | 8.85 | 0 | 50% |
| explicit | 2D 129^2 | 2 | polyester | 0.491 (0.483–0.491) | 2.19 | 0 | 34% |
| explicit | 2D 129^2 | 2 | team | 0.528 (0.526–0.529) | 2.07 | 0 | 39% |
| explicit | 3D 25^3 | 2 | serial | 0.64 (0.639–0.64) | 1.84 | 0 | 51% |
| explicit | 3D 25^3 | 2 | threaded | 0.763 (0.759–0.764) | 11.1 | 0 | 59% |
| explicit | 3D 25^3 | 2 | polyester | 0.54 (0.539–0.54) | 1.96 | 0 | 41% |
| explicit | 3D 25^3 | 2 | team | 0.613 (0.61–0.62) | 1.84 | 0 | 48% |

- `implicit` is all threaded calls. On the 2D 513² mesh the team is fastest at both thread
  counts: 0.68 s at 4 threads, against 0.95 s for `CpuThreaded` and 0.98 s for `CpuPolyester`.
  On the 3D 65³ mesh Polyester is fastest (1.46 s), and the team (1.71 s) is close to
  `CpuThreaded` (1.83 s). That follows the V-cycle rows above.
- `newton` spends 0 to 2% of its time in threaded calls; the sparse direct solve is the
  rest. All four policies take the same time.
- `explicit` runs small meshes. Polyester is fastest, the team is 8 to 14% behind it and
  level with or ahead of `CpuSerial`, and `CpuThreaded` takes up to twice as long and
  allocates 4 to 10 times as much. The team allocates exactly what `CpuSerial` does.

## Automatic differentiation

Every Enzyme case in `test/ext/enzyme_policy_cases.jl` passes under the team and
`CpuThreaded` in every mode: reverse, DI reverse, forward, batched forward and reverse, nested forward and
reverse, and the DI gap. The table covers all four policies. It gives the warm bytes and time of one derivative of the
small case behind each threaded runner, against ForwardDiff on the same case.

| Case | Mode | `CpuSerial` | `CpuThreaded` | `CpuPolyester` | `CpuThreadTeams` |
|---|---|---|---|---|---|
| `_batch_difference_engine!` | forwarddiff | ok, 246 kB, 11.1 µs | ok, 247 kB, 28.0 µs | ok, 246 kB, 11.6 µs | ok, 246 kB, 12.2 µs |
| `_batch_difference_engine!` | reverse | ok, 86 kB, 21.1 µs | ok, 89 kB, 63.7 µs | ok, 87 kB, 18.7 µs | ok, 87 kB, 18.6 µs |
| `_batch_difference_engine!` | forward | ok, 217 kB, 20.6 µs | ok, 219 kB, 68.0 µs | ok, 217 kB, 20.5 µs | ok, 217 kB, 20.5 µs |
| `_batch_difference_engine!` | di_reverse | ok, 86 kB, 25.1 µs | ok, 89 kB, 68.0 µs | ok, 87 kB, 21.5 µs | ok, 87 kB, 22.0 µs |
| `_batch_broadcast!` | forwarddiff | ok, 246 kB, 13.3 µs | ok, 247 kB, 27.0 µs | ok, 246 kB, 11.5 µs | ok, 246 kB, 12.1 µs |
| `_batch_broadcast!` | reverse | ok, 86 kB, 17.5 µs | ok, 167 kB, 69.8 µs | ok, 178 kB, 35.9 µs | ok, 165 kB, 36.8 µs |
| `_batch_broadcast!` | forward | ok, 217 kB, 19.1 µs | ok, 218 kB, 56.2 µs | ok, 217 kB, 19.7 µs | ok, 217 kB, 22.1 µs |
| `_batch_broadcast!` | di_reverse | ok, 86 kB, 21.2 µs | ok, 167 kB, 146 µs | ok, 178 kB, 44.9 µs | ok, 165 kB, 47.8 µs |
| `_batch_dot` | forwarddiff | ok, 165 kB, 9.58 µs | ok, 166 kB, 35.9 µs | ok, 165 kB, 11.1 µs | ok, 165 kB, 12.2 µs |
| `_batch_dot` | reverse | ok, 58 kB, 19.8 µs | ok, 130 kB, 83.4 µs | ok, 58 kB, 14.8 µs | ok, 126 kB, 28.5 µs |
| `_batch_dot` | forward | ok, 145 kB, 17.2 µs | ok, 147 kB, 45.4 µs | ok, 145 kB, 20.6 µs | ok, 146 kB, 23.0 µs |
| `_batch_dot` | di_reverse | ok, 58 kB, 17.3 µs | ok, 130 kB, 92.1 µs | ok, 58 kB, 15.0 µs | ok, 126 kB, 34.1 µs |
| `_batch_bilinear_band_replay!` | forwarddiff | ok, 2645 kB, 325 µs | ok, 2471 kB, 490 µs | ok, 2464 kB, 331 µs | ok, 2464 kB, 248 µs |
| `_batch_bilinear_band_replay!` | reverse | ok, 2773 kB, 2490 µs | ok, 4410 kB, 2550 µs | ok, 3872 kB, 2103 µs | ok, 4377 kB, 3194 µs |
| `_batch_bilinear_band_replay!` | forward | ok, 3012 kB, 362 µs | ok, 2388 kB, 525 µs | ok, 2381 kB, 348 µs | ok, 2379 kB, 452 µs |
| `_batch_bilinear_band_replay!` | di_reverse | ok, 2773 kB, 2426 µs | ok, 4410 kB, 2522 µs | ok, 3870 kB, 2079 µs | ok, 4381 kB, 2166 µs |
| `_batch_mf_bands!` | forwarddiff | ok, 247 kB, 26.1 µs | ok, 248 kB, 18.6 µs | ok, 247 kB, 18.5 µs | ok, 247 kB, 18.1 µs |
| `_batch_mf_bands!` | reverse | ok, 276 kB, 134 µs | ok, 401 kB, 213 µs | ok, 735 kB, 246 µs | ok, 399 kB, 154 µs |
| `_batch_mf_bands!` | forward | ok, 217 kB, 41.7 µs | ok, 219 kB, 49.0 µs | ok, 218 kB, 50.2 µs | ok, 218 kB, 45.1 µs |
| `_batch_mf_bands!` | di_reverse | ok, 276 kB, 133 µs | ok, 401 kB, 178 µs | ok, 735 kB, 237 µs | ok, 399 kB, 162 µs |
| `_batch_kron_lines!` | forwarddiff | ok, 247 kB, 24.0 µs | ok, 249 kB, 85.4 µs | ok, 247 kB, 18.0 µs | ok, 247 kB, 17.6 µs |
| `_batch_kron_lines!` | reverse | ok, 89 kB, 53.6 µs | ok, 232 kB, 129 µs | ok, 104 kB, 24.1 µs | ok, 229 kB, 79.5 µs |
| `_batch_kron_lines!` | forward | ok, 217 kB, 36.0 µs | ok, 219 kB, 55.4 µs | ok, 218 kB, 28.2 µs | ok, 218 kB, 28.8 µs |
| `_batch_kron_lines!` | di_reverse | ok, 89 kB, 59.2 µs | ok, 232 kB, 142 µs | ok, 104 kB, 27.8 µs | ok, 229 kB, 88.2 µs |
| `_batch_csr_spmv!` | forwarddiff | ok, 247 kB, 36.4 µs | ok, 248 kB, 52.0 µs | ok, 247 kB, 19.1 µs | ok, 247 kB, 34.3 µs |
| `_batch_csr_spmv!` | reverse | ok, 236 kB, 30.2 µs | ok, 237 kB, 48.3 µs | ok, 140 kB, 33.7 µs | ok, 637 kB, 259 µs |
| `_batch_csr_spmv!` | forward | ok, 145 kB, 33.4 µs | ok, 146 kB, 52.2 µs | ok, 145 kB, 47.0 µs | ok, 146 kB, 30.8 µs |
| `_batch_csr_spmv!` | di_reverse | ok, 236 kB, 29.4 µs | ok, 237 kB, 46.2 µs | ok, 140 kB, 28.8 µs | ok, 637 kB, 251 µs |

The team's reverse mode costs more than Polyester's on the sparse product (259 against
34 µs, 637 against 140 kB), the Kronecker lines (80 against 24 µs) and the dot product (29
against 15 µs). It costs less on the matrix-free bands (154 against 246 µs). `CpuThreaded`
is the slowest in most rows.

The whole gradient is the reverse Enzyme gradient through DI, as in `inverse_diffusion.jl`,
of a misfit through `assemble` and `pde_solve`, with κ from 4 parameters. Three gradients per
run:

| Workload | Mesh | Threads | Policy | wall s | MB | GC s |
|---|---|---:|---|---:|---:|---:|
| gradient | 2D 129^2 | 4 | serial | 0.154 (0.152–0.159) | 273 | 0.0113 |
| gradient | 2D 129^2 | 4 | threaded | 0.15 (0.139–0.157) | 380 | 0.02 |
| gradient | 2D 129^2 | 4 | polyester | 0.16 (0.158–0.19) | 363 | 0.0167 |
| gradient | 2D 129^2 | 4 | team | 0.147 (0.139–0.148) | 376 | 0.0154 |
| gradient | 3D 17^3 | 4 | serial | 0.104 (0.101–0.105) | 141 | 0.00548 |
| gradient | 3D 17^3 | 4 | threaded | 0.0982 (0.0923–0.0989) | 158 | 0.00695 |
| gradient | 3D 17^3 | 4 | polyester | 0.0958 (0.0949–0.104) | 152 | 0.00512 |
| gradient | 3D 17^3 | 4 | team | 0.0912 (0.091–0.0917) | 158 | 0.0049 |
| gradient | 2D 129^2 | 2 | serial | 0.151 (0.15–0.159) | 269 | 0.00979 |
| gradient | 2D 129^2 | 2 | threaded | 0.167 (0.153–0.176) | 373 | 0.0207 |
| gradient | 2D 129^2 | 2 | polyester | 0.173 (0.166–0.177) | 356 | 0.0148 |
| gradient | 2D 129^2 | 2 | team | 0.157 (0.155–0.167) | 373 | 0.015 |
| gradient | 3D 17^3 | 2 | serial | 0.106 (0.102–0.115) | 141 | 0.00497 |
| gradient | 3D 17^3 | 2 | threaded | 0.0931 (0.0909–0.0931) | 153 | 0.0057 |
| gradient | 3D 17^3 | 2 | polyester | 0.0977 (0.0975–0.112) | 147 | 0.00535 |
| gradient | 3D 17^3 | 2 | team | 0.0921 (0.0903–0.0923) | 153 | 0.00504 |

The policies are within about 10% of each other. The solve dominates. The threaded
policies allocate up to 40% more than `CpuSerial` in 2D and up to 12% more in 3D.

## Waking up, and the cost of waiting

Real codes call Bramble between other work. Here each call follows 1 ms of
`Libc.systemsleep`, over 200 calls. A cell gives the median µs per call, then the CPU time
over the wall time (1 is one busy core). "team, spin 2 ms" sets the team to spin 2 ms before
it sleeps, which is how Polyester waits.

| Path | Mesh | serial | threaded | polyester | team | team, spin 2 ms |
|---|---|---:|---:|---:|---:|---:|
| `D₋ₓ!` | 2D 65² | 5.62 / 0.01 | 124 / 0.33 | 0.667 / 2.98 | 3.71 / 0.28 | 0.75 / 2.97 |
| `D₋ₓ!` | 2D 513² | 441 / 0.22 | 161 / 0.47 | 55.1 / 3.01 | 192 / 0.78 | 62.4 / 3.00 |
| `divₕ!` | 2D 65² | 14.3 / 0.02 | 208 / 0.53 | 1.62 / 2.94 | 12.7 / 0.46 | 2.71 / 2.97 |
| `divₕ!` | 2D 513² | 594 / 0.28 | 400 / 0.84 | 69.4 / 3.02 | 462 / 1.02 | 83.8 / 3.06 |
| `v .= 2u + u*u` | 2D 65² | 4.92 / 0.01 | 124 / 0.33 | 0.709 / 2.97 | 13.1 / 0.29 | 0.855 / 2.99 |
| `v .= 2u + u*u` | 2D 513² | 406 / 0.18 | 289 / 0.57 | 32.6 / 3.03 | 96.9 / 0.62 | 32.8 / 3.00 |
| `innerₕ(u, w)` | 2D 65² | 6.40 / 0.01 | 101 / 0.32 | 0.75 / 2.98 | 19.3 / 0.30 | 0.875 / 2.97 |
| `innerₕ(u, w)` | 2D 513² | 307 / 0.18 | 308 / 0.60 | 56.1 / 2.98 | 83.7 / 0.58 | 28.6 / 2.96 |
| `assemble! bilinear` | 2D 65² | 100 / 0.08 | 329 / 0.86 | 12.4 / 2.97 | 72.5 / 0.54 | 16.5 / 2.95 |
| `assemble! bilinear` | 2D 513² | 2501 / 0.62 | 1582 / 1.95 | 843 / 3.34 | 1398 / 2.07 | 1064 / 3.41 |
| `jacobian!` | 2D 65² | 144 / 0.09 | 591 / 1.19 | 35.9 / 2.99 | 152 / 1.03 | 41.9 / 3.00 |
| `jacobian!` | 2D 513² | 3458 / 0.70 | 2704 / 1.84 | 2309 / 3.60 | 2950 / 2.22 | 2746 / 3.28 |
| `mul! matrix-free` | 2D 65² | 23.8 / 0.02 | 30.4 / 0.25 | 8.17 / 2.97 | 58.4 / 0.45 | 6.83 / 2.99 |
| `mul! matrix-free` | 2D 513² | 1218 / 0.51 | 858 / 1.34 | 764 / 3.37 | 569 / 1.45 | 655 / 3.24 |
| `rhs, coefficient refill` | 2D 65² | 158 / 0.12 | 361 / 0.94 | 49.8 / 2.98 | 148 / 0.77 | 53.5 / 3.01 |
| `rhs, coefficient refill` | 2D 513² | 4429 / 0.75 | 4087 / 1.55 | 3618 / 3.70 | 4033 / 1.70 | 3906 / 3.10 |
| `v_cycle!` | 2D 65² | 286 / 0.16 | 1436 / 1.98 | 171 / 3.08 | 272 / 0.95 | 162 / 3.10 |
| `v_cycle!` | 2D 513² | 10976 / 0.88 | 7206 / 3.14 | 7427 / 3.85 | 5257 / 3.06 | 5584 / 3.82 |

Polyester's workers keep spinning, at about 3 cores, so they answer at once. In the second
after the last call they still burn a median of 47 ms of CPU. The team's workers sleep, so a
small call after a pause costs a wake-up (3.7 µs for `D₋ₓ!` on 65², against 0.67 µs), and
the idle second costs 0.7 ms. With a 2 ms spin the team matches Polyester's wake-up times at
under half its idle CPU (19 ms). On large meshes the wake-up is lost in the work.

## Loading

One fresh process per figure, five for each time (median) and one for the invalidations.
Times in seconds:

| Loaded after `using Bramble` | load | first `D₋ₓ!` | invalidations |
|---|---:|---:|---:|
| nothing (`CpuThreaded`) | – | 0.068 | – |
| Polyester (`CpuPolyester`) | 0.194 | 0.006 | 3345 |
| ThreadTeams (`CpuThreadTeams`) | 0.091 | 0.046 | 0 |

`using Bramble` itself takes 0.65 s in every case. The first team `D₋ₓ!` still compiles
part of its region; without the extension's precompile workload it took about 0.4 s.

Loading Polyester before Metal slows Metal's first operation, an `MtlArray` broadcast, from
0.70 s to 5.35 s (an upstream effect). ThreadTeams does not: 0.70 s.
Metal's first Bramble `D₋ₓ!` takes 1.6 to 1.7 s in all three cases (three processes
each).

## Should the team replace another policy?

Not yet.

- It cannot replace `CpuSerial`, which every other policy is checked against.
- It should not replace `CpuThreaded`, which needs no extra package and is what a user gets
  with Bramble alone. Its allocations and spawn cost are the price of that.
- It is the closest candidate to replace `CpuPolyester`. It allocates nothing anywhere,
  sleeps when idle, invalidates nothing and leaves Metal alone, and it differentiates in
  every mode. Its median speed is within 2 to 4% of Polyester's. But it is clearly slower
  on `divₕ!`, on assembly and on the 3D V-cycle, and its reverse mode costs more on the
  sparse and Kronecker paths. A replacement should wait until those gaps close.

For now the team is the better choice for a long-running program that shares the machine,
loads Metal, or must not allocate, and Polyester stays the faster one for assembly-heavy
and explicit runs.
