## CpuThreadTeams precompile workload (#1444)

`BrambleThreadTeamsExt` precompiled one 2D call per team method. A team region is typed on
its dimension, so the first call of an assembly, a matrix-free product or a right-hand side
in 1D or 3D cost 0.9 to 7 s, against 0.05 to 0.12 s in 2D. `CpuPolyester` runs its workload
in all three dimensions and stays under 0.14 s everywhere. The workload now runs the 2D calls
on a 2D and a 3D mesh, and the `semidiscretize_rhs` call on the 3D one. This reverses, for
this extension, the per-method rule of 2026-11-11 (one call per method, never per dimension):
the issue asks for the trade and the figures below are its grounds.

The first version ran 1D, 2D and 3D with the right-hand side in all three. It made a warm
`assemble!` of a lone 2D Laplacian 37% slower (385.8 to 530.7 us at 401 x 401; found by the
S5.1 timing). The committed version leaves out 1D and the 2D right-hand side for that reason;
the section "The warm cost" has the measurements.

### Conditions

| | |
|---|---|
| Date | 2026-12-06 |
| Machine | imac, Apple M4, on AC power |
| Julia | 1.13.4, default `-O`, `--startup-file=no`, children at `--threads=2` |
| Base | `c0e5d7c3` (scratch worktree) |
| Result | `v4-4-0-part4` with the new workload |
| Meshes | seeded non-uniform: 9 points, 9 x 8, 7 x 6 x 5 (seed 4321, interior points jittered) |
| Script | `benchmark/threadteams_first_call.jl --runs 3` |
| Pool | `julia_slot.sh` with all four slots, base then result |
| Load | `gate_preflight.sh --timing` failed on load and other Julia processes before launch; the run then waited for the pool and had all four slots to itself. The load at launch was not recorded, so read the figures as taken on a machine that may have carried some. |

One fresh child per row and run. A cell is the median of three first calls in milliseconds,
base then result, with the lowest and highest of the three in brackets. Polyester is the
same script on the result tree (the base figures agree within 3 ms), a single column per
dimension.

### First call, ThreadTeams before and after, Polyester beside

Second timing run, on the committed workload, same script and conditions as the first.

| path | 1D before | 1D after | 2D before | 2D after | 3D before | 3D after | Polyester 1D / 2D / 3D |
|---|---|---|---|---|---|---|---|
| `D₋ₓ!` | 288 (287-295) | 283 (280-300) | 45 (44-47) | 43 (43-43) | 306 (303-315) | 45 (44-47) | 8 / 9 / 9 |
| `Mₓ!` | 291 (283-298) | 282 (277-283) | 44 (42-43) | 44 (43-44) | 297 (293-300) | 44 (43-46) | 74 / 90 / 101 |
| `innerₕ` | 311 (305-322) | 308 (301-308) | 45 (44-44) | 43 (42-43) | 352 (347-353) | 48 (46-51) | 9 / 8 / 11 |
| `inner₊` masked | 330 (329-337) | 337 (326-338) | 62 (62-63) | 64 (61-64) | 364 (363-366) | 65 (63-67) | 22 / 27 / 28 |
| `assemble!(A, a)` | 3305 (3304-3312) | 3271 (3265-3278) | 118 (117-122) | 114 (114-115) | 3490 (3487-3503) | 118 (115-118) | 9 / 9 / 9 |
| `assemble!(b, l)` | 893 (879-898) | 888 (870-904) | 45 (44-45) | 44 (43-45) | 971 (952-972) | 45 (44-45) | 8 / 9 / 9 |
| matrix-free `mul!` | 2693 (2691-2700) | 2667 (2657-2679) | 44 (43-44) | 44 (42-44) | 7028 (7011-7051) | 43 (43-44) | 8 / 7 / 6 |
| Kronecker `mul!` | none | none | 42 (41-44) | 41 (41-43) | 692 (679-700) | 41 (41-42) | none / 7 / 6 |
| `semidiscretize_rhs` call | 4664 (4654-4665) | 4356 (4350-4375) | 586 (585-589) | 292 (286-295) | 5142 (5136-5155) | 189 (184-190) | 8 / 8 / 9 |

2D and 3D are covered: every path there is under 70 ms except the right-hand side (292 and
189 ms), where what is left is the user's own form closure. The 2D right-hand side halves
although the workload runs it in 3D only. 1D is not covered (the first version covered it;
see below).

### What the workload leaves out

| path | ThreadTeams, 1D / 2D / 3D after | Polyester | why |
|---|---|---|---|
| every path in 1D | 3271 for `assemble!`, 2667 for matrix-free, 4356 for the right-hand side, 282 to 337 for the rest | 8 to 74 | the warm slowdown below |
| `Rₕ!` with a user function | 276 / 288 / 302 | 27 / 26 / 29 | the team region is typed on the user's function |
| `avgₕ!` with a user function | 289 / 304 / 316 | 30 / 34 / 40 | the same |
| a broadcast | 317 / 313 / 315 | 8 / 8 / 8 | the same |
| `update_ghosts!` | none / 68 / 68 | 104 / 104 | 70 ms, under the bar; the workload keeps its 2D call |
| `jacobian!` | not measured | not measured | needs ForwardDiff |

`Rₕ!`, `avgₕ!` and a broadcast read 284 to 318 ms in every dimension before the change too:
no workload can hold a closure type the user has not written yet. They cost 0.3 s once per
new function and dimension.

### The warm cost

S5.1's timing found the first version 37% slower on a warm `assemble!` of a lone 2D scalar
Laplacian `inner₊(∇ₕ(u), ∇ₕ(v))` at 401 x 401 under `CpuThreadTeams` (385.8 us base, 530.7
tip; the matrix-free product, `CpuPolyester` and the allocations did not move). The profile of
the slow state puts the hot frames (`_team_band_colour!`, `_fold_summands`, an `ntuple`
through `_stencil_entries` that is not inlined) in the extension's image; in the fast state
the same loop runs code compiled at the first call. So the image holds an instance of the
assembly sweep that the user's call finds and reuses, and the cached instance is slower than
the one the call compiles itself. Why it is slower was not found. Which workload leaves such
an instance behind is not predictable from the source: the variants below were each built
and timed (`assemble!` at 401 x 401, `CpuThreadTeams`, 4 threads, median of a run in us, one
build unless a count is given; the same source with a different trailing comment is a new
build).

| workload | warm `assemble!` (us) | builds fast / built |
|---|---|---|
| the base: 2D only | 373 to 389 | 7 / 7 |
| base plus the right-hand side in 2D | 520 | 0 / 1 |
| base plus a lone Laplacian form in 2D | 520 | 0 / 1 |
| 1D, 2D, 3D, no right-hand side | 516 to 534 | 0 / 5 |
| 1D, 2D, 3D, right-hand side in 3D only | 382 to 520 | 2 / 6 |
| 1D, 2D, 3D, right-hand side in 1D and 3D | 512 | 0 / 1 |
| 1D and 2D | 402 | 0 / 1 |
| 2D and 3D, no right-hand side | 376 to 386 | 5 / 5 |
| 2D and 3D, right-hand side in 2D and 3D | 402 | 0 / 1 |
| 2D and 3D, right-hand side in 3D only (committed) | 374 to 385 | 6 / 6 |

The committed workload is fast in all six builds. The 1D variants that are fast in one build
are slow in the next, so 1D is out until the cause is known. Where the instance comes from
is open: a later change that adds a call to this workload has to re-time this row, on several
builds.

Timing A/B of the committed workload against the base (`c0e5d7c3`), six alternating launches,
`BRAMBLE_JULIA_TIMING=1`, four threads, default `-O`, 401 x 401, five array placements per
launch, median of the launch medians, with the lowest and highest launch median (us). 0 B
on every row.

| row | base | committed |
|---|---|---|
| `assemble!`, `CpuThreadTeams` | 386.1 (383.0-388.4) | 382.4 (380.1-385.5) |
| matrix-free `mul!`, `CpuThreadTeams` | 60.3 (59.9-60.9) | 60.4 (59.9-61.0) |
| `assemble!`, `CpuPolyester` | 311.3 (309.7-313.6) | 270.0 (268.1-272.1) |
| matrix-free `mul!`, `CpuPolyester` | 59.8 (59.4-60.5) | 60.0 (59.5-60.7) |

The `CpuPolyester` assembly is faster on the tip because of the whole-kernel change of #1066,
which this workload does not touch.

### What the workload costs

`Pkg.precompile` of `BrambleThreadTeamsExt` and the size of its image, one run per row.
The precompile seconds carry a spread of about 5 s with the machine's load, so read them as
bands. The image bytes are stable.

| workload | precompile (s) | image (MB) | `using ThreadTeams` after Bramble (ms) |
|---|---|---|---|
| base: the 2D calls only | 17.2 | 42.8 | 55.6 |
| first version (1D, 2D, 3D, right-hand side in all three) | 32.9 | 87.8 | 117.6 |
| committed (2D and 3D, right-hand side in 3D) | 24.3 | 70.5 | 99 to 100 (five runs) |

The load time of the base and the first version are S5.1's figures; the committed one is five
fresh processes. `CpuPolyester`'s image is 90.1 MB.

For the first version, the cost of each group (single runs, cumulative from the base; the
first step builds the objects in two more dimensions, which every later group needs, and
already compiles `assemble!` through the allocating `assemble`):

| workload | precompile (s) | image (MB) |
|---|---|---|
| base: the 2D calls only | 17.2 | 42.8 |
| + building the 1D and 3D spaces, forms and vectors | 25.2 | 61.6 |
| + operators (`D₋ₓ!`, `Mₓ!`, `Mcₓ!`, `Dcₓ!`) in 1D and 3D | 24.0 | 66.0 |
| + inner products (`innerₕ`, masked `inner₊`) | 30.1 | 68.3 |
| + `assemble!` of a bilinear and a linear form | 25.4 | 68.4 |
| + matrix-free `mul!` | 32.1 | 85.3 |
| + Kronecker `mul!` in 3D | 32.6 | 86.8 |
| + the `semidiscretize_rhs` call in all three dimensions | 33.1 | 87.8 |

### The probe

The probe's first calls (1D and 3D, seven paths each) took 20.2 s on the base and 0.69 s on
the first version. On the committed workload they take 7.87 s: 3D is covered, 1D is not
(assembly 3.3 s, matrix-free 2.7 s, the right-hand side 4.4 s in the table above). The plan's
3 s bar cannot hold with 1D out; with 1D in, the warm `assemble!` row regresses.
