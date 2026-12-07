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

## Part 4 against `c0e5d7c3` (S5.1)

One run of the five issues' changes against the base of the milestone part, `c0e5d7c3`, with
the figures each issue asked for. The tip is `037d7acb`. The first pass of this run, on
`532111a1`, found the first CpuThreadTeams workload 37% slower on a warm `assemble!` (the
section "The warm cost" above); the figures below are the second pass, on the tip with that
fixed. Nothing here is a ruling: the cold first-call figures in particular are for the user to
weigh.

### Conditions

| | |
|---|---|
| Date | 2026-12-07 |
| Machine | imac, Apple M4, 10 cores, on AC power; OneDrive was running but idle (the worktrees sit outside it) and was not quit |
| Julia | 1.13.4, `--startup-file=no`; timings at default `-O` and `--threads=4`; bitwise and 0 B runs at 2 threads; counts at 1 or 2 |
| Base | `c0e5d7c3`, a detached worktree |
| Tip | `037d7acb`; a second detached worktree of the same commit (`tip2`) gave a second build of the same source |
| Timing runs | `julia_slot.sh` with `BRAMBLE_JULIA_TIMING=1`, all four slots, every launch tagged "clean, AC power", 1-minute load 1.84 to 1.99 at launch |
| Launches | six per tree, alternating (base, tip on odd launches, tip, base on even); a cell is the median of the launch figures with the lowest and highest launch in brackets |
| Meshes | seeded and non-uniform throughout |
| Scripts | outside the repository: `bitwise.jl`, `bytes.jl`, `counts.jl`, `timing_laplace.jl`, `load.jl`, `ab.sh`, `lap2.sh`, `precompile.sh`; the benchmark files are the repository's own |

The user's bar: a warm row more than 3% slower than the base and outside the base's spread,
or a new allocation on a 0 B path, is a failure. No row met it on this pass. The one cold
first-call cost that grew is in the table under #1066.

### Bitwise: nothing moved

One script ran in both trees under `CpuSerial`, `CpuThreaded`, `CpuPolyester` and
`CpuThreadTeams` at 2 threads, on seeded non-uniform 1D, 2D and 3D meshes (41; 31 x 27;
11 x 9 x 10 points). Each item is written as raw bytes and the two files were compared with
`cmp`. The first pass, on `532111a1`, gave the same result.

| family | items |
|---|---:|
| `Rₕ!` and `avgₕ!`, plain, masked (one label, two labels, `:boundary`) and composite, with an isbits function and with a closure over a `Vector` | 288 |
| `_sweep_for!` over a unit range, a stepped range, a descending range, a `Vector{Int}`, `CartesianIndices` (full, inner, stepped) and offset axes, isbits and closure kernels | 216 |
| `_sweep_scatter_for!` over the same index sets | 216 |
| `assemble`, `assemble!`, `assemble_parallel!` and `assemble_add!` of the scalar Laplacian, the vector Laplacian, a three-unit form and a linear form (scalar and vector) | 172 |
| matrix-free `mul!` (3 and 5 arguments) of the same forms | 72 |
| Kronecker `mul!` (3 and 5 arguments), 2D and 3D | 32 |
| `reaction!`, `reaction` and `reaction_density!` with `:boundary`, one label and two labels | 108 |
| `simplify_ast` of the fixtures of `test/form/simplifier.jl`, as `repr` | 104 |
| `resolve_form_ast` of the fixtures' forms as `repr`, and their assembled matrices | 72 |
| `fdm_solve` on a symmetric and an advective form, 2D and 3D, on the form and on the Kronecker operator | 24 |

That is 1304 items, 326 per policy, from 824 cases, with no error raised in either tree. The
two files are 12 214 640 bytes each and `cmp` finds no differing byte. The per-item checksum
logs are identical too.

### 0 B: nothing allocates that did not

Every case of `test/zero_allocation_cases.jl` (`CASES` and `THREADED_CASES`, all dimensions),
run under `CpuPolyester` and `CpuThreadTeams` at 2 threads, warmed once, bytes of the second
call. 396 cases per tree (198 per policy). All allocate 0 B on the base and on the tip, and
the per-case lists are identical.

### #1066: whole kernels through the erased payload, one interrupt policy

The ruling was to merge: whole kernels cross `@batch` through the erased payload, the slot
table is gone, and every `@batch` loop defers SIGINT across its join (policy (a) of
`polyester-whole-kernels-v4.4.0.md`). What the tip shows against the base.

Warm rows, `benchmark/polyester_closures.jl`, every case under `CpuPolyester` and, as a canary
the change does not touch, `CpuThreaded`. Microseconds per call, as the minimum over repeated
calls at five array placements, median over placements.

| case, policy, n (µs) | base | tip | tip/base |
|---|---|---|---|
| Rₕ! closure, polyester, 65 | 5.15 (5.08-5.21) | 4.88 (4.83-4.88) | 0.947 |
| Rₕ! closure, polyester, 1025 | 1 202 (1 197-1 209) | 1 138 (1 137-1 145) | 0.947 |
| Rₕ! closure, threaded, 65 | 22.1 (20.2-24.4) | 21.8 (20.2-23.5) | 0.987 |
| Rₕ! closure, threaded, 1025 | 1 282 (1 269-1 295) | 1 279 (1 273-1 286) | 0.997 |
| Rₕ! masked closure, polyester, 65 | 0.88 (0.88-0.92) | 0.83 (0.79-0.83) | 0.952 |
| Rₕ! masked closure, polyester, 1025 | 107 (106-109) | 106 (106-107) | 0.993 |
| Rₕ! masked closure, threaded, 65 | 17.9 (15.8-18.8) | 15.7 (14.2-17.9) | 0.876 |
| Rₕ! masked closure, threaded, 1025 | 203 (201-205) | 203 (202-204) | 0.996 |
| Rₕ! composite closure, polyester, 65 | 5.50 (5.46-5.54) | 5.19 (5.12-5.25) | 0.943 |
| Rₕ! composite closure, polyester, 1025 | 1 275 (1 262-1 290) | 1 232 (1 227-1 239) | 0.967 |
| Rₕ! composite closure, threaded, 65 | 22.8 (21.8-23.8) | 22.0 (21.0-23.8) | 0.965 |
| Rₕ! composite closure, threaded, 1025 | 1 439 (1 425-1 450) | 1 433 (1 423-1 443) | 0.996 |
| avgₕ! closure, polyester, 65 | 168 (165-171) | 166 (163-168) | 0.991 |
| avgₕ! closure, polyester, 1025 | 42 191 (41 709-42 624) | 41 911 (41 859-42 012) | 0.993 |
| avgₕ! closure, threaded, 65 | 178 (177-181) | 179 (178-179) | 1.004 |
| avgₕ! closure, threaded, 1025 | 42 312 (41 764-42 614) | 42 168 (42 051-42 475) | 0.997 |
| avgₕ! masked closure, polyester, 65 | 15.0 (14.9-15.0) | 14.5 (14.5-14.6) | 0.969 |
| avgₕ! masked closure, polyester, 1025 | 789 (788-793) | 708 (706-709) | 0.897 |
| avgₕ! masked closure, threaded, 65 | 25.0 (24.2-26.0) | 24.9 (24.6-25.3) | 0.997 |
| avgₕ! masked closure, threaded, 1025 | 1 116 (1 113-1 119) | 1 113 (1 099-1 120) | 0.997 |
| avgₕ! composite closure, polyester, 65 | 180 (179-183) | 177 (174-181) | 0.982 |
| avgₕ! composite closure, polyester, 1025 | 45 252 (44 919-45 615) | 45 292 (45 149-45 567) | 1.001 |
| avgₕ! composite closure, threaded, 65 | 190 (189-192) | 191 (190-192) | 1.003 |
| avgₕ! composite closure, threaded, 1025 | 45 165 (44 943-45 658) | 45 204 (45 069-45 390) | 1.001 |
| contention, polyester, 65 | 14 107 (13 971-14 239) | 14 103 (14 006-14 186) | 1.000 |
| contention, polyester, 257 | 220 527 (203 991-222 259) | 219 989 (219 086-221 341) | 0.998 |
| contention, threaded, 65 | 14 859 (14 394-14 928) | 14 831 (14 724-14 936) | 0.998 |
| contention, threaded, 257 | 223 890 (218 061-226 293) | 221 406 (217 520-225 187) | 0.989 |

No row is slower than the base outside its spread. The rows under 50 µs (the 65-point rows
and the masked `Rₕ!` at 65) moved by -5% at most, so none needs the re-measure across a
rebuild. The `avgₕ!` masked closure at 1025 is 10% faster, plain `Rₕ!` and the composite
`Rₕ!` 3 to 5% faster, and masked `Rₕ!` at 1025 is equal (0.993), where S1.1's prototype had
it 5% slower. The integrator's own A/B of `37aebac1` against the tip, run before this one, agrees: plain
`Rₕ!` -5%, composite -3.7%, masked `avgₕ!` -10.6%, masked `Rₕ!` -0.4%. A rebuild of the same
source can move a warm row by several percent (the `assemble!` rows under #1444), so read
the speedups as one build's, not as a claim.

Cold first call: the first call of each closure case in a fresh `--threads=4` process, 65
points, after the case's setup (`--first-call`, three children per launch, median of the six
launches), default `-O` (the script's own `--optimize=1` was removed in a scratch copy).
Milliseconds.

| first call, fresh process (ms) | base | tip | tip/base |
|---|---|---|---|
| Rₕ! closure | 8.93 (8.82-9.17) | 17.9 (16.5-19.3) | 2.007 |
| Rₕ! masked closure | 9.24 (9.13-9.25) | 20.5 (19.8-21.3) | 2.218 |
| Rₕ! composite closure | 9.02 (8.93-9.32) | 18.6 (17.4-19.6) | 2.066 |
| avgₕ! closure | 9.06 (8.86-9.36) | 26.0 (25.0-26.9) | 2.875 |
| avgₕ! masked closure | 8.82 (8.75-9.75) | 29.7 (28.0-30.8) | 3.365 |
| avgₕ! composite closure | 9.44 (9.28-38.1) | 26.4 (23.8-27.9) | 2.792 |

This is a cost of the change: a first call of a closure over an array takes 9 to 21 ms more
than on the base, once per session and kernel shape. S1.1's prototype measured 1.7 to 5.4 ms
more; this script times the first call in a fresh process, which is a different measure.
`benchmark/polyester_first_call.jl` (`--runs 3`, 2 threads, instance counts and
inference-inflated times) agrees on direction:

| `_newf` path | base ms (instances) | tip ms (instances) |
|---|---|---|
| `avg_newf` | 37.5 (91) | 48.8 (94) |
| `Rh_newf` | 25.3 (89) | 29.5 (92) |
| `Rhk_newf` | 24.9 (89) | 28.4 (92) |
| `Rhc_newf` | 58.2 (187) | 64.5 (196) |

`inferred_cpupolyester` is 0 on every path of both trees. The script's other rows (`innerh`,
`broadcast`, `assemble`, `kronecker`, `rhs`, `matrix_free`) agree between the trees to 0.3 ms.
The ThreadTeams script below carries Polyester columns by dimension. There `Rₕ!` and `avgₕ!`
with a user function cost 3 to 12 ms more, and nothing else moves by more than 3 ms.

Interrupts, the part a user sees. A Ctrl-C during a `CpuPolyester` sweep raises an
`InterruptException` after the sweep's join, so Polyester's worker is no longer left reserved
and no `ErrorException` follows a serial rerun. The price is lag: the exception waits for the
sweep to end, 0.9 to 1.1 s after the signal in S1.1's runs against 0.01 s before. I did not
rerun the interrupt trials. `test/ext/polyester_ext.jl` is the subplan's check.

The Enzyme file `test/ext/enzyme_forward_assembly.jl` (the serial assembly under Enzyme, item
5 of the plan) passed 22 of 22 on `532111a1` in 9 min 29 s. The second pass did not rerun it:
S2.1's change touches only `ext/BrambleThreadTeamsExt.jl`, which that file does not load.

### #1067: one set of tasks for the fill and the scatter sweeps

`test/quality/invalidations_polyester_reinfer.jl`, alone at 2 threads:

| count | base | tip |
|---|---|---|
| `REINFER_POLYESTER` | 0 | 0 |
| `REINFER_NEWF_EXT` | 83 | 81 |
| `REINFER_NEWF_POLYESTER` | 0 | 0 |

A new user kernel infers two fewer extension instances and no Polyester instance, as before.
The `_newf` rows above show the cold cost that remains per first call. The 0 B table and the
warm rows of #1066 cover the shared tasks: `contention` (eight tasks calling `avgₕ!` with one
closure type) is 1.000 and 0.998 of the base under `CpuPolyester`.

### #1444: the CpuThreadTeams workload

The section at the top of this note has the design, the first version's 37% warm cost and the
variants built to find it. This pass adds the A/B on the committed tip.

Warm, 401 x 401 non-uniform 2D scalar Laplacian, four threads, five array placements per
launch, microseconds (median of six launches, lowest-highest). `tip2` is a second build of the
same source. 0 B on every row of every tree.

| row | base | tip | tip2 |
|---|---|---|---|
| `assemble!`, `CpuThreadTeams` | 385.0 (384.1-387.2) | 375.3 (373.6-376.0) | 375.4 (374.8-376.7) |
| matrix-free `mul!`, `CpuThreadTeams` | 60.2 (59.8-60.6) | 60.2 (59.9-60.5) | 60.2 (60.0-60.3) |
| `assemble!`, `CpuPolyester` | 310.8 (309.7-312.1) | 269.2 (267.5-270.8) | 310.5 (309.9-310.9) |
| matrix-free `mul!`, `CpuPolyester` | 59.7 (59.5-60.1) | 59.7 (59.3-59.9) | 59.7 (59.5-59.8) |

The `CpuThreadTeams` assembly is 2.5% faster than the base in both builds, so the 37% of the
first version is gone and does not depend on the build. The `CpuPolyester` assembly shows the
build effect S2.1 found for ThreadTeams: the tip's first build is 13% faster than the base
and its second build, from the same source, equals the base. Do not read the first build's
figure as a speedup of #1066.

First calls under `CpuThreadTeams` with `CpuPolyester` beside, `benchmark/threadteams_first_call.jl
--runs 1` six times per tree at 2 threads (fresh child per row; 9, 9 x 8 and 7 x 6 x 5
points). Milliseconds, median (lowest-highest of six). The first table is `CpuThreadTeams`.

| dim, path (ms) | base | tip | tip/base |
|---|---|---|---|
| 1D Rh | 274 (269-276) | 274 (270-279) | 0.997 |
| 1D avg | 281 (279-292) | 284 (281-291) | 1.012 |
| 1D diff | 286 (284-292) | 283 (280-287) | 0.989 |
| 1D mean | 277 (274-283) | 277 (274-287) | 1.000 |
| 1D innerh | 298 (289-304) | 297 (295-304) | 0.998 |
| 1D inner_masked | 325 (318-334) | 323 (319-329) | 0.994 |
| 1D broadcast | 300 (294-305) | 300 (299-313) | 1.000 |
| 1D assemble | 3 188 (3 147-3 267) | 3 208 (3 170-3 239) | 1.006 |
| 1D assemble_linear | 862 (846-901) | 863 (853-876) | 1.001 |
| 1D matrix_free | 2 611 (2 582-2 680) | 2 628 (2 604-2 651) | 1.007 |
| 1D rhs | 4 560 (4 529-4 659) | 4 313 (4 272-4 326) | 0.946 |
| 2D Rh | 284 (282-294) | 285 (280-290) | 1.004 |
| 2D avg | 300 (294-317) | 306 (300-314) | 1.019 |
| 2D diff | 44.4 (44.0-47.7) | 42.8 (42.2-44.2) | 0.965 |
| 2D mean | 42.5 (41.9-43.7) | 43.0 (41.8-45.9) | 1.013 |
| 2D innerh | 43.0 (42.2-45.2) | 44.5 (42.2-45.5) | 1.037 |
| 2D inner_masked | 63.2 (62.4-64.8) | 60.5 (60.1-61.3) | 0.957 |
| 2D broadcast | 304 (300-312) | 309 (303-314) | 1.017 |
| 2D assemble | 112 (110-119) | 116 (114-119) | 1.032 |
| 2D assemble_linear | 45.1 (44.6-46.7) | 43.0 (42.6-43.4) | 0.951 |
| 2D matrix_free | 42.2 (41.8-44.5) | 42.1 (41.5-45.4) | 0.998 |
| 2D kronecker | 40.7 (40.5-42.7) | 42.5 (40.1-42.8) | 1.044 |
| 2D rhs | 589 (587-600) | 285 (281-289) | 0.484 |
| 2D ghosts | 68.0 (65.8-69.1) | 69.8 (66.3-72.6) | 1.026 |
| 3D Rh | 298 (290-300) | 294 (286-298) | 0.986 |
| 3D avg | 315 (309-318) | 319 (313-324) | 1.013 |
| 3D diff | 302 (294-313) | 44.5 (43.4-45.2) | 0.147 |
| 3D mean | 289 (285-298) | 43.2 (42.9-45.1) | 0.150 |
| 3D innerh | 341 (335-350) | 46.2 (45.7-48.0) | 0.136 |
| 3D inner_masked | 359 (354-367) | 63.9 (62.7-64.8) | 0.178 |
| 3D broadcast | 309 (308-311) | 311 (307-314) | 1.006 |
| 3D assemble | 3 441 (3 419-3 456) | 114 (113-114) | 0.033 |
| 3D assemble_linear | 940 (931-968) | 44.8 (43.8-45.3) | 0.048 |
| 3D matrix_free | 6 928 (6 911-6 944) | 43.0 (42.6-43.2) | 0.006 |
| 3D kronecker | 676 (672-690) | 40.7 (40.3-41.5) | 0.060 |
| 3D rhs | 5 060 (5 048-5 073) | 183 (182-188) | 0.036 |
| 3D ghosts | 69.7 (67.1-71.6) | 69.4 (67.7-102) | 0.996 |

3D is covered. Every path a workload can name reads under 70 ms except the right-hand side
at 183 ms, where the base took 0.3 to 6.9 s. The right-hand side in 2D halves (589 to 285 ms),
although the workload runs it in 3D only. 1D is unchanged, as decided: assembly takes 3.2 s,
the matrix-free product 2.6 s and the right-hand side 4.3 to 4.6 s. 2D reads the same as the
base to within a few milliseconds of cold-start noise (the 2D Kronecker row is 40.7 and
42.5 ms). `Rₕ!`, `avgₕ!` and a broadcast with a user function stay at 0.27 to 0.32 s in every
dimension.

`CpuPolyester`, same script:

| dim, path (ms) | base | tip | tip/base |
|---|---|---|---|
| 1D Rh | 25.9 (24.1-26.2) | 30.0 (28.6-31.7) | 1.158 |
| 1D avg | 28.7 (28.2-30.7) | 35.5 (34.0-37.3) | 1.235 |
| 1D diff | 7.85 (7.80-8.50) | 7.85 (7.60-9.30) | 1.000 |
| 1D mean | 69.5 (68.4-74.1) | 71.5 (70.6-71.6) | 1.030 |
| 1D innerh | 9.80 (9.00-10.1) | 9.10 (8.80-9.30) | 0.929 |
| 1D inner_masked | 21.4 (21.1-22.1) | 22.9 (21.7-23.4) | 1.073 |
| 1D broadcast | 8.30 (8.00-8.70) | 8.15 (8.10-8.40) | 0.982 |
| 1D assemble | 8.40 (8.20-9.90) | 8.25 (8.10-8.50) | 0.982 |
| 1D assemble_linear | 8.35 (8.00-8.50) | 8.30 (8.30-8.50) | 0.994 |
| 1D matrix_free | 7.10 (7.00-7.30) | 7.05 (6.80-7.60) | 0.993 |
| 1D rhs | 7.75 (7.60-7.80) | 7.60 (7.50-7.70) | 0.981 |
| 2D Rh | 26.9 (24.9-28.2) | 29.6 (27.9-32.9) | 1.098 |
| 2D avg | 36.3 (34.2-39.3) | 45.8 (43.1-46.3) | 1.262 |
| 2D diff | 8.65 (8.60-9.30) | 9.40 (8.50-10.5) | 1.087 |
| 2D mean | 87.0 (85.1-92.1) | 89.2 (88.3-91.1) | 1.025 |
| 2D innerh | 8.15 (8.00-8.80) | 8.05 (7.80-8.30) | 0.988 |
| 2D inner_masked | 26.2 (26.0-26.8) | 26.8 (26.3-27.3) | 1.021 |
| 2D broadcast | 8.25 (8.00-9.30) | 8.30 (8.10-8.60) | 1.006 |
| 2D assemble | 8.85 (8.60-9.50) | 8.90 (8.50-8.90) | 1.006 |
| 2D assemble_linear | 8.45 (8.30-9.30) | 8.55 (8.30-9.30) | 1.012 |
| 2D matrix_free | 6.90 (6.10-7.30) | 6.25 (6.00-6.40) | 0.906 |
| 2D kronecker | 6.20 (6.10-6.40) | 7.00 (6.10-7.30) | 1.129 |
| 2D rhs | 7.70 (7.40-8.30) | 7.65 (7.40-7.90) | 0.994 |
| 2D ghosts | 103 (100-106) | 103 (102-106) | 0.999 |
| 3D Rh | 27.8 (26.6-29.2) | 32.7 (31.9-34.5) | 1.176 |
| 3D avg | 41.1 (38.4-41.7) | 53.5 (51.6-55.3) | 1.301 |
| 3D diff | 9.05 (8.80-9.80) | 9.05 (8.90-9.80) | 1.000 |
| 3D mean | 100.0 (98.1-103) | 100 (98.3-106) | 1.001 |
| 3D innerh | 12.0 (10.9-12.2) | 11.1 (10.9-12.0) | 0.925 |
| 3D inner_masked | 27.7 (27.4-28.1) | 29.1 (28.8-31.4) | 1.052 |
| 3D broadcast | 8.20 (8.20-8.50) | 8.15 (8.00-8.30) | 0.994 |
| 3D assemble | 9.30 (9.00-10.2) | 9.25 (8.90-9.40) | 0.995 |
| 3D assemble_linear | 8.80 (8.80-9.50) | 8.90 (8.80-9.10) | 1.011 |
| 3D matrix_free | 6.15 (6.00-6.40) | 6.25 (6.10-7.20) | 1.016 |
| 3D kronecker | 6.25 (6.10-6.40) | 6.45 (6.20-6.90) | 1.032 |
| 3D rhs | 7.75 (7.50-9.30) | 7.75 (7.50-8.50) | 1.000 |
| 3D ghosts | 102 (101-104) | 105 (103-110) | 1.035 |

`Rₕ!` and `avgₕ!` with a user function are the rows that grew (3 to 12 ms, the closure cold
cost of #1066); all others are within 3 ms.

Load and precompile, from a fresh depot per run (a clone of the packages and registries, no
compiled images), `Pkg.precompile(timing=true)` in an environment with Bramble, Polyester,
ThreadTeams and Kronecker; two runs per tree, each alone on the pool. The load figures are
`using` statements in one fresh process after the images exist: `using Bramble`, then the
package, six alternating launches per tree.

| | base | tip |
|---|---|---|
| `using Bramble`, ms | 549.2 (542.9-556.0) | 553.0 (541.6-559.0) |
| `using Polyester` after Bramble, ms | 122.7 (121.7-126.7) | 123.2 (121.7-128.4) |
| `using ThreadTeams` after Bramble, ms | 54.6 (53.6-55.1) | **88.2 (86.2-91.6)** |
| `using Kronecker` after Bramble, ms | 104.2 (101.7-107.0) | 104.4 (101.6-108.7) |
| `Bramble` precompile, s | 43.3, 42.4 | 42.4, 42.6 |
| `BrambleThreadTeamsExt` precompile, s | 18.3, 18.2 | **28.8, 28.7** |
| `BramblePolyesterExt` precompile, s | 42.8, 42.9 | 43.6, 43.6 |
| `BrambleKroneckerExt` precompile, s | 7.9, 7.8 | 7.8, 7.8 |
| `Bramble` image, MB | 144.1 | 144.1 |
| `BrambleThreadTeamsExt` image, MB | 42.8 | **70.5** |
| `BramblePolyesterExt` image, MB | 90.0 | 90.2 |
| `BrambleKroneckerExt` image, MB | 15.4 to 15.5 | 15.3 to 15.4 |

The workload costs ThreadTeams users 34 ms on `using ThreadTeams`, 10.5 s of precompile and
28 MB of image. S2.1's note gives 24.3 s and 99 to 100 ms for the same workload from its own runs;
this run is alone on the pool, with two fresh depots, and is the figure to quote. Everything
else is unchanged within spread.

### #1046: where the fast-diagonalisation solver lives

The user ruled on 2026-12-07 that FDM stays in `BrambleKroneckerExt`. The measured cost of
the move is in `fdm-home-v4.4.0.md`: 66 ms more on `using Bramble` (560 to 626 ms), 13 MB more
image, about 5 s more precompile and 1600 more method instances, for one fewer `using` line
for FDM users. That cost decided it, so S3.3 was abandoned and no FDM code moved. What
#1046 did land is S3.1: the device-to-host Kronecker factor copy and the `eltype` of the
device factors moved into `src/assembly/kronecker.jl`.

The tip against the base, as the table under #1444: `using Bramble` 549.2 and 553.0 ms,
`using Kronecker` after it 104.2 and 104.4 ms, the extension's precompile 7.9 and 7.8 s and
its image 15.4 and 15.3 MB. The `fdm_solve` items of the bitwise table (symmetric and
advective, 2D and 3D, form and Kronecker operator) are bitwise equal.

### #1071: moves that move nothing

S4.1 to S4.3 move code between files and change the include order: `utils/batch_split.jl`
joins the other utils with hooks for the mesh and weights rules, the `CpuThreadTeams`
`_run_bands!` sits in `utils/team.jl`, the unary-wrapper vocabulary sits in
`ast/structure.jl` and `reaction.jl` follows the assembly block. Checked against the base:

- The bitwise table above: every item byte-equal, including `reaction` with one and two
  labels, the assembled matrices and loads, the matrix-free and Kronecker products and the
  `simplify_ast` output.
- First assemble of 3D elasticity (`ELASTICITY_COUNT` of `test/form/compile_assembly.jl`):
  2776 method instances on both trees at `-O2` and `-O1`, 19 773 nonzeros and the same norm.
  `ELASTICITY_FORM_COUNT` of `compile_scaling.jl`: 2197 on both. `RESTRICTED_SUM_COUNT`: 3, 322
  and 642 on both.
- `using Bramble` 549.2 against 553.0 ms, inside the spread of both.
- The warm rows of #1066 and #1444 for the paths the moves touch (`_run_bands!` under
  `CpuThreadTeams`, the batch split under `CpuPolyester` and `CpuThreaded`) are within
  spread.

### What was not measured

- The interrupt trials of S1.1 were not rerun.
- The Enzyme file ran on `532111a1` only.
- Julia 1.14, GPU and the AD guards other than that file; the coordinator ran the others.
- Rows of `threadteams_first_call.jl` were taken at 2 threads and the closures at 4, as each
  script's own default; no row was taken at another thread count.
