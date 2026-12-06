## CpuThreadTeams precompile workload (#1444)

`BrambleThreadTeamsExt` precompiled one 2D call per team method. A team region is typed on
its dimension, so the first call of an assembly, a matrix-free product or a right-hand side
in 1D or 3D cost 0.9 to 7 s, against 0.05 to 0.12 s in 2D. `CpuPolyester` runs its workload
in all three dimensions and stays under 0.14 s everywhere. The workload now runs the 2D calls
on a 1D, a 2D and a 3D mesh and adds a `semidiscretize_rhs` call. This reverses the per-method
rule of 2026-11-11 (one call per method, never per dimension) for this extension: the issue
asks for the trade and the figures below are its grounds.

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

| path | 1D before | 1D after | 2D before | 2D after | 3D before | 3D after | Polyester 1D / 2D / 3D |
|---|---|---|---|---|---|---|---|
| `D₋ₓ!` | 288 (287-295) | 44 (43-44) | 45 (44-47) | 45 (44-45) | 306 (303-315) | 45 (44-48) | 8 / 9 / 9 |
| `Mₓ!` | 291 (283-298) | 43 (42-43) | 44 (42-43) | 44 (43-44) | 297 (293-300) | 46 (45-47) | 74 / 90 / 101 |
| `innerₕ` | 311 (305-322) | 45 (44-45) | 45 (44-44) | 45 (44-45) | 352 (347-353) | 49 (47-50) | 9 / 8 / 11 |
| `inner₊` masked | 330 (329-337) | 59 (58-60) | 62 (62-63) | 64 (63-64) | 364 (363-366) | 66 (65-67) | 22 / 27 / 28 |
| `assemble!(A, a)` | 3305 (3304-3312) | 83 (81-85) | 118 (117-122) | 120 (116-122) | 3490 (3487-3503) | 119 (118-125) | 9 / 9 / 9 |
| `assemble!(b, l)` | 893 (879-898) | 46 (44-46) | 45 (44-45) | 46 (45-45) | 971 (952-972) | 46 (45-47) | 8 / 9 / 9 |
| matrix-free `mul!` | 2693 (2691-2700) | 45 (44-46) | 44 (43-44) | 44 (43-44) | 7028 (7011-7051) | 44 (44-46) | 8 / 7 / 6 |
| Kronecker `mul!` | none | none | 42 (41-44) | 42 (41-42) | 692 (679-700) | 43 (41-44) | none / 7 / 6 |
| `semidiscretize_rhs` call | 4664 (4654-4665) | 155 (152-161) | 586 (585-589) | 191 (189-190) | 5142 (5136-5155) | 188 (187-192) | 8 / 8 / 9 |

The `semidiscretize_rhs` call stays above the issue's 100 ms bar in every dimension: what is
left is the user's own form closure, which no workload can name. The rest is under 70 ms.

### What the workload leaves out

| path | ThreadTeams, 1D / 2D / 3D after | Polyester | why |
|---|---|---|---|
| `Rₕ!` with a user function | 293 / 302 / 301 | 27 / 26 / 29 | the team region is typed on the user's function |
| `avgₕ!` with a user function | 309 / 320 / 327 | 30 / 34 / 40 | the same |
| a broadcast | 322 / 321 / 325 | 8 / 8 / 8 | the same |
| `update_ghosts!` | none / 71 / 71 | 104 / 104 | 70 ms, under the bar; the workload keeps its 2D call |
| `jacobian!` | not measured | not measured | needs ForwardDiff |

Before the change `Rₕ!`, `avgₕ!` and a broadcast read 284 to 318 ms in every dimension, so the
new workload moves none of them, as expected: no workload can hold a closure type the user
has not written yet. They cost 0.3 s once per new function and dimension, and that is
the floor of a team region typed on a function.

### What each group costs

`Pkg.precompile` of `BrambleThreadTeamsExt` and the size of its image, one run per row, the
workload cumulative from the base. The precompile seconds carry a spread of about 5 s with
the machine's load (the operator row came in under the one before it), so read them as
bands. The image bytes are stable.

| workload | precompile (s) | image (MB) |
|---|---|---|
| base: the 2D calls only | 17.2 | 42.8 |
| + building the 1D and 3D spaces, forms and vectors, and the allocating `assemble` | 25.2 | 61.6 |
| + operators (`D₋ₓ!`, `Mₓ!`, `Mcₓ!`, `Dcₓ!`) in 1D and 3D | 24.0 | 66.0 |
| + inner products (`innerₕ`, masked `inner₊`) | 30.1 | 68.3 |
| + `assemble!` of a bilinear and a linear form | 25.4 | 68.4 |
| + matrix-free `mul!` | 32.1 | 85.3 |
| + Kronecker `mul!` in 3D | 32.6 | 86.8 |
| + the `semidiscretize_rhs` call in all three dimensions | 33.1 | 87.8 |
| the committed workload | 32.9 | 87.8 |

Building the objects in two more dimensions costs the first step, since every later group
needs them. That step already compiles `assemble!`, because the allocating `assemble` calls it:
the `assemble!` row adds 0.03 MB. The matrix-free product is the largest group, at 17 MB; its
first call took 2.7 s in 1D and 7 s in 3D. The total is 15.7 s more precompile and 45 MB
more image. The planning prototype measured 17.7 s and 45 MB.

`CpuPolyester`'s image is 90.0 MB. The ThreadTeams image at 87.8 MB now sits next to it.

### The probe

The sequence of first calls in the plan's probe (1D and 3D, seven paths each) takes 20.2 s on
the base and 0.69 s on the result, against the probe's 3 s bar.
