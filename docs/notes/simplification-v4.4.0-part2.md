# Part 2 of v4.4.0: the Polyester stencil engines through `_batch_run_bands!` (S4.8)

`_batch_difference_engine!`, `_batch_average_engine!` and `_batch_centered_average_engine!`
in `ext/BramblePolyesterExt.jl` each ran one band kernel per `@batch` task. `_batch_run_bands!`
does the same for any band kernel, and S4.4 already sends the `CpuThreaded` engines through
`_run_bands!`. What held the merge back (#1039) was cost. `_batch_run_bands!` takes its
arguments as one `Vararg` tuple, and a tuple crossing `@batch` has cost before: 1.1x on the
assembly sweep hooks, a different call. Nobody had timed the engines themselves, so this note
does.

## Conditions

| | |
|---|---|
| Date | 2026-11-28 |
| Machine | macbook, Apple M2, on AC power; `corespotlightd` was busy at the first preflight and gone before the timing runs |
| Julia | 1.13.4, default `-O`, `--startup-file=no`, `--threads=4`, `CpuPolyester` |
| Tip | `97c8f65f`, the three `_batch_*_engine!` hooks |
| Scratch | the same commit with the three hooks and their `src/` stubs removed, the `CpuPolyester` engine methods calling `_run_bands!(pol, band, ...)` |
| Load | `check_power_load.sh` read 2.67 twice before the runs; the driver waited for the 1-min load to fall under 2 before each launch; the load lines it kept (see Method) read 1.51 to 1.95 |
| Mesh | the unit square, 401 x 401 points, both axes non-uniform (seed 356), `Rₕ` of `sin(3x + 2y) + xy` |
| Rows | `D₋ₓ!`, `D₊ₓ!`, `Dcₓ!`, `Mₓ!`, `Mcₓ!` |

Method. One script, one launch per call of the script, tip and scratch alternating: tip,
scratch, tip, scratch, six each. A launch warms each row 50 calls, then takes 2000 single-call
timings (`time_ns`) and keeps the minimum. A table entry is the median of the six launch
minimums; the spread is the minimum and maximum of those six. The ratio is scratch over tip.
Neutral means every row's scratch median lies inside the tip's own spread (#949). `@allocated`
per call is the minimum of 20 calls before each row's timing, and was 0 B for every row on
both sides in every launch.

The driver logged the load before each launch, but for rounds 1 and 2 only the first line of
each round survived: the script appended to a relative `log.txt` after changing directory, so
the rest went to the worktrees. The wait for a load under 2 is therefore evidenced for round 3
and for the critic's run below (1.92 to 1.98), not launch by launch for rounds 1 and 2.

## Result

Round 1, the six alternating launches the milestone asks for. Times in microseconds.

| Row | tip median | tip spread (min..max) | scratch median | ratio |
|---|---:|---|---:|---:|
| `D₋ₓ!` | 16.69 | 15.67..17.04 | 16.07 | 0.963 |
| `D₊ₓ!` | 16.23 | 15.54..16.79 | 15.61 | 0.961 |
| `Dcₓ!` | 16.31 | 16.17..16.58 | 16.14 | 0.990 |
| `Mₓ!` | 16.79 | 15.88..17.12 | 16.06 | 0.957 |
| `Mcₓ!` | 16.14 | 11.00..17.46 | 16.50 | 1.022 |

Four rows are inside the tip's spread. `Dcₓ!` is not: its scratch median (16.14) sits 0.03
under the tip's lowest launch (16.17), on the fast side. All five rows take about 16 µs, well
under the 50 µs below which timings move with code placement, so the row outside was
re-measured before anything was attributed.

The tip's `Mcₓ!` spread (11.00..17.46) is wide because of one launch with a low outlier; the
other five tip launches lie between 15.8 and 17.5. That wide spread makes `Mcₓ!` the row that
is easiest to land inside, so the later rounds are the better evidence for it.

Round 2, six more launches in the opposite order (scratch first). Same statistic.

| Row | tip median | tip spread | scratch median | ratio |
|---|---:|---|---:|---:|
| `D₋ₓ!` | 15.85 | 15.12..16.58 | 15.94 | 1.006 |
| `D₊ₓ!` | 15.52 | 13.67..16.21 | 15.52 | 1.000 |
| `Dcₓ!` | 16.54 | 15.54..16.75 | 16.38 | 0.990 |
| `Mₓ!` | 16.46 | 16.29..17.08 | 16.21 | 0.985 |
| `Mcₓ!` | 16.66 | 15.62..16.92 | 16.73 | 1.004 |

`Mₓ!` is 0.08 under the tip's lowest launch here, again on the fast side. Round 3 reverses the
row order (so `D₋ₓ!` runs last) and takes 6000 timings per row, six launches each, tip first.

| Row | tip median | tip spread | scratch median | ratio |
|---|---:|---|---:|---:|
| `Mcₓ!` | 14.96 | 12.62..15.54 | 14.39 | 0.962 |
| `Mₓ!` | 15.25 | 13.79..15.88 | 13.88 | 0.910 |
| `Dcₓ!` | 14.88 | 14.08..15.75 | 14.98 | 1.007 |
| `D₊ₓ!` | 14.21 | 13.38..15.42 | 13.66 | 0.962 |
| `D₋ₓ!` | 14.18 | 13.58..15.92 | 13.89 | 0.980 |

All five rows are inside the tip's spread in round 3. Pooling rounds 1 and 2 (twelve launches
each) gives ratios 0.985, 0.978, 0.991, 0.981 and 1.006, all inside.

The critic of this subplan repeated the measurement with a third row order (`Dcₓ!`, `Mₓ!`,
`D₋ₓ!`, `D₊ₓ!`, `Mcₓ!`, so `D₋ₓ!` runs mid-process), six launches each, load 1.92 to 1.98.
On the minimum statistic `D₋ₓ!` is 0.989 and every row's ratio lies in [0.989, 1.039]. On the
per-launch median `D₋ₓ!` is 0.986, and only `Mcₓ!` (1.017) sits just outside the tip's spread.
This agrees with the reading below, that the `D₋ₓ!` median in rounds 1 and 2 was a
first-position effect.

With the per-launch median of the 2000 timings instead of the minimum, `D₋ₓ!` was slower on
scratch in rounds 1 and 2 (ratio 1.022 and 1.075, scratch above the tip's top launch). It was
the first row measured in the process both times. Run last in round 3 it is 0.986 on that
statistic, inside the spread. That points at the harness, a first-position effect, and not at
the engine, but round 3 does not rule out a small median-side cost on the first row.

## Decision

Neutral. On the minimum-of-N statistic every row's ratio is inside the tip's own spread in the
pooled rounds and in round 3, at 0 B per call throughout. The two rows that left the spread in
a single round did so on the fast side. The three `_batch_*_engine!` hooks, their `src/` stubs and the stub test
are removed, and the Enzyme rules for them became methods of the `_batch_run_bands!` rule
(`ext/BrambleEnzymePolyesterExt/difference.jl`, `engines.jl`): more specific in the kernel,
which arrives behind a `Ref`, and in its arguments, with the same gather-form adjoints.

Checks on the merged tree: `test/space/threaded_stencils.jl`, `test/ext/polyester_ext.jl` and
`test/ext/zero_allocations_polyester.jl` pass with Polyester loaded;
`test/ext/enzyme_polyester_ext.jl` passes (144 pass, 3 `@test_broken` that were already
there); the explicit-imports and JET quality files pass.


# Part 2 of v4.4.0 against `3c8b1c91`: bitwise results, instance counts and timings (S6.1)

The milestone lets a hot-path change land only with timings before and after on non-uniform
meshes, and five issues ask for a figure in the pull request: instance counts (#975, #1053,
#1054), bitwise results and warm timings (#995, #1037), and an A/B of the hot kernels (#1039,
#1062, #1063, by #949's rule). This section gives all three for the branch tip against
`3c8b1c91`, the merge of part 1. It changes no code.

## Conditions

| | |
|---|---|
| Date | 2026-11-28 |
| Machine | macbook, Apple M2 (4 performance and 4 efficiency cores), on AC power |
| Julia | 1.13.4, default `-O`, `--startup-file=no`; 2 threads for the bitwise runs, 1 for the counts, 4 for the timings |
| Base | `3c8b1c91`, a detached worktree |
| Tip | `f0040075`, the tip of `v4-4-0-part2` |
| Packages | one root `Manifest.toml` for both trees (identical in the two commits), plus Polyester, ForwardDiff and Kronecker in the scratch environment, so every extension the cases need is loaded |
| Preflight | `check_power_load.sh`: AC power, load 1.98 (threshold 4.0). `gate_preflight.sh --timing`: OK load 1.98, OK power, ASK onedrive (running, not paused), OK no other julia, OK nothing above 50 % CPU |
| Load per launch | round 1, `base` then `tip` for launches 1 to 6: 1.98, 1.95; 1.85, 1.88; 1.85, 1.83; 1.93, 1.99; 1.88, 1.69; 1.98, 1.93 (1-min load, read by the driver just before each launch, which waits in the foreground until it is under 2) |
| Other work | no other Julia process of this plan; peer sessions started Julia runs between the rounds, so the driver waited for the load to fall before every launch of the re-measure |

Base has no `D̽` stem (S5.2), so the scripts use `D̽ₓ`, `D̽ₕ` and the `ₓ!` forms, which exist
in both trees. Each script is written once and runs unchanged in both.

## Bitwise results

One script (`bitwise.jl`) runs unchanged in each tree with `--threads 2` and writes the raw
bytes of every output to a binary file, with a one-line hash per item in a text file. The
two files are compared with `cmp`. Meshes are graded: the unit square of 13 x 11 points and
the unit cube of 8 x 7 x 6, the points of axis `d` moved to `t^(1 + d/4)` through
`change_points!` (the mesh of `test/zero_allocation_cases.jl`), so no two axes share their
spacing.

| Item | Count | What is written |
|---|---:|---|
| Assembled matrices, 2D and 3D, each under `CpuSerial`, `CpuThreaded` and `CpuPolyester` | 126 | size, `colptr`, `rowval`, `nzval` of 21 forms: scalar and vector Laplacian, elasticity, `D₋ₓ(cₕ * D₊ₓ(u))`, `D₋ₓ(cₕ * u + D₊ᵧ(u))`, a minus sign with a `Float32` coefficient, one form per `D₋ₓ`, `D₊ₓ`, `Dcₓ`, `D̃ₓ`, `D̽ₓ`, `jumpₓ`, `Mₓ`, `M₊ₓ`, `Mcₓ`, `S₊ₓ`, `S₋ₓ`, `S₊ₓ(S₋ᵧ(u))`, and the Dirichlet-eliminated matrix of three of them |
| `mul!` of the matrix-free operator of the scalar Laplacian, the vector Laplacian and elasticity, 2D and 3D, three policies, called twice | 36 | the result vector |
| In-place operators of `FAMILIES`, `CALCULUS` and the shifts, 2D and 3D, three policies, each called twice on a zeroed destination | 57 operators | every leaf array of the destination |

The `S₊`/`S₋` rows keep their stored patterns, since `colptr` and `rowval` are written as
well as `nzval`.

Result: `cmp out/base.bin out/tip.bin` and `cmp out/base.txt out/tip.txt` both print nothing
and exit 0. The binary files are 9.5 MB each with the same SHA-256 (`4ae30a7c...`), and
both text files hold 1524 lines and no error line. No byte differs, so no subplan reopens.

## Instance counts

Each tree runs the `ELASTICITY_FORM_COUNT` and `ELASTICITY_COUNT` child scripts of
`test/form/compile_scaling.jl` and `compile_assembly.jl` (the text is identical in both
trees) in a fresh process with `--threads 1`. A second script counts the specialisations of
the named functions after the same workload, plus a scalar linear form and its assembly.

| Count | Base | Tip | Bound |
|---|---:|---:|---:|
| Method instances of the first 3D elasticity `form` (`ELASTICITY_FORM_COUNT`) | 2635 | 2199 | 3300 |
| Method instances of the first 3D elasticity `assemble` (`ELASTICITY_COUNT`) | 2714 | 2706 | 2800 |

The assembled matrix is the same in both: `nnz` 19773, `norm` 92.46818171109827, and the
threaded replay differs from the serial matrix by 9.0e-17.

Specialisations of the named functions, counted over all their methods: after loading
Bramble, after the elasticity `form`, after its `assemble`, and after the linear form and
its assembly. "Not defined" means the function does not exist in that tree.

| Function | Base | Tip |
|---|---|---|
| `_lower_signs` (base) / `_lower_scalars` (tip) | 239, 361, 361, 363 | 117, 118, 118, 119 |
| `_normalised` | 3, 3, 3, 3 | not defined |
| `_lower_sources` | 53, 53, 53, 55 | 51, 51, 51, 53 |
| `_routed_eltype` | 21, 21, 69, 69 | 12, 12, 60, 60 |
| `_fold_summands` (base) / `_foldl_summands` (tip) | 350, 350, 350, 350 | 179, 181, 183, 187 |
| All functions of `Bramble`, after the whole workload | 42680 | 41707 |

The tip's `_lower_scalars` replaces `_lower_signs` at a third of the instances, `_normalised`
is gone, and the first `form` compiles 436 fewer instances.

## Timings

Method. One script (`timing.jl`) runs unchanged in each tree at default `-O`, `--threads=4`
and `--startup-file=no`, each launch wrapped in `BRAMBLE_JULIA_SLOTS=4 julia_slot.sh 4`. A
launch builds each row, calls it twice, takes the minimum of `@allocated` over ten calls,
warms it, then takes the minimum of N single-call `time_ns` timings. N is 1000 for the
401 x 401 operators, 60 for `assemble!` of the vector Laplacian and of the families, 100
for its matrix-free `mul!`, 15 for 3D elasticity `assemble!` and 20 for its `mul!`. Six
launches alternate base, tip, base, tip, and so on. Before every launch the driver waits in
the foreground until the 1-min load (`sysctl -n vm.loadavg`) is under 2 and writes the value
to `/tmp/s61-bench/rN/load.log`. A table entry is the median of the six launch minimums, and
the spread is the smallest and largest of those six. The ratio is tip over base.

Meshes. All of them are non-uniform: the unit square or cube with `n` points per axis, the
points of axis `d` moved to `t^(1 + d/4)`. The operators and the `assemble!` family rows use
401 x 401. The composite rows use a 257 x 257 vector Laplacian (two components) and a 25 x
25 x 25 elasticity space (three components). The `GhostVector` row has ghosts on `:xmax` and
`:ymin`, random physical and ghost values, and a destination on the same mesh. The operators
run under `CpuSerial`, `CpuThreaded` and `CpuPolyester`, the `assemble!` and `mul!` rows
under the first two. The vector calculus rows take a two-component field (`εₕ!` a 2 x 2
tuple of destinations).

Round 1 is the alternating run the milestone asks for (forward row order). Round 4 repeats
the whole sweep in the reverse row order, six launches per tree. The last two columns pool
both rounds, twelve launches per tree. Rounds 2 and 3 re-measured single rows, below.
Per-launch loads: round 1 as in Conditions; round 4, `base` then `tip` per launch,
1.65, 1.85; 1.96, 1.92; 1.88, 1.86; 1.86, 1.89; 1.86, 1.97; 1.95, 1.88. Times are in
microseconds. B/call is the largest `@allocated` minimum over both rounds: the `CpuSerial`
and `CpuPolyester` rows read 0 B on both sides, and the `CpuThreaded` rows allocate the
same bytes in both trees (the `Threads.@threads` task cost of #436).

### The 401 x 401 in-place operators (#1039, #1062, #1063)

| Row | N | base median | base min..max | tip median | tip min..max | tip/base | B/call base, tip | r4 tip/base | 12 launches tip/base | 12-launch tip median vs base spread |
|---|---:|---:|---|---:|---|---:|---|---:|---:|---|
| `D₋ₓ! 401² Serial` | 1000 | 31.67 | 31.58..32.46 | 31.62 | 31.62..32.33 | 0.999 | 0, 0 | 0.999 | 0.999 | inside |
| `D₊ₓ! 401² Serial` | 1000 | 31.67 | 31.62..32.54 | 31.67 | 31.54..32.42 | 1.000 | 0, 0 | 0.997 | 0.999 | inside |
| `Dcₓ! 401² Serial` | 1000 | 43.75 | 43.71..43.83 | 42.44 | 41.96..43.25 | 0.970 | 0, 0 | 1.004 | 0.980 | inside |
| `D̃ₓ! 401² Serial` | 1000 | 41.54 | 40.50..41.58 | 41.44 | 41.33..41.50 | 0.997 | 0, 0 | 1.003 | 0.987 | inside |
| `D̽ₓ! 401² Serial` | 1000 | 76.23 | 74.33..76.25 | 76.21 | 74.29..76.21 | 1.000 | 0, 0 | 0.988 | 0.977 | inside |
| `Mₓ! 401² Serial` | 1000 | 26.79 | 26.62..26.83 | 26.81 | 26.62..27.33 | 1.001 | 0, 0 | 0.999 | 0.997 | inside |
| `Mcₓ! 401² Serial` | 1000 | 27.00 | 26.96..27.12 | 27.00 | 26.96..27.12 | 1.000 | 0, 0 | 1.003 | 1.000 | inside |
| `divₕ! 401² Serial` | 1000 | 106.15 | 105.92..106.75 | 99.96 | 99.62..100.42 | 0.942 | 0, 0 | 0.924 | 0.940 | below |
| `divcₕ! 401² Serial` | 1000 | 111.58 | 111.29..112.00 | 111.29 | 111.12..111.88 | 0.997 | 0, 0 | 0.991 | 0.995 | below |
| `diṽₕ! 401² Serial` | 1000 | 111.46 | 111.17..112.08 | 110.85 | 110.21..111.33 | 0.995 | 0, 0 | 0.993 | 0.993 | below |
| `div̽ₕ! 401² Serial` | 1000 | 162.69 | 160.92..163.04 | 161.00 | 160.33..161.25 | 0.990 | 0, 0 | 0.982 | 0.989 | inside |
| `εₕ! 401² Serial` | 1000 | 434.58 | 434.29..435.12 | 435.31 | 434.46..435.88 | 1.002 | 0, 0 | 1.000 | 1.000 | inside |
| `GhostVector D₋ₓ! 401² Serial` | 1000 | 31.65 | 31.62..31.67 | 31.60 | 31.58..33.67 | 0.999 | 0, 0 | 1.000 | 1.000 | inside |
| `D₋ₓ! 401² Threaded` | 1000 | 32.08 | 30.33..34.33 | 32.65 | 30.42..33.08 | 1.018 | 1584, 1584 | 0.966 | 0.977 | inside |
| `D₊ₓ! 401² Threaded` | 1000 | 31.15 | 30.04..31.62 | 31.60 | 31.08..34.17 | 1.015 | 1616, 1616 | 1.009 | 1.015 | inside |
| `Dcₓ! 401² Threaded` | 1000 | 36.15 | 32.79..38.79 | 37.17 | 34.08..39.25 | 1.028 | 1584, 1584 | 1.048 | 1.049 | inside |
| `D̃ₓ! 401² Threaded` | 1000 | 35.29 | 32.00..36.29 | 33.73 | 32.42..36.58 | 0.956 | 1584, 1584 | 1.037 | 1.007 | inside |
| `D̽ₓ! 401² Threaded` | 1000 | 43.00 | 37.92..43.12 | 43.21 | 39.96..43.42 | 1.005 | 1584, 1584 | 0.995 | 1.001 | inside |
| `Mₓ! 401² Threaded` | 1000 | 29.58 | 29.21..29.88 | 29.08 | 28.21..29.58 | 0.983 | 1568, 1568 | 0.999 | 0.994 | inside |
| `Mcₓ! 401² Threaded` | 1000 | 29.96 | 29.25..30.08 | 29.90 | 29.83..30.04 | 0.998 | 1568, 1568 | 0.985 | 0.997 | inside |
| `divₕ! 401² Threaded` | 1000 | 94.44 | 90.71..99.00 | 92.52 | 82.17..99.12 | 0.980 | 3232, 3232 | 0.987 | 0.993 | inside |
| `divcₕ! 401² Threaded` | 1000 | 94.98 | 94.67..95.29 | 95.25 | 94.75..119.50 | 1.003 | 3232, 3232 | 0.999 | 1.002 | inside |
| `diṽₕ! 401² Threaded` | 1000 | 95.23 | 91.96..110.38 | 92.46 | 90.83..95.38 | 0.971 | 3232, 3232 | 0.980 | 0.970 | inside |
| `div̽ₕ! 401² Threaded` | 1000 | 118.98 | 117.08..171.50 | 173.73 | 117.96..178.50 | 1.460 | 3232, 3232 | 0.963 | 0.996 | inside |
| `εₕ! 401² Threaded` | 1000 | 376.71 | 364.96..381.21 | 373.40 | 358.71..389.17 | 0.991 | 12864, 12864 | 1.012 | 1.004 | inside |
| `GhostVector D₋ₓ! 401² Threaded` | 1000 | 30.25 | 30.00..31.17 | 30.81 | 30.33..32.71 | 1.019 | 1696, 1696 | 1.019 | 1.017 | inside |
| `D₋ₓ! 401² Polyester` | 1000 | 17.02 | 16.33..17.33 | 16.81 | 15.96..17.21 | 0.988 | 0, 0 | 1.015 | 1.006 | inside |
| `D₊ₓ! 401² Polyester` | 1000 | 17.12 | 16.88..17.29 | 16.85 | 15.00..17.12 | 0.984 | 0, 0 | 1.002 | 0.993 | inside |
| `Dcₓ! 401² Polyester` | 1000 | 17.10 | 14.96..29.96 | 15.96 | 13.92..17.46 | 0.933 | 0, 0 | 0.983 | 0.983 | inside |
| `D̃ₓ! 401² Polyester` | 1000 | 17.50 | 16.62..29.38 | 17.42 | 15.50..17.62 | 0.995 | 0, 0 | 1.031 | 1.017 | inside |
| `D̽ₓ! 401² Polyester` | 1000 | 22.69 | 22.67..25.33 | 22.65 | 22.58..22.75 | 0.998 | 0, 0 | 1.000 | 0.998 | inside |
| `Mₓ! 401² Polyester` | 1000 | 17.10 | 14.29..17.29 | 17.25 | 15.83..17.46 | 1.009 | 0, 0 | 1.004 | 1.009 | inside |
| `Mcₓ! 401² Polyester` | 1000 | 16.94 | 14.25..17.38 | 17.17 | 16.79..17.29 | 1.014 | 0, 0 | 0.989 | 1.011 | inside |
| `divₕ! 401² Polyester` | 1000 | 38.00 | 37.88..38.62 | 38.12 | 37.83..38.62 | 1.003 | 0, 0 | 0.991 | 0.995 | inside |
| `divcₕ! 401² Polyester` | 1000 | 46.81 | 46.29..50.33 | 47.10 | 46.62..92.46 | 1.006 | 0, 0 | 0.990 | 1.002 | inside |
| `diṽₕ! 401² Polyester` | 1000 | 43.81 | 43.75..47.92 | 45.12 | 43.46..47.92 | 1.030 | 0, 0 | 1.037 | 1.030 | inside |
| `div̽ₕ! 401² Polyester` | 1000 | 60.88 | 60.58..64.54 | 60.71 | 60.42..69.83 | 0.997 | 0, 0 | 0.997 | 1.001 | inside |
| `εₕ! 401² Polyester` | 1000 | 164.90 | 163.08..165.25 | 164.83 | 164.00..165.42 | 1.000 | 0, 0 | 1.002 | 1.000 | inside |
| `GhostVector D₋ₓ! 401² Polyester` | 1000 | 17.02 | 16.42..17.17 | 16.98 | 16.29..17.46 | 0.998 | 0, 0 | 1.005 | 1.020 | inside |


### Composite space: `assemble!` and matrix-free `mul!` (#995)

| Row | N | base median | base min..max | tip median | tip min..max | tip/base | B/call base, tip | r4 tip/base | 12 launches tip/base | 12-launch tip median vs base spread |
|---|---:|---:|---|---:|---|---:|---|---:|---:|---|
| `assemble! vector Laplacian 2D 257² Serial` | 60 | 1 387 | 1 384..1 403 | 667.67 | 664.83..676.21 | 0.481 | 0, 0 | 0.486 | 0.480 | below |
| `mul! matrix-free vector Laplacian 2D 257² Serial` | 100 | 2 475 | 2 462..2 526 | 265.94 | 265.38..266.75 | 0.107 | 0, 0 | 0.107 | 0.107 | below |
| `assemble! elasticity 3D 25³ Serial` | 15 | 32 628 | 31 846..34 768 | 23 478 | 22 912..25 990 | 0.720 | 0, 0 | 0.728 | 0.726 | below |
| `mul! matrix-free elasticity 3D 25³ Serial` | 20 | 69 154 | 68 466..71 051 | 60 150 | 59 999..63 608 | 0.870 | 0, 0 | 0.873 | 0.872 | below |
| `assemble! vector Laplacian 2D 257² Threaded` | 60 | 720.17 | 711.21..1 172 | 496.48 | 494.54..745.54 | 0.689 | 13184, 13184 | 0.675 | 0.682 | below |
| `mul! matrix-free vector Laplacian 2D 257² Threaded` | 100 | 726.50 | 722.67..951.50 | 99.23 | 98.46..166.04 | 0.137 | 1584, 1584 | 0.136 | 0.136 | below |
| `assemble! elasticity 3D 25³ Threaded` | 15 | 15 440 | 13 391..20 924 | 11 764 | 11 406..22 788 | 0.762 | 88416, 88416 | 0.918 | 0.875 | below |
| `mul! matrix-free elasticity 3D 25³ Threaded` | 20 | 22 653 | 22 323..22 918 | 19 758 | 19 726..19 968 | 0.872 | 2688, 2688 | 0.789 | 0.825 | below |


### `assemble!` of one form per difference and average family (#1037)

| Row | N | base median | base min..max | tip median | tip min..max | tip/base | B/call base, tip | r4 tip/base | 12 launches tip/base | 12-launch tip median vs base spread |
|---|---:|---:|---|---:|---|---:|---|---:|---:|---|
| `assemble! D₋ₓ 2D 401² Serial` | 60 | 277.10 | 276.12..280.00 | 278.48 | 277.75..288.08 | 1.005 | 0, 0 | 0.982 | 0.998 | inside |
| `assemble! D₊ₓ 2D 401² Serial` | 60 | 279.52 | 276.75..282.92 | 279.69 | 278.58..290.33 | 1.001 | 0, 0 | 1.015 | 1.008 | inside |
| `assemble! Dcₓ 2D 401² Serial` | 60 | 279.25 | 277.46..283.12 | 282.12 | 279.33..291.42 | 1.010 | 0, 0 | 0.996 | 1.002 | inside |
| `assemble! D̃ₓ 2D 401² Serial` | 60 | 283.27 | 279.88..291.96 | 282.56 | 281.42..295.00 | 0.998 | 0, 0 | 1.006 | 1.004 | inside |
| `assemble! D̽ₓ 2D 401² Serial` | 60 | 371.90 | 362.58..373.08 | 364.19 | 363.21..373.58 | 0.979 | 0, 0 | 1.007 | 1.001 | inside |
| `assemble! jumpₓ 2D 401² Serial` | 60 | 202.25 | 201.38..207.50 | 203.17 | 201.92..205.08 | 1.005 | 0, 0 | 1.004 | 1.003 | inside |
| `assemble! Mₓ 2D 401² Serial` | 60 | 190.67 | 190.25..191.50 | 191.67 | 191.17..199.04 | 1.005 | 0, 0 | 1.014 | 1.003 | inside |
| `assemble! M₊ₓ 2D 401² Serial` | 60 | 191.00 | 190.29..191.46 | 195.81 | 190.04..199.46 | 1.025 | 0, 0 | 1.004 | 1.008 | above |
| `assemble! Mcₓ 2D 401² Serial` | 60 | 289.42 | 288.92..289.67 | 290.77 | 287.04..294.96 | 1.005 | 0, 0 | 0.983 | 0.992 | below |
| `assemble! D₋ₓ 2D 401² Threaded` | 60 | 136.81 | 135.58..138.50 | 136.46 | 135.54..138.58 | 0.997 | 1648, 1648 | 1.003 | 1.000 | inside |
| `assemble! D₊ₓ 2D 401² Threaded` | 60 | 136.85 | 136.58..137.29 | 137.19 | 136.50..207.62 | 1.002 | 1648, 1648 | 0.993 | 0.997 | inside |
| `assemble! Dcₓ 2D 401² Threaded` | 60 | 136.17 | 135.42..141.42 | 136.75 | 135.79..142.92 | 1.004 | 1648, 1648 | 1.004 | 0.991 | inside |
| `assemble! D̃ₓ 2D 401² Threaded` | 60 | 136.17 | 134.67..226.42 | 136.65 | 134.04..215.96 | 1.004 | 1648, 1648 | 0.971 | 0.982 | inside |
| `assemble! D̽ₓ 2D 401² Threaded` | 60 | 268.10 | 186.83..299.67 | 187.08 | 183.92..188.50 | 0.698 | 1648, 1648 | 1.003 | 0.995 | inside |
| `assemble! jumpₓ 2D 401² Threaded` | 60 | 110.08 | 109.46..121.50 | 110.02 | 108.62..185.00 | 0.999 | 1648, 1648 | 1.008 | 1.002 | inside |
| `assemble! Mₓ 2D 401² Threaded` | 60 | 110.40 | 110.17..111.38 | 112.62 | 110.38..171.75 | 1.020 | 1648, 1648 | 1.000 | 1.000 | inside |
| `assemble! M₊ₓ 2D 401² Threaded` | 60 | 112.77 | 111.04..113.08 | 176.52 | 112.33..222.04 | 1.565 | 1648, 1648 | 0.994 | 0.997 | inside |
| `assemble! Mcₓ 2D 401² Threaded` | 60 | 144.96 | 140.67..145.54 | 144.81 | 142.04..361.08 | 0.999 | 1648, 1648 | 1.005 | 1.004 | inside |

### Rows outside the spread, re-measured

Round 1 left eight rows with the tip's median above base's spread: `εₕ!` 401² `CpuSerial`
(1.002), `D̽ₓ!` 401² `CpuThreaded` (1.005), `div̽ₕ!` 401² `CpuThreaded` (1.46), and
`assemble!` of `Mₓ`, `M₊ₓ` and `Mcₓ` under `CpuSerial` (1.005, 1.025, 1.005) and of `Mₓ`
and `M₊ₓ` under `CpuThreaded` (1.020, 1.57). Round 2 runs just those rows, in the reverse
order, six launches per tree, in a different process (the other rows are not built).
Load per launch, `base` then `tip`: 1.96, 1.88; 1.82, 1.92; 1.93, 1.84; 1.85, 1.87; 1.88,
1.97; 1.97, 1.98.

| Row | N | base median | base min..max | tip median | tip min..max | tip/base | B/call base, tip | tip median vs base spread |
|---|---:|---:|---|---:|---|---:|---|---|
| `assemble! Mcₓ 2D 401² Threaded` | 60 | 145.08 | 144.38..147.71 | 144.40 | 143.04..144.79 | 0.995 | 1648, 1648 | inside |
| `assemble! M₊ₓ 2D 401² Threaded` | 60 | 111.69 | 110.42..112.75 | 112.50 | 110.17..113.42 | 1.007 | 1648, 1648 | inside |
| `assemble! Mₓ 2D 401² Threaded` | 60 | 110.33 | 108.33..172.08 | 110.54 | 110.21..113.00 | 1.002 | 1648, 1648 | inside |
| `assemble! Mcₓ 2D 401² Serial` | 60 | 289.46 | 288.88..294.04 | 287.38 | 286.62..295.54 | 0.993 | 0, 0 | below |
| `assemble! M₊ₓ 2D 401² Serial` | 60 | 191.04 | 190.38..191.75 | 193.23 | 191.83..195.38 | 1.011 | 0, 0 | above |
| `assemble! Mₓ 2D 401² Serial` | 60 | 191.60 | 191.42..192.58 | 191.92 | 188.00..193.33 | 1.002 | 0, 0 | inside |
| `div̽ₕ! 401² Threaded` | 1000 | 117.90 | 113.17..120.00 | 118.65 | 109.33..119.21 | 1.006 | 3232, 3232 | inside |
| `D̽ₓ! 401² Threaded` | 1000 | 53.77 | 43.00..54.96 | 49.27 | 43.29..58.12 | 0.916 | 1584, 1584 | inside |
| `εₕ! 401² Serial` | 1000 | 434.27 | 430.71..434.92 | 434.38 | 433.50..434.46 | 1.000 | 0, 0 | inside |

Seven rows are inside base's spread, `Mcₓ` `CpuSerial` is under it, and `M₊ₓ` under
`CpuSerial` is above it (1.011). The two large `CpuThreaded` ratios of round 1 are gone.
They were launch-to-launch bimodality: the launch minimums of one row sit at one level or
about 1.5 times higher, and the high level showed up in both trees. In microseconds, sorted:

| Row | Round | Base launch minimums | Tip launch minimums |
|---|---|---|---|
| `div̽ₕ!` 401² `CpuThreaded` | 1 | 117.1, 118.0, 118.2, 119.7, 123.9, 171.5 | 118.0, 120.8, 172.7, 174.8, 175.6, 178.5 |
| | 2 | 113.2, 117.5, 117.6, 118.2, 118.5, 120.0 | 109.3, 109.5, 118.6, 118.7, 118.8, 119.2 |
| | 4 | 116.0, 117.8, 119.2, 125.4, 131.4, 142.0 | 111.9, 117.4, 117.8, 117.8, 118.9, 119.1 |
| `assemble!` `M₊ₓ` 2D 401² `CpuThreaded` | 1 | 111.0, 112.1, 112.7, 112.8, 113.0, 113.1 | 112.3, 113.0, 176.0, 177.0, 186.8, 222.0 |
| | 2 | 110.4, 111.6, 111.7, 111.7, 111.9, 112.8 | 110.2, 110.5, 112.0, 113.0, 113.1, 113.4 |
| | 4 | 110.4, 110.5, 110.5, 111.5, 111.6, 112.9 | 107.0, 110.2, 110.3, 110.4, 110.5, 110.6 |

The high level is not specific to one tree: base has it in `div̽ₕ!` (171.5 in round 1,
125 to 142 in round 4) and in `assemble!` `Mₓ` under `CpuThreaded` (172.1 in round 2). It
is specific to a round only for the tip's `M₊ₓ` in round 1, and the 14 other tip launches of
that row, every launch of rounds 2 and 4 included, sit at 107 to 113. I did not look for the
cause. Thread placement on the four efficiency cores is a candidate, and a minimum of N
cannot remove it when a whole launch lands there.

`M₊ₓ` `assemble!` under `CpuSerial` is the one row that stays above base's spread in more
than one round, so it gets a third order. Round 3 runs five `CpuSerial` family rows
(`D₋ₓ`, `jumpₓ`, `Mₓ`, `M₊ₓ`, `Mcₓ`) in forward order, six launches per tree. Load per launch, `base` then `tip`: 1.99, 1.99; 1.86, 1.79; 1.90, 1.83; 1.84, 1.86;
1.95, 1.95; 1.86, 1.87.

| Row | N | base median | base min..max | tip median | tip min..max | tip/base | B/call base, tip | tip median vs base spread |
|---|---:|---:|---|---:|---|---:|---|---|
| `assemble! D₋ₓ 2D 401² Serial` | 60 | 286.48 | 285.58..289.46 | 286.62 | 285.29..292.00 | 1.001 | 0, 0 | inside |
| `assemble! jumpₓ 2D 401² Serial` | 60 | 201.08 | 197.46..203.96 | 204.15 | 199.17..209.21 | 1.015 | 0, 0 | above |
| `assemble! Mₓ 2D 401² Serial` | 60 | 192.25 | 190.75..193.38 | 188.71 | 186.92..196.04 | 0.982 | 0, 0 | below |
| `assemble! M₊ₓ 2D 401² Serial` | 60 | 191.46 | 186.12..192.54 | 190.67 | 185.88..192.12 | 0.996 | 0, 0 | inside |
| `assemble! Mcₓ 2D 401² Serial` | 60 | 289.33 | 281.50..308.29 | 287.62 | 280.33..294.67 | 0.994 | 0, 0 | inside |

`M₊ₓ` is 0.996 and inside here. Its tip/base across the four rounds is 1.025, 1.011, 0.996
and 1.004; over all 24 launches per tree the medians are 191.12 (186.12..192.54) for base
and 192.31 (185.88..199.46) for tip, a ratio of 1.007 and inside base's spread. `jumpₓ` is
1.015 and above in round 3, and 1.004 in rounds 1 and 4 (inside in round 1, above in
round 4). These rows take 190 to 205 µs, above the 50 µs under which timings track code
placement, but the differences are one to two percent and change sign between rounds. I
attribute none of them to a subplan.

### Reading the tables

Over the twelve pooled launches per tree, 36 of the 39 operator rows and 16 of the 18 family
rows have the tip's median inside base's spread. Three operator rows and one family row sit
below it (tip faster), one family row (`M₊ₓ` `CpuSerial`, 1.008) sits above it, and all
eight composite rows sit below it. The largest tip/base ratio inside a spread is 1.049 (`Dcₓ!` 401²
`CpuThreaded`, a 36 µs row whose six launch minimums run from 32.8 to 38.8 µs in round 1).

The composite rows are the only large movement, all faster on the tip (pooled ratios,
`CpuSerial` then `CpuThreaded`): `mul!` of the matrix-free 2D vector Laplacian 0.107 and
0.136, its `assemble!` 0.48 and 0.68, 3D elasticity `assemble!` 0.73 and 0.88 and its
`mul!` 0.87 and 0.83. The threaded 3D rows differ between rounds (0.76 and 0.92 for
`assemble!`, 0.87 and 0.79 for `mul!`), so read them as a range. This A/B changes several paths at once, so it does not say which
subplan buys each figure. The in-place operators under `CpuPolyester` are inside the spread
throughout, so the Polyester engines of S4.8 and the `_run_bands!` calls of S4.4 cost nothing
measurable on these rows.

## Decision

Every byte is identical between the trees. The first elasticity `form` drops from 2635 to
2199 instances and the first `assemble` from 2714 to 2706, both under their bounds. On
timings, no row slows beyond what its own spread and a re-measure in two other orders
explain. Every `CpuSerial` and `CpuPolyester` row allocates 0 B, and the `CpuThreaded` rows
allocate the same bytes in both trees. No subplan reopens.
