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
