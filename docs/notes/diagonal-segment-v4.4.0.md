# The 1D diagonal segment: what it saves and what it costs (v4.4.0, #1058)

Figures for the owner's ruling on #1058. The diagonal `Segment` serves 1D only. Commit
`ce98bf26` recorded a 78 to 86% cut in cached-position memory and a 1D replay "about 12%
slower", with no table, machine or mesh. This note measures both, for all four execution
policies, and lists what a deletion removes. It changes no code. The ruling is the user's.

## Conditions

- Machine: Apple M4, 10 cores, 16 GB, on AC power. Julia 1.13.4, `--threads=4`, default
  `-O`, `--startup-file=no`. Nothing else ran: every launch was a timing run
  (`BRAMBLE_JULIA_TIMING=1` through `julia_slot.sh`), which holds the whole slot pool and
  waits for a 1-minute load below 2. All 12 launches started at load 1.87 to 1.99 and the
  script called each one clean (`BRAMBLE_TIMING_NOISY=0`).
- Trees: the diagonal tree is `d10b9f7d` unchanged. The flat tree is a detached worktree
  of the same commit with one line changed, `@inline _diagonal_replay(::Val{1}) = false`
  (`src/assembly/bilinear_execution.jl:36`), so every 1D segment is flat. Both trees were
  checked: the diagonal tree holds `is_diagonal == true` on every segment of every row
  below, the flat tree on none.
- Launches: six, alternating diagonal then flat (diagonal 1, flat 1, diagonal 2, ...),
  one fresh `julia` each. A launch builds every row, warms it, then times it. Launch 5 of
  the diagonal tree was restarted once and its partial rows discarded.
- Meshes: 1D, `interval(0, 1)`, 2049 and 1 000 001 points, non-uniform. Points are the
  uniform ones plus a seeded perturbation of at most 0.3h
  (`Xoshiro(20261204)`), so spacings stay between 0.4h and 1.6h. Both trees use the same
  points.
- Forms: `stiffness` is `inner₊(∇ₕ(u), ∇ₕ(v))`; `stiff+mass+adv` adds `innerₕ(u, v)` and
  `innerₕ(Dcₓ(u), v)` (three units); `grid-fn coeff` is `inner₊(c * ∇ₕ(u), ∇ₕ(v))` with
  `c = Rₕ(W, x -> 1 + x[1]^2)`.
- Policies: `assemble!` under `CpuSerial`, `CpuPolyester` and `CpuThreadTeams`;
  `assemble_parallel!` under `CpuThreaded`. Each space is built on its own policy.
- Timing: after a recording `assemble` and three warm calls, 40 batches (2049 points) or
  25 batches (1 000 001) of enough calls to fill 5 ms, mean time per call. One launch's
  figure is the median of its batches. A table cell is the median of the six launches,
  with the lowest and highest launch in brackets. A row is `unsettled` when, after
  dropping each tree's lowest and highest launch, the other four still differ by more
  than 10% of the median in either tree. No ratio is given for such a row.
- Correctness: the assembled `nzval` of every row is bitwise equal between the two trees.

## Warm refill, microseconds per call

Columns: the diagonal tree, the flat tree, flat over diagonal (above 1 means the
diagonal segment is faster), and bytes allocated per call (diagonal/flat). The threaded
`assemble_parallel!` rows allocate for the task spawn, in both trees.

| points | form | policy | diagonal (µs) | flat (µs) | flat / diagonal | B per call |
|---:|---|---|---:|---:|---:|---:|
| 2,049 | stiffness | CpuSerial | 3.7 (3.6-3.7) | 4.3 (4.0-4.5) | 1.18 | 0/0 |
| 2,049 | stiffness | CpuThreaded | 204 (203-206) | 201 (144-206) | 0.99 | 3328/3264 |
| 2,049 | stiffness | CpuPolyester | 2.2 (2.2-3.4) | 3.9 (2.1-4.1) | unsettled | 0/0 |
| 2,049 | stiffness | CpuThreadTeams | 3.3 (3.3-3.3) | 1.9 (1.9-1.9) | 0.58 | 0/0 |
| 2,049 | stiff+mass+adv | CpuSerial | 6.6 (6.5-6.9) | 6.8 (6.6-7.2) | 1.02 | 0/0 |
| 2,049 | stiff+mass+adv | CpuThreaded | 406 (402-414) | 401 (389-409) | 0.99 | 6656/6528 |
| 2,049 | stiff+mass+adv | CpuPolyester | 3.8 (3.8-3.9) | 3.8 (3.5-6.5) | unsettled | 0/0 |
| 2,049 | stiff+mass+adv | CpuThreadTeams | 5.3 (5.2-5.4) | 3.7 (3.7-3.8) | 0.71 | 0/0 |
| 2,049 | grid-fn coeff | CpuSerial | 4.3 (4.3-4.5) | 4.8 (4.6-4.8) | 1.11 | 0/0 |
| 2,049 | grid-fn coeff | CpuThreaded | 200 (143-206) | 181 (114-202) | unsettled | 3392/3328 |
| 2,049 | grid-fn coeff | CpuPolyester | 2.3 (2.2-2.3) | 2.2 (2.2-2.3) | 0.99 | 0/0 |
| 2,049 | grid-fn coeff | CpuThreadTeams | 3.6 (3.6-3.6) | 3.1 (3.0-3.1) | 0.86 | 0/0 |
| 1,000,001 | stiffness | CpuSerial | 2,085 (2,070-2,131) | 2,049 (2,008-2,065) | 0.98 | 0/0 |
| 1,000,001 | stiffness | CpuThreaded | 1,536 (1,534-1,980) | 1,258 (1,256-1,267) | 0.82 | 3328/3264 |
| 1,000,001 | stiffness | CpuPolyester | 916 (914-919) | 1,201 (1,200-1,205) | 1.31 | 0/0 |
| 1,000,001 | stiffness | CpuThreadTeams | 1,482 (1,478-1,504) | 1,191 (1,189-1,682) | 0.80 | 0/0 |
| 1,000,001 | stiff+mass+adv | CpuSerial | 3,857 (3,818-3,928) | 3,927 (3,852-3,975) | 1.02 | 0/0 |
| 1,000,001 | stiff+mass+adv | CpuThreaded | 2,574 (2,565-2,589) | 2,816 (2,804-2,879) | 1.09 | 6656/6528 |
| 1,000,001 | stiff+mass+adv | CpuPolyester | 1,796 (1,793-1,799) | 2,730 (2,729-2,731) | 1.52 | 0/0 |
| 1,000,001 | stiff+mass+adv | CpuThreadTeams | 2,457 (2,451-2,470) | 2,715 (2,712-2,720) | 1.11 | 0/0 |
| 1,000,001 | grid-fn coeff | CpuSerial | 2,483 (2,465-2,540) | 2,334 (2,317-2,342) | 0.94 | 0/0 |
| 1,000,001 | grid-fn coeff | CpuThreaded | 1,679 (1,671-1,685) | 1,521 (1,521-1,562) | 0.91 | 3392/3328 |
| 1,000,001 | grid-fn coeff | CpuPolyester | 935 (929-950) | 1,346 (1,345-1,347) | 1.44 | 0/0 |
| 1,000,001 | grid-fn coeff | CpuThreadTeams | 2,294 (1,620-2,742) | 1,462 (1,454-1,468) | unsettled | 0/0 |

Reading the rows that settled:

- `CpuSerial`: the diagonal segment is not slower. At 2049 points flat is 18% (stiffness)
  and 11% (coefficient) slower, 2% on the three-unit form. At 1 000 001 points the two
  are within 2% on the stiffness and three-unit forms, and flat is 6% faster with the
  coefficient. The "about 12% slower" of `ce98bf26` does not reproduce here.
- `CpuPolyester` at 1 000 001 points: the diagonal segment wins clearly. Flat is 1.31 to
  1.52 times slower, with a launch-to-launch range under 2% on every row. At 2049
  points the three rows are neutral or `unsettled`.
- `CpuThreaded` and `CpuThreadTeams`: flat is faster on the stiffness at 1 000 001 points
  (0.82 and 0.80) and with a coefficient under `CpuThreaded` (0.91), and slower on the
  three-unit form (1.09 and 1.11). Under `CpuThreadTeams` at 2049 points flat is faster on
  all three forms (0.58, 0.71, 0.86), by 0.4 to 1.4 µs of a 2 to 5 µs call. `CpuThreaded`
  at 2049 points is 200 to 400 µs in both trees, which is task-spawn cost and not
  replay; those rows are neutral or `unsettled`.
- The threaded diagonal target recomputes a rank per point
  (`bilinear_execution.jl:737-757`). The data does not say that costs more than the flat
  walk does: it loses under `CpuThreaded` and `CpuThreadTeams` on the stiffness and wins
  under `CpuPolyester`.

## Cache bytes

`Base.summarysize` of the form's `cache.segments` (the recorded positions) and of the
whole `cache`, in both trees, beside the matrix's own bytes (`colptr`, `rowval`, `nzval`).
Sizes do not depend on the policy, so one row per form. At 1 000 001 points the matrix
holds 3 000 001 stored entries.

| points | form | units | diag segments (B) | flat segments (B) | diag cache (B) | flat cache (B) | matrix (B) | segments cut | cache cut |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 2,049 | stiffness | 1 | 16,960 | 82,368 | 82,720 | 148,128 | 114,720 | 79% | 44% |
| 2,049 | stiff+mass+adv | 3 | 50,176 | 164,632 | 115,936 | 230,392 | 114,720 | 70% | 50% |
| 2,049 | grid-fn coeff | 1 | 16,960 | 82,368 | 183,608 | 249,016 | 114,720 | 79% | 26% |
| 1,000,001 | stiffness | 1 | 8,000,576 | 40,000,448 | 40,000,800 | 72,000,672 | 56,000,032 | 80% | 44% |
| 1,000,001 | stiff+mass+adv | 3 | 24,001,024 | 80,000,792 | 56,001,248 | 112,001,016 | 56,000,032 | 70% | 50% |
| 1,000,001 | grid-fn coeff | 1 | 8,000,576 | 40,000,448 | 88,502,360 | 120,502,232 | 56,000,032 | 80% | 27% |

The whole cache also holds a copy of the matrix pattern (`colptr` and `rowval`, 32.0 MB
at 1 000 001 points), the same in both trees, and the form's AST. That is why the whole-cache cut is
44 to 50% where the segments' is 70 to 80%, and why the coefficient form, whose AST holds
the coefficient vector, cuts less (26 to 27%). Deleting the diagonal segment adds 32.0 MB
to a stiffness form at 1 000 001 points (matrix: 56.0 MB), 56.0 MB to the three-unit form,
and 65 KB to 114 KB at 2049 points.

## What a deletion removes

Counts are the census's at `d10b9f7d`, comments included, so they are good to a few lines.

| item | where | lines |
|---|---|---:|
| `Segment` docstring and struct: five of its eight fields (`is_diagonal`, `base`, `stride`, `P`, `interior`), plus `_empty_interior` | `bilinear.jl:9-72` | 64 |
| `_NO_SEGMENTS_1/2/3` and `_no_segments`; `_AssemblyCache` drops its `D` | `bilinear.jl:166-179`, `:131-143` | 14 |
| `_diagonal_replay` (2 methods) | `bilinear_execution.jl:30-37` | 8 |
| validator: `_try_diagonal_segment` and `_uniform_interior_width` (#370) | `bilinear_execution.jl:30-125` | 96 |
| `_unit_segment` (2 methods); `_CoordPass.margins` push | `bilinear_pattern.jl:333-339`, `:186-190` | 13 |
| `_replay_segment!` diagonal branch; `_replay_unit!` threaded branch | `bilinear_execution.jl:147-157`, `:895-908` | 17 |
| `_StrideReplaySink`, `_DiagonalReplayTarget`, a member of `_ReplayTarget` | `bilinear_execution.jl:641-698` | 50 |
| four of the eight `_replay_point!` methods (diagonal, split, and the two walk-line ones) | `bilinear_execution.jl:737, 790, 871, 881` | 37 |
| `DiagonalReplaySink` and its mutable visit-order counter | `bilinear_traversal.jl:1517-1583` | 67 |
| second sink argument on both `_visit_stencil!` methods (plain and row-restricted) | `bilinear_traversal.jl:1042-1100`, `:1310-1345` | signature |
| Polyester `_Hot{:diagonal}` | `ext/BramblePolyesterExt.jl:958-961`, `:978-979` | 6 |

That is about 340 lines of source. Tests and prose that change with it:
`test/form/bilinear.jl` (the diagonal-segment testset at `:640` and `:2442-2449`),
`coordinate_walk.jl:137-152`, `replay_sinks.jl:38` and `:62-64`,
`threaded_replay.jl:372`, `test/quality/explicit_imports.jl:143,150`,
`docs/notes/internals/form.md:163,298,348` and `.claude/skills/bramble-form/reference.md:168`.
Nothing in the ThreadTeams extension or the Enzyme extensions is keyed on a diagonal name.
After a deletion `_ReplayTarget` is `Union{ReplaySink, _PairReplaySink}` and `_visit_stencil!`
takes one sink.

The 1D diagonal path has no zero-allocation entry in `test/form/zero_allocations.jl`
or `test/ext/zero_allocations_polyester.jl`: those cover 2D and 3D. Every row above ran at
0 B per call except the `CpuThreaded` rows, in both trees.

## Limits

One machine, one Julia, four threads. 1D only, and only the forms above, none with a
restricted sum. The switch does not touch the matrix-free path or 2D and 3D. A wide
bracket is usually one launch off its neighbours; do not read the `unsettled` rows.

## Recommendation

Keep the diagonal segment. It cuts the recorded positions by 70 to 80% and the whole
cache by 44 to 50% (26 to 27% with a grid-function coefficient). At 1 000 001 points that
is 32 to 56 MB, beside a 56 MB matrix. On `CpuSerial` it is as fast as the flat segment
or faster, so the 12% slowdown recorded in `ce98bf26` does not reproduce, and on
`CpuPolyester` at 1 000 001 points the flat segment is 1.3 to 1.5 times slower. Deleting
the segment buys about 340 lines. It costs the larger cache in 1D and 30 to 50% on the
Polyester refill at that size. `CpuThreaded` and `CpuThreadTeams` would gain 9 to 20% on
the stiffness and coefficient forms and lose 9 to 11% on the three-unit one. If the
ruling is to delete anyway, the case rests on code size alone, since no row here shows
the diagonal segment costing time on the serial path. Keeping means S5.2 is abandoned.
