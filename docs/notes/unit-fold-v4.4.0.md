# One fold over the (term, block, pair) units: design and prototype (v4.4.0, #1040)

Answers #1040's first criterion: a design note before any code. The walk over a form's
units is written three times: the recording (`_foreach_*`), the replay (`_replay_*`) and
the matrix-free product (`_mf_*`). Nineteen `@noinline` methods are kept in step by hand, so
that segment `k` of the recording is unit `k` of the replay. This note checks how the three
walks differ, settles each difference, answers the 2026-10-29 simplify review and the
v4.1.4 revert, and measures a prototype of the fold against its base. The note reports;
the ruling is the user's, as it was for #1058.

Base: main at `d10b9f7d`. "BE" is `src/assembly/bilinear_execution.jl`, "MF" is
`src/assembly/matrix_free.jl`, and line numbers are the base's.

## The design

One entry and four walk functions, seven methods in all, replace the nineteen methods (11 in BE, 8 in MF):

```julia
_fold_units(f, acc, trial_space, test_space, ast)      # entry: block pair or scalar sum
@noinline _fold_summands(f, acc, op::OperatorAdd, trs, tes)
@noinline _fold_summands(f, acc, term, trs, tes)      # one unit per summand
@noinline _fold_pair(f, acc, t1, t2, sp)              # a scalar transposed pair
@noinline _fold_blocks(f, acc, op::OperatorAdd, trial_leaves, test_leaves)
@noinline _fold_blocks(f, acc, term, trial_leaves, test_leaves)
@noinline _fold_pair_blocks(f, acc, t1, t2, trial_leaves, test_leaves)
```

`f` is a units object, an immutable struct that holds what the walk needs. For the
recording (`_RecordUnits`) that is the coordinate pass; for the replay (`_ReplayUnits`)
`mode`, `A`, `segments`, `α` and `walk`; for the product (`_MFUnits`) `policy`, the sink
and `walk`. `acc` goes in and comes out of every method by return value. It is the
replay's segment index `next` and `nothing` for the other two. Each walk answers five
questions through methods on its units type, all `@inline`:

| method | recording | replay | matrix-free |
|---|---|---|---|
| `_summand_leaf(f, s)`: a scalar sum's leaf, once per walk | `s` | `_restrict_walk(host_weights(s), walk)` | the same |
| `_block_leaf(f, s)`: a block unit's leaf, after the identity test | `s` | `host_weights(s)` | the same |
| `_fuses_pairs(f)` | `true` | `true` | `true` for `ActionSink` only |
| `_unit(f, acc, term, sp, ro, co)` | `f(term, sp, ro, co, 0, 0, -1)` | `next + 1`, `_replay_unit!` | `_mf_visit!` |
| `_pair_unit(f, acc, t1, t2, p1, p2, sp, ro, co, dr, dc, half)` | `f(p1, sp, ro, co, dr, dc, half)` | `next + 1`, `_replay_pair_unit!` | `_pair_action_sink`, `_mf_visit_pair!` |

The three entries keep their signatures: `_foreach_unit(f, Wu, Wv, ast)` wraps any
seven-argument callback in `_RecordUnits`, `_replay_bilinear_core!` builds `_ReplayUnits`
and starts at `next = 0`, and `_mf_apply_parts!(policy, s, Wu, Wv, ast, walk)`, which three
extensions call, builds `_MFUnits`. The leaves (`_replay_unit!`, `_replay_pair_unit!`,
`_mf_visit!`, `_mf_visit_pair!`) are not touched.

## How the walks differ, and what the fold does with each difference

The census table of notes-A, checked line by line against `d10b9f7d`. Every row holds as
the census wrote it. The last column is the fold's decision.

| aspect | recording (BE:272-500) | replay (BE:202-228, 342-565) | matrix-free (MF:478-591) | the fold |
|---|---|---|---|---|
| entry | `_foreach_unit(f, Wu, Wv, ast)` | `_replay_bilinear_core!(mode, A, Wu, Wv, ast, segments, α, walk)` | `_mf_apply_parts!(policy, s, Wu, Wv, ast, walk)` | all three kept as thin entries over `_fold_units` |
| per unit | `f(term, sp, ro, co, dr, dc, half)` | `_replay_unit!` / `_replay_pair_unit!` (12 args) | `_mf_visit!` / `_mf_visit_pair!` | `_unit` / `_pair_unit` on the units type; leaves unchanged |
| accumulator | none; state in the mutable `_CoordPass` | `next::Int` by return value (BE:338-341) | none; state in the sink | `acc` by return value in every walk; `nothing` where there is none |
| `host_weights`, scalar sum | inside `f`, per unit (`bilinear_pattern.jl:164`) | once per fill (BE:221-225) | once per product (MF:488) | `_summand_leaf`, called once in `_fold_units`: replay and matrix-free unchanged; the recording keeps its per-unit call in `_CoordPass` |
| `host_weights`, block unit | inside `f` | per block (BE:398); per walked leaf on a pair (BE:537, 542, 546) | per block (MF:538); per walked leaf on a pair (MF:566, 571, 575) | `_block_leaf`, called where the base calls it, after the `sp === blk2.test_leaf` test on the raw leaves |
| `walk` | `_CoordPass.walk`, scalar only | scalar branch only (BE:224) | scalar branch only (MF:488) | in the units object, read only by `_summand_leaf`; the entries pass `nothing` on a block pair, as the base drops it there |
| `_check_block_meshes`, scalar | once (BE:280) | once (BE:220) | once (MF:484) | once, in `_fold_units` |
| `_check_block_meshes`, block | per block (BE:322) | per block (BE:396) | per block (MF:537) | per block |
| `_check_block_meshes`, pair block | `p1` and `p2` (BE:478-479) | `p1` only (BE:528) | `p1` and `p2` (MF:558-559) | `p1` and `p2`: the replay gains the `p2` check (below) |
| block loop | `_component_blocks`, `_block_run` plain loop, else `_foldl_blocks` (BE:327-334, 491-494) | the same (BE:405-413, 553-557) | `blocks` and `_foldl_blocks`/`_foldl_block_pairs` always (MF:535, 551-556) | `_component_blocks` and `_block_run` for all three: matrix-free adopts the plain loop |
| `p2` | not passed | passed; read by the threaded leaf's colouring (BE:929-940) | passed; read by the serial gather test and the threaded fork (MF:661-666) | passed to `_pair_unit`; the recording ignores it |
| `off2` | not computed | `(blk2.row_offset, blk2.col_offset)` (BE:531), read by no method (`_offsets2`, BE:434, 931) | not computed | the prototype passes `(co + dr, ro + dc)`, the same two numbers, to keep the leaf signature; the code subplan drops the argument |
| `dr`, `dc` | passed to `f` (`_pair_shift`, BE:481) | not needed | passed to `_pair_action_sink` (MF:561) | computed once in `_fold_pair_blocks`, passed to `_pair_unit` |
| pair scales | none | `α * _term_scale(t1)`, `α * _term_scale(t2)` once per pair (BE:450, 524-525) | `s.α * _term_scale(…)` once per pair (MF:509, 554-555) | computed in `_pair_unit` from `t1`, `t2`: the same products, so the same bits; two multiplications per unit instead of per pair |
| halves | `sp === blk2.test_leaf` -> `0`, else `1` then `2` (BE:483-488) | the same, segments `n`, `n + 1`, `n + 2` (BE:534-549) | the same (MF:563-576) | one copy, in `_fold_pair_blocks` |
| sink dependence | none | none | `ActionSink` fuses a pair; any other sink walks `t1` then `t2` (MF:514-518, 587-591) | `_fuses_pairs(f)`; unfused, the fold walks the two terms in turn with the base's leaves, so `ContractionSink` and `DiagonalSink` keep their order |
| policy axis | none | `mode` (`_SerialReplay`, `_ThreadedReplay`), read only by the leaves | `policy` (`CpuSerial`, `CpuPolicy`, `_MFPass`, `_DiagonalBand`), read only by the leaves | carried in the units object, read only by the leaves |
| unequal block counts | `Base.inferencebarrier(_foreach_block_unit)` twice (BE:496-497) | the same, typed `::Int` (BE:559-564) | the same (MF:582-583) | `Base.inferencebarrier(_fold_blocks)(…)::ACC`, `ACC` the accumulator's type: `::Int` for the replay as before |

Three rows change behaviour or code shape, and each is a choice:

- The replay gains the second block's mesh check. On a bare product
  `_check_block_meshes` is a `weights` read and a mesh comparison, once per pair-block unit
  per fill, never per point. The recording that made the segments has already checked the
  same leaves, so on the replay the check can only fire when a mesh was moved in place
  between fills (#466), which is what the check is for in the other two walks. Dropping it
  from the recording and matrix-free instead may be sound, since the second block is the
  first one transposed and `_bind_walk` checks the walked leaf, but that needs an argument
  over every block arrangement and a test of its own. Not checked here; adding the check
  to the replay needs neither.
- Matrix-free walks a homogeneous block tuple with a plain loop, as f18ffbce
  (#763) made the other two do: no `_foldl_blocks` instance per term type. The instance
  counts below give the delta.
- The pair scales move from once per pair to once per unit. The products are the same
  expressions on the same values, and a pair has at most two units per block.

## The simplify review's objections, answered

The 2026-10-29 review (`.claude/plans/review-simplify-2026-10-29/`, finding at BE:268)
refused a mechanical merge as "needs design" on four grounds.

### The `host_weights` hoist

The replay calls `host_weights` once per fill on the scalar
branch, because once per unit made a multi-term refill on a device leaf slower than the
search it replaces (BE:221-223). The fold keeps that: `_summand_leaf` is called by
`_summand_leaves` in `_fold_units`, once for each leaf the summands walk, before the first
unit. The block units call `_block_leaf` at the places the base calls `host_weights`. The
recording keeps its own per-unit call inside `_CoordPass`, which runs at setup only,
twice per recording; moving it into the fold would make the coordinate pass read a
`_RowRestricted` leaf it does not handle today, for no gain.

### `_check_block_meshes`

Settled above: one copy in the fold, `p2` checked in all three
walks, so the replay gains a check it skipped.

### `p2` and `off2`

`p2` is passed to every `_pair_unit`, since the replay's threaded leaf
and both matrix-free leaves read it; the recording's method ignores it. `off2` is read by
no method. The prototype keeps the 12-argument `_replay_pair_unit!` and passes the same
two numbers, so the measured delta is the walk alone. A code subplan drops the argument
from both methods and rewrites the direct call at `test/form/threaded_replay.jl:376`.

### The no-`Ref` rule

`acc` is passed into and returned from every walk method, through
`_foldl_pairs`, `_foldl_blocks`, `_foldl_block_pairs` and the `_block_run` loop. No
closure captures a variable that is reassigned: each closure takes `acc` as its first
parameter, and the half-1/half-2 double call rebinds that parameter. The walk's other
state sits in an immutable units struct, which the closures capture as they captured
`mode`, `A`, `segments` and `α` one by one before. The 0 B tables decide whether this
holds.

## The v4.1.4 revert, answered

`docs/notes/replay-kernels-v4.1.4.md:340-362` records two things that failed in the same
code. Change 1 flattened the scalar-sum kernels: no first-`assemble` gain on either row,
and a 5.4% loss on `sum40`, so it was reverted. Before timing, S5.1's `@nospecialize(term)`
variants of `_foreach_summand_unit` and `_replay_summands!` broke the zero-dispatch pins
(`jet.jl:57`, `alloccheck.jl:261`) and the 0 B warm `assemble!` pins (432 to 624 B).

The fold does neither. It flattens nothing: a scalar sum is still one `_fold_summands`
call per summand, every walk method is `@noinline`, and each is specialised on its term
as before. What changes is that three generic functions become one, specialised on the
units type where the base had a function per walk. No `@nospecialize` is used anywhere.
The measurements below bear this out in three parts. The walk methods balance one for one
(44 instances against 44 on elasticity, 20 against 20 on the vector Laplacian). The
`_unit` and `_pair_unit` dispatchers add one inferred frame per (walk, term type), 48 at
the first `assemble` of 3D elasticity. Matrix-free's move to the `_block_run` loop
removes 65 at its first `mul!`.

## The prototype

A detached worktree off `d10b9f7d`. The patch touches `src/assembly/bilinear_execution.jl`
(130 lines in, 240 out) and `src/assembly/matrix_free.jl` (23 in, 105 out): 192 lines
fewer. It replaces the nineteen walk methods by the seven `_fold_*` methods above and adds
the three units types. The entries, the leaves and every caller outside the two files
are untouched. It was built in two steps, the recording and the replay first and then
matrix-free; the figures are for the whole patch. The first-assemble rows run no
matrix-free code, and the matrix-free rows run no replay, so each half's cost shows on
its own rows. The worktree also changed `KERNELS` in its copy of
`benchmark/kernel_specializations.jl` to the new names.

Each figure comes from the same script run in a base worktree (`d10b9f7d`) and in the
prototype's, Julia 1.13.4, through `julia_slot.sh`, `--startup-file=no`. The pool was
shared with three other workers throughout.

### Bitwise results

One script, run once per tree at 2 threads, writes the raw bytes of every result to a
file. The two files (4 212 032 bytes each, 176 results) are identical under `cmp`. Meshes
are graded (`mesh(…, (false, false))`, seeded). The forms, each under `CpuSerial`,
`CpuThreaded` (`Parallel()`) and `CpuPolyester`, with the halves the recording gives:

| form | units, by `half` |
|---|---|
| 2D scalar transposed pair `⟨D₋ₓu, D₋ᵧv⟩ + 2⟨D₋ᵧu, D₋ₓv⟩ + ⟨u, v⟩`, 13×11 | `[0, -1]` (a scalar pair) |
| restricted sum `inner₊(D₋ₓu, D₋ₓv; markers = (:walls,)) + ⟨u, v⟩` | `[-1, -1]` |
| composite pair on `W × W` | `[0, -1]` (a block pair on one leaf) |
| composite pair on `W × gridspace(Ωₕ)`, two leaf objects | `[1, 2, -1]` (both halves) |
| `⟨u, v⟩ + 100⟨u(1), v(2)⟩` on `gridspace(Ω, Val(2))` | `[-1, -1, -1]` (three lone units: each summand is its own transpose type, so none pair) |
| 2D elasticity `⟨εcₕu, εcₕv⟩ + ⟨u, v⟩` | 7 units, one pair |
| 3D elasticity `2 inner₊(εₕu, εₕv) + 3 inner₊(divₘₕu, divₘₕv)`, 6×5×7 | 26 units, 9 pairs |

Each form runs `assemble` (pattern and values), a refill by `assemble!` (the replay),
`assemble_parallel!` (`_ThreadedReplay`), `mul!` with three and five arguments, `a(uₕ, vₕ)`
and `a(x, w)` (`ContractionSink`, the unfused pair) and `jacobi_preconditioner`
(`DiagonalSink`). A polygon-space form (`polygon_spaces`, a cut walk on the scalar
branch) runs `assemble`, `assemble!`, `_assemble_padded!` and `mul!`, and a ghost form
(`constrained(gridspace(Ωₕ; ghosts = :xmin), …)`) runs `assemble`, `assemble!`, `mul!`
and `jacobi_preconditioner` (`ReducedDiagonalSink`).

### The 0 B tables and the zero-dispatch pins

One process per tree, 2 threads, `--optimize=1` as the gates run, `BRAMBLE_TEST_GROUP`
unset (the unit group, so the tables' 3D rows are skipped):

| file | base | prototype |
|---|---|---|
| `test/form/zero_allocations.jl` | 276 pass | 276 pass |
| `test/ext/zero_allocations_polyester.jl` | 198 pass | 198 pass |
| `test/quality/alloccheck.jl` | 131 pass | 131 pass |
| `test/quality/jet.jl` | 8 pass | 8 pass |

These are the pins that the `@nospecialize(term)` variants of v4.1.4 broke.

### Enzyme

The `assemble_diffusion`, `assemble_three`, `matrix_free` and `semidiscretize` cells of
`test/space/ad_coverage.jl`, run in process under `CpuSerial` and `CpuPolyester` by
`.claude/plans/v4.3.2-bugs-probes/ad_cells.jl` on the prototype: all 32 (cell, policy,
mesh, mode) results are `ok`, which is the status each cell records. `assemble_three` is
the three-summand form behind the ordering rule at `bilinear_pattern.jl:394-397`. The
units struct that now carries `α` and `A` into the walk does not change what Enzyme
accepts on these paths. Forward and reverse ran; `CpuThreaded` and `CpuThreadTeams`
were not run.

### Instances in the walks: `benchmark/kernel_specializations.jl`

Default `-O`, 1 thread, one fresh child per row; the instances that `form` and
`assemble` add over loading Bramble (the TOML's `instances - baseline_instances`):

| kernel | elasticity, base | elasticity, prototype | vector Laplacian, base | vector Laplacian, prototype |
|---|---:|---:|---:|---:|
| recording walk (`_foreach_block_unit`, `_foreach_pair_block_unit`) | 13 + 9 | | 10 + 0 | |
| replay walk (`_replay_blocks!`, `_replay_pair_blocks!`) | 13 + 9 | | 10 + 0 | |
| `_foreach_summand_unit`, `_replay_summands!`, `_replay_pair!` | 0 | | 0 | |
| `_fold_blocks`, `_fold_pair_blocks` | | 26 + 18 | | 20 + 0 |
| `_fold_summands`, `_fold_pair` | | 0 | | 0 |
| the walks together | 44 | 44 | 20 | 20 |
| `_replay_unit!` | 12 | 12 | 9 | 9 |
| `_replay_pair_unit!` | 9 | 9 | 0 | 0 |
| `_visit_guarded_region!` | 42 | 42 | 18 | 18 |
| all listed kernels | 107 | 107 | 47 | 47 |

Each base instance has its fold counterpart, as the design says. In the package image
`_fold_summands` holds 291 instances, against 101 + 109 + 93 = 303 for the three base
functions it replaces (`_foreach_summand_unit`, `_replay_summands!`, `_mf_summands!`): 12
fewer.

No form in the bitwise set reaches the unequal-block-count `inferencebarrier` branch. A
real pair always has equal block counts, since types are matched with components erased,
so no public call reaches it. The direct call in `test/form/bilinear.jl` (line 2369) does,
and gives the same calls and checksum in both trees.

### Warm `assemble!` and `mul!`, under load

Default `-O`, 2 threads, `BRAMBLE_JULIA_TIMING` not set: the pool was shared with three
other workers and the 1-minute load average stood between 3.5 and 5 throughout, so these
are under load. S7.1 measures again once the code lands. Six launches alternate base
and prototype (base, prototype, base, …), three per tree. Each launch takes the median of
at least seven calls over 1.5 s per row after two warm-up calls. Graded meshes, seed 42.
The table gives the median of the three launch medians and, in brackets, their spread
(max - min over median).

| policy | form | call | base, µs | prototype, µs | ratio |
|---|---|---|---:|---:|---:|
| `CpuSerial` | 2D scalar pair, 301² | `assemble!` | 705.2 (0.5%) | 704.0 (0.4%) | 0.998 |
| `CpuSerial` | 2D scalar pair, 301² | `mul!` | 228.1 (0.4%) | 227.3 (0.4%) | 0.996 |
| `CpuSerial` | 2D elasticity, 201² | `assemble!` | 605.2 (0.1%) | 611.0 (1.3%) | 1.010 |
| `CpuSerial` | 2D elasticity, 201² | `mul!` | 679.1 (0.2%) | 683.4 (0.4%) | 1.006 |
| `CpuSerial` | 3D elasticity, 21³ | `assemble!` | 6638.1 (9.6%) | 6249.6 (0.8%) | 0.941 |
| `CpuSerial` | 3D elasticity, 21³ | `mul!` | 27806.6 (0.1%) | 27830.8 (0.2%) | 1.001 |
| `CpuThreaded` | 2D scalar pair, 301² | `assemble!` | 624.0 (0.4%) | 623.4 (14.5%) | 0.999 |
| `CpuThreaded` | 2D scalar pair, 301² | `mul!` | 127.6 (2.5%) | 127.7 (2.6%) | 1.001 |
| `CpuThreaded` | 2D elasticity, 201² | `assemble!` | 622.6 (1.4%) | 622.6 (0.5%) | 1.000 |
| `CpuThreaded` | 2D elasticity, 201² | `mul!` | 355.4 (1.0%) | 351.1 (0.5%) | 0.988 |
| `CpuThreaded` | 3D elasticity, 21³ | `assemble!` | 5302.7 (3.5%) | 5436.7 (8.5%) | 1.025 |
| `CpuThreaded` | 3D elasticity, 21³ | `mul!` | 15814.5 (0.1%) | 15752.9 (0.2%) | 0.996 |

Every ratio but one lies inside the larger of the two spreads. The exception is serial
`assemble!` of 2D elasticity: 1.010, outside the base's 0.1% and inside the
prototype's 1.3%. The prototype's three launches read 611.0, 612.4 and 604.6 µs against
the base's 605.5, 605.0 and 605.2, so the third launch matches. The walk runs once per
unit per call (seven units here) and does no per-point work, so a 6 µs change in it is
unlikely; code placement is the likelier cause. Under load this is not decided.
`CpuPolyester` and `CpuThreadTeams` were not timed here; S7.1's table covers them.

### Instances module-wide: `compile_assembly.jl`, `compile_scaling.jl` and the product

The `ELASTICITY_COUNT` script of `test/form/compile_assembly.jl` and the
`ELASTICITY_FORM_COUNT` script of `test/form/compile_scaling.jl`, taken from each tree's
own file, and four more of the same shape (instances of every function bound in
`Bramble` that one call adds), each in a fresh process, `--optimize=1` as the gates run,
1 thread. The same 5×5×5 elasticity form throughout; the last row is a 3D scalar form on
6³ with two transposed pairs and two lone terms:

| first call | base | prototype | change | bound |
|---|---:|---:|---:|---:|
| `assemble` of 3D elasticity (`ELASTICITY_COUNT`) | 2706 | 2754 | +48 | 2800 |
| `form` of 3D elasticity (`ELASTICITY_FORM_COUNT`) | 2197 | 2197 | 0 | 3300 |
| `mul!` of its `matrix_free_operator` | 2135 | 2070 | -65 | |
| `a(x, x)` | 2866 | 2798 | -68 | |
| `jacobi_preconditioner(op)` | 2108 | 2040 | -68 | |
| 3D scalar form: `assemble`, then `mul!` | 284, 108 | 302, 112 | +18, +4 | |

Matrices, norms and the `assemble_parallel!` agreement that `ELASTICITY_COUNT` prints
are the same in both trees.

Function by function (a second run of the elasticity script that prints each function's
delta), the walk methods themselves balance, as the kernel table showed. The extra 48 at
first `assemble` are the protocol functions:

| first `assemble` | base | prototype |
|---|---:|---:|
| `_foreach_block_unit`, `_foreach_pair_block_unit`, `_replay_blocks!`, `_replay_pair_blocks!` | 13 + 9 + 13 + 9 | |
| `_fold_blocks`, `_fold_pair_blocks` | | 26 + 18 |
| `_unit`, `_pair_unit` | | 24 + 18 |
| `_fold_units`, `_block_leaf`, `_fuses_pairs` | | 2 + 2 + 2 |

| first `mul!` | base | prototype |
|---|---:|---:|
| `_mf_blocks!`, `_mf_pair_blocks!` | 13 + 9 | |
| `blocks` and its closure, `_foldl_blocks` and its closure, `_foldl_block_pairs` and its closure | 24 + 24 + 12 + 12 + 9 + 9 | |
| `_fold_blocks`, `_fold_pair_blocks` | | 13 + 9 |
| `_unit`, `_pair_unit`, `_fold_units`, `_block_leaf`, `_fuses_pairs` | | 12 + 9 + 1 + 1 + 1 |

`_unit` and `_pair_unit` are one-line `@inline` dispatchers, one instance per (walk,
term type). In the base the same call sat in a capturing closure, whose instances this
count does not see, because a capturing closure's type is not a `Function` bound in the
module. So part of the +48 is the counter seeing a layer it could not see before, but
only part: the dispatcher is one more frame inferred per unit kind. Matrix-free's `-65`
is real work removed. Its block walk now takes the `_block_run` loop, so `blocks`,
`_foldl_blocks` and `_foldl_block_pairs` and their closures are no longer compiled per
term. That is the saving f18ffbce made for the other two walks.

The first-call wall times in the same runs (7.4 s against 7.7 s for the whole
`ELASTICITY_COUNT` process) were taken under load and decide nothing.

## Limits

- Every timing is under load and covers `CpuSerial` and `CpuThreaded` at 2 threads only.
- The 0 B tables ran the unit group's rows, so their 3D rows were skipped. The bitwise
  script covers 3D elasticity under the three CPU policies, but bytes are not allocations.
- Enzyme ran four cells under `CpuSerial` and `CpuPolyester`, not the full Enzyme files
  under `CpuThreaded` and `CpuThreadTeams`, which a code subplan runs.
- The prototype keeps `off2` and the three entries as they are; dropping `off2` and
  renaming would change no walk, but it was not measured.
- The record-and-replay half was not measured on its own build; its figures are the
  first-`assemble` rows, which run no matrix-free code.

## Recommendation

**Go, for all three walks.** The cost is 48 more method instances at the first
`assemble` of 3D elasticity: 2706 to 2754 on this Mac at `-O1`, so the headroom under the
2800 bound falls from 94 to 46. The plan and the issue define the compile criterion as
that bound: C4 names the bounds (`compile_assembly.jl` 2800, `compile_scaling.jl` 3300),
S6.2's `WHY` asks for "the first-assemble count within 2800 and the first-form count
within 3300", and the issue for "within #855's bound". The prototype meets all three.

Everything else measured holds or improves. Results are bitwise equal over 176 results on
graded meshes: assembled matrices, refills, threaded refills, products, `a(u, v)` and
Jacobi diagonals under three CPU policies, and polygon and ghost forms. Every 0 B and
zero-dispatch pin of `zero_allocations.jl`, `zero_allocations_polyester.jl`,
`alloccheck.jl` and `jet.jl` is green. The four Enzyme cells give the status each
records. The walk instances balance one for one. Matrix-free compiles 65 to 68 fewer
instances at its first call. Warm `assemble!` and `mul!` sit within the spread on 11 of
12 rows under load. The source loses 192 lines, and the order the recording and the
replay share becomes one walk where it was a comment.

Two things for the ruling. S6.2 lands after S5.3 to S5.6, which are gated on the same two
counts, so its +48 falls on whatever margin they leave, and a margin under 48 then would
fail S6.2's own `TESTS`. And if C4's "no more method instances" is read as no increase at
all, the ruling is no until a design without a per-unit dispatcher exists; moving the
call back into a closure, or onto a callable struct, would only hide the frame from the
counter. A fold for matrix-free alone would keep its -65 but leave #1040's hazard, the
order the recording and replay keep by hand, where it is. "Go for record and replay
only" takes the +48 and gives up the -65, which makes it the weakest of the three choices
on these figures.

On a ruling to go, S6.2 would own:

- `src/assembly/bilinear_execution.jl` (the fold, the recording and replay units, the
  section comments that cite the old names) and `src/assembly/matrix_free.jl` (the
  product's units; the header and section comment at MF:1-4 and MF:456-469).
- Comments naming the old walks: `src/assembly/stencil_eval.jl:1274`,
  `src/solvers/matrix_free_preconditioners.jl:401`.
- `off2`: drop it from both `_replay_pair_unit!` methods (BE:432, 929) and rewrite
  `test/form/threaded_replay.jl:376`.
- Direct callers: `test/form/bilinear.jl:2369-2395` calls `_foreach_pair_block_unit` and
  `_replay_pair_blocks!` and becomes `_fold_pair_blocks` with `_RecordUnits` and
  `_ReplayUnits`. `test/form/warm_composite.jl:36`, `test/utils/batch_split.jl:38`,
  `benchmark/batch_survey.jl:432` and `benchmark/warm_composite.jl:90, 134` call the
  entries `_foreach_unit` and `_replay_bilinear_core!`, which keep their signatures, so
  they need a check and no rewrite. `benchmark/kernel_specializations.jl:35-38`: `KERNELS`
  becomes `_fold_summands`, `_fold_blocks`, `_fold_pair`, `_fold_pair_blocks`,
  `_replay_unit!`, `_replay_pair_unit!`, and `_replay_pair_blocks!` leaves
  `OPTIONAL_KERNELS`.
- Tests to run: the issue's (`test/form/threaded_replay.jl`,
  `test/form/coordinate_walk.jl`, `test/form/matrix_free.jl`), plus `test/form/bilinear.jl`,
  `test/form/warm_composite.jl`, `test/utils/batch_split.jl`,
  `test/form/zero_allocations.jl`, `test/ext/zero_allocations_polyester.jl`,
  `test/ext/zero_allocations_threadteams.jl`, `test/form/compile_assembly.jl`,
  `test/form/compile_scaling.jl`, `test/quality/jet.jl`, `test/quality/alloccheck.jl`, and
  the Enzyme files under every policy (`test/ext/enzyme_threaded_ext.jl`,
  `test/ext/enzyme_threadteams_ext.jl`,
  `test/ext/enzyme_polyester_ext.jl`).

The prototype patch is not kept in the tree. It is about 590 lines of diff against
`d10b9f7d` and can be rebuilt from "The design" above; S6.2 writes it again on the
branch tip.
