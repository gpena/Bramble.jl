# v4.4.1 cleanups: base against tip

Bitwise results, instance counts, assembly timings and the precompiled method set, base
against tip, for the v4.4.1 cleanups (#1362, #1365, #1074, #1076, #1322). Hot paths covered:
bilinear assembly (S1.1, S1.2), the bilinear traversal (S4.1), the stencil `_Scale` (S4.2),
`_mask_bit` and the Polyester extensions (S5.3), `_locate_search` (S6.1).

Bitwise results are identical. Counts and the census differ. Timings are neutral except for
some rows that are consistently faster or slower. Section "Verdicts" lists what needs a
ruling.

## Conditions

| item | value |
|---|---|
| date, machine | 2026-12-08, macbook (Apple silicon, AC power) |
| Julia | 1.13.4 |
| base | `1bb81d18` |
| tip | `c3af17b8` |
| trees | frozen `git archive` copies of both commits, same `Manifest.toml` |
| bitwise | 2 threads, once per tree, outputs compared with `cmp` |
| counts | 1 thread, `-O1` and `-O2` |
| timings | default `-O`, 4 threads, alone on the pool, 6 alternating launches per arm |
| timing verdict | `clean` (julia_slot, load 1.99; `spotlightknowledged` used about one core) |
| meshes | seeded, non-uniform |
| scripts | the v4.4.0 part 3 S7.1 scripts, plus a locate group (G8) |

The planned base `1a5b9241` is gone: the branch history was rewritten while the first
timing run was in flight, and that run was lost (its tip and base trees changed under it).
Base is now `1bb81d18`, the merge of #1484 plus #1485 (coverage tests and one dead
`ConstrainedCompositeSpace` constructor removed), so the comparison still isolates the
branch. The lost first run is kept only as a cross-check below.

## 1. Bitwise

`bitwise.jl` covers graded 2D and 3D meshes with replay, matrix-free, ghost and polygon
operators under CpuSerial, CpuThreaded and CpuPolyester.

| check | base | tip | result |
|---|---|---|---|
| items compared | 981 | 981 | identical |
| errors | 0 | 0 | |
| `cmp` of the binary outputs | | | identical |
| ghost norms and crc logs | | | identical |

## 2. Instance counts

| count | base | tip | result |
|---|---:|---:|---|
| ELASTICITY_COUNT | 2776 | 2776 | same |
| RESTRICTED_SUM_COUNT | 3 322 642 | 3 322 642 | same |
| ELASTICITY_FORM_COUNT | 2197 | 2199 | +2 |

The same figures hold at `-O1` and `-O2`. The +2 comes from `_new_bilinear_form`
(`src/assembly/bilinear.jl`, added by S3.2). It stays inside the `<= 3300` bound in
`test/form/compile_scaling.jl`, but it is a new pair of instances for the elasticity first
form, so S3.2 needs a ruling.

## 3. Timings

Ratios are tip over base, median of the six launch medians. A row is out of spread when the
tip median lies outside the lowest..highest base launch median.

| group | rows | inside spread | faster | slower | ratio min / median / max |
|---|---:|---:|---:|---:|---|
| G1 assemble, assemble_parallel, mul! | 24 | 22 | 1 | 1 | 0.625 / 1.002 / 1.340 |
| G2 ghost and polygon | 16 | 15 | 1 | 0 | 0.812 / 1.007 / 1.074 |
| G3 assemble! with Dirichlet labels | 32 | 6 | 26 | 0 | 0.597 / 0.875 / 1.171 |
| G4 | 24 | 24 | 0 | 0 | 0.977 / 0.992 / 1.007 |
| G5 integrals, reaction! | 32 | 28 | 3 | 1 | 0.742 / 1.000 / 1.349 |
| G6 norms, spaces, ghosts | 40 | 33 | 2 | 5 | 0.924 / 1.006 / 1.247 |
| G7 | 16 | 10 | 5 | 1 | 0.976 / 0.999 / 1.226 |
| G8 locate_cell | 12 | 7 | 5 | 0 | 0.891 / 0.950 / 0.997 |
| all | 196 | 145 | 43 | 8 | |

Not every row is neutral: 51 of 196 are outside the base spread, 43 faster and 8 slower.

Hot-path rows (ratio, Serial / Threaded / Polyester / ThreadTeams):

| row | S | Th | Po | TT |
|---|---:|---:|---:|---:|
| veclap 2D 401² assemble! | 1.016 | 0.867 faster | 0.998 | 1.008 |
| veclap 2D 401² assemble_parallel! | 0.995 | 1.000 | 0.970 | 1.019 |
| elasticity 3D 33³ assemble! | 1.011 | 0.996 | 0.980 | 1.139 slower |
| elasticity 3D 33³ assemble_parallel! | 1.057 | 1.158 | 0.983 | 0.971 |
| 2D assemble! two labels | 0.845 faster | 0.840 faster | 0.597 faster | 0.839 faster |
| 3D assemble! two labels | 0.910 faster | 0.930 faster | 0.734 faster | 0.932 faster |
| reaction! 1001² one label | 1.349 slower | 1.184 | 1.328 | 1.193 |
| reaction! 1001² two labels | 1.001 | 0.980 | 0.995 | 1.007 |
| locate_cell 1D 1e5 pts | 0.991 | 0.979 faster | 0.997 | 0.993 |
| locate_cell 2D 1001² | 0.904 faster | 0.891 faster | 0.920 faster | 0.893 faster |

The eight slower rows:

| row | policy | base ms | tip ms | ratio |
|---|---|---:|---:|---:|
| reaction! 1001² one label | Serial | 4.056 | 5.471 | 1.349 |
| polygon_spaces 400x360 | Serial | 60.29 | 71.77 | 1.190 |
| norm₁ₕ ghost 701² | Polyester | 0.298 | 0.345 | 1.157 |
| elasticity 3D 33³ assemble! | ThreadTeams | 32.33 | 36.83 | 1.139 |
| kronecker_operator vector 3D build | ThreadTeams | 0.130 | 0.145 | 1.117 |
| snorm₁ₕ polygon 400x360 | Polyester | 1.483 | 1.525 | 1.028 |
| norminf ghost 701² (short) | Polyester | 0.0434 | 0.0444 | 1.024 |
| snorm₁ₕ ghost 701² | ThreadTeams | 0.238 | 0.242 | 1.015 |

Reading:

- Faster, consistently: every `assemble!` with Dirichlet labels (G3, 26 of 32 rows,
  ratios 0.60 to 0.93) and `locate_cell` in 2D (about 0.90, S6.1). Allocation bytes are
  equal on both sides in those rows.
- The first run (old base, old tip, 5 base launches, partly rebased) showed 11 slower rows
  and none of the eight above. No row was slower out of spread in both runs, so the
  slowdowns look like placement noise (#949), not code. No bisect was done, so this is
  not proven.
- Two slower rows stand out for a ruling. `reaction! 1001² one label` Serial went
  4.06 to 5.45 ms in this run (the first run showed it flipped to a smaller ratio, and all
  four policies sit at 1.18 to 1.35 here); it points at the S5 reaction work. `polygon_spaces`
  Serial went 60 to 72 ms and allocates 5 MB more (433 145 984 to 438 126 608 B); it points
  at S5.5.
- Bytes also differ in G6 for `gridspace(Ωₕ; ghosts = :boundary) 701²` Threaded
  (112 093 168 to 87 418 864 B, less on the tip) and `polygon_spaces` Threaded.
- The elasticity ThreadTeams `assemble!` row (1.139) is slower only on this launch set
  and its `assemble_parallel!` neighbour is 0.971; S1.1 and S1.2 show no slowdown in
  Serial, Threaded or Polyester.

## 4. Precompile census (#1365)

Fresh depot per tree, `census.jl` in a new process after `using Bramble`, `comm` of the two
sorted `.methods` files after normalising `#NNN` closure ids, `#sNNN` gensyms and line
numbers.

| item | base | tip |
|---|---:|---:|
| Bramble-owned cached instances | 30271 | 30568 |
| methods with cached instances | 3132 | 3144 |
| workload-private types | 171 | 173 |
| normalised method lines in common | 3826 | |
| only in base | 39 | |
| only in tip | 43 | |

The method set is not equal. Most differences are signature retypings, merges or new
helpers. Only the last row is workload-private; the others are library methods, so the
census does not pass as it stands.

| base-only methods | tip-only methods | file |
|---|---|---|
| `_visit_entries`, `_visit_entries_unguarded` | `_summand_leaf`, `_walk_cut`, `_WalkCut` | bilinear traversal, walk_rows.jl (S4.1) |
| `local_stencil` for `GridFunctionScale`, `OperatorScale` | one `local_stencil` for their `Union` | stencil `_Scale` (S4.2) |
| `S₊ₕ`, `S₋ₕ` on `LazyOp{1}` and `LazyOp{D}` | `S₊ₕ`, `S₋ₕ` on `Any` | shift.jl |
| `_label_region!`, `_label_fitted!`, `_throw_fitted_off_node`, `_throw_levelset_refusal` | `_set_markers_regions!` closure | region_markers.jl |
| four `_throw_*_dimmismatch` | `_throw_mul_dimmismatch`, `_throw_unknown_solver` | kronecker_apply.jl, matrix_free.jl, ghost_matrix_free.jl, sparse_solvers.jl |
| `boundary_indices` for 1D, 2D, 3D | one `boundary_indices` for `D` | indices.jl |
| three `eltype` methods | `eltype` on a `Union` and on `D` | meshnd.jl |
| `_walk_mesh` for `Mesh1D`, `Mesh1DState` | one `_walk_mesh` on the `Union` | mesh1d.jl |
| `_relation_closure`, `_relation_ghosts!` | same, with `AbstractVector` and `Tuple` arguments | ghost_closure_solve.jl, ghost_relation_rows.jl |
| `_sweep_coloured!` on `P` | `_sweep_coloured!` on `CartesianIndices` | bilinear_sweep.jl |
| `restrict_to` on `Symbol` or tuple | `restrict_to` with `R<:Union`, `_chain_stencil`, `_reaches_probed` | region_restriction.jl |
| `_as_test` on `LinearProduct{D, W, L, R}` | `_as_test` with `LeftType`, `RightType` bounds | rank_one.jl |
| `getindex` on `GhostMatrixFreeOperator` | `_ghost_mf_bands!`, `_ghost_mf_promoted`, `_ghost_mf_walk_band!`, `_cut_closure_policy` | ghost_matrix_free.jl |
| none | `_new_bilinear_form` | bilinear.jl (S3.2) |
| none | `_mf_band_task!`, `_mf_with_geom`, `_spawn_bands!`, `_team_bands!`, `_with_rows` | matrix_free_threaded.jl, threading.jl, team.jl, ghost_gridspace.jl |
| none | `*` and `NormalComponentSum` constructor | normal.jl |
| workload-private `_pc_mesh_session` closure | `_pc_mesh_queries` closure | precompile workload |

Net effect: 297 more cached instances and 12 more cached methods on the tip. Whether the
tip-only helpers are meant to be precompiled is for the owners of those files to say.

## Verdicts

| table | verdict | points at |
|---|---|---|
| 1 bitwise | identical | |
| 2 counts | not identical: ELASTICITY_FORM_COUNT +2 | S3.2 (`_new_bilinear_form`) |
| 3 timings | not all neutral: 43 rows faster (S6.1, labelled assemble!), 8 slower | `reaction!` one label and `polygon_spaces` re-measured in section 5; the rest look like noise |
| 4 census | not equal: 39 base-only, 43 tip-only methods | S4.1, S4.2 and the files above |

Julia timing verdict was `clean`, so no figure above is labelled as under load.

## 5. Re-measure of two rows

`reaction! 1001² one label` and `polygon_spaces 400x360` again, on the same frozen trees,
the same child trimmed to those rows (plus `reaction!` two labels as a control), 4 threads,
default `-O`, alone, 10 alternating launches per arm. julia_slot verdict `clean` (load
1.96, AC power). Base spread is the lowest..highest of the 10 launch medians; bytes are the
lowest..highest over the launches, base / tip.

| row | policy | base ms (spread) | tip ms | ratio | tip vs spread | bytes base / tip |
|---|---|---|---:|---:|---|---|
| reaction! one label | Serial | 4.07 (4.04..4.46) | 5.48 | 1.346 | out | 0 / 0 |
| reaction! one label | Threaded | 4.83 (4.02..5.55) | 4.08 | 0.846 | in | 0 / 0 |
| reaction! one label | Polyester | 4.81 (4.02..5.52) | 5.41 | 1.124 | in | 0 / 0 |
| reaction! one label | ThreadTeams | 4.10 (4.02..5.42) | 5.42 | 1.321 | in | 0 / 0 |
| reaction! two labels (control) | all four | 5.99 to 6.06 | 5.99 to 6.12 | 0.997 to 1.014 | in | 0 / 0 |
| polygon_spaces | Serial | 91.6 (59.0..114.0) | 110.7 | 1.208 | in | 433.1..447.9 MB / 430.8..462.6 MB |
| polygon_spaces | Threaded | 70.6 (62.0..73.9) | 72.9 | 1.032 | in | 430.7..440.5 MB / 430.7..438.1 MB |
| polygon_spaces | Polyester | 66.8 (59.6..73.6) | 63.6 | 0.951 | in | 430.7..440.5 MB / 430.7..440.6 MB |
| polygon_spaces | ThreadTeams | 61.0 (60.2..66.8) | 63.8 | 1.046 | in | 430.7..435.6 MB / 430.7..433.2 MB |

`reaction!` one label reproduces in Serial and in no other way. Serial is 4.04..4.46 ms in
all 10 base launches and 5.42..5.56 ms in all 10 tip launches. The other three policies
show two modes, about 4.05 and about 5.4 ms, in both arms from launch to launch (Threaded
base 5 of 10 launches in the high mode, tip 4 of 10). So the 1.33 times slower mode exists
in the base too; in Serial the base always lands in the fast one and the tip in the slow
one. The two-label control does not move. This looks like process memory layout, not code
(#949), but I did not test that directly.

`polygon_spaces` does not reproduce. The launch medians spread over 59 to 128 ms in
Serial in both arms, and the tip median lies inside the base spread under all four
policies. The +5 MB in the first run does not either: bytes vary by up to 32 MB from
launch to launch in both arms.

Changed functions on each path (`git diff 1bb81d18..c3af17b8 -- src ext`, read along the
call chain, not profiled):

- `reaction!` (`src/postprocessing/reaction.jl`, unchanged): none of its callees changed.
  `_reaction_residual!`, `_marked_column_sweep!`, `_marker_points`, `_mask_hit` and
  `leaf_spaces_offsets` are all untouched. The nearest changes are `_mask_bit` added to
  `src/utils/marked_indices.jl` (S5.3, `3d307129`), which `reaction!` does not call, and the
  `MeshnD` `eltype` merge (S6.1, `bc7df695`), which compiles to the same body. Nothing on
  the path points at a subplan.
- `polygon_spaces` (`src/space/polygon_space.jl`):
  - `_with_rows`, new in `ghost_gridspace.jl` and called twice in `_polygon_spaces` where
    two direct `GhostGridSpace` constructor calls were (S5.5, `c3af17b8`). It copies the
    struct fields, so it adds no allocation of its own.
  - `_relation_closure(gpts, names, ...)`, `b` typed `AbstractVector` (S2.3, `e89de2ab`).
  - `_closure_data_eltype`, result asserted `::Type`, and `ndofs(::GhostGridSpace)`, result
    asserted `::Int` (S3.1, `b2c40b62`).
  - `_padded_axis` in `ghost_mesh.jl` (S3.1) has a result assertion too, on the padded
    branch only.
  - `_set_markers_regions!` (S3.1, same commit) builds the mesh markers, so it runs before
    the timed call.

  All of these are type annotations or a struct copy; none changes an algorithm.

Verdict for the two rows: `polygon_spaces` is neutral. `reaction!` one label in Serial is
1.35 times slower on every tip launch with no changed function on its path; it needs the
user's ruling on whether a layout-dependent mode is acceptable. S5.5 is not implicated by
either row.
