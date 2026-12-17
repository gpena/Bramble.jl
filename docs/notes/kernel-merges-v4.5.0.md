# Kernel merges: every gpena/Bramble.jl#949 item and its verdict

#949 asked for the kernels written two or three times to be merged where an A/B shows no
loss. This note records each item once: the ten merges done in v4.5.0 (S7.1 to S7.10), the
items merged earlier, and the two kept apart on purpose. Each merge was timed against main
before it was kept; one that could not match main would have been reverted and recorded as
abandoned. None was.

## How the merges were measured

- Base is main at `637e4e78`; branch is the v4.5.0 tip. The S7.3, S7.8, S7.9 and S7.10 runs
  used branch `0450d75b` on the macbook.
- 2 threads, default `-O`, one row per kernel. Arms run in alternating child launches: 5
  launches, and 9 for the rows the 5 did not settle.
- Output bits equal across arms on every row. Allocations equal, 0 B where noted.
- Verdict rule, as in v4.4.0: neutral means every branch launch median lies inside the base's
  launch spread, faster means every one lies below it. A mixed row is `none` in the plan's
  evidence; a merge keeps it when the branch median sits at or under the base's slowest
  launch, and the table counts it as neutral.
- Figures are medians in ms, base then branch, with the ratio branch/base. Single-machine
  figures: re-measure before relying on them.

## The ten merges

| Step | Function | Merge | Verdict | Figures (base, branch, ratio) |
|---|---|---|---|---|
| S7.1 | `_difference_engine!` | Serial one-sided and centered bodies call the band kernel with one band; 867 to 817 lines | neutral, one row faster | `m_diff_onesided_2d` 0.3328, 0.3331; `m_diff_centered_2d` 0.941 (5 launches, faster); `m_diff_onesided_3d` 0.7562, 0.7496; `m_diff_centered_3d` 1.1838, 1.1273 (0.952, none, keeps) |
| S7.2 | `_shift_band!` | Gone; shifts run on `_average_band!` with a type-level select, so `1*x + 0*y` never meets Inf or NaN | neutral | `m_average_2d` 0.2983, 0.2970; `m_average_2d_threaded` 1.003; `m_shift_2d` 0.2745, 0.2775 (1.011); `m_shift_2d_threaded` 0.2548, 0.2546 |
| S7.3 | `_avg_backward_inplace!`, `_avg_forward_inplace!` | One `_avg_inplace!` takes the direction; serves `εₕ!` and `ε₊ₕ!` | neutral | `m_strain_2d` 1.009 (branch 0.7222 at or under base slowest 0.7271); `m_strain_plus_2d` 1.003 (0.3842, 0.3879); 0 B |
| S7.4 | `_csc_columns_band!` | One `_csc_column_contract` serves the lift and the three ghost-update bands, which keep their names | neutral | `m_ghost_lift` 0.0629, 0.0631 (540 768 B both); `m_ghost_update` 0.0023, 0.0023 (0.982); `m_ghost_update_time` 0.0051, 0.0051 |
| S7.5 | `_sweep_scatter_for!` | Source half rides the plain sweep runners, as the extension half did since #1067 | neutral | `m_scatter_threaded` 4.4993, 4.5023 (1.001, 1760 B both); `m_scatter_teams` 4.4650, 4.4677 (0 B) |
| S7.6 | `_separable_dot_driver` | One driver for CpuThreaded, CpuThreadTeams and CpuPolyester; the serial `_dot` stays apart | neutral | `m_dot_serial` 0.2162, 0.2163; `m_dot_threaded` 0.1364, 0.1355; `m_dot_teams` 0.1114, 0.1113; `m_dot_polyester` 0.1109, 0.1105 |
| S7.7 | `_via_host_mirror` | Replaces three device copy-run-copy-back splits; the linear `assemble_add!` pair has one body | neutral | `m_assemble_add_linear` 0.4003, 0.4001 (5 launches, 0 B) |
| S7.8 | `_checked_data` | Replaces the GMG, Chebyshev and matrix-free preconditioner prologues; one 2-argument `ldiv!` | neutral | `m_gmg_ldiv` 1.000 (2.952 at or under 3.012); `m_chebyshev_ldiv` 1.002, 0.997 (0.7156, 0.7332); `m_mf_preconditioner_ldiv` 0.995, 1.001 (0.01656, 0.0166) |
| S7.9 | `_step_prelude!` | Replaces the residual, `jacobian!` and RHS preludes | neutral | `m_semidiscrete_residual` 1.001, 1.004; `m_semidiscrete_jacobian` 0.978, 0.997; `m_semidiscrete_rhs` 1.013, then 1.111 over 9 launches because the base alternates between about 0.30 and 0.335 (branch 0.3354 at or under base slowest 0.3357); alone over 9 launches 0.3346, 0.3357 (1.003) |
| S7.10 | `_each_marker_point` | One marker resolver, one spacing forwarder per concept, the mesh call twins merged | neutral | `m_marker_points` 1.010 (5 launches); `m_mesh_spacing` 1.008 (5), 1.002 (9) |

Notes on single rows:

- S7.7: the first A/B read 3.2 times slower. The cause was an earlier step (S2.4, commit
  `d60735ba`), found by bisecting and fixed in `336e9e7d`. The figure above is the re-timing
  after the fix.
- S7.9: `jacobian!` now rejects a `u` the state cannot hold with an `ArgumentError`; before,
  the same input failed inside `copyto!`.
- S7.10: `dirichlet_constraints.jl` needed no change; it holds no marker resolution.

## Merged earlier

| Item | Commits | Verdict and where recorded |
|---|---|---|
| Engines re-implementing `_run_bands!` | `8afd5255` (#1039), `c9295ad0` | merged; A/B in `simplification-v4.4.0-part2.md` |
| `_accumulate_backward!`, `_accumulate_forward!` | `357d108d` (#1063) | merged; A/B in `simplification-v4.4.0-part2.md` |
| Matrix and node weight tables | `ec455d05`, `a128c412` (#1037) | merged; `JumpNode` and `SecondDifference` keep their own |
| Bilinear `assemble_add!` forwards | `0f928470` (#1059) | bitwise; the linear pair is S7.7 above |
| `eltype` and mesh call duplicates | `bc7df695` (#1322) | merged; the call twins finished in S7.10 |
| Constraint carriers | `a175555c` (#1264) | bitwise |
| `_sweep_scatter_for!` extension half | `0f3562c9` (#1067) | neutral; the source half is S7.5 |
| `_dot_masked` | `eb871055`, `9b75c743` (#1072) | merged; the serial masked dot stays inline on purpose (`b43cc1bb`) |
| `MarkedIndicesUnion` offset | `9b643104` (#1072) | merged; dismissal recorded |
| Eight device projection kernels | `b78e4de7` (#1043) | merged; A/B in the v4.4.0 device-kernels plan |

## Kept apart on purpose

- `shift_stencil`'s `Val` and `Int` delta forms (`src/ast/common.jl`) stay separate. The leaf
  stencil reaches the `Val` form at one site and two other callers reach the `Int` form, which
  was chosen so those two share one compiled instance. Each form is three lines; the pair was
  never timed, since merging them gains little.
- The Polyester masked-words band (`_separable_masked_band` in
  `ext/BramblePolyesterExt/batch_reductions.jl`) stays apart from `_dot_masked_band` in
  `src/space/dot_kernels.jl`. Calling the shared term helper from the `@batch` body ran the
  boundary-mask reduction about 6% slower at 2 threads on 401², so the loop stays spelled out,
  with a comment above it saying why.
