# The `!` functions and the 0 B table

Every function whose name ends in `!` in `src/` and `ext/BrambleThreadTeamsExt*`,
and whether a case of `test/zero_allocation_cases.jl` measures it under
`CpuThreadTeams` ([#1651](https://github.com/gpena/Bramble.jl/issues/1651)). An
`unmeasured` row needs a case, or a rule that says why it can have none.

`benchmark/bang_inventory.jl` writes this file. Do not edit it by hand. To write
it again, run this from the checkout root:

```
julia --startup-file=no --project=test --threads=2 benchmark/bang_inventory.jl
```

## How a row gets its class

The script reads the definitions from the source. A function is one name, with all
its methods, and a second name given to it by `const` has no row of its own. A
function defined inside another is listed apart from a top-level function of the
same name. The second column is the first definition, in `src/` when
there is one.

The table, `TEAM_CASES` included, runs three times with line coverage: at two
threads once building and calling every case and once only building them, and at
one thread, where the team runs the serial algorithm, counting the warm calls
alone. The row-parallel ILU cases need two threads and are left out of the third.
The classes are tried in this order:

1. `excluded`: the name is an entry of `EXCLUDED` in the table. This comes first,
   so an excluded function that a call runs is still listed here.
2. `measured`: a line of the function ran more often with the calls than without,
   or ran in a warm call at one thread. A method that another extension adds
   counts here and in the next class.
3. `setup only`: a line of it ran while the cases were built, and no call added
   to it.
4. `other policy` (only another execution policy reaches it), `device` (only a
   device reaches it), `AD only` (only an AD rule reaches it) and `build` (it runs
   only while an object is built, and no warm call can follow it): no case ran it
   and it matches a pattern below, by name, or by file when all its definitions
   match.
5. `unmeasured`: the rest, including any function the patterns cannot place.

| class | name pattern | file pattern | reason |
|:--|:--|:--|:--|
| other policy | `static\|polyester\|spawn\|^_(threaded\|batch)_\|^_serial_(?!partials)\|^_sweep_(linear_band_\|band_\|bilinear_)?colour!\|^_launch_(colour\|band)_replay!` | `(?!)` | a hook of `CpuSerial`, `CpuThreaded`, `CpuPolyester` or a static schedule |
| other policy | `^_jf_(value\|beta)_band_split!$` | `(?!)` | called from the `CpuPolyester` methods only |
| other policy | `^_replay_walk_line!$` | `(?!)` | `_WalkLines` is built for `CpuPolyester` only |
| other policy | `^_ghost_mf_(bands\|walk_band)!$` | `(?!)` | the cut list of the ghost product is empty unless `CpuThreaded` |
| other policy | `^_kron_lines!$` | `(?!)` | the line kernel of the generic Kronecker product, `CpuSerial` only |
| device | `^_gpu_\|_device\|^_launch_(?!(cut_)?(band_)?colour)\|^_offload_\|_mirror!\|^_copy_back!` | `src/utils/device_kernels\.jl` | a GPU or KernelAbstractions kernel, or what only a device launch reaches |
| device | `^_nonuniform_mesh1d_metrics!$` | `(?!)` | the fused mesh metrics of a device-backed mesh |
| device | `^_zero_fill!$` | `(?!)` | the masked projection on `DeviceLocality` only |
| device | `^_strain_(diag\|pair\|offdiag\|rows)` | `(?!)` | the strain run on `DeviceLocality`; the host runs `_strain_band!` |
| AD only | `tangent\|adjoint` | `src/utils/(adjoint_kernels\|graph_copy)\.jl` | a tangent, adjoint or graph-copy kernel of the AD rules |
| AD only | `^_ghost_mf_route_mul!$` | `(?!)` | called by the Enzyme rule of the ghost product only |
| build | `^(_kron_type_refs\|_gated_expr)!$` | `(?!)` | a helper of a generated function, run at compile time |
| build | `^_relocate!$` | `(?!)` | a helper of a macro, run while the macro expands |
| build | `^refill!$` | `(?!)` | a closure of the precompile workload |
| build | `^(accelerate_refactor\|mumps_refactor\|_default_refactor\|_fall_back_to_lu)!$` | `(?!)` | called by `refactor!`, which is in `EXCLUDED` |
| build | `^_seed_mesh1d_rng!$` | `(?!)` | seeds the draws of a mesh about to be built, for tests and benchmarks; `Random.seed!` allocates, so no case can measure it |

A pattern of `(?!)` matches nothing.

Three limits apply. `measured` says that one method ran, not all of them. At two
threads each case is called once, so a line that only the first call runs counts
too. The methods an `@operator_family` call generates share its line, so one that
runs marks all of them.

## Counts

| class | functions |
|:--|--:|
| measured | 400 |
| setup only | 66 |
| excluded | 23 |
| other policy | 51 |
| device | 33 |
| AD only | 52 |
| build | 7 |
| unmeasured | 0 |
| total | 632 |

## Functions

| function | first definition | class |
|:--|:--|:--|
| `assemble_add!` | src/assembly/assemble_add.jl:105 | measured |
| `_assemble_add_linear!` | src/assembly/assemble_add.jl:164 | measured |
| `_holds_coefficient!` | src/assembly/assembled_jacobian.jl:119 | setup only |
| `jacobian!` | src/assembly/assembled_jacobian.jl:393 | measured |
| `_jf_values!` | src/assembly/assembled_jacobian.jl:426 | measured |
| `_jf_betas!` | src/assembly/assembled_jacobian.jl:444 | measured |
| `_jf_value_outline!` | src/assembly/assembled_jacobian.jl:459 | measured |
| `_jf_beta_outline!` | src/assembly/assembled_jacobian.jl:460 | measured |
| `_jf_value_band_split!` | src/assembly/assembled_jacobian.jl:508 | other policy |
| `_jf_beta_band_split!` | src/assembly/assembled_jacobian.jl:519 | other policy |
| `_jf_value_band!` | src/assembly/assembled_jacobian.jl:536 | measured |
| `_jf_beta_band!` | src/assembly/assembled_jacobian.jl:567 | measured |
| `_zero_stored!` | src/assembly/bilinear.jl:212 | measured |
| `apply_dirichlet_labels!` | src/assembly/bilinear.jl:456 | measured |
| `_dirichlet_union!` | src/assembly/bilinear.jl:480 | measured |
| `assemble!` | src/assembly/bilinear.jl:583 | measured |
| `_assemble_bilinear!` | src/assembly/bilinear.jl:594 | measured |
| `assemble_parallel!` | src/assembly/bilinear.jl:651 | measured |
| `_assemble_bilinear_cached!` | src/assembly/bilinear_execution.jl:44 | measured |
| `_replay_segment!` | src/assembly/bilinear_execution.jl:162 | measured |
| `_record_bilinear_core!` | src/assembly/bilinear_execution.jl:215 | measured |
| `_replay_bilinear_core!` | src/assembly/bilinear_execution.jl:226 | measured |
| `_replay_unit!` | src/assembly/bilinear_execution.jl:473 | measured |
| `_replay_pair_unit!` | src/assembly/bilinear_execution.jl:475 | measured |
| `_assemble_bilinear_core_cached!` | src/assembly/bilinear_execution.jl:502 | measured |
| `_store_recording!` | src/assembly/bilinear_execution.jl:538 | measured |
| `_coord_walk!` | src/assembly/bilinear_pattern.jl:228 | measured |
| `_coordinates_to_positions!` | src/assembly/bilinear_pattern.jl:259 | measured |
| `_keep_pattern!` | src/assembly/bilinear_pattern.jl:402 | excluded |
| `_sink_entry!` | src/assembly/bilinear_replay_targets.jl:36 | measured |
| `_replay_point!` | src/assembly/bilinear_replay_targets.jl:89 | measured |
| `_replay_split_point!` | src/assembly/bilinear_replay_targets.jl:177 | measured |
| `_replay_walk_line!` | src/assembly/bilinear_replay_targets.jl:221 | other policy |
| `_sweep_point!` | src/assembly/bilinear_replay_targets.jl:267 | measured |
| `_sweep_unit!` | src/assembly/bilinear_replay_targets.jl:292 | measured |
| `_grow!` | src/assembly/bilinear_sinks.jl:54 | setup only |
| `_sink_point!` | src/assembly/bilinear_sinks.jl:113 | measured |
| `_coordinate!` | src/assembly/bilinear_sinks.jl:135 | measured |
| `_sweep_bands!` | src/assembly/bilinear_sweep.jl:40 | measured |
| `_sweep_points!` | src/assembly/bilinear_sweep.jl:44 | measured |
| `_static_band_colour!` | src/assembly/bilinear_sweep.jl:69 | other policy |
| `_launch_band_colour!` | src/assembly/bilinear_sweep.jl:71 | measured |
| `_serial_band_colour!` | src/assembly/bilinear_sweep.jl:81 | other policy |
| `_static_colour!` | src/assembly/bilinear_sweep.jl:91 | other policy |
| `_launch_colour!` | src/assembly/bilinear_sweep.jl:92 | measured |
| `_serial_colour!` | src/assembly/bilinear_sweep.jl:100 | other policy |
| `_threaded_bands!` | src/assembly/bilinear_sweep.jl:115 | other policy |
| `_threaded_bands_ref!` | src/assembly/bilinear_sweep.jl:117 | other policy |
| `_static_band_colour_ref!` | src/assembly/bilinear_sweep.jl:119 | other policy |
| `_static_cut_band_colour_ref!` | src/assembly/bilinear_sweep.jl:133 | other policy |
| `_static_cut_band_colour!` | src/assembly/bilinear_sweep.jl:135 | other policy |
| `_launch_cut_band_colour!` | src/assembly/bilinear_sweep.jl:140 | measured |
| `_serial_cut_band_colour!` | src/assembly/bilinear_sweep.jl:148 | other policy |
| `_cut_band!` | src/assembly/bilinear_sweep.jl:158 | measured |
| `_threaded_colour!` | src/assembly/bilinear_sweep.jl:168 | other policy |
| `_static_colour_ref!` | src/assembly/bilinear_sweep.jl:170 | other policy |
| `_team_bands_colour!` | src/assembly/bilinear_sweep.jl:179 | measured |
| `_team_band_colour!` | src/assembly/bilinear_sweep.jl:184 | measured |
| `_team_replay_band!` | src/assembly/bilinear_sweep.jl:202 | measured |
| `_team_cut_band_colour!` | src/assembly/bilinear_sweep.jl:213 | measured |
| `_team_colour!` | src/assembly/bilinear_sweep.jl:224 | measured |
| `_sweep_coloured!` | src/assembly/bilinear_sweep.jl:251 | measured |
| `_sweep_bilinear_colour!` | src/assembly/bilinear_sweep.jl:293 | other policy |
| `_batch_bilinear_colour_replay!` | src/assembly/bilinear_sweep.jl:322 | other policy |
| `_launch_colour_replay!` | src/assembly/bilinear_sweep.jl:352 | other policy |
| `_sweep_band_colour!` | src/assembly/bilinear_sweep.jl:373 | other policy |
| `_batch_bilinear_band_replay!` | src/assembly/bilinear_sweep.jl:406 | other policy |
| `_launch_band_replay!` | src/assembly/bilinear_sweep.jl:424 | other policy |
| `_sweep_bilinear_serial!` | src/assembly/bilinear_sweep.jl:442 | measured |
| `_sweep_bilinear!` | src/assembly/bilinear_sweep.jl:480 | measured |
| `_step_entry!` | src/assembly/bilinear_traversal.jl:163 | measured |
| `_step_entry_unguarded!` | src/assembly/bilinear_traversal.jl:196 | measured |
| `_factored_products!` | src/assembly/bilinear_traversal.jl:309 | excluded |
| `_factored_point!` | src/assembly/bilinear_traversal.jl:330 | excluded |
| `_factored_product!` | src/assembly/bilinear_traversal.jl:348 | measured |
| `_visit_guarded_region!` | src/assembly/bilinear_traversal.jl:566 | measured |
| `_visit_interior!` | src/assembly/bilinear_traversal.jl:599 | measured |
| `_visit_stencil!` | src/assembly/bilinear_traversal.jl:709 | measured |
| `dirichlet_bc!` | src/assembly/dirichlet_constraints.jl:328 | measured |
| `_dirichlet_bc_rows!` | src/assembly/dirichlet_constraints.jl:443 | measured |
| `_apply_conditions!` | src/assembly/dirichlet_constraints.jl:557 | measured |
| `_dirichlet_bc_indices!` | src/assembly/dirichlet_constraints.jl:582 | measured |
| `_dirichlet_bc_device!` | src/assembly/dirichlet_constraints.jl:614 | device |
| `_launch_dirichlet_rows_csr!` | src/assembly/dirichlet_constraints.jl:665 | device |
| `_dirichlet_bc_label!` | src/assembly/dirichlet_constraints.jl:697 | measured |
| `symmetrize!` | src/assembly/dirichlet_constraints.jl:715 | measured |
| `_symmetrize_union!` | src/assembly/dirichlet_constraints.jl:791 | measured |
| `_symmetrize_marked!` | src/assembly/dirichlet_constraints.jl:824 | measured |
| `_assemble_ghost!` | src/assembly/ghost_assembly_bilinear.jl:40 | measured |
| `_assemble_padded!` | src/assembly/ghost_assembly_bilinear.jl:78 | measured |
| `_reduce_band!` | src/assembly/ghost_assembly_bilinear.jl:104 | measured |
| `_rows_dirichlet!` | src/assembly/ghost_assembly_bilinear.jl:253 | measured |
| `_rows_conditions!` | src/assembly/ghost_assembly_bilinear.jl:263 | measured |
| `_rows_symmetrize!` | src/assembly/ghost_assembly_bilinear.jl:272 | measured |
| `_form_rows!` | src/assembly/ghost_assembly_bilinear.jl:281 | measured |
| `_assemble_pair!` | src/assembly/ghost_assembly_linear.jl:188 | measured |
| `_form_symmetrize!` | src/assembly/ghost_assembly_linear.jl:202 | measured |
| `_assemble_ghost_load!` | src/assembly/ghost_assembly_linear.jl:210 | measured |
| `_lifted_load_band!` | src/assembly/ghost_assembly_linear.jl:225 | measured |
| `_closure_transpose_mul!` | src/assembly/ghost_assembly_linear.jl:245 | measured |
| `project!` | src/assembly/ghost_composite.jl:393 | measured |
| `Rₕ!` | src/assembly/ghost_composite.jl:405 | measured |
| `avgₕ!` | src/assembly/ghost_composite.jl:409 | measured |
| `_component_rows!` | src/assembly/ghost_composite.jl:528 | measured |
| `_component_conditions!` | src/assembly/ghost_composite.jl:537 | measured |
| `_component_symmetrize!` | src/assembly/ghost_composite.jl:546 | measured |
| `lift!` | src/assembly/ghost_composite.jl:698 | measured |
| `_lift_components!` | src/assembly/ghost_composite.jl:731 | measured |
| `_lift_whole!` | src/assembly/ghost_composite.jl:793 | measured |
| `update_ghosts!` | src/assembly/ghost_composite.jl:980 | measured |
| `evaluate!` | src/assembly/ghost_contract.jl:156 | measured |
| `_polygon_moves!` | src/assembly/ghost_form_construction.jl:170 | setup only |
| `contribute!` | src/assembly/ghost_form_construction.jl:340 | excluded |
| `_ghost_kron_piece!` | src/assembly/ghost_kronecker.jl:77 | setup only |
| `mul!` | src/assembly/ghost_matrix_free.jl:128 | measured |
| `_ghost_mf_mul!` | src/assembly/ghost_matrix_free.jl:146 | measured |
| `_ghost_mf_apply!` | src/assembly/ghost_matrix_free.jl:188 | measured |
| `_ghost_mf_whole!` | src/assembly/ghost_matrix_free.jl:203 | measured |
| `_ghost_mf_cut!` | src/assembly/ghost_matrix_free.jl:215 | measured |
| `_ghost_mf_route_mul!` | src/assembly/ghost_matrix_free.jl:240 | AD only |
| `_ghost_mf_bands!` | src/assembly/ghost_matrix_free.jl:269 | other policy |
| `_ghost_mf_walk_band!` | src/assembly/ghost_matrix_free.jl:281 | other policy |
| `_closure_columns_band!` | src/assembly/ghost_matrix_free.jl:296 | measured |
| `_closure_columns_lines!` | src/assembly/ghost_matrix_free.jl:304 | measured |
| `_ghost_mf_out_band!` | src/assembly/ghost_matrix_free.jl:332 | measured |
| `_ghost_mf_out_rows!` | src/assembly/ghost_matrix_free.jl:340 | measured |
| `_relation_ghosts!` | src/assembly/ghost_relation_rows.jl:82 | setup only |
| `_one_sided_corner!` | src/assembly/ghost_relation_rows.jl:101 | excluded |
| `_one_sided_corners!` | src/assembly/ghost_relation_rows.jl:117 | setup only |
| `_coefficient_reach!` | src/assembly/jacobian_pattern.jl:80 | excluded |
| `_scalar_jacobian_term!` | src/assembly/jacobian_pattern.jl:224 | setup only |
| `_scalar_jacobian_walk!` | src/assembly/jacobian_pattern.jl:251 | excluded |
| `_push_point_dependencies!` | src/assembly/jacobian_pattern.jl:398 | setup only |
| `_push_point_dependency!` | src/assembly/jacobian_pattern.jl:431 | excluded |
| `_pattern_term_jacobian!` | src/assembly/jacobian_pattern.jl:460 | excluded |
| `_pattern_blocks_jacobian!` | src/assembly/jacobian_pattern.jl:535 | excluded |
| `_kron_type_refs!` | src/assembly/kronecker.jl:76 | setup only |
| `_kron_cached!` | src/assembly/kronecker.jl:600 | excluded |
| `_kron_piece!` | src/assembly/kronecker.jl:753 | setup only |
| `_kron_leaf!` | src/assembly/kronecker.jl:771 | setup only |
| `_kron_apply!` | src/assembly/kronecker_apply.jl:64 | measured |
| `_kron_fused!` | src/assembly/kronecker_apply.jl:108 | measured |
| `_kron_mul3!` | src/assembly/kronecker_apply.jl:128 | measured |
| `_kron_append!` | src/assembly/kronecker_apply.jl:234 | setup only |
| `_kron_append_half!` | src/assembly/kronecker_apply.jl:253 | setup only |
| `_kron_append_one!` | src/assembly/kronecker_apply.jl:256 | setup only |
| `_kron_block_leaf!` | src/assembly/kronecker_block.jl:77 | setup only |
| `_kron_push_block!` | src/assembly/kronecker_block.jl:163 | setup only |
| `_kron_blocks_apply!` | src/assembly/kronecker_block.jl:211 | measured |
| `_kron_line_product!` | src/assembly/kronecker_kernels.jl:235 | measured |
| `_kron_line_apply!` | src/assembly/kronecker_kernels.jl:260 | measured |
| `_kron_band_ends!` | src/assembly/kronecker_kernels.jl:324 | measured |
| `_kron_line_terms!` | src/assembly/kronecker_kernels.jl:347 | measured |
| `_kron_line_init!` | src/assembly/kronecker_kernels.jl:361 | measured |
| `_kron_lines!` | src/assembly/kronecker_kernels.jl:442 | other policy |
| `_kron_line_band!` | src/assembly/kronecker_kernels.jl:477 | measured |
| `_batch_kron_lines!` | src/assembly/kronecker_kernels.jl:512 | other policy |
| `_launch_kron_fused!` | src/assembly/kronecker_kernels.jl:584 | device |
| `apply_dirichlet_conditions!` | src/assembly/linear.jl:240 | measured |
| `_assemble_linear_core!` | src/assembly/linear.jl:306 | measured |
| `_route_terms!` | src/assembly/linear.jl:496 | measured |
| `_route_point_term!` | src/assembly/linear.jl:515 | measured |
| `_route_terms_parallel!` | src/assembly/linear.jl:596 | measured |
| `_scatter_linear_point!` | src/assembly/linear.jl:635 | measured |
| `_scatter_term!` | src/assembly/linear.jl:674 | measured |
| `_walk_term!` | src/assembly/linear.jl:680 | measured |
| `_assemble_linear_parallel_core!` | src/assembly/linear.jl:701 | measured |
| `_assemble_linear!` | src/assembly/linear.jl:756 | measured |
| `_assemble_linear_parallel!` | src/assembly/linear.jl:902 | measured |
| `_sweep_linear_band_colour!` | src/assembly/linear_sweeps.jl:93 | other policy |
| `_batch_linear_band_sweep!` | src/assembly/linear_sweeps.jl:121 | other policy |
| `_sweep_colour!` | src/assembly/linear_sweeps.jl:143 | other policy |
| `_batch_linear_colour_sweep!` | src/assembly/linear_sweeps.jl:158 | other policy |
| `_sweep_parallel!` | src/assembly/linear_sweeps.jl:178 | measured |
| `_sweep_rest!` | src/assembly/linear_sweeps.jl:186 | measured |
| `_mf_fill_mask!` | src/assembly/matrix_free.jl:339 | setup only |
| `_mf_sink_product!` | src/assembly/matrix_free.jl:387 | measured |
| `_mf_walked_mul!` | src/assembly/matrix_free.jl:436 | measured |
| `_mf_colour_mul!` | src/assembly/matrix_free.jl:462 | measured |
| `_mf_add_row!` | src/assembly/matrix_free.jl:495 | measured |
| `_mf_colour_update!` | src/assembly/matrix_free.jl:537 | measured |
| `_mf_rb_units!` | src/assembly/matrix_free.jl:553 | measured |
| `_mf_identity_rows!` | src/assembly/matrix_free.jl:560 | measured |
| `_mf_apply!` | src/assembly/matrix_free.jl:602 | setup only |
| `_mf_apply_parts!` | src/assembly/matrix_free.jl:609 | measured |
| `_mf_rb_unit!` | src/assembly/matrix_free.jl:662 | measured |
| `_mf_visit!` | src/assembly/matrix_free.jl:723 | measured |
| `_mf_visit_pair!` | src/assembly/matrix_free.jl:745 | measured |
| `_mf_walk!` | src/assembly/matrix_free_gather.jl:70 | measured |
| `_mf_rb_walk!` | src/assembly/matrix_free_gather.jl:92 | measured |
| `_mf_scatter_shell!` | src/assembly/matrix_free_gather.jl:133 | measured |
| `_mf_gather_unit!` | src/assembly/matrix_free_gather.jl:150 | measured |
| `_mf_gather!` | src/assembly/matrix_free_gather.jl:176 | measured |
| `_mf_gather_rows!` | src/assembly/matrix_free_gather.jl:223 | measured |
| `_mf_gather_colour_line!` | src/assembly/matrix_free_gather.jl:315 | measured |
| `_mf_gather_line!` | src/assembly/matrix_free_gather.jl:330 | measured |
| `_mf_row_sum!` | src/assembly/matrix_free_gather.jl:411 | measured |
| `_mf_guarded_row!` | src/assembly/matrix_free_gather.jl:426 | measured |
| `_mf_collect!` | src/assembly/matrix_free_threaded.jl:184 | excluded |
| `_mf_visit_band!` | src/assembly/matrix_free_threaded.jl:285 | measured |
| `_mf_visit_slab!` | src/assembly/matrix_free_threaded.jl:315 | measured |
| `_mf_visit_shell!` | src/assembly/matrix_free_threaded.jl:350 | measured |
| `_mf_piece!` | src/assembly/matrix_free_threaded.jl:374 | measured |
| `_mf_interior_piece!` | src/assembly/matrix_free_threaded.jl:397 | measured |
| `_mf_product!` | src/assembly/matrix_free_threaded.jl:408 | measured |
| `_mf_band_task!` | src/assembly/matrix_free_threaded.jl:429 | measured |
| `_mf_spawned_band!` | src/assembly/matrix_free_threaded.jl:501 | other policy |
| `_mf_rb_band_rows!` | src/assembly/matrix_free_threaded.jl:554 | measured |
| `_mf_run_bands!` | src/assembly/matrix_free_threaded.jl:583 | measured |
| `_batch_mf_bands!` | src/assembly/matrix_free_threaded.jl:597 | other policy |
| `_mf_spawn_bands!` | src/assembly/matrix_free_threaded.jl:645 | other policy |
| `_rank_one_mul!` | src/assembly/rank_one.jl:425 | measured |
| `_rank_one_alpha_zero!` | src/assembly/rank_one.jl:442 | measured |
| `_scale_only!` | src/assembly/rank_one.jl:463 | measured |
| `_functional_vector!` | src/assembly/rank_one.jl:562 | measured |
| `_zero_dirichlet_rows!` | src/assembly/rank_one.jl:679 | measured |
| `_symmetrize_rank_one!` | src/assembly/rank_one.jl:732 | measured |
| `_assemble_rank_one_pair!` | src/assembly/rank_one.jl:816 | measured |
| `_take_dirichlet_columns!` | src/assembly/rank_one.jl:846 | measured |
| `_take_leaf_columns!` | src/assembly/rank_one.jl:866 | measured |
| `_take_marked!` | src/assembly/rank_one.jl:881 | measured |
| `_scatter_add!` | src/assembly/scatter_seam.jl:74 | setup only |
| `_replay_add!` | src/assembly/scatter_seam.jl:114 | measured |
| `_flush_device_scatter!` | src/assembly/scatter_seam.jl:197 | measured |
| `_scatter_add_mirror!` | src/assembly/scatter_seam.jl:268 | device |
| `_scatter_point_terms!` | src/assembly/stencil_eval.jl:493 | measured |
| `_scatter_dirac_point!` | src/assembly/stencil_eval.jl:509 | measured |
| `_collect_scaled_terms!` | src/assembly/symmetry.jl:188 | excluded |
| `type_cached_assemble!` | src/assembly/type_cached_assemble.jl:92 | measured |
| `_type_cached_build!` | src/assembly/type_cached_assemble.jl:122 | setup only |
| `_type_cached_fill!` | src/assembly/type_cached_assemble.jl:135 | measured |
| `_visit_pieces!` | src/assembly/walk_rows.jl:208 | measured |
| `_lowered_sum_expr!` | src/ast/common.jl:814 | measured |
| `_bound_summands!` | src/ast/common.jl:829 | measured |
| `_gated_expr!` | src/ast/simplifier.jl:346 | build |
| `_refresh!` | src/mesh/ghost_mesh.jl:260 | setup only |
| `_store_markers!` | src/mesh/ghost_mesh.jl:497 | setup only |
| `_ensure_geometric_markers!` | src/mesh/ghost_mesh.jl:515 | setup only |
| `set_indices!` | src/mesh/interface.jl:223 | setup only |
| `markers!` | src/mesh/interface.jl:237 | setup only |
| `iterative_refinement!` | src/mesh/interface.jl:356 | excluded |
| `change_points!` | src/mesh/interface.jl:400 | excluded |
| `_levelset_close!` | src/mesh/levelset_grid.jl:262 | setup only |
| `_levelset_cyclic_solve!` | src/mesh/levelset_grid.jl:325 | setup only |
| `process_label_for_mesh!` | src/mesh/marker.jl:67 | setup only |
| `set_markers!` | src/mesh/marker.jl:156 | excluded |
| `_set_markers!` | src/mesh/marker.jl:163 | setup only |
| `_remark_markers!` | src/mesh/marker.jl:199 | setup only |
| `_default_geometric_marker!` | src/mesh/marker.jl:358 | setup only |
| `_mark_indices!` | src/mesh/marker.jl:388 | setup only |
| `_set_markers_symbols!` | src/mesh/marker.jl:402 | setup only |
| `__process_condition!` | src/mesh/marker.jl:433 | setup only |
| `_set_markers_conditions!` | src/mesh/marker.jl:466 | setup only |
| `_combined_mask!` | src/mesh/marker_masks.jl:33 | measured |
| `_set_state!` | src/mesh/mesh1d.jl:162 | setup only |
| `set_points!` | src/mesh/mesh1d.jl:483 | excluded |
| `_set_points!` | src/mesh/mesh1d.jl:495 | setup only |
| `_set_points_geometry!` | src/mesh/mesh1d.jl:589 | setup only |
| `_refine_indices_fill!` | src/mesh/mesh1d_build.jl:134 | setup only |
| `_commit_refined_points!` | src/mesh/mesh1d_build.jl:196 | setup only |
| `_refine_indices!` | src/mesh/mesh1d_build.jl:206 | setup only |
| `_change_points!` | src/mesh/mesh1d_build.jl:228 | setup only |
| `_launch_uniform_mesh1d_init!` | src/mesh/mesh1d_metrics.jl:46 | device |
| `_launch_nonuniform_mesh1d_metrics!` | src/mesh/mesh1d_metrics.jl:71 | device |
| `_launch_refine_indices!` | src/mesh/mesh1d_metrics.jl:87 | device |
| `_points!` | src/mesh/mesh1d_metrics.jl:90 | setup only |
| `half_points!` | src/mesh/mesh1d_metrics.jl:140 | setup only |
| `spacing!` | src/mesh/mesh1d_metrics.jl:158 | setup only |
| `half_spacing!` | src/mesh/mesh1d_metrics.jl:181 | setup only |
| `_nonuniform_mesh1d_metrics!` | src/mesh/mesh1d_metrics.jl:203 | device |
| `_fill_metrics!` | src/mesh/mesh1d_metrics.jl:215 | setup only |
| `_seed_mesh1d_rng!` | src/mesh/mesh1d_points.jl:27 | setup only |
| `_unseed_mesh1d_rng!` | src/mesh/mesh1d_points.jl:41 | measured |
| `_generate_random_points!` | src/mesh/mesh1d_points.jl:46 | setup only |
| `_draw_random_points!` | src/mesh/mesh1d_points.jl:54 | setup only |
| `_redraw_tied_points!` | src/mesh/mesh1d_points.jl:105 | setup only |
| `_stamp_submeshes!` | src/mesh/meshnd.jl:165 | setup only |
| `_close_grid!` | src/mesh/polygon_grid.jl:8 | setup only |
| `_closure_insert!` | src/mesh/polygon_grid.jl:205 | excluded |
| `_set_markers_regions!` | src/mesh/region_markers.jl:29 | setup only |
| `_label_region!` | src/mesh/region_markers.jl:43 | setup only |
| `_label_fitted!` | src/mesh/region_markers.jl:123 | setup only |
| `_launch_average_engine!` | src/operators/average.jl:51 | device |
| `_apply_averaged!` | src/operators/average.jl:71 | measured |
| `_averaged_unchecked!` | src/operators/average.jl:81 | measured |
| `_average_on!` | src/operators/average.jl:89 | measured |
| `_centered_average_engine!` | src/operators/average.jl:129 | measured |
| `_average_band!` | src/operators/average.jl:179 | measured |
| `_centered_average_band!` | src/operators/average.jl:209 | measured |
| `_average_band_adjoint!` | src/operators/average.jl:241 | AD only |
| `_centered_average_band_adjoint!` | src/operators/average.jl:277 | AD only |
| `_average_engine!` | src/operators/average.jl:298 | measured |
| `M₊ᵧ!` | src/operators/average.jl:405 | measured |
| `M₊₂!` | src/operators/average.jl:405 | measured |
| `M₊ₓ!` | src/operators/average.jl:405 | measured |
| `forward_average!` | src/operators/average.jl:405 | measured |
| `Mᵧ!` | src/operators/average.jl:416 | measured |
| `M₂!` | src/operators/average.jl:416 | measured |
| `Mₓ!` | src/operators/average.jl:416 | measured |
| `backward_average!` | src/operators/average.jl:416 | measured |
| `Mcᵧ!` | src/operators/average.jl:429 | measured |
| `Mc₂!` | src/operators/average.jl:429 | measured |
| `Mcₓ!` | src/operators/average.jl:429 | measured |
| `centered_average!` | src/operators/average.jl:429 | measured |
| `_launch_cell_average!` | src/operators/cell_average.jl:232 | device |
| `_device_project!` | src/operators/cell_average.jl:249 | measured |
| `diff₊ᵧ!` | src/operators/difference.jl:87 | measured |
| `diff₊₂!` | src/operators/difference.jl:87 | measured |
| `diff₊ₓ!` | src/operators/difference.jl:87 | measured |
| `forward_difference!` | src/operators/difference.jl:87 | measured |
| `D₊ᵧ!` | src/operators/difference.jl:97 | measured |
| `D₊₂!` | src/operators/difference.jl:97 | measured |
| `D₊ₓ!` | src/operators/difference.jl:97 | measured |
| `forward_finite_difference!` | src/operators/difference.jl:97 | measured |
| `backward_difference!` | src/operators/difference.jl:108 | measured |
| `diff₋ᵧ!` | src/operators/difference.jl:108 | measured |
| `diff₋₂!` | src/operators/difference.jl:108 | measured |
| `diff₋ₓ!` | src/operators/difference.jl:108 | measured |
| `D₋ᵧ!` | src/operators/difference.jl:118 | measured |
| `D₋₂!` | src/operators/difference.jl:118 | measured |
| `D₋ₓ!` | src/operators/difference.jl:118 | measured |
| `backward_finite_difference!` | src/operators/difference.jl:118 | measured |
| `D̃ᵧ!` | src/operators/difference.jl:138 | measured |
| `D̃₂!` | src/operators/difference.jl:138 | measured |
| `D̃ₓ!` | src/operators/difference.jl:138 | measured |
| `forward_star_difference!` | src/operators/difference.jl:138 | measured |
| `Dcᵧ!` | src/operators/difference.jl:174 | measured |
| `Dc₂!` | src/operators/difference.jl:174 | measured |
| `Dcₓ!` | src/operators/difference.jl:174 | measured |
| `centered_difference!` | src/operators/difference.jl:174 | measured |
| `D̽ᵧ!` | src/operators/difference.jl:211 | measured |
| `D̽₂!` | src/operators/difference.jl:211 | measured |
| `D̽ₓ!` | src/operators/difference.jl:211 | measured |
| `cross_weighted_difference!` | src/operators/difference.jl:211 | measured |
| `_apply_stencil!` | src/operators/difference_engine.jl:218 | measured |
| `_stencil_on!` | src/operators/difference_engine.jl:233 | measured |
| `_spaced_unchecked!` | src/operators/difference_engine.jl:296 | measured |
| `_apply_spaced!` | src/operators/difference_engine.jl:301 | measured |
| `_apply_unscaled!` | src/operators/difference_engine.jl:319 | measured |
| `_difference_engine!` | src/operators/difference_engine.jl:369 | measured |
| `_write!` | src/operators/difference_engine.jl:428 | measured |
| `_zero_slice!` | src/operators/difference_engine.jl:460 | measured |
| `_difference_band!` | src/operators/difference_engine.jl:496 | measured |
| `_difference_band_adjoint!` | src/operators/difference_engine.jl:648 | AD only |
| `_difference_spacing_adjoint!` | src/operators/difference_engine.jl:735 | AD only |
| `_difference_band_spacing_tangent!` | src/operators/difference_engine.jl:770 | AD only |
| `_launch_difference_onesided!` | src/operators/difference_engine.jl:838 | device |
| `_launch_difference_centered!` | src/operators/difference_engine.jl:855 | device |
| `_launch_stencil_engine!` | src/operators/difference_engine.jl:861 | device |
| `_ghost_facet_band!` | src/operators/ghost_vector_operators.jl:100 | measured |
| `_ghost_stencil_band!` | src/operators/ghost_vector_operators.jl:183 | measured |
| `_ghost_interior_band!` | src/operators/ghost_vector_operators.jl:190 | measured |
| `_ghost_stencil!` | src/operators/ghost_vector_operators.jl:195 | measured |
| `Δₕ!` | src/operators/ghost_vector_operators.jl:299 | measured |
| `πₕ!` | src/operators/interpolation.jl:434 | measured |
| `_πₕ!` | src/operators/interpolation.jl:440 | measured |
| `_interpolation_triplets!` | src/operators/interpolation.jl:546 | excluded |
| `jump!` | src/operators/jump.jl:60 | measured |
| `jumpᵧ!` | src/operators/jump.jl:64 | measured |
| `jump₂!` | src/operators/jump.jl:64 | measured |
| `jumpₓ!` | src/operators/jump.jl:64 | measured |
| `_fill_normal!` | src/operators/normal.jl:93 | setup only |
| `_zero_fill!` | src/operators/projection.jl:121 | device |
| `_device_masked_project!` | src/operators/projection.jl:171 | device |
| `_offload_project!` | src/operators/projection.jl:219 | device |
| `_copy_back!` | src/operators/projection.jl:238 | device |
| `_launch_restriction!` | src/operators/restriction.jl:183 | device |
| `_shift_engine!` | src/operators/shift.jl:27 | measured |
| `_shifted_unchecked!` | src/operators/shift.jl:46 | measured |
| `_apply_shifted!` | src/operators/shift.jl:51 | measured |
| `S₊ᵧ!` | src/operators/shift.jl:184 | measured |
| `S₊₂!` | src/operators/shift.jl:184 | measured |
| `S₊ₓ!` | src/operators/shift.jl:184 | measured |
| `forward_shift!` | src/operators/shift.jl:184 | measured |
| `S₋ᵧ!` | src/operators/shift.jl:199 | measured |
| `S₋₂!` | src/operators/shift.jl:199 | measured |
| `S₋ₓ!` | src/operators/shift.jl:199 | measured |
| `backward_shift!` | src/operators/shift.jl:199 | measured |
| `_apply_componentwise!` | src/operators/stencil.jl:193 | measured |
| `_relocate!` | src/operators/stencil.jl:299 | build |
| `_launch_fused_divergence!` | src/operators/vector_calculus.jl:37 | device |
| `_launch_fused_curl2d!` | src/operators/vector_calculus.jl:45 | device |
| `_launch_fused_curl3d!` | src/operators/vector_calculus.jl:53 | device |
| `_launch_fused_laplacian!` | src/operators/vector_calculus.jl:64 | device |
| `_launch_fused_strain_offdiag!` | src/operators/vector_calculus.jl:74 | device |
| `_accumulate_laplacian!` | src/operators/vector_calculus.jl:95 | measured |
| `divₕ!` | src/operators/vector_calculus.jl:291 | measured |
| `div₊ₕ!` | src/operators/vector_calculus.jl:307 | measured |
| `_divergence_entry!` | src/operators/vector_calculus.jl:311 | measured |
| `_divergence!` | src/operators/vector_calculus.jl:324 | measured |
| `_fused_band!` | src/operators/vector_calculus.jl:363 | measured |
| `_zero_slabs!` | src/operators/vector_calculus.jl:371 | measured |
| `_run_terms!` | src/operators/vector_calculus.jl:383 | measured |
| `_run_term!` | src/operators/vector_calculus.jl:389 | measured |
| `_fused_run!` | src/operators/vector_calculus.jl:397 | measured |
| `_accumulate_one!` | src/operators/vector_calculus.jl:403 | measured |
| `curlₕ!` | src/operators/vector_calculus.jl:486 | measured |
| `curl₊ₕ!` | src/operators/vector_calculus.jl:491 | measured |
| `_curl_entry!` | src/operators/vector_calculus.jl:497 | measured |
| `_curl!` | src/operators/vector_calculus.jl:503 | measured |
| `_curl_into!` | src/operators/vector_calculus.jl:517 | measured |
| `_laplacian_into!` | src/operators/vector_calculus.jl:648 | measured |
| `_laplacian_direction!` | src/operators/vector_calculus.jl:676 | measured |
| `_avg_inplace!` | src/operators/vector_calculus.jl:734 | measured |
| `_strain_diag!` | src/operators/vector_calculus.jl:768 | device |
| `_strain_diag_on!` | src/operators/vector_calculus.jl:779 | device |
| `_strain_pair!` | src/operators/vector_calculus.jl:787 | device |
| `_strain_pair_into!` | src/operators/vector_calculus.jl:793 | device |
| `_strain_offdiag!` | src/operators/vector_calculus.jl:829 | device |
| `_strain_rows!` | src/operators/vector_calculus.jl:837 | device |
| `_strain_band!` | src/operators/vector_calculus.jl:867 | measured |
| `_strain_band_rows!` | src/operators/vector_calculus.jl:874 | measured |
| `_strain_band_pairs!` | src/operators/vector_calculus.jl:884 | measured |
| `_strain_band_halves!` | src/operators/vector_calculus.jl:899 | measured |
| `_strain_avg_along!` | src/operators/vector_calculus.jl:917 | measured |
| `_strain_halo_avg!` | src/operators/vector_calculus.jl:947 | measured |
| `_strain_band_mean!` | src/operators/vector_calculus.jl:979 | measured |
| `_strain_run!` | src/operators/vector_calculus.jl:1008 | measured |
| `εₕ!` | src/operators/vector_calculus.jl:1078 | measured |
| `_strain_entry!` | src/operators/vector_calculus.jl:1082 | measured |
| `∇cₕ!` | src/operators/vector_calculus_variants.jl:62 | measured |
| `_gradient_unchecked!` | src/operators/vector_calculus_variants.jl:90 | measured |
| `_gradient_componentwise!` | src/operators/vector_calculus_variants.jl:112 | measured |
| `_gradient_leaves!` | src/operators/vector_calculus_variants.jl:140 | measured |
| `divcₕ!` | src/operators/vector_calculus_variants.jl:178 | measured |
| `curlcₕ!` | src/operators/vector_calculus_variants.jl:212 | measured |
| `εcₕ!` | src/operators/vector_calculus_variants.jl:249 | measured |
| `∇̃ₕ!` | src/operators/vector_calculus_variants.jl:294 | measured |
| `diṽₕ!` | src/operators/vector_calculus_variants.jl:335 | measured |
| `curl̃ₕ!` | src/operators/vector_calculus_variants.jl:370 | measured |
| `ε₊ₕ!` | src/operators/vector_calculus_variants.jl:408 | measured |
| `∇̽ₕ!` | src/operators/vector_calculus_variants.jl:458 | measured |
| `div̽ₕ!` | src/operators/vector_calculus_variants.jl:498 | measured |
| `curl̽ₕ!` | src/operators/vector_calculus_variants.jl:533 | measured |
| `ε̽ₕ!` | src/operators/vector_calculus_variants.jl:571 | measured |
| `_marked_column_sweep!` | src/postprocessing/reaction.jl:188 | measured |
| `_reaction_residual!` | src/postprocessing/reaction.jl:292 | measured |
| `reaction!` | src/postprocessing/reaction.jl:430 | measured |
| `_reaction_density_over_leaves!` | src/postprocessing/reaction.jl:461 | measured |
| `reaction_density!` | src/postprocessing/reaction.jl:538 | measured |
| `refill!` | src/precompile/form_sessions.jl:585 | build |
| `_sync_state!` | src/problems/ghost_semidiscrete.jl:68 | measured |
| `_assemble_source!` | src/problems/ghost_semidiscrete.jl:189 | measured |
| `_ghost_affine!` | src/problems/ghost_semidiscrete.jl:193 | measured |
| `_apply_initial_constraints!` | src/problems/ghost_semidiscrete.jl:219 | measured |
| `_reassemble_operator!` | src/problems/ghost_semidiscrete.jl:223 | measured |
| `_fetch_or_build!` | src/problems/semidiscrete.jl:399 | measured |
| `_sd_refill_coefficients!` | src/problems/semidiscrete.jl:628 | measured |
| `_step_prelude!` | src/problems/semidiscrete.jl:665 | measured |
| `_update_coefficients!` | src/problems/semidiscrete.jl:713 | measured |
| `_refresh_operator!` | src/problems/semidiscrete.jl:764 | measured |
| `_reassemble_cached!` | src/problems/semidiscrete.jl:796 | measured |
| `_sd_jacobian!` | src/problems/semidiscrete.jl:840 | measured |
| `_negate_into!` | src/problems/semidiscrete.jl:859 | measured |
| `_negate_into_generic!` | src/problems/semidiscrete.jl:872 | measured |
| `_rhs_spmv!` | src/problems/semidiscrete_rhs.jl:199 | measured |
| `_csr_spmv!` | src/problems/semidiscrete_rhs.jl:209 | measured |
| `_team_csr_spmv!` | src/problems/semidiscrete_rhs.jl:240 | measured |
| `_batch_csr_spmv!` | src/problems/semidiscrete_rhs.jl:265 | other policy |
| `accelerate_refactor!` | src/solvers/accelerate_solver.jl:215 | build |
| `ldiv!` | src/solvers/chebyshev.jl:196 | measured |
| `_chebyshev_ldiv!` | src/solvers/chebyshev.jl:207 | measured |
| `_chebyshev!` | src/solvers/chebyshev.jl:223 | measured |
| `_lanczos!` | src/solvers/chebyshev.jl:404 | setup only |
| `_lanczos_precondition!` | src/solvers/chebyshev.jl:434 | setup only |
| `_scratch!` | src/solvers/default_factorization.jl:77 | measured |
| `_ldiv!` | src/solvers/default_factorization.jl:199 | measured |
| `_umfpack_ldiv!` | src/solvers/default_factorization.jl:214 | measured |
| `_fall_back_to_lu!` | src/solvers/default_factorization.jl:277 | build |
| `_default_refactor!` | src/solvers/default_factorization.jl:300 | build |
| `fdm_factorize!` | src/solvers/fdm.jl:203 | excluded |
| `fdm_solve!` | src/solvers/fdm.jl:227 | measured |
| `_node_kernel!` | src/solvers/ghost_gauge.jl:170 | excluded |
| `v_cycle!` | src/solvers/gmg_cycles.jl:454 | measured |
| `w_cycle!` | src/solvers/gmg_cycles.jl:504 | measured |
| `fmg!` | src/solvers/gmg_cycles.jl:560 | measured |
| `_gmg_ldiv!` | src/solvers/gmg_cycles.jl:577 | measured |
| `_gmg_run!` | src/solvers/gmg_cycles.jl:598 | measured |
| `_gmg_cycle!` | src/solvers/gmg_cycles.jl:607 | measured |
| `_gmg_post_smooth!` | src/solvers/gmg_cycles.jl:633 | measured |
| `_gmg_coarse_solve!` | src/solvers/gmg_cycles.jl:638 | measured |
| `_gmg_fmg!` | src/solvers/gmg_cycles.jl:646 | measured |
| `_gmg_prolongate!` | src/solvers/gmg_ghost.jl:158 | measured |
| `_gmg_restrict!` | src/solvers/gmg_ghost.jl:159 | measured |
| `_gmg_scatter!` | src/solvers/gmg_ghost.jl:179 | measured |
| `_gmg_gather!` | src/solvers/gmg_ghost.jl:186 | measured |
| `smooth!` | src/solvers/gmg_smoothers.jl:596 | measured |
| `_jacobi_sweeps!` | src/solvers/gmg_smoothers.jl:602 | measured |
| `_chebyshev_sweep!` | src/solvers/gmg_smoothers.jl:615 | measured |
| `_rb_sweeps!` | src/solvers/gmg_smoothers.jl:625 | measured |
| `_rb_half_sweep!` | src/solvers/gmg_smoothers.jl:638 | measured |
| `_rb_update_pass!` | src/solvers/gmg_smoothers.jl:653 | measured |
| `_rb_update_band!` | src/solvers/gmg_smoothers.jl:664 | measured |
| `_rb_identity_update!` | src/solvers/gmg_smoothers.jl:685 | measured |
| `_smooth!` | src/solvers/gmg_smoothers.jl:701 | measured |
| `_residual!` | src/solvers/gmg_smoothers.jl:707 | measured |
| `_rb_update!` | src/solvers/gmg_smoothers.jl:716 | measured |
| `prolongate!` | src/solvers/gmg_transfer.jl:75 | measured |
| `coarsen!` | src/solvers/gmg_transfer.jl:137 | excluded |
| `_gmg_inject_band!` | src/solvers/gmg_transfer.jl:204 | measured |
| `_gmg_odd_planes_band!` | src/solvers/gmg_transfer.jl:219 | measured |
| `_gmg_axis_band!` | src/solvers/gmg_transfer.jl:232 | measured |
| `_gmg_coarsen_band!` | src/solvers/gmg_transfer.jl:271 | measured |
| `_gmg_coarsen_point!` | src/solvers/gmg_transfer.jl:306 | measured |
| `_ic0_factor!` | src/solvers/ic_preconditioner.jl:143 | measured |
| `ic0!` | src/solvers/ic_preconditioner.jl:204 | measured |
| `_ldiv_start!` | src/solvers/ic_preconditioner.jl:257 | measured |
| `_ilu0_factor!` | src/solvers/ilu_preconditioner.jl:59 | measured |
| `ilu0!` | src/solvers/ilu_preconditioner.jl:105 | measured |
| `_ilu_factor_row!` | src/solvers/ilu_rows.jl:202 | measured |
| `_ilu_forward_row!` | src/solvers/ilu_rows.jl:224 | measured |
| `_ilu_backward_row!` | src/solvers/ilu_rows.jl:235 | measured |
| `_ilu_factor_band!` | src/solvers/ilu_rows.jl:248 | measured |
| `_ilu_forward_band!` | src/solvers/ilu_rows.jl:255 | measured |
| `_ilu_backward_band!` | src/solvers/ilu_rows.jl:262 | measured |
| `_ilu_sweep!` | src/solvers/ilu_rows.jl:281 | measured |
| `_ilu0_refactor!` | src/solvers/ilu_rows.jl:303 | measured |
| `_kept!` | src/solvers/matrix_free_preconditioners.jl:57 | measured |
| `_ldiv_by_parts!` | src/solvers/matrix_free_preconditioners.jl:97 | measured |
| `_split_parts!` | src/solvers/matrix_free_preconditioners.jl:198 | measured |
| `_join_parts!` | src/solvers/matrix_free_preconditioners.jl:225 | measured |
| `_read_block!` | src/solvers/matrix_free_preconditioners.jl:251 | measured |
| `_write_block!` | src/solvers/matrix_free_preconditioners.jl:260 | measured |
| `_apply_by_parts!` | src/solvers/matrix_free_preconditioners.jl:280 | measured |
| `_run_by_parts!` | src/solvers/matrix_free_preconditioners.jl:319 | measured |
| `_complex_pair_by_parts!` | src/solvers/matrix_free_preconditioners.jl:334 | measured |
| `_pair_by_parts!` | src/solvers/matrix_free_preconditioners.jl:359 | measured |
| `_diagonal_walk!` | src/solvers/matrix_free_preconditioners.jl:694 | setup only |
| `_diagonal_band_task!` | src/solvers/matrix_free_preconditioners.jl:704 | setup only |
| `_reduced_diagonal_walk!` | src/solvers/matrix_free_preconditioners.jl:720 | setup only |
| `_reduced_band_task!` | src/solvers/matrix_free_preconditioners.jl:734 | setup only |
| `_sum_parts_band!` | src/solvers/matrix_free_preconditioners.jl:745 | setup only |
| `mumps_refactor!` | src/solvers/mumps_solver.jl:148 | build |
| `_release!` | src/solvers/sparse_solvers.jl:161 | measured |
| `refactor!` | src/solvers/sparse_solvers.jl:242 | excluded |
| `_static_band_partials!` | src/space/dot_kernels.jl:116 | other policy |
| `_lift_affine!` | src/space/ghost_gridspace.jl:262 | measured |
| `_time_data!` | src/space/ghost_gridspace.jl:323 | measured |
| `_time_groups!` | src/space/ghost_gridspace.jl:331 | measured |
| `_lift_values!` | src/space/ghost_gridspace.jl:651 | measured |
| `_lift_band!` | src/space/ghost_gridspace.jl:708 | measured |
| `_lift_time_band!` | src/space/ghost_gridspace.jl:718 | measured |
| `_csc_columns_band!` | src/space/ghost_gridspace.jl:730 | measured |
| `setindex!` | src/space/ghost_vector.jl:108 | measured |
| `_ghost_update_band!` | src/space/ghost_vector.jl:278 | measured |
| `_ghost_update_time_band!` | src/space/ghost_vector.jl:290 | measured |
| `_polygon_restrict!` | src/space/polygon_space.jl:160 | measured |
| `_innerplus_weights!` | src/space/scalar_gridspace.jl:659 | setup only |
| `fill!` | src/space/vectorelement.jl:83 | setup only |
| `copyto!` | src/space/vectorelement.jl:436 | measured |
| `_broadcast_copyto!` | src/space/vectorelement.jl:465 | measured |
| `_threaded_broadcast!` | src/space/vectorelement.jl:497 | other policy |
| `_static_broadcast_ref!` | src/space/vectorelement.jl:507 | other policy |
| `_broadcast_band!` | src/space/vectorelement.jl:510 | measured |
| `_team_bands!` | src/space/vectorelement.jl:522 | measured |
| `_polyester_broadcast!` | src/space/vectorelement.jl:529 | other policy |
| `_batch_broadcast!` | src/space/vectorelement.jl:541 | other policy |
| `_asm_add_output!` | src/utils/adjoint_kernels.jl:139 | AD only |
| `_store_lanes!` | src/utils/adjoint_kernels.jl:210 | AD only |
| `_dot_tangent_band!` | src/utils/adjoint_kernels.jl:219 | AD only |
| `_adjoint_band!` | src/utils/adjoint_kernels.jl:239 | AD only |
| `_adjoint_lanes!` | src/utils/adjoint_kernels.jl:253 | AD only |
| `_dot_adjoint_band!` | src/utils/adjoint_kernels.jl:260 | AD only |
| `_factor_adjoint!` | src/utils/adjoint_kernels.jl:283 | AD only |
| `_factor_adjoint_lane!` | src/utils/adjoint_kernels.jl:291 | AD only |
| `_factor_adjoint_lanes!` | src/utils/adjoint_kernels.jl:294 | AD only |
| `_dot_factor_band!` | src/utils/adjoint_kernels.jl:301 | AD only |
| `_dot_adjoints!` | src/utils/adjoint_kernels.jl:309 | AD only |
| `_csr_tangent_lane!` | src/utils/adjoint_kernels.jl:417 | AD only |
| `_csr_tangent_row!` | src/utils/adjoint_kernels.jl:428 | AD only |
| `_csr_forward!` | src/utils/adjoint_kernels.jl:434 | AD only |
| `_csr_gather_lane!` | src/utils/adjoint_kernels.jl:442 | AD only |
| `_csr_gather_column!` | src/utils/adjoint_kernels.jl:452 | AD only |
| `_csr_values_lane!` | src/utils/adjoint_kernels.jl:458 | AD only |
| `_csr_values_row!` | src/utils/adjoint_kernels.jl:467 | AD only |
| `_csr_reverse!` | src/utils/adjoint_kernels.jl:472 | AD only |
| `_kron_factor_tangents!` | src/utils/adjoint_kernels.jl:590 | AD only |
| `_kron_factor_cotangent!` | src/utils/adjoint_kernels.jl:622 | AD only |
| `_kron_diag_row_cotangent!` | src/utils/adjoint_kernels.jl:627 | AD only |
| `_kron_csc_row_cotangent!` | src/utils/adjoint_kernels.jl:638 | AD only |
| `_kron_sweep_row_cotangent!` | src/utils/adjoint_kernels.jl:650 | AD only |
| `_kron_band_row_cotangent!` | src/utils/adjoint_kernels.jl:663 | AD only |
| `_kron_factor_adjoints!` | src/utils/adjoint_kernels.jl:675 | AD only |
| `_kron_axpy_band!` | src/utils/adjoint_kernels.jl:694 | AD only |
| `_kron_axpy!` | src/utils/adjoint_kernels.jl:702 | AD only |
| `_kron_dot_part!` | src/utils/adjoint_kernels.jl:715 | AD only |
| `_fill_slab!` | src/utils/adjoint_kernels.jl:761 | AD only |
| `_fill_scatter_slab!` | src/utils/adjoint_kernels.jl:784 | AD only |
| `_mask_dead!` | src/utils/adjoint_kernels.jl:838 | AD only |
| `_asm_scatter_bands!` | src/utils/adjoint_kernels.jl:944 | AD only |
| `_batch_split_expr!` | src/utils/batch_split.jl:90 | measured |
| `_batch_slot_types!` | src/utils/batch_split.jl:157 | measured |
| `_batch_splits!` | src/utils/batch_split.jl:194 | measured |
| `_launch_spmv_csr!` | src/utils/device_kernels.jl:103 | device |
| `_launch_spmm_csr!` | src/utils/device_kernels.jl:124 | device |
| `_fill_copy!` | src/utils/graph_copy.jl:82 | AD only |
| `_accumulate!` | src/utils/graph_copy.jl:113 | AD only |
| `_accumulate_node!` | src/utils/graph_copy.jl:124 | AD only |
| `_seed_fill!` | src/utils/graph_copy.jl:316 | AD only |
| `_merge_shadows!` | src/utils/graph_copy.jl:338 | AD only |
| `_merge_object!` | src/utils/graph_copy.jl:355 | AD only |
| `_merge_band!` | src/utils/graph_copy.jl:394 | AD only |
| `_zero_lane!` | src/utils/graph_copy.jl:459 | AD only |
| `_zero_slab!` | src/utils/graph_copy.jl:487 | AD only |
| `_difference_tangent!` | src/utils/graph_copy.jl:496 | AD only |
| `_difference_adjoint!` | src/utils/graph_copy.jl:508 | AD only |
| `_average_tangent!` | src/utils/graph_copy.jl:518 | AD only |
| `_entered!` | src/utils/graph_copy.jl:545 | AD only |
| `_team_chunks!` | src/utils/team.jl:25 | measured |
| `_run_bands!` | src/utils/team.jl:57 | measured |
| `_team_partials!` | src/utils/team.jl:66 | measured |
| `_team_for!` | src/utils/team.jl:119 | measured |
| `_team_slabs!` | src/utils/team.jl:137 | measured |
| `_sweep_for!` | src/utils/threading.jl:34 | measured |
| `_gpu_for!` | src/utils/threading.jl:158 | device |
| `_gpu_scatter_for!` | src/utils/threading.jl:171 | device |
| `_batch_for!` | src/utils/threading.jl:208 | other policy |
| `_batch_axis_for!` | src/utils/threading.jl:228 | other policy |
| `_static_partials!` | src/utils/threading.jl:337 | other policy |
| `_serial_partials!` | src/utils/threading.jl:344 | measured |
| `_static_bands!` | src/utils/threading.jl:359 | other policy |
| `_serial_bands!` | src/utils/threading.jl:366 | other policy |
| `_spawn_bands!` | src/utils/threading.jl:381 | other policy |
| `_batch_run_bands!` | src/utils/threading.jl:414 | other policy |
| `_threaded_for!` | src/utils/threading.jl:459 | other policy |
| `_static_for_ref!` | src/utils/threading.jl:464 | other policy |
| `_static_for!` | src/utils/threading.jl:465 | other policy |
| `_serial_for!` | src/utils/threading.jl:484 | other policy |
| `_threaded_axis_for!` | src/utils/threading.jl:572 | other policy |
| `_write_components!` | src/utils/threading.jl:605 | measured |
| `_sweep_scatter_for!` | src/utils/threading.jl:653 | measured |
| `_batch_scatter_for!` | src/utils/threading.jl:675 | other policy |
