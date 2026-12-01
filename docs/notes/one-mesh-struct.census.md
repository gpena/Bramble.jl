# One mesh struct: census of the old families (#787, S1)

Read at `main 4c955b31` (the v4.3.0 release merge), in `~/worktrees/Bramble/one-mesh-787-docs`.
This is subplan S1 of `.claude/plans/one-mesh-787.md`. It changes no source file. It gives every
function with a method on `Mesh1D`, `MeshnD` or their states a verdict under the layout fixed in
the plan's "Prototype interface", and lists what the unified `Mesh{D}` has to keep working.

The layout under judgement:

- `Bramble._Axis{VT}` holds one axis's `pts`, `half_pts`, `half_spacings`, `spacings`,
  `collapsed` and `uniform`.
- `Bramble.MeshState{D, BT, T, AX, WT}` is immutable: `set`, `backend`, `axes::NTuple{D, _Axis}`,
  `words`, `version`, `uid`. It has no `indices` field (#1073).
- `Bramble.Mesh{D, S}` is mutable and stores one state. Every mutation stores a new state with
  `version + 1`.
- `Ωₕ(d)` on a `Mesh` is a live, read-only axis view, an `AbstractMeshType{1}`. A mutator called
  on it throws an `ArgumentError` naming `set_points!(Ωₕ, d, pts)`. `_walk_mesh(Ωₕ)(d)` is the
  immutable axis data.

## How this was read

The function list comes from reflection, not from reading: every method of a name in
`names(Bramble; all = true)` whose module is `Bramble` and whose signature matches
`\b_?(Mesh1D|MeshnD)(State|Like)?\b`. It gives 80 functions and 150 methods in 11 files
(counts in the first table). Rows are keyed by function, with no line numbers: a later rebase
shifts lines, not names.

Each row gets one of four verdicts:

| Verdict | Meaning |
|---|---|
| merges into one method | the `Mesh1D` and `MeshnD` methods (or the family's lone method) become one on `Mesh{D}` |
| deleted | nothing replaces it |
| moves to the axis view | the method belongs to the axis view or to `_Axis` data, not to the parent |
| unchanged | the method stays; only the type name in its signature follows the alias |

`Mesh1D` and `MeshnD` stay as names, aliases of `Mesh{1}` and `Mesh{D}`. A "deleted" struct is gone,
but its name still resolves. `_Mesh1DLike` and `_MeshnDLike` in the
method columns are the source's unions of a mesh and its state. A method column such as
`(Mesh1D, Any)` lists the argument types after the function.

Reflection misses three kinds of method: those whose signature has no family type (the
argument is untyped `Ωₕ`), the functor methods `Ωₕ(i)`, and methods on `Base` and on extension
modules. Section 2 lists them by reading.

| File | Functions | Methods |
|---|---|---|
| `src/mesh/mesh1d.jl` | 59 | 74 |
| `src/mesh/meshnd.jl` | 33 | 44 |
| `src/assembly/kronecker_projection.jl` | 6 | 16 |
| `src/mesh/ghost_mesh.jl` | 3 | 4 |
| `src/utils/batch_split.jl` | 1 | 4 |
| `src/solvers/gmg_hierarchy.jl` | 1 | 2 |
| `src/space/scalar_gridspace.jl` | 1 | 2 |
| `src/assembly/ghost_kronecker.jl` | 1 | 1 |
| `src/operators/difference.jl` | 1 | 1 |
| `src/space/ghost_gridspace.jl` | 1 | 1 |
| `src/space/polygon_space.jl` | 1 | 1 |

A function with methods in both mesh files has a row in each table, because the verdict can
differ by method. Of the 80 names, 59 have a method in `mesh1d.jl`, 33 in `meshnd.jl` and 28 in
both: the accessors, the marker readers and the mutation family. The other 16 live in the files
below.

## 1. Verdicts by file

### `src/mesh/mesh1d.jl`

| Function | Methods on the old families | Verdict | Note |
|---|---|---|---|
| `Mesh1D` | `(markers, marker_ids, state, stamp, labels, parent_labels)`, `(markers, marker_ids, state[, labels])` | deleted | Struct deleted; the name stays as an alias of `Mesh{1}`. Three constructors (a mesh over a state and a marker table) become the one `Mesh` constructor. |
| `Mesh1DState` | the 13-field constructor | deleted | Split: `pts`, `half_pts`, `half_spacings`, `spacings`, `collapsed` and `uniform` go to `_Axis`; `set`, `backend`, `words`, `version` and `uid` to `MeshState`. `indices` is dropped (#1073). |
| `_change_points!` | `(Mesh1D, Any)` | merges into one method | One method validates every axis, then stores one state. Today each axis bumps its own version. |
| `_check_set_points` | `(Mesh1D, Any)` | moves to the axis view | Validates one axis's points. The parent calls it for each axis before storing anything. |
| `_commit_refined_points!` | `(Mesh1D, Any)` | deleted | Commits one axis in place. The unified refinement stores all refined axes in one state. |
| `_computed_uniform` | `(Mesh1DState)` | moves to the axis view | Fills `_Axis.uniform` from one axis's host points and spacings. |
| `_locate_search` | `(_Mesh1DLike, Real, Int64)` | moves to the axis view | Reads one axis's host points. Only `locate_cell` on a 1D mesh or an axis reaches it. |
| `_locate_uniform` | `(HostLocality, _Mesh1DLike, Real, Int64)`; `(DeviceLocality, _Mesh1DLike, Real, Int64)` | moves to the axis view | As above. The device method reads `extrema(set)` while the version is 0, so the view needs its own interval. |
| `_marker_ids` | `(Mesh1D)` | merges into one method | One reader of the mesh's own field. |
| `_marker_stamp` | `(Mesh1D)` | merges into one method | One reader of the mesh's own field. |
| `_marker_words` | `(_Mesh1DLike)` | merges into one method | One reader of `state.words`, on the mesh and on its state. |
| `_mesh1d_with_markers` | `(Dict{Symbol, BitVector}, Mesh1DState, Vector{Symbol})`; `(Dict{Symbol, BitVector}, Mesh1DState)` | deleted | The state and the marker table are built together by the one constructor. |
| `_mesh_version` | `(_Mesh1DLike)` | merges into one method | A stored counter, +1 per mutation, replaces the sum over submeshes (3 methods become 1). |
| `_nonuniform_mesh1d_metrics!` | `(_Mesh1DLike)` | moves to the axis view | Device fill of one axis's derived arrays (`_launch_nonuniform_mesh1d_metrics!`). |
| `_nothing_to_refine` | `(Mesh1D)` | merges into one method | Keeps today's rules: `is_collapsed || npoints <= 1` for D = 1, never for D >= 2. |
| `_parent_predicate_labels` | `(Mesh1D)` | deleted | No submesh holds its parent's labels any more: the view's mutators refuse. |
| `_point` | `(HostLocality, _Mesh1DLike, Any)`; `(DeviceLocality, _Mesh1DLike, Any)` | moves to the axis view | Scalar read of one axis point on the host, the named error on a device. |
| `_predicate_labels` | `(Mesh1D)` | merges into one method | One reader of the mesh's own field. |
| `_rebackend` | `(Mesh1D, Backend, F)` | merges into one method | One method moves every axis array. The Kronecker path also calls it on an axis (`_kron_axis_space`, `_ghost_kron_axis_space`), so the view needs one too. |
| `_refine_indices!` | `(Mesh1D)` | merges into one method | All axes are refined and checked, then one state is stored. |
| `_refined_points` | `(Mesh1D)` | moves to the axis view | Pure function of one axis's points. |
| `_remark_in_place!` | `(Mesh1D, Any, Tuple)` | merges into one method | Both methods forward to `_remark_markers!`. |
| `_restate` | `(Mesh1DState)` | merges into one method | One `_restate(::MeshState; ...)`, plus a copy-with for `_Axis`. |
| `_set_points!` | `(Mesh1D, Any)` | merges into one method | One commit. A new point count rebuilds `:boundary` and `:interior` once. |
| `_set_points_geometry!` | `(Mesh1D, Any)` | merges into one method | Builds the new axes, stores one state, version + 1. |
| `_set_state!` | `(Mesh1D, Mesh1DState)` | merges into one method | The one writer of `Mesh.state`. |
| `_st` | `(Mesh1D)`; `(Mesh1DState)` | merges into one method | `_st(::Mesh)` and `_st(::MeshState)`. |
| `_store_markers!` | `(Mesh1D, Any, Any)`; `(Mesh1D, Any)` | merges into one method | One pair of methods. The labels are no longer pushed down to submeshes. |
| `_walk_mesh` | `(Mesh1D)`; `(Mesh1DState)` | merges into one method | Returns the stored state as is. No rebuild per walk. |
| `backend` | `(Mesh1D)` | merges into one method | Reads `state.backend`. |
| `backward_spacings_for_derivative` | `(_Mesh1DLike)` | moves to the axis view | Callers use it on `Ωₕ(d)` or a padded axis only. |
| `cell_measure` | `(_Mesh1DLike, Any)` | merges into one method | The 1D body is also the axis view's method, and `Mesh{1}` keeps it. The nD method is a macro-made `ntuple` over `Ωₕ(i)` and becomes one method over the stored axes. 1D returns a vector or scalar, nD a tuple (see the `D = 1` list). |
| `cell_measures` | `(_Mesh1DLike)` | merges into one method | The 1D body is also the axis view's method, and `Mesh{1}` keeps it. The nD method is a macro-made `ntuple` over `Ωₕ(i)` and becomes one method over the stored axes. 1D returns a vector or scalar, nD a tuple (see the `D = 1` list). |
| `change_points!` | `(Mesh1D, Any)` | merges into one method | The `Mesh1D` and `MeshnD` methods become one. The three-argument form on `AbstractMeshType` is unchanged. |
| `forward_spacing` | `(_Mesh1DLike, Int64)`; `(_Mesh1DLike, CartesianIndex{1})`; `(_Mesh1DLike, Any, Int64)` | merges into one method | The 1D body is also the axis view's method, and `Mesh{1}` keeps it. The nD method is a macro-made `ntuple` over `Ωₕ(i)` and becomes one method over the stored axes. 1D returns a vector or scalar, nD a tuple (see the `D = 1` list). |
| `forward_spacing_for_derivative` | `(_Mesh1DLike, Any)` | moves to the axis view | No `src/` caller. `test/mesh/meshes.jl` calls it on a 1D mesh, so the axis view and `Mesh{1}` both need it. |
| `forward_spacings_for_derivative` | `(_Mesh1DLike)` | moves to the axis view | Callers use it on `Ωₕ(j)` only. |
| `half_point` | `(_Mesh1DLike, Int64)` | merges into one method | The 1D body is also the axis view's method, and `Mesh{1}` keeps it. The nD method is a macro-made `ntuple` over `Ωₕ(i)` and becomes one method over the stored axes. 1D returns a vector or scalar, nD a tuple (see the `D = 1` list). |
| `half_points` | `(_Mesh1DLike)` | merges into one method | The 1D body is also the axis view's method, and `Mesh{1}` keeps it. The nD method is a macro-made `ntuple` over `Ωₕ(i)` and becomes one method over the stored axes. 1D returns a vector or scalar, nD a tuple (see the `D = 1` list). |
| `half_spacing` | `(_Mesh1DLike, Int64)`; `(_Mesh1DLike, CartesianIndex{1})` | merges into one method | The 1D body is also the axis view's method, and `Mesh{1}` keeps it. The nD method is a macro-made `ntuple` over `Ωₕ(i)` and becomes one method over the stored axes. 1D returns a vector or scalar, nD a tuple (see the `D = 1` list). |
| `half_spacings` | `(_Mesh1DLike)` | merges into one method | The 1D body is also the axis view's method, and `Mesh{1}` keeps it. The nD method is a macro-made `ntuple` over `Ωₕ(i)` and becomes one method over the stored axes. 1D returns a vector or scalar, nD a tuple (see the `D = 1` list). |
| `host_half_spacings` | `(_Mesh1DLike)` | moves to the axis view | Caller: `_transverse_weight_device`, on `Ωₕ(e)`. |
| `host_points` | `(_Mesh1DLike)` | merges into one method | The 1D body is also the axis view's method, and `Mesh{1}` keeps it. The nD method is a macro-made `ntuple` over `Ωₕ(i)` and becomes one method over the stored axes. 1D returns a vector or scalar, nD a tuple (see the `D = 1` list). |
| `host_spacings` | `(_Mesh1DLike)` | moves to the axis view | Callers: `is_uniform` (a 1D mesh or an axis) and `_stencil_matrix` (`Ωₕ(Dim)`). The axis view and `Mesh{1}` both need it. |
| `hₘᵢₙ` | `(_Mesh1DLike)` | merges into one method | The 1D body is also the axis view's method, and `Mesh{1}` keeps it. The nD method is a macro-made `ntuple` over `Ωₕ(i)` and becomes one method over the stored axes. 1D returns a vector or scalar, nD a tuple (see the `D = 1` list). |
| `hₘₐₓ` | `(_Mesh1DLike)` | merges into one method | The 1D body is also the axis view's method, and `Mesh{1}` keeps it. The nD method is a macro-made `ntuple` over `Ωₕ(i)` and becomes one method over the stored axes. 1D returns a vector or scalar, nD a tuple (see the `D = 1` list). |
| `indices` | `(Mesh1D)` | merges into one method | Derived from the point counts, no stored field (#1073). |
| `is_collapsed` | `(_Mesh1DLike)` | moves to the axis view | `_Axis.collapsed`. `Mesh{D>=2}` keeps the generic `false` of `interface.jl`; `Mesh{1}` forwards to its axis. |
| `locate_cell` | `(_Mesh1DLike, Real)` | merges into one method | The 1D body is also the axis view's method, and `Mesh{1}` keeps it. The nD method is a macro-made `ntuple` over `Ωₕ(i)` and becomes one method over the stored axes. 1D returns a vector or scalar, nD a tuple (see the `D = 1` list). |
| `npoints` | `(_Mesh1DLike)`; `(_Mesh1DLike, Type{Tuple})` | merges into one method | The 1D body is also the axis view's method, and `Mesh{1}` keeps it. The nD method is a macro-made `ntuple` over `Ωₕ(i)` and becomes one method over the stored axes. 1D returns a vector or scalar, nD a tuple (see the `D = 1` list). |
| `point` | `(_Mesh1DLike, Any)` | merges into one method | The 1D body is also the axis view's method, and `Mesh{1}` keeps it. The nD method is a macro-made `ntuple` over `Ωₕ(i)` and becomes one method over the stored axes. 1D returns a vector or scalar, nD a tuple (see the `D = 1` list). |
| `points` | `(_Mesh1DLike)` | merges into one method | The 1D body is also the axis view's method, and `Mesh{1}` keeps it. The nD method is a macro-made `ntuple` over `Ωₕ(i)` and becomes one method over the stored axes. 1D returns a vector or scalar, nD a tuple (see the `D = 1` list). |
| `set` | `(Mesh1D)` | merges into one method | Reads `state.set`. |
| `set_indices!` | `(Mesh1D, Any)` | deleted | Indices derive from the counts. The generic `Ωₕ.indices = ...` in `interface.jl` goes with it. |
| `set_points!` | `(Mesh1D, Any)` | merges into one method | The name stays. The parent form is `set_points!(Ωₕ, d, pts)`; on the view it throws an `ArgumentError` naming that call. |
| `spacing` | `(_Mesh1DLike, Int64)`; `(_Mesh1DLike, CartesianIndex{1})`; `(_Mesh1DLike, Any, Int64)` | merges into one method | The 1D body is also the axis view's method, and `Mesh{1}` keeps it. The nD method is a macro-made `ntuple` over `Ωₕ(i)` and becomes one method over the stored axes. 1D returns a vector or scalar, nD a tuple (see the `D = 1` list). |
| `spacing!` | `(Array, _Mesh1DLike)`; `(AbstractVector, _Mesh1DLike)` | moves to the axis view | Fills one axis's `spacings` vector (CPU and device). |
| `spacing_for_derivative` | `(_Mesh1DLike, Any)` | moves to the axis view | No `src/` caller. `test/mesh/meshes.jl` calls it on a 1D mesh, so the axis view and `Mesh{1}` both need it. |
| `spacings` | `(_Mesh1DLike)` | merges into one method | The 1D body is also the axis view's method, and `Mesh{1}` keeps it. The nD method is a macro-made `ntuple` over `Ωₕ(i)` and becomes one method over the stored axes. 1D returns a vector or scalar, nD a tuple (see the `D = 1` list). |

### `src/mesh/meshnd.jl`

| Function | Methods on the old families | Verdict | Note |
|---|---|---|---|
| `MeshnD` | 5 constructors over `(set, markers, indices, backend, submeshes[, ...])` | deleted | Struct deleted; the name stays as an alias. Its 5 constructors take a tuple of mutable submeshes, which no longer exist. |
| `MeshnDState` | `(CartesianProduct{D, T}, CI, BT, SM, WT, Int64, UInt64)` | deleted | Replaced by `MeshState`. Built on demand per walk today, stored in the new layout. |
| `_change_points!` | `(MeshnD{D}, Any)` | merges into one method | See the `mesh1d.jl` table. |
| `_check_submesh_sizes` | `(MeshnD)` | deleted | A mesh cannot disagree with its axes any more. The generic no-op in `interface.jl` and the callers in `space_weights` and `_gridspace_ghosts` go with it. |
| `_close_grid!` | `(Tuple{Mesh1D, Mesh1D}, Tuple{Any, Vararg}, Any)` | merges into one method | The closure runs on plain vectors before the mesh exists. `_grid_closure` and `_levelset_grid` (which the Enzyme extension has rules for) are untouched. |
| `_marker_ids` | `(MeshnD)` | merges into one method | One reader of the mesh's own field. |
| `_marker_stamp` | `(MeshnD)` | merges into one method | One reader of the mesh's own field. |
| `_marker_words` | `(_MeshnDLike{D})` | merges into one method | One reader of `state.words`, on the mesh and on its state. |
| `_mesh_version` | `(MeshnD)`; `(MeshnDState)` | merges into one method | Today the sum of the submeshes' versions (the state keeps the sum it was built at). One stored counter replaces both. |
| `_parent_predicate_labels` | `(MeshnD)` | deleted | Returns `()` for a `MeshnD`. No submesh is stamped any more. |
| `_predicate_labels` | `(MeshnD)` | merges into one method | One reader of the mesh's own field. |
| `_refine_indices!` | `(MeshnD{D})` | merges into one method | See the `mesh1d.jl` table. Today it refines each axis in place, then calls `set_indices!`. |
| `_remark_in_place!` | `(MeshnD, Any, Tuple)` | merges into one method | Both methods forward to `_remark_markers!`. |
| `_store_markers!` | `(MeshnD, Any, Any)`; `(MeshnD, Any)` | merges into one method | Drops the `_stamp_submeshes!` push-down. |
| `_throw_submesh_resized` | `(MeshnD)` | deleted | Its only caller is `_check_submesh_sizes`. |
| `_walk_mesh` | `(MeshnD)`; `(MeshnDState)` | merges into one method | Today builds a `MeshnDState` per call from `map(_walk_mesh, submeshes)`. Returns the stored state in the new layout. |
| `cell_measure` | `(_MeshnDLike{D}, Any)` | merges into one method | The 1D body is also the axis view's method, and `Mesh{1}` keeps it. The nD method is a macro-made `ntuple` over `Ωₕ(i)` and becomes one method over the stored axes. 1D returns a vector or scalar, nD a tuple (see the `D = 1` list). |
| `cell_measures` | `(_MeshnDLike{D})` | merges into one method | The 1D body is also the axis view's method, and `Mesh{1}` keeps it. The nD method is a macro-made `ntuple` over `Ωₕ(i)` and becomes one method over the stored axes. 1D returns a vector or scalar, nD a tuple (see the `D = 1` list). |
| `change_points!` | `(MeshnD, Any)` | merges into one method | See the `mesh1d.jl` table. Checks every axis for count and values before moving any. |
| `forward_spacing` | `(_MeshnDLike{D}, Any)`; `(_MeshnDLike{D}, Any, Int64)` | merges into one method | The 1D body is also the axis view's method, and `Mesh{1}` keeps it. The nD method is a macro-made `ntuple` over `Ωₕ(i)` and becomes one method over the stored axes. 1D returns a vector or scalar, nD a tuple (see the `D = 1` list). |
| `half_point` | `(_MeshnDLike{D}, Any)` | merges into one method | The 1D body is also the axis view's method, and `Mesh{1}` keeps it. The nD method is a macro-made `ntuple` over `Ωₕ(i)` and becomes one method over the stored axes. 1D returns a vector or scalar, nD a tuple (see the `D = 1` list). |
| `half_points` | `(_MeshnDLike{D})` | merges into one method | The 1D body is also the axis view's method, and `Mesh{1}` keeps it. The nD method is a macro-made `ntuple` over `Ωₕ(i)` and becomes one method over the stored axes. 1D returns a vector or scalar, nD a tuple (see the `D = 1` list). |
| `half_spacing` | `(_MeshnDLike{D}, Any)` | merges into one method | The 1D body is also the axis view's method, and `Mesh{1}` keeps it. The nD method is a macro-made `ntuple` over `Ωₕ(i)` and becomes one method over the stored axes. 1D returns a vector or scalar, nD a tuple (see the `D = 1` list). |
| `half_spacings` | `(_MeshnDLike{D})` | merges into one method | The 1D body is also the axis view's method, and `Mesh{1}` keeps it. The nD method is a macro-made `ntuple` over `Ωₕ(i)` and becomes one method over the stored axes. 1D returns a vector or scalar, nD a tuple (see the `D = 1` list). |
| `host_points` | `(_MeshnDLike{D})` | merges into one method | The 1D body is also the axis view's method, and `Mesh{1}` keeps it. The nD method is a macro-made `ntuple` over `Ωₕ(i)` and becomes one method over the stored axes. 1D returns a vector or scalar, nD a tuple (see the `D = 1` list). |
| `hₘᵢₙ` | `(_MeshnDLike{D})` | merges into one method | The 1D body is also the axis view's method, and `Mesh{1}` keeps it. The nD method is a macro-made `ntuple` over `Ωₕ(i)` and becomes one method over the stored axes. 1D returns a vector or scalar, nD a tuple (see the `D = 1` list). |
| `hₘₐₓ` | `(_MeshnDLike{D})` | merges into one method | The 1D body is also the axis view's method, and `Mesh{1}` keeps it. The nD method is a macro-made `ntuple` over `Ωₕ(i)` and becomes one method over the stored axes. 1D returns a vector or scalar, nD a tuple (see the `D = 1` list). |
| `locate_cell` | `(_MeshnDLike{D}, NTuple{D, Real})`; `(_MeshnDLike{1}, Tuple{Real})` | merges into one method | The 1D body is also the axis view's method, and `Mesh{1}` keeps it. The nD method is a macro-made `ntuple` over `Ωₕ(i)` and becomes one method over the stored axes. 1D returns a vector or scalar, nD a tuple (see the `D = 1` list). The `MeshnD{1}` method exists only to remove an ambiguity (`MeshnD{1}` is never built) and goes. |
| `npoints` | `(_MeshnDLike{D})`; `(_MeshnDLike{D}, Type{Tuple})` | merges into one method | The 1D body is also the axis view's method, and `Mesh{1}` keeps it. The nD method is a macro-made `ntuple` over `Ωₕ(i)` and becomes one method over the stored axes. 1D returns a vector or scalar, nD a tuple (see the `D = 1` list). |
| `point` | `(_MeshnDLike{D}, Any)` | merges into one method | The 1D body is also the axis view's method, and `Mesh{1}` keeps it. The nD method is a macro-made `ntuple` over `Ωₕ(i)` and becomes one method over the stored axes. 1D returns a vector or scalar, nD a tuple (see the `D = 1` list). |
| `points` | `(_MeshnDLike{D})` | merges into one method | The 1D body is also the axis view's method, and `Mesh{1}` keeps it. The nD method is a macro-made `ntuple` over `Ωₕ(i)` and becomes one method over the stored axes. 1D returns a vector or scalar, nD a tuple (see the `D = 1` list). |
| `spacing` | `(_MeshnDLike{D}, Any)`; `(_MeshnDLike{D}, Any, Int64)` | merges into one method | The 1D body is also the axis view's method, and `Mesh{1}` keeps it. The nD method is a macro-made `ntuple` over `Ωₕ(i)` and becomes one method over the stored axes. 1D returns a vector or scalar, nD a tuple (see the `D = 1` list). |
| `spacings` | `(_MeshnDLike{D})` | merges into one method | The 1D body is also the axis view's method, and `Mesh{1}` keeps it. The nD method is a macro-made `ntuple` over `Ωₕ(i)` and becomes one method over the stored axes. 1D returns a vector or scalar, nD a tuple (see the `D = 1` list). |

### `src/mesh/ghost_mesh.jl`

| Function | Methods on the old families | Verdict | Note |
|---|---|---|---|
| `GhostMesh` | `(Union{Mesh1D, MeshnD}; ghosts)` | merges into one method | One method on `Mesh`. The padded mesh is built from the padded vectors in one step. |
| `_padded_axis` | `(Mesh1D, AbstractVector, Bool)` | deleted | Builds a padded axis as a two-point `Mesh1D`, then `_set_points!`; an unpadded axis is `copy(Ωd)`. The padded mesh comes from vectors instead. |
| `_padded_mesh` | `(Mesh1D, Tuple{Mesh1D}, Any)`; `(MeshnD, Tuple, Any)` | deleted | The 1D method returns the axis, the nD method builds a `MeshnD` over axes. One build from vectors replaces both. |

### `src/assembly/kronecker_projection.jl`

| Function | Methods on the old families | Verdict | Note |
|---|---|---|---|
| `_kron_axis_space` | `(MeshnD, Int64)` | moves to the axis view | Reads `Ωₕ(d)` as a whole 1D mesh: `gridspace`, `backend` and `_rebackend` on it. The view must support them, or the function builds a `Mesh{1}` from the axis. |
| `_kron_coef` | `(Any, MeshnD)`; `(Number, MeshnD)`; `(VectorElement, MeshnD)`; `(AbstractVector, MeshnD{D})` | unchanged | Reads `npoints(Ωₕ, Tuple)` and `mesh(space(g)) === Ωₕ`, no axis. Dispatches on `MeshnD` to exclude 1D. |
| `_kron_coefs` | `(Union{TestFunction, TrialFunction}, MeshnD)`; `(LazyOp, MeshnD)`; `(GridFunctionScale{D, VType, OpType}, MeshnD)`; `(Tuple, MeshnD)` | unchanged | As `_kron_coef`. |
| `_kron_inners` | `(Type, MeshnD)`; `(AbstractInnerProduct, MeshnD)`; `(Type{InnerH}, MeshnD{D})`; `(Type{InnerPlus{Dim}}, MeshnD{D})`; `(InnerGamma, MeshnD{D})` | unchanged | As `_kron_coef`. |
| `_kron_interior_is_tensor` | `(MeshnD{D})` | moves to the axis view | Reads `markers(Ωₕ(d))[:interior]` for each axis, so the view must carry `:interior`. |
| `_kron_project` | `(BilinearProduct{D, InnerType, LeftType, RightType}, MeshnD{D})` | unchanged | Calls `_kron_axis_space` and `_kron_interior_is_tensor`; its own signature only names `MeshnD{D}`. |

### `src/assembly/ghost_kronecker.jl`

| Function | Methods on the old families | Verdict | Note |
|---|---|---|---|
| `_ghost_kron_project` | `(BilinearProduct{D, InnerType, LeftType, RightType}, MeshnD{D}, Any)` | unchanged | Dispatches on `MeshnD{D}` to exclude 1D, reads no axis. Follows the alias (needs `D >= 2` stated). |

### `src/operators/difference.jl`

| Function | Methods on the old families | Verdict | Note |
|---|---|---|---|
| `star_spacings` | `(Mesh1D)` | moves to the axis view | Callers: `vector_calculus.jl` on `Ωₕ(d)` and `ghost_vector_operators.jl` on a padded axis. None on a whole mesh. |

### `src/solvers/gmg_hierarchy.jl`

| Function | Methods on the old families | Verdict | Note |
|---|---|---|---|
| `_every_other_point` | `(Mesh1D)`; `(MeshnD)` | merges into one method | A vector for 1D, a tuple for nD. One method if `points` has one shape; two if D = 1 keeps its vector. |

### `src/space/ghost_gridspace.jl`

| Function | Methods on the old families | Verdict | Note |
|---|---|---|---|
| `_gridspace_ghosts` | `(Union{Mesh1D, MeshnD}, Union{Symbol, Tuple{Symbol, Vararg{Symbol}}})` | merges into one method | One `Mesh` method. The `_check_submesh_sizes` call goes. |

### `src/space/polygon_space.jl`

| Function | Methods on the old families | Verdict | Note |
|---|---|---|---|
| `polygon_spaces` | `(MeshnD{2}, Symbol, Any)` | merges into one method | `polygon_spaces(Ωₕ::Mesh{2}, label, g)`. Calls `GhostMesh(Ωₕ; ghosts = ())`. |

### `src/space/scalar_gridspace.jl`

| Function | Methods on the old families | Verdict | Note |
|---|---|---|---|
| `_host_mirror_mesh` | `(DeviceLocality, Mesh1D)`; `(DeviceLocality, MeshnD{D})` | merges into one method | The 1D method uses `_rebackend`; the nD method rebuilds a `MeshnD` over each axis's mirror (`Ωₕ(k)`), sharing `_marker_ids` and `_marker_words`. One `_rebackend` over all axes replaces both. |

### `src/utils/batch_split.jl`

| Function | Methods on the old families | Verdict | Note |
|---|---|---|---|
| `_batch_state_type` | `(Type{Mesh1D{BT, CI, VT, T}})`, `(Type{<:Mesh1DState})`, `(Type{MeshnD{D, BT, CI, SM, T}})`, `(Type{<:MeshnDState})` | merges into one method | `Mesh{D, S}` gives `S` and a state is its own type: 4 methods become 2, with no `fieldtype` and no `map` over submesh states. |

## 2. Methods the reflection list does not reach

These are in the same two files, `interface.jl`, `queries.jl` and the extensions. They take an
untyped `Ωₕ`, or extend `Base` or another package, so the PROBE cannot see them.

| Name | What it does today | Verdict | Note |
|---|---|---|---|
| `(Ωₕ::MeshnD)(i)`, `(s::MeshnDState)(i)` | returns the stored `Mesh1D` (a `Mesh1DState` for the state), bounds-checked | moves to the axis view | This is `Ωₕ(i)`: it returns the read-only view. `_walk_mesh(Ωₕ)(d)` returns the axis data. |
| `(Ωₕ::Mesh1D)(::Integer)`, `(s::Mesh1DState)(::Integer)` | returns the mesh itself for every `i`, in range or not | moves to the axis view | `Ωₕ(2) === Ωₕ` on a 1D mesh. See the `D = 1` list. |
| `submeshes(Ω, npts, unif, backend)` | builds the `D` independent `Mesh1D`s | deleted | Private, but documented in `docs/src/api/meshes.md`. The build fills `_Axis` values. |
| `_mesh` (1D, `Domain{CartesianProduct{1}}`) and `_mesh` (nD) | the two constructors behind `mesh` | merges into one method | Becomes `_unified_mesh`, same positional forms. Keeps collapse handling and the per-axis random draws. |
| `_stamp_submeshes!`, `_check_not_submesh_of_predicate_parent` (`interface.jl`) | push the parent's predicate labels down to the submeshes, then refuse a move of one submesh | deleted | The view's mutators refuse for every reason. |
| `@generate_mesh_ntuple_func`, `@generate_mesh_ntuple_func_with_idx` | generate 9 wrappers, `ntuple(i -> f(Ωₕ(i)))`: `points`, `half_points`, `half_spacings`, `host_points`, `spacings`, `point`, `half_point`, `spacing`, `forward_spacing` | merges into one method | One `ntuple` over the stored axes, with no `Ωₕ(i)` call. |
| `half_points!`, `half_spacing!`, `_points!` (2 methods) | fill one axis's arrays, CPU and device | moves to the axis view | They take `(x, Ωₕ)`. Retarget at an axis. |
| `_launch_uniform_mesh1d_init!`, `_launch_half_points!`, `_launch_spacing!`, `_launch_half_spacing!`, `_launch_nonuniform_mesh1d_metrics!`, `_launch_refine_indices!`, `_throw_no_ka_mesh_kernel` | array-level stubs that `BrambleKernelAbstractionsExt` extends | unchanged | They take plain arrays, so the unified fill calls them once per axis. |
| `_refine_indices_fill!` (2 methods), `_storage_collapsed`, `_check_uniform_distinct`, `_copy_markers` | array-level helpers | unchanged | |
| `_seed_mesh1d_rng!`, `_unseed_mesh1d_rng!`, `_generate_random_points!`, `_draw_random_points!`, `_has_tied_points`, `_tied_interior_indices`, `_redraw_tied_points!` | draw and repair the interior points of a non-uniform axis | unchanged | The order of draws across axes decides whether a seeded non-uniform mesh keeps today's points (#320, #868). |
| `_has_levelset`, `_levelset_box_bounds` | the level-set box check `mesh` runs before closing the grid | unchanged | `ext/BrambleEnzymeExt/geometry.jl` guards `_levelset_box_bounds` in reverse mode (#1236). The unified build has to call both. |
| `_grid_closure`, `_Crossings`, `_oblique_edges`, `_check_closure_slopes`, `_closure_pass`, `_closure_insert!` | polygon and level-set grid closure, on plain vectors | unchanged | Already vector-level. |
| `Base.copy` (1D, nD) | copies arrays and markers. nD copies each submesh, which gets its own `uid` | merges into one method | One copy of the state. The copy gets a fresh `uid` and stamp. |
| `Base.deepcopy_internal` (1D, nD) | fresh `uid` and stamp after the generic deep copy | merges into one method | |
| `Base.show` (1D, nD, each with a `text/plain` method) | prints `Mesh1D{N pts}` or `MeshnD{2D, N pts}`, then a block | merges into one method | The printed name changes. `docs/src/tutorials/mesh.md` prints `Ωₕ_2d(1)` in an `@example` block, so its output changes too. |
| `Base.getindex` (1D: `Int`, `CartesianIndex{1}`; nD: `CartesianIndex`, `idx...`) | `point(Ωₕ, idx)` | merges into one method | |
| `Base.eltype` (3 on `Mesh1D`, 4 on `MeshnD`) | `eltype(BT)` | merges into one method | |
| `Meshes.viz(::MeshnD{D})`, `Meshes.viz(::Mesh1D)` (`BrambleMeshesExt`) | nD builds a `RectilinearGrid` from `points`; 1D throws | merges into one method | One `Mesh{D}` method; D = 1 keeps the throw. |
| `set`, `indices`, `backend`, `markers` on `AbstractMeshType` (`interface.jl`) | read the field of the same name | merges into one method for `set`, `indices`, `backend`; unchanged for `markers` | A `Mesh` keeps `markers` as a field and the rest in `state`. `GhostMesh` keeps the generic ones. |
| `markers!`, `iterative_refinement!` (2 methods), `change_points!(Ωₕ, domain_markers, pts)`, `_check_only_geometric_labels`, `_check_no_predicate_labels`, `_same_mesh`, `topo_dim`, `is_uniform` (1D, nD) | generic code over `AbstractMeshType` | unchanged | `topo_dim` and `is_uniform` call `Ωₕ(i)`: see the caller list. `_same_mesh` compares `host_points`, so it depends on the shape of `points`. |

## 3. Callers of `Ωₕ(i)` in `src/` and `ext/`

Search: a callee named `Ω…`, `G`, `M`, `m`, `p`, `sub` or `mesh` applied to `i`, `j`, `k`, `d`,
`e`, `dim`, `Dim`, `DIM`, `a`, `c`, `1`, `2`, `3` or a `Val` of one of them. Then the
call-on-call forms (`mesh(…)(…)`, `physical_mesh(G)(d)`, `_padded(G)(e)`, `_op_mesh(uₕ)(DIM)`).
Then a PCRE pass for non-literal arguments (`d + 1`, `mod1(…)`, `x[k]`, `x.f`), which found
none. Every hit was then placed in its enclosing function. Comments and docstrings that name
`Ωₕ(i)` are not callers and are left out.

### `ext/` has zero callers

The extensions never call `Ωₕ(i)`. They read a mesh through
`points`, `host_points`, `mesh(space)` and `physical_mesh`: `BrambleMakieExt` and
`BrambleMeshesExt` read `points`, `BrambleVTKExt` reads `host_points` through `_vtk_axes`, and `BrambleKernelAbstractionsExt`
receives `points(Ωₕ)` as a tuple of arrays from its callers.

| Caller (file) | Reads from the submesh | Needs only read accessors? |
|---|---|---|
| the 9 macro-made accessors, and `half_spacing`, `cell_measures`, `npoints`, `hₘₐₓ`, `hₘᵢₙ`, `locate_cell`, `spacing(Ωₕ, idx, dim)`, `forward_spacing(Ωₕ, idx, dim)` (`meshnd.jl`) | the 1D accessor of each axis | yes; they stop calling `Ωₕ(i)` and map over the stored axes |
| `_refine_indices!`, `_change_points!` (`meshnd.jl`) | write: `_commit_refined_points!`, `markers!`, `_check_set_points`, `_change_points!` per axis | no; they move to the parent's one commit |
| `topo_dim` (`interface.jl`) | `npoints(Ωₕ(i))` | yes |
| `is_uniform`, 1D and nD methods (`queries.jl`) | `_walk_mesh(Ωₕ(1)).uniform`, and `is_uniform(Ωₕ(i))` over all axes | yes, if the view exposes the flag |
| `_transverse_measure` (`queries.jl`, for `_surface_weight_dir`) | `half_spacing(Ωₕ(e), I[e])` | yes |
| `_apply_spaced!` (`difference.jl`), through `_op_mesh(uₕ)(DIM)` | `npoints` (`_precheck`), then `forward_spacings_for_derivative`, `backward_spacings_for_derivative` or `spacings` | yes; relies on `Ωₕ(DIM) === Ωₕ` on a 1D mesh, see below |
| `centered_difference`, `cross_weighted_difference` (`difference.jl`) | `npoints(Ωₕ(DIM))` | yes |
| `_stencil_matrix` (`stencil_matrix.jl`) | `host_spacings(Ωₕ(Dim))` | yes |
| `_divergence!`, `_accumulate_one!`, `_curl!` (2D and 3D), `Δₕ!`, `_laplacian_direction!`, `_strain_diag!` (2 methods), `_strain_pair!` (3 methods), `_centered_gradient!` (`vector_calculus.jl`) | `spacings`, `backward_spacings_for_derivative`, `forward_spacings_for_derivative`, `star_spacings`, and `npoints` through `_precheck` | yes |
| `_interp_cell_frac`, nD method (`interpolation.jl`) | `points(Ωₕ(d))` | yes |
| `_probe_point_value`, nD method (`restriction.jl`) | `point` of each axis | yes |
| `space_weights` (`scalar_gridspace.jl`) | `__vector(Ωₕ(k))` (so `backend` and `npoints`), `cell_measures(Ωₕ(k))` | no: `backend` on the view |
| `_innerplus_weights!` (`scalar_gridspace.jl`) | `spacings(Ωₕ(component))` | yes |
| `_host_mirror_mesh`, nD method (`scalar_gridspace.jl`) | `_host_mirror_mesh(DeviceLocality(), Ωₕ(k))`, which rebuilds a whole `Mesh1D` | no: builds a mesh from an axis |
| `_transverse_weight_device`, `_seminorm_sq_along`, `_sum_dirs_device` (`inner_product.jl`) | `host_half_spacings(Ωₕ(e))`, `backward_spacings_for_derivative(Ωₕ(d))` | yes |
| `_gmg_axis_points` (`gmg_transfer.jl`) | `points(Ωₕ(d))` | yes |
| `_kron_interior_is_tensor` (`kronecker_projection.jl`) | `markers(Ωₕ(d))` and its `:interior` entry | no: the view must carry `:interior` |
| `_kron_axis_space` (`kronecker_projection.jl`) | `Ωₕ(d)` as a whole 1D mesh: `gridspace`, `backend`, `eltype`, `_rebackend` | no: the view must be a mesh, or the function builds a `Mesh{1}` from the axis |
| `_ghost_kron_axis_space` (`ghost_kronecker.jl`) | `physical_mesh(G)(d)`, then `_rebackend`, then `GhostMesh(m; ghosts = sides)` and `_gridspace` on that axis | no: a `GhostMesh` over an axis |
| `GhostMesh` constructor (`ghost_mesh.jl`) | `host_points(Ωₕ(d))`, and `_padded_axis(Ωₕ(d), …)`, which reads `set`'s eltype, `backend` and `copy` | no; rewritten to build from vectors |
| `_refresh!` (`ghost_mesh.jl`) | `host_points(p(d))`, and write: `_change_points!(G.padded(d), x)` per axis | no; becomes one `change_points!` on the padded parent |
| `(G::_GhostMeshLike)(i)` (`ghost_mesh.jl`) | forwards to `_padded(G)(i)` | returns a view of the padded parent |
| `_one_sided_corners!` (`ghost_relations.jl`) | `host_points(_padded(G)(e))` | yes |
| `_ghost_stencil!` (`ghost_vector_operators.jl`) | `_padded(G)(DIM)` for `_precheck` and `_ghost_spacing` (so `star_spacings` and `backward_spacings_for_derivative`), and the physical axis `Ω(DIM)` | yes |
| the precompile mesh session (`precompile/mesh_sessions.jl`) | `is_collapsed(Ωₕ(1))`, `is_uniform(Ωₕ(i))` | yes |

Docstrings that name `Ωₕ(d)` without calling it: `kronecker_operator` (`kronecker.jl`),
`hₘᵢₙ` and `iterative_refinement!` (`interface.jl`), `GhostMesh`, `MeshnD` and `Mesh1D`.

What S2 has to solve, from this table:

1. The view is used as a mesh in four places: `_kron_axis_space`, `_ghost_kron_axis_space`,
   `_host_mirror_mesh` and `space_weights`. Read accessors are not enough there. The view
   needs `gridspace`, `backend`, `eltype`, `_rebackend` and `GhostMesh`, or those callers build
   a `Mesh{1}` from the axis data.
2. The view must answer `markers`. `_kron_interior_is_tensor` compares
   `markers(Ωₕ)[:interior]` with the `kron` of each axis's `:interior`. Today each submesh
   stores its own geometric markers and words. The plan says the view carries `:boundary` and
   `:interior`; it does not say whether they are stored or derived.
3. Two callers mutate: `_refine_indices!` and `_change_points!` for `MeshnD`, and
   `_refresh!` for the padded mesh. Both go through the parent's one commit.
4. The unchecked 1D identity. `(Ωₕ::Mesh1D)(::Integer)` returns `Ωₕ` for every integer.
   `difference.jl` runs `_check_stencil_dim(DIM, D)` before `_op_mesh(uₕ)(DIM)` for that
   reason: its comment says `Ωₕ(2) === Ωₕ` passes on a 1D mesh and the fault comes later. The
   unified `Mesh{1}(d)` needs a stated answer for `d > 1`.
5. No `src/` reader takes a submesh's own `uid`, version or stamp. `_MFGeometry`
   (`matrix_free.jl`), `_kron_is_fresh` (`kronecker.jl`) and `_padded` (`ghost_mesh.jl`) read
   the whole mesh's. Only `test/mesh/mesh_state.jl` reads a submesh's `uid` (`a(1)`, `mesh(Wd)(i)`).

## 4. What `D = 1` relies on

Outside the two mesh files, the family names occur on 94 lines in 20 files of `src/` and
`ext/`, in code, comments and docstrings. Most of what a 1D mesh relies on is a shape.

### Return shapes

A 1D mesh answers with a bare vector or scalar, an nD mesh with a tuple.

| Accessor | `Mesh1D` | `MeshnD` |
|---|---|---|
| `points`, `half_points`, `half_spacings`, `spacings`, `host_points`, `cell_measures` | a vector | an `NTuple{D}` of vectors |
| `point`, `half_point`, `spacing(Ωₕ, i)`, `forward_spacing(Ωₕ, i)` | a scalar | an `NTuple{D}` |
| `half_spacing`, `cell_measure` | a scalar | a tuple (`half_spacing`, with a collapsed axis's zero replaced by `_apply_hs_logic`) and a product (`cell_measure`) |
| `locate_cell(Ωₕ, x::Real)` | an `Int` | `locate_cell(Ωₕ, x::NTuple)` gives a `CartesianIndex` |
| `npoints(Ωₕ, Tuple)` | a 1-tuple | a `D`-tuple |

`MeshnD{1}` is never built (`_mesh` routes D = 1 to `Mesh1D`). Two stubs exist only to remove
ambiguities against the `AbstractMeshType{1}` methods: `locate_cell(::_MeshnDLike{1}, ::NTuple{1})`
and `locate_cell(::_GhostMeshLike{1}, ::NTuple{1})`. Whether `Mesh{1}` keeps the vector shape
is a decision S2.1 and S4 take. What depends on it:

- `scalar_gridspace.jl`: `_innerh_weights!`, for `Array` and for `AbstractVector`.
- `inner_product.jl`: `_transverse_weight_device(::AbstractMeshType{1}, …, ::Val{1})`.
- `interpolation.jl`: `_interp_values`, `_interp_cell_frac` (three methods), `πₕ`'s build for
  `Ωsrc::AbstractMeshType{1}`; `stencil_eval.jl`: `_interp_cell_frac_pt`.
- `restriction.jl` and `cell_average.jl`: `_probe_point_value(::AbstractMeshType{1}, idx)`, the
  unwrap `_probe_point_value(pts::Tuple, …)` that exists because JET flags a union split on the
  shape of `points`, and the `Ωₕ isa AbstractMeshType{1}` branches of the device `Rₕ!` and
  `avgₕ!`, with their `ScalarGridSpace{1}` methods.
- `queries.jl`: `is_uniform`, `firstindex`, `lastindex`, `iterate` and `locate_cell` on
  `AbstractMeshType{1}`.
- `interface.jl`: `_same_mesh` compares `host_points`, so it works on either shape but compares
  a vector with a vector and a tuple with a tuple.
- `gmg_hierarchy.jl`: `_every_other_point` has one method per shape (see GMG below).
- The exporters, below.

### `Ωₕ(i)` on a 1D mesh is the mesh

`(Ωₕ::Mesh1D)(::Integer) = Ωₕ`, for any integer. Generic
code written for `D` axes (`topo_dim`, `is_uniform`, the operators) therefore treats a 1D mesh
as its own only axis, with no special case. `Ωₕ(DIM)` for `DIM > D` is caught by
`_check_stencil_dim` before it is evaluated, not by the call.

### The uniform flag

`Mesh1DState.uniform` holds the default-tolerance answer of `is_uniform`,
recomputed by `_computed_uniform` whenever the points change (#332, #437). Three things read it:

- `is_uniform(Ωₕ::AbstractMeshType{1})`, in O(1); a passed `tol` rescans the spacings.
- `locate_cell`. A uniform host mesh takes an O(1) estimate from its end points and walks to the
  cell. A uniform device mesh at version 0 takes a closed form from `extrema(set)`; after a
  `set_points!` it searches `host_points`. That device path is why the axis view needs its own
  interval.
- `show`.

An nD mesh has no flag of its own: `is_uniform` is `all` over the axes. Under the layout the
flag lives in `_Axis.uniform` and the nD answer stays that `all`. The `unif` argument of `mesh`
is a different thing: it only chooses between a uniform fill and a random one at construction.

### Specialised 1D stencils and assembly paths


- `is_separable` returns `false` for D = 1, and `kronecker_operator` throws
  (`_throw_not_separable_dim`) for plain and ghost forms alike. The whole Kronecker path
  (`_kron_*`, `_ghost_kron_project`) is nD only, and dispatches on `MeshnD`.
- `star_spacings(::Mesh1D)` is the only operator helper typed on a 1D mesh. All its callers pass
  an axis.
- `_innerh_weights!` has two methods typed on `AbstractMeshType{1}` and `space_weights` builds
  the nD weights as an outer product of axis weights.
- The threaded `_dot` in `inner_product.jl` has a `D == 1` branch for its partial sums.
- `ScalarGridSpace{1}` has its own device `Rₕ` and `avgₕ` methods, with the nD ones below
  them in specificity.

None of these needs a 1D-only mesh type. They need `Mesh{1}` to stay an `AbstractMeshType{1}`,
with the shape question above settled.

### `iterative_refinement!`

The one-argument and `domain_markers` forms are generic
(`interface.jl`). The geometry is `_refine_indices!`: for `Mesh1D` it is `_refined_points`,
`_commit_refined_points!` and `set_indices!`; for `MeshnD` it refines each axis in place, resets
each submesh's markers to the geometric ones, then calls `set_indices!` on the parent.
`_nothing_to_refine` is `true` only for a collapsed or one-point `Mesh1D`; a `MeshnD` always
has something to refine, each axis handling its own collapse. The one-argument form drops any
label a user added to `Ωₕ(i)` when it refines (the submesh markers are reseeded). The unified
refinement refines and checks all axes, then stores one state, so the half-done state that
`_check_submesh_sizes` and `_throw_submesh_resized` exist to catch cannot arise. The prose
that tells users to refine "the whole mesh, not one of its submeshes" (`interface.jl`,
`docs/src/tutorials/mesh.md`) becomes a statement about the view's error.

### `change_points!`

Three methods: `Mesh1D`, `MeshnD`, and the generic
`(Ωₕ, domain_markers, pts)`. The nD method checks every axis for count and values before
moving any, then moves each axis, each of which bumps its own version; the mesh version is the
sum. The 1D method and `set_points!` also refuse a submesh of a mesh carrying predicate labels
(`parent_predicate_labels`, stamped by `_store_markers!`). The unified `change_points!`
validates all axes, stores one state with `version + 1`, and the stamp machinery goes. The
1D call takes a vector and the nD call a tuple, so the shape question applies here too.

### GMG coarsening (`src/solvers/gmg_hierarchy.jl`)

`GeometricMeshHierarchy` is generic over
`AbstractMeshType{D}`. `_coarsen_mesh` builds `mesh(set(Ωf), D == 1 ? nc[1] : nc, true;
backend)`, calls `change_points!(Ωc, _every_other_point(Ωf))`, then `_store_markers!(Ωc,
coarse_markers, _predicate_labels(Ωf))`. Three points depend on the family: `_every_other_point`
has a vector method and a tuple method, the `D == 1 ? nc[1] : nc` branch, and `_store_markers!`
and `_predicate_labels` as plain mesh methods. The hierarchy is a `Vector{typeof(Ωₕ)}`, so a
coarse mesh must have exactly the finest one's type: true if `MeshState` carries no point
counts, since a coarse and a fine axis then differ only in length. `gmg_transfer.jl` reads
`points(Ωₕ(d))` for each axis (`_gmg_axis_points`).

### Exporters

`export_vtk` pads a 1D mesh with a degenerate second axis in `_vtk_axes`, and
reads `host_points` for nD. `export_pgfplots` has a 1D method, a 2D method and a refusal for
3D. Both read `points`, so both depend on the shape. `BrambleMakieExt` reads `points(Ωₕ)` the
same way.

### The two extensions the plan names


- `BrambleKernelAbstractionsExt` (`ext/BrambleKernelAbstractionsExt.jl`) has two roles. It supplies the device kernels behind the
  `_launch_*mesh1d*` stubs (`_launch_uniform_mesh1d_init!`, `_launch_nonuniform_mesh1d_metrics!`,
  `_launch_half_points!`, `_launch_spacing!`, `_launch_half_spacing!`,
  `_launch_refine_indices!`), which take plain vectors and are unchanged. And its D >= 2
  `Rₕ!` and `avgₕ!` kernels (`_restriction_nd_kernel!`, `_cell_average_nd_kernel!`) take
  `points(Ωₕ)` and `half_points(Ωₕ)` as a tuple of top-level device arrays, because Adapt
  converts a tuple element by element and not a struct that nests the same arrays. The nD
  `points` must stay a tuple of arrays.
- `BrambleMeshesExt` (`ext/BrambleMeshesExt.jl`) has `Meshes.viz` for `MeshnD{D}` (a `RectilinearGrid` over `points`) and
  for `Mesh1D` (a throw). Both are named by type, so they merge into one `Mesh{D}` method, and
  its precompile workload builds a 2D `MeshnD`.

Other extensions touch a mesh without naming a family: the Enzyme extension has rules for
`_levelset_grid` and a guard on `_levelset_box_bounds`, and its GMG rules take
`Annotation{<:AbstractMeshType}`; `BramblePolyesterExt` and the core `@batch` split reach a mesh
through `_walk_mesh` and `_batch_state_type`.

### Random points

A non-uniform axis draws its interior points from the global RNG, or from
`_MESH1D_RNG` once `_seed_mesh1d_rng!` is called (#320, #868). The draws happen axis by axis in
the order of `submeshes`. The unified build keeps the same order, or a seeded non-uniform mesh
has different points from the old layout's.

## 5. Direct submesh mutations in `test/` and `docs/`

This is a recount, not the issue's figure. The search was every mutator (`set_points!`,
`change_points!`, `iterative_refinement!`, `markers!`, `set_markers!`, `set_indices!`,
`_set_points!`, `_change_points!`, `_store_markers!`, `_commit_refined_points!`,
`_refine_indices!`, `_set_state!`) whose first argument is `X(i)`, `X(j)`, `X(k)`, `X(d)`,
`X(1)`, `X(2)`, `X(3)`, `X(Dim)`, `X(dim)`, `X(ax)` or `X(axis)`, with `Bramble.` allowed
before the mutator. The call-on-call form (`copy(M)(1)`) was searched separately and gave one
more. A variable bound to a submesh and mutated later (`v = Ωₕ(1)` then `set_points!(v, …)`)
was searched in `test/`, `docs/` and `benchmark/` and does not occur.

Result: 67 calls on 66 lines in 15 test files, and no live mutation in `docs/`. The issue's
"63 in 17 files" does not reproduce: dropping the 4 refusal assertions in `mesh_state.jl`
gives 63 calls, but in 15 files. `docs/` has one prose line,
in `docs/src/tutorials/mesh.md`, which names `iterative_refinement!(Ωₕ(1))` as the call not to
make. `docs/`, `README.md` and `benchmark/` hold no other submesh mutation.

| Kind | Files (calls) | Calls | Migration |
|---|---|---|---|
| A. Moves one axis to build a non-uniform mesh | `test/ext/metal_fullstack.jl` (5), `test/form/symmetrize.jl` (2), `test/space/centered_difference.jl` (5), `commutation.jl` (2), `difference.jl` (2), `discrete_calculus_identities.jl` (9), `inner_product.jl` (5), `sbp_identities.jl` (5), `sobolev_inequalities.jl` (5), `star_difference.jl` (7), `vector_elements.jl` (2) | 49 | `set_points!(Ωₕ, d, pts)`, or one `change_points!(Ωₕ, pts)` with the tuple |
| B. Mutates one axis to test staleness | `test/space/weights_staleness.jl` (2, the 3-argument `change_points!` on `Ωₕ(1)` and `Ωₕ(3)`), `test/form/kronecker_edge.jl` (7: `set_points!`, `change_points!`, the same points again, `mutate_and_back` twice, `refine_one_axis`, and a 3D `change_points!`) | 9 | the version must still bump when the parent moves; `refine_one_axis` becomes a refusal test |
| C. Tests the submesh refusal or the submesh state | `test/mesh/mesh_state.jl` (8: three `@test_throws` on `M(1)`, one on `copy(M)(1)`, four "submeshes move as before"), `test/mesh/meshnd.jl` (1, the `_check_submesh_sizes` error after `iterative_refinement!(Ωₕ(1))`) | 9 | rewritten as tests of the view's `ArgumentError`, which names `set_points!(Ωₕ, d, pts)` |

Other test and docs code that reads through `Ωₕ(i)` or names the families, and so changes
without being a mutation:

- 53 test files call `X(i)` on a mesh, almost all to read `points`, `npoints` or
  `is_uniform`. The view serves them. Three cases need more than a read: `gridspace(mesh(W)(2))`
  in `test/form/kronecker_projection.jl`, `points(mesh(W)(1)) isa Vector{T}` in
  `test/ghost/backends.jl`, and `_walk_mesh(G)(1)` in `test/mesh/ghost_mesh.jl`.
- 19 test files name `Mesh1D`, `MeshnD` or `submeshes`: `test/mesh/meshnd.jl`, `mesh_state.jl`,
  `meshes.jl`, `constructors.jl`, `mesh1d.jl`, `test/ext/meshes_ext.jl`,
  `test/utils/batch_split.jl` (`isa Mesh1DState`, `isa MeshnDState`), and twelve more with one
  to three mentions each. `test/mesh/meshnd.jl` also tests `length(Ωₕ.submeshes) == D`.
- `test/TestUtils.jl` adds a method of `Bramble.MeshnD(::CartesianProduct{3}, ::MeshMarkers,
  ::CartesianIndices{3}, ::Backend, ::Tuple)` that errors under the `unit` group (#650). It
  works because every 3D mesh goes through that constructor. The unified build needs a
  constructor that plays the same part, or the guard moves.
- `docs/` code that reads `Ωₕ(d)`: `docs/src/solution_plot.jl`, `docs/src/deformed_plot.jl`,
  `docs/gallery_figures.jl`, six pages in `docs/src/examples/`, `docs/notes/examples/`, and
  `benchmark/operator_routes.jl` and `benchmark/batch_survey.jl`. All read `points`, `point`
  or spacings, which the view answers.

## 6. Public names that change meaning

| Name | Today | Under the layout |
|---|---|---|
| `Mesh1D`, `MeshnD` (`public`) | structs with 4 and 5 type parameters (`Mesh1D{BT, CI, VT, T}`, `MeshnD{D, BT, CI, SM, T}`) | aliases of `Mesh{1}` and `Mesh{D}`. Code that spells the parameters breaks: `_batch_state_type`, `_host_mirror_mesh`, the `show` method, `isa Mesh1D` checks in tests. `MeshnD{1}` becomes the same type as `Mesh1D`. |
| `Ωₕ(i)` | the parent's own mutable `Mesh1D`, shared | a live, read-only axis view |
| `set_points!` (`public`), `change_points!` (`public`), `iterative_refinement!` (exported), on a submesh | moves that axis; the parent keeps a stale index set after a refinement, and its version is the sum | throws an `ArgumentError` naming `set_points!(Ωₕ, d, pts)`. The parent forms stay. |
| `mesh` (exported) | returns a `Mesh1D` or a `MeshnD` | returns a `Mesh{D}`; `typeof` and `show` text change |
| `Mesh1DState`, `MeshnDState` | private, described in `docs/src/api/meshes.md` | gone, replaced by `MeshState` |
| `submeshes` | private, in `docs/src/api/meshes.md`'s list of private names | gone |
| `GhostMesh` (`public`), `G(i)`, `physical_mesh` | `GhostMesh{D, M, P}` with `M`, `P` a `Mesh1D` or `MeshnD`; `G(i)` is the padded axis submesh | `M` and `P` are `Mesh{D}`; `G(i)` is a view of the padded parent |
| `polygon_spaces` (`public`) | `(Ωₕ::MeshnD{2}, label, g)` | `(Ωₕ::Mesh{2}, label, g)` |
| `GeometricMeshHierarchy` (exported) | `Vector{typeof(Ωₕ)}`, `H[end] === Ωₕ` | the same, if `MeshState` carries no point counts |
| `points`, `half_points`, `spacings`, and the other accessors (exported or `public`) | vector for D = 1, tuple for D >= 2 | unchanged only if `Mesh{1}` keeps the vector shape |
| `_mesh_version` (private; read by `SpaceWeights.built_version` and the stale-weights errors) | the stored counter, or the sum over submeshes | one stored counter; the errors fire as before |

Prose that states the old contract and has to change with it:

- `docs/src/api/meshes.md`: the `@docs` entries for `Mesh1D` and `MeshnD`, and the "Immutable
  mesh state" section (a `MeshnD` "builds a `MeshnDState` on demand from its submeshes'
  states"; the refusal of "a move of a submesh of one").
- `docs/src/internals/mesh.md`: the level-set page says `mesh` "hands the submeshes' points as
  seeds"; the ghost page says the padded mesh is "of the same kind (`Mesh1D` or `MeshnD`)", "a
  real mesh with submeshes of its own", that `G(i)` is "the padded axis submesh", and that the
  padded points follow `change_points!` "through the version stamp of its submeshes".
- `docs/src/tutorials/mesh.md`: "a tensor product of 1D submeshes, stored per axis";
  "`Ωₕ_2d(k)` is the submesh along axis `k`, and everything said above about a 1D mesh applies
  to it", followed by an `@example` that prints `Ωₕ_2d(1)`; and the refinement paragraph.
- `docs/src/api/forms.md` ("over a `MeshnD`") and `docs/notes/internals/space.md`,
  `docs/notes/internals/gpu.md`, `docs/notes/internals/ad_coverage.md`,
  `docs/notes/bool-audit-v4.1.4.md`.
- Docstrings in `src/`: `mesh` (`constructors.jl`), `is_collapsed`, `iterative_refinement!`,
  `hₘᵢₙ` and `points` (`interface.jl`), `GhostMesh` and `physical_mesh` (`ghost_mesh.jl`),
  `GeometricMeshHierarchy` (`gmg_hierarchy.jl`), `polygon_spaces`, `kronecker_operator`, and
  the docstrings of the two families themselves.
