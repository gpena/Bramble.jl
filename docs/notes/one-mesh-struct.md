# One mesh struct: layout, migration and recommendation (#787, S4)

Written against the prototype branch `unified-mesh` (first named `proto/one-mesh-787`) at `bd492032` (cut from `main 4c955b31`,
never merged) and the census in [`one-mesh-struct.census.md`](one-mesh-struct.census.md). The prototype keeps
`Mesh1D` and `MeshnD` beside the new `Mesh{D}` so the two layouts can be compared in one tree; the
implementation would delete the old structs. This note changes no source file.

The measured figures are not in yet. The timed run (S3.2) happens after the pull request opens, and
its results go in
[`one-mesh-struct.measurements.md`](one-mesh-struct.measurements.md). Every timing, specialisation
and invalidation statement below is marked pending. The only figures given are byte counts from the
prototype's tests, which are equalities and not timings.

## Layout

The prototype follows the layout of the issue comment (2026-10-29) with three departures.

```text
_Axis{VT}                  pts, half_pts, half_spacings, spacings, collapsed, uniform
MeshState{D, BT, T, AX, WT} set, backend, axes::NTuple{D, _Axis}, words, version, uid     (immutable)
Mesh{D, S, A}              state, markers, marker_ids, marker_stamp, predicate_labels, axis_meshes
```

`MeshState` is immutable and holds arrays and bits only, so a task can take it (#437). `Mesh` is
mutable. It stores one state, and every mutation of the points swaps in a new one with `version + 1`.
A marker store rebuilds the marker words and redraws `marker_stamp` and leaves the version alone, as
a `Mesh1D` does. The mesh type carries no function type: markers sit in `MeshMarkers`, a `Dict`
field, and predicate labels in a `Vector{Symbol}`.

Departures from the issue comment:

1. A third type parameter `A` and a field `axis_meshes`. The comment had no place for per-axis data.
   The first prototype went without and kept a global `WeakKeyDict` cache of the axis spaces that
   `is_separable`, `kronecker_operator` and `fdm_solve` build. After every `change_points!` the
   unified layout then allocated 1 to 11% more than the old one (S2.7), because a new state missed
   the cache. S2.10 replaced the cache with persistent axis meshes: from 2D on, `axis_meshes` holds
   `D` `Mesh{1}`s built with the mesh and sharing its axis arrays; a move refreshes them in place. It
   is `()` on a 1D mesh, which is its own axis, and `nothing` on an axis mesh. `A` is
   `Union{Nothing, Tuple}`, so it adds no per-problem variation: the type of a `Mesh{2}` does not
   depend on the domain.
2. No `CI` parameter and no `indices` field (#1073): the indices follow from the point counts.
3. `Mesh1D` and `MeshnD` are not aliases on the prototype branch (the control arm needs the old
   structs). Under adoption they become `Mesh{1}` and `Mesh{D}`; `MeshnD{1}` is never produced
   today either.

Bytes after a move now equal the old layout's. A whole move cycle (`change_points!` then the call)
allocates, unified against old: 2D `is_separable` 32832 / 32832, 2D `kronecker_operator` 39856 / 39856,
3D `is_separable` 41504 / 41504, 3D `kronecker_operator` 59248 / 59248. The threaded `_kron_axis_space`
still rebuilds on every call, as the old layout does.

## Walk state

`_walk_mesh(Ωₕ)` returns the stored `MeshState` as it is, and `s(d)` the immutable `_Axis`. The old
`MeshnD` rebuilt its state on every walk from its submeshes' states, and its version was the sum of
the submeshes'. Here the state exists once and the version is one stored counter, so a walk costs a
field read. A state taken before a point change with an unchanged count still aliases the mutated
arrays, as a `Mesh1DState` does; only `version` tells it is stale. The stale-weights errors read
`_mesh_version` and fire as before.

Hot loops read `_Axis` values off the state. Whether that changes a warm time is pending
(S3.2, see [Execution](#Execution)).

## What replaces the submesh

`Ωₕ(d)` on a `Mesh` is a live, read-only axis view, `_AxisView`, an `AbstractMeshType{1}`. It holds
the parent and the axis number and forwards to the stored axis mesh, so a view taken before a
`set_points!(Ωₕ, d, pts)` sees the new points. A snapshot would bring back the staleness the layout
removes. A mutator called on it throws an `ArgumentError` that names `set_points!(Ωₕ, d, pts)`. It
answers the geometric accessors, carries `:boundary` and `:interior`, and `_walk_mesh(Ωₕ(d))` is the
axis state. On `Mesh{1}`, `Ωₕ(d)` is the view for `d == 1`.

What this deletes, from the census: the `_Mesh1DLike` and `_MeshnDLike` unions,
`parent_predicate_labels` and its forwarders, `_stamp_submeshes!`, the predicate-parent guard, the
version sum, the per-walk rebuild, `_check_submesh_sizes`, and one copy of each duplicated shell
method (marker storage, `copy`, `deepcopy`, `show`).

Four callers use `Ωₕ(d)` as a full 1D mesh (`_kron_axis_space`, `_ghost_kron_axis_space`,
`_host_mirror_mesh`, `space_weights`). They take the axis mesh behind the view.

Known gaps of the prototype's view, to settle in the implementation:

- `_AxisView` first had no `_walk_mesh`, so generic `AbstractMeshType{1}` code that calls
  `_walk_mesh(Ωₕ(1))` (the `is_uniform` method in `queries.jl`, for one) threw. S2.5 and S2.9 patched
  it type by type; S2.10 gave the view `_walk_mesh` through the axis mesh. The implementation needs
  one answer instead of a per-type patch: either every generic 1D method takes an axis state through
  one accessor, or the view is a `Mesh{1}` in the type system.
- `b(D + 1)` throws `BoundsError` where a `Mesh1D` returns itself.
- `half_point(m, ::CartesianIndex{1})` answers where `Mesh1D` has `Int` only. More permissive; no
  caller relies on the throw.

## Migration path

The census gives a verdict for every function with a method on the old families: 80 functions,
150 methods in 11 files. Most merge into one method on `Mesh{D}`; the per-axis ones move to the view
or to `_Axis`; a few are deleted. The census also lists the callers of `Ωₕ(i)` in `src/` and `ext/`
(none in `ext/`), the 67 direct submesh mutations in 15 test files, and the public names that change
meaning. The prototype has already carried over, with results equal to the old layout's: construction,
`change_points!`, `set_points!`, `gridspace`, assembly, runtime operators, the Kronecker projection,
`locate_cell`, `getindex`, the 1D spacing queries, the ghost mesh and the fitted grids.

Steps, in an order that keeps `main` green at each:

1. Add `Mesh{D}` with the axis meshes and the view, next to the old types (the prototype).
2. Switch consumers to `Mesh{D}`: `_batch_state_type`, `space_weights`, the Kronecker projection,
   `locate_cell`, the extensions' device mirror. The prototype's `mesh_unified_consumers.jl`,
   `mesh_unified_kron.jl` and `mesh_unified_locate.jl` are the starting code.
3. Switch the ghost mesh and `polygon_spaces` (see below).
4. Rewrite the 67 direct submesh mutations in tests and docs to `set_points!(Ωₕ, d, pts)` or
   `change_points!`.
5. Delete `Mesh1D`, `MeshnD`, their states and the unions; alias the two names.
6. Update the prose the census lists (`docs/src/api/meshes.md`, the mesh tutorial, the docstrings
   named in section 6 of the census).

The steps are filed as #1386, #1387, #1388, #1389, #1390 and #1391, in that order, under
milestone v4.6.0.

Two pieces of the prototype copy code that the implementation must not keep twice:

- `polygon_spaces(::Mesh{2})` repeats a 10-line prologue of `polygon_space.jl`, token for token. It
  is a drift risk for as long as both methods exist; step 3 removes the old method.
- The `locate_cell` arithmetic is copied from `mesh1d.jl`; it becomes the only copy at step 5.

## What D = 1 keeps

The census (section 4) lists what `Mesh1D` relies on, and the prototype keeps those specialised 1D
paths unchanged. That covers the uniform flag (`_Axis.uniform`, same default tolerance),
`locate_cell` (an O(1) estimate on a uniform host mesh, a search otherwise), `is_separable` returning
false and `kronecker_operator` throwing for `D = 1`, `star_spacings` and `_innerh_weights!`. Return
shapes stay a vector per quantity in 1D and a tuple of vectors from 2D on. Two differences:

- `locate_cell(::Mesh{1}, ::NTuple{1})` returns `Int` like `Mesh1D`; a 1D `MeshnD` gave
  `CartesianIndex{1}`, which no longer exists as a type.
- The device branch of `locate_cell` is copied but not reachable: the unified mesh is host-only in the
  prototype, so that branch is untested. The device mirror (`_host_mirror_mesh`) is a migration step
  of its own.

GMG coarsening, `iterative_refinement!`, the exporters and both extensions have a verdict by reading
in the census and are not prototyped.

## Compilation

Pending. The timed run measures, per arm, package precompile seconds in a fresh depot, load time,
and for each phase (construction, assembly, runtime operator, ghost and polygon spaces, `move_cycle`)
the first-call seconds, `--trace-compile` roots, specialisation and invalidation counts. The arms are
`base_old` (`main` as is, precompile workload off), `proto_old` (the prototype tree running the old
layout), `proto_unified` (the prototype tree running `Mesh{D}`) and `base_wl` (`main` with its
precompile workload on, as the reference for what users load today). The unified layout has no
workload, so running every arm with workloads off gives both layouts the same inference to pay. Figures:
[`one-mesh-struct.measurements.md`](one-mesh-struct.measurements.md).

What would change the recommendation: a first-call or precompile-time increase for `proto_unified`
over `base_old` that clears the launch spread. `proto_unified` against `proto_old` is the secondary
reading: it isolates the layout from the rest of the prototype tree, and `proto_old` against
`base_old` shows what carrying both families costs, which the unified layout does not owe.

## Execution

Pending. The timed run measures warm times and warm bytes for the same phases on non-uniform 1D, 2D
and 3D meshes, at the default `-O`, in an exclusive run with three launches per arm; a difference
counts only if it exceeds the spread across launches. Figures:
[`one-mesh-struct.measurements.md`](one-mesh-struct.measurements.md).

What would change the recommendation (O18): any warm-time or allocation gap on `proto_unified`
against `base_old` for assembly or the runtime operators, outside the launch spread. That rules out a
plain "unify" until a fix lands. The per-axis refresh in `change_points!` already landed in S2.10, so
a remaining `move_cycle` gap would send us first to the threaded `_kron_axis_space` rebuild on every
call (the old layout does it too) or to the cost of the refresh itself. Neither has been timed.
`proto_unified` against `proto_old` is the secondary reading. A 0 B refill on the old layout stays
0 B on the unified one (tested serial, Polyester and threaded).

## AD

Enzyme forward and reverse through a space on the unified mesh match ForwardDiff under `CpuSerial`
and `CpuPolyester` (48 of 48 cells, equal to the old layout's; S2.4). Under `CpuPolyester` the
assembly and `∇ₕ`, `D₋ₓ`, `Mₓ` enter the threaded Enzyme rules on both layouts; `Δₕ` has no threaded
kernel on either, so its gradient is serial under `CpuPolyester`. A threaded `Δₕ` is separate work.

Pending: first-call and warm Enzyme gradient seconds and warm bytes, reverse and forward, under
`CpuSerial` and `CpuPolyester`, per layout, and the `move_cycle` phase with AD (a gradient after a
point move). A gradient with respect to the mesh points is not prototyped on either layout. Figures:
[`one-mesh-struct.measurements.md`](one-mesh-struct.measurements.md).

What would change the recommendation: a warm-time or allocation gap on `proto_unified` against
`base_old` in any AD row outside the launch spread, with `proto_old` as the secondary reading. Enzyme
reads the immutable state, so the first place to look is whether the nesting (an `NTuple` of `_Axis`)
costs reverse mode more than `Mesh1DState`'s flat fields. If it does, flatten the walk state the
kernels see.

## Ghost, padded and fitted meshes

Ghost mesh. `GhostMesh(Ωₕ::Mesh; ghosts)` is the same wrapper type, with a `Mesh{D}` padded mesh
built from the padded axis vectors in one step. A stale padded mesh is refreshed by one
`change_points!` on the padded parent, never axis by axis. Ghost-space assembly equals the old
layout's, including Robin, Neumann and Dirichlet, under `CpuSerial`, `CpuThreaded` and `CpuPolyester`
(S2.5). `G(i)` is a view of the padded parent. The implementation deletes the per-axis refresh of the
padded submeshes and the "version stamp of its submeshes" prose.

Open on both layouts (#807): `set(G)` is fixed at construction and stops bounding the padded points
after a move. The layout does not cause it, but it makes the fix local: the padded set lives in
`MeshState.set`, so `change_points!` on the padded parent can store the new set together with the new
axes in the one state it already writes.

Fitted grids. For a polygon or level-set domain, `_unified_mesh` closes the grid lines on plain vectors
before the mesh exists, then builds one state; the old layout builds the mesh and closes axis by axis.
Points and labels equal the old layout's for polygons (non-convex included) and the five level-set
curves, and `polygon_spaces(::Mesh{2}, label, g)` assembles the same matrix (S2.6). `set_points!`
refuses on a polygon mesh (predicate labels) on both layouts; `change_points!` with three arguments
moves it. The prologue duplication is under Migration path.

## Public API

`Mesh1D` and `MeshnD` stay as names, aliases of `Mesh{1}` and `Mesh{D}`. Code that spells their type
parameters breaks (`Mesh1D{BT, CI, VT, T}`, `MeshnD{D, BT, CI, SM, T}`): in `src/` the batch split,
the host mirror and `show`; in user code, any `isa` on the parameters. Direct mutation of a submesh
stops working: `set_points!(Ωₕ(1), pts)` throws an `ArgumentError` naming the parent call. The census
section 6 has the full table; the changes of meaning are `Ωₕ(i)`, `set_points!`, `change_points!` and
`iterative_refinement!` on a submesh, `mesh`, `GhostMesh`, `G(i)`, `polygon_spaces` and the accessors'
shapes (kept). `Mesh1DState`, `MeshnDState` and `submeshes` are private and go. Public semantics
change, so the release that carries it is a minor one at least, with the old call named in the error.

Answers to the three older issues:

- #762: the mesh type may not grow parameters that vary per problem. `Mesh{D, S, A}` has none:
  predicate markers are in the `markers` field and `predicate_labels`, domain markers (polygon,
  level set) are consumed at construction and leave only the closed axes and the labels. A test pins
  `typeof` equal for two domains that differ only in a predicate marker, and a check that no type
  parameter is a function type. A future domain-as-field design has a place to live (a field of
  `Mesh`) without entering the type.
- #807: see the ghost section. The layout keeps the padded set with the state, so it can follow a move.
- #1073: the unified state has no `indices` field; `indices(Ωₕ)` is derived from the point counts. It
  is the smaller standalone step the issue comment names, and the prototype shows it costs nothing in
  the tests.

## Recommendation

Recommendation: unify.

This is provisional until S3.2. The evidence now covers correctness and bytes and says nothing about
time. The unified layout equals the old one on geometry, assembly, runtime operators, Enzyme gradients under two
policies, the ghost mesh and the fitted grids; bytes after a move are equal in the four cases above;
the migration is large but mechanical (80 functions, the 67 test mutations) and the census gives a
verdict for each. The open items are named: one answer for `_walk_mesh` on the view, the duplicated
polygon prologue, `set(G)` (#807), the missing threaded `Δₕ`, the unreachable device `locate_cell`
branch, and the `b(D + 1)` and `half_point` differences.

S3.2 changes it as follows.

- A warm-time or allocation gap on `proto_unified` against `base_old` for assembly or any AD row,
  outside the launch spread, rules out a plain "unify". The call becomes "unify partially", or a fix
  lands first and the note names it. Where to look first: the threaded `_kron_axis_space` rebuild or
  the refresh's own cost for `move_cycle` rows, the walk state's nesting for AD rows. These are places to look, not measured causes.
- A first-call or precompile-time increase that clears the spread, with no gap in warm time, leaves
  "unify" and records the cost.
- No difference outside the spread in any phase keeps the call. It then rests on the deleted code
  and the removed staleness cases, with no speed claim.
- A unified layout slower everywhere, with no local fix, moves it to "keep both".
