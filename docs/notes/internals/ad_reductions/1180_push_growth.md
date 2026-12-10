# #1180: the wrong reverse derivative at a one-sided traction corner

Reduction of gpena/Bramble.jl#1180, the `λ` case: with the reverse rules on
`Bramble._corner_entry` deleted, Enzyme's reverse derivative of `closure(constrained(S × S,
...))` with `λ` in the tractions' `K` is −796.53 against ForwardDiff's 648.43. The
Bramble-free reproducer is `1180_push_growth.jl`, next to this note. Both are pinned in
`test/ext/enzyme_upstream_pins.jl`.

Measured 2026-11-29 on Julia 1.13.4, Enzyme 0.13.221, macOS arm64, 1 thread, `--optimize=1`,
`--check-bounds=yes`, at 3fee7d1b (`main`).

## Cause

Enzyme's reverse mode drops the derivative of an entry `push!`ed onto a vector when the push
grows the vector's memory. In the bare script, four pushes of `p` onto an empty vector give
6p for a derivative of 8p: the fourth push grows the capacity from 3 to 9 and its entry is
lost. Forward mode is exact, and so is reverse mode with `sizehint!(vals, 8)` before the
pushes.

`_one_sided_corners!` (src/assembly/ghost_relation_rows.jl) pushes the moved corner entry, times
each of its three weights, onto the `vals` of `_relation_rows`. Each of those pushes can grow
`vals`.

| Change, on the pin's `λ` case | Enzyme reverse | ForwardDiff |
|---|---|---|
| none (rules deleted) | −796.53 | 648.43 |
| `maxtypeoffset!(4096)` | −796.53 | 648.43 |
| `sizehint!(vals, length(vals) + 3)` before the corner's pushes | −796.71 | 648.43 |
| `sizehint!(vals, 1 << 16)` where `_relation_rows` creates `vals` | **648.43** | 648.43 |

The third row reallocates `vals` on every corner, in `sizehint!` itself: a reallocation
Enzyme also gets wrong in reverse mode, as in EnzymeAD/Enzyme.jl#3908 (`filter!` and
`sizehint!` on Julia 1.12 and 1.13). Reserving the room once, before any push, makes the
case exact to 1e-15.

## How the cuts went

A stand-in of the corner code (copy a row into `rows`, `cols`, `vals`, sum and zero the
ghost's entries, push the total times three weights, build the sparse matrix) was wrong
with or without `_corner_entry`, the zeroing, the final `sparse` and the guard. The
`sparse(I, J, V)` constructor alone was exact. Cutting the pushes then showed that the
answer depends on how many entries the vector holds before the last push: two pushes and a
third were exact, three and a fourth were wrong, and `sizehint!` made every case exact.

Some pushes of values loaded from another array came out exact (`m1` in the scratch runs,
the row copied from a vector `sv`), so not every growing push loses its entry. Which ones do
was not pinned down.

## The fix (#1336)

`_relation_rows` now counts its entries before the first push and calls `sizehint!` on
`rows`, `cols` and `vals` once. The count is structural, so it holds for any values: the
entries of each ghost's row, plus three per (row, one-sided facet, component) for the
corners. The reverse rules on `_corner_entry` and the function itself are gone, and
test/ext/enzyme_relations_corner_reverse.jl checks `λ` and `β` against ForwardDiff to
1e-8. The pin in test/ext/enzyme_upstream_pins.jl now reverts the reserve and expects the
wrong derivative. `_relation_ghosts!` and `_one_sided_corners!` loop over the components
instead of recursing on `Base.tail` (#1316).

## The other `push!` sites on a reverse path

Each site below grows a vector from empty during a reverse pass. None reserves its room.
"Covered" names a reverse cell that goes through the site with an active value and matches
ForwardDiff to 1e-8; such a site is checked and left alone. A site without such a cell is
also left alone here: a fix there is a new issue, not part of #1336.

| Site | Pushed value | Reverse coverage | Verdict |
|---|---|---|---|
| ghost_relations.jl:606 (`_add_term`) | `nonzeros(M)[q]`, loaded | corner_reverse `λ` (via `_relation_matrix`) | checked |
| ghost_closure_solve.jl:311-316 (`_relation_closure`) | `v`, `-v`, loaded from `R` | corner_reverse `λ`, `β`; enzyme_relations_composite reverse | checked |
| ghost_closure_solve.jl:391 (`_block_solve`, 1-node blocks) | `nonzeros(Bt)[q] / c`, computed | corner_reverse `λ`, `β`; enzyme_relations reverse | checked |
| ghost_closure_solve.jl:407 (`_block_solve`, dense blocks) | `X[a, c]`, loaded | corner_reverse (the corner block); enzyme_relations "dense block" reverse | checked |
| ghost_form_construction.jl:181 (`_polygon_moves!`) | `k`, `coff + q`, `s`: all `Int` | none needed: no float is pushed | checked |
| ghost_form_construction.jl:335-338 (`_ghost_reduction_map`) | `s * ev[p] * eu[q]`, computed | enzyme_relations `:robin`, reverse (`form(C, C, ...)` with `β` active in `E`) | checked |
| ghost_kronecker.jl:214-227 (`kronecker_operator` of a ghost form) | `one(S)` and `nz[q]` of the closure | none: no reverse cell builds the operator inside the loss | checked, not covered |
| kronecker_block.jl:221 (`SparseMatrixCSC(::KroneckerBlockOperator)`) | `append!` of `findnz` values | none: enzyme_policy_cases builds `K` outside the loss | checked, not covered |
| kronecker_apply.jl:157 (`SparseMatrixCSC(::KroneckerLinearOperator)`) | `append!` of `c .* v` | none, as above | checked, not covered |

The bare reproducer loses only some growing pushes (see "How the cuts went"), so a site
with no covering cell may well be right. The last three would need a reverse cell that
builds the Kronecker operator from active data before anyone can say.
