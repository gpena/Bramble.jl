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

`_one_sided_corners!` (src/assembly/ghost_relations.jl) pushes the moved corner entry, times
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
