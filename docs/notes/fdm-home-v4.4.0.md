# Where the fast-diagonalisation solver lives (#1046)

Subplan S3.2 of `.claude/plans/v4-4-0-part4.md`. The question: move the FDM and Schur
solver out of `ext/BrambleKroneckerExt.jl` into `src/solvers/`, so that `fdm_solve`,
`fdm_solve!`, `fdm_factorize`, `fdm_factorize!` and `fdm_preconditioner` work after
`using Bramble` alone. This note reports a measured prototype. The user rules.

## The prototype

Option A of the issue, on the tip of `v4-4-0-part4` after S3.1, in a scratch worktree.
It lands nothing; the patch is
`.claude/plans/v4-4-0-part4-probes/s3.2-fdm-into-src.patch`.

- Sections 2 to 5 of the extension (about 1700 of its 1840 lines) go to
  `src/solvers/fdm_impl.jl`, one file, included after `src/solvers/fdm.jl`. The
  `Bramble.` prefixes are dropped; no body changes.
- The OpenBLAS `gges3` lookup is lazy: a locked first-use lookup replaces the extension's
  `__init__`. It must not cache during precompilation (`Base.generating_output()`), or the
  pointer lands in the image and the first Schur solve crashes the process. The first
  prototype did that: it segfaulted in `dtrmm`, then in `cstemr`. The guard fixes it.
- The extension keeps `Kronecker.kronecker(K)` and a two-call workload for it.
- The FDM half of the extension's workload becomes `_pc_fdm_session()` in
  `src/precompile/solver_sessions.jl`. It is the old calls unchanged, 2D and 3D, not
  trimmed to the per-method rule, so the precompile and image figures are an upper bound.
- The two test files reach internals through `KronExt = Base.get_extension(...)`. In the
  prototype that line is `KronExt = Bramble` in `test/ext/kronecker_ext.jl` and
  `test/ext/kronecker_refactorize.jl`. S3.3 would change it the same way.

Check: `test/ext/kronecker_ext.jl` (1142 pass), `test/ext/kronecker_refactorize.jl` (1557
pass) and `test/ghost/preconditioners.jl` (231 pass) pass in the prototype, with the same
counts as on the base tree. The probe of S3.3 (`fdm_solve` against `Matrix(assemble(a)) \ F`,
symmetric and advective) passes too.

## Conditions

Julia 1.13.4, aarch64 (Apple M-series), AC power, default `-O`, `--startup-file=no`.
Each tree has its own small environment with Bramble (path), Kronecker and Polyester at
identical versions (the two manifests match). Every figure ran through `julia_slot.sh`
with `BRAMBLE_JULIA_TIMING=1`: alone on the pool, load below 2. All runs were clean
(the slot log says so for each). The precompile figures ran in a fresh depot each (a
clone of `~/.julia`'s `packages`, `artifacts` and `registries`, no `compiled`). The load,
census, instance, first-call and invalidation runs used the depot of the first precompile
run of each tree: six alternating launches for load (base, proto, base, proto, ...),
three for first call.

"Base" is the tip as it is. "Proto" is the prototype.

## Table

| | base | proto | change |
|---|---|---|---|
| `using Bramble`, median (min to max), ms | 560.6 (549.3 to 574.6) | 626.3 (621.4 to 638.5) | +65.7 (+11.7%) |
| `using Bramble, Kronecker`, median (min to max), ms | 672.2 (661.5 to 689.6) | 669.1 (665.1 to 682.6) | -3 (inside spread) |
| Bramble precompile, s (two fresh depots) | 43.1, 42.7 | 47.9, 47.1 | +4.6 (+11%) |
| `BrambleKroneckerExt` precompile, s | 7.5, 7.4 | 3.3, 3.2 | -4.2 |
| Bramble plus Kronecker ext precompile, s | 50.6, 50.1 | 51.2, 50.3 | +0.4 (inside spread) |
| Bramble image, MB | 144.1 | 157.4 | +13.2 (+9.2%) |
| Kronecker ext image, MB | 15.3 | 2.3 | -13.0 |
| both images, MB | 159.5 | 159.7 | +0.2 |
| method instances after `using Bramble` | 30220 | 31820 | +1600 (+5.3%) |
| method instances after `using Bramble, Kronecker` | 31770 (570 in the ext) | 31833 (11 in the ext) | +63 |
| census: methods with a cached instance | 3111 | 3282 | +171 |
| census: instances mentioning a workload-private type | 1725 (5.7%) | 1760 (5.5%) | +35 |
| first `fdm_solve`, 2D symmetric, ms | 0.4 to 1.5 (after `using Bramble, Kronecker`) | 1.3 to 1.7 (after `using Bramble`) | both about 1 ms |
| first `fdm_solve`, 2D Schur (advection), ms | 6.7 to 8.2 | 2.1 to 2.4 | proto faster |
| first `fdm_solve`, 3D symmetric, ms | 0.4 | 1.2 to 1.3 | both about 1 ms |
| first `fdm_solve`, proto after `using Bramble, Kronecker`: 2D / Schur / 3D, ms | | 211 to 214 / 310 / 311 to 324 | see below |
| invalidations, `using Bramble`: trees (instances) | 8 (33) | 8 (33) | none |
| invalidations, `using Polyester` after Bramble: trees (instances) | 64 (5815) | 69 (6845) | +5 (+1030) |
| invalidations, `using Kronecker` after Bramble: trees (instances) | 14 (2440) | 16 (2860) | +2 (+420) |
| invalidations owned by Bramble or an extension, all three loads | 0 | 0 | none |

Notes on the table.

- The load figures are the whole `using` statement in the process. Base `using Bramble,
  Kronecker` minus base `using Bramble` is about 112 ms, which matches the planning proxy
  of 113 ms. Kronecker.jl itself is a small part of it (`Kronecker` precompiles in 1.0 s);
  most is the extension's image.
- The precompile figures are the `Bramble` and `Bramble -> BrambleKroneckerExt` lines of
  `Pkg.precompile(timing=true)`, two runs per tree. `BramblePolyesterExt`, which neither
  tree touches, came out at 41.0, 40.2, 40.5 and 40.1 s, so the four runs agree.
- The prototype's workload is the old one unchanged. Under the per-method rule the 3D calls
  shrink to what 2D lacks, so image and precompile growth would be smaller. That was not
  measured.
- The invalidation counts come from `@snoop_invalidations` in a fresh process, with a
  scratch script in the manner of `test/quality/invalidations_snoop.jl` and its trigger
  variant. It prints all trees and all invalidated instances, not only the owned ones; the
  "owned" row is what the gate counts.
- Proto after `using Bramble, Kronecker`: the first `fdm_solve` costs 0.2 to 0.3 s, against
  1 ms for base in the same state. Loading Kronecker invalidates 420 more instances in the
  proto image (2860 against 2440), and the first FDM call recompiles what is invalid. The
  invalidated methods were not listed, so this reading rests on the counts and the timing,
  not on a traced cause. It hits a user who keeps writing `using Bramble, Kronecker` after
  the move.
- Polyester load: 1030 more invalidated instances in proto's image, no owned tree. The
  methods inserted are not Bramble's, so the extra most likely comes from the 1600 more
  instances sitting in Bramble's image for them to hit. Its cost at first call was not
  measured.

## What the move changes for a user

- `fdm_solve`, `fdm_solve!`, `fdm_factorize`, `fdm_factorize!` and `fdm_preconditioner`
  work after `using Bramble`. Nobody needs `using Kronecker` for them.
- `using Kronecker` still adds `Kronecker.kronecker(K)`, the conversion, and nothing else.
- Everyone pays 66 ms more per `using Bramble` (560 to 626 ms), 13 MB more image and about
  5 s more precompile, FDM user or not. An FDM user who loaded Kronecker only for it saves
  about 43 ms (672 to 626 ms).
- Prose to update: the five `Requires [Kronecker.jl] ... call using Kronecker` paragraphs
  in `src/solvers/fdm.jl` (lines 28, 56, 108, 161, 207), the `using Bramble, Kronecker`
  examples in the same file, `src/solvers/matrix_free_preconditioners.jl:295`, and
  `docs/src/api/forms.md:73`. The comments at `src/solvers/matrix_free_preconditioners.jl:300`
  and `:308` name `BrambleKroneckerExt` as the home of the factorisation's methods.
- No dependency changes: LinearAlgebra, SparseArrays and LAPACK are already Bramble's.
- No function is deleted and no behaviour changes.

## What stays in the extension

`Kronecker.kronecker(K::KroneckerLinearOperator)` (section 1, 70 lines) and its own
workload: the only code that needs Kronecker.jl.

## Not measured

- Load, precompile and first-call figures on the per-method workload (the prototype keeps
  the old workload whole).
- The invalidated instances of the Kronecker and Polyester loads, by name.
- GPU, AD and multi-threaded effects. `fdm_solve` has no AD rule and none is added.
- Julia 1.14.
- The docs build with the moved docstrings.

## Recommendation

The move deletes no function and gains this milestone nothing; it buys FDM users one fewer
`using` line and about 43 ms of load if they loaded Kronecker only for it. Every other user
pays 66 ms more per `using Bramble` (+11.7%), 13 MB more image (+9.2%) and about 5 s of
precompile, and a user who keeps `using Bramble, Kronecker` after the move pays 0.2 to 0.3 s
on the first `fdm_solve`. Invalidations owned by Bramble stay at zero and the three test
files pass. v4.1.2 ruled 240 more method instances on `using Bramble` a load-time
regression; this move adds 1600 and 66 ms, so by that rule it is one too, and the ruling is
the user's. If the user keeps FDM in the extension, S3.3 is abandoned in writing and #1046
closes with S3.1 and this note.
