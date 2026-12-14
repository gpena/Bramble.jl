# #1544: Enzyme reverse cannot compile assemble of an eight-term form under --check-bounds=yes

Reduction of gpena/Bramble.jl#1544: under `--check-bounds=yes`, the flag `Pkg.test` sets,
reverse mode through `assemble` of a form with enough scaled terms throws an
`EnzymeInternalError` while compiling, with no gradient. Two scripts sit next to this note.
`1544_check_bounds.jl` is the Bramble case: `assemble` of a scalar form whose integrand is
`sum(p[k] * innerₕ(u, v) for k in 1:n)`, with seven terms (passes) and eight (fails).
`1544_rerooting.jl` is a Bramble-free shape of the same Enzyme error; its header holds the
mechanism and its limits.

Reproduces: `julia --startup-file=no --project=test --threads=1 --optimize=1
--check-bounds=yes docs/notes/internals/ad_reductions/1544_check_bounds.jl` from the
repository root prints `RED1544|<name>|<result>|<seconds>s` per case. Today `k7` is `ok
1.2e-16` (131.3 s) and `k8` is `EnzymeInternalError` (19.7 s). Under `--check-bounds=auto`
both are `ok 0.0` (54.1 s and 42.8 s). The exit status is 0 whatever Enzyme does, so a fixed
Enzyme shows as `ok` on the `k8` line.

Reproduces (Bramble-free): the same command with `1544_rerooting.jl` prints
`RED1544B|<case>|<result>|<seconds>s`. Today `big` is `rerooting` (22.3 s) and `small` is
`ok` (43.1 s). `big` is `rerooting` under `--check-bounds=auto` too.

Fix site: Enzyme upstream, `FixupJuliaCallingConvention.cpp` (the sret rerooting check). No
Bramble change removes it.

Upstream: EnzymeAD/Enzyme.jl#3953 (open) fixes it, once its two unqualified `value_type`
calls are written `LLVM.value_type` ("Upstream fix" below). Twelve or more terms fail with a
second error, probably EnzymeAD/Enzyme.jl#3429 (PR EnzymeAD/Enzyme.jl#3435).

Workaround: none in Bramble. Under `--check-bounds=auto`, Julia's default, the same forms
differentiate. Under `yes`, a scalar form of seven or fewer scaled terms differentiates, and
a 2- or 3-component form of six or fewer.

Enzyme: 0.13.221 and 0.13.222 (the second only for `k8`, still `EnzymeInternalError`), Julia
1.13.4, macOS arm64, one thread, `-O1`.

## What fails

Each case is `Enzyme.gradient(set_runtime_activity(Reverse), Const(f), p)` against
ForwardDiff, with `f(p) = sum(abs2, nonzeros(assemble(form(W, W, ...))))` and the form built
inside `f`, on a non-uniform 2D mesh of 9 by 8 nodes, `CpuSerial`. `v<c>k<n>` is a
`c`-component space with `n` terms `sum(p[k] * innerₕ(u(mod1(k, c)), v(mod1(cld(k, c), c)))
for k in 1:n)`; for `c = 1` the term is `p[k] * innerₕ(u, v)`. Under `--check-bounds=yes`:

| Case | Result | Time |
|---|---|---|
| `v1one` (`p[1] * innerₕ(u, v)`) | 2.2e-16 | 10 s |
| `v1k4`, `v1k5` | 0.0 | 47 s each |
| `v1k6` | 3.3e-16 | 78 s |
| `v1k7` | 1.2e-16 | 114 s |
| `v1k8` | `EnzymeInternalError` | about 60 s |
| `v1k9` | `EnzymeInternalError` | 32 s |
| `v2one`, `v2k4` (written out) | 2.2e-16 | 8 s, 11 s |
| `v2k6` | 1.1e-16 | 128 s |
| `v2k7`, `v2k8` | `EnzymeInternalError` | not logged |
| `v2k9` | `EnzymeInternalError` | 92 s |
| `v3one`, `v3off` (`u(1), v(2)`), `v3diag` (3 terms written out) | 2.2e-16, 2.2e-16, 1.4e-16 | 15 to 18 s |
| `v3k5` | 1.7e-16 | 107 s |
| `v3k6` | 2.9e-16 | 181 s |
| `v3k7` | `EnzymeInternalError` | 191 s |
| `v3k9` (the issue's form) | `EnzymeInternalError` | 209 s |

The same forms under `--check-bounds=auto`:

| Case | Result | Time |
|---|---|---|
| `v1k9` | 1.5e-16 | 64 s |
| `v1k12` | 1.8e-16 | 118 s |

The issue reports `v3k9` at `auto` as 9.6e-17, and the #1537 pins run it there and pass.

Threshold under `yes`: a scalar form fails from 8 terms, a 2- or 3-component form from 7;
one term fewer passes in each. The `0.0` on `v1k4` and `v1k5` is the relative error of an
exact match, not a dropped gradient.

## The error

With `Enzyme.Compiler.VERBOSE_ERRORS[] = true`, the message of `v1k8` is `Illegal GC setup
in which rerooting is required`. Without it, the log shows only `EnzymeInternalError`, so
the nine-term cases of the issue were never seen to give this message. They take the same
path as `v1k8`, though: on EnzymeAD/Enzyme.jl#3953, which changes only that path, `k8` and
`k9` fail and pass together ("Upstream fix" below).

The message is raised for `augmented_julia_assemble_<n>_inner_<m>wrap`, the sret wrapper of
`assemble(::BilinearForm)`, which carries `"enzymejl_returnRoots"="7"`. Its by-value
argument holds the form with its scales inlined as nested `{ double }` structs; for `v1k8`
the type is `{ { { { { { { [2 x { double }], { double } }, { double } }, ... } }`, seven
levels deep. The check is in Enzyme's `enzyme/Enzyme/FixupJuliaCallingConvention.cpp`
(about line 727): an sret with tracked pointers that `needsReRooting`, while a `returnRoots`
argument exists, on LLVM 16 or later.

Before the error Enzyme warns `Could not find use of stored value` three times, and each
warning prints the IR of the whole function: about 500 MB of stderr per failing case (1.1 GB
for `v1k9` and `v2k9` together). A script or pin that runs a failing case must silence
warnings (`Logging.disable_logging(Logging.Warn)`) or send the child's stderr to a file,
never to an `IOBuffer`.

No open Enzyme.jl or Enzyme issue mentions "rerooting is required" or "Illegal GC setup"
(searched 2026-12-14). The open PR EnzymeAD/Enzyme.jl#3953 quotes the message and fixes it.

`1544_rerooting.jl` reproduces the error without Bramble: a `Form` with two vectors and a
sum of `N` scales built with `+`, and a `g` standing for `assemble` that returns a stand-in
matrix `Mat` and is reached through a dynamic call (`Base.inferencebarrier`). Eight terms
give `rerooting`, seven pass. What it shows, and what it does not:

- Its threshold tracks the tape size, not the term count. At `K = 340` three terms pass and
  four give `rerooting`. In the script, `sweep!`'s tape is 33184 bytes at eight terms and
  `g`'s tape is 29480 bytes at seven, on either side of 32767 bytes.
- `rerooting` appears only just past 32 KiB. Larger tapes (twelve or more terms at `K = 170`)
  fail with a different assertion, `Illegal calling convention fixup`.
- Both the dynamic call and the `@noinline` on `sweep!` are needed; without either, eight
  terms pass.
- Only the sret type and returnRoots match Bramble's wrapper (`sret({ ptr, Mat, Mat })`,
  `"enzymejl_returnRoots"="7"`). The by-value form's element types differ: nested `[1 x
  double]` here, `{ double }` in Bramble.
- The mechanism, from the script's header: Julia does not store inline a type with GC
  pointers and a field over 32767 bytes, so the sret declares the tape as one boxed pointer,
  while the wrapper still writes it inline past the end of the sret. EnzymeAD/Enzyme.jl#3953
  gives the same diagnosis, and boxing the tape fixes the script ("Upstream fix" below).
- The toy fails under `auto` too, Bramble only under `yes`. Why Bramble needs `yes` is a
  guess, not measured: its `@inbounds` loops keep their bounds checks under `yes`, and the
  extra branches may enlarge its tape past the limit.

## Upstream fix

EnzymeAD/Enzyme.jl#3953, "Box a tape that Julia does not store inline" (open, head
`340e7797`), boxes such a tape in the wrapper. Tested on 2026-12-14 against its parent commit
`75b93bf2`, both Enzyme 0.13.222, all under `--check-bounds=yes`:

| Case | Parent | PR | PR with `LLVM.value_type` |
|---|---|---|---|
| `1544_rerooting.jl`, `big` (8) | `rerooting` | `UndefVarError` | `ok` |
| `1544_rerooting.jl`, `small` (7) | `ok` | `ok` | `ok` |
| The same script at 12 and 16 terms | `Illegal calling convention fixup` | same | same |
| `1544_check_bounds.jl`, `k7` | | `ok` 1.2e-16 | |
| `k8`, `k9` | | `UndefVarError` | `ok` 3.8e-16, 1.5e-16 |
| `k12` | | `AssertionError` | `AssertionError` |
| `v3k9`, the issue's form | | | `ok` 3.8e-16 |

As filed, the PR's `box_tape_if_not_inline!` calls `value_type` unqualified, and
`Enzyme.Compiler` does not have it in scope, so the eight-term case reaches the new code and
throws `UndefVarError`. Qualifying both calls (and `addrspace`) with `LLVM.` makes it work.

Twelve terms fail on every build. The toy's message is `Illegal calling convention fixup`;
Bramble's was not captured. EnzymeAD/Enzyme.jl#3429 reports that message, and its PR
EnzymeAD/Enzyme.jl#3435 traces it to the same 32 KiB layout limit, but that PR sits on
Enzyme 0.13.198, which refuses Julia 1.13 (`AssertionError: VERSION < v"1.13"`), so it could
not be tested here.

## Not a Bramble bounds bug

`--check-bounds=yes` only stops `@inbounds` from removing checks. A bounds check missing in
Bramble would show as a `BoundsError`, in the primal run or in ForwardDiff, and both run
clean under `yes`: every ForwardDiff reference above ran under it. The failure is a
compile-time error in Enzyme's calling-convention fixup, before any derivative runs, so the
fix site is upstream.
