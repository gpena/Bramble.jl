# #1537: Enzyme reverse drops the derivative of a sum over a two-index generator

Reduction of gpena/Bramble.jl#1537: reverse mode returns an all-zero gradient, with no
error, for a form whose terms are summed by a generator over two indices,
`sum(p[i + 3(j - 1)] * innerₕ(u(i), v(j)) for i in 1:3, j in 1:3)` with `p` active. The
reproducer is `1537_product_generator.jl`, next to this note. It needs nothing from Bramble:
a `sum` over a generator of `Iterators.product` with literal ranges, whose accumulator
changes type at each step, loses the derivative of every element.

Reproduces: `julia --startup-file=no --project=test
docs/notes/internals/ad_reductions/1537_product_generator.jl` from the repository root
prints one line per function, `RED1537|<name>|<relative error>|<gradient>`. Today the
two-index sum has relative error 1.0 (all nine entries zero), the same sum over one index
0.0, and a `for` loop over the product 0.0. It runs in seconds. The exit status is 0
whatever Enzyme does, so a fixed Enzyme shows as `0.0` on the `product` line.

Fix site: Enzyme upstream, reverse mode through Base's `sum` (`_foldl_impl`) over a
generator of `Iterators.product`. No Bramble change removes it (see "Why Bramble cannot
catch it").

Upstream: https://github.com/EnzymeAD/Enzyme.jl/issues/4228

Workaround: write the same terms so that no two-index generator sums them.

- One index: `sum(p[k] * innerₕ(u(mod1(k, 3)), v(cld(k, 3))) for k in 1:9)`.
- A `for` loop over the product, `for (i, j) in Iterators.product(1:3, 1:3)`, with
  `acc = acc + ...`.
- The terms written out.

Under `--check-bounds=yes`, the flag `Pkg.test` sets, the one-index form and the written-out
one fail to compile in Enzyme instead (gpena/Bramble.jl#1544, `1544_check_bounds.md`).

Enzyme: 0.13.221, Julia 1.13.4, macOS arm64. Runtime activity does not matter, nor does
the optimisation level (`-O1` and the default drop it alike).

## What fails

The Bramble cases, each `Enzyme.gradient(set_runtime_activity(Reverse), Const(f), p)` against
ForwardDiff, `f(p) = sum(abs2, nonzeros(A))` with the form built inside `f`, on a non-uniform
2D mesh of 9 by 8 nodes, `-O1`, one thread, `CpuSerial` unless the table says otherwise.

| Case | Form | Enzyme against ForwardDiff |
|---|---|---|
| `gen9` | the issue's: the two-index sum above, `Val(3)`, `assemble` | all nine zero, relative error 1.0 (179 s) |
| `hand9` | the nine terms written out, literal components | 1.9e-16 |
| `gen4` | `Val(2)`, `for i in 1:2, j in 1:2` | 1.4e-16 |
| `kgen9` | `Ref(p[k])` scales through `kronecker_operator` | p1 to p3 right, p4 to p9 zero, relative error 1.0 (195 s) |
| `kgen9col` | the same over one index | 3.8e-16 (193 s) |
| `gen9`, `CpuThreaded` and `CpuPolyester`, 2 threads | as `gen9` | all zero (178 s, 110 s) |
| `gen9col`, `CpuThreaded` and `CpuPolyester`, 2 threads | one index | 1.9e-16 |
| `gen9`, forward mode | as `gen9` | 2.5e-16 (75 s): forward is exact |
| `gen9col`, forward mode | one index | 2.5e-16 |

`kgen9` creates its `Ref` inside the generator, so it is the same drop, not a regression of
#1524. The policy plays no part: the drop happens before any policy code runs. Only reverse
mode loses it.

## Reduction

Bramble cases that locate the drop (same setup as above):

| Case | Form | Result |
|---|---|---|
| `astgen9` | `gen9`'s sum alone, no `form`: `Σ scalar²` read off the `OperatorAdd` tree | all zero (7 s) |
| `aststable9` | `sum(p[k] * innerₕ(u(1), v(1)) for i in 1:3, j in 1:3)`: every term one type | all zero |
| `astleaf9` | `sum(p[k] * u(i) for i in 1:3, j in 1:3)`, no inner product | all zero |
| `gen9inner` | two indices, the scale inside the side, `innerₕ(p[k] * u(i), v(j))` | all zero |
| `astgen9col` | `astgen9` over one index | exact |
| `wholebarrier9` | `hand9` with the whole sum behind `Base.inferencebarrier`: a dynamic `form` call | 1.9e-16 |
| `barrier9` | each `p[k] * innerₕ(...)` behind a barrier: dynamic `+` | 1.9e-16 |
| `dynscale9` | each `innerₕ(...)` behind a barrier: dynamic `*` with an active `Float64` | 1.9e-16 |
| `loop9` | the generator's terms in a `for k in 2:9` loop, `acc = acc + ...` | 1.9e-16 |
| `gen9col` | one index: `sum(p[k] * innerₕ(u(mod1(k, 3)), v(cld(k, 3))) for k in 1:9)` | 1.9e-16 |

`astgen9`, `aststable9` and `astleaf9` show that the AST alone loses the derivative, with no
`form` call anywhere. `aststable9` has no runtime component index and every term has one
type, so neither is the cause; `gen9col` has runtime component indices and is exact. The
barrier, `dynscale9`, loop and one-index cases are exact, so the drop needs the two-index
generator and the static `+` and `*`.

Bramble-free cases, the script's functions and the variants tried before it
(`mwe1537b.jl` at `-O1`, with and without runtime activity; `mwe1537c.jl` at the default
level, plain `Reverse`):

| Function | Result |
|---|---|
| `gen`: `sum` over a two-index generator, the accumulator's type growing (`A{A{...}}`) | all zero |
| `gen1`: the same over one index, `for k in 1:9` | exact |
| `loopprod`: `for (i, j) in Iterators.product(1:3, 1:3)`, `acc = acc + S(...)` | exact |
| `plain`: the two-index generator summing `val(S(...))`, numbers | exact |
| `prod33`, `prod22`, `prod32`: `Scale` and `Add` under an abstract type, literal ranges | zero |
| `foldl33`: `foldl(+, generator over 3 × 3)` | zero |
| `prod2` with the ranges `1:m`, `1:n` passed as `Const` arguments | exact at 2 by 2 to 4 by 4 |

`prod22` with runtime activity returns `1.28e-321, 2.12e-314, 0, 0`: uninitialised memory,
not a clean zero. The `Const` ranges did not reproduce, so the literal ranges matter.

So the drop takes `sum` or `foldl` (Base's `_foldl_impl`, which peels the first element and
loops over `Iterators.rest`) over a `Generator` of an `Iterators.product` with literal
ranges, and an accumulator whose type changes each step. With the accumulator's type fixed
(`plain`), or one index, or a loop, it is exact.

## Why Bramble cannot catch it

`form` receives the finished expression, the same object as the hand-written one:
`wholebarrier9` passes that object through a dynamic `form` call and is exact. The
derivative is gone before any Bramble function runs. The constructors are plain (`+` is
`OperatorAdd(op1, op2)`, `c * op` is `OperatorScale(c, op)`), and the Bramble-free
reproducer drops it with two small structs.

Repairing the gradient is out of reach, and so is a named error: Bramble would have to tell a
dropped shadow from a correct one, and it sees neither. Refusing every builder whose result
type does not infer would also refuse spellings that are exact today: one index (`gen9col`),
a loop (`loop9`), dynamic `+` and `*` (`barrier9`, `dynscale9`), a dynamic `form` call
(`wholebarrier9`) and the two-component generator (`gen4`). So the tutorial tells users the
spelling that works, and `test/ext/enzyme_upstream_pins.jl` pins both the upstream bug and
Bramble's form.

## The `grow_to!` warnings

The issue's lead was Enzyme's "Cannot deduce type" warnings in `grow_to!`
(`generator.jl:46`). They are a side effect. They print when the issue's form compiles, in
reverse (zero) and in forward (exact), and never for `astgen9` or `gen9inner`, which drop the
gradient without them. A threaded run printed none. Forward mode printed the same four as
reverse and is exact, so the warnings do not mark the drop.
