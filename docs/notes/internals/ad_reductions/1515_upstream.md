# Upstream draft for #1515 (S2)

One follow-up comment for EnzymeAD/Enzyme.jl#3701, posted 2026-12-12. It reports a second site
of the assertion that [1508_upstream.md](1508_upstream.md) described, found while reviewing the
#1508 workaround: reverse mode through `constrained` fails again when a relation depends on the
differentiated parameter. Unlike the #1508 post it does not name Bramble.

Versions of the runs quoted here: Julia 1.13.4, Enzyme 0.13.221 (the package directory in the
logs), macOS arm64. The runs before the workaround used Bramble at origin/main 92684b5c;
the runs after it used one thread (`--threads=1`) and the workaround commit 0b29d496. The
logs (`red_head_f2.log`, `red_head_f3.log`, `inactive_f3.log`, `s1_error.txt`) are kept
outside the repository.

## 1. EnzymeAD/Enzyme.jl#3701: `Illegal address space propagation` at a second loop over the components

Workaround in Bramble: `ext/BrambleEnzymeExt/relations.jl` marks two more functions
`EnzymeRules.inactive`. `_relation_ghosts!` is the second loop over the component tuple; it
reads only meshes and relation keys and writes the integer vectors `ghosts` and `rel`.
`_check_composite_ghosts` compares the components' meshes. The values the closure carries
(`blocks`, `R`, `b` in `_relation_rows`, and the Dirichlet values) stay active, so no
derivative is lost.

Found in Bramble: with the #1508 workaround in place, `DI.gradient` with
`AutoEnzyme(; mode = set_runtime_activity(Reverse), function_annotation = Const)` of the loss
below, on `W × W`, throws `EnzymeInternalError` in `_relation_ghosts!` after 445 s of
compilation. The loss has Dirichlet data that depend on `p`. The same loss with a third
component (`f3` in the probe, a third block of relations with `p[1] * p[2]` as its `:ymin`
datum) throws the same error after 1609 s. ForwardDiff gives `[25.0098, 2.4755]` for two
components and `[37.3279, 24.4827]` for three. The earlier two-component report in the issue,
with a Robin coefficient `p[1] * u(2)` and no parameter in the data, stops at the same function
after about 10 minutes, with `phi ptr [ %.roots.comps, %top ], [ %83, %L445 ]` as the
instruction. The VERBOSE_ERRORS text of the `_relation_ghosts!` failure was not saved: the
runs above ran with it off. The #1508 text, which names the same phi shape, is in
[1508_upstream.md](1508_upstream.md).

With `_relation_ghosts!` inactive the two-component loss passes, and the three-component one
gets further and stops somewhere else. `inactive_f3.log` has an
`EnzymeNoTypeError` after 1630 s; `s1_error.txt` is the same failure with
`Enzyme.Compiler.VERBOSE_ERRORS[] = true`, thrown after 1143 s:

```text
Cannot deduce type of phi   %.sroa.28481.0 = phi i64 [ %"new::Tuple.i.sroa.8766.0.copyload", %L38.i ], [ %.sroa.26365.224.copyload, %L174.i ], !dbg !1115{[0]:Integer} sz: 8
```

The frame is `constrained` (`ghost_composite.jl:867`), which calls `_check_composite_ghosts`
first, a plain `for Cᵢ in rest` over the tuple of component spaces that compares their meshes
and writes nothing. Marking it inactive as well makes the three-component gradient run: `f3`
returns `[37.32786284285567, 24.48267907338568]` against ForwardDiff's
`[37.32786284285567, 24.482679073385675]`, relative error 9.5e-17, after 1152 s
(`f3_v2.log`). The two test files of the workaround commit, one per component count, check
reverse against ForwardDiff to 1e-8 and take about 8 and 15 minutes.

What the failures share with #3701: `_relation_ghosts!` does the same
`for (c, (G, off)) in enumerate(comps)` over a tuple of `(mutable struct, Int)` pairs and
keeps integers in the loop body, and both functions sit in code Enzyme differentiates only
because some other part of the closure carries a parameter-dependent value. With constant
relations the same functions pass at two and at three components (the existing
constant-relation tests), so the loops are not wrong on their own. The second failure's loop
is over a tuple of spaces, not of pairs, so it may be a different shape. I did not reduce
either site outside Bramble; the Enzyme-only attempts listed in
[1508_upstream.md](1508_upstream.md) did not reproduce the first one either.

Reproducer (Bramble; two components, about 7 minutes of compilation before the error, memory
not recorded):

```julia
using Bramble, Enzyme, ForwardDiff
import DifferentiationInterface as DI
using SparseArrays: SparseMatrixCSC, nonzeros

Bramble._seed_mesh1d_rng!(11)
be = backend(vector_type = Vector{Float64}, matrix_type = SparseMatrixCSC{Float64, Int},
    policy = Bramble.CpuSerial())
Ωₕ = mesh(domain(interval(0.0, 1.0) × interval(0.0, 2.0)), (7, 6), (false, false); backend = be)
Bramble._unseed_mesh1d_rng!()
W = gridspace(Ωₕ; ghosts = (:xmin, :xmax, :ymax))

f(p) = (C = constrained(W × W,
    u -> (:xmin => ∂ₙ(u(1)) => 0.0, :xmax => 2.0 * u(1) + ∂ₙ(u(1)) => p[1],
        :ymin => u(1) => 0.3 * p[2], :ymax => ∂ₙ(u(1)) => 1.0,
        :xmin => ∂ₙ(u(2)) => 0.0, :xmax => ∂ₙ(u(2)) => p[2],
        :ymin => u(2) => p[1], :ymax => ∂ₙ(u(2)) => 0.5));
    (E, d) = Bramble.closure(C); sum(abs2, nonzeros(E)) + sum(abs2, d))

x0 = [1.3, 0.7]
ref = DI.gradient(f, DI.AutoForwardDiff(), x0)   # [25.009823748311096, 2.4754864590640935]
Enzyme.Compiler.VERBOSE_ERRORS[] = true
DI.gradient(f, DI.AutoEnzyme(; mode = Enzyme.set_runtime_activity(Enzyme.Reverse),
    function_annotation = Enzyme.Const), x0)   # EnzymeInternalError, in _relation_ghosts!
```

Not run again for this note: a run takes 8 to 25 minutes and up to 10 GB. The figures above
are from the recorded logs (`red_head_f2.log`, `red_head_f3.log`, `inactive_f3.log`).

Draft of the comment for #3701, without the Bramble reproducer, names or workaround location:

> A second site of this assertion, in a different program. Julia 1.13.4, Enzyme 0.13.221,
> `Reverse` with runtime activity.
>
> A function takes a tuple of `(mutable struct, Int)` pairs and loops
> `for (c, (G, off)) in enumerate(comps)`, reading the structs and writing two integer
> vectors. It is called from a function that also carries values depending on the
> differentiated parameter. At two components the gradient fails with `EnzymeInternalError`
> after about 7 minutes of compilation (445 s), with a phi in the same shape as the one
> above:
>
> ```text
> %root_phi.in = phi ptr [ %.roots.comps, %top ], [ %83, %L445 ]
> ```
>
> Declaring the function `inactive` makes the two-component gradient run, and it matches
> ForwardDiff. At three components the next failure is an `EnzymeNoTypeError` in the caller,
> at a phi over an integer that merges a copy of the tuple with a load from it:
>
> ```text
> Cannot deduce type of phi   %.sroa.28481.0 = phi i64 [ %"new::Tuple.i.sroa.8766.0.copyload", %L38.i ], [ %.sroa.26365.224.copyload, %L174.i ]
> ```
>
> The phi sits in a call the caller makes first: a loop over the tuple of structs that only
> compares them and writes nothing. Declaring that call `inactive` too gives a gradient equal
> to ForwardDiff to 1e-16. Neither function failed when no value in the program depended on
> the parameter. I have not reduced either case to a program without the surrounding code;
> the attempts so far with a tuple of `(mutable struct, Int)` pairs did not promote the
> tuple's slot.

URL: https://github.com/EnzymeAD/Enzyme.jl/issues/3701#issuecomment-7659163232 (posted 2026-12-12)
