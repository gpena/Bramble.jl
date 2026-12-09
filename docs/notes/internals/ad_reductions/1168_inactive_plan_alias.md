# #1168: the matrix-free coefficient's derivative lost when `_mf_run_bands!` inlines

Reduction of gpena/Bramble.jl#1168, fixed in Bramble by gpena/Bramble.jl#1338 (see
[The fix](#the-fix)). `_mf_run_bands!(::CpuThreaded, s, a, plan, nbands, walk)` in
src/assembly/matrix_free_threaded.jl was kept `@noinline`. Inlined, Enzyme's reverse
derivative of a matrix-free product with respect to `c` in `c * inner₊(∇ₕ(u), ∇ₕ(v))` was 0
(exact −194.41). The Bramble-free reproducer is `1168_inactive_plan_alias.jl`, next to this
note.

Measured 2026-11-29 on Julia 1.13.4, Enzyme 0.13.221, macOS arm64, 2 threads,
`--optimize=1`, `--check-bounds=yes`, at 3fee7d1b (`main`).

## Cause

It is Bramble's, not Enzyme's. `ext/BrambleEnzymeExt/threaded.jl` marks `_mf_plan` inactive,
yet the `_MFFusedPlan` it returns holds the form by value, the AST's `c` included.
`_mf_product!` checks `plan.form === a` before running the bands. Both are immutable, so
`===` compares them field by field, and once it passes the compiler may load `a`'s fields
from the plan. With `_mf_run_bands!` inlined, the `Ref((trial_space(a), test_space(a),
a.ast))` handed to the rule is built from those loads. The rule writes the right derivative
into that `Ref`'s shadow, and Enzyme passes it on to the plan, which the annotation says is
constant.

| Change, on the `_MF_INLINE` pin's case (inlined) | Enzyme reverse | exact |
|---|---|---|
| none | 0.0 | −194.408 |
| `maxtypeoffset!(4096)` | 0.0 | −194.408 |
| `plan.form === a` check removed from `_mf_product!` | −194.408 | −194.408 |
| not inlined (the workaround) | −194.408 | −194.408 |

An instrumented copy of the reverse rule printed the AST shadow's float as 0.0 before the
rule and −194.408 after it, inlined or not: the rule's write is right, and the loss happens
after it.

The bare script gives 0 for the inlined call after the check, and 12.6 (exact) with the
check removed, with the call out of line, or with `make_plan` not marked inactive.

## The fix

The plan no longer holds the form. `_MFFusedPlan` keeps the form's identity as a `UInt`
(`built_for`, the `objectid` of the form's assembly cache, which every constructor makes
afresh), and every reader takes the form from its caller: `_mf_product!` and
`_diagonal_banded` compare `built_for` to fall back on a plan built for another form, and the
band tasks and the `CpuPolyester` hook take the form's parts `(Wu, Wv, ast)` from the `Ref`
the rule sees. With nothing active left in the plan, `_mf_run_bands!` under `CpuThreaded`
and `CpuThreadTeams` is `@inline`. The `_MF_INLINE` case in
`test/ext/enzyme_upstream_pins.jl` is now a plain test of that inlined method.

The form's own `objectid` was the other candidate: it answers as `===` does, but hashes every
field, about 37 ns a product against 4 ns for the cache's, 2% of a warm 99-unknown
`CpuThreaded` product.
