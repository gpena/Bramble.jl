# #1168: the matrix-free coefficient's derivative lost when `_mf_run_bands!` inlines

Reduction of gpena/Bramble.jl#1168. `_mf_run_bands!(::CpuThreaded, s, a, plan, nbands, walk)`
in src/assembly/matrix_free.jl stays `@noinline`. Inlined, Enzyme's reverse derivative of a
matrix-free product with respect to `c` in `c * inner₊(∇ₕ(u), ∇ₕ(v))` is 0 (exact −194.41).
The Bramble-free reproducer is `1168_inactive_plan_alias.jl`, next to this note.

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

## For the fix

Either keep the plan from holding the active form by value (an identity it can compare
without the AST's floats), or drop the `===` check from the path the rule sees. Then
`_mf_run_bands!` can inline. Check with the `_MF_INLINE` pin in
`test/ext/enzyme_upstream_pins.jl`, which should then pass.

Tracked in gpena/Bramble.jl#1338.
