# #1525: reverse mode through a dynamically called ghost matrix-free product

Reduction of gpena/Bramble.jl#1525. The loss is pinned in `test/ext/enzyme_ghost_mf_dynamic.jl`:
a ghost `matrix_free_operator` built inside the loss, the parameter in the form's
coefficient, and the product `op * x` reached through a dynamic call. The test runs it in
reverse under each policy and matches ForwardDiff.

Measured on Julia 1.13.4, Enzyme 0.13.221, macOS arm64, 2 threads, `-O1`.

## Cause

The call to `*` is dynamic here, so Enzyme cannot infer it and reaches `mul!` through
`runtime_generic_augfwd` and `runtime_generic_rev`. The tape of that call holds the whole
inlined product: an LLVM struct of about 40 KB, with 3,472 tracked pointers and 1,291 raw
pointers. Enzyme's `calling_conv_fixup` refuses a `ptr addrspace(10)` field in it, and the
reverse pass aborts with "Illegal calling convention fixup". The cause is upstream,
EnzymeAD/Enzyme.jl#2798 and #3429, both open.

This is not the type-analysis limit of #1434 (EnzymeAD/Enzyme.jl#4142). Raising that limit
with `Enzyme.API.maxtypeoffset!(4096)` leaves the tape as it is and gives the same error.

## Ruled out

Each run is `CpuSerial` at `-O1` on the issue's loss.

- `Enzyme.API.maxtypeoffset!(4096)`: same fixup, tape unchanged, 937 s.
- Every field kept under byte 512: same fixup, 898 s.
- No `busy` guard: segfault, 652 s. Without the Union field as well: 723 s.
- The try/finally moved into a `@noinline` helper: same fixup, 998 s.
- Julia boxing the tape: an all-`Any` tuple stays inline up to 65,536 bytes, so the boxing
  does not move the product out of Enzyme's view.

## The rule

`ext/BrambleEnzymeExt/ghost_matrix_free.jl` adds a reverse rule for `mul!` on a
`GhostMatrixFreeOperator`. Its augmented primal is `mul!` itself, busy guard included. Its
tape is a Julia tuple of two copies, `(yold, xc)`, returned in an object whose type is left
open, so Enzyme keeps a pointer to the tape and the product is not inlined into it.

The reverse pass differentiates `Bramble._ghost_mf_mul!` with a nested `autodiff` in combined
mode, `Enzyme.Reverse` with runtime activity set when the caller's config has it. That is the
mode an inferred call already passes in. The nested call holds `busy` the way `mul!` does,
and the rule releases it in a `finally`.

The augmented primal always copies `x`, and copies `y` before the product unless `y` is
constant. The product overwrites `x` when the two share memory, so the reverse reads `x` from
the copy. A caller may also overwrite the memory behind a view after the call, which Enzyme
does not flag, so the copy is taken in every case. The nested call gives the copy its own
zeroed shadow, of the copy's type (a view's copy is a `Vector`), and the rule adds that shadow
into the caller's shadow of `x` afterwards. The adds commute, so `mul!(x, op, x, alpha, beta)`,
overlapping views and a view overwritten after the call all differentiate correctly. The test
file pins each of them.

A constant operator with an active `x` still gets a shadow in the nested call, a zero one made
with `Enzyme.make_zero`. The product carries `x` through the operator's padded buffers, and a
`Const` operator holds no derivative there, so the gradient in `x` would come out zero. The
nested call's adds to that shadow are dropped.

S1's verify ran one policy per process, 2 threads, `-O1 --check-bounds=yes`. The peaks are
approximate, sampled roughly every 10 s.

- `CpuSerial`: 1129 s, about 3.35 GB (the shard also runs the inferred and aliasing cells)
- `CpuThreaded`: 979 s, about 3.87 GB
- `CpuPolyester`: 957 s, about 2.64 GB
- `CpuThreadTeams`: 1074 s, about 3.23 GB

Each matches ForwardDiff to rtol 1e-8, with a measured relative error of about 1e-15.
