# #1159: forward-mode segfault through an unspecialised ghost `form`

Reduction of gpena/Bramble.jl#1159. The Bramble-free reproducer is
`1159_ghost_form_segfault.jl`, next to this note. It is pinned in
`test/ext/enzyme_upstream_pins.jl`, beside the revert pin that runs Bramble.

Reproduces: exit 139 (signal 11) on Julia 1.13.4, Enzyme 0.13.221, macOS arm64, 1 thread,
`--optimize=1`, `--check-bounds=yes`, measured 2026-11-28.

## Cause

Enzyme's type analysis reads no further than `maxtypeoffset` into a value, 512 bytes by
default. In the Bramble case the loss closure `f` is 904 bytes: it captures the bilinear form
`A` (672 bytes) at offset 0 and the constrained space `C` at offset 672. `C`'s fields get no
type information, so the shadow that `runtime_generic_fwd` builds for the dynamic `form` call
holds NULL where the space's `GhostMesh` should be, and `_padded` dies reading
`G.physical` from it.

With `Enzyme.API.maxtypeoffset!(4096)` the same Bramble case gives the exact gradient. The
same holds in the bare script, which also passes when its padding shrinks to 32 bytes.

Specialising `form` on `f` (the workaround) avoids the dynamic call, so no shadow is built
through `runtime_generic_fwd`.

## The Bramble case

The smallest Bramble case, with `form(Vₕ::GhostGridSpace, f)` redefined without `::F`:

```julia
let
    be = backend(vector_type = Vector{Float64}, matrix_type = SparseMatrixCSC{Float64, Int},
        policy = Serial())
    C = constrained(gridspace(mesh(domain(interval(0.0, 1.0)), 4, true; backend = be);
            ghosts = (:xmax,)), u -> (:xmax => ∂ₙ(u) => 1.0,))
    A = form(C, C, (U, V) -> innerₕ(U, V))
    f = p -> (l = form(C, v -> innerₕ(x -> p[1], v));
    (_, F) = assemble(A, l);
    sum(abs2, F))
    Enzyme.gradient(set_runtime_activity(Enzyme.Forward), Enzyme.Const(f), [0.7])
end
```

## What the cuts kept

Each cut ran in its own process, one change at a time.

| Cut | Result |
|---|---|
| `CpuSerial` only, 1 thread; one ghost facet; one parameter; Neumann for Robin | crashes |
| a constant source; a 1D mesh of 4 points; `Enzyme.gradient` without DI | crashes |
| `A` only captured (`Base.donotdelete(A)`), the load assembled alone | crashes |
| locals made globals (no loop or `let`) | **exact** |
| `A` not captured: zero data, `assemble(l)` alone | **exact** |
| `form` specialised on `f` (the workaround) | **exact** |
| `maxtypeoffset!(4096)` | **exact** |

Earlier bare attempts copied the space's structure (a mutable mesh behind an immutable
wrapper, keyword calls, an affine part) and all gave the right gradient. None of them put a
large capture ahead of the space.
