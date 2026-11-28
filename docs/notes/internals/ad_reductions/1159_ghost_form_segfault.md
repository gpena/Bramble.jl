# #1159: forward-mode segfault through an unspecialised ghost `form`

Reduction of gpena/Bramble.jl#1159. The reproducer is `1159_ghost_form_segfault.jl`, next
to this note. It still needs Bramble: no Bramble-free case reproduces yet.

Reproduces: exit 139 (signal 11) on Julia 1.13.4, Enzyme 0.13.221, macOS arm64, 1 thread,
`--optimize=1`, `--check-bounds=yes`, at 3fee7d1b (`main`), measured 2026-11-28. It is pinned
in `test/ext/enzyme_upstream_pins.jl`.

## The crash

Enzyme's forward mode, with runtime activity, reaches the linear `form` on a ghost space
through `runtime_generic_fwd` once `form` no longer specialises on `f`. The stack then goes
`form` (src/assembly/linear.jl), `_lower_sources`, `Rₕ` (a second `runtime_generic_fwd`, for
its keyword body), `project!`, `_rule_kernel`, `points`, and dies in `_padded`
(src/mesh/ghost_mesh.jl), which reads `G.physical` from a `GhostMesh`, a mutable struct
inside the immutable space. A shadow of the captured space with NULL fields would give
exactly that read.

## What the cuts kept

Each cut ran in its own process, one change at a time from the issue's script.

| Cut | Result |
|---|---|
| `CpuSerial` only, 1 thread | crashes |
| one ghost facet (`:xmax`), the other facets Dirichlet | crashes |
| one parameter | crashes |
| Neumann `∂ₙ(u) => 1.0` in place of Robin | crashes |
| a constant source `x -> p[1]` | crashes |
| 4×4, then 3×3 uniform mesh | crashes |
| a `let` block in place of the top-level loop | crashes |
| `Enzyme.gradient` directly, no DifferentiationInterface | crashes |
| `:xmax` relation only, the other facets unconstrained | crashes |
| `p[1] * innerₕ(x -> 1.0, v)`: the source captures nothing | crashes (2D) |
| 1D mesh of 4 points | crashes |
| locals made globals (no loop or `let`) | **exact** |
| the load unused in the loss | **exact** |
| zero data, `assemble(l)` with no bilinear form | **exact** |
| a plain ghost space, no `constrained` | **exact** |

So the crash needs: a closure over local variables, a `constrained` ghost space whose
closure has an affine part (`d ≠ 0`), and the load assembled with the bilinear form
(`assemble(A, l)`), so that the derivative flows through `form`.

## Bramble-free attempts

Three stand-ins gave the right gradient, so none reproduces:

- A: a struct of arrays and a closure passed through a method that does not specialise on
  it.
- B: the same with the space holding a mutable mesh behind an immutable wrapper, and
  `@nospecialize` on the pass-through.
- C: an immutable space holding a mutable mesh holding a mutable physical mesh, a
  keyword-argument inner call, an affine part added to the load, all inside a `let`, with
  and without `Base.inferencebarrier`.

The next cut to try is replacing `assemble(A, l)` by the closure's own arithmetic
(`Eᵀ(F − A d)`), to find which part of the affine path makes Enzyme build the shadow it does.
