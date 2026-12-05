<p align="left">
  <img src="docs/src/assets/logo.svg" alt="Bramble.jl logo" width="120">
</p>

# Bramble.jl

*Supraconvergent finite difference discretizations on nonuniform Cartesian grids.*

**[Documentation](https://gpena.github.io/Bramble.jl/)** · [Getting started](https://gpena.github.io/Bramble.jl/getting_started/) · [Examples](https://gpena.github.io/Bramble.jl/examples/poisson_linear/) · [Cite](#citing-bramblejl)

[![CI](https://github.com/gpena/Bramble.jl/actions/workflows/CI.yml/badge.svg)](https://github.com/gpena/Bramble.jl/actions/workflows/CI.yml) [![codecov](https://codecov.io/gh/gpena/Bramble.jl/branch/main/graph/badge.svg)](https://codecov.io/gh/gpena/Bramble.jl) [![Aqua](https://raw.githubusercontent.com/JuliaTesting/Aqua.jl/master/badge.svg)](https://github.com/JuliaTesting/Aqua.jl) [![JET](https://img.shields.io/badge/%F0%9F%9B%A9%EF%B8%8F_tested_with-JET.jl-233f9a)](https://github.com/aviatesk/JET.jl) [![Julia](https://img.shields.io/badge/Julia-1.13%2B-9558B2?logo=julia&logoColor=white)](https://julialang.org) [![Code Style: SciML](https://img.shields.io/badge/code%20style-sciml-4495d1.svg)](https://github.com/SciML/SciMLStyle) [![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://github.com/gpena/Bramble.jl/blob/main/LICENSE) [![DOI](https://img.shields.io/badge/DOI-10.5281%2Fzenodo.14230821-blue.svg)](https://doi.org/10.5281/zenodo.14230821)

## Overview

Classical finite difference schemes often lose accuracy on nonuniform grids: the local truncation error drops from second to first order once the spacing varies.

`Bramble.jl` discretizes PDEs on nonuniform Cartesian grids in 1D, 2D and 3D with mimetic, often supraconvergent finite differences. Staggered dual meshes and metric-weighted inner products restore global second-order convergence on graded, rough or random grids, without coordinate transformations. On the quick start's problem below, the error falls at second order in the largest spacing on random meshes as on uniform ones ([script](docs/readme_figure.jl)):

<p align="center">
  <img src="docs/src/assets/readme_convergence.svg" alt="Log-log plot of the maximum error against the largest spacing: uniform and random meshes both follow the slope 2 line" width="560">
</p>

Problems are bilinear and linear forms of discrete operators, in notation close to the mathematics. `assemble` returns a sparse matrix and a right-hand side, and forms also apply matrix-free. Time-dependent problems become ODE systems for the SciML time steppers. Grids are Cartesian, fitted to polygons and level sets in 2D; for unstructured meshes, a finite element package such as Gridap.jl fits better.

## Features

- **Meshes and domains.** Uniform, random or hand-placed points in 1D, 2D and 3D. `polygon(V)` and `levelset(φ)` mark a 2D region, and `mesh` fits the grid lines to its boundary, keeping second order on non-convex polygons and on a disk.
- **Discrete calculus and forms.** `∇ₕ`, `divₕ`, `curlₕ`, `Δₕ`, `εₕ`, jumps, means, inner products and point sources, combined in a `form`. `assemble` builds a sparse matrix; `kronecker_operator` and `matrix_free_operator` apply a form without one.
- **Boundary conditions.** Dirichlet values on named boundary parts. Neumann, Robin and second-normal-derivative conditions are written as relations, such as `:xmin => ∂ₙ(u) => g`, with no hand-built stencils, and pure Neumann problems solve with a mean-zero constraint.
- **Systems and time.** Composite spaces for coupled equations, assembled block by block. `ode_problem` hands `M u' = F(t) - A u` to OrdinaryDiffEq and the rest of SciML.
- **Solvers and differentiation.** Sparse direct factorizations (CHOLMOD and UMFPACK by default, Apple Accelerate, MUMPS), algebraic and geometric multigrid, ILU(0). Forward (ForwardDiff) and reverse (Enzyme) mode through DifferentiationInterface.
- **Backends and export.** Serial and threaded execution (Base threads, Polyester or `CpuThreadTeams`), experimental Metal GPU support, CSC or CSR storage. Makie plots, VTK and PGFPlots/TikZ output.

## Installation

Bramble.jl needs Julia 1.13 or later. It is not in the General registry yet, so install it from its URL:

```julia
using Pkg
Pkg.add(url = "https://github.com/gpena/Bramble.jl")
```

or from the Pkg REPL (type `]` from the Julia prompt):

```text
pkg> add https://github.com/gpena/Bramble.jl
```

## Quick start: 2D Poisson equation

Solve $-\Delta u = g$ on the unit square with zero boundary values and exact solution $u(x, y) = \sin(\pi x)\sin(\pi y)$, on a grid whose interior points are placed at random:

```julia
using Bramble

uexact(x) = sinpi(x[1]) * sinpi(x[2])
g(x) = 2π^2 * uexact(x)

Ω = domain(interval(0.0, 1.0) × interval(0.0, 1.0))  # the unit square
Ωₕ = mesh(Ω, (33, 33), (false, false))               # 33 × 33 points, randomly spaced
Wₕ = gridspace(Ωₕ)                                   # one unknown per point
gₕ = element(Wₕ)
Rₕ!(gₕ, g)                                           # the source, sampled at the points

a = form(Wₕ, Wₕ, (u, v) -> inner₊(∇ₕ(u), ∇ₕ(v)))   # the discrete Laplacian
l = form(Wₕ, v -> innerₕ(gₕ, v))                     # the load
A, F = assemble(a, l; dirichlet = dirichlet_constraints(Ω, :boundary => uexact))

uₕ = element(Wₕ)
uₕ .= A \ F
maximum(abs, uₕ .- Rₕ(Wₕ, uexact))                   # the error at the grid points
```

The interior points are drawn at random, so the error changes from run to run: typically a few 1e-3, up to about 2e-2. Passing `true` instead of `false` for an axis spaces its points uniformly.

`innerₕ` weights each point by its cell width. `inner₊` weights by the backward spacing, which pairs it with the backward differences in `∇ₕ`, so `a` is the discrete counterpart of $\int \nabla u \cdot \nabla v$. The subscripted names type as in the Julia REPL: `Ω` is `\Omega<TAB>`, `ₕ` is `\_h<TAB>`, `₊` is `\_+<TAB>` and `×` is `\times<TAB>`.

## Coupled systems

Continuing from the quick start, multicomponent PDEs use composite spaces. Trial and test components are indexed as `p(i)` and `q(j)`:

```julia
Vₕ = Wₕ^Val(2)   # two unknowns per point

# Each equation diffuses its own component; the -innerₕ terms couple the two
a = form(Vₕ, Vₕ, (p, q) ->
    inner₊(∇ₕ(p(1)), ∇ₕ(q(1))) + innerₕ(p(1), q(1)) - innerₕ(p(2), q(1)) +
    inner₊(∇ₕ(p(2)), ∇ₕ(q(2))) + innerₕ(p(2), q(2)) - innerₕ(p(1), q(2)))
l = form(Vₕ, q -> innerₕ(gₕ, q(1)) + innerₕ(gₕ, q(2)))

# Zero on the whole boundary, for both components
A, F = assemble(a, l; dirichlet = dirichlet_constraints(Ω, :boundary => x -> 0.0))
pₕ = element(Vₕ)
pₕ .= A \ F
```

## Documentation

Documentation, tutorials and the API reference are at [gpena.github.io/Bramble.jl](https://gpena.github.io/Bramble.jl/):

- [Getting started](https://gpena.github.io/Bramble.jl/getting_started/)
- Discrete foundations: [geometry](https://gpena.github.io/Bramble.jl/tutorials/geometry/), [meshes](https://gpena.github.io/Bramble.jl/tutorials/mesh/), [spaces](https://gpena.github.io/Bramble.jl/tutorials/space/), [operators](https://gpena.github.io/Bramble.jl/tutorials/operators/)
- Forms, assembly and AD: [forms](https://gpena.github.io/Bramble.jl/tutorials/form/), [coupled systems](https://gpena.github.io/Bramble.jl/tutorials/coupled_systems/), [automatic differentiation](https://gpena.github.io/Bramble.jl/tutorials/autodiff/)
- Worked examples: Poisson ([linear](https://gpena.github.io/Bramble.jl/examples/poisson_linear/), [nonlinear](https://gpena.github.io/Bramble.jl/examples/poisson_nonlinear/), [polygon](https://gpena.github.io/Bramble.jl/examples/poisson_polygon/), [disk](https://gpena.github.io/Bramble.jl/examples/poisson_circle/), [Neumann and Robin](https://gpena.github.io/Bramble.jl/examples/neumann_robin_poisson/)), [convection-diffusion](https://gpena.github.io/Bramble.jl/examples/convection_diffusion_linear/), [heat](https://gpena.github.io/Bramble.jl/examples/heat_equation/), [elasticity](https://gpena.github.io/Bramble.jl/examples/elasticity_traction_2d/), [coupled reaction-diffusion](https://gpena.github.io/Bramble.jl/examples/coupled_reaction_diffusion/) and [inverse diffusion](https://gpena.github.io/Bramble.jl/examples/inverse_diffusion/)
- API: [solvers](https://gpena.github.io/Bramble.jl/api/solvers/), [exporters](https://gpena.github.io/Bramble.jl/api/exporters/)

## Mathematical foundations

The discrete operators and inner products follow the supraconvergence theory of:

- J. A. Ferreira and R. D. Grigorieff, *On the supraconvergence of elliptic finite difference schemes*, Applied Numerical Mathematics 28 (1998), pp. 275–292. [doi:10.1016/S0168-9274(98)00048-8](https://doi.org/10.1016/S0168-9274(98)00048-8)
- S. Barbeiro, J. A. Ferreira, and R. D. Grigorieff, *Supraconvergence of a finite difference scheme for solutions in* $H^s(0,L)$, IMA Journal of Numerical Analysis 25.4 (2005), pp. 797–811. [doi:10.1093/imanum/dri018](https://doi.org/10.1093/imanum/dri018)
- J. A. Ferreira and R. D. Grigorieff, *Supraconvergence and Supercloseness of a Scheme for Elliptic Equations on Nonuniform Grids*, Numerical Functional Analysis and Optimization 27.5-6 (2006), pp. 539–564. [doi:10.1080/01630560600796485](https://doi.org/10.1080/01630560600796485)

## Coding with Claude

The repository ships a [Claude Code](https://code.claude.com) plugin with the public API, the rules that keep finite-difference code correct and fast, and checked examples. Install it in Claude Code:

```text
/plugin marketplace add gpena/Bramble.jl
/plugin install bramble@bramble
```

Claude then uses it whenever your code calls Bramble. The plugin's version follows the package's; update it with `/plugin marketplace update bramble` after upgrading Bramble.

## Citing Bramble.jl

If you use `Bramble.jl` in your research, please cite the software. [CITATION.cff](CITATION.cff) has the current version and release date.

```bibtex
@software{bramble2026,
  author       = {Gon{\c{c}}alo Pena},
  title        = {{Bramble.jl}: Nonuniform Finite Difference Method Discretizations in Julia},
  year         = {2026},
  doi          = {10.5281/zenodo.14230821},
  url          = {https://github.com/gpena/Bramble.jl}
}
```

`Bramble.jl` is licensed under the [MIT License](LICENSE). Its development was assisted by generative AI models (Google Gemini and Anthropic Claude).
