```@meta
CurrentModule = Bramble
```

# [Linear and bilinear forms](@id tutorial_form)

**What you will learn.** How to write a linear or bilinear form, assemble it into a vector or a matrix, impose Dirichlet conditions and solve a Poisson problem, restrict a term to a marked part of the mesh, integrate over a boundary face, add point sources, and what `form` simplifies.

**What you need first.** The [mesh tutorial](mesh.md), the [space tutorial](space.md) for grid spaces and elements, and the [operators tutorial](operators.md) for `D₋ₓ`, `innerₕ` and `inner₊`.

**Where next.** [Ghost points](ghost.md) for Neumann and Robin conditions, and [coupled systems](coupled_systems.md), where one form addresses several unknowns.

The operators in the previous tutorial act on grid functions. A form is the other half: an
expression written in the *test* function, which Bramble assembles into the vector or the
matrix a solver wants. The running problem is the one-dimensional Poisson equation on the
unit interval.

## A form is an expression in the test function

A linear form is a function of one argument, the test function:

```@example forms
using Bramble
using SparseArrays
import Bramble: allocate_system_matrix, evaluate!, reaction

Ωₕ = mesh(domain(interval(0.0, 1.0)), 33, true)
Wₕ = gridspace(Ωₕ)
fₕ = Rₕ(Wₕ, x -> sin(π * x))

l = form(Wₕ, v -> innerₕ(fₕ, v))
```

Nothing has been computed. `v` is symbolic, so `innerₕ(fₕ, v)` builds a description of

```math
\ell(v) = (f_h, v)_h
```

and the form stores the expression only. Building one is free, so it is reasonable
to write a form inside a function that is called repeatedly.

The *source* side is eager and the *test* side is symbolic: `D₋ₓ(fₕ)` computes a grid
function, while `D₋ₓ(v)` adds a node to an expression.

## Assembling and refilling

`assemble` allocates the vector and fills it:

```@example forms
b = assemble(l)
@assert length(b) == 33
@assert !all(iszero, b)
@assert abs(sum(b) - 2 / π) < 1e-3
length(b), sum(b)
```

The sum is the trapezoid rule for ``\int_0^1 \sin(\pi x)\,dx = 2/\pi``, within 1e-3 on 33 points.

In a time loop, `assemble!` refills an existing vector with zero allocations:

```@example forms
assemble!(b, l)
@assert abs(sum(b) - 2 / π) < 1e-3  # refilled, not added to the old values
sum(b)
```

### Live grid coefficients and dynamic scalars

A form keeps direct references to its coefficient arrays. Overwrite a grid function in place
with `Rₕ!(fₕ, ...)` or `parent(fₕ) .= ...` between steps, and the next `assemble!(b, l)`
reads the new values with no allocation and no rebuilt form.

A constant factor is written as a plain number, as in `2.5 * innerₕ(fₕ, v)`. A `Ref` is for
a scalar that changes across iterations:

```@example forms
α = Ref(1.0)
l_dyn = form(Wₕ, v -> α * innerₕ(fₕ, v))
b_dyn = assemble(l_dyn)
α[] = 2.0
assemble!(b_dyn, l_dyn)
@assert abs(sum(b_dyn) - 4 / π) < 2e-3
sum(b_dyn)
```

## Contracting without a vector

To get only the number ``\ell(v_h)``, call the form:

```@example forms
oneₕ = Rₕ(Wₕ, x -> 1.0)
@assert abs(l(oneₕ) - 2 / π) < 1e-3
@assert l(oneₕ) ≈ sum(b)
l(oneₕ), sum(b)
```

Against the all-ones grid function a linear form is the sum of its assembled vector.
`l(oneₕ)` never forms the vector, so it allocates nothing however fine the grid. Prefer it
when the result is a scalar.

`evaluate!` is the middle case. It takes a scratch vector, fills it with the assembled
vector and returns the contraction:

```@example forms
scratch = zeros(length(b))
contraction = evaluate!(scratch, l, oneₕ)
@assert !all(iszero, scratch)
@assert abs(contraction - 2 / π) < 1e-3
contraction
```

A bare vector is refused: its length does not show whether its blocks match the components
the form routes to.

## Bilinear forms and the system matrix

A bilinear form takes two symbolic arguments, trial first and test second:

```@example forms
a = form(Wₕ, Wₕ, (u, v) -> inner₊(∇ₕ(u), ∇ₕ(v), :x))
A = assemble(a)
@assert nnz(A) == 3 * 33 - 2
@assert !all(iszero, A)
@assert A[1, 1] ≈ 32 && A[2, 2] ≈ 64 && A[1, 2] ≈ -32  # 1/h and 2/h on the diagonal, -1/h off it
size(A), nnz(A)
```

This is the stiffness matrix of

```math
a(u, v) = (D_{-x} u, D_{-x} v)_{+x}.
```

Ninety-seven nonzeros in a 33-by-33 matrix is the tridiagonal band. The sparsity pattern
follows from the stencil, so it is known before any value is computed.
`allocate_system_matrix` builds the pattern and nothing else, and `assemble!` then fills it:

```@example forms
A2 = allocate_system_matrix(a)
assemble!(A2, a)
@assert !all(iszero, A2)
@assert A2 ≈ A
```

Build the pattern once outside a time loop and call `assemble!` inside it.

`a` pairs the same `D₋ₓ` on both sides, so it is symmetric. The weight `inner₊ₓ` carries is
positive, so it is also positive semi-definite. `issymmetric` and `isposdef` answer from the
expression alone, without assembling anything:

```@example forms
using LinearAlgebra: issymmetric, isposdef
@assert issymmetric(a)
@assert isposdef(a)
```

```@example forms
c = form(Wₕ, Wₕ, (u, v) -> inner₊(u, ∇ₕ(v)))
@assert !issymmetric(c)  # different operators either side
```

A positive answer means `cholesky` is the factorization to try first. `isposdef` answers for semi-definiteness: this matrix has the constants in its
kernel, so it is singular until the Dirichlet conditions below are applied.

## [Dirichlet conditions and a Poisson problem](@id form_dirichlet)

Boundary conditions come in two pieces, because a matrix and a right-hand side need
different things done to them. Labels on the domain say where:

```@example forms
Ω = domain(interval(0.0, 1.0), :left => :left, :right => :right)
Ωd = mesh(Ω, 33, true)
Wd = gridspace(Ωd)

fd = Rₕ(Wd, x -> π^2 * sin(π * x))
ad = form(Wd, Wd, (u, v) -> inner₊(∇ₕ(u), ∇ₕ(v), :x))
ld = form(Wd, v -> innerₕ(fd, v))

Ad = assemble(ad)
bd = assemble(ld)
@assert !all(iszero, Ad) && !all(iszero, bd)
nothing # hide
```

[`dirichlet_constraints`](@ref) records the values and [`dirichlet_bc!`](@ref) applies them:
to the matrix by replacing the constrained rows, and to the vector by writing the boundary
values in. `dirichlet_constraints` takes the mesh, a `Domain` or a grid space directly.

```@example forms
bcs = dirichlet_constraints(Ωd, :left => (x -> 0.0), :right => (x -> 0.0))
dirichlet_bc!(Ad, Ωd, :left, :right)
dirichlet_bc!(bd, Ωd, bcs, :left, :right)
@assert Ad[1, 1] == 1 && Ad[1, 2] == 0 && Ad[33, 33] == 1 && Ad[33, 32] == 0
@assert bd[1] == 0 && bd[33] == 0 && bd[2] > 0
nothing # hide
```

Solving ``-u'' = \pi^2 \sin(\pi x)`` with ``u(0) = u(1) = 0`` gives ``u = \sin(\pi x)``:

```@example forms
uh = Ad \ bd
exact = Rₕ(Wd, x -> sin(π * x))
@assert abs(maximum(abs, uh) - 1) < 1.1e-3  # the peak of sin(πx) is 1
@assert abs(maximum(abs, uh .- parent(exact)) - π^2 / (12 * 32^2)) < 1e-6
maximum(abs, uh .- parent(exact))
```

The error is 8e-4 on 33 points, the ``(\pi h)^2/12`` of a second-order scheme with ``h = 1/32``.

The figure draws `uh` over the exact solution, and below it the pointwise error with its own scale:

```@example forms
xd = collect(points(Ωd)) # hide
ue, err = parent(exact), uh .- parent(exact) # hide
emax = maximum(abs, err) # hide
@assert 1e-4 < emax < 1e-3 # hide
sx(x) = round(50 + 480x, digits = 1) # hide
path(f, ys) = join(("$(i == 1 ? 'M' : 'L')$(sx(xd[i])),$(round(f(ys[i]), digits = 1))" for i in eachindex(xd)), " ") # hide
top(u) = 150 - 110u # hide
bot(e) = 235 - 30e / emax # hide
sty = "font-family:system-ui,-apple-system,'Segoe UI',sans-serif" # hide
svg = join([ # hide
    "<figure style=\"margin:1.5em 0;text-align:center\">", # hide
    "<svg viewBox=\"0 0 600 290\" width=\"100%\" style=\"max-width:600px;height:auto;$sty\" role=\"img\"", # hide
    " aria-label=\"The computed Poisson solution on 33 points over the exact sine, and the pointwise error, at most $(round(emax, sigdigits = 2)).\">", # hide
    "<path d=\"$(path(top, ue))\" fill=\"none\" stroke=\"#3b82f6\" stroke-width=\"5\" stroke-opacity=\"0.45\"/>", # hide
    "<path d=\"$(path(top, uh))\" fill=\"none\" stroke=\"currentColor\" stroke-width=\"1.5\" stroke-dasharray=\"5 3\"/>", # hide
    "<text x=\"290\" y=\"28\" font-size=\"13\" text-anchor=\"middle\" fill=\"currentColor\">u_h (dashed) over sin(πx) (blue)</text>", # hide
    "<line x1=\"50\" y1=\"235\" x2=\"530\" y2=\"235\" stroke=\"currentColor\" stroke-opacity=\"0.4\"/>", # hide
    "<path d=\"$(path(bot, err))\" fill=\"none\" stroke=\"#ef4444\" stroke-width=\"2\"/>", # hide
    "<text x=\"290\" y=\"278\" font-size=\"13\" text-anchor=\"middle\" fill=\"#ef4444\">u_h - sin(πx), largest magnitude $(round(emax, sigdigits = 2))</text>", # hide
    "</svg></figure>"], "\n") # hide
HTML(svg)
```

!!! tip "Try this"
    Change the `33` in `mesh(Ω, 33, true)` to `65` and run the block again. The error falls
    by about a factor of four, as second order predicts.

Imposing conditions by replacing rows destroys symmetry, and a symmetric solver wants it
back. [`symmetrize!`](@ref) moves the constrained columns onto the right-hand side, which
restores symmetry and leaves the solution unchanged:

```@example forms
@assert issymmetric(ad)  # the form is symmetric before any boundary condition
```

```@example forms
@assert !issymmetric(Matrix(Ad))  # dirichlet_bc! replaced the constrained rows
```

```@example forms
symmetrize!(Ad, bd, Ωd, :left, :right)
@assert issymmetric(Matrix(Ad))  # symmetric again
@assert Ad \ bd ≈ uh  # and the solution above is unchanged
```

`issymmetric(ad)` describes the expression, so it stays `true` after `dirichlet_bc!` changes
the matrix.

To constrain one block of a coupled system and leave another free, see
[Coupled systems](@ref coupled_one_block).

### Boundary fluxes

By the time `uh` exists, `dirichlet_bc!` has overwritten the constrained rows of `Ad`, and
the flux they carried is gone. [`reaction`](@ref) recovers it. It reassembles the
unconstrained `ad` and `ld` and reads the flux off the residual `A*uh - F`, which is
approximately zero on every free row and, on a constrained row, exactly the flux the
condition had to supply:

```@example forms
uh_elt = element(Wd, uh)
r_left = reaction(ad, ld, uh_elt; marker = :left)
r_right = reaction(ad, ld, uh_elt; marker = :right)
net_source = sum(assemble(ld))
@assert r_left + r_right ≈ net_source
@assert round(net_source; digits = 4) == 6.2781
@assert abs(r_left - π) < 5e-3 && abs(r_right - π) < 5e-3
r_left, r_right, net_source
```

Both come out near ``\pi``. For ``u = \sin(\pi x)`` the flux ``-u'`` leaving the domain is
``\pi`` at each end, and the two together recover the discrete net
source ``(f_h, 1)_h`` to round-off at any resolution, which approaches ``2\pi`` at second order
(``6.2781`` here). The sign
convention is in the docstring of [`reaction`](@ref); [`reaction_density`](@ref) gives the
pointwise quantity, suitable for [`export_vtk`](@ref).

## Restricting a term to part of the mesh

`innerₕ`, `inner₊` and the directional products take a `markers` keyword, which restricts
the sum to the union of the regions the labels name:

```@example forms
a_left = form(Wd, Wd, (u, v) -> innerₕ(u, v; markers = (:left,)))
M_left = assemble(a_left)
@assert nnz(M_left) == 1 && M_left[1, 1] ≈ 1 / 64  # half a cell, h / 2
size(M_left)
```

Every mesh also carries `:boundary` and `:interior`, computed from its shape and needing no
label in `domain(...)`:

```@example forms
a_boundary = form(Wd, Wd, (u, v) -> innerₕ(u, v; markers = (:boundary,)))
M_boundary = assemble(a_boundary)
@assert nnz(M_boundary) == 2 && M_boundary[1, 1] ≈ 1 / 64 && M_boundary[33, 33] ≈ 1 / 64  # two half cells
size(M_boundary)
```

This is a masked sum of cell measures. A masked `innerₕ` scales like ``h`` and vanishes
under refinement, where a boundary integral does not. A Neumann or Robin term needs the
integral, which is [`inner_Γ`](@ref):

```@example forms
β, g = 1.7, x -> 2.0 + x[1]
a_robin = form(Wd, Wd, (u, v) -> inner_Γ(β * u, v; markers = (:xmax,)))
l_neumann = form(Wd, v -> inner_Γ(g, v; markers = (:xmax,)))
@assert sum(assemble(l_neumann)) ≈ 3.0  # g(1) = 2 + 1
A_r = assemble(a_robin)
@assert A_r[33, 33] ≈ 1.7 && count(!iszero, A_r) == 1  # β on the x = 1 node only
sum(assemble(l_neumann))
```

That is ``g(x_N)`` exactly, whatever the refinement. In 1D a face is a point of measure 1,
so the term is the endpoint pairing ``g(x_N)\,v(x_N)``. In 2D the same expression is an edge
integral weighted by the transverse half-spacing, and in 3D a face integral. `inner_Γ`
integrates over whole coordinate faces. A label is read from its definition: a marker in
`domain(...)` selects the faces its points cover, so under `:left => :ymin` the label
`:left` is the bottom edge. A label that is not a marker is a face name (`:xmin` to
`:zmax`, or a viewpoint alias) and needs no marker; `:boundary` is a marker every mesh holds,
the union of its faces.

A marker that exists nowhere the term reaches is an error:

```@example forms
msg = try
    assemble(form(Wd, Wd, (u, v) -> innerₕ(u, v; markers = (:nope,))))
    ""
catch e
    e isa ArgumentError || rethrow()
    sprint(showerror, e)
end
@assert occursin("the marker :nope is not defined", msg)
msg
```

On a composite space, a marker used without naming a component reaches every diagonal block
and must exist on every leaf. Write the term per component otherwise.

## The outward normal

A flux term ``\int_\Gamma \mathbf{F} \cdot \boldsymbol{\eta}\, v`` needs the outward normal
at each boundary point. [`η`](@ref) destructures and indexes into its per-coordinate
components like `∇ₕ`:

```@example forms
Ω2 = mesh(domain(box((0.0, 0.0), (1.0, 1.0)),
    :xmin => :xmin, :xmax => :xmax, :ymin => :ymin, :ymax => :ymax), (6, 6), (true, true))
W2 = gridspace(Ω2)
ηₓ, ηᵧ = η
F1 = Rₕ(W2, x -> 1.0 + x[1])
F2 = Rₕ(W2, x -> 2.0 + x[2])
l_flux = form(W2, v -> inner_Γ(F1 * ηₓ + F2 * ηᵧ, v; markers = (:xmax,)))
@assert sum(assemble(l_flux)) ≈ 2.0  # F₁ = 2 on x = 1, edge length 1, and η = (1, 0) there
sum(assemble(l_flux))
```

## Point sources

A continuous source ``f(x)`` is a density, integrated over cell volumes as
``\ell(v) = (f, v)_h``. A point source is a singular functional, the Dirac distribution
``S\,\delta(x - x_0)``:

```math
\ell(v) = S \, v(x_0).
```

Writing [`dirac`](@ref)`(x0, strength)` inside `innerₕ` or `inner₊` evaluates it without
cell-measure weighting:

```@example forms
l_pt = form(Wₕ, v -> innerₕ(dirac(0.5, 2.0), v))
b_pt = assemble(l_pt)
@assert b_pt[17] ≈ 2.0 && count(!iszero, b_pt) == 1  # x = 0.5 is node 17
sum(b_pt)
```

When ``x_0`` is a grid node, the strength ``S`` lands in that degree of freedom. When it
falls inside a cell, ``S`` is spread over the ``2^D`` surrounding vertices with multilinear
weights, and the total is conserved:

```@example forms
l_off = form(Wₕ, v -> innerₕ(dirac(0.35, 1.0), v))
b_off = assemble(l_off)
@assert sum(b_off) ≈ 1.0
@assert b_off[12] ≈ 0.8 && b_off[13] ≈ 0.2  # 0.35 lies 0.2 of a cell past node 12, so node 12 takes 0.8
```

Several sources take a vector of coordinates and a vector of strengths. Each coordinate is a
tuple (a 1-tuple in 1D), because a bare vector of reals is read as the coordinates of one
point:

```@example forms
l_multi = form(Wₕ, v -> innerₕ(dirac([(0.2,), (0.7,)], [1.0, -1.0]), v))
b_multi = assemble(l_multi)
@assert abs(sum(b_multi)) < 1e-12
@assert b_multi[7] ≈ 0.6 && b_multi[8] ≈ 0.4 && b_multi[23] ≈ -0.6 && b_multi[24] ≈ -0.4
```

A strength wrapped in a `Ref` updates live, without rebuilding the form:

```@example forms
S_live = Ref(1.0)
l_dyn_pt = form(Wₕ, v -> innerₕ(dirac(0.5, S_live), v))
b_dyn_pt = assemble(l_dyn_pt)
S_live[] = 3.5
assemble!(b_dyn_pt, l_dyn_pt)
@assert b_dyn_pt[17] ≈ 3.5 && sum(b_dyn_pt) ≈ 3.5
```

## Automatic simplification

`form` resolves the expression once and simplifies it before storing it. The assembler
routes summands one at a time, so every top-level `+` is a separate sweep over the mesh.
The pass is small and keeps terms as written: it does not combine like terms or factor a
shared argument. Two identical terms stay two terms and are summed at assembly:

```@example forms
a_dup = form(Wₕ, Wₕ, (u, v) -> innerₕ(u, v) + innerₕ(u, v))
@assert expression(a_dup) == "innerₕ(u, v) + innerₕ(u, v)"
expression(a_dup)     # two terms, as written
```

```@example forms
M_dup = assemble(a_dup)
@assert M_dup[1, 1] ≈ 2 * (1 / 64) && M_dup[2, 2] ≈ 2 * (1 / 32)  # twice the lumped mass
```

Write `2 * innerₕ(u, v)` when one sweep is wanted. Nested scales fold into one:

```@example forms
a_fold = form(Wₕ, Wₕ, (u, v) -> 2 * (3 * innerₕ(u, v)))
@assert expression(a_fold) == "6 * innerₕ(u, v)"
expression(a_fold)
```

A zero-scaled term leaves nothing behind, so a coefficient can switch a term off without a
branch around the form:

```@example forms
a_off = form(Wₕ, Wₕ, (u, v) -> innerₕ(u, v) + 0 * inner₊(∇ₕ(u), ∇ₕ(v)))
@assert expression(a_off) == "innerₕ(u, v)"  # the zero term is gone
expression(a_off)
```

```@example forms
M_off = assemble(a_off)
@assert M_off[1, 1] ≈ 1 / 64 && M_off[2, 2] ≈ 1 / 32  # the mass matrix alone
```

!!! tip "Try this"
    Replace `0 *` by `0.0 *` in `a_off` and compare `expression(a_off)`.
    A `Float64` coefficient is only known at run time, so the term stays.

A rule whose outcomes have different node types fires only when the
compiler settles it from types, so the scalar of a dropped zero term must be an `Integer`.
A `Float64` known at run time, or a `Ref`, leaves the term in: same numbers, one extra
sweep. And the pass stops at an inner product's own arguments, so a scalar buried in a
difference such as `innerₕ(D₋ₓ(2 * u), v)` is invisible to it. Write
`2 * innerₕ(D₋ₓ(u), v)` instead.

The [internals page on forms](../internals/form.md) has the docstrings of the stencil
algebra and of `simplify_ast`.

## Ghost-point problems

Neumann and Robin conditions on ghost points, the relations that carry them and the solutions they give are in the [ghost point tutorial](@ref form_ghost). Two how-to pages build on it: [time-dependent boundary data](@ref howto_time_dependent_data) and [pure Neumann problems](@ref howto_pure_neumann).

## Threading

Assembly runs under the execution policy of the space's backend; [Assemble on several threads](@ref howto_backends) shows how to choose one.
