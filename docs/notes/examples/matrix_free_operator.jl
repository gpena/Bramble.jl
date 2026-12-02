# # The matrix-free operator
#
# [`matrix_free_operator`](@ref) applies a bilinear form to a vector without ever storing its
# matrix. This page answers five questions about it: what it is, how a product is computed,
# what it stores and costs, where it stops, and what it looks like on a form the Kronecker
# operator of the [memory scaling](memory_scaling.jl) page cannot take. Every claim below
# that can be checked is checked by a line the documentation build hides and the test suite
# runs.

using Bramble
using LinearAlgebra
using LinearSolve: LinearProblem, solve, KrylovJL_CG
using Test #src

# ## Problem
#
# Applying a bilinear form to a vector normally means assembling its `SparseMatrixCSC` first,
# and that matrix stores one value and one index per nonzero. The goal is the same product
# `A * x` without storing `A`, for forms with a grid-function coefficient, Dirichlet rows or
# a composite space among them. Two kinds of form are refused: a rank-one term, and composite
# ghost spaces. Below, the operator is built, its cost measured, and a form applied to it.
#
# ## What the operator is
#
# For a form `a`, `op = matrix_free_operator(a)` stands for the matrix `assemble(a)`:
# `mul!(y, op, x, α, β)` computes `α * A * x + β * y`, and `op * x` is `A * x`. Assembly
# walks the form's stencil over the mesh and stores each entry it meets as a nonzero; `op`
# evaluates the same stencil, through the same `visit_bilinear_stencil` and `local_stencil`,
# and adds each entry's contribution `weight * x[col]` into `y[row]` instead of storing it.
# That is why a product accumulates into `y`, and why `mul!` with `β = 0` overwrites it
# rather than adding to what was there.
#
# Nothing in that evaluation asks for a tensor structure. The Kronecker operator needs the
# matrix to be a sum of Kronecker products of one-dimensional factors, so it refuses a form
# that is not separable, such as a grid-function coefficient that varies along two axes. It
# takes a coefficient that varies along one axis, and a composite space whose leaves share
# one mesh. It has no `dirichlet` keyword, so it has no identity rows to offer. The
# matrix-free operator has no factorisation to find: it evaluates the coefficient at the
# stencil's points, writes the identity into a Dirichlet row, and walks the blocks of a
# composite space one after another. It takes the forms `assemble` takes, because it reuses
# the assembly's own stencil rather than a second evaluator of it, with two exceptions. A
# rank-one term, `σ * innerₕ(g, u) * innerₕ(h, v)`, has a dense matrix that the form keeps
# apart from the stencil, and a form over composite ghost spaces has no matrix-free operator.
# Both throw an `ArgumentError`; the section "Where it stops" shows the first.
#
# ## How a product is computed
#
# A product visits the form's terms and blocks in the order the serial assembly replays
# them. A scalar form is taken one summand at a time, a composite form block by block. Each
# unit (a term on a block) has two kinds of point. The interior is the points whose stencil
# lies wholly inside the grid, which is most of them. For most units it is **gathered**.
# Each row `y[row]` sums its own entries, read from the same `local_stencil` as assembly,
# and is written once, in a loop along the first axis. A row's neighbours along that axis
# share stencil points, so the loop evaluates each point once and carries it to the next
# row. The boundary shell is **scattered**: the walk visits each point, through
# `visit_bilinear_stencil`, and adds each entry into its row. (A unit whose per-axis
# spacings the operator caches gathers its shell as well.) A unit the gather cannot take
# scatters whole. That covers a stencil of more than nine entries, a nested stencil, a
# region restriction, a test-side interpolation, a shift, and a grid too small to have an
# interior.
#
# A pair of transposed terms, ``\langle A u, B v\rangle + \langle B u, A v\rangle``, is
# scattered once. An entry found for the first term also stands for the entry of the second
# at the mirrored position, so the stencil is not evaluated twice there. Its interior is
# gathered in two passes, the first term's rows and then the transposed term's, each from
# the same `local_stencil`.
#
# On a serial policy that is the whole product. On a threaded one the grid is cut into one
# band per thread along its **last axis**, and the product is one parallel region however
# many terms the form has: each thread takes every term over its own band and adds only into
# the rows of that band. Because no two threads add into the same entry of `y`, the threaded
# product needs no atomics and its result does not depend on scheduling. A form whose leaves
# walk grids of different sizes, or carry different policies, falls back to sweeping one
# term at a time, each in the colour bands the threaded `assemble!` uses, which is what
# keeps that fallback race-free as well. A term with a test-side interpolation runs serially
# inside the product.
#
# The order in which a thread adds the entries of a row is the serial order, but this page
# does not rely on that: the products below are compared to the assembled one with `≈`, not
# `==`.
#
# ## What it stores and costs
#
# The operator keeps the [`BilinearForm`](@ref) and, through it, the mesh and the coefficient
# data the form holds, plus a mask of the Dirichlet rows and, on a threaded policy, a small
# plan of the bands. It stores no entries. The assembled `SparseMatrixCSC` stores one value
# and one row index per nonzero, and the number of nonzeros grows with the number of unknowns.
# The comparison below is computed on the page, on the form of the worked example. The
# operator gets a form of its own: `assemble` fills the form it is given with the scatter
# tables of the CSR route, which a product never reads, so measuring the operator on an
# assembled form would count memory it does not need.

# The form is mass plus variable diffusion with the coefficient `Rₕ(W, x -> 1 + x[1] * x[2])`,
# on a smoothly graded, non-uniform mesh.

Ω = domain(interval(0.0, 1.0) × interval(0.0, 1.0))
graded(n) = [t + 0.1 * sinpi(2t) for t in range(0.0, 1.0; length = n)]
function graded_mesh(n)
    Ωₕ = mesh(Ω, (n, n), (true, true))
    Bramble.change_points!(Ωₕ, (graded(n), graded(n)))
    return Ωₕ
end
spd_form(W) = form(W, W,
    (u, v) -> innerₕ(u, v) + inner₊(Rₕ(W, x -> 1 + x[1] * x[2]) * ∇ₕ(u), ∇ₕ(v)))

n = 65
Ωₕ = graded_mesh(n)
Wₕ = gridspace(Ωₕ)
a = spd_form(Wₕ)
a_mf = spd_form(Wₕ)
op = matrix_free_operator(a_mf; dirichlet = :boundary)
A = assemble(a; dirichlet = :boundary)

bytes_operator = Base.summarysize(op)
bytes_matrix = Base.summarysize(A)
(ndofs = ndofs(Wₕ), operator_bytes = bytes_operator, matrix_bytes = bytes_matrix,
    ratio = round(bytes_matrix / bytes_operator; digits = 1))

@test bytes_operator < bytes_matrix #src

# On this 2D mesh the operator holds fewer bytes than the matrix. That is not general: in 1D
# the two take the same memory, as the table linked below shows, with the gap in favour of
# the operator growing from 2D to 3D. How long a product takes is a
# different question, and a single run here would not answer it. The solvers tutorial
# measured it on one machine at nine sizes in 1D, 2D and 3D: see the table
# [Time and memory against a sparse product](../tutorials/solvers.sections.md#Time-and-memory-against-a-sparse-product).
#
# ## Where it stops
#
# - **CPU policies only.** [`CpuSerial`](@ref) walks on the calling task; any other CPU
#   policy, such as [`CpuThreaded`](@ref), threads the walk. A [`GpuPolicy`](@ref) is refused
#   when the operator is built, with an `ArgumentError` that links milestone 38, where
#   the device product is tracked. The test `GpuPolicy refused (milestone 38)` in
#   `test/form/matrix_free.jl` pins the message; here the refusal itself:

W₁ = gridspace(mesh(domain(interval(0.0, 1.0)), 11, false))
a₁ = form(W₁, W₁, (u, v) -> innerₕ(u, v))
try
    matrix_free_operator(a₁; policy = Bramble.GpuKernel())
catch err
    showerror(stdout, err)
end

@test_throws ArgumentError matrix_free_operator(a₁; policy = Bramble.GpuKernel()) #src

# - **No rank-one term.** A form holding one, here the dense `innerₕ(1, u) * innerₕ(1, v)`,
#   is refused with an `ArgumentError`, and so is a form over composite ghost spaces. The
#   rank-one form assembles into a `RankOneUpdate` instead:

a_rank_one = form(W₁, W₁, (u, v) -> innerₕ(u, v) + innerₕ(1, u) * innerₕ(1, v))
try
    matrix_free_operator(a_rank_one)
catch err
    typeof(err)
end

@test_throws ArgumentError matrix_free_operator(a_rank_one) #src

# - **Only the five-argument `mul!`.** The operator defines `mul!(y, op, x, α, β)`. The
#   three-argument `mul!` and `*` reach it through `LinearAlgebra`'s own methods, with
#   `α = true` and `β = false`, so they work, but the operator defines no method of its own
#   for them. `getindex` is supported for inspection and costs one product per entry.

methods_of_op = filter(
    m -> any(p -> p <: Bramble.MatrixFreeOperator, Base.unwrap_unionall(m.sig).parameters[2:end]),
    collect(methods(mul!)))
@test length(methods_of_op) == 1 #src
@test length(Base.unwrap_unionall(only(methods_of_op).sig).parameters) == 6 #src

# - **Real work per product.** It recomputes each entry from the mesh and the coefficient,
#   where a sparse product reads stored entries; the section "Kronecker or matrix-free?"
#   compares the routes form class by form class. It also recomputes a coefficient that was
#   updated in place, which is a feature of the design, not a cost.
# - **Forms.** [`matrix_free_operator`](@ref) takes the forms `assemble` accepts, on
#   scalar or composite spaces or on scalar ghost spaces, except a form holding a rank-one
#   term, and it refuses a form over composite ghost spaces. On a serial policy the
#   product allocates nothing, a form with a region restriction (`restrict_to`) included,
#   which the test `matrix-free: allocation-free mul!` in `test/form/matrix_free.jl` pins on
#   a restricted case among others.
# - **Square and size-checked.** A vector of the wrong length is a `DimensionMismatch`,
#   as the test `entries, Dirichlet rows, live data` in `test/form/matrix_free.jl` checks.
#
# The Kronecker operator, by contrast, refuses the form of the next section.
#
# ## Worked example
#
# The form is the page's own, with the Dirichlet rows of the whole boundary. Its
# coefficient `1 + x[1] * x[2]` varies along both axes, so the form is not separable and the
# Kronecker operator refuses it:

try
    kronecker_operator(a_mf)
catch err
    typeof(err)
end

@test_throws ArgumentError kronecker_operator(a_mf) #src

# The product on a random vector matches the assembled one, serial and threaded. The
# threaded operator is built with the `policy` keyword, and its sweep sums in an order this
# page does not pin, so the comparison is relative, to `1e-12`:

x = rand(ndofs(Wₕ))
y_serial = op * x
y_threaded = similar(x)
op_threaded = matrix_free_operator(a_mf; dirichlet = :boundary, policy = Bramble.CpuThreaded())
mul!(y_threaded, op_threaded, x, true, false)
y_assembled = A * x
(serial = norm(y_serial - y_assembled) / norm(y_assembled),
    threaded = norm(y_threaded - y_assembled) / norm(y_assembled))

@test norm(y_serial - y_assembled) <= 1e-12 * norm(y_assembled) #src
@test norm(y_threaded - y_assembled) <= 1e-12 * norm(y_assembled) #src
@test y_serial ≈ y_assembled #src
@test y_threaded ≈ y_assembled #src

# Now solve. The mass-plus-diffusion matrix is symmetric positive definite away from the
# Dirichlet rows. An identity row keeps its column entries, so the matrix is symmetric only
# on vectors that vanish on those rows, and CG needs a right-hand side that vanishes there.
# `b = A * x_exact` with an exact vector that is zero on the boundary is one:

x_exact = parent(Rₕ(Wₕ, x -> x[1] * (1 - x[1]) * x[2] * (1 - x[2])))
b = A * x_exact
prob = LinearProblem(op, b)
solve_cg(; kw...) = solve(prob, KrylovJL_CG(); reltol = 1e-8, abstol = 0.0, maxiters = 5000, kw...)

sol_plain = solve_cg()
P = chebyshev_preconditioner(op)
sol_prec = solve_cg(Pl = P)
(plain_iterations = sol_plain.iters, preconditioned_iterations = sol_prec.iters)

# Neither the operator nor the preconditioner assembles `A`; the assembled solve below is
# only the reference. Both solutions agree with it to a relative `1e-6`, and the
# preconditioner cuts the iteration count:

x_direct = A \ b
rel_err(u) = norm(u - x_direct) / norm(x_direct)
(plain_error = rel_err(sol_plain.u), preconditioned_error = rel_err(sol_prec.u))

@test sol_plain.iters < 5000 #src
@test sol_prec.iters < 5000 #src
@test rel_err(sol_prec.u) < 1e-6 #src
@test rel_err(sol_plain.u) < 1e-6 #src
@test sol_prec.iters < sol_plain.iters #src

# The solve is the same one the solvers tutorial runs under
# [Jacobi and Chebyshev preconditioning](../tutorials/solvers.sections.md#Jacobi-and-Chebyshev-preconditioning),
# here with Dirichlet rows. [`gmg_preconditioner`](@ref) is the third matrix-free
# preconditioner; the tutorial's
# [multigrid section](../tutorials/solvers.sections.md#Geometric-multigrid) shows it and
# states where its point smoothers stop.

# ## A Dirichlet-Neumann problem on ghost points
#
# The same path takes a form on a space with ghost points. `gridspace(Ωₕ; ghosts)` adds a
# layer of ghost nodes outside the sides named, and `constrained` attaches one relation to
# each side: `u => g` is Dirichlet and `∂ₙ(u) => h` is a Neumann flux. The unknowns are the
# nodes that no Dirichlet side fixes, and each ghost value is fixed by its relation. The
# problem is ``-\Delta u + u = f`` on the page's graded square with ``u = g`` on `xmin` and
# `ymin` and ``\partial_n u = h`` on `xmax` and `ymax`, for the manufactured solution
# ``u = e^{x} \cos 2y``, so that ``f = 4 u``. The ghosts are on the two Neumann sides only:

sol(p) = exp(p[1]) * cos(2p[2])
∇sol(p) = (sol(p), -2 * exp(p[1]) * sin(2p[2]))
flux(j, s) = p -> s * ∇sol(p)[j]

Ωg = mesh(Ω, (n, n), (false, false))
Bramble.change_points!(Ωg, (graded(n), graded(n)))
Cₕ = constrained(gridspace(Ωg; ghosts = (:xmax, :ymax)),
    u -> (:xmin => u => sol, :ymin => u => sol,
        :xmax => ∂ₙ(u) => flux(1, 1.0), :ymax => ∂ₙ(u) => flux(2, 1.0)))
a_g = form(Cₕ, Cₕ, (u, v) -> innerₕ(u, v) + innerₕ(-1.0 * Δₕ(u), v))
l_g = form(Cₕ, v -> innerₕ(p -> 4 * sol(p), v))

# `matrix_free_operator(a_g)` is the operator of the reduced system, without assembling it.
# The Dirichlet data and the flux data belong to the load, so the right-hand side comes from
# `assemble(a_g, l_g)`; the matrix that call also returns is the reference. The product
# matches the assembled one, and the solve, with CG and no preconditioner, matches the
# assembled solve:

A_g, F_g = assemble(a_g, l_g)
op_g = matrix_free_operator(a_g)
x_g = rand(size(A_g, 2))
product_gap = norm(op_g * x_g - A_g * x_g) / norm(A_g * x_g)

prob_g = LinearProblem(op_g, F_g)
sol_g = solve(prob_g, KrylovJL_CG(); reltol = 1e-12, abstol = 0.0, maxiters = 5000)
u_direct = pde_solve(A_g, F_g)
solve_gap = norm(sol_g.u - u_direct) / norm(u_direct)
(ndofs = size(A_g, 2), product_gap = product_gap, cg_iterations = sol_g.iters,
    solve_gap = solve_gap)

@test !(op_g isa typeof(A_g)) #src
@test size(op_g) == size(A_g) #src
@test product_gap <= 1e-12 #src
@test sol_g.iters < 5000 #src
@test solve_gap <= 1e-8 #src

# One operator serves one task at a time, since a product works in buffers the operator owns;
# build one per task when solves run in parallel. The relation itself is checked on the
# matrix-free solution. `Bramble.lift(Cₕ, u)` puts it on the padded grid with the ghost
# values filled in, and the three-point backward difference of the lifted solution along
# `xmax`, with the graded spacings, must give the flux `h` up to the truncation error:

function flux_residual(Ωₕ, Cₕ, u)
    U = parent(Bramble.lift(Cₕ, u))
    G = Bramble.mesh(Cₕ)
    nx, ny = Bramble.npoints(Ωₕ, Tuple)
    xs, ys = collect(points(Ωₕ(1))), collect(points(Ωₕ(2)))
    h₁, h₂ = xs[nx] - xs[nx - 1], xs[nx - 1] - xs[nx - 2]
    lin = LinearIndices(Bramble.npoints(G, Tuple))
    at(i, j) = U[lin[Bramble.padded_index(G, CartesianIndex(i, j))]]
    return maximum(1:ny) do j
        dₙ = (2h₁ + h₂) / (h₁ * (h₁ + h₂)) * at(nx, j) -
             (h₁ + h₂) / (h₁ * h₂) * at(nx - 1, j) + h₁ / (h₂ * (h₁ + h₂)) * at(nx - 2, j)
        abs(dₙ - flux(1, 1.0)((xs[nx], ys[j])))
    end
end

relation_residual = flux_residual(Ωg, Cₕ, sol_g.u)

@test 0 < relation_residual < 1e-1 #src

# ## Kronecker or matrix-free?
#
# For a separable form, [`kronecker_operator`](@ref) and [`matrix_free_operator`](@ref) are
# two alternative routes to the same product, and the choice between them is the user's.
# Neither is built on the other: the Kronecker operator applies one-dimensional factor
# matrices it builds once, and the matrix-free operator evaluates the form's stencil at every
# product. Which one is preferred depends on the class of the form. The script
# `benchmark/operator_routes.jl` times both, with the assembled matrix as the reference, on
# four separable form classes over graded non-uniform meshes of the square and the cube,
# and saves the tables to `benchmark/results/operator_routes.toml`. The classes are:
#
#   - `laplace`: `innerₕ(u, v) + inner₊(∇ₕ(u), ∇ₕ(v))`, symmetric positive definite;
#   - `coefficient`: the same with a grid-function coefficient `c` that varies along one
#     axis, `inner₊(c * ∇ₕ(u), ∇ₕ(v))`, symmetric positive definite;
#   - `mixed`: `laplace` plus the mixed-derivative term `innerₕ(c * D₋ₓ(D₋ᵧ(u)), v)`, not
#     symmetric;
#   - `advection`: `laplace` plus the first-order term `innerₕ(D₋ₓ(u), v)`, not symmetric.
#
# The [benchmarks page](../benchmarks.md) charts the same file. This page reads it
# directly, so no figure below is copied by hand. The run's description comes first; the
# ratios depend on the machine, so read the load and the thread count before the numbers:

using TOML

routes_file = joinpath(pkgdir(Bramble), "benchmark", "results", "operator_routes.toml")
routes = TOML.parsefile(routes_file)
meta = routes["meta"]
(cpu = meta["cpu"], threads = meta["threads"], power = meta["power"],
    load = meta["load1"], commit = meta["commit"])

# Every table of the file has one row per form, route, dimension and size, so a lookup
# names the `"form"` as well as the route. `route_ratios` divides one route's measurement by
# another's, for one form class, at every size. The route compared by default is
# `kronecker_threaded`, the Kronecker operator under `CpuThreaded()`, set against the
# threaded matrix-free operator, so the two run on the same number of threads. A ratio
# under `1` means the Kronecker route is cheaper, and one over `1` means it costs more:

function route_ratios(table, column, form; against, of = "kronecker_threaded")
    rows = [r for r in routes["tables"][table] if r["form"] == form]
    value(route, dim, n) = only(r[column] for r in rows
    if r["route"] == route && r["dim"] == dim && r["n"] == n)
    sizes = sort!(unique((r["dim"], r["n"]) for r in rows))
    return [(; dim, n, (Symbol(route) => value(of, dim, n) / value(route, dim, n)
            for route in against)...) for (dim, n) in sizes]
end

# The comparisons below use the ratios as computed, and only the display rounds them.
# `largest` keeps the square of 512² points and the cube of 64³, both of 262144 unknowns,
# the biggest problem of each dimension in the file. `at_largest` gathers those rows over
# the form classes, and `lead` names the route a ratio favours, with a margin of 20% inside
# which the two count as even:

forms = ["laplace", "coefficient", "mixed", "advection"]
spd_forms = ["laplace", "coefficient"]

shown(ratios) = [map(x -> x isa Float64 ? round(x; sigdigits = 3) : x, r) for r in ratios]
largest(ratios) = filter(r -> r.n^r.dim == 262144, ratios)
function at_largest(table, column; forms = forms, kw...)
    return reduce(vcat,
        [[(; form, r...) for r in largest(route_ratios(table, column, form; kw...))]
         for form in forms])
end
lead(ratio) = ratio < 1 / 1.2 ? :kronecker : ratio > 1.2 ? :matrix_free : :even
with_lead(rows, route) = [(; r..., lead = lead(r[route])) for r in rows]
function not_faster(form, route)
    [(r.dim, r.n)
     for r in route_ratios("product", "time_s", form; against = [route])
     if r[Symbol(route)] >= 1]
end

# **Product.** One five-argument `mul!`, at 262144 unknowns, the threaded Kronecker product
# against the threaded matrix-free one and against the assembled one, with the route each
# ratio favours:

threaded_product = at_largest("product", "time_s";
    against = ["matrix_free_threaded", "assembled"])
shown(with_lead(threaded_product, :matrix_free_threaded))

# The same comparison serially, the Kronecker product on the calling task against the serial
# matrix-free product:

serial_product = at_largest("product", "time_s"; of = "kronecker",
    against = ["matrix_free_serial"])
shown(with_lead(serial_product, :matrix_free_serial))

# The threaded Kronecker product beats the assembled one in every class, and by a wide
# margin. Against the matrix-free operator the classes split. In the Laplacian and in the form with a
# one-axis grid-function coefficient the Kronecker product is the faster one in 2D and 3D, and
# the coefficient form gains the most: the matrix-free operator evaluates the coefficient
# again at every product, while the Kronecker factors already contain it. In the advection
# form the two are even in both dimensions, and in the mixed form they are even in 2D and the
# Kronecker product leads in 3D. Serially the picture is the same, except that the Laplacian
# narrows to a lead of under ten percent, which the margin counts as even. Each of those
# statements is checked against the table on this page:

function lead_of(form, dim, column = :matrix_free_threaded, rows = threaded_product)
    only(
        lead(r[column]) for r in rows if r.form == form && r.dim == dim)
end

@test all(r -> r.assembled < 0.5, threaded_product) #src
@test all(lead_of(f, d) == :kronecker for f in spd_forms, d in (2, 3)) #src
@test all(lead_of("advection", d) == :even for d in (2, 3)) #src
@test lead_of("mixed", 2) == :even #src
@test lead_of("mixed", 3) == :kronecker #src
@test all(r -> r.matrix_free_threaded < 0.5, filter(r -> r.form == "coefficient", threaded_product)) #src
@test all(lead_of("coefficient", d, :matrix_free_serial, serial_product) == :kronecker for d in (2, 3)) #src
@test lead_of("mixed", 3, :matrix_free_serial, serial_product) == :kronecker #src
@test lead_of("mixed", 2, :matrix_free_serial, serial_product) == :even #src
@test all(lead_of("advection", d, :matrix_free_serial, serial_product) == :even for d in (2, 3)) #src
@test all(r -> 1 / 1.2 < r.matrix_free_serial < 1, filter(r -> r.form == "laplace", serial_product)) #src

# Serially, neither operator is always ahead of the assembled product. Each route on the
# calling task against the assembled product, at the same size; a ratio over `1` means the
# assembled product is the faster one:

kronecker_serial = at_largest("product", "time_s"; of = "kronecker", against = ["assembled"])
matrix_free_vs_assembled = at_largest("product", "time_s"; of = "matrix_free_serial",
    against = ["assembled"])
(kronecker = shown(kronecker_serial), matrix_free = shown(matrix_free_vs_assembled))

# The serial Kronecker product is slower than the assembled one in the mixed class, in 2D and
# 3D, and ahead in the other three. The serial matrix-free product is slower in the
# coefficient class in 3D, by about a factor of two, and in the mixed class in 3D, by half
# as much again; in the mixed class in 2D the two are even within the margin. What either
# operator saves in memory, a serial product does not always repay in time. Each statement
# is checked against the table:

serial_ratio(rows, f, d) = only(r.assembled for r in rows if r.form == f && r.dim == d)

@test all(serial_ratio(kronecker_serial, "mixed", d) > 1 for d in (2, 3)) #src
@test all(serial_ratio(kronecker_serial, f, d) < 1
for f in ["laplace", "coefficient", "advection"], d in (2, 3)) #src
@test serial_ratio(matrix_free_vs_assembled, "coefficient", 3) > 1.5 #src
@test serial_ratio(matrix_free_vs_assembled, "mixed", 3) > 1.2 #src
@test 1 / 1.2 < serial_ratio(matrix_free_vs_assembled, "mixed", 2) < 1.2 #src
@test all(r -> r.assembled < 1, #src
    at_largest("product", "time_s"; of = "matrix_free_threaded", against = ["assembled"])) #src

# The preference above is read at the largest size. Below it, the threaded Kronecker product
# is not always the faster one. The sizes at which it is not, per form class:

(; (Symbol(f) => not_faster(f, "matrix_free_threaded") for f in forms)...)

# Where those sizes are small, the products last tens of microseconds and the choice hardly
# matters. They are also the sizes at which the threaded Kronecker product is slower than the
# serial one, because starting the threads costs more than the product does, so the
# crossover is the thread count's doing and not a property of the form. Both statements
# are checked at the smallest size of each dimension:

smallest_kron = reduce(vcat,
    [filter(r -> r.n^r.dim < 2000,
         [(; form, r...)
          for r in route_ratios("product", "time_s", form;
             of = "kronecker_threaded", against = ["kronecker"])])
     for form in forms])
shown(smallest_kron)

@test length(smallest_kron) == 2 * length(forms) #src
@test all(r -> r.kronecker > 1, smallest_kron) #src
@test all((2, 64) in not_faster(f, "matrix_free_threaded") for f in forms) #src
@test all((3, 16) in not_faster(f, "matrix_free_threaded") for f in forms) #src
@test all(r -> (r.dim, r.n) in not_faster(r.form, "matrix_free_threaded"), smallest_kron) #src

# **Memory.** The bytes each operator holds once built, at 262144 unknowns. The Kronecker
# operator stores the one-dimensional factors and some scratch, a small fraction of what the
# assembled matrix stores, and the matrix-free operator stores less still:

memory = at_largest("product", "bytes_held";
    against = ["matrix_free_threaded", "assembled"])
shown(memory)

# Read the ratio of the first column as the factor by which the matrix-free operator holds
# less than the Kronecker one: at least ten at this size, for every class. Against the
# assembled matrix the Kronecker operator holds under one percent. The Kronecker route is
# therefore a memory saving over the assembled matrix, but not over the matrix-free
# operator:

@test all(r -> r.matrix_free_threaded > 10, memory) #src
@test all(r -> r.assembled < 0.01, memory) #src
memory_against = ["matrix_free_threaded", "assembled"] #src
memory_by_size = reduce(vcat, [route_ratios("product", "bytes_held", f; against = memory_against) for f in forms]) #src
@test all(r -> r.matrix_free_threaded > 1 && r.assembled < 1, memory_by_size) #src

# **Solve.** Conjugate gradients to the same tolerance with each operator, for the two
# symmetric positive definite classes only, since CG needs symmetry. The mixed and
# advection forms are not symmetric and have no solve rows. The ratios are again at 262144
# unknowns:

solve_ratios = at_largest("solve", "time_s"; forms = spd_forms,
    against = ["matrix_free_threaded", "assembled"])
shown(with_lead(solve_ratios, :matrix_free_threaded))

# The Kronecker CG solve is the faster one in both classes and both dimensions, against the
# matrix-free operator as against the assembled matrix. For the Laplacian the file also
# times [`fdm_solve`](@ref) on the form and a sparse direct solve of the assembled matrix.
# Neither is an operator route, so each is set against the Kronecker CG solve, not against
# the other. `fdm_solve` is faster than the Kronecker CG solve at every size. To solve a
# separable Laplacian, and not to apply the operator inside another iteration, call it. The
# direct solve wins in the square. In the cube, at this size, the Kronecker CG solve is
# the faster one:

references = at_largest("solve", "time_s"; forms = ["laplace"],
    against = ["fdm_solve", "direct"])
shown(references)

@test all(r -> lead(r.matrix_free_threaded) == :kronecker && r.assembled < 1, solve_ratios) #src
@test all(r -> r.fdm_solve > 1, references) #src
@test all(r -> r.fdm_solve > 1, route_ratios("solve", "time_s", "laplace"; against = ["fdm_solve"])) #src
@test only(r.direct for r in references if r.dim == 2) > 1 #src
@test only(r.direct for r in references if r.dim == 3) < 1 #src

# ### Which route for which form
#
# The tables settle the preference for each form class at the sizes where the choice
# matters. They come from the file, so a new run revises them by changing the tests above.
#
#   - **Laplacian-like forms** (`laplace`): prefer the Kronecker operator. Its threaded product
#     is faster than the matrix-free one in 2D and 3D, by a smaller margin serially, its CG
#     solve is faster, and `fdm_solve` is faster still when the solve is the goal.
#   - **A one-axis grid-function coefficient** (`coefficient`): prefer the Kronecker
#     operator, by the widest margin of the four classes, because the matrix-free operator
#     evaluates the coefficient again at every product. The warning below says what the
#     Kronecker operator gives up for that.
#   - **A mixed derivative** (`mixed`): prefer the Kronecker operator in 3D, where it leads.
#     In 2D the two are even, so prefer the matrix-free operator, which holds less, is built
#     faster, and sees a coefficient that changes.
#   - **A first-order term** (`advection`): prefer the matrix-free operator. The Kronecker
#     product is no faster, in 2D or 3D, so the Kronecker route is justified by memory
#     alone, and for that the matrix-free operator holds less still. A Kronecker operator
#     for such a form is worth building only to compare it with the assembled matrix.
#   - **A form that is not separable**, such as the worked example above with a grid
#     function varying along both axes: the matrix-free operator is the only one of the two,
#     as `kronecker_operator` refuses it.
#
# Whatever the class, either operator holds a fraction of the assembled matrix. In time, the
# threaded products of both beat the assembled one at the largest size. On a serial policy
# the assembled product is faster in the classes the serial table above names, so the
# choice there includes the assembled matrix as well.
#
# ### A grid-function coefficient is read once
#
# The preference for the `coefficient` and `mixed` classes has a price, which the `!!!
# warning` below states. The demonstration builds both operators on a form with a one-axis
# grid-function coefficient `c`, edits `c` in place, and compares each operator's product
# with the matrix assembled from the edited form. The Kronecker operator warns when it
# reads the coefficient; the page silences that warning, and a hidden test checks that it is
# raised:

using Logging: with_logger, NullLogger

Wₛ = gridspace(graded_mesh(17))
c = Rₕ(Wₛ, x -> 1 + x[1])
snapshot_form() = form(Wₛ, Wₛ, (u, v) -> innerₕ(u, v) + inner₊(c * ∇ₕ(u), ∇ₕ(v)))

K_snapshot = with_logger(NullLogger()) do
    kronecker_operator(snapshot_form())
end
op_live = matrix_free_operator(snapshot_form())
xₛ = rand(ndofs(Wₛ))
Rₕ!(c, x -> 3 + x[1])
y_reference = assemble(snapshot_form()) * xₛ
rel_gap(y) = norm(y - y_reference) / norm(y_reference)
(kronecker_gap = rel_gap(K_snapshot * xₛ), matrix_free_gap = rel_gap(op_live * xₛ))

@test_logs (:warn, r"read once") kronecker_operator(snapshot_form()) #src
@test rel_gap(op_live * xₛ) <= 1e-12 #src
@test rel_gap(K_snapshot * xₛ) > 1e-2 #src

# !!! warning "Snapshot against live coefficient"
#     `kronecker_operator` reads a grid-function coefficient once, when the operator is built,
#     and copies it into its factors, so a later edit to the coefficient is not seen.
#     `matrix_free_operator` reads it live, at every product. The demonstration above is
#     the difference: after `Rₕ!` the matrix-free product matches the assembled one, and
#     the Kronecker product still applies the old coefficient. For a coefficient that
#     changes, use a `Ref` scalar with the Kronecker operator, which stays live, or the
#     matrix-free operator, or rebuild the Kronecker operator after each edit.

# ## Where to go next
#
#   - [Memory scaling](memory_scaling.jl) builds the Kronecker operator that this page
#     compares against, and the fast-diagonalisation solve that beats both on a separable form.
#   - The solvers tutorial's [moved sections](../tutorials/solvers.sections.md) show the
#     preconditioners that work with an operator, and
#     [Solvers by problem](../tutorials/solvers_by_problem.md) says when to use them.
#   - The [backend tutorial](../tutorials/backend.md#Choose-a-policy) explains the serial and
#     threaded policies that the product runs under and how to choose one.
println() #src
