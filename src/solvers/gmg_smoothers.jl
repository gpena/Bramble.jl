# gmg_smoothers.jl: the smoothers of geometric multigrid (gpena/Bramble.jl#329). Each one
# updates an iterate `x` towards `A x = b` in place through products with a
# `MatrixFreeOperator` and the Jacobi diagonal (`jacobi_preconditioner`), so no level's
# matrix is ever built: damped Jacobi, the Chebyshev recurrence of `chebyshev.jl` from a
# nonzero guess, and red-black Gauss-Seidel. Jacobi and Chebyshev also take the operator of
# a form on ghost spaces, whose reduced diagonal `jacobi_preconditioner` reads off one walk.
#
# Red-black Gauss-Seidel is two masked Jacobi updates per sweep: `A x` on one colour's rows
# (`_mf_colour_mul!`), then an update of that colour's points only. Against a sweep that
# runs the colour product and then a separate serial update, `smooth!` takes 0.89 (2D) and
# 0.95 (3D) of the time serially and 0.70 and 0.84 on two threads when the form has cached
# geometry, where the update runs inside the product. A form with live weights cannot take
# that update: its serial sweep is the old one (1.00), and on two threads the banded update
# gives 0.94 (2D) and 0.98 (3D) (#875). A row cannot be read off the walk, which
# scatters each stencil entry to its row, so a lexicographic Gauss-Seidel is not available
# matrix-free; the masked update is exact Gauss-Seidel in the red-then-black ordering when no
# entry of `A` couples two distinct points of one colour, which the constructor checks on the
# form's stencil offsets. `smooth!(s, x, b; reverse = true)` runs black then red, the adjoint
# sweep a symmetric multigrid cycle post-smooths with.

"""
    AbstractSmoother{T}

A multigrid smoother for the matrix `A` of a [`BilinearForm`](@ref): [`smooth!`](@ref)`(s, x,
b)` moves the iterate `x` towards the solution of `A x = b` in place, damping the
high-frequency part of its error. A subtype stores its operator, the Jacobi diagonal and its
work vectors, so `smooth!` allocates nothing on a serial policy (a real smoother's first
call on complex or `Dual` vectors aside, see [`smooth!`](@ref)), and one smoother must not
be used from two tasks at once.

All three smoothers are point smoothers: each unknown is updated from its own equation. They
damp the high frequencies of an isotropic problem, but where cells are stretched the error
that oscillates only along the long side of a cell is smooth for them and oscillatory for the
coarse grid, and neither removes it. With one application before and after an exact Galerkin
coarse correction, on mass plus variable diffusion, the two-grid contraction factors quoted
for each smoother (uniform meshes) rose to 0.74–0.93 on a 2D mesh of 33² graded 7.4-fold
along each axis (cell aspect ratio 6.9), and to 0.68–0.995 on the random non-uniform
meshes of `mesh(…, false)` (2D 33², 3D 9³, six seeds), tracking the largest cell aspect
ratio: 0.69 at 36, 0.995 at 27400. This held for every smoother and degree; in 1D, where no
cell is stretched, they did not change.

# Type parameters
- `T`: The element type of `A`.

See also: [`JacobiSmoother`](@ref), [`ChebyshevSmoother`](@ref),
[`RedBlackGaussSeidel`](@ref), [`smooth!`](@ref).
"""
abstract type AbstractSmoother{T} end

Base.eltype(::Type{<:AbstractSmoother{T}}) where {T} = T
Base.size(s::AbstractSmoother) = size(s.op)
Base.size(s::AbstractSmoother, d::Integer) = d <= 2 ? size(s)[d] : 1

"""
    JacobiSmoother{T, Op, V <: AbstractVector{T}, R <: Real} <: AbstractSmoother{T}

Damped Jacobi: one sweep of [`smooth!`](@ref) sets `x ← x + ω D⁻¹ (b - A x)`, with `D` the
diagonal of `A`. A sweep costs one product with `A` and allocates nothing (a real `A`'s
first call on complex or `Dual` vectors aside, see [`smooth!`](@ref)): the residual vector
is stored in the smoother, so one smoother must not be used from two tasks at once.
`A` is SPD or complex Hermitian positive definite, and `ω` is real. Build one with
[`jacobi_smoother`](@ref).

# Type parameters
- `T`: The element type of `A`.
- `Op`: The operator type, a [`MatrixFreeOperator`](@ref) or a ghost-space operator.
- `V`: The vector type of the reciprocal diagonal and the residual.
- `R`: The type of the damping weight `ω`, `real(T)`.

See also: [`jacobi_smoother`](@ref), [`AbstractSmoother`](@ref).
"""
struct JacobiSmoother{T, Op, V <: AbstractVector{T}, R <: Real} <: AbstractSmoother{T}
    op::Op
    inv_diagonal::V
    ω::R
    sweeps::Int
    r::V
    "the scratch of a complex or `Dual` call, by element type (`_run_by_parts!`)."
    parts::Dict{Type, Any}
end

"""
    ChebyshevSmoother{T, Op, V <: AbstractVector{T}, R <: Real} <: AbstractSmoother{T}

Chebyshev smoothing: [`smooth!`](@ref) runs `degree` steps of Jacobi-scaled Chebyshev
iteration from the iterate passed in, on the interval ``[λ_{\\max} / 4, λ_{\\max}]`` of the
spectrum of `D⁻¹A` (the recurrence of [`ChebyshevPreconditioner`](@ref)). The error
`x - A⁻¹ b` is multiplied by ``T_k((θ - D⁻¹A) / δ) / T_k(θ / δ)``, with ``θ = 5 λ_{\\max} /
8``, ``δ = 3 λ_{\\max} / 8`` and ``k`` the degree, whose modulus on the interval is at most
``1 / T_k(5 / 3)``. An application costs `degree` products with `A` and allocates nothing
(a real `A`'s first call on complex or `Dual` vectors aside, see [`smooth!`](@ref)): the
two work vectors are stored in the smoother, so one smoother must not be used from two tasks
at once. `A` is SPD or complex Hermitian positive definite, and the interval ends are real.
Build one with [`chebyshev_smoother`](@ref).

# Type parameters
- `T`: The element type of `A`.
- `Op`: The operator type, a [`MatrixFreeOperator`](@ref) or a ghost-space operator.
- `V`: The vector type of the reciprocal diagonal and the work vectors.
- `R`: The type of the interval ends `λmin` and `λmax`, `real(T)`.

See also: [`chebyshev_smoother`](@ref), [`AbstractSmoother`](@ref).
"""
struct ChebyshevSmoother{T, Op, V <: AbstractVector{T}, R <: Real} <: AbstractSmoother{T}
    op::Op
    inv_diagonal::V
    λmin::R
    λmax::R
    degree::Int
    r::V
    d::V
    "the scratch of a complex or `Dual` call, by element type (`_run_by_parts!`)."
    parts::Dict{Type, Any}
end

"""
    RedBlackGaussSeidel{T, Op, V <: AbstractVector{T}, D} <: AbstractSmoother{T}

Red-black Gauss-Seidel on a scalar grid space: the grid points are coloured by the parity of
the sum of their (zero-based) indices, red when it is even, so the first point is red. One
sweep of [`smooth!`](@ref) updates the red points, then the black ones, each by
`x[i] ← x[i] + (b - A x)[i] / A[i, i]` with the residual of the current iterate. As no entry
of `A` couples two distinct points of one colour (checked by
[`red_black_gauss_seidel`](@ref)), each half-sweep is exact Gauss-Seidel on its colour, and
a sweep equals forward Gauss-Seidel in the red-then-black ordering. Each half-sweep forms
`A x` on its colour's rows only. Against a sweep that forms that product and then updates in
a separate serial pass, on graded 449² and 57³ meshes, a sweep on a form with cached geometry
takes 0.89 (2D) and 0.95 (3D) of the time serially and 0.70 and 0.84 on two threads, since
the update runs inside the product. A form with live weights, such as one with a coefficient
function, cannot take it. Serially its sweep is the old one (1.00), and on two threads the
banded update gives 0.94 (2D) and 0.98 (3D). So a V-cycle (2D 449², four levels, two sweeps
before and after, live weights) is no faster, at 1.01 of the old time serially and 1.00 on two
threads, smoothing being about 3.1 of its 8.7 ms threaded. A sweep allocates nothing (a real
`A`'s first call on complex or `Dual` vectors aside, see [`smooth!`](@ref)). The product
vector is stored in the smoother, so one smoother must not be used from two tasks at once.
`smooth!(s, x, b; reverse = true)`
updates the black points first, and that sweep is backward Gauss-Seidel in the red-then-black
ordering, the adjoint of the forward one, and is what a symmetric multigrid cycle
post-smooths with. The two-grid factors quoted below are for red then black on both sides.

# Type parameters
- `T`: The element type of `A`.
- `Op`: The operator type, a [`MatrixFreeOperator`](@ref).
- `V`: The vector type of the reciprocal diagonal and the product `A x`.
- `D`: The dimension of the grid.

See also: [`red_black_gauss_seidel`](@ref), [`AbstractSmoother`](@ref).
"""
struct RedBlackGaussSeidel{T, Op, V <: AbstractVector{T}, D} <: AbstractSmoother{T}
    op::Op
    inv_diagonal::V
    dims::NTuple{D, Int}
    sweeps::Int
    r::V
    sink::Int
    "the scratch of a complex or `Dual` call, by element type (`_run_by_parts!`)."
    parts::Dict{Type, Any}
end

# --- Construction ------------------------------------------------------------------- #

"""
    jacobi_smoother(a::BilinearForm; dirichlet = nothing, dirichlet_components = nothing, policy = execution_policy(trial_space(a)), ω = nothing, sweeps = 1) -> JacobiSmoother
    jacobi_smoother(a::Bramble.GhostBilinearForm; dirichlet = nothing, dirichlet_components = nothing, policy = execution_policy(Bramble.padded_space(a.trial_space)), ω = nothing, sweeps = 1) -> JacobiSmoother
    jacobi_smoother(op::MatrixFreeOperator; ω = nothing, sweeps = 1) -> JacobiSmoother
    jacobi_smoother(op::Bramble.GhostMatrixFreeOperator; ω = nothing, sweeps = 1) -> JacobiSmoother

The damped Jacobi smoother of `A = assemble(a; dirichlet, dirichlet_components)`, or of the
matrix `op` stands for: each sweep sets `x ← x + ω D⁻¹ (b - A x)`, with `D = diag(A)` read
off one stencil walk as by [`jacobi_preconditioner`](@ref). Construction allocates two
vectors of length `ndofs` and no product with `A`, so it is cheap enough to build once per
multigrid level. A Dirichlet row of `A` is the identity row, so a sweep moves `x[i]` a
fraction `ω` of the way to `b[i]` there. For a complex Hermitian `A`, `ω` is still real.

For a diagonally dominant form, such as second-order diffusion plus mass, the spectrum of
`D⁻¹A` lies in `(0, 2]`, and a sweep multiplies an eigencomponent of the error by `1 - ωλ`.
In `d` dimensions the components a grid coarsened by 2 cannot represent have `λ` in about
`[1/d, 2]` (the 3-, 5- and 7-point Laplacians), and the default `ω = 2d / (2d + 1)` (`2/3`,
`4/5`, `6/7`) is the weight that minimises `|1 - ωλ|` over that band. With one sweep before
and after an exact Galerkin coarse correction, on mass plus variable diffusion, it gave
two-grid contraction factors 0.36 (2D, 33²) and 0.51 (3D, 9³), against 0.44 and 0.56 for
`ω = 2/3`; in 1D the two are the same weight (0.11 on 65 points, uniform, graded or
random). Mesh non-uniformity with large cell aspect ratios slows every point smoother (see
[`AbstractSmoother`](@ref)).

# Arguments
- `a`: A square bilinear form ([`ndofs`](@ref) of trial and test space equal), on scalar,
  composite or ghost spaces; on ghost spaces `policy` defaults to the padded space's.
- `op`: A square [`MatrixFreeOperator`](@ref), or the operator `matrix_free_operator`
  returns for a form on ghost spaces, whose diagonal is that of the reduced matrix
  `assemble(a)`; its Dirichlet rows are kept.

# Keywords
- `dirichlet`, `dirichlet_components`, `policy`: As in [`matrix_free_operator`](@ref).
- `ω`: The damping weight, taken as a `real(T)` for `A` of element type `T` (default:
  `nothing`, for `2d / (2d + 1)` with `d` the dimension of the test space).
- `sweeps`: The number of sweeps per [`smooth!`](@ref) (default: `1`, so that a multigrid
  cycle's pre- and post-smoothing counts are sweep counts).

# Returns
- [`JacobiSmoother`](@ref).

# Throws
- `ArgumentError`: `sweeps < 1`, or `ω` not finite and positive.
- `ArgumentError`: `policy` is a [`GpuPolicy`](@ref); device execution is tracked on
  [milestone 38](https://github.com/gpena/Bramble.jl/milestone/38).
- `ArgumentError`: `dirichlet_components` names a leaf the test space does not have.
- `DimensionMismatch`: `A` is not square.

# Examples
In 1D the default weight is `2/3`.
```jldoctest
using Bramble, LinearAlgebra
Wₕ = gridspace(mesh(domain(interval(0.0, 1.0)), 11, false))
a = form(Wₕ, Wₕ, (u, v) -> innerₕ(u, v) + inner₊(∇ₕ(u), ∇ₕ(v)))
A = assemble(a)
x, b = rand(ndofs(Wₕ)), rand(ndofs(Wₕ))
x₀ = copy(x)
smooth!(jacobi_smoother(a), x, b) ≈ x₀ .+ (2 / 3) .* (b .- A * x₀) ./ diag(A)

# output
true
```

See also: [`JacobiSmoother`](@ref), [`smooth!`](@ref), [`chebyshev_smoother`](@ref),
[`red_black_gauss_seidel`](@ref).
"""
function jacobi_smoother(
        a::_AnyBilinearForm; dirichlet = nothing,
        dirichlet_components = nothing, policy = _default_policy(a), ω = nothing,
        sweeps::Integer = 1
)
    op = matrix_free_operator(
        a; dirichlet = dirichlet, dirichlet_components = dirichlet_components, policy = policy
    )
    return jacobi_smoother(op; ω = ω, sweeps = sweeps)
end

function jacobi_smoother(
        op::_AnyMatrixFreeOperator{T}; ω = nothing, sweeps::Integer = 1
) where {T}
    _check_sweeps(:jacobi_smoother, sweeps)
    D = _smoother_dim(op)
    R = real(T)
    w = ω === nothing ? R(2D // (2D + 1)) : R(ω)
    (isfinite(w) && w > 0) ||
        throw(ArgumentError("jacobi_smoother needs a finite ω > 0, got $ω"))
    J = jacobi_preconditioner(op)
    d = J.inv_diagonal
    return JacobiSmoother{T, typeof(op), typeof(d), R}(
        op, d, w, Int(sweeps), similar(d), Dict{Type, Any}())
end

"""
    chebyshev_smoother(a::BilinearForm; dirichlet = nothing, dirichlet_components = nothing, policy = execution_policy(trial_space(a)), degree = 2, λmax = nothing) -> ChebyshevSmoother
    chebyshev_smoother(a::Bramble.GhostBilinearForm; dirichlet = nothing, dirichlet_components = nothing, policy = execution_policy(Bramble.padded_space(a.trial_space)), degree = 2, λmax = nothing) -> ChebyshevSmoother
    chebyshev_smoother(op::MatrixFreeOperator; degree = 2, λmax = nothing) -> ChebyshevSmoother
    chebyshev_smoother(op::Bramble.GhostMatrixFreeOperator; degree = 2, λmax = nothing) -> ChebyshevSmoother

The Chebyshev smoother of `A = assemble(a; dirichlet, dirichlet_components)`, or of the
matrix `op` stands for: [`smooth!`](@ref) runs `degree` steps of the Jacobi-scaled
Chebyshev recurrence of [`chebyshev_preconditioner`](@ref) from the iterate passed in, on
the interval `[λmax / 4, λmax]` of the spectrum of `D⁻¹A`, `D = diag(A)`. The interval is the
upper part of the spectrum a coarser level cannot represent, so the smoother damps all of it
and leaves the rest to the coarse correction. `A` must be SPD, or complex Hermitian positive
definite, with every eigenvalue of `D⁻¹A` at most `λmax`; one above the interval is
amplified.

Each step damps the upper spectrum by more than a Jacobi sweep does for the same product: on
the interval the error contracts by at most `1 / T_k(5/3)` in `k` products, 0.22 at degree 2.
With one application before and after an exact Galerkin coarse correction, on mass plus
variable diffusion on uniform meshes, degree 2 gave two-grid contraction factors 0.046 (1D,
65 points), 0.087 (2D, 33²) and 0.18 (3D, 9³) for four products with `A` per cycle, against
0.062, 0.20 and 0.33 for two sweeps of Jacobi with `ω = 2/3` at the same cost; degree 3 gave
0.031, 0.062 and 0.087 for six. Per product, degree 2 is the fastest or tied in every
dimension, and on a graded 2D mesh too (0.82, against 0.74 at degree 3), so it is the
default.

Construction allocates four vectors of length `ndofs` and, when `λmax` is not given, runs
[`max_eigenvalue_estimate`](@ref)'s 10 products with `A` and allocates its four vectors
(twice the products and two vectors on an operator with Dirichlet rows).

# Arguments
- `a`: A square bilinear form ([`ndofs`](@ref) of trial and test space equal), on scalar,
  composite or ghost spaces, whose matrix is SPD, or complex Hermitian positive definite;
  on ghost spaces `policy` defaults to the padded space's.
- `op`: A square [`MatrixFreeOperator`](@ref), or the operator `matrix_free_operator`
  returns for a form on ghost spaces, whose diagonal is that of the reduced matrix
  `assemble(a)`; its Dirichlet rows are kept.

# Keywords
- `dirichlet`, `dirichlet_components`, `policy`: As in [`matrix_free_operator`](@ref).
- `degree`: The number of Chebyshev steps, and of products with `A`, per
  [`smooth!`](@ref) (default: `2`).
- `λmax`: The top of the interval, an upper bound for the spectrum of `D⁻¹A`, used as given
  as a `real(T)`, `T` the element type of `A` (default: `nothing`, for
  [`max_eigenvalue_estimate`](@ref)`(op; preconditioner = J)` with `J` the Jacobi
  preconditioner of `op`).

# Returns
- [`ChebyshevSmoother`](@ref).

# Throws
- `ArgumentError`: `degree < 1`, or `λmax` (given or estimated) not finite and positive.
- `ArgumentError`: `policy` is a [`GpuPolicy`](@ref); device execution is tracked on
  [milestone 38](https://github.com/gpena/Bramble.jl/milestone/38).
- `ArgumentError`: `dirichlet_components` names a leaf the test space does not have.
- `DimensionMismatch`: `A` is not square.

# Examples
At degree 1 the smoother is damped Jacobi with `ω = 1 / θ = 8 / (5 λmax)`.
```jldoctest
using Bramble
Wₕ = gridspace(mesh(domain(interval(0.0, 1.0)), 11, false))
a = form(Wₕ, Wₕ, (u, v) -> innerₕ(u, v) + inner₊(∇ₕ(u), ∇ₕ(v)))
x, b = rand(ndofs(Wₕ)), rand(ndofs(Wₕ))
y = copy(x)
smooth!(chebyshev_smoother(a; degree = 1, λmax = 2.0), x, b) ≈ smooth!(jacobi_smoother(a; ω = 0.8), y, b)

# output
true
```

See also: [`ChebyshevSmoother`](@ref), [`smooth!`](@ref), [`chebyshev_preconditioner`](@ref).
"""
function chebyshev_smoother(
        a::_AnyBilinearForm; dirichlet = nothing,
        dirichlet_components = nothing, policy = _default_policy(a), degree::Integer = 2,
        λmax = nothing
)
    op = matrix_free_operator(
        a; dirichlet = dirichlet, dirichlet_components = dirichlet_components, policy = policy
    )
    return chebyshev_smoother(op; degree = degree, λmax = λmax)
end

function chebyshev_smoother(
        op::_AnyMatrixFreeOperator{T}; degree::Integer = 2, λmax = nothing
) where {T}
    degree >= 1 || throw(ArgumentError("chebyshev_smoother needs degree >= 1, got $degree"))
    J, λ = _chebyshev_lambda_max(op, λmax, "chebyshev_smoother")
    d = J.inv_diagonal
    return ChebyshevSmoother{T, typeof(op), typeof(d), real(T)}(
        op, d, λ / 4, λ, Int(degree), similar(d), similar(d), Dict{Type, Any}()
    )
end

"""
    red_black_gauss_seidel(a::BilinearForm; dirichlet = nothing, policy = execution_policy(trial_space(a)), sweeps = 1) -> RedBlackGaussSeidel
    red_black_gauss_seidel(a::Bramble.GhostBilinearForm; dirichlet = nothing, policy = execution_policy(Bramble.padded_space(a.trial_space)), sweeps = 1) -> RedBlackGaussSeidel
    red_black_gauss_seidel(op::MatrixFreeOperator; sweeps = 1) -> RedBlackGaussSeidel
    red_black_gauss_seidel(op::Bramble.GhostMatrixFreeOperator; sweeps = 1)

The red-black Gauss-Seidel smoother of `A = assemble(a; dirichlet)`, or of the matrix `op`
stands for (see [`RedBlackGaussSeidel`](@ref)): each sweep updates the points whose
zero-based indices sum to an even number, then the rest, by a masked Jacobi step with the
current residual, which is exact Gauss-Seidel on each colour because no entry of `A` couples
two distinct points of one colour. That holds for the 3-, 5- and 7-point forms of
second-order diffusion and for mass terms; a form with a mixed difference such as
`D₋ᵧ(D₋ₓ(u))` (a 9-point box) couples diagonal neighbours, which share a colour, and is
refused. The check reads the offsets of every term's trial and test sides
(`stencil_offsets`) and ignores collapsed axes (one point), where no entry lands off
the axis. A Dirichlet row of `A` is the identity row, so a sweep sets `x[i] = b[i]` there.

Construction allocates two vectors of length `ndofs` and the small offset lists, and no
product with `A`, so it is cheap enough to build once per multigrid level. Red-black is
defined on one grid: a composite space, whose leaves couple at a shared point, is refused.
With one sweep before and after an exact Galerkin coarse correction, on mass plus variable
diffusion on uniform meshes, it gave two-grid contraction factors 0.002 (1D, 65 points),
0.063 (2D, 33²) and 0.18 (3D, 9³) for four products with `A` per cycle, close to degree-2
[`chebyshev_smoother`](@ref) at the same cost. The default `sweeps = 1` makes a multigrid
cycle's pre- and post-smoothing counts sweep counts.

# Arguments
- `a`: A square bilinear form on a scalar grid space, with the same mesh for trial and test
  space and no interpolation (`πₕ`). A form on ghost spaces is refused, as its operator is.
- `op`: A [`MatrixFreeOperator`](@ref) of such a form; its Dirichlet rows are kept. The
  operator of a form on ghost spaces has a method of its own, which only throws.

# Keywords
- `dirichlet`, `policy`: As in [`matrix_free_operator`](@ref).
- `sweeps`: The number of red-then-black sweeps per [`smooth!`](@ref) (default: `1`).

# Returns
- [`RedBlackGaussSeidel`](@ref).

# Throws
- `ArgumentError`: `sweeps < 1`.
- `ArgumentError`: the form couples two distinct points of one colour, is on a composite
  space, has an interpolation, or its trial and test meshes differ in shape.
- `ArgumentError`: `a` is a form on ghost spaces, or `op` its operator, whose closure
  couples a facet node to nodes of its own colour; use [`jacobi_smoother`](@ref) or
  [`chebyshev_smoother`](@ref).
- `ArgumentError`: `policy` is a [`GpuPolicy`](@ref); device execution is tracked on
  [milestone 38](https://github.com/gpena/Bramble.jl/milestone/38).
- `DimensionMismatch`: `A` is not square.

# Examples
After a sweep the residual vanishes at the black points, whose equations the black half has
just solved exactly.
```jldoctest
using Bramble, Random
Random.seed!(1)
Wₕ = gridspace(mesh(domain(interval(0.0, 1.0)), 11, false))
a = form(Wₕ, Wₕ, (u, v) -> innerₕ(u, v) + inner₊(∇ₕ(u), ∇ₕ(v)))
x, b = rand(ndofs(Wₕ)), rand(ndofs(Wₕ))
smooth!(red_black_gauss_seidel(a), x, b)
maximum(abs, (b - assemble(a) * x)[2:2:end]) < 1e-12

# output
true
```

See also: [`RedBlackGaussSeidel`](@ref), [`smooth!`](@ref), [`jacobi_smoother`](@ref).
"""
function red_black_gauss_seidel(
        a::_AnyBilinearForm; dirichlet = nothing,
        policy = _default_policy(a), sweeps::Integer = 1
)
    op = matrix_free_operator(a; dirichlet = dirichlet, policy = policy)
    return red_black_gauss_seidel(op; sweeps = sweeps)
end

function red_black_gauss_seidel(op::MatrixFreeOperator{T}; sweeps::Integer = 1) where {T}
    _check_sweeps(:red_black_gauss_seidel, sweeps)
    a = op.form
    Wu, Wv = trial_space(a), test_space(a)
    (Wu isa ScalarGridSpace && Wv isa ScalarGridSpace) || throw(
        ArgumentError(
        "red_black_gauss_seidel needs a form on scalar grid spaces: the leaves of a " *
        "composite space couple at a shared point, which has one colour",
    ),
    )
    dims = npoints(mesh(Wv), Tuple)
    dims == npoints(mesh(Wu), Tuple) || throw(
        ArgumentError(
        "red_black_gauss_seidel needs trial and test meshes of one shape, got " *
        "$(npoints(mesh(Wu), Tuple)) and $dims",
    ),
    )
    foreach(t -> _rb_check_term(t, dims), _summands(a.ast))
    J = jacobi_preconditioner(op)
    d = J.inv_diagonal
    return RedBlackGaussSeidel{T, typeof(op), typeof(d), length(dims)}(
        op, d, dims, Int(sweeps), similar(d), _rb_sink_unit(op), Dict{Type, Any}()
    )
end

# The unit whose rows a half-sweep updates in place (`_mf_colour_update!`): the last, when it
# is a single term of the last summand's type whose weights the cached geometry answers, so
# that no shell adds into its rows after the gather; `0` otherwise, and under a threaded
# policy whose fused sweep cannot take the update (`_rb_plan_takes_sink`).
function _rb_sink_unit(op::MatrixFreeOperator)
    _rb_may_sink(typeof(op)) || return 0
    a = op.form
    _rb_plan_takes_sink(op.plan, a) || return 0
    L = typeof(last(_summands(a.ast)))
    n, ok = Ref(0), Ref(false)
    _foreach_unit(trial_space(a), test_space(a), a.ast) do term, sp, _, _, _, _, half
        n[] += 1
        ok[] = half == -1 && term isa L && _mf_gathers(term) && _mf_whole(op.geom, term, sp)
    end
    return ok[] ? n[] : 0
end

# Whether the fused sweep's bands can carry the sink: a plan for this very form, with no unit
# walked serially after the bands (`interp`), whose rows the bands would not have finished.
_rb_plan_takes_sink(::Nothing, _) = true
_rb_plan_takes_sink(plan::_MFFusedPlan, a) = _mf_plan_for(plan, a) && !plan.interp

# Whether an operator of this type can have an updating unit, from its type alone: serial
# or with a fused sweep's plan (`_MFFusedPlan`), with cached geometry, and the last summand a
# `_MFSeparableTerm` (the only term the cached geometry answers). A `false` folds
# `_rb_half_sweep!` to the colour product at compile time, so that a smoother on live
# weights never compiles `_mf_colour_update!`.
_rb_may_sink(::Type) = false
function _rb_may_sink(::Type{O}) where {O <: MatrixFreeOperator}
    EP, G, PL = fieldtype(O, :policy), fieldtype(O, :geom), fieldtype(O, :plan)
    AST = fieldtype(fieldtype(O, :form), :ast)
    return (EP <: CpuSerial || PL <: _MFFusedPlan) && G <: _MFGeometry &&
           _rb_last_summand(AST) <: _MFSeparableTerm
end

# The type of `last(_summands(op))` for an `op` of type `T`.
_rb_last_summand(::Type{<:OperatorAdd{D, <:Any, R}}) where {D, R} = _rb_last_summand(R)
_rb_last_summand(::Type{T}) where {T} = T

# The dimension of the operator's test space, for the default Jacobi weight.
@inline _smoother_dim(op::MatrixFreeOperator) = dim(test_space(op.form))
@inline _smoother_dim(op::GhostMatrixFreeOperator) = dim(op.test_space)

@inline function _check_sweeps(fname, sweeps)
    sweeps >= 1 || throw(ArgumentError("$fname needs sweeps >= 1, got $sweeps"))
    return nothing
end

# A term of the form, `⟨L u, M v⟩` possibly scaled: at a point `I` its entries sit at rows
# `I + m` and columns `I + l`, `m` and `l` in the offsets of `M` and `L`, so it couples
# points `l - m` apart. An offset along a collapsed axis never lands, and is dropped.
function _rb_check_term(t, dims::NTuple{D, Int}) where {D}
    p = _bare_product(t)
    p isa BilinearProduct || _throw_rb_term(p)
    (_has_test_interp(p) || _has_trial_interp(p)) && throw(
        ArgumentError(
        "red_black_gauss_seidel does not take a form with an interpolation (πₕ): its " *
        "entries have no grid offset to colour",
    ),
    )
    for l in stencil_offsets(p.left_op), m in stencil_offsets(p.right_op)

        o = ntuple(k -> l[k] - m[k], Val(D))
        # an offset reaching past the mesh on some axis never lands, collapsed axes included
        any(k -> abs(o[k]) >= dims[k], 1:D) && continue
        (iseven(sum(o)) && any(!iszero, o)) && _throw_rb_coupling(o)
    end
    return nothing
end

@noinline function _throw_rb_term(p)
    throw(ArgumentError("red_black_gauss_seidel cannot read the offsets of a $(nameof(typeof(p))) term"))
end

@noinline function _throw_rb_coupling(o)
    throw(
        ArgumentError(
        "red_black_gauss_seidel needs a form that couples no two points of one colour, but " *
        "a term couples points $o apart (a mixed difference, say, makes a 9-point box): " *
        "use jacobi_smoother or chebyshev_smoother",
    ),
    )
end

# --- Application -------------------------------------------------------------------- #

"""
    smooth!(s::AbstractSmoother, x, b) -> x
    smooth!(s::RedBlackGaussSeidel, x, b; reverse::Bool = false) -> x

Apply the smoother `s` to the iterate `x` for `A x = b`, in place: the sweeps of a
[`JacobiSmoother`](@ref) or [`RedBlackGaussSeidel`](@ref), the Chebyshev steps of a
[`ChebyshevSmoother`](@ref). Allocates nothing on a [`CpuSerial`](@ref) policy; on a threaded
one, only its task launches: each product with `A`, and a red-black sweep's banded update
on a form with live weights. The work vectors live in `s`, so one smoother must not be used
from two tasks at once.

The Jacobi and Chebyshev error propagators are polynomials in `D⁻¹A`, self-adjoint in the
`A` inner product. A red-black sweep is forward Gauss-Seidel in the red-then-black ordering,
and `reverse = true` runs each sweep black then red, its adjoint (backward Gauss-Seidel in
the same ordering).

A real smoother applied to a complex `x` or `b` smooths the real and imaginary parts of both
separately and writes the two results back into `x`, which must be complex. A
`ForwardDiff.Dual` `x`, `b` or both on a real smoother are swept by parts: a sweep is affine
in the pair `(x, b)`, so the value and each partial of the pair are swept apart and combined.
A complex `Dual` is split into real and imaginary parts first. The first such call for an
element type allocates the vectors the parts are copied to, which `s` then keeps, so later
ones allocate no more than a real call.

# Arguments
- `s`: The smoother.
- `x`: The iterate, overwritten: a vector of length `ndofs`, or a [`VectorElement`](@ref).
- `b`: The right-hand side, not modified: a vector of length `ndofs`, or a
  [`VectorElement`](@ref). It must not alias `x`.

# Keywords
- `reverse`: Red-black only: update the black points before the red ones in every sweep
  (default: `false`).

# Returns
- `x`, the smoothed iterate.

# Throws
- `DimensionMismatch`: `x` or `b` has the wrong length.
- `ArgumentError`: `x` or `b` is not 1-based, or the two may alias.
- `ArgumentError`: `b` is complex or a `ForwardDiff.Dual` vector, `s` is real, and the
  element type of `x` cannot hold the result, a `Float64` one say.

# Examples
One damped Jacobi sweep with `ω = 1/2` on the 1D Laplacian with its highest-frequency error
`(-1)^i`: away from the ends `D⁻¹A` doubles it, so the sweep removes it there exactly.
```jldoctest
using Bramble
Wₕ = gridspace(mesh(domain(interval(0.0, 1.0)), 11, true))
a = form(Wₕ, Wₕ, (u, v) -> inner₊(∇ₕ(u), ∇ₕ(v)))
x = [(-1.0)^i for i in 1:11]
smooth!(jacobi_smoother(a; ω = 0.5), x, zeros(11))
maximum(abs, x[2:10]) < 1e-12

# output
true
```

See also: [`AbstractSmoother`](@ref), [`jacobi_smoother`](@ref), [`chebyshev_smoother`](@ref),
[`red_black_gauss_seidel`](@ref).
"""
function smooth! end

function smooth!(s::JacobiSmoother, x::AbstractVector, b::AbstractVector)
    return _smooth!(_jacobi_sweeps!, s, x, b)
end

function _jacobi_sweeps!(s::JacobiSmoother, xd, bd)
    op, dinv, r, ω = s.op, s.inv_diagonal, s.r, s.ω
    for _ in 1:(s.sweeps)
        _residual!(r, op, xd, bd)
        xd .+= ω .* dinv .* r
    end
    return xd
end

function smooth!(s::ChebyshevSmoother, x::AbstractVector, b::AbstractVector)
    return _smooth!(_chebyshev_sweep!, s, x, b)
end

function _chebyshev_sweep!(s::ChebyshevSmoother, xd, bd)
    return _chebyshev!(xd, s.op, bd, s.inv_diagonal, s.r, s.d, s.λmin, s.λmax, s.degree, false)
end

function smooth!(
        s::RedBlackGaussSeidel, x::AbstractVector, b::AbstractVector; reverse::Bool = false
)
    return _smooth!(_rb_sweeps!, s, x, b, reverse)
end

function _rb_sweeps!(s::RedBlackGaussSeidel, xd, bd, reverse::Bool)
    op = s.op
    order = reverse ? (1, 0) : (0, 1)
    for _ in 1:(s.sweeps), colour in order

        _rb_half_sweep!(op.policy, s, xd, bd, colour)
    end
    return xd
end

# One colour: with an updating unit (`s.sink`), the product with the update written into
# that unit's rows (`_mf_colour_update!`), then the Dirichlet rows; otherwise its product
# then `_rb_update!`, in bands under a threaded policy (`_rb_update_pass!`).
@inline function _rb_half_sweep!(policy, s::RedBlackGaussSeidel, xd, bd, colour::Int)
    op, dinv, r = s.op, s.inv_diagonal, s.r
    if _rb_may_sink(typeof(op)) && s.sink != 0
        _mf_colour_update!(r, op, xd, bd, dinv, colour, s.sink)
        _rb_identity_update!(xd, dinv, bd, r, _mf_mask(op), s.dims, colour)
    else
        _mf_colour_mul!(r, op, xd, colour)
        _rb_update_pass!(policy, xd, dinv, bd, r, s.dims, colour)
    end
    return nothing
end

# `_rb_update!`, serially or, under a threaded policy, in `_run_bands!`'s bands of the last
# axis. The rows of a colour read only their own `r`, `b` and `x`, so the bands are
# independent and each row takes the serial step.
@inline _rb_update_pass!(_, xd, dinv, bd, r, dims::Tuple, colour::Int) = _rb_update!(
    xd, dinv, bd, r, dims, colour)
@inline function _rb_update_pass!(p::Union{CpuThreaded, CpuThreadTeams, CpuPolyester}, xd,
        dinv, bd, r, dims::NTuple{D, Int}, colour::Int) where {D}
    D == 1 && return _rb_update!(xd, dinv, bd, r, dims, colour)
    _run_bands!(p, _rb_update_band!, xd, dinv, bd, r, dims, colour)
    return nothing
end

# Band `b` of `nbands` of `_rb_update!`: the lines whose last index lies in the band's
# slices.
@inline function _rb_update_band!(xd, dinv, bd, r, dims::NTuple{D, Int}, colour::Int,
        nbands::Int, b::Int) where {D}
    n₁ = dims[1]
    rest = Base.tail(dims)
    lin = LinearIndices(rest)
    cut = _band_range(1:last(rest), nbands, b)
    @inbounds for J in CartesianIndices((map(Base.OneTo, Base.front(rest))..., cut))
        base = n₁ * (lin[J] - 1)
        first_i = _rb_first_row(1, J, colour)
        for i in first_i:2:n₁
            q = base + i
            xd[q] += dinv[q] * (bd[q] - r[q])
        end
    end
    return nothing
end

# The Dirichlet rows of `colour` after an in-place half-sweep: each the identity row's value
# `0 + x[i]` (`_mf_identity_rows!`), then `_rb_update!`'s step. The index sum is no `sum`:
# under a caller already inside a Base reduction, inference takes that for a recursion and
# leaves the loop uninferred, which boxed its closure once per colour (#1651).
@inline _rb_identity_update!(_, _, _, _, ::Nothing, _, ::Int) = nothing
function _rb_identity_update!(xd, dinv, bd, r, mask::BitVector, dims::NTuple{D, Int},
        colour::Int) where {D}
    ci = CartesianIndices(dims)
    _each_marked(mask, 0) do i
        if mod(+(-D, Tuple(@inbounds ci[i])...), 2) == colour
            @inbounds r[i] += true * xd[i]
            @inbounds xd[i] += dinv[i] * (bd[i] - r[i])
        end
    end
    return nothing
end

# `sweep!(s, xd, bd, extra...)` on the raw storage of `x` and `b`. A complex or `Dual` pair
# on a real smoother goes by parts (`_run_by_parts!`): a sweep is affine in the pair
# `(x, b)` with real coefficients.
@inline function _smooth!(sweep!::F, s::AbstractSmoother, x, b, extra...) where {F}
    xd, bd = _checked_data(:smooth!, s, x, b, true)
    _run_by_parts!((xr, br) -> sweep!(s, xr, br, extra...), eltype(s), "smooth!", xd, bd, s.parts)
    return x
end

@inline function _residual!(r, op, xd, bd)
    copyto!(r, bd)
    mul!(r, op, xd, -1, 1)
    return r
end

# `x[i] += (b[i] - (A x)[i]) / A[i, i]` at the points of `colour` (`0` red, `1` black), with
# `r` holding `A x` on those rows (`_mf_colour_mul!`): along the first axis every other
# point, starting where the parity of the zero-based index sum matches.
@inline function _rb_update!(xd, dinv, bd, r, dims::NTuple{D, Int}, colour::Int) where {D}
    n₁ = dims[1]
    rest = Base.tail(dims)
    lin = LinearIndices(rest)
    @inbounds for J in CartesianIndices(rest)
        base = n₁ * (lin[J] - 1)
        first_i = _rb_first_row(1, J, colour)
        for i in first_i:2:n₁
            q = base + i
            xd[q] += dinv[q] * (bd[q] - r[q])
        end
    end
    return nothing
end

# The length message of `_checked_data` on the iterate and right-hand side.
@noinline function _throw_checked_mismatch(_, s::AbstractSmoother, y, x)
    return _throw_dimmismatch(
        s, y, x, "cannot smooth an iterate of length", "against a right-hand side of length"
    )
end
