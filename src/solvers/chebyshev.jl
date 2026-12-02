# chebyshev.jl: Chebyshev polynomial preconditioning of a `MatrixFreeOperator`
# (gpena/Bramble.jl#327). The preconditioner applies a fixed polynomial in `D⁻¹A`, with `D` the
# Jacobi diagonal, through the three-term Chebyshev recurrence (`_chebyshev!`), so it needs only
# products with `A`; the top of its interval comes from power iteration on the same operator
# (`max_eigenvalue_estimate`). `_chebyshev!` also takes a nonzero initial guess, which is the
# smoother form multigrid reuses.
#
# The Jacobi scaling is what makes the polynomial pay on a non-uniform mesh: there the top of
# the spectrum of `A` is a few outliers from the smallest cells, which CG resolves in a few
# iterations anyway, and a polynomial on `[λmax / ratio, λmax]` of `A` leaves the bulk below
# the interval untouched. On the 1D check mesh (257 points) it took CG from 965 to 512
# iterations at degree 4, where the scaled polynomial takes it to 147; for a diagonally
# dominant form, such as second-order diffusion plus mass, `D⁻¹A` has its spectrum in `(0, 2]`
# whatever the cell sizes.
#
# A ghost-space form (#781) is preconditioned the same way through its own matrix-free
# operator (`GhostMatrixFreeOperator`), whose diagonal `jacobi_preconditioner` reads off the
# padded walk; `_AnyMatrixFreeOperator` is either operator.

const _AnyMatrixFreeOperator{T} = Union{MatrixFreeOperator{T}, GhostMatrixFreeOperator{T}}

"""
    ChebyshevPreconditioner{T, Op, V <: AbstractVector{T}, R <: Real} <: AbstractMatrixFreePreconditioner{T}

The Chebyshev preconditioner of an SPD, or complex Hermitian positive definite, operator `A`,
scaled by its diagonal `D`: `ldiv!(y, P, x)` sets `y = p(D⁻¹A) D⁻¹ x`, the result of
`degree` steps of Jacobi-preconditioned Chebyshev iteration for `A y = x` from `y = 0` on
the interval ``[λ_{\\min}, λ_{\\max}]``. The residual polynomial ``1 - λ p(λ)`` is the
scaled Chebyshev polynomial ``T_k((θ - λ) / δ) / T_k(θ / δ)``, with
``θ = (λ_{\\max} + λ_{\\min}) / 2``, ``δ = (λ_{\\max} - λ_{\\min}) / 2`` and ``k`` the
degree, whose modulus is below `1` on ``(0, λ_{\\max}]``. So `P⁻¹` is a fixed SPD (or
Hermitian positive definite) operator whenever the spectrum of `D⁻¹A` lies in
``(0, λ_{\\max}]``, and plain conjugate gradients stays valid with it. The interval ends are
of type `real(T)`, so they are real for a complex `A` too. Build one with
[`chebyshev_preconditioner`](@ref).

With Dirichlet rows `A` is not symmetric (only its rows are replaced), and neither is `P⁻¹`:
the Dirichlet part of `x` feeds the interior part of `y`. Conjugate gradients with `P` is then
valid only for a right-hand side and starting guess that vanish on the Dirichlet rows; for any
other it can report convergence on a wrong solution.

An application costs `degree - 1` products with `A` and allocates nothing: the two work
vectors are stored in `P`, so one `P` must not be applied from two tasks at once.

A real `P` applied to a complex `x` acts on its real and imaginary parts separately,
`P⁻¹ x = P⁻¹ re(x) + i P⁻¹ im(x)`, and that application allocates its real scratch vectors.

# Type parameters
- `T`: The element type of `A`.
- `Op`: The operator type, a [`MatrixFreeOperator`](@ref) or the operator
  [`matrix_free_operator`](@ref) returns for a ghost-space form.
- `V`: The vector type of the reciprocal diagonal and the work vectors.
- `R`: The type of the interval ends `λmin` and `λmax`, `real(T)`.

See also: [`chebyshev_preconditioner`](@ref), [`max_eigenvalue_estimate`](@ref),
[`AbstractMatrixFreePreconditioner`](@ref).
"""
struct ChebyshevPreconditioner{T, Op, V <: AbstractVector{T}, R <: Real} <: AbstractMatrixFreePreconditioner{T}
    op::Op
    inv_diagonal::V
    λmin::R
    λmax::R
    degree::Int
    r::V
    d::V
end

Base.size(P::ChebyshevPreconditioner) = size(P.op)

"""
    chebyshev_preconditioner(a::BilinearForm; dirichlet = nothing, dirichlet_components = nothing, policy = execution_policy(trial_space(a)), degree = 4, λmax = nothing, ratio = 30) -> ChebyshevPreconditioner
    chebyshev_preconditioner(a::Bramble.GhostBilinearForm; dirichlet = nothing, dirichlet_components = nothing, policy, degree = 4, λmax = nothing, ratio = 30) -> ChebyshevPreconditioner
    chebyshev_preconditioner(op::MatrixFreeOperator; degree = 4, λmax = nothing, ratio = 30) -> ChebyshevPreconditioner
    chebyshev_preconditioner(op::Bramble.GhostMatrixFreeOperator; degree = 4, λmax = nothing, ratio = 30) -> ChebyshevPreconditioner

The Chebyshev preconditioner of `A = assemble(a; dirichlet, dirichlet_components)`, or of the
matrix `op` stands for. It is a fixed polynomial in `D⁻¹A`, with `D = diag(A)`, on the
interval `[λmax / ratio, λmax]`. It is applied through products with the matrix-free
operator, and `D` is read off one stencil walk as by [`jacobi_preconditioner`](@ref), so `A`
is never built.
`A` must be symmetric positive definite, or complex Hermitian positive definite, and every
eigenvalue of `D⁻¹A` at most `λmax`: one above it can make the preconditioner indefinite.
With `dirichlet`, use it in conjugate gradients only for a right-hand side that vanishes on
the Dirichlet rows (see [`ChebyshevPreconditioner`](@ref)).

Eigenvalues below `λmax / ratio` are damped less, not lost, so `ratio` trades how far the
polynomial reaches into the low spectrum against how flat it is on its interval. Construction
allocates three vectors of length `ndofs` and, when `λmax` is not given, the two of
[`max_eigenvalue_estimate`](@ref).

On a form over ghost spaces ([`GhostGridSpace`](@ref)), `A` is the reduced matrix
`assemble(a)` returns, applied by [`matrix_free_operator`](@ref)`(a)`, and `D` its diagonal
as [`jacobi_preconditioner`](@ref) reads it; `policy` defaults to the padded space's. That
operator applies one product at a time, so neither it nor `P` may be shared between tasks.

# Arguments
- `a`: A square bilinear form ([`ndofs`](@ref) of trial and test space equal), on scalar,
  composite or ghost spaces, whose matrix is SPD, or complex Hermitian positive definite.
- `op`: A square [`MatrixFreeOperator`](@ref), or the operator `matrix_free_operator`
  returns for a ghost-space form; its Dirichlet rows are kept.

# Keywords
- `dirichlet`, `dirichlet_components`, `policy`: As in [`matrix_free_operator`](@ref).
- `degree`: The number of Chebyshev steps, the degree of the residual polynomial; an
  application costs `degree - 1` products with `A` (`4` by default).
- `λmax`: The top of the interval, an upper bound for the spectrum of `D⁻¹A`, used as given
  as a `real(T)`, `T` the element type of `A` (default: `nothing`, which takes
  [`max_eigenvalue_estimate`](@ref)`(op; preconditioner = J)` with `J` the Jacobi
  preconditioner of `op`, carrying its own safety factor).
- `ratio`: The ratio of the top of the interval to its bottom (`30` by default).

# Returns
- [`ChebyshevPreconditioner`](@ref): `ldiv!(y, P, x)` gives `p(D⁻¹A) D⁻¹ x`.

# Throws
- `ArgumentError`: `degree < 1`, `ratio <= 1`, or `λmax` (given or estimated) not finite and
  positive.
- `ArgumentError`: `policy` is a [`GpuPolicy`](@ref); device execution is tracked on
  [milestone 38](https://github.com/gpena/Bramble.jl/milestone/38).
- `ArgumentError`: `dirichlet_components` names a leaf the test space does not have.
- `DimensionMismatch`: `A` is not square.

# Examples
With `degree = 1` the polynomial is the constant ``1 / θ``, so `P` is Jacobi scaled by
``2 / (λ_{\\max} + λ_{\\min})``.
```jldoctest
using Bramble, LinearAlgebra
Wₕ = gridspace(mesh(domain(interval(0.0, 1.0)), 11, false))
a = form(Wₕ, Wₕ, (u, v) -> innerₕ(u, v) + inner₊(∇ₕ(u), ∇ₕ(v)))
P = chebyshev_preconditioner(a; degree = 1, λmax = 2.0, ratio = 3)
x = rand(ndofs(Wₕ))
P \\ x ≈ (x ./ diag(assemble(a))) ./ (4 / 3)

# output
true
```

See also: [`ChebyshevPreconditioner`](@ref), [`max_eigenvalue_estimate`](@ref),
[`jacobi_preconditioner`](@ref).
"""
function chebyshev_preconditioner(
        a::_AnyBilinearForm; dirichlet = nothing,
        dirichlet_components = nothing, policy = _default_policy(a), degree::Integer = 4,
        λmax = nothing, ratio::Real = 30
)
    op = matrix_free_operator(
        a; dirichlet = dirichlet, dirichlet_components = dirichlet_components, policy = policy
    )
    return chebyshev_preconditioner(op; degree = degree, λmax = λmax, ratio = ratio)
end

function chebyshev_preconditioner(
        op::_AnyMatrixFreeOperator{T}; degree::Integer = 4, λmax = nothing, ratio::Real = 30
) where {T}
    n = size(op, 1)
    n == size(op, 2) || _throw_nonsquare("Chebyshev preconditioning needs a square operator", op)
    degree >= 1 || throw(ArgumentError("chebyshev_preconditioner needs degree >= 1, got $degree"))
    ratio > 1 || throw(ArgumentError("chebyshev_preconditioner needs ratio > 1, got $ratio"))
    J, λ = _chebyshev_lambda_max(op, λmax, "chebyshev_preconditioner")
    R = real(T)
    return ChebyshevPreconditioner{T, typeof(op), Vector{T}, R}(
        op, J.inv_diagonal, λ / R(ratio), λ, Int(degree), zeros(T, n), zeros(T, n)
    )
end

# The Jacobi preconditioner of `op` and the largest eigenvalue `λ` of `D⁻¹A` Chebyshev
# smooths against: `λmax` when given, else the power-iteration estimate, both in `real(T)`
# so that a complex Hermitian operator gets a real bound. `fname` names the caller in the
# error for a `λ` that is not finite and positive.
function _chebyshev_lambda_max(op::_AnyMatrixFreeOperator{T}, λmax, fname::String) where {T}
    J = jacobi_preconditioner(op)
    λ = λmax === nothing ? max_eigenvalue_estimate(op; preconditioner = J) : real(T)(λmax)
    (isfinite(λ) && λ > 0) || throw(ArgumentError(
        λmax === nothing ?
        "$fname: the λmax estimate $λ is not finite and positive: " *
        "the form's diagonal has a zero or the form is not SPD" :
        "$fname needs a finite λmax > 0, got $λ"
    ))
    return J, λ
end

function ldiv!(y::AbstractVector, P::ChebyshevPreconditioner, x::AbstractVector)
    n = length(P.r)
    (length(x) == n && length(y) == n) ||
        _throw_dimmismatch(P, x, y, "cannot divide a vector of length", "into one of length")
    _ldiv_by_parts(P, y, x) && return _ldiv_by_parts!(y, P, x)
    yd = _mf_data(y)
    xd = _mf_data(x)
    Base.require_one_based_indexing(yd, xd)
    _chebyshev!(yd, P.op, xd, P.inv_diagonal, P.r, P.d, P.λmin, P.λmax, P.degree, true)
    return y
end

ldiv!(P::ChebyshevPreconditioner, x::AbstractVector) = ldiv!(x, P, x)

"""
    _chebyshev!(y, A, b, dinv, r, d, λmin, λmax, degree, zero_guess::Bool) -> y

`degree` steps of Chebyshev iteration for `A y = b`, preconditioned by the reciprocal
diagonal `dinv`, on the interval `[λmin, λmax]` holding the spectrum of `Diagonal(dinv) * A`
(Saad, *Iterative Methods for Sparse Linear Systems*, 2nd ed., Algorithm 12.1, with the
preconditioned residual in place of the residual), overwriting `y`. From `y = 0`
(`zero_guess`) the result is `p(D⁻¹A) D⁻¹ b` and `y` may alias `b`; otherwise the iteration
starts from the `y` passed in, which costs one more product and makes it a smoother. `r` and
`d` are work vectors of the length of `b` (the residual and the update), neither aliasing `y`
or `b`. Allocates nothing when `mul!(r, A, d, -1, 1)` does not.
"""
function _chebyshev!(y, A, b, dinv, r, d, λmin, λmax, degree::Int, zero_guess::Bool)
    θ = (λmax + λmin) / 2
    δ = (λmax - λmin) / 2
    σ = θ / δ
    ρ = inv(σ)
    copyto!(r, b)
    zero_guess || mul!(r, A, y, -1, 1)
    d .= dinv .* r ./ θ
    zero_guess ? copyto!(y, d) : (y .+= d)
    for _ in 2:degree
        mul!(r, A, d, -1, 1)
        ρ₊ = inv(2σ - ρ)
        c = ρ₊ * ρ
        e = 2ρ₊ / δ
        d .= c .* d .+ e .* dinv .* r
        y .+= d
        ρ = ρ₊
    end
    return y
end

"""
    max_eigenvalue_estimate(op::MatrixFreeOperator; iterations = 20, preconditioner = nothing) -> real(T)
    max_eigenvalue_estimate(op::Bramble.GhostMatrixFreeOperator; iterations = 20, preconditioner = nothing) -> real(T)

An upper estimate of the largest eigenvalue of the SPD, or complex Hermitian positive
definite, matrix `A` that `op` stands for, or of `P⁻¹A` for an SPD `preconditioner` `P`, by
power iteration on the matrix-free operator: `iterations` products `w = A v` (then
`w = P⁻¹ w`) from a fixed pseudo-random start, each normalising `v = w / ‖w‖`, return
`1.1 ‖w‖` for the last `w`.

For a Hermitian `A`, `‖A v‖ ≤ λ_max` for every unit `v`, so the bare power iterate is a lower
bound, and it approaches `λ_max` slowly when the top eigenvalues cluster, as they do for a
discrete diffusion operator. The factor `1.1` lifts it above `λ_max` once power iteration has
come within 9%. On variable-coefficient diffusion on non-uniform meshes in one to three
dimensions (up to 65² and 17³ points, five meshes each) the default `iterations` came within
8%, scaled by Jacobi or not, so the estimate landed between `1.02 λ_max` and `1.1 λ_max`.
Overshooting is the side a Chebyshev preconditioner or smoother must err on: an eigenvalue
above its interval can make it indefinite, while an interval a tenth too wide only shifts
the polynomial slightly. With a `preconditioner` the operator `P⁻¹A` is not symmetric, only
similar to a symmetric one, so `‖P⁻¹A v‖` may pass its top eigenvalue and the estimate
overshoot a little more. Allocates two vectors of length `ndofs`.

# Arguments
- `op`: A square [`MatrixFreeOperator`](@ref) of an SPD or complex Hermitian positive
  definite matrix, or the operator [`matrix_free_operator`](@ref) returns for a ghost-space
  form; its Dirichlet rows are kept.

# Keywords
- `iterations`: The number of products with `A` (default: `20`).
- `preconditioner`: `nothing`, or an [`AbstractMatrixFreePreconditioner`](@ref) `P`
  applied in place after each product, to estimate the top of the spectrum of `P⁻¹A`
  (default: `nothing`).

# Returns
- `real(T)`: The estimate, real for a complex element type `T` of `op` too.

# Throws
- `ArgumentError`: `iterations < 1`.
- `DimensionMismatch`: `op` is not square.

# Examples
```jldoctest
using Bramble, LinearAlgebra, Random
Random.seed!(1)
Wₕ = gridspace(mesh(domain(interval(0.0, 1.0)), 33, false))
a = form(Wₕ, Wₕ, (u, v) -> innerₕ(u, v) + inner₊(∇ₕ(u), ∇ₕ(v)))
λ = eigmax(Symmetric(Matrix(assemble(a))))
λ <= Bramble.max_eigenvalue_estimate(matrix_free_operator(a)) < 1.2λ

# output
true
```

See also: [`chebyshev_preconditioner`](@ref), [`matrix_free_operator`](@ref).
"""
function max_eigenvalue_estimate(
        op::_AnyMatrixFreeOperator{T}; iterations::Integer = 20, preconditioner = nothing
) where {T}
    n = size(op, 1)
    n == size(op, 2) || _throw_nonsquare("Chebyshev preconditioning needs a square operator", op)
    iterations >= 1 ||
        throw(ArgumentError("max_eigenvalue_estimate needs iterations >= 1, got $iterations"))
    v = zeros(T, n)
    rng = Random.Xoshiro(327)
    if T <: Union{AbstractFloat, Complex{<:AbstractFloat}}
        rand!(rng, v)
    elseif T <: Complex
        # A complex `Dual` takes the `ComplexF64` draws converted, so that its value is the
        # one `ComplexF64` gives (#1189).
        v .= rand(rng, ComplexF64, n)
    else
        # A type `Random` has no sampler for (a `ForwardDiff.Dual`, #1169) takes `Float64`
        # draws converted, as `_draw_random_points!` does; floats keep their own stream.
        v .= rand(rng, Float64, n)
    end
    v .-= one(T) / 2
    v ./= norm(v)
    w = similar(v)
    R = real(T)
    μ = zero(R)
    for _ in 1:iterations
        mul!(w, op, v)
        preconditioner === nothing || ldiv!(preconditioner, w)
        μ = norm(w)
        iszero(μ) && return μ
        v .= w ./ μ
    end
    return R(11 // 10) * μ
end
