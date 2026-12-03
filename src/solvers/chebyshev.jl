# chebyshev.jl: Chebyshev polynomial preconditioning of a `MatrixFreeOperator`
# (gpena/Bramble.jl#327). The preconditioner applies a fixed polynomial in `D⁻¹A`, with `D` the
# Jacobi diagonal, through the three-term Chebyshev recurrence (`_chebyshev!`), so it needs only
# products with `A`; the top of its interval comes from a few Lanczos steps on the same
# operator (`max_eigenvalue_estimate`). `_chebyshev!` also takes a nonzero initial guess, which is the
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
A `ForwardDiff.Dual` `x` is applied to its value and to each partial apart, likewise (see
[`chebyshev_preconditioner`](@ref)).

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
    chebyshev_preconditioner(a::Bramble.GhostBilinearForm; dirichlet = nothing, dirichlet_components = nothing, policy = execution_policy(Bramble.padded_space(a.trial_space)), degree = 4, λmax = nothing, ratio = 30) -> ChebyshevPreconditioner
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
allocates three vectors of length `ndofs` and, when `λmax` is not given, the four of
[`max_eigenvalue_estimate`](@ref) with a preconditioner (two with Dirichlet rows).

A `ForwardDiff.Dual` vector on a real `P` is not copied into the work vectors, which are
real: `P \\ x` and `ldiv!` apply `P` to the value and to each partial and combine the
results, which is the `Dual` result since `P⁻¹` is linear. That path allocates the real
parts and the combined vector on every call; a real vector still allocates nothing.
`ldiv!(y, P, x)` with a `Dual` `x` needs a `y` whose element type holds it.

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
# smooths against: `λmax` when given, else the Lanczos estimate, both in `real(T)`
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
    if _dual_by_parts(eltype(P), eltype(xd))
        return _apply_by_parts!((yr, w) -> _chebyshev_ldiv!(yr, P, w), eltype(P), "ldiv!",
            ("`y`", "`x`"), y, x)
    end
    _chebyshev_ldiv!(yd, P, xd)
    return y
end

@inline function _chebyshev_ldiv!(yd, P::ChebyshevPreconditioner, xd)
    return _chebyshev!(yd, P.op, xd, P.inv_diagonal, P.r, P.d, P.λmin, P.λmax, P.degree, true)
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
    max_eigenvalue_estimate(op::MatrixFreeOperator; iterations = nothing, preconditioner = nothing) -> real(T)
    max_eigenvalue_estimate(op::Bramble.GhostMatrixFreeOperator; iterations = nothing, preconditioner = nothing) -> real(T)

An upper estimate of the largest eigenvalue `λmax` of the SPD, or complex Hermitian positive
definite, matrix `A` that `op` stands for, or of `P⁻¹A` for an SPD `preconditioner` `P`, by
`iterations` steps (10 by default) of the Lanczos recurrence on the matrix-free operator
from a fixed pseudo-random start. An operator with Dirichlet rows is the exception (see
below). With `P` the recurrence runs on `P⁻¹A` in the `P` inner product, as
preconditioned conjugate gradients does, so it needs `P⁻¹` alone. Each step costs one
product with `A` and, with `P`, one application of `P⁻¹`; the start costs one more.

The steps build a real symmetric tridiagonal matrix. Its largest eigenvalue `θ` (the Ritz
value) is a lower bound of `λmax`. With `s` the last entry of the matching unit eigenvector
and `β` the last coupling of the recurrence, `β|s|` is the norm of the Ritz residual, so
some eigenvalue lies within `β|s|` of `θ`. Nothing says that eigenvalue is `λmax`, and
`θ + β|s|` is no proof of an upper bound. The estimate is `θ + 1.5β|s|` with a
preconditioner and `1.1θ` without one. On the sweep of
[gpena/Bramble.jl#395](https://github.com/gpena/Bramble.jl/issues/395) (mass plus constant
or variable diffusion on uniform, random and jittered meshes, 1D 65 to 16385 points, 2D 17²
to 513², 3D 9³ to 49³), the estimate with the Jacobi preconditioner fell between
`1.009 λmax` and `1.046 λmax` of `D⁻¹A`, and the bare one between `1.008 λmax` and
`1.1 λmax` of `A`. The residual guard does not serve the bare operator, where
`θ + 1.5β|s|` fell below `λmax` on 4 of 84 cases, by up to 3%. On a mesh with a few very
small cells the top eigenvector of `A` is localised at them, the random start barely
contains it, and `θ` lags; Jacobi scaling removes the effect. A `β` below `√eps` times the
largest diagonal entry so far ends the recurrence early, since the Krylov space reached is
then invariant to working precision and `θ` exact on it.

An operator with Dirichlet rows is not symmetric (each is an identity row), and there a
short Lanczos run can land below `λmax` and make the Chebyshev preconditioner indefinite.
Such an operator keeps power iteration instead: `iterations` products `w = A v` (then
`w = P⁻¹ w`, 20 by default) from the same start, each normalising `v = w / ‖w‖`, and the
estimate `1.1 ‖w‖` for the last `w`. It allocates two vectors of length `ndofs`.

Overshooting is the side a Chebyshev preconditioner or smoother must err on: an eigenvalue
above its interval can make it indefinite, while an interval a few percent too wide only
shifts the polynomial slightly. Allocates three vectors of length `ndofs`, four with a
preconditioner, and two of length `iterations`.

# Arguments
- `op`: A square [`MatrixFreeOperator`](@ref) of an SPD or complex Hermitian positive
  definite matrix, or the operator [`matrix_free_operator`](@ref) returns for a ghost-space
  form; its Dirichlet rows are kept.

# Keywords
- `iterations`: The number of products with `A`, which are Lanczos steps, or power
  iterations on an operator with Dirichlet rows (default: `nothing`, for `10` and `20`).
- `preconditioner`: `nothing`, or an SPD [`AbstractMatrixFreePreconditioner`](@ref) `P`, to
  estimate the top of the spectrum of `P⁻¹A` (default: `nothing`).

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
        op::_AnyMatrixFreeOperator; iterations::Union{Nothing, Integer} = nothing,
        preconditioner = nothing
)
    n = size(op, 1)
    n == size(op, 2) || _throw_nonsquare("Chebyshev preconditioning needs a square operator", op)
    (iterations === nothing || iterations >= 1) ||
        throw(ArgumentError("max_eigenvalue_estimate needs iterations >= 1, got $iterations"))
    # A short Lanczos run on an operator with Dirichlet rows can land below λmax there and
    # make the Chebyshev preconditioner indefinite, so those keep power iteration.
    any(op.mask) && return _power_estimate(op, something(iterations, 20), preconditioner)
    iterations === nothing && return _lanczos_estimate(op, preconditioner)
    return _lanczos_estimate(op, preconditioner; iterations = iterations)
end

# `iterations` steps of the Lanczos recurrence and the guard of `max_eigenvalue_estimate`.
function _lanczos_estimate(
        op::_AnyMatrixFreeOperator{T}, preconditioner; iterations::Integer = 10
) where {T}
    n = size(op, 1)
    R = real(T)
    k = Int(iterations)
    α = Vector{R}(undef, k)
    β = Vector{R}(undef, k)
    if preconditioner === nothing
        q = _lanczos_start(T, n)
        qp = zeros(T, n)
        w = similar(q)
        k = _lanczos!(α, β, op, nothing, q, q, qp, w)
    else
        r = _lanczos_start(T, n)
        q = similar(r)
        rp = zeros(T, n)
        w = similar(r)
        k = _lanczos!(α, β, op, preconditioner, q, r, rp, w)
    end
    θ, s² = _lanczos_top(α, β, k)
    preconditioner === nothing && return R(11 // 10) * θ
    return θ + R(3 // 2) * β[k] * sqrt(s²)
end

# The estimate for an operator with Dirichlet rows: `iterations` products
# `w = A v` (then `w = P⁻¹ w`) from the seeded start, each normalising `v = w / ‖w‖`,
# returning `1.1 ‖w‖` for the last `w`.
function _power_estimate(op::_AnyMatrixFreeOperator{T}, iterations::Integer, preconditioner) where {T}
    v = _lanczos_start(T, size(op, 1))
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

# The seeded start of `max_eigenvalue_estimate`, uniform in `[-1/2, 1/2)` per entry.
function _lanczos_start(::Type{T}, n) where {T}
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
    return v
end

# Up to `length(α)` steps of the Lanczos recurrence on `P⁻¹A` in the `P` inner product (on
# `A` when `P === nothing`), as preconditioned conjugate gradients runs it. On entry `r` holds
# the start `r₀` and on return `α` and `β` hold the tridiagonal matrix: `α[j]` its diagonal,
# `β[j]` the coupling of steps `j` and `j + 1`, `β[k]` the last for the Ritz residual. With
# `q` the current Lanczos vector, unit in the `P` norm, `r = P q` and `rp` the previous `r`;
# without `P`, `q` and `r` are one vector. A `β` below `√eps` of the largest `α` ends the
# recurrence: the Krylov space is then invariant to working precision. Returns the number
# of steps taken.
function _lanczos!(α, β, op, P, q, r, rp, w)
    R = eltype(α)
    _lanczos_precondition!(q, P, r)
    b = _lanczos_beta(r, q)
    q ./= b
    P === nothing || (r ./= b)
    b = zero(R)
    αmax = zero(R)
    k = length(α)
    for j in 1:k
        mul!(w, op, q)
        a = real(dot(q, w))
        w .-= a .* r .+ b .* rp
        α[j] = a
        αmax = max(αmax, a)
        if P === nothing
            rp .= q
        else
            rp .= r
        end
        _lanczos_precondition!(q, P, w)
        b = _lanczos_beta(w, q)
        β[j] = b
        b <= sqrt(eps(R)) * αmax && return j
        q ./= b
        P === nothing || (r .= w ./ b)
    end
    return k
end

_lanczos_precondition!(z, ::Nothing, r) = (z === r || copyto!(z, r); z)
_lanczos_precondition!(z, P, r) = ldiv!(z, P, r)

# `√(r ⋅ P⁻¹r)`, NaN for an indefinite `P` (so that the λmax checks report it).
function _lanczos_beta(r, z)
    b² = real(dot(r, z))
    return b² < 0 ? oftype(b², NaN) : sqrt(b²)
end

# The largest eigenvalue `θ` of the symmetric tridiagonal matrix `T` with diagonal `α[1:k]`
# and off-diagonal `β[1:k-1]`, and the square `s²` of the last entry of its unit eigenvector,
# in plain arithmetic so that a `Dual` and Enzyme differentiate it (LAPACK's `stev` has
# neither). Newton's method on the characteristic polynomial `p_k(λ) = det(λI - T)` from
# above the Gershgorin bound falls monotonically to `θ`. The polynomial is carried as the
# ratios `d_j = p_j / p_{j-1}` of the Sturm recurrence, which neither overflow nor
# underflow, and `s² = p_{k-1}(θ) / p_k'(θ)`. The ratios lose all accuracy where `θ` is
# also, to rounding, an eigenvalue of a leading block of `T` (a top eigenvector that is
# tiny in its last entries, or a ghost copy of `θ`), so the count of negative `d_j`, the
# number of eigenvalues above `λ` and exact in floating point, keeps a bracket `[lo, hi]`
# around `θ`, and a Newton step that leaves it is replaced by bisection. One Newton step is
# taken after the bracket has closed, which makes the partials of a `Dual` exact too.
function _lanczos_top(α, β, k)
    R = eltype(α)
    hi, lo = α[1] + β[1], α[1] - β[1]
    for j in 2:k
        hi = max(hi, α[j] + β[j - 1] + β[j])
        lo = min(lo, α[j] - β[j - 1] - β[j])
    end
    pad = 4eps(R) * max(abs(hi), abs(lo))
    hi += pad
    lo -= pad
    λ = hi
    for _ in 1:1000
        step, _, c = _sturm_newton(α, β, k, λ)
        c == 0 ? (hi = λ) : (lo = λ)
        # Above `θ` the step is at least `(λ - θ) / k`, so a small one there has converged;
        # below it the step can be small anywhere, and only the bracket closing counts.
        ((c == 0 && !(step > 4eps(R) * abs(λ))) || hi - lo <= 4eps(R) * abs(hi)) && break
        λ₊ = λ - step
        (lo < λ₊ < hi) || (λ₊ = (lo + hi) / 2)
        λ = λ₊
    end
    step, _, _ = _sturm_newton(α, β, k, λ)
    λ₊ = λ - step
    lo - pad <= λ₊ <= hi + pad && (λ = λ₊)
    _, d′, _ = _sturm_newton(α, β, k, λ)
    return λ, inv(d′)
end

# At `λ`: the Newton step `p_k / p_k'`, `d_k'`, and the number of negative `d_j`, by the
# ratios `d_j` and their derivatives `d_j'`, with `g = p_{k-1}' / p_{k-1}` the sum of
# `d_j' / d_j` below `k`. At the root `p_k'/p_{k-1} = d_k' + d_k g` is `d_k'`, which is
# `1/s²` without the cancellation in `d_k g`, and has the same derivatives there because
# `d_k` vanishes along the root. A zero `d_j` is moved off zero, as in Kahan's bisection.
function _sturm_newton(α, β, k, λ)
    d = λ - α[1]
    d′ = one(λ)
    g = zero(λ)
    c = Int(d < 0)
    for j in 2:k
        d == 0 && (d = eps(typeof(λ)) * abs(λ))
        g += d′ / d
        b² = β[j - 1]^2
        d′ = 1 + b² * d′ / d^2
        d = λ - α[j] - b² / d
        c += d < 0
    end
    return d / (d′ + d * g), d′, c
end
