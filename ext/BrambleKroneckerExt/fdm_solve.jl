# ext/BrambleKroneckerExt/fdm_solve.jl: applying the factorisations: `ldiv!`, the sum
# factorisation `_fdm_apply`, the form-to-operator step and the `fdm_solve` and
# `fdm_factorize` entry points. `ext/BrambleKroneckerExt.jl` includes `fdm_solve.jl` after
# `fdm_factorizations.jl`; refilling a built factorisation is in `fdm_refill.jl`.

# Either factorisation the Kronecker route builds.
const _AnyFactorization = Union{_FDMFactorization, _SchurFactorization}

Base.size(f::_AnyFactorization) = (f.n, f.n)
# As `Base` sizes an `AbstractMatrix`: 1 past the second dimension, a `BoundsError` below 1.
Base.size(f::_AnyFactorization, i::Integer) = i <= 2 ? size(f)[i] : 1

# `x = K \ F` on full-length host vectors, the `_FDMFactorization` method's contract: gather,
# apply every `Q_d'`, back-substitute, apply every `Z_d`, scatter the real part.
LinearAlgebra.ldiv!(x::AbstractVector, f::_SchurFactorization, F::AbstractVector) = _fdm_ldiv!(x, f, F, false)

# The four steps of `_fdm_ldiv!` that differ between the two factorizations, dispatched on
# the concrete type: the forward matrix of axis `d` (`Q_d` or the unitary `Qc_d`), the middle
# solve on the buffer `y` the forward products left the data in (`./= Λ_total`, or the
# recursive back-substitution), the backward matrix (`Q_d'` or `Zt_d`), and the real value
# stored from a buffer entry (the Schur route's buffers are complex).
_fdm_forward(f::_FDMFactorization, d::Int) = f.Q[d]
_fdm_forward(f::_SchurFactorization, d::Int) = f.Qc[d]

function _fdm_middle!(y::Vector, f::_FDMFactorization)
    y ./= f.λ
    return y
end
function _fdm_middle!(y::Vector, f::_SchurFactorization)
    _schur_solve!(y, f, length(f.u3), 0, one(eltype(y)), f.c_m[])
    return y
end

_fdm_backward(f::_FDMFactorization, d::Int) = transpose(f.Q[d])
_fdm_backward(f::_SchurFactorization, d::Int) = f.Zt[d]

_fdm_real(::_FDMFactorization, v) = v
_fdm_real(::_SchurFactorization, v) = real(v)

# `x = K \ F` on full-length host vectors, for either factorization: gather the solved
# unknowns, apply every forward matrix, solve in the middle, apply every backward matrix,
# scatter the real part (zero on the boundary, or with `keep` `F`'s own boundary values, the
# identity rows `fdm_preconditioner` applies there). `2D` mode products, an even number, so
# the result always ends in `u`. `x` may alias `F`, as the gather reads `F` before `x` is
# written.
function _fdm_ldiv!(x::AbstractVector, f::_AnyFactorization, F::AbstractVector,
        keep::Bool)
    # `interior` holds 1-based positions, used under `@inbounds` below.
    Base.require_one_based_indexing(x, F)
    # With `keep`, the preconditioner's `ldiv!(y, P, x)`: `x` is its input, `y` its output.
    caller = keep ? "fdm_preconditioner" : "fdm_solve"
    _fdm_real_rhs(F) || _throw_fdm_complex(caller, eltype(F))
    length(F) == f.n ||
        _throw_fdm_length_mismatch(f.n, length(F), keep ? "x" : "F"; caller = caller)
    length(x) == f.n ||
        _throw_fdm_length_mismatch(f.n, length(x), keep ? "y" : "x"; caller = caller)
    f.valid[] || _throw_fdm_invalid()
    u = f.u
    if f.boundary
        @inbounds for (i, j) in enumerate(f.interior)
            u[i] = F[j]
        end
    else
        copyto!(u, F)
    end
    if !isempty(u)
        D = length(f.u3)
        inu = true
        for d in 1:D
            inu = _fdm_mode!(f, inu, d, _fdm_forward(f, d))
        end
        _fdm_middle!(inu ? f.u : f.w, f)
        for d in 1:D
            inu = _fdm_mode!(f, inu, d, _fdm_backward(f, d))
        end
    end
    if f.boundary
        keep ? (x === F || copyto!(x, F)) : fill!(x, zero(eltype(x)))
        @inbounds for (i, j) in enumerate(f.interior)
            x[j] = _fdm_real(f, u[i])
        end
    else
        @inbounds for i in eachindex(x, u)
            x[i] = _fdm_real(f, u[i])
        end
    end
    return x
end

# Device path. `X` and `M` are both device arrays, so the mode
# product is one dense device matmul with no host round trip. Axis `d` is brought to the
# front with `permutedims` (a device kernel), `M * X2` runs on the `(m, pre * post)`
# matricisation, and `permutedims` puts the axis back. For `d == 1` no permutation is
# needed at all.
function _fdm_apply_mode(X::AbstractArray{T}, M::AbstractMatrix, d::Int) where {T}
    dims = size(X)
    pre = prod(dims[1:(d - 1)]; init = 1)
    m = dims[d]
    post = prod(dims[(d + 1):end]; init = 1)
    mo = size(M, 1)
    newdims = ntuple(i -> i == d ? mo : dims[i], length(dims))
    if pre == 1
        Y2 = similar(X, T, mo, post)
        mul!(Y2, M, reshape(X, m, post))
        return reshape(Y2, newdims)
    end
    Xp = permutedims(reshape(X, pre, m, post), (2, 1, 3))
    Y2 = similar(X, T, mo, pre * post)
    mul!(Y2, M, reshape(Xp, m, pre * post))
    return reshape(permutedims(reshape(Y2, mo, pre, post), (2, 1, 3)), newdims)
end

# Copies a host matrix/array to storage like the device vector `F` (`similar` + `copyto!`,
# so no GPU package is named here); the identity for a host `F`.
_fdm_to_storage(::Array, A::AbstractArray) = A
function _fdm_to_storage(F::AbstractArray, A::AbstractArray{T}) where {T}
    B = similar(F, T, size(A))
    copyto!(B, Array(A))
    return B
end

# Sum factorisation: `F` into the eigenbasis axis by axis (`Q_d'`), divide by the combined
# eigenvalue grid, transform back (`Q_d`) -- the three steps the derivation comment in
# `fdm_classify.jl` ends on.
function _fdm_apply(Q::NTuple{D}, Λ::AbstractArray{T, D}, F::AbstractVector, dims::NTuple{D, Int}) where {T, D}
    # Host `F`: `Q`, `Λ` are used as they are. Device `F`: `Q_d`, `Q_d'` (materialised, so
    # the device matmul never sees a lazy `Transpose`) and `Λ` are copied to the device once
    # per call, and every step below stays device-resident.
    Xv = similar(F, T, length(F))
    Xv .= F
    X = reshape(Xv, dims)
    for d in 1:D
        Qt = Xv isa Array ? transpose(Q[d]) : _fdm_to_storage(Xv, Matrix(transpose(Q[d])))
        X = _fdm_apply_mode(X, Qt, d)
    end
    Y = X ./ _fdm_to_storage(Xv, Λ)
    for d in 1:D
        Y = _fdm_apply_mode(Y, _fdm_to_storage(Xv, Q[d]), d)
    end
    return vec(Y)
end

# An operator element type that is neither `Float32`, `Float64` nor complex (the complex one
# has its own refusal in `_fdm_factorize`) carries a `Dual`, `BigFloat`..., which the real
# factorization buffers cannot hold: refused by name, with the call that differentiates.
@noinline function _throw_fdm_operator_eltype(::Type{T}, dirichlet) where {T}
    call = dirichlet === nothing ? "pde_solve(assemble(a), F)" :
           "pde_solve(assemble(a; dirichlet = :boundary), F)"
    throw(ArgumentError("fdm_solve: the operator has element type $T, and the factorization " *
                        "stores Float32 or Float64 only; to differentiate with respect to a " *
                        "coefficient or the mesh, solve with `$call`"))
end

# The load is split into the parts it solves by (`Bramble._solve_by_parts`): a `Dual` load is
# solved as its value and each partial, all through the one factorization, and a
# plain load is `_fdm_solve_part` itself.
function _fdm_solve_core(K::KroneckerLinearOperator{T, D}, F::AbstractVector, dirichlet) where {T, D}
    length(F) == K.n || _throw_fdm_length_mismatch(K.n, length(F))
    _fdm_real_rhs(F) || _throw_fdm_complex("fdm_solve", eltype(F))
    T <: Union{Float32, Float64, Complex} || _throw_fdm_operator_eltype(T, dirichlet)
    return _fdm_solve_split(K, _fdm_factorize(K, dirichlet), F, dirichlet)
end

# A function barrier: `_fdm_factorize` infers a union of the two factorization types, which
# a closure would capture in a boxed field, so the closure is built with `f` concrete.
function _fdm_solve_split(K::KroneckerLinearOperator, f, F::AbstractVector, dirichlet)
    return Bramble._solve_by_parts(b -> _fdm_solve_part(K, f, b, dirichlet), F)
end

function _fdm_solve_part(K::KroneckerLinearOperator{T, D}, f, F::AbstractVector,
        dirichlet) where {T, D}
    F isa Array && return ldiv!(Vector{T}(undef, K.n), f, F)
    # The Schur route is host-only: one copy of `F` to the host and one of `x` back.
    f isa _SchurFactorization &&
        return copyto!(similar(F, T, K.n), ldiv!(Vector{T}(undef, K.n), f, Array(F)))

    # Device `F`: the same factorisation, applied with device mode products.
    dims_full = K.dims
    dims_solve = size(f.Λ)
    prod(dims_solve) == 0 && return fill!(similar(F, T, K.n), zero(T))
    if dirichlet === :boundary
        rng = ntuple(d -> 2:(dims_full[d] - 1), Val(D))
        # A view plus broadcast, not `getindex` with ranges: no scalar indexing on a
        # device `F`.
        Fint = similar(F, T, prod(dims_solve))
        reshape(Fint, dims_solve) .= view(reshape(F, dims_full), rng...)
    else
        Fint = F
    end
    xint = _fdm_apply(f.Q, f.Λ, Fint, dims_solve)

    dirichlet === nothing && return xint

    x = fill!(similar(xint, T, K.n), zero(T))
    view(reshape(x, dims_full), rng...) .= reshape(xint, dims_solve)
    return x
end

# The Kronecker operator behind the `fdm_*` entry points that take a form, with the
# `dirichlet` they go on to use. A plain form is refused when posed on a composite space
# or not separable; `precond` words the refusal for `fdm_preconditioner`. The ghost method
# is in `fdm_ghost.jl`.
function _fdm_operator(a::BilinearForm, dirichlet; precond::Bool = false,
        caller::String = precond ? "fdm_preconditioner" : "fdm_solve")
    (Bramble.trial_space(a) isa Bramble.CompositeGridSpace ||
     Bramble.test_space(a) isa Bramble.CompositeGridSpace) &&
        _throw_fdm_composite(; precond = precond)
    is_separable(a) || _throw_fdm_not_separable(a; precond = precond)
    # Not `kronecker_operator`: its warning about a grid-function coefficient read once is
    # for a user who keeps the operator, and the solvers here do not (`_kron_operator`).
    return first(Bramble._kron_operator(a)), dirichlet
end

"""
    fdm_solve(a::BilinearForm, F::AbstractVector; dirichlet = nothing) -> AbstractVector

Solve `assemble(a) \\ F` (or, with `dirichlet = :boundary`, `assemble(a; dirichlet =
:boundary) \\ F` for an `F` that is already zero on the boundary) from one-dimensional
factorisations instead of a general sparse factorisation -- see the derivation comments
in `ext/BrambleKroneckerExt/fdm_classify.jl`.

`a` must be Laplacian-like: [`is_separable`](@ref) on a scalar space, with its
[`kronecker_operator`](@ref) a sum `Σ_d M_D ⊗ ... ⊗ A_d ⊗ ... ⊗ M_1 + c (M_D ⊗ ... ⊗ M_1)`
of one symmetric positive definite mass `M_d` and one operator `A_d` per axis, every axis
carrying a term of its own. Every term may differ from the masses on one axis at most,
and a factor may be a scalar multiple of the mass. So `innerₕ(u, v) + inner₊(∇ₕ(u), ∇ₕ(v))`
and its forward, centered, averaged, jump and chained variants are accepted, as are
advection terms such as `innerₕ(D₋ₓ(u), v) + 0.5 * innerₕ(D₋ᵧ(u), v)`, `inner_Γ` boundary
terms (Robin conditions) and grid-function coefficients that vary along one axis and keep
one mass per axis. A coefficient is read when `fdm_solve` is called, a `Ref` one included.

Symmetric `A_d` on every axis: fast diagonalisation, one generalised eigendecomposition
per axis. A non-symmetric one (advection): a complex generalised Schur factorisation per
axis and a triangular back substitution, so no ill-conditioned eigenvectors enter. Setup
is `O(n_d^3)` per axis and a solve `O(N Σ_d n_d)`, for `N` unknowns and `n_d` points
along axis `d`. The Schur route is host-only. The solution is a vector of `F`'s storage
type, so a device `F` is copied to the host once and the solution back once.

`dirichlet`:

  - `nothing` (the default): the unconstrained system.
  - `:boundary`: homogeneous Dirichlet on the whole mesh boundary. `F` must already carry
    zero at every boundary dof (matching what `assemble(a; dirichlet = :boundary) \\ F`
    would require of its own right-hand side); the interior solve is embedded back with
    zero on the boundary. A mesh with a 2-point axis has no interior, so the solution is
    zero.

A singular system is refused: one with no mass term whose 1D operators all annihilate
constants (a pure-Neumann operator, with or without advection), or one whose eigenvalue
sums vanish to rounding. A nearly singular non-symmetric form can still be solved
inaccurately, as with a sparse LU. In Float32 the refusal may come from Float32 rounding
alone; the message then says so, and the same form assembled in Float64 may be solvable.

# Throws

  - `ArgumentError` saying `fdm_solve` does not support the form, with the reason, for
    every form that is not Laplacian-like: `a` is not separable, it is posed on a composite
    space, a term has non-mass factors on two axes (a mixed derivative, or a coefficient
    varying along two axes), a mass is not symmetric positive definite, an axis has no term
    of its own, the system is singular (see below), or a complex scale or coefficient makes
    the Kronecker operator's element type complex (a zero imaginary part included). Solve a
    separable one with `kronecker_operator(a)` and a Krylov solver.
  - `ArgumentError`: `dirichlet` is neither `nothing` nor `:boundary`.
  - `ArgumentError`: `a`'s Kronecker operator has an element type other than `Float32`
    or `Float64` (a `ForwardDiff.Dual` coefficient or mesh), naming
    `pde_solve(assemble(a), F)` as the call that differentiates (with
    `assemble(a; dirichlet = :boundary)` when `dirichlet` is given).
  - `ArgumentError`: `F` holds a complex value; solve its real and imaginary parts
    separately.
  - `DimensionMismatch`: `F`'s length does not match `a`'s number of degrees of freedom.

# Examples

```julia
Ωₕ = mesh(domain(interval(0.0, 1.0) × interval(0.0, 1.0)), (25, 19), (false, false))
Wₕ = gridspace(Ωₕ)
a = form(Wₕ, Wₕ, (u, v) -> innerₕ(u, v) + inner₊(∇ₕ(u), ∇ₕ(v)))
F = rand(ndofs(Wₕ))
fdm_solve(a, F) ≈ assemble(a) \\ F
```

See also: [`is_separable`](@ref), [`kronecker_operator`](@ref).
"""
function Bramble.fdm_solve(a::BilinearForm, F::AbstractVector; dirichlet = nothing)
    K, dirichlet = _fdm_operator(a, dirichlet)
    return _fdm_solve_core(K, F, dirichlet)
end

"""
    fdm_solve(K::KroneckerLinearOperator, F::AbstractVector) -> AbstractVector

Unconstrained solve, by the same route as the `BilinearForm` method, directly from an already-built
[`KroneckerLinearOperator`](@ref) (see [`kronecker_operator`](@ref)), reusing its own
factors rather than rebuilding them from a `BilinearForm`. `K` carries no boundary
constraint of its own (see its docstring), so only the unconstrained case is available
here; call the `BilinearForm` method with `dirichlet = :boundary` for homogeneous
Dirichlet. `K` must be Laplacian-like, as that method describes.

# Throws

  - `ArgumentError` saying `fdm_solve` does not support the operator, with the reason,
    when `K` is not Laplacian-like, is a composite space's block operator, is singular, or
    has a complex eltype (as the `BilinearForm` method describes, Float32 included), or
    an eltype other than `Float32` or `Float64` (a `ForwardDiff.Dual`).
  - `ArgumentError`: `F` holds a complex value; solve its real and imaginary parts
    separately.
  - `DimensionMismatch`: `F`'s length does not match `K`'s size.
  - `ArgumentError` naming `change_points!`: `K`'s mesh was mutated in place after `K` was
    built (see [`KroneckerLinearOperator`](@ref)); build the operator again.

See also: [`fdm_solve(::BilinearForm, ::AbstractVector)`](@ref).
"""
function Bramble.fdm_solve(K::KroneckerLinearOperator, F::AbstractVector)
    Bramble._kron_check_fresh(K)
    return _fdm_solve_core(K, F, nothing)
end

# A composite space's operator is a block of Kronecker sums, not one: refused by name.
Bramble.fdm_solve(::Bramble.KroneckerBlockOperator, ::AbstractVector) = _throw_fdm_composite()

# `fdm_factorize` hands out the factorisation `fdm_solve` builds and applies once;
# `fdm_solve!` is its `ldiv!`, a solve (zero on the boundary under `:boundary`).
function Bramble.fdm_factorize(a::Union{BilinearForm, Bramble.GhostBilinearForm};
        dirichlet = nothing)
    K, dirichlet = _fdm_operator(a, dirichlet; caller = "fdm_factorize")
    return _fdm_record!(_fdm_factorize(K, dirichlet), a, K)
end

function Bramble.fdm_factorize(K::KroneckerLinearOperator; dirichlet = nothing)
    Bramble._kron_check_fresh(K)
    return _fdm_factorize(K, dirichlet)
end

Bramble.fdm_factorize(::Bramble.KroneckerBlockOperator; dirichlet = nothing) = _throw_fdm_composite()

