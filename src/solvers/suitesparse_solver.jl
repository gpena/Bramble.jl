# suitesparse_solver.jl
#
# `suitesparse_factorize`/`suitesparse_solve`/`suitesparse_refactor!`: SuiteSparse (CHOLMOD
# Cholesky/LDLT and UMFPACK LU) sparse direct factorizations for the sparse linear systems
# Bramble discretizes. CHOLMOD and UMFPACK come with `SparseArrays`, so no package is loaded.

"""
    SuiteSparseFactorization{T} <: Factorization{T}

Wrapper type representing a factorized SuiteSparse linear system (CHOLMOD Cholesky or
UMFPACK LU), supporting in-place solves via `LinearAlgebra.ldiv!`, back-substitution
via `\\`, and non-allocating numeric refactoring via `suitesparse_refactor!`.
"""
abstract type SuiteSparseFactorization{T} <: Factorization{T} end

"""
    suitesparse_factorize(A::SparseMatrixCSC; sym = :auto, kwargs...) -> SuiteSparseFactorization
    suitesparse_factorize(a::BilinearForm; dirichlet = nothing, dirichlet_components = nothing,
                          sym = :auto, kwargs...) -> SuiteSparseFactorization

Compute the sparse direct factorization of `A` (or the assembled matrix of `a`) using
SuiteSparse (CHOLMOD for symmetric positive-definite systems, UMFPACK for unsymmetric).

# Symmetry options
- `:auto` (default) detects symmetry. A symmetric `A` with a positive diagonal is tried with
  CHOLMOD sparse Cholesky, and when that fails (`A` is not positive definite) UMFPACK sparse
  LU factors it instead, so a symmetric indefinite matrix is solved and a singular one
  throws a `SingularException`. Any other `A` uses UMFPACK sparse LU. Under `:auto` the
  `kwargs` reach whichever factorisation runs, so a keyword only Cholesky takes (such as
  `shift`) errors after the fallback. [`suitesparse_refactor!`](@ref) applies the same rule to
  a factorization that chose CHOLMOD.
- `:spd`, `:definite`, or `1` selects symmetric positive definite (CHOLMOD Cholesky).
- `:symmetric` or `2` selects symmetric factorization.
- `:unsymmetric` or `0` selects general unsymmetric (UMFPACK LU).

A `BilinearForm` on a dense or CSR backend is converted to `SparseMatrixCSC` first.

Needs no package: CHOLMOD and UMFPACK come with `SparseArrays`.

# Examples

```julia
using Bramble: suitesparse_factorize

A, F = assemble(a, l; dirichlet = :boundary => x -> 0.0, symmetrize = true)
fact = suitesparse_factorize(A; sym = :spd)
u = fact \\ F
```

See also [`suitesparse_solve`](@ref), [`suitesparse_refactor!`](@ref), [`pde_solve`](@ref), [`assemble`](@ref).
"""
function suitesparse_factorize(A::SparseMatrixCSC; kwargs...)
    return _suitesparse_factorize(A; kwargs...)
end

function suitesparse_factorize(
        a::BilinearForm; dirichlet = nothing, dirichlet_components = nothing,
        sym = :auto, kwargs...
)
    _reject_factorize_symmetrize(:suitesparse_factorize, kwargs)
    A = _assembled_csc(
        a; dirichlet = dirichlet, dirichlet_components = dirichlet_components
    )
    return _suitesparse_factorize(A; sym = sym, kwargs...)
end

"""
    suitesparse_solve(A::SparseMatrixCSC, F::AbstractVector; sym = :auto, kwargs...) -> Vector
    suitesparse_solve(a::BilinearForm, l::LinearForm; dirichlet = nothing, dirichlet_components = nothing,
                      symmetrize = false, sym = :auto, kwargs...) -> VectorElement

Directly solve `A u = F` (or `assemble(a, l)` system) using SuiteSparse factorization.
`sym` is as in [`suitesparse_factorize`](@ref): `symmetrize = true` does not choose
Cholesky, `:auto` still lets CHOLMOD decide.

A `BilinearForm` on a dense or CSR backend is converted to `SparseMatrixCSC` first.

Needs no package: CHOLMOD and UMFPACK come with `SparseArrays`.

See also [`suitesparse_factorize`](@ref), [`refactor!`](@ref), [`pde_solve`](@ref).
"""
function suitesparse_solve(A::SparseMatrixCSC, F::AbstractVector; kwargs...)
    return _suitesparse_solve(A, F; kwargs...)
end

function suitesparse_solve(
        a::BilinearForm, l::LinearForm; dirichlet = nothing, dirichlet_components = nothing,
        symmetrize::Bool = false, sym = :auto, kwargs...
)
    A, F = _assembled_csc(
        a, l; dirichlet = dirichlet, dirichlet_components = dirichlet_components, symmetrize = symmetrize
    )
    u = _suitesparse_solve(A, F; sym = sym, kwargs...)
    return element(trial_space(a), u)
end

"""
    suitesparse_refactor!(fact::SuiteSparseFactorization, A::SparseMatrixCSC) -> SuiteSparseFactorization

Recompute the numeric factorization of `A` inside `fact` **reusing the existing symbolic
factorization** (fill-reducing ordering and elimination tree). `A` must have the exact same
sparsity pattern as the matrix originally factored.

A Cholesky (CHOLMOD) factorization, chosen by `sym = :auto` or `sym = :spd`, reads one
triangle of `A`, so it refuses a matrix that is not Hermitian with an `ArgumentError`. It
checks before it touches the factors, so `fact` still solves the previous matrix. Refactor
onto a Hermitian matrix, or build a new factorization with `sym = :unsymmetric`. The check
allocates one `Vector{Int}` of length `n + 1`. An LU (UMFPACK) factorization takes any
matrix of the same pattern.

A factorization built with `sym = :auto` that chose CHOLMOD falls back to UMFPACK when `A`
is Hermitian but not positive definite, as `suitesparse_factorize` does. It then holds an
LU factor, `fact.sym` becomes `:symmetric`, and `fact` solves `A`. From then on it is an LU
factorization like one built with `sym = :symmetric`, and takes any matrix of the same
pattern, a fresh `:auto` fallback included. A singular `A` throws a `SingularException`,
and `fact` then refuses to solve. An explicit `sym = :spd` factorization throws a
`PosDefException` instead, and refuses to solve.

See also [`refactor!`](@ref), [`suitesparse_factorize`](@ref).
"""
function suitesparse_refactor! end

mutable struct DefaultFactorization{T, FType <: Factorization} <: SuiteSparseFactorization{T}
    fact::FType
    sym::Symbol
    dim::Int
    auto::Bool
end

# The type `lu(A)` returns: UMFPACK factors `Float64` and `ComplexF64`, widening the rest, with
# an `Int32` or `Int64` index. CHOLMOD takes other index types, so the `Union` built from this
# type must exist for every matrix `cholesky` accepts.
function _umfpack_type(A::SparseMatrixCSC{T, Ti}) where {T, Ti}
    SparseArrays.UMFPACK.UmfpackLU{T <: Complex ? ComplexF64 : Float64, Ti === Int32 ? Int32 : Int64}
end

for T in (:DefaultFactorization,)
    @eval begin
        Base.size(fact::$T) = (fact.dim, fact.dim)
        Base.size(fact::$T, d::Integer) = d <= 2 ? fact.dim : 1

        # Disambiguates the two equally specific candidates for a `VectorElement` destination:
        # Bramble's generic `ldiv!(::VectorElement, ::Factorization, ::AbstractVector)` and
        # the `ldiv!(::AbstractVector, ::$T, ::AbstractVector)` of this file.
        # `VectorElement <: AbstractVector` and `$T <: Factorization`, so neither is more
        # specific and `ldiv!(uₕ, fact, F)` would otherwise be an ambiguity error. Takes
        # Bramble's method, so a `Dual` load (`BrambleForwardDiffExt`) is split into parts
        # the same way on every backend.
        function ldiv!(
                uₕ::VectorElement, fact::$T, b::AbstractVector
        )
            return invoke(
                ldiv!, Tuple{VectorElement, Factorization, AbstractVector},
                uₕ, fact, b)
        end

        # `LinearAlgebra` defines `\(::Factorization{T}, ::Vector{Complex{T}})` for real
        # factorizations against a complex right-hand side, and `$T <: Factorization`, so
        # that method and the `\` of this file are equally specific for a complex
        # vector, so the call would be ambiguous without this one.
        function Base.:\(
                fact::$T{S}, b::Vector{Complex{S}}
        ) where {S <: Union{Float32, Float64}}
            return complex.(fact \ real(b), fact \ imag(b))
        end
    end
end

function _suitesparse_sym_flag(A::AbstractMatrix, sym)
    if sym === :auto
        # `ishermitian`, not `issymmetric`: CHOLMOD rejects a complex symmetric, non-Hermitian
        # matrix (Helmholtz with absorption) in `symbolic`, before `issuccess` can fall back
        # to LU. The two tests agree on a real matrix.
        if ishermitian(A)
            d = diag(A)
            return (!isempty(d) && all(x -> real(x) > 0, d)) ? :spd : :symmetric
        else
            return :unsymmetric
        end
    elseif sym === :spd || sym === :definite || sym == 1
        return :spd
    elseif sym === :symmetric || sym == 2
        return :symmetric
    elseif sym === :unsymmetric || sym == 0
        return :unsymmetric
    else
        throw(
            ArgumentError(
            "Unknown SuiteSparse symmetry option: $sym. Expected :auto, :spd, :symmetric, or :unsymmetric.",
        ),
        )
    end
end

# CHOLMOD reads one triangle. A real matrix keeps the old `Symmetric` behaviour; a complex
# one must be Hermitian, or the other triangle's conjugate would be factored silently.
_cholmod_input(A::SparseMatrixCSC{<:Real}) = Hermitian(A)
function _cholmod_input(A::SparseMatrixCSC)
    ishermitian(A) ||
        throw(ArgumentError("CHOLMOD needs a Hermitian complex matrix; use sym = :unsymmetric"))
    return Hermitian(A)
end

# UMFPACK and CHOLMOD factor a matrix whose entries convert to a machine float, real or
# complex, as `Integer` and `Rational` entries do. Any type that does not convert, a
# `ForwardDiff.Dual` above all, ends in a `StackOverflowError` or a `TypeError`.
function _check_eltype(::Type{T}) where {T}
    float(real(T)) <: Union{Float16, Float32, Float64} && return nothing
    throw(
        ArgumentError(
        "SuiteSparse factors matrices whose entries convert to a machine float, real or " *
        "complex, and this matrix has element type $T. For a `Dual` matrix call " *
        "`pde_solve`, which factors the values and solves each partial, or use Sparspak, " *
        "which factors a `Dual` matrix.",
    ),
    )
end

function _suitesparse_factorize(A::SparseMatrixCSC; sym = :auto, kwargs...)
    _check_eltype(eltype(A))
    m, n = size(A)
    m == n || throw(DimensionMismatch("Matrix must be square for sparse direct solve, got $(m)×$(n)"))

    sym_flag = _suitesparse_sym_flag(A, sym)

    if sym_flag === :spd && sym === :auto
        # A symmetric matrix with a positive diagonal is only a Cholesky candidate: CHOLMOD
        # decides, and a failure falls back to UMFPACK, which reports a singular matrix.
        c = cholesky(Hermitian(A); kwargs..., check = false)
        if issuccess(c)
            # `refactor!` may replace the factor by an LU one, so `FType` is a `Union`.
            FType = Union{typeof(c), _umfpack_type(A)}
            return DefaultFactorization{eltype(A), FType}(c, :spd, n, true)
        end
        lu_fact = lu(A; kwargs...)
        return DefaultFactorization{eltype(A), typeof(lu_fact)}(
            lu_fact, :symmetric, n, true)
    elseif sym_flag === :spd
        c = cholesky(_cholmod_input(A); kwargs...)
        return DefaultFactorization{eltype(A), typeof(c)}(c, :spd, n, false)
    else
        lu_fact = lu(A; kwargs...)
        return DefaultFactorization{eltype(A), typeof(lu_fact)}(
            lu_fact, sym_flag, n, sym === :auto)
    end
end

# CHOLMOD solves dense `Vector`s only, so the solves below hand the factor a `VectorElement`'s
# own storage (`_mf_data`); UMFPACK takes either.
function ldiv!(
        x::AbstractVector, fact::DefaultFactorization, b::AbstractVector
)
    n = fact.dim
    _check_rhs(b, n)
    _check_rhs(x, n, "Output vector length")
    _ldiv!(_mf_data(x), fact.fact, _mf_data(b))
    return x
end

# UMFPACK factors `Float64` and `ComplexF64` and solves nothing narrower: a narrower
# right-hand side is widened as `\` does, and the result converted back into `x` or `b`.
# A right-hand side of the factor's own precision takes the in-place solve.
function _ldiv!(x, f::SparseArrays.UMFPACK.UmfpackLU{Tv}, b) where {Tv}
    real(eltype(b)) === real(Tv) ? ldiv!(x, f, b) : copyto!(x, f \ b)
end
_ldiv!(x, f, b) = ldiv!(x, f, b)

function _ldiv!(f::SparseArrays.UMFPACK.UmfpackLU{Tv}, b) where {Tv}
    real(eltype(b)) === real(Tv) ? ldiv!(f, b) : copyto!(b, f \ b)
end
function _ldiv!(f, b)
    x = similar(b)
    ldiv!(x, f, b)
    return copyto!(b, x)
end

function ldiv!(
        fact::DefaultFactorization, b::AbstractVector
)
    n = fact.dim
    _check_rhs(b, n, "Vector length")
    _ldiv!(fact.fact, _mf_data(b))
    return b
end

# UMFPACK factors only `Float64` and `ComplexF64`: `lu` of a `Float32` matrix widens it, and
# so does its solve. The result is converted back to the promoted type of the factorization
# and `b`, as the Accelerate extension does, so a `Float32` system returns `Float32`.
function Base.:\(fact::DefaultFactorization{T}, b::AbstractVector) where {T}
    S = float(promote_type(T, eltype(b)))
    return convert(Vector{S}, fact.fact \ _mf_data(b))
end

# Only an `:auto` factorization that chose CHOLMOD reaches this, and its `FType` holds the
# `lu(A)` type. `lu` throws for a singular `A` before the assignment, so the failed CHOLMOD
# factor stays in `fact` and refuses to solve.
function _fall_back_to_lu!(fact::DefaultFactorization, A::SparseMatrixCSC)
    fact.fact = lu(A)
    fact.sym = :symmetric
    return fact
end

function suitesparse_refactor!(fact::DefaultFactorization, A::SparseMatrixCSC)
    _check_refactor_size(A, fact.dim)

    f = fact.fact
    if f isa SparseArrays.CHOLMOD.Factor
        # CHOLMOD reads one triangle, so an unsymmetric `A` would be factored as its upper
        # triangle. Refused before `cholesky!`: the factors are untouched and `fact` still
        # solves the previous matrix.
        ishermitian(A) || throw(
            ArgumentError(
            "CHOLMOD factors a Hermitian matrix, and this $(eltype(A)) matrix is not " *
            "Hermitian. Refactor onto a Hermitian matrix, or build a new factorization " *
            "with `sym = :unsymmetric`.",
        ),
        )
        if fact.auto
            # `:auto` only tried Cholesky: a Hermitian matrix that is not positive definite
            # moves the factorization to UMFPACK, as `_suitesparse_factorize` does.
            cholesky!(f, _cholmod_input(A); check = false)
            issuccess(f) || _fall_back_to_lu!(fact, A)
        else
            cholesky!(f, _cholmod_input(A))
        end
    elseif f isa SparseArrays.UMFPACK.UmfpackLU
        lu!(f, A)
    else
        throw(ArgumentError("Unsupported underlying factorization type: $(typeof(f))"))
    end
    return fact
end

function _suitesparse_solve(A::SparseMatrixCSC, F::AbstractVector; sym = :auto, kwargs...)
    return _form_solve(_suitesparse_factorize, A, F; sym = sym, kwargs...)
end

# A matrix that is not a `SparseMatrixCSC` lands here and the error names its type.
function _suitesparse_factorize(A; kwargs...)
    return _throw_unsupported_matrix("suitesparse_factorize", A)
end

function _suitesparse_solve(A, ::Any; kwargs...)
    return _throw_unsupported_matrix("suitesparse_solve", A)
end

function suitesparse_refactor!(::SuiteSparseFactorization, A)
    return _throw_unsupported_matrix("suitesparse_refactor!", A)
end

function factorize(A::SparseMatrixCSC, ::Type{<:SuiteSparseFactorization}; kwargs...)
    return _suitesparse_factorize(A; kwargs...)
end

# `qr` on a `SparseMatrixCSC` is SPQR (`SparseArrays.SPQR`), always available since
# `SparseArrays` is a hard dependency of Bramble.

"""
    suitesparse_qr_factorize(A::SparseMatrixCSC; tol = ..., ordering = ..., kwargs...) -> QRSparse
    suitesparse_qr_factorize(a::BilinearForm; dirichlet = nothing, dirichlet_components = nothing,
                             kwargs...) -> QRSparse

Compute the sparse direct QR factorization of `A` (or the assembled matrix of `a`) using
SuiteSparse's SPQR, suited to overdetermined least-squares systems and the rectangular
blocks of a constrained saddle-point form. Unlike [`suitesparse_factorize`](@ref), `A` need
not be square, and this needs only `SparseArrays` -- already a dependency of Bramble, no
`using SuiteSparse` required.

A `BilinearForm` on a dense or CSR backend is converted to `SparseMatrixCSC` first.

`kwargs` (`tol`, `ordering`, ...) are forwarded to `SparseArrays.SPQR.qr`. The form method
refuses `symmetrize` with an `ArgumentError`, as [`suitesparse_factorize`](@ref) does.

# Examples

```julia
using Bramble: suitesparse_qr_factorize
A, F = assemble(a, l; dirichlet = :boundary => x -> 0.0)
fact = suitesparse_qr_factorize(A)
u = fact \\ F
```

See also [`suitesparse_qr_solve`](@ref), [`suitesparse_factorize`](@ref), [`pde_solve`](@ref).
"""
function suitesparse_qr_factorize(A::SparseMatrixCSC; kwargs...)
    return qr(A; kwargs...)
end

function suitesparse_qr_factorize(
        a::BilinearForm; dirichlet = nothing, dirichlet_components = nothing, kwargs...
)
    _reject_factorize_symmetrize(:suitesparse_qr_factorize, kwargs)
    A = _assembled_csc(
        a; dirichlet = dirichlet, dirichlet_components = dirichlet_components
    )
    return qr(A; kwargs...)
end

# The element types SPQR, UMFPACK, CHOLMOD and Accelerate accept (UMFPACK widens the
# 32-bit ones).
const _BLASFloat = Union{Float32, Float64, ComplexF32, ComplexF64}

"""
    suitesparse_qr_solve(A::SparseMatrixCSC, F::AbstractVector; tol = ..., ordering = ..., kwargs...) -> Vector
    suitesparse_qr_solve(a::BilinearForm, l::LinearForm; dirichlet = nothing, dirichlet_components = nothing,
                        kwargs...) -> VectorElement

Directly solve `A u = F` (exactly if square, least-squares if overdetermined) using
SuiteSparse's SPQR sparse QR factorization. Needs only `SparseArrays`; no `using
SuiteSparse` required. A `BilinearForm` on a dense or CSR backend is converted to
`SparseMatrixCSC` first.

See also [`suitesparse_qr_factorize`](@ref), [`pde_solve`](@ref).
"""
function suitesparse_qr_solve(A::SparseMatrixCSC, F::AbstractVector; kwargs...)
    # SPQR solves in the element type of its factor. When `A` and `F` both hold `Float32`,
    # `Float64` or their complex types, `A` is factored in their promoted type, as `\` and
    # the other backends return: a `Float32` `A` with a `Float64` load gives `Float64`, and
    # a complex load on a real `A` no longer throws an `InexactError`. `A` is copied only
    # when its element type differs. Any other pair is solved as SPQR does it.
    TA, TF = eltype(A), eltype(F)
    T = promote_type(TA, TF)
    (TA <: _BLASFloat && TF <: _BLASFloat && TA !== T) || return qr(A; kwargs...) \ F
    return qr(SparseMatrixCSC{T}(A); kwargs...) \ F
end

function suitesparse_qr_solve(
        a::BilinearForm, l::LinearForm; dirichlet = nothing, dirichlet_components = nothing, kwargs...
)
    A, F = _assembled_csc(
        a, l; dirichlet = dirichlet, dirichlet_components = dirichlet_components
    )
    u = suitesparse_qr_solve(A, F; kwargs...)
    return element(trial_space(a), u)
end
