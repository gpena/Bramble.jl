# default_factorization.jl
#
# `DefaultFactorization`: the CHOLMOD Cholesky/LDLT and UMFPACK LU sparse direct factorization
# that `sparse_factorize(A)` returns and `refactor!` updates, and the private routines behind
# `solver = :default`. CHOLMOD, UMFPACK and SPQR come with `SparseArrays`, so no package is
# loaded.

# True where `ldiv!` on an UMFPACK factor takes `workspace` (1.14); 1.13 has the type only.
const _UMFPACK_LDIV_WORKSPACE = isdefined(SparseArrays.UMFPACK, :UmfpackWS) &&
                                hasmethod(
    ldiv!,
    Tuple{Vector{Float64}, SparseArrays.UMFPACK.UmfpackLU{Float64, Int}, Vector{Float64}},
    (:workspace,))

# The type of the `ws` field: `Nothing` where `ldiv!` takes no workspace, so the code Julia
# infers there never reaches the `workspace` keyword call.
const _UmfpackWSField = _UMFPACK_LDIV_WORKSPACE ?
                        Union{Nothing, SparseArrays.UMFPACK.UmfpackWS{Int32},
    SparseArrays.UMFPACK.UmfpackWS{Int64}} : Nothing

# The vectors CHOLMOD and UMFPACK solve in place, one per element type.
const _ScratchField = Union{Vector{Float32}, Vector{Float64}, Vector{ComplexF32}, Vector{ComplexF64}}

# Wrapper type for a factorized linear system (CHOLMOD Cholesky or UMFPACK LU), supporting
# in-place solves via `LinearAlgebra.ldiv!`, back-substitution via `\\`, and non-allocating
# numeric refactoring via `refactor!`.
#
# `ws` is the UMFPACK solve workspace on Julia 1.14, where `ldiv!` takes one and otherwise
# allocates a new one per solve. It is `nothing` elsewhere. That allocation is by design
# upstream, which asks callers to pass a workspace (JuliaSparse/SparseArrays.jl#1222), so
# `ws` stays. Revisit it when SparseArrays replaces its SuiteSparse solvers.
#
# `scratch` is what the in-place `ldiv!(fact, b)` solves through, so a second one allocates
# no copy of `b`. It is empty until the first such solve. `lock` guards it.
#
# Several tasks may call `ldiv!(fact, b)` on one factorization: `lock` runs those solves one
# after the other. On 1.13 they may also call `ldiv!(x, fact, b)`, since CHOLMOD writes no
# memory that two solves share and UMFPACK locks its factor for the solve. On 1.14 that
# holds for CHOLMOD only. UMFPACK takes no lock there and the solve writes `ws`, so an
# out-of-place UMFPACK solve must not overlap any other `ldiv!` on the factorization, in
# place or not. Nothing in Bramble does that. No solve may overlap a `refactor!`.
#
# It is a constant to Enzyme: its type depends on `sym` at run time, so `sparse_factorize`
# returns a `Union`, which forward mode cannot give a shadow.
mutable struct DefaultFactorization{T, FType <: Factorization} <: Factorization{T}
    fact::FType
    sym::Symbol
    dim::Int
    auto::Bool
    ws::_UmfpackWSField
    scratch::_ScratchField
    const lock::ReentrantLock

    function DefaultFactorization{T, FType}(
            fact, sym::Symbol, dim::Integer, auto::Bool) where {T, FType <: Factorization}
        return new{T, FType}(fact, sym, dim, auto, _umfpack_workspace(fact), Float64[],
            ReentrantLock())
    end
end
EnzymeRules.inactive_type(::Type{<:DefaultFactorization}) = true

# Built at factor time; it grows on a later `lu!`, so `refactor!` keeps it.
_umfpack_workspace(f) = nothing
function _umfpack_workspace(f::SparseArrays.UMFPACK.UmfpackLU)
    return _UMFPACK_LDIV_WORKSPACE ? SparseArrays.UMFPACK.UmfpackWS(f) : nothing
end

# The type `lu(A)` returns: UMFPACK factors `Float64` and `ComplexF64`, widening the rest, with
# an `Int32` or `Int64` index. CHOLMOD takes other index types, so the `Union` built from this
# type must exist for every matrix `cholesky` accepts.
function _umfpack_type(A::SparseMatrixCSC{T, Ti}) where {T, Ti}
    SparseArrays.UMFPACK.UmfpackLU{T <: Complex ? ComplexF64 : Float64, Ti === Int32 ? Int32 : Int64}
end

# The scratch vector of `fact`, with the length and the element type of `b`. The caller holds
# `fact.lock` until it has read the solution.
function _scratch!(fact::DefaultFactorization, b::AbstractVector{T}) where {T}
    s = fact.scratch
    s isa Vector{T} && length(s) == length(b) && return s
    return fact.scratch = Vector{T}(undef, length(b))
end

Base.size(fact::DefaultFactorization) = (fact.dim, fact.dim)
Base.size(fact::DefaultFactorization, d::Integer) = d <= 2 ? fact.dim : 1

# Disambiguates the two equally specific candidates for a `VectorElement` destination:
# Bramble's generic `ldiv!(::VectorElement, ::Factorization, ::AbstractVector)` and
# the `ldiv!(::AbstractVector, ::DefaultFactorization, ::AbstractVector)` of this file.
# `VectorElement <: AbstractVector` and `DefaultFactorization <: Factorization`, so neither
# is more specific and `ldiv!(uₕ, fact, F)` would otherwise be an ambiguity error. Takes
# Bramble's method, so a `Dual` load (`BrambleForwardDiffExt`) is split into parts the same
# way on every backend.
function ldiv!(uₕ::VectorElement, fact::DefaultFactorization, b::AbstractVector)
    return invoke(ldiv!, Tuple{VectorElement, Factorization, AbstractVector}, uₕ, fact, b)
end

# `LinearAlgebra` defines `\(::Factorization{T}, ::Vector{Complex{T}})` for real
# factorizations against a complex right-hand side, and
# `DefaultFactorization <: Factorization`, so that method and the `\` of this file are
# equally specific for a complex vector, so the call would be ambiguous without this one.
function Base.:\(fact::DefaultFactorization{S}, b::Vector{Complex{S}}) where {S <: Union{Float32, Float64}}
    return complex.(fact \ real(b), fact \ imag(b))
end

function _default_sym_flag(A::AbstractMatrix, sym)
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
            "Unknown symmetry option: $sym. Expected :auto, :spd, :symmetric, or :unsymmetric.",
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
        "The default solver factors matrices whose entries convert to a machine float, real " *
        "or complex, and this matrix has element type $T. For a `Dual` matrix call " *
        "`pde_solve`, which factors the values and solves each partial.",
    ),
    )
end

function _default_factorize(A::SparseMatrixCSC; sym = :auto, kwargs...)
    _check_eltype(eltype(A))
    m, n = size(A)
    m == n || throw(DimensionMismatch("Matrix must be square for sparse direct solve, got $(m)×$(n)"))

    sym = sym === nothing ? :auto : sym
    sym_flag = _default_sym_flag(A, sym)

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
    _ldiv!(_mf_data(x), fact.fact, _mf_data(b), fact.ws)
    return x
end

# UMFPACK factors `Float64` and `ComplexF64` and solves nothing narrower: a narrower
# right-hand side is widened as `\` does, and the result converted back into `x` or `b`.
# A right-hand side of the factor's own precision takes the in-place solve.
function _ldiv!(x, f::SparseArrays.UMFPACK.UmfpackLU{Tv}, b, ws) where {Tv}
    real(eltype(b)) === real(Tv) || return copyto!(x, f \ b)
    return _umfpack_ldiv!(x, f, b, ws)
end

# `@noinline`: a `try` inlined into a caller can read garbage (JuliaLang/julia#64996).
@noinline function _ldiv!(
        f::SparseArrays.UMFPACK.UmfpackLU{Tv}, b, fact::DefaultFactorization) where {Tv}
    real(eltype(b)) === real(Tv) || return copyto!(b, f \ b)
    @lock fact.lock _umfpack_ldiv!(b, f, copyto!(_scratch!(fact, b), b), fact.ws)
    return b
end

# The solve dispatches on the workspace's type, and the `workspace` call exists only where
# `ldiv!` takes one: JET and JETLS would otherwise report it on 1.13.
_umfpack_ldiv!(x, f, b, ::Nothing) = ldiv!(x, f, b)
@static if _UMFPACK_LDIV_WORKSPACE
    _umfpack_ldiv!(x, f, b, ws::SparseArrays.UMFPACK.UmfpackWS) = ldiv!(x, f, b; workspace = ws)
end

# CHOLMOD solves in place only when `x` and the load hold the factor's own element type and
# sit in contiguous memory: its in-place `ldiv!` ignores a stride, so on a view with stride 2
# it reads the wrong entries and writes between the view's own. Any other load is copied into
# a `Vector` of that type, which CHOLMOD's `\` needs (it takes no range or non-strided view),
# solved by `\`, and the result converted into `x` or `b`. `\` has no method for a
# `ComplexF32` load on a real factor, so a complex load on a real factor is solved by its real
# and imaginary parts.
_unit_stride(v) = v isa StridedVector && stride(v, 1) == 1

function _ldiv!(x, f::SparseArrays.CHOLMOD.Factor{Tv}, b, ws) where {Tv}
    fast = eltype(x) === eltype(b) === Tv && _unit_stride(x) && _unit_stride(b)
    fast ? ldiv!(x, f, b) : copyto!(x, _cholmod_solve(f, b))
end

@noinline function _ldiv!(
        f::SparseArrays.CHOLMOD.Factor{Tv}, b, fact::DefaultFactorization) where {Tv}
    eltype(b) === Tv && _unit_stride(b) || return copyto!(b, _cholmod_solve(f, b))
    @lock fact.lock copyto!(b, ldiv!(_scratch!(fact, b), f, b))
    return b
end

function _cholmod_solve(f::SparseArrays.CHOLMOD.Factor{Tv}, b) where {Tv}
    Tv <: Real && eltype(b) <: Complex || return f \ convert(Vector{Tv}, b)
    return complex.(_cholmod_solve(f, real(b)), _cholmod_solve(f, imag(b)))
end

function ldiv!(
        fact::DefaultFactorization, b::AbstractVector
)
    n = fact.dim
    _check_rhs(b, n, "Vector length")
    _ldiv!(fact.fact, _mf_data(b), fact)
    return b
end

# UMFPACK factors only `Float64` and `ComplexF64`: `lu` of a `Float32` matrix widens it, and
# so does its solve. The result is converted back to the promoted type of the factorization
# and `b`, as the Accelerate extension does, so a `Float32` system returns `Float32`.
# A CHOLMOD factor goes through `_cholmod_solve`: its `\` throws `InexactError` on a complex
# load of the other precision (`ComplexF32` on a `Float64` factor).
function _default_backslash(fact::DefaultFactorization{T}, b::AbstractVector) where {T}
    S = float(promote_type(T, eltype(b)))
    return convert(Vector{S}, _factor_backslash(fact.fact, _mf_data(b)))
end

_factor_backslash(f, b) = f \ b
_factor_backslash(f::SparseArrays.CHOLMOD.Factor, b) = _cholmod_solve(f, b)

# `fact \ F` is `pde_solve(fact, F)`: a `Dual` load is split into its parts there
# (`_solve_by_parts`) and the Enzyme rules of `pde_solve` apply, which a direct call of
# `_default_backslash` has neither of.
pde_solve(fact::DefaultFactorization, F::AbstractVector) = _solve_by_parts(b -> _default_backslash(fact, b), F)

Base.:\(fact::DefaultFactorization, b::AbstractVector) = pde_solve(fact, b)

# Only an `:auto` factorization that chose CHOLMOD reaches this, and its `FType` holds the
# `lu(A)` type. `lu` throws for a singular `A` before the assignment, so the failed CHOLMOD
# factor stays in `fact` and refuses to solve.
function _fall_back_to_lu!(fact::DefaultFactorization, A::SparseMatrixCSC)
    fact.fact = lu(A)
    fact.ws = _umfpack_workspace(fact.fact)
    fact.sym = :symmetric
    return fact
end

# Recomputes the numeric factorization of `A` inside `fact`, reusing its symbolic one
# (fill-reducing ordering and elimination tree); `A` has the pattern of the matrix first
# factored. `refactor!` reaches it.
#
# A Cholesky (CHOLMOD) factorization, chosen by `sym = :auto` or `sym = :spd`, reads one
# triangle of `A`, so it refuses a matrix that is not Hermitian with an `ArgumentError`. It
# checks before it touches the factors, so `fact` still solves the previous matrix. The check
# allocates one `Vector{Int}` of length `n + 1`. An LU (UMFPACK) factorization takes any
# matrix of the same pattern.
#
# A factorization built with `sym = :auto` that chose CHOLMOD falls back to UMFPACK when `A`
# is Hermitian but not positive definite, as `_default_factorize` does. It then holds an LU
# factor, `fact.sym` becomes `:symmetric`, and `fact` solves `A`. From then on it takes any
# matrix of the same pattern, a fresh `:auto` fallback included. A singular `A` throws a
# `SingularException`, and `fact` then refuses to solve. An explicit `sym = :spd`
# factorization throws a `PosDefException` instead, and refuses to solve.
function _default_refactor!(fact::DefaultFactorization, A::SparseMatrixCSC)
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
            # moves the factorization to UMFPACK, as `_default_factorize` does.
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

function _default_solve(A::SparseMatrixCSC, F::AbstractVector; sym = :auto, kwargs...)
    return _form_solve(_default_factorize, A, F; sym = sym, kwargs...)
end

# A matrix that is not a `SparseMatrixCSC` lands here and the error names its type.
function _default_factorize(A; kwargs...)
    return _throw_unsupported_matrix("_default_factorize", A)
end

function _default_solve(A, ::Any; kwargs...)
    return _throw_unsupported_matrix("_default_solve", A)
end

# The element types SPQR, UMFPACK, CHOLMOD and Accelerate accept (UMFPACK widens the
# 32-bit ones).
const _BLASFloat = Union{Float32, Float64, ComplexF32, ComplexF64}

# The solve `:default` sends a non-square `A` to: sparse QR (`SparseArrays.SPQR`), exact if
# `A` is square and least-squares if overdetermined.
function _sparse_qr_solve(A::SparseMatrixCSC, F::AbstractVector; kwargs...)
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
