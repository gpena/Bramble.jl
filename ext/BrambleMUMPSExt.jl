module BrambleMUMPSExt

using Bramble: Bramble, MUMPSFactorization
using MUMPS:
             MUMPS,
             Mumps,
             associate_matrix!,
             associate_rhs!,
             factorize!,
             get_sol!,
             set_icntl!,
             set_cntl!,
             finalize!
using LinearAlgebra: LinearAlgebra, ldiv!, issymmetric
using SparseArrays: SparseArrays, SparseMatrixCSC

function _ensure_mpi_init()
    if isdefined(MUMPS, :MPI)
        if !MUMPS.MPI.Initialized()
            MUMPS.MPI.Init()
        end
    end
    return nothing
end

const MUMPSControls = Tuple{Vector{Pair{Int, Int}}, Vector{Pair{Int, Float64}}}

# `auto` holds the icntl and cntl of a `sym = :auto` request (`nothing` otherwise), so a
# refactorization can repeat the SYM = 1 to SYM = 2 fallback; `failure` holds the exception
# of a refused refactorization until one succeeds, and every solve rethrows it.
mutable struct ConcreteMUMPSFactorization{T, TR, P} <: MUMPSFactorization{T}
    mumps::Mumps{T, TR, P}
    sym::Int
    dim::Int
    auto::Union{Nothing, MUMPSControls}
    failure::Union{Nothing, Exception}

    # MUMPS.jl registers no finalizer, so the fact frees whichever instance it holds once
    # unreachable or on `finalize(fact)`; `finalize!` is idempotent
    function ConcreteMUMPSFactorization(
            mumps::Mumps{T, TR, P}, sym, dim, auto, failure
    ) where {T, TR, P}
        fact = new{T, TR, P}(mumps, sym, dim, auto, failure)
        return finalizer(_free_mumps!, fact)
    end
end

# Julia runs pending finalizers at exit after MPI.jl's atexit hook has finalized MPI, and
# a MUMPS call then aborts the process; the exiting process gives the memory back anyway.
function _free_mumps!(fact::ConcreteMUMPSFactorization)
    isdefined(MUMPS, :MPI) && MUMPS.MPI.Finalized() && return nothing
    finalize!(fact.mumps)
    return nothing
end

_controls(c, ::Type{V}) where {V} = c === nothing ? Pair{Int, V}[] : [Int(k) => V(v) for (k, v) in c]

for T in (:ConcreteMUMPSFactorization,)
    @eval begin
        Base.size(fact::$T) = (fact.dim, fact.dim)
        Base.size(fact::$T, d::Integer) = d <= 2 ? fact.dim : 1

        # Disambiguates the two equally specific candidates for a `VectorElement` destination:
        # Bramble's generic `ldiv!(::VectorElement, ::Factorization, ::AbstractVector)` and
        # the `ldiv!(::AbstractVector, ::$T, ::AbstractVector)` of this extension.
        # `VectorElement <: AbstractVector` and `$T <: Factorization`, so neither is more
        # specific and `ldiv!(uₕ, fact, F)` would otherwise be an ambiguity error. Takes
        # Bramble's method, so a `Dual` load (`BrambleForwardDiffExt`) is split into parts
        # the same way on every backend.
        function LinearAlgebra.ldiv!(
                uₕ::Bramble.VectorElement, fact::$T, b::AbstractVector
        )
            return invoke(
                ldiv!, Tuple{Bramble.VectorElement, LinearAlgebra.Factorization, AbstractVector},
                uₕ, fact, b)
        end

        # `LinearAlgebra` defines `\(::Factorization{T}, ::Vector{Complex{T}})` for real
        # factorizations against a complex right-hand side, and `$T <: Factorization`, so
        # that method and the `\` of this extension are equally specific for a complex
        # vector -- the call would be ambiguous without this one.
        function Base.:\(
                fact::$T{S}, b::Vector{Complex{S}}
        ) where {S <: Union{Float32, Float64}}
            return complex.(fact \ real(b), fact \ imag(b))
        end
    end
end

_mumps_val_type(::Type{T}) where {T <: Union{Float32, Float64, ComplexF32, ComplexF64}} = T
_mumps_val_type(::Type{<:Integer}) = Float64
_mumps_val_type(::Type{<:Real}) = Float64
_mumps_val_type(::Type{<:Complex}) = ComplexF64

function _mumps_sym_flag(A::AbstractMatrix, sym)
    if sym === :auto
        if issymmetric(A)
            return 1
        else
            return 0
        end
    elseif sym === :spd || sym === :definite || sym == 1
        return 1
    elseif sym === :symmetric || sym == 2
        return 2
    elseif sym === :unsymmetric || sym == 0
        return 0
    else
        throw(
            ArgumentError(
            "Unknown MUMPS symmetry option: $sym. Expected :auto, :spd, :symmetric, or :unsymmetric.",
        ),
        )
    end
end

# The exception for a failed MUMPS call (`INFOG(1) < 0`): -10 is a numerically singular
# matrix, anything else a generic error naming `phase` and both INFOG codes.
function _mumps_error(mumps::Mumps, phase::AbstractString)
    code, info = mumps.infog[1], mumps.infog[2]
    code == -10 && return LinearAlgebra.SingularException(Int(info))
    return ErrorException("MUMPS $phase failed: INFOG(1) = $code, INFOG(2) = $info")
end

_wrong_spd_guess(mumps::Mumps) = mumps.infog[1] == -10 || mumps.infog[12] > 0

function Bramble._mumps_factorize(
        A::SparseMatrixCSC; sym = :auto, icntl = nothing, cntl = nothing
)
    _ensure_mpi_init()

    sym_flag = _mumps_sym_flag(A, sym)
    Tv = _mumps_val_type(eltype(A))
    A_mat = convert(SparseMatrixCSC{Tv, Int}, A)
    m, n = size(A_mat)
    m == n || throw(DimensionMismatch("Matrix must be square for direct sparse solve, got $(m)×$(n)"))

    mumps = Mumps{Tv}(sym_flag)
    # No MUMPS output: its error, diagnostic and info streams (ICNTL(1) to (3)) closed, and
    # print level (ICNTL(4)) 0. MUMPS.jl's `suppress_display!` sets the level to 1 only,
    # which still prints every error return; each one becomes an exception here, and the
    # `:auto` SPD guess below fails on purpose for an indefinite matrix.
    for k in 1:4
        set_icntl!(mumps, k, 0; displaylevel = 0)
    end

    if icntl !== nothing
        for (k, v) in icntl
            set_icntl!(mumps, Int(k), Int(v); displaylevel = 0)
        end
    end
    if cntl !== nothing
        for (k, v) in cntl
            set_cntl!(mumps, Int(k), Float64(v); displaylevel = 0)
        end
    end

    associate_matrix!(mumps, A_mat)
    factorize!(mumps)
    # INFOG(1) = -10 is a zero pivot and INFOG(12) > 0 counts negative ones: under `:auto`
    # either shows the SYM = 1 guess was wrong, so factor again with pivoted LDLᵀ (SYM = 2).
    if sym === :auto && sym_flag == 1 && _wrong_spd_guess(mumps)
        finalize!(mumps)
        return Bramble._mumps_factorize(A; sym = 2, icntl = icntl, cntl = cntl)
    end
    if mumps.infog[1] < 0
        err = _mumps_error(mumps, "factorization")
        finalize!(mumps)
        throw(err)
    end

    auto = sym === :auto ? (_controls(icntl, Int), _controls(cntl, Float64)) : nothing
    return ConcreteMUMPSFactorization(mumps, sym_flag, n, auto, nothing)
end

function LinearAlgebra.ldiv!(
        x::AbstractVector, fact::ConcreteMUMPSFactorization{T}, b::AbstractVector
) where {T}
    n = fact.dim
    Bramble._check_rhs(b, n)
    Bramble._check_rhs(x, n, "Output vector length")

    _check_usable(fact)
    # `fact` stays rooted through the ccall, so its finalizer cannot free the instance
    GC.@preserve fact begin
        associate_rhs!(fact.mumps, b)
        fact.mumps.job = MUMPS.SOLVE
        MUMPS.invoke_mumps!(fact.mumps)
        get_sol!(x, fact.mumps)
    end
    return x
end

function LinearAlgebra.ldiv!(
        fact::ConcreteMUMPSFactorization{T}, b::AbstractVector
) where {T}
    n = fact.dim
    Bramble._check_rhs(b, n, "Vector length")

    _check_usable(fact)
    # `fact` stays rooted through the ccall, so its finalizer cannot free the instance
    GC.@preserve fact begin
        associate_rhs!(fact.mumps, b)
        fact.mumps.job = MUMPS.SOLVE
        MUMPS.invoke_mumps!(fact.mumps)
        get_sol!(b, fact.mumps)
    end
    return b
end

function _mumps_backslash(fact::ConcreteMUMPSFactorization{T}, b::AbstractVector) where {T}
    x = similar(b, promote_type(T, eltype(b)))
    return ldiv!(x, fact, b)
end

# `fact \ F` is `pde_solve(fact, F)`: a `Dual` load is split into its parts there, which a
# direct call of `_mumps_backslash` does not do. The generic `pde_solve(::Factorization, F)`
# calls `\`, so this method must not.
function Bramble.pde_solve(fact::ConcreteMUMPSFactorization, F::AbstractVector)
    return Bramble._solve_by_parts(b -> _mumps_backslash(fact, b), F)
end

Base.:\(fact::ConcreteMUMPSFactorization, b::AbstractVector) = Bramble.pde_solve(fact, b)

# A finalized instance makes every MUMPS.jl call a silent no-op, so refuse it here
function _check_usable(fact::ConcreteMUMPSFactorization)
    MUMPS.is_finalized(fact.mumps) && throw(
        ArgumentError("the MUMPS factorization was finalized and its factors freed"),
    )
    fact.failure === nothing || throw(fact.failure)
    return nothing
end

function Bramble._mumps_solve(
        A::SparseMatrixCSC, F::AbstractVector; sym = :auto, icntl = nothing, cntl = nothing
)
    return Bramble._form_solve(
        Bramble._mumps_factorize, A, F; sym = sym, icntl = icntl, cntl = cntl)
end

# `_form_solve` frees the MUMPS instance once the solve returns.
Bramble._release!(fact::ConcreteMUMPSFactorization) = finalize(fact)

function Bramble.mumps_refactor!(fact::ConcreteMUMPSFactorization{T}, A::SparseMatrixCSC) where {T}
    Bramble._check_refactor_size(A, fact.dim)
    MUMPS.is_finalized(fact.mumps) && throw(
        ArgumentError("the MUMPS factorization was finalized and its factors freed"),
    )
    # Refused before `_refactor_instance!` associates `A`: the factors and `failure` stay
    # as they were, so `fact` still solves the previous system. `issymmetric` is the test
    # since SYM = 1 and 2 mean Aᵀ = A, so a complex-symmetric refactorization stays allowed
    fact.sym != 0 && !issymmetric(A) &&
        throw(
            ArgumentError(
            "the MUMPS factorization is symmetric (SYM = $(fact.sym)) and the matrix is not; " *
            "factorize with `sym = :unsymmetric` to refactorize an unsymmetric matrix",
        ),
        )
    A_mat = convert(SparseMatrixCSC{T, Int}, A)
    GC.@preserve fact _refactor_instance!(fact, A_mat)
    return fact
end

function _refactor_instance!(fact::ConcreteMUMPSFactorization, A_mat::SparseMatrixCSC)
    associate_matrix!(fact.mumps, A_mat)
    fact.mumps.job = MUMPS.FACTOR
    MUMPS.invoke_mumps!(fact.mumps)
    mumps = fact.mumps
    if fact.auto !== nothing && fact.sym == 1 && _wrong_spd_guess(mumps)
        # The `:auto` fallback of `_mumps_factorize`: a fresh SYM = 2 instance with the
        # caller's controls replaces the SYM = 1 one. `sym2` takes the old instance in
        # exchange, so its finalizer never frees the one `fact` now holds
        try
            icntl, cntl = fact.auto
            sym2 = Bramble._mumps_factorize(A_mat; sym = 2, icntl = icntl, cntl = cntl)
            fact.mumps, sym2.mumps, fact.sym = sym2.mumps, mumps, 2
            finalize(sym2)
        catch err
            fact.failure = err
            rethrow()
        end
    elseif mumps.infog[1] < 0
        # The factors are unusable until a refactorization succeeds; `ldiv!` refuses them
        fact.failure = _mumps_error(mumps, "refactorization")
        throw(fact.failure)
    end
    fact.failure = nothing
    return fact
end

function LinearAlgebra.factorize(A::SparseMatrixCSC, ::Type{<:MUMPSFactorization}; kwargs...)
    return Bramble._mumps_factorize(A; kwargs...)
end

end
