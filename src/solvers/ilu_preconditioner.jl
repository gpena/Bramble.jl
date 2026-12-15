# ilu_preconditioner.jl
#
# `ilu_preconditioner`: zero-fill incomplete LU (ILU(0)) preconditioning for the unsymmetric,
# convection-dominated matrices Bramble's SBP forms assemble, where algebraic multigrid does
# not degrade gracefully (gpena/Bramble.jl#244). Written here, in core, with no dependency:
# the factors share `A`'s sparsity pattern, so one `nzval` vector holds the strict lower part
# of the unit-diagonal `L` and the whole of `U`, as in any in-place ILU(0). Rows within each
# column must be sorted, which `SparseMatrixCSC` guarantees for matrices built by `sparse` and
# by `assemble`.
#
# The factorization is the column-oriented (left-looking) variant: column `j` is updated by
# every earlier column `k` that has a stored entry in row `k` of column `j`, and an update is
# kept only where `A` stores an entry (the zero-fill rule). `pos` maps a row to its slot in the
# current column, so no search runs in the inner loop.

"""
    ILU0Preconditioner{Tv, Ti}

Zero-fill incomplete LU factors of a square `SparseMatrixCSC`, built by
[`ilu_preconditioner`](@ref). `ldiv!(y, P, x)` and `ldiv!(P, x)` apply `(LU)⁻¹`; `ilu0!(P, A)`
refactors a matrix with the same sparsity pattern in place.

See also [`ilu_preconditioner`](@ref).
"""
struct ILU0Preconditioner{Tv, Ti <: Integer}
    n::Int
    colptr::Vector{Ti}
    rowval::Vector{Ti}
    nzval::Vector{Tv}
    diagptr::Vector{Ti}
    pos::Vector{Int}
end

Base.size(P::ILU0Preconditioner) = (P.n, P.n)
Base.size(P::ILU0Preconditioner, d::Integer) = d <= 2 ? P.n : 1
Base.eltype(::ILU0Preconditioner{Tv}) where {Tv} = Tv

@noinline function _throw_ilu0(msg::String, j::Integer)
    throw(ArgumentError("ilu_preconditioner: $msg in column $j"))
end

function _ilu0_setup(A::SparseMatrixCSC{Tv, Ti}) where {Tv, Ti}
    n = size(A, 1)
    n == size(A, 2) || throw(DimensionMismatch("ilu_preconditioner needs a square matrix, got $(size(A))"))
    colptr = copy(SparseArrays.getcolptr(A))
    rowval = copy(rowvals(A))
    diagptr = Vector{Ti}(undef, n)
    @inbounds for j in 1:n
        d = zero(Ti)
        prev = 0
        for p in colptr[j]:(colptr[j + 1] - 1)
            i = rowval[p]
            i > prev || _throw_ilu0("unsorted or repeated row indices", j)
            prev = i
            i == j && (d = Ti(p))
        end
        d == 0 && _throw_ilu0("no stored diagonal entry", j)
        diagptr[j] = d
    end
    return colptr, rowval, diagptr
end

function _ilu0_factor!(P::ILU0Preconditioner{Tv}, a::AbstractVector{Tv}) where {Tv}
    colptr, rowval, nzval, diagptr, pos = P.colptr, P.rowval, P.nzval, P.diagptr, P.pos
    copyto!(nzval, a)
    @inbounds for j in 1:(P.n)
        lo, hi = colptr[j], colptr[j + 1] - 1
        for p in lo:hi
            pos[rowval[p]] = p
        end
        dj = diagptr[j]
        # `U` part of column j, top to bottom: each entry is final before it updates the rows below.
        for p in lo:(dj - 1)
            k = rowval[p]
            ukj = nzval[p]
            for q in (diagptr[k] + 1):(colptr[k + 1] - 1)
                t = pos[rowval[q]]
                t != 0 && (nzval[t] -= nzval[q] * ukj)
            end
        end
        piv = nzval[dj]
        iszero(piv) && _throw_ilu0("zero pivot", j)
        for p in (dj + 1):hi
            nzval[p] /= piv
        end
        for p in lo:hi
            pos[rowval[p]] = 0
        end
    end
    return P
end

"""
    ilu0!(P::ILU0Preconditioner, A::SparseMatrixCSC) -> ILU0Preconditioner
    ilu0!(P::ILU0RowPreconditioner, A::SparseMatrixCSC) -> ILU0RowPreconditioner
    ilu0!(P::ILU0RowPreconditioner, A::SparseMatrixCSR) -> ILU0RowPreconditioner

Refactor `P` in place from `A`, which must have the sparsity pattern `P` was built from,
in the same storage: a preconditioner built from a `SparseMatrixCSC` refactors only from
one, and one built from a one-based `SparseMatrixCSR` (the third method, which needs
SparseMatricesCSR.jl loaded) only from a one-based `SparseMatrixCSR`. A zero-based
`SparseMatrixCSR` is converted to `SparseMatrixCSC` first, as when building, so it counts as
CSC storage. Allocation-free, except for that conversion. Throws `DimensionMismatch` for a
different pattern or size, `ArgumentError` for the same pattern in the other storage, and
`ArgumentError` for a zero pivot.

See also [`ilu_preconditioner`](@ref).
"""
function ilu0!(P::ILU0Preconditioner{Tv}, A::SparseMatrixCSC{Tv}) where {Tv}
    (size(A) == (P.n, P.n) && SparseArrays.getcolptr(A) == P.colptr && rowvals(A) == P.rowval) ||
        throw(DimensionMismatch("ilu0!: the sparsity pattern of A differs from the one P was built from"))
    return _ilu0_factor!(P, nonzeros(A))
end

function ldiv!(y::AbstractVector, P::ILU0Preconditioner, x::AbstractVector)
    (length(x) == P.n && length(y) == P.n) ||
        _throw_dimmismatch(P, x, y, "cannot divide a vector of length", "into one of length")
    Base.require_one_based_indexing(y, x)
    y === x || copyto!(y, x)
    colptr, rowval, nzval, diagptr = P.colptr, P.rowval, P.nzval, P.diagptr
    @inbounds for j in 1:(P.n)
        yj = y[j]
        for p in (diagptr[j] + 1):(colptr[j + 1] - 1)
            y[rowval[p]] -= nzval[p] * yj
        end
    end
    @inbounds for j in (P.n):-1:1
        yj = y[j] / nzval[diagptr[j]]
        y[j] = yj
        for p in colptr[j]:(diagptr[j] - 1)
            y[rowval[p]] -= nzval[p] * yj
        end
    end
    return y
end

ldiv!(P::ILU0Preconditioner, x::AbstractVector) = ldiv!(x, P, x)

function Base.:\(P::ILU0Preconditioner{Tv}, x::AbstractVector) where {Tv}
    return ldiv!(similar(x, promote_type(Tv, eltype(x))), P, x)
end

"""
    ilu_preconditioner(A::AbstractMatrix; policy = CpuSerial()) -> ILU0Preconditioner or ILU0RowPreconditioner
    ilu_preconditioner(a::Union{BilinearForm, Bramble.GhostBilinearForm}; dirichlet = nothing,
                        dirichlet_components = nothing, policy = execution_policy(trial_space(a)))
                        -> ILU0Preconditioner or ILU0RowPreconditioner

Build a zero-fill incomplete LU (ILU(0)) preconditioner for the matrix `A` -- or for `a`
assembled with the given Dirichlet conditions -- ready to use directly as `LinearSolve`'s
`Pl`.

Convection-dominated forms (advection large relative to diffusion) assemble unsymmetric
matrices far from an M-matrix, where algebraic multigrid ([`amg_preconditioner`](@ref)) does
not degrade gracefully: measured on a 2D convection-diffusion system with diffusion `1e-2`
against unit advection, `ruge_stuben` AMG failed to converge in 2000 GMRES iterations while
ILU(0) converged in 18 (gpena/Bramble.jl#244). ILU(0) reuses `A`'s own sparsity pattern for
its factors, so it has no fill-in parameter to tune and is cheap to build, at the cost of a
weaker preconditioner than a tuned incomplete factorization on harder systems.

The `BilinearForm` method matches `assemble(a::BilinearForm; ...)`'s own default and does not
symmetrize; ILU(0) does not assume symmetry, so this is the natural entry point for the
unsymmetric, convection-dominated forms this preconditioner targets.

`policy` picks the engine. For a `SparseMatrixCSC`, or a dense matrix converted to one, the
result under `CpuSerial`, `CpuThreaded` and any other policy is an
[`ILU0Preconditioner`](@ref), factored and applied serially in natural order. Under
`CpuPolyester` and `CpuThreadTeams` it is an [`ILU0RowPreconditioner`](@ref): the rows are
grouped into levels that depend only on earlier ones, and a level with enough rows runs on
every thread. Both give the same factors and the same `ldiv!`, bit for bit. The matrix
method defaults to `CpuSerial()`; the form method takes the policy of the form's trial
space (of the padded space for a ghost form).

A one-based `SparseMatrixCSR` (what a form on a [`csr_backend`](@ref) assembles; needs
SparseMatricesCSR.jl loaded) is factored as it is stored, with no copy to CSC, and always
gives an `ILU0RowPreconditioner`: its rows stay in natural order and run serially under
every policy except `CpuPolyester` and `CpuThreadTeams`, which thread its levels as above.
A zero-based `SparseMatrixCSR` is converted to `SparseMatrixCSC` first.

The factors keep the matrix's element type, so a matrix of integer entries (`Integer`, `Bool`
included, or `Complex` of either) is refused with an `ArgumentError` under every policy and
storage; convert it with `float` first. A `Rational` matrix factors exactly.

A form on ghost spaces ([`GhostGridSpace`](@ref)) is assembled to its reduced matrix,
`assemble(a; dirichlet, dirichlet_components)`, and factorised as any other.

# Examples

```julia
A = assemble(a; dirichlet = :boundary)
P = ilu_preconditioner(A)
sol = solve(LinearProblem(A, F), KrylovJL_GMRES(); Pl = P)

# Or, directly from the form:
uₕ = solve(a, l; dirichlet = bcs, preconditioner = :ilu0, solver = KrylovJL_GMRES())
```

See also [`ILU0Preconditioner`](@ref), [`ILU0RowPreconditioner`](@ref), [`ilu0!`](@ref), [`amg_preconditioner`](@ref), [`linear_problem`](@ref), [`assemble`](@ref).
"""
function ilu_preconditioner(A::AbstractMatrix; policy::ExecutionPolicy = CpuSerial())
    C = _as_csc(A)
    _check_ilu0_eltype(C)
    return _ilu_for(C, policy)
end

function ilu_preconditioner(
        a::_AnyBilinearForm; dirichlet = nothing, dirichlet_components = nothing,
        policy::ExecutionPolicy = _default_policy(a)
)
    # through the matrix method, so a one-based CSR matrix reaches its row-engine method
    return ilu_preconditioner(assemble(a; dirichlet = dirichlet, dirichlet_components = dirichlet_components);
        policy = policy)
end

# `CpuPolyester` and `CpuThreadTeams` get the row engine (solvers/ilu_rows.jl); every other
# policy keeps the serial column factors and natural-order sweeps.
_ilu_for(A, ::ExecutionPolicy) = _ilu0(A)
_ilu_for(A, policy::Union{CpuPolyester, CpuThreadTeams}) = _ilu0_rows(A, policy)

_ilu0(A) = _throw_unsupported_matrix("ilu_preconditioner", A)

# The factors live in a buffer of `A`'s element type, which an integer type cannot hold once
# ILU(0) divides; factoring in `float` instead would return a preconditioner of another
# element type than the caller's. `Complex{Int}` fails the same way; a `Rational` matrix
# factors exactly. Every engine, the CSR one included, refuses through this check.
_ilu0_integer(::Type) = false
_ilu0_integer(::Type{<:Union{Integer, Complex{<:Integer}}}) = true

function _check_ilu0_eltype(A)
    _ilu0_integer(eltype(A)) &&
        _throw_unsupported_matrix("ilu_preconditioner", A, "a matrix with non-integer entries")
    return nothing
end

function _ilu0(A::SparseMatrixCSC)
    colptr, rowval, diagptr = _ilu0_setup(A)
    P = ILU0Preconditioner(
        size(A, 1), colptr, rowval, similar(nonzeros(A)), diagptr, zeros(Int, size(A, 1))
    )
    return _ilu0_factor!(P, nonzeros(A))
end

# The factors as one matrix: the strict lower part of the unit-diagonal `L` plus `U`.
function _ilu_matrix(P::ILU0Preconditioner)
    return SparseMatrixCSC(P.n, P.n, copy(P.colptr), copy(P.rowval), copy(P.nzval))
end
