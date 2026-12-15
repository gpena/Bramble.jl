# ic_preconditioner.jl
#
# `ic_preconditioner`: zero-fill incomplete Cholesky (IC(0)) preconditioning for the symmetric
# positive definite matrices Bramble's forms assemble (gpena/Bramble.jl#1463).
#
# Serial and CSC only. The factor `L` keeps the sparsity pattern of the matrix's lower triangle
# in its own `colptr`, `rowval` and `nzval`; `src` maps each entry of `L` to the stored entry of
# the matrix it starts from (the lower triangle of a full matrix, or the stored triangle of a
# `Symmetric` or `Hermitian` wrapper), so a refactor gathers values and allocates nothing.
#
# The factorization is right-looking, column by column: column `j` is scaled by the square root
# of its pivot, then updates every later column `k` with a stored entry in row `k` of column `j`,
# keeping an update only where the pattern of `L` stores an entry (the zero-fill rule). `pos`
# maps a row to its slot in column `k`, so no search runs in the inner loop. A pivot that is not
# positive and finite throws: no diagonal shift is applied, since it would change the operator
# silently. Bramble's symmetrized diffusion and reaction matrices are M-matrices, for which
# IC(0) never breaks down (Meijerink and van der Vorst, 1977).

# IC(0) here is real: a complex `Hermitian` would need conjugates throughout.
const _IC0Wrapped = Union{Symmetric{<:Real, <:SparseMatrixCSC}, Hermitian{<:Real, <:SparseMatrixCSC}}

"""
    IC0Preconditioner{Tv, Ti}

Zero-fill incomplete Cholesky factor `L` of a symmetric positive definite `SparseMatrixCSC`,
built by [`ic_preconditioner`](@ref). `L` is lower triangular and has the sparsity pattern of
the matrix's lower triangle. `ldiv!(y, P, x)` and `ldiv!(P, x)` apply `(L Lᵀ)⁻¹`; `ic0!(P, A)`
refactors a matrix with the same sparsity pattern in place.

See also [`ic_preconditioner`](@ref).
"""
struct IC0Preconditioner{Tv, Ti <: Integer}
    n::Int
    colptr::Vector{Ti}
    rowval::Vector{Ti}
    nzval::Vector{Tv}
    src::Vector{Int}
    upper::Bool
    nnz::Int
    pos::Vector{Int}
end

@noinline function _throw_ic0(msg::String, j::Integer)
    throw(ArgumentError("ic_preconditioner: $msg in column $j"))
end

@noinline function _throw_ic0_pivot(piv, j::Integer)
    throw(
        ArgumentError(
        "ic_preconditioner: pivot $piv in column $j is not positive and finite, so the " *
        "matrix is not positive definite enough for IC(0); pass A + αI for a shift α > 0",
    ),
    )
end

@noinline function _throw_ic0_unsymmetric(d)
    throw(
        ArgumentError(
        "ic_preconditioner needs a symmetric matrix: A and transpose(A) differ by $d " *
        "relative to the largest entry. Dirichlet rows break the symmetry of an assembled " *
        "matrix; assemble with `symmetrize = true`, or wrap a matrix whose stored triangle " *
        "holds the operator in `Symmetric`.",
    ),
    )
end

@noinline function _throw_ic0_nonfinite(v, i::Integer, j::Integer)
    throw(ArgumentError("ic_preconditioner: the entry $v at ($i, $j) is not finite"))
end

# A NaN or Inf entry would make the symmetry check below pass vacuously, and one in the strict
# upper triangle of a full matrix is never read by the factorization, so all are refused first.
function _check_ic0_finite(A::SparseMatrixCSC)
    rows, vals = rowvals(A), nonzeros(A)
    @inbounds for j in axes(A, 2), p in nzrange(A, j)

        isfinite(vals[p]) || _throw_ic0_nonfinite(vals[p], rows[p], j)
    end
    return nothing
end

# A wrapper's entries outside its stored triangle are never read, so only the gathered ones count.
function _check_ic0_finite(P::IC0Preconditioner, S::SparseMatrixCSC)
    vals = nonzeros(S)
    @inbounds for j in 1:(P.n), p in P.colptr[j]:(P.colptr[j + 1] - 1)

        v = vals[P.src[p]]
        r, c = P.upper ? (j, Int(P.rowval[p])) : (Int(P.rowval[p]), j)
        isfinite(v) || _throw_ic0_nonfinite(v, r, c)
    end
    return nothing
end

# Entries compared to `sqrt(eps)` relative to the largest, so a matrix symmetric only to
# rounding passes, while the Dirichlet rows of an unsymmetrized matrix (9.5e-2 measured) do not.
function _check_ic0_symmetric(A::SparseMatrixCSC{Tv}) where {Tv}
    big = maximum(abs, nonzeros(A); init = zero(real(Tv)))
    d = maximum(abs, nonzeros(A - transpose(A)); init = zero(real(Tv)))
    d > sqrt(eps(real(float(Tv)))) * big && _throw_ic0_unsymmetric(d / big)
    return nothing
end

# The pattern of `L` and the gather map `src`. With `upper`, column `j` of `L` is row `j` of
# the upper triangle of `A`, collected by sweeping the columns of `A` in order.
function _ic0_setup(A::SparseMatrixCSC{Tv, Ti}, upper::Bool) where {Tv, Ti}
    n = size(A, 1)
    n == size(A, 2) || throw(DimensionMismatch("ic_preconditioner needs a square matrix, got $(size(A))"))
    acolptr, arowval = SparseArrays.getcolptr(A), rowvals(A)
    counts = zeros(Int, n + 1)
    @inbounds for c in 1:n
        prev = 0
        for p in acolptr[c]:(acolptr[c + 1] - 1)
            r = Int(arowval[p])
            r > prev || _throw_ic0("unsorted or repeated row indices", c)
            prev = r
            upper ? (r <= c && (counts[r + 1] += 1)) : (r >= c && (counts[c + 1] += 1))
        end
    end
    colptr = Vector{Ti}(undef, n + 1)
    colptr[1] = 1
    for j in 1:n
        colptr[j + 1] = colptr[j] + counts[j + 1]
    end
    m = Int(colptr[n + 1]) - 1
    rowval = Vector{Ti}(undef, m)
    src = Vector{Int}(undef, m)
    next = Int.(colptr[1:n])
    @inbounds for c in 1:n, p in acolptr[c]:(acolptr[c + 1] - 1)

        r = Int(arowval[p])
        j, i = upper ? (r, c) : (c, r)
        i >= j || continue
        rowval[next[j]] = i
        src[next[j]] = p
        next[j] += 1
    end
    @inbounds for j in 1:n
        (colptr[j] < colptr[j + 1] && rowval[colptr[j]] == j) || _throw_ic0("no stored diagonal entry", j)
    end
    return IC0Preconditioner(n, colptr, rowval, Vector{Tv}(undef, m), src, upper, SparseArrays.nnz(A), zeros(Int, n))
end

function _ic0_factor!(P::IC0Preconditioner, a::AbstractVector)
    colptr, rowval, nzval, src, pos = P.colptr, P.rowval, P.nzval, P.src, P.pos
    @inbounds for p in eachindex(nzval)
        nzval[p] = a[src[p]]
    end
    @inbounds for j in 1:(P.n)
        lo, hi = Int(colptr[j]), Int(colptr[j + 1]) - 1
        piv = nzval[lo]
        (piv > 0 && isfinite(piv)) || _throw_ic0_pivot(piv, j)
        ljj = sqrt(piv)
        nzval[lo] = ljj
        for p in (lo + 1):hi
            nzval[p] /= ljj
        end
        # Column k of L, for each row k below the diagonal of column j, loses L[i, j] L[k, j]
        # at every row i ≥ k it stores.
        for p in (lo + 1):hi
            k = rowval[p]
            lkj = nzval[p]
            for q in colptr[k]:(colptr[k + 1] - 1)
                pos[rowval[q]] = q
            end
            for q in p:hi
                t = pos[rowval[q]]
                t != 0 && (nzval[t] -= nzval[q] * lkj)
            end
            for q in colptr[k]:(colptr[k + 1] - 1)
                pos[rowval[q]] = 0
            end
        end
    end
    return P
end

# Every gathered entry of `A` sits where the pattern `P` was built from puts it.
function _ic0_same_pattern(P::IC0Preconditioner, A::SparseMatrixCSC)
    (size(A) == (P.n, P.n) && SparseArrays.nnz(A) == P.nnz) || return false
    acolptr, arowval = SparseArrays.getcolptr(A), rowvals(A)
    @inbounds for j in 1:(P.n), p in P.colptr[j]:(P.colptr[j + 1] - 1)

        r, c = P.upper ? (j, Int(P.rowval[p])) : (Int(P.rowval[p]), j)
        s = P.src[p]
        (acolptr[c] <= s < acolptr[c + 1] && arowval[s] == r) || return false
    end
    return true
end

"""
    ic0!(P::IC0Preconditioner, A::SparseMatrixCSC) -> IC0Preconditioner
    ic0!(P::IC0Preconditioner, A::Union{Symmetric, Hermitian}) -> IC0Preconditioner

Refactor `P` in place from `A`, which must have the sparsity pattern `P` was built from. Reads
the triangle `P` was built from and does not check `A` for symmetry. Allocation-free. Throws
`DimensionMismatch` for a different pattern and `ArgumentError` for a pivot that is not
positive and finite. A plain matrix is read in that triangle whatever `P` was built from, but
a `Symmetric` or `Hermitian` wrapper must store the same triangle: a `P` built from the lower
triangle (a plain matrix or `uplo = :L`) refuses a `uplo = :U` wrapper with an
`ArgumentError`, and the reverse.

See also [`ic_preconditioner`](@ref).
"""
function ic0!(P::IC0Preconditioner{Tv}, A::SparseMatrixCSC{Tv}) where {Tv}
    _ic0_same_pattern(P, A) ||
        throw(DimensionMismatch("ic0!: the sparsity pattern of A differs from the one P was built from"))
    return _ic0_factor!(P, nonzeros(A))
end

@noinline function _throw_ic0_uplo(upper::Bool)
    built, given = upper ? ("upper", "lower") : ("lower", "upper")
    throw(
        ArgumentError(
        "ic0!: P was built from the $built triangle, but A stores the $given triangle; wrap A " *
        "with uplo = :$(upper ? 'U' : 'L') or build a new preconditioner",
    ),
    )
end

function ic0!(P::IC0Preconditioner, A::_IC0Wrapped)
    (A.uplo == 'U') == P.upper || _throw_ic0_uplo(P.upper)
    return ic0!(P, parent(A))
end

function ldiv!(y::AbstractVector, P::IC0Preconditioner, x::AbstractVector)
    _ldiv_start!(y, P, x)
    colptr, rowval, nzval = P.colptr, P.rowval, P.nzval
    # L y = x, column by column
    @inbounds for j in 1:(P.n)
        lo = colptr[j]
        yj = y[j] / nzval[lo]
        y[j] = yj
        for p in (lo + 1):(colptr[j + 1] - 1)
            y[rowval[p]] -= nzval[p] * yj
        end
    end
    # Lᵀ y = y: row j of Lᵀ is column j of L
    @inbounds for j in (P.n):-1:1
        lo = colptr[j]
        s = y[j]
        for p in (lo + 1):(colptr[j + 1] - 1)
            s -= nzval[p] * y[rowval[p]]
        end
        y[j] = s / nzval[lo]
    end
    return y
end

# What the three incomplete factorizations share: size, element type and `ldiv!`/`\` entry.
const _IncompleteFactors = Union{ILU0Preconditioner, ILU0RowPreconditioner, IC0Preconditioner}

Base.size(P::_IncompleteFactors) = (P.n, P.n)
Base.size(P::_IncompleteFactors, d::Integer) = d <= 2 ? P.n : 1
Base.eltype(::Union{ILU0Preconditioner{Tv}, ILU0RowPreconditioner{Tv}, IC0Preconditioner{Tv}}) where {Tv} = Tv

# The checks and the copy that open every `ldiv!(y, P, x)`; the sweeps then work on `y`.
@inline function _ldiv_start!(y::AbstractVector, P::_IncompleteFactors, x::AbstractVector)
    (length(x) == P.n && length(y) == P.n) ||
        _throw_dimmismatch(P, x, y, "cannot divide a vector of length", "into one of length")
    Base.require_one_based_indexing(y, x)
    y === x || copyto!(y, x)
    return y
end

ldiv!(P::_IncompleteFactors, x::AbstractVector) = ldiv!(x, P, x)

function Base.:\(P::_IncompleteFactors, x::AbstractVector)
    return ldiv!(similar(x, promote_type(eltype(P), eltype(x))), P, x)
end

# The column-stored factors as a `SparseMatrixCSC`: for `IC0Preconditioner` `L`, for
# `ILU0Preconditioner` the strict lower part of the unit-diagonal `L` plus `U`. Tests use
# it.
function _ic_matrix(P::Union{ILU0Preconditioner, IC0Preconditioner})
    return SparseMatrixCSC(P.n, P.n, copy(P.colptr), copy(P.rowval), copy(P.nzval))
end

_ilu_matrix(P::ILU0Preconditioner) = _ic_matrix(P)

"""
    ic_preconditioner(A::AbstractMatrix) -> IC0Preconditioner
    ic_preconditioner(a::Union{BilinearForm, Bramble.GhostBilinearForm}; dirichlet = nothing,
                      dirichlet_components = nothing) -> IC0Preconditioner

Build a zero-fill incomplete Cholesky (IC(0)) preconditioner for the symmetric positive
definite matrix `A`, or for `a` assembled with the given Dirichlet conditions and symmetrized.
The result is ready to use as `LinearSolve`'s `Pl` with conjugate gradients.

IC(0) computes a lower triangular `L` with the sparsity pattern of `A`'s lower triangle, so
that `L Lᵀ` matches `A` on that pattern. It applies the same operator as
[`ilu_preconditioner`](@ref) on a symmetric matrix, with half the storage, and the
preconditioned system stays symmetric, as conjugate gradients needs. It runs serially.

`A` must be symmetric. A full matrix is checked when the preconditioner is built: entries of
`A` and `transpose(A)` may differ by up to `sqrt(eps)` relative to the largest entry, so a
matrix symmetric only to rounding passes. A matrix assembled with Dirichlet rows is not
symmetric until its columns are cleared as well; assemble it with `symmetrize = true`. A
`Symmetric` or `Hermitian` wrapper of a `SparseMatrixCSC` skips the check, and only its
stored triangle is read; a wrapper of any other matrix type is refused. A plain dense
`Matrix` and a CSR matrix are converted to `SparseMatrixCSC` first.

The entries must be real and floating-point (a `Float64`, a `Float32`, or a dual number of
either): an integer matrix throws an `ArgumentError` rather than being converted, so the
preconditioner keeps the caller's element type. A NaN or Inf among the entries read throws an
`ArgumentError` naming its position.

Every diagonal entry must be stored. A pivot that is not positive and finite throws an
`ArgumentError` naming the column; no shift is applied for you. To shift the diagonal, pass
`A + α * I` for some `α > 0`. The symmetrized diffusion and reaction matrices Bramble
assembles are M-matrices, on which IC(0) does not break down.

The form method assembles `a`, imposes the Dirichlet rows and symmetrizes the matrix, so it
factors the matrix of `assemble(a, l; dirichlet, dirichlet_components, symmetrize = true)`.

# Examples

```julia
A, F = assemble(a, l; dirichlet = :boundary => g, symmetrize = true)
P = ic_preconditioner(A)
sol = solve(LinearProblem(A, F), KrylovJL_CG(); Pl = P)

# Or, directly from the form:
P = ic_preconditioner(a; dirichlet = :boundary)
```

See also [`IC0Preconditioner`](@ref), [`ic0!`](@ref), [`ilu_preconditioner`](@ref),
[`symmetrize!`](@ref), [`assemble`](@ref).
"""
function ic_preconditioner(A::AbstractMatrix)
    return _ic0(_as_csc(A))
end

function ic_preconditioner(a::_AnyBilinearForm; dirichlet = nothing, dirichlet_components = nothing)
    A = _assembled_csc(a; dirichlet = dirichlet, dirichlet_components = dirichlet_components)
    A isa SparseMatrixCSC{<:Real} || _throw_unsupported_matrix("ic_preconditioner", A, _IC0_TAKES)
    labels, _ = _normalize_dirichlet(dirichlet)
    if !(labels === nothing || labels isa Tuple{})
        # the `symmetrize = true` kernel, with a zero load
        symmetrize!(A, zeros(eltype(A), size(A, 1)), test_space(a), labels...; components = dirichlet_components)
    end
    return _ic0(A)
end

const _IC0_TAKES = "a SparseMatrixCSC with real floating-point entries"

# `L` takes square roots, which an integer or rational element type cannot hold; converting
# the matrix instead would return a preconditioner of another element type than the caller's.
_ic0_eltype(::Type{<:Real}) = true
_ic0_eltype(::Type{<:Union{Integer, Rational}}) = false

_ic0(A) = _throw_unsupported_matrix("ic_preconditioner", A, _IC0_TAKES)

function _ic0(A::SparseMatrixCSC{<:Real})
    _ic0_eltype(eltype(A)) || _throw_unsupported_matrix("ic_preconditioner", A, _IC0_TAKES)
    P = _ic0_setup(A, false)
    _check_ic0_finite(A)
    _check_ic0_symmetric(A)
    return _ic0_factor!(P, nonzeros(A))
end

function _ic0(A::_IC0Wrapped)
    _ic0_eltype(eltype(A)) || _throw_unsupported_matrix("ic_preconditioner", A, _IC0_TAKES)
    S = parent(A)
    P = _ic0_setup(S, A.uplo == 'U')
    _check_ic0_finite(P, S)
    return _ic0_factor!(P, nonzeros(S))
end
