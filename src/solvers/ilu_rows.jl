# ilu_rows.jl
#
# `ILU0RowPreconditioner`: ILU(0) stored by rows, factored and applied level by level so that
# `CpuPolyester` and `CpuThreadTeams` can run the rows of one level on several threads
# (gpena/Bramble.jl#1462).
#
# The levels come from the sparsity pattern alone. A row's forward level is one more than the
# highest forward level among the columns of its strict lower part, so every row it reads in
# the factorization and the forward sweep belongs to an earlier level; backward levels do the
# same from the strict upper part, from the last row up. The rows of each forward level sit
# next to each other in memory, and `perm` gathers the source matrix's values into that
# layout, so a refactor is a gather followed by the factorization.
#
# The factorization is the row (IKJ) variant with a two-pointer merge over the sorted columns
# of row `i` and row `k`. Each entry receives the same subtractions, in the same order, as in
# the column code of `ILU0Preconditioner`, so the factors and both sweeps agree with it bit
# for bit, whatever the split of a level into bands.
#
# The band kernels take `out` (the array they write) first, then plain arrays and integers,
# the shape the `_run_bands!` Enzyme rules take.

# Rows per thread a level needs before it runs in a threaded region; below that the caller
# runs the level alone.
const _ILU_GRAIN = 32

"""
    ILU0RowPreconditioner{Tv, P <: CpuPolicy}

Zero-fill incomplete LU factors stored by rows, built by [`ilu_preconditioner`](@ref) under
`CpuPolyester` or `CpuThreadTeams`, and from a one-based `SparseMatrixCSR` under any policy.
Under those two policies the rows are grouped into levels from the sparsity pattern: no row
reads another row of its own level, so the rows of a large level are factored and solved on
several threads, and the result does not depend on how a level is split. Under any other
policy a CSR matrix keeps its rows in natural order and runs serially. The factors and
`ldiv!` agree bit for bit with those of [`ILU0Preconditioner`](@ref).

`ldiv!(y, P, x)` and `ldiv!(P, x)` apply `(LU)⁻¹`; `ilu0!(P, A)` refactors a matrix with the
same sparsity pattern in place. Both allocate nothing on a warm call.

See also [`ilu_preconditioner`](@ref), [`ilu0!`](@ref).
"""
struct ILU0RowPreconditioner{Tv, P <: CpuPolicy}
    n::Int
    rlo::Vector{Int}      # row i holds slots rlo[i]:rhi[i], columns ascending
    rhi::Vector{Int}
    colval::Vector{Int}
    nzval::Vector{Tv}
    diagptr::Vector{Int}
    perm::Vector{Int}     # slot q holds the source value at perm[q]
    nsrc::Int             # the largest entry of perm: a value vector needs this many
    lptr::Vector{Int}     # forward level l is lrows[lptr[l]:(lptr[l + 1] - 1)]
    lrows::Vector{Int}
    uptr::Vector{Int}     # backward level l is urows[uptr[l]:(uptr[l + 1] - 1)]
    urows::Vector{Int}
    policy::P
    grain::Int
end

@noinline function _throw_ilu0_row(msg::String, i::Integer)
    throw(ArgumentError("ilu_preconditioner: $msg in row $i"))
end

# Whether a policy runs the wide levels of the row engine in threaded regions.
@inline _ilu_rows_threaded(::CpuPolicy) = false
@inline _ilu_rows_threaded(::Union{CpuPolyester, CpuThreadTeams}) = true

@inline function _ilu_level_threaded(policy, len::Int, grain::Int)
    nt = Threads.nthreads()
    # `len ÷ nt >= grain` is `len >= grain * nt` without the overflow of a huge `grain`.
    return _ilu_rows_threaded(policy) && nt > 1 && len ÷ nt >= grain
end

# Group the rows by level: level l is rows[ptr[l]:(ptr[l + 1] - 1)], each in ascending order.
function _ilu_levels(lev::Vector{Int})
    nl = isempty(lev) ? 0 : maximum(lev)
    ptr = zeros(Int, nl + 1)
    for l in lev
        ptr[l + 1] += 1
    end
    ptr[1] = 1
    for l in 1:nl
        ptr[l + 1] += ptr[l]
    end
    next = ptr[1:nl]
    rows = Vector{Int}(undef, length(lev))
    for i in eachindex(lev)
        rows[next[lev[i]]] = i
        next[lev[i]] += 1
    end
    return ptr, rows
end

# The slot of each row's diagonal entry in the layout `_ilu0_rows` takes, which row `i`
# reads from `rowptr[i]`. Throws unless every row's columns ascend strictly within `1:n` and
# include the diagonal, and row 1 starts within `colval`. The CSR extension's natural-order
# builder shares it.
function _ilu_row_diagonals(n::Integer, rowptr::AbstractVector{<:Integer}, colval::AbstractVector{<:Integer})
    1 <= rowptr[1] <= rowptr[n + 1] || throw(DimensionMismatch(
        "ilu_preconditioner: the row pointers do not match $n rows of $(length(colval)) entries"))
    diag = zeros(Int, n)
    for i in 1:n
        prev = 0
        for p in rowptr[i]:(rowptr[i + 1] - 1)
            j = Int(colval[p])
            (j > prev && j <= n) || _throw_ilu0_row("unsorted, repeated or out-of-range column indices", i)
            prev = j
            j == i && (diag[i] = p)
        end
        diag[i] == 0 && _throw_ilu0_row("no stored diagonal entry", i)
    end
    return diag
end

"""
    _ilu0_rows(A::SparseMatrixCSC, policy::CpuPolicy; grain = _ILU_GRAIN) -> ILU0RowPreconditioner
    _ilu0_rows(n, rowptr, colval, src, a, policy::CpuPolicy; grain = _ILU_GRAIN) -> ILU0RowPreconditioner

The row engine's ILU(0) of `A`, under any CPU policy. A level enters a threaded region only
under `CpuPolyester` or `CpuThreadTeams`, and only when it has at least `grain` rows per
thread; every other policy runs the whole engine on the caller.

The second method takes the pattern by rows, one-based: row `i` has the columns
`colval[rowptr[i]:(rowptr[i + 1] - 1)]`, ascending, and slot `p` of that layout takes the
value `a[src[p]]`. Row 1 may start past slot 1, as in a `SparseMatrixCSR`.
"""
function _ilu0_rows(A::SparseMatrixCSC, policy::CpuPolicy; grain::Integer = _ILU_GRAIN)
    colptr, rowval, _ = _ilu0_setup(A)
    n = size(A, 1)
    m = length(rowval)
    # The transpose of the pattern: walking the columns in order leaves each row's columns
    # ascending, and `src` records where in `A`'s values each entry came from.
    rowptr = zeros(Int, n + 1)
    for p in 1:m
        rowptr[rowval[p] + 1] += 1
    end
    rowptr[1] = 1
    for i in 1:n
        rowptr[i + 1] += rowptr[i]
    end
    next = rowptr[1:n]
    colval = Vector{Int}(undef, m)
    src = Vector{Int}(undef, m)
    for j in 1:n, p in colptr[j]:(colptr[j + 1] - 1)

        q = next[rowval[p]]
        colval[q] = j
        src[q] = p
        next[rowval[p]] = q + 1
    end
    return _ilu0_rows(n, rowptr, colval, src, nonzeros(A), policy; grain = grain)
end

_ilu0_rows(A, policy::CpuPolicy; grain::Integer = _ILU_GRAIN) = _throw_unsupported_matrix("ilu_preconditioner", A)

function _ilu0_rows(n::Integer, rowptr::AbstractVector{<:Integer}, colval::AbstractVector{<:Integer},
        src::AbstractVector{<:Integer}, a::AbstractVector{Tv}, policy::CpuPolicy;
        grain::Integer = _ILU_GRAIN) where {Tv}
    grain >= 1 || throw(ArgumentError("ilu_preconditioner needs grain >= 1, got $grain"))
    length(rowptr) == n + 1 && length(colval) == length(src) == rowptr[n + 1] - 1 ||
        throw(DimensionMismatch("ilu_preconditioner: the row pointers do not match $n rows of $(length(colval)) entries"))
    Base.require_one_based_indexing(a)
    length(a) >= length(src) ||
        throw(DimensionMismatch("ilu_preconditioner: $(length(a)) values for $(length(src)) entries"))
    for p in eachindex(src)
        1 <= src[p] <= length(a) ||
            throw(ArgumentError("ilu_preconditioner: entry $p takes value $(src[p]), outside the $(length(a)) values"))
    end
    diag = _ilu_row_diagonals(n, rowptr, colval)
    lev = ones(Int, n)
    for i in 1:n, p in rowptr[i]:(diag[i] - 1)

        lev[i] = max(lev[i], lev[colval[p]] + 1)
    end
    lptr, lrows = _ilu_levels(lev)
    fill!(lev, 1)
    for i in n:-1:1, p in (diag[i] + 1):(rowptr[i + 1] - 1)

        lev[i] = max(lev[i], lev[colval[p]] + 1)
    end
    uptr, urows = _ilu_levels(lev)
    # Lay the rows out in forward-level order; slots before `rowptr[1]` belong to no row.
    m = rowptr[n + 1] - rowptr[1]
    rlo, rhi, diagptr = zeros(Int, n), zeros(Int, n), zeros(Int, n)
    cv, perm = Vector{Int}(undef, m), Vector{Int}(undef, m)
    q = 0
    for i in lrows
        rlo[i] = q + 1
        for p in rowptr[i]:(rowptr[i + 1] - 1)
            q += 1
            cv[q] = colval[p]
            perm[q] = src[p]
            p == diag[i] && (diagptr[i] = q)
        end
        rhi[i] = q
    end
    P = ILU0RowPreconditioner(Int(n), rlo, rhi, cv, Vector{Tv}(undef, m), diagptr, perm,
        isempty(perm) ? 0 : maximum(perm), lptr, lrows, uptr, urows, policy, Int(grain))
    return _ilu0_refactor!(P, a)
end

# Eliminate row `i` against the rows of its strict lower part, already final.
@inline function _ilu_factor_row!(nz, rlo, rhi, colval, diagptr, i)
    @inbounds begin
        d = diagptr[i]
        hi = rhi[i]
        for p in rlo[i]:(d - 1)
            k = colval[p]
            l = nz[p] / nz[diagptr[k]]
            nz[p] = l
            t = p + 1
            for q in (diagptr[k] + 1):rhi[k]
                j = colval[q]
                while t <= hi && colval[t] < j
                    t += 1
                end
                t > hi && break
                colval[t] == j && (nz[t] -= l * nz[q])
            end
        end
    end
    return nothing
end

@inline function _ilu_forward_row!(y, nz, rlo, colval, diagptr, i)
    @inbounds begin
        s = y[i]
        for p in rlo[i]:(diagptr[i] - 1)
            s -= nz[p] * y[colval[p]]
        end
        y[i] = s
    end
    return nothing
end

@inline function _ilu_backward_row!(y, nz, rhi, colval, diagptr, i)
    @inbounds begin
        s = y[i]
        d = diagptr[i]
        for p in rhi[i]:-1:(d + 1)
            s -= nz[p] * y[colval[p]]
        end
        y[i] = s / nz[d]
    end
    return nothing
end

# Band `b` of `nbands` of the level `rows[lo:hi]`.
function _ilu_factor_band!(nz, rlo, rhi, colval, diagptr, rows, lo, hi, nbands, b)
    @inbounds for t in _band_range(lo:hi, nbands, b)
        _ilu_factor_row!(nz, rlo, rhi, colval, diagptr, rows[t])
    end
    return nothing
end

function _ilu_forward_band!(y, nz, rlo, colval, diagptr, rows, lo, hi, nbands, b)
    @inbounds for t in _band_range(lo:hi, nbands, b)
        _ilu_forward_row!(y, nz, rlo, colval, diagptr, rows[t])
    end
    return nothing
end

function _ilu_backward_band!(y, nz, rhi, colval, diagptr, rows, lo, hi, nbands, b)
    @inbounds for t in _band_range(lo:hi, nbands, b)
        _ilu_backward_row!(y, nz, rhi, colval, diagptr, rows[t])
    end
    return nothing
end

# How many of the levels `ptr` holds enter a threaded region at the running thread count.
function _ilu_wide_levels(policy, ptr, grain::Int)
    return count(l -> _ilu_level_threaded(policy, ptr[l + 1] - ptr[l], grain), 1:(length(ptr) - 1))
end

# Run `f` over every level in order: a wide level through `_run_bands!`, any other on the
# caller as a single band. With no wide level, `f` takes the rows in `natural` order, ascending
# forward and descending backward. A row reads only rows that order has already finished, so the
# result is bitwise the same. The level walk cost 2.1x at one thread on 513² on sauron
# (gpena/Bramble.jl#1546). On the macbook, one thread, 513², `ldiv!` under CpuThreadTeams took
# 4.06 ms by levels and 3.66 ms in natural order, under CpuPolyester 4.28 and 3.63 ms, and the
# column code of CpuSerial 3.39 to 3.58 ms.
function _ilu_sweep!(policy, f::F, ptr, rows, natural, grain::Int, out, args::Vararg{Any, N}) where {F, N}
    if _ilu_wide_levels(policy, ptr, grain) == 0
        f(out, args..., natural, 1, length(natural), 1, 1)
        return nothing
    end
    @inbounds for l in 1:(length(ptr) - 1)
        lo, hi = ptr[l], ptr[l + 1] - 1
        if _ilu_level_threaded(policy, hi - lo + 1, grain)
            _run_bands!(policy, f, out, args..., rows, lo, hi)
        else
            f(out, args..., rows, lo, hi, 1, 1)
        end
    end
    return nothing
end

@noinline function _throw_ilu0_values(len::Int, nsrc::Int)
    throw(DimensionMismatch("ilu_preconditioner: $len values, the pattern reads up to value $nsrc"))
end

# Refactor `P` from the source values `a`: gather, factor, then look for a zero pivot in row
# order, so the error names the row the column code names.
function _ilu0_refactor!(P::ILU0RowPreconditioner, a::AbstractVector)
    Base.require_one_based_indexing(a)
    length(a) >= P.nsrc || _throw_ilu0_values(length(a), P.nsrc)
    nz, perm = P.nzval, P.perm
    @inbounds for q in eachindex(nz, perm)
        nz[q] = a[perm[q]]
    end
    _ilu_sweep!(P.policy, _ilu_factor_band!, P.lptr, P.lrows, Base.OneTo(P.n), P.grain, nz,
        P.rlo, P.rhi, P.colval, P.diagptr)
    @inbounds for i in 1:(P.n)
        iszero(nz[P.diagptr[i]]) && _throw_ilu0_row("zero pivot", i)
    end
    return P
end

# Whether `f(i, q)` holds for every slot `q` of every row `i`, in row order.
@inline function _ilu_all_slots(f::F, P::ILU0RowPreconditioner) where {F}
    @inbounds for i in 1:(P.n), q in P.rlo[i]:P.rhi[i]

        f(i, q) || return false
    end
    return true
end

# Whether `A` has the pattern `P` was built from: every slot's source entry sits in the
# slot's row and column, and `A` has no other entry.
function _ilu_same_pattern(P::ILU0RowPreconditioner, A::SparseMatrixCSC)
    (size(A) == (P.n, P.n) && SparseArrays.nnz(A) == length(P.perm)) || return false
    colptr, rowval = SparseArrays.getcolptr(A), rowvals(A)
    return _ilu_all_slots(P) do i, q
        p, j = P.perm[q], P.colval[q]
        return colptr[j] <= p < colptr[j + 1] && rowval[p] == i
    end
end

# `ilu0!` from a storage other than the one `P` was built from: the pattern may match while
# the slots point at the other layout's values.
@noinline function _throw_ilu0_storage(built::String, given::String)
    throw(ArgumentError("ilu0!: P was built from a `$built` and cannot be refactored from a `$given`; " *
                        "build a new preconditioner from the `$given`"))
end

@noinline function _throw_ilu0_pattern()
    throw(DimensionMismatch("ilu0!: the sparsity pattern of A differs from the one P was built from"))
end

# `A` failed `_ilu_same_pattern`. If it still has `P`'s pattern, rows ascending in every
# column, `P` was built from a `SparseMatrixCSR`. `given` names what the caller passed, which
# a zero-based CSR matrix reaches as its CSC conversion.
@noinline function _throw_ilu0_csc(P::ILU0RowPreconditioner, A::SparseMatrixCSC, given::String = "SparseMatrixCSC")
    size(A) == (P.n, P.n) || _throw_ilu0_pattern()
    B = _ilu_matrix(P)
    (SparseArrays.getcolptr(A) == SparseArrays.getcolptr(B) && rowvals(A) == rowvals(B)) || _throw_ilu0_pattern()
    return _throw_ilu0_storage("SparseMatrixCSR", given)
end

function ilu0!(P::ILU0RowPreconditioner{Tv}, A::SparseMatrixCSC{Tv}) where {Tv}
    _ilu_same_pattern(P, A) || _throw_ilu0_csc(P, A)
    return _ilu0_refactor!(P, nonzeros(A))
end

function ldiv!(y::AbstractVector, P::ILU0RowPreconditioner, x::AbstractVector)
    _ldiv_start!(y, P, x)
    _ilu_sweep!(P.policy, _ilu_forward_band!, P.lptr, P.lrows, Base.OneTo(P.n), P.grain, y,
        P.nzval, P.rlo, P.colval, P.diagptr)
    _ilu_sweep!(P.policy, _ilu_backward_band!, P.uptr, P.urows, P.n:-1:1, P.grain, y,
        P.nzval, P.rhi, P.colval, P.diagptr)
    return y
end

# How many levels, forward and backward, enter a threaded region at the running thread count.
function _ilu_threaded_levels(P::ILU0RowPreconditioner)
    return _ilu_wide_levels(P.policy, P.lptr, P.grain) + _ilu_wide_levels(P.policy, P.uptr, P.grain)
end

# Whether every sweep of `P` walks its rows in natural order: no level enters a threaded region.
_ilu_natural_order(P::ILU0RowPreconditioner) = _ilu_threaded_levels(P) == 0

# The factors as one matrix: the strict lower part of the unit-diagonal `L` plus `U`. Only
# the rows' slots count: a `SparseMatrixCSR` whose `rowptr` starts past 1 leaves others.
function _ilu_matrix(P::ILU0RowPreconditioner)
    q, I = Int[], Int[]
    _ilu_all_slots(P) do i, s
        push!(q, s)
        push!(I, i)
        return true
    end
    return sparse(I, P.colval[q], P.nzval[q], P.n, P.n)
end
