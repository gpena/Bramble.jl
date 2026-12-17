# ext/BrambleSparseMatricesCSRExt.jl: the `SparseMatrixCSR` backend.
#
# Plugs `SparseMatricesCSR.jl`'s `SparseMatrixCSR{1,T,Int}` (the one-based variant, matching
# Bramble's own indexing) into the matrix-type seam in `src/assembly/`:
# `_scatter_position`, `_scatter_add!`, `_scatter_storage` (scatter_seam.jl),
# `_allocate_from_pattern` (bilinear_pattern.jl) and `_zero_stored!` (bilinear.jl); and into
# the Dirichlet/symmetrize fast paths `dirichlet_constraints.jl` already carries a
# `SparseMatrixCSC` specialisation of beside its `AbstractMatrix` fallback.
#
# `assemble_parallel!` needs no method here. The band-coloured threaded sweep in
# `bilinear_sweep.jl` is typed `A::AbstractMatrix` and reaches storage only through
# `_scatter_position`, `_scatter_add!` and `_scatter_storage`, so a `SparseMatrixCSR`
# threads through the three methods below like any other host matrix. A `CpuThreaded` or
# `CpuPolyester` refill replays the form's recorded `nzval` positions into
# `_scatter_storage(A)` without calling `_scatter_position`; the recording itself searches
# once per matrix object, serially.
#
# The ODE handoff (src/problems/semidiscrete.jl): no solver in OrdinaryDiffEq's stack takes a
# `SparseMatrixCSR` (its `similar` and the broadcasts of `jacobian2W!` need CSC, and
# LinearSolve's factorizations throw on CSR), so `_ode_storage` gives the solver a
# `SparseMatrixCSC` copy of the mass matrix and the Jacobian prototype, and `_negate_into!`
# fills that CSC Jacobian from the CSR operator in O(nnz), where the generic copy is O(n²).
# A caller's CSR `J` (`jacobian_prototype(sd)`) is filled in place by a CSR/CSR method.
#
# `SparseMatrixCSR`'s own `setindex!` throws on an entry outside the sparsity pattern rather
# than growing it the way `SparseMatrixCSC`'s does (`A[i,i] = one(T)`), so the Dirichlet and
# symmetrize methods below assume the diagonal is already a stored pattern entry at every
# constrained row/column -- true for every finite-difference stencil this package builds,
# since the point itself is always part of its own stencil -- and throw a clear error rather
# than silently doing nothing if it is not.
module BrambleSparseMatricesCSRExt

using Bramble:
               Bramble,
               Backend,
               ExecutionPolicy,
               CpuPolicy,
               CpuSerial,
               CpuPolyester,
               CpuThreadTeams,
               ILU0Preconditioner,
               ILU0RowPreconditioner,
               csr_backend,
               domain,
               interval,
               ×,
               mesh,
               gridspace,
               form,
               assemble,
               assemble!,
               inner₊,
               ∇ₕ,
               boundary_symbols
using LinearAlgebra: Factorization, ldiv!
using SparseArrays: SparseArrays, SparseMatrixCSC
using SparseMatricesCSR: SparseMatricesCSR, SparseMatrixCSR, sparsecsr
using PrecompileTools: @setup_workload, @compile_workload

# --- backend construction (the stub in `backend.jl`) -------------------------------- #

# `T <: Number` (rather than an unconstrained `T`) so this is a genuine specialisation of
# the stub in `backend.jl` -- `::Type` there means `Type{T} where T`, so an unconstrained
# `T` here would have the identical signature and count as redefining the same method,
# which precompilation refuses ("Method overwriting is not permitted"), confirmed by
# hitting exactly that error before adding the bound.
function Bramble._csr_backend(::Type{T}, policy::ExecutionPolicy) where {T <: Number}
    return Backend{Vector{T}, SparseMatrixCSR{1, T, Int}, typeof(policy)}()
end

# `SparseMatrixCSR` has neither an `(undef, n, m)` nor an `(n, m)` constructor, so
# `_undef_or_sized` (backend.jl) cannot reach it. An empty (all-zero, no stored
# entries) `n × m` matrix: `rowptr` all `1` means every row's segment is empty.
@inline function Bramble.matrix(
        ::Backend{VT, MT, EP}, n::Integer, m::Integer
) where {VT, T, Ti, MT <: SparseMatrixCSR{1, T, Ti}, EP}
    return SparseMatrixCSR{1}(Int(n), Int(m), ones(Ti, n + 1), Ti[], T[])
end

@inline function Bramble._backend_eye(
        ::Type{<:SparseMatrixCSR{1, T, Ti}}, n::Integer
) where {T, Ti}
    return SparseMatrixCSR{1}(
        Int(n), Int(n), Vector{Ti}(1:(n + 1)), Vector{Ti}(1:n), ones(T, n)
    )
end

@inline function Bramble._backend_zeros(
        ::Type{<:SparseMatrixCSR{1, T, Ti}}, n::Integer
) where {T, Ti}
    return SparseMatrixCSR{1}(Int(n), Int(n), ones(Ti, n + 1), Ti[], T[])
end

# --- the matrix-type seam ---------------------------------------------------- #

# Built directly with `sparsecsr` rather than via the `SparseMatrixCSC` `sparse!` already
# builds for the CSC backend, converted afterwards: `sparsecsr(I, J, V, m, n, combine)`
# is `SparseMatrixCSR(transpose(sparse(J, I, V, n, m, combine)))` -- one sparse-matrix
# construction (the sort-and-combine `sparse` already does for CSC) plus a zero-copy
# `transpose` wrap, since `SparseMatrixCSR(a::Transpose{...})` takes ownership of `a`'s
# arrays directly. Converting an already-built `SparseMatrixCSC` to CSR instead
# (`SparseMatrixCSR(A::SparseMatrixCSC) = SparseMatrixCSR(transpose(sparse(transpose(A))))`)
# pays that sort-and-combine twice: once to build `A`, once more to materialise
# `sparse(transpose(A))`.
function Bramble._allocate_from_pattern(
        ::Type{MT},
        nrows::Int,
        ncols::Int,
        I_vec::Vector{Int},
        J_vec::Vector{Int},
        V_vec::AbstractVector
) where {MT <: SparseMatrixCSR}
    return sparsecsr(Val(1), I_vec, J_vec, V_vec, nrows, ncols, +)
end

# The row-major mirror of `_scatter_position(A::SparseMatrixCSC, row, col)`
# (scatter_seam.jl): the same scan with row and column swapped, so it hands the
# `rowptr`/`colval` pair to `Bramble._csc_position` instead of repeating it. That search
# relies on `SparseMatrixCSR`'s own invariant that `colval` is sorted within each row
# (guaranteed by how `_allocate_from_pattern` above builds it, through the same `sparse`
# combine-and-sort `SparseMatrixCSC` gets). `_csc_position` reads its pointer array under
# `@inbounds`, so the two `rowptr` bounds are checked here first. The position is an `Int`
# for any index type.
@inline function Bramble._scatter_position(A::SparseMatrixCSR{1}, row::Int, col::Int)
    rowptr = A.rowptr
    checkbounds(rowptr, row:(row + 1))
    return Bramble._csc_position(rowptr, A.colval, col, row)
end

@inline function Bramble._scatter_add!(A::SparseMatrixCSR{1}, pos::Integer, val)
    @inbounds A.nzval[pos] += val
    return nothing
end

# The replay sinks write `_scatter_storage(A)` at the positions `_scatter_position`
# answered, which here are `nzval` indices: without this method the host fallback hands
# them `A` itself.
@inline Bramble._scatter_storage(A::SparseMatrixCSR{1}) = A.nzval

@inline function Bramble._zero_stored!(A::SparseMatrixCSR{1})
    fill!(A.nzval, zero(eltype(A)))
    return A
end

# --- the ODE handoff (semidiscrete.jl) ---------------------------------------------- #

# `_csr_to_csc` is the O(nnz) triplet re-layout every solver entry point below uses. The
# index base `Bi` comes from the type, so a zero-based matrix converts too, and only the
# slots `rowptr[1]:(rowptr[m + 1] - 1)` are read: a one-based matrix whose rows start past
# slot 1 keeps its unused leading slots out of the copy (gpena/Bramble.jl#1564).
function _csr_to_csc(A::SparseMatrixCSR{Bi}) where {Bi}
    m, n = size(A)
    rowptr, colval, nzval = A.rowptr, A.colval, A.nzval
    o = 1 - Bi
    slots = (Int(rowptr[1]) + o):(Int(rowptr[m + 1]) + o - 1)
    s = first(slots) - 1
    I = Vector{Int}(undef, length(slots))
    @inbounds for i in 1:m, k in (rowptr[i] + o):(rowptr[i + 1] + o - 1)

        I[k - s] = i
    end
    J = o == 0 ? view(colval, slots) : view(colval, slots) .+ o
    return SparseArrays.sparse(I, J, view(nzval, slots), m, n)
end

@inline Bramble._ode_storage(A::SparseMatrixCSR) = _csr_to_csc(A)

# --- the direct solvers ------------------------------------------------------------- #

# No backend solves a CSR matrix natively, so each entry point converts and delegates to
# its `SparseMatrixCSC` method. `accelerate_factorize` needs its own method: without it a
# raw CSR matrix lands on the dense `AbstractMatrix` method and factors densely.
Bramble._as_csc(A::SparseMatrixCSR) = _csr_to_csc(A)
Bramble._rank_one_sparse(A::SparseMatrixCSR) = _csr_to_csc(A)
function Bramble.pde_solve(A::SparseMatrixCSR, F::AbstractVector; kwargs...)
    return Bramble.pde_solve(_csr_to_csc(A), F; kwargs...)
end
function Bramble.sparse_factorize(A::SparseMatrixCSR; kwargs...)
    return Bramble.sparse_factorize(_csr_to_csc(A); kwargs...)
end
function Bramble.refactor!(fact::Factorization, A::SparseMatrixCSR)
    return Bramble.refactor!(fact, _csr_to_csc(A))
end
function Bramble.accelerate_factorize(A::SparseMatrixCSR; kwargs...)
    return Bramble.accelerate_factorize(_csr_to_csc(A); kwargs...)
end

# --- ILU(0) by rows (solvers/ilu_rows.jl) ------------------------------------------- #

# A one-based `SparseMatrixCSR` already holds the rows the row engine wants, so ILU(0) takes
# its arrays as they are, with no CSC copy (gpena/Bramble.jl#1462). Slot `p` of the row
# layout takes value `p`. Under `CpuPolyester` and `CpuThreadTeams` the rows go in level
# order through `_ilu0_rows`; under every other policy they stay in natural order, one row per
# level, so the factorization and both sweeps are a plain serial row loop. Either way the
# factors and `ldiv!` equal the serial CSC ones bit for bit. A zero-based matrix takes the
# `AbstractMatrix` method and converts to CSC.
function Bramble.ilu_preconditioner(A::SparseMatrixCSR{1}; policy::ExecutionPolicy = CpuSerial())
    Bramble._check_ilu0_eltype(A)
    return _ilu_csr(A, policy)
end

_ilu_csr(A, ::ExecutionPolicy) = _ilu0_rows_natural(A)
_ilu_csr(A, policy::Union{CpuPolyester, CpuThreadTeams}) = Bramble._ilu0_rows(A, policy)

function _ilu_csr_square(A::SparseMatrixCSR)
    size(A, 1) == size(A, 2) ||
        throw(DimensionMismatch("ilu_preconditioner needs a square matrix, got $(size(A))"))
    return size(A, 1)
end

function Bramble._ilu0_rows(
        A::SparseMatrixCSR{1}, policy::CpuPolicy; grain::Integer = Bramble._ILU_GRAIN
)
    n = _ilu_csr_square(A)
    src = Base.OneTo(Int(A.rowptr[n + 1]) - 1)
    return Bramble._ilu0_rows(n, A.rowptr, A.colval, src, A.nzval, policy; grain = grain)
end

# The natural-order layout: row `i` keeps its slots `rowptr[i]:(rowptr[i + 1] - 1)`, forward
# level `l` is row `l` and backward level `l` is row `n + 1 - l`. The row checks are
# `_ilu0_rows`'s own `_ilu_row_diagonals`, without the level computation.
function _ilu0_rows_natural(A::SparseMatrixCSR{1, Tv}) where {Tv}
    n = _ilu_csr_square(A)
    rowptr, colval = A.rowptr, A.colval
    m = Int(rowptr[n + 1]) - 1
    length(colval) == m || throw(DimensionMismatch(
        "ilu_preconditioner: the row pointers do not match $n rows of $(length(colval)) entries"))
    diagptr = Bramble._ilu_row_diagonals(n, rowptr, colval)
    rlo, rhi = Vector{Int}(undef, n), Vector{Int}(undef, n)
    for i in 1:n
        rlo[i], rhi[i] = rowptr[i], rowptr[i + 1] - 1
    end
    # with no row, no slot is read: `nsrc` is 0, as under the row engine
    n == 0 && (m = 0)
    P = ILU0RowPreconditioner(n, rlo, rhi, Vector{Int}(view(colval, 1:m)), Vector{Tv}(undef, m), diagptr,
        collect(1:m), m, collect(1:(n + 1)), collect(1:n), collect(1:(n + 1)), collect(n:-1:1),
        CpuSerial(), Bramble._ILU_GRAIN)
    return Bramble._ilu0_refactor!(P, A.nzval)
end

# Whether value `perm[q]` of `A` sits in slot `q`'s row and column, for every slot, and `A`
# has no other entry: the check `ilu0!` makes against a CSC matrix, by rows. Slots before
# `rowptr[1]` belong to no row, so `A`'s entries are counted from there.
function _ilu_csr_same_slots(P::ILU0RowPreconditioner, A::SparseMatrixCSR{1})
    size(A) == (P.n, P.n) || return false
    rowptr, colval = A.rowptr, A.colval
    m = 0
    @inbounds for i in 1:(P.n)
        m += P.rhi[i] - P.rlo[i] + 1
        for q in P.rlo[i]:P.rhi[i]
            p = P.perm[q]
            (rowptr[i] <= p < rowptr[i + 1] && colval[p] == P.colval[q]) || return false
        end
    end
    return m == Int(rowptr[P.n + 1]) - Int(rowptr[1])
end

# Whether `A` has `P`'s pattern, whatever the slots point at.
function _ilu_csr_same_pattern(P::ILU0RowPreconditioner, A::SparseMatrixCSR{1})
    size(A) == (P.n, P.n) || return false
    rowptr, colval = A.rowptr, A.colval
    for i in 1:(P.n)
        lo = Int(rowptr[i])
        rowptr[i + 1] - lo == P.rhi[i] - P.rlo[i] + 1 || return false
        for (k, q) in enumerate(P.rlo[i]:P.rhi[i])
            colval[lo + k - 1] == P.colval[q] || return false
        end
    end
    return true
end

# Whether every slot of `P` points one fixed distance `d != 0` past its slot in `A`: `P`
# came from a `SparseMatrixCSR` with `A`'s pattern whose `rowptr` started `d` slots later.
function _ilu_csr_shift(P::ILU0RowPreconditioner, A::SparseMatrixCSR{1})
    rowptr = A.rowptr
    d = P.perm[P.rlo[1]] - Int(rowptr[1])
    for i in 1:(P.n), (k, q) in enumerate(P.rlo[i]:P.rhi[i])

        P.perm[q] == rowptr[i] + k - 1 + d || return 0
    end
    return d
end

# A P built from a CSC matrix whose slots run in row order looks like one built from a CSR
# matrix whose rows start at slot 1, so that start names both.
@noinline function _throw_ilu_csr_shift(P::ILU0RowPreconditioner, A::SparseMatrixCSR{1}, d::Int)
    start = Int(A.rowptr[1]) + d
    built = start == 1 ? "`SparseMatrixCSC`, or from a `SparseMatrixCSR` whose rows start at slot 1," :
            "`SparseMatrixCSR` whose rows start at slot $start,"
    throw(ArgumentError(
        "ilu0!: P was built from a $built and this one's start at slot $(Int(A.rowptr[1])); " *
        "build a new preconditioner from it"))
end

# Same pattern, slots pointing elsewhere: `P` came from a CSC matrix, or from a CSR matrix
# whose rows start at another slot.
@noinline function _throw_ilu_csr_pattern(P::ILU0RowPreconditioner, A::SparseMatrixCSR{1})
    _ilu_csr_same_pattern(P, A) || Bramble._throw_ilu0_pattern()
    d = _ilu_csr_shift(P, A)
    d == 0 || _throw_ilu_csr_shift(P, A, d)
    return Bramble._throw_ilu0_storage("SparseMatrixCSC", "SparseMatrixCSR")
end

function Bramble.ilu0!(P::ILU0RowPreconditioner{Tv}, A::SparseMatrixCSR{1, Tv}) where {Tv}
    _ilu_csr_same_slots(P, A) || _throw_ilu_csr_pattern(P, A)
    return Bramble._ilu0_refactor!(P, A.nzval)
end

# `ILU0Preconditioner` holds CSC column pointers, so it is only ever built from a CSC matrix:
# a one-based CSR matrix with its pattern is the other storage, any other is another pattern.
function Bramble.ilu0!(P::ILU0Preconditioner, A::SparseMatrixCSR{1})
    B = _csr_to_csc(A)
    (size(B) == (P.n, P.n) && SparseArrays.getcolptr(B) == P.colptr && SparseArrays.rowvals(B) == P.rowval) ||
        Bramble._throw_ilu0_pattern()
    return Bramble._throw_ilu0_storage("SparseMatrixCSC", "SparseMatrixCSR")
end

# A zero-based CSR matrix converts to CSC to build, so it converts to refactor too: a P built
# from CSC refactors from it, and a row P built from a one-based CSR matrix gets the storage
# error.
function Bramble.ilu0!(P::ILU0Preconditioner, A::SparseMatrixCSR{0})
    return Bramble.ilu0!(P, _csr_to_csc(A))
end

function Bramble.ilu0!(P::ILU0RowPreconditioner, A::SparseMatrixCSR{0})
    B = _csr_to_csc(A)
    Bramble._ilu_same_pattern(P, B) || Bramble._throw_ilu0_csc(P, B, "SparseMatrixCSR{0}")
    return Bramble.ilu0!(P, B)
end

# `-A` into the CSC Jacobian `_ode_storage` built from `A`. Same pattern, so each stored
# entry of `A` is found in its column of `J` by a binary search and the whole fill is
# O(nnz); an entry `J` does not store (or a different `nnz`) leaves the generic copy to
# answer, as the CSC/CSC method does. `o` shifts either index base to one-based.
function Bramble._negate_into!(J::SparseMatrixCSC, A::SparseMatrixCSR{Bi}) where {Bi}
    _negate_csr_into_csc!(J, A) || return Bramble._negate_into_generic!(J, A)
    return J
end

function _negate_csr_into_csc!(J::SparseMatrixCSC, A::SparseMatrixCSR{Bi}) where {Bi}
    SparseArrays.nnz(J) == length(A.nzval) || return false
    size(J) == size(A) || return false
    rv = SparseArrays.rowvals(J)
    nzJ = SparseArrays.nonzeros(J)
    cp = J.colptr
    o = 1 - Bi
    @inbounds for i in 1:size(A, 1), k in (Int(A.rowptr[i]) + o):(Int(A.rowptr[i + 1]) + o - 1)

        j = Int(A.colval[k]) + o
        lo = Int(cp[j])
        hi = Int(cp[j + 1]) - 1
        r = searchsortedfirst(rv, i, lo, hi, Base.Order.Forward)
        (r <= hi && rv[r] == i) || return false
        nzJ[r] = -A.nzval[k]
    end
    return true
end

# The diagonal of a CSR mass matrix for `semidiscretize_rhs`, O(nnz): the generic method reads
# all n² entries. Like the CSC method, any stored off-diagonal entry throws, naming the first
# column holding one, so both backends report the same message for the same matrix. `o`
# shifts either index base to one-based.
function Bramble._diagonal_or_throw(M::SparseMatrixCSR{Bi}) where {Bi}
    n = size(M, 1)
    d = zeros(eltype(M), n)
    o = 1 - Bi
    bad = n + 1
    @inbounds for i in 1:n, k in (Int(M.rowptr[i]) + o):(Int(M.rowptr[i + 1]) + o - 1)

        j = Int(M.colval[k]) + o
        if j == i
            d[i] = M.nzval[k]
        else
            bad = min(bad, j)
        end
    end
    bad <= n && throw(
        ArgumentError(
        "semidiscretize_rhs requires a diagonal mass matrix; column $bad of the " *
        "assembled `mass` form has an off-diagonal entry.",
    ),
    )
    return d
end

# `-A` into a CSR `J`, the `jacobian!(jacobian_prototype(sd), sd, ...)` case. The prototype
# is a `copy` of `A`, so the patterns match and `nzval` is negated entry for entry, O(nnz).
# Another pattern is filled within its own entries: `J`'s stored values are zeroed and each
# entry of `A` found in its row of `J` by a binary search. Never the generic copy, whose
# `@. J = -J` writes every entry, which `SparseMatrixCSR`'s `setindex!` refuses outside the
# pattern. Both share the index base `Bi`; the index types may differ.
function Bramble._negate_into!(J::SparseMatrixCSR{Bi}, A::SparseMatrixCSR{Bi}) where {Bi}
    size(J) == size(A) ||
        throw(DimensionMismatch("`J` is $(size(J)) but the operator is $(size(A))"))
    nzJ = J.nzval
    nzA = A.nzval
    if J.rowptr == A.rowptr && J.colval == A.colval
        @inbounds for k in eachindex(nzJ, nzA)
            nzJ[k] = -nzA[k]
        end
        return J
    end
    fill!(nzJ, zero(eltype(J)))
    o = 1 - Bi
    @inbounds for i in 1:size(A, 1)
        lo = Int(J.rowptr[i]) + o
        hi = Int(J.rowptr[i + 1]) + o - 1
        for k in (Int(A.rowptr[i]) + o):(Int(A.rowptr[i + 1]) + o - 1)
            j = A.colval[k]
            r = searchsortedfirst(J.colval, j, lo, hi, Base.Order.Forward)
            (r <= hi && J.colval[r] == j) || _throw_csr_entry_not_stored(i, Int(j) + o)
            nzJ[r] = -nzA[k]
        end
    end
    return J
end

@noinline function _throw_csr_entry_not_stored(i::Int, j::Int)
    throw(
        ArgumentError(
        "the operator stores entry ($i, $j) but the `SparseMatrixCSR` Jacobian `J` does " *
        "not, and its sparsity pattern cannot grow: pass `jacobian_prototype(sd)` or a " *
        "`J` whose pattern contains the operator's.",
    ),
    )
end

# --- Dirichlet and symmetrize (dirichlet_constraints.jl's existing pattern) --------- #

@noinline function _throw_missing_csr_diagonal(i::Int)
    throw(
        ArgumentError(
        "Dirichlet row/column $i stores no diagonal entry in this `SparseMatrixCSR`. " *
        "Unlike `SparseMatrixCSC`, whose `A[i, i] = one(T)` grows the pattern on demand, " *
        "`SparseMatrixCSR`'s sparsity pattern cannot grow after `allocate_system_matrix`, " *
        "so the form's own stencil must already carry the diagonal at every constrained " *
        "row/column.",
    ),
    )
end

# Zeros each marked row's whole `nzval` segment in one pass -- CSR's row-major storage
# gives this for free where the CSC method (dirichlet_constraints.jl) has to sweep every
# column checking which rows it touches. The diagonal is written where the same pass meets
# it, exactly like the CSC method; see the module docstring above for why a missing one
# throws here instead of being inserted. A row past the last column of a taller-than-wide
# matrix has no diagonal to find: it is only zeroed, as the CSC method does.
#
# These two methods take either index base: `rowptr` and `colval` of a zero-based
# `sparsecsr(Val(0), ...)` count from 0, and `o = 1 - Bi` shifts both to one-based.
function Bramble._dirichlet_bc_rows!(A::SparseMatrixCSR{Bi}, entries::Tuple) where {Bi}
    T = eltype(A)
    o = 1 - Bi
    rowptr = A.rowptr
    colval = A.colval
    vals = A.nzval
    for (mask, offset, _, active) in entries
        active || continue
        Bramble._each_marked(mask, offset) do r
            diagonal_found = false
            @inbounds for k in (rowptr[r] + o):(rowptr[r + 1] + o - 1)
                if colval[k] + o == r
                    vals[k] = one(T)
                    diagonal_found = true
                else
                    vals[k] = zero(T)
                end
            end
            diagonal_found || r > size(A, 2) || _throw_missing_csr_diagonal(r)
            return nothing
        end
    end
    return A
end

# `symmetrize!(A::SparseMatrixCSC, ...)` walks each marked *column*'s stored rows directly,
# cheap because CSC stores columns contiguously. CSR stores rows contiguously instead, so
# there is no equally cheap way to visit one column: this sweeps every stored entry once
# (`O(nnz)` rather than the CSC method's "boundary size x column density") and acts on the
# ones whose column is marked, which is where CSC's `elseif index_in_marker[row]` branch
# looks at rows -- here the roles are swapped, and the diagonal (`col == i`) is met from its
# own row's pass instead of from a per-marked-column search.
function Bramble.symmetrize!(
        A::SparseMatrixCSR{Bi}, F::AbstractVector, mask::BitVector, offset::Int = 0
) where {Bi}
    # before the `@inbounds` sweep: a non-square `A` would read `F[col]` past its end
    Bramble._check_symmetrize_square(A)
    T = eltype(A)
    o = 1 - Bi
    rowptr = A.rowptr
    colval = A.colval
    vals = A.nzval
    nr = A.m
    nmask = length(mask)

    @inbounds for i in 1:nr
        i_marked = 1 <= (i - offset) <= nmask && mask[i - offset]
        diagonal_found = false
        for k in (rowptr[i] + o):(rowptr[i + 1] + o - 1)
            col = colval[k] + o
            j = col - offset
            (1 <= j <= nmask && mask[j]) || continue
            if col == i
                vals[k] = one(T)
                diagonal_found = true
            else
                dirichlet_val = F[col]
                iszero(dirichlet_val) || (F[i] -= vals[k] * dirichlet_val)
                vals[k] = zero(T)
            end
        end
        i_marked && !diagonal_found && _throw_missing_csr_diagonal(i)
    end
    return A
end

# Warms this extension's own entry points -- `csr_backend`, `Bramble.matrix` for the CSR
# backend, and `assemble`/`assemble!`/`assemble(...; dirichlet)` of the Laplacian form
# against a `SparseMatrixCSR` destination -- since the CSR-typed method instances of the
# core assembly seam (`_allocate_from_pattern`, `_scatter_position`, `_scatter_add!`,
# `_zero_stored!`, `_dirichlet_bc_rows!` above) and the CSR methods of ILU(0) are only
# reachable once `SparseMatricesCSR` is loaded, so only this extension's own precompile pass
# reaches them. Covers both 1D and 2D meshes since `assemble` specialises on the form/grid-space
# type, which depends on the mesh dimension, even though the assembled `SparseMatrixCSR{1,
# Float64, Int}` itself does not.
if Bramble.PRECOMPILE_WORKLOAD
    @setup_workload begin
        be = csr_backend()
        systems = map((1, 2)) do D
            S = D == 1 ? interval(0.0, 1.0) : interval(0.0, 1.0) × interval(0.0, 1.0)
            Ω = domain(S, :boundary => boundary_symbols(S))
            Ωₕ = D == 1 ? mesh(Ω, 8, false; backend = be) : mesh(Ω, (8, 8), (false, false); backend = be)
            Wₕ = gridspace(Ωₕ)
            a = form(Wₕ, Wₕ, (u, v) -> inner₊(∇ₕ(u), ∇ₕ(v)))
            (; a,)
        end

        precompile(Bramble.matrix, (typeof(be), Int, Int))

        @compile_workload begin
            be2 = csr_backend()
            Bramble.matrix(be2, 5, 5)

            for sys in systems
                A = assemble(sys.a)
                assemble!(A, sys.a)
                Ad = assemble(sys.a; dirichlet = :boundary)
                P = Bramble.ilu_preconditioner(Ad)
                Bramble.ilu0!(P, Ad)
                x = ones(size(Ad, 1))
                ldiv!(P, ldiv!(similar(x), P, x))
                Bramble.ilu0!(Bramble._ilu0_rows(Ad, CpuSerial()), Ad)
            end
        end
    end
end

end
