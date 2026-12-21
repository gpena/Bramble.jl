# ilu_rows_ext.jl
#
# `ILU0RowPreconditioner` under `CpuPolyester` and `CpuThreadTeams`; needs Polyester,
# ThreadTeams and SparseMatricesCSR. With a small grain the wide levels run in threaded
# regions: the factors and solves must still equal the serial column code's bit for bit, and
# a warm `ilu0!` or `ldiv!` must allocate nothing. A one-based `SparseMatrixCSR` goes through
# the same engine with no CSC copy. The core checks are in test/solvers/ilu_rows.jl.
module ExtILURowsTests

using Test
using Bramble
using Bramble: ILU0Preconditioner, ILU0RowPreconditioner, ilu0!, CpuPolyester, CpuThreadTeams,
               CpuThreaded, CpuSerial
using Polyester: Polyester
using ThreadTeams: ThreadTeams
using LinearAlgebra: ldiv!
using SparseArrays: SparseMatrixCSC, nonzeros, findnz, sparse
using SparseMatricesCSR: SparseMatrixCSR, sparsecsr
using ..TestUtils: WITH_3D_TESTS, seeded_mesh

function cd_form(ns, policy; seed = 9)
    W = gridspace(seeded_mesh(ns; seed = seed, policy = policy))
    return form(W, W, (u, v) -> 1.0e-2 * inner₊(∇ₕ(u), ∇ₕ(v)) + inner₊(Mₕ(u), ∇ₕ(v)))
end

warm_bytes(f::F, args...) where {F} = (f(args...); @allocated f(args...))

storage_error(f) =
    try
        f()
        nothing
    catch e
        e
    end

# The same matrix by rows, with the same values.
csr(A, base = 1) = sparsecsr(Val(base), findnz(A)..., size(A)...)

@testset "ILU(0) by rows, threaded: $(nameof(typeof(policy)))" for policy in (CpuPolyester(), CpuThreadTeams())
    sizes = WITH_3D_TESTS ? ((33, 29), (9, 8, 7)) : ((33, 29),)
    @testset "$ns" for ns in sizes
        A = assemble(cd_form(ns, policy); dirichlet = :boundary)
        S = ilu_preconditioner(A)
        P = Bramble._ilu0_rows(A, policy; grain = 2)
        if Threads.nthreads() >= 2
            @test Bramble._ilu_threaded_levels(P) > 0
        else
            @test_skip Bramble._ilu_threaded_levels(P) > 0
        end
        # a grain past any level's size threads no level, however large, and the sweeps then
        # walk the rows in natural order, with the same factors and solves bit for bit
        Pn = Bramble._ilu0_rows(A, policy; grain = typemax(Int))
        @test Bramble._ilu_threaded_levels(Pn) == 0
        @test Bramble._ilu_natural_order(Pn)
        @test Bramble._ilu_natural_order(P) == (Threads.nthreads() < 2)
        @test Bramble._ilu_matrix(P) == Bramble._ilu_matrix(S)
        @test Bramble._ilu_matrix(Pn) == Bramble._ilu_matrix(S)
        x = [sin(i) for i in 1:size(A, 1)]
        y = similar(x)
        @test ldiv!(y, P, x) == S \ x
        @test Pn \ x == S \ x
        @test warm_bytes(ldiv!, y, Pn, x) == 0
        @test warm_bytes(ilu0!, Pn, A) == 0
        B = copy(A)
        nonzeros(B) .*= 1.5
        @test ilu0!(P, B) === P
        @test Bramble._ilu_matrix(P) == Bramble._ilu_matrix(ilu_preconditioner(B))
        @test warm_bytes(ilu0!, P, A) == 0
        @test warm_bytes(ldiv!, y, P, x) == 0
        @test y == S \ x
    end

    @testset "level threading threshold" begin
        nt = Threads.nthreads()
        for grain in (1, 3, 32)
            @test Bramble._ilu_level_threaded(policy, grain * nt, grain) == (nt > 1)
            @test !Bramble._ilu_level_threaded(policy, grain * nt - 1, grain)
        end
        @test !Bramble._ilu_level_threaded(policy, typemax(Int), typemax(Int))
    end

    @testset "ilu_preconditioner picks the row engine" begin
        a = cd_form((17, 17), policy)
        A = assemble(a; dirichlet = :boundary)
        @test ilu_preconditioner(A; policy = policy) isa ILU0RowPreconditioner
        @test ilu_preconditioner(a; dirichlet = :boundary) isa ILU0RowPreconditioner
        @test ilu_preconditioner(a; dirichlet = :boundary, policy = CpuThreaded()) isa ILU0Preconditioner
        @test ilu_preconditioner(A) isa ILU0Preconditioner
    end
end

@testset "ILU(0) by rows, CSR: $(nameof(typeof(policy)))" for policy in (
    CpuSerial(), CpuThreaded(), CpuPolyester(), CpuThreadTeams())
    sizes = WITH_3D_TESTS ? ((33, 29), (9, 8, 7)) : ((33, 29),)
    threaded = policy isa Union{CpuPolyester, CpuThreadTeams}
    @testset "$ns" for ns in sizes
        A = assemble(cd_form(ns, policy); dirichlet = :boundary)
        C = csr(A)
        S = ilu_preconditioner(A)
        x = [sin(i) for i in 1:size(A, 1)]
        B = copy(A)
        nonzeros(B) .*= 1.5
        for P in (ilu_preconditioner(C; policy = policy), Bramble._ilu0_rows(C, policy; grain = 2))
            @test P isa ILU0RowPreconditioner
            @test Bramble._ilu_matrix(P) == Bramble._ilu_matrix(S)
            y = similar(x)
            @test ldiv!(y, P, x) == S \ x
            @test ilu0!(P, csr(B)) === P
            @test Bramble._ilu_matrix(P) == Bramble._ilu_matrix(ilu_preconditioner(B))
            @test warm_bytes(ilu0!, P, C) == 0
            @test warm_bytes(ldiv!, y, P, x) == 0
            @test y == S \ x
        end
        # natural row order under a serial policy: one row per level
        if !threaded
            Pn = ilu_preconditioner(C; policy = policy)
            @test Pn.lrows == 1:size(A, 1) && Pn.urows == size(A, 1):-1:1
        end
        Pt = Bramble._ilu0_rows(C, policy; grain = 2)
        if threaded && Threads.nthreads() >= 2
            @test Bramble._ilu_threaded_levels(Pt) > 0
        elseif threaded
            @test_skip Bramble._ilu_threaded_levels(Pt) > 0
        else
            @test Bramble._ilu_threaded_levels(Pt) == 0
        end
    end

    @testset "storage and pattern checks" begin
        A = assemble(cd_form((9, 8), policy); dirichlet = :boundary)
        C = csr(A)
        # the same pattern in the other storage: an `ArgumentError` naming both
        for (P, M) in ((Bramble._ilu0_rows(A, policy), C), (ilu_preconditioner(A), C),
            (ilu_preconditioner(C; policy = policy), A), (Bramble._ilu0_rows(C, policy), A))
            e = storage_error(() -> ilu0!(P, M))
            @test e isa ArgumentError
            @test occursin("SparseMatrixCSC", e.msg) && occursin("SparseMatrixCSR", e.msg)
        end
        @test_throws DimensionMismatch ilu0!(ilu_preconditioner(C; policy = policy), A[1:(end - 1), 1:(end - 1)])
        G = copy(A)
        G[1, size(A, 2)] = 1.0
        @test_throws DimensionMismatch ilu0!(ilu_preconditioner(C; policy = policy), csr(G))
        @test_throws DimensionMismatch ilu0!(ilu_preconditioner(C; policy = policy), G)
        # another size or pattern into the column factors is a pattern error, whatever the storage
        @test_throws DimensionMismatch ilu0!(ilu_preconditioner(A), csr(A[1:(end - 1), 1:(end - 1)]))
        @test_throws DimensionMismatch ilu0!(ilu_preconditioner(A), csr(G))
        # a zero-based matrix converts to CSC, so it keeps the column factors and refactors them
        @test ilu_preconditioner(csr(A, 0)) isa ILU0Preconditioner
        B = copy(A)
        nonzeros(B) .*= 1.5
        P0 = ilu_preconditioner(csr(A, 0); policy = policy)
        @test ilu0!(P0, csr(B, 0)) === P0
        @test Bramble._ilu_matrix(P0) == Bramble._ilu_matrix(ilu_preconditioner(B))
        # a row P built from CSC refactors from a zero-based matrix (its CSC conversion)
        Pc = Bramble._ilu0_rows(A, policy)
        @test ilu0!(Pc, csr(B, 0)) === Pc
        @test Bramble._ilu_matrix(Pc) == Bramble._ilu_matrix(ilu_preconditioner(B))
        # a row P built from a one-based CSR matrix does not: the storage error, no `MethodError`
        e = storage_error(() -> ilu0!(ilu_preconditioner(C; policy = policy), csr(A, 0)))
        @test e isa ArgumentError
        @test occursin("SparseMatrixCSR{0}", e.msg)
        wide = sparsecsr(Val(1), [1, 2], [1, 2], [1.0, 1.0], 2, 3)
        @test_throws DimensionMismatch ilu_preconditioner(wide; policy = policy)
        nodiag = sparsecsr(Val(1), [1, 2, 2], [1, 1, 2], [1.0, 1.0, 1.0], 3, 3)
        @test_throws ArgumentError ilu_preconditioner(nodiag; policy = policy)
        zeropiv = sparsecsr(Val(1), [1, 1, 2], [1, 2, 2], [0.0, 1.0, 1.0], 2, 2)
        @test_throws ArgumentError ilu_preconditioner(zeropiv; policy = policy)
    end
end

@testset "ILU(0) rows, Int refused, Rational: $(nameof(typeof(policy)))" for policy in (
    CpuSerial(), CpuPolyester(), CpuThreadTeams())
    Ai = sparse([4 -1 0; -1 4 -1; 0 -1 4])
    Ci = sparsecsr(Val(1), findnz(Ai)..., 3, 3)
    Cz = sparsecsr(Val(1), findnz(complex(Ai))..., 3, 3)
    inputs = policy isa CpuSerial ? (Ci, Cz) : (Ai, Ci, Cz)
    for A in inputs
        e = storage_error(() -> ilu_preconditioner(A; policy = policy))
        @test e isa ArgumentError
        @test occursin(string(typeof(A)), e.msg)
    end
    # tridiagonal: ILU(0) is the exact LU, and nothing leaves `Rational`
    Aq = SparseMatrixCSC{Rational{Int}, Int}(Ai)
    Cq = sparsecsr(Val(1), findnz(Aq)..., 3, 3)
    bq = Rational{Int}[1, 2, 3]
    for A in (Aq, Cq)
        x = ilu_preconditioner(A; policy = policy) \ bq
        @test eltype(x) === Rational{Int}
        @test x == Matrix(Aq) \ bq
    end
end

# Row 1 starts at slot 2 of a one-based `SparseMatrixCSR`: slot 1 belongs to no row. Every
# engine reads rows from `rowptr[i]`, so all of them factor, solve and refactor it alike.
@testset "ILU(0) rows, rowptr past 1: $(nameof(typeof(policy)))" for policy in (
    CpuSerial(), CpuThreaded(), CpuPolyester(), CpuThreadTeams())
    S = sparse([4.0 -1 0; -1 4 -1; 0 -1 4])
    offset(v) = SparseMatrixCSR{1}(3, 3, [2, 4, 7, 9], [1, 1, 2, 1, 2, 3, 2, 3], [99.0; v])
    A = offset([4.0, -1, -1, 4, -1, -1, 4])
    b = [1.0, 2.0, 3.0]
    for P in (ilu_preconditioner(A; policy = policy), Bramble._ilu0_rows(A, policy; grain = 1))
        @test P isa ILU0RowPreconditioner
        @test Bramble._ilu_matrix(P) == Bramble._ilu_matrix(ilu_preconditioner(S))
        @test P \ b == ilu_preconditioner(S) \ b
        @test ilu0!(P, offset([2.0, -1, -1, 2, -1, -1, 2])) === P
        @test Bramble._ilu_matrix(P) == Bramble._ilu_matrix(ilu_preconditioner(sparse([2.0 -1 0; -1 2 -1; 0 -1 2])))
        # the same pattern stored from slot 1, or by columns: an error naming what changed
        A1 = SparseMatrixCSR{1}(3, 3, [1, 3, 6, 8], [1, 2, 1, 2, 3, 2, 3], [4.0, -1, -1, 4, -1, -1, 4])
        e = storage_error(() -> ilu0!(P, A1))
        @test e isa ArgumentError
        @test occursin("rows start at slot 2, and this one's start at slot 1", e.msg)
        e = storage_error(() -> ilu0!(P, S))
        @test e isa ArgumentError
        @test occursin("built from a `SparseMatrixCSR`", e.msg) && occursin("from a `SparseMatrixCSC`", e.msg)
    end
    # CSC and CSR slots coincide on a diagonal: the error names both sources
    Pd = Bramble._ilu0_rows(sparse([2.0 0; 0 3]), policy)
    e = storage_error(() -> ilu0!(Pd, SparseMatrixCSR{1}(2, 2, [2, 3, 4], [1, 1, 2], [9.0, 2, 3])))
    @test e isa ArgumentError
    @test occursin("built from a `SparseMatrixCSC`, or from a `SparseMatrixCSR` whose rows start at slot 1", e.msg)
    # 0×0: a P from rows starting at slot 2 refactors from the plain 0×0 matrix
    P0 = ilu_preconditioner(SparseMatrixCSR{1}(0, 0, [2], [1], [9.0]); policy = policy)
    @test ilu0!(P0, SparseMatrixCSR{1}(0, 0, [1], Int[], Float64[])) === P0
    # a row pointer starting before slot 1 or past the last row: the same error everywhere
    for r1 in (0, 7)
        B = SparseMatrixCSR{1}(2, 2, [2, 4, 6], [1, 1, 2, 1, 2], [9.0, 4, -1, -1, 4])
        B.rowptr[1] = r1
        @test_throws DimensionMismatch ilu_preconditioner(B; policy = policy)
    end
end

end # module
