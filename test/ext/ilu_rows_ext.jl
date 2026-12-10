# ilu_rows_ext.jl
#
# `ILU0RowPreconditioner` under `CpuPolyester` and `CpuThreadTeams`; needs Polyester,
# ThreadTeams and SparseMatricesCSR. With a small grain the wide levels run in threaded
# regions: the factors and solves must still equal the serial column code's bit for bit, and
# a warm `ilu0!` or `ldiv!` must allocate nothing. The core checks are in
# test/solvers/ilu_rows.jl.
module ExtILURowsTests

using Test
using Bramble
using Bramble: ILU0Preconditioner, ILU0RowPreconditioner, ilu0!, CpuPolyester, CpuThreadTeams,
               CpuThreaded
using Polyester: Polyester
using ThreadTeams: ThreadTeams
using LinearAlgebra: ldiv!
using SparseArrays: nonzeros
using ..TestUtils: WITH_3D_TESTS, seeded_mesh

function cd_form(ns, policy; seed = 9)
    W = gridspace(seeded_mesh(ns; seed = seed, policy = policy))
    return form(W, W, (u, v) -> 1.0e-2 * inner₊(∇ₕ(u), ∇ₕ(v)) + inner₊(Mₕ(u), ∇ₕ(v)))
end

warm_bytes(f::F, args...) where {F} = (f(args...); @allocated f(args...))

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
        # a grain past any level's size threads no level, however large
        @test Bramble._ilu_threaded_levels(Bramble._ilu0_rows(A, policy; grain = typemax(Int))) == 0
        @test Bramble._ilu_matrix(P) == Bramble._ilu_matrix(S)
        x = [sin(i) for i in 1:size(A, 1)]
        y = similar(x)
        @test ldiv!(y, P, x) == S \ x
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

end # module
