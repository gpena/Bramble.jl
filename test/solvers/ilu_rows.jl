# ilu_rows.jl
#
# `ILU0RowPreconditioner` (solvers/ilu_rows.jl), checked in core without a threaded policy:
# its factors and solves against the serial column code and a dense reference, the bands of a
# level called directly in several counts, refactor, errors and the per-policy choice of
# `ilu_preconditioner`. test/ext/ilu_rows_ext.jl runs the threaded regions.
module SolversILURowsTests

using Test
using Bramble
using Bramble: ILU0Preconditioner, ILU0RowPreconditioner, ilu0!, CpuSerial, CpuThreaded
using LinearAlgebra: ldiv!, I
using SparseArrays: SparseMatrixCSC, sprand, spdiagm, sparse, nonzeros, rowvals, nnz
using SparseArrays: getcolptr
using Random: MersenneTwister
using ..TestUtils: WITH_3D_TESTS, seeded_mesh

# Textbook dense row-wise ILU(0), updates kept on the stored pattern: the packed `LU`.
function _dense_ilu0(A)
    n = size(A, 1)
    M = Matrix(A)
    mask = Matrix(A) .!= 0
    for i in 2:n, k in 1:(i - 1)

        mask[i, k] || continue
        M[i, k] /= M[k, k]
        for j in (k + 1):n
            mask[i, j] && (M[i, j] -= M[i, k] * M[k, j])
        end
    end
    return M
end

# A non-symmetric convection-diffusion matrix on a seeded non-uniform mesh.
function cd_matrix(ns; seed = 5)
    W = gridspace(seeded_mesh(ns; seed = seed))
    a = form(W, W, (u, v) -> 1.0e-2 * inner₊(∇ₕ(u), ∇ₕ(v)) + inner₊(Mₕ(u), ∇ₕ(v)))
    return assemble(a; dirichlet = :boundary)
end

# Factor and solve with every level cut into `nb` bands, each band kernel called by hand in
# reverse band order, as no threaded region would order them.
function banded(A, nb)
    P = Bramble._ilu0_rows(A, CpuSerial())
    nz = P.nzval
    nz .= nonzeros(A)[P.perm]
    for l in 1:(length(P.lptr) - 1), b in nb:-1:1

        Bramble._ilu_factor_band!(nz, P.rlo, P.rhi, P.colval, P.diagptr, P.lrows,
            P.lptr[l], P.lptr[l + 1] - 1, nb, b)
    end
    y = [sin(i) for i in 1:size(A, 1)]
    for l in 1:(length(P.lptr) - 1), b in nb:-1:1

        Bramble._ilu_forward_band!(y, nz, P.rlo, P.colval, P.diagptr, P.lrows,
            P.lptr[l], P.lptr[l + 1] - 1, nb, b)
    end
    for l in 1:(length(P.uptr) - 1), b in nb:-1:1

        Bramble._ilu_backward_band!(y, nz, P.rhi, P.colval, P.diagptr, P.urows,
            P.uptr[l], P.uptr[l + 1] - 1, nb, b)
    end
    return Bramble._ilu_matrix(P), y
end

# The row engine against the serial column type, bit for bit, and the dense reference.
function check_against_serial(A; dense = true)
    S = ilu_preconditioner(A)
    P = Bramble._ilu0_rows(A, CpuSerial())
    @test S isa ILU0Preconditioner
    @test P isa ILU0RowPreconditioner
    @test eltype(P) == eltype(A)
    @test size(P) == size(A)
    @test Bramble._ilu_matrix(P) == Bramble._ilu_matrix(S)
    dense && @test Matrix(Bramble._ilu_matrix(P)) ≈ _dense_ilu0(A)
    x = [eltype(A)(sin(i)) for i in 1:size(A, 1)]
    @test P \ x == S \ x
    return P
end

@testset "ILU(0) by rows" begin
    rng = MersenneTwister(11)

    @testset "random patterns, $T, n = $n" for n in (1, 2, 12, 60), T in (Float64, ComplexF64)

        check_against_serial(sprand(rng, T, n, n, min(1.0, 4 / n)) + 6 * I)
    end

    @testset "1D: one row per level" begin
        A = cd_matrix((40,))
        P = check_against_serial(A)
        @test length(P.lptr) == 41 && length(P.uptr) == 41
        @test P.lrows == 1:40 && P.urows == 40:-1:1
    end

    @testset "2D non-uniform" begin
        A = cd_matrix((17, 13))
        P = check_against_serial(A)
        # far fewer levels than rows, each in its slots
        @test length(P.lptr) - 1 < size(A, 1) ÷ 4
        @test sort(P.lrows) == 1:size(A, 1) && sort(P.urows) == 1:size(A, 1)
        @test Bramble._ilu_threaded_levels(P) == 0
    end

    WITH_3D_TESTS && @testset "3D non-uniform" begin
        check_against_serial(cd_matrix((7, 6, 5)); dense = false)
    end

    @testset "Float32" begin
        A = SparseMatrixCSC{Float32, Int}(cd_matrix((12, 9)))
        P = check_against_serial(A)
        @test eltype(P \ ones(Float32, size(A, 1))) == Float32
    end

    @testset "bands of a level, $nb at a time" for nb in (1, 2, 4, 7)
        A = cd_matrix((19, 11))
        S = ilu_preconditioner(A)
        M, y = banded(A, nb)
        @test M == Bramble._ilu_matrix(S)
        @test y == S \ [sin(i) for i in 1:size(A, 1)]
    end

    @testset "from row arrays" begin
        A = cd_matrix((9, 8))
        n = size(A, 1)
        # the transpose's CSC arrays are `A`'s rows; its values point back into `A`
        At = SparseMatrixCSC(copy(transpose(SparseMatrixCSC(n, n, getcolptr(A), rowvals(A),
            collect(1:nnz(A))))))
        P = Bramble._ilu0_rows(n, getcolptr(At), rowvals(At), nonzeros(At), nonzeros(A),
            CpuSerial())
        @test Bramble._ilu_matrix(P) == Bramble._ilu_matrix(ilu_preconditioner(A))
        @test_throws DimensionMismatch Bramble._ilu0_rows(n, getcolptr(At)[1:(end - 1)],
            rowvals(At), nonzeros(At), nonzeros(A), CpuSerial())
        # columns of row 1 swapped
        cv = copy(rowvals(At))
        cv[1], cv[2] = cv[2], cv[1]
        @test_throws ArgumentError Bramble._ilu0_rows(n, getcolptr(At), cv, nonzeros(At),
            nonzeros(A), CpuSerial())
        # `src` must point into the values: checked once, at build
        @test_throws "entry 2 takes value 7" Bramble._ilu0_rows(2, [1, 2, 3], [1, 2], [1, 7],
            [2.0, 3.0], CpuSerial())
        @test_throws ArgumentError Bramble._ilu0_rows(2, [1, 2, 3], [1, 2], [0, 2], [2.0, 3.0],
            CpuSerial())
        @test_throws DimensionMismatch Bramble._ilu0_rows(2, [1, 2, 3], [1, 2], [1, 2], [2.0],
            CpuSerial())
        @test_throws DimensionMismatch Bramble._ilu0_rows(2, [1, 2, 3], [1, 2], [1], [2.0, 3.0],
            CpuSerial())
        # a value vector shorter than the pattern reads, at refactor
        Q = Bramble._ilu0_rows(2, [1, 2, 3], [1, 2], [1, 3], [2.0, 9.0, 3.0], CpuSerial())
        @test Q.nzval == [2.0, 3.0]
        @test_throws DimensionMismatch Bramble._ilu0_refactor!(Q, [2.0, 3.0])
        v = [4.0, 0.0, 5.0]
        Bramble._ilu0_refactor!(Q, v)
        @test Q.nzval == [4.0, 5.0]
        @test (@allocated Bramble._ilu0_refactor!(Q, v)) == 0
    end

    @testset "ilu0! refactors in place" begin
        A = cd_matrix((15, 12))
        P = Bramble._ilu0_rows(A, CpuSerial())
        B = copy(A)
        nonzeros(B) .*= 1.5
        nonzeros(B)[1:3:end] .+= 0.25
        @test ilu0!(P, B) === P
        S = ilu_preconditioner(B)
        @test Bramble._ilu_matrix(P) == Bramble._ilu_matrix(S)
        x = [sin(i) for i in 1:size(A, 1)]
        y = similar(x)
        @test ldiv!(y, P, x) == S \ x
        @test (@allocated ilu0!(P, B)) == 0
        @test (@allocated ldiv!(y, P, x)) == 0
        z = copy(x)
        ldiv!(P, z)
        @test z == y
        @test (@allocated ldiv!(P, z)) == 0
        # the same entries, stored in another order within a column
        C = copy(A)
        rowvals(C)[1], rowvals(C)[2] = rowvals(C)[2], rowvals(C)[1]
        @test_throws DimensionMismatch ilu0!(P, C)
        @test_throws DimensionMismatch ilu0!(P, A + sparse([1], [size(A, 1)], [1.0], size(A)...))
    end

    @testset "errors" begin
        # explicit zero on the diagonal of row 2 after elimination: a zero pivot
        Z = sparse([1, 2, 1, 2], [1, 1, 2, 2], [1.0, 1.0, 1.0, 1.0], 2, 2)
        @test_throws "zero pivot in row 2" Bramble._ilu0_rows(Z, CpuSerial())
        @test_throws ArgumentError ilu_preconditioner(Z; policy = CpuSerial())
        P = Bramble._ilu0_rows(sparse([1.0 1.0; 1.0 2.0]), CpuSerial())
        @test_throws ArgumentError ilu0!(P, Z)
        @test_throws ArgumentError Bramble._ilu0_rows(sparse([2, 1], [1, 2], [1.0, 1.0], 2, 2), CpuSerial())
        @test_throws DimensionMismatch Bramble._ilu0_rows(sprand(rng, 3, 4, 0.5), CpuSerial())
        @test_throws ArgumentError Bramble._ilu0_rows(sparse(1.0I, 3, 3), CpuSerial(); grain = 0)
        @test_throws DimensionMismatch ldiv!(zeros(2), P, zeros(3))
    end

    @testset "policy" begin
        A = cd_matrix((9, 9))
        @test ilu_preconditioner(A) isa ILU0Preconditioner
        @test ilu_preconditioner(A; policy = CpuSerial()) isa ILU0Preconditioner
        @test ilu_preconditioner(A; policy = CpuThreaded()) isa ILU0Preconditioner
        P = Bramble._ilu0_rows(A, CpuThreaded(); grain = 1)
        @test Bramble._ilu_threaded_levels(P) == 0
        @test Bramble._ilu_matrix(P) == Bramble._ilu_matrix(ilu_preconditioner(A))
    end
end

end # module
