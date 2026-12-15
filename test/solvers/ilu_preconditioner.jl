module SolversILUPreconditionerTests

using Test
using Bramble
using Bramble: ILU0Preconditioner, ilu0!, CpuSerial, CpuThreaded
using LinearAlgebra: ldiv!, tril, triu, I
using SparseArrays: SparseMatrixCSC, sprand, spdiagm, sparse, nonzeros
using Random: MersenneTwister

# `ilu_preconditioner` (solvers/ilu_preconditioner.jl) against references that share no code
# with it: a dense row-wise ILU(0), exactness on a tridiagonal matrix, and the packed factors
# applied by dense triangular solves. Also `ilu0!`, its allocation, and the error cases. The
# GMRES iteration counts and `solve(...; preconditioner = :ilu0)` need LinearSolve and
# SciMLBase, so they are in test/ext/ilu_preconditioner_ext.jl.

# Independent dense reference: textbook row-wise (IKJ) ILU(0) on a dense copy, updates kept
# only on the stored pattern. Returns the packed LU (strict lower of unit `L`, upper `U`).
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

function _packed(P)
    n = size(P, 1)
    M = zeros(eltype(P), n, n)
    for j in 1:n, p in P.colptr[j]:(P.colptr[j + 1] - 1)

        M[P.rowval[p], j] = P.nzval[p]
    end
    return M
end

@testset "ILU(0) factorization" begin
    rng = MersenneTwister(7)
    for n in (1, 2, 12, 60), T in (Float64, ComplexF64)

        A = sprand(rng, T, n, n, min(1.0, 4 / n)) + 6 * I
        P = ilu_preconditioner(A)
        @test P isa ILU0Preconditioner
        @test _packed(P) ≈ _dense_ilu0(A)
        # on a tridiagonal matrix ILU(0) is exact LU
        Tm = spdiagm(-1 => fill(T(-1), n - 1), 0 => fill(T(3), n), 1 => fill(T(-2), n - 1))
        Pt = ilu_preconditioner(Tm)
        b = rand(rng, T, n)
        @test Tm * ldiv!(similar(b), Pt, b) ≈ b
        # y = (LU)⁻¹ x against the dense packed factors
        M = _packed(P)
        L = tril(M, -1) + I
        U = triu(M)
        x = rand(rng, T, n)
        @test ldiv!(similar(x), P, x) ≈ U \ (L \ x)
    end

    @testset "ilu0! refactors in place" begin
        A = sprand(rng, 30, 30, 0.15) + 6 * I
        P = ilu_preconditioner(A)
        B = copy(A)
        nonzeros(B) .*= 1.5
        B += 0 * I
        nonzeros(B)[P.diagptr] .+= 1.0
        @test ilu0!(P, B) === P
        @test _packed(P) ≈ _dense_ilu0(B)
        ilu0!(P, B)
        @test (@allocated ilu0!(P, B)) == 0
        x = rand(rng, 30)
        y = similar(x)
        ldiv!(y, P, x)
        @test (@allocated ldiv!(y, P, x)) == 0
        z = copy(x)
        ldiv!(P, z)
        @test (@allocated ldiv!(P, z)) == 0
        @test_throws DimensionMismatch ilu0!(P, sprand(rng, 30, 30, 0.3) + 6 * I)
    end

    @testset "errors" begin
        @test_throws ArgumentError ilu_preconditioner(sparse([1, 2, 2], [2, 1, 2], [1.0, 1.0, 1.0], 2, 2))
        # explicit zero on the diagonal: a zero pivot
        @test_throws ArgumentError ilu_preconditioner(sparse([1, 2, 1, 2], [1, 1, 2, 2], [0.0, 1.0, 1.0, 1.0], 2, 2))
        # no stored diagonal entry
        @test_throws ArgumentError ilu_preconditioner(sparse([2, 1], [1, 2], [1.0, 1.0], 2, 2))
        @test_throws DimensionMismatch ilu_preconditioner(sprand(rng, 3, 4, 0.5))
        @test_throws DimensionMismatch ldiv!(zeros(2), ilu_preconditioner(sparse(1.0I, 3, 3)), zeros(3))
    end

    @testset "integer matrix refused, Rational exact" begin
        # the factors keep the element type, which an `Int` cannot hold once ILU(0) divides,
        # nor the parts of a `Complex{Int}`
        Ai = sparse([4 -1 0; -1 4 -1; 0 -1 4])
        for policy in (CpuSerial(), CpuThreaded()), A in (Ai, complex(Ai))

            e = try
                ilu_preconditioner(A; policy = policy)
                nothing
            catch err
                err
            end
            @test e isa ArgumentError
            @test occursin(string(typeof(A)), e.msg)
        end
        @test_throws ArgumentError ilu_preconditioner(Matrix(Ai))
        # tridiagonal: ILU(0) is the exact LU, and nothing leaves `Rational`
        Aq = SparseMatrixCSC{Rational{Int}, Int}(Ai)
        bq = Rational{Int}[1, 2, 3]
        x = ilu_preconditioner(Aq) \ bq
        @test eltype(x) === Rational{Int}
        @test x == Matrix(Aq) \ bq
    end
end

end # module
