# ic_preconditioner.jl
#
# `ic_preconditioner` (solvers/ic_preconditioner.jl) against references that share no code
# with it: a dense right-looking IC(0) on the pattern of the lower triangle, exactness on a
# tridiagonal matrix, and the ILU(0) factors of the same matrix, whose unit `L` scaled by the
# square root of `U`'s diagonal is the IC(0) factor. Also `ic0!`, the wrappers, the error
# cases, allocation, and the symmetrized matrices of forms on non-uniform meshes.
module SolversICPreconditionerTests

using Test
using Bramble
using Bramble: IC0Preconditioner, ic0!, ILU0Preconditioner
using ..TestUtils: WITH_3D_TESTS, random_mesh, thrown
using LinearAlgebra: ldiv!, tril, triu, diag, Diagonal, Symmetric, Hermitian, I, istril, norm
using SparseArrays: SparseMatrixCSC, sprand, spdiagm, sparse, nonzeros
using Random: MersenneTwister

# Dense IC(0) on the pattern of tril(A), written from the textbook right-looking loop.
function _dense_ic0(A)
    n = size(A, 1)
    L = Matrix(tril(A))
    S = Matrix(tril(A)) .!= 0
    for j in 1:n
        L[j, j] = sqrt(L[j, j])
        for i in (j + 1):n
            S[i, j] && (L[i, j] /= L[j, j])
        end
        for k in (j + 1):n
            S[k, j] || continue
            for i in k:n
                S[i, j] && S[i, k] && (L[i, k] -= L[i, j] * L[k, j])
            end
        end
    end
    return L
end

# The dense Cholesky factor, from the same right-looking loop with no zero-fill rule.
function _cholesky_lower(A)
    n = size(A, 1)
    L = tril(copy(A))
    for j in 1:n
        L[j, j] = sqrt(L[j, j])
        L[(j + 1):n, j] ./= L[j, j]
        for k in (j + 1):n
            L[k:n, k] .-= L[k:n, j] .* L[k, j]
        end
    end
    return L
end

# A random symmetric, strictly diagonally dominant sparse matrix.
function _spd(rng, T, n)
    B = sprand(rng, T, n, n, min(1.0, 4 / n))
    return B + B' + T(2n) * I
end

_tridiagonal(T, n) = spdiagm(-1 => fill(T(-1), n - 1), 0 => fill(T(2.5), n), 1 => fill(T(-1), n - 1))

# A variable-coefficient diffusion plus reaction form on a non-uniform mesh, with its load.
function _forms(ns)
    W = gridspace(random_mesh(ns))
    κ = Rₕ(W, x -> 1.0 + 10.0 * x[1] * x[2])
    a = form(W, W, (u, v) -> inner₊(κ * ∇ₕ(u), ∇ₕ(v)) + 0.1 * innerₕ(u, v))
    l = form(W, v -> innerₕ(x -> 1.0 + x[1], v))
    return a, l
end

_message(f) = sprint(showerror, thrown(f))

function _allocations(P, A, y, x)
    ic0!(P, A)
    ldiv!(y, P, x)
    return (@allocated ic0!(P, A)), (@allocated ldiv!(y, P, x)), (@allocated ldiv!(P, y))
end

@testset "IC(0) factorization" begin
    rng = MersenneTwister(11)
    for n in (1, 2, 12, 60)
        A = _spd(rng, Float64, n)
        P = ic_preconditioner(A)
        @test P isa IC0Preconditioner
        @test size(P) == (n, n)
        L = Bramble._ic_matrix(P)
        @test istril(L)
        @test Matrix(L) ≈ _dense_ic0(A)
        x = rand(rng, n)
        @test P \ x ≈ Matrix(L)' \ (Matrix(L) \ x)
        z = copy(x)
        @test ldiv!(P, z) === z
        @test z ≈ P \ x
    end

    @testset "exact on a tridiagonal matrix" begin
        for n in (1, 2, 10, 50)
            Tm = _tridiagonal(Float64, n)
            b = rand(rng, n)
            @test ic_preconditioner(Tm) \ b ≈ Matrix(Tm) \ b
            @test Matrix(Bramble._ic_matrix(ic_preconditioner(Tm))) ≈ _cholesky_lower(Matrix(Tm))
        end
    end

    @testset "IC(0) L is ILU(0) L times sqrt(diag(U))" begin
        A = _spd(rng, Float64, 40)
        Pu = ilu_preconditioner(A)
        @test Pu isa ILU0Preconditioner
        M = Matrix(SparseMatrixCSC(40, 40, Pu.colptr, Pu.rowval, Pu.nzval))
        Lu = tril(M, -1) + I
        @test Matrix(Bramble._ic_matrix(ic_preconditioner(A))) ≈ Lu * Diagonal(sqrt.(diag(M)))
    end

    @testset "Float32" begin
        A = _spd(rng, Float32, 30)
        P = ic_preconditioner(A)
        @test eltype(P) === Float32
        L = Bramble._ic_matrix(P)
        @test eltype(L) === Float32
        @test norm(Matrix(L) - _dense_ic0(Float64.(A)), Inf) <= 1.0f-5 * norm(_dense_ic0(Float64.(A)), Inf)
        x = rand(rng, Float32, 30)
        @test eltype(P \ x) === Float32
    end
end

@testset "IC(0) input: wrappers and rounding" begin
    rng = MersenneTwister(5)
    A = _spd(rng, Float64, 25) + _tridiagonal(Float64, 25)
    Lref = Bramble._ic_matrix(ic_preconditioner(A))
    # each wrapper reads only its stored triangle
    @test Bramble._ic_matrix(ic_preconditioner(Symmetric(triu(A)))) ≈ Lref
    @test Bramble._ic_matrix(ic_preconditioner(Symmetric(tril(A), :L))) ≈ Lref
    @test Bramble._ic_matrix(ic_preconditioner(Hermitian(triu(A)))) ≈ Lref
    # an unsymmetric matrix in a wrapper is not checked: its stored triangle is the operator
    U = triu(A)
    @test Bramble._ic_matrix(ic_preconditioner(Symmetric(U + tril(sprand(rng, 25, 25, 0.2), -1)))) ≈ Lref
    @test Bramble._ic_matrix(ic_preconditioner(Matrix(A))) ≈ Lref
    # symmetric only to rounding: accepted
    B = copy(A)
    B[2, 1] *= 1 + 1.0e-13
    @test Bramble._ic_matrix(ic_preconditioner(B)) ≈ Lref
end

@testset "IC(0) errors" begin
    Tm = _tridiagonal(Float64, 10)
    Bad = copy(Tm)
    Bad[3, 3] = -1.0
    @test_throws ArgumentError ic_preconditioner(Bad)
    @test occursin("pivot", _message(() -> ic_preconditioner(Bad)))
    @test occursin("column 3", _message(() -> ic_preconditioner(Bad)))
    # a non-finite pivot met on refactor, which reads no entry twice
    Nan = copy(Tm)
    Nan[1, 1] = NaN
    @test_throws ArgumentError ic0!(ic_preconditioner(Tm), Nan)
    @test occursin("column 1", _message(() -> ic0!(ic_preconditioner(Tm), Nan)))
    # a NaN or Inf is refused at build, also where the factorization never reads it
    for v in (NaN, Inf)
        U = copy(Tm)
        U[1, 2] = v
        @test_throws ArgumentError ic_preconditioner(U)
        @test occursin("(1, 2) is not finite", _message(() -> ic_preconditioner(U)))
        @test occursin("(1, 2) is not finite", _message(() -> ic_preconditioner(Symmetric(U))))
        # a wrapper reads only its stored triangle
        @test Bramble._ic_matrix(ic_preconditioner(Symmetric(U, :L))) ≈ Bramble._ic_matrix(ic_preconditioner(Tm))
    end
    # a NaN does not hide an asymmetry elsewhere
    M = copy(Tm)
    M[1, 4] = NaN
    M[3, 2] = 100.0
    @test_throws ArgumentError ic_preconditioner(M)
    @test occursin("not finite", _message(() -> ic_preconditioner(M)))
    # integer entries are refused rather than converted
    @test_throws ArgumentError ic_preconditioner(sparse([4 1; 1 4]))
    @test_throws ArgumentError ic_preconditioner(Symmetric(sparse([4 1; 1 4])))
    @test occursin("floating-point", _message(() -> ic_preconditioner(sparse([4 1; 1 4]))))
    # a wrapper must hold a SparseMatrixCSC; only a plain dense Matrix is converted
    @test_throws ArgumentError ic_preconditioner(Symmetric(Matrix(Tm)))
    N = copy(Tm)
    N[2, 1] = -0.5
    @test_throws ArgumentError ic_preconditioner(N)
    @test occursin("symmetrize = true", _message(() -> ic_preconditioner(N)))
    # no stored diagonal
    Z = sparse([2, 1], [1, 2], [1.0, 1.0], 2, 2)
    @test_throws ArgumentError ic_preconditioner(Z)
    @test occursin("diagonal", _message(() -> ic_preconditioner(Z)))
    @test_throws DimensionMismatch ic_preconditioner(sprand(3, 4, 0.5))
    @test_throws ArgumentError ic_preconditioner(sparse(ComplexF64.(Tm)))
    @test_throws ArgumentError ic_preconditioner(Diagonal(ones(3)))
    # the stored pattern refuses a different matrix on refactor
    P = ic_preconditioner(Tm)
    @test_throws DimensionMismatch ic0!(P, Tm + spdiagm(2 => ones(8), -2 => ones(8)))
    @test_throws DimensionMismatch ic0!(P, _tridiagonal(Float64, 9))
    @test_throws DimensionMismatch ldiv!(zeros(10), P, ones(9))
    @test_throws DimensionMismatch ldiv!(zeros(9), P, ones(10))
    # a wrapper on refactor must store the triangle P was built from
    B = sparse([14.0 1 0; 7 15 2; 0 3 19])
    Pu = ic_preconditioner(Symmetric(B, :U))
    @test_throws ArgumentError ic0!(Pu, Symmetric(B, :L))
    @test occursin("upper triangle, but A stores the lower", _message(() -> ic0!(Pu, Symmetric(B, :L))))
    Pl = ic_preconditioner(Symmetric(B, :L))
    @test_throws ArgumentError ic0!(Pl, Hermitian(B, :U))
    @test occursin("lower triangle, but A stores the upper", _message(() -> ic0!(Pl, Hermitian(B, :U))))
    @test_throws ArgumentError ic0!(ic_preconditioner(Tm), Symmetric(Tm, :U))
    # a matching wrapper, or a plain matrix, refactors as at build
    @test Bramble._ic_matrix(ic0!(Pu, Hermitian(B, :U))) ≈ Bramble._ic_matrix(ic_preconditioner(Symmetric(B, :U)))
    @test Bramble._ic_matrix(ic0!(Pl, Symmetric(B, :L))) ≈ Bramble._ic_matrix(ic_preconditioner(Symmetric(B, :L)))
    @test Bramble._ic_matrix(ic0!(P, Symmetric(Tm, :L))) ≈ Bramble._ic_matrix(ic_preconditioner(Tm))
end

@testset "ic0! refactors in place" begin
    rng = MersenneTwister(3)
    A = _spd(rng, Float64, 30)
    P = ic_preconditioner(A)
    B = copy(A)
    nonzeros(B) .*= 1.5
    @test ic0!(P, B) === P
    @test Matrix(Bramble._ic_matrix(P)) ≈ _dense_ic0(B)
    Pw = ic_preconditioner(Symmetric(triu(A)))
    @test ic0!(Pw, Symmetric(triu(B))) === Pw
    @test Matrix(Bramble._ic_matrix(Pw)) ≈ _dense_ic0(B)
    x = rand(rng, 30)
    @test _allocations(P, B, similar(x), x) == (0, 0, 0)
    @test _allocations(Pw, Symmetric(triu(B)), similar(x), x) == (0, 0, 0)
end

@testset "IC(0) of non-uniform 2D forms" begin
    a, l = _forms((17, 17))
    A, F = assemble(a, l; dirichlet = :boundary => (x -> x[1]), symmetrize = true)
    P = ic_preconditioner(A)
    L = Bramble._ic_matrix(P)
    @test Matrix(L) ≈ _dense_ic0(A)
    y = P \ F
    @test all(isfinite, y)
    @test L * (L' * y) ≈ F
    # the form method imposes and symmetrizes the Dirichlet rows itself
    @test Bramble._ic_matrix(ic_preconditioner(a; dirichlet = :boundary)) ≈ L
    # without symmetrizing, the Dirichlet rows break symmetry
    @test occursin("symmetrize = true", _message(() -> ic_preconditioner(assemble(a; dirichlet = :boundary))))
    # without Dirichlet rows the form matrix is factored as assembled
    @test Bramble._ic_matrix(ic_preconditioner(a)) ≈ Bramble._ic_matrix(ic_preconditioner(assemble(a)))
end

# The 3D case runs nightly (`slow`), as `unit` builds no 3D meshes.
WITH_3D_TESTS && @testset "IC(0) of a non-uniform 3D form" begin
    a, l = _forms((7, 7, 7))
    A, F = assemble(a, l; dirichlet = :boundary => (x -> 0.0), symmetrize = true)
    L = Bramble._ic_matrix(ic_preconditioner(A))
    @test Matrix(L) ≈ _dense_ic0(A)
    @test Bramble._ic_matrix(ic_preconditioner(a; dirichlet = :boundary)) ≈ L
end

end # module
