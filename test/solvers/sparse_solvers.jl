module SolversSparseSolversTests

using Test
using Bramble
using LinearAlgebra
using SparseArrays
using Random
import ForwardDiff
using DifferentiationInterface: AutoForwardDiff
import DifferentiationInterface as DI
using ..TestUtils: WITH_SLOW_TESTS, WITH_ACCELERATE, child_julia
using Bramble: refactor!, sparse_factorize, sparse_refactor!, mumps_factorize, mumps_solve,
               mumps_refactor!, DefaultFactorization, AccelerateFactorization, MUMPSFactorization,
               _default_wants_accelerate

# Core fallback and validation.
@testset "Sparse solver interface" begin
    I1 = interval(0.0, 1.0)
    Ω1 = mesh(domain(I1, :boundary => boundary_symbols(I1)), 10, true)
    W1 = gridspace(Ω1)
    a1 = form(W1, W1, (u, v) -> inner₊(∇ₕ(u), ∇ₕ(v)))
    l1 = form(W1, v -> innerₕ(Rₕ(W1, x -> sin(π * x)), v))
    A, F = assemble(a1, l1; dirichlet = :boundary => x -> 0.0, symmetrize = true)

    # 1. Alias equivalence
    @test sparse_refactor! === refactor!

    # The extensions extend the public `X_refactor!` themselves: no `_X_refactor!` layer between.
    for n in (:mumps, :accelerate)
        @test !isdefined(Bramble, Symbol(:_, n, :_refactor!))
    end

    # 2. Default pde_solve
    u_default = pde_solve(A, F)
    @test isapprox(u_default, Matrix(A) \ F; atol = 1e-12)

    # 3. pde_solve on Factorization object
    fact_lu = lu(A)
    @test isapprox(pde_solve(fact_lu, F), u_default; atol = 1e-12)

    # 4. Unknown solver error
    @test_throws ArgumentError sparse_factorize(A; solver = :nonexistent_solver)
    @test_throws ArgumentError sparse_factorize(a1; solver = :nonexistent_solver)
    @test_throws ArgumentError pde_solve(A, F; solver = :nonexistent_solver)

    # 5. Type safety: refactor! only accepts SparseMatrixCSC (or BilinearForm)
    @test_throws ArgumentError refactor!(fact_lu, Matrix(A))
    @test_throws ArgumentError refactor!(fact_lu, [1.0, 2.0])

    # 6. Type safety: sparse_factorize only accepts SparseMatrixCSC
    @test_throws MethodError sparse_factorize(Matrix(A))
end

# `sparse_factorize` converts a CSR matrix to `SparseMatrixCSC` before it factors. A child
# process loads `SparseMatricesCSR`, which this process must not (its absence is tested
# elsewhere). Slow group only: the child loads the test environment (about 75 s).
WITH_SLOW_TESTS && @testset "sparse_factorize, CSR input" begin
    code = raw"""
    using Bramble, SparseArrays, SparseMatricesCSR
    C = sparsecsr([1, 2, 3], [1, 2, 3], [2.0, 3.0, 4.0], 3, 3)
    f = Bramble.sparse_factorize(C; solver = :default)
    println(f isa Bramble.DefaultFactorization)
    println(f \ [2.0, 3.0, 4.0] ≈ ones(3))
    """
    r = child_julia(code; env = ["JULIA_PKG_PRECOMPILE_AUTO" => "0"])
    @test r.exited
    r.exited || println(r.out)
    lines = split(r.out, '\n'; keepempty = false)
    @test lines == ["true", "true"]
end

# The solver wrappers forward to extension methods that narrow on the same signature; when
# the weak dependency is not loaded the `::Any` fallback must raise its message. The suite
# process may have loaded the extensions, so every fallback runs in a child process on the
# root project (which loads none) built from `Base.julia_cmd()`, so that it keeps the parent's
# coverage flag. The oracle is the exact error message the fallback owes the user.
const FALLBACK_CHILD = raw"""
using Bramble, SparseArrays, LinearAlgebra, Random
using Bramble: refactor!, sparse_factorize, sparse_refactor!, mumps_factorize, mumps_solve,
               mumps_refactor!, DefaultFactorization, AccelerateFactorization, MUMPSFactorization
Random.seed!(7)
I1 = interval(0.0, 1.0)
W = gridspace(mesh(domain(I1, :boundary => boundary_symbols(I1)), 10, true))
a = form(W, W, (u, v) -> inner₊(∇ₕ(u), ∇ₕ(v)))
l = form(W, v -> innerₕ(Rₕ(W, x -> sin(π * x)), v))
bc = :boundary => x -> 0.0
A, F = assemble(a, l; dirichlet = bc, symmetrize = true)
struct FakeAcc <: AccelerateFactorization{Float64} end
struct FakeMUMPS <: MUMPSFactorization{Float64} end
function probe(label, f)
    msg = try
        f()
        "NOERROR"
    catch e
        e isa ErrorException ? e.msg : "OTHER " * sprint(showerror, e)
    end
    println(label, "\t", replace(msg, '\n' => ' '))
end
function works(label, f)
    msg = try
        f() ? "WORKS" : "WRONG"
    catch e
        "OTHER " * sprint(showerror, e)
    end
    println(label, "\t", replace(msg, '\n' => ' '))
end
probe("amg_matrix", () -> amg_preconditioner(A))
probe("amg_form", () -> amg_preconditioner(a; dirichlet = bc))
probe("amg_operator", () -> Bramble._amg_operator(A))
probe("mumps_factorize", () -> mumps_factorize(A))
probe("mumps_factorize_form", () -> mumps_factorize(a; dirichlet = bc))
probe("mumps_solve", () -> mumps_solve(A, F))
probe("mumps_solve_form", () -> mumps_solve(a, l; dirichlet = bc))
probe("mumps_refactor", () -> mumps_refactor!(FakeMUMPS(), A))
probe("refactor_mumps", () -> refactor!(FakeMUMPS(), A))
uref = Matrix(A) \ F
works("default_factorize", () -> sparse_factorize(A) \ F ≈ uref)
works("default_factorize_form", () -> sparse_factorize(a; dirichlet = bc) \ F ≈ uref)
function refactored(refactor, A, F)
    f = sparse_factorize(A)
    refactor(f, 2A)
    return f isa DefaultFactorization && f \ F ≈ Matrix(2A) \ F
end
works("default_sparse_refactor", () -> refactored(sparse_refactor!, A, F))
works("default_refactor", () -> refactored(refactor!, A, F))
probe("accelerate_factorize", () -> sparse_factorize(A; solver = :accelerate))
probe("accelerate_solve", () -> pde_solve(A, F; solver = :accelerate))
probe("refactor_accelerate", () -> refactor!(FakeAcc(), A))
probe("acc_factorize_direct", () -> Bramble.accelerate_factorize(A))
probe("acc_factorize_form", () -> Bramble.accelerate_factorize(a; dirichlet = bc))
probe("acc_solve_direct", () -> Bramble.accelerate_solve(A, F))
probe("acc_solve_form", () -> Bramble.accelerate_solve(a, l; dirichlet = bc, symmetrize = true))
probe("acc_refactor_direct", () -> Bramble.accelerate_refactor!(FakeAcc(), A))
works("pde_default", () -> pde_solve(A, F; solver = :default) ≈ uref)
probe("pde_mumps", () -> pde_solve(A, F; solver = :mumps))
probe("sparse_factorize_mumps", () -> sparse_factorize(A; solver = :mumps))
works("sparse_factorize_default", () -> sparse_factorize(A; solver = :default) \ F ≈ uref)
"""

function _fallback_messages()
    r = child_julia(FALLBACK_CHILD; project = pkgdir(Bramble), env = ["JULIA_PKG_PRECOMPILE_AUTO" => "0"])
    @test r.exited
    r.exited || println(r.out)
    out = r.out
    return Dict(Pair(split(l, '\t'; limit = 2)...) for l in split(out, '\n'; keepempty = false))
end

@testset "Fallbacks without the weak dependency" begin
    msg = _fallback_messages()
    needs(pkg, name) = "$name requires $pkg.jl. Add `using $pkg` before calling this function."

    @test msg["amg_matrix"] == needs("AlgebraicMultigrid", "amg_preconditioner")
    @test msg["amg_form"] == needs("AlgebraicMultigrid", "amg_preconditioner")
    @test msg["amg_operator"] == needs("AlgebraicMultigrid", "preconditioner = :amg")

    for k in ("mumps_factorize", "mumps_factorize_form", "sparse_factorize_mumps")
        @test msg[k] == needs("MUMPS", "mumps_factorize")
    end
    for k in ("mumps_solve", "mumps_solve_form", "pde_mumps")
        @test msg[k] == needs("MUMPS", "mumps_solve")
    end
    for k in ("mumps_refactor", "refactor_mumps")
        @test msg[k] == needs("MUMPS", "mumps_refactor!")
    end

    # The default backend needs no package: every entry solves.
    for k in ("default_factorize", "default_factorize_form", "sparse_factorize_default",
        "pde_default", "default_sparse_refactor", "default_refactor")
        @test msg[k] == "WORKS"
    end

    # Off macOS the wrapper rejects the platform first; on macOS the fallback speaks.
    for (k, name) in (
        ("accelerate_factorize", "accelerate_factorize"), ("accelerate_solve", "accelerate_solve"),
        ("refactor_accelerate", "accelerate_refactor!"),
        ("acc_factorize_direct", "accelerate_factorize"),
        ("acc_factorize_form", "accelerate_factorize"),
        ("acc_solve_direct", "accelerate_solve"), ("acc_solve_form", "accelerate_solve"),
        ("acc_refactor_direct", "accelerate_refactor!"))
        if Sys.isapple()
            @test msg[k] == needs("AppleAccelerate", name)
        else
            @test msg[k] == "OTHER ArgumentError: AppleAccelerate is only supported on macOS (darwin)."
        end
    end
end

@testset "pde_solve, non-uniform mesh" begin
    Random.seed!(11)
    I1 = interval(0.0, 1.0)
    W = gridspace(mesh(domain(I1, :boundary => boundary_symbols(I1)), 12, false))
    a = form(W, W, (u, v) -> inner₊(∇ₕ(u), ∇ₕ(v)))
    l = form(W, v -> innerₕ(Rₕ(W, x -> sin(π * x)), v))
    bc = :boundary => x -> 0.0
    A, F = assemble(a, l; dirichlet = bc)
    u_ref = Matrix(A) \ F    # dense LU: not the sparse code under test

    @test pde_solve(A, F) ≈ u_ref rtol = 1e-10
    @test sparse_factorize(a; dirichlet = bc) \ F ≈ u_ref rtol = 1e-10

    # `_normalize_sym` reads the shared spellings; `_ext_fallback` names the package.
    @test Bramble._normalize_sym.((:spd, :definite, 1, :symmetric, 2, :unsymmetric, 0, :auto, nothing, :x)) ==
          (:spd, :spd, :spd, :symmetric, :symmetric, :unsymmetric, :unsymmetric, :auto, :auto, :unknown)
    @test_throws ErrorException Bramble._ext_fallback(:BrambleNoSuchExt, "f", A)
    @test_throws ArgumentError Bramble._ext_fallback(:BrambleForwardDiffExt, "f", Matrix(A))

    # A dense matrix is not a sparse system: no method.
    @test_throws MethodError pde_solve(Matrix(A), F)
end

# A matrix and a load of different float types (gpena/Bramble.jl#1239). SparseArrays' `\`
# inferred a `Union` of the two, so `pde_solve` inferred the `Union`, which Enzyme rejects.
# These are the five pairs where `\` inferred one. Oracle: dense LU of the `Float64` matrix,
# outside the code under test.
@testset "pde_solve, mixed precision (#1239)" begin
    Random.seed!(1239)
    I1 = interval(0.0, 1.0)
    W = gridspace(mesh(domain(I1 × I1), (7, 6), (false, false)))
    A = assemble(form(W, W, (u, v) -> inner₊(∇ₕ(u), ∇ₕ(v)) + innerₕ(u, v)))
    n = size(A, 1)
    Fv = [1.0 + sin(i) for i in 1:n]
    u_ref = Matrix(A) \ Fv
    pairs = ((Float32, Float64), (Float32, ComplexF64), (Float64, ComplexF32),
        (ComplexF32, Float64), (ComplexF32, ComplexF64))
    for (TA, TF) in pairs
        At = SparseMatrixCSC{TA, Int}(A)
        Ft = TF.(Fv)
        S = Vector{promote_type(TA, TF)}
        u = @inferred pde_solve(At, Ft)
        @test u isa S
        @test u ≈ u_ref rtol = 1e-4
        u = @inferred pde_solve(At, Ft; solver = :default)
        @test u isa S
        @test u ≈ u_ref rtol = 1e-4
    end

    # A real `A` solved in the complex type of a complex load. It threw an `InexactError`
    # before, converting the load to the matrix's real type.
    Fc = complex.(Fv, cos.(1:n))
    @test pde_solve(A, Fc) ≈ Matrix(A) \ Fc rtol = 1e-10
    # A complex load of the other precision on a real symmetric `A`. SparseArrays' symmetric
    # route converts the load to the matrix's real type and threw `InexactError`.
    u = @inferred pde_solve(A, ComplexF32.(Fc))
    @test u isa Vector{ComplexF64}
    @test u ≈ Matrix(A) \ Fc rtol = 1e-4
    u = @inferred pde_solve(SparseMatrixCSC{Float32, Int}(A), Fc)
    @test u isa Vector{ComplexF64}
    @test u ≈ Matrix(A) \ Fc rtol = 1e-4

    # An overdetermined `A`: `:default` hands it to `\` and returns the promoted type.
    # Oracle: the dense least-squares solve of the `Float64` copy.
    R = SparseMatrixCSC{Float32, Int}([A; sparse(ones(1, n))])
    Fr = [1.0 + sin(i) for i in 1:(n + 1)]
    u = @inferred pde_solve(R, Fr)
    @test u isa Vector{Float64}
    @test u ≈ Matrix{Float64}(R) \ Fr rtol = 1e-4

    # An empty `Vector{Union{}}` load gives the zero vector of the matrix's type, with or
    # without SparseConnectivityTracer loaded (its `\` methods match `Union{}`).
    @test pde_solve(spzeros(Float64, 0, 0), Vector{Union{}}(undef, 0)) == Float64[]
    @test pde_solve(spzeros(Float64, 0, 0), Vector{Union{}}(undef, 0)) isa Vector{Float64}
    @test pde_solve(spzeros(Float64, 0, 3), Vector{Union{}}(undef, 0)) == zeros(3)
    @test_throws DimensionMismatch pde_solve(spzeros(Float64, 2, 2), Vector{Union{}}(undef, 0))
end

# A `Float16` matrix is not a `_BLASFloat`, so `:default` reaches the generic `\`, where CHOLMOD
# converts a `ComplexF64` load to `Float32` and threw `InexactError` (gpena/Bramble.jl#1474).
# Oracle: dense solve of the `Float64` copy; 1e-2 is the limit of `Float16` entries solved
# through `Float32`.
@testset "pde_solve, Float16 matrix (#1474)" begin
    n = 12
    sym = spdiagm(-1 => -ones(n - 1), 0 => 4ones(n), 1 => -ones(n - 1))
    unsym = spdiagm(-1 => -1.25ones(n - 1), 0 => 4ones(n), 1 => -ones(n - 1))
    for M in (sym, unsym), TF in (Float16, Float32, Float64, ComplexF32, ComplexF64)

        A = SparseMatrixCSC{Float16, Int}(M)
        F = TF <: Complex ? TF.(sin.(1:n) .+ im .* cos.(1:n)) : TF.(sin.(1:n))
        F0 = copy(F)
        u = pde_solve(A, F)
        @test u isa Vector{promote_type(Float16, TF)}
        @test u ≈ ComplexF64.(Matrix(A)) \ ComplexF64.(F) rtol = 1e-2
        @test F == F0
    end
end

@testset "pde_solve, assembled promotion (#1321)" begin
    # `A` and `F` come from a form, so the solve runs in their promoted type. Oracle: dense
    # LU of the assembled matrix, in that type.
    function assembled_case(T, bc)
        J = interval(T(0), T(1))
        be = backend(; vector_type = Vector{T}, matrix_type = SparseMatrixCSC{T, Int})
        W = gridspace(mesh(domain(J, :boundary => boundary_symbols(J)), 12, false; backend = be))
        a = form(W, W, (u, v) -> inner₊(∇ₕ(u), ∇ₕ(v)))
        l = form(W, v -> innerₕ(Rₕ(W, x -> sin(π * x)), v))
        return assemble(a, l; dirichlet = bc)
    end

    # Float64 form, complex data: a pin, it solved in the complex type before the fix.
    A, F = assembled_case(Float64, :boundary => x -> 1.0 + 1.0im)
    @test eltype(A) === Float64 && eltype(F) === ComplexF64
    u = pde_solve(A, F)
    @test eltype(u) === ComplexF64
    @test u ≈ Matrix(A) \ F rtol = 1e-10

    # Float32 form, Float64 data: the solve returned Float32 before the fix.
    A, F = assembled_case(Float32, :boundary => x -> 0.1)
    @test eltype(A) === Float32 && eltype(F) === Float64
    u = pde_solve(A, F)
    @test eltype(u) === Float64
    @test u ≈ Matrix{Float64}(A) \ F rtol = 1e-10

    # Float32 form, ComplexF64 data: it threw an `InexactError` before the fix.
    A, F = assembled_case(Float32, :boundary => x -> 0.1 + 0.2im)
    @test eltype(F) === ComplexF64
    u = pde_solve(A, F)
    @test eltype(u) === ComplexF64
    @test u ≈ Matrix{ComplexF64}(A) \ F rtol = 1e-10

    # A rectangular real `A` with a complex load: least squares in the complex type.
    Ar = [A; sparse(ones(Float32, 1, size(A, 2)))]
    Fr = complex.(1.0 .+ sin.(1:size(Ar, 1)), cos.(1:size(Ar, 1)))
    u = pde_solve(Ar, Fr)
    @test eltype(u) === ComplexF64
    @test u ≈ Matrix{ComplexF64}(Ar) \ Fr rtol = 1e-4
end

# `:default` reads `kind` and `sym` only when it takes the Accelerate route (macOS, the
# extension loaded, a symmetric `A`). On `A \\ F` they are accepted and ignored, so the same
# call throws or returns by platform: an unsymmetric `A` never takes the route.
@testset "pde_solve :default, kind and sym" begin
    S = sparse([2.0 -1.0 0.0; -1.0 2.0 -1.0; 0.0 -1.0 2.0])
    N = sparse([2.0 -1.0 0.0; 0.0 2.0 -1.0; 0.0 0.0 2.0])
    F = [1.0, 2.0, 3.0]

    @test pde_solve(N, F; kind = :bogus) == N \ F
    @test pde_solve(N, F; sym = :bogus) == N \ F
    @test pde_solve(S, F; sym = :bogus) == S \ F

    if Sys.isapple() && Base.get_extension(Bramble, :BrambleAppleAccelerateExt) !== nothing
        @test_throws ArgumentError pde_solve(S, F; kind = :bogus)
    else
        @test pde_solve(S, F; kind = :bogus) == S \ F
    end
    # A keyword `:default` does not take is rejected on every platform.
    @test_throws ArgumentError pde_solve(S, F; bogus = 1)
end

# `sym = nothing` is `sym = :auto` on every backend (gpena/Bramble.jl#1559), the Cholesky
# path of an SPD matrix included. The MUMPS half is in test/ext/mumps_ext.jl.
@testset "sym = nothing is :auto (#1559)" begin
    S = sparse([2.0 -1.0 0.0; -1.0 2.0 -1.0; 0.0 -1.0 2.0])
    N = sparse([2.0 -1.0 0.0; 0.0 2.0 -1.0; 0.0 0.0 2.0])
    F = [1.0, 2.0, 3.0]

    for A in (S, N)
        fa = sparse_factorize(A; sym = :auto)
        fn = sparse_factorize(A; sym = nothing)
        @test typeof(fn) == typeof(fa)
        @test fn.sym === fa.sym
        @test fn.auto === fa.auto
        @test fn \ F == fa \ F
    end
    @test sparse_factorize(S; sym = nothing).fact isa SparseArrays.CHOLMOD.Factor
    @test sparse_factorize(N; sym = nothing).sym === :unsymmetric
    @test_throws ArgumentError sparse_factorize(S; sym = :bogus)
end

@testset "pde_solve uses Accelerate when loaded" begin
    if WITH_ACCELERATE
        # Slow group only: the child loads the whole test environment (about 90 s).
        if WITH_SLOW_TESTS
            # A child on the test project loads AppleAccelerate, which this process may not have.
            code = raw"""
            using Bramble, AppleAccelerate, SparseArrays, Random
            Random.seed!(5)
            I1 = interval(0.0, 1.0)
            W = gridspace(mesh(domain(I1, :boundary => boundary_symbols(I1)), 12, true))
            a = form(W, W, (u, v) -> inner₊(∇ₕ(u), ∇ₕ(v)))
            l = form(W, v -> innerₕ(Rₕ(W, x -> sin(π * x)), v))
            A, F = assemble(a, l; dirichlet = :boundary => x -> 0.0, symmetrize = true)
            println(join(repr.(pde_solve(A, F)), ' '))
            println(join(repr.(Matrix(A) \ F), ' '))
            # The route, not the values: only `accelerate_solve` rejects this `kind`.
            println(try; pde_solve(A, F; kind = :nonsense); "returned"; catch e; nameof(typeof(e)); end)
            # The plain call itself, no keywords: it must take the Accelerate route too.
            println(pde_solve(A, F) == Bramble.accelerate_solve(A, F))
            """
            r = child_julia(code)
            @test r.exited
            r.exited || println(r.out)
            lines = split(r.out, '\n'; keepempty = false)
            u_acc = parse.(Float64, split(lines[1]))
            u_ref = parse.(Float64, split(lines[2]))    # dense LU: not the Accelerate path
            @test u_acc ≈ u_ref rtol = 1e-10
            @test lines[3] == "ArgumentError"
            @test lines[4] == "true"
        end
    else
        # Without AppleAccelerate (off macOS, or on Julia 1.14 for now) `:default` is `\`, bit
        # for bit.
        I1 = interval(0.0, 1.0)
        W = gridspace(mesh(domain(I1, :boundary => boundary_symbols(I1)), 12, true))
        a = form(W, W, (u, v) -> inner₊(∇ₕ(u), ∇ₕ(v)))
        l = form(W, v -> innerₕ(Rₕ(W, x -> sin(π * x)), v))
        A, F = assemble(a, l; dirichlet = :boundary => x -> 0.0, symmetrize = true)
        @test pde_solve(A, F) == A \ F
    end
end

# The dense method is plain LinearAlgebra under the sparse methods' vocabulary, on every OS.
# Oracle: each factorization solves a nonsymmetric or SPD system to the dense `\` answer,
# and the two rejected options raise their exact messages.
@testset "accelerate_factorize, dense" begin
    Random.seed!(3)
    B = rand(5, 5)
    S = B' * B + 5I    # SPD
    N = S + triu(B, 1)    # nonsymmetric
    b = rand(5)
    acc = Bramble.accelerate_factorize
    @test acc(S; sym = :spd) isa Cholesky
    @test acc(S; kind = :cholesky) \ b ≈ S \ b rtol = 1e-12
    @test acc(N; sym = :unsymmetric) isa LU
    @test acc(N; kind = :lu) \ b ≈ N \ b rtol = 1e-12
    @test acc(N; kind = :qr) \ b ≈ N \ b rtol = 1e-12
    @test acc(S) isa Cholesky
    @test acc(N) isa LU
    @test acc(N) \ b ≈ N \ b rtol = 1e-12
    msg_ldlt = "accelerate_factorize does not wrap dense symmetric indefinite factorization; " *
               "call LinearAlgebra.bunchkaufman(A) directly."
    @test_throws ArgumentError(msg_ldlt) acc(S; sym = :symmetric)
    @test_throws ArgumentError(msg_ldlt) acc(S; kind = :ldlt)
    @test_throws ArgumentError(
        "Unknown factorization option for accelerate_factorize: sym=auto, kind=bogus."
    ) acc(S; kind = :bogus)
end

@testset "_default_wants_accelerate" begin
    S = sparse([2.0 -1.0; -1.0 2.0])
    N = sparse([2.0 -1.0; 0.0 2.0])
    for s in (:spd, :definite, 1, :symmetric, 2)
        @test _default_wants_accelerate(N, s)
    end
    @test _default_wants_accelerate(S, :auto)
    @test !_default_wants_accelerate(N, :auto)
    @test !_default_wants_accelerate(S, :unsymmetric)
    @test !_default_wants_accelerate(S, 0)
    @test _default_wants_accelerate(S, nothing)
    @test !_default_wants_accelerate(N, nothing)
end

# The default `pde_solve` differentiates through a `ForwardDiff.Dual` matrix: it factors the
# `Float64` values once and solves each partial against them (the Dual route in
# BrambleForwardDiffExt).
# The DI derivative matches central differences at m = 2 and m = 50 (issue #1114).
# Oracle: the step-difference quotient, which uses no Dual arithmetic.
@testset "pde_solve ForwardDiff derivative" begin
    for m in (2, 50)
        A0 = spdiagm(0 => fill(4.0, m), 1 => fill(-1.0, m - 1), -1 => fill(-1.0, m - 1))
        f(θ) = sum(pde_solve(A0 + θ * spdiagm(0 => ones(m)), ones(m)))
        h = 1e-6
        fd = (f(h) - f(-h)) / (2h)
        @test DI.derivative(f, AutoForwardDiff(), 0.0) ≈ fd rtol = 1e-6
    end
end

end # module
