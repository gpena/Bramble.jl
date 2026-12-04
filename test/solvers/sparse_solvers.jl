module SolversSparseSolversTests

using Test
using Bramble
using LinearAlgebra
using SparseArrays
using Random
using SuiteSparse
import ForwardDiff
using DifferentiationInterface: AutoForwardDiff
import DifferentiationInterface as DI
using ..TestUtils: WITH_SLOW_TESTS, WITH_ACCELERATE, child_output
using Bramble: refactor!, sparse_factorize, sparse_refactor!, sparspak_factorize, sparspak_solve,
               sparspak_refactor!, mumps_factorize, mumps_solve, mumps_refactor!, suitesparse_factorize,
               suitesparse_solve, suitesparse_refactor!, suitesparse_qr_factorize, suitesparse_qr_solve,
               SuiteSparseFactorization, AccelerateFactorization, MUMPSFactorization,
               SparspakFactorization, _default_wants_accelerate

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
    for n in (:suitesparse, :sparspak, :mumps, :accelerate)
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

# `suitesparse_factorize` and `suitesparse_qr_factorize` take a `SparseMatrixCSC`: a CSR matrix
# is a `MethodError`, and `sparse_factorize` is the entry that converts it. A child process
# loads `SparseMatricesCSR`, which this process must not (its absence is tested elsewhere).
# Slow group only: the child loads the test environment (about 75 s).
WITH_SLOW_TESTS && @testset "suitesparse_factorize, CSR input" begin
    code = raw"""
    using Bramble, SparseArrays, SparseMatricesCSR, SuiteSparse
    C = sparsecsr([1, 2, 3], [1, 2, 3], [2.0, 3.0, 4.0], 3, 3)
    refused(f) = try; f(C); "returned"; catch e; nameof(typeof(e)); end
    println(refused(Bramble.suitesparse_factorize))
    println(refused(Bramble.suitesparse_qr_factorize))
    println(Bramble.sparse_factorize(C; solver = :suitesparse) isa Bramble.SuiteSparseFactorization)
    """
    cmd = `$(Base.julia_cmd()) --project=$(dirname(something(Base.active_project()))) --startup-file=no --threads=1 -e $code`
    r = child_output(setenv(cmd, "JULIA_PKG_PRECOMPILE_AUTO" => "0"); timeout = 600)
    @test r.exited
    r.exited || println(r.out)
    lines = split(r.out, '\n'; keepempty = false)
    @test lines == ["MethodError", "MethodError", "true"]
end

# The solver wrappers forward to extension methods that narrow on the same signature; when
# the weak dependency is not loaded the `::Any` fallback must raise its message. The suite
# process may have loaded the extensions, so every fallback runs in a child process on the
# root project (which loads none) built from `Base.julia_cmd()`, so that it keeps the parent's
# coverage flag. The oracle is the exact error message the fallback owes the user.
const FALLBACK_CHILD = raw"""
using Bramble, SparseArrays, Random
using Bramble: refactor!, sparse_factorize, sparspak_factorize, sparspak_solve, sparspak_refactor!,
               mumps_factorize, mumps_solve, mumps_refactor!, suitesparse_factorize,
               suitesparse_solve, suitesparse_refactor!, SuiteSparseFactorization,
               AccelerateFactorization, MUMPSFactorization, SparspakFactorization
Random.seed!(7)
I1 = interval(0.0, 1.0)
W = gridspace(mesh(domain(I1, :boundary => boundary_symbols(I1)), 10, true))
a = form(W, W, (u, v) -> inner₊(∇ₕ(u), ∇ₕ(v)))
l = form(W, v -> innerₕ(Rₕ(W, x -> sin(π * x)), v))
bc = :boundary => x -> 0.0
A, F = assemble(a, l; dirichlet = bc, symmetrize = true)
struct FakeSS <: SuiteSparseFactorization{Float64} end
struct FakeAcc <: AccelerateFactorization{Float64} end
struct FakeMUMPS <: MUMPSFactorization{Float64} end
struct FakeSparspak <: SparspakFactorization{Float64} end
function probe(label, f)
    msg = try
        f()
        "NOERROR"
    catch e
        e isa ErrorException ? e.msg : "OTHER " * sprint(showerror, e)
    end
    println(label, "\t", replace(msg, '\n' => ' '))
end
probe("amg_matrix", () -> amg_preconditioner(A))
probe("amg_form", () -> amg_preconditioner(a; dirichlet = bc))
probe("amg_operator", () -> Bramble._amg_operator(A))
probe("ilu_matrix", () -> ilu_preconditioner(A))
probe("ilu_form", () -> ilu_preconditioner(a; dirichlet = bc))
probe("ilu_operator", () -> Bramble._ilu_operator(A))
probe("sparspak_factorize", () -> sparspak_factorize(A))
probe("sparspak_factorize_form", () -> sparspak_factorize(a; dirichlet = bc))
probe("sparspak_solve", () -> sparspak_solve(A, F))
probe("sparspak_solve_form", () -> sparspak_solve(a, l; dirichlet = bc))
probe("sparspak_refactor", () -> sparspak_refactor!(FakeSparspak(), A))
probe("refactor_sparspak", () -> refactor!(FakeSparspak(), A))
probe("mumps_factorize", () -> mumps_factorize(A))
probe("mumps_factorize_form", () -> mumps_factorize(a; dirichlet = bc))
probe("mumps_solve", () -> mumps_solve(A, F))
probe("mumps_solve_form", () -> mumps_solve(a, l; dirichlet = bc))
probe("mumps_refactor", () -> mumps_refactor!(FakeMUMPS(), A))
probe("refactor_mumps", () -> refactor!(FakeMUMPS(), A))
probe("suitesparse_factorize", () -> suitesparse_factorize(A))
probe("suitesparse_factorize_form", () -> suitesparse_factorize(a; dirichlet = bc))
probe("suitesparse_solve", () -> suitesparse_solve(A, F))
probe("suitesparse_solve_form", () -> suitesparse_solve(a, l; dirichlet = bc, symmetrize = true))
probe("suitesparse_refactor", () -> suitesparse_refactor!(FakeSS(), A))
probe("refactor_suitesparse", () -> refactor!(FakeSS(), A))
probe("accelerate_factorize", () -> sparse_factorize(A; solver = :accelerate))
probe("accelerate_solve", () -> pde_solve(A, F; solver = :accelerate))
probe("refactor_accelerate", () -> refactor!(FakeAcc(), A))
probe("acc_factorize_direct", () -> Bramble.accelerate_factorize(A))
probe("acc_factorize_form", () -> Bramble.accelerate_factorize(a; dirichlet = bc))
probe("acc_solve_direct", () -> Bramble.accelerate_solve(A, F))
probe("acc_solve_form", () -> Bramble.accelerate_solve(a, l; dirichlet = bc, symmetrize = true))
probe("acc_refactor_direct", () -> Bramble.accelerate_refactor!(FakeAcc(), A))
probe("pde_suitesparse", () -> pde_solve(A, F; solver = :suitesparse))
probe("pde_mumps", () -> pde_solve(A, F; solver = :mumps))
probe("pde_sparspak", () -> pde_solve(A, F; solver = :sparspak))
probe("sparse_factorize_mumps", () -> sparse_factorize(A; solver = :mumps))
probe("sparse_factorize_sparspak", () -> sparse_factorize(A; solver = :sparspak))
probe("sparse_factorize_suitesparse", () -> sparse_factorize(A; solver = :suitesparse))
"""

function _fallback_messages()
    root = pkgdir(Bramble)
    cmd = `$(Base.julia_cmd()) --project=$root --startup-file=no --threads=1 -e $FALLBACK_CHILD`
    r = child_output(setenv(cmd, "JULIA_PKG_PRECOMPILE_AUTO" => "0"); timeout = 600)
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
    @test msg["ilu_matrix"] == needs("ILUZero", "ilu_preconditioner")
    @test msg["ilu_form"] == needs("ILUZero", "ilu_preconditioner")
    @test msg["ilu_operator"] == needs("ILUZero", "preconditioner = :ilu0")

    for k in ("sparspak_factorize", "sparspak_factorize_form", "sparse_factorize_sparspak")
        @test msg[k] == needs("Sparspak", "sparspak_factorize")
    end
    for k in ("sparspak_solve", "sparspak_solve_form", "pde_sparspak")
        @test msg[k] == needs("Sparspak", "sparspak_solve")
    end
    for k in ("sparspak_refactor", "refactor_sparspak")
        @test msg[k] == needs("Sparspak", "sparspak_refactor!")
    end

    for k in ("mumps_factorize", "mumps_factorize_form", "sparse_factorize_mumps")
        @test msg[k] == needs("MUMPS", "mumps_factorize")
    end
    for k in ("mumps_solve", "mumps_solve_form", "pde_mumps")
        @test msg[k] == needs("MUMPS", "mumps_solve")
    end
    for k in ("mumps_refactor", "refactor_mumps")
        @test msg[k] == needs("MUMPS", "mumps_refactor!")
    end

    for k in ("suitesparse_factorize", "suitesparse_factorize_form", "sparse_factorize_suitesparse")
        @test msg[k] == needs("SuiteSparse", "suitesparse_factorize")
    end
    for k in ("suitesparse_solve", "suitesparse_solve_form", "pde_suitesparse")
        @test msg[k] == needs("SuiteSparse", "suitesparse_solve")
    end
    for k in ("suitesparse_refactor", "refactor_suitesparse")
        @test msg[k] == needs("SuiteSparse", "suitesparse_refactor!")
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

@testset "SPQR and pde_solve, non-uniform mesh" begin
    Random.seed!(11)
    I1 = interval(0.0, 1.0)
    W = gridspace(mesh(domain(I1, :boundary => boundary_symbols(I1)), 12, false))
    a = form(W, W, (u, v) -> inner₊(∇ₕ(u), ∇ₕ(v)))
    l = form(W, v -> innerₕ(Rₕ(W, x -> sin(π * x)), v))
    bc = :boundary => x -> 0.0
    A, F = assemble(a, l; dirichlet = bc)
    u_ref = Matrix(A) \ F    # dense LU: not the sparse code under test

    @test suitesparse_qr_factorize(A) \ F ≈ u_ref rtol = 1e-10
    @test suitesparse_qr_factorize(a; dirichlet = bc) \ F ≈ u_ref rtol = 1e-10
    @test suitesparse_qr_solve(A, F) ≈ u_ref rtol = 1e-10
    @test collect(suitesparse_qr_solve(a, l; dirichlet = bc)) ≈ u_ref rtol = 1e-10
    @test pde_solve(A, F; solver = :spqr) ≈ u_ref rtol = 1e-10

    # The form methods of the two backends without a `sym` keyword refuse `symmetrize` as the
    # others do (gpena/Bramble.jl#948).
    @test_throws ArgumentError suitesparse_qr_factorize(a; dirichlet = bc, symmetrize = true)
    @test_throws ArgumentError sparspak_factorize(a; dirichlet = bc, symmetrize = true)
    @test_throws ArgumentError sparspak_factorize(a; dirichlet = bc, bogus = 1)

    # `_normalize_sym` reads the shared spellings; `_ext_fallback` names the package.
    @test Bramble._normalize_sym.((:spd, :definite, 1, :symmetric, 2, :unsymmetric, 0, :auto, nothing, :x)) ==
          (:spd, :spd, :spd, :symmetric, :symmetric, :unsymmetric, :unsymmetric, :auto, :auto, :unknown)
    @test_throws ErrorException Bramble._ext_fallback(:BrambleNoSuchExt, "f", A)
    @test_throws ArgumentError Bramble._ext_fallback(:BrambleSuiteSparseExt, "f", Matrix(A))

    # A dense matrix is not a sparse system: no method.
    @test_throws MethodError pde_solve(Matrix(A), F)
end

# `solver = :default` is the standard library: it needs no solver package, and a factor no
# backend owns has no `refactor!`.
@testset "sparse_factorize :default, stdlib routes" begin
    I1 = interval(0.0, 1.0)
    W = gridspace(mesh(domain(I1, :boundary => boundary_symbols(I1)), 12, false))
    a = form(W, W, (u, v) -> inner₊(∇ₕ(u), ∇ₕ(v)))
    l = form(W, v -> innerₕ(Rₕ(W, x -> sin(π * x)), v))
    A, F = assemble(a, l; dirichlet = :boundary => x -> 0.0, symmetrize = true)
    u_ref = Matrix(A) \ F    # dense LU: not the sparse code under test
    @test issymmetric(A)

    spd = sparse_factorize(A; sym = :spd)
    @test spd isa SparseArrays.CHOLMOD.Factor
    @test sparse_factorize(A; sym = :definite) isa SparseArrays.CHOLMOD.Factor
    @test sparse_factorize(A; sym = 1) isa SparseArrays.CHOLMOD.Factor
    uns = sparse_factorize(A; sym = :unsymmetric)
    @test uns isa SparseArrays.UMFPACK.UmfpackLU
    @test sparse_factorize(A; sym = 0) isa SparseArrays.UMFPACK.UmfpackLU
    for sym in (:auto, :symmetric, nothing, 2)
        @test typeof(sparse_factorize(A; sym = sym)) == typeof(factorize(A))
    end
    @test typeof(sparse_factorize(A)) == typeof(factorize(A))

    # Not symmetric: `:auto` follows `factorize` to LU.
    B = A + sparse([1], [2], [0.5], size(A)...)
    @test !issymmetric(B)
    @test sparse_factorize(B) isa SparseArrays.UMFPACK.UmfpackLU

    for f in (spd, uns, sparse_factorize(A), sparse_factorize(A; sym = :symmetric))
        @test f \ F ≈ u_ref rtol = 1e-10
    end
    @test sparse_factorize(B; sym = :unsymmetric) \ F ≈ Matrix(B) \ F rtol = 1e-10

    # An unknown `sym` and any keyword refused, the backends' `sym` vocabulary kept.
    @test_throws ArgumentError sparse_factorize(A; sym = :bogus)
    @test_throws ArgumentError sparse_factorize(A; bogus = 1)
    @test_throws ArgumentError sparse_factorize(A; sym = :spd, perm = nothing)

    # `refactor!` of a factor no backend owns throws and names the backends that refactor.
    for f in (spd, uns, sparse_factorize(A))
        err = try
            refactor!(f, A)
            nothing
        catch e
            e
        end
        @test err isa ArgumentError
        @test occursin("solver = :accelerate", err.msg)
        @test occursin("solver = :mumps", err.msg)
    end
    @test_throws ArgumentError refactor!(spd, a; dirichlet = :boundary => x -> 0.0)
end

# A matrix and a load of different float types (gpena/Bramble.jl#1239). SparseArrays' `\`
# inferred a `Union` of the two, and SPQR solved in the matrix's type, so every route of
# `pde_solve` inferred the `Union`, which Enzyme rejects. These are the five pairs where
# `\` inferred one. Oracle: dense LU of the `Float64` matrix, outside the code under test.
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
        for solver in (:default, :suitesparse, :spqr)
            u = @inferred pde_solve(At, Ft; solver = solver)
            @test u isa S
            @test u ≈ u_ref rtol = 1e-4
        end
    end

    # SPQR factors a real `A` in the complex type of a complex load. It threw an
    # `InexactError` before, converting the load to the matrix's real type.
    Fc = complex.(Fv, cos.(1:n))
    @test pde_solve(A, Fc; solver = :spqr) ≈ Matrix(A) \ Fc rtol = 1e-10
    @test suitesparse_qr_solve(A, ComplexF32.(Fc)) ≈ Matrix(A) \ Fc rtol = 1e-5

    # An overdetermined `A`: `\` hands it to SPQR, and `:default` returns the promoted type
    # too. Oracle: the dense least-squares solve of the `Float64` copy.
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

@testset "qr_solve form, promoted type (#1321)" begin
    # The form method hands `A` and `F` to the matrix method, so the solve runs in their
    # promoted type. Oracle: dense LU of the assembled matrix, in that type.
    function qr_form_case(T, bc)
        J = interval(T(0), T(1))
        be = backend(; vector_type = Vector{T}, matrix_type = SparseMatrixCSC{T, Int})
        W = gridspace(mesh(domain(J, :boundary => boundary_symbols(J)), 12, false; backend = be))
        a = form(W, W, (u, v) -> inner₊(∇ₕ(u), ∇ₕ(v)))
        l = form(W, v -> innerₕ(Rₕ(W, x -> sin(π * x)), v))
        A, F = assemble(a, l; dirichlet = bc)
        return a, l, A, F
    end

    # Float64 form, complex data: a pin, it solved in the complex type before the fix.
    bc = :boundary => x -> 1.0 + 1.0im
    a, l, A, F = qr_form_case(Float64, bc)
    @test eltype(A) === Float64 && eltype(F) === ComplexF64
    u = collect(suitesparse_qr_solve(a, l; dirichlet = bc))
    @test eltype(u) === ComplexF64
    @test u ≈ Matrix(A) \ F rtol = 1e-10

    # Float32 form, Float64 data: the solve returned Float32 before the fix.
    bc = :boundary => x -> 0.1
    a, l, A, F = qr_form_case(Float32, bc)
    @test eltype(A) === Float32 && eltype(F) === Float64
    u = collect(suitesparse_qr_solve(a, l; dirichlet = bc))
    @test eltype(u) === Float64
    @test u ≈ Matrix{Float64}(A) \ F rtol = 1e-10

    # Float32 form, ComplexF64 data: it threw an `InexactError` before the fix.
    bc = :boundary => x -> 0.1 + 0.2im
    a, l, A, F = qr_form_case(Float32, bc)
    @test eltype(F) === ComplexF64
    u = collect(suitesparse_qr_solve(a, l; dirichlet = bc))
    @test eltype(u) === ComplexF64
    @test u ≈ Matrix{ComplexF64}(A) \ F rtol = 1e-10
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
            cmd = `$(Base.julia_cmd()) --project=$(dirname(something(Base.active_project()))) --startup-file=no --threads=1 -e $code`
            r = child_output(cmd; timeout = 600)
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
end

# The default `pde_solve` differentiates through a `ForwardDiff.Dual` matrix: it factors the
# `Float64` values once and solves each partial against them (the Dual route in
# BrambleForwardDiffExt; a `Dual` factor is built only by a direct `sparspak_factorize` call).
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
