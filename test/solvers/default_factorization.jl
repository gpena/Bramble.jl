# Normally test/runtests.jl includes test/ext/SolverContracts.jl immediately before this
# file (SolverContracts.jl's own header comment documents that ordering contract), so
# `Main.ExtSolverContracts` already exists by the time the `using ..ExtSolverContracts`
# below runs. Included here too, guarded, so
# `include("test/solvers/default_factorization.jl")` also works standalone without
# double-defining the module when runtests.jl already loaded it.
if !isdefined(Main, :ExtSolverContracts)
    include(joinpath(@__DIR__, "..", "ext", "SolverContracts.jl"))
end

module SolversDefaultFactorizationTests

using Test
using Bramble
using Bramble: DefaultFactorization, change_points!, refactor!, sparse_factorize, sparse_refactor!
using LinearAlgebra
using SparseArrays
using ForwardDiff: ForwardDiff

# The direct-solver contract this backend shares with MUMPS and AppleAccelerate lives in
# test/ext/SolverContracts.jl, which test/runtests.jl includes just before this file.
# Everything below the contract calls is the `:default` factorization's own: CHOLMOD and
# UMFPACK as `SparseArrays` ships them, with no package loaded.
using ..ExtSolverContracts: ZERO_BC, poisson_system, convection_diffusion_system,
                            poisson_solve_contract, refactor_contract,
                            unsymmetric_refactor_contract, validation_contract

@testset "Default factorization" begin
    @testset "Poisson 1D/2D/3D (sym = :spd)" begin
        poisson_solve_contract(;
            atol = 1.0e-12,
            solver = :default,
            facttype = DefaultFactorization,
            unified_kwargs = (; sym = :spd),
            solve = (A, F) -> sparse_factorize(A; sym = :spd) \ F,
            solve_form = (a, l) -> begin
                A, F = assemble(a, l; dirichlet = ZERO_BC, symmetrize = true)
                element(Bramble.trial_space(a), sparse_factorize(A; sym = :spd) \ F)
            end,
            factorize_form = a -> sparse_factorize(a; dirichlet = ZERO_BC)
        )
    end

    @testset "convection-diffusion (:unsymmetric)" begin
        cd = convection_diffusion_system(10)
        @test !issymmetric(cd.A)
        @test isapprox(
            sparse_factorize(cd.A; sym = :unsymmetric) \ cd.F, cd.u_ref; atol = 1.0e-12
        )

        # Auto-detection correctly selects unsymmetric LU
        u_auto = pde_solve(cd.A, cd.F; solver = :default, sym = :auto)
        @test isapprox(u_auto, cd.u_ref; atol = 1.0e-12)
    end

    # UMFPACK widens a Float32 matrix to Float64; the solve must come back as Float32.
    @testset "Float32 system returns Float32" begin
        n = 12
        T = spdiagm(-1 => fill(-1.0f0, n - 1), 0 => fill(2.0f0, n), 1 => fill(-1.0f0, n - 1))
        Au = T + spdiagm(1 => fill(0.3f0, n - 1))
        F = ones(Float32, n)
        for A in (T, Au)
            u = @inferred pde_solve(A, F; solver = :default)
            @test u isa Vector{Float32}
            @test A * u ≈ F atol = 1.0f-5
            # the kept factorization solves in Float32 too
            @test sparse_factorize(A) \ F isa Vector{Float32}
            # Float64 data stays Float64, also a Float64 rhs on a Float32 matrix.
            @test pde_solve(Float64.(A), Float64.(F); solver = :default) isa Vector{Float64}
            @test pde_solve(A, Float64.(F); solver = :default) isa Vector{Float64}
            @test pde_solve(A, complex.(F); solver = :default) isa Vector{ComplexF32}
        end
    end

    # Exercises factorization reuse and the `sparse_refactor!` alias.
    @testset "factorization reuse, refactor" begin
        p = poisson_system(Val(2), 8; source = x -> 1.0)

        # CHOLMOD, on the symmetrised matrix
        refactor_contract(
            p;
            atol = 1.0e-12,
            solver = :default,
            facttype = DefaultFactorization,
            unified_kwargs = (; sym = :spd),
            factorize = A -> sparse_factorize(A; sym = :spd),
            backend_refactor! = sparse_refactor!
        )

        # UMFPACK: the BilinearForm refactoring routes assemble without symmetrising, so
        # they need the factorization that can legally take that matrix.
        unsymmetric_refactor_contract(
            p; atol = 1.0e-12, factorize = A -> sparse_factorize(A; sym = :unsymmetric)
        )
    end

    @testset "ordering/pivot parameters forwarded" begin
        p = poisson_system(Val(2), 8; source = x -> 1.0)
        A, F, a = p.A, p.F, p.a
        n = size(A, 1)

        # CHOLMOD's `perm`: a user-supplied fill-reducing permutation. A permutation of the
        # right length still solves correctly; a wrong-length one must error, which is only
        # true if the keyword actually reaches CHOLMOD instead of being silently dropped.
        # On 1.14 the SparseArrays wrapper rejects the length before CHOLMOD sees it.
        fact_perm = sparse_factorize(A; sym = :spd, perm = collect(n:-1:1))
        @test isapprox(fact_perm \ F, p.u_ref; atol = 1.0e-12)
        bad_perm_exc = VERSION >= v"1.14-" ? DimensionMismatch : BoundsError
        @test_throws bad_perm_exc sparse_factorize(A; sym = :spd, perm = [1])

        # UMFPACK's `q`: same check on the unsymmetric path.
        A_unsym, F_unsym = assemble(a, p.l; dirichlet = ZERO_BC, symmetrize = false)
        fact_q = sparse_factorize(A_unsym; sym = :unsymmetric, q = collect(n:-1:1))
        @test isapprox(fact_q \ F_unsym, A_unsym \ F_unsym; atol = 1.0e-12)
        bad_q_exc = VERSION >= v"1.14-" ? DimensionMismatch : ArgumentError
        @test_throws bad_q_exc sparse_factorize(A_unsym; sym = :unsymmetric, q = [1])

        # UMFPACK's `control`, as `SparseArrays.UMFPACK.get_umfpack_control` returns it: an
        # edited vector must reach the factorization, which keeps its own copy of it.
        control = SparseArrays.UMFPACK.get_umfpack_control(Float64, Int)
        control[SparseArrays.UMFPACK.JL_UMFPACK_IRSTEP] = 3.0
        fact_ctl = sparse_factorize(A_unsym; sym = :unsymmetric, control = control)
        @test fact_ctl.fact.control == control
        @test isapprox(fact_ctl \ F_unsym, A_unsym \ F_unsym; atol = 1.0e-12)
    end

    @testset "factorize(a): symmetrize refused" begin
        Ωₕ = mesh(
            domain(
                interval(0.0, 1.0) × interval(0.0, 1.0),
                :boundary => boundary_symbols(interval(0.0, 1.0) × interval(0.0, 1.0))
            ), (9, 7), (true, true)
        )
        change_points!(Ωₕ, (range(0.0, 1.0; length = 9) .^ 1.25, range(0.0, 1.0; length = 7) .^ 1.5))
        Wₕ = gridspace(Ωₕ)
        a = form(Wₕ, Wₕ, (u, v) -> inner₊(∇ₕ(u), ∇ₕ(v)))
        l = form(Wₕ, v -> innerₕ(Rₕ(Wₕ, x -> 1.0), v))
        bc = :boundary => x -> 1.0 + x[1]
        for symmetrize in (true, false)
            @test_throws ArgumentError sparse_factorize(a; dirichlet = bc, symmetrize = symmetrize)
            @test_throws ArgumentError sparse_factorize(
                a; solver = :default, dirichlet = bc, symmetrize = symmetrize
            )
        end

        # The plain call still solves, with the Dirichlet data lifted into F by assemble
        A, F = assemble(a, l; dirichlet = bc)
        @test sparse_factorize(a; dirichlet = bc) \ F ≈ Matrix(A) \ F
        @test sparse_factorize(a; solver = :default, dirichlet = bc) \ F ≈ Matrix(A) \ F
    end

    @testset "sym = :auto: indefinite and singular" begin
        # Shifted Helmholtz, -Δu - 50u = f: symmetric, positive diagonal, indefinite. A uniform
        # mesh keeps the diagonal positive (a random one gives a non-positive entry about once
        # in 200 runs), so `:auto` meets a Cholesky candidate that is not positive definite.
        S2 = interval(0.0, 1.0) × interval(0.0, 1.0)
        Ω2 = mesh(domain(S2, :boundary => boundary_symbols(S2)), (10, 10), (true, true))
        W2 = gridspace(Ω2)
        a_helm = form(W2, W2, (u, v) -> inner₊(∇ₕ(u), ∇ₕ(v)) - 50.0 * innerₕ(u, v))
        l_helm = form(W2, v -> innerₕ(Rₕ(W2, x -> 1.0), v))
        A_h, F_h = assemble(a_helm, l_helm; dirichlet = ZERO_BC, symmetrize = true)
        @test issymmetric(A_h)
        @test all(>(0), diag(A_h))
        @test minimum(eigvals(Symmetric(Matrix(A_h)))) < 0
        u_ref = Matrix(A_h) \ F_h

        @test isapprox(sparse_factorize(A_h) \ F_h, u_ref; atol = 1.0e-10)
        @test isapprox(sparse_factorize(A_h; solver = :default) \ F_h, u_ref; atol = 1.0e-10)
        @test isapprox(pde_solve(A_h, F_h; solver = :default), u_ref; atol = 1.0e-10)
        # `symmetrize = true` no longer forces Cholesky
        u_form = sparse_factorize(A_h) \ F_h
        @test isapprox(u_form, u_ref; atol = 1.0e-10)

        # Symmetric with a positive diagonal, a zero pivot in the LDLᵀ order: solvable
        M = sparse([1.0 1 0; 1 1 1; 0 1 1])
        b = [1.0, 2.0, 3.0]
        @test isapprox(sparse_factorize(M) \ b, Matrix(M) \ b; atol = 1.0e-12)

        # Singular: the fallback reports it rather than returning a wrong answer
        Sg = sparse([1.0 1; 1 1])
        @test_throws SingularException sparse_factorize(Sg) \ [1.0, 2.0]
        @test_throws SingularException pde_solve(Sg, [1.0, 2.0]; solver = :default)

        # The Cholesky route stays for a positive definite matrix, on a non-uniform mesh
        Ωn = mesh(domain(S2, :boundary => boundary_symbols(S2)), (9, 7), (true, true))
        change_points!(Ωn, (range(0.0, 1.0; length = 9) .^ 1.25, range(0.0, 1.0; length = 7) .^ 1.5))
        Wn = gridspace(Ωn)
        a_spd = form(Wn, Wn, (u, v) -> inner₊(∇ₕ(u), ∇ₕ(v)) + innerₕ(u, v))
        l_spd = form(Wn, v -> innerₕ(Rₕ(Wn, x -> 1.0), v))
        A_s, F_s = assemble(a_spd, l_spd; dirichlet = ZERO_BC, symmetrize = true)
        @test sparse_factorize(A_s).sym === :spd
        @test isapprox(sparse_factorize(A_s) \ F_s, Matrix(A_s) \ F_s; atol = 1.0e-12)
    end

    # A CHOLMOD factorization reads one triangle, so `refactor!` onto an unsymmetric matrix
    # on the same pattern would silently factor its upper triangle. It is refused before the
    # factors change, for `:auto` and an explicit `:spd` alike (#1206).
    @testset "CHOLMOD refactor! refuses unsymmetric" begin
        S2 = interval(0.0, 1.0) × interval(0.0, 1.0)
        Ωn = mesh(domain(S2, :boundary => boundary_symbols(S2)), (9, 7), (true, true))
        change_points!(Ωn, (range(0.0, 1.0; length = 9) .^ 1.25, range(0.0, 1.0; length = 7) .^ 1.5))
        Wn = gridspace(Ωn)
        a_spd = form(Wn, Wn, (u, v) -> inner₊(∇ₕ(u), ∇ₕ(v)) + innerₕ(u, v))
        l_spd = form(Wn, v -> innerₕ(Rₕ(Wn, x -> 1.0), v))
        A0, F = assemble(a_spd, l_spd; dirichlet = ZERO_BC, symmetrize = true)
        b = collect(F)
        i, j, v = findnz(tril(A0, -1))
        k = argmax(abs.(v))
        A1 = copy(A0)
        A1[i[k], j[k]] += 0.5
        # Same pattern, unsymmetric, and its upper triangle does not solve it.
        @test issymmetric(A0) && !issymmetric(A1)
        @test rowvals(A1) == rowvals(A0) && SparseArrays.getcolptr(A1) == SparseArrays.getcolptr(A0)
        @test norm(Matrix(Symmetric(A1, :U)) \ b - Matrix(A1) \ b) > 1.0e-6

        A2 = SparseMatrixCSC(size(A0)..., copy(SparseArrays.getcolptr(A0)),
            copy(rowvals(A0)), 2 .* nonzeros(A0))
        for sym in (:auto, :spd)
            fact = sparse_factorize(A0; sym)
            @test fact.sym === :spd
            u0 = Matrix(A0) \ b
            @test_throws ArgumentError sparse_refactor!(fact, A1)
            @test_throws ArgumentError refactor!(fact, A1)
            @test isapprox(fact \ b, u0; rtol = 1.0e-12)

            # A Hermitian refactor still works after a refusal
            @test refactor!(fact, A2) === fact
            @test isapprox(fact \ b, Matrix(A2) \ b; rtol = 1.0e-12)
        end

        # UMFPACK takes the unsymmetric matrix
        lu_fact = sparse_factorize(A0; sym = :unsymmetric)
        @test refactor!(lu_fact, A1) === lu_fact
        @test isapprox(lu_fact \ b, Matrix(A1) \ b; rtol = 1.0e-12)
    end

    # `:auto` only tried Cholesky when it built the factorization, so a `refactor!` onto a
    # symmetric indefinite matrix of the same pattern falls back to LU as a fresh
    # factorization does. An explicit `:spd` keeps refusing it (#1208).
    @testset "sym = :auto: refactor! falls back to LU" begin
        S2 = interval(0.0, 1.0) × interval(0.0, 1.0)
        Ωn = mesh(domain(S2, :boundary => boundary_symbols(S2)), (9, 7), (true, true))
        change_points!(Ωn, (range(0.0, 1.0; length = 9) .^ 1.25, range(0.0, 1.0; length = 7) .^ 1.5))
        Wn = gridspace(Ωn)
        l = form(Wn, v -> innerₕ(Rₕ(Wn, x -> 1.0), v))
        a_of(c) = form(Wn, Wn, (u, v) -> inner₊(∇ₕ(u), ∇ₕ(v)) + c * innerₕ(u, v))
        sys(c) = assemble(a_of(c), l; dirichlet = ZERO_BC, symmetrize = true)
        A0, F = sys(1.0)
        Ah, _ = sys(-50.0)
        b = collect(F)
        @test issymmetric(Ah) && all(>(0), diag(Ah))
        @test minimum(eigvals(Symmetric(Matrix(Ah)))) < 0
        @test rowvals(Ah) == rowvals(A0) && SparseArrays.getcolptr(Ah) == SparseArrays.getcolptr(A0)
        uh, u0 = Matrix(Ah) \ b, Matrix(A0) \ b

        fact = sparse_factorize(A0)
        @test fact.sym === :spd
        @test refactor!(fact, Ah) === fact
        @test fact.sym === :symmetric
        @test fact.fact isa SparseArrays.UMFPACK.UmfpackLU
        @test isapprox(fact \ b, uh; rtol = 1.0e-10)
        x = similar(b)
        ldiv!(x, fact, b)
        @test isapprox(x, uh; rtol = 1.0e-10)
        y = copy(b)
        ldiv!(fact, y)
        @test isapprox(y, uh; rtol = 1.0e-10)

        # Later refactors take the LU branch, SPD and indefinite alike
        @test refactor!(fact, A0) === fact
        @test isapprox(fact \ b, u0; rtol = 1.0e-12)
        @test refactor!(fact, Ah) === fact
        @test isapprox(fact \ b, uh; rtol = 1.0e-10)

        # A positive definite refactor keeps the Cholesky factor
        fact = sparse_factorize(A0)
        A2 = SparseMatrixCSC(size(A0)..., copy(SparseArrays.getcolptr(A0)),
            copy(rowvals(A0)), 2 .* nonzeros(A0))
        @test refactor!(fact, A2) === fact
        @test fact.sym === :spd && fact.fact isa SparseArrays.CHOLMOD.Factor
        @test isapprox(fact \ b, Matrix(A2) \ b; rtol = 1.0e-12)

        # Explicit :spd: the indefinite refactor throws and the factorization refuses to solve
        spd = sparse_factorize(A0; sym = :spd)
        @test_throws PosDefException refactor!(spd, Ah)
        @test spd.sym === :spd && spd.fact isa SparseArrays.CHOLMOD.Factor
        @test_throws PosDefException spd \ b
        @test refactor!(spd, A0) === spd
        @test isapprox(spd \ b, u0; rtol = 1.0e-12)

        # Singular: LU throws, and the failed Cholesky factor stays and refuses to solve
        M0 = sparse([2.0 1; 1 2])
        sing = sparse_factorize(M0)
        @test_throws SingularException refactor!(sing, sparse([1.0 1; 1 1]))
        @test sing.sym === :spd && sing.fact isa SparseArrays.CHOLMOD.Factor
        @test_throws PosDefException sing \ [1.0, 2.0]

        # UMFPACK widens a Float32 matrix: the fallback keeps the factorization's type
        for (A, H) in (
            (sparse(Float32[2 1; 1 2]), sparse(Float32[1 2; 2 1])),
            (sparse(ComplexF32[2 1+im; 1-im 2]), sparse(ComplexF32[1 2+im; 2-im 1]))
        )
            fc = sparse_factorize(A)
            @test fc.sym === :spd
            @test refactor!(fc, H) === fc
            @test fc.sym === :symmetric
            bt = eltype(A).([1, 2])
            ref = Matrix(H) \ bt
            @test fc \ bt isa Vector{eltype(A)}
            @test isapprox(fc \ bt, ref; rtol = 1.0e-5)
            x32 = similar(bt)
            @test ldiv!(x32, fc, bt) === x32
            @test isapprox(x32, ref; rtol = 1.0e-5)
            y32 = copy(bt)
            @test ldiv!(fc, y32) === y32
            @test isapprox(y32, ref; rtol = 1.0e-5)

            # Built on the indefinite matrix, the fresh fallback solves the same way
            fresh = sparse_factorize(H)
            x32 .= 0
            ldiv!(x32, fresh, bt)
            @test isapprox(x32, ref; rtol = 1.0e-5)
            y32 = copy(bt)
            ldiv!(fresh, y32)
            @test isapprox(y32, ref; rtol = 1.0e-5)
        end

        # CHOLMOD takes an index type UMFPACK does not: no factorization that stays Cholesky
        # may throw while building the type its refactor falls back to
        A16 = SparseMatrixCSC{Float64, Int16}(A0)
        f16 = sparse_factorize(A16)
        @test f16.sym === :spd
        @test isapprox(f16 \ b, u0; rtol = 1.0e-12)

        # After the fallback, from a refactor or at construction, the factorization is an LU
        # one and takes any matrix of the pattern, as an explicit :symmetric or :unsymmetric.
        U = copy(Ah)
        i, j, v = findnz(tril(Ah, -1))
        k = argmax(abs.(v))
        U[i[k], j[k]] += 0.5
        @test !issymmetric(U) && rowvals(U) == rowvals(Ah)
        uu = Matrix(U) \ b
        refac = sparse_factorize(A0)
        refactor!(refac, Ah)
        fresh = sparse_factorize(Ah)
        @test fresh.sym === :symmetric
        for f in (refac, fresh)
            @test refactor!(f, U) === f
            @test isapprox(f \ b, uu; rtol = 1.0e-10)
            @test refactor!(f, A0) === f
            @test isapprox(f \ b, u0; rtol = 1.0e-12)
        end

        # The form route assembles without symmetrising, so its matrix is never Hermitian
        fresh = sparse_factorize(Ah)
        @test refactor!(fresh, a_of(-60.0); dirichlet = ZERO_BC) === fresh
        A60, _ = assemble(a_of(-60.0), l; dirichlet = ZERO_BC)
        @test isapprox(fresh \ b, Matrix(A60) \ b; rtol = 1.0e-10)
        for sym in (:symmetric, :unsymmetric)
            fe = sparse_factorize(Ah; sym)
            @test refactor!(fe, U) === fe
            @test isapprox(fe \ b, Matrix(U) \ b; rtol = 1.0e-10)
        end
    end

    # Helmholtz with absorption: complex symmetric, not Hermitian, positive real diagonal.
    # CHOLMOD refuses such a matrix outright, so `:auto` must not offer it as a Cholesky
    # candidate (#717). Oracle: dense `\`; the refactor refills the same LU.
    @testset "sym = :auto: complex non-Hermitian" begin
        n = 9
        h = diff(range(0.0, 1.0; length = n + 2) .^ 1.5)
        K = spdiagm(-1 => -1 ./ h[2:n], 0 => 1 ./ h[1:n] .+ 1 ./ h[2:(n + 1)], 1 => -1 ./ h[2:n])
        M = sparse(1.0I, n, n)
        A = complex.(K - 0.5M) + 0.4im * M
        @test issymmetric(A) && !ishermitian(A)
        @test all(x -> real(x) > 0, diag(A))
        b = ComplexF64.(1:n) .+ 0.5im
        u_ref = Matrix(A) \ b

        fact = sparse_factorize(A)
        @test fact.sym === :unsymmetric
        @test isapprox(fact \ b, u_ref; rtol = 1.0e-12)
        @test isapprox(sparse_factorize(A; solver = :default) \ b, u_ref; rtol = 1.0e-12)
        @test isapprox(pde_solve(A, b; solver = :default), u_ref; rtol = 1.0e-12)

        A2 = A + 0.3im * M
        @test refactor!(fact, A2) === fact
        @test isapprox(fact \ b, Matrix(A2) \ b; rtol = 1.0e-12)

        # A real symmetric positive definite matrix keeps the Cholesky route
        Ar = K + M
        @test sparse_factorize(Ar).sym === :spd
        @test isapprox(sparse_factorize(Ar) \ real(b), Matrix(Ar) \ real(b); rtol = 1.0e-12)
    end

    # Complex Hermitian with non-real off-diagonals: `Symmetric(A)` is not Hermitian for a
    # complex matrix, so CHOLMOD would refuse it; the Cholesky route wraps it in `Hermitian`.
    @testset "sym = :auto: complex Hermitian" begin
        n = 9
        h = diff(range(0.0, 1.0; length = n + 2) .^ 1.5)
        K = spdiagm(-1 => -1 ./ h[2:n], 0 => 1 ./ h[1:n] .+ 1 ./ h[2:(n + 1)], 1 => -1 ./ h[2:n])
        C = spdiagm(-1 => fill(-0.7im, n - 1), 1 => fill(0.7im, n - 1))
        A = complex.(K) + C + sparse(1.0I, n, n)
        @test ishermitian(A) && !issymmetric(A)
        @test isposdef(Matrix(A))
        b = ComplexF64.(1:n) .+ 0.5im

        fact = sparse_factorize(A)
        @test fact.sym === :spd
        @test isapprox(fact \ b, Matrix(A) \ b; rtol = 1.0e-12)
        @test isapprox(pde_solve(A, b; solver = :default), Matrix(A) \ b; rtol = 1.0e-12)

        # CHOLMOD refactor onto another Hermitian positive definite matrix
        A2 = A + 2.0 * sparse(1.0I, n, n) + 0.3 * C
        @test refactor!(fact, A2) === fact
        @test isapprox(fact \ b, Matrix(A2) \ b; rtol = 1.0e-12)

        # A complex non-Hermitian matrix never reaches CHOLMOD, which would read one triangle
        Cs = sparse(ComplexF64[2 1im; 1im 2])
        @test_throws ArgumentError sparse_factorize(Cs; sym = :spd)
        @test_throws ArgumentError refactor!(fact, complex.(K) + 0.4im * I)

        # Hermitian indefinite: the Cholesky attempt fails and LU solves it
        B = sparse(ComplexF64[1 3im; -3im 1])
        @test minimum(eigvals(Hermitian(Matrix(B)))) < 0
        fB = sparse_factorize(B)
        @test fB.sym === :symmetric
        @test isapprox(fB \ ComplexF64[1, 2], Matrix(B) \ ComplexF64[1, 2]; rtol = 1.0e-12)
    end

    # A dense-backed form assembles into a `Matrix`; `refactor!` converts it as the factorize
    # and solve form methods do. Oracle: the refilled factorization solves to the dense `\`
    # answer of the matrix assembled with the new coefficient, which differs from the first
    # factorization's.
    @testset "refactor!, dense-backed form" begin
        I1 = interval(0.0, 1.0)
        Ωd = mesh(
            domain(I1, :boundary => boundary_symbols(I1)), 12, false;
            backend = backend(matrix_type = Matrix{Float64})
        )
        Wd = gridspace(Ωd)
        bc = :boundary => x -> 0.0
        a1 = form(Wd, Wd, (u, v) -> inner₊(∇ₕ(u), ∇ₕ(v)))
        a2 = form(Wd, Wd, (u, v) -> 3 * inner₊(∇ₕ(u), ∇ₕ(v)))
        rhs = ones(size(assemble(a1; dirichlet = bc), 1))
        A2 = assemble(a2; dirichlet = bc)
        @test A2 isa Matrix{Float64}
        u2 = A2 \ rhs    # dense LU: not the sparse code under test
        @test !(assemble(a1; dirichlet = bc) \ rhs ≈ u2)

        fact = sparse_factorize(a1; solver = :default, dirichlet = bc)
        @test refactor!(fact, a2; dirichlet = bc) === fact
        @test fact \ rhs ≈ u2 rtol = 1e-10
    end

    # CHOLMOD solves dense `Vector`s only, so a `VectorElement` load reached `LinearAlgebra`'s
    # generic `\` and a missing `ldiv!` method (gpena/Bramble.jl#1228). Oracle: the dense
    # `\` of the assembled matrix. `:unsymmetric` is UMFPACK, which always took the load.
    @testset "VectorElement load: pde_solve, \\, ldiv!" begin
        I1 = interval(0.0, 1.0)
        Bramble._seed_mesh1d_rng!(1228)
        meshes = try
            (
                "1D" => mesh(domain(I1), 17, false),
                "2D" => mesh(domain(I1 × I1), (7, 6), (false, false))
            )
        finally
            Bramble._unseed_mesh1d_rng!()
        end
        for (name, Ωₕ) in meshes
            Wₕ = gridspace(Ωₕ)
            A, F = assemble(
                form(Wₕ, Wₕ, (U, V) -> inner₊(∇ₕ(U), ∇ₕ(V)) + innerₕ(U, V)),
                form(Wₕ, v -> innerₕ(x -> 1.0 + x[1], v))
            )
            ref = Matrix(A) \ F
            for sym in (:spd, :auto, :unsymmetric)
                fact = sparse_factorize(A; sym)
                @test (fact.fact isa SparseArrays.CHOLMOD.Factor) == (sym !== :unsymmetric)
                load() = (Fₑ = element(Wₕ); parent(Fₑ) .= F; Fₑ)

                @test pde_solve(fact, load()) ≈ ref rtol = 1.0e-10
                @test fact \ load() ≈ ref rtol = 1.0e-10
                uₕ = element(Wₕ)
                @test ldiv!(uₕ, fact, load()) === uₕ
                @test parent(uₕ) ≈ ref rtol = 1.0e-10
                x = similar(F)
                @test ldiv!(x, fact, load()) === x
                @test x ≈ ref rtol = 1.0e-10

                # In place: the solution lands in the load's own storage.
                Fₑ = load()
                @test ldiv!(fact, Fₑ) === Fₑ
                @test parent(Fₑ) ≈ ref rtol = 1.0e-10

                # The load is read, not overwritten, by the out-of-place solves.
                Fₑ = load()
                pde_solve(fact, Fₑ)
                fact \ Fₑ
                ldiv!(uₕ, fact, Fₑ)
                @test parent(Fₑ) == F
            end
        end
    end

    # `fact \ F` is `pde_solve(fact, F)` on the default factorization, so a `Dual` load, as a
    # `Vector` or a `VectorElement`, is split into its parts instead of reaching
    # `convert(Vector{Float64}, ...)` (gpena/Bramble.jl#1469). The oracle is the dense solve of
    # the value and of each partial.
    @testset "Dual load: \\ is pde_solve" begin
        n = 12
        A = spdiagm(-1 => -ones(n - 1), 0 => 3.0 .+ (1:n) ./ n, 1 => -ones(n - 1))
        Dl = ForwardDiff.Dual{:t, Float64, 2}
        v, p1, p2 = sin.(1:n), cos.(1:n), (1:n) ./ n
        d = [Dl(v[i], ForwardDiff.Partials((p1[i], p2[i]))) for i in 1:n]
        Wₕ = gridspace(mesh(domain(interval(0.0, 1.0)), n, false))
        @test ndofs(Wₕ) == n
        e = element(Wₕ, Dl)
        parent(e) .= d
        for sym in (:spd, :auto, :unsymmetric), (kind, F) in (("Vector", d), ("VectorElement", e))

            fact = sparse_factorize(A; sym)
            x = fact \ F
            @test x isa Vector{Dl}
            @test ForwardDiff.value.(x) ≈ Matrix(A) \ v rtol = 1.0e-10
            @test ForwardDiff.partials.(x, 1) ≈ Matrix(A) \ p1 rtol = 1.0e-10
            @test ForwardDiff.partials.(x, 2) ≈ Matrix(A) \ p2 rtol = 1.0e-10
            @test x == pde_solve(fact, F)
        end
    end

    # CHOLMOD solves in place only a load of the factor's own element type, so a `Float32`,
    # `Int` or complex load on a real factor ended in a `MethodError` (gpena/Bramble.jl#1468).
    # Oracle: the complex dense `\` of the assembled matrix.
    @testset "ldiv!: load of another element type" begin
        n = 12
        A = spdiagm(-1 => -ones(n - 1), 0 => 3.0 .+ (1:n) ./ n, 1 => -ones(n - 1))
        s, c = sin.(1:n), cos.(1:n)
        # CHOLMOD's `\` takes only a strided load: a range and an indexed view must be copied.
        loads = (s, Float32.(s), collect(1:n), complex.(s, c), ComplexF32.(complex.(s, c)),
            1:n, view(collect(1:(2n)), collect(1:2:(2n))), range(0.0f0, 1.0f0; length = n))
        for sym in (:spd, :auto, :unsymmetric), b in loads

            fact = sparse_factorize(A; sym)
            @test (fact.fact isa SparseArrays.CHOLMOD.Factor) == (sym !== :unsymmetric)
            ref = ComplexF64.(Matrix(A)) \ ComplexF64.(b)
            b0 = copy(b)
            x = zeros(promote_type(Float64, eltype(b)), n)
            @test ldiv!(x, fact, b) === x
            @test x ≈ ref rtol = 1.0e-10
            @test b == b0
            # An `Int` load cannot hold its solution, nor a range any value.
            (eltype(b) <: Integer || b isa AbstractRange) && continue
            @test ldiv!(fact, b) === b
            @test b ≈ ref rtol = (real(eltype(b)) === Float32 ? 1.0e-5 : 1.0e-10)
        end
    end

    # CHOLMOD's `\` throws `InexactError` on a complex load of the other precision, so
    # `fact \ b` on a kept CHOLMOD factor failed where `ldiv!` and `pde_solve(A, F)` did
    # not. Oracle: the complex dense `\` of the assembled matrix.
    @testset "\\: complex load of the other precision" begin
        n = 12
        A = spdiagm(-1 => -ones(n - 1), 0 => 3.0 .+ (1:n) ./ n, 1 => -ones(n - 1))
        z = complex.(sin.(1:n), cos.(1:n))
        b = ComplexF32.(z)
        for sym in (:spd, :auto)
            fact = sparse_factorize(A; sym)
            @test fact.fact isa SparseArrays.CHOLMOD.Factor
            x = fact \ b
            @test x isa Vector{ComplexF64}
            @test x ≈ ComplexF64.(Matrix(A)) \ ComplexF64.(b) rtol = 1.0e-10
        end
        A32 = SparseMatrixCSC{Float32, Int}(A)
        fact32 = sparse_factorize(A32; sym = :spd)
        @test fact32.fact isa SparseArrays.CHOLMOD.Factor
        x32 = fact32 \ z
        @test x32 isa Vector{ComplexF64}
        @test x32 ≈ ComplexF64.(Matrix(A32)) \ z rtol = 1.0e-5
    end

    # CHOLMOD's in-place `ldiv!` ignores a stride: a `Float64` view with stride 2 was solved
    # from the wrong entries and written between its own (gpena/Bramble.jl#1475). The entries
    # between the view's own hold 7.0 and must keep it. Oracle: the dense `\`.
    @testset "ldiv!: strided Float64 load or output" begin
        n = 12
        A = spdiagm(-1 => -ones(n - 1), 0 => 4ones(n), 1 => -ones(n - 1))
        s = sin.(1:n)
        ref = Matrix(A) \ s
        interleaved() = (v = fill(7.0, 2n); v[1:2:(2n)] .= s; v)
        for sym in (:auto, :spd)
            fact = sparse_factorize(A; sym)
            @test fact.fact isa SparseArrays.CHOLMOD.Factor
            # strided `b`, plain `x`
            bs = interleaved()
            x = zeros(n)
            @test ldiv!(x, fact, view(bs, 1:2:(2n))) === x
            @test x ≈ ref rtol = 1.0e-10
            @test bs == interleaved()
            # strided `x`, plain `b`
            xs = fill(7.0, 2n)
            x = view(xs, 1:2:(2n))
            @test ldiv!(x, fact, copy(s)) === x
            @test x ≈ ref rtol = 1.0e-10
            @test all(==(7.0), view(xs, 2:2:(2n)))
            # strided `b`, two-argument
            bs = interleaved()
            b = view(bs, 1:2:(2n))
            @test ldiv!(fact, b) === b
            @test b ≈ ref rtol = 1.0e-10
            @test all(==(7.0), view(bs, 2:2:(2n)))
        end
    end

    # A `Dual` matrix has no UMFPACK or CHOLMOD method and used to end in a bare
    # `StackOverflowError`. With ForwardDiff loaded `sparse_factorize` routes a `Dual` matrix
    # to its own kept factorization, so the wrapper's element-type check is called directly
    # for it, and through `sparse_factorize` with `BigFloat`, which no extension takes.
    @testset "Dual matrix refused" begin
        n = 12
        A = spdiagm(0 => fill(4.0, n), 1 => fill(-1.0, n - 1), -1 => fill(-1.2, n - 1))
        D = ForwardDiff.Dual{:t, Float64, 1}
        err = try
            Bramble._check_eltype(D)
            nothing
        catch e
            e
        end
        @test err isa ArgumentError
        @test occursin(string(D), err.msg)
        @test occursin("pde_solve", err.msg)

        Ab = SparseMatrixCSC{BigFloat}(A)
        for sym in (:auto, :spd, :unsymmetric)
            err = try
                sparse_factorize(Ab; sym)
                nothing
            catch e
                e
            end
            @test err isa ArgumentError
            @test occursin(string(BigFloat), err.msg)
            @test occursin("pde_solve", err.msg)
        end
        # An element type that converts to a machine float keeps its path, `Rational` and
        # `Float16` included.
        @test sparse_factorize(Float16.(A)) \ ones(Float16, n) isa Vector{Float16}
        Ar = SparseMatrixCSC{Rational{Int}}(round.(Int, A) .// 1)
        xr = sparse_factorize(Ar) \ ones(Rational{Int}, n)
        @test xr isa Vector{Float64}
        @test maximum(abs, Ar * xr .- 1) < 1.0e-12
        @test sparse_factorize(Float32.(A)) \ ones(Float32, n) isa Vector{Float32}
        @test sparse_factorize(ComplexF64.(A)) \ ones(ComplexF64, n) isa Vector{ComplexF64}
    end

    @testset "Error handling & validation" begin
        validation_contract(
            poisson_system(Val(1), 5; source = x -> 1.0);
            factorize = sparse_factorize,
            backend_refactor! = sparse_refactor!,
            invalid_sym_solve = (A, F) -> sparse_factorize(A; sym = :invalid_sym) \ F
        )
    end

    @testset "UMFPACK ldiv! allocates nothing" begin
        solve!(x, fact, b) = ldiv!(x, fact, b)
        for n in (256, 1024)
            A = spdiagm(-1 => fill(-1.0, n - 1), 0 => fill(3.0, n), 1 => fill(-2.0, n - 1))
            fact = sparse_factorize(A; sym = :unsymmetric)
            b = rand(n)
            x = similar(b)
            solve!(x, fact, b)
            @test A * x ≈ b
            @test (@allocated solve!(x, fact, b)) == 0
            # a numeric refactor keeps the workspace valid
            refactor!(fact, 2A)
            solve!(x, fact, b)
            @test 2A * x ≈ b
            @test (@allocated solve!(x, fact, b)) == 0
        end
    end

    # The two libraries' matrices for the in-place solves below, of the same pattern.
    in_place_matrix(n, upper) = spdiagm(-1 => fill(-1.0, n - 1), 0 => fill(4.0, n), 1 => fill(upper, n - 1))
    in_place_cases = (("CHOLMOD", :spd, -1.0), ("UMFPACK", :unsymmetric, -2.0))

    # CHOLMOD's own `ldiv!` allocates, so its in-place solve is held to the bytes of the
    # out-of-place one: a copy of the load would add `8n` to them.
    @testset "ldiv!(fact, b) allocates no copy: $library" for (library, sym, upper) in in_place_cases
        solve!(args...) = ldiv!(args...)
        n = 256
        fact = sparse_factorize(in_place_matrix(n, upper); sym)
        b = rand(n)
        x = similar(b)
        solve!(x, fact, b)
        solve!(fact, copy(b))
        out_of_place = @allocated solve!(x, fact, b)
        @test (@allocated solve!(fact, b)) <= out_of_place
        @test b == x
    end

    # The in-place solves of one factorization share its scratch vector: without the lock,
    # one task reads the other's solution.
    if Threads.nthreads() > 1
        @testset "ldiv!(fact, b) from two tasks: $library" for (library, sym, upper) in in_place_cases
            n = 2000
            fact = sparse_factorize(in_place_matrix(n, upper); sym)
            loads = [[k + sin(0.1i * k) for i in 1:n] for k in 1:2]
            expected = [ldiv!(similar(b), fact, b) for b in loads]
            wrong = map(1:2) do k
                Threads.@spawn count(1:2000) do _
                    ldiv!(fact, copy(loads[k])) != expected[k]
                end
            end
            @test fetch.(wrong) == [0, 0]
        end
    end
end

end # module
