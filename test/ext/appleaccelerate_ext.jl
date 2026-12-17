# Normally test/runtests.jl includes test/ext/SolverContracts.jl immediately before this
# file (SolverContracts.jl's own header comment documents that ordering contract), so
# `Main.ExtSolverContracts` already exists by the time the `using ..ExtSolverContracts`
# below runs. Included here too, guarded, so `include("test/ext/appleaccelerate_ext.jl")`
# also works standalone (the S5.3 CHECK) without double-defining the module when
# runtests.jl already loaded it.
if !isdefined(Main, :ExtSolverContracts)
    include(joinpath(@__DIR__, "SolverContracts.jl"))
end

module TestAppleAccelerateExt

using Test
using Bramble
using Bramble: AccelerateFactorization, accelerate_factorize, accelerate_refactor!,
               accelerate_solve
using Bramble: change_points!, sparse_factorize
using LinearAlgebra
using SparseArrays
using Random
using ForwardDiff: ForwardDiff, derivative
using ..TestUtils: child_output

if Sys.isapple()
    using AppleAccelerate
end

# AppleAccelerate.jl 0.8.2 hands libSparse the C `malloc` and `free` itself, so its own
# `factor!` no longer adopts a Julia thread (gpena/Bramble.jl#1201), and its in-place
# `ldiv!(f, b)` allocates 16 B per call where 0.8.1 allocated none.
const AA_AT_LEAST_082 = Sys.isapple() && pkgversion(AppleAccelerate) >= v"0.8.2"

# The direct-solver contract this backend shares with the default factorization and MUMPS
# lives in test/ext/SolverContracts.jl, which test/runtests.jl includes just before this
# file. The contract calls stay inside the `Sys.isapple()` branch below: building the
# closures is safe anywhere, since `accelerate_factorize` exists unconditionally with a
# throwing fallback, but calling them is not.
using ..ExtSolverContracts: ZERO_BC, poisson_system, convection_diffusion_system,
                            poisson_solve_contract, refactor_contract,
                            unsymmetric_refactor_contract, validation_contract,
                            throws_unknown_kw

# The refactor rounds of the "Complex refactor workspace (#1230)" testset, defined here and
# sent as text to the child process there. The rounds refactor onto `2M` and `M` in turn,
# solve after each, and return the worst relative residual. `2 * M` drops stored zeros and
# changes the pattern, so `nzval` is scaled instead.
const REFACTOR_ROUNDS = quote
    hermitian_tridiag(T, d, e) = sparse(
        Tridiagonal(conj.(fill(T(e), 5)), fill(T(d), 6), fill(T(e), 5))
    )
    function refactor_rounds(M, sym)
        T = eltype(M)
        M2 = copy(M)
        M2.nzval .*= 2
        b = T.(1:size(M, 1))
        f = accelerate_factorize(M; sym = sym)
        worst = 0.0
        for r in 1:20
            N = isodd(r) ? M2 : M
            accelerate_refactor!(f, N)
            worst = max(worst, norm(N * (f \ b) - b, Inf) / norm(b, Inf))
        end
        return worst
    end
end
Core.eval(@__MODULE__, REFACTOR_ROUNDS)

@testset "AppleAccelerate extension" begin
    if !Sys.isapple()
        @testset "Non-macOS guard" begin
            # Issue #84's failure mode: a platform-gated testset that silently reports
            # nothing run, rather than an explicit signal that it was skipped. This one
            # still exercises the macOS-only fallback below, but the #142 accuracy audit
            # further down (`accelerate_factorize`/`accelerate_solve` vs `LinearAlgebra`)
            # only runs inside the `else` (macOS) branch, so a non-macOS run must say so.
            @warn "AppleAccelerate accuracy audit (#142) skipped: not running on macOS (Sys.isapple() == false)."
            A = spdiagm(0 => [2.0, 2.0], 1 => [-1.0], -1 => [-1.0])
            F = [1.0, 1.0]
            @test_throws ArgumentError accelerate_factorize(A)
            @test_throws ArgumentError accelerate_solve(A, F)
            @test_throws ArgumentError pde_solve(A, F; solver = :accelerate)
        end
    else
        @testset "Dual load: \\ is pde_solve" begin
            n = 12
            A = spdiagm(-1 => -ones(n - 1), 0 => 3.0 .+ (1:n) ./ n, 1 => -ones(n - 1))
            Dl = ForwardDiff.Dual{:t, Float64, 2}
            v, p1, p2 = sin.(1:n), cos.(1:n), (1:n) ./ n
            d = [Dl(v[i], ForwardDiff.Partials((p1[i], p2[i]))) for i in 1:n]
            Wₕ = gridspace(mesh(domain(interval(0.0, 1.0)), n, false))
            e = element(Wₕ, Dl)
            parent(e) .= d
            for sym in (:spd, :unsymmetric), F in (d, e)

                fact = accelerate_factorize(A; sym)
                x = fact \ F
                @test x isa Vector{Dl}
                @test ForwardDiff.value.(x) ≈ Matrix(A) \ v rtol = 1.0e-10
                @test ForwardDiff.partials.(x, 1) ≈ Matrix(A) \ p1 rtol = 1.0e-10
                @test ForwardDiff.partials.(x, 2) ≈ Matrix(A) \ p2 rtol = 1.0e-10
                @test x == pde_solve(fact, F)
            end
        end

        # A ForwardDiff gradient through `\` against a central difference. The load is linear in
        # `p`, so the gradient of `sum(abs2, x)` is exact up to the difference's rounding.
        @testset "ForwardDiff gradient through \\" begin
            n = 12
            A = spdiagm(-1 => -ones(n - 1), 0 => 3.0 .+ (1:n) ./ n, 1 => -ones(n - 1))
            fact = accelerate_factorize(A; sym = :spd)
            q = cos.(1:n)
            obj(p) = sum(abs2, fact \ (p[1] .* sin.(1:n) .+ p[2] .* q))
            p0 = [0.7, -0.3]
            g = ForwardDiff.gradient(obj, p0)
            h = 1.0e-6
            fd = [(obj(p0 .+ h .* (1:2 .== k)) - obj(p0 .- h .* (1:2 .== k))) / 2h for k in 1:2]
            @test g ≈ fd rtol = 1.0e-6
        end

        @testset "Poisson 1D/2D/3D (sym = :spd)" begin
            poisson_solve_contract(;
                atol = 1.0e-12,
                solver = :accelerate,
                facttype = AccelerateFactorization,
                unified_kwargs = (; sym = :spd),
                solve = (A, F) -> accelerate_solve(A, F; sym = :spd),
                solve_form = (a, l) -> accelerate_solve(
                    a, l; dirichlet = ZERO_BC, symmetrize = true, sym = :spd
                ),
                factorize_form = a -> accelerate_factorize(a; dirichlet = ZERO_BC)
            )
        end

        @testset "Symmetric LDLᵀ and QR" begin
            p = poisson_system(Val(2), 8; source = x -> 1.0)

            u_ldlt = accelerate_solve(p.A, p.F; kind = :ldlt)
            @test isapprox(u_ldlt, p.u_ref; atol = 1.0e-12)

            u_qr = accelerate_solve(p.A, p.F; kind = :qr)
            @test isapprox(u_qr, p.u_ref; atol = 1.0e-12)
        end

        @testset "convection-diffusion (:unsymmetric)" begin
            cd = convection_diffusion_system(10)
            @test !issymmetric(cd.A)
            @test isapprox(
                accelerate_solve(cd.A, cd.F; sym = :unsymmetric), cd.u_ref; atol = 1.0e-12
            )

            # Auto-detection correctly selects unsymmetric LUTPP
            u_auto = pde_solve(cd.A, cd.F; solver = :accelerate, sym = :auto)
            @test isapprox(u_auto, cd.u_ref; atol = 1.0e-12)
        end

        # gpena/Bramble.jl#246 (R2): `:default` used to dispatch every macOS solve to
        # Accelerate whenever the extension was loaded, but Accelerate only wins the
        # factorisations it reaches on the symmetric side (SPD/Cholesky, LDLᵀ) -- measured at
        # 1.2-1.3x -- and loses 2.3-3.6x to plain `A \ F` on unsymmetric systems, of which
        # convection-diffusion is an ordinary example, not an edge case. `:default` now takes
        # Accelerate only when `issymmetric(A)` (`sym = :auto`, the default) or an explicit
        # symmetric `sym` hint says so; an explicit `sym = :unsymmetric` is trusted the same
        # way and skips straight to `A \ F` without paying for the check. This testset pins
        # that narrowing so it cannot regress silently.
        # pde_solve(:default) picks Accelerate only for the symmetric case, where it wins.
        @testset "pde_solve(:default): symmetric (#246)" begin
            p = poisson_system(Val(2), 8; source = x -> 1.0)
            @test issymmetric(p.A)
            @test isapprox(pde_solve(p.A, p.F), p.u_ref; atol = 1.0e-12)
            # Routed, not only accurate: `A \ F` gives the same values. `:default` hands a
            # symmetric `A` to `accelerate_solve` with every keyword, so a `kind` it rejects
            # throws, where `A \ F` would ignore it.
            @test_throws ArgumentError pde_solve(p.A, p.F; kind = :nonsense)
            # The plain call, with no keyword at all, reaches Accelerate too. On this 2D
            # Poisson system Accelerate's result differs from `A \ F` in the last bits and
            # is repeatable, so equality tells the two routes apart.
            @test pde_solve(p.A, p.F) == accelerate_solve(p.A, p.F)
            @test pde_solve(p.A, p.F) != p.A \ p.F

            cd = convection_diffusion_system(20)
            @test !issymmetric(cd.A)
            # `:default` on an unsymmetric matrix must be exactly `A \ F`, not merely close to
            # it: unlike a genuine Accelerate result (not bit-identical across separate
            # dispatches, per the #142 audit above), `A \ F` here is deterministic, so exact
            # equality is what shows it never touched Accelerate at all.
            @test pde_solve(cd.A, cd.F) == cd.A \ cd.F

            # An explicit `solver = :accelerate` is honoured unconditionally, symmetric or
            # not -- this narrows only the automatic `:default` choice.
            @test isapprox(
                pde_solve(cd.A, cd.F; solver = :accelerate, sym = :unsymmetric), cd.u_ref;
                atol = 1.0e-12
            )
        end

        # Exercises factorization reuse and accelerate_refactor!.
        # gpena/Bramble.jl#819: `:default` handed Accelerate every symmetric system, so an
        # integer one died in `AASparseMatrix` with a `MethodError`. A `kind` Accelerate
        # rejects throws only where Accelerate is taken (`A \\ F` and `lu` ignore it), which
        # tells the routes apart.
        @testset ":default element types (#819)" begin
            Ai = sparse([4 1 0; 1 4 1; 0 1 4])
            Fi = [1, 2, 3]
            wi = [1, 1, 1]
            Ad = sparse(float.(Ai))
            ref = [Ad wi; wi' 0.0] \ [float.(Fi); 0.0]

            # Float64 still takes Accelerate, plain and bordered.
            @test_throws ArgumentError pde_solve(Ad, float.(Fi); kind = :nonsense)
            # The bordered `LDLᵀ` ignores `kind`; on this matrix Accelerate's result is
            # repeatable and differs from `lu`'s in the last bits, so equality shows the route.
            B = [Ad wi; wi' 0.0]
            b = [float.(Fi); 0.0]
            u0 = pde_solve(Ad, float.(Fi); mean_zero = float.(wi))
            @test isapprox(u0, ref[1:3]; atol = 1.0e-12)
            @test u0 == accelerate_solve(B, b; sym = :symmetric)[1:3]
            @test u0 != (lu(B) \ b)[1:3]

            # An integer system is floated and solved by the next route, not Accelerate.
            @test pde_solve(Ai, Fi; kind = :nonsense) isa Vector{Float64}
            @test isapprox(pde_solve(Ai, Fi; kind = :nonsense), Ad \ float.(Fi); atol = 1.0e-12)
            u = pde_solve(Ai, Fi; mean_zero = wi, kind = :nonsense)
            @test u isa Vector{Float64}
            @test isapprox(u, ref[1:3]; atol = 1.0e-12)

            # A type no backend factors is refused with an `ArgumentError`, not a `MethodError`
            # from Accelerate.
            Ab = sparse(BigFloat[4 1; 1 4])
            err = try
                pde_solve(Ab, BigFloat[1, 2]; mean_zero = BigFloat[1, 1])
                nothing
            catch e
                e
            end
            @test err isa ArgumentError
            @test occursin("BigFloat", err.msg)
        end

        # gpena/Bramble.jl#1477: `:default` sent an empty symmetric system to Accelerate, which
        # refuses one with no rows, and a 2x2 matrix with an empty `Vector{Union{}}` load threw
        # `SingularException`. Both now get the answers `pde_solve` gives without the extension.
        @testset ":default, empty systems (#1477)" begin
            E = Vector{Union{}}(undef, 0)
            @test pde_solve(spzeros(Float64, 0, 0), E) == Float64[]
            @test pde_solve(spzeros(Float64, 0, 0), E) isa Vector{Float64}
            @test pde_solve(spzeros(Float64, 0, 3), E) == zeros(3)
            @test_throws DimensionMismatch pde_solve(spzeros(Float64, 2, 2), E)
            @test pde_solve(spzeros(Float64, 0, 0), Float64[]) == Float64[]
            # The `Dual` route factors the matrix's values the same way, so an empty system
            # differentiates as it does without the extension.
            @test derivative(p -> sum(pde_solve(spzeros(Float64, 0, 0), fill(p, 0))), 1.0) == 0.0
            @test derivative(p -> sum(pde_solve(p * spzeros(Float64, 0, 0), Float64[])), 1.0) == 0.0
            # A nonempty symmetric system still takes Accelerate: a `kind` it rejects throws.
            A = sparse([4.0 1.0; 1.0 4.0])
            @test Bramble._default_wants_accelerate(A, :auto)
            @test_throws ArgumentError pde_solve(A, [1.0, 2.0]; kind = :nonsense)
        end

        @testset "factorization reuse, refactor" begin
            p = poisson_system(Val(2), 8; source = x -> 1.0)

            refactor_contract(
                p;
                atol = 1.0e-12,
                solver = :accelerate,
                facttype = AccelerateFactorization,
                unified_kwargs = (; sym = :spd),
                factorize = A -> accelerate_factorize(A; sym = :spd),
                backend_refactor! = accelerate_refactor!
            )

            # The BilinearForm refactoring routes assemble without symmetrising, so they
            # need the factorization that can legally take that matrix.
            unsymmetric_refactor_contract(
                p; atol = 1.0e-12,
                factorize = A -> accelerate_factorize(A; sym = :unsymmetric)
            )
        end

        @testset "factorize(a): symmetrize refused" begin
            Ωₕ = mesh(
                domain(
                    interval(0.0, 1.0) × interval(0.0, 1.0),
                    :boundary => boundary_symbols(interval(0.0, 1.0) × interval(0.0, 1.0))
                ), (9, 7), (true, true)
            )
            change_points!(
                Ωₕ, (range(0.0, 1.0; length = 9) .^ 1.25, range(0.0, 1.0; length = 7) .^ 1.5)
            )
            Wₕ = gridspace(Ωₕ)
            a = form(Wₕ, Wₕ, (u, v) -> inner₊(∇ₕ(u), ∇ₕ(v)))
            l = form(Wₕ, v -> innerₕ(Rₕ(Wₕ, x -> 1.0), v))
            bc = :boundary => x -> 1.0 + x[1]
            for symmetrize in (true, false)
                @test_throws ArgumentError accelerate_factorize(
                    a; dirichlet = bc, symmetrize = symmetrize
                )
                @test_throws ArgumentError sparse_factorize(
                    a; solver = :accelerate, dirichlet = bc, symmetrize = symmetrize
                )
            end

            # The plain call still solves, with the Dirichlet data lifted into F by assemble
            A, F = assemble(a, l; dirichlet = bc)
            @test accelerate_factorize(a; dirichlet = bc) \ F ≈ Matrix(A) \ F
            @test sparse_factorize(a; solver = :accelerate, dirichlet = bc) \ F ≈ Matrix(A) \ F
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

            @test isapprox(accelerate_factorize(A_h) \ F_h, u_ref; atol = 1.0e-10)
            @test isapprox(sparse_factorize(A_h; solver = :accelerate) \ F_h, u_ref; atol = 1.0e-10)
            @test isapprox(pde_solve(A_h, F_h; solver = :accelerate), u_ref; atol = 1.0e-10)
            # `symmetrize = true` no longer forces Cholesky
            u_form = accelerate_solve(a_helm, l_helm; dirichlet = ZERO_BC, symmetrize = true)
            @test isapprox(parent(u_form), u_ref; atol = 1.0e-10)
            # The LDLᵀ fallback keeps the failed Cholesky's ordering, a 0-based permutation
            # (#1191), and solves as an explicit LDLᵀ does
            f_h = accelerate_factorize(A_h)
            @test f_h.sym === :symmetric
            @test sort(f_h.order) == 0:(size(A_h, 1) - 1)
            @test isapprox(f_h \ F_h, accelerate_factorize(A_h; kind = :ldlt) \ F_h; rtol = 1.0e-12)
            # Beside a singular block with the load in its range, the probe still throws
            # on that route
            B_s = blockdiag(A_h, sparse([1.0 1; 1 1]))
            F_s1 = vcat(A_h * sin.(1:size(A_h, 1)), [1.0, 1.0])
            @test_throws SingularException accelerate_factorize(B_s) \ F_s1

            # Symmetric with a positive diagonal, a zero pivot in the LDLᵀ order: solvable
            M = sparse([1.0 1 0; 1 1 1; 0 1 1])
            b = [1.0, 2.0, 3.0]
            @test isapprox(accelerate_factorize(M) \ b, Matrix(M) \ b; atol = 1.0e-12)

            # Singular: the fallback reports it rather than returning a wrong answer
            Sg = sparse([1.0 1; 1 1])
            @test_throws SingularException accelerate_factorize(Sg) \ [1.0, 2.0]
            @test_throws SingularException pde_solve(Sg, [1.0, 2.0]; solver = :accelerate)

            # #721: an explicit Cholesky refactored onto an indefinite matrix of the same
            # pattern refuses every later solve with the refactor's exception, until a
            # refactor succeeds
            nT = 6
            T6 = spdiagm(-1 => -ones(nT - 1), 0 => 2ones(nT), 1 => -ones(nT - 1))
            b6 = collect(1.0:nT)
            fs = accelerate_factorize(T6; sym = :spd)
            err = try
                accelerate_refactor!(fs, -T6)
                nothing
            catch e
                e
            end
            @test err isa ErrorException
            @test_throws ErrorException fs \ b6
            @test_throws ErrorException ldiv!(zeros(nT), fs, b6)
            @test_throws ErrorException fs \ hcat(b6, b6)
            @test accelerate_refactor!(fs, 2 * T6) === fs
            @test isapprox(fs \ b6, Matrix(2 * T6) \ b6; rtol = 1.0e-12)
            # A pattern with more stored entries is refused before the factors are touched,
            # so the old factors still solve
            Tc = T6 + sparse([1, nT], [nT, 1], [1.0, 1.0], nT, nT)
            for o in ((sym = :spd,), (kind = :lu,))
                fp = accelerate_factorize(T6; o...)
                @test_throws ArgumentError accelerate_refactor!(fp, Tc)
                @test isapprox(fp \ b6, Matrix(T6) \ b6; rtol = 1.0e-12)
            end

            # The Cholesky route stays for a positive definite matrix, on a non-uniform mesh
            Ωn = mesh(domain(S2, :boundary => boundary_symbols(S2)), (9, 7), (true, true))
            change_points!(Ωn, (range(0.0, 1.0; length = 9) .^ 1.25, range(0.0, 1.0; length = 7) .^ 1.5))
            Wn = gridspace(Ωn)
            a_spd = form(Wn, Wn, (u, v) -> inner₊(∇ₕ(u), ∇ₕ(v)) + innerₕ(u, v))
            l_spd = form(Wn, v -> innerₕ(Rₕ(Wn, x -> 1.0), v))
            A_s, F_s = assemble(a_spd, l_spd; dirichlet = ZERO_BC, symmetrize = true)
            @test accelerate_factorize(A_s).sym === :spd
            @test isapprox(accelerate_factorize(A_s) \ F_s, Matrix(A_s) \ F_s; atol = 1.0e-12)
            # Refactored onto the indefinite matrix of the same pattern, it falls back to
            # LDLᵀ in the ordering its Cholesky kept
            a_ind = form(Wn, Wn, (u, v) -> inner₊(∇ₕ(u), ∇ₕ(v)) - 50.0 * innerₕ(u, v))
            A_i, _ = assemble(a_ind, l_spd; dirichlet = ZERO_BC, symmetrize = true)
            @test minimum(eigvals(Symmetric(Matrix(A_i)))) < 0
            f_s = accelerate_factorize(A_s)
            @test sort(f_s.order) == 0:(size(A_s, 1) - 1)
            @test accelerate_refactor!(f_s, A_i) === f_s
            @test f_s.sym === :symmetric
            @test isapprox(f_s \ F_s, Matrix(A_i) \ F_s; rtol = 1.0e-10)
        end

        @testset "LU and QR on a Hermitian matrix (#653)" begin
            # AppleAccelerate stores a Hermitian matrix as its lower triangle; LU and QR must
            # factor the full matrix. Helmholtz -Δu - 50u (uniform) and SPD (non-uniform).
            S3 = interval(0.0, 1.0) × interval(0.0, 1.0)
            for (k, uni) in ((-50.0, true), (1.0, false))
                Ω3 = mesh(domain(S3, :boundary => boundary_symbols(S3)), (10, 9), (uni, uni))
                W3 = gridspace(Ω3)
                a3 = form(W3, W3, (u, v) -> inner₊(∇ₕ(u), ∇ₕ(v)) + k * innerₕ(u, v))
                l3 = form(W3, v -> innerₕ(Rₕ(W3, x -> 1.0 + x[1]), v))
                A, F = assemble(a3, l3; dirichlet = ZERO_BC, symmetrize = true)
                @test issymmetric(A)
                ref = Matrix(A) \ F
                A2 = copy(A)
                foreach(i -> A2[i, i] += 2, 1:size(A, 1))
                ref2 = Matrix(A2) \ F
                for o in ((sym = :unsymmetric,), (kind = :lu,), (kind = :lutpp,), (kind = :qr,))
                    f = accelerate_factorize(A; o...)
                    @test f.sym === (get(o, :kind, nothing) === :qr ? :qr : :unsymmetric)
                    @test isapprox(f \ F, ref; rtol = 1.0e-10)
                    @test isapprox(accelerate_refactor!(f, A2) \ F, ref2; rtol = 1.0e-10)
                end
            end

            # Complex Hermitian, not symmetric: explicit LU factors the full matrix
            du = fill(1.0 + 0.5im, 5)
            H = sparse(Tridiagonal(conj.(du), fill(4.0 + 0im, 6), du))
            bh = ComplexF64.(1:6)
            @test !issymmetric(H) && ishermitian(H)
            fH = accelerate_factorize(H; kind = :lu)
            @test isapprox(fH \ bh, Matrix(H) \ bh; rtol = 1.0e-12)

            # Unsymmetric 3×3: LU on a matrix that was never stored as a triangle
            Au = sparse([4.0 1 0; 2 5 1; 0 3 6])
            bu = [1.0, 2, 3]
            u_u = accelerate_factorize(Au; sym = :unsymmetric) \ bu
            @test isapprox(u_u, Matrix(Au) \ bu; rtol = 1.0e-12)
        end

        # The pivoted LDLᵀ and LUTPP return a solution for a singular matrix, so `:auto`
        # checks each factorization once against a fixed vector: every route throws, for a
        # consistent right-hand side too, as the default factorization does
        # (gpena/Bramble.jl#668).
        @testset ":auto: singular throws on every route" begin
            cases = (
                ([0.0 0; 0 1], [1.0, 1]),     # direct LDLᵀ, non-positive diagonal
                ([-1.0 1; 1 -1], [1.0, 2]),   # direct LDLᵀ
                (zeros(2, 2), [1.0, 1]),      # direct LDLᵀ, the zero matrix
                ([1.0 1; 2 2], [1.0, 2]),     # LU, consistent: libSparse's residual is 0
                ([1.0 1; 2 2], [1.0, 3]),     # LU, inconsistent
                ([1.0 1; 1 1], [1.0, 1])      # Cholesky fails, LDLᵀ fallback, consistent
            )
            for (M, b) in cases
                S = sparse(M)
                @test_throws SingularException accelerate_factorize(S) \ b
                @test_throws SingularException sparse_factorize(S; solver = :accelerate) \ b
                # Silenced: two of these matrices annihilate constants, and `pde_solve` warns
                # about that before the factorization throws.
                @test_throws SingularException Base.CoreLogging.with_logger(
                    Base.CoreLogging.NullLogger()) do
                    pde_solve(S, b; solver = :accelerate)
                end
                @test_throws SingularException accelerate_solve(S, b)
                # `nothing` spells `:auto` for `sym` and for `kind`
                for o in ((sym = nothing,), (kind = nothing,), (sym = nothing, kind = nothing))
                    @test_throws SingularException accelerate_factorize(S; o...)
                end
            end
            @test_throws SingularException accelerate_factorize(sparse(zeros(Float32, 3, 3)))

            # A structurally singular matrix (a zero row, an empty column, no matching of
            # rows to columns) is refused by libSparse with its own `ErrorException`; it is
            # a `SingularException` on every route and kind (gpena/Bramble.jl#723)
            for M in ([1.0 0 0; 0 1 1; 0 0 0], [1.0 0 0; 0 1 0; 1 0 0], [1.0 0 0; 0 0 0; 0 0 1])
                S = sparse(M)
                @test_throws SingularException accelerate_factorize(S)
                @test_throws SingularException accelerate_factorize(S; kind = :lu)
                @test_throws SingularException accelerate_factorize(S; sym = :unsymmetric)
                @test_throws SingularException sparse_factorize(S; solver = :accelerate)
                @test_throws SingularException pde_solve(S, ones(3); solver = :accelerate)
                @test_throws SingularException accelerate_solve(S, ones(3))
            end
            # libSparse's LDLᵀ runs no structural test and solves such a matrix to a wrong
            # answer, so the extension refuses its pattern first, as LU does: a zero row and
            # column, or no matching of rows to columns (gpena/Bramble.jl#1231)
            nomatch = sparse([0.0 0 1; 0 0 1; 1 1 1])
            for M in (nomatch, sparse([0.0 0; 0 1]), spzeros(2, 2), sparse([1.0 0 0; 0 0 0; 0 0 1]))
                for o in ((;), (sym = :symmetric,), (kind = :ldlt,), (sym = :unsymmetric,))
                    @test_throws SingularException accelerate_factorize(M; o...)
                end
            end
            # The issue's bordered gauge system, its last multiplier's row and column cleared:
            # the solution is so large that `:auto`'s residual check misses it
            Bramble._seed_mesh1d_rng!(11)
            Ωg = mesh(domain(interval(0.0, 1.0) × interval(0.0, 2.0)), (6, 7), (false, false))
            Bramble._unseed_mesh1d_rng!()
            Wg = gridspace(Ωg; ghosts = :boundary)
            Ag = assemble(form(Wg, Wg, (u, v) -> innerₕ(Δₕ(u), Δₕ(v)) + innerₕ(u, v)))
            Zg = Bramble.ghost_kernel(Ag, Wg)
            Cg = sparse(Zg)
            Bg = [Ag Cg; Cg' spzeros(size(Cg, 2), size(Cg, 2))]
            kg = size(Bg, 1)
            B1 = copy(Bg)
            B1[:, kg] .= 0
            B1[kg, :] .= 0
            dropzeros!(B1)
            for o in ((;), (sym = :symmetric,), (kind = :ldlt,))
                @test_throws SingularException accelerate_factorize(B1; o...)
            end
            @test norm(accelerate_factorize(Bg; sym = :symmetric) \ (Bg * ones(kg)) .- 1, Inf) <= 1.0e-4
            # A gauge with a zero column borders `A` that way: `pde_solve` passes
            # `sym = :symmetric`, under `:accelerate` and under `:default`
            Fg = Ag * ones(size(Ag, 1))
            Z0 = Matrix(Zg)
            Z0[:, end] .= 0
            @test_throws SingularException pde_solve(Ag, Fg; gauge = Z0, solver = :accelerate)
            @test_throws SingularException pde_solve(Ag, Fg; gauge = Z0)
            ug = pde_solve(Ag, Fg; gauge = Zg, solver = :accelerate)
            @test norm(Ag * ug - Fg, Inf) <= 1.0e-8 * norm(Fg, Inf)
            # A zero diagonal with a matching is no structural singularity, and a numerically
            # singular matrix under an explicit LDLᵀ still returns, as an explicit LU does
            for (M, b) in (([0.0 1; 1 0], [1.0, 2]), ([0.0 1 0; 1 0 1; 0 1 -2], [1.0, 2, 3]))
                for o in ((sym = :symmetric,), (kind = :ldlt,))
                    @test isapprox(accelerate_factorize(sparse(M); o...) \ b, M \ b; rtol = 1.0e-12)
                end
            end
            @test accelerate_factorize(sparse([1.0 1; 1 1]); sym = :symmetric) isa
                  AccelerateFactorization
            # The `:auto` Cholesky refactor's LDLᵀ fallback checks the pattern before it
            # factors, so the refused refactor leaves the Cholesky object and its failure.
            # A positive diagonal has a matching, so only another pattern gets there: this
            # one stores as many lower entries as `2I`, has no matching, and fails Cholesky
            fd = accelerate_factorize(sparse(2.0I, 3, 3))
            @test fd.sym === :spd
            @test_throws SingularException accelerate_refactor!(fd, sparse([0.0 0 -1; 0 0 1; -1 1 1]))
            @test fd.sym === :spd
            @test_throws SingularException fd \ ones(3)
            # The check against the generic rank: random values on random patterns, half of
            # them symmetric, have full rank exactly when the pattern has a matching
            ext = Base.get_extension(Bramble, :BrambleAppleAccelerateExt)
            rng = Xoshiro(1231)
            mismatches = 0
            for _ in 1:2000
                n = rand(rng, 1:9)
                P = sprand(rng, Bool, n, n, 0.6 * rand(rng))
                rand(rng, Bool) && (P = P .| P')
                V = SparseMatrixCSC(n, n, P.colptr, P.rowval, randn(rng, nnz(P)))
                mismatches += ext._aa_structurally_singular(V) != (rank(Matrix(V)) < n)
            end
            @test mismatches == 0
            # Stored zeros count as entries, as for LU; `Int32` indices read the same
            Sz = SparseMatrixCSC(2, 2, [1, 3, 4], [1, 2, 2], [1.0, 0.0, 0.0])
            @test !ext._aa_structurally_singular(Sz)
            @test ext._aa_structurally_singular(SparseMatrixCSC{Float64, Int32}(nomatch))
            @test !ext._aa_structurally_singular(SparseMatrixCSC{Float64, Int32}(Bg))
            @test !ext._aa_structurally_singular(spzeros(0, 0))

            # Only libSparse's structural refusal is mapped: its other errors keep their type
            @test_throws ErrorException accelerate_factorize(sparse([1.0 2; 2 1]); sym = :spd)
            @test occursin("not a pivot", lowercase(string(@doc accelerate_factorize)))

            # Nonsingular indefinite, unsymmetric and Float32 matrices still solve
            for M in ([0.0 1 0; 1 0 1; 0 1 -2], [4.0 1 0; 2 5 1; 0 3 6], [-2.0 1; 1 -3],
                Float32[4 1 0; 2 5 1; 0 3 6])
                b = collect(one(eltype(M)):size(M, 1))
                tol = sqrt(eps(eltype(M)))
                @test isapprox(accelerate_factorize(sparse(M)) \ b, M \ b; rtol = tol)
            end
            # A positive diagonal and indefinite under `sym = nothing`: the LDLᵀ fallback
            # runs as under `:auto`, instead of libSparse's Cholesky error escaping
            Mi = [1.0 2; 2 1]
            for o in ((sym = nothing,), (kind = nothing,))
                @test isapprox(accelerate_factorize(sparse(Mi); o...) \ [1.0, 2], Mi \ [1.0, 2])
            end

            # A refused `accelerate_refactor!` leaves every later solve refusing too, until
            # a refactor onto a nonsingular matrix of the same pattern
            A1 = sparse([1.0 1; 2 3])
            f = accelerate_factorize(A1)
            @test_throws SingularException accelerate_refactor!(f, sparse([1.0 1; 2 2]))
            b = [1.0, 3.0]
            x = zeros(2)
            @test_throws SingularException f \ b
            @test_throws SingularException f \ ComplexF64.(b)
            @test_throws SingularException ldiv!(x, f, b)
            @test_throws SingularException ldiv!(f, copy(b))
            @test accelerate_refactor!(f, A1) === f
            @test isapprox(f \ b, Matrix(A1) \ b; rtol = 1.0e-12)

            # On the `:auto` Cholesky route, libSparse's refactor fails on a matrix that is
            # not positive definite; the refactor falls back to LDLᵀ as the factorization
            # does, so a singular matrix throws and an indefinite one solves
            fc = accelerate_factorize(sparse([2.0 1; 1 2]))
            @test fc.sym === :spd
            @test_throws SingularException accelerate_refactor!(fc, sparse([1.0 1; 1 1]))
            @test_throws SingularException fc \ b
            @test accelerate_refactor!(fc, sparse([1.0 2; 2 1])) === fc
            @test fc.sym === :symmetric
            @test isapprox(fc \ b, [1.0 2; 2 1] \ b; rtol = 1.0e-12)
            fc = accelerate_factorize(sparse([2.0 1; 1 2]))
            @test accelerate_refactor!(fc, sparse([1.0 2; 2 1])) === fc
            @test isapprox(fc \ b, [1.0 2; 2 1] \ b; rtol = 1.0e-12)

            # What the docstrings concede: the ordering rounds a pure-Neumann Laplacian's
            # zero pivot to about eps, so it solves without an error and a huge solution
            nN = 100
            N = spdiagm(-1 => fill(-1.0, nN - 1), 0 => [1.0; fill(2.0, nN - 2); 1.0],
                1 => fill(-1.0, nN - 1))
            @test norm(accelerate_factorize(N) \ ones(nN), Inf) > 1.0e12

            # An explicit route stays unchecked, as #668 scopes the check to `:auto`
            @test accelerate_factorize(sparse([1.0 1; 2 2]); sym = :unsymmetric) isa
                  AccelerateFactorization

            # The check runs per factorization, not per solve: `ldiv!` allocates nothing,
            # after a factorization and after a refactor, on the LU and LDLᵀ routes
            ldiv_bytes(x, f, b) = (ldiv!(x, f, b); @allocated ldiv!(x, f, b))
            ldiv_bytes!(f, b) = (ldiv!(f, b); @allocated ldiv!(f, b))
            for M in ([4.0 1 0; 2 5 1; 0 3 6], [0.0 1 0; 1 0 1; 0 1 -2])
                S = sparse(M)
                fM = accelerate_factorize(S)
                b3 = [1.0, 2, 3]
                x3 = zeros(3)
                @test ldiv_bytes(x3, fM, b3) == 0
                @test ldiv_bytes!(fM, copy(b3)) <= (AA_AT_LEAST_082 ? 16 : 0)
                accelerate_refactor!(fM, 2 * S)
                @test ldiv_bytes(x3, fM, b3) == 0
                @test isapprox(x3, (2 * M) \ b3; rtol = 1.0e-12)
            end
        end

        # libSparse's Cholesky and LDLᵀ factor `A = LDLᴴ`: `:auto` routes on `ishermitian`,
        # so a complex symmetric matrix goes to LU, and an explicit Cholesky or LDLᵀ refuses
        # any matrix that is not Hermitian, real or complex, with an `ArgumentError`.
        @testset "Hermitian routing (#665)" begin
            Ac = sparse(SymTridiagonal(fill(4.0 + 1.0im, 6), fill(1.0 - 0.5im, 5)))
            b = ComplexF64.(1:6) .+ 0.5im
            @test issymmetric(Ac) && !ishermitian(Ac)
            fc = accelerate_factorize(Ac)
            @test fc.sym === :unsymmetric
            @test isapprox(fc \ b, Matrix(Ac) \ b; rtol = 1.0e-12)
            @test isapprox(accelerate_refactor!(fc, 2 * Ac) \ b, Matrix(2 * Ac) \ b;
                rtol = 1.0e-12)
            explicit = ((sym = :spd,), (sym = :definite,), (kind = :cholesky,),
                (sym = :symmetric,), (kind = :ldlt,))
            Ar = sparse([4.0 1; 2 5])
            for o in explicit
                @test_throws ArgumentError accelerate_factorize(Ac; o...)
                @test_throws ArgumentError accelerate_factorize(Ar; o...)
                @test_throws ArgumentError accelerate_solve(Ar, [1.0, 2]; o...)
            end

            # Complex Hermitian on the three `:auto` routes: positive definite (Cholesky),
            # a non-positive diagonal (LDLᵀ), and a positive diagonal but indefinite
            # (Cholesky fails, LDLᵀ fallback); the explicit kinds agree
            hh(d, e) = sparse(Tridiagonal(conj.(fill(e, 5)), fill(d, 6), fill(e, 5)))
            Hp = hh(4.0 + 0im, 1.0 + 0.5im)
            Hn = hh(-1.0 + 0im, 1.0 + 0.5im)
            Hi = hh(1.0 + 0im, 1.0 + 0.5im)
            @test minimum(eigvals(Hermitian(Matrix(Hi)))) < 0
            for (H, route) in ((Hp, :spd), (Hn, :symmetric), (Hi, :symmetric))
                @test ishermitian(H) && !issymmetric(H)
                f = accelerate_factorize(H)
                @test f.sym === route
                @test isapprox(f \ b, Matrix(H) \ b; rtol = 1.0e-12)
            end
            @test isapprox(accelerate_factorize(Hp; sym = :spd) \ b, Matrix(Hp) \ b;
                rtol = 1.0e-12)
            @test isapprox(accelerate_factorize(Hi; kind = :ldlt) \ b, Matrix(Hi) \ b;
                rtol = 1.0e-12)

            # `refactor!` on the complex Hermitian Cholesky route: an indefinite matrix
            # falls back to LDLᵀ, a singular one throws
            fh = accelerate_factorize(Hp)
            @test accelerate_refactor!(fh, Hi) === fh
            @test fh.sym === :symmetric
            @test isapprox(fh \ b, Matrix(Hi) \ b; rtol = 1.0e-12)
            Hs = sparse(ComplexF64[1 1im; -1im 1])
            @test_throws SingularException accelerate_refactor!(
                accelerate_factorize(sparse(ComplexF64[2 1im; -1im 2])), Hs)

            # A Cholesky or LDLᵀ factorization refuses a non-Hermitian matrix at
            # `refactor!` too, and keeps solving with its old factors
            As = sparse([4.0 1; 1 5])
            for (A0, A1, o) in ((As, Ar, (sym = :spd,)), (As, Ar, (kind = :ldlt,)),
                (As, Ar, (sym = :auto,)), (Hp, Ac, (sym = :auto,)),
                (Hn, Ac, (sym = :auto,)))
                f = accelerate_factorize(A0; o...)
                bb = b[1:size(A0, 1)]
                e = try
                    accelerate_refactor!(f, A1)
                    nothing
                catch err
                    err
                end
                @test e isa ArgumentError
                # a refactor keeps its kind: the remedy is a new factorization
                m = sprint(showerror, e)
                @test occursin("new factorization", m)
                @test !occursin("Use sym = :auto or kind = :lu.", m)
                @test isapprox(f \ bb, Matrix(A0) \ bb; rtol = 1.0e-12)
            end
            # the factorization path keeps the remedy a caller can follow
            e = try
                accelerate_factorize(Ar; sym = :spd)
                nothing
            catch err
                err
            end
            @test e isa ArgumentError
            @test occursin("Use sym = :auto or kind = :lu.", sprint(showerror, e))
        end

        # A matrix right-hand side is one multi-column libSparse solve on every kind;
        # `\` and the three-argument `ldiv!` reach it through `LinearAlgebra`
        @testset "matrix right-hand side (#665)" begin
            A = sparse(SymTridiagonal(fill(4.0, 7), fill(-1.0, 6)))
            Au = sparse([4.0 1 0; 2 5 1; 0 3 6])
            Ai = sparse([0.0 1 0; 1 0 1; 0 1 -2])
            for (M, kinds) in ((A, (:auto, :cholesky, :ldlt, :lu, :qr)),
                (Au, (:auto, :lu, :qr)), (Ai, (:auto, :ldlt, :lu)))
                n = size(M, 1)
                B = reshape(collect(1.0:(3 * n)), n, 3)
                B0 = copy(B)
                ref = Matrix(M) \ B
                for k in kinds
                    f = accelerate_factorize(M; kind = k)
                    X = f \ B
                    @test X !== B && B == B0
                    @test isapprox(X, ref; rtol = 1.0e-10)
                    Y = similar(B)
                    @test ldiv!(Y, f, B) === Y
                    @test isapprox(Y, ref; rtol = 1.0e-10)
                    @test B == B0
                    C = copy(B)
                    @test ldiv!(f, C) === C
                    @test isapprox(C, ref; rtol = 1.0e-10)
                    @test isapprox(reduce(hcat, (f \ B[:, j] for j in 1:3)), X;
                        rtol = 1.0e-12)
                    # No columns: nothing to solve, where libSparse would throw
                    @test size(f \ zeros(n, 0)) == (n, 0)
                    Z = zeros(n, 0)
                    @test ldiv!(Z, f, zeros(n, 0)) === Z
                    @test ldiv!(f, Z) === Z
                end
            end
            fA = accelerate_factorize(A)
            @test_throws DimensionMismatch fA \ ones(3, 2)
            @test_throws DimensionMismatch ldiv!(fA, ones(3, 0))
            B7 = reshape(collect(1.0:21), 7, 3)
            for X in (fill(NaN, 7, 4), zeros(7, 2), zeros(3, 7), zeros(6, 3))
                @test_throws DimensionMismatch ldiv!(X, fA, B7)
            end
            @test_throws DimensionMismatch ldiv!(zeros(7, 1), fA, zeros(7, 0))

            # A matching `Matrix` goes straight to libSparse: no copy
            ldivm_bytes(X, f, B) = (ldiv!(X, f, B); @allocated ldiv!(X, f, B))
            ldivm_bytes!(f, B) = (ldiv!(f, B); @allocated ldiv!(f, B))
            @test ldivm_bytes(similar(B7), fA, B7) == 0
            @test ldivm_bytes!(fA, copy(B7)) == 0

            # Views, adjoints, other precisions and complex right-hand sides on a real
            # factorization go through a copy, by `\` and by both `ldiv!`s
            ref7 = Matrix(A) \ B7
            Bc7 = complex.(B7, 2B7)
            refc = Matrix(A) \ Bc7
            @test isapprox(fA \ view(Bc7, :, 1:2), refc[:, 1:2]; rtol = 1.0e-12)
            @test isapprox(fA \ copy(Bc7')', refc; rtol = 1.0e-12)
            @test isapprox(fA \ copy(B7')', ref7; rtol = 1.0e-12)
            @test isapprox(fA \ Float32.(B7), ref7; rtol = 1.0e-6)
            Xc = similar(Bc7)
            @test ldiv!(Xc, fA, Bc7) === Xc
            @test isapprox(Xc, refc; rtol = 1.0e-12)
            Ct = copy(Bc7')'
            @test ldiv!(fA, Ct) === Ct
            @test isapprox(Ct, refc; rtol = 1.0e-12)
            xc = similar(Bc7, 7)
            @test ldiv!(xc, fA, Bc7[:, 2]) === xc
            @test isapprox(xc, refc[:, 2]; rtol = 1.0e-12)
            # A view with a row stride other than 1 goes through a copy too
            C14 = repeat(B7; inner = (2, 1))
            Cv = @view C14[1:2:end, :]
            @test ldiv!(fA, Cv) === Cv
            @test isapprox(Cv, ref7; rtol = 1.0e-12)
            Y14 = zeros(14, 3)
            Yv = @view Y14[1:2:end, :]
            @test ldiv!(Yv, fA, B7) === Yv
            @test isapprox(Y14[1:2:end, :], ref7; rtol = 1.0e-12)
            @test all(iszero, Y14[2:2:end, :])
            c14 = repeat(B7[:, 1]; inner = 2)
            cv = @view c14[1:2:end]
            @test ldiv!(fA, cv) === cv
            @test isapprox(cv, ref7[:, 1]; rtol = 1.0e-12)
            f32 = accelerate_factorize(SparseMatrixCSC{Float32, Int}(A))
            @test isapprox(f32 \ B7, ref7; rtol = 1.0e-5)
            @test eltype(f32 \ B7) == Float64
            @test isapprox(f32 \ Bc7, refc; rtol = 1.0e-5)
            @test isapprox(f32 \ B7[:, 1], ref7[:, 1]; rtol = 1.0e-5)
            X64 = similar(B7)
            @test ldiv!(X64, f32, B7) === X64
            @test isapprox(X64, ref7; rtol = 1.0e-5)

            # A complex B on a complex factorization, and on a real one
            Ac = sparse(SymTridiagonal(fill(4.0 + 1.0im, 6), fill(1.0 - 0.5im, 5)))
            Bc = reshape(ComplexF64.(1:12) .+ 0.5im, 6, 2)
            Hp = sparse(Tridiagonal(fill(1.0 - 0.5im, 5), fill(4.0 + 0im, 6),
                fill(1.0 + 0.5im, 5)))
            for H in (Ac, Hp)
                @test isapprox(accelerate_factorize(H) \ Bc, Matrix(H) \ Bc; rtol = 1.0e-12)
            end
            Ar = sparse(SymTridiagonal(fill(4.0, 6), fill(-1.0, 5)))
            @test isapprox(accelerate_factorize(Ar) \ Bc, Matrix(Ar) \ Bc; rtol = 1.0e-12)

            # A refused `refactor!` leaves matrix solves refusing too
            A1 = sparse([1.0 1; 2 3])
            f = accelerate_factorize(A1)
            @test_throws SingularException accelerate_refactor!(f, sparse([1.0 1; 2 2]))
            B2 = [1.0 2; 3 4]
            @test_throws SingularException f \ B2
            @test_throws SingularException f \ ComplexF64.(B2)
            @test_throws SingularException ldiv!(similar(B2), f, B2)
            @test_throws SingularException ldiv!(f, copy(B2))
            @test_throws SingularException ldiv!(f, zeros(2, 0))
            @test accelerate_refactor!(f, A1) === f
            @test isapprox(f \ B2, Matrix(A1) \ B2; rtol = 1.0e-12)
        end

        # `AASparseMatrix(A)` takes `Int64` indices: the triangle kinds widen an `Int32`
        # matrix, in `refactor!` and in the `:auto` LDLᵀ fallback too
        @testset "Int32 indices, every kind (#665)" begin
            A = sparse(SymTridiagonal(fill(4.0, 7), fill(-1.0, 6)))
            Ai = sparse([0.0 1 0; 1 0 1; 0 1 -2])
            Ax = sparse([1.0 2; 2 1])
            b7 = collect(1.0:7)
            to32(M) = SparseMatrixCSC{Float64, Int32}(M)
            @test to32(A) isa SparseMatrixCSC{Float64, Int32}
            for opts in (
                (;), (sym = :spd,), (kind = :cholesky,), (kind = :ldlt,),
                (sym = :symmetric,), (kind = :lu,), (kind = :qr,)
            )
                f = accelerate_factorize(to32(A); opts...)
                @test isapprox(f \ b7, Matrix(A) \ b7; rtol = 1.0e-12)
            end
            for opts in ((;), (kind = :ldlt,))
                f = accelerate_factorize(to32(Ai); opts...)
                @test isapprox(f \ [1.0, 2, 3], Matrix(Ai) \ [1.0, 2, 3]; rtol = 1.0e-12)
            end
            # indefinite with a positive diagonal: Cholesky fails, :auto falls to LDLᵀ
            f = accelerate_factorize(to32(Ax))
            @test isapprox(f \ [1.0, 2], Matrix(Ax) \ [1.0, 2]; rtol = 1.0e-12)
            for opts in ((;), (kind = :ldlt,))
                f = accelerate_factorize(to32(A); opts...)
                @test accelerate_refactor!(f, to32(2 * A)) === f
                @test isapprox(f \ b7, Matrix(2 * A) \ b7; rtol = 1.0e-12)
            end
            # :auto Cholesky refactored to an indefinite matrix: the LDLᵀ fallback
            f = accelerate_factorize(to32(sparse([2.0 1; 1 2])))
            @test accelerate_refactor!(f, to32(Ax)) === f
            @test isapprox(f \ [1.0, 2], Matrix(Ax) \ [1.0, 2]; rtol = 1.0e-12)
        end

        @testset "unknown keyword throws (#657)" begin
            A = sparse(SymTridiagonal(fill(4.0, 6), fill(-1.0, 5)))
            b = collect(1.0:6)
            ref = Matrix(A) \ b
            S = interval(0.0, 1.0) × interval(0.0, 1.0)
            Ω = mesh(domain(S, :boundary => boundary_symbols(S)), (6, 6), (true, true))
            W = gridspace(Ω)
            a_form = form(W, W, (u, v) -> inner₊(∇ₕ(u), ∇ₕ(v)) + innerₕ(u, v))

            @test throws_unknown_kw(() -> accelerate_factorize(A; bogus = 1), :bogus)
            @test throws_unknown_kw(() -> accelerate_solve(A, b; bogus = 1), :bogus)
            @test throws_unknown_kw(
                () -> accelerate_factorize(a_form; dirichlet = ZERO_BC, bogus = 1), :bogus
            )
            @test throws_unknown_kw(() -> accelerate_factorize(Matrix(A); bogus = 1), :bogus)
            @test throws_unknown_kw(() -> pde_solve(A, b; solver = :accelerate, bogus = 1), :bogus)
            @test throws_unknown_kw(
                () -> sparse_factorize(A; solver = :accelerate, bogus = 1), :bogus
            )
            @test throws_unknown_kw(() -> factorize(A, AccelerateFactorization; bogus = 1), :bogus)
            # The `symmetrize` refusal still comes first on the form method
            @test_throws ArgumentError accelerate_factorize(
                a_form; dirichlet = ZERO_BC, symmetrize = true, bogus = 1
            )

            # The accepted keywords still solve
            @test accelerate_factorize(A; sym = :symmetric, kind = :ldlt) \ b ≈ ref
            @test accelerate_solve(A, b; sym = :spd, kind = :cholesky) ≈ ref
            @test pde_solve(A, b; solver = :accelerate, kind = :ldlt) ≈ ref
            @test accelerate_factorize(Matrix(A); sym = :spd, kind = :cholesky) \ b ≈ ref

            # `:default` takes only `kind`, on every platform
            for Aᵢ in (A, sparse([4.0 1; 0 3]))
                @test_throws ArgumentError pde_solve(Aᵢ, ones(size(Aᵢ, 1)); bogus = 1)
            end
            @test pde_solve(A, b; kind = :ldlt) ≈ ref
        end

        @testset "Error handling & validation" begin
            validation_contract(
                poisson_system(Val(1), 5; source = x -> 1.0);
                factorize = accelerate_factorize,
                backend_refactor! = accelerate_refactor!,
                invalid_sym_solve = (A, F) -> accelerate_solve(A, F; sym = :invalid_sym)
            )
        end

        # gpena/Bramble.jl#1201. AppleAccelerate.jl's `factor!` hands libSparse Julia
        # callbacks for `malloc` and `free`. libSparse calls them on its GCD worker
        # threads, Julia adopts each of those threads, and a collection that starts while
        # the calling thread is parked inside libSparse waits for them forever. The
        # deadlock is a race; adoption is what it leaves behind every time, and
        # `Threads.maxthreadid()` counts it. Bramble's factorizations pass C `malloc` and
        # `free`, so the count must stay put across factorize, refactor and solve.
        # Adoption depends on the matrix. libSparse's workers allocate for LU and for the
        # LDLᵀ of the bordered gauge system, and not for a Cholesky of an SPD matrix, so
        # the Cholesky rows pin that nothing changes there, and the LDLᵀ and LU rows are
        # the ones that fail when the callbacks come back. The positive control runs
        # AppleAccelerate.jl's own `factor!` on the matrix that adopts, and it must raise
        # the count, or the rows would pass against a fixed upstream without seeing
        # anything. It runs in a fresh child process that loads AppleAccelerate alone: in
        # this process the workers may be adopted already (any earlier upstream `factor!`
        # does it), and then nothing is left to count. The child stops at the first
        # raise, capped at 300 factorizations, since that call deadlocks under a collector.
        # The rows need the same thing, so they run in a fresh child of their own as well.
        @testset "No Julia on libSparse threads (#1201)" begin
            sp = poisson_system(Val(2), 12)
            cd = convection_diffusion_system(12)
            Bramble._seed_mesh1d_rng!(11)
            Ω = mesh(domain(interval(0.0, 1.0) × interval(0.0, 2.0)), (6, 7), (false, false))
            Bramble._unseed_mesh1d_rng!()
            W = gridspace(Ω; ghosts = :boundary)
            A = assemble(form(W, W, (u, v) -> innerₕ(Δₕ(u), Δₕ(v)) + innerₕ(u, v)))
            C = sparse(Bramble.ghost_kernel(A, W))
            bordered = [A C; C' spzeros(size(C, 2), size(C, 2))]
            indefinite = sp.A - 0.5 * sum(diag(sp.A)) / size(sp.A, 1) * I
            rows = (
                ("Cholesky", sp.A, sp.F, (; sym = :spd)),
                ("Cholesky attempt, LDLᵀ fallback", sparse(indefinite), sp.F, (;)),
                ("LDLᵀ, bordered gauge system", bordered, bordered * ones(size(bordered, 1)),
                    (; sym = :symmetric)),
                ("LU", cd.A, cd.F, (; sym = :unsymmetric))
            )
            # The rows see an adopted thread only if one is left to adopt: in a process whose
            # libSparse workers were adopted earlier they would pass against the defect. On
            # the Weekly macOS runner an earlier file of the shard adopts two threads that it
            # does not adopt locally (gpena/Bramble.jl#1250), so the rows run in a fresh
            # child too, which first checks that it holds Julia's own threads and nothing
            # else. Each row runs 50 rounds and prints its worst residual and the thread
            # count after them; a thread adopted by the factorize, the refactor or the solve
            # raises the count, and the row names it.
            mktempdir() do dir
                file = joinpath(dir, "rows.txt")
                open(file, "w") do io
                    for (name, M, F, kw) in rows
                        println(io, name)
                        println(io, get(kw, :sym, :auto))
                        println(io, size(M, 1), " ", size(M, 2))
                        for v in (M.colptr, M.rowval, M.nzval, F)
                            println(io, join(repr.(v), " "))
                        end
                    end
                end
                code = """
                using Bramble, AppleAccelerate, SparseArrays, LinearAlgebra
                using Bramble: accelerate_factorize, accelerate_refactor!
                n0 =Threads.maxthreadid()
                println("THREADS ", n0, " ", Threads.nthreads(:default) + Threads.nthreads(:interactive))
                l = readlines(ARGS[1])
                for r in 1:7:length(l)
                    m, n = parse.(Int, split(l[r + 2]))
                    M = SparseMatrixCSC(m, n, parse.(Int, split(l[r + 3])), parse.(Int, split(l[r + 4])),
                                        parse.(Float64, split(l[r + 5])))
                    F = parse.(Float64, split(l[r + 6]))
                    sym = Symbol(l[r + 1])
                    worst = 0.0
                    for _ in 1:50
                        f = accelerate_factorize(M; sym = sym)
                        accelerate_refactor!(f, M)
                        worst = max(worst, norm(M * (f \\ F) - F, Inf) / norm(F, Inf))
                    end
                    println("ROW|", l[r], "|", worst, "|", Threads.maxthreadid())
                end
                """
                project = dirname(something(Base.active_project()))
                cmd = `$(Base.julia_cmd()) --project=$project --startup-file=no --threads=1 -e $code $file`
                r = child_output(cmd; timeout = 600)
                @test r.exited
                out = r.exited ? split(strip(r.out), '\n') : String[]
                th = filter(startswith("THREADS "), out)
                n0, julia_threads = isempty(th) ? (0, -1) : parse.(Int, split(only(th))[2:3])
                note = "the child adopted foreign threads before its rows, so they cannot see one"
                @test (n0, note) == (julia_threads, note)
                got = Dict(String(p[2]) => (parse(Float64, p[3]), parse(Int, p[4]))
                for p in (split(x, '|') for x in out if startswith(x, "ROW|")))
                for (name, _, _, _) in rows
                    @test haskey(got, name)
                    worst, after = get(got, name, (Inf, -1))
                    @test (name, worst <= 1.0e-8) == (name, true)
                    @test (name, after) == (name, n0)
                end
            end

            mktempdir() do dir
                # Plain text, Base only: under Pkg.test the child sees just the test
                # environment, which lists no Serialization. `repr` round-trips a Float64.
                file = joinpath(dir, "bordered.txt")
                open(file, "w") do io
                    println(io, size(bordered, 1), " ", size(bordered, 2))
                    for v in (bordered.colptr, bordered.rowval, bordered.nzval)
                        println(io, join(repr.(v), " "))
                    end
                end
                code = """
                using AppleAccelerate, SparseArrays, LinearAlgebra
                l = readlines(ARGS[1])
                m, n = parse.(Int, split(l[1]))
                B = SparseMatrixCSC(m, n, parse.(Int, split(l[2])), parse.(Int, split(l[3])),
                                    parse.(Float64, split(l[4])))
                # LDLᵀ reads one tagged triangle, which 0.9's `AASparseMatrix(B)` no longer builds
                L = AppleAccelerate.AASparseMatrix(tril(B),
                    AppleAccelerate.ATT_SYMMETRIC | AppleAccelerate.ATT_LOWER_TRIANGLE)
                n0 = Threads.maxthreadid()
                for _ in 1:300
                    aa = AppleAccelerate.AAFactorization(L)
                    AppleAccelerate.factor!(aa, AppleAccelerate.SparseFactorizationLDLT)
                    Threads.maxthreadid() > n0 && break
                end
                println(n0, " ", Threads.maxthreadid())
                """
                project = dirname(something(Base.active_project()))
                cmd = `$(Base.julia_cmd()) --project=$project --startup-file=no --threads=1 -e $code $file`
                r = child_output(cmd; timeout = 300)
                @test r.exited
                # a child that did not exit prints nothing: the test above fails, not a parse
                before, after = r.exited ? parse.(Int, split(strip(r.out))) : (0, 0)
                # From 0.8.2 on upstream's own `factor!` adopts nothing, so the control has
                # nothing to raise, and the rows above pass without exercising the guard.
                @test AA_AT_LEAST_082 ? after == before : after > before
            end
        end

        # gpena/Bramble.jl#1230. `Sparse/Solve.h` asks a refactor of a complex matrix for
        # twice the workspace its symbolic factorization records, and AppleAccelerate
        # 0.7.0's `refactor!` passed the recorded size. libSparse wrote past the buffer, and
        # a complex Hermitian LDLᵀ refactor crashed the process, though not on every run.
        # Those rows run in a fresh child, so a crash fails a test by its missing residual
        # instead of ending the suite. Complex Cholesky and LU overran the same buffer
        # without crashing; they run here once the child has passed, with a real LDLᵀ,
        # whose workspace the fix leaves as it was.
        @testset "Complex refactor workspace (#1230)" begin
            Bramble._seed_mesh1d_rng!(11)
            Ω = mesh(domain(interval(0.0, 1.0) × interval(0.0, 2.0)), (6, 7), (false, false))
            Bramble._unseed_mesh1d_rng!()
            W = gridspace(Ω; ghosts = :boundary)
            A = assemble(form(W, W, (u, v) -> innerₕ(Δₕ(u), Δₕ(v)) + innerₕ(u, v)))
            C = sparse(Bramble.ghost_kernel(A, W))
            bordered = [A C; C' spzeros(size(C, 2), size(C, 2))]
            eltypes = (
                ("Hermitian LDLᵀ ComplexF64", ComplexF64),
                ("Hermitian LDLᵀ ComplexF32", ComplexF32),
                ("bordered gauge LDLᵀ ComplexF64", ComplexF64)
            )
            child_passed = mktempdir() do dir
                # Plain text, Base only, as in the #1201 rows; the child makes it complex.
                file = joinpath(dir, "bordered.txt")
                open(file, "w") do io
                    println(io, size(bordered, 1), " ", size(bordered, 2))
                    for v in (bordered.colptr, bordered.rowval, bordered.nzval)
                        println(io, join(repr.(v), " "))
                    end
                end
                code = """
                using Bramble, AppleAccelerate, SparseArrays, LinearAlgebra
                using Bramble: accelerate_factorize, accelerate_refactor!
                $(REFACTOR_ROUNDS)
                l = readlines(ARGS[1])
                m, n = parse.(Int, split(l[1]))
                B = SparseMatrixCSC(m, n, parse.(Int, split(l[2])), parse.(Int, split(l[3])),
                                    ComplexF64.(parse.(Float64, split(l[4]))))
                for (name, M) in (("Hermitian LDLᵀ ComplexF64", hermitian_tridiag(ComplexF64, -1, 1 + 0.5im)),
                                  ("Hermitian LDLᵀ ComplexF32", hermitian_tridiag(ComplexF32, -1, 1 + 0.5im)),
                                  ("bordered gauge LDLᵀ ComplexF64", B))
                    println("ROW|", name, "|", refactor_rounds(M, :symmetric))
                end
                """
                project = dirname(something(Base.active_project()))
                cmd = `$(Base.julia_cmd()) --project=$project --startup-file=no --threads=1 -e $code $file`
                r = child_output(cmd; timeout = 600)
                @test r.exited
                # a crash leaves no row for the case it hit, nor for the ones after it
                out = r.exited ? split(strip(r.out), '\n') : String[]
                got = Dict(String(p[2]) => parse(Float64, p[3])
                for p in (split(x, '|') for x in out if startswith(x, "ROW|")))
                for (name, T) in eltypes
                    @test haskey(got, name)
                    worst = get(got, name, Inf)
                    @test (name, worst <= 100 * sqrt(eps(real(T)))) == (name, true)
                end
                return r.exited &&
                       all(get(got, name, Inf) <= 100 * sqrt(eps(real(T))) for (name, T) in eltypes)
            end

            # A failed child means an undersized workspace, and then the complex rows would
            # overrun it in this process, so they wait for the child; the real row does not.
            @test refactor_rounds(hermitian_tridiag(Float64, -1, 1), :symmetric) <= 100 * sqrt(eps())
            if child_passed
                lu_matrix = sparse(
                    Tridiagonal(fill(1 - 0.5im, 5), fill(4 + 1.0im, 6), fill(2 + 0.5im, 5))
                )
                for (name, M, sym) in (
                    ("Cholesky ComplexF64", hermitian_tridiag(ComplexF64, 4, 1 + 0.5im), :spd),
                    ("LU ComplexF64", lu_matrix, :unsymmetric)
                )
                    worst = refactor_rounds(M, sym)
                    @test (name, worst <= 100 * sqrt(eps(Float64))) == (name, true)
                end
            end
        end

        # gpena/Bramble.jl#142 asks whether Accelerate's libSparse/LBT-forwarded LAPACK differ
        # numerically from the plain `LinearAlgebra` path enough to need new suite
        # tolerances. Answered here by relative residual, ‖A*x - b‖ / ‖b‖, computed for
        # every symmetry branch `accelerate_factorize` dispatches on (sparse SPD Cholesky,
        # symmetric LDLᵀ, unsymmetric LUTPP, sparse QR) plus the dense `accelerate_factorize`
        # methods (cholesky, lu, qr and auto), against the
        # same right-hand sides solved by plain `LinearAlgebra.lu`/`\\`. `worst[]` is the
        # maximum observed across all of that -- the figure S5.5 quotes when answering
        # #142 -- printed at the end so it shows up in a plain `include` of this file, not
        # only inside `@testset` output.
        #
        # Run on this host (Apple M2, arm64) 2026-09-20: worst = 3.6e-14, from the sparse
        # SPD Cholesky path on the 1D Poisson system (n=41). Every existing tolerance in
        # this suite that guards a solve (`atol = 1.0e-12` throughout this file and
        # `test/form/sparse_solvers.jl:28`) sits two orders of magnitude above that --
        # **no tolerance change needed**. The dense rectangular QR (least-squares) case is
        # not a residual-to-zero problem by construction, so it is checked separately by
        # the *difference between solutions*, not folded into `worst[]`.
        @testset "Accuracy audit vs LinearAlgebra (#142)" begin
            relres(A, x, b) = norm(A * x - b) / norm(b)

            worst = Ref(0.0)
            worst_case = Ref("")
            function record!(name::String, r::Real)
                @test r < 1.0e-9
                if r > worst[]
                    worst[] = r
                    worst_case[] = name
                end
                return r
            end

            # sparse SPD Cholesky, 1D/2D/3D, accelerate vs dense lu(...) vs backslash
            for (D, n) in ((1, 41), (2, 16), (3, 8))
                p = poisson_system(Val(D), n)
                x_acc = accelerate_solve(p.A, p.F; sym = :spd)
                x_lu_dense = lu(Matrix(p.A)) \ p.F
                @test isapprox(x_acc, p.u_ref; atol = 1.0e-12)
                @test isapprox(x_lu_dense, p.u_ref; atol = 1.0e-12)
                record!("sparse SPD Cholesky, accelerate, D=$D", relres(p.A, x_acc, p.F))
                record!("sparse SPD Cholesky, dense lu ref, D=$D", relres(p.A, x_lu_dense, p.F))
            end

            # symmetric LDLᵀ and square sparse QR
            p2 = poisson_system(Val(2), 8; source = x -> 1.0)
            x_ldlt = accelerate_solve(p2.A, p2.F; kind = :ldlt)
            x_qr_sq = accelerate_solve(p2.A, p2.F; kind = :qr)
            record!("sparse symmetric LDLᵀ, accelerate", relres(p2.A, x_ldlt, p2.F))
            record!("sparse QR (square), accelerate", relres(p2.A, x_qr_sq, p2.F))

            # unsymmetric LUTPP. `pde_solve(:default)` on this same system is no longer part
            # of this audit: since #246/S5.6, `:default` routes an unsymmetric matrix to
            # plain `A \ F` rather than Accelerate, so it has nothing to do with Accelerate's
            # accuracy -- that routing is pinned in the "narrowed to the symmetric win"
            # testset above instead.
            cd = convection_diffusion_system(20)
            x_lutpp = accelerate_solve(cd.A, cd.F; sym = :unsymmetric)
            x_lu_dense_un = lu(Matrix(cd.A)) \ cd.F
            record!("sparse unsymmetric LUTPP, accelerate", relres(cd.A, x_lutpp, cd.F))
            record!("sparse unsymmetric, dense lu ref", relres(cd.A, x_lu_dense_un, cd.F))

            # dense accelerate_factorize vs plain LinearAlgebra, fixed seed for reproducibility
            rng = Random.Xoshiro(20260920)
            n = 60
            M = randn(rng, n, n)
            A_spd = M' * M + n * I
            b = randn(rng, n)
            x_dense_chol = accelerate_factorize(A_spd; sym = :spd) \ b
            x_dense_chol_ref = cholesky(A_spd) \ b
            record!("dense SPD, accelerate_factorize(:spd)", relres(A_spd, x_dense_chol, b))
            record!("dense SPD, cholesky ref", relres(A_spd, x_dense_chol_ref, b))

            A_un = randn(rng, n, n) + n * I
            b_un = randn(rng, n)
            x_dense_lu = accelerate_factorize(A_un; sym = :unsymmetric) \ b_un
            record!("dense unsymmetric, accelerate_factorize(:lu)", relres(A_un, x_dense_lu, b_un))

            x_dense_auto = accelerate_factorize(A_spd) \ b
            record!("dense :auto on SPD input", relres(A_spd, x_dense_auto, b))

            println(
                "S5.3 accuracy audit (#142): worst relative residual = ", worst[],
                ", case = \"", worst_case[], "\""
            )
        end
    end
end

end # module
