module ExtChainRulesExtTests

using Test
using Bramble
using ChainRulesCore: ChainRulesCore, rrule
using SparseArrays
using LinearAlgebra: Tridiagonal, dot
using Random: Random
using ..TestUtils: _fd

# BrambleChainRulesExt covers the `ChainRulesCore.rrule` for `pde_solve` (src/solvers/pde_solve.jl
# explains why this one function is the entire adjoint story -- `assemble`/`dirichlet_bc!`
# are already reverse-mode-differentiable on their own). What is checked here needs no
# reverse-mode AD package at all, only `ChainRulesCore` itself: the rrule's raw pullback
# against finite differences, the `Ā` cotangent's sparsity pattern, and a Dirichlet-value
# gradient chained by hand from real `assemble` output. Not checked against `ForwardDiff`
# here, even though it is known-good through `assemble` in general (#107/#122): UMFPACK's
# sparse factorisation only accepts `Float64`/`ComplexF64`, so `A \ F` fails for a `Dual`-
# valued `F` regardless of this issue (`docs/notes/tutorials/autodiff.md` §5 documents this and
# recommends a dense conversion or an iterative solver as the forward-mode workaround) -- the
# adjoint rule sidesteps it entirely since its math is hand-written, not generic-`\`-through-
# Duals, so central differences are the reference instead.
#
# Enzyme composition lives in chainrules_enzyme_ext.jl instead, behind the "ad"/"full" groups
# -- Enzyme is not a `test/Project.toml` dependency (nightly.yml installs it at runtime only),
# so this file must not need it.
#
# `Bramble.domain`/`Bramble.mesh`/`Bramble.element` are qualified throughout for the reason
# meshes_ext.jl gives: every ext file is included into the same `Main`.

@testset "BrambleChainRulesExt" begin
    # The pullback matches finite differences and never densifies Ā.
    @testset "rrule: pullback matches FD" begin
        n = 6
        A = sparse(Tridiagonal(fill(-1.0, n - 1), fill(2.0, n), fill(-1.0, n - 1)))
        F = collect(1.0:n)

        J(f) = sum(abs2, Bramble.pde_solve(A, f))
        u, pullback = rrule(Bramble.pde_solve, A, F)
        @test u ≈ A \ F

        ȳ = 2 .* u
        _, Ā, F̄ = pullback(ȳ)

        # F̄, componentwise, against a central difference on the same loss.
        for i in 1:n
            e = zeros(n)
            e[i] = 1e-6
            dJi = (J(F .+ e) - J(F .- e)) / 2e[i]
            @test F̄[i]≈dJi rtol=1e-5
        end

        # The point of the rule: Ā never densified, only A's own stored entries touched.
        @test nnz(Ā) == nnz(A)
        @test rowvals(Ā) == rowvals(A)
        @test Ā isa SparseMatrixCSC
    end

    # A complex A: the cotangent is -λ u' (conjugated u), checked on the real and the
    # imaginary part of every stored entry, and F̄ on both parts of every right-hand side entry.
    @testset "rrule: pullback matches FD, ComplexF64" begin
        n = 5
        A = sparse(Tridiagonal(fill(-1.0 + 0.2im, n - 1), fill(4.0 + 0.3im, n),
            fill(-1.0 + 0.2im, n - 1)))
        F = ComplexF64.(1:n) .+ 0.5im

        J(B, f) = sum(abs2, Bramble.pde_solve(B, f))
        u, pullback = rrule(Bramble.pde_solve, A, F)
        @test u ≈ A \ F
        _, Ā, F̄ = pullback(2 .* u)

        h = 1e-6
        # For real-valued J(z), the cotangent is ∂J/∂x + i ∂J/∂y.
        function bump(k, δ)
            B = copy(A)
            nonzeros(B)[k] += δ
            return B
        end
        for k in 1:nnz(A)
            fd = (J(bump(k, h), F) - J(bump(k, -h), F)) / 2h +
                 im * (J(bump(k, im * h), F) - J(bump(k, -im * h), F)) / 2h
            @test nonzeros(Ā)[k]≈fd atol=1e-6
        end
        for i in 1:n
            e = zeros(ComplexF64, n)
            e[i] = h
            fd = (J(A, F .+ e) - J(A, F .- e)) / 2h +
                 im * (J(A, F .+ im .* e) - J(A, F .- im .* e)) / 2h
            @test F̄[i]≈fd atol=1e-6
        end
        @test nnz(Ā) == nnz(A)
        @test rowvals(Ā) == rowvals(A)
    end

    # The keyword form of the rule: the keywords reach the primal and the adjoint solve, and
    # the cotangents equal the keyword-free rule's and a central difference. `A` is unsymmetric in the `:unsymmetric` case, so a wrong adjoint matrix (A for
    # Aᴴ) would show; the complex cases have `A'` different from `transpose(A)`. The
    # `:symmetric` case is Hermitian: with AppleAccelerate loaded that hint sends `:default`
    # to Accelerate's LDLᴴ, which refuses a complex symmetric matrix that is not Hermitian.
    @testset "rrule: keywords reach both solves" begin
        n = 5
        h = 1e-6
        real_spd = sparse(Tridiagonal(fill(-1.0, n - 1), fill(4.0, n), fill(-1.0, n - 1)))
        real_unsym = sparse(Tridiagonal(fill(-1.5, n - 1), fill(4.0, n), fill(-0.5, n - 1)))
        cunsym = sparse(Tridiagonal(fill(-1.5 + 0.4im, n - 1), fill(4.0 + 0.3im, n),
            fill(-0.5 - 0.2im, n - 1)))
        cherm = sparse(Tridiagonal(fill(-1.0 + 0.2im, n - 1), fill(4.0 + 0.0im, n),
            fill(-1.0 - 0.2im, n - 1)))
        cases = (
            (real_spd, collect(1.0:n), (; sym = :spd)),
            (real_unsym, collect(1.0:n), (; solver = :default, sym = :unsymmetric)),
            (cunsym, ComplexF64.(1:n) .+ 0.5im, (; solver = :default)),
            (cunsym, ComplexF64.(1:n) .+ 0.5im, (; solver = :default, sym = :unsymmetric)),
            (cherm, ComplexF64.(1:n) .+ 0.5im, (; solver = :default, sym = :symmetric))
        )
        for (A, F, kw) in cases
            @testset "$(eltype(A)) $(kw)" begin
                r = rrule(Bramble.pde_solve, A, F; kw...)
                @test r !== nothing
                u, pullback = r
                u0, pullback0 = rrule(Bramble.pde_solve, A, F)
                @test u ≈ u0
                ȳ = 2 .* u
                _, Ā, F̄ = pullback(ȳ)
                _, Ā0, F̄0 = pullback0(ȳ)
                @test Ā ≈ Ā0
                @test F̄ ≈ F̄0
                @test rowvals(Ā) == rowvals(A)

                # Central differences of the keyword-free solve `B \ f`: a hint such as
                # `sym = :spd` makes a solver read one triangle of `A`, so differencing the
                # keyword solve in a stored entry it ignores would give zero.
                J(B, f) = sum(abs2, B \ f)
                function bump(k, δ)
                    B = copy(A)
                    nonzeros(B)[k] += δ
                    return B
                end
                for k in 1:nnz(A)
                    fd = (J(bump(k, h), F) - J(bump(k, -h), F)) / 2h
                    if eltype(A) <: Complex
                        fd += im * (J(bump(k, im * h), F) - J(bump(k, -im * h), F)) / 2h
                    end
                    @test nonzeros(Ā)[k]≈fd atol=1e-5
                end
                Jk(f) = sum(abs2, Bramble.pde_solve(A, f; kw...))
                for i in 1:n
                    e = zeros(eltype(F), n)
                    e[i] = h
                    fd = (Jk(F .+ e) - Jk(F .- e)) / 2h
                    if eltype(F) <: Complex
                        fd += im * (Jk(F .+ im .* e) - Jk(F .- im .* e)) / 2h
                    end
                    @test F̄[i]≈fd atol=1e-5
                end
            end
        end
        # An unknown keyword still reaches the backend and throws, instead of being dropped.
        @test_throws ArgumentError rrule(Bramble.pde_solve, real_spd, collect(1.0:n); bogus = 1)
    end

    # The bordered solve's adjoint is `[Aᴴ conj(w); wᴴ 0]`: with a complex `w`, passing `w`
    # unconjugated to the adjoint solve gives wrong cotangents. Oracle: central differences of
    # the keyword solve itself, real and imaginary steps.
    @testset "rrule: complex mean_zero" begin
        n = 5
        h = 1e-6
        A = sparse(Tridiagonal(fill(-1.5 + 0.4im, n - 1), fill(4.0 + 0.3im, n),
            fill(-0.5 - 0.2im, n - 1)))
        F = ComplexF64.(1:n) .+ 0.5im
        w = ComplexF64[1, 2 - im, 0.5im, 1 + im, 3]
        J(B, f) = sum(abs2, Bramble.pde_solve(B, f; mean_zero = w))
        u, pullback = rrule(Bramble.pde_solve, A, F; mean_zero = w)
        _, Ā, F̄ = pullback(2 .* u)
        for k in 1:nnz(A)
            bump(δ) = (B = copy(A); nonzeros(B)[k] += δ; B)
            fd = (J(bump(h), F) - J(bump(-h), F)) / 2h +
                 im * (J(bump(im * h), F) - J(bump(-im * h), F)) / 2h
            @test nonzeros(Ā)[k]≈fd atol=1e-5
        end
        for i in 1:n
            e = zeros(ComplexF64, n)
            e[i] = h
            fd = (J(A, F .+ e) - J(A, F .- e)) / 2h +
                 im * (J(A, F .+ im .* e) - J(A, F .- im .* e)) / 2h
            @test F̄[i]≈fd atol=1e-5
        end
    end

    # A real `A` with a complex `F` (#1187): `-λ uᴴ` is complex, so `Ā` must be. Checked on a
    # small unsymmetric matrix and on a 1D operator on a non-uniform mesh, `real(Ā)` and
    # `imag(Ā)` against central differences of `real(dot(ȳ, u))` in every stored entry.
    @testset "rrule: real A, complex F" begin
        Random.seed!(1234)
        W = Bramble.gridspace(Bramble.mesh(Bramble.domain(Bramble.interval(0.0, 1.0)), 9, false))
        An = Bramble.assemble(Bramble.form(W, W,
            (u, v) -> Bramble.inner₊(Bramble.∇ₕ(u), Bramble.∇ₕ(v)) + Bramble.innerₕ(u, v)))
        n = size(An, 1)
        cases = (
            (sparse([4.0 1 0; 2 4 1; 0 3 4]), ComplexF64[1, 2im, 3], ComplexF64[1, 1, 1im]),
            (An, ComplexF64[sin(i) + im * cos(i) for i in 1:n],
                ComplexF64[cos(i) - im * sin(2i) for i in 1:n])
        )
        h = 1e-6
        for (A, F, ȳ) in cases
            u, pullback = rrule(Bramble.pde_solve, A, F)
            @test u ≈ A \ F
            _, Ā, F̄ = pullback(ȳ)
            @test Ā isa SparseMatrixCSC{ComplexF64, Int}
            @test rowvals(Ā) == rowvals(A)
            @test F̄ ≈ sparse(A') \ ȳ
            J(B) = real(dot(ȳ, B \ F))
            for k in 1:nnz(A)
                bump(δ) = (B = complex(copy(A)); nonzeros(B)[k] += δ; B)
                fd = (J(bump(h)) - J(bump(-h))) / 2h
                @test real(nonzeros(Ā)[k])≈fd atol=1e-6
                # An imaginary step checks `imag(Ā)`, which a wrongly conjugated `-conj(λ) u`
                # flips while leaving `real(Ā)` intact.
                fdi = (J(bump(im * h)) - J(bump(-im * h))) / 2h
                @test imag(nonzeros(Ā)[k])≈fdi atol=1e-6
            end
        end
    end

    # The primal has `pde_solve`'s element type (#1187): `lu(A) \ F` is `Float64` for
    # `Float32` data. `Float64` data keeps a `Float64` `Ā`.
    @testset "rrule: primal element type" begin
        A = sparse([4.0 1 0; 2 4 1; 0 3 4])
        A32 = SparseMatrixCSC{Float32, Int}(A)
        F32 = Float32[1, 2, 3]
        u32, _ = rrule(Bramble.pde_solve, A32, F32)
        @test eltype(u32) === eltype(Bramble.pde_solve(A32, F32))
        @test u32 ≈ Bramble.pde_solve(A32, F32)
        # `Rational` data keeps a `Rational` primal, not `Float64`. Only the type is the
        # contract: for a symmetric `Rational` `A` the primal is the LU solution rounded to
        # `Rational`, not `pde_solve`'s exact one. This `A` is unsymmetric, where they agree.
        Aq = SparseMatrixCSC{Rational{Int}, Int}(A)
        Fq = Rational{Int}[1, 2, 3]
        uq, _ = rrule(Bramble.pde_solve, Aq, Fq)
        # `pde_solve(Aq, Fq)` is `Float64` on Julia 1.14 (#1385), so this one is Broken
        # there.
        @test eltype(uq) === eltype(Bramble.pde_solve(Aq, Fq)) broken = VERSION >= v"1.14-"
        @test uq == Bramble.pde_solve(Aq, Fq)
        _, pullback = rrule(Bramble.pde_solve, A, [1.0, 2.0, 3.0])
        @test pullback([1.0, -2.0, 0.5])[2] isa SparseMatrixCSC{Float64, Int}
    end

    # Nothing the pullback captures is boxed, with or without keywords (#1187).
    @testset "rrule: pullback captures no Core.Box" begin
        A = sparse([4.0 1 0; 2 4 1; 0 3 4])
        F = [1.0, 2.0, 3.0]
        for kw in ((;), (; solver = :default))
            _, pullback = rrule(Bramble.pde_solve, A, F; kw...)
            @test !any(T -> T === Core.Box, fieldtypes(typeof(pullback)))
        end
    end

    # A rectangular `A` (a least-squares solve) is refused: the square adjoint omits the
    # residual term of the least-squares pullback.
    @testset "rrule: rectangular A throws" begin
        A = sparse([1.0 0.0; 0.0 2.0; 1.0 1.0])
        @test_throws ArgumentError rrule(Bramble.pde_solve, A, [1.0, 2.0, 0.0])
    end

    # ∂J/∂A must match a central difference when A(θ) genuinely varies with θ.
    @testset "rrule: ∂J/∂A on a varying A(θ)" begin
        n = 6
        function build_A(θ)
            d = fill(2.0, n)
            d[2] = 2.0 + θ
            return sparse(Tridiagonal(fill(-1.0, n - 1), d, fill(-1.0, n - 1)))
        end
        F = collect(1.0:n)
        loss(θ) = sum(abs2, Bramble.pde_solve(build_A(θ), F))

        θ0 = 0.3
        d_fd = _fd(loss, θ0)

        # Chain the rrule by hand: ∂A/∂θ has a single nonzero (the (2,2) entry), so
        # ⟨Ā, ∂A/∂θ⟩ is just Ā[2,2].
        A0 = build_A(θ0)
        _, pullback = rrule(Bramble.pde_solve, A0, F)
        u = Bramble.pde_solve(A0, F)
        _, Ā, _ = pullback(2 .* u)
        @test Ā[2, 2]≈d_fd rtol=1e-5
    end

    # The Dirichlet-value gradient the issue's own acceptance criteria ask for: `θ` enters
    # `F` through `assemble`'s own `dirichlet` keyword. `ForwardDiff` is *not* the reference
    # here, even though it is known-good through `assemble` in general (#107/#122): UMFPACK's
    # sparse factorisation only accepts `Float64`/`ComplexF64`, so `A \ F` for a `Float64`
    # sparse `A` and a `Dual`-valued `F` fails regardless of this issue --
    # `docs/notes/tutorials/autodiff.md` §5 documents this exact limitation and recommends
    # `Matrix(A) \ F` or an iterative solver as the forward-mode workaround. The adjoint rule
    # sidesteps it entirely (its own math is hand-written, not generic-`\`-through-Duals), so
    # central differences -- and the rrule's pullback chained by hand -- are the references.
    @testset "Dirichlet boundary value gradient (1D)" begin
        Ωₕ = Bramble.mesh(Bramble.domain(Bramble.interval(0.0, 1.0)), 21, true)
        Wₕ = gridspace(Ωₕ)
        a = form(Wₕ, Wₕ, (u, v) -> inner₊(∇ₕ(u), ∇ₕ(v)))
        fₕ = Bramble.element(Wₕ, 0.0)
        l = form(Wₕ, v -> innerₕ(fₕ, v))

        loss(θ) = sum(abs2, Bramble.pde_solve(assemble(a, l; dirichlet = :boundary => x -> θ)...))

        θ0 = 0.7
        d_fd = _fd(loss, θ0)

        # Chain the rrule by hand against the same reference: F's dependence on θ at the
        # boundary rows is exactly `dg/dθ = 1`, everywhere else `0` -- so ⟨F̄, ∂F/∂θ⟩ collapses
        # to F̄ summed over the two constrained rows.
        A0, F0 = assemble(a, l; dirichlet = :boundary => x -> θ0)
        u0 = Bramble.pde_solve(A0, F0)
        _, pullback = rrule(Bramble.pde_solve, A0, F0)
        _, _, F̄ = pullback(2 .* u0)
        n = ndofs(Wₕ)
        d_manual = F̄[1] + F̄[n]
        @test d_manual≈d_fd rtol=1e-5
    end

    @testset "Dirichlet boundary value gradient (2D)" begin
        Ωd = Bramble.domain(Bramble.interval(0.0, 1.0) × Bramble.interval(0.0, 1.0))
        Ωₕ = Bramble.mesh(Ωd, (11, 11), (true, true))
        Wₕ = gridspace(Ωₕ)
        a = form(Wₕ, Wₕ, (u, v) -> inner₊(∇ₕ(u), ∇ₕ(v)))
        fₕ = Bramble.element(Wₕ, 0.0)
        l = form(Wₕ, v -> innerₕ(fₕ, v))

        loss(θ) = sum(abs2, Bramble.pde_solve(assemble(a, l; dirichlet = :boundary => x -> θ)...))

        θ0 = 1.3
        d_fd = _fd(loss, θ0)

        A0, F0 = assemble(a, l; dirichlet = :boundary => x -> θ0)
        u0 = Bramble.pde_solve(A0, F0)
        _, pullback = rrule(Bramble.pde_solve, A0, F0)
        _, _, F̄ = pullback(2 .* u0)
        d_manual = sum(F̄[i] for i in 1:ndofs(Wₕ) if Bramble.index_in_marker(Ωₕ, :boundary)[i])
        @test d_manual≈d_fd rtol=1e-5
    end

    # Issue #228's own acceptance criterion is that the adjoint rule costs one extra solve
    # *regardless* of the number of parameters, against a naive scheme -- pushing a
    # perturbation through the solve once per parameter, the cost forward-mode AD through
    # `pde_solve` would pay if it could run at all (it cannot for a sparse `A`, as the
    # comment above says). Not a committed `benchmark/baselines/*.json` entry -- that process
    # tracks Bramble's own performance release to release, not an asymptotic-complexity claim
    # about two different differentiation strategies -- so this is a plain in-test timing
    # sanity check, `nθ` diagonal perturbations to a fixed `A`, one rank-1 direction each, with
    # `@elapsed` after a warm-up call per `bramble-verification`'s measurement discipline.
    # Each time is the minimum of 5 runs, since the adjoint call takes about 0.2 ms and a single
    # sample on a shared runner fails the ratio checks about 2% of the time (Weekly hit it).
    # The gradient costs one solve regardless of the parameter count.
    @testset "cost: one solve for any #params" begin
        n = 60
        A_base = sparse(Tridiagonal(fill(-1.0, n - 1), fill(4.0, n), fill(-1.0, n - 1)))
        F = collect(1.0:n)

        function adjoint_time(nθ)
            idx = nθ == 1 ? [2] : round.(Int, range(2, n - 1; length = nθ))
            A = copy(A_base)
            u, pullback = rrule(Bramble.pde_solve, A, F)   # warm-up (compilation, factorisation)
            pullback(u)
            return minimum(1:5) do _
                @elapsed begin
                    local u, pullback = rrule(Bramble.pde_solve, A, F)
                    _, Ā, _ = pullback(u)
                    # ⟨Ā, ∂A/∂θₖ⟩ for every θₖ at once, from the one Ā already computed
                    # above -- the actual point of the rule: no further solve, for any
                    # number of idx.
                    sum(Ā[i, i] for i in idx)
                end
            end
        end

        function naive_time(nθ)
            idx = nθ == 1 ? [2] : round.(Int, range(2, n - 1; length = nθ))
            A = copy(A_base)
            h = 1e-6
            Bramble.pde_solve(A, F)   # warm-up
            return minimum(1:5) do _
                @elapsed for i in idx
                    Aperturbed = copy(A)
                    Aperturbed[i, i] += h
                    (Bramble.pde_solve(Aperturbed, F) .- Bramble.pde_solve(A, F)) ./ h
                end
            end
        end

        t_adjoint = [adjoint_time(k) for k in (1, 10, 50)]
        t_naive = [naive_time(k) for k in (1, 10, 50)]

        # "Roughly flat" for the adjoint path: the 50-parameter case costs no more than a
        # small constant factor over the 1-parameter case (compilation/GC noise, not growth).
        @test t_adjoint[end] < 5 * t_adjoint[1]
        # The naive path grows with `nθ`, and by the top of this range clearly outpaces the
        # adjoint path solving the identical problem.
        @test t_naive[end] > 10 * t_naive[1]
        @test t_naive[end] > 5 * t_adjoint[end]
    end
end

end # module
