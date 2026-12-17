module FormDiracSourceTests

using Test
using LinearAlgebra
using Random
using ForwardDiff
using DifferentiationInterface: AutoForwardDiff
import DifferentiationInterface as DI
using Bramble
using ..TestUtils: WITH_3D_TESTS
using Bramble:
               DiracSource,
               form,
               assemble,
               assemble!,
               assemble_parallel!,
               test_space,
               mesh,
               domain,
               interval,
               gridspace,
               Rₕ,
               innerₕ,
               inner₊,
               inner₊ₓ,
               ∇ₕ,
               dirac,
               ndofs,
               locate_cell,
               points,
               Innerh,
               weights,
               VectorGridSpace,
               backend,
               Mₓ,
               πₕ

# `@allocated` forces the compile of the whole enclosing top-level thunk, so each
# measurement lives in a function of its own, taking the testset locals as arguments.
_bytes(f, args...) = @allocated f(args...)

@testset "Dirac Point Sources (#226)" begin
    @testset "1D point source (uniform, non-uniform)" begin
        # 1. On-grid point source (uniform grid)
        Ω_unif = mesh(domain(interval(0.0, 1.0)), 21, true)
        W_unif = gridspace(Ω_unif)
        pts_unif = points(Ω_unif)

        x_on = pts_unif[4] # exact grid vertex
        strength = 2.5
        l_on = form(W_unif, v -> innerₕ(dirac(x_on, strength), v))
        b_on = assemble(l_on)

        @test sum(b_on) ≈ strength
        @test b_on[4] ≈ strength
        @test count(!iszero, b_on) == 1

        # 2. Off-grid point source on non-uniform grid (seeded for determinism)
        Random.seed!(20260914)
        Ω_nonunif = mesh(domain(interval(0.0, 1.0)), 21, false)
        W_nonunif = gridspace(Ω_nonunif)
        pts_nonunif = points(Ω_nonunif)

        x_off = 0.347
        l_off = form(W_nonunif, v -> innerₕ(dirac(x_off, strength), v))
        b_off = assemble(l_off)

        i_cell = locate_cell(Ω_nonunif, x_off)
        x_lo, x_hi = pts_nonunif[i_cell], pts_nonunif[i_cell + 1]
        t = (x_off - x_lo) / (x_hi - x_lo)
        # the two weights are pinned by bilinear.jl's non-uniform source-stencil testset;
        # what stays here is that no other entry is touched
        @test count(>(1e-12), b_off) == 2

        # 3. Contraction against smooth grid function on non-uniform grid
        phi = x -> sin(2π * x[1]) + exp(x[1])
        phi_h = Rₕ(W_nonunif, phi)
        val = l_off(phi_h)
        val_expected = strength * ((1 - t) * phi((x_lo,)) + t * phi((x_hi,)))
        @test val ≈ val_expected
        @test val ≈ strength * phi((x_off,)) atol = 0.05

        # 4. In-place live coefficient update via Ref on non-uniform grid
        s_ref = Ref(1.0)
        l_ref = form(W_nonunif, v -> innerₕ(dirac(x_off, s_ref), v))
        b_buf = zeros(ndofs(W_nonunif))
        assemble!(b_buf, l_ref)
        @test sum(b_buf) ≈ 1.0

        s_ref[] = 4.2
        assemble!(b_buf, l_ref)
        @test sum(b_buf) ≈ 4.2

        # Zero allocation verification on replay
        allocs = _bytes(assemble!, b_buf, l_ref)
        @test allocs == 0
    end

    # On a non-uniform mesh.
    @testset "2D single and multiple sources" begin
        Random.seed!(20260914)
        Ωₕ = mesh(domain(interval(0.0, 1.0) × interval(0.0, 1.0)), (21, 21), (false, false))
        Wₕ = gridspace(Ωₕ)

        # 1. Single 2D point source on non-uniform mesh
        p0 = (0.35, 0.65)
        S = 3.0
        l_2d = form(Wₕ, v -> innerₕ(dirac(p0, S), v))
        b_2d = assemble(l_2d)

        @test sum(b_2d) ≈ S

        # Verify bilinear weights on 4 cell corners
        phi = x -> cos(π * x[1]) * sin(π * x[2])
        phi_h = Rₕ(Wₕ, phi)
        @test l_2d(phi_h) ≈ dot(b_2d, parent(phi_h))
        @test l_2d(phi_h) ≈ S * phi(p0) atol = 0.05

        # 2. Vector of multiple point sources
        pts = [(0.2, 0.3), (0.7, 0.8)]
        strengths = [1.5, 2.5]
        l_multi = form(Wₕ, v -> innerₕ(dirac(pts, strengths), v))
        b_multi = assemble(l_multi)

        @test sum(b_multi) ≈ sum(strengths)

        # Superposition equivalence
        l1 = form(Wₕ, v -> innerₕ(dirac(pts[1], strengths[1]), v))
        l2 = form(Wₕ, v -> innerₕ(dirac(pts[2], strengths[2]), v))
        @test b_multi ≈ assemble(l1) + assemble(l2)

        # A sum of sources in one inner product: no cell measure on the Dirac terms (#512)
        δa = dirac(pts[1], strengths[1])
        δb = dirac(pts[2], strengths[2])
        l_sum = form(Wₕ, v -> innerₕ(dirac(pts[1], strengths[1]) +
                                     dirac(pts[2], strengths[2]), v))
        b_sum = assemble(l_sum)
        @test sum(b_sum) ≈ sum(strengths)
        @test b_sum ≈ assemble(l1) + assemble(l2)

        fₕ = Rₕ(Wₕ, x -> 1 + x[1])
        @test assemble(form(Wₕ, v -> innerₕ(πₕ(fₕ) + δa, v))) ≈
              assemble(form(Wₕ, v -> innerₕ(πₕ(fₕ), v))) + assemble(l1)
        @test assemble(form(Wₕ, v -> innerₕ(fₕ * (δa + δb), v))) ≈
              assemble(form(Wₕ, v -> innerₕ(fₕ * δa, v) + innerₕ(fₕ * δb, v)))
        @test assemble(form(Wₕ, v -> innerₕ(δa - δb, v))) ≈ assemble(l1) - assemble(l2)

        # The split reads types alone, so `form` stays concrete
        δs = ntuple(i -> dirac((0.05i, 0.07i), 1.0i), 10)
        k_sub(W, a, b) = form(W, v -> innerₕ(a - b, v))
        k_fold(W, δs) = form(W, v -> innerₕ(foldl(+, δs), v))
        k_mix(W, f, a, b) = form(W, v -> innerₕ(πₕ(f) + a + πₕ(f) + b, v))
        @test isconcretetype(only(Base.return_types(k_sub, typeof.((Wₕ, δa, δb)))))
        @test isconcretetype(only(Base.return_types(k_fold, typeof.((Wₕ, δs)))))
        @test isconcretetype(only(Base.return_types(k_mix, typeof.((Wₕ, fₕ, δa, δb)))))
        @test sum(assemble(k_fold(Wₕ, δs))) ≈ sum(1.0:10.0)

        # A mixed sum under a wrapper would scale the Dirac term: rejected, not wrong
        @test_throws ArgumentError form(Wₕ, v -> innerₕ(Mₓ(πₕ(fₕ) + δa), v))
        @test_throws "dirac" form(Wₕ, v -> innerₕ(Mₓ(πₕ(fₕ) + δa), v))

        # Two scalar factors over a mixed sum still split per term; a grid-function factor
        # would weight the Dirac term, so it stays rejected
        bf = assemble(form(Wₕ, v -> innerₕ(πₕ(fₕ), v)))
        bδ = assemble(l1)
        @test assemble(form(Wₕ, v -> innerₕ(-(πₕ(fₕ) + δa) / 2, v))) ≈ -(bf + bδ) / 2
        @test assemble(form(Wₕ, v -> innerₕ(Ref(2.0) * (3.0 * (πₕ(fₕ) + δa)), v))) ≈
              6.0 * (bf + bδ)
        @test_throws ArgumentError form(Wₕ, v -> innerₕ(fₕ * (πₕ(fₕ) + δa), v))

        buf = similar(b_sum)
        assemble!(buf, l_sum)
        @test _bytes(assemble!, buf, l_sum) == 0
    end

    # 3D only: runs nightly (`slow`).
    WITH_3D_TESTS && @testset "3D Point Source (Non-Uniform)" begin
        Random.seed!(20260914)
        Ωₕ = mesh(
            domain(interval(0.0, 1.0) × interval(0.0, 1.0) × interval(0.0, 1.0)),
            (7, 7, 7),
            (false, false, false)
        )
        Wₕ = gridspace(Ωₕ)

        p0 = (0.25, 0.55, 0.75)
        S = 5.0
        l_3d = form(Wₕ, v -> innerₕ(dirac(p0, S), v))
        b_3d = assemble(l_3d)

        @test sum(b_3d) ≈ S
        phi = x -> x[1] + 2 * x[2] + 3 * x[3]
        phi_h = Rₕ(Wₕ, phi)
        # Multilinear interpolation of a linear function is exact on any grid
        @test l_3d(phi_h) ≈ S * phi(p0)
    end

    # Poisson problem with a Dirac delta source.
    @testset "Poisson: 1D Green function" begin
        # -u''(x) = S * δ(x - x0), u(0) = u(1) = 0
        # Exact solution is Green's function:
        # G(x, x0) = S * (1 - x0) * x  for x <= x0
        # G(x, x0) = S * x0 * (1 - x)  for x > x0
        Random.seed!(20260914)
        N = 51
        Ωₕ = mesh(domain(interval(0.0, 1.0)), N, false)
        Wₕ = gridspace(Ωₕ)
        pts_grid = points(Ωₕ)

        # Place source at exact node: index 21
        x0 = pts_grid[21]
        S = 2.0

        a = form(Wₕ, Wₕ, (u, v) -> inner₊(∇ₕ(u), ∇ₕ(v)))
        l = form(Wₕ, v -> innerₕ(dirac(x0, S), v))

        A, F = assemble(a, l; dirichlet = :boundary => x -> 0.0)
        u_num = A \ F

        u_exact = [x <= x0 ? S * (1 - x0) * x : S * x0 * (1 - x) for x in pts_grid]
        @test u_num ≈ u_exact atol = 1e-12
    end

    @testset "Time-dependent strength, semidiscretize" begin
        # A pulsed/moving source: strength read from a live `Ref`, refilled from `t` by
        # `update_coefficients!` before each assembly -- the same discipline
        # test/form/semidiscrete.jl exercises for a scalar coefficient, applied here to a
        # `dirac` strength so a moving or time-modulated point source works under
        # `semidiscretize`.
        Ωₕ = mesh(domain(interval(0.0, 1.0)), 21, false)
        Wₕ = gridspace(Ωₕ)
        n = ndofs(Wₕ)
        x0 = 0.5

        s_ref = Ref(0.0)
        a = form(Wₕ, Wₕ, (u, v) -> innerₕ(u, v))
        l = form(Wₕ, v -> innerₕ(dirac(x0, s_ref), v))

        strength_at(t) = 2.0 + sin(t)
        sd = semidiscretize(a, l; (update_coefficients!) = t -> (s_ref[] = strength_at(t)))

        du = zeros(n)
        sd(du, zeros(n), nothing, 0.7)
        @test sum(du) ≈ strength_at(0.7)

        du2 = zeros(n)
        sd(du2, zeros(n), nothing, 2.1)
        @test sum(du2) ≈ strength_at(2.1)
        @test !(du2 ≈ du)
    end

    @testset "Composite Space Routing (Non-Uniform)" begin
        Random.seed!(20260914)
        Ωₕ = mesh(domain(interval(0.0, 1.0)), 11, false)
        Wₕ = gridspace(Ωₕ)
        W_comp = Wₕ × Wₕ

        # Source placed in block 1 only
        x0 = 0.5
        S = 3.0
        l_comp = form(W_comp, v -> innerₕ(dirac(x0, S), v(1)))
        b_comp = assemble(l_comp)

        n1 = ndofs(Wₕ)
        b1 = b_comp[1:n1]
        b2 = b_comp[(n1 + 1):end]

        @test sum(b1) ≈ S
        @test all(iszero, b2)
    end

    # On a non-uniform mesh.
    @testset "inner₊ and directional inner with Dirac" begin
        Random.seed!(20260914)
        Ωₕ = mesh(domain(interval(0.0, 1.0)), 11, false)
        Wₕ = gridspace(Ωₕ)

        x0 = 0.35
        S = 2.0
        l_innerh = form(Wₕ, v -> innerₕ(dirac(x0, S), v))
        l_innerplusx = form(Wₕ, v -> inner₊ₓ(dirac(x0, S), v))

        b_h = assemble(l_innerh)
        b_plusx = assemble(l_innerplusx)

        @test b_h ≈ b_plusx
        @test sum(b_plusx) ≈ S

        # 2D directional inner product on non-uniform grid
        Ω2 = mesh(domain(interval(0.0, 1.0) × interval(0.0, 1.0)), (11, 11), (false, false))
        W2 = gridspace(Ω2)
        p0 = (0.25, 0.75)
        l_2d_h = form(W2, v -> innerₕ(dirac(p0, S), v))
        l_2d_plusx = form(W2, v -> inner₊ₓ(dirac(p0, S), v))
        @test assemble(l_2d_h) ≈ assemble(l_2d_plusx)
    end

    # The weight's type is the mesh's element type promoted with the strength's
    # A Float32 space with a Float32 strength gives a Float32 vector. A Float64
    # strength on a Float32 space still promotes, as `innerₕ(1.0, v)` does; an integer
    # strength, the default `1` included, takes the space's type (#634). The location
    # keeps Float64 precision.
    @testset "Weight eltype follows the space (#361)" begin
        Random.seed!(20260927)
        for D in (1, 2)
            Ω = domain(D == 1 ? interval(0.0f0, 1.0f0) : interval(0.0f0, 1.0f0) × interval(0.0f0, 1.0f0))
            n, unif = D == 1 ? (11, false) : ((11, 9), (false, false))
            W32 = gridspace(mesh(Ω, n, unif; backend = backend(Float32)))
            p1 = D == 1 ? 0.37f0 : (0.37f0, 0.61f0)
            pts = D == 1 ? [(0.2f0,), (0.55f0,)] : [(0.2f0, 0.3f0), (0.55f0, 0.7f0)]
            @testset "$(D)D" begin
                for (label, src, T) in (("Float32 strength", dirac(p1, 2.0f0), Float32),
                    ("points", dirac(pts, [1.5f0, -0.5f0]), Float32),
                    ("Int strength", dirac(p1, 2), Float32),
                    ("default strength", dirac(p1), Float32),
                    ("default points strength", dirac(pts), Float32),
                    ("Float64 strength", dirac(p1, 1.0), Float64),
                    ("Float64 points strength", dirac(pts, [1.5, -0.5]), Float64))
                    l = form(W32, v -> innerₕ(src, v))
                    b = @inferred assemble(l)
                    @test eltype(b) === T
                    total = src.strengths isa AbstractVector ? sum(src.strengths) : src.strengths
                    @test sum(b) ≈ total rtol = 1.0f-5
                    assemble!(b, l)
                    @test _bytes(assemble!, b, l) == 0
                end
                # Float32 weights round the Float64 ones, nothing more.
                b32 = assemble(form(W32, v -> innerₕ(dirac(p1, 2.0f0), v)))
                b64 = assemble(form(W32, v -> innerₕ(dirac(p1, 2.0), v)))
                @test b32 == Float32.(b64)
            end
        end
        # A Float64 space is unchanged: Float64 vector, and AD through the strength works.
        Ω64 = domain(interval(0.0, 1.0))
        W64 = gridspace(mesh(Ω64, 11, false))
        b64 = @inferred assemble(form(W64, v -> innerₕ(dirac(0.37), v)))
        @test eltype(b64) === Float64
        @test b64 == assemble(form(W64, v -> innerₕ(dirac(0.37, 1.0), v)))
        @test eltype(assemble(form(W64, v -> innerₕ(dirac(0.37, 2.0f0), v)))) === Float64
        for src in (s -> dirac(0.37, s), s -> dirac([(0.2,), (0.55,)], [s, 2s]))
            g = DI.derivative(s -> assemble(form(W64, v -> innerₕ(src(s), v))), AutoForwardDiff(), 2.0)
            @test g ≈ assemble(form(W64, v -> innerₕ(src(1.0), v))) rtol = 1e-12
        end
        # A strengths vector with an abstract eltype: each product keeps its own strength's
        # type, so a later `Dual` or a wider float is not narrowed to the first one's.
        pts2 = [(0.2,), (0.45,)]
        for strengths in (s -> [() -> 1.0, () -> s], s -> Any[1.0, s])  # Any: the abstract-eltype strengths vector is the input under test
            g = DI.derivative(s -> assemble(form(W64, v -> innerₕ(dirac(pts2, strengths(s)), v))), AutoForwardDiff(), 2.0)
            @test g ≈ assemble(form(W64, v -> innerₕ(dirac(pts2[2:2], 1.0), v))) rtol = 1e-12
        end
        # On a Float32 space, a Float64 strength after a Float32 one keeps Float64 precision.
        # The two points sit far apart, so the second's entries are its alone.
        W32 = gridspace(mesh(domain(interval(0.0f0, 1.0f0)), 11, false; backend = backend(Float32)))
        pts3 = [(0.05,), (0.9,)]
        alone = assemble(form(W32, v -> innerₕ(dirac(pts3[2:2], 0.1), v)))
        nz = findall(!iszero, alone)
        for strengths in ([() -> 1.0f0, () -> 0.1], Real[1.0f0, 0.1], [Ref(1.0f0), Ref(0.1)])
            mixed = assemble(form(W32, v -> innerₕ(dirac(pts3, strengths), v)))
            @test eltype(mixed) === Float64
            @test mixed[nz] == alone[nz]
        end
    end

    # The vector's type is folded from every strength, not read off one node's stencil
    # A plain term first: the flattened sum's stencil must not decide the type by its first
    # entry alone, or the Dirac's `Dual`, or its Float64 strength on a Float32 space, goes unseen. The points sit away from the grid's middle node.
    @testset "dirac: mixed strengths off-probe" begin
        for D in (1, 2)
            Ω = domain(D == 1 ? interval(0.0, 1.0) : interval(0.0, 1.0) × interval(0.0, 1.0))
            n, unif = D == 1 ? (11, false) : ((7, 9), (false, true))
            Wₕ = gridspace(mesh(Ω, n, unif))
            pts = D == 1 ? [(0.07,), (0.93,)] : [(0.07, 0.11), (0.93, 0.88)]
            src = s -> dirac(pts, [() -> 1.0, () -> s])
            l = s -> assemble(form(Wₕ, v -> innerₕ(1.0, v) + innerₕ(src(s), v)))
            alone = assemble(form(Wₕ, v -> innerₕ(dirac(pts[2:2], 1.0), v)))
            @test DI.derivative(l, AutoForwardDiff(), 2.0) ≈ alone rtol = 1e-12
            @test sum(DI.derivative(l, AutoForwardDiff(), 2.0)) ≈ 1.0 rtol = 1e-12

            Ω32 = domain(D == 1 ? interval(0.0f0, 1.0f0) : interval(0.0f0, 1.0f0) × interval(0.0f0, 1.0f0))
            W32 = gridspace(mesh(Ω32, n, unif; backend = backend(Float32)))
            for strengths in ([() -> 1.0f0, () -> 0.1], Real[1.0f0, 0.1], [Ref(1.0f0), Ref(0.1)])
                b = assemble(form(W32, v -> innerₕ(1.0f0, v) + innerₕ(dirac(pts, strengths), v)))
                @test eltype(b) === Float64
                @test sum(b) ≈ sum(assemble(form(W32, v -> innerₕ(1.0f0, v)))) + 1.1 rtol = 1e-6
            end
        end
    end

    # Tuples are the inferable spelling; a vector point normalises to the same tuple, and an
    # empty point or one whose length or kind disagrees with the first is a named error (#531)
    @testset "dirac: point spellings and checks (#531)" begin
        @test @inferred(dirac((0.3, 0.4), 2.0)) ===
              DiracSource{2, NTuple{2, Float64}, Float64}((0.3, 0.4), 2.0)
        many = @inferred dirac([(0.3, 0.4), (0.7, 0.2)], [1.0, -1.0])
        @test many isa DiracSource{2, Vector{NTuple{2, Float64}}, Vector{Float64}}
        @test many.points == [(0.3, 0.4), (0.7, 0.2)]
        @test dirac([0.2, 0.7]).points === (0.2, 0.7)

        Ω = domain(interval(0.0, 1.0) × interval(0.0, 1.0))
        Wₕ = gridspace(mesh(Ω, (6, 6), (false, true)))
        b_vec = assemble(form(Wₕ, v -> innerₕ(dirac([0.3, 0.4], 2.0), v)))
        b_tup = assemble(form(Wₕ, v -> innerₕ(dirac((0.3, 0.4), 2.0), v)))
        @test b_vec == b_tup
        @test count(!iszero, b_tup) > 1

        # an untyped list (a `Vector{Any}`) of tuples and vectors is a list of points; one of
        # reals only is one point, like a flat real vector
        mixed = dirac([(0.1, 0.2), [0.3, 0.4]])
        @test mixed isa DiracSource{2, Vector{NTuple{2, Float64}}, Vector{Int}}
        @test mixed.points == [(0.1, 0.2), (0.3, 0.4)]
        @test dirac(Any[0.2, 0.7]).points === (0.2, 0.7)

        for empty in (Float64[], (), [Float64[]])
            @test_throws ArgumentError dirac(empty)
            @test_throws "empty" dirac(empty)
        end
        @test_throws ArgumentError dirac(Any[])
        @test_throws "at least one point location" dirac(Any[])
        bad = ([[0.1, 0.2], [0.3, 0.4, 0.5]], [[0.1, 0.2, 0.3], [0.4, 0.5]], [(0.1, 0.2), (0.3, 0.4, 0.5)],
            [(0.1, 0.2), [0.3, 0.4, 0.5]], [(0.1, 0.2), 0.3], [0.1, [0.2, 0.3]])
        for pts in bad
            @test_throws ArgumentError dirac(pts)
            @test_throws "dirac point 2" dirac(pts)
        end
    end

    # A point load has no surface measure, so `inner_Γ` refuses a Dirac source however it is
    # written, on a face or off it, with or without markers; `innerₕ` is the spelling (#1199)
    @testset "dirac under inner_Γ is refused (#1199)" begin
        Ω = mesh(domain(interval(0.0, 1.0) × interval(0.0, 1.0)), (6, 7), (true, true))
        Bramble.change_points!(Ω, (range(0, 1; length = 6) .^ 1.25, range(0, 1; length = 7) .^ 1.5))
        Wₕ = gridspace(Ω)
        δ = dirac((0.0, 0.37), 2.0)
        @test sum(assemble(form(Wₕ, v -> innerₕ(δ, v)))) ≈ 2.0 rtol = 1e-12
        @test sum(assemble(form(Wₕ, v -> inner_Γ(x -> 1.0, v; markers = :xmin)))) ≈ 1.0 rtol = 1e-12
        cases = (v -> inner_Γ(δ, v; markers = :xmin), v -> inner_Γ(δ, v; markers = :xmax),
            v -> inner_Γ(dirac((0.5, 0.5), 2.0), v; markers = :boundary),
            v -> inner_Γ(3.0 * δ, v), v -> inner_Γ(δ + dirac((0.0, 0.8), 1.0), v; markers = :xmin),
            v -> inner_Γ(δ * η[1], v; markers = :xmin), v -> inner_Γ(dot((δ, 1.0), η), v; markers = :xmin),
            v -> inner_Γ(δ * η[1], v), v -> inner_Γ(dot((δ, 1.0), η), v), v -> inner_Γ(δ, ∂ₙ(v)))
        for f in cases
            @test_throws ArgumentError form(Wₕ, f)
            @test_throws "innerₕ(dirac(x0, s), v)" form(Wₕ, f)
        end
        # the facet weight of a normal derivative on the test side
        Gₕ = gridspace(Ω; ghosts = :xmin)
        @test !iszero(assemble(form(Gₕ, v -> inner_Γ(x -> 1.0, ∂ₙ(v); markers = :xmin))))
        @test_throws ArgumentError form(Gₕ, v -> inner_Γ(δ, ∂ₙ(v); markers = :xmin))
        @test_throws "innerₕ(dirac(x0, s), v)" form(Gₕ, v -> inner_Γ(δ, ∂ₙ(v); markers = :xmin))
        @test_throws ArgumentError form(Gₕ, v -> inner_Γ(δ, ∂ₙ(v)))
        @test_throws "innerₕ(dirac(x0, s), v)" form(Gₕ, v -> inner_Γ(δ, ∂ₙ(v)))
    end

    # A Dirac term skips the walk and adds each point at its cell's corners (#993). The
    # reference is the walk itself: every node's `local_stencil`, which asks all K points.
    @testset "dirac: scattered at its points (#993)" begin
        Random.seed!(993)
        Ωₕ = mesh(domain(interval(0.0, 1.0) × interval(0.0, 1.0)), (13, 11), (false, false))
        Wₕ = gridspace(Ωₕ)
        function walked(l, T = Float64)
            W = test_space(l)
            li = LinearIndices(Bramble.indices(mesh(W)))
            bound, mk = Bramble._bind_walk(l.ast, W)
            b = zeros(T, ndofs(W))
            for I in Bramble.indices(mesh(W))
                for (off, w) in Bramble.local_stencil(bound, W, I, mk, li[I])
                    b[li[I + CartesianIndex(off)]] += w
                end
            end
            return b
        end
        # two points in one cell, one on the boundary, one outside (extrapolated), and 200
        # more, so that many nodes sum several points
        pts = [(0.31, 0.47), (0.312, 0.471), (1.0, 0.25), (0.6, 1.07), (0.05, 0.93)]
        s = [1.0, -2.5, 0.75, 3.0, 0.1]
        apart = pts[[1, 3, 4, 5]]   # no two share a node
        many = vcat(pts, [(rand(), rand()) for _ in 1:200])
        sm = vcat(s, randn(200))
        δm = dirac(many, sm)
        fₕ = Rₕ(Wₕ, x -> 1 + x[1])
        α = Ref(0.3)
        # Where no node is shared, the walk's bits; where several points share one, the walk
        # sums them before scaling and adding, so only rounding may differ
        for (exact, f) in ((true, v -> innerₕ(dirac(pts[1], 1.5), v)),
            (true, v -> innerₕ(dirac(apart, s[[1, 3, 4, 5]]), v)),
            (true, v -> innerₕ(dirac(pts[3], Ref(2.25)), v)), (true, v -> innerₕ(dirac(pts[4], 0.5), v)),
            (true, v -> 2.0 * innerₕ(dirac(pts[1], 1.5), v)), (true, v -> 0.1 * innerₕ(dirac(apart, 1.0), v)),
            (false, v -> innerₕ(dirac(pts, s), v)), (false, v -> innerₕ(δm, v)),
            (false, v -> 0.1 * innerₕ(δm, v)), (false, v -> α * (0.7 * innerₕ(δm, v))),
            (false, v -> fₕ * innerₕ(δm, v)), (false, v -> innerₕ(0.1 * δm, v)),
            (false, v -> innerₕ(δm, 0.1 * v)))
            l = form(Wₕ, f)
            ref = walked(l)
            b0 = randn(ndofs(Wₕ))
            got = (assemble(l), assemble_parallel!(zeros(ndofs(Wₕ)), l),
                Bramble.assemble_add!(copy(b0), l) .- b0, (Bramble.assemble_add!(copy(b0), l, 0.3) .- b0) ./ 0.3)
            if exact
                @test got[1] == ref
                @test got[2] == ref
                @test Bramble.assemble_add!(copy(b0), l) == b0 .+ ref
            else
                @test all(g -> isapprox(g, ref; rtol = 1e-14), got)
            end
        end

        # Float64 strengths on a Float32 space
        Ω32 = mesh(domain(interval(0.0f0, 1.0f0) × interval(0.0f0, 1.0f0)), (13, 11), (false, false);
            backend = backend(Float32))
        W32 = gridspace(Ω32)
        l32 = form(W32, v -> innerₕ(δm, v))
        @test assemble(l32) ≈ walked(l32) rtol = 1e-14
        @test assemble!(zeros(Float32, ndofs(W32)), l32) ≈ Float32.(assemble(l32)) rtol = eps(Float32)

        # A strength thunk is read once per point per assembly, not once per node
        calls = Ref(0)
        thunk = () -> (calls[] += 1; 2.0)
        for (k, src) in ((1, dirac(pts[1], thunk)), (2, dirac(pts[1:2], [thunk, thunk])))
            l = form(Wₕ, v -> innerₕ(src, v))
            b = assemble(l)
            calls[] = 0
            assemble!(b, l)
            @test calls[] == k
            calls[] = 0
            assemble_parallel!(b, l)
            @test calls[] == k
        end
        # also under a scale over a sum, which the walk distributes
        δt = dirac(pts[1], thunk)
        bt = assemble(form(Wₕ, v -> innerₕ(δt, v)))
        bf = assemble(form(Wₕ, v -> innerₕ(fₕ, v)))
        for (c, f) in ((2.0, v -> 2.0 * (innerₕ(δt, v) + innerₕ(fₕ, v))),
            (-1, v -> -(innerₕ(δt, v) + innerₕ(fₕ, v))))
            l = form(Wₕ, f)
            b = assemble(l)
            calls[] = 0
            assemble!(b, l)
            @test calls[] == 1
            @test b ≈ c .* (bt .+ bf) rtol = 1e-14
        end
        # a grid function weighting either factor, and an untargeted term on a composite
        # space, which reaches both leaves
        δ3 = dirac(apart[1:3], [thunk, thunk, thunk])
        for f in (v -> innerₕ(fₕ * δ3, v), v -> innerₕ(δ3, fₕ * v), v -> fₕ * innerₕ(δ3, v))
            l = form(Wₕ, f)
            b = assemble(l)
            calls[] = 0
            assemble!(b, l)
            @test calls[] == 3
            @test b == walked(l)
        end
        lc2 = form(Wₕ × Wₕ, v -> innerₕ(δ3, v))
        bc2 = assemble(lc2)
        calls[] = 0
        assemble!(bc2, lc2)
        @test calls[] == 3
        b1 = assemble(form(Wₕ, v -> innerₕ(δ3, v)))
        @test bc2 == vcat(b1, b1)

        # A form of Dirac terms alone still refuses a space whose mesh has moved
        Ω1 = mesh(domain(interval(0.0, 1.0)), 8, false)
        l1 = form(gridspace(Ω1), v -> innerₕ(dirac(0.33, 1.0), v))
        Bramble.set_points!(Ω1, [0.0, 0.05, 0.2, 0.3, 0.55, 0.6, 0.85, 1.0])
        Ω2 = mesh(domain(interval(0.0, 1.0) × interval(0.0, 1.0)), (6, 7), (true, true))
        l2 = form(gridspace(Ω2), v -> innerₕ(dirac(pts, s), v))
        Bramble.change_points!(Ω2, (range(0, 1; length = 6) .^ 1.25, range(0, 1; length = 7) .^ 1.5))
        for l in (l1, l2)
            @test_throws ArgumentError assemble(l)
            @test_throws "no longer exists" assemble(l)
            @test_throws "no longer exists" assemble_parallel!(zeros(ndofs(test_space(l))), l)
        end

        # Beside a walked term only the order of the additions changes
        lm = form(Wₕ, v -> innerₕ(fₕ, v) + innerₕ(dirac(pts, s), v))
        parts = assemble(form(Wₕ, v -> innerₕ(fₕ, v))) .+ assemble(form(Wₕ, v -> innerₕ(dirac(pts, s), v)))
        @test assemble(lm) ≈ parts rtol = 1e-14
        @test assemble_parallel!(zeros(ndofs(Wₕ)), lm) ≈ parts rtol = 1e-14
        b = assemble(lm)
        @test _bytes(assemble!, b, lm) == 0
        @test lm(fₕ) ≈ dot(parts, parent(fₕ)) rtol = 1e-14

        # A composite space adds the points to their component's block alone
        lc = form(Wₕ × Wₕ, v -> innerₕ(dirac(pts, s), v(2)))
        bc = assemble(lc)
        n = ndofs(Wₕ)
        @test all(iszero, bc[1:n])
        @test bc[(n + 1):end] == assemble(form(Wₕ, v -> innerₕ(dirac(pts, s), v)))
    end
end

end # module
