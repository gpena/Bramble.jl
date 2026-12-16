module FormNormalTests

using Test
using Bramble
using Bramble: normal_vector
using LinearAlgebra: dot, mul!
using ..TestUtils: @test_allocs, WITH_SLOW_TESTS, WITH_3D_TESTS, TEST_DIMS, _Const, _x1, _x2

# The outward normal, as a discrete grid function and as a symbol inside a form.
#
# Every assertion here is against an analytically known flux -- an edge length, a sign, the
# divergence theorem -- rather than against a second call to the same code. The sign
# convention is what most of it is about: a normal term that is right up to sign integrates
# to zero over a closed boundary and looks plausible until someone solves a Neumann problem
# with it.

@testset "The outward normal" begin
    Ω = domain(interval(0.0, 1.0) × interval(0.0, 1.0))

    @testset "normal_vector: grid-space face sample" begin
        Ωₕ = mesh(Ω, (9, 8), (true, true))
        Wₕ = gridspace(Ωₕ)

        for (marker, ν) in (
            (:xmin, (-1.0, 0.0)), (:xmax, (1.0, 0.0)),
            (:ymin, (0.0, -1.0)), (:ymax, (0.0, 1.0))
        )
            nₕ = normal_vector(Wₕ, marker)
            @test normal_vector(Ωₕ, marker) == ν
            # the face carries the constant vector and nothing else does, so each component
            # sums to its value times the number of points on the face
            npts = marker in (:xmin, :xmax) ? 8 : 9
            @test sum(parent(nₕ[1])) ≈ ν[1] * npts
            @test sum(parent(nₕ[2])) ≈ ν[2] * npts
            @test count(!iszero, parent(nₕ[1])) == (iszero(ν[1]) ? 0 : npts)
        end

        # a legacy alias names the same face as its canonical spelling
        @test parent(normal_vector(Wₕ, :bottom)[2]) == parent(normal_vector(Wₕ, :ymin)[2])
    end

    @testset "dot(F, η) carries the outward sign" begin
        Ωₕ = mesh(Ω, (9, 8), (true, true))
        Wₕ = gridspace(Ωₕ)
        # F = (1, 0), so the flux is +1 through the x-max face, -1 through the x-min face, and 0
        # through the two y faces, each times the length of the edge, which is 1 here
        F = (_Const(1.0), _Const(0.0))
        ones_ = Rₕ(Wₕ, _Const(1.0))
        flux(markers) = dot(
            assemble(form(Wₕ, v -> inner_Γ(dot(F, η), v; markers = markers))), parent(ones_)
        )

        @test flux((:xmax,)) ≈ 1.0
        @test flux((:xmin,)) ≈ -1.0
        @test flux((:ymin,)) ≈ 0.0 atol=1e-14
        @test flux((:ymax,)) ≈ 0.0 atol=1e-14
        # the two opposite faces cancel, which is the sign convention stated as an identity
        @test flux((:xmin, :xmax)) ≈ 0.0 atol=1e-12
    end

    @testset "The divergence theorem for a known flux" begin
        # ∮ F·η ds = ∫ div F dx. With F = (x, y) that is 2·area = 2 on the unit square, and
        # the lumped weights make it exact rather than convergent: F is linear on each face
        # and the trapezoidal weight integrates a linear function exactly.
        F = (_x1, _x2)
        for n_pts in ((9, 8), (17, 21), (33, 12))
            Wₕ = gridspace(mesh(Ω, n_pts, (true, true)))
            ones_ = Rₕ(Wₕ, _Const(1.0))
            l = form(Wₕ, v -> inner_Γ(dot(F, η), v; markers = (:boundary,)))
            @test dot(assemble(l), parent(ones_)) ≈ 2.0
        end

        # and on a non-uniform mesh, where a weight that silently assumed uniform spacing
        # would show up
        Wₕ = gridspace(mesh(Ω, (13, 11), (false, false)))
        ones_ = Rₕ(Wₕ, _Const(1.0))
        l = form(Wₕ, v -> inner_Γ(dot(F, η), v; markers = (:boundary,)))
        @test dot(assemble(l), parent(ones_)) ≈ 2.0
    end

    @testset "dot(F, η) with a known field" begin
        Wₕ = gridspace(mesh(Ω, (9, 8), (true, true)))
        ones_ = Rₕ(Wₕ, _Const(1.0))

        # F = (x, 0): F·η is +x on :xmax, so the integral over that edge is 1
        F = (_x1, _Const(0.0))
        l = form(Wₕ, v -> inner_Γ(dot(F, η), v; markers = (:xmax,)))
        @test dot(assemble(l), parent(ones_)) ≈ 1.0
        # and -x on :xmin, where x = 0
        @test dot(assemble(form(Wₕ, v -> inner_Γ(dot(F, η), v; markers = (:xmin,)))),
            parent(ones_)) ≈ 0.0 atol=1e-14

        # grid functions work the same way, and `dot(η, F)` is the same term
        Fₕ = (Rₕ(Wₕ, _x1), Rₕ(Wₕ, _Const(0.0)))
        @test dot(assemble(form(Wₕ, v -> inner_Γ(dot(Fₕ, η), v; markers = (:xmax,)))),
            parent(ones_)) ≈ 1.0
        @test assemble(form(Wₕ, v -> inner_Γ(dot(η, F), v; markers = (:xmax,)))) ≈
              assemble(l)
    end

    # Only the facet slice is set, 1D to 3D, on non-uniform meshes.
    @testset "normal: facet slice only (#333)" begin
        # Independent reference: the face is found from the geometric normal alone.
        function reference(Ωₕ, marker, D)
            ν = normal_vector(Ωₕ, marker)
            np = npoints(Ωₕ, Tuple)
            axis = findfirst(!iszero, ν)
            side = ν[axis] < 0 ? 1 : np[axis]
            out = ntuple(_ -> zeros(prod(np)), D)
            for (k, I) in enumerate(CartesianIndices(np))
                I[axis] == side || continue
                for d in 1:D
                    out[d][k] = ν[d]
                end
            end
            return out
        end
        cases = (
            (domain(interval(0.0, 1.0)), 9, false, (:xmin, :xmax, :left, :right)),
            (domain(interval(0.0, 1.0) × interval(0.0, 2.0)), (7, 6), (false, false),
                (:xmin, :xmax, :ymin, :ymax, :left, :right, :bottom, :top)),
            (WITH_3D_TESTS ?
             ((domain(interval(0.0, 1.0) × interval(0.0, 1.0) × interval(0.0, 3.0)),
                (5, 6, 4), (false, false, false),
                (:xmin, :xmax, :ymin, :ymax, :zmin, :zmax,
                    :back, :front, :left, :right, :bottom, :top)),) :
             ())...
        )
        for (D, (S, sz, unif, labels)) in enumerate(cases)
            Ωₕ = mesh(S, sz, unif)
            Wₕ = gridspace(Ωₕ)
            for m in labels
                nₕ = normal_vector(Wₕ, m)
                ref = reference(Ωₕ, m, D)
                @test all(parent(nₕ[d]) == ref[d] for d in 1:D)
            end
        end
    end

    # Components of η inside inner_Γ, 2D and 3D, on non-uniform meshes.
    @testset "normal: η components in inner_Γ (#341)" begin
        # Independent reference: g is affine, so the lumped face weights integrate it exactly,
        # and its integral over a face is the face's area times g at the face's centroid.
        # The component η[d] is ±1 on the two faces normal to axis d and 0 on the others.
        labels = ((:xmin, :xmax), (:ymin, :ymax), (:zmin, :zmax))
        function face_flux(L, axis, side, d, g)
            axis == d || return 0.0
            area = prod(L[e] for e in eachindex(L) if e != axis)
            c = ntuple(e -> e == axis ? (side == 1 ? 0.0 : L[e]) : L[e] / 2, length(L))
            return (side == 1 ? -1.0 : 1.0) * area * g(c)
        end
        cases = (
            (domain(interval(0.0, 1.0) × interval(0.0, 2.0)), (1.0, 2.0), (9, 7)),
            (WITH_3D_TESTS ?
             ((domain(interval(0.0, 1.0) × interval(0.0, 2.0) × interval(0.0, 3.0)),
                (1.0, 2.0, 3.0), (5, 6, 4)),) :
             ())...
        )
        for (S, L, sz) in cases
            D = length(L)
            Wₕ = gridspace(mesh(S, sz, ntuple(_ -> false, D)))
            ones_ = parent(Rₕ(Wₕ, _Const(1.0)))
            g = x -> 1.0 + x[1] + 2x[2] + (D == 3 ? 3x[3] : 0.0)
            gₕ = parent(Rₕ(Wₕ, g))
            lin(h, m) = assemble(form(Wₕ, v -> inner_Γ(h, v; markers = m)))
            bil(h, m) = assemble(form(Wₕ, Wₕ, (u, v) -> inner_Γ(h(u), v; markers = m)))

            # destructuring, integer and symbol indexing name the same singletons
            comps = Tuple(η)[1:D]
            @test length(η) == 3
            @test comps === ntuple(d -> η[d], D)
            @test η[:x] === η[1] && η[:y] === η[2] && η[:z] === η[3]
            @test η[end] === η[3] && η[begin] === η[1] && η[Int32(2)] === η[2]
            @test Base.issingletontype(typeof(η[1]))

            for axis in 1:D, side in 1:2, d in 1:D
                m = (labels[axis][side],)
                ref = face_flux(L, axis, side, d, g)
                c = comps[d]
                # a coefficient function, from either side
                @test dot(lin(g * c, m), ones_) ≈ ref atol=1e-12
                @test lin(c * g, m) == lin(g * c, m)
                # a grid function
                @test dot(lin(Rₕ(Wₕ, g) * c, m), ones_) ≈ ref atol=1e-12
                # a trial function, from either side: ones' A gₕ is the same surface integral
                A = bil(u -> u * c, m)
                @test dot(ones_, A * gₕ) ≈ ref atol=1e-12
                @test bil(u -> c * u, m) == A
                # an AST expression: a scaled trial function
                @test bil(u -> (2.0 * u) * c, m) ≈ 2.0 * A
            end

            # Σ_d F_d η[d] == dot(F, η), for a field that is not affine
            F = ntuple(d -> (x -> sin(d + x[1]) * x[2] + d * x[end]^2), D)
            m = (:boundary,)
            @test sum(lin(F[d] * comps[d], m) for d in 1:D) ≈ lin(dot(F, η), m)
            @test sum(bil(u -> u * comps[d], m) for d in 1:D) ≈
                  bil(u -> dot(ntuple(_ -> u, D), η), m)

            # the same sum written as one linear combination inside inner_Γ
            combo = foldl(+, ntuple(d -> F[d] * comps[d], D))
            @test lin(combo, m) ≈ lin(dot(F, η), m)
            @test bil(u -> foldl(+, ntuple(d -> (d * u) * comps[d], D)), m) ≈
                  bil(u -> dot(ntuple(d -> d * u, D), η), m)
            # scalar multiples, negation and differences of component terms
            @test lin(2 * (F[1] * comps[1]), m) ≈ 2 * lin(F[1] * comps[1], m)
            @test lin((F[1] * comps[1]) * 0.5, m) ≈ 0.5 * lin(F[1] * comps[1], m)
            @test lin(3.0 * combo, m) ≈ 3.0 * lin(dot(F, η), m)
            @test lin(-combo, m) ≈ -lin(dot(F, η), m)
            @test bil(u -> -(u * comps[D]), m) ≈ -bil(u -> u * comps[D], m)
            @test lin(F[1] * comps[1] - F[2] * comps[2], m) ≈
                  lin(F[1] * comps[1], m) - lin(F[2] * comps[2], m)
            # a bare component is the component times one, alone or in a sum
            for d in 1:D
                @test dot(lin(comps[d], (labels[d][2],)), ones_) ≈
                      face_flux(L, d, 2, d, _Const(1.0)) atol=1e-12
            end
            @test lin(comps[1] + g * comps[2], m) ≈ lin(1.0 * comps[1], m) + lin(g * comps[2], m)
        end
    end

    @testset "normal: in-place refill, zero allocs" begin
        Wₕ = gridspace(mesh(Ω, (9, 8), (false, false)))
        ηₓ, ηᵧ = η
        a = form(Wₕ, Wₕ,
            (u, v) -> inner₊(∇ₕ(u), ∇ₕ(v)) +
                      inner_Γ(u * ηₓ - 2.0u * ηᵧ + Ref(0.5) * (u * ηₓ), v;
                markers = (:xmax, :ymin)))
        A = assemble(a)
        B = copy(A)
        assemble!(B, a)
        @test A ≈ B
        @test_allocs assemble!(B, a)
        second(V) = V[2]
        @test only(Base.return_types(second, (typeof(η),))) === typeof(ηᵧ)
    end

    @testset "Component scales keep the element type" begin
        # An integer scale, a negation and a difference promote against the space's element
        # type, as `A - B` does, and never widen a Float32 form to Float64.
        # `unit` runs the full term sweep in Float64 per dimension and one Float32 lin and bil
        # per dimension; `slow` runs the whole cross product.
        @testset "$T, $(D)D" for T in (Float32, Float64), D in filter(≥(2), TEST_DIMS)

            full = WITH_SLOW_TESTS || T === Float64

            S = D == 2 ? domain(interval(zero(T), one(T)) × interval(zero(T), T(2))) :
                domain(interval(zero(T), one(T)) × interval(zero(T), T(2)) ×
                       interval(zero(T), T(3)))
            Wₕ = gridspace(mesh(S, D == 2 ? (7, 6) : (5, 6, 4), ntuple(_ -> false, D)))
            ηₓ, ηᵧ = η
            g = x -> one(T) + x[1]
            m = (:boundary,)
            lin(t) = assemble(form(Wₕ, v -> inner_Γ(t, v; markers = m)))
            bil(h) = assemble(form(Wₕ, Wₕ, (u, v) -> inner_Γ(h(u), v; markers = m)))
            if !full
                # one Float32 lin and bil per dimension: a scaled product and a difference
                @test eltype(lin(2 * (g * ηₓ))) === T
                @test eltype(bil(u -> u * ηₓ - u * ηᵧ)) === T
                continue
            end
            for t in (2 * (g * ηₓ), (g * ηₓ) * 2, -(g * ηₓ), g * ηₓ - g * ηᵧ, -ηₓ, ηₓ,
                Ref(T(2)) * (g * ηₓ), Ref(T(2)) * ηₓ, dot((g, g, g)[1:D], η) + g * ηₓ)
                @test eltype(lin(t)) === T
            end
            @test eltype(bil(u -> u * ηₓ - u * ηᵧ)) === T
            @test eltype(bil(u -> -(u * ηₓ))) === T
            @test eltype(bil(u -> 2 * ηₓ * u)) === T
            @test eltype(bil(u -> dot(ntuple(_ -> u, D), η) - u * ηᵧ)) === T
            # and the values are the scaled ones
            @test lin(2 * (g * ηₓ)) ≈ 2 .* lin(g * ηₓ)
            @test lin(-(g * ηₓ)) ≈ -lin(g * ηₓ)
            @test bil(u -> u * ηₓ - u * ηᵧ) ≈ bil(u -> u * ηₓ) - bil(u -> u * ηᵧ)
        end
    end

    # Component terms times the unknown, Ref scales, and dot(F, η) inside a sum.
    @testset "normal: component terms in a sum" begin
        Wₕ = gridspace(mesh(Ω, (9, 7), (false, false)))
        ηₓ, ηᵧ = η
        f = x -> x[1]^2 + 0.5x[2]
        h = x -> sin(x[1]) * x[2]
        m = (:boundary,)
        lin(t) = assemble(form(Wₕ, v -> inner_Γ(t, v; markers = m)))
        bil(t) = assemble(form(Wₕ, Wₕ, (u, v) -> inner_Γ(t(u), v; markers = m)))

        # a scaled component times the unknown, from either side: the unknown joins the factor
        A = bil(u -> u * ηₓ)
        @test bil(u -> 2.0 * ηₓ * u) ≈ 2 .* A
        @test bil(u -> u * (2.0 * ηₓ)) ≈ 2 .* A
        @test bil(u -> (2.0 * ηₓ + 3.0 * ηᵧ) * u) ≈ 2 .* A .+ 3 .* bil(u -> u * ηᵧ)
        @test bil(u -> u * (2.0 * ηₓ + 3.0 * ηᵧ)) ≈ 2 .* A .+ 3 .* bil(u -> u * ηᵧ)
        # a grid-function factor, in the thunk form a `Function` times an unknown takes
        gvec = parent(Rₕ(Wₕ, f))
        @test bil(u -> ((() -> gvec) * ηₓ) * u) ≈ bil(u -> ((() -> gvec) * u) * ηₓ)

        # a `Ref` scale, the runtime-scalar idiom, on a product, a bare component and a sum
        @test lin(Ref(2.0) * (f * ηₓ)) ≈ 2 .* lin(f * ηₓ)
        @test lin((f * ηₓ) * Ref(2.0)) ≈ 2 .* lin(f * ηₓ)
        @test lin(Ref(2.0) * ηₓ) ≈ 2 .* lin(ηₓ)
        @test lin(ηₓ * Ref(2.0)) ≈ 2 .* lin(ηₓ)
        @test lin(Ref(2.0) * (f * ηₓ + h * ηᵧ)) ≈ 2 .* lin(dot((f, h), η))
        @test lin((f * ηₓ + h * ηᵧ) * 2.0) ≈ 2 .* lin(dot((f, h), η))
        @test bil(u -> Ref(2.0) * (u * ηᵧ)) ≈ 2 .* bil(u -> u * ηᵧ)

        # `dot(F, η)` joins a sum of components, on either side and in a difference
        @test lin(dot((f, h), η) + f * ηₓ) ≈ lin(dot((x -> 2 * f(x), h), η))
        @test lin(f * ηₓ + dot((f, h), η)) ≈ lin(dot((x -> 2 * f(x), h), η))
        @test lin(dot((f, h), η) - h * ηᵧ) ≈ lin(f * ηₓ)
        @test lin(dot((f, h), η) + dot((h, f), η)) ≈ lin(dot((x -> f(x) + h(x), x -> h(x) + f(x)), η))
        @test bil(u -> dot((u, u), η) + u * ηₓ) ≈ 2 .* A .+ bil(u -> u * ηᵧ)

        # each directional term renders with its axis subscript, as `inner₊ₓ` does
        @test Bramble.expression(form(Wₕ, Wₕ, (u, v) -> inner_Γ(u * ηₓ + u * ηᵧ, v; markers = m))) ==
              "inner_Γₓ(u, v) + inner_Γᵧ(u, v)"
    end

    # A label is read from its definition at `form`, as for `inner_Γ(g, v)` (#660). The
    # lumped face weight integrates g = 1 + x + 2y exactly: 1.5 on y = 0, 2 on x = 0, and
    # the outward normal there is -1.
    @testset "normal: labels read as defined" begin
        S = interval(0.0, 1.0) × interval(0.0, 1.0)
        mk(lab...; unif = (false, false)) = gridspace(mesh(
            domain(S, lab..., :boundary => boundary_symbols(S)), (11, 9), unif))
        ηₓ, ηᵧ = η
        g = x -> 1 + x[1] + 2x[2]
        lin(W, t, m) = assemble(form(W, v -> inner_Γ(t, v; markers = m)))
        bil(W, t, m) = assemble(form(W, W, (u, v) -> inner_Γ(t(u), v; markers = m)))

        W = mk(:left => :ymin)
        @test lin(W, g * ηᵧ, :left) == lin(W, g * ηᵧ, :ymin)
        @test sum(lin(W, g * ηᵧ, :left)) ≈ -1.5
        @test iszero(lin(W, g * ηₓ, :left))
        @test lin(W, dot((g, g), η), :left) == lin(W, dot((g, g), η), :ymin)
        @test bil(W, u -> u * ηᵧ, :left) == bil(W, u -> u * ηᵧ, :ymin)
        Wi = mk(:inflow => :xmin)
        @test lin(Wi, g * ηₓ, :inflow) == lin(Wi, g * ηₓ, :xmin)
        @test sum(lin(Wi, g * ηₓ, :inflow)) ≈ -2.0
        # a marker that is not whole faces is refused at `form`, as the numeric path does; x is
        # uniform so the bottom half always holds interior points (random x can leave it empty)
        Wc = mk(:c => x -> x[1] == 0 || (x[2] == 0 && x[1] <= 0.5); unif = (true, false))
        @test_throws "whole boundary faces" lin(Wc, g * ηₓ, :c)
    end

    # `normal_vector` reads a label as `inner_Γ` does: a marker by its points, anything else
    # as a face name. It read every label as a face name, so under `:left => :ymin` it gave
    # the xmin normal for the face `inner_Γ` integrates as ymin (gpena/Bramble.jl#669).
    @testset "normal_vector reads labels as inner_Γ" begin
        S = interval(0.0, 1.0) × interval(0.0, 1.0)
        mk(lab...) = gridspace(mesh(domain(S, lab..., :boundary => boundary_symbols(S)),
            (11, 9), (false, false)))
        same(n1, n2) = all(parent(n1[d]) == parent(n2[d]) for d in 1:2)
        surface(W, m) = findall(!iszero,
            assemble(form(W, v -> inner_Γ(_Const(1.0), v; markers = m))))

        W = mk(:left => :ymin)
        nl = normal_vector(W, :left)
        @test same(nl, normal_vector(W, :ymin))
        @test iszero(parent(nl[1]))
        @test sum(parent(nl[2])) == -11
        @test findall(!iszero, parent(nl[2])) == surface(W, :left)
        # the face name keeps its own face
        @test sum(parent(normal_vector(W, :xmin)[1])) == -9

        # a user label on one whole face, and an open face, sample that face's normal
        Wi = mk(:inflow => :xmax)
        @test same(normal_vector(Wi, :inflow), normal_vector(Wi, :xmax))
        @test findall(!iszero, parent(normal_vector(Wi, :inflow)[1])) == surface(Wi, :inflow)
        Wo = mk(:o => x -> x[1] == 1 && 0 < x[2] < 1)
        @test same(normal_vector(Wo, :o), normal_vector(Wo, :xmax))

        # no single normal: several faces, or part of one
        @test_throws ArgumentError normal_vector(W, :boundary)
        @test_throws "covers 4 boundary faces" normal_vector(W, :boundary)
        # Uniform in y: on a random non-uniform mesh every interior y can fall below 0.5
        # (about 1 seed in 100), and `:c` then covers the whole face.
        Wc = gridspace(mesh(
            domain(S, :c => x -> x[1] == 0 && x[2] <= 0.5, :boundary => boundary_symbols(S)),
            (11, 9), (false, true)))
        @test_throws ArgumentError normal_vector(Wc, :c)
        @test_throws "normal_vector: the markers :c do not consist of whole boundary faces" normal_vector(
            Wc, :c)

        # 3D: the face a marker selects is mapped to its own name on the third axis too
        if WITH_3D_TESTS
            I = interval(0.0, 1.0)
            W3 = gridspace(mesh(domain(I × I × I, :front => :zmax, :up => :ymax),
                (4, 5, 6), (false, false, false)))
            same3(n1, n2) = all(parent(n1[d]) == parent(n2[d]) for d in 1:3)
            @test same3(normal_vector(W3, :front), normal_vector(W3, :zmax))
            @test sum(parent(normal_vector(W3, :front)[3])) == 4 * 5
            @test same3(normal_vector(W3, :up), normal_vector(W3, :ymax))
            @test findall(!iszero, parent(normal_vector(W3, :front)[3])) ==
                  surface(W3, :front)
        end
    end

    # An empty label set is refused when the term is built; an unknown label at `form`.
    @testset "Refusals" begin
        Wₕ = gridspace(mesh(Ω, (7, 7), (true, true)))
        v = Bramble.TestFunction{2}()
        F = (_Const(1.0), _Const(0.0))
        @test_throws ArgumentError form(Wₕ, w -> inner_Γ(dot(F, η), w; markers = (:inlet,)))
        @test_throws ArgumentError form(Wₕ, w -> inner_Γ(F[1] * η[1], w; markers = :inlet))
        @test_throws ArgumentError inner_Γ(dot(F, η), v)
        @test_throws ArgumentError normal_vector(Wₕ, :inlet)
        # a component of η is refused outside inner_Γ, by name, and past the form's dimension
        f = _Const(1.0)
        ηₓ = η[1]
        @test_throws ArgumentError innerₕ(f * ηₓ, v)
        @test_throws ArgumentError innerₕ(v, f * ηₓ)
        @test_throws ArgumentError inner₊(f * ηₓ, v)
        @test_throws ArgumentError inner_Γ(f * η[3], v; markers = (:boundary,))
        @test_throws ArgumentError inner_Γ(f * ηₓ, v)
        @test_throws BoundsError η[4]
        @test_throws BoundsError η[0]
        # products of two components, on either side and inside inner_Γ
        ηᵧ = η[2]
        @test_throws ArgumentError ηₓ * ηᵧ
        @test_throws ArgumentError f * ηₓ * ηᵧ
        @test_throws ArgumentError (f * ηₓ) * (f * ηᵧ)
        @test_throws ArgumentError inner_Γ(f * ηₓ, f * ηᵧ; markers = (:boundary,))
        # a bare component, or a sum of them, outside inner_Γ
        @test_throws ArgumentError innerₕ(ηₓ, v)
        @test_throws ArgumentError innerₕ(f * ηₓ, f * ηᵧ)
        @test_throws ArgumentError inner₊(v, f * ηₓ + f * ηᵧ)
        @test_throws ArgumentError f * ηₓ + v
        @test_throws ArgumentError v - f * ηₓ
        # the component belongs with the flux, on the left
        @test_throws ArgumentError inner_Γ(v, f * ηₓ; markers = (:boundary,))
        # the dimension message names one component in 1D, not "1 components"
        v1 = Bramble.TestFunction{1}()
        msg = try
            inner_Γ(f * ηᵧ, v1; markers = (:boundary,))
            ""
        catch e
            sprint(showerror, e)
        end
        @test occursin("has 1 component here", msg)
        # η reads a direction name as the operator tuples do, with the same message
        @test_throws "the stencil direction must be :x, :y or :z, got :w" η[:w]
        @test_throws "the stencil direction must be :x, :y or :z, got :w" Bramble.∇ₕ[:w]
        # a term naming no component, on leaves that read :left as different faces
        S = interval(0.0, 1.0) × interval(0.0, 1.0)
        bnd = :boundary => boundary_symbols(S)
        W1 = gridspace(mesh(domain(S, :left => :ymin, bnd), (7, 6), (false, false)))
        W2 = gridspace(mesh(domain(S, bnd), (6, 8), (false, false)))
        flux = v -> inner_Γ(dot(F, η), v; markers = :left)
        @test_throws ArgumentError form(W2 × W1, flux)
        @test_throws "leaves 1 and 2, whose meshes read the markers :left as different faces" form(
            W2 × W1, flux)
    end

    # `dot(F, η)` with a `Function` and a grid-function `LazyOp` entry: built as
    # `ntuple(d -> ..., Val(D))` each direction was a runtime `Int`, and both the held sum and
    # `inner_Γ`'s expansion inferred a `Union` (gpena/Bramble.jl#973). `D₋ₓ` of the unknown
    # in place of `D₋ₓ(fₕ)` inferred concretely even then, so the entry must carry data.
    @testset "dot(F, η) infers concretely, $(D)D" for D in filter(≥(2), TEST_DIMS)
        S = foldl(×, ntuple(_ -> interval(0.0, 1.0), D))
        Wₕ = gridspace(mesh(domain(S), ntuple(_ -> 5, D), ntuple(_ -> false, D)))
        fₕ = Rₕ(Wₕ, x -> 1 + x[1] * x[2])
        F = D == 2 ? (_x1, Bramble.D₋ₓ(fₕ)) : (_x1, Bramble.D₋ₓ(fₕ), _x2)
        c = dot(F, η)
        @test isconcretetype(only(Base.return_types(Bramble._as_normal_sum, (typeof(c),))))
        v = Bramble.TestFunction{D}()
        mask = Bramble._label_set((:boundary,))
        sig = (typeof(Bramble._as_normal_sum(c)), typeof(v), Val{mask}, Val{D})
        @test isconcretetype(only(Base.return_types(Bramble._expand_normal, sig)))
    end

    # `dot(F, η)` builds the very term its written-out sum `Σ_d F[d] * η[d]` does, on a
    # non-uniform mesh, whatever mix of functions, grid functions and trial functions `F`
    # holds: one expansion serves both spellings.
    @testset "dot(F, η) is its written-out sum" begin
        Ωₕ = mesh(Ω, (9, 11), (false, false))
        g(n, a) = range(0.0, 1.0; length = n) .^ a
        Bramble.change_points!(Ωₕ, (g(9, 1.4), g(11, 1.6)))
        Wₕ = gridspace(Ωₕ)
        u, v = Bramble.trial_function(Wₕ), Bramble.test_function(Wₕ)
        fₕ = Rₕ(Wₕ, x -> 1 + x[1] * x[2])
        for F in ((_x1, _x2), (_x1, Bramble.D₋ₓ(fₕ)), (u, 2.0 * Bramble.D₋ᵧ(u)))
            a = inner_Γ(dot(F, η), v; markers = (:xmax, :ymin))
            b = inner_Γ(F[1] * η[1] + F[2] * η[2], v; markers = (:xmax, :ymin))
            @test typeof(a) === typeof(b)
        end
        F = (_x1, Bramble.D₋ₓ(fₕ))
        l(t) = assemble(form(Wₕ, w -> inner_Γ(t, w; markers = :boundary)))
        @test l(dot(F, η)) == l(F[1] * η[1] + F[2] * η[2])
    end

    # The labels are a set, for the normal expansion and the facet weight as for
    # `InnerGamma`: their order and repeats leave one type per set (gpena/Bramble.jl#1001).
    @testset "dot(F, η): one type per label set" begin
        Ωₕ = mesh(Ω, (9, 11), (false, false))
        g(n, a) = range(0.0, 1.0; length = n) .^ a
        Bramble.change_points!(Ωₕ, (g(9, 1.4), g(11, 1.6)))
        Wₕ = gridspace(Ωₕ)
        u, v = Bramble.trial_function(Wₕ), Bramble.test_function(Wₕ)
        F = (_x1, _x2)
        n(m) = inner_Γ(dot(F, η), v; markers = m)
        @test typeof(n((:xmax, :ymax))) === typeof(n((:ymax, :xmax)))
        @test typeof(n((:ymin, :ymin))) === typeof(n(:ymin))
        ηₓ, ηᵧ = η
        c(m) = inner_Γ(u * ηₓ + u * ηᵧ, v; markers = m)
        @test typeof(c((:xmax, :ymin))) === typeof(c((:ymin, :xmax)))
        l(m) = assemble(form(Wₕ, w -> inner_Γ(dot(F, η), w; markers = m)))
        @test l((:ymax, :xmax)) == l((:xmax, :ymax))
        @test l((:xmax, :xmax)) == l((:xmax,))
    end

    # The matrix-free gather reads the normal and facet weights through their own
    # `_stencil_weight`, the assembly through `compute_weight`: both must give the same
    # operator, on a non-uniform mesh, for one face, two opposite faces and the whole
    # boundary (gpena/Bramble.jl#1000).
    @testset "η and facet weights: matrix-free (#1000)" begin
        Ωₕ = mesh(Ω, (9, 11), (false, false))
        g(n, a) = range(0.0, 1.0; length = n) .^ a
        Bramble.change_points!(Ωₕ, (g(9, 1.4), g(11, 1.6)))
        Wₕ = gridspace(Ωₕ)
        x = collect(range(-1.0, 2.0; length = ndofs(Wₕ))) .^ 2
        for m in ((:xmin,), (:ymax,), (:xmin, :xmax), :boundary),
            t in ((u, v) -> inner_Γ(dot((u, 2.0 * u), η), v; markers = m),
                (u, v) -> inner_Γ(jumpₙ(u), v; markers = m),
                (u, v) -> inner_Γ(jumpₙ(Δₕ(u)), v; markers = m))

            f = form(Wₕ, Wₕ, t)
            A = assemble(f)
            @test !iszero(A * x)
            @test mul!(similar(x), matrix_free_operator(f), x) ≈ A * x rtol=1e-12
        end
    end

    @testset "The normal is named η, not n (#341)" begin
        @test !isdefined(Bramble, :n)
        @test Base.isexported(Bramble, :η)
    end
end

end # module FormNormalTests
