module GhostGridFunctionsTests

# `normₕ`, `norminf`, `snorm₁ₕ`, `norm₁ₕ` and `interpolate_at` of an element of a ghost
# space read the physical nodes, the first `npoints` degrees of freedom, and never the
# ghosts (here the sentinel 1e300). The oracle is the same call on the plain space
# `gridspace(Ωₕ)`, which shares no ghost code, and a hand sum or an affine function. A
# constrained space whose degrees of freedom omit fixed nodes or carry data has no grid
# function in a DOF vector: both refuse naming `lift`.

using Test
using Random
using Bramble
import Bramble
using Bramble: change_points!, VectorElement, CpuThreaded, norm₊
using SparseArrays: SparseMatrixCSC
using ..TestUtils: WITH_3D_TESTS, MockDeviceArray, refusal_message, refuses

isdefined(Main, :GhostOracle1D) ||
    Base.include(Main, joinpath(pkgdir(Bramble), "test", "ghost", "GhostOracle1D.jl"))
isdefined(Main, :GhostOracleND) ||
    Base.include(Main, joinpath(pkgdir(Bramble), "test", "ghost", "GhostOracleND.jl"))
const O1 = Main.GhostOracle1D
const ON = Main.GhostOracleND

const SENTINEL = 1.0e300

# An element of `Wg` whose physical values are `vals` and whose ghosts hold the sentinel,
# and the same physical values on the plain space.
function sentinel_pair(Wg, W, vals)
    np = length(vals)
    ug = element(Wg)
    ug .= SENTINEL
    ug[1:np] .= vals
    up = element(W)
    up .= vals
    return ug, up
end

# Seeded points of the unit cube strictly inside, and one cell's width from each facet.
function query_points(rng, D, m)
    return [ntuple(_ -> 0.02 + 0.96 * rand(rng), D) for _ in 1:m]
end

as_arg(x::NTuple{1}) = x[1]
as_arg(x) = x

function reads_physical_only(Ωₕ, ghosts; seed)
    rng = MersenneTwister(seed)
    D = Bramble.dim(Ωₕ)
    W = gridspace(Ωₕ)
    Wg = gridspace(Ωₕ; ghosts = ghosts)
    np = npoints(Ωₕ)
    ug, up = sentinel_pair(Wg, W, rand(rng, np))
    ok = length(ug) == ndofs(Wg) && normₕ(ug) ≈ normₕ(up) && isfinite(normₕ(ug))
    for x in query_points(rng, D, 12)
        ok &= interpolate_at(ug, as_arg(x)) ≈ interpolate_at(up, as_arg(x))
    end
    return ok
end

@testset "Ghost grid functions" begin
    @testset "1D selection space, non-uniform mesh" begin
        Ωₕ = O1.make_mesh(:random, 0; n0 = 9, seed = 5)
        @test !Bramble.is_uniform(Ωₕ)
        x = collect(Float64, points(Ωₕ))
        n = length(x)
        for ghosts in ((:xmin,), (:xmax,), (:xmin, :xmax), :boundary)
            @test reads_physical_only(Ωₕ, ghosts; seed = 1)
        end
        Wg = gridspace(Ωₕ; ghosts = :boundary)
        rng = MersenneTwister(2)
        v = rand(rng, n)
        ug, _ = sentinel_pair(Wg, gridspace(Ωₕ), v)
        # trapezoid weights by hand
        w = [i == 1 ? (x[2] - x[1]) / 2 : i == n ? (x[n] - x[n - 1]) / 2 :
                                          (x[i + 1] - x[i - 1]) / 2 for i in 1:n]
        @test normₕ(ug) ≈ sqrt(sum(w .* v .^ 2))
        # an affine field is interpolated exactly, and at a node it is the node's value
        a(t) = 3.0 - 2.0 * t
        ua = element(Wg)
        ua .= SENTINEL
        ua[1:n] .= a.(x)
        for t in (0.0, 0.123, 0.5, 0.9999, 1.0, x[3], x[n - 1])
            @test interpolate_at(ua, t) ≈ a(t)
        end
        # the domain is the physical one: a ghost coordinate is outside it
        h = x[2] - x[1]
        @test_throws ArgumentError interpolate_at(ua, -0.5 * h)
        @test_throws ArgumentError interpolate_at(ua, 1.0 + 0.5 * h)
        @test interpolate_at(ua, -0.5 * h; outside = :clamp) ≈ a(0.0)
        @test interpolate_at(ua, -0.5 * h; outside = :extrapolate) ≈ a(-0.5 * h)
        @test interpolate_at(ua, 1.5; outside = 7.0) == 7.0
        @test_throws ArgumentError interpolate_at(ua, 0.5; outside = :nowhere)
    end

    @testset "2D selection spaces, non-uniform mesh" begin
        Ωₕ = ON.make_mesh(:random, 0; dim = 2, n0 = 7, seed = 9)
        @test !Bramble.is_uniform(Ωₕ)
        for ghosts in ((:xmin,), (:ymax,), (:xmin, :xmax, :ymin), :boundary)
            @test reads_physical_only(Ωₕ, ghosts; seed = 3)
        end
        # an affine field, interpolated exactly on the physical cells
        W = gridspace(Ωₕ)
        Wg = gridspace(Ωₕ; ghosts = :boundary)
        f(p) = 1.0 + 2.0 * p[1] - 3.0 * p[2]
        ua = element(Wg)
        ua .= SENTINEL
        ua[1:npoints(Ωₕ)] .= [f(Bramble.point(Ωₕ, I)) for I in vec(collect(Bramble.indices(Ωₕ)))]
        for p in query_points(MersenneTwister(4), 2, 10)
            @test interpolate_at(ua, p) ≈ f(p)
        end
        @test_throws ArgumentError interpolate_at(ua, (-0.01, 0.5))
        @test interpolate_at(ua, (-0.01, 0.5); outside = :clamp) ≈ f((0.0, 0.5))
        @test interpolate_at(ua, (0.5, 3.0); outside = -1.0) == -1.0
    end

    WITH_3D_TESTS && @testset "3D selection spaces, non-uniform mesh" begin
        Ωₕ = ON.make_mesh(:random, 0; dim = 3, n0 = 4, seed = 11)
        @test !Bramble.is_uniform(Ωₕ)
        for ghosts in ((:zmin,), (:xmax, :ymin), :boundary)
            @test reads_physical_only(Ωₕ, ghosts; seed = 5)
        end
        Wg = gridspace(Ωₕ; ghosts = :boundary)
        f(p) = 1.0 + p[1] - 2.0 * p[2] + 0.5 * p[3]
        ua = element(Wg)
        ua .= SENTINEL
        ua[1:npoints(Ωₕ)] .= [f(Bramble.point(Ωₕ, I)) for I in vec(collect(Bramble.indices(Ωₕ)))]
        for p in query_points(MersenneTwister(6), 3, 6)
            @test interpolate_at(ua, p) ≈ f(p)
        end
    end

    @testset "constrained DOFs that are the nodes" begin
        # Neumann relations with no data and no fixed node eliminate every ghost, so the DOFs
        # are the physical nodes in order, and the DOF vector is a grid function.
        Ωₕ = ON.make_mesh(:random, 0; dim = 2, n0 = 7, seed = 13)
        W = gridspace(Ωₕ)
        C = constrained(gridspace(Ωₕ; ghosts = (:xmin, :ymax)),
            u -> (:xmin => ∂ₙ(u) => 0.0, :ymax => ∂ₙ(u) => 0.0))
        @test ndofs(C) == npoints(Ωₕ)
        rng = MersenneTwister(7)
        uc = element(C)
        uc .= rand(rng, ndofs(C))
        up = element(W)
        up .= parent(uc)
        @test normₕ(uc) ≈ normₕ(up)
        # the lifted grid function, whose ghosts hold the relations' values, weighs the same
        @test normₕ(uc) ≈ normₕ(Bramble.lift(C, parent(uc)))
        for p in query_points(rng, 2, 8)
            @test interpolate_at(uc, p) ≈ interpolate_at(up, p)
        end
    end

    @testset "DOFs that are no grid function refuse" begin
        Ωₕ = ON.make_mesh(:random, 0; dim = 2, n0 = 7, seed = 17)
        x = (0.37, 0.61)
        # data alone: inhomogeneous Neumann, no fixed node
        Cd = constrained(gridspace(Ωₕ; ghosts = (:xmin,)), u -> (:xmin => ∂ₙ(u) => 1.0,))
        # a fixed node alone: Dirichlet data 0, so `d = 0`
        Cf = constrained(gridspace(Ωₕ; ghosts = (:xmin, :ymin)),
            u -> (:xmin => ∂ₙ(u) => 0.0, :ymin => ∂ₙ(u) => 0.0, :xmax => u => 0.0))
        @test all(iszero, Bramble.closure(Cf)[2])
        @test ndofs(Cf) < npoints(Ωₕ) + 2 * 7
        # both
        Cb = constrained(gridspace(Ωₕ; ghosts = (:xmin,)),
            u -> (:xmin => ∂ₙ(u) => 1.0, :xmax => u => 2.0))
        # data depending on time, zero at t = 0
        Ct = constrained(gridspace(Ωₕ; ghosts = (:xmin,)),
            u -> (:xmin => ∂ₙ(u) => (x, t) -> sin(t),))
        @test all(iszero, Bramble.closure(Ct)[2])
        for (name, C) in (("data", Cd), ("fixed nodes", Cf), ("both", Cb), ("time", Ct))
            u = element(C)
            u .= 1.0
            @test refuses(() -> normₕ(u), "lift")
            @test refuses(() -> interpolate_at(u, x), "lift")
            @test_throws ArgumentError normₕ(u)
            @test_throws ArgumentError interpolate_at(u, x)
        end
        # the fix named works: the lifted grid function lives on the padded space
        Cl = constrained(gridspace(Ωₕ; ghosts = (:xmin,)),
            u -> (:xmin => ∂ₙ(u) => 0.0, :xmax => u => 0.0))
        ul = element(Cl)
        ul .= 1.0
        @test refuses(() -> normₕ(ul), "lift")
        lifted = Bramble.lift(Cl, parent(ul))
        @test isfinite(normₕ(lifted))
        # the restriction and the cell average keep refusing
        Wg = gridspace(Ωₕ; ghosts = :boundary)
        @test_throws ArgumentError Rₕ(Wg, p -> p[1])
        @test_throws ArgumentError avgₕ(Wg, p -> p[1])
    end

    @testset "two points and other element types" begin
        # a one-cell mesh, two points: the whole physical mesh is one cell
        Ωₕ = mesh(domain(interval(0.0, 2.0)), 2, false)
        Wg = gridspace(Ωₕ; ghosts = :boundary)
        ug = element(Wg)
        ug .= SENTINEL
        ug[1:2] .= (1.0, 3.0)
        @test length(ug) == 4
        @test normₕ(ug) ≈ sqrt(1.0 * 1.0^2 + 1.0 * 3.0^2)
        @test interpolate_at(ug, 0.5) ≈ 1.5
        # a Float32 mesh keeps its element type
        Ω32 = mesh(domain(interval(0.0f0, 1.0f0)), 6, true)
        W32 = gridspace(Ω32; ghosts = :boundary)
        u32 = element(W32)
        u32 .= 1.0f30      # its square overflows a Float32
        u32[1:6] .= 1.0f0
        @test normₕ(u32) isa Float32
        @test normₕ(u32) ≈ 1.0f0
        @test interpolate_at(u32, 0.3f0) ≈ 1.0f0
        # complex data: the physical nodes only, conjugated
        Ωc = mesh(domain(interval(0.0, 1.0)), 5, true)
        Wc = gridspace(Ωc; ghosts = (:xmin,))
        uc = element(Wc, 1.0e300 + 0im)
        uc[1:5] .= 1.0 + 1.0im
        @test normₕ(uc) ≈ sqrt(2.0)
        @test interpolate_at(uc, 0.4) ≈ 1.0 + 1.0im
    end

    # #964: the physical element is one concrete type on a ghost space, on its stored space,
    # and a warm seminorm builds no space.
    @testset "physical element is inferred (#964)" begin
        Ωₕ = ON.make_mesh(:random, 0; dim = 2, n0 = 7, seed = 9)
        Wg = gridspace(Ωₕ; ghosts = :boundary)
        v = rand(MersenneTwister(4), npoints(Ωₕ))
        ug, up = sentinel_pair(Wg, gridspace(Ωₕ), v)
        e = @inferred Bramble._physical_element(:snorm₁ₕ, ug)
        @test space(e) === Wg.physical
        @test e == v
        @test (@inferred snorm₁ₕ(ug)) ≈ snorm₁ₕ(up)
        @test (@inferred norm₁ₕ(ug)) ≈ norm₁ₕ(up)
        snorm₁ₕ(ug)
        # building the plain space of the mesh costs its weights, 800 B and more
        @test @allocated(snorm₁ₕ(ug)) < 100
    end

    @testset "max and H¹ norms skip the ghosts" begin
        # oracle: the same norm on the plain space; the sentinel ghosts would dominate
        for (Ωₕ, ghosts) in ((O1.make_mesh(:random, 0; n0 = 9, seed = 5), (:xmin, :xmax)),
            (ON.make_mesh(:random, 0; dim = 2, n0 = 7, seed = 9), :boundary),
            (ON.make_mesh(:random, 0; dim = 2, n0 = 7, seed = 9), (:xmin, :ymax)))
            @test !Bramble.is_uniform(Ωₕ)
            v = rand(MersenneTwister(23), npoints(Ωₕ))
            ug, up = sentinel_pair(gridspace(Ωₕ; ghosts = ghosts), gridspace(Ωₕ), v)
            @test norminf(ug) == maximum(abs, v)
            @test norm(ug, "∞") == maximum(abs, v)
            @test snorm₁ₕ(ug) ≈ snorm₁ₕ(up)
            @test norm₁ₕ(ug) ≈ norm₁ₕ(up)
            @test norm(ug, "1h") ≈ norm₁ₕ(up)
            @test snorm₁ₕ(up) > 0 && norm₁ₕ(up) > normₕ(up)
        end
        # two points: the seminorm of a constant is 0, its norm the L² norm of a constant
        Ωₕ = mesh(domain(interval(0.0, 2.0)), 2, false)
        Wg = gridspace(Ωₕ; ghosts = :boundary)
        ug = element(Wg)
        ug .= SENTINEL
        ug[1:2] .= (1.0, 3.0)
        @test norminf(ug) == 3.0
        @test snorm₁ₕ(ug) ≈ sqrt(2.0)   # h ((3 - 1) / h)² over one cell of width h = 2
        u1 = element(Wg, 1.0)
        @test norm(u1, "1h") isa Float64
        @test snorm₁ₕ(u1) == 0
        @test norm₁ₕ(u1) ≈ sqrt(2.0)
        # Float32 keeps its type; the 1f30 ghosts would overflow a square
        Ω32 = mesh(domain(interval(0.0f0, 1.0f0)), 6, true)
        u32 = element(gridspace(Ω32; ghosts = :boundary))
        u32 .= 1.0f30
        u32[1:6] .= 1.0f0
        @test norminf(u32) === 1.0f0
        @test snorm₁ₕ(u32) === 0.0f0
        @test norm₁ₕ(u32) isa Float32 && norm₁ₕ(u32) ≈ 1.0f0
        # constrained DOFs that are the nodes: the DOF vector is the grid function
        Ω2 = ON.make_mesh(:random, 0; dim = 2, n0 = 7, seed = 13)
        C = constrained(gridspace(Ω2; ghosts = (:xmin, :ymax)),
            u -> (:xmin => ∂ₙ(u) => 0.0, :ymax => ∂ₙ(u) => 0.0))
        uc = element(C)
        uc .= rand(MersenneTwister(29), ndofs(C))
        up = element(gridspace(Ω2))
        up .= parent(uc)
        @test norminf(uc) == norminf(up)
        @test norm₁ₕ(uc) ≈ norm₁ₕ(up)
        # DOFs that are no grid function refuse naming `lift`; the lifted grid function
        # lives on the padded space, so `norminf` of it reads the whole padded box
        Cd = constrained(gridspace(Ω2; ghosts = (:xmin,)), u -> (:xmin => ∂ₙ(u) => 1.0,))
        ud = element(Cd)
        ud .= 1.0
        for f in (norminf, snorm₁ₕ, norm₁ₕ)
            @test refuses(() -> f(ud), "lift")
            @test_throws ArgumentError f(ud)
        end
        lifted = Bramble.lift(Cd, parent(ud))
        @test norminf(lifted) == maximum(abs, parent(lifted)) > 1.0
        # composites of ghost spaces, 1D and 2D: per component, the product-space norms
        for (Ωₕ, ghosts) in ((O1.make_mesh(:random, 0; n0 = 9, seed = 5), :boundary),
            (ON.make_mesh(:random, 0; dim = 2, n0 = 7, seed = 9), (:xmin, :ymax)))
            Wg = gridspace(Ωₕ; ghosts = ghosts)
            W = gridspace(Ωₕ)
            rng = MersenneTwister(31)
            v1, v2 = rand(rng, npoints(Ωₕ)), 2.0 .+ rand(rng, npoints(Ωₕ))
            a1, p1 = sentinel_pair(Wg, W, v1)
            a2, p2 = sentinel_pair(Wg, W, v2)
            up = element(W × W)
            up .= vcat(v1, v2)
            for Cg in (Wg × Wg, Wg^2)
                ug = element(Cg)
                ug .= vcat(parent(a1), parent(a2))
                @test normₕ(ug) ≈ normₕ(up) ≈ hypot(normₕ(p1), normₕ(p2))
                @test norm(ug, "h") ≈ normₕ(up)
                @test normₕ(ug) < SENTINEL
                @test norminf(ug) == maximum(abs, v2)
                @test norm(ug, "∞") == maximum(abs, v2)
                @test snorm₁ₕ(ug) ≈ snorm₁ₕ(up) ≈ hypot(snorm₁ₕ(p1), snorm₁ₕ(p2))
                @test norm₁ₕ(ug) ≈ norm₁ₕ(up)
                @test norm(ug, "1h") ≈ hypot(norm₁ₕ(p1), norm₁ₕ(p2))
            end
        end
    end

    @testset "a moved mesh refuses, no allocation" begin
        Ωₕ = ON.make_mesh(:random, 0; dim = 2, n0 = 6, seed = 21)
        Wg = gridspace(Ωₕ; ghosts = :boundary)
        ug = element(Wg)
        ug .= 1.0
        normₕ(ug)
        interpolate_at(ug, (0.4, 0.4))
        @test (@allocated normₕ(ug)) == 0
        # a composite of ghost spaces sums per-leaf squares; warm, it allocates no more than
        # 16 bytes (measured)
        cg = element(Wg × Wg)
        cg .= 1.0
        normₕ(cg)
        @test (@allocated normₕ(cg)) <= 32
        @test (@allocated interpolate_at(ug, (0.4, 0.4))) == 0
        Ω1 = O1.make_mesh(:random, 0; n0 = 6, seed = 3)
        W1 = gridspace(Ω1; ghosts = :boundary)
        u1 = element(W1)
        u1 .= 1.0
        interpolate_at(u1, 0.4)
        @test (@allocated interpolate_at(u1, 0.4)) == 0
        axes = ntuple(d -> collect(points(Ωₕ(d))) .^ 2, 2)
        change_points!(Ωₕ, axes)
        @test_throws ArgumentError normₕ(ug)
        @test_throws ArgumentError norm₁ₕ(ug)
        @test_throws ArgumentError interpolate_at(ug, (0.4, 0.4))
        # norminf reads no weights, so a ghost leaf and a composite of ghosts keep their
        # value, as the plain element of the moved mesh does
        @test norminf(element(gridspace(Ωₕ), 1.0)) === 1.0
        @test norminf(ug) === 1.0
        @test norminf(cg) === 1.0
    end

    # Since #1069 a ghost norm is the plain norm of the physical grid function, so it equals
    # the plain one bit for bit. Under a threaded policy it allocates what the plain norm of a
    # view of the values does, its partials buffer (which grows with the thread count) and the
    # tasks' closure, which holds views (1040 B against 976 B for a plain `Vector` at
    # 2 threads, measured). Before #1069 it looped on one thread and allocated 0 B.
    #
    # #1486: the `===` identities held on most meshes and failed on about 1 in 7 at -O1.
    # The seminorm's and the serial `_dot`'s @simd/muladd loops rounded differently when
    # compiled at -O2 (package image, `Vector`) and at -O1 (run-time `SubArray`
    # specialization), on a random mesh. Fixed in 97a43aba and 2acd1a5b by fixed-order fma
    # sums. Threading was not the cause. So the identities run over 30 seeded non-uniform
    # meshes per policy, each in a testset named for its seed.
    @testset "ghost norm is the plain one (#1069)" begin
        for pol in (Bramble.CpuSerial(), CpuThreaded()), seed in 1:30

            @testset "seed $seed, $(nameof(typeof(pol)))" begin
                Random.seed!(seed)
                be = backend(vector_type = Vector{Float64},
                    matrix_type = SparseMatrixCSC{Float64, Int}, policy = pol)
                Ωₕ = mesh(domain(interval(0.0, 1.0) × interval(0.0, 2.0)), (12, 11),
                    (false, false); backend = be)
                Wg, W = gridspace(Ωₕ; ghosts = :boundary), gridspace(Ωₕ)
                rng = MersenneTwister(8)
                v1, v2 = rand(rng, npoints(Ωₕ)), rand(rng, npoints(Ωₕ))
                ug, up = sentinel_pair(Wg, W, v1)
                a2, _ = sentinel_pair(Wg, W, v2)
                cg = element(Wg × Wg)
                cg .= vcat(parent(ug), parent(a2))
                cp = element(W × W)
                cp .= vcat(v1, v2)
                for f in (normₕ, snorm₁ₕ, norm₁ₕ, norminf)
                    @test f(ug) === f(up)
                    @test f(cg) === f(cp)
                end
                if seed == 1   # the allocation checks need one mesh
                    warm(f, u) = (f(u); f(u); @allocated f(u))
                    uv = VectorElement(view(parent(up), 1:length(up)), W)
                    @test warm(normₕ, ug) == warm(normₕ, uv)
                    @test warm(normₕ, cg) == warm(normₕ, cp)
                    pol isa CpuThreaded && Threads.nthreads() > 1 && @test warm(normₕ, up) > 0
                end
            end
        end

        # The ghost ComplexF64 `snorm₁ₕ` is the plain one bit for bit. Under `CpuSerial` it
        # is also `norm₊(∇ₕ(u))` bit for bit: both add their terms with `_dot_fma`. A
        # threaded policy splits the two sums at different places once there are 3 threads,
        # so there they agree only to rounding. Only 2D and 3D: on the 1D mesh the two sums
        # are grouped differently, so they differ in the last bit.
        for (dims, rngseed) in (((12, 11), 3), ((7, 6, 5), 4)), pol in (Bramble.CpuSerial(), CpuThreaded())

            length(dims) == 3 && !WITH_3D_TESTS && continue
            Random.seed!(rngseed)
            Ωₕ = mesh(domain(foldl(×, ntuple(_ -> interval(0.0, 1.0), length(dims)))), dims,
                ntuple(_ -> false, length(dims)); backend = backend(policy = pol))
            Wg, W = gridspace(Ωₕ; ghosts = :boundary), gridspace(Ωₕ)
            v = rand(MersenneTwister(rngseed), ComplexF64, npoints(Ωₕ))
            ug, up = element(Wg, ComplexF64), element(W, ComplexF64)
            ug .= SENTINEL
            ug[1:npoints(Ωₕ)] .= v
            up .= v
            @test snorm₁ₕ(ug) === snorm₁ₕ(up)
            if pol isa Bramble.CpuSerial
                @test snorm₁ₕ(up) === norm₊(∇ₕ(up))
            else
                @test snorm₁ₕ(up) ≈ norm₊(∇ₕ(up))
            end
        end
    end

    # A ghost element on device storage: `normₕ` refuses it before reading a value, as a
    # vendor array's scalar-indexing guard would. The mock claims device locality over a
    # host `Array`, so without the refusal the norm would return a number.
    @testset "normₕ refuses device storage" begin
        Ωₕ = ON.make_mesh(:random, 0; dim = 2, n0 = 6, seed = 21)
        Wg = gridspace(Ωₕ; ghosts = :boundary)
        ud = VectorElement(MockDeviceArray(fill(1.0, ndofs(Wg))), Wg)
        @test_throws ArgumentError normₕ(ud)
        @test occursin("host", refusal_message(() -> normₕ(ud)))
        @test normₕ(element(Wg, 1.0)) > 0   # the host element of the same space has a norm
    end

    @testset "update_ghosts! real vector, complex" begin
        # the relation data are complex, so the ghosts are ComplexF64: a Float64 vector
        # cannot hold them, and the refusal names both types
        Ωₕ = mesh(domain(interval(0.0, 1.0)), 9, false)
        C = constrained(gridspace(Ωₕ; ghosts = :boundary),
            u -> (:xmin => ∂ₙ(u) => 1.0im, :xmax => ∂ₙ(u) => 0.0))
        v = GhostVector(C, zeros(9))
        @test_throws ArgumentError update_ghosts!(v, C)
        @test refuses(() -> update_ghosts!(v, C), "ComplexF64", "Float64")
        # a complex vector holds them
        w = GhostVector(C, zeros(ComplexF64, 9))
        @test update_ghosts!(w, C) === w
    end
end

end # module GhostGridFunctionsTests
