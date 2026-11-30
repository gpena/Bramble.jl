module MeshUnifiedLocateTests

using Test
using Bramble
using Bramble: change_points!, set_points!, _unified_mesh, _walk_mesh, locate_cell, is_uniform
using StaticArrays: SVector
using ..TestUtils: alloc_test, @test_allocs, WITH_3D_TESTS

# `locate_cell` on a unified `Mesh{D}`, its walk state and its axis view `Ωₕ(d)` against the
# old layout's `Mesh1D`/`MeshnD` on the same points (gpena/Bramble.jl#787). The old layout is
# the oracle: the uniform path, the search path, the ends, NaN and ±Inf, and a point of
# another float type all answer its cell.

nonuniform(n, a) = collect(range(0.0, 1.0; length = n)) .^ (1.2 + 0.2a)
unit_domain(D) = domain(reduce(×, ntuple(_ -> interval(0.0, 1.0), D)))

# The error `f` throws, or `nothing`.
function thrown(f)
    try
        f()
    catch e
        return e
    end
    return nothing
end

# `build()` with the mesh draw seeded, so two builds draw the same non-uniform points.
function seeded(build, seed = 7)
    Bramble._seed_mesh1d_rng!(seed)
    try
        return build()
    finally
        Bramble._unseed_mesh1d_rng!()
    end
end

# Both layouts with the flags `uni` on `Ω`, from the same random draw.
function layouts(Ω, n, uni)
    return seeded(() -> mesh(Ω, n, uni)), seeded(() -> _unified_mesh(Ω, n, uni))
end

# The coordinates probed on one axis: the nodes, the midpoints, a hair either side of a node,
# the ends and past them, NaN and ±Inf, and the same in Float32.
function probes(pts)
    mids = (pts[1:(end - 1)] .+ pts[2:end]) ./ 2
    near = vcat(prevfloat.(pts), nextfloat.(pts))
    xs = vcat(pts, mids, near, [-3.0, 7.0, NaN, Inf, -Inf, 0.013, 0.37, 0.91])
    return vcat(xs, Float32.(xs))
end

# Every probe, as a point of `Ωₕ` and on every axis view, answers the old layout's cell; the
# walk states agree too.
function agree(a, b)
    D = dim(a)
    for d in 1:D
        @test is_uniform(b(d)) == is_uniform(a(d))
        for t in probes(points(a(d)))
            @test locate_cell(b(d), t) == locate_cell(a(d), t)
        end
    end
    xs = probes(D == 1 ? points(a) : points(a)[1])
    for (k, t) in enumerate(xs)
        x = D == 1 ? t : ntuple(d -> xs[mod1(k + 7d, length(xs))], D)
        @test locate_cell(b, x) == locate_cell(a, x)
        @test locate_cell(_walk_mesh(b), x) == locate_cell(_walk_mesh(a), x)
        @test locate_cell(b, collect(D == 1 ? (x,) : x)) == locate_cell(a, x)
    end
    return nothing
end

@testset "locate_cell on a unified mesh" begin
    @testset "moved to non-uniform points, $n" for n in ((33,), (17, 13), (7, 6, 5))
        D = length(n)
        D == 3 && !WITH_3D_TESTS && continue
        Ω = unit_domain(D)
        pts = D == 1 ? nonuniform(n[1], 1) : ntuple(d -> nonuniform(n[d], d), D)
        a, b = mesh(Ω, n), _unified_mesh(Ω, n)
        change_points!(a, pts)
        change_points!(b, pts)
        @test !is_uniform(b)
        agree(a, b)
    end

    @testset "built with flags $uni, $n" for (n, uni) in (
        (11, true), (11, false), ((8, 9), (true, false)), ((7, 9), (false, false)),
        ((5, 6, 7), (true, false, true)))
        D = length(n)
        D == 3 && !WITH_3D_TESTS && continue
        agree(layouts(unit_domain(D), n, uni)...)
    end

    @testset "uniform within tolerance, off the set" begin
        # points that pass as uniform but are not the set's: the uniform path must walk them
        Ω = domain(interval(0.0, 1.0) × interval(-1.0, 2.0))
        a, b = mesh(Ω, (9, 6)), _unified_mesh(Ω, (9, 6))
        pts = (collect(range(0.1, 0.9; length = 9)) .+ 1.0e-13 .* (1:9),
            collect(range(-0.5, 1.5; length = 6)))
        change_points!(a, pts)
        change_points!(b, pts)
        @test is_uniform(b(1)) && is_uniform(b(2))
        agree(a, b)
    end

    @testset "a Float32 mesh" begin
        Ω = domain(interval(0.0f0, 1.0f0) × interval(0.0f0, 1.0f0))
        agree(layouts(Ω, (6, 8), (true, false))...)
    end

    @testset "one point" begin
        Ω = domain(interval(0.0, 1.0) × interval(0.0, 0.0))
        a, b = mesh(Ω, (5, 1), true), _unified_mesh(Ω, (5, 1), true)
        for x in ((0.3, 0.0), (0.3, 5.0), (NaN, NaN))
            @test locate_cell(b, x) == locate_cell(a, x)
        end
    end

    @testset "a view follows set_points! on its parent" begin
        Ω = unit_domain(2)
        a, b = mesh(Ω, (7, 5)), _unified_mesh(Ω, (7, 5))
        v = b(2)
        @test locate_cell(v, 0.2) == 1
        set_points!(a(2), nonuniform(5, 3)) # the old layout moves the axis mesh itself
        set_points!(b, 2, nonuniform(5, 3))
        @test locate_cell(v, 0.2) == locate_cell(a(2), 0.2)
        @test locate_cell(v, 0.2) == 2
        agree(a, b)
    end

    @testset "tuple and vector points" begin
        a1, b1 = layouts(unit_domain(1), 11, false)
        a2, b2 = layouts(domain(interval(0.0, 1.0) × interval(0.0, 2.0)), (7, 9),
            (false, false))
        v1, v2 = [0.37], [0.3, 1.1]

        @test locate_cell(b1, v1) == locate_cell(b1, 0.37) == locate_cell(a1, v1)
        @test locate_cell(b1, (0.37,)) == locate_cell(a1, (0.37,))
        @test locate_cell(b1(1), (0.37,)) == locate_cell(a1(1), (0.37,))
        @test locate_cell(_walk_mesh(b1), (0.37,)) == locate_cell(_walk_mesh(a1), (0.37,))
        @test locate_cell(b2, v2) == locate_cell(b2, (0.3, 1.1)) == locate_cell(a2, v2)
        @test locate_cell(b2, SVector(0.3, 1.1)) == locate_cell(a2, SVector(0.3, 1.1))

        @test @inferred(locate_cell(b1, 0.5)) isa Int
        @test @inferred(locate_cell(b1, v1)) isa Int
        @test @inferred(locate_cell(b1, (0.37,))) isa Int
        @test @inferred(locate_cell(b2(2), 0.5)) isa Int
        @test @inferred(locate_cell(_walk_mesh(b2), (0.3, 1.1))) isa CartesianIndex{2}
        @test @inferred(locate_cell(b2, v2)) isa CartesianIndex{2}

        for (A, B, x) in ((a1, b1, [0.1, 0.2]), (a2, b2, [0.1]), (a2, b2, [0.1, 0.2, 0.3]))
            eb, ea = thrown(() -> locate_cell(B, x)), thrown(() -> locate_cell(A, x))
            @test eb isa DimensionMismatch
            @test eb.msg == ea.msg
        end
        @test_throws BoundsError b2(3)
    end

    @testset "zero allocations" begin
        _, b1 = layouts(unit_domain(1), 64, true)
        _, n1 = layouts(unit_domain(1), 11, false)
        _, b2 = layouts(domain(interval(0.0, 1.0) × interval(0.0, 2.0)), (7, 9),
            (true, false))
        v1, v2 = [0.37], [0.3, 1.1]
        @test_allocs locate_cell(b1, 0.5)
        @test_allocs locate_cell(n1, 0.37)
        @test_allocs locate_cell(n1, v1)
        @test_allocs locate_cell(n1, (0.37,))
        @test_allocs locate_cell(b2, v2)
        @test_allocs locate_cell(b2, (0.3, 1.1))
        @test_allocs locate_cell(b2, SVector(0.5, 0.5))
        @test_allocs locate_cell(b2(1), 0.5)
        @test_allocs locate_cell(b2(2), 0.5)
        s2 = _walk_mesh(b2)
        @test_allocs locate_cell(s2, (0.3, 1.1))
        if WITH_3D_TESTS
            _, b3 = layouts(unit_domain(3), (5, 6, 7), (false, false, true))
            @test_allocs locate_cell(b3, [0.3, 0.6, 0.9])
        end
    end
end

end # module MeshUnifiedLocateTests
