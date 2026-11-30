module MeshUnifiedFittedTests

using Test
using Bramble
using Bramble: Mesh, change_points!, set_points!, _unified_mesh,
               _seed_mesh1d_rng!, _unseed_mesh1d_rng!, polygon_spaces

# The fitted grid of a polygon or level-set domain on the unified `Mesh{2}` against the
# `MeshnD` of `mesh` (gpena/Bramble.jl#787). Both draw the same seed lines from the seeded
# RNG and close them by the same routine, so lines and labels are compared with `==`.

# The Figure 1 polygon of Ferreira and Grigorieff (2006), with oblique edges of slope ±1.
const FIG1 = [(0.0, 2.0), (2.0, 0.0), (4.0, 0.0), (6.0, 2.0), (6.0, 3.0), (4.0, 3.0),
    (4.0, 5.0), (2.0, 5.0), (0.0, 3.0)]
const FIG1_BOX = interval(0.0, 6.0) × interval(0.0, 5.0)

# Two curves of test/mesh/levelset_geom.jl: the disk takes the closure path, the rotated
# ellipse the orbit path.
disk(p) = hypot(p[1], p[2]) - 1
function ellipse(θ)
    c, s = cos(θ), sin(θ)
    return p -> (c * p[1] + s * p[2])^2 + ((-s * p[1] + c * p[2]) / 0.6)^2 - 1
end
const BOX_DISK = interval(-1.25, 1.25) × interval(-1.25, 1.25)

# A mesh of each layout over `Ω` on the non-uniform seed lines that `seed` draws.
function seeded_pair(Ω, n, seed)
    _seed_mesh1d_rng!(seed)
    a = mesh(Ω, n, (false, false))
    _seed_mesh1d_rng!(seed)
    b = _unified_mesh(Ω, n, (false, false))
    _unseed_mesh1d_rng!()
    return a, b
end

function agree_fitted(a, b)
    @test b isa Mesh{2}
    @test npoints(b, Tuple) == npoints(a, Tuple)
    @test points(b) == points(a)
    @test Bramble.spacings(b) == Bramble.spacings(a)
    @test Bramble.half_spacings(b) == Bramble.half_spacings(a)
    ma, mb = markers(a), markers(b)
    @test Set(keys(mb)) == Set(keys(ma))
    @test all(k -> mb[k] == ma[k], keys(ma))
end

laplacian(u, v) = innerₕ(-1.0 * Δₕ(u), v)
datum(x) = 1 + x[1] * x[2]
source(x) = sin(x[1]) + x[2]^2

# The matrix and the load vector of the polygon scheme on `Ωₕ`.
function polygon_system(Ωₕ, label)
    U, W = polygon_spaces(Ωₕ, label, datum)
    return assemble(form(U, W, laplacian)), assemble(form(W, v -> innerₕ(source, v)))
end

function agree_system(a, b, label)
    A, F = polygon_system(a, label)
    B, G = polygon_system(b, label)
    @test size(B) == size(A)
    @test maximum(abs, A) > 1
    @test isapprox(B, A; atol = 1.0e-12, rtol = 1.0e-12)
    @test isapprox(G, F; atol = 1.0e-12, rtol = 1.0e-12)
end

@testset "Unified fitted: polygon" begin
    Ω = domain(FIG1_BOX, :P => polygon(FIG1))
    for seed in 1:3
        a, b = seeded_pair(Ω, (24, 22), seed)
        agree_fitted(a, b)
        # The closure adds lines, so the counts are not those asked for.
        @test npoints(b, Tuple) != (24, 22)
        @test issubset((:P, :P_boundary, :P_exterior), keys(markers(b)))
        agree_system(a, b, :P)
    end
end

@testset "Unified fitted: level set" begin
    for (name, φ) in (("disk", disk), ("ellipse 30°", ellipse(π / 6))), seed in 1:2

        Ω = domain(BOX_DISK, :D => levelset(φ))
        a, b = seeded_pair(Ω, (40, 40), seed)
        agree_fitted(a, b)
        @test npoints(b, Tuple) != (40, 40)
        @test count(markers(b)[:D_boundary]) > 0
        agree_system(a, b, :D)
    end
end

@testset "Unified fitted: refusals" begin
    # A level-set marker takes no second region beside it, on either layout.
    Ω = domain(BOX_DISK, :D => levelset(disk), :Q => polygon([(-0.5, -0.5), (0.5, -0.5),
        (0.5, 0.5), (-0.5, 0.5)]))
    @test_throws ArgumentError _unified_mesh(Ω, (20, 20), (false, false))
    @test_throws "one level-set marker" _unified_mesh(Ω, (20, 20), (false, false))
    @test_throws ArgumentError mesh(Ω, (20, 20), (false, false))
    @test_throws "one level-set marker" mesh(Ω, (20, 20), (false, false))

    # And a level-set mesh refuses `change_points!` before it moves.
    Ωl = domain(BOX_DISK, :D => levelset(disk))
    _, b = seeded_pair(Ωl, (20, 20), 1)
    p0 = map(copy, points(b))
    pts = map(n -> collect(range(-1.25, 1.25; length = n)), npoints(b, Tuple))
    @test_throws ArgumentError change_points!(b, markers(Ωl), pts)
    @test_throws "level-set marker :D" change_points!(b, markers(Ωl), pts)
    @test points(b) == p0
end

@testset "Unified fitted: unfitted after a move" begin
    Ω = domain(FIG1_BOX, :P => polygon(FIG1))

    # Every line moved to a uniform grid the closure would not give, labels re-evaluated.
    a, b = seeded_pair(Ω, (24, 22), 1)
    pts = map(n -> collect(range(0.0, 1.0; length = n)), npoints(b, Tuple))
    pts = (6.0 .* pts[1] .^ 1.3, 5.0 .* pts[2] .^ 1.3)
    change_points!(a, markers(Ω), pts)
    change_points!(b, markers(Ω), pts)
    @test markers(b)[:P] == markers(a)[:P]
    @test_throws ArgumentError polygon_spaces(a, :P, datum)
    @test_throws "does not fit the region :P" polygon_spaces(a, :P, datum)
    @test_throws ArgumentError polygon_spaces(b, :P, datum)
    @test_throws "does not fit the region :P" polygon_spaces(b, :P, datum)

    # One axis moves only through the parent. The view refuses and names the parent call;
    # `set_points!(Ωₕ, d, pts)` refuses too, since the polygon labels depend on the points;
    # the three-argument `change_points!` re-marks, and `polygon_spaces` refuses the fit.
    _, b = seeded_pair(Ω, (24, 22), 1)
    x, y = pts[1], copy(points(b)[2])
    p0 = map(copy, points(b))
    v = Bramble._mesh_version(b)
    @test_throws ArgumentError set_points!(b(1), x)
    @test_throws "set_points!(Ωₕ, d, pts)" set_points!(b(1), x)
    @test_throws ArgumentError set_points!(b, 1, x)
    @test_throws "change_points!(Ωₕ, markers(Ω), pts)" set_points!(b, 1, x)
    @test points(b) == p0
    @test Bramble._mesh_version(b) == v
    @test length(polygon_spaces(b, :P, datum)) == 2
    change_points!(b, markers(Ω), (x, y))
    @test points(b) == (x, y)
    @test Bramble._mesh_version(b) == v + 1
    @test_throws ArgumentError polygon_spaces(b, :P, datum)
    @test_throws "does not fit the region :P" polygon_spaces(b, :P, datum)
end

end
