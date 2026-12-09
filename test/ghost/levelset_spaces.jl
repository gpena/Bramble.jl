module GhostLevelSetSpacesTests

# `polygon_spaces(Ωₕ, :D, g)` on the mesh of a level-set domain (#834): a level-set mesh
# must behave as a polygon mesh in every path polygon spaces support (polygon_spaces.jl). Two
# curves, one per path of the grid fit: the unit disk (closure path, crossings on nodes by
# closure) and the dented egg at 10° (orbit path, non-convex, orthogonally convex), on
# jittered grids.
#
# The class of a level-set domain is orthogonally convex: a grid line meets the curve at
# most twice. An exterior node read by two interior nodes (a V-notch, a conflict node) needs a
# line meeting the curve four times near the notch, so none occurs, and the file asserts
# that. The conflict paths of polygon_spaces.jl (the per-reader (3.2) rows, the refusal of
# a matrix-free mixed form reading one) therefore have no level-set mesh to run on and are
# not repeated here.

using Test
using Random
using SparseArrays
using LinearAlgebra: dot, mul!
using Bramble
import Bramble
using Bramble: lift, polygon, polygon_spaces, set_markers!, Dcₓ, Dcᵧ

using ..TestUtils: BOX_DENTED, BOX_DISK, disk, dented_egg, ghost_bvar, ghost_mixed, ghost_uq, levelset_mesh,
                   marker_labels, reduced_oracle

# The shared oracle (`reduced_oracle`, `substitute`) is a hand-written loop independent of
# Bramble's closure, so a bug in it would pass all four polygon and level-set files.

# (name, mesh): the closure path and the orbit path.
const MESHES = (("disk", levelset_mesh(disk, BOX_DISK, 20, 2)),
    ("dented egg", levelset_mesh(dented_egg(deg2rad(10)), BOX_DENTED, 40, 3)))

@testset "Level-set spaces (#834)" begin
    @testset "$name: exact for quadratics" for (name, Ωₕ) in MESHES
        U, W = polygon_spaces(Ωₕ, :D, ghost_uq)
        I, Γ = marker_labels(Ωₕ, :D)
        @test count(I) > 100
        # The nodes the scheme extends are where the polygon's oblique edges cut cells.
        @test count(U.rows.extended) > 0
        @test count(U.rows.conflict) == 0
        f_a = (w, v) -> innerₕ(-1.0 * Δₕ(w) - 0.4 * ghost_mixed(w), v)
        A, F = assemble(form(U, W, f_a), form(W, v -> innerₕ(x -> -4.0, v)))
        @test size(A) == (count(I), count(I))
        uh = lift(U, A \ F).data
        uex = Rₕ(gridspace(Ωₕ), ghost_uq).data
        @test maximum(abs, uh[I] .- uex[I]) < 1e-8
        @test uh[Γ] == uex[Γ]
        X = .!(I .| Γ)
        @test count(!iszero, uh[X]) == count(U.rows.extended) > 0
        @test uh[X .& .!U.rows.extended] == zeros(count(X .& .!U.rows.extended))
    end

    @testset "$name: (3.2) at every extended node" for (name, Ωₕ) in MESHES
        U, _ = polygon_spaces(Ωₕ, :D, ghost_uq)
        I, Γ = marker_labels(Ωₕ, :D)
        uex = Rₕ(gridspace(Ωₕ), ghost_uq).data
        z = rand(Xoshiro(1), count(I))
        uz = lift(U, z).data
        car = CartesianIndices(Bramble.npoints(Ωₕ, Tuple))
        lin = LinearIndices(car)
        uI = zeros(length(I))
        uI[I] .= z
        n = 0
        for p in findall(U.rows.extended)
            readers = [lin[car[p] + CartesianIndex(sx, sy)]
                       for sx in (-1, 1), sy in (-1, 1)
                       if checkbounds(Bool, car, car[p] + CartesianIndex(sx, sy)) &&
                I[lin[car[p] + CartesianIndex(sx, sy)]]]
            @test length(readers) == 1
            k = readers[1]
            s = Tuple(car[p] - car[k])
            c1, c2 = lin[car[k] + CartesianIndex(s[1], 0)], lin[car[k] + CartesianIndex(0, s[2])]
            @test Γ[c1] && Γ[c2]
            @test uz[p] ≈ uex[c1] + uex[c2] - uI[k]
            n += 1
        end
        @test n == count(U.rows.extended) > 0
    end

    @testset "$name: rows match the plain-matrix oracle" for (name, Ωₕ) in MESHES
        # Δₕ, the mixed term and a variable coefficient b read exterior nodes.
        g(x) = 1 + x[1] - 2x[2] + x[1] * x[2]
        U, W = polygon_spaces(Ωₕ, :D, g)
        bₕ = Rₕ(Bramble.padded_space(U), ghost_bvar)
        bp = Rₕ(gridspace(Ωₕ), ghost_bvar)
        f_a = (w, v) -> innerₕ(-1.0 * Δₕ(w) - Dcₓ(bₕ * Dcᵧ(w)) - Dcᵧ(bₕ * Dcₓ(w)), v)
        f_p = (w, v) -> innerₕ(-1.0 * Δₕ(w) - Dcₓ(bp * Dcᵧ(w)) - Dcᵧ(bp * Dcₓ(w)), v)
        f_l = v -> innerₕ(x -> sin(x[1]) + x[2], v)
        A, F = assemble(form(U, W, f_a), form(W, f_l))
        Aoracle, Foracle = reduced_oracle(Ωₕ, :D, f_p, f_l, g)
        @test maximum(abs, Matrix(A) .- Aoracle) < 1e-12 * maximum(abs, Aoracle)
        @test maximum(abs, F .- Foracle) < 1e-12 * maximum(abs, Foracle)
    end

    @testset "$name: warm assemble! allocates nothing" for (name, Ωₕ) in MESHES
        U, W = polygon_spaces(Ωₕ, :D, ghost_uq)
        bₕ = Rₕ(Bramble.padded_space(U), ghost_bvar)
        a = form(U, W,
            (w, v) -> innerₕ(-1.0 * Δₕ(w) - Dcₓ(bₕ * Dcᵧ(w)) - Dcᵧ(bₕ * Dcₓ(w)), v))
        l = form(W, v -> innerₕ(x -> -4.0, v))
        A, F = assemble(a, l)
        assemble!(A, F, a, l)
        @test (@allocated assemble!(A, F, a, l)) == 0
    end

    @testset "$name: matrix-free, contract" for (name, Ωₕ) in MESHES
        rng = Xoshiro(13)
        U, W = polygon_spaces(Ωₕ, :D, ghost_uq)
        a = form(U, W, (w, v) -> innerₕ(-1.0 * Δₕ(w) - 0.4 * ghost_mixed(w), v))
        l = form(W, v -> innerₕ(x -> -4.0, v))
        A = assemble(a)
        x, y = rand(rng, size(A, 2)), rand(rng, size(A, 1))
        z = similar(y)
        mul!(z, Bramble.matrix_free_operator(a), x)
        @test z ≈ A * x
        @test a(x, y) ≈ dot(y, A * x)
        @test_throws ArgumentError semidiscretize(a, l)
    end

    @testset "$name: a composite equals its blocks" for (name, Ωₕ) in MESHES
        U, W = polygon_spaces(Ωₕ, :D, ghost_uq)
        n = Bramble.ndofs(U)
        f21 = (w, v) -> innerₕ(ghost_mixed(w), v)
        f22 = (w, v) -> innerₕ(-1.0 * Δₕ(w), v)
        A = assemble(form(U × U, W × W, (w, v) -> f21(w[1], v[2]) + f22(w[2], v[2])))
        @test A[(n + 1):end, 1:n] == assemble(form(U, W, f21))
        @test A[(n + 1):end, (n + 1):end] == assemble(form(U, W, f22))
        @test iszero(A[1:n, :])
    end

    @testset "$name: refusals" for (name, Ωₕ) in MESHES
        U, W = polygon_spaces(Ωₕ, :D, ghost_uq)
        l = form(W, v -> innerₕ(x -> -4.0, v))
        f_a = (w, v) -> innerₕ(-1.0 * Δₕ(w) - 0.5 * ghost_mixed(w), v)
        # The trial space is no test space: the extended rows would join the interior ones.
        @test_throws ArgumentError form(U, U, f_a)
        @test_throws ArgumentError form(U, v -> innerₕ(x -> -4.0, v))
        # Dcₓ(Dcₓ(u)) reads two nodes along x, beyond the scheme's stencil.
        @test_throws ArgumentError form(U, W, (w, v) -> innerₕ(Dcₓ(Dcₓ(w)), v))
        @test_throws ArgumentError assemble(form(U, W, (w, v) -> innerₕ(-1.0 * Δₕ(w), v)),
            l; dirichlet = (:D_boundary => ghost_uq,))
        @test_throws ArgumentError form(U, W,
            (w, v) -> innerₕ(w, v) + 2.0 * innerₕ(x -> 1.0, w) * innerₕ(x -> 1.0, v))
        @test_throws ArgumentError polygon_spaces(Ωₕ, :Q, ghost_uq)
        # Composites of level-set spaces: the trial space is no test space, and a polygon
        # space pairs with polygon spaces alone.
        fc = (w, v) -> innerₕ(-1.0 * Δₕ(w[1]) - 0.5 * ghost_mixed(w[1]), v[1]) + innerₕ(w[2], v[2])
        @test_throws ArgumentError form(U × U, U × U, fc)
        @test_throws ArgumentError form(U × U, v -> innerₕ(x -> 1.0, v[1]))
        G = gridspace(Ωₕ; ghosts = :boundary)
        @test_throws ArgumentError form(U × G, W × G, fc)
    end

    @testset "mesh refusals" begin
        L(p) = hypot(p[1], p[2]) - 1
        M(p) = hypot(p[1] - 0.2, p[2]) - 0.5
        # One level-set marker per domain, and none beside a polygon marker.
        Ω2 = domain(BOX_DISK, :A => levelset(L), :B => levelset(M))
        @test_throws ArgumentError mesh(Ω2, (20, 20), (false, false))
        Ωp = domain(BOX_DISK, :A => levelset(L),
            :B => polygon([(0.0, 0.0), (0.5, 0.0), (0.5, 0.5), (0.0, 0.5)]))
        @test_throws ArgumentError mesh(Ωp, (20, 20), (false, false))
        # The polygon is not kept on the mesh: a later marking of a level set has none.
        _, Ωₕ = MESHES[1]
        Ω = domain(BOX_DISK, :D => levelset(disk))
        @test_throws ArgumentError set_markers!(Ωₕ, markers(Ω))
    end
end

end # module
