module GhostLevelSetOracleTests

# `polygon_spaces` on a level-set mesh (#834) against FGOracle.jl, as polygon_oracle.jl does
# for a polygon. The oracle shares no code with the package. Its labels come from φ: a
# node that is not a vertex of the fitted polygon is interior or exterior by the sign of φ.
# The vertices are the mesh's boundary nodes (a nearest-node snap of the curve to the grid
# would mislabel a few of them, so φ cannot name them); each is checked to lie within the
# grid's bound of φ = 0. The library row of an interior node is the oracle's row
# times its dual-cell area, so both are compared after dividing by that area.
# The coefficients a and c sit at the edge midpoints, which on a non-uniform grid are no
# nodes: the library reads them from a grid function holding at node j the value at the
# midpoint of the edge behind it. The load is `avgₕ` of a polynomial f of degree 5, which
# both quadratures integrate exactly.
#
# Positive control: the mixed term reads exterior nodes on every grid here, and the
# library differs from the oracle that reads them as 0 instead of by (3.2). The datum `g`
# is read at the vertex, which is off the curve by up to h²/4, so a `g` projected onto the
# curve would differ from the oracle's load.

using Test
using Random
using SparseArrays: SparseMatrixCSC
using Bramble
import Bramble
using Bramble: polygon_spaces
using ..TestUtils: BOX_DISK, disk, ellipse, fg_exterior_reads, fg_hand_norms, fg_library_classes,
                   fg_library_system, fg_lines

isdefined(Main, :FGOracle) || Base.include(Main, joinpath(@__DIR__, "FGOracle.jl"))
const O = Main.FGOracle

a_var(x) = 1 + 0.3 * x[1] * x[2]
c_var(x) = 2 + sin(x[1]) * x[2]
b_var(x) = 0.4 + 0.1 * x[1] - 0.05 * x[2]
d_var(x) = 1 + x[1] - x[2]
q_var(x) = 1 + x[1]^2
f5(x) = 1 + x[1]^2 * x[2]^3 - x[1]^5 + 2 * x[2]^4
g_var(x) = exp(x[1]) * sin(x[2]) + x[1]^3 * x[2]

levelset_mesh(φ, n, unif) = mesh(domain(BOX_DISK, :D => levelset(φ)), (n, n), unif)

# |φ| / |∇φ| at p, the gradient by central differences.
function distance(φ, p)
    x, y, δ = Float64(p[1]), Float64(p[2]), 1e-6
    gx = (φ((x + δ, y)) - φ((x - δ, y))) / 2δ
    gy = (φ((x, y + δ)) - φ((x, y - δ))) / 2δ
    return abs(φ((x, y))) / hypot(gx, gy)
end

# The oracle's labels: 1 where φ < 0, −1 where φ > 0, and 0 at the vertices `Γ`, which
# must lie within `tol` of the curve.
function phi_classes(φ, xs, ys, Γ, tol)
    cls = [φ((x, y)) < 0 ? 1 : -1 for x in xs, y in ys]
    for k in Γ
        j, l = Tuple(k)
        @test distance(φ, (xs[j], ys[l])) <= tol
        cls[k] = 0
    end
    return cls
end

relerr(x, y) = maximum(abs, x - y) / maximum(abs, y)

# The oracle on the library's grid, its labels from φ, both systems with the library's rows
# divided by the dual-cell area, and the zero-exterior oracle.
function compare(Ωₕ, cls, a, b, c, f, g; d = nothing, q = nothing)
    xs, ys = fg_lines(Ωₕ)
    A, F = fg_library_system(Ωₕ, :D, a, b, c, f, g; d = d, q = q, matrix = SparseMatrixCSC)
    Aoracle, Foracle, int = O.fg_system(xs, ys, cls, a, b, c, f, g; d = d, q = q)
    Az = O.fg_system(xs, ys, cls, a, b, c, f, g; d = d, q = q, exterior = :zero)[1]
    ar = O.dual_areas(xs, ys, int)
    return (; A = A ./ ar, F = F ./ ar, Aoracle, Foracle, Az, reads = fg_exterior_reads(cls),
        xs, ys, int)
end

# The vertices' distance to φ = 0: on the closure path (the disk) every crossing is a node,
# to the root finder's precision; on the orbit path (the ellipse at 30°) a vertex is within
# h²/4, h the largest line spacing.
const CASES = (("disk", disk, h -> 1e-12), ("ellipse 30°", ellipse(π / 6), h -> h^2 / 4))

# The oracle's labels on the mesh, the vertices at the bound `tol(h)` of φ = 0.
function mesh_classes(φ, Ωₕ, tol)
    xs, ys = fg_lines(Ωₕ)
    Γ = findall(reshape(Bramble.index_in_marker(Ωₕ, :D_boundary), length(xs), length(ys)))
    h = max(maximum(diff(xs)), maximum(diff(ys)))
    return phi_classes(φ, xs, ys, Γ, tol(h))
end

@testset "Level-set spaces against the F&G oracle" begin
    # `Rₕ` and the norms on the trial space: the norms read Ω̄ₕ as the hand sums do, and the
    # quadratic solve is exact on the inscribed polygon, where `g = uq` at the vertices.
    @testset "Rₕ and norms on the trial space" begin
        Random.seed!(1)
        Ωₕ = levelset_mesh(disk, 20, (false, false))
        cls = mesh_classes(disk, Ωₕ, h -> 1e-12)
        @test cls == fg_library_classes(Ωₕ, :D)
        xs, ys = fg_lines(Ωₕ)
        C = CartesianIndices(cls)
        int = findall(==(1), vec(cls))
        uq(x) = x[1]^2 + x[2]^2 + x[1] + 2 * x[2]
        U, W = polygon_spaces(Ωₕ, :D, uq)
        r = Rₕ(U, g_var)
        @test parent(r) == [g_var((xs[C[k][1]], ys[C[k][2]])) for k in int]
        n, s, m = fg_hand_norms(xs, ys, cls, int, parent(r))
        @test normₕ(r) ≈ n rtol = 1e-13
        @test snorm₁ₕ(r) ≈ s rtol = 1e-13
        @test norm₁ₕ(r) ≈ hypot(n, s) rtol = 1e-13
        @test norminf(r) == m
        A, F = assemble(form(U, W, (w, v) -> innerₕ(-1.0 * Δₕ(w), v)),
            form(W, v -> innerₕ(x -> -4.0, v)))
        e = element(U, A \ F) - Rₕ(U, uq)
        @test normₕ(e) < 1e-9
        @test snorm₁ₕ(e) < 1e-9
        @test norminf(e) < 1e-9
        @test normₕ(Rₕ(U, uq)) > 1   # the positive control: the norm reads the values
        @test_throws ArgumentError Rₕ(W, uq)
        @test_throws ArgumentError normₕ(element(W))
    end

    @testset "$name, n = $n (seed $seed)" for (name, φ, tol) in CASES, n in (20, 40),
        seed in (1,)
        Random.seed!(seed)
        Ωₕ = levelset_mesh(φ, n, (false, false))
        cls = mesh_classes(φ, Ωₕ, tol)
        @test cls == fg_library_classes(Ωₕ, :D)
        r = compare(Ωₕ, cls, a_var, b_var, c_var, f5, g_var; d = d_var, q = q_var)
        @test size(r.A, 1) == count(==(1), cls)
        @test relerr(r.A, r.Aoracle) < 1e-12
        @test relerr(r.F, r.Foracle) < 1e-12
        @test r.reads[1] > 0
        # The positive control: reading the exterior as 0 is visible.
        @test relerr(r.A, r.Az) > 1e-3
        if n == 20
            u = Matrix(r.A) \ r.F
            @test relerr(u, Matrix(r.Aoracle) \ r.Foracle) < 1e-10
        end
    end

    @testset "Ellipse 30°, no mixed term" begin
        Random.seed!(3)
        Ωₕ = levelset_mesh(ellipse(π / 6), 30, (false, false))
        cls = mesh_classes(ellipse(π / 6), Ωₕ, h -> h^2 / 4)
        @test cls == fg_library_classes(Ωₕ, :D)
        zero_(x) = 0.0
        one_(x) = 1.0
        r = compare(Ωₕ, cls, one_, zero_, one_, f5, g_var)
        @test relerr(r.A, r.Aoracle) < 1e-12
        @test relerr(r.F, r.Foracle) < 1e-12
    end
end

end # module
