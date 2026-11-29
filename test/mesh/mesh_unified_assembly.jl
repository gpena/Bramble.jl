module MeshUnifiedAssemblyTests

using Test
using LinearAlgebra
using Polyester
using Bramble
using Bramble: change_points!, weights, D₋ₓ, D₊ₓ, Dcₓ, D₋ᵧ, CpuSerial, CpuThreaded,
               CpuPolyester, _unified_mesh, _walk_mesh, _batch_state_type
using ..TestUtils: alloc_test, alloc_ok, WITH_3D_TESTS

# Spaces, assembly and runtime operators on the unified `Mesh{D}` against `Mesh1D`/`MeshnD`
# on the same non-uniform points (gpena/Bramble.jl#787). The old layout is the oracle: both
# run the same arithmetic on the same points, so results are compared with `==`, and every
# refill may allocate no more than the old layout's does in the same process (O18).

nonuniform(n, a) = collect(range(0.0, 1.0; length = n)) .^ (1.2 + 0.2a)
points_for(n, s = 0) = length(n) == 1 ? nonuniform(n[1], 1 + s) :
                       ntuple(d -> nonuniform(n[d], d + s), length(n))
unit_domain(D) = domain(reduce(×, ntuple(_ -> interval(0.0, 1.0), D)))

bilinear(u, v) = inner₊(∇ₕ(u), ∇ₕ(v))
source(x) = sin(sum(x))

# A mesh of each layout under `policy`, moved to the non-uniform points of `n`.
function moved_pair(n, policy)
    Ω, be = unit_domain(length(n)), backend(; policy)
    a, b = mesh(Ω, n; backend = be), _unified_mesh(Ω, n; backend = be)
    change_points!(a, points_for(n))
    change_points!(b, points_for(n))
    return a, b
end

# What a space gives: the matrix, a linear form, a Dirichlet matrix, a matrix-free product
# and three runtime operators, with the bytes of each refill measured after a warm-up.
function results(W)
    F = form(W, W, bilinear)
    u = Rₕ(W, source)
    L = form(W, v -> innerₕ(u, v))
    A, b, Ad = assemble(F), assemble(L), assemble(F; dirichlet = :boundary)
    op = matrix_free_operator(F)
    x, y = collect(range(1.0, 2.0; length = ndofs(W))), zeros(ndofs(W))
    bytes = (matrix = alloc_test(assemble!, A, F), linear = alloc_test(assemble!, b, L),
        dirichlet = alloc_test((M, G) -> assemble!(M, G; dirichlet = :boundary), Ad, F),
        mul = alloc_test(mul!, y, op, x))
    return (; A, b, Ad, y, u = collect(u), dm = collect(D₋ₓ(u)), dp = collect(D₊ₓ(u)),
        dc = collect(Dcₓ(u)), lap = collect(Δₕ(u)), bytes)
end

# The error `f()` throws, or `nothing`.
caught(f) =
    try
        f()
        nothing
    catch e
        e
    end

const STALE = "weights were computed from its mesh before"
stale(e) = e isa ArgumentError && occursin(STALE, e.msg)

function check_layouts(n, policy)
    D = length(n)
    a, b = moved_pair(n, policy)
    Wa = gridspace(a)
    Wb = @inferred gridspace(b)
    @test mesh(Wb) === b
    @test _batch_state_type(typeof(b)) === typeof(_walk_mesh(b))

    old, uni = results(Wa), results(Wb)
    @test size(uni.A) == (prod(n), prod(n))
    @test maximum(abs, old.A) > 1
    @test uni.A == old.A
    @test uni.b == old.b
    @test uni.Ad == old.Ad
    @test uni.y == old.y
    @test uni.u == old.u
    @test maximum(abs, old.dm) > 0.1 && maximum(abs, old.lap) > 0.1
    @test uni.dm == old.dm
    @test uni.dp == old.dp
    @test uni.dc == old.dc
    @test uni.lap == old.lap
    @inferred D₋ₓ(Rₕ(Wb, source))

    # O18: no refill allocates more than the old layout's, so a 0 B one stays 0 B.
    for k in keys(old.bytes)
        @test uni.bytes[k] <= old.bytes[k]
    end
    policy isa CpuSerial && @test all(alloc_ok, uni.bytes)

    # `Ωₕ(2)` is no axis of a 1D mesh: the stencil refuses it before the view would.
    D == 1 && @test_throws ArgumentError D₋ᵧ(Rₕ(Wb, source))

    # The mesh moves after the space was built: the space refuses, as the old one does,
    # and a space built afresh on each moved mesh agrees again, at the same refill bytes.
    Fa, Fb = form(Wa, Wa, bilinear), form(Wb, Wb, bilinear)
    Aa, Ab = assemble(Fa), assemble(Fb)
    change_points!(a, points_for(n, 2))
    change_points!(b, points_for(n, 2))
    @test stale(caught(() -> weights(Wa)))
    @test stale(caught(() -> weights(Wb)))
    @test stale(caught(() -> assemble!(Aa, Fa)))
    @test stale(caught(() -> assemble!(Ab, Fb)))
    old′, uni′ = results(gridspace(a)), results(gridspace(b))
    @test old′.A != old.A
    @test uni′.A == old′.A
    @test uni′.lap == old′.lap
    for k in keys(old′.bytes)
        @test uni′.bytes[k] <= old′.bytes[k]
    end
    return nothing
end

const POLICIES = (CpuSerial(), CpuThreaded(), CpuPolyester())

@testset "Unified mesh: assembly and operators" begin
    @testset "1D, $(nameof(typeof(p)))" for p in POLICIES
        check_layouts((33,), p)
    end

    @testset "2D, $(nameof(typeof(p)))" for p in POLICIES
        check_layouts((17, 13), p)
    end

    # 3D only: built in `slow` and by the nightly run (gpena/Bramble.jl#650).
    WITH_3D_TESTS && @testset "3D, $(nameof(typeof(p)))" for p in POLICIES
        check_layouts((7, 6, 5), p)
    end
end

end # module MeshUnifiedAssemblyTests
