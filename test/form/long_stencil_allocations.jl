module FormLongStencilAllocationsTests

# A stencil of more than `_INLINED_ENTRIES` (32) entries used to leave the unrolled paths:
# `(left..., right...)` over an operand that long runs generically, and `map` over a tuple
# that long collects into a heap vector (gpena/Bramble.jl#853). A warm `assemble!` of a deep
# `Δₕ` allocated up to hundreds of MB per call and spent nearly all of its time concatenating
# stencils. The forms below put a stencil past 32 entries on each of the two paths, and the
# matrix is compared with the runtime composition so a fast path that drops a term fails too.

using Test
using Bramble
using Random
using LinearAlgebra: dot
using ..TestUtils: @test_allocs, seeded_mesh, WITH_3D_TESTS

@testset "Δₕ³ in 2D: 216 entries (#853)" begin
    Wₕ = gridspace(seeded_mesh((9, 8); seed = 774))
    a = form(Wₕ, Wₕ, (u, v) -> innerₕ(Δₕ(Δₕ(Δₕ(u))), v))
    A = assemble(a)
    @test_allocs Bramble.assemble!(A, a)
    u = element(Wₕ, rand(ndofs(Wₕ)))
    w = element(Wₕ, rand(ndofs(Wₕ)))
    @test dot(parent(w), A*parent(u))≈innerₕ(Δₕ(Δₕ(Δₕ(u))), w) rtol=1e-10 atol=1e-12
end

@testset "Δₕ² on both sides in 2D (#853)" begin
    Wₕ = gridspace(seeded_mesh((11, 10); seed = 774))
    a = form(Wₕ, Wₕ, (u, v) -> innerₕ(Δₕ(Δₕ(u)), Δₕ(Δₕ(v))))
    A = assemble(a)
    @test_allocs Bramble.assemble!(A, a)
    u = element(Wₕ, rand(ndofs(Wₕ)))
    w = element(Wₕ, rand(ndofs(Wₕ)))
    @test dot(parent(w), A*parent(u))≈innerₕ(Δₕ(Δₕ(u)), Δₕ(Δₕ(w))) rtol=1e-10 atol=1e-12
end

# Setup used to keep a coordinate, a value and two `sparse!` work slots for each of the
# 1296 product entries a point names, though they name 169 pairs: about 60 KB per point at
# any size (gpena/Bramble.jl#1542). A point's coordinates are now written once per pair,
# leaving the per-entry replay positions (~10.4 KB) as the bulk. `@allocated` sits in a
# function so it measures the call alone; a small form compiles the walk first.
_setup_bytes(a) = @allocated assemble(a)

@testset "Δₕ² both sides setup bytes (#1542)" begin
    bih(u, v) = innerₕ(Δₕ(Δₕ(u)), Δₕ(Δₕ(v)))
    W₀ = gridspace(seeded_mesh((9, 8); seed = 774))
    assemble(form(W₀, W₀, bih))
    Wₕ = gridspace(seeded_mesh((65, 65); seed = 774))
    a = form(Wₕ, Wₕ, bih)
    @test _setup_bytes(a) / ndofs(Wₕ) <= 25_000
end

@testset "linear form of 40 products in 2D (#853)" begin
    Wₕ = gridspace(seeded_mesh((9, 11); seed = 774))
    f = x -> 1.0 + x[1]
    l = form(Wₕ, v -> foldl(+, ntuple(k -> (k + 0.5) * innerₕ(f, v), Val(40))))
    F = assemble(l)
    @test_allocs Bramble.assemble!(F, l)
    @test F≈sum(k -> k + 0.5, 1:40) .* assemble(form(Wₕ, v -> innerₕ(f, v))) rtol=1e-12
end

# Restricted products are walked one at a time (`_each_walk_unit`); past 32 the walk used
# to `map` over them (320 B at 33), and the marker check splatted their labels generically
# (4608 B at 40, 27904 B at 65, #853). A tuple region gives two labels per product, so 33
# products already pass 32 labels (14208 / 23040 / 68416 B at 33 / 40 / 65 before the
# out-of-line label concatenation).
@testset "$n products restricted to $region (#853)" for region in (:boundary, (:boundary, :interior)),
    n in (33, 40, 65)

    Wₕ = gridspace(seeded_mesh((9, 11); seed = 774))
    f = x -> 1.0 + x[1]
    r(v) = Bramble.restrict_to(region, v)
    l = form(Wₕ, v -> foldl(+, ntuple(k -> (k + 0.5) * innerₕ(f, r(v)), Val(n))))
    F = assemble(l)
    @test_allocs Bramble.assemble!(F, l)
    @test F≈sum(k -> k + 0.5, 1:n) .* assemble(form(Wₕ, v -> innerₕ(f, r(v)))) rtol=1e-12
end

WITH_3D_TESTS && @testset "Δₕ² in 3D: 81 entries (#853)" begin
    Wₕ = gridspace(seeded_mesh((7, 6, 5); seed = 774))
    a = form(Wₕ, Wₕ, (u, v) -> innerₕ(Δₕ(Δₕ(u)), v))
    A = assemble(a)
    @test_allocs Bramble.assemble!(A, a)
    u = element(Wₕ, rand(ndofs(Wₕ)))
    w = element(Wₕ, rand(ndofs(Wₕ)))
    @test dot(parent(w), A*parent(u))≈innerₕ(Δₕ(Δₕ(u)), w) rtol=1e-10 atol=1e-12
end

# A shift between two restrictions boxed 46080 B with the `Int` distance that fixes the chain
# below, until a leaf had a `shifted_inner_stencil` method of its own (gpena/Bramble.jl#1594).
# Keep it before that chain: once the chain has compiled, this form reads 0 B either way.
@testset "shift between two restrictions (#1594)" begin
    Ω = domain(interval(0.0, 1.0) × interval(0.0, 1.0), :l => :left, :c => x -> x[1] < 0.5)
    Random.seed!(774)
    Ωₕ = mesh(Ω, (9, 8), (false, false))
    Wₕ = gridspace(Ωₕ)
    a = form(Wₕ, Wₕ,
        (u, v) -> innerₕ(u,
            Bramble.D₊ₓ(Bramble.D₋ₓ(Bramble.restrict_to(
                :c, Bramble.S₋(Bramble.D₊ₓ(Bramble.restrict_to(:l, v)), Val(1)))))))
    A = assemble(a)
    @test_allocs Bramble.assemble!(A, a)

    on_left = vec([i == 1 ? 1.0 : 0.0 for i in 1:9, _ in 1:8])
    in_c = vec([x < 0.5 ? 1.0 : 0.0 for x in points(Ωₕ)[1], _ in 1:8])
    u = element(Wₕ, rand(ndofs(Wₕ)))
    w = element(Wₕ, rand(ndofs(Wₕ)))
    shifted = Bramble.S₋(Bramble.D₊ₓ(element(Wₕ, on_left .* parent(w))), Val(1))
    wᵣ = element(Wₕ, in_c .* parent(shifted))
    @test dot(parent(w), A*parent(u))≈innerₕ(u, Bramble.D₊ₓ(Bramble.D₋ₓ(wᵣ))) rtol=1e-10
end

# Six alternating differences over a restriction boxed on every refill (2344896 B on this
# mesh): the shift distance went down the recursion as `Val(1)` and `Val(-1)` in turn, which
# inference widened to `Any` (gpena/Bramble.jl#1594). Keep this chain the first of its kind in
# the file: once a chain of four or five over the same restriction has compiled, the deep one
# reads 0 B with or without the fix.
@testset "deep chain over a restriction (#1594)" begin
    chain(w) = foldl((a, k) -> isodd(k) ? Bramble.D₋ₓ(a) : Bramble.D₊ₓ(a), 1:6; init = w)
    sides(w) = Bramble.restrict_to(:l, w) + Bramble.restrict_to(:r, w)
    Ω = domain(interval(0.0, 1.0) × interval(0.0, 1.0), :l => :left, :r => :right)
    Random.seed!(774)
    Wₕ = gridspace(mesh(Ω, (9, 8), (false, false)))
    on_sides = vec([i in (1, 9) ? 1.0 : 0.0 for i in 1:9, _ in 1:8])
    u = element(Wₕ, rand(ndofs(Wₕ)))
    w = element(Wₕ, rand(ndofs(Wₕ)))
    uᵣ = element(Wₕ, on_sides .* parent(u))
    wᵣ = element(Wₕ, on_sides .* parent(w))

    test_side = form(Wₕ, Wₕ, (u, v) -> innerₕ(u, chain(sides(v))))
    A = assemble(test_side)
    @test_allocs Bramble.assemble!(A, test_side)
    @test dot(parent(w), A*parent(u))≈innerₕ(u, chain(wᵣ)) rtol=1e-10

    trial_side = form(Wₕ, Wₕ, (u, v) -> innerₕ(chain(sides(u)), v))
    B = assemble(trial_side)
    @test_allocs Bramble.assemble!(B, trial_side)
    @test dot(parent(w), B*parent(u))≈innerₕ(chain(uᵣ), w) rtol=1e-10
end

end # module
