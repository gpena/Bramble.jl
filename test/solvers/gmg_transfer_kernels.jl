module SolversGMGTransferKernelsTests

# The unrolled `coarsen!` interior and the per-line weights of `prolongate!` (#870) against
# the kernels they replaced, kept in gmg_transfer_reference.jl: equal bit for bit, on
# non-uniform meshes, with and without an interior, under the serial and threaded policies,
# on Float64 and on ForwardDiff Dual vectors. 3D meshes run nightly (`TEST_DIMS`, #650).

using Test
using Bramble
using Bramble: GeometricMeshHierarchy, CpuSerial, CpuThreaded
using ForwardDiff: ForwardDiff
using Random: Xoshiro
using ..TestUtils: TEST_DIMS, alloc_ok, alloc_test

isdefined(Main, :GMGTransferReference) ||
    Base.include(Main, joinpath(@__DIR__, "gmg_transfer_reference.jl"))
using Main.GMGTransferReference: GMGTransferReference

const R = GMGTransferReference

# Every shape has an axis of 3 points (no interior coarse point along it) or 5 (one), next
# to longer ones, so the boundary shell and the unrolled interior both run.
const SHAPES = Dict(
    1 => ((3,), (5,), (33,)),
    2 => ((3, 17), (17, 5), (5, 5), (33, 17)),
    3 => ((3, 9, 5), (9, 5, 9), (5, 17, 3)))

# A mesh of `n` points whose axis `d` has the points `t^(1 + d/4)`, `t` uniform on [0, 1].
function _gk_mesh(n, policy)
    D = length(n)
    bk = backend(; policy)
    X = reduce(×, ntuple(_ -> interval(0.0, 1.0), D))
    Ω = mesh(domain(X), D == 1 ? n[1] : n, D == 1 ? false : ntuple(_ -> false, D); backend = bk)
    p = ntuple(d -> collect(range(0.0, 1.0; length = n[d])) .^ (1 + 0.25d), D)
    Bramble.change_points!(Ω, D == 1 ? p[1] : p)
    return Ω
end

struct _GKTag end
_gk_dual(rng, n) = [ForwardDiff.Dual{_GKTag}(randn(rng), randn(rng), randn(rng)) for _ in 1:n]

# Bit for bit, values and partials alike.
_gk_bits(a::AbstractVector{Float64}, b::AbstractVector{Float64}) = isequal(a, b)
_gk_bits(a, b) = isequal(reinterpret(Float64, a), reinterpret(Float64, b))

@testset "gmg transfers: equal the reference" begin
    for D in TEST_DIMS, n in SHAPES[D], policy in (CpuSerial(), CpuThreaded())
        H = GeometricMeshHierarchy(_gk_mesh(n, policy), 2)
        nf, nc = npoints(H[2]), npoints(H[1])
        rng = Xoshiro(870 + nf)
        for (xf, xc) in ((randn(rng, nf), randn(rng, nc)), (_gk_dual(rng, nf), _gk_dual(rng, nc)))
            @testset "$n $(nameof(typeof(policy))) $(eltype(xf))" begin
                T = eltype(xf)
                yc, rc = fill(T(NaN), nc), fill(T(NaN), nc)
                @test coarsen!(yc, H, 2, xf) === yc
                R.coarsen!(rc, H, 2, xf)
                @test !any(isnan, rc) && _gk_bits(yc, rc)
                yf, rf = fill(T(NaN), nf), fill(T(NaN), nf)
                @test prolongate!(yf, H, 2, xc) === yf
                R.prolongate!(rf, H, 2, xc)
                @test !any(isnan, rf) && _gk_bits(yf, rf)
            end
        end
    end
end

# The band kernels split the last axis among any number of bands, empty ones included: the
# union of the bands is the whole transfer, bit for bit.
@testset "gmg transfers: band kernels" begin
    for D in TEST_DIMS, n in SHAPES[D]

        H = GeometricMeshHierarchy(_gk_mesh(n, CpuSerial()), 2)
        Ωf = H[2]
        nf, xs = npoints(Ωf, Tuple), Bramble._gmg_axis_points(Ωf)
        rng = Xoshiro(1870)
        xf, xc = randn(rng, npoints(Ωf)), randn(rng, npoints(H[1]))
        rc, rf = R.coarsen!(zeros(length(xc)), H, 2, xf), R.prolongate!(zeros(length(xf)), H, 2, xc)
        for nbands in (2, 3, 7, last(nf) + 2)
            yc = fill(NaN, length(xc))
            foreach(b -> Bramble._gmg_coarsen_band!(yc, xf, xs, nf, nbands, b), 1:nbands)
            @test _gk_bits(yc, rc)
            yf = fill(NaN, length(xf))
            foreach(b -> Bramble._gmg_inject_band!(yf, xc, nf, nbands, b), 1:nbands)
            for d in 1:D
                foreach(b -> Bramble._gmg_axis_band!(yf, xs[d], nf, d, nbands, b), 1:nbands)
            end
            @test _gk_bits(yf, rf)
        end
    end
end

# `CpuSerial` allocates nothing, and neither does any band of the kernels. `CpuThreaded`
# allocates its task spawns only (the docstrings' promise): as many bytes on the smallest
# mesh as on the largest.
function _gk_bytes(f, policy, n)
    H = GeometricMeshHierarchy(_gk_mesh(n, policy), 2)
    dst, src = f === coarsen! ? (1, 2) : (2, 1)
    return alloc_test(f, ones(npoints(H[dst])), H, 2, ones(npoints(H[src])))
end

@testset "gmg transfers: 0 B once warm" begin
    for D in TEST_DIMS
        n = last(SHAPES[D])
        @testset "$(D)D" begin
            @test alloc_ok(_gk_bytes(coarsen!, CpuSerial(), n))
            @test alloc_ok(_gk_bytes(prolongate!, CpuSerial(), n))
            H = GeometricMeshHierarchy(_gk_mesh(n, CpuSerial()), 2)
            nf, xs = npoints(H[2], Tuple), Bramble._gmg_axis_points(H[2])
            xf, xc = ones(npoints(H[2])), ones(npoints(H[1]))
            for b in 1:2
                @test alloc_ok(alloc_test(Bramble._gmg_coarsen_band!, xc, xf, xs, nf, 2, b))
                @test alloc_ok(alloc_test(Bramble._gmg_axis_band!, xf, xs[D], nf, D, 2, b))
            end
            for f in (coarsen!, prolongate!)
                @test _gk_bytes(f, CpuThreaded(), first(SHAPES[D])) == _gk_bytes(f, CpuThreaded(), n)
            end
        end
    end
end

end # module SolversGMGTransferKernelsTests
