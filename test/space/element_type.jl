module SpaceElementTypeTests

using Test
using Bramble
using Bramble: Dcₕ, D̃ₕ, D̽ₕ, vector_type, matrix_type, norm₊
using Bramble: Dcᵧ, Dcₓ, D̃ₓ, D̽ᵧ, D̽ₓ, D₋ᵧ, D₋ₓ, Mᵧ, Mₓ, inner₊ᵧ, inner₊ₓ, jumpₓ
using Bramble: norminf, spacings
# Internal since v3.0 (gpena/Bramble.jl#211): defined and documented, not exported.
import Bramble: diff₋ₓ, diff₊ₓ, D₊ₓ, ∇₊ₕ, M₊ₓ, M₊ᵧ
using SparseArrays
using ForwardDiff
include("kronecker_oracle.jl")
using .KroneckerOracle: kronecker_operator_matrix
using Polyester: @batch
using Bramble: CpuSerial, CpuThreaded, CpuPolyester
using Bramble: divₕ, div₊ₕ, divcₕ, diṽₕ, div̽ₕ, curlₕ, curl₊ₕ, curlcₕ, curl̃ₕ, curl̽ₕ
using Bramble: εₕ, εcₕ, ε₊ₕ, ε̽ₕ
using Bramble: hₘᵢₙ, diff₋ₓ, diff₊ₓ, half_spacings, cell_measures

# The element type of the backend survives the whole library.
#
# The backend decides the numeric type: the domain's own eltype does not propagate (a
# `Dual` domain excepted, see the last testset), so a Float32 run is asked for by
# constructing the backend with Float32 array types. From
# there every mesh, grid space, grid function, operator, matrix and inner product must
# stay in that type.
#
# A single Float64 literal anywhere in a formula silently promotes whatever it touches,
# and the promotion is invisible in a Float64 run, which is every other test in this
# suite. `add_half_shift` once multiplied by `0.5` and returned Float64 averaging
# matrices while the rest of the library stayed Float32; nothing failed, the numbers were
# simply in the wrong type. These tests are what makes that visible.

const F32_BACKEND = backend(;
    vector_type = Vector{Float32}, matrix_type = SparseMatrixCSC{Float32, Int}
)

# Bytes the second of two calls allocates, behind a function barrier.
storage_allocs(f::F, args...) where {F} = (f(args...); @allocated f(args...))

@testset "Element type preservation" begin
    @testset "Meshes & spaces" begin
        @test eltype(F32_BACKEND) === Float32

        Ωₕ1 = mesh(domain(interval(0.0f0, 1.0f0)), 11, true; backend = F32_BACKEND)
        Ωₕ2 = mesh(
            domain(interval(0.0f0, 1.0f0) × interval(0.0f0, 1.0f0)),
            (6, 7),
            (true, false);
            backend = F32_BACKEND
        )

        for Ωₕ in (Ωₕ1, Ωₕ2)
            @test eltype(Ωₕ) === Float32
            @test eltype(hₘₐₓ(Ωₕ)) === Float32
            @test eltype(hₘᵢₙ(Ωₕ)) === Float32
        end
        @test eltype(points(Ωₕ1)) === Float32
        @test eltype(spacings(Ωₕ1)) === Float32
        @test eltype(half_spacings(Ωₕ1)) === Float32
        @test eltype(cell_measures(Ωₕ1)) === Float32

        @test eltype(gridspace(Ωₕ1)) === Float32
        @test eltype(gridspace(Ωₕ2, Val(2))) === Float32
    end

    @testset "Functions & operators" begin
        Ωₕ = mesh(
            domain(interval(0.0f0, 1.0f0) × interval(0.0f0, 1.0f0)),
            (6, 7),
            (true, false);
            backend = F32_BACKEND
        )
        Wₕ = gridspace(Ωₕ)
        uₕ = Rₕ(Wₕ, x -> sin(x[1]) * x[2])

        @test eltype(parent(uₕ)) === Float32
        @test eltype(parent(avgₕ(Wₕ, x -> sin(x[1]) * x[2]))) === Float32

        for op in (
            diff₋ₓ, diff₊ₓ, D₋ₓ, D₊ₓ, jumpₓ, Mₓ, M₊ₓ, D̃ₓ, Dcₓ, D̽ₓ, D₋ᵧ, M₊ᵧ, Dcᵧ, D̽ᵧ
        )
            @test eltype(parent(op(uₕ))) === Float32
        end
        for op in (∇ₕ, ∇₊ₕ, D̃ₕ, Dcₕ, D̽ₕ, Mₕ, jumpₕ)
            @test all(g -> eltype(parent(g)) === Float32, op(uₕ))
        end

        # The allocating vector-calculus forms promote the components' element types, and
        # only theirs: an all-Float32 field on a Float64 mesh stays Float32, since this
        # file's backend is Float32 and only that row tells the two rules apart.
        leaves(r) = r isa Tuple ? reduce(vcat, map(leaves, collect(r))) : [r]
        Ω64 = mesh(domain(interval(0.0, 1.0) × interval(0.0, 1.0)), (6, 7), (true, false))
        a32 = element(gridspace(Ω64), Float32)
        Rₕ!(a32, x -> x[1])
        u64 = element(Wₕ, Float64)
        Rₕ!(u64, x -> x[2]^2)
        for op in (
            divₕ, div₊ₕ, divcₕ, diṽₕ, div̽ₕ, curlₕ, curl₊ₕ, curlcₕ, curl̃ₕ, curl̽ₕ,
            εₕ, εcₕ, ε₊ₕ, ε̽ₕ
        )
            @test all(g -> eltype(parent(g)) === Float32, leaves(op((uₕ, uₕ))))
            @test all(g -> eltype(parent(g)) === Float32, leaves(op((a32, a32))))
            @test all(g -> eltype(parent(g)) === Float64, leaves(op((uₕ, u64))))
            @test all(g -> eltype(parent(g)) === Float64, leaves(op((u64, uₕ))))
        end

        # A partially differentiated field: the Dual component carries the result's type,
        # and the partials are the divergence of the derivative field.
        dₕ = Rₕ(Wₕ, x -> ForwardDiff.Dual(x[2]^2, x[2]))
        r = divₕ((uₕ, dₕ))
        @test eltype(parent(r)) === eltype(dₕ)
        @test eltype(r) <: ForwardDiff.Dual
        @test map(y -> ForwardDiff.partials(y, 1), parent(r)) ≈
              parent(divₕ((Rₕ(Wₕ, x -> 0.0f0), Rₕ(Wₕ, x -> x[2]))))
    end

    @testset "Matrix forms" begin
        # The averaging matrices are where the Float64 literal was: every other family
        # was already exact, so a bound on all of them would not have caught it.
        Ωₕ = mesh(
            domain(interval(0.0f0, 1.0f0) × interval(0.0f0, 1.0f0)),
            (6, 7),
            (true, false);
            backend = F32_BACKEND
        )

        for op in (D₋ₓ, D₊ₓ, diff₋ₓ, diff₊ₓ, jumpₓ, Mₓ, M₊ₓ, Mᵧ, M₊ᵧ)
            @test eltype(op(Ωₕ)) === Float32
        end

        # The Kronecker oracle divides by 2 and 4 rather than multiplying by a Float64
        # literal, so its averaging matrices stay Float32 too.
        for op in (Mₓ, M₊ₓ, Mᵧ, M₊ᵧ, Dcₓ)
            @test eltype(kronecker_operator_matrix(Ωₕ, op)) === Float32
        end
    end

    @testset "Inner products & norms" begin
        Ωₕ = mesh(
            domain(interval(0.0f0, 1.0f0) × interval(0.0f0, 1.0f0)),
            (6, 7),
            (true, false);
            backend = F32_BACKEND
        )
        Wₕ = gridspace(Ωₕ)
        uₕ = Rₕ(Wₕ, x -> sin(x[1]) * x[2])
        gₕ = ∇ₕ(uₕ)

        @test innerₕ(uₕ, uₕ) isa Float32
        @test normₕ(uₕ) isa Float32
        @test snorm₁ₕ(uₕ) isa Float32
        @test norm₁ₕ(uₕ) isa Float32
        @test inner₊(uₕ, uₕ) isa Float32
        @test inner₊(gₕ, gₕ) isa Float32
        @test norm₊(gₕ) isa Float32
        @test norminf(uₕ) isa Float32
        @test norminf(gₕ) isa Float32
        @test inner₊ₓ(uₕ, uₕ) isa Float32
        @test inner₊ᵧ(uₕ, uₕ) isa Float32
    end

    # Leaves that differ in element type (gpena/Bramble.jl#1304): elements are stored in the
    # promoted type, whichever leaf comes first, and the Float64 leaf keeps the values `Rₕ`
    # gives on its own scalar space. `eltype` stays the first leaf's.
    @testset "Mixed-type composites" begin
        Ω32 = domain(interval(0.0f0, 1.0f0))
        W32 = gridspace(mesh(Ω32, 11, false; backend = F32_BACKEND))
        W64 = gridspace(mesh(domain(interval(0.0, 1.0)), 11, false))
        third(x) = x / 3
        r64 = parent(Rₕ(W64, third))
        @test eltype(r64) === Float64

        for (V, k, T1) in ((W32 × W64, 2, Float32), (W64 × W32, 1, Float64),
            (W32 × W64 × W32, 2, Float32))
            nl = length(Bramble.leaf_spaces_offsets(V))
            fs = ntuple(_ -> third, nl)
            @test eltype(V) === T1
            @test eltype(typeof(V)) === T1
            @test eltype(parent(element(V))) === Float64
            @test eltype(parent(element(V, 1))) === Float64
            @test eltype(parent(element(V, ones(Float32, ndofs(V))))) === Float64
            u = Rₕ(V, fs)
            @test eltype(parent(u)) === Float64
            @test eltype(parent(Rₕ(V, x -> ntuple(_ -> x[1] / 3, nl)))) === Float64
            @test eltype(parent(avgₕ(V, fs))) === Float64
            @test collect(parent(Bramble.components(u)[k])) == r64
            # Every kind returns the type promoted over all leaves (R18).
            for T in (Float32, Float64)
                v = fill!(element(V, T), 1)
                @test norm(v, "∞") isa Float64
                @test norm(v, "∞") == 1
                @test norm(v, "h") isa Float64
                @test norm(v, "1h") isa Float64
            end
        end

        # Nested: the promotion recurses through an inner composite.
        N = Bramble.CompositeGridSpace(W32 × W32, W64)
        @test eltype(N) === Float32
        @test eltype(parent(element(N))) === Float64

        V32 = W32 × W32
        @test eltype(V32) === Float32
        @test norm(fill!(element(V32, Float32), 1), "∞") isa Float32
        @test eltype(parent(element(V32))) === Float32
        @test eltype(parent(Rₕ(V32, (third, third)))) === Float32

        # The storage type folds over any number of leaves and any nesting: `element` infers
        # and allocates what `element(V, T)` with the type spelled out does, the vector alone.
        # A `map` splatted into `promote_type` failed both from 32 leaves and on these nests.
        W6 = gridspace(mesh(domain(interval(0.0, 1.0)), 6, false))
        W6f = gridspace(mesh(domain(interval(0.0f0, 1.0f0)), 6, false; backend = F32_BACKEND))
        for (V, T) in ((W6^Val(31), Float64), (W6^Val(32), Float64), (W6^Val(40), Float64),
            (Bramble.CompositeGridSpace(W6, Bramble.CompositeGridSpace(W6, W6 × W6)), Float64),
            (Bramble.CompositeGridSpace(W6f × W6f, W6f), Float32),
            (Bramble.CompositeGridSpace(W6f^Val(3), W6f^Val(2)), Float32),
            (Bramble.CompositeGridSpace(Bramble.CompositeGridSpace(W6f × W6f, W6f), W6f),
            Float32))
            @test eltype(parent(@inferred(element(V)))) === T
            @test eltype(parent(@inferred(element(V, 0.0f0)))) === T
            @test storage_allocs(element, V) == storage_allocs(element, V, T)
        end

        # A scalar space stores as its backend does, and a composite of it agrees, even when
        # its weights are of another type.
        m32 = mesh(domain(interval(0.0, 1.0)), 6, false; backend = F32_BACKEND)
        Ww = Bramble.ScalarGridSpace(mesh(W6), Bramble.space_weights(m32))
        @test eltype(parent(element(Ww))) === Float64
        @test eltype(parent(element(Ww × Ww))) === Float64

        # A constrained ghost composite stores as the composite it wraps and its padded one.
        S32 = gridspace(mesh(domain(interval(0.0f0, 1.0f0)), 6, false; backend = F32_BACKEND);
            ghosts = :boundary)
        S64 = gridspace(mesh(domain(interval(0.0, 1.0)), 6, false); ghosts = :boundary)
        C = constrained(S32 × S64,
            u -> (:left => ∂ₙ(u(1)) => 0.0, :right => ∂ₙ(u(1)) => 0.0,
                :left => ∂ₙ(u(2)) => 0.0, :right => ∂ₙ(u(2)) => 0.0))
        @test eltype(parent(element(C))) === Float64
        @test eltype(parent(element(C.space))) === Float64
        @test eltype(parent(element(Bramble.padded_space(C)))) === Float64
    end

    # A `Dual` domain under a policy-only backend (gpena/Bramble.jl#1131): the mesh rebuilds
    # the backend's storage for `Dual`, keeping the policy, and differentiates exactly as a
    # backend built with `Dual` storage does. A float domain keeps the backend it was given.
    @testset "Dual coordinates, policy-only backend" begin
        function _dual_mesh(b, be, u, d)
            Bramble._seed_mesh1d_rng!(1234)
            Ω = d == 1 ? domain(interval(0.0, b)) :
                domain(interval(0.0, b) × interval(0.0, 1.0))
            M = mesh(Ω, ntuple(_ -> 9, d), u; backend = be)
            Bramble._unseed_mesh1d_rng!()
            return M
        end
        function _dual_value(b, be, u, d)
            W = gridspace(_dual_mesh(b, be, u, d))
            uₕ = Rₕ(W, x -> sin(x[1]) * x[d]^2 + x[1])
            A = assemble(form(W, W, (U, V) -> inner₊(∇ₕ(U), ∇ₕ(V))))
            return sum(abs2, parent(D₋ₓ(uₕ))) + sum(abs2, nonzeros(A))
        end
        _dual_backend(T, p) = backend(; vector_type = Vector{T},
            matrix_type = SparseMatrixCSC{T, Int}, policy = p)

        D = typeof(ForwardDiff.Dual(1.3, 1.0))
        for p in (CpuSerial(), CpuThreaded(), CpuPolyester()), d in (1, 2), u in (true, false)
            be = backend(; policy = p)
            @test backend(_dual_mesh(1.3, be, u, d)) === be
            M = _dual_mesh(ForwardDiff.Dual(1.3, 1.0), be, u, d)
            @test typeof(backend(M)) === typeof(_dual_backend(D, p))
            @test eltype(M) === D

            g = ForwardDiff.derivative(b -> _dual_value(b, be, u, d), 1.3)
            r = ForwardDiff.derivative(
                b -> _dual_value(b, _dual_backend(typeof(b), p), u, d), 1.3)
            c = (_dual_value(1.3 + 1e-5, be, u, d) - _dual_value(1.3 - 1e-5, be, u, d)) /
                2e-5
            @test g != 0
            @test isapprox(g, r; rtol = 1e-12)
            @test isapprox(g, c; rtol = 1e-6)
        end

        # Unseeded, a non-uniform axis draws from `Random.default_rng()`, which has no
        # sampler for `Dual`: the draw is in `Float64`, converted.
        for p in (CpuSerial(), CpuThreaded(), CpuPolyester())
            Ω = domain(interval(0.0, ForwardDiff.Dual(1.3, 1.0)) × interval(0.0, 1.0))
            M = mesh(Ω, 7; uniform = (false, true), backend = backend(; policy = p))
            x = points(M(1))
            @test eltype(M) === D
            @test issorted(x) && allunique(x)
            @test first(x) == 0 && last(x) == ForwardDiff.Dual(1.3, 1.0)
            @test all(ForwardDiff.partials(xi, 1) ≈ ForwardDiff.value(xi) / 1.3 for xi in x)
        end
    end
end

end # module SpaceElementTypeTests
