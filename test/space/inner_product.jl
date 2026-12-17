module SpaceInnerProductTests

using Test
using Bramble
using Bramble: norm₊
using Bramble: D₋ᵧ, D₋ₓ, cell_measure, indices, inner₊ᵧ, inner₊₂, inner₊ₓ, norminf
using Bramble: set_points!, weights
using LinearAlgebra: norm
using Random: Random
using Supposition
using ForwardDiff
using ..TestUtils: WITH_SLOW_TESTS, WITH_3D_TESTS, TEST_DIMS, @test_allocs, _nonuniform_points
using ..TestUtils: _backward_spacing_oracle, _half_spacing_oracle, bits_eq
using ..TestUtils: _Const, _x1, _x2, _x3, _one_plus_x1, _x1_plus_x2, _sin_x1_times_x2
using ..TestUtils: FIELD_VAL_KW, POSITIVE_H_KW, refuses, setup_test_grid, thrown, valid_interior_range

@testset "Inner products & norms" begin
    for D in TEST_DIMS
        dims, Wh, u = setup_test_grid(Val(D))

        # normₕ of the all-ones element is `sqrt(<domain measure>)` in every dimension --
        # asserted against the named measure in the per-dimension testsets below.
        if D == 1
            @test norm₊(D₋ₓ(u)) ≈ 0.0
        end

        u .= 1.0
        der = ∇ₕ(u)

        if D == 1
            @test norm(der[valid_interior_range(1, dims)...]) ≈ 0.0
        else
            for i in 1:D
                dd = reshape(der[i], dims)
                @views ee = dd[valid_interior_range(i, dims)...]
                @test norm(ee) ≈ 0.0
            end
        end

        wf(x, i) = x[i]
        for dimension in 1:D
            Rₕ!(u, Base.Fix2(wf, dimension))
            der = ∇ₕ(u)

            if D == 1
                @views ee = der[valid_interior_range(1, dims)...]
                @test norm(ee .- 1.0) ≈ 0.0
            else
                for i in 1:D
                    dd = reshape(der[i].data, dims)
                    @views ee = dd[valid_interior_range(i, dims)...]
                    expected_value = i != dimension ? 0.0 : 1.0
                    @test norm(ee .- expected_value) ≈ 0.0
                end
            end
        end
    end

    @testset "1D" begin
        dims_1d, Wₕ_1d, u1 = setup_test_grid(Val(1))
        domain_length = 5.0 # Domain is [-1, 4]

        u2 = u1 * 2.0
        u3 = similar(u1)
        Rₕ!(u3, x->x)

        @testset "innerₕ" begin
            # (1, 2) = ∫ 1*2 dx = 2 * length = 2 * 5 = 10
            @test innerₕ(u1, u2) ≈ 2.0 * domain_length

            # ||1||² = ∫ 1*1 dx = length = 5
            @test innerₕ(u1, u1) ≈ domain_length
            @test normₕ(u1) ≈ sqrt(domain_length)
        end

        @testset "inner₊" begin
            # In 1D, inner₊ should equal inner₊ₓ
            @test inner₊(u1, u2) ≈ inner₊ₓ(u1, u2)

            # The test grid is nonuniform, but for constant functions, the integral should still yield the exact measure.
            @test inner₊(u1, u2) ≈ 2.0 * domain_length

            res_tuple = inner₊(u1, u3, Tuple)
            @test res_tuple isa NTuple{1, Float64}
            @test res_tuple[1] ≈ inner₊ₓ(u1, u3)

            @test norm₊(u1)^2 ≈ inner₊(u1, u1)
        end

        @testset "norm₁ₕ" begin
            # For u(x) = 2x, u'(x) = 2.
            Rₕ!(u1, x->2x)
            # |u|²_1h = ||∇u||²₊ ≈ ∫ (2)^2 dx = 4 * length = 4 * 5 = 20
            @test snorm₁ₕ(u1)^2 ≈ 4.0 * domain_length
        end
    end

    @testset "2D" begin
        dims_2d, Wₕ_2d, u1 = setup_test_grid(Val(2))
        domain_area = 25.0 # Domain is [-1, 4] x [-1, 4]

        u2 = u1 * 2.0
        ux = similar(u1)
        uy = similar(u1)
        Rₕ!(ux, x->x[1])
        Rₕ!(uy, x->x[2])

        @testset "L² and modified L²" begin
            # (1, 2) = ∫∫ 1*2 dx dy = 2 * area = 50
            @test innerₕ(u1, u2) ≈ 2.0 * domain_area
            @test normₕ(u1) ≈ sqrt(domain_area)

            # Test sum of directional components
            @test inner₊(ux, uy) ≈ inner₊ₓ(ux, uy) + inner₊ᵧ(ux, uy)
        end

        @testset "Tuple methods" begin
            res_tuple = inner₊(ux, uy, Tuple)
            @test res_tuple isa NTuple{2, Float64}
            @test res_tuple[1] ≈ inner₊ₓ(ux, uy)
            @test res_tuple[2] ≈ inner₊ᵧ(ux, uy)

            U = (ux, uy)
            V = (u1, u2)
            expected = inner₊ₓ(ux, u1) + inner₊ᵧ(uy, u2)
            @test inner₊(U, V) ≈ expected
        end

        @testset "norm₁ₕ" begin
            # For u(x,y) = x + 2y, ∇u = (1, 2)
            Rₕ!(u1, x -> x[1] + 2*x[2])

            expected_value_snorm = sum(
                i^2 * sum(Bramble.weights(Wₕ_2d, Bramble.Innerplus(), i)) for i in 1:2
            )
            @test snorm₁ₕ(u1)^2 ≈ expected_value_snorm
        end
    end

    # 3D only: it builds a 3D mesh, so it runs in `slow` (nightly), not in `unit` (#650).
    WITH_3D_TESTS && @testset "3D" begin
        dims_3d, Wₕ_3d, u1 = setup_test_grid(Val(3))
        domain_volume = 125.0 # Domain is [-1, 4]³

        u2 = u1 * 2.0
        uz = similar(u1)
        Rₕ!(uz, _x3)

        @testset "L² and modified L²" begin
            @test innerₕ(u1, u2) ≈ 2.0 * domain_volume
            @test normₕ(u1) ≈ sqrt(domain_volume)
            @test inner₊(u1, uz) ≈ inner₊ₓ(u1, uz) + inner₊ᵧ(u1, uz) + inner₊₂(u1, uz)
        end

        @testset "norm₁ₕ" begin
            # For u(x,y,z) = x+2y+3z, ∇u = (1, 2, 3)
            Rₕ!(u1, x -> x[1] + 2x[2] + 3x[3])
            expected_value_snorm = sum(
                i^2 * sum(Bramble.weights(Wₕ_3d, Bramble.Innerplus(), i)) for i in 1:3
            )

            @test snorm₁ₕ(u1)^2 ≈ expected_value_snorm
        end
    end
end

# The formulas the `inner₊ᵧ` and `norm₁ₕ` docstrings state, on non-uniform meshes (an
# equispaced one would not tell `h_{x,i+1/2} h_{y,j}` from `h_{x,i} h_{y,j+1/2}`).
@testset "inner₊ᵧ weight and norm₁ₕ formula" begin
    # Non-uniform points of [0, 1], from step sizes that do not repeat.
    steps(n) = [1.0 + 0.7 * sin(2.3k) ^ 2 for k in 1:(n - 1)]

    @testset "inner₊ᵧ hand sum, 2D" begin
        nx, ny = 5, 4
        Ωₕ = mesh(domain(interval(0.0, 1.0) × interval(0.0, 1.0)), (nx, ny), (false, false))
        set_points!(Ωₕ(1), _nonuniform_points(steps(nx)))
        set_points!(Ωₕ(2), _nonuniform_points(steps(ny)))
        Wₕ = gridspace(Ωₕ)
        u = Rₕ(Wₕ, x -> sin(3x[1]) + x[2]^2)
        v = Rₕ(Wₕ, x -> cos(x[1]) * x[2] + 1.0)
        U = reshape(parent(u), nx, ny)
        V = reshape(parent(v), nx, ny)

        # `h_{y,j}` is the backward spacing, zero at `j = 1`; `h_{x,i+1/2}` the cell measure.
        hy(j) = j == 1 ? 0.0 : spacing(Ωₕ(2), j)
        expected = sum(
            cell_measure(Ωₕ(1), i) * hy(j) * U[i, j] * V[i, j] for i in 1:nx, j in 1:ny
        )
        @test inner₊ᵧ(u, v) ≈ expected

        # The weight `inner₊ₓ` has, `h_{x,i} h_{y,j+1/2}`, gives another number here.
        swapped = sum(
            (i == 1 ? 0.0 : spacing(Ωₕ(1), i)) * cell_measure(Ωₕ(2), j) * U[i, j] * V[i, j]
        for i in 1:nx, j in 1:ny
        )
        @test !isapprox(inner₊ᵧ(u, v), swapped; rtol = 1.0e-3)
    end

    @testset "norm₁ₕ² = normₕ² + norm₊(∇ₕ u)², $(D)D" for D in 1:(WITH_3D_TESTS ? 3 : 2)
        ns = (6, 5, 4)[1:D]
        Ω = domain(reduce(×, ntuple(_ -> interval(0.0, 1.0), Val(D))))
        Ωₕ = mesh(Ω, ns, ntuple(_ -> false, Val(D)))
        for d in 1:D
            set_points!(Ωₕ(d), _nonuniform_points(steps(ns[d])))
        end
        Wₕ = gridspace(Ωₕ)
        u = Rₕ(Wₕ, x -> sum(sin(3d * x[d]) + x[d]^2 for d in 1:D))

        grad = norm₊(∇ₕ(u))^2
        @test grad > 0
        @test norm₁ₕ(u)^2 ≈ normₕ(u)^2 + grad
    end
end

# Runtime `inner₊(uₕ, vₕ, Val(S))` for every staggered set `S ⊆ 1:D`
# (`innerₕ`, `inner₊ₓ`, `inner₊ᵧ` and `inner₊₂` are the `S = ()` and singleton cases,
# aliases sharing this implementation). Every other `S`, a pair or the full `1:D` set,
# reduces against the lazy `SeparableWeights` that `weights(Wₕ, Val(S))` returns.
@testset "inner₊ on every staggered set (#234)" begin
    # A weight for `S`, built directly from `spacing`/`cell_measure` rather than from
    # `weights`/`SpaceWeights`: entry `I` is the product, over every axis `d`, of the
    # backward spacing at `I[d]` (zeroed at `I[d] == 1`, where a backward difference has no
    # stencil) when `d ∈ S`, and the cell-measure factor otherwise -- the same formula
    # `weights(Wₕ, Val(S))`'s own docstring states, re-derived here rather than trusted.
    function hand_weights(Ωₕ, S, ::Val{D}) where {D}
        dims = npoints(Ωₕ, Tuple)
        w = Vector{Float64}(undef, prod(dims))
        li = LinearIndices(dims)
        for I in CartesianIndices(dims)
            p = 1.0
            for d in 1:D
                p *= if d in S
                    I[d] == 1 ? 0.0 : spacing(Ωₕ(d), I[d])
                else
                    cell_measure(Ωₕ(d), I[d])
                end
            end
            w[li[I]] = p
        end
        return w
    end

    all_subsets(D) = Tuple(
        Tuple(d for d in 1:D if ((m >> (d - 1)) & 1) == 1) for m in 0:(2 ^ D - 1)
    )

    # 3D only: it builds a 3D mesh, so it runs in `slow` (nightly), not in `unit` (#650).
    WITH_3D_TESTS && @testset "3D: all 8 sets" begin
        Ωₕ = mesh(domain(interval(0.0, 1.0) × interval(0.0, 2.0) × interval(0.0, 3.0)),
            (6, 5, 4), (true, false, true))
        Wₕ = gridspace(Ωₕ)
        u = Rₕ(Wₕ, x -> x[1] + 2x[2] - x[3])
        v = Rₕ(Wₕ, x -> 1.0 + x[1] * x[3])

        for S in all_subsets(3)
            w = hand_weights(Ωₕ, S, Val(3))
            expected = sum(parent(u) .* w .* parent(v))
            @test inner₊(u, v, Val(S)) ≈ expected
        end
    end

    @testset "2D: all 4 sets" begin
        Ωₕ = mesh(domain(interval(0.0, 1.0) × interval(0.0, 1.5)), (7, 6), (false, true))
        Wₕ = gridspace(Ωₕ)
        u = Rₕ(Wₕ, x -> sin(x[1]) + x[2])
        v = Rₕ(Wₕ, x -> cos(x[2]))

        for S in all_subsets(2)
            w = hand_weights(Ωₕ, S, Val(2))
            expected = sum(parent(u) .* w .* parent(v))
            @test inner₊(u, v, Val(S)) ≈ expected
        end

        # An S that is not a repeat-free subset of 1:D throws the symbolic twin's
        # ArgumentError, for a pair and a singleton alike.
        @test_throws ArgumentError inner₊(u, v, Val((1, 3)))
        @test_throws ArgumentError inner₊(u, v, Val((0, 2)))
        @test_throws ArgumentError inner₊(u, v, Val((1, 1)))
        @test_throws ArgumentError inner₊(u, v, Val((1, 2, 3)))
        @test_throws ArgumentError inner₊(u, v, Val((3,)))
        @test_throws ArgumentError weights(Wₕ, Val((1, 3)))
    end

    # 3D only: it builds a 3D mesh, so it runs in `slow` (nightly), not in `unit` (#650).
    WITH_3D_TESTS && @testset "Alias identities" begin
        Ωₕ = mesh(domain(interval(0.0, 1.0) × interval(0.0, 1.0) × interval(0.0, 1.0)),
            (5, 4, 6), (true, true, false))
        Wₕ = gridspace(Ωₕ)
        u = Rₕ(Wₕ, x -> x[1] * x[2] + x[3])
        v = Rₕ(Wₕ, _Const(1.0))

        @test inner₊(u, v, Val(())) === innerₕ(u, v)
        @test inner₊(u, v, Val((1,))) === inner₊ₓ(u, v)
        @test inner₊(u, v, Val((2,))) === inner₊ᵧ(u, v)
        @test inner₊(u, v, Val((3,))) === inner₊₂(u, v)
    end

    @testset "markers masking" begin
        S = interval(0.0, 1.0) × interval(0.0, 1.0)
        Ωₕ = mesh(domain(S, :bottom => :bottom, :left => :left), (6, 6), (true, true))
        Wₕ = gridspace(Ωₕ)
        u = Rₕ(Wₕ, _Const(1.0))
        v = Rₕ(Wₕ, _Const(1.0))

        w12 = weights(Wₕ, Val((1, 2)))
        mask = Bramble.index_in_marker(Ωₕ, :bottom)
        byhand = sum(w12[i] for i in eachindex(w12) if mask[i])
        @test inner₊(u, v, Val((1, 2)); markers = (:bottom,)) ≈ byhand

        mask2 = Bramble.index_in_marker(Ωₕ, :bottom) .| Bramble.index_in_marker(Ωₕ, :left)
        byhand2 = sum(w12[i] for i in eachindex(w12) if mask2[i])
        @test inner₊(u, v, Val((1, 2)); markers = (:bottom, :left)) ≈ byhand2

        @test inner₊(u, v, Val((1, 2)); markers = ()) == inner₊(u, v, Val((1, 2)))
    end

    @testset "Zero allocation, 2D subsets" begin
        Ωₕ = mesh(domain(interval(0.0, 1.0) × interval(0.0, 1.0)), (6, 5), (true, true))
        Wₕ = gridspace(Ωₕ)
        u = Rₕ(Wₕ, _x1)
        v = Rₕ(Wₕ, _Const(1.0))

        @test_allocs inner₊(u, v, Val(()))
        @test_allocs inner₊(u, v, Val((1,)))
        @test_allocs inner₊(u, v, Val((2,)))
    end

    # 3D only: it builds a 3D mesh, so it runs in `slow` (nightly), not in `unit` (#650).
    WITH_3D_TESTS && @testset "Zero allocation, empty and singletons" begin
        Ωₕ = mesh(domain(interval(0.0, 1.0) × interval(0.0, 1.0) × interval(0.0, 1.0)),
            (6, 5, 4), (true, true, true))
        Wₕ = gridspace(Ωₕ)
        u = Rₕ(Wₕ, _x1)
        v = Rₕ(Wₕ, _Const(1.0))

        @test_allocs inner₊(u, v, Val(()))
        @test_allocs inner₊(u, v, Val((1,)))
        @test_allocs inner₊(u, v, Val((2,)))
        @test_allocs inner₊(u, v, Val((3,)))
    end

    # The Polyester hook, never the Cartesian loop.
    @testset "CpuPolyester takes Polyester hook (#190)" begin
        # `inner₊(uₕ, vₕ, Val(S))` passes `execution_policy(space(uₕ))` through to the
        # policy-dispatched `_dot`/`_dot_masked` (`src/space/dot_kernels.jl`):
        # `CpuSerial`/`CpuThreaded` fall through to the plain methods (positive control
        # below); `CpuPolyester` must reach the `_batch_dot`/`_batch_dot_masked` hook and
        # its "Polyester not loaded" error for a `SeparableWeights`, without ever running
        # this file's Cartesian loop. A `CpuPolyester` grid space
        # cannot be built at all without Polyester (`space_weights` itself needs the
        # policy-dispatched sweep), so this calls `_dot`/`_dot_masked` directly rather than
        # constructing one.
        u = [1.0, 2.0, 3.0, 4.0]
        v = [2.0, 2.0, 2.0, 2.0]
        w = Bramble.SeparableWeights{2, Float64, Vector{Float64}}(
            ([1.0, 2.0], [0.5, 4.0]), (2, 2)
        )
        mask = BitVector([true, false, true, false])

        let
            expected = Bramble._dot(u, w, v)
            @test Bramble._dot(Bramble.CpuSerial(), u, w, v) == expected
            @test Bramble._dot(Bramble.CpuThreaded(), u, w, v) == expected
            expected_m = Bramble._dot_masked(u, w, v, mask)
            @test Bramble._dot_masked(Bramble.CpuSerial(), u, w, v, mask) == expected_m
            @test Bramble._dot_masked(Bramble.CpuThreaded(), u, w, v, mask) == expected_m

            # A process that loaded Polyester earlier (a probe, `polyester_parity.jl`) has
            # the extension's hooks, which then must return the plain sums instead.
            if Base.get_extension(Bramble, :BramblePolyesterExt) === nothing
                err = thrown(() -> Bramble._dot(Bramble.CpuPolyester(), u, w, v))
                @test err isa ArgumentError
                @test occursin("Polyester", err.msg)
                err_m = thrown(() -> Bramble._dot_masked(Bramble.CpuPolyester(), u, w, v, mask))
                @test err_m isa ArgumentError
                @test occursin("Polyester", err_m.msg)
            else
                @test Bramble._dot(Bramble.CpuPolyester(), u, w, v) == expected
                @test Bramble._dot_masked(Bramble.CpuPolyester(), u, w, v, mask) == expected_m
            end
        end
    end
end

@testset "inner₊ direction selector (#341)" begin
    Ωₕ = mesh(domain(interval(0.0, 1.0) × interval(0.0, 2.0)), (7, 6), (false, false))
    Wₕ = gridspace(Ωₕ)
    u = Rₕ(Wₕ, x -> x[1]^2 + 0.5x[2])
    v = Rₕ(Wₕ, _sin_x1_times_x2)

    @testset "Numeric selector matches the aliases" begin
        @test inner₊(u, v, :x) == inner₊ₓ(u, v)
        @test inner₊(u, v, 1) == inner₊ₓ(u, v)
        @test inner₊(u, v, :y) == inner₊ᵧ(u, v)
        @test inner₊(u, v, 2) == inner₊ᵧ(u, v)

        # `markers` still threads through the selector spelling.
        S = interval(0.0, 1.0) × interval(0.0, 2.0)
        Ωm = mesh(domain(S, :bottom => :bottom), (6, 6), (true, true))
        Wm = gridspace(Ωm)
        um = Rₕ(Wm, _Const(1.0))
        vm = Rₕ(Wm, _Const(1.0))
        @test inner₊(um, vm, :x; markers = (:bottom,)) ≈
              inner₊ₓ(um, vm; markers = (:bottom,))
    end

    @testset "Numeric selector errors" begin
        @test_throws BoundsError inner₊(u, v, 0)
        @test_throws BoundsError inner₊(u, v, 4)
        @test_throws ArgumentError inner₊(u, v, :w)
    end

    # Agrees with the coordinate aliases.
    @testset "Symbolic selector, in a form" begin
        a1 = assemble(form(Wₕ, Wₕ, (uu, vv) -> inner₊(D₋ₓ(uu), D₋ₓ(vv), :x)))
        a2 = assemble(form(Wₕ, Wₕ, (uu, vv) -> inner₊ₓ(D₋ₓ(uu), D₋ₓ(vv))))
        @test a1 == a2

        b1 = assemble(form(Wₕ, Wₕ, (uu, vv) -> inner₊(D₋ᵧ(uu), D₋ᵧ(vv), 2)))
        b2 = assemble(form(Wₕ, Wₕ, (uu, vv) -> inner₊ᵧ(D₋ᵧ(uu), D₋ᵧ(vv))))
        @test b1 == b2
    end

    @testset "Symbolic selector errors" begin
        @test_throws BoundsError form(Wₕ, Wₕ, (uu, vv) -> inner₊(D₋ₓ(uu), D₋ₓ(vv), 0))
        @test_throws ArgumentError form(Wₕ, Wₕ, (uu, vv) -> inner₊(D₋ₓ(uu), D₋ₓ(vv), :w))
    end

    # Follows the vectorial aliases' protocol.
    @testset "Destructuring and indexing (#340)" begin
        ix, iy, iz = inner₊
        @test (ix, iy, iz) === (inner₊ₓ, inner₊ᵧ, inner₊₂)
        @test inner₊[1] === inner₊ₓ && inner₊[2] === inner₊ᵧ && inner₊[3] === inner₊₂
        @test inner₊[:x] === inner₊ₓ && inner₊[:y] === inner₊ᵧ && inner₊[:z] === inner₊₂
        @test length(inner₊) == 3
        @test firstindex(inner₊) == 1 && lastindex(inner₊) == 3
        @test collect(inner₊) == [inner₊ₓ, inner₊ᵧ, inner₊₂]

        @test_throws BoundsError inner₊[4]
        @test_throws ArgumentError inner₊[:w]

        second(V) = V[2]
        @test only(Base.return_types(second, (typeof(inner₊),))) === typeof(inner₊ᵧ)
        second(inner₊)
        @test (@allocated second(inner₊)) == 0
    end
end

# The unmasked `_dot` on a `SeparableWeights` walks axis-1 lines with a hoisted product of
# the other axes' factors, so it sums in a different order from a plain sum over the
# collected weights. Checked on non-uniform meshes in every dimension and element type.
@testset "SeparableWeights _dot vs dense" begin
    unit(T) = interval(zero(T), one(T))
    for (T, rtol) in ((Float64, 1e-12), (Float32, 1.0f-5))
        Ωs = (mesh(domain(unit(T)), 37, false),
            mesh(domain(unit(T) × unit(T)), (31, 17), (false, false)),
            (WITH_3D_TESTS ?
             (mesh(domain(unit(T) × unit(T) × unit(T)), (9, 8, 7), (false, false, false)),) :
             ())...)
        for Ωₕ in Ωs
            Wₕ = gridspace(Ωₕ)
            u = Rₕ(Wₕ, x -> 1 + sum(sin, x))
            v = Rₕ(Wₕ, x -> 2 - prod(x))
            dense(w) = sum(parent(u) .* collect(w) .* parent(v))

            @test innerₕ(u, v) ≈ dense(Bramble.weights(Wₕ, Bramble.Innerh())) rtol = rtol
            for d in 1:dim(Wₕ)
                @test inner₊(u, v, Val((d,))) ≈
                      dense(Bramble.weights(Wₕ, Bramble.Innerplus(), d)) rtol = rtol
            end
            @test innerₕ(u, v) === innerₕ(u, v)
            @test inner₊ₓ(u, v) === inner₊ₓ(u, v)
        end
    end
end

# The masked separable dots walk axis-1 lines (`_masked_line_dot`): each marked index reads
# `factors[1]` by its offset in the line, with the line's transverse factors looked up once.
# For real data the sum must match, bit for bit, a walk that rebuilds every weight through
# `CartesianIndices`, over the whole mask (serial) and over each band of words (threaded),
# with random factors, so every axis is non-uniform. Masks: random, sparse with zero words,
# a whole axis-1 line, a union of two, and an empty one. Axes of length 1 are included.
# Complex data rounds per policy (`_masked_madd`); the next testset pins it.
@testset "SeparableWeights masked line walk" begin
    rng = Random.Xoshiro(872)
    function cart_walk(u, w, v, mask, words, ::Type{T}) where {T}
        cart = CartesianIndices(w.dims)
        s = zero(T)
        for widx in words
            word = Bramble._mask_word(mask, widx)
            while word != zero(UInt64)
                i = (widx - 1) * 64 + trailing_zeros(word) + 1
                s = muladd(conj(T(u[i])) * T(v[i]), T(w[cart[i]]), s)
                word &= word - 1
            end
        end
        return s
    end
    shapes = ((150,), (37, 29), (1, 70), (70, 1), (9, 8, 7), (5, 1, 33))
    for (Tw, Tu) in ((Float64, Float64), (Float32, Float32), (Float32, Float64)), dims in shapes

        D = length(dims)
        n = prod(dims)
        w = Bramble.SeparableWeights{D, Tw, Vector{Tw}}(
            ntuple(d -> rand(rng, Tw, dims[d]) .+ Tw(1 // 2), D), dims)
        u = rand(rng, Tu, n)
        v = rand(rng, Tu, n)
        T = promote_type(Tu, Tw)
        sparse = falses(n)
        sparse[1:min(n, 3)] .= true
        sparse[n] = true
        line = falses(n)
        line[(n - dims[1] + 1):n] .= true
        a = Random.bitrand(rng, n)
        masks = (a, sparse, line, Bramble.MarkedIndicesUnion((a, sparse)), falses(n))
        for mask in masks
            words = 1:Bramble._mask_nwords(mask)
            @test Bramble._dot_masked(u, w, v, mask) === cart_walk(u, w, v, mask, words, T)
            for nchunks in (2, 3)
                for k in 1:nchunks
                    band = Bramble._band_range(words, nchunks, k)
                    @test Bramble._dot_masked_band(u, w, v, mask, words, nchunks, k) ===
                          cart_walk(u, w, v, mask, band, T)
                end
            end
        end
    end
end

# Complex masked sums keep the bits each policy had before the line walk (#872), pinned as
# a hash of every sum's bits: the serial `_dot_masked`, the threaded bands and, with
# Polyester loaded at 2 threads, the `CpuPolyester` sum, whose bands run on `@batch`'s
# `PtrArray`s, as no direct call does. The pins come from the kernels before #872,
# which read each weight as `w[CartesianIndices(w.dims)[i]]`. `ComplexF64` sums round each
# policy its own way there (unfused under `CpuPolyester`; serially, fused only in 3D over
# `Float64` weights and even there unfused when both data vectors are complex and neither
# is `ComplexF64`), so a single complex `muladd` cannot match all three.
@testset "Complex masked dots keep bits" begin
    fnv(h::UInt64, x::Float64) = (h ⊻ reinterpret(UInt64, x)) * 0x00000100000001b3
    fnv(h::UInt64, x::Float32) = (h ⊻ UInt64(reinterpret(UInt32, x))) * 0x00000100000001b3
    fnv(h::UInt64, z::Complex) = fnv(fnv(h, real(z)), imag(z))
    fr(i) = (i * 0.6180339887498949) % 1.0 + 0.25
    batch = Base.get_extension(Bramble, :BramblePolyesterExt) !== nothing &&
            Threads.nthreads() == 2
    pin = Dict(:serial => 0xcbf29ce484222325, :threaded => 0xcbf29ce484222325,
        :polyester => 0xcbf29ce484222325)
    C64, C32, C16 = ComplexF64, ComplexF32, ComplexF16
    cases = ((Float64, C64, C64, (150,)), (Float64, C64, C64, (37, 29)),
        (Float64, C64, C64, (9, 8, 7)), (Float32, C64, C64, (9, 8, 7)),
        (Float32, C32, C32, (37, 29)), (Float64, C32, C32, (9, 8, 7)),
        (Float64, C16, C16, (9, 8, 7)), (Float64, C64, C32, (9, 8, 7)),
        (Float64, Float32, C32, (9, 8, 7)))
    for (Tw, Tu, Tv, dims) in cases
        D = length(dims)
        n = prod(dims)
        w = Bramble.SeparableWeights{D, Tw, Vector{Tw}}(
            ntuple(d -> [Tw(fr(11k + d) + 0.5) for k in 1:dims[d]], D), dims)
        u = [Tu <: Complex ? Tu(Complex(fr(i), fr(3i + 1))) : Tu(fr(i)) for i in 1:n]
        v = [Tv(Complex(fr(5i + 2), fr(7i + 3))) for i in 1:n]
        m1 = BitVector([(i % 3 == 0) | (i % 7 == 1) for i in 1:n])
        m2 = falses(n)
        m2[(n - dims[1] + 1):n] .= true
        for mask in (m1, m2, Bramble.MarkedIndicesUnion((m1, m2)))
            ax = 1:Bramble._mask_nwords(mask)
            pin[:serial] = fnv(pin[:serial], Bramble._dot_masked(u, w, v, mask))
            for k in 1:2
                pin[:threaded] = fnv(pin[:threaded],
                    Bramble._dot_masked_band(u, w, v, mask, ax, 2, k))
            end
            batch || continue
            pin[:polyester] = fnv(pin[:polyester],
                Bramble._dot_masked(Bramble.CpuPolyester(), u, w, v, mask))
        end
    end
    @test pin[:serial] === 0x62a3a2439f739ef1
    @test pin[:threaded] === 0xd0cab97172792c91
    batch && @test pin[:polyester] === 0x5750f231a9e51610
end

# `snorm₁ₕ` walks axis-1 lines too: for d = 1 each line runs over i₁ ≥ 2, for d ≥ 2 it
# skips the lines with I_d = 1 and scales the undivided line sum by the hoisted
# `inv(h[I_d])²`. Checked against the dense backward difference weighted by the collected
# `Innerplus` weights, on non-uniform meshes and on degenerate axes of one or two points.
@testset "snorm₁ₕ line walk vs dense" begin
    unit(T) = interval(zero(T), one(T))
    function dense_snorm_sq(u)
        Wₕ = Bramble.space(u)
        Ωₕ = mesh(Wₕ)
        dims = npoints(Ωₕ, Tuple)
        D = length(dims)
        U = reshape(parent(u), dims)
        return sum(1:D) do d
            h = Bramble.backward_spacings_for_derivative(Ωₕ(d))[2:end]
            W = reshape(collect(Bramble.weights(Wₕ, Bramble.Innerplus(), d)), dims)
            δ = diff(U; dims = d) ./ reshape(h, ntuple(k -> k == d ? length(h) : 1, D))
            sum(selectdim(W, d, 2:dims[d]) .* δ .^ 2)
        end
    end
    for (T, rtol) in ((Float64, 1e-12), (Float32, 1.0f-5))
        Ωs = (mesh(domain(unit(T)), 37, false),
            mesh(domain(unit(T) × unit(T)), (31, 17), (false, false)),
            (WITH_3D_TESTS ?
             (mesh(domain(unit(T) × unit(T) × unit(T)), (9, 8, 7), (false, false, false)),) :
             ())...)
        for Ωₕ in Ωs
            u = Rₕ(gridspace(Ωₕ), x -> 1 + sum(sin, x))
            @test snorm₁ₕ(u)^2 ≈ dense_snorm_sq(u) rtol = rtol
            @test norm₁ₕ(u)^2 ≈ innerₕ(u, u) + snorm₁ₕ(u)^2 rtol = rtol
            @test snorm₁ₕ(u) === snorm₁ₕ(u)
        end
    end
    @testset "Degenerate axes" begin
        Ωs = (mesh(domain(unit(Float64)), 2, false),
            mesh(domain(unit(Float64) × unit(Float64)), (2, 5), (false, false)),
            mesh(domain(unit(Float64) × unit(Float64)), (6, 2), (false, false)),
            mesh(domain(unit(Float64) × unit(Float64)), (1, 5), (false, false)),
            mesh(domain(unit(Float64) × unit(Float64)), (5, 1), (false, false)),
            (WITH_3D_TESTS ?
             (mesh(domain(unit(Float64) × unit(Float64) × unit(Float64)), (2, 3, 2),
                (false, false, false)),) :
             ())...)
        for Ωₕ in Ωs
            u = Rₕ(gridspace(Ωₕ), x -> 1 + sum(sin, x))
            @test snorm₁ₕ(u)^2 ≈ dense_snorm_sq(u) rtol = 1e-12
            @test norm₁ₕ(u)^2 ≈ innerₕ(u, u) + snorm₁ₕ(u)^2 rtol = 1e-12
        end
    end
    # The line walk reads `prod(dims)` entries, so a coefficient vector of another length
    # is refused as by `normₕ`, before any read: the short one would read out of bounds.
    @testset "Wrong coefficient length" begin
        Ωs = (mesh(domain(unit(Float64)), 9, false),
            mesh(domain(unit(Float64) × unit(Float64)), (7, 5), (false, false)),
            (WITH_3D_TESTS ?
             (mesh(domain(unit(Float64) × unit(Float64) × unit(Float64)), (4, 5, 3),
                (false, false, false)),) :
             ())...)
        for Ωₕ in Ωs
            Wₕ = gridspace(Ωₕ)
            n = ndofs(Wₕ)
            for len in (n + 4, n - 1, 3)
                v = Bramble.VectorElement(ones(len), Wₕ)
                @test_throws DimensionMismatch normₕ(v)
                @test_throws DimensionMismatch norm₁ₕ(v)
                # the refusal names the operation, the length and the dof count
                @test_throws DimensionMismatch("snorm₁ₕ got a coefficient vector of " *
                                               "length $len, but the space has $n " *
                                               "degrees of freedom.") snorm₁ₕ(v)
            end
        end
    end
    # A composite element is sliced into components by offsets and a ghost element cut to
    # its first `npoints` values, so neither read alone sees a wrong total length: a longer
    # vector gave a value and a shorter one a `BoundsError`. The check allocates nothing;
    # `snorm₁ₕ` and `norm₁ₕ` on a ghost space build the physical space per call, so only
    # the other right-sized calls are held to 0 bytes.
    @testset "Wrong length, composite and ghost" begin
        Ωs = (mesh(domain(unit(Float64)), 9, false),
            mesh(domain(unit(Float64) × unit(Float64)), (7, 5), (false, false)),
            (WITH_3D_TESTS ?
             (mesh(domain(unit(Float64) × unit(Float64) × unit(Float64)), (4, 5, 3),
                (false, false, false)),) :
             ())...)
        for Ωₕ in Ωs
            Wₕ = gridspace(Ωₕ)
            Gₕ = gridspace(Ωₕ; ghosts = :boundary)
            for (Sₕ, ghost) in ((Wₕ × Wₕ, false), (Gₕ, true), (Gₕ × Gₕ, true))
                n = ndofs(Sₕ)
                u = Bramble.VectorElement(collect(range(1.0, 2.0; length = n)), Sₕ)
                @test snorm₁ₕ(u) > 0
                Bramble._checked_length(:normₕ, u)
                @test (@allocated Bramble._checked_length(:normₕ, u)) == 0
                for f in (ghost ? (normₕ,) : (normₕ, snorm₁ₕ, norm₁ₕ))
                    f(u)
                    @test (@allocated f(u)) == 0
                end
                ghost || @test innerₕ(u, u) > 0
                for len in (n + 1, n - 1, 1, 0)
                    v = Bramble.VectorElement(ones(len), Sₕ)
                    @test_throws DimensionMismatch normₕ(v)
                    @test_throws DimensionMismatch snorm₁ₕ(v)
                    @test_throws DimensionMismatch norm₁ₕ(v)
                    ghost || @test_throws DimensionMismatch innerₕ(v, v)
                    if ghost
                        @test_throws DimensionMismatch norminf(v)
                        @test_throws DimensionMismatch norm(v, "∞")
                    end
                    # each refusal names its operation, the length and the dof count
                    for f in (ghost ? (normₕ, norm₁ₕ, norminf) : (normₕ, norm₁ₕ))
                        e = thrown(() -> f(v))
                        @test e isa DimensionMismatch
                        @test e.msg ==
                              "$(nameof(f)) got a coefficient vector of length " *
                              "$len, but the space has $n degrees of freedom."
                    end
                end
            end
        end
    end
end

@testset "inner₊ dimension" begin
    import Bramble: get_dimension_from_type, _get_h_val

    W1 = gridspace(mesh(domain(interval(0.0, 1.0)), 5, true))
    W2 = gridspace(
        mesh(domain(interval(0.0, 1.0) × interval(0.0, 1.0)), (5, 5), (true, true))
    )
    u1 = Rₕ(W1, identity)
    u2 = Rₕ(W2, _x1)
    v2 = Rₕ(W2, _x2)

    @testset "get_dimension_from_type" begin
        @test get_dimension_from_type(typeof((u2, u2))) == 2
        @test get_dimension_from_type(typeof(u2)) == 2
        # Anything else carries no dimension.
        @test get_dimension_from_type(Vector{Float64}) === nothing
        @test get_dimension_from_type(Float64) === nothing
    end

    @testset "Tuple arity precedence" begin
        # A tuple on the left is already covered elsewhere; this is the branch
        # where only the right argument is a tuple.
        @test inner₊(u2, (v2, v2)) ≈ inner₊((u2, u2), v2)
        @test inner₊(u2, (v2, v2)) ≈ sum(inner₊(u2, v2, Tuple))
    end

    @testset "Single-sided dimension" begin
        # The dimension is taken from whichever argument has one; the call then
        # fails on the element type rather than on dimension resolution.
        @test_throws MethodError inner₊(u2, [1.0, 2.0])
        @test_throws MethodError inner₊([1.0, 2.0], u2)
    end

    @testset "Dimension mismatches" begin
        # The error message must not be interpolated inside the quoted expression, where
        # it would be evaluated at run time with the generator's locals gone.
        @test_throws ArgumentError inner₊(1.0, 2.0)
        @test_throws DimensionMismatch inner₊(u1, u2)

        err = thrown(() -> inner₊(u1, u2))
        @test occursin("1", err.msg) && occursin("2", err.msg)

        # Two tuples of different lengths are refused in either order and result form.
        @test_throws DimensionMismatch inner₊((u2, v2), (u2, v2, u2))
        @test_throws DimensionMismatch inner₊((u2, v2, u2), (u2, v2))
        @test_throws DimensionMismatch inner₊((u2, v2), (u2, v2, u2), Tuple)
        @test_throws DimensionMismatch inner₊((u2, v2, u2), (u2, v2), Tuple)
        # A tuple whose entries differ in type is no NTuple, and is checked all the same.
        @test_throws DimensionMismatch inner₊((u2, u1), (u2, v2, u2))
        @test_throws DimensionMismatch inner₊((u2, v2, u2), (u2, u1), Tuple)
        @test_throws DimensionMismatch form(W2, W2, (a, b) -> inner₊((D₋ₓ(a),), ∇ₕ(b)))
        @test_throws DimensionMismatch form(W2, b -> inner₊((v2, v2, v2), ∇ₕ(b)))

        err = thrown(() -> inner₊((u2, v2), (u2, v2, u2)))
        @test occursin("2", err.msg) && occursin("3", err.msg)
    end

    @testset "_get_h_val" begin
        h = [0.5, 0.25, 0.125]
        @test _get_h_val(h, 1) == 0.5
        @test _get_h_val(h, 3) == 0.125
        # The callable form is what the engines actually pass.
        @test _get_h_val(Base.Fix1(getindex, h), 2) == 0.25
    end
end

@testset "H¹ seminorm gradient" begin
    # snorm₁ₕ(uₕ) == norm₊(∇ₕ(uₕ)) is the definition of the discrete H¹ seminorm, and
    # snorm₁ₕ computes it without materialising the gradient. The two routes must agree
    # in every dimension, on uniform and non-uniform grids.
    meshes = (
        ("1D uniform", mesh(domain(interval(0.0, 1.0)), 21, true)),
        ("1D non-uniform", mesh(domain(interval(0.0, 1.0)), 21, false)),
        (
            "2D",
            mesh(domain(interval(0.0, 1.0) × interval(0.0, 1.0)), (7, 9), (true, false))
        ),
        (WITH_3D_TESTS ?
         ((
            "3D",
            mesh(
                domain(box((0.0, 0.0, 0.0), (1.0, 1.0, 1.0))),
                (4, 5, 6),
                (true, false, true)
            )
        ),) :
         ())...
    )

    for (lbl, Ωₕ) in meshes
        @testset "$lbl" begin
            Wₕ = gridspace(Ωₕ)
            f = Ωₕ isa Bramble.Mesh1D ? (x -> sin(3x) + x) : (x -> sin(3x[1]) + x[end]^2)
            uₕ = Rₕ(Wₕ, f)

            @test snorm₁ₕ(uₕ) ≈ norm₊(∇ₕ(uₕ))
            # the H¹ norm is built from the two of them
            @test norm₁ₕ(uₕ)^2 ≈ normₕ(uₕ)^2 + snorm₁ₕ(uₕ)^2
            # a constant has zero gradient, so zero seminorm
            @test snorm₁ₕ(Rₕ(Wₕ, _Const(1.0))) ≈ 0.0 atol = 1e-14
        end
    end

    WITH_SLOW_TESTS && @testset "Random grids (Supposition)" begin
        positive_h = Data.Floats{Float64}(; POSITIVE_H_KW...)
        field_val = Data.Floats{Float64}(; FIELD_VAL_KW...)

        @check function check_sobolev_identities_2d(
                hx = Data.Vectors(positive_h; min_size = 3, max_size = 8),
                hy = Data.Vectors(positive_h; min_size = 3, max_size = 8),
                u_raw = Data.Vectors(field_val; min_size = 81, max_size = 81)
        )
            nx = length(hx) + 1
            ny = length(hy) + 1
            pts_x = _nonuniform_points(hx)

            pts_y = _nonuniform_points(hy)

            Ωₕ = mesh(
                domain(interval(0.0, 1.0) × interval(0.0, 1.0)), (nx, ny), (false, false)
            )
            set_points!(Ωₕ(1), pts_x)
            set_points!(Ωₕ(2), pts_y)
            Wₕ = gridspace(Ωₕ)

            total = nx * ny
            u_mat = reshape(copy(u_raw[1:total]), nx, ny)
            uₕ = element(Wₕ, vec(u_mat))

            # normₕ² == innerₕ(u, u)
            n_sq = normₕ(uₕ)^2
            inn = innerₕ(uₕ, uₕ)
            ok1 = isapprox(n_sq, inn; atol = 1e-10 * max(n_sq, 1.0), rtol = 1e-10)

            # snorm₁ₕ(uₕ) == norm₊(∇ₕ(uₕ))
            sn = snorm₁ₕ(uₕ)
            grad_norm = norm₊(∇ₕ(uₕ))
            ok2 = isapprox(sn, grad_norm; atol = 1e-10 * max(sn, 1.0), rtol = 1e-10)

            # norm₁ₕ(uₕ)² == normₕ(uₕ)² + snorm₁ₕ(uₕ)²
            h1_sq = norm₁ₕ(uₕ)^2
            sum_sq = n_sq + sn^2
            ok3 = isapprox(h1_sq, sum_sq; atol = 1e-10 * max(h1_sq, 1.0), rtol = 1e-10)

            ok1 && ok2 && ok3
        end
    end
end

@testset "One-element tuple inner₊" begin
    # In 1D the one-element tuple and the bare grid function denote the same thing, and
    # inner₊ accepts both. The generated body must not read the element type off
    # `u_type.parameters[2]`, which does not exist for `Tuple{V}`: a 1-tuple would raise a
    # BoundsError from inside code generation instead of returning a number.
    Ωₕ = mesh(domain(interval(0.0, 1.0)), 9, true)
    Wₕ = gridspace(Ωₕ)
    uₕ = Rₕ(Wₕ, sin)
    vₕ = Rₕ(Wₕ, cos)

    @test inner₊((uₕ,), (vₕ,)) ≈ inner₊(uₕ, vₕ)
    @test inner₊((uₕ,), (uₕ,)) ≈ inner₊(uₕ, uₕ)
    @test norm₊((uₕ,)) ≈ norm₊(uₕ)
    @test @inferred(inner₊((uₕ,), (vₕ,))) isa Float64

    # the tuple arity still wins over the mesh dimension for genuine mixed terms, which
    # is what the element-type lookup is there to keep separate
    @test inner₊((uₕ, vₕ), (uₕ, vₕ)) ≈ inner₊ₓ(uₕ, uₕ) + inner₊ₓ(vₕ, vₕ)

    @testset "Mixed-type tuple inner₊ and norm₊" begin
        # A composite component is a view, so (c(1), w) is a Tuple but no NTuple. It must
        # take the tuple path, entry i paired with direction i, and not be handed whole to
        # the directional inner product. The mesh is non-uniform in both directions, so the
        # x and y weights differ and a swapped pairing cannot agree.
        I = interval(0.0, 1.0)
        W = gridspace(mesh(domain(I × I), (6, 5), (false, false)))
        c = Rₕ(W^2, x -> (x[1], x[2]^2))
        w = Rₕ(W, x -> x[1] * x[2] + 1)
        v = Rₕ(W, x -> exp(x[1]) - x[2])
        c1 = c(1)
        @test !(typeof((c1, w)) <: NTuple)

        expected = inner₊ₓ(c1, c1) + inner₊ᵧ(w, w)
        @test norm₊((c1, w))^2 ≈ expected
        @test inner₊((c1, w), (c1, w)) ≈ expected
        @test norm₊((w, c1))^2 ≈ inner₊ₓ(w, w) + inner₊ᵧ(c1, c1)
        @test !(norm₊((w, c1)) ≈ norm₊((c1, w)))

        # the same values as the homogeneous NTuple of plain copies
        c1plain = Rₕ(W, _x1)
        @test inner₊((c1, w), (v, w)) ≈ inner₊((c1plain, w), (v, w))
        @test inner₊((c1, w), (v, w)) ≈ inner₊ₓ(c1, v) + inner₊ᵧ(w, w)
        @test inner₊((c1, w), (c1, v), Tuple) == (inner₊ₓ(c1, c1), inner₊ᵧ(w, v))

        @test @inferred(inner₊((c1, w), (v, w))) isa Float64
        @test @inferred(norm₊((c1, w))) isa Float64
        @test_allocs inner₊((c1, w), (v, w))
        @test_allocs norm₊((c1, w))

        @test_throws DimensionMismatch inner₊((c1, w), (c1, w, v))

        # entries on meshes of different dimension are an error in either order, not a
        # sum over the first entry's directions
        u1 = Rₕ(gridspace(mesh(domain(I), 7, false)), x -> x[1]^2 + 1)
        @test_throws DimensionMismatch inner₊((u1, w), (u1, w))
        @test_throws DimensionMismatch inner₊((w, u1), (w, u1))
        @test_throws DimensionMismatch inner₊((u1, w), (u1, w), Tuple)
        @test_throws DimensionMismatch norm₊((u1, w))
        @test_throws DimensionMismatch norm₊((w, u1))
    end

    @testset "Composite space inner product" begin
        # The inner product of a product space is the sum of the components', the only
        # natural definition across product components.
        Ωc = mesh(domain(interval(0.0, 1.0) × interval(0.0, 1.0)), (12, 12), (true, true))
        Vc = gridspace(Ωc, Val(3))
        uv = Rₕ(Vc, (_x1, _x2, _Const(1.0)))
        vv = Rₕ(Vc, (_Const(1.0), _Const(1.0), _Const(1.0)))

        byhand = sum(
            innerₕ(Bramble.components(uv)[c], Bramble.components(vv)[c]) for c in 1:3
        )
        @test innerₕ(uv, vv) ≈ byhand
        @test innerₕ(uv, vv) ≈ 0.5 + 0.5 + 1.0        # ∫x + ∫y + ∫1 over the unit square

        # the norm follows from it
        @test normₕ(uv) ≈ sqrt(innerₕ(uv, uv))
        @test normₕ(uv) ≈ sqrt(sum(normₕ(Bramble.components(uv)[c])^2 for c in 1:3))

        # a mismatch in the number of components is an error rather than a silent answer
        V2 = gridspace(Ωc, Val(2))
        @test_throws DimensionMismatch innerₕ(uv, Rₕ(V2, (_Const(1.0), _Const(1.0))))

        # and the scalar case is untouched
        Wc = gridspace(Ωc)
        u1 = Rₕ(Wc, _x1)
        @test innerₕ(u1, Rₕ(Wc, _Const(1.0))) ≈ 0.5
    end

    @testset "Composite H¹ norm and seminorm" begin
        # The H¹ norm of a product space is the square root of the summed squares over the
        # components. The components differ by six orders of magnitude, so a norm that
        # dropped or misweighted one of them cannot agree with the sum.
        for Ω in (
            mesh(domain(interval(0.0, 1.0)), 9, false),
            mesh(domain(interval(0.0, 1.0) × interval(0.0, 2.0)), (7, 6), (false, true))
        )
            W = gridspace(Ω)
            u = element(W × W)
            n = length(u) ÷ 2
            u[1:n] .= [sin(i^2) + i for i in 1:n]
            u[(n + 1):end] .= [1.0e6 * (cos(i^3) + i^2) for i in 1:n]
            c = Bramble.components(u)

            sq(f) = sum(f(ci)^2 for ci in c)
            @test snorm₁ₕ(u) ≈ sqrt(sq(snorm₁ₕ))
            @test norm₁ₕ(u) ≈ sqrt(sq(norm₁ₕ))
            @test norm(u, "1h") == norm₁ₕ(u)
            @test norm(u, "1h") ≈ sqrt(sq(norm₁ₕ))

            # the second component carries nearly all of it, and the first still counts
            @test norm₁ₕ(c[2]) > 1.0e5 * norm₁ₕ(c[1])
            @test norm₁ₕ(u) > norm₁ₕ(c[2])
            @test norm₁ₕ(u)^2 ≈ normₕ(u)^2 + snorm₁ₕ(u)^2
        end
    end
end

# The maximum norm carries no quadrature weight, so every check below is against a value
# computed independently of the grid: an analytic extremum attained at a grid point, or a
# hand-placed spike whose magnitude is known.
@testset "Inner products on two meshes (#701)" begin
    # The weights are read from `space(uₕ)`, so a `vₕ` on another mesh was read at the
    # wrong points: a 5×4 and a 4×5 grid function gave a number. Every numeric entry point
    # must refuse, while the same mesh, or a rebuilt one with the same points, still works.
    I = interval(0.0, 1.0)
    Ωa = mesh(domain(I × I), (5, 4), (false, false))
    Ωb = mesh(domain(I × I), (4, 5), (false, false))
    a = Rₕ(gridspace(Ωa), x -> x[1] + 1)
    b = Rₕ(gridspace(Ωb), x -> x[2] + 1)
    # same counts as Ωa, other points: counts alone must not let it through
    Ωu = mesh(domain(I × I), (5, 4), (true, true))
    @test Bramble.npoints(Ωu, Tuple) == Bramble.npoints(Ωa, Tuple)
    @test Bramble.host_points(Ωu) != Bramble.host_points(Ωa)
    c = Rₕ(gridspace(Ωu), x -> x[2] + 1)

    calls = (
        innerₕ, inner₊, inner₊ₓ, inner₊ᵧ, (x, y) -> inner₊(x, y, Tuple),
        (x, y) -> inner₊(x, y, 2), (x, y) -> inner₊(x, y, :x),
        (x, y) -> inner₊(x, y, Val((1, 2))), (x, y) -> inner₊(x, y, Val(())),
        (x, y) -> innerₕ(x, y; markers = (:boundary,)),
        (x, y) -> inner₊ₓ(x, y; markers = (:boundary,)),
        (x, y) -> inner_Γ(x, y, :boundary),
        (x, y) -> inner₊((x, x), (y, y)), (x, y) -> inner₊((x, x), (y, y), Tuple)
    )
    for f in calls, (u, v) in ((a, b), (b, a), (a, c), (c, a))

        @test_throws ArgumentError f(u, v)
    end
    # one mismatched entry in a tuple is enough
    @test_throws ArgumentError inner₊((a, a), (a, c))
    err = thrown(() -> innerₕ(a, c))
    @test occursin("same shape", sprint(showerror, err))

    # a composite is checked leaf by leaf
    ca = Rₕ(gridspace(Ωa)^2, x -> (x[1], x[2]))
    cb = Rₕ(gridspace(Ωb)^2, x -> (x[1], x[2]))
    cu = Rₕ(gridspace(Ωu)^2, x -> (x[1], x[2]))
    @test_throws ArgumentError innerₕ(ca, cb)
    @test_throws ArgumentError innerₕ(ca, cu)
    @test_throws ArgumentError inner₊ₓ(ca(1), cu(2))

    # two `gridspace` calls over one mesh, and a rebuilt mesh with the same points, pass
    # with the value of the shared space, unlike a broadcast (#181)
    a2 = Rₕ(gridspace(Ωa), x -> x[1] * x[2] + 1)
    a1 = Rₕ(space(a), x -> x[1] * x[2] + 1)
    @test innerₕ(a, a2) == innerₕ(a, a1)
    @test inner₊(a, a2) == inner₊(a, a1)
    @test inner_Γ(a, a2, :boundary) == inner_Γ(a, a1, :boundary)
    Ωr = mesh(domain(I × I), (5, 4), (true, true))
    @test Ωr !== Ωu
    r = Rₕ(gridspace(Ωr), x -> x[1] + 1)
    cu1 = Rₕ(gridspace(Ωu), x -> x[1] + 1)
    @test innerₕ(c, r) == innerₕ(c, cu1)
    @test inner₊((c, c), (r, r)) == inner₊((c, c), (cu1, cu1))
    @test innerₕ(cu, Rₕ(gridspace(Ωr)^2, x -> (x[1], x[2]))) ≈ innerₕ(cu, cu)

    # the check adds nothing to a same-mesh call on a non-uniform mesh
    @test @inferred(innerₕ(a, a2)) isa Float64
    @test @inferred(inner₊(a, a2)) isa Float64
    @test @inferred(inner₊ₓ(a, a2)) isa Float64
    @test @inferred(inner₊((a, a), (a2, a2))) isa Float64
    @test @inferred(innerₕ(ca, ca)) isa Float64
    @test_allocs innerₕ(a, a2)
    @test_allocs inner₊(a, a2)
    @test_allocs inner₊ₓ(a, a2)
    @test_allocs inner₊((a, a), (a2, a2))
    @test_allocs norm₊(a)
    @test_allocs innerₕ(ca, ca)
end

@testset "Discrete maximum norm (#186)" begin
    @testset "Scalar spaces, 1D/2D/3D" begin
        # x ↦ x on a uniform mesh of [0,1] attains its maximum at the last grid point, so
        # the answer is exactly 1.0 and does not depend on the number of points.
        Ω1 = mesh(domain(interval(0.0, 1.0)), 11, true)
        W1 = gridspace(Ω1)
        @test norminf(Rₕ(W1, _x1)) ≈ 1.0
        @test norm(Rₕ(W1, _x1), "∞") == norminf(Rₕ(W1, _x1))
        u1 = Rₕ(W1, x -> sin(3x[1]))
        @test norm(u1, "h") == normₕ(u1)
        @test norm(u1, "1h") == norm₁ₕ(u1)
        @test norm(u1) == norm(parent(u1))   # one argument stays LinearAlgebra's Euclidean norm
        @test_throws ArgumentError norm(u1, "L2")

        # every kind returns the data eltype promoted with the mesh's (#532): a narrow
        # element used to make "∞" alone keep the data type, so the call inferred a Union.
        # `element(W, Float32)` is used, not `element(W, 1.5f0)`, which promotes to Float64.
        uf = element(W1, Float32)
        @test eltype(uf) === Float32
        fill!(uf, 1.5f0)
        ui = element(W1, Int)
        fill!(ui, 0)
        ui[3] = -3
        W1f = gridspace(mesh(domain(interval(0.0f0, 1.0f0)), 11, true))
        uif = element(W1f, Int)
        fill!(uif, 0)
        uif[4] = -5
        for (u, T, umax) in ((uf, Float64, 1.5), (ui, Float64, 3), (uif, Float32, 5))
            for kind in ("h", "1h", "∞")
                @test @inferred(norm(u, kind)) isa T
            end
            @test norm(u, "∞") == umax == norminf(u)
        end

        # the absolute value is taken before the maximum: a field that is everywhere
        # negative has a positive norm
        @test norminf(Rₕ(W1, x -> -2.0 - x[1])) ≈ 3.0

        # the zero element is the only one with zero norm
        @test norminf(Rₕ(W1, _Const(0.0))) == 0.0

        Ω2 = mesh(domain(interval(0.0, 1.0) × interval(0.0, 2.0)), (7, 9), (true, true))
        W2 = gridspace(Ω2)
        @test norminf(Rₕ(W2, _x1_plus_x2)) ≈ 3.0        # attained at (1, 2)
        @test norminf(Rₕ(W2, x -> -x[2])) ≈ 2.0

        # a single spike dominates everything else, wherever it sits
        uₕ = Rₕ(W2, _Const(0.1))
        parent(uₕ)[7] = -42.0
        @test norminf(uₕ) ≈ 42.0

        # 3D runs in `slow` (nightly), not in `unit` (#650).
        if WITH_3D_TESTS
            Ω3 = mesh(
                domain(interval(0.0, 1.0) × interval(0.0, 1.0) × interval(0.0, 3.0)),
                (5, 5, 6), (true, true, true))
            W3 = gridspace(Ω3)
            @test norminf(Rₕ(W3, _x3)) ≈ 3.0

            # a single spike dominates everything else, wherever it sits
            uₕ = Rₕ(W3, _Const(0.1))
            parent(uₕ)[7] = -42.0
            @test norminf(uₕ) ≈ 42.0
        end
    end

    @testset "Non-uniform meshes do not change it" begin
        # unlike normₕ, no weight enters, so refining or grading the mesh leaves the norm
        # of a restricted function fixed once the extremum sits on a grid point
        Ωa = mesh(domain(interval(0.0, 1.0)), 9, true)
        Ωb = mesh(domain(interval(0.0, 1.0)), 33, false)
        @test norminf(Rₕ(gridspace(Ωa), _x1)) ≈
              norminf(Rₕ(gridspace(Ωb), _x1))
    end

    @testset "Composite: maximum across components" begin
        # distinct values per component, so a wrong component cannot pass
        Ωc = mesh(domain(interval(0.0, 1.0) × interval(0.0, 1.0)), (12, 12), (true, true))
        Vc = gridspace(Ωc, Val(3))
        uv = Rₕ(Vc, (x -> 2.0 * x[1], x -> -5.0 * x[2], _Const(0.25)))

        @test norminf(uv) ≈ 5.0
        @test norminf(uv) ≈ maximum(norminf, Bramble.components(uv))
        # per component, so the 5.0 above is demonstrably the second one's
        comps = Bramble.components(uv)
        @test norminf(comps[1]) ≈ 2.0
        @test norminf(comps[2]) ≈ 5.0
        @test norminf(comps[3]) ≈ 0.25
    end

    @testset "Tuples of grid functions" begin
        # what the vectorial aliases return: ∇ₕ(uₕ) is an NTuple{D, VectorElement} in 2D
        Ω2 = mesh(domain(interval(0.0, 1.0) × interval(0.0, 1.0)), (9, 9), (true, true))
        W2 = gridspace(Ω2)
        aₕ = Rₕ(W2, _Const(1.5))
        bₕ = Rₕ(W2, _Const(-4.0))
        @test norminf((aₕ, bₕ)) ≈ 4.0
        @test norminf((aₕ,)) ≈ norminf(aₕ)
    end
end

# A masked sum of existing cell measures, restricted by `markers`, is a volumetric
# masked sum rather than a codimension-1 surface integral. Every test here maintains
# that distinction explicitly.
@testset "Masked inner products" begin
    S = interval(0.0, 1.0) × interval(0.0, 1.0)
    Ωₕ = mesh(domain(S, :bottom => :bottom, :left => :left), (5, 5), (true, true))
    Wₕ = gridspace(Ωₕ)
    uₕ = Rₕ(Wₕ, _Const(1.0))
    vₕ = Rₕ(Wₕ, _Const(1.0))

    @testset "Figure match" begin
        # Masked sum on a 5×5 mesh restricted to :bottom evaluates to 0.125, distinguished
        # from a codimension-1 boundary integral over the same region.
        @test innerₕ(uₕ, vₕ; markers = (:bottom,)) ≈ 0.125
    end

    @testset "Empty default agreement" begin
        @test innerₕ(uₕ, vₕ; markers = ()) == innerₕ(uₕ, vₕ)
        @test inner₊ₓ(uₕ, vₕ; markers = ()) == inner₊ₓ(uₕ, vₕ)
    end

    @testset "Marker union" begin
        mask = Bramble.index_in_marker(Ωₕ, :bottom) .| Bramble.index_in_marker(Ωₕ, :left)
        w = Bramble.weights(Wₕ, Bramble.Innerh())
        byhand = sum(w[i] for i in eachindex(w) if mask[i])
        @test innerₕ(uₕ, vₕ; markers = (:bottom, :left)) ≈ byhand
        # a mesh point on both :bottom and :left (the corner) must count once
        @test innerₕ(uₕ, vₕ; markers = (:bottom, :left)) <
              innerₕ(uₕ, vₕ; markers = (:bottom,)) + innerₕ(uₕ, vₕ; markers = (:left,))
    end

    @testset "Composite threading" begin
        Vₕ = Wₕ^Val(2)
        Uc = Rₕ(Vₕ, x -> (1.0, 2.0))
        Vc = Rₕ(Vₕ, x -> (1.0, 2.0))
        c1, c2 = Bramble.components(Uc)
        byhand = innerₕ(c1, c1; markers = (:bottom,)) + innerₕ(c2, c2; markers = (:bottom,))
        @test innerₕ(Uc, Vc; markers = (:bottom,)) ≈ byhand
    end

    @testset "Directional masking" begin
        wx = Bramble.weights(Wₕ, Bramble.Innerplus(), 1)
        mask = Bramble.index_in_marker(Ωₕ, :left)
        byhand = sum(wx[i] for i in eachindex(wx) if mask[i])
        @test inner₊ₓ(uₕ, vₕ; markers = (:left,)) ≈ byhand
    end

    @testset "Refinement scaling" begin
        # This quantity is O(h) times the boundary integral it is easily mistaken for, and
        # a decreasing sequence under refinement is what tells the two apart, not a single
        # figure alone.
        vals = map((5, 10, 20, 40)) do n
            Ω = mesh(domain(S, :bottom => :bottom), (n, n), (true, true))
            W = gridspace(Ω)
            w = Rₕ(W, _Const(1.0))
            innerₕ(w, w; markers = (:bottom,))
        end
        @test issorted(vals; rev = true)
        @test vals[end] < vals[1] / 4
    end

    # The genuine surface integral, against which the masked sums above are the *other*
    # quantity: mesh-independent where those scale like h. Every
    # figure here is a closed form -- an edge length, a perimeter, a surface area, a
    # hand-computed corner weight -- never a second call to the code under test.
    @testset "inner_Γ (#157)" begin
        # On every mesh.
        @testset "2D: edge lengths and perimeter" begin
            Ω2 = domain(interval(0.0, 2.0) × interval(0.0, 3.0))
            for n in ((5, 5), (9, 9), (17, 16))
                W = gridspace(mesh(Ω2, n, (true, true)))
                one_h = Rₕ(W, _Const(1.0))
                @test inner_Γ(one_h, one_h, :ymin) ≈ 2.0          # the bottom edge
                @test inner_Γ(one_h, one_h, :xmax) ≈ 3.0          # the right edge
                @test inner_Γ(one_h, one_h, :boundary) ≈ 10.0     # 2(2 + 3)
            end
        end

        @testset "Marker unions add, corners included" begin
            # The weight of the union of two markers is the sum of their weights pointwise. At the
            # shared corner the two
            # contributions are h₁/2 and k₁/2 and the union's is their sum, so no point is
            # counted twice and none is missed.
            W = gridspace(mesh(domain(interval(0.0, 2.0) × interval(0.0, 3.0)), (7, 6),
                (true, true)))
            one_h = Rₕ(W, _Const(1.0))
            @test inner_Γ(one_h, one_h, :ymin) + inner_Γ(one_h, one_h, :xmin) ≈
                  inner_Γ(one_h, one_h, :ymin, :xmin)
            @test inner_Γ(one_h, one_h, :left) ≈ inner_Γ(one_h, one_h, :xmin)
        end

        @testset "Pointwise weight: closed 2D form" begin
            # a non-uniform mesh, so a wrong weight cannot hide behind a uniform spacing
            Ωₕ = mesh(domain(interval(0.0, 1.0) × interval(0.0, 1.0)), (6, 5), (false, false))
            W = gridspace(Ωₕ)
            hx = Bramble.half_spacings(Ωₕ(1))
            hy = Bramble.half_spacings(Ωₕ(2))
            n1, n2 = npoints(Ωₕ, Tuple)

            # a bottom-edge interior point weighs the transverse half-spacing in x
            probe(i, j) = (e = element(W, 0.0);
                parent(e)[LinearIndices(indices(Ωₕ))[i, j]] = 1.0; e)
            for i in 2:(n1 - 1)
                @test inner_Γ(probe(i, 1), probe(i, 1), :ymin) ≈ hx[i]
            end
            # and a corner on two requested faces weighs the sum of the two halves
            @test inner_Γ(probe(1, 1), probe(1, 1), :xmin, :ymin) ≈ hx[1] + hy[1]
            # off the surface it is zero
            @test inner_Γ(probe(3, 3), probe(3, 3), :boundary) == 0.0
        end

        @testset "1D is counting measure" begin
            # A (D-1)-face is a point, of measure 1: the empty product, not a limit of the 2D
            # formula. Any spacing factor here would break a 1D Neumann problem's order.
            for n in (5, 9, 33), uniform in (true, false)

                W = gridspace(mesh(domain(interval(0.0, 1.0)), n, uniform))
                one_h = Rₕ(W, _Const(1.0))
                @test inner_Γ(one_h, one_h, :boundary) ≈ 2.0
                @test inner_Γ(one_h, one_h, :xmin) ≈ 1.0
            end
        end

        # 3D only: it builds a 3D mesh, so it runs in `slow` (nightly), not in `unit` (#650).
        WITH_3D_TESTS && @testset "3D: the surface area of a box" begin
            Ωₕ = mesh(
                domain(interval(0.0, 1.0) × interval(0.0, 2.0) × interval(0.0, 3.0)),
                (5, 6, 7), (true, true, true))
            W = gridspace(Ωₕ)
            one_h = Rₕ(W, _Const(1.0))
            @test inner_Γ(one_h, one_h, :boundary) ≈ 2 * (1 * 2 + 1 * 3 + 2 * 3)
            @test inner_Γ(one_h, one_h, :zmax) ≈ 1 * 2
        end

        @testset "It is bilinear in its two arguments" begin
            W = gridspace(mesh(domain(interval(0.0, 1.0) × interval(0.0, 1.0)), (9, 8),
                (true, true)))
            a = Rₕ(W, x -> sin(x[1]) + x[2])
            b = Rₕ(W, x -> cos(x[2]) * x[1])
            @test inner_Γ(a, b, :ymin) ≈ inner_Γ(b, a, :ymin)
            @test inner_Γ(2.0 * a, b, :ymin) ≈ 2.0 * inner_Γ(a, b, :ymin)
        end

        @testset "Refusals" begin
            W = gridspace(mesh(domain(interval(0.0, 1.0) × interval(0.0, 1.0)), (7, 7),
                (true, true)))
            one_h = Rₕ(W, _Const(1.0))
            # a marker that does not name a whole coordinate face
            @test_throws ArgumentError inner_Γ(one_h, one_h, :inlet)
            @test_throws ArgumentError inner_Γ(one_h, one_h, :interior)
            # and no labels at all
            @test_throws ArgumentError inner_Γ(one_h, one_h)

            # an element of a non-uniform (5, 5) mesh, on either side, is on another mesh
            # (#701); storage that is not one value per point of the mesh, on either side
            # or with equal lengths wrong for the mesh, is a size error
            u5 = Rₕ(
                gridspace(mesh(domain(interval(0.0, 1.0) × interval(0.0, 1.0)), (5, 5),
                    (false, true))), _Const(1.0))
            @test_throws ArgumentError inner_Γ(u5, one_h, :ymin)
            @test_throws ArgumentError inner_Γ(one_h, u5, :ymax)
            ub = Bramble.VectorElement(ones(49), space(u5))
            @test_throws DimensionMismatch inner_Γ(ub, u5, :ymin)
            @test_throws DimensionMismatch inner_Γ(u5, ub, :ymax)
            @test_throws DimensionMismatch inner_Γ(ub, ub, :ymin)

            # a face set that is not (D-1)-dimensional on this mesh: with two points on an
            # axis, both of its faces together cover every grid point
            Wc = gridspace(mesh(domain(interval(0.0, 1.0) × interval(0.0, 1.0)), (2, 2),
                (true, true)))
            oc = Rₕ(Wc, _Const(1.0))
            @test_throws ArgumentError inner_Γ(oc, oc, :boundary)
            # one face of that axis alone is still a surface
            @test inner_Γ(oc, oc, :ymin) ≈ 1.0
        end

        @testset "Labels read as defined (#655)" begin
            # An unlucky draw puts all 7 interior y-points at or below 0.5, opening `:a`.
            Random.seed!(1)
            # A label the mesh holds is read off its marked points, never its name. On a
            # non-uniform mesh the lumped weight integrates g = 1 + x + 2y exactly on each
            # edge: 2 on x = 0, 3 on x = 1, 1.5 on y = 0, 3.5 on y = 1.
            S = interval(0.0, 1.0) × interval(0.0, 1.0)
            mk(lab...) = gridspace(mesh(domain(S, lab..., :boundary => boundary_symbols(S)),
                (11, 9), (false, false)))
            g(x) = 1 + x[1] + 2x[2]
            ig(W, l...) = inner_Γ(Rₕ(W, g), element(W, 1.0), l...)

            W = mk(:left => :ymin)
            @test ig(W, :left) == ig(W, :ymin)
            @test ig(W, :left) ≈ 1.5
            @test ig(W, :xmin) ≈ 2.0
            Wi = mk(:inflow => :xmin)
            @test ig(Wi, :inflow) == ig(Wi, :xmin)
            @test ig(Wi, :inflow, :ymax) ≈ 2.0 + 3.5
            # two half-face markers sharing a point select the face together
            Wa = mk(:a => x -> x[1] == 0 && x[2] <= 0.5, :b => x -> x[1] == 0 && x[2] >= 0.5)
            @test ig(Wa, :a, :b) == ig(Wa, :xmin)
            @test ig(Wa, :a, :b) ≈ 2.0
            # an open face, its two corners left out (D-E6)
            Wo = mk(:right => x -> x[1] == 1 && 0 < x[2] < 1)
            @test ig(Wo, :right) == ig(Wo, :xmax)
            @test ig(Wo, :right) ≈ 3.0
            # a name-agreeing marker changes nothing
            Wn = mk(:left => :xmin)
            @test ig(Wn, :left) == ig(Wn, :xmin)
            @test ig(Wn, :left) ≈ 2.0

            # a face plus half of another, an empty and an interior marker
            whole(W, l) = refuses(() -> ig(W, l), "whole boundary faces")
            Wc = mk(:c => x -> x[1] == 0 || (x[2] == 0 && x[1] <= 0.5))
            @test_throws ArgumentError ig(Wc, :c)
            @test whole(Wc, :c)
            We = mk(:e => x -> false)
            @test_throws ArgumentError ig(We, :e)
            @test whole(We, :e)
            Wm = mk(:mid => x -> 0.2 < x[1] < 0.8 && 0.2 < x[2] < 0.8)
            @test_throws ArgumentError ig(Wm, :mid)
            @test whole(Wm, :mid)
            @test whole(Wm, :interior)

            # on a one-point axis a marker covers both of its faces; the face name picks one
            W1 = gridspace(mesh(domain(S, :bottom => :ymin), (5, 1), (true, true)))
            u1, o1 = Rₕ(W1, _one_plus_x1), element(W1, 1.0)
            @test_throws ArgumentError inner_Γ(u1, o1, :bottom)
            @test isfinite(inner_Γ(u1, o1, :ymin))
            @test inner_Γ(u1, o1, :ymin) ≈ 1.5

            # half a face alone is refused; with its other half it is the face
            @test whole(Wa, :a)
            ui, oi = Rₕ(Wi, g), element(Wi, 1.0)
            @test_allocs inner_Γ(ui, oi, :inflow)
            u, o = Rₕ(Wa, g), element(Wa, 1.0)
            @test_allocs inner_Γ(u, o, :a, :b, :ymin)
        end
    end
end

# The device reductions (`_surface_sum`, `_dot`, `_dot_masked`, `_sum_dirs_device` on
# `DeviceLocality()`/`GpuKernel()`) are plain broadcasts and `sum`s, so they run on host
# arrays too; called directly here, on non-uniform meshes, against sums written out by hand
# from `points` alone. The policy-dispatched `_surface_sum` methods and the refusal of a
# locality in the policy slot are checked on the same data.
@testset "Device reductions on host storage" begin
    axes_of(Ωₕ, D) = D == 1 ? (collect(Bramble.points(Ωₕ)),) :
                     ntuple(d -> collect(Bramble.points(Ωₕ(d))), D)
    transverse(xs, I, d) = prod((_half_spacing_oracle(xs[e], I[e]) for e in eachindex(xs) if e != d); init = 1.0)

    function surface_byhand(xs, mask, u, v)
        n = map(length, xs)
        lin = LinearIndices(n)
        s = 0.0
        for I in CartesianIndices(n), d in eachindex(xs), side in 1:2
            mask[d][side] || continue
            I[d] == (side == 1 ? 1 : n[d]) || continue
            s += transverse(xs, I, d) * u[lin[I]] * v[lin[I]]
        end
        return s
    end

    function snorm_sq_byhand(xs, u)
        n = map(length, xs)
        D = length(n)
        lin = LinearIndices(n)
        s = 0.0
        for I in CartesianIndices(n), d in 1:D

            I[d] == 1 && continue
            J = I - CartesianIndex(ntuple(k -> k == d ? 1 : 0, D))
            h = xs[d][I[d]] - xs[d][I[d] - 1]
            δ = (u[lin[I]] - u[lin[J]]) / h
            s += h * transverse(xs, I, d) * δ^2
        end
        return s
    end

    gpu = Bramble.GpuKernel()
    sets = Dict(
        1 => domain(interval(-1.0, 2.0)),
        2 => domain(interval(0.0, 1.0) × interval(0.0, 2.0)),
        3 => domain(interval(0.0, 1.0) × interval(0.0, 2.0) × interval(-1.0, 0.5))
    )
    npts = Dict(1 => 9, 2 => (7, 6), 3 => (5, 4, 6))
    f(x) = sum(x) + prod(sin, x)
    g(x) = 1.0 + sum(abs2, x)

    for D in TEST_DIMS
        @testset "$(D)D" begin
            Ωₕ = mesh(sets[D], npts[D], ntuple(_ -> false, D))
            Wₕ = gridspace(Ωₕ)
            xs = axes_of(Ωₕ, D)
            u = parent(Rₕ(Wₕ, f))
            v = parent(Rₕ(Wₕ, g))

            masks = (ntuple(_ -> (true, true), D),
                ntuple(d -> d == D ? (false, true) : (d == 1, false), D))
            for mask in masks
                byhand = surface_byhand(xs, mask, u, v)
                @test byhand != 0
                @test Bramble._surface_sum(gpu, Ωₕ, mask, u, v) ≈ byhand
                for policy in (Bramble.CpuThreaded(), Bramble.CpuPolyester())
                    @test Bramble._surface_sum(policy, Ωₕ, mask, u, v) ≈ byhand
                end
            end
            mask = first(masks)
            @test_throws MethodError Bramble._surface_sum(
                Bramble.HostLocality(), gpu, Ωₕ, mask, u, v)
            @test_throws MethodError Bramble._surface_sum(
                Bramble.DeviceLocality(), Bramble.CpuSerial(), Ωₕ, mask, u, v)

            # The separable weights of every staggered set, unmasked and masked, the mask
            # both a `BitVector` and a lazy two-mask `MarkedIndicesUnion`.
            n = npoints(Ωₕ, Tuple)
            lin = LinearIndices(n)
            first_face = BitVector(vec([I[1] == 1 for I in CartesianIndices(n)]))
            last_face = BitVector(vec([I[D] == n[D] for I in CartesianIndices(n)]))
            union = Bramble.MarkedIndicesUnion((first_face, last_face))
            for S in (ntuple(identity, D), (D,), ())
                w = weights(Wₕ, Val(S))
                wt(I) = prod(
                    d -> d in S ? _backward_spacing_oracle(xs[d], I[d]) :
                         _half_spacing_oracle(xs[d], I[d]), 1:D)
                full = sum(wt(I) * u[lin[I]] * v[lin[I]] for I in CartesianIndices(n))
                on(I) = I[1] == 1 || I[D] == n[D]
                part = sum(wt(I) * u[lin[I]] * v[lin[I]] for I in CartesianIndices(n) if on(I))
                justfirst = sum(wt(I) * u[lin[I]] * v[lin[I]]
                for I in CartesianIndices(n) if I[1] == 1)
                if w isa Bramble.SeparableWeights
                    @test Bramble._dot(gpu, u, w, v) ≈ full
                    @test Bramble._dot_masked(gpu, u, w, v, first_face) ≈ justfirst
                    @test Bramble._dot_masked(gpu, u, w, v, union) ≈ part
                end
                @test Bramble._dot_masked(u, w, v, union) ≈ part
            end

            # The device seminorm walks every direction down to its `Val(0)` rung.
            byhand = snorm_sq_byhand(xs, u)
            uₕ = Rₕ(Wₕ, f)
            @test Bramble._sum_dirs_device(u, Wₕ, Ωₕ, n, Val(D), Val(D)) ≈ byhand
            @test snorm₁ₕ(uₕ)^2 ≈ byhand
        end
    end
end

# The `AbstractVector` method of `_weight_at` is the internal fallback for a dense weight:
# it reads by the linear index and ignores the `CartesianIndex`.
@testset "_weight_at on a dense weight" begin
    sep = Bramble.SeparableWeights{2, Float64, Vector{Float64}}(
        ([1.0, 2.0], [0.5, 4.0]), (2, 2)
    )
    dense = collect(sep)
    for (lin_idx, I) in enumerate(CartesianIndices((2, 2)))
        @test Bramble._weight_at(dense, I, lin_idx) == dense[lin_idx]
        @test Bramble._weight_at(dense, I, lin_idx) == Bramble._weight_at(sep, I, lin_idx)
    end
end

# A complex grid function against oracles built from its real and imaginary parts
# (gpena/Bramble.jl#644). The first argument is conjugated, so
# (u, v) = (ur, vr) + (ui, vi) + i[(ur, vi) - (ui, vr)] and ‖u‖² = ‖ur‖² + ‖ui‖². An
# unconjugated kernel gives (ur, vr) - (ui, vi) + i[(ur, vi) + (ui, vr)] instead.
_cplx_oracle(f, ur, ui, vr, vi) = complex(f(ur, vr) + f(ui, vi), f(ur, vi) - f(ui, vr))
_cplx_norm(f, ur, ui) = sqrt(f(ur)^2 + f(ui)^2)

@testset "Complex grid functions (#644)" begin
    I = interval(0.0, 1.0)
    @testset "$(D)D, $(nameof(typeof(p)))" for D in (1, 2), p in (Serial(), Parallel())

        S = D == 1 ? I : I × interval(-1.0, 1.0)
        Ωd = domain(S, :a => :xmin, :b => (D == 1 ? :xmax : :ymax))
        n = D == 1 ? 41 : (9, 11)
        W = gridspace(mesh(Ωd, n, ntuple(_ -> false, D); backend = backend(policy = p)))
        N = ndofs(W)
        ur, ui, vr, vi = (element(W) for _ in 1:4)
        ur .= sin.(1:N)
        ui .= cos.(2 .* (1:N)) .+ 0.5
        vr .= 1 ./ (1:N)
        vi .= sin.(3 .* (1:N)) .- 0.25
        u, v = element(W, ComplexF64), element(W, ComplexF64)
        u .= complex.(ur, ui)
        v .= complex.(vr, vi)

        @test innerₕ(u, v) ≈ _cplx_oracle(innerₕ, ur, ui, vr, vi)
        @test inner₊(u, v) ≈ _cplx_oracle(inner₊, ur, ui, vr, vi)
        for St in (D == 1 ? ((), (1,)) : ((), (1,), (2,), (1, 2)))
            f = (a, b) -> inner₊(a, b, Val(St))
            @test f(u, v) ≈ _cplx_oracle(f, ur, ui, vr, vi)
            fm = (a, b) -> inner₊(a, b, Val(St); markers = (:a, :b))
            @test fm(u, v) ≈ _cplx_oracle(fm, ur, ui, vr, vi)
        end
        for m in ((:a,), (:a, :b))
            fm = (a, b) -> innerₕ(a, b; markers = m)
            @test fm(u, v) ≈ _cplx_oracle(fm, ur, ui, vr, vi)
        end
        fΓ = (a, b) -> inner_Γ(a, b, :boundary)
        @test fΓ(u, v) ≈ _cplx_oracle(fΓ, ur, ui, vr, vi)

        uu = innerₕ(u, u)
        @test real(uu) > 0
        @test isapprox(imag(uu), 0; atol = 1.0e-14 * real(uu))

        for f in (normₕ, norm₊, snorm₁ₕ, norm₁ₕ, w -> norm(w, "1h"))
            @test f(u) isa Float64
            @test f(u) ≈ _cplx_norm(f, ur, ui)
        end

        # Real data takes the same kernels, so a norm is still the root of its inner product.
        @test bits_eq(normₕ(ur), sqrt(innerₕ(ur, ur)))
        @test bits_eq(norm₊(ur), sqrt(inner₊(ur, ur)))
        if p isa Serial
            @test_allocs innerₕ(u, v)
            @test_allocs snorm₁ₕ(u)
        end

        # A `Dual` is `Real`: no conjugation, and its norm is a `Dual` whose partial is the
        # derivative of t ↦ ‖ur + t ui‖ₕ at 0, (ur, ui)ₕ / ‖ur‖ₕ.
        ud = element(W, typeof(ForwardDiff.Dual(1.0, 1.0)))
        ud .= ForwardDiff.Dual.(ur, ui)
        nrm_d = normₕ(ud)
        @test nrm_d isa ForwardDiff.Dual
        @test ForwardDiff.value(nrm_d) ≈ normₕ(ur)
        @test ForwardDiff.partials(nrm_d, 1) ≈ innerₕ(ur, ui) / normₕ(ur)
    end
end

end # module SpaceInnerProductTests
