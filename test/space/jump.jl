# `setup_test_grid` comes from the vector-element tests. `runtests.jl` includes them first;
# a standalone run of this file does not, so it loads them when they are missing.
isdefined(@__MODULE__, :SpaceVectorElementsTests) ||
    include(joinpath(@__DIR__, "vector_elements.jl"))

module SpaceJumpTests

using Test
using Bramble
using Bramble: VectorElement, jumpᵧ, jump₂, jumpₓ
import Bramble: forward_difference, jump, diff₊ₓ, M₊ₓ, M₊ᵧ
using LinearAlgebra: norm, Diagonal, diag
using Supposition
using ..TestUtils: WITH_SLOW_TESTS, TEST_DIMS
using ..SpaceVectorElementsTests: setup_test_grid

# There is one jump, not a forward and a backward pair: the jump belongs to the interface
# between two cells rather than to a direction of travel across it. It is arithmetically
# the unscaled forward difference, u_{i+1} - u_i, and forwards to it.

@testset "Jump operators" begin
    for D in TEST_DIMS
        @testset "$D-Dimensional Tests" begin
            dims, Wₕ, uₕ = setup_test_grid(Val(D))
            Ωₕ = mesh(Wₕ)

            # Define a linear test function and project it onto the grid
            coeffs = (2.0, 3.0, 5.0)
            linear_func(x) = sum(coeffs[i] * x[i] for i in 1:D)
            Rₕ!(uₕ, linear_func)

            for i in 1:D
                # the primary applicator against the unscaled forward difference it
                # forwards to
                res_oop = jump(uₕ, Val(i))
                @test norm(res_oop .- forward_difference(uₕ, Val(i))) < 1e-14
            end

            # the definition itself, u_{i+1} - u_i, read off the values
            u = parent(uₕ)
            r = reshape(parent(jumpₓ(uₕ)), dims)
            ur = reshape(u, dims)
            n1 = dims[1]
            for I in CartesianIndices(r)
                if I[1] < n1
                    Inext = I + CartesianIndex(ntuple(k -> k == 1 ? 1 : 0, D))
                    @test r[I] ≈ ur[Inext] - ur[I]
                else
                    # no forward neighbour: treated as though it were zero, as in diff₊ₓ
                    @test r[I] ≈ -ur[I]
                end
            end

            # the directional aliases
            @test norm(jumpₓ(uₕ) - jump(uₕ, Val(1))) < 1e-14
            D >= 2 && @test norm(jumpᵧ(uₕ) - jump(uₕ, Val(2))) < 1e-14
            D >= 3 && @test norm(jump₂(uₕ) - jump(uₕ, Val(3))) < 1e-14

            # the vectorial alias: a bare element in 1D, a tuple above it
            jumps = jumpₕ(uₕ)
            if D == 1
                @test jumps isa VectorElement
                @test norm(jumps - jump(uₕ, Val(1))) < 1e-14
            else
                @test jumps isa NTuple{D, VectorElement}
                for i in 1:D
                    @test norm(jumps[i] - jump(uₕ, Val(i))) < 1e-14
                end
            end
        end
    end

    @testset "No directional variant" begin
        # The ₋/₊ pair was removed: a backward jump names the same interface as the
        # forward one seen from the other side, so it was the same numbers shifted by an
        # index rather than a second operator.
        for name in (:jump₋ₓ, :jump₋ᵧ, :jump₋₂, :jump₋ₕ, :jump₊ₓ, :jump₊ᵧ, :jump₊₂, :jump₊ₕ)
            @test !isdefined(Bramble, name)
        end
        for name in (:jumpₓ, :jumpᵧ, :jump₂, :jumpₕ)
            @test isdefined(Bramble, name)
            @test Base.ispublic(Bramble, name)
        end
        @test Base.isexported(Bramble, :jumpₕ)
        for name in (:jumpₓ, :jumpᵧ, :jump₂)
            @test !Base.isexported(Bramble, name)
        end
    end

    @testset "Symbolic node: stencil and rendering" begin
        # The node's stencil takes the forward neighbour and the point itself with weights 1
        # and -1, and at the last point along the direction the forward term goes: -uₙ, as
        # in the matrix. A `Ref{Any}` makes each call compile out of line, on a mesh no other
        # test builds, so the one-line and multi-line methods are each counted.
        Wₕ = gridspace(mesh(domain(interval(0.0, 1.0) × interval(0.0, 1.0)), (4, 5), (false, false)))
        node = Ref{Any}(jumpₓ(Bramble.trial_function(Wₕ)))[]
        @test node isa Bramble.JumpNode
        @test Bramble._stencil_taps(node) == (Val(1), Val(0))
        @test Bramble._stencil_weights(node, Wₕ, CartesianIndex(2, 3)) == (1, -1)
        @test Bramble._stencil_weights(node, Wₕ, CartesianIndex(4, 3)) == (0, -1)
        @test Bramble._stencil_weights(node, Wₕ, CartesianIndex(4, 1)) == (0, -1)
        nodeᵧ = Ref{Any}(jumpᵧ(Bramble.trial_function(Wₕ)))[]
        @test Bramble._stencil_weights(nodeᵧ, Wₕ, CartesianIndex(4, 4)) == (1, -1)
        @test Bramble._stencil_weights(nodeᵧ, Wₕ, CartesianIndex(1, 5)) == (0, -1)
        @test Bramble._expression_stem(node) == "jump"

        # through the public call: the rendering names the jump, and each row of the
        # assembled matrix is the weight of its point times the row of the jump matrix
        f = form(Wₕ, Wₕ, (u, v) -> innerₕ(jumpₓ(u), v))
        @test expression(f) == "innerₕ(jumpₓ(u), v)"
        J = Matrix(assemble(f))
        Jₘ = Matrix(jumpₓ(Wₕ))
        @test all(<(0), diag(J))
        @test J ≈ Diagonal(-diag(J)) * Jₘ
    end

    WITH_SLOW_TESTS && @testset "Leibniz product rule" begin
        positive_h = Data.Floats{Float64}(;
            minimum = 0.01, maximum = 10.0, nans = false, infs = false
        )
        field_val = Data.Floats{Float64}(;
            minimum = -100.0, maximum = 100.0, nans = false, infs = false
        )

        # 1D: jump(u .* v) == M₊(u) .* jump(v) .+ jump(u) .* M₊(v) across interior interfaces
        @check function check_leibniz_1d(
                h = Data.Vectors(positive_h; min_size = 2, max_size = 25),
                u_raw = Data.Vectors(field_val; min_size = 26, max_size = 26),
                v_raw = Data.Vectors(field_val; min_size = 26, max_size = 26)
        )
            n = length(h) + 1
            Ωₕ = mesh(domain(interval(0.0, 1.0)), n, false)
            Wₕ = gridspace(Ωₕ)

            u_vec = copy(u_raw[1:n])
            v_vec = copy(v_raw[1:n])
            uv_vec = u_vec .* v_vec

            uₕ = element(Wₕ, u_vec)
            vₕ = element(Wₕ, v_vec)
            uvₕ = element(Wₕ, uv_vec)

            j_uv = parent(jumpₓ(uvₕ))[1:(n - 1)]
            leibniz = (parent(M₊ₓ(uₕ)) .* parent(jumpₓ(vₕ)) .+ parent(jumpₓ(uₕ)) .* parent(
                M₊ₓ(vₕ)
            ))[1:(n - 1)]

            scale = max(maximum(abs, j_uv), maximum(abs, leibniz), 1.0)
            isapprox(j_uv, leibniz; atol = 1e-10 * scale, rtol = 1e-10)
        end

        # 2D: holds across every coordinate interface
        @check function check_leibniz_2d(
                hx = Data.Vectors(positive_h; min_size = 2, max_size = 8),
                hy = Data.Vectors(positive_h; min_size = 2, max_size = 8),
                u_raw = Data.Vectors(field_val; min_size = 81, max_size = 81),
                v_raw = Data.Vectors(field_val; min_size = 81, max_size = 81)
        )
            nx = length(hx) + 1
            ny = length(hy) + 1
            total = nx * ny

            Ωₕ = mesh(
                domain(interval(0.0, 1.0) × interval(0.0, 1.0)), (nx, ny), (false, false)
            )
            Wₕ = gridspace(Ωₕ)

            u_vec = copy(u_raw[1:total])
            v_vec = copy(v_raw[1:total])
            uv_vec = u_vec .* v_vec

            uₕ = element(Wₕ, u_vec)
            vₕ = element(Wₕ, v_vec)
            uvₕ = element(Wₕ, uv_vec)

            j_x = reshape(parent(jumpₓ(uvₕ)), nx, ny)
            leibniz_x = reshape(
                parent(M₊ₓ(uₕ)) .* parent(jumpₓ(vₕ)) .+
                parent(jumpₓ(uₕ)) .* parent(M₊ₓ(vₕ)),
                nx,
                ny
            )
            scale_x = max(maximum(abs, j_x[1:(nx - 1), :]), 1.0)
            ok_x = isapprox(
                j_x[1:(nx - 1), :],
                leibniz_x[1:(nx - 1), :];
                atol = 1e-10 * scale_x,
                rtol = 1e-10
            )

            j_y = reshape(parent(jumpᵧ(uvₕ)), nx, ny)
            leibniz_y = reshape(
                parent(M₊ᵧ(uₕ)) .* parent(jumpᵧ(vₕ)) .+
                parent(jumpᵧ(uₕ)) .* parent(M₊ᵧ(vₕ)),
                nx,
                ny
            )
            scale_y = max(maximum(abs, j_y[:, 1:(ny - 1)]), 1.0)
            ok_y = isapprox(
                j_y[:, 1:(ny - 1)],
                leibniz_y[:, 1:(ny - 1)];
                atol = 1e-10 * scale_y,
                rtol = 1e-10
            )

            ok_x && ok_y
        end
    end
end

end # module SpaceJumpTests
