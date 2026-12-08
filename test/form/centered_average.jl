module FormCenteredAverageTests

using Test
using Bramble
using Random
import Bramble: Mcₓ, Mcᵧ, Mc₂, Mcₕ, CenteredAverage, D₋ₓ, TrialFunction
using ..TestUtils: _random_element, random_mesh, TEST_DIMS

@testset "Centered average in forms (#287)" begin
    Random.seed!(287)
    dirs = (Mcₓ, Mcᵧ, Mc₂)

    @testset "node construction" begin
        u = TrialFunction{2}()
        @test Mcₓ(u) isa CenteredAverage{2, 1}
        @test Mcᵧ(u) isa CenteredAverage{2, 2}
        @test Mcₕ(u) === (Mcₕ(u, Val(1)), Mcₕ(u, Val(2)))
        @test Mcₕ(u, 2) === Mcᵧ(u)
        @test !(Mcₕ(TrialFunction{1}()) isa Tuple)
    end

    for D in TEST_DIMS
        Wₕ = gridspace(random_mesh((9, 8, 7)[1:D]))
        uₕ, vₕ = _random_element(Wₕ), _random_element(Wₕ)
        for d in 1:D
            @testset "$(D)D, direction $d" begin
                A = assemble(form(Wₕ, Wₕ, (u, v) -> innerₕ(dirs[d](u), v)))
                @test parent(vₕ)' * (A * parent(uₕ)) ≈ innerₕ(dirs[d](uₕ), vₕ)
                B = assemble(form(Wₕ, Wₕ, (u, v) -> innerₕ(Mcₕ(u, d), v)))
                @test B ≈ A
                # The average on the test side.
                C = assemble(form(Wₕ, Wₕ, (u, v) -> innerₕ(u, dirs[d](v))))
                @test parent(vₕ)' * (C * parent(uₕ)) ≈ innerₕ(uₕ, dirs[d](vₕ))
            end
        end
        # A composed tap re-evaluates its inner stencil at the neighbour, so the composition
        # matches the runtime on a non-uniform mesh too.
        @testset "$(D)D composition with D₋ₓ" begin
            A = assemble(form(Wₕ, Wₕ, (u, v) -> innerₕ(Mcₓ(D₋ₓ(u)), v)))
            @test parent(vₕ)' * (A * parent(uₕ)) ≈ innerₕ(Mcₓ(D₋ₓ(uₕ)), vₕ)
        end
    end

    @testset "expression" begin
        Wₕ = gridspace(random_mesh((9, 8)))
        f = form(Wₕ, Wₕ, (u, v) -> innerₕ(Mcᵧ(D₋ₓ(u)), v))
        @test expression(f) == "innerₕ(Mcᵧ(D₋ₓ(u)), v)"
    end
end

end # module FormCenteredAverageTests
