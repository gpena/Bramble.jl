module FormExtendedOperatorsTests

using Test
using Bramble
using Bramble: Dcₕ, D̃ₕ, D̽ₕ
# Internal since v3.0 (gpena/Bramble.jl#211): defined and documented, not exported.
import Bramble: D₊ₓ, D₊ᵧ, M₊ₓ, M₊ᵧ
using Random
using ..TestUtils: WITH_3D_TESTS
# The construction `stencil_matrix` is checked against, kept with the space tests.
include(joinpath(@__DIR__, "..", "space", "kronecker_oracle.jl"))
using .KroneckerOracle: kronecker_operator_matrix
using Bramble:
               IdentityOperator,
               TrialFunction,
               IndexedTrialFunction,
               IndexedTestFunction,
               LazyOp,
               JumpNode,
               CenteredDifference,
               StarDifference,
               CrossWeightedDifference,
               local_stencil,
               ScalarGridSpace,
               space_weights,
               resolve_ast,
               is_symbolic,
               trial_component_or_nothing,
               test_component_or_nothing,
               indices,
               restrict_to,
               Dcᵧ,
               Dc₂,
               Dcₓ,
               D̃ᵧ,
               D̃₂,
               D̃ₓ,
               D̽ᵧ,
               D̽₂,
               D̽ₓ,
               D₋ᵧ,
               D₋ₓ,
               Mᵧ,
               Mₓ,
               Mcᵧ,
               Mcₓ,
               jumpᵧ,
               jump₂,
               jumpₓ

# The four remaining operator families, as symbolic nodes: the jump, the centered
# difference, the averaged-spacing forward difference and the cross-weighted centered
# difference.
#
# The space layer had all four on grid functions; the form layer had none of them, so a
# form could only be written from one-sided differences and averages. Three of the four
# have no *matrix* in the space layer either (`Dcₓ(Ωₕ)` is a MethodError, only `Dcₓ(uₕ)`
# exists), so these nodes are the only route from those operators into an assembled form.
#
# Which is what the central test below rests on. A node is right exactly when applying its
# stencil to a grid function reproduces what the space-layer operator returns for the same
# grid function, and those operators are already tested against their definitions. So the
# stencils are checked against trusted numbers rather than against the algebra that
# produced them.

# Apply a symbolic stencil across the grid, the way assembly will: sum `coefficient ×
# u[I + offset]` over the stencil at each point. Also counts any live coefficient pointing
# off the grid, which must never happen: a truncated point zeroes its coefficients and
# keeps its offsets, so an out-of-range offset must always carry a zero.
function apply_stencil(node, Wₕ, uₕ)
    Ωₕ = mesh(Wₕ)
    idx = indices(Ωₕ)
    lin = LinearIndices(idx)
    u = parent(uₕ)
    out = zeros(eltype(u), length(u))
    escaped = 0
    for I in idx
        acc = zero(eltype(u))
        for (off, c) in local_stencil(node, Wₕ, I, nothing, lin[I])
            J = CartesianIndex(Tuple(I) .+ off)
            if J in idx
                acc += c * u[lin[J]]
            elseif c != 0
                escaped += 1
            end
        end
        out[lin[I]] = acc
    end
    return out, escaped
end

@testset "Extended operators" begin
    @testset "Operator reproduction" begin
        Random.seed!(20260831)

        @testset "1D" begin
            for unif in (true, false)
                Ωₕ = mesh(domain(interval(0.0, 1.0)), 9, unif)
                Wₕ = gridspace(Ωₕ)
                id = IdentityOperator(Wₕ)
                uₕ = Rₕ(Wₕ, x -> x^3 + sin(3x) + 1)
                # the four new families, and the four that were already here; with
                # `get_derivative_matrix_and_scale` gone, this is what pins the one-sided
                # nodes to the operators they stand for
                for (node, op) in (
                    (jumpₓ(id), jumpₓ),
                    (Dcₓ(id), Dcₓ),
                    (D̃ₓ(id), D̃ₓ),
                    (D̽ₓ(id), D̽ₓ),
                    (D₋ₓ(id), D₋ₓ),
                    (D₊ₓ(id), D₊ₓ),
                    (Mₓ(id), Mₓ),
                    (M₊ₓ(id), M₊ₓ)
                )
                    got, escaped = apply_stencil(node, Wₕ, uₕ)
                    @test got ≈ parent(op(uₕ)) rtol=1e-12
                    @test escaped == 0
                end
            end
        end

        @testset "2D" begin
            Ωₕ = mesh(
                domain(interval(0.0, 1.0) × interval(0.0, 1.0)), (6, 7), (true, false)
            )
            Wₕ = gridspace(Ωₕ)
            id = IdentityOperator(Wₕ)
            uₕ = Rₕ(Wₕ, x -> exp(x[1]) * (x[2]^2 + 1))
            for (node, op) in (
                (jumpₓ(id), jumpₓ),
                (jumpᵧ(id), jumpᵧ),
                (Dcₓ(id), Dcₓ),
                (Dcᵧ(id), Dcᵧ),
                (D̃ₓ(id), D̃ₓ),
                (D̃ᵧ(id), D̃ᵧ),
                (D̽ₓ(id), D̽ₓ),
                (D̽ᵧ(id), D̽ᵧ)
            )
                got, escaped = apply_stencil(node, Wₕ, uₕ)
                @test got ≈ parent(op(uₕ)) rtol=1e-12
                @test escaped == 0
            end
        end

        # 3D only: runs nightly (`slow`).
        WITH_3D_TESTS && @testset "3D directions" begin
            Ωₕ = mesh(
                domain(box((0.0, 0.0, 0.0), (1.0, 1.0, 1.0))),
                (4, 5, 4),
                (false, true, false)
            )
            Wₕ = gridspace(Ωₕ)
            id = IdentityOperator(Wₕ)
            uₕ = Rₕ(Wₕ, x -> x[1]^2 + 2x[2] + sin(x[3]) + 1)
            for (node, op) in ((jump₂(id), jump₂), (Dc₂(id), Dc₂), (D̃₂(id), D̃₂), (D̽₂(id), D̽₂))
                got, escaped = apply_stencil(node, Wₕ, uₕ)
                @test got ≈ parent(op(uₕ)) rtol=1e-12
                @test escaped == 0
            end
        end
    end

    # Every node's weights, read off `local_stencil` over a trial leaf at every point, are
    # the rows of the Kronecker oracle for its family (gpena/Bramble.jl#1037): both axes of
    # a 2D mesh graded in both, so each axis reads its own spacings, and every boundary row.
    # The oracle shares no code with the nodes; it builds the same arithmetic (a weight
    # times the 0/±1 entries of the shift products, `+` in the same order for `D̽`'s
    # diagonal), so the rows are compared exactly, on Float32 as on Float64. Every weight
    # must also carry the space's element type, which a Float64 literal would break on the
    # Float32 mesh. The averages run on Float32 only, and also against their
    # `stencil_matrix` (the `AvgOp` weights).
    @testset "Node stencils vs Kronecker (#1037)" begin
        u = TrialFunction{2}()

        # the node's stencil as a matrix, one row per point; an off-grid tap is counted,
        # and must carry no weight
        function stencil_rows(node, Wₕ)
            idx = indices(mesh(Wₕ))
            lin = LinearIndices(idx)
            A = zeros(eltype(Wₕ), length(idx), length(idx))
            escaped = 0
            for I in idx, (o, w) in local_stencil(node, Wₕ, I, nothing, lin[I])

                J = CartesianIndex(Tuple(I) .+ o)
                if J in idx
                    A[lin[I], lin[J]] += w
                elseif !iszero(w)
                    escaped += 1
                end
            end
            return A, escaped
        end

        # every weight of the node's stencil, at every point, has the space's element type
        function eltype_kept(node, Wₕ)
            lin = LinearIndices(indices(mesh(Wₕ)))
            T = eltype(Wₕ)
            return all(I -> all(((_, w),) -> w isa T,
                    local_stencil(node, Wₕ, I, nothing, lin[I])), indices(mesh(Wₕ)))
        end

        Ω64 = mesh(
            domain(interval(0.0, 1.0) × interval(0.0, 2.0)), (7, 6), (false, false))
        Ω32 = mesh(domain(interval(0.0f0, 1.0f0) × interval(0.0f0, 2.0f0)), (7, 6),
            (false, false); backend = backend(Float32))
        for Ωₕ in (Ω64, Ω32),
            (name, ops) in (("D₋", (D₋ₓ, D₋ᵧ)), ("D₊", (D₊ₓ, D₊ᵧ)), ("Dc", (Dcₓ, Dcᵧ)),
                ("D̃", (D̃ₓ, D̃ᵧ)), ("D̽", (D̽ₓ, D̽ᵧ))),
            d in 1:2
            Wₕ = gridspace(Ωₕ)
            @testset "$name axis $d, $(eltype(Wₕ))" begin
                @test eltype_kept(ops[d](u), Wₕ)
                A, escaped = stencil_rows(ops[d](u), Wₕ)
                @test escaped == 0
                @test A == Matrix(kronecker_operator_matrix(Ωₕ, ops[d]))
            end
        end

        W32 = gridspace(Ω32)
        for (name, ops) in (("M", (Mₓ, Mᵧ)), ("M₊", (M₊ₓ, M₊ᵧ)), ("Mc", (Mcₓ, Mcᵧ))),
            d in 1:2

            @testset "$name axis $d, Float32" begin
                @test eltype_kept(ops[d](u), W32)
                A, escaped = stencil_rows(ops[d](u), W32)
                @test escaped == 0
                @test A == Matrix(kronecker_operator_matrix(Ω32, ops[d]))
                @test A == Matrix(ops[d](Ω32))
            end
        end

        # The public constructor takes weights of another element type than the mesh's, so
        # this space is Float32 over a Float64 mesh: the `AvgOp` weights, read off the mesh,
        # must still arrive in the space's element type, with the Float32 rows.
        Wmix = ScalarGridSpace(Ω64, space_weights(Ω32))
        for (name, ops) in (("M", (Mₓ, Mᵧ)), ("M₊", (M₊ₓ, M₊ᵧ)), ("Mc", (Mcₓ, Mcᵧ))),
            d in 1:2

            @testset "$name axis $d, mixed eltype" begin
                @test eltype_kept(ops[d](u), Wmix)
                A, escaped = stencil_rows(ops[d](u), Wmix)
                @test escaped == 0
                @test A == Matrix(kronecker_operator_matrix(Ω32, ops[d]))
            end
        end
    end

    @testset "Boundary conventions" begin
        Ωₕ = mesh(domain(interval(0.0, 1.0)), 5, false)
        Wₕ = gridspace(Ωₕ)
        id = IdentityOperator(Wₕ)
        n = npoints(Ωₕ)
        at_end = CartesianIndex(n)
        at_start = CartesianIndex(1)
        coeffs(node, I, l) = last.(local_stencil(node, Wₕ, I, nothing, l))

        # the jump does NOT truncate: the missing u_{n+1} is taken as zero, so -uₙ
        # survives. That is what makes it agree with its matrix, whose last row is
        # [0 … 0 -1].
        jump_end = local_stencil(jumpₓ(id), Wₕ, at_end, nothing, n)
        @test any(!iszero, coeffs(jumpₓ(id), at_end, n))
        @test sum(c for (o, c) in jump_end if o == (0,)) == -1.0
        @test all(iszero(c) for (o, c) in jump_end if o == (1,))
        @test Matrix(jumpₓ(Ωₕ))[n, n] == -1.0            # and the matrix agrees

        # the scaled differences do truncate, at whichever ends they need a neighbour
        @test all(iszero, coeffs(D̃ₓ(id), at_end, n))
        @test all(iszero, coeffs(Dcₓ(id), at_end, n))
        @test all(iszero, coeffs(Dcₓ(id), at_start, 1))

        # an averaged-spacing forward difference is fine at the first point (it only
        # reaches forward)
        @test any(!iszero, coeffs(D̃ₓ(id), at_start, 1))

        # D̽ₕ has no truncated-boundary convention of its own: with no far neighbour it
        # collapses to the one-sided difference the near side still gives, D₊ at the
        # first point and D₋ at the last (gpena/Bramble.jl#183)
        start_st = local_stencil(D̽ₓ(id), Wₕ, at_start, nothing, 1)
        @test sum(c for (o, c) in start_st if o == (1,)) == 1 / spacing(Ωₕ, 1)
        @test sum(c for (o, c) in start_st if o == (0,)) == -1 / spacing(Ωₕ, 1)
        @test all(iszero(c) for (o, c) in start_st if o == (-1,))

        end_st = local_stencil(D̽ₓ(id), Wₕ, at_end, nothing, n)
        @test sum(c for (o, c) in end_st if o == (0,)) == 1 / spacing(Ωₕ, n)
        @test sum(c for (o, c) in end_st if o == (-1,)) == -1 / spacing(Ωₕ, n)
        @test all(iszero(c) for (o, c) in end_st if o == (1,))
    end

    @testset "Stencil shapes" begin
        Ωₕ = mesh(domain(interval(0.0, 1.0)), 7, false)
        Wₕ = gridspace(Ωₕ)
        id = IdentityOperator(Wₕ)
        I = CartesianIndex(4)
        offsets(node) = sort(collect(Set(first.(local_stencil(node, Wₕ, I, nothing, 4)))))

        @test offsets(jumpₓ(id)) == [(0,), (1,)]          # two point, forward
        @test offsets(D̃ₓ(id)) == [(0,), (1,)]        # two point, forward
        @test offsets(Dcₓ(id)) == [(-1,), (1,)]           # two point, skipping the centre
        @test offsets(D̽ₓ(id)) == [(-1,), (0,), (1,)]     # three point

        # a constant differences to zero under all four, and the jump too
        cₕ = Rₕ(Wₕ, x -> 3.0)
        for node in (Dcₓ(id), D̃ₓ(id), D̽ₓ(id), jumpₓ(id))
            got, _ = apply_stencil(node, Wₕ, cₕ)
            # the jump keeps -uₙ at the far end, so only the interior is zero there
            @test all(≈(0.0; atol = 1e-11), got[1:(end - 1)])
        end
    end

    @testset "Node composition" begin
        Ωₕ = mesh(domain(interval(0.0, 1.0) × interval(0.0, 1.0)), (6, 6), (true, false))
        Wₕ = gridspace(Ωₕ)
        id = IdentityOperator(Wₕ)
        uₕ = Rₕ(Wₕ, x -> x[1] * x[2] + 1)

        # each wraps whatever it is given, so a difference of an average is a difference
        # of an average: checked against doing the two in turn on grid functions
        got, escaped = apply_stencil(Dcₓ(Mᵧ(id)), Wₕ, uₕ)
        @test escaped == 0
        @test got ≈ parent(Dcₓ(Mᵧ(uₕ))) rtol=1e-12

        got2, escaped2 = apply_stencil(jumpᵧ(D₋ₓ(id)), Wₕ, uₕ)
        @test escaped2 == 0
        @test got2 ≈ parent(jumpᵧ(D₋ₓ(uₕ))) rtol=1e-12

        # and scaling passes straight through
        got3, _ = apply_stencil(3 * D̽ₓ(id), Wₕ, uₕ)
        @test got3 ≈ 3 .* parent(D̽ₓ(uₕ)) rtol=1e-12
    end

    @testset "Vector forms" begin
        Ωₕ = mesh(domain(interval(0.0, 1.0) × interval(0.0, 1.0)), (5, 6), (true, false))
        Wₕ = gridspace(Ωₕ)
        id = IdentityOperator(Wₕ)

        @test jumpₕ(id) isa NTuple{2, JumpNode}
        @test Dcₕ(id) isa NTuple{2, CenteredDifference}
        @test D̃ₕ(id) isa NTuple{2, StarDifference}
        @test D̽ₕ(id) isa NTuple{2, CrossWeightedDifference}

        @test jumpₕ(id)[1] === jumpₓ(id)
        @test jumpₕ(id)[2] === jumpᵧ(id)
        @test Dcₕ(id)[2] === Dcᵧ(id)
        @test D̽ₕ(id)[1] === D̽ₓ(id)

        # in one dimension the node itself, not a one-element tuple, as ∇ₕ already does
        Ω1 = mesh(domain(interval(0.0, 1.0)), 7, true)
        id1 = IdentityOperator(gridspace(Ω1))
        for f in (jumpₕ, Dcₕ, D̃ₕ, D̽ₕ)
            @test !(f(id1) isa Tuple)
        end
        @test jumpₕ(id1) === jumpₓ(id1)
        @test D̽ₕ(id1) === D̽ₓ(id1)
    end

    @testset "Trait responses" begin
        Ωₕ = mesh(domain(interval(0.0, 1.0) × interval(0.0, 1.0)), (5, 5), (true, true))
        Wₕ = gridspace(Ωₕ)
        id = IdentityOperator(Wₕ)
        u = TrialFunction{2}()

        for (f, T) in (
            (jumpₓ, JumpNode),
            (jumpᵧ, JumpNode),
            (Dcₓ, CenteredDifference),
            (Dcᵧ, CenteredDifference),
            (D̃ₓ, StarDifference),
            (D̃ᵧ, StarDifference),
            (D̽ₓ, CrossWeightedDifference),
            (D̽ᵧ, CrossWeightedDifference)
        )
            node = f(id)
            @test node isa T
            @test node isa LazyOp{2}
            @test resolve_ast(node) isa T
            @test !is_symbolic(node)
            @test is_symbolic(f(u))            # symbolic through the wrapper
        end
        # a 2D operator has no `z`: the node refuses it when built (gpena/Bramble.jl#624)
        @test_throws ArgumentError(
            "the stencil direction must be between 1 and 2, got 3") D̃₂(id)
        @test_throws ArgumentError D̃₂(u)

        # the three without a matrix form; the jump has one
        Extended = Union{CenteredDifference, StarDifference, CrossWeightedDifference}
        @test Dcₓ(id) isa Extended
        @test D̃ᵧ(id) isa Extended
        @test D̽ₓ(id) isa Extended
        @test !(jumpₓ(id) isa Extended)   # the jump has a matrix
    end

    @testset "Composite space" begin
        Ωₕ = mesh(domain(interval(0.0, 1.0) × interval(0.0, 1.0)), (5, 5), (true, false))
        Wₕ = gridspace(Ωₕ)
        Vₕ = gridspace(Ωₕ, Val(3))
        idv = IdentityOperator(Vₕ)
        id = IdentityOperator(Wₕ)

        for f in (jumpₓ, jumpᵧ, Dcₓ, Dcᵧ, D̃ₓ, D̽ₓ, D̽ᵧ)
            @test f(idv) isa LazyOp{2}
            @test resolve_ast(f(idv)) isa LazyOp{2}
        end
        @test D̽ₕ(idv) isa NTuple{2, CrossWeightedDifference}
        @test jumpₕ(idv) isa NTuple{2, JumpNode}

        # the offsets are grid coordinates, which the components share, so the stencil is
        # the same one the scalar space gives
        lin = LinearIndices(indices(mesh(Vₕ)))
        I = CartesianIndex(3, 3)
        for f in (jumpₓ, Dcₓ, D̃ᵧ, D̽ₓ)
            @test local_stencil(f(idv), Vₕ, I, nothing, lin[I]) ==
                  local_stencil(f(id), Wₕ, I, nothing, lin[I])
        end
    end
end

end # module FormExtendedOperatorsTests
