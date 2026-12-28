module ExtEnzymeRelationsDenseTests

# Enzyme through the dense blocks of coupled ghosts in `constrained` (gpena/Bramble.jl#1176).
#
# A conormal `∂ₙ(u; K)` with a full `K` couples the ghosts of a corner, and `_block_solve`
# solves each such block with a dense LU, for which Enzyme has no derivative in either
# mode (#1176). `Bramble._dense_block_solve` holds that LU and has rules of its own; its
# cells check them on blocks of two and three, then through `constrained`.
#
# The gradients are checked as in test/ext/enzyme_relations.jl. These cells were there until
# that child's peak footprint came close to the 10 GB cap.
#
# Enzyme is not in test/Project.toml: load it first, through a temporary environment
# (test/ext/enzyme_policy_cases.jl says how). Without it the file runs nothing, and with it
# the file runs only as its own `ENZYME_FILES` child, so its compiled code is released.

using Test
using Bramble
using Bramble: CpuSerial
using ForwardDiff
using SparseArrays: nonzeros
import DifferentiationInterface as DI
using ..TestUtils: _have, ghost_mesh, TEST_FILE

const RUN_ENZYME = _have(:Enzyme) && TEST_FILE == "ext/enzyme_relations_dense.jl"
RUN_ENZYME && @eval using Enzyme

include(joinpath(@__DIR__, "enzyme_relations_helpers.jl"))

const TOL = 1e-8
const X0 = [1.3]

# A loss of `Bramble._dense_block_solve` on the block `C₀ + p₁ C₁`, with right-hand sides
# `B₀ + p₂ B₁` and `b₀ + p₃ b₁`: every input active, each through a parameter of its own,
# so forward mode runs the rule on a batch of three lanes.
function _block_loss(C₀, C₁)
    n = size(C₀, 1)
    B₀, B₁ = reshape(collect(1.0:(2n)), n, 2) ./ 3, reshape(collect((2n):-1:1.0), n, 2) ./ 7
    b₀, b₁ = collect(1.0:n), collect(n:-1.0:1) ./ 5
    function f(p)
        X, x, _ = Bramble._dense_block_solve(C₀ .+ p[1] .* C₁, B₀ .+ p[2] .* B₁,
            b₀ .+ p[3] .* b₁)
        return sum(abs2, X) + sum(abs2, x)
    end
    return f
end

# The loss of a datum `g` on every facet of the conormal `∂ₙ(u; K)` with a full `K`, whose
# corners couple two ghosts in a block.
function _conormal_loss(W)
    K = [2.0 1.0; 1.0 2.0]
    function f(p)
        g = p[1]
        C = constrained(W,
            u -> map(F -> F => ∂ₙ(u; K) => (y -> g * (y[1] - y[2])),
                (:xmin, :xmax, :ymin, :ymax)))
        return sum(abs2, C.d) + sum(abs2, nonzeros(C.E))
    end
    return f
end

@testset verbose=true "constrained relations, dense blocks, Enzyme (#1176)" begin
    if RUN_ENZYME
        modes = ((:reverse, Enzyme.Reverse), (:forward, Enzyme.Forward))

        # Non-symmetric blocks, so a transpose missing from the reverse rule shows.
        blocks = (("2 × 2", [3.0 0.5; 0.25 2.0], [0.2 0.1; 0.05 0.3]),
            ("3 × 3", [4.0 1.0 0.5; 0.3 3.0 0.7; 0.2 0.6 2.5],
                [0.2 0.1 0.3; 0.05 0.3 0.1; 0.4 0.2 0.1]))
        ext = Base.get_extension(Bramble, :BrambleEnzymeExt)
        @testset "dense block $label, $mname (#1176)" for (mname, mode) in modes,
            (label, C₀, C₁) in blocks

            entries = ext._rule_entries(:_dense_block_solve)
            p₀ = [0.7, -0.4, 1.1]
            ref = DI.gradient(_block_loss(C₀, C₁), DI.AutoForwardDiff(), p₀)
            g = DI.gradient(_block_loss(C₀, C₁), _auto(mode), p₀)
            @test all(r -> abs(r) > 1e-6, ref)
            @test _relerr(g, ref) < TOL
            @test ext._rule_entries(:_dense_block_solve) > entries
        end

        @testset "conormal coupled ghosts, $mname (#1176)" for (mname, mode) in modes
            Wb = gridspace(ghost_mesh(CpuSerial(), (7, 6)); ghosts = :boundary)
            f = _conormal_loss(Wb)
            ref = DI.gradient(f, DI.AutoForwardDiff(), X0)
            @test abs(only(ref)) > 1e-6
            @test _relerr(DI.gradient(f, _auto(mode), X0), ref) < TOL
        end
    end
end

end
