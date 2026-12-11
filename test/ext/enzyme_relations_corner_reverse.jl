module ExtEnzymeRelationsCornerReverseTests

# Enzyme's reverse mode through `constrained` on a composite where tractions meet at a
# one-sided corner, with a parameter in their operators (`λ` in `K`, `β` in `β * u(i)`),
# against ForwardDiff. It came out wrong while the corner's `push!`es grew the entries of
# the relation rows (gpena/Bramble.jl#1180); `_relation_rows` now reserves their room once.
# Forward mode is checked in test/ext/enzyme_relations_corner.jl (#1226). These cells were
# in test/ext/enzyme_relations_composite.jl until they pushed that child past 10 GB: one
# reverse compile of this loss peaks near 7.3 GB.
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

const RUN_ENZYME = _have(:Enzyme) && TEST_FILE == "ext/enzyme_relations_corner_reverse.jl"
RUN_ENZYME && @eval using Enzyme

include(joinpath(@__DIR__, "enzyme_relations_helpers.jl"))

const TOL = 1e-8

# The loss of tractions on `:xmin` and `:ymin` of `W × W`, with `λ = p[1]` in the
# operators' `K` (`:λ`) or `β = p[1]` in `β * u(i)` on one traction of each facet (`:β`),
# the other facets clamped: their corner moves its entries through the one-sided difference
# (`Bramble._one_sided_corner!`). One closure type for both, so Enzyme compiles its reverse
# pass once.
function _corner_loss(W, what::Symbol)
    function f(p)
        λ = what === :λ ? p[1] : 2.0
        β = what === :β ? p[1] : 0.0
        C = constrained(W × W,
            u -> (:xmin => β * u(1) + _trac(u, 1, λ) => 1.0,
                :xmin => _trac(u, 2, λ) => 0.0, :ymin => _trac(u, 1, λ) => 0.0,
                :ymin => β * u(2) + _trac(u, 2, λ) => 0.3, _clamped(:xmax, u)...,
                _clamped(:ymax, u)...))
        E, d = Bramble.closure(C)
        return sum(abs2, nonzeros(E)) + sum(abs2, d)
    end
    return f
end

@testset verbose=true "one-sided corner, reverse (#1180)" begin
    if RUN_ENZYME
        Wb = gridspace(ghost_mesh(CpuSerial(), (7, 6)); ghosts = :boundary)
        @testset "$what, reverse (#1180)" for what in (:β, :λ)
            f = _corner_loss(Wb, what)
            ref = DI.gradient(f, DI.AutoForwardDiff(), [2.0])
            @test abs(only(ref)) > 1e-6
            @test _relerr(DI.gradient(f, _auto(Enzyme.Reverse), [2.0]), ref) < TOL
        end
    end
end

end
