module ExtEnzymeRelationsComposite3Tests

# Enzyme's reverse mode through `constrained` on three components, `constrained(W × W × W,
# …)` (gpena/Bramble.jl#1508). Two components pass in test/ext/enzyme_relations_composite.jl;
# three used to stop with an `EnzymeInternalError` in `_composite_closure`, after 15 to 19
# minutes of compilation, until the index sets of the closure (`_composite_structure`) were
# marked inactive. Checked on the 7 by 6 non-uniform `ghost_mesh`: constant relations and a
# datum on one component, reverse against `AutoForwardDiff()` to 1e-8 relative, and
# ForwardDiff against a central difference (`h = 1e-4`) to 1e-5. A Robin coefficient and
# Dirichlet data that depend on the parameter are in test/ext/enzyme_relations_parameter.jl
# and enzyme_relations_parameter3.jl (#1515). Its own file, so its child stays under the
# 10 GB cap that enzyme_relations_composite.jl once passed as one file.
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
using ..TestUtils: _have, _fd, ghost_mesh, TEST_FILE

const RUN_ENZYME = _have(:Enzyme) && TEST_FILE == "ext/enzyme_relations_composite3.jl"
RUN_ENZYME && @eval using Enzyme

include(joinpath(@__DIR__, "enzyme_relations_helpers.jl"))

const TOL = 1e-8
const FD_TOL = 1e-5
const X0 = [1.3]

# The loss of `constrained(W × W × W, …)`: the closure of relations on every component,
# the datum on `:xmax` of the first `p[1]` (`:data`), or every relation constant and the
# closure scaled by `p[1]^2` (`:constant`).
function _composite3_loss(W, what::Symbol)
    function f(p)
        g = what === :data ? p[1] : 1.0
        C = constrained(W × W × W,
            u -> (:xmin => ∂ₙ(u(1)) => 0.0, :xmax => 2.0 * u(1) + ∂ₙ(u(1)) => g,
                :ymin => u(1) => 0.0, :ymax => ∂ₙ(u(1)) => 1.0,
                :xmin => ∂ₙ(u(2)) => 0.0, :xmax => ∂ₙ(u(2)) => 1.0,
                :ymin => u(2) => 0.0, :ymax => ∂ₙ(u(2)) => 0.5,
                :xmin => ∂ₙ(u(3)) => 0.0, :xmax => ∂ₙ(u(3)) => 1.0,
                :ymin => u(3) => 0.0, :ymax => ∂ₙ(u(3)) => 0.5))
        E, d = Bramble.closure(C)
        s = sum(abs2, nonzeros(E)) + sum(abs2, d)
        return what === :constant ? p[1]^2 * s : s
    end
    return f
end

@testset verbose=true "constrained W^3, Enzyme (#1508)" begin
    if RUN_ENZYME
        W = gridspace(ghost_mesh(CpuSerial(), (7, 6)); ghosts = (:xmin, :xmax, :ymax))
        @testset "W^3, $what, reverse (#1508)" for what in (:constant, :data)
            f = _composite3_loss(W, what)
            ref = DI.gradient(f, DI.AutoForwardDiff(), X0)
            fd = _fd(x -> f([x]), only(X0); h = 1e-4)
            @test abs(only(ref)) > 1e-6
            @test abs(only(ref) - fd) <= FD_TOL * abs(fd)
            @test _relerr(DI.gradient(f, _auto(Enzyme.Reverse), X0), ref) < TOL
        end
    end
end

end
