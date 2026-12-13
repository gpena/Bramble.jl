module ExtEnzymeRelationsParameter3Tests

# Enzyme's reverse mode through `constrained` on three components, with a Robin coefficient
# `p[2] * u(3)` and Dirichlet data that depend on the parameter (gpena/Bramble.jl#1515). It
# used to stop with an `EnzymeInternalError` in `_relation_ghosts!`, whose loop over the
# components reads the relations, and then with an `EnzymeNoTypeError` in the loop of
# `_check_composite_ghosts`; both are marked inactive now. Checked on the 7 by 6 non-uniform
# `ghost_mesh` at `p = [1.3, 0.7]`. ForwardDiff against a central difference of the loss, to
# 1e-5 relative. Reverse against `AutoForwardDiff()`, to 1e-8 relative, for both parameters.
# The two-component case is in test/ext/enzyme_relations_parameter.jl: both in one child
# passed 13 GB, and this one alone peaks near 10 GB, the default `BRAMBLE_JULIA_MAX_GB` of
# `julia_slot.sh`. A local run under that default may need the cap raised for this file.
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

const RUN_ENZYME = _have(:Enzyme) && TEST_FILE == "ext/enzyme_relations_parameter3.jl"
RUN_ENZYME && @eval using Enzyme

include(joinpath(@__DIR__, "enzyme_relations_helpers.jl"))

const TOL = 1e-8
const FD_TOL = 1e-5
const X0 = [1.3, 0.7]

# `W × W × W` with the Robin coefficient `p[2]` on `:xmax` of component 3 and Dirichlet
# data in `p` on `:ymin` of each component.
function _robin3_loss(W)
    function f(p)
        C = constrained(W × W × W,
            u -> (:xmin => ∂ₙ(u(1)) => 0.0, :xmax => 2.0 * u(1) + ∂ₙ(u(1)) => p[1],
                :ymin => u(1) => 0.3 * p[2], :ymax => ∂ₙ(u(1)) => 1.0,
                :xmin => ∂ₙ(u(2)) => 0.0, :xmax => ∂ₙ(u(2)) => p[2],
                :ymin => u(2) => p[1], :ymax => ∂ₙ(u(2)) => 0.5,
                :xmin => ∂ₙ(u(3)) => 0.0, :xmax => p[2] * u(3) + ∂ₙ(u(3)) => 1.0,
                :ymin => u(3) => p[1] * p[2], :ymax => ∂ₙ(u(3)) => 0.5 * p[1]))
        E, d = Bramble.closure(C)
        return sum(abs2, nonzeros(E)) + sum(abs2, d)
    end
    return f
end

# The central difference of `f` in parameter `i` at `X0`.
_fd_at(f, i, h) = _fd(a -> f([j == i ? a : X0[j] for j in eachindex(X0)]), X0[i]; h = h)

@testset verbose=true "parametric W^3 relations, Enzyme (#1515)" begin
    if RUN_ENZYME
        W = gridspace(ghost_mesh(CpuSerial(), (7, 6)); ghosts = (:xmin, :xmax, :ymax))
        @testset "W × W × W, reverse (#1515)" begin
            f = _robin3_loss(W)
            h = 1e-5
            ref = DI.gradient(f, DI.AutoForwardDiff(), X0)
            for i in eachindex(X0)
                @test abs(ref[i]) > 1e-6
                fd = _fd_at(f, i, h)
                @test abs(ref[i] - fd) <= FD_TOL * abs(fd)
            end
            @test _relerr(DI.gradient(f, _auto(Enzyme.Reverse), X0), ref) < TOL
        end
    end
end

end
