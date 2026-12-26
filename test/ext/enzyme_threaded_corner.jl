module ExtEnzymeThreadedCornerTests

# Enzyme's reverse mode through the one-sided corner of `constrained` under `CpuThreaded`
# (gpena/Bramble.jl#1507): the loss of test/ext/enzyme_relations_corner_reverse.jl, with `β`
# the parameter, against a central difference and ForwardDiff. The pullback takes a forward
# derivative of each relation's forms. While Enzyme compiled every branch of a form's threaded
# sweep, that passed julia_slot's 10 GB cap and the run was killed before any gradient. The
# forward rule of `Bramble._sweep_coloured!` compiles the form's point once.
#
# That rule must leave alone a matrix-free operator whose policy is `CpuThreadTeams` and whose
# leaves are `CpuThreaded` or `CpuSerial`: its walk takes the leaf's policy, but hands its
# points to the team's runners. A product with no fused plan is checked in both modes.
#
# The corner's gradient and the products run in a child process each, so a run killed for its
# memory fails the test. They need two threads or more, since at one the policy runs its
# bands on the calling task.
#
# Enzyme is not in test/Project.toml: load it first, through a temporary environment
# (test/ext/enzyme_policy_cases.jl says how). Without it the file runs nothing, and with it
# the file runs only as its own `ENZYME_FILES` child.

using Test
using Bramble
using Bramble: CpuSerial, CpuThreaded, CpuThreadTeams
using ForwardDiff
using LinearAlgebra: mul!
using SparseArrays: nonzeros
using ThreadTeams: ThreadTeams
import DifferentiationInterface as DI
using ..TestUtils: _have, _fd, ghost_mesh, run_enzyme_child, TEST_FILE

const RUN_ENZYME = _have(:Enzyme) && TEST_FILE == "ext/enzyme_threaded_corner.jl"
# `"corner"` or `"product"` in a child, unset in the process that starts the children.
const CHILD = get(ENV, "BRAMBLE_THREADED_CORNER", "")
RUN_ENZYME && !isempty(CHILD) && @eval using Enzyme

include(joinpath(@__DIR__, "enzyme_relations_helpers.jl"))

# Tractions on `:xmin` and `:ymin` of `W × W`, `β = p[1]` in `β * u(i)` on one traction of
# each facet, and the other facets clamped.
function _corner_loss(W)
    function f(p)
        β, λ = p[1], 2.0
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

function _corner()
    f = _corner_loss(gridspace(ghost_mesh(CpuThreaded(), (7, 6)); ghosts = :boundary))
    ref = DI.gradient(f, DI.AutoForwardDiff(), [2.0])
    @test abs(only(ref)) > 1e-6
    n = Bramble._rule_entries(:_sweep_coloured!)
    g = DI.gradient(f, _auto(Enzyme.Reverse), [2.0])
    @test isapprox(only(g), _fd(β -> f([β]), 2.0; h = 1e-5); rtol = 1e-6)
    @test _relerr(g, ref) < 1e-10
    @test Bramble._rule_entries(:_sweep_coloured!) > n
end

# `p -> |A B p|²` for a matrix-free operator under the team over leaves of `policy`. The two
# components have their own meshes, so the form has no fused plan and each unit walks.
function _product_loss(policy)
    V = Bramble.CompositeGridSpace((gridspace(ghost_mesh(policy, (9, 8))),
        gridspace(ghost_mesh(policy, (7, 6)))))
    a = form(V, V, (u, v) -> inner₊(∇ₕ(u(1)), ∇ₕ(v(1))) + innerₕ(u(2), v(2)) +
                             inner₊(∇ₕ(u(2)), ∇ₕ(v(2))))
    op = matrix_free_operator(a; policy = CpuThreadTeams())
    @test op.plan === nothing
    B = [sin(i * j) for i in 1:ndofs(V), j in 1:2]
    return p -> (y = zeros(eltype(p), size(op, 1)); mul!(y, op, B * p); sum(abs2, y))
end

function _products()
    @testset "$(nameof(typeof(policy))) leaves" for policy in (CpuThreaded(), CpuSerial())
        f, x = _product_loss(policy), [0.7, 1.3]
        ref = DI.gradient(f, DI.AutoForwardDiff(), x)
        @test minimum(abs, ref) > 1e-6
        @testset "$mode" for (mode, m) in (:forward => Enzyme.Forward, :reverse => Enzyme.Reverse)
            team, walk = Bramble._rule_entries.((:_team_band_colour!, :_sweep_coloured!))
            @test _relerr(DI.gradient(f, _auto(m), x), ref) < 1e-10
            # The derivative ran on the team, as the product does.
            @test Bramble._rule_entries(:_team_band_colour!) > team
            @test Bramble._rule_entries(:_sweep_coloured!) == walk
        end
    end
end

@testset verbose=true "one-sided corner, threaded (#1507)" begin
    if RUN_ENZYME && Threads.nthreads() > 1
        if isempty(CHILD)
            @testset "$part" for part in ("corner", "product")
                @test run_enzyme_child(@__FILE__, "$part, CpuThreaded",
                    "BRAMBLE_THREADED_CORNER" => part)
            end
        else
            CHILD == "corner" ? _corner() : _products()
        end
    end
end

end
