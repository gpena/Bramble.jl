module ExtEnzymeKronMixedPrecisionTests

# Enzyme through a `Float64` Kronecker operator applied to `Float32` vectors
# (gpena/Bramble.jl#1624). The line kernels (src/assembly/kronecker_kernels.jl) summed a
# row from `zero(eltype(y))`, a `Float32`, and added `Float64` products to it: a `Union`
# that Enzyme's type analysis rejects (`IllegalTypeAnalysisException` in `_kron_lines!`).
# Each case runs `mul!(y, op, x, α, β)` with `Float32` `y`, `x`, `α` and `β` through a
# `kronecker_operator` and a `KroneckerBlockOperator` under every CPU policy, at `β = 0` and
# `β = 0.4`, and checks the reverse gradient and a forward directional derivative against
# ForwardDiff run in `Float64`, to `Float32` precision.
#
# Enzyme is not in test/Project.toml: load it first, through a temporary environment
# (test/ext/enzyme_policy_cases.jl says how). Without it the file runs nothing, and with it
# the file runs only as its own `ENZYME_FILES` child, so its compiled code is released.

using Test
using Bramble
using Bramble: CpuSerial, CpuThreaded, CpuPolyester, CpuThreadTeams, D₋ₓ, kronecker_operator,
               KroneckerBlockOperator, KroneckerLinearOperator
using ForwardDiff
using LinearAlgebra: mul!, dot
using Polyester
using ThreadTeams
using ..TestUtils: _have, TEST_FILE

const RUN_ENZYME = _have(:Enzyme) && TEST_FILE == "ext/enzyme_kron_mixed_precision.jl"
RUN_ENZYME && @eval using Enzyme

const TOL = 1e-4
const POLICIES = (CpuSerial = CpuSerial(), CpuThreaded = CpuThreaded(),
    CpuPolyester = CpuPolyester(), CpuThreadTeams = CpuThreadTeams())

_periodic(p, n) = mesh(domain(interval(0.0, 1.0) × interval(0.0, 1.0)), n, (true, true);
    backend = backend(policy = p))

function _operators(p)
    Wk = gridspace(_periodic(p, (9, 7)))
    kr = kronecker_operator(form(Wk, Wk, (u, v) -> innerₕ(D₋ₓ(u), v) + innerₕ(u, v)))
    Vb = gridspace(_periodic(p, (5, 4)), Val(2))
    kb = kronecker_operator(form(Vb, Vb,
        (u, v) -> innerₕ(u(1), v(1)) + innerₕ(D₋ₓ(u(2)), v(1))))
    return ((:kronecker_operator, kr), (:KroneckerBlockOperator, kb))
end

# Float32 vectors through a Float64 Kronecker operator (#1624).
@testset verbose=true "Enzyme Float32 Kronecker (#1624)" begin
    if RUN_ENZYME
        @testset "$pname" for pname in keys(POLICIES)
            p = POLICIES[pname]
            ops = _operators(p)
            @test ops[1][2] isa KroneckerLinearOperator{Float64}
            @test ops[2][2] isa KroneckerBlockOperator{Float64}
            @testset "$name" for (name, op) in ops
                N, M = size(op)
                x0 = Float32.(range(0.1, 1.0; length = M))
                y0 = Float32.(cos.(1:N))
                ty, tx = Float32.(sin.(1:N)), Float32.(cos.(2:(M + 1)))
                α = 0.7f0
                g = (y, x, α, β) -> (mul!(y, op, x, α, β); sum(abs2, y) + sum(y))
                gz = z -> g(z[1:N], z[(N + 1):(N + M)], z[N + M + 1], z[N + M + 2])
                @testset "β = $β" for β in (0.0f0, 0.4f0)
                    ref = ForwardDiff.gradient(gz, Float64.([y0; x0; α; β]))
                    @test abs(ref[end]) > 1e-3
                    dy, dx = zeros(Float32, N), zeros(Float32, M)
                    d = Enzyme.autodiff(Enzyme.set_runtime_activity(Enzyme.Reverse), Const(g),
                        Active, Duplicated(copy(y0), dy), Duplicated(copy(x0), dx), Active(α),
                        Active(β))
                    @test d[1][3] isa Float32 && d[1][4] isa Float32
                    @test isapprox([dy; dx; d[1][3]; d[1][4]], ref; rtol = TOL)
                    fw = only(Enzyme.autodiff(Enzyme.set_runtime_activity(Enzyme.Forward),
                        Const(g), Duplicated(copy(y0), copy(ty)), Duplicated(copy(x0), copy(tx)),
                        Duplicated(α, 0.3f0), Duplicated(β, 1.0f0)))
                    @test fw isa Float32
                    @test isapprox(fw, dot(ref, [ty; tx; 0.3; 1.0]); rtol = TOL)
                end
            end
        end
    end
end

end
