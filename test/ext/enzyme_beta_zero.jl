module ExtEnzymeBetaZeroTests

# Enzyme's derivative in `β` of `mul!(y, op, x, α, β)` at `β = 0` (gpena/Bramble.jl#1622),
# and in `α` at `α = 0` for a `RankOneUpdate` and its adjoint (gpena/Bramble.jl#1623).
# At `β = 0` the product overwrites `y` without reading it, yet `y_new` still moves with `β`
# as `y_old` does. The operators here reach that shortcut through `_scale_only!`
# (src/assembly/rank_one.jl) or `_kron_line_init!` (src/assembly/kronecker_kernels.jl),
# whose rules are in ext/BrambleEnzymeExt/scale_rules.jl. Each case checks the gradient in
# `y`, `x`, `α` and `β` in reverse mode and the directional derivative in forward mode
# against ForwardDiff, at `β = 0` and at the control `β = 0.4`, and that a `NaN` in `y`
# stays out of the product at `β = 0`. A rank-one update at `α = 0` reads no `x`: its `α`
# term comes from the rule on `_rank_one_alpha_zero!` in the same file, and an `Inf` in `x`
# must stay out of its product and, when `α̇ = 0`, out of its forward tangent.
#
# Enzyme is not in test/Project.toml: load it first, through a temporary environment
# (test/ext/enzyme_policy_cases.jl says how). Without it the file runs nothing, and with it
# the file runs only as its own `ENZYME_FILES` child, so its compiled code is released.

using Test
using Bramble
using Bramble: CpuSerial, CpuThreaded, D₋ₓ, kronecker_operator, KroneckerBlockOperator,
               RankOneUpdate
using ForwardDiff
using LinearAlgebra: Adjoint, mul!, dot
using Polyester
using ThreadTeams
using ..TestUtils: _have, ghost_mesh, TEST_FILE

const RUN_ENZYME = _have(:Enzyme) && TEST_FILE == "ext/enzyme_beta_zero.jl"
RUN_ENZYME && @eval using Enzyme

const TOL = 1e-10
const POLICIES = (CpuSerial = CpuSerial(), CpuThreaded = CpuThreaded())

_periodic(p, n) = mesh(domain(interval(0.0, 1.0) × interval(0.0, 1.0)), n, (true, true);
    backend = backend(policy = p))

# The five operators of one policy, by name, with the `α` values each case runs: the
# rank-one update and its adjoint reach `_scale_only!` only at `α = 0`.
function _operators(p)
    Wg = gridspace(ghost_mesh(p, (2, 2)))
    mf = matrix_free_operator(form(Wg, Wg,
            (u, v) -> 1.3 * innerₕ(u, v) + inner₊(∇ₕ(u), ∇ₕ(v))); policy = p)
    Wk = gridspace(_periodic(p, (9, 7)))
    kr = kronecker_operator(form(Wk, Wk, (u, v) -> innerₕ(D₋ₓ(u), v) + innerₕ(u, v)))
    # The second leaf is no test leaf of any block: its rows are idle.
    Vb = gridspace(_periodic(p, (5, 4)), Val(2))
    kb = kronecker_operator(form(Vb, Vb,
        (u, v) -> innerₕ(u(1), v(1)) + innerₕ(D₋ₓ(u(2)), v(1))))
    Wr = gridspace(ghost_mesh(p, (4, 3)))
    r1 = assemble(form(Wr, Wr,
        (u, v) -> inner₊(∇ₕ(u), ∇ₕ(v)) + 2.0 * innerₕ(1, u) * innerₕ(1, v)))
    return ((:MatrixFreeOperator, mf, (0.0, 0.7)), (:kronecker_operator, kr, (0.0, 0.7)),
        (:KroneckerBlockOperator, kb, (0.0, 0.7)), (:RankOneUpdate, r1, (0.0,)),
        (:RankOneUpdate_adjoint, r1', (0.0,)))
end

@testset verbose=true "Enzyme dβ at β = 0 (#1622)" begin
    if RUN_ENZYME
        @testset "$pname" for pname in keys(POLICIES)
            p = POLICIES[pname]
            ops = _operators(p)
            @test ops[1][2] isa Bramble.MatrixFreeOperator
            @test ops[2][2] isa Bramble.KroneckerLinearOperator
            @test ops[3][2] isa KroneckerBlockOperator && !isempty(ops[3][2].idle)
            @test ops[4][2] isa RankOneUpdate
            @test parent(ops[5][2]) === ops[4][2]
            @testset "$name" for (name, op, αs) in ops
                N = size(op, 1)
                x0 = collect(range(0.1, 1.0; length = N))
                y0 = cos.(1:N)
                ty, tx = sin.(1:N), cos.(2:(N + 1))
                g = (y, x, α, β) -> (mul!(y, op, x, α, β); sum(abs2, y) + sum(y))
                gz = z -> g(z[1:N], z[(N + 1):(2N)], z[2N + 1], z[2N + 2])
                cases = [(α, β) for α in αs for β in (0.0, 0.4)]
                @testset "α = $α, β = $β" for (α, β) in cases
                    ref = ForwardDiff.gradient(gz, [y0; x0; α; β])
                    @test abs(ref[end]) > 1e-6
                    dy, dx = zeros(N), zeros(N)
                    d = Enzyme.autodiff(Enzyme.set_runtime_activity(Enzyme.Reverse), Const(g),
                        Active, Duplicated(copy(y0), dy), Duplicated(copy(x0), dx), Active(α),
                        Active(β))
                    @test isapprox(d[1][4], ref[end]; rtol = TOL)
                    @test isapprox([dy; dx], ref[1:(2N)]; rtol = TOL)
                    # A rank-one update returns before its product at `α = 0`; its rule
                    # gives `dα = ⟨K x, ȳ⟩` there (#1623), which is not zero here.
                    @test abs(ref[2N + 1]) > 1e-6
                    @test isapprox(d[1][3], ref[2N + 1]; rtol = TOL)
                    fwd(tα) = only(Enzyme.autodiff(Enzyme.set_runtime_activity(Enzyme.Forward),
                        Const(g), Duplicated(copy(y0), copy(ty)), Duplicated(copy(x0), copy(tx)),
                        Duplicated(α, tα), Duplicated(β, 1.0)))
                    @test isapprox(fwd(0.3), dot(ref, [ty; tx; 0.3; 1.0]); rtol = TOL)
                    # The same direction without `α`, so the case still checks `β` there.
                    @test isapprox(fwd(0.0), dot(ref, [ty; tx; 0.0; 1.0]); rtol = TOL)
                end
                for α in αs
                    yn = fill(NaN, N)
                    mul!(yn, op, x0, α, 0.0)
                    @test !any(isnan, yn)
                    @test isapprox(yn, α * (op * x0); rtol = 1e-14, atol = 0)
                end
                if op isa Union{RankOneUpdate, Adjoint{<:Any, <:RankOneUpdate}}
                    xi = copy(x0)
                    xi[1] = Inf
                    yb = copy(y0)
                    mul!(yb, op, xi, 0.0, 0.4)
                    @test yb == 0.4 .* y0
                    # A zero `α̇` adds no `α̇ K x` to the tangent in `y`: `0 * Inf` would be
                    # a `NaN`. Batched, the lane that seeds only `y` stays finite too.
                    gi = (y, α) -> g(y, xi, α, 0.4)
                    ref = dot(ForwardDiff.gradient(y -> gi(y, 0.0), y0), ty)
                    @test isfinite(ref)
                    fw = only(Enzyme.autodiff(Enzyme.set_runtime_activity(Enzyme.Forward),
                        Const(gi), Duplicated(copy(y0), copy(ty)), Duplicated(0.0, 0.0)))
                    @test isapprox(fw, ref; rtol = TOL)
                    fb = Enzyme.autodiff(Enzyme.set_runtime_activity(Enzyme.Forward), Const(gi),
                        Enzyme.BatchDuplicated(copy(y0), (zero(y0), copy(ty))),
                        Enzyme.BatchDuplicated(0.0, (1.0, 0.0)))
                    @test isapprox(collect(values(only(fb)))[2], ref; rtol = TOL)
                    # A constant `y` has no shadow to hand back. Under runtime activity the
                    # product runs and gives no derivative, as for a dense matrix; without
                    # it the call is refused. Both hold in either mode.
                    gc = (y, x, α, β) -> sum(abs2, mul!(y, op, x, α, β))
                    for (md, act) in ((Enzyme.Reverse, v -> Active(v)),
                        (Enzyme.Forward, v -> Duplicated(v, 1.0)))
                        yc = copy(y0)
                        run(m) = Enzyme.autodiff(m, Const(gc), Const(yc),
                            Duplicated(copy(x0), copy(tx)), act(0.0), act(0.4))
                        r = run(Enzyme.set_runtime_activity(md))
                        @test yc == 0.4 .* y0
                        @test all(iszero, md === Enzyme.Reverse ? r[1][3:4] : (only(r),))
                        @test_throws "constant argument" run(md)
                    end
                end
            end
        end
    end
end

end
