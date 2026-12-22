module ExtEnzymeGhostMfDynamicTests

# Enzyme's reverse mode through the product of a ghost matrix-free operator built in the
# loss, with the parameter in its form, against ForwardDiff (gpena/Bramble.jl#1525). The
# space and the vector are non-const globals, so Enzyme meets `*` as a dynamic call and
# tapes it in split mode, where `mul!`'s body failed with an "Illegal calling convention
# fixup"; BrambleEnzymeExt's reverse rule for that `mul!` (ext/BrambleEnzymeExt/
# ghost_matrix_free.jl) takes the call now. One cell a policy, each 10 to 19 minutes and up
# to 4.2 GB alone, so a Weekly `ad-*` shard runs one of them (`GHOST_MF_DYNAMIC_SHARDS`).
#
# Enzyme is not in test/Project.toml: load it first, through a temporary environment
# (test/ext/enzyme_policy_cases.jl says how). Without it the file runs nothing, and with it
# the file runs only as its own `ENZYME_FILES` child, so its compiled code is released.

using Test
using Bramble
using Bramble: CpuSerial, CpuThreaded, CpuPolyester, CpuThreadTeams
using ForwardDiff
using LinearAlgebra: mul!
using Polyester
using ThreadTeams
import DifferentiationInterface as DI
using ..TestUtils: _have, ghost_mesh, GHOST_MF_DYNAMIC_SHARDS, TEST_FILE, TEST_SHARD

const RUN_ENZYME = _have(:Enzyme) && TEST_FILE == "ext/enzyme_ghost_mf_dynamic.jl"
RUN_ENZYME && @eval using Enzyme

include(joinpath(@__DIR__, "enzyme_relations_helpers.jl"))

const TOL = 1e-8
const POLICIES = (CpuSerial = CpuSerial(), CpuThreaded = CpuThreaded(),
    CpuPolyester = CpuPolyester(), CpuThreadTeams = CpuThreadTeams())

# The policies this run's shard holds; an unset shard, or one outside the map, holds them all.
_in_shard(pname) = !haskey(GHOST_MF_DYNAMIC_SHARDS, TEST_SHARD) ||
                   GHOST_MF_DYNAMIC_SHARDS[TEST_SHARD] === pname

# The issue's loss over the non-const globals a cell sets: the space `Wg`, the vector `xg`
# and the policy `pol`.
Wg = nothing
xg = nothing
pol = nothing
function _loss(p)
    sum(abs2, matrix_free_operator(form(Wg, Wg,
            (u, v) -> p[1] * innerₕ(u, v) + inner₊(∇ₕ(u), ∇ₕ(v))); policy = pol) * xg)
end

_central(f, p, h) = (f([p[1] + h]) - f([p[1] - h])) / (2h)

@testset verbose=true "ghost matrix-free, reverse (#1525)" begin
    if RUN_ENZYME
        @testset "$pname, dynamic" for pname in filter(_in_shard, keys(POLICIES))
            global pol = POLICIES[pname]
            global Wg = gridspace(ghost_mesh(pol, (7, 6)); ghosts = (:xmin, :xmax, :ymax))
            global xg = collect(range(0.1, 1.0; length = ndofs(Wg)))
            p0 = [1.3]
            ref = ForwardDiff.gradient(_loss, p0)
            @test abs(ref[1]) > 1e-6
            # The loss is quadratic in `p`: the difference differs from it by round-off only.
            @test isapprox(ref[1], _central(_loss, p0, 1e-4); rtol = 1e-6)
            @test isapprox(ref[1], _central(_loss, p0, 1e-5); rtol = 1e-6)
            n = Bramble._rule_entries(:ghost_matrix_free_mul)
            @test _relerr(DI.gradient(_loss, _auto(Enzyme.Reverse), p0), ref) < TOL
            @test Bramble._rule_entries(:ghost_matrix_free_mul) > n
        end

        # The operator built once and inferred in a closure of the vector: the rule takes
        # this static call too, and leaves `busy` released. The closure holds the operator's
        # buffers, which the product writes, so it goes in as `Const`.
        if _in_shard(:CpuSerial)
            @testset "CpuSerial, inferred" begin
                W = gridspace(ghost_mesh(CpuSerial(), (7, 6)); ghosts = (:xmin, :xmax, :ymax))
                a = form(W, W, (u, v) -> 1.3 * innerₕ(u, v) + inner₊(∇ₕ(u), ∇ₕ(v)))
                op = matrix_free_operator(a; policy = CpuSerial())
                g = x -> sum(abs2, op * x)
                x0 = collect(range(0.1, 1.0; length = ndofs(W)))
                ref = ForwardDiff.gradient(g, x0)
                got = zero(x0)
                Enzyme.autodiff(Enzyme.set_runtime_activity(Enzyme.Reverse), Const(g), Active,
                    Duplicated(x0, got))
                @test _relerr(got, ref) < TOL
                @test !op.busy[]
                # `y` the same vector as `x`: the rule must read `x` from before the product,
                # which overwrites it, or the derivative in `α` comes out far too large.
                h = (x, α) -> (mul!(x, op, x, α, 0.4); sum(abs2, x))
                dref = ForwardDiff.derivative(α -> h(x0 .* one(α), α), 0.7)
                d = Enzyme.autodiff(Enzyme.set_runtime_activity(Enzyme.Reverse), Const(h),
                    Active, Duplicated(copy(x0), zero(x0)), Active(0.7))
                @test isapprox(d[1][2], dref; rtol = TOL)
                # `y` and `x` overlapping views of one buffer: the rule's copy of `x` is a
                # `Vector`, whose shadow must be one too, or the nested call throws.
                n, k = ndofs(W), 6
                b0 = collect(range(0.1, 1.0; length = n + k - 1))
                hp = (b, α) -> begin
                    mul!(view(b, k:(n + k - 1)), op, view(b, 1:n), α, 0.4)
                    sum(abs2, b)
                end
                dref = ForwardDiff.derivative(α -> hp(b0 .* one(α), α), 0.7)
                d = Enzyme.autodiff(Enzyme.set_runtime_activity(Enzyme.Reverse), Const(hp),
                    Active, Duplicated(copy(b0), zero(b0)), Active(0.7))
                @test isapprox(d[1][2], dref; rtol = TOL)
                # `x` a view of a buffer zeroed after the product: Enzyme does not flag the
                # view as overwritten, so the rule must have copied `x` before, or `dα` is 0.
                hw = (b, α) -> begin
                    y = zeros(promote_type(eltype(b), typeof(α)), n)
                    mul!(y, op, view(b, 1:n), α, false)
                    s = sum(abs2, y)
                    b .= 0
                    s
                end
                dref = ForwardDiff.derivative(α -> hw(b0 .* one(α), α), 0.7)
                d = Enzyme.autodiff(Enzyme.set_runtime_activity(Enzyme.Reverse), Const(hw),
                    Active, Duplicated(copy(b0), zero(b0)), Active(0.7))
                @test isapprox(d[1][2], dref; rtol = TOL)
            end
        end

        # At `β = 0` the product overwrites `y` without reading it, yet `y_new` still moves
        # with `β` as `y_old` does (#1595): reverse `dβ` and the forward tangent against
        # ForwardDiff, every argument active. `β = 0.4` is the control. A `NaN` in `y` stays
        # out of the product at `β = 0`.
        @testset "$pname, β = 0 (#1595)" for pname in filter(_in_shard, (:CpuSerial, :CpuThreaded))
            p = POLICIES[pname]
            W = gridspace(ghost_mesh(p, (3, 3)); ghosts = (:xmin, :xmax, :ymax))
            op = matrix_free_operator(form(W, W,
                    (u, v) -> 1.3 * innerₕ(u, v) + inner₊(∇ₕ(u), ∇ₕ(v))); policy = p)
            @test op isa Bramble.GhostMatrixFreeOperator
            N = ndofs(W)
            x0 = collect(range(0.1, 1.0; length = N))
            y0 = cos.(1:N)
            ty, tx = sin.(1:N), cos.(2:(N + 1))
            g = (y, x, α, β) -> (mul!(y, op, x, α, β); sum(abs2, y) + sum(y))
            gz = z -> g(z[1:N], z[(N + 1):(2N)], z[2N + 1], z[2N + 2])
            @testset "α = $α, β = $β" for (α, β) in ((0.0, 0.0), (0.7, 0.0), (0.7, 0.4))
                ref = ForwardDiff.gradient(gz, [y0; x0; α; β])
                @test abs(ref[end]) > 1e-6
                dy, dx = zeros(N), zeros(N)
                d = Enzyme.autodiff(Enzyme.set_runtime_activity(Enzyme.Reverse), Const(g),
                    Active, Duplicated(copy(y0), dy), Duplicated(copy(x0), dx), Active(α),
                    Active(β))
                @test isapprox([dy; dx; d[1][3]; d[1][4]], ref; rtol = 1e-10)
                fw = only(Enzyme.autodiff(Enzyme.set_runtime_activity(Enzyme.Forward),
                    Const(g), Duplicated(copy(y0), copy(ty)), Duplicated(copy(x0), copy(tx)),
                    Duplicated(α, 0.3), Duplicated(β, 1.0)))
                @test isapprox(fw, sum(ref .* [ty; tx; 0.3; 1.0]); rtol = 1e-10)
                @test !op.busy[]
            end
            yn = fill(NaN, N)
            mul!(yn, op, x0, 0.7, 0.0)
            @test isapprox(yn, 0.7 * (op * x0); rtol = 1e-14)
            F = Enzyme.set_runtime_activity(Enzyme.Forward)
            # `y` full of `NaN` and `β̇ = 0`: the product never reads `y`, so the tangent in
            # `α` stays finite; adding `0 ⋅ y_old` would make it `NaN`.
            Ax = op * x0
            fw = only(Enzyme.autodiff(F, Const(g), Duplicated(copy(yn), zeros(N)),
                Const(copy(x0)), Duplicated(0.7, 1.0), Duplicated(0.0, 0.0)))
            @test isapprox(fw, sum((1.4 .* Ax .+ 1) .* Ax); rtol = 1e-10)
            # A `Float32` `β` on `Float64` vectors gets its `dβ` back as a `Float32`.
            @testset "Float32 β = $β" for β in (0.0f0, 0.4f0)
                ref = ForwardDiff.derivative(b -> g(y0 .+ 0 * b, x0, 0.7, b), Float64(β))
                d = Enzyme.autodiff(Enzyme.set_runtime_activity(Enzyme.Reverse), Const(g),
                    Active, Duplicated(copy(y0), zeros(N)), Duplicated(copy(x0), zeros(N)),
                    Const(0.7), Active(β))[1][4]
                @test d isa Float32
                @test isapprox(d, ref; rtol = 1e-5)
            end
            # A constant `β` takes the forward rule too: a literal, `op * x` (`β = false`)
            # and a `Const` argument, each against ForwardDiff.
            hA = (y, x) -> (mul!(y, op, x, 0.7, 0.0); sum(abs2, y))
            fw = only(Enzyme.autodiff(F, Const(hA), Duplicated(copy(y0), zeros(N)),
                Duplicated(copy(x0), copy(tx))))
            @test isapprox(fw, ForwardDiff.derivative(t -> hA(y0 .+ 0t, x0 .+ t .* tx), 0.0);
                rtol = 1e-10)
            hB = x -> sum(abs2, op * x)
            fw = only(Enzyme.autodiff(F, Const(hB), Duplicated(copy(x0), copy(tx))))
            @test isapprox(fw, ForwardDiff.derivative(t -> hB(x0 .+ t .* tx), 0.0);
                rtol = 1e-10)
            fw = only(Enzyme.autodiff(F, Const(g), Duplicated(copy(y0), zeros(N)),
                Duplicated(copy(x0), copy(tx)), Const(0.7), Const(0.0)))
            @test isapprox(fw, ForwardDiff.derivative(t -> g(y0 .+ 0t, x0 .+ t .* tx, 0.7, 0.0),
                    0.0); rtol = 1e-10)
            # A constant `y` has no shadow to return: the product still runs.
            hC = (y, x, α, β) -> (mul!(y, op, x, α, β); nothing)
            yc = copy(y0)
            Enzyme.autodiff(F, Const(hC), Const, Const(yc), Duplicated(copy(x0), copy(tx)),
                Duplicated(0.7, 1.0), Duplicated(0.0, 1.0))
            @test isapprox(yc, 0.7 .* Ax; rtol = 1e-14)
            # Without runtime activity the result's tangent through a constant `y` is refused,
            # as it is for a dense matrix; a zero would be silently wrong.
            kC = (y, x) -> sum(abs2, mul!(y, op, x, 0.7, 0.4))
            @test_throws "constant argument" Enzyme.autodiff(Enzyme.Forward, Const(kC),
                Const(yc), Duplicated(copy(x0), copy(tx)))
            @test !op.busy[]
        end
    end
end

end
