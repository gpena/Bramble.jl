module ExtEnzymeGhostMfDynamicTests

# Enzyme's reverse mode through the product of a ghost matrix-free operator built in the
# loss, with the parameter in its form, against ForwardDiff (gpena/Bramble.jl#1525). The
# space and the vector are non-const globals, so Enzyme meets `*` as a dynamic call and
# tapes it in split mode, where `mul!`'s body failed with an "Illegal calling convention
# fixup"; BrambleEnzymeExt's reverse rule for that `mul!` (ext/BrambleEnzymeExt/
# ghost_matrix_free.jl) takes the call now. One cell a policy, each 15 to 27 minutes and up
# to 6 GB alone, so a Weekly `ad-*` shard runs one of them (`GHOST_MF_DYNAMIC_SHARDS`). The
# team's shard also takes forward mode, in a child process, the form's coefficient active: on
# `-Δₕ`, whose operator infers as a union of two concrete types (gpena/Bramble.jl#1543); a
# form reading the geometry leaves it open. The product at `β = 0` is
# test/ext/enzyme_ghost_mf_beta_zero.jl.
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
using ..TestUtils: _have, ghost_mesh, run_enzyme_child, GHOST_MF_DYNAMIC_SHARDS, TEST_FILE,
                   TEST_SHARD

const RUN_ENZYME = _have(:Enzyme) && TEST_FILE == "ext/enzyme_ghost_mf_dynamic.jl"
RUN_ENZYME && @eval using Enzyme

include(joinpath(@__DIR__, "enzyme_relations_helpers.jl"))

const TOL = 1e-8
const POLICIES = (CpuSerial = CpuSerial(), CpuThreaded = CpuThreaded(),
    CpuPolyester = CpuPolyester(), CpuThreadTeams = CpuThreadTeams())

# The policy this run's shard holds. A shard outside the map, or none, runs its cells in the
# child processes below.
_in_shard(pname) = GHOST_MF_DYNAMIC_SHARDS[TEST_SHARD] === pname

# The issue's loss over the non-const globals a cell sets: the space `Wg`, the vector `xg`
# and the policy `pol`.
Wg = nothing
xg = nothing
pol = nothing
function _loss(p)
    sum(abs2, matrix_free_operator(form(Wg, Wg,
            (u, v) -> p[1] * innerₕ(u, v) + inner₊(∇ₕ(u), ∇ₕ(v))); policy = pol) * xg)
end

# The forward check's loss, over the same globals.
function _lap_loss(p)
    sum(abs2, matrix_free_operator(form(Wg, Wg,
            (u, v) -> p[1] * innerₕ(-Δₕ(u), v)); policy = pol) * xg)
end

_central(f, p, h) = (f([p[1] + h]) - f([p[1] - h])) / (2h)

function _set_cell(pname)
    global pol = POLICIES[pname]
    global Wg = gridspace(ghost_mesh(pol, (7, 6)); ghosts = (:xmin, :xmax, :ymax))
    global xg = collect(range(0.1, 1.0; length = ndofs(Wg)))
end

# The forward check runs in a process of its own: its compile adds gigabytes to the team's.
const FORWARD = get(ENV, "BRAMBLE_GHOST_MF_FORWARD", "") == "true"

@testset verbose=true "ghost matrix-free, reverse (#1525)" begin
    # The cells' compiled code adds up past 10 GB in one process (gpena/Bramble.jl#1643), so a
    # run that holds them all gives each shard of the map a child process of its own.
    if RUN_ENZYME && !haskey(GHOST_MF_DYNAMIC_SHARDS, TEST_SHARD)
        @testset "$pname" for (shard, pname) in GHOST_MF_DYNAMIC_SHARDS
            @test run_enzyme_child(@__FILE__, "$pname dynamic", "BRAMBLE_TEST_SHARD" => shard)
        end
    elseif RUN_ENZYME && FORWARD
        @testset "CpuThreadTeams, forward" begin
            _set_cell(:CpuThreadTeams)
            p0 = [1.3]
            ref = ForwardDiff.gradient(_lap_loss, p0)
            @test abs(ref[1]) > 1e-6
            n = Bramble._rule_entries(:ghost_matrix_free_mul)
            @test _relerr(DI.gradient(_lap_loss, _auto(Enzyme.Forward), p0), ref) < TOL
            @test Bramble._rule_entries(:ghost_matrix_free_mul) > n
        end
    elseif RUN_ENZYME
        # Forward mode under the team alone, so that one shard compiles it. The child runs
        # before the reverse cell, whose compiled code would otherwise stay in memory beside it.
        if _in_shard(:CpuThreadTeams)
            @testset "CpuThreadTeams, forward, child" begin
                @test run_enzyme_child(@__FILE__, "CpuThreadTeams forward",
                    "BRAMBLE_GHOST_MF_FORWARD" => "true")
            end
        end

        @testset "$pname, dynamic" for pname in filter(_in_shard, keys(POLICIES))
            _set_cell(pname)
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
    end
end

end
