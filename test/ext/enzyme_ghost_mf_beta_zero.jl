module ExtEnzymeGhostMfBetaZeroTests

# Enzyme through the ghost matrix-free product at `β = 0` (gpena/Bramble.jl#1595). The product
# overwrites `y` without reading it there, yet `y_new` still moves with `β` as `y_old` does.
# Each of the two policies has three parts, `:loop`, `:constants` and `:float32`, and each
# part runs in a child process of its own, one after another: what the parts compile stays
# resident and added up to 11.3 GB under `CpuThreaded` in one process, past julia_slot's
# 10 GB cap (gpena/Bramble.jl#1643). Weekly splits the parts over the `ad-*` shards
# (`GHOST_MF_BETA_ZERO_SHARDS`, test/TestUtils.jl). At 2 threads a part takes 6 to 13 minutes
# and up to 6.8 GB.
#
# Enzyme is not in test/Project.toml: load it first, through a temporary environment
# (test/ext/enzyme_policy_cases.jl says how). Without it the file runs nothing, and with it
# the file runs only as its own `ENZYME_FILES` child.

using Test
using Bramble
using Bramble: CpuSerial, CpuThreaded
using ForwardDiff
using LinearAlgebra: mul!
using ..TestUtils: _have, ghost_mesh, run_enzyme_child, GHOST_MF_BETA_ZERO_SHARDS,
                   TEST_FILE, TEST_SHARD

const RUN_ENZYME = _have(:Enzyme) && TEST_FILE == "ext/enzyme_ghost_mf_beta_zero.jl"
# `"<policy> <part>"` in a child, unset in the process that starts the children.
const CHILD = get(ENV, "BRAMBLE_GHOST_MF_PART", "")
RUN_ENZYME && !isempty(CHILD) && @eval using Enzyme

const POLICIES = (CpuSerial = CpuSerial(), CpuThreaded = CpuThreaded())

# What the three parts share, with the two tests each repeats.
function _setup(pname)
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
    # A `NaN` in `y` stays out of the product at `β = 0`.
    yn = fill(NaN, N)
    mul!(yn, op, x0, 0.7, 0.0)
    @test isapprox(yn, 0.7 * (op * x0); rtol = 1e-14)
    return (; op, N, x0, y0, ty, tx, g)
end

# Reverse `dβ` and the forward tangent against ForwardDiff, every argument active. `β = 0.4`
# is the control.
function _loop((; op, N, x0, y0, ty, tx, g))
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
end

# The forward rule with a constant `y` or `β`.
function _constants((; op, N, x0, y0, tx, g))
    F = Enzyme.set_runtime_activity(Enzyme.Forward)
    # `y` full of `NaN` and `β̇ = 0`: the product never reads `y`, so the tangent in
    # `α` stays finite; adding `0 ⋅ y_old` would make it `NaN`.
    Ax = op * x0
    fw = only(Enzyme.autodiff(F, Const(g), Duplicated(fill(NaN, N), zeros(N)),
        Const(copy(x0)), Duplicated(0.7, 1.0), Duplicated(0.0, 0.0)))
    @test isapprox(fw, sum((1.4 .* Ax .+ 1) .* Ax); rtol = 1e-10)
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

# A `Float32` `β` on `Float64` vectors gets its `dβ` back as a `Float32`.
function _float32((; N, x0, y0, g))
    @testset "Float32 β = $β" for β in (0.0f0, 0.4f0)
        ref = ForwardDiff.derivative(b -> g(y0 .+ 0 * b, x0, 0.7, b), Float64(β))
        d = Enzyme.autodiff(Enzyme.set_runtime_activity(Enzyme.Reverse), Const(g),
            Active, Duplicated(copy(y0), zeros(N)), Duplicated(copy(x0), zeros(N)),
            Const(0.7), Active(β))[1][4]
        @test d isa Float32
        @test isapprox(d, ref; rtol = 1e-5)
    end
end

# `Function`-valued, so a child infers, and Enzyme compiles, only the part it runs.
const PARTS = Dict{Symbol, Function}(:loop => _loop, :constants => _constants,
    :float32 => _float32)

if RUN_ENZYME && !isempty(CHILD)
    pname, part = Symbol.(split(CHILD))
    @testset verbose=true "$pname, $part (#1595)" begin
        PARTS[part](_setup(pname))
    end
else
    @testset verbose=true "ghost matrix-free, β = 0 (#1595)" begin
        if RUN_ENZYME
            # An unset shard, or one outside the map, holds every part.
            all_parts = Iterators.flatten(values(GHOST_MF_BETA_ZERO_SHARDS))
            held = get(GHOST_MF_BETA_ZERO_SHARDS, TEST_SHARD, sort!(collect(all_parts)))
            @testset "$pname, $part" for (pname, part) in held
                @test run_enzyme_child(@__FILE__, "$pname $part",
                    "BRAMBLE_GHOST_MF_PART" => "$pname $part")
            end
        end
    end
end

end
