module ExtEnzyme3dStoreTests

# Enzyme reverse through the 3D in-place operators, into destinations that already hold values
# of the parameters (gpena/Bramble.jl#1657). The operator overwrites those values, so reverse
# mode has to clear the destination's cotangent on every row, the boundary slices it zeroes
# included. The `@simd` loop that zeroed those slices cleared part of it only, and the
# gradient was silently wrong.
#
# The loss is `sum((x - 1)^2)` over the destinations. With `sum(x^2)` the seed is zero
# wherever the operator writes zero, and a cotangent left there changes nothing.
#
# Enzyme is not in test/Project.toml: load it first, through a temporary environment
# (test/ext/enzyme_policy_cases.jl says how). Without it the file runs nothing, and with it
# the file runs only as its own `ENZYME_FILES` child, so its compiled code is released.

using Test
using Bramble
using Bramble: CpuSerial, CpuThreaded, CpuThreadTeams, VectorElement
using ForwardDiff
using ThreadTeams
using ..TestUtils: _have, TEST_FILE

const RUN_ENZYME = _have(:Enzyme) && TEST_FILE == "ext/enzyme_3d_store.jl"
RUN_ENZYME && @eval using Enzyme

const Q = [0.8, 0.7]
const TOL = 1e-10

const SINGLE = [Symbol(f, s, :!)
                for f in (:D₋, :D₊, :diff₋, :diff₊, :M, :M₊, :Mc, :jump, :Dc, :D̃, :D̽, :S₊, :S₋)
                for s in ("ₓ", "ᵧ", "₂")]

function _space(policy, uniform)
    I = interval(0.0, 1.0)
    Ω = mesh(domain(I × I × I), (4, 3, 5), (uniform, uniform, uniform);
        backend = backend(policy = policy))
    return gridspace(Ω)
end
_coeffs(W) = [sin(i) for i in 1:ndofs(W)]
_sq(d) = sum(x -> (x - 1)^2, parent(d))

# Each loss builds its sources and destinations from the parameters, then overwrites the
# destinations with the operator.
function _single_loss(op!::F, W, c) where {F}
    return function (q)
        u = VectorElement(q[1] .* c .+ q[2] .* c .^ 2, W)
        v = VectorElement(q[1]^2 .* c, W)
        op!(v, u)
        return _sq(v)
    end
end
function _div_loss(op!::F, W, c) where {F}
    return function (q)
        us = ntuple(k -> VectorElement(q[1] .* c .^ k .+ q[2] .* c .^ 2, W), 3)
        v = VectorElement(q[1]^2 .* c, W)
        op!(v, us)
        return _sq(v)
    end
end
function _grad_loss(op!::F, W, c) where {F}
    return function (q)
        u = VectorElement(q[1] .* c .+ q[2] .* c .^ 2, W)
        ds = ntuple(k -> VectorElement(q[1]^k .* c, W), 3)
        op!(ds, u)
        return sum(_sq, ds)
    end
end
function _strain_loss(op!::F, W, c) where {F}
    return function (q)
        us = ntuple(k -> VectorElement(q[1] .* c .^ k .+ q[2] .* c .^ 2, W), 3)
        ds = ntuple(i -> ntuple(j -> VectorElement(q[1]^(i + j) .* c, W), 3), 3)
        op!(ds, us)
        return sum(r -> sum(_sq, r), ds)
    end
end

# The largest error of the Enzyme reverse gradient of `f` against ForwardDiff, relative.
function _off(f)
    want = ForwardDiff.gradient(f, Q)
    mode = Enzyme.set_runtime_activity(Enzyme.Reverse)
    got = Enzyme.gradient(mode, Enzyme.Const(f), Q)[1]
    return maximum(abs, got .- want) / maximum(abs, want)
end

@testset verbose=true "Enzyme 3D storing operators (#1657)" begin
    if RUN_ENZYME
        # Non-uniform spacing.
        @testset "one direction, divergences" begin
            W = _space(CpuSerial(), false)
            c = _coeffs(W)
            @testset "$name" for name in SINGLE
                @test _off(_single_loss(getfield(Bramble, name), W, c)) <= TOL
            end
            @testset "$name" for (name, op!) in (("divₕ!", Bramble.divₕ!),
                ("div₊ₕ!", Bramble.div₊ₕ!))
                @test _off(_div_loss(op!, W, c)) <= TOL
            end
        end
        # The five that store several destinations, on the issue's uniform mesh.
        @testset "$pname" for (pname, policy) in (("CpuSerial", CpuSerial()),
            ("CpuThreaded", CpuThreaded()), ("CpuThreadTeams", CpuThreadTeams()))
            W = _space(policy, true)
            c = _coeffs(W)
            @testset "$name" for (name, op!, loss) in (("∇̃ₕ!", Bramble.∇̃ₕ!, _grad_loss),
                ("∇cₕ!", Bramble.∇cₕ!, _grad_loss), ("εₕ!", Bramble.εₕ!, _strain_loss),
                ("ε₊ₕ!", Bramble.ε₊ₕ!, _strain_loss), ("εcₕ!", Bramble.εcₕ!, _strain_loss))
                @test _off(loss(op!, W, c)) <= TOL
            end
        end
    end
end

end
