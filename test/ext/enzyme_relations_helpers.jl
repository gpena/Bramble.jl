# test/ext/enzyme_relations_helpers.jl: helpers the enzyme_relations*.jl files and
# enzyme_forward_assembly.jl share. Each includes it inside its own module, after
# `using Bramble`, DifferentiationInterface as `DI` and the Enzyme load; it holds no
# testsets and loads nothing itself. `_relerr` guards an all-zero reference with
# `floatmin`, which no test hits, so every file takes the same variant.

_relerr(g, ref) = maximum(abs, g .- ref) / max(maximum(abs, ref), floatmin(Float64))

_auto(mode) = DI.AutoEnzyme(; mode = Enzyme.set_runtime_activity(mode),
    function_annotation = Enzyme.Const)

# The traction operator of component `i` for the stiffness `λ`, and the four clamped
# relations of a facet `F` of `W × W`.
_kt(i, j, λ) = [λ * (i == d) * (j == e) + 0.5 * ((i == j) * (d == e) + (i == e) * (j == d))
                for d in 1:2, e in 1:2]
_trac(u, i, λ) = ∂ₙ(u(1); K = _kt(i, 1, λ)) + ∂ₙ(u(2); K = _kt(i, 2, λ))
_clamped(F, u) = (F => u(1) => 0.0, F => u(2) => 0.0, F => ∂ₙₙ(u(1)) => 0.0,
    F => ∂ₙₙ(u(2)) => 0.0)
