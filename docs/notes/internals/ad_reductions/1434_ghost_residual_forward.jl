# Reduction of gpena/Bramble.jl#1434: Enzyme's forward mode, with runtime activity, ends the
# process when a closure calls the semidiscretisation of a ghost space through a boxed
# capture. The call is then dynamic: `sd` (1640 bytes) reaches `runtime_generic_fwd`, and
# Enzyme's type analysis stops 512 bytes into a value (`maxtypeoffset`), so the shadow it
# builds for `sd` holds NULL where the space and the constraints sit. This is
# EnzymeAD/Enzyme.jl#4142. The `.md` beside this file has the cuts that led here.
#
# `n` is reassigned after the closure captures it, so Julia boxes it (`Core.Box`) and the call
# `sd(du, B * p, nothing, 0.7)` is no longer inferred. Written with no reassignment, the
# gradient is exact.
#
# Run from the repository root with Enzyme in an environment on the load path (this script
# adds one) and ForwardDiff in the active project:
#
#     julia --threads=1 --project=test docs/notes/internals/ad_reductions/1434_ghost_residual_forward.jl
#
# Exit status: 139 (signal 11) when the crash reproduces, 0 when the derivative runs. With
# `MAXTYPEOFFSET=4096` in the environment the same call gives the exact gradient.
# `test/ext/enzyme_upstream_pins.jl` copies the case.

using Bramble, Random, LinearAlgebra
_e = mktempdir()
write(joinpath(_e, "Project.toml"), "[deps]\nEnzyme = \"7da242da-08ed-463a-9acd-ee780be4f1d9\"\n")
push!(LOAD_PATH, _e)
using Enzyme, ForwardDiff

haskey(ENV, "MAXTYPEOFFSET") && Enzyme.API.maxtypeoffset!(parse(Int, ENV["MAXTYPEOFFSET"]))

gb = (x, t) -> t * x[2]
gc = (x, t) -> sin(t) * x[1]
rels(u) = (:xmin => ∂ₙ(u) => 0.0, :xmax => u + ∂ₙ(u) => gb, :ymin => u => gc,
    :ymax => ∂ₙ(u) => 1.0)

function boxed_residual()
    Bramble._seed_mesh1d_rng!(11)
    Ω = mesh(domain(interval(0.0, 1.0) × interval(0.0, 1.0)), (12, 13), (false, false);
        backend = backend(policy = Bramble.CpuSerial()))
    Bramble._unseed_mesh1d_rng!()
    C = constrained(gridspace(Ω; ghosts = (:xmin, :xmax, :ymax)), rels)
    sd = semidiscretize(form(C, C, (u, v) -> innerₕ(-Δₕ(u), v)),
        form(C, v -> innerₕ(x -> 1.0 + x[1], v)))
    n = Bramble.ndofs(C)
    B = randn(MersenneTwister(1), n, 4)
    g = p -> (du = zeros(eltype(p), n); sd(du, B * p, nothing, 0.7); sum(abs2, du))
    # Reassigned after the capture: `n` becomes a box.
    n = n + 0
    println("sizeof(sd) = ", sizeof(sd), " bytes")
    flush(stdout)
    return g
end

x = [0.5 + 0.3 * sin(k) for k in 1:4]
g = boxed_residual()
ref = ForwardDiff.gradient(g, x)
got = only(Enzyme.gradient(set_runtime_activity(Enzyme.Forward), Enzyme.Const(g), x))
err = maximum(abs, got .- ref) / maximum(abs, ref)
println("relerr = ", err)
@assert err <= 1e-8
