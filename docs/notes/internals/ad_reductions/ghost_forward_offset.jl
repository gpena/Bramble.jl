# Reduction of the Weekly C2 crash: Enzyme past 0.13.221, forward mode with runtime
# activity, through the load of a ghost space. The child dies with signal 11 on 0.13.223 and
# gives the exact gradient on 0.13.221 and, with `MAXTO=4096`, on 0.13.223. The `.md` beside
# this file gives the versions and what was tried.
#
# Run from the repository root, with Enzyme in an environment on the load path:
#
#     julia --threads=1 --optimize=1 --check-bounds=auto \
#         docs/notes/internals/ad_reductions/ghost_forward_offset.jl serial forward
#
# The first argument is `serial` or `threaded` (the policy), the second `forward` or
# `reverse`.
# It prints `RELERR` and the relative error against ForwardDiff when the derivative runs,
# `THROWS` when Enzyme raises, and ends with signal 11 when the crash reproduces. `MAXTO` in
# the environment sets `Enzyme.API.maxtypeoffset!`.
using Bramble, Enzyme, ForwardDiff, SparseArrays
import DifferentiationInterface as DI

haskey(ENV, "MAXTO") && Enzyme.API.maxtypeoffset!(parse(Int, ENV["MAXTO"]))
pol = ARGS[1] == "threaded" ? Parallel() : Serial()
println("Enzyme ", pkgversion(Enzyme), " threads ", Threads.nthreads(), " policy ", pol)
flush(stdout)

function build(pol)
    Bramble._seed_mesh1d_rng!(11)
    Ω = mesh(domain(interval(0.0, 1.0) × interval(0.0, 2.0)), (7, 6), (false, false);
        backend = backend(vector_type = Vector{Float64},
            matrix_type = SparseMatrixCSC{Float64, Int}, policy = pol))
    Bramble._unseed_mesh1d_rng!()
    C = constrained(gridspace(Ω; ghosts = (:xmin, :xmax, :ymax)),
        u -> (:xmin => ∂ₙ(u) => 0.0, :xmax => 2.0 * u + ∂ₙ(u) => 1.0,
            :ymin => u => 0.0, :ymax => ∂ₙ(u) => 1.0))
    A = form(C, C, (U, V) -> innerₕ(U, V))
    function f(p)
        l = form(C, v -> innerₕ(x -> p[1] * (1.0 + x[1]) + p[2], v))
        _, F = assemble(A, l)
        return p[3] * sum(F) + sum(abs2, F)
    end
    return f
end

f = build(pol)
p0 = [0.5 + 0.3 * sin(k) for k in 1:3]
ref = DI.gradient(f, DI.AutoForwardDiff(), p0)
mode = ARGS[2] == "reverse" ? Enzyme.Reverse : Enzyme.Forward
try
    g = DI.gradient(f, DI.AutoEnzyme(; mode = set_runtime_activity(mode),
            function_annotation = Enzyme.Const), p0)
    println("RELERR ", maximum(abs, g .- ref) / maximum(abs, ref))
catch e
    println("THROWS ", first(split(sprint(showerror, e), "\n")))
    println("FULL ", first(sprint(showerror, e), 6000))
end
