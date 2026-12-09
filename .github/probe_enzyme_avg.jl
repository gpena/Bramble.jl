# Throwaway. Which part of the ad_coverage `cell_average` cell gives a wrong Enzyme reverse
# gradient on ubuntu x86_64 (relerr ~0.06, right on macOS arm64)? Each line is one variant
# against ForwardDiff; the pure-Julia replica at the end has no Bramble in it.
using Bramble, DifferentiationInterface, ForwardDiff, Enzyme, QuadGK, Random, Printf
import Bramble: backend

const SEED = 1234
start() = [0.5 + 0.3 * sin(k) for k in 1:3]

function mesh2d(kind)
    Bramble._seed_mesh1d_rng!(SEED)
    try
        return mesh(domain(interval(0.0, 1.0) × interval(0.0, 1.0)), (9, 9),
            kind === :uniform ? (true, true) : (false, false);
            backend = backend(policy = Serial()))
    finally
        Bramble._unseed_mesh1d_rng!()
    end
end

ad(mode = Enzyme.Reverse; activity = true) =
    AutoEnzyme(; mode = activity ? Enzyme.set_runtime_activity(mode) : mode,
        function_annotation = Enzyme.Const)

relerr(g, r) = maximum(abs, g .- r) / maximum(abs, r)

function check(label, f, backend = ad())
    x = start()
    r = DifferentiationInterface.gradient(f, AutoForwardDiff(), x)
    line = try
        g = DifferentiationInterface.gradient(f, backend, x)
        e = relerr(g, r)
        @sprintf("%-6s relerr %.3e  enzyme %s  forwarddiff %s", e <= 1e-8 ? "ok" : "WRONG", e,
            string(round.(g; sigdigits = 8)), string(round.(r; sigdigits = 8)))
    catch err
        "THROWS " * first(sprint(showerror, err), 200)
    end
    println(rpad(label, 44), line)
    flush(stdout)
end

g_sin(p) = x -> p[1] * sin(x[1]) + p[2] * x[2]^2 + p[3] * x[1]
g_poly(p) = x -> p[1] * x[1]^3 + p[2] * x[2]^2 + p[3] * x[1]
g_sinonly(p) = x -> p[1] * sin(x[1]) + p[2] * sin(x[2]) + p[3] * sin(x[1] + x[2])

println(Sys.MACHINE, "  ", Sys.CPU_NAME, "  Julia ", VERSION, "  Enzyme ",
    pkgversion(Enzyme), "  threads ", Threads.nthreads())

for kind in (:uniform, :nonuniform)
    W = gridspace(mesh2d(kind))
    println("--- ", kind)
    check("avgₕ sin (the failing cell)", p -> sum(abs2, parent(avgₕ(W, g_sin(p)))))
    check("avgₕ sin, no runtime activity",
        p -> sum(abs2, parent(avgₕ(W, g_sin(p)))), ad(; activity = false))
    check("avgₕ sin, Enzyme forward", p -> sum(abs2, parent(avgₕ(W, g_sin(p)))), ad(Enzyme.Forward))
    check("avgₕ polynomial", p -> sum(abs2, parent(avgₕ(W, g_poly(p)))))
    check("avgₕ sin only", p -> sum(abs2, parent(avgₕ(W, g_sinonly(p)))))
    for nq in (1, 2, 3, 6)
        check("avgₕ sin, quad_points $nq",
            p -> sum(abs2, parent(avgₕ(W, g_sin(p); quad_points = Val(nq)))))
    end
    check("avgₕ sin, linear loss", p -> sum(parent(avgₕ(W, g_sin(p)))))
    check("Rₕ sin (control, passes)", p -> sum(abs2, parent(Rₕ(W, g_sin(p)))))
end

# Bramble-free replica: tensor 6-point Gauss-Legendre average over each cell of a 9 x 9
# non-uniform grid, same closure and loss.
const XS = sort!([0.0; 1.0; rand(MersenneTwister(SEED), 7)])
const NODES, WTS = let (x, w) = gauss(6, 0.0, 1.0)
    Tuple(x), Tuple(w)
end

function replica(f, xs, nodes, wts)
    s = 0.0
    for j in 1:(length(xs) - 1), i in 1:(length(xs) - 1)
        a = 0.0
        for q in eachindex(nodes), r in eachindex(nodes)
            x = xs[i] + nodes[q] * (xs[i + 1] - xs[i])
            y = xs[j] + nodes[r] * (xs[j + 1] - xs[j])
            a += wts[q] * wts[r] * f((x, y))
        end
        s += a^2
    end
    return s
end

println("--- replica (no Bramble)")
check("replica sin", p -> replica(g_sin(p), XS, NODES, WTS))
check("replica polynomial", p -> replica(g_poly(p), XS, NODES, WTS))
