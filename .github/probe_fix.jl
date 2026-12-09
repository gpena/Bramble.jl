# Throwaway: the ad_coverage `cell_average` cell, uniform and nonuniform, as it fails on ubuntu.
using Bramble, DifferentiationInterface, ForwardDiff, Enzyme, Printf

function mesh2d(kind)
    Bramble._seed_mesh1d_rng!(1234)
    try
        return mesh(domain(interval(0.0, 1.0) × interval(0.0, 1.0)), (9, 9),
            kind === :uniform ? (true, true) : (false, false);
            backend = Bramble.backend(policy = Serial()))
    finally
        Bramble._unseed_mesh1d_rng!()
    end
end

const AD = AutoEnzyme(; mode = Enzyme.set_runtime_activity(Enzyme.Reverse),
    function_annotation = Enzyme.Const)
println(Sys.CPU_NAME)
for kind in (:uniform, :nonuniform), nq in (5, 6)
    W = gridspace(mesh2d(kind))
    f = p -> sum(abs2, parent(avgₕ(W, x -> p[1] * sin(x[1]) + p[2] * x[2]^2 + p[3] * x[1];
        quad_points = Val(nq))))
    x = [0.5 + 0.3 * sin(k) for k in 1:3]
    r = DifferentiationInterface.gradient(f, AutoForwardDiff(), x)
    g = DifferentiationInterface.gradient(f, AD, x)
    e = maximum(abs, g .- r) / maximum(abs, r)
    println(rpad("$kind nq=$nq", 20), @sprintf("%-6s relerr %.3e", e <= 1e-8 ? "ok" : "WRONG", e))
end
