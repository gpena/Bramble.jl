# Throwaway: the ad_coverage `cell_average` cell as it fails on ubuntu (2D), and the same
# gradient through a 1D and a 3D avgₕ.
using Bramble, DifferentiationInterface, ForwardDiff, Enzyme, Printf

function mesh_of(dim, kind)
    Bramble._seed_mesh1d_rng!(1234)
    try
        I = interval(0.0, 1.0)
        Ω = dim == 1 ? domain(I) : dim == 2 ? domain(I × I) : domain(I × I × I)
        n = dim == 3 ? 5 : 9
        return mesh(Ω, ntuple(_ -> n, dim), ntuple(_ -> kind === :uniform, dim);
            backend = Bramble.backend(policy = Serial()))
    finally
        Bramble._unseed_mesh1d_rng!()
    end
end

g(p, x::Number) = p[1] * sin(x) + p[2] * x^2 + p[3] * x
g(p, x::NTuple{2}) = p[1] * sin(x[1]) + p[2] * x[2]^2 + p[3] * x[1]
g(p, x::NTuple{3}) = p[1] * sin(x[1]) + p[2] * x[2]^2 + p[3] * x[1] * x[3]

const AD = AutoEnzyme(; mode = Enzyme.set_runtime_activity(Enzyme.Reverse),
    function_annotation = Enzyme.Const)
println(Sys.CPU_NAME)
for dim in (2, 1, 3), kind in (:uniform, :nonuniform), nq in (5, 6)
    W = gridspace(mesh_of(dim, kind))
    f = p -> sum(abs2, parent(avgₕ(W, x -> g(p, x); quad_points = Val(nq))))
    x = [0.5 + 0.3 * sin(k) for k in 1:3]
    r = DifferentiationInterface.gradient(f, AutoForwardDiff(), x)
    gr = DifferentiationInterface.gradient(f, AD, x)
    e = maximum(abs, gr .- r) / maximum(abs, r)
    println(rpad("$(dim)D $kind nq=$nq", 22), @sprintf("%-6s relerr %.3e", e <= 1e-8 ? "ok" : "WRONG", e))
    flush(stdout)
end
