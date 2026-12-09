# Throwaway. Is the wrong avgₕ gradient order-dependent? Runs the variants named in ARGS, in
# that order, in one process. The workflow runs each alone and in a few orders.
using Bramble, DifferentiationInterface, ForwardDiff, Enzyme, QuadGK, Printf

start() = [0.5 + 0.3 * sin(k) for k in 1:3]
ad() = AutoEnzyme(; mode = Enzyme.set_runtime_activity(Enzyme.Reverse),
    function_annotation = Enzyme.Const)
relerr(g, r) = maximum(abs, g .- r) / maximum(abs, r)

function check(label, f)
    x = start()
    r = DifferentiationInterface.gradient(f, AutoForwardDiff(), x)
    g = DifferentiationInterface.gradient(f, ad(), x)
    e = relerr(g, r)
    println(rpad(label, 20), @sprintf("%-6s relerr %.3e", e <= 1e-8 ? "ok" : "WRONG", e))
    flush(stdout)
end

g_sin(p) = x -> p[1] * sin(x[1]) + p[2] * x[2]^2 + p[3] * x[1]

function kernel(f, x1, x2, i, j, nodes::NTuple{NQ, T}, wts::NTuple{NQ, T}) where {NQ, T}
    @inbounds a1 = T(x1[i])
    @inbounds d1 = T(x1[i + 1]) - a1
    @inbounds a2 = T(x2[j])
    @inbounds d2 = T(x2[j + 1]) - a2
    p1s = ntuple(q -> a1 + nodes[q] * d1, Val(NQ))
    p2s = ntuple(q -> a2 + nodes[q] * d2, Val(NQ))
    @inbounds s = (wts[1] * wts[1]) .* f((p1s[1], p2s[1]))
    @inbounds for q2 in 1:NQ
        w2 = wts[q2]
        p2 = p2s[q2]
        for q1 in (q2 == 1 ? 2 : 1):NQ
            w1 = wts[q1] * w2
            p1 = p1s[q1]
            s = s .+ w1 .* f((p1, p2))
        end
    end
    return s
end

struct MyKernel{F, X, IX, Q}
    f::F
    x::X
    idxs::IX
    nodes::Q
    wts::Q
end
@inline (k::MyKernel)(i) = (c = k.idxs[i]; kernel(k.f, k.x[1], k.x[2], c[1], c[2], k.nodes, k.wts))

function sum_kernel(k)
    s = 0.0
    for i in 1:length(k.idxs)
        s += k(i)^2
    end
    return s
end

function copy_nested(f, xs, nodes, wts)
    n = length(xs) - 1
    s = 0.0
    for j in 1:n, i in 1:n
        s += kernel(f, xs, xs, i, j, nodes, wts)^2
    end
    return s
end

function bramble_nested(f, xs, nodes, wts)
    n = length(xs) - 1
    s = 0.0
    for j in 1:n, i in 1:n
        s += Bramble._cell_average(f, (xs, xs), CartesianIndex(i, j), nodes, wts)^2
    end
    return s
end

const ND, WT = let (x, w) = gauss(6, 0.0, 1.0)
    Tuple((x .+ 1) ./ 2), Tuple(w ./ 2)
end
const G = collect(range(0.0, 1.0; length = 9))
const CI = CartesianIndices((1:8, 1:8))
const W = gridspace(mesh(domain(interval(0.0, 1.0) × interval(0.0, 1.0)), (9, 9), (true, true);
    backend = Bramble.backend(policy = Serial())))

const VARIANTS = Dict(
    "copy_nested" => p -> copy_nested(g_sin(p), G, ND, WT),
    "mykernel" => p -> sum_kernel(MyKernel(g_sin(p), (G, G), CI, ND, WT)),
    "bramble_nested" => p -> bramble_nested(g_sin(p), G, ND, WT),
    "avgkernel" => p -> sum_kernel(Bramble._AvgKernel(g_sin(p), (G, G), CI, ND, WT)),
    "avgh" => p -> sum(abs2, parent(avgₕ(W, g_sin(p)))))

println(Sys.CPU_NAME, "  order: ", join(ARGS, " "))
for v in ARGS
    check(v, VARIANTS[v])
end
