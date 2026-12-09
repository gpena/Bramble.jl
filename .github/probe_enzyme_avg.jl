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
    for nq in (1, 2, 3, 4, 5, 6)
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

# Bramble's own 2D `_cell_average` kernel, copied verbatim, swept over every cell of the same
# grid with no Bramble call: if this goes wrong, the bug reproduces without Bramble.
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

function replica_kernel(f, xs, nodes, wts)
    s = 0.0
    for j in 1:(length(xs) - 1), i in 1:(length(xs) - 1)
        s += kernel(f, xs, xs, i, j, nodes, wts)^2
    end
    return s
end

rule(n) = let (x, w) = gauss(n, 0.0, 1.0)
    Tuple(x), Tuple(w)
end

println("--- replica of Bramble's kernel (no Bramble)")
for n in (3, 4, 5, 6)
    nd, wt = rule(n)
    check("kernel sin, $n points", p -> replica_kernel(g_sin(p), XS, nd, wt))
end
nd, wt = rule(6)
check("kernel polynomial, 6 points", p -> replica_kernel(g_poly(p), XS, nd, wt))
check("kernel sin, 6 points, no activity", p -> replica_kernel(g_sin(p), XS, nd, wt), ad(; activity = false))

# As Bramble does: the rule from a `@generated` function, so nodes and weights are literal
# constants in the compiled kernel rather than runtime tuples.
@generated function grule(::Val{N}) where {N}
    x, w = gauss(N, 0.0, 1.0)
    return :(($(Expr(:tuple, x...)), $(Expr(:tuple, w...))))
end

function replica_const(f, xs, ::Val{N}) where {N}
    s = 0.0
    for j in 1:(length(xs) - 1), i in 1:(length(xs) - 1)
        nodes, wts = grule(Val(N))
        s += kernel(f, xs, xs, i, j, nodes, wts)^2
    end
    return s
end

println("--- copied kernel, constant nodes (no Bramble)")
for n in (4, 5, 6)
    check("const kernel sin, $n points", p -> replica_const(g_sin(p), XS, Val(n)))
end

# One layer up at a time, still on the same grid: Bramble's own rule, its kernel struct.
function replica_bramble_rule(f, xs, ::Val{N}) where {N}
    nodes, wts = Bramble._gauss_rule(Val(N), Float64)
    s = 0.0
    for j in 1:(length(xs) - 1), i in 1:(length(xs) - 1)
        s += kernel(f, xs, xs, i, j, nodes, wts)^2
    end
    return s
end

function replica_avgkernel(f, xs, ::Val{N}) where {N}
    nodes, wts = Bramble._gauss_rule(Val(N), Float64)
    k = Bramble._AvgKernel(f, (xs, xs), CartesianIndices((1:(length(xs) - 1), 1:(length(xs) - 1))),
        nodes, wts)
    s = 0.0
    for i in eachindex(k.idxs)
        s += k(i)^2
    end
    return s
end

println("--- Bramble layers")
for n in (4, 6)
    check("Bramble._gauss_rule + copied kernel, $n", p -> replica_bramble_rule(g_sin(p), XS, Val(n)))
    check("Bramble._AvgKernel, $n", p -> replica_avgkernel(g_sin(p), XS, Val(n)))
end

# Climbing `avgₕ` -> `project!` on the real mesh, one layer per line, uniform then
# non-uniform. Each builds what the layer above it would and stops there.
rule6(f) = Bramble.CellAverage(f, Val(6))

function layer_kernel(W, f)       # the real mesh's kernel, summed per index, no array
    k = Bramble._rule_kernel(rule6(f), W)
    s = 0.0
    for i in 1:length(k.idxs)
        s += k(i)^2
    end
    return s
end

function layer_serial_for(W, f, T) # + _serial_for! into a fresh Vector
    k = Bramble._rule_kernel(rule6(f), W)
    v = Vector{T}(undef, length(k.idxs))
    Bramble._serial_for!(v, 1:length(v), k)
    return sum(abs2, v)
end

layer_project(W, f, T) = sum(abs2, parent(Bramble.project!(element(W, T), rule6(f))))
layer_avg_bang(W, f, T) = sum(abs2, parent(avgₕ!(element(W, T), f)))
layer_avg(W, f) = sum(abs2, parent(avgₕ(W, f)))

for kind in (:uniform, :nonuniform)
    W = gridspace(mesh2d(kind))
    println("--- project! layers, ", kind)
    check("real-mesh kernel, summed", p -> layer_kernel(W, g_sin(p)))
    check("+ _serial_for! into Vector", p -> layer_serial_for(W, g_sin(p), eltype(p)))
    check("+ project! into element(W, eltype(p))", p -> layer_project(W, g_sin(p), eltype(p)))
    check("+ avgₕ! into element(W, eltype(p))", p -> layer_avg_bang(W, g_sin(p), eltype(p)))
    check("avgₕ (allocates its element)", p -> layer_avg(W, g_sin(p)))
end

# The real kernel failed where the same kernel on XS passed, with the same types, so the data
# matters. The copied kernel (no Bramble) on the real mesh's half points as literals, and on
# grids that vary only the cell count.
const H_UNIFORM = [0.0, 0.0625, 0.1875, 0.3125, 0.4375, 0.5625, 0.6875, 0.8125, 0.9375, 1.0]
const H_NONUNIFORM = [0.0, 0.10929332740941533, 0.27228169184121276, 0.33954418663140346,
    0.3736835059075314, 0.47165325186570883, 0.7216482822582776, 0.9236850277429152,
    0.9765623136424211, 1.0]

println("--- copied kernel on literal grids (no Bramble)")
nd, wt = rule(6)
check("real uniform half points (9x9 cells)", p -> replica_kernel(g_sin(p), H_UNIFORM, nd, wt))
check("real nonuniform half points (9x9)", p -> replica_kernel(g_sin(p), H_NONUNIFORM, nd, wt))
check("XS, 9 random points (8x8)", p -> replica_kernel(g_sin(p), XS, nd, wt))
for m in (7, 8, 9, 10, 11, 12, 13)
    g = sort!([0.0; 1.0; rand(MersenneTwister(SEED), m - 2)])
    check("random, $m points ($(m-1)x$(m-1))", p -> replica_kernel(g_sin(p), g, nd, wt))
end
for m in (9, 10)
    check("range 0:1, $m points", p -> replica_kernel(g_sin(p), collect(range(0.0, 1.0; length = m)), nd, wt))
end
for n in (4, 5)
    local r = rule(n)
    check("real uniform, $n points rule", p -> replica_kernel(g_sin(p), H_UNIFORM, r...))
end
check("real uniform, polynomial", p -> replica_kernel(g_poly(p), H_UNIFORM, nd, wt))

# Same values pass, so: where the arrays come from. The mesh's own half-point arrays, reached
# through the captured `W`, against equal literal copies.
function replica_kernel2(f, x1, x2, nodes, wts)
    s = 0.0
    for j in 1:(length(x2) - 1), i in 1:(length(x1) - 1)
        s += kernel(f, x1, x2, i, j, nodes, wts)^2
    end
    return s
end

function avgkernel_on(f, x1, x2, nodes, wts)
    k = Bramble._AvgKernel(f, (x1, x2), CartesianIndices((1:(length(x1) - 1), 1:(length(x2) - 1))),
        nodes, wts)
    s = 0.0
    for i in eachindex(k.idxs)
        s += k(i)^2
    end
    return s
end

let W = gridspace(mesh2d(:uniform)), nd = rule(6)[1], wt = rule(6)[2]
    h1, h2 = Bramble.half_points(mesh(W))
    c1, c2 = copy(h1), copy(h2)
    println("--- array source, uniform; h1 === h2: ", h1 === h2, ", h1 == H_UNIFORM: ", h1 == H_UNIFORM)
    check("copied kernel, literal const global", p -> replica_kernel2(g_sin(p), H_UNIFORM, H_UNIFORM, nd, wt))
    check("copied kernel, captured copies", p -> replica_kernel2(g_sin(p), c1, c2, nd, wt))
    check("copied kernel, captured mesh arrays", p -> replica_kernel2(g_sin(p), h1, h2, nd, wt))
    check("copied kernel, arrays via W inside", p -> replica_kernel2(g_sin(p), Bramble.half_points(mesh(W))..., nd, wt))
    check("_AvgKernel, literal const global", p -> avgkernel_on(g_sin(p), H_UNIFORM, H_UNIFORM, nd, wt))
    check("_AvgKernel, captured copies", p -> avgkernel_on(g_sin(p), c1, c2, nd, wt))
    check("_AvgKernel, captured mesh arrays", p -> avgkernel_on(g_sin(p), h1, h2, nd, wt))
    check("_rule_kernel(W) (failed last run)", p -> layer_kernel(W, g_sin(p)))
end

# _AvgKernel failed on literals where the copied kernel passed. Same arithmetic; the
# difference is `idxs[i]` with a linear `i` on CartesianIndices (div/rem by the axis length,
# a shift at 8, a division at 9). No Bramble below.
struct MyKernel{F, X, IX, Q}
    f::F
    x::X
    idxs::IX
    nodes::Q
    wts::Q
end
@inline (k::MyKernel)(i) = (c = k.idxs[i]; kernel(k.f, k.x[1], k.x[2], c[1], c[2], k.nodes, k.wts))

function mykernel_on(f, xs, nodes, wts)
    n = length(xs) - 1
    k = MyKernel(f, (xs, xs), CartesianIndices((1:n, 1:n)), nodes, wts)
    s = 0.0
    for i in 1:length(k.idxs)
        s += k(i)^2
    end
    return s
end

function linear_cartesian(f, xs, nodes, wts)        # no struct
    n = length(xs) - 1
    ci = CartesianIndices((1:n, 1:n))
    s = 0.0
    for i in 1:length(ci)
        c = ci[i]
        s += kernel(f, xs, xs, c[1], c[2], nodes, wts)^2
    end
    return s
end

function divrem_manual(f, xs, nodes, wts)           # no CartesianIndices
    n = length(xs) - 1
    s = 0.0
    for i in 1:(n * n)
        j0, i0 = divrem(i - 1, n)
        s += kernel(f, xs, xs, i0 + 1, j0 + 1, nodes, wts)^2
    end
    return s
end

println("--- linear CartesianIndices indexing (no Bramble)")
let (nd, wt) = rule(6)
    for m in (8, 9, 10, 17)
        g = collect(range(0.0, 1.0; length = m + 1))
        check("MyKernel struct, $(m)x$(m)", p -> mykernel_on(g_sin(p), g, nd, wt))
        check("linear CartesianIndices, $(m)x$(m)", p -> linear_cartesian(g_sin(p), g, nd, wt))
        check("manual divrem, $(m)x$(m)", p -> divrem_manual(g_sin(p), g, nd, wt))
    end
    check("_AvgKernel, 8x8 (Bramble)", p -> avgkernel_on(g_sin(p), collect(range(0.0, 1.0; length = 9)), collect(range(0.0, 1.0; length = 9)), nd, wt))
    check("_AvgKernel, 9x9 (Bramble)", p -> avgkernel_on(g_sin(p), H_UNIFORM, H_UNIFORM, nd, wt))
end

# Bramble's _AvgKernel fails at 8x8 and 9x9; MyKernel, a copy, passes. Which Bramble piece:
# its `_cell_average` method or its struct's call.
struct MyKernelB{F, X, IX, Q}
    f::F
    x::X
    idxs::IX
    nodes::Q
    wts::Q
end
@inline (k::MyKernelB)(i) = Bramble._cell_average(k.f, k.x, k.idxs[i], k.nodes, k.wts)

function sum_kernel(k)
    s = 0.0
    for i in 1:length(k.idxs)
        s += k(i)^2
    end
    return s
end

function bramble_cell_average_loop(f, xs, nodes, wts)
    n = length(xs) - 1
    s = 0.0
    for j in 1:n, i in 1:n
        s += Bramble._cell_average(f, (xs, xs), CartesianIndex(i, j), nodes, wts)^2
    end
    return s
end

println("--- which Bramble piece")
let (nd, wt) = rule(6), g = collect(range(0.0, 1.0; length = 9)), ci = CartesianIndices((1:8, 1:8))
    check("MyKernel (copy)", p -> sum_kernel(MyKernel(g_sin(p), (g, g), ci, nd, wt)))
    check("MyKernelB -> Bramble._cell_average", p -> sum_kernel(MyKernelB(g_sin(p), (g, g), ci, nd, wt)))
    check("nested loop -> Bramble._cell_average", p -> bramble_cell_average_loop(g_sin(p), g, nd, wt))
    check("Bramble._AvgKernel", p -> sum_kernel(Bramble._AvgKernel(g_sin(p), (g, g), ci, nd, wt)))
end
