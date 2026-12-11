# Timing gate for the red-black Gauss-Seidel sweep (#875): `gate_smooth(policy)` times, in one
# process and alternating, the shipped `smooth!` against a copy of the sweep main shipped at
# 02170d2b (the colour product `_mf_colour_mul!`, then `_rb_update!`), on graded meshes
# `x^(1 + 0.25d)` with no Dirichlet rows, and asserts each cell's ratio shipped/main against
# its policy's limit in `RBGS_GATE_LIMITS`. Run it at default -O (never -O1), as a timing run:
#
#   using Bramble, LinearAlgebra
#   Base.include(@__MODULE__, joinpath(pkgdir(Bramble), "benchmark", "gmg_rbgs_gate.jl"))
#   gate_smooth(CpuSerial())
#
# The sizes are 449² and 57³: at 513² a cache cliff makes any product slower in a way the
# sizes around it do not show (plan gmg-colour-product, Baseline).
using Bramble, LinearAlgebra, Printf
using Bramble: CpuSerial, CpuThreaded, matrix_free_operator, red_black_gauss_seidel, smooth!

# shipped/main limits per policy and cell `(form, dimension)`. The `lap` cells have room
# (the update is 25% of a serial `lap` sweep in 2D, 16% in 3D). Serial `vdiff` has live
# weights, so it runs main's colour product and `_rb_update!` unchanged: its ratio is timing
# noise around 1.00 (3% spread), and the 1.02 limit only catches a real slowdown. Threaded
# `lap` updates inside the product's bands; threaded `vdiff` keeps the colour product and
# runs `_rb_update!` in bands, which main ran serially. The gate prints the thread count.
const RBGS_GATE_LIMITS = Dict{DataType, Dict{Tuple{Symbol, Int}, Float64}}(
    CpuSerial => Dict((:lap, 2) => 0.92, (:lap, 3) => 0.97, (:vdiff, 2) => 1.02,
        (:vdiff, 3) => 1.02),
    CpuThreaded => Dict((:lap, 2) => 0.90, (:lap, 3) => 0.92, (:vdiff, 2) => 0.97,
        (:vdiff, 3) => 1.02)
)

const RBGS_GATE_SIZES = Dict(2 => (449, 449), 3 => (57, 57, 57))

function rbgs_gate_mesh(policy, n::NTuple{D, Int}) where {D}
    Ω = mesh(domain(reduce(×, ntuple(_ -> interval(0.0, 1.0), D))), n, ntuple(_ -> false, D);
        backend = backend(; policy))
    pts = ntuple(d -> collect(range(0.0, 1.0; length = n[d])) .^ (1 + 0.25d), D)
    Bramble.change_points!(Ω, pts)
    return Ω
end

# `vdiff`: κ-scaled diffusion, weights evaluated live; `lap`: plain, from cached geometry.
function rbgs_gate_form(name::Symbol, W)
    name === :lap && return form(W, W, (u, v) -> innerₕ(u, v) + inner₊(∇ₕ(u), ∇ₕ(v)))
    κ = Rₕ(W, x -> 1 + sum(abs2, x))
    return form(W, W, (u, v) -> innerₕ(u, v) + inner₊(κ * ∇ₕ(u), ∇ₕ(v)))
end

# Main's sweep at 02170d2b, its own function: rebinding `Bramble._rb_sweeps!` to call a copy
# of itself recurses.
function rbgs_main_sweeps!(s, xd, bd, reverse::Bool)
    op, dinv, r = s.op, s.inv_diagonal, s.r
    for _ in 1:(s.sweeps), colour in (reverse ? (1, 0) : (0, 1))

        Bramble._mf_colour_mul!(r, op, xd, colour)
        Bramble._rb_update!(xd, dinv, bd, r, s.dims, colour)
    end
    return xd
end

# The minimum over `k` calls of `f`, in µs, after one warm call.
function rbgs_tmin(f::F, k::Int) where {F}
    f()
    best = typemax(UInt64)
    for _ in 1:k
        t = time_ns()
        f()
        best = min(best, time_ns() - t)
    end
    return best / 1e3
end

# One cell: the two sweeps' minima over `rounds` alternating rounds of `k` calls each, after
# checking that they give bitwise the same iterate.
function rbgs_gate_cell(policy, name::Symbol, D::Int; rounds::Int = 7, k::Int = 20)
    W = gridspace(rbgs_gate_mesh(policy, RBGS_GATE_SIZES[D]))
    s = red_black_gauss_seidel(matrix_free_operator(rbgs_gate_form(name, W)))
    N = ndofs(W)
    x0, b = collect(range(-1.0, 1.0; length = N)), ones(N)
    xs, xm = smooth!(s, copy(x0), b), rbgs_main_sweeps!(s, copy(x0), b, false)
    xs == xm || error("gate_smooth: $name $(D)D iterates differ from main's sweep")
    x = copy(x0)
    ts, tm = Inf, Inf
    for _ in 1:rounds
        ts = min(ts, rbgs_tmin(() -> smooth!(s, x, b), k))
        tm = min(tm, rbgs_tmin(() -> rbgs_main_sweeps!(s, x, b, false), k))
    end
    return ts, tm
end

function gate_smooth(policy)
    limits = RBGS_GATE_LIMITS[typeof(policy)]
    println("gate_smooth: ", nameof(typeof(policy)), ", threads = ", Threads.nthreads(),
        ", julia ", VERSION, ", -O", Base.JLOptions().opt_level)
    @printf("%-10s %12s %12s %8s %8s\n", "cell", "shipped µs", "main µs", "ratio", "limit")
    failed = String[]
    for D in (2, 3), name in (:lap, :vdiff)

        ts, tm = rbgs_gate_cell(policy, name, D)
        lim = limits[(name, D)]
        ratio = ts / tm
        @printf("%-10s %12.1f %12.1f %8.3f %8.2f %s\n", "$name $(D)D", ts, tm, ratio, lim,
            ratio <= lim ? "ok" : "FAIL")
        flush(stdout)
        ratio <= lim || push!(failed, "$name $(D)D")
    end
    isempty(failed) || error("gate_smooth: over the limit in ", join(failed, ", "))
    return nothing
end
