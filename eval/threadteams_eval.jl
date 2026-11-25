#===========================================================================#
# S5.2 (gpena/Bramble.jl#1125): ThreadTeams against `Threads.@threads` and `Polyester.@batch`
# on Bramble's own paths.
#
#     julia --startup-file=no --threads=4 --project=<env> eval/threadteams_eval.jl ARM TASK
#
# ARM picks what backs the threaded policies in this process, since Polyester and the
# prototype define the same hooks and cannot load together:
#
#     poly   `using Polyester`: serial, threads (`CpuThreaded`), batch (`CpuPolyester`)
#     tt     `using BrambleThreadTeams` and `eval/threaded_on_teams.jl`: serial,
#            tt-threaded (`CpuThreaded` on the team), tt-hooks (`CpuPolyester` on the team)
#
# TASK is one of
#
#     check  each path once per policy against `CpuSerial`: bitwise or the max relative error
#     bytes  warm bytes per call, median of 11 after 3 warm-up calls, and the spread
#     time   BenchmarkTools minimum and median per call (back-to-back samples)
#     wake   per call with 1 ms of sleep between calls, so the workers go idle, and the
#            process CPU time against wall time over the run (idle spinning)
#
# The paths are those of `benchmark/cputhreaded_bytes.jl` (S5.1), each returning its call and
# a function that reads the result, plus rows for hooks S5.1 does not reach: the reductions,
# `Rₕ!` and `avgₕ!` with a closure over an array, the Kronecker product and the explicit
# right-hand side. Meshes are graded: axis `d` has nodes `t^(1 + d/4)`.
#===========================================================================#
const ARM = ARGS[1]
const TASK = ARGS[2]

using Bramble, LinearAlgebra, Statistics, BenchmarkTools
using SparseArrays: nonzeros
using ForwardDiff: ForwardDiff
using Profile: Profile
using Bramble: CpuSerial, CpuThreaded, CpuPolyester, allocate_system_matrix, change_points!,
               restrict_to, v_cycle!, jacobian!, jacobian_form, jacobian_prototype,
               semidiscretize_rhs, D₋ᵧ
if ARM == "poly"
    using Polyester
    const POLICIES = (("serial", CpuSerial()), ("threads", CpuThreaded()),
        ("batch", CpuPolyester()))
elseif ARM == "tt"
    using BrambleThreadTeams, ThreadTeams
    include(joinpath(@__DIR__, "threaded_on_teams.jl"))
    # `S52_SPIN` seconds of spinning before an idle worker sleeps (ThreadTeams' default 100 µs).
    haskey(ENV, "S52_SPIN") && ThreadTeams.set_spin_time!(parse(Float64, ENV["S52_SPIN"]))
    const POLICIES = (("serial", CpuSerial()), ("tt-threaded", CpuThreaded()),
        ("tt-hooks", CpuPolyester()))
else
    error("ARM is poly or tt")
end
Threads.nthreads() == 4 || error("run with --threads=4")

const SIZES = parse.(Int, split(get(ENV, "S52_SIZES", "65,513"), ','))

# The policy and size of the mesh being built, for the thin-mesh paths below.
const CURRENT = Ref{Any}(nothing)

function graded_mesh(policy, n, m = n)
    CURRENT[] = (policy, n)
    X = interval(0.0, 1.0) × interval(0.0, 1.0)
    Ω = mesh(domain(X, :dir => boundary_symbols(X)), (n, m), (false, false);
        backend = backend(policy = policy))
    change_points!(Ω, (range(0.0, 1.0; length = n) .^ 1.25, range(0.0, 1.0; length = m) .^ 1.5))
    return Ω
end

# The same path on an `n` × 3 mesh: too few lines for bands, so the sweeps colour points
# (`_batch_bilinear_colour_replay!`, `_batch_linear_colour_sweep!`).
thin(setup) = _ -> setup(graded_mesh(CURRENT[][1], CURRENT[][2]^2 ÷ 3, 3))

f_of_x(x) = 1 + sum(abs2, x) + prod(x)
snap(u::AbstractArray) = copy(vec(parent(u)))
snap(u::Tuple) = reduce(vcat, map(snap, u))
snap(u) = snap(Bramble.components(u))
snap(x::Number) = [x]

# --- the paths: `setup(Ω) -> (call, result)` --------------------------------------------- #

stencil(name) = Ω -> begin
    W = gridspace(Ω)
    u = Rₕ(W, f_of_x)
    w = similar(u)
    f = getproperty(Bramble, name)
    (() -> f(w, u)), () -> snap(w)
end

function calculus(name, dest, source)
    return Ω -> begin
        W = gridspace(Ω)
        V = gridspace(Ω, Val(2))
        d = dest(W)
        s = source(W, V)
        f = getproperty(Bramble, name)
        (() -> f(d, s)), () -> snap(d)
    end
end
scalar_dest(W) = element(W)
grad_dest(W) = (element(W), element(W))
strain_dest(W) = ((element(W), element(W)), (element(W), element(W)))
scalar_source(W, V) = Rₕ(W, f_of_x)
field_source(W, V) = Rₕ(V, (f_of_x, f_of_x))

broadcast_fused(Ω) = begin
    W = gridspace(Ω)
    u = Rₕ(W, f_of_x)
    v = similar(u)
    (() -> (v .= 2.0 .* u .+ u .* u; nothing)), () -> snap(v)
end
broadcast_two(Ω) = begin
    W = gridspace(Ω)
    u = Rₕ(W, f_of_x)
    w = Rₕ(W, f_of_x)
    v = similar(u)
    (() -> (v .= u .+ w; nothing)), () -> snap(v)
end

mass_stiffness(u, v) = inner₊(∇ₕ(u), ∇ₕ(v)) + innerₕ(u, v)
function masked_form(W)
    κ = Rₕ(W, f_of_x)
    return (u, v) -> mass_stiffness(u, v) + innerₕ(κ * u, restrict_to(:dir, v))
end

function linear_form(kind)
    return Ω -> begin
        W = gridspace(Ω)
        f = Rₕ(W, f_of_x)
        l = if kind === :plain
            form(W, v -> innerₕ(f, v))
        elseif kind === :markers
            form(W, v -> innerₕ(f, v; markers = (:dir,)))
        else
            form(W, v -> innerₕ(f, restrict_to(:dir, v)))
        end
        b = assemble(l)
        (() -> assemble!(b, l)), () -> snap(b)
    end
end

function bilinear_form(kind)
    return Ω -> begin
        W = gridspace(Ω)
        a = form(W, W, kind === :plain ? mass_stiffness : masked_form(W))
        A = allocate_system_matrix(a)
        assemble!(A, a)
        (() -> assemble!(A, a)), () -> copy(nonzeros(A))
    end
end

function bilinear_dirichlet(Ω)
    W = gridspace(Ω)
    a = form(W, W, mass_stiffness)
    A = assemble(a; dirichlet = :dir)
    return (() -> assemble!(A, a; dirichlet = :dir)), () -> copy(nonzeros(A))
end

_jac_α(s) = 3 + 1 / (1 + s^2)
function jacobian_path(Ω)
    W = gridspace(Ω)
    c = element(W, 0.0)
    a = form(W, W, (U, V) -> innerₕ(c * U, V) + inner₊(∇ₕ(U), ∇ₕ(V)))
    jf = jacobian_form(a, c => (U -> U, _jac_α); dirichlet = :dir)
    J = jacobian_prototype(jf)
    u = [0.3 + 0.7 * sin(0.37 * i) for i in 1:ndofs(W)]
    return (() -> jacobian!(J, jf, u)), () -> copy(nonzeros(J))
end

function matrix_free_product(kind)
    return Ω -> begin
        W = gridspace(Ω)
        a = form(W, W, kind === :plain ? mass_stiffness : masked_form(W))
        op = matrix_free_operator(a)
        x = [0.5 + 0.1 * sin(i) for i in 1:ndofs(W)]
        y = zeros(ndofs(W))
        (() -> mul!(y, op, x)), () -> copy(y)
    end
end

struct VariableDiffusion end
function (::VariableDiffusion)(W)
    κ = Rₕ(W, x -> 1 + sum(abs2, x))
    return form(W, W, (u, v) -> innerₕ(u, v) + inner₊(κ * ∇ₕ(u), ∇ₕ(v)))
end

function multigrid(call)
    return Ω -> begin
        levels = round(Int, log2(npoints(Ω) |> sqrt) - 1) - 2
        P = gmg_preconditioner(VariableDiffusion(), Ω; levels)
        n = npoints(Ω)
        x = ones(n)
        b = fill(0.5, n)
        (() -> (fill!(x, 1.0); call(x, P, b))), () -> copy(x)
    end
end

# Rows S5.1 does not have.
function reduction(kind)
    return Ω -> begin
        W = gridspace(Ω)
        u = Rₕ(W, f_of_x)
        w = Rₕ(W, x -> 2 + sin(sum(x)))
        r = Ref(0.0)
        call = if kind === :inner
            () -> (r[] = innerₕ(u, w); nothing)
        elseif kind === :markers
            () -> (r[] = innerₕ(u, w; markers = (:dir,)); nothing)
        else
            () -> (r[] = normₕ(u); nothing)
        end
        call, () -> [r[]]
    end
end

function closure_sweep(kind)
    return Ω -> begin
        W = gridspace(Ω)
        u = element(W)
        c = [1.0, 0.5, 0.25]
        g = x -> c[1] + c[2] * sum(abs2, x) + c[3] * prod(x)
        call = kind === :R ? () -> (Rₕ!(u, g); nothing) : () -> (avgₕ!(u, g); nothing)
        call, () -> snap(u)
    end
end

# Rows for the hooks no public path above reaches on these meshes: the composite `Rₕ!`
# (`_batch_scatter_for!`), a `CartesianIndices` sweep (`_batch_axis_for!`), the reductions
# with plain vector weights (`_batch_dot`, `_batch_dot_masked`; a graded tensor mesh's own
# weights are separable), and a linear form that colours points (`_batch_linear_colour_sweep!`).
function composite_R(Ω)
    V = gridspace(Ω, Val(2))
    u = element(V)
    c = [1.0, 0.5]
    g = x -> (c[1] * sin(x[1]) + x[2], c[2] * x[1] * x[2])
    return (() -> (Rₕ!(u, g); nothing)), () -> snap(u)
end

function axis_sweep(Ω)
    policy = CURRENT[][1]
    n = CURRENT[][2]
    v = zeros(n, n)
    idxs = CartesianIndices(v)
    c = [1.0, 0.5, 0.25]
    g = I -> c[1] * I[1] + c[2] * I[2] + c[3] * sin(I[1] * I[2])
    return (() -> Bramble._sweep_for!(policy, v, idxs, g)), () -> vec(copy(v))
end

function vector_dot(masked::Bool)
    return Ω -> begin
        policy = CURRENT[][1]
        W = gridspace(Ω)
        u = copy(parent(Rₕ(W, f_of_x)))
        v = copy(parent(Rₕ(W, x -> 2 + sin(sum(x)))))
        w = [1.0 + 0.1 * cos(i) for i in eachindex(u)]
        mask = Bramble._combined_marked_indices(Ω, (:dir,))
        r = Ref(0.0)
        call = masked ? () -> (r[] = Bramble._dot_masked(policy, u, w, v, mask); nothing) :
               () -> (r[] = Bramble._dot(Bramble.HostLocality(), policy, u, w, v); nothing)
        call, () -> [r[]]
    end
end

function linear_points(Ω)
    W = gridspace(Ω)
    f = Rₕ(W, f_of_x)
    l = form(W, v -> innerₕ(f, D₋ᵧ(v)))
    b = assemble(l)
    return (() -> assemble!(b, l)), () -> snap(b)
end

function kron_product(Ω)
    W = gridspace(Ω)
    a = form(W, W, mass_stiffness)
    K = kronecker_operator(a)
    x = [0.5 + 0.1 * sin(i) for i in 1:ndofs(W)]
    y = zeros(ndofs(W))
    return (() -> mul!(y, K, x)), () -> copy(y)
end

function explicit_rhs(Ω)
    W = gridspace(Ω)
    a = form(W, W, (u, v) -> inner₊(∇ₕ(u), ∇ₕ(v)))
    f = Rₕ(W, f_of_x)
    l = form(W, v -> innerₕ(f, v))
    rhs = semidiscretize_rhs(semidiscretize(a, l))
    u = [0.5 + 0.1 * sin(i) for i in 1:ndofs(W)]
    du = zeros(ndofs(W))
    return (() -> rhs(du, u, nothing, 0.0)), () -> copy(du)
end

const PATHS = Tuple{String, String, Function}[
    ("difference", "D₋ₓ!", stencil(:D₋ₓ!)),
    ("difference", "D₋ᵧ!", stencil(:D₋ᵧ!)),
    ("difference", "D₊ₓ!", stencil(:D₊ₓ!)),
    ("difference", "Dcₓ!", stencil(:Dcₓ!)),
    ("difference", "D̃ₓ!", stencil(:D̃ₓ!)),
    ("average", "Mₓ!", stencil(:Mₓ!)),
    ("average", "M₊ₓ!", stencil(:M₊ₓ!)),
    ("average", "Mcₓ!", stencil(:Mcₓ!)),
    ("calculus", "∇cₕ!", calculus(:∇cₕ!, grad_dest, scalar_source)),
    ("calculus", "Δₕ!", calculus(:Δₕ!, scalar_dest, scalar_source)),
    ("calculus", "divₕ!", calculus(:divₕ!, scalar_dest, field_source)),
    ("calculus", "divcₕ!", calculus(:divcₕ!, scalar_dest, field_source)),
    ("calculus", "diṽₕ!", calculus(:diṽₕ!, scalar_dest, field_source)),
    ("calculus", "curlₕ!", calculus(:curlₕ!, scalar_dest, field_source)),
    ("calculus", "curlcₕ!", calculus(:curlcₕ!, scalar_dest, field_source)),
    ("calculus", "εₕ!", calculus(:εₕ!, strain_dest, field_source)),
    ("broadcast", "v .= 2u + u*u", broadcast_fused),
    ("broadcast", "v .= u + w", broadcast_two),
    ("innerₕ", "assemble! innerₕ(f, v)", linear_form(:plain)),
    ("innerₕ", "assemble! innerₕ(f, v; markers)", linear_form(:markers)),
    ("innerₕ", "assemble! innerₕ(f, restrict_to(v))", linear_form(:restrict)),
    ("assemble!", "assemble! bilinear", bilinear_form(:plain)),
    ("assemble!", "assemble! bilinear, masked term", bilinear_form(:masked)),
    ("assemble!", "assemble! bilinear, dirichlet", bilinear_dirichlet),
    ("assemble!", "jacobian!", jacobian_path),
    ("matrix-free", "mul! plain", matrix_free_product(:plain)),
    ("matrix-free", "mul! masked term", matrix_free_product(:masked)),
    ("multigrid", "v_cycle!", multigrid(v_cycle!)),
    ("multigrid", "ldiv! multigrid", multigrid((x, P, b) -> ldiv!(x, P, b))),
    ("thin", "assemble! bilinear, n²/3 × 3", thin(bilinear_form(:plain))),
    ("thin", "assemble! innerₕ(f, D₋ᵧ(v)), n²/3 × 3", thin(linear_points)),
    ("sweep", "Rₕ!(composite, closure)", composite_R),
    ("sweep", "_sweep_for!(CartesianIndices)", axis_sweep),
    ("reduction", "_dot, vector weights", vector_dot(false)),
    ("reduction", "_dot_masked, vector weights", vector_dot(true)),
    ("reduction", "innerₕ(u, w)", reduction(:inner)),
    ("reduction", "innerₕ(u, w; markers)", reduction(:markers)),
    ("reduction", "normₕ(u)", reduction(:norm)),
    ("sweep", "Rₕ!(u, closure over array)", closure_sweep(:R)),
    ("sweep", "avgₕ!(u, closure over array)", closure_sweep(:avg)),
    ("kronecker", "mul! kronecker_operator", kron_product),
    ("semidiscrete", "explicit rhs(du, u)", explicit_rhs)
]

const ONLY = get(ENV, "S52_ONLY", "")
selected() = isempty(ONLY) ? PATHS : filter(p -> any(o -> o == p[2], split(ONLY, '|')), PATHS)

# --- measurement --------------------------------------------------------------------------- #

@noinline function warm_bytes(call::F) where {F}
    for _ in 1:3
        call()
    end
    b = Vector{Int}(undef, 11)
    for i in 1:11
        b[i] = @allocated call()
    end
    return b
end

relmax(a, b) = maximum(abs, a .- b) / max(maximum(abs, b), floatmin(Float64))

function task_check()
    println("CHECK\tpath\tmesh\tpolicy\tbitwise\trelerr\thash")
    for (_, name, setup) in selected(), n in SIZES
        call, res = setup(graded_mesh(CpuSerial(), n))
        call()
        ref = res()
        println("CHECK\t$name\t$n\tserial\ttrue\t0.0\t$(string(hash(ref); base = 16))")
        for (label, policy) in POLICIES[2:end]
            c, r = setup(graded_mesh(policy, n))
            c()
            got = r()
            println("CHECK\t$name\t$n\t$label\t$(got == ref)\t$(relmax(got, ref))\t$(string(hash(got); base = 16))")
        end
        flush(stdout)
    end
end

function task_bytes()
    println("BYTES\tpath\tmesh\tpolicy\tbytes\tspread")
    for (_, name, setup) in selected(), n in SIZES, (label, policy) in POLICIES
        call, _ = setup(graded_mesh(policy, n))
        b = warm_bytes(call)
        println("BYTES\t$name\t$n\t$label\t$(round(Int, median(b)))\t$(maximum(b) - minimum(b))")
        flush(stdout)
    end
end

function task_time()
    println("TIME\tpath\tmesh\tpolicy\tmin_us\tmedian_us\tsamples")
    for (_, name, setup) in selected(), n in SIZES, (label, policy) in POLICIES
        call, _ = setup(graded_mesh(policy, n))
        call()
        b = @benchmark $call() seconds = 0.4
        println("TIME\t$name\t$n\t$label\t$(minimum(b).time / 1e3)\t$(median(b).time / 1e3)\t$(length(b.times))")
        flush(stdout)
    end
end

cpu_s() = ccall(:clock, Clong, ()) / 1e6

# Each call followed by 1 ms of `Libc.systemsleep`, which parks the calling thread in the OS
# without running Julia tasks: the workers have time to stop spinning and sleep.
function task_wake()
    println("WAKE\tpath\tmesh\tpolicy\tmedian_us\tmin_us\tcpu_over_wall\tidle_cpu_ms")
    for (_, name, setup) in selected(), n in SIZES, (label, policy) in POLICIES
        call, _ = setup(graded_mesh(policy, n))
        for _ in 1:5
            call()
        end
        k = 200
        t = Vector{Float64}(undef, k)
        c0, w0 = cpu_s(), time_ns()
        for i in 1:k
            Libc.systemsleep(1.0e-3)
            s = time_ns()
            call()
            t[i] = (time_ns() - s) / 1e3
        end
        c1, w1 = cpu_s(), time_ns()
        # One second without calls after the last one: the CPU the team keeps using idle.
        Libc.systemsleep(1.0)
        c2 = cpu_s()
        println("WAKE\t$name\t$n\t$label\t$(median(t))\t$(minimum(t))\t" *
                "$((c1 - c0) / ((w1 - w0) / 1e9))\t$(1e3 * (c2 - c1))")
        flush(stdout)
    end
end


# Where a warm call's bytes go: one call under `Profile.Allocs` at sample rate 1, each
# allocation's type, size and first frame in Bramble's or the prototype's source.
function task_allocs()
    for (_, name, setup) in selected(), (label, policy) in POLICIES[2:end]
        call, _ = setup(graded_mesh(policy, SIZES[1]))
        for _ in 1:3
            call()
        end
        Profile.Allocs.clear()
        Profile.Allocs.@profile sample_rate = 1.0 call()
        for a in Profile.Allocs.fetch().allocs
            fr = findfirst(f -> occursin(r"Bramble|eval/", string(f.file)), a.stacktrace)
            where = fr === nothing ? "?" : "$(a.stacktrace[fr].func) $(basename(string(a.stacktrace[fr].file))):$(a.stacktrace[fr].line)"
            println("ALLOC\t$name\t$label\t$(a.type)\t$(a.size)\t$where")
        end
        flush(stdout)
    end
end

TASK == "allocs" ? task_allocs() : TASK == "check" ? task_check() : TASK == "bytes" ? task_bytes() :
TASK == "time" ? task_time() : TASK == "wake" ? task_wake() : error("unknown TASK $TASK")
