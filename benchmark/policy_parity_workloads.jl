# Three whole solve workloads under the four execution policies, with the idle-CPU and
# wake-up cost of each policy, timed in one process (#1395).
#
#     julia --project=test --threads=N benchmark/policy_parity_workloads.jl \
#         [--machine NAME] [--phase NAME] [--scale full|smoke] [--dir DIR]
#
# Use `--project=test`: it has ThreadTeams, Polyester, ForwardDiff and the OrdinaryDiffEq
# solvers, and `benchmark/Project.toml` has no ThreadTeams. The gradient workload is a row
# of `policy_parity_ad.jl`, with Enzyme.
#
# The workloads are those of `docs/notes/threadteams_policy.md`, on graded meshes (the
# table's `graded_mesh`), each as one call of a fixed amount of work, so that a row compares
# policies on the same operations:
#
#   implicit  backward Euler for u_t = div(κ ∇u) + f, κ = 1 + |x|², `STEPS` steps of two
#             alternating sizes. Each step refills the coefficient, reassembles
#             `M + Δt K`, refactors it (`refactor!`, the symbolic part is reused), forms the
#             right-hand side with a mass product and solves.
#   newton    -Δu + α(u) u = g with α(u) = 3 + 1 / (1 + u²) and homogeneous Dirichlet
#             conditions, `STEPS` Newton steps from u = 0 (a fixed count, not a tolerance).
#             Each step refills α(u), assembles the residual matrix, takes the residual,
#             `jacobian!` and a refactored sparse direct solve.
#   explicit  u_t = div(c(u) ∇u) + 1, c = 1 + u², refilled from u at every stage by the
#             `update_coefficients!` hook, through `semidiscretize_rhs` and Tsit5 at a fixed
#             step, `STEPS` steps.
#
# Row keys follow `policy_parity_paths.jl`: `runs_us` (the time of one call, a minimum over
# samples, per run), `order`, `ratios`, `bytes` (one warm call), `eq_serial` and
# `eq_threaded`. `team_regions` is -1: the regions of a whole workload are not counted.
# The sizes of each workload and scale are in `SIZES`.
#
# `[idle]` holds, per policy, `cpu_ms_per_s_idle` (the process CPU time over one second of
# `sleep`, right after a warm call of the smallest explicit workload, read through libc's
# `clock`, which both Linux and macOS have) and `wake_us` (the first call after that
# second). `warm_us` is the same call, warm. Both are the median over the runs of the scale.
#
# Does nothing on `include`: only a run as a script reads the command line.

isdefined(Main, :PolicyParityCommon) ||
    Base.include(Main, joinpath(@__DIR__, "policy_parity_common.jl"))

module PolicyParityWorkloads

using Bramble
using Bramble: CpuSerial, CpuThreaded, CpuPolyester, CpuThreadTeams, hₘᵢₙ, jacobian!,
               jacobian_form, jacobian_prototype, ode_problem, refactor!, semidiscretize_rhs,
               sparse_factorize
using LinearAlgebra: ldiv!, mul!
using OrdinaryDiffEqTsit5: Tsit5
using Polyester: Polyester
using SciMLBase: SciMLBase, solve
using SparseArrays: SparseMatrixCSC
using Statistics: median
using ThreadTeams: ThreadTeams
using ForwardDiff: ForwardDiff
using Main.PolicyParityCommon

export run, WORKLOADS, SIZES

const SCRIPT = "policy_parity_workloads"

# Steps of one call: whole workloads are long, so a few steps make one call.
const STEPS = 4

const WORKLOADS = ("implicit", "newton", "explicit")

# One small and one large mesh per workload and dimension. The direct solves bound the large
# 3D meshes (fill-in); `:smoke` only checks the structure.
const SIZES = Dict(
    :full => Dict(
        "implicit" => Dict(2 => [(65, 65), (257, 257)], 3 => [(17, 17, 17), (33, 33, 33)]),
        "newton" => Dict(2 => [(65, 65), (257, 257)], 3 => [(17, 17, 17), (33, 33, 33)]),
        "explicit" => Dict(2 => [(33, 33), (129, 129)], 3 => [(13, 13, 13), (25, 25, 25)])),
    :smoke => Dict(
        "implicit" => Dict(2 => [(11, 9), (17, 13)], 3 => [(7, 6, 5), (9, 8, 7)]),
        "newton" => Dict(2 => [(11, 9), (17, 13)], 3 => [(7, 6, 5), (9, 8, 7)]),
        "explicit" => Dict(2 => [(11, 9), (17, 13)], 3 => [(7, 6, 5), (9, 8, 7)])))

# ---------------------------------------------------------------------------------------
# Meshes

# The unit box of `n` points per axis, moved by `change_points!` to `t^(1 + d/4)` along axis
# `d` (the graded mesh of `test/zero_allocation_cases.jl`), on the policy's backend.
function graded_mesh(policy, n::NTuple{D, Int}) where {D}
    Ωd = domain(reduce(×, ntuple(_ -> interval(0.0, 1.0), D)))
    Ω = mesh(Ωd, n, ntuple(_ -> false, D); backend = backend(policy = policy))
    Bramble.change_points!(Ω, ntuple(d -> range(0.0, 1.0; length = n[d]) .^ (1 + 0.25d), D))
    return Ω
end

# Named functions of a point: a closure over a local would be a new type per call.
kappa(x) = 1 + sum(abs2, x)
load(x) = 1 + x[1] * x[2]
bump(x) = prod(sinpi, x)
alpha(s) = 3 + 1 / (1 + s^2)
zero_data(x) = 0.0

# ---------------------------------------------------------------------------------------
# implicit

struct Implicit{W, A, M, V, F, S}
    space::W
    form::A
    matrix::M
    mass::M
    kd::V
    kappa::V
    fact::F
    f::Vector{Float64}
    u0::Vector{Float64}
    u::Vector{Float64}
    rhs::Vector{Float64}
    dts::Vector{Float64}
    steps::S
end

function implicit_workload(policy, n)
    W = gridspace(graded_mesh(policy, n))
    κ = Rₕ(W, kappa)
    kd = element(W, 0.0)
    a = form(W, W, (u, v) -> innerₕ(u, v) + inner₊(kd * ∇ₕ(u), ∇ₕ(v)))
    kd .= 0.01 .* κ
    A = assemble(a)
    M = assemble(form(W, W, innerₕ))
    dts = [0.01, 0.015]
    fv = assemble(form(W, v -> innerₕ(Rₕ(W, load), v)))
    u0 = collect(parent(Rₕ(W, bump)))
    return Implicit(W, a, A, M, kd, κ, sparse_factorize(A), collect(fv), u0, copy(u0),
        zeros(ndofs(W)), dts, STEPS)
end

function (w::Implicit)()
    copyto!(w.u, w.u0)
    for k in 1:(w.steps)
        dt = w.dts[mod1(k, length(w.dts))]
        w.kd .= dt .* w.kappa
        assemble!(w.matrix, w.form)
        refactor!(w.fact, w.matrix)
        mul!(w.rhs, w.mass, w.u)
        w.rhs .+= dt .* w.f
        ldiv!(w.u, w.fact, w.rhs)
    end
    return w.u
end

# ---------------------------------------------------------------------------------------
# newton

struct Newton{W, A, J, V, M, F}
    space::W
    form::A
    jform::J
    matrix::M
    jac::M
    c::V
    fact::F
    load::Vector{Float64}
    u::Vector{Float64}
    du::Vector{Float64}
    r::Vector{Float64}
    steps::Int
end

function newton_workload(policy, n)
    W = gridspace(graded_mesh(policy, n))
    c = element(W, 0.0)
    a = form(W, W, (U, V) -> inner₊(∇ₕ(U), ∇ₕ(V)) + innerₕ(c * U, V))
    jf = jacobian_form(a, c => (U -> U, alpha); dirichlet = :boundary)
    gₕ = Rₕ(W, load)
    A = assemble(a; dirichlet = :boundary)
    J = jacobian_prototype(jf)
    N = ndofs(W)
    jacobian!(J, jf, zeros(N))
    F = collect(assemble(form(W, v -> innerₕ(gₕ, v)); dirichlet = :boundary => zero_data))
    return Newton(W, a, jf, A, J, c, sparse_factorize(J; sym = :unsymmetric), F,
        zeros(N), zeros(N), zeros(N), STEPS)
end

function (w::Newton)()
    fill!(w.u, 0.0)
    for _ in 1:(w.steps)
        w.c .= alpha.(w.u)
        assemble!(w.matrix, w.form; dirichlet = :boundary)
        mul!(w.r, w.matrix, w.u)
        w.r .-= w.load
        jacobian!(w.jac, w.jform, w.u)
        refactor!(w.fact, w.jac)
        ldiv!(w.du, w.fact, w.r)
        w.u .-= w.du
    end
    return w.u
end

# ---------------------------------------------------------------------------------------
# explicit

struct Explicit{P, R, V}
    prob::P
    rhs::R
    c::V
    dt::Float64
end

# `c` is refilled from the state at every stage by the hook, the coefficient refill of the
# semidiscrete right-hand side; `dt` keeps Tsit5 inside its stability region on the finest
# cell of the graded mesh.
function explicit_workload(policy, n::NTuple{D, Int}) where {D}
    W = gridspace(graded_mesh(policy, n))
    uₕ = Rₕ(W, bump)
    c = element(W, 1.0)
    a = form(W, W, (u, v) -> inner₊(c * ∇ₕ(u), ∇ₕ(v)))
    l = form(W, v -> innerₕ(Rₕ(W, one_of_x), v))
    sd = semidiscretize(a, l; state = uₕ,
        (update_coefficients!) = t -> (c .= 1 .+ parent(uₕ) .^ 2))
    rhs = semidiscretize_rhs(sd)
    h = hₘᵢₙ(W.mesh)
    dt = 0.2 * h^2 / D
    prob = ode_problem(rhs, uₕ, (0.0, STEPS * dt))
    return Explicit(prob, rhs, c, dt)
end
one_of_x(x) = 1.0

function (w::Explicit)()
    sol = solve(w.prob, Tsit5(); adaptive = false, dt = w.dt, save_everystep = false)
    return sol.u[end]
end

# ---------------------------------------------------------------------------------------
# Rows

const BUILDERS = Dict("implicit" => implicit_workload, "newton" => newton_workload,
    "explicit" => explicit_workload)

const ALL_POLICIES = (CpuSerial(), CpuThreaded(), CpuPolyester(), CpuThreadTeams())

# The result of one call as a plain vector: the call writes into its own buffers.
_state(x::AbstractVector) = collect(x)

# 0 bitwise, 1 approximately, 2 different: the direct solves of the four policies sum in the
# same order, the explicit stage may not.
function _level(a, b)
    size(a) == size(b) || return 2
    isequal(a, b) && return 0
    return isapprox(a, b; rtol = 1.0e-10, atol = 1.0e-12) ? 1 : 2
end
_label(l) = l == 0 ? "bitwise" : l == 1 ? "approx" : "differs"

function measure_row(name::AbstractString, n::Tuple, params)
    D = length(n)
    calls = map(p -> Call((BUILDERS[name](p, n),)), ALL_POLICIES)
    states = map(c -> _state(c()), calls)
    GC.gc()
    bytes = map(bytes_of, calls)
    times, order = paired_times(calls; params.runs, params.budget, params.samples)
    names = POLICY_NAMES
    return Dict{String, Any}(
        "case" => name,
        "family" => "workload",
        "dim" => D,
        "size" => collect(n),
        "steps" => STEPS,
        "runs_us" => Dict(names[p] => [t[p] for t in times] for p in 1:4),
        "order" => [[names[p] for p in o] for o in order],
        "ratios" => Dict(
            "team_over_threaded" => ratios(times, 4, 2),
            "team_over_polyester" => ratios(times, 4, 3),
            "team_over_serial" => ratios(times, 4, 1)),
        "bytes" => Dict(names[p] => bytes[p] for p in 1:4),
        "eq_serial" => Dict(names[p] => _label(_level(states[1], states[p])) for p in 2:4),
        "eq_threaded" => _label(_level(states[2], states[4])),
        "team_regions" => -1)
end

# ---------------------------------------------------------------------------------------
# Idle CPU and wake-up

# CPU time of the whole process in seconds, from libc's `clock`: POSIX gives it in units of
# 1/10^6 s, on Linux and on macOS alike.
cpu_seconds() = Float64(ccall(:clock, Clong, ())) / 1.0e6

# One policy's idle figures: warm calls, one second of sleep with the CPU time read before and
# after, then the first call after that second, and the same call warm.
function idle_once(call)
    call()
    call()
    c0 = cpu_seconds()
    t0 = time_ns()
    sleep(1.0)
    wall = (time_ns() - t0) / 1.0e9
    cpu = cpu_seconds() - c0
    t1 = time_ns()
    call()
    wake = (time_ns() - t1) / 1.0e3
    return 1000 * cpu / wall, wake
end

function measure_idle(params, scale::Symbol)
    n = first(SIZES[scale]["explicit"][2])
    calls = map(p -> Call((explicit_workload(p, n),)), ALL_POLICIES)
    foreach(c -> c(), calls)
    P = length(calls)
    cpu = [Float64[] for _ in 1:P]
    wake = [Float64[] for _ in 1:P]
    for k in 1:(params.runs)
        for j in 0:(P - 1)
            p = mod1(k + j, P)
            c, w = idle_once(calls[p])
            push!(cpu[p], c)
            push!(wake[p], w)
        end
    end
    warm = map(c -> time_us(c; budget = params.budget, samples = params.samples), calls)
    return Dict{String, Any}(
        "case" => "explicit",
        "size" => collect(n),
        [POLICY_NAMES[p] => Dict{String, Any}(
             "cpu_ms_per_s_idle" => median(cpu[p]), "wake_us" => median(wake[p]),
             "warm_us" => warm[p], "cpu_ms_runs" => cpu[p], "wake_us_runs" => wake[p])
         for p in 1:P]...)
end

# ---------------------------------------------------------------------------------------
# The run

default_dir() = joinpath(dirname(@__DIR__), "benchmark", "results")

_first_line(err) = first(split(sprint(showerror, err), '\n'))

"""
    run(; scale = :full, phase = "run", machine = nothing, dir, workloads = WORKLOADS) -> path

Time the workloads of `workloads` and the idle cost, and write
`policy_parity_workloads_<machine>-<os>_<n>t_<phase>.toml` into `dir`, returning its path.
A row that cannot be built or run goes to `[omitted]` with its reason.
"""
function run(; scale::Symbol = :full, phase::AbstractString = "run",
        machine::Union{Nothing, AbstractString} = nothing,
        dir::AbstractString = default_dir(), workloads = WORKLOADS)
    params = scale_params(scale)
    load1 = Sys.loadavg()[1]
    todo = [(w, n) for w in workloads for D in (2, 3) for n in SIZES[scale][w][D]]
    rows = Dict{String, Any}[]
    omitted = Dict{String, Any}()
    for (k, (w, n)) in enumerate(todo)
        try
            row = measure_row(w, n, params)
            push!(rows, row)
            r = row["ratios"]["team_over_threaded"]
            println(stderr, "[$k/$(length(todo))] $w $n team/T ",
                round(sort(r)[cld(length(r), 2)]; digits = 3))
        catch err
            err isa InterruptException && rethrow()
            reason = "$n: $(_first_line(err))"
            key = "$w $(length(n))D"
            omitted[key] = haskey(omitted, key) ? omitted[key] * "; " * reason : reason
            println(stderr, "[$k/$(length(todo))] $w $n OMITTED: ", reason)
        end
    end
    idle = measure_idle(params, scale)
    m = meta(; script = SCRIPT, phase, scale, load1_start = load1, machine)
    data = Dict{String, Any}("meta" => m, "rows" => rows, "idle" => idle)
    isempty(omitted) || (data["omitted"] = omitted)
    return write_toml(output_path(SCRIPT, m; dir), data)
end

# ---------------------------------------------------------------------------------------
# The script

function main(args)
    a = parse_args(args)
    path = run(; scale = Symbol(get(a, "scale", "full")), phase = get(a, "phase", "run"),
        machine = get(a, "machine", nothing), dir = get(a, "dir", default_dir()))
    println(path)
    return path
end

end # module

if abspath(PROGRAM_FILE) == @__FILE__
    PolicyParityWorkloads.main(ARGS)
end
