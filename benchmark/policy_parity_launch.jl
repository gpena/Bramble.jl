# What one threaded region costs under each policy, apart from the work in it (#1549,
# #1550, #1546).
#
#     julia --project=test --threads=N -O2 benchmark/policy_parity_launch.jl \
#         [--machine NAME] [--phase NAME] [--scale full|smoke] [--dir DIR]
#
# Use `--project=test`: it has Polyester and ThreadTeams. One process times the three
# threaded policies, as `policy_parity_paths.jl` does, through `PolicyParityCommon.paired_times`
# (runs rotated over the policies, a pause before each, the minimum over samples per run).
# A region is what the policy's own engines run, one band per thread:
#
#   - CpuThreaded: `Bramble._static_or_serial(_static_bands!, _serial_bands!, body, nbands)`;
#   - CpuPolyester: `Polyester.@batch` over the bands;
#   - CpuThreadTeams: `Bramble._team_chunks!`, the hook the team's engines go through.
#
# The body of a band is `body(nbands, b)`. Rows:
#
#   - `empty region`: the body does nothing, so the time is launch plus join.
#   - `small stencil band`: the body is a three-point difference over 2048 points of its own
#     slab (`body_us` is one band run serially: a few hundred nanoseconds).
#   - `100 regions back to back`: the small band in 100 regions in a row, the pattern of the
#     levels of an ILU solve (`regions` is 100; divide the time by it for one region).
#   - `first region after 1 ms idle`: a region 1 ms after the last one, with ThreadTeams'
#     default spin time (`team_spin_s` in `[meta]`).
#   - `first region after 1 ms idle in parallel_phase`: the same with the whole row inside
#     `ThreadTeams.parallel_phase`. The phase changes what the team's idle workers do; the
#     other policies run in it too, as `paired_times` times all three in one call.
#
# The idle is a busy wait on the calling thread, not a `sleep`: a sleep's jitter is larger
# than the figure. The time of the wait alone (`idle_us`, timed the same way) is taken off
# every run, so `runs_us` of an idle row is the region only.
#
# The file has the row shape of `policy_parity_paths.jl` (`runs_us`, `order`, `ratios`,
# `bytes`, `team_regions`) for the three threaded policies, so `policy_parity_report.jl`
# renders it. No threshold is set here. Needs two threads: at one, no region launches.
# `--scale smoke` checks the structure and never gives a figure; a timing run needs `-O2`
# or higher.
#
# Does nothing on `include`: only a run as a script reads the command line.

isdefined(Main, :PolicyParityCommon) ||
    Base.include(Main, joinpath(@__DIR__, "policy_parity_common.jl"))

module PolicyParityLaunch

using Bramble: Bramble
using Polyester: Polyester
using ThreadTeams: ThreadTeams
using Main.PolicyParityCommon

const SCRIPT = "policy_parity_launch"
const ROOT = dirname(@__DIR__)

# The policies timed, in the order of `paired_times`' thunks.
const POLICIES = POLICY_NAMES[2:4]
const SLAB = 2048
const LEVELS = 100
const IDLE_NS = 1_000_000

# ---------------------------------------------------------------------------------------
# Band bodies

struct EmptyBody end
(::EmptyBody)(nbands::Int, b::Int) = nothing

# A three-point difference over band `b`'s own slab of `u`, written to `v`.
struct StencilBody{V <: AbstractVector{Float64}}
    u::V
    v::V
end
function (s::StencilBody)(nbands::Int, b::Int)
    u, v = s.u, s.v
    @inbounds @simd for i in ((b - 1) * SLAB + 2):(b * SLAB - 1)
        v[i] = u[i - 1] - 2 * u[i] + u[i + 1]
    end
    return nothing
end

# ---------------------------------------------------------------------------------------
# Runners: one region of `nbands` bands of `body`

function run_threaded!(body, nbands::Int)
    Bramble._static_or_serial(
        Bramble._static_bands!, Bramble._serial_bands!, body, nbands)
end

function run_batch!(body, nbands::Int)
    Polyester.@batch for b in 1:nbands
        body(nbands, b)
    end
    return nothing
end

struct TeamBand{B}
    body::B
    nbands::Int
end
(t::TeamBand)(b::Int) = t.body(t.nbands, b)
run_team!(body, nbands::Int) = Bramble._team_chunks!(TeamBand(body, nbands), nbands)

const RUNNERS = (run_threaded!, run_batch!, run_team!)

# ---------------------------------------------------------------------------------------
# Thunks: what `paired_times` calls. The types are concrete, so the call is the measurement.

struct Regions{R, B}
    run::R
    body::B
    nbands::Int
    count::Int
end
function (r::Regions)()
    for _ in 1:(r.count)
        r.run(r.body, r.nbands)
    end
    return nothing
end

# Busy wait of `ns` nanoseconds.
@inline function spin(ns::Int)
    t0 = time_ns()
    while time_ns() - t0 < ns
    end
    return nothing
end

struct AfterIdle{R <: Regions}
    region::R
end
function (a::AfterIdle)()
    spin(IDLE_NS)
    a.region()
    return nothing
end

struct IdleOnly end
(::IdleOnly)() = spin(IDLE_NS)

# ---------------------------------------------------------------------------------------
# One row

# The three thunks of a row: a region (or `count` of them) under each policy.
regions(body, nbands, count) = map(run -> Regions(run, body, nbands, count), RUNNERS)

function measure_row(name::AbstractString, thunks::Tuple, params; regions::Int, body_us::Real,
        idle_us::Real = 0.0)
    GC.gc()
    bytes = map(bytes_of, thunks)
    times, order = paired_times(thunks; params.runs, params.budget, params.samples)
    runs = [[t[p] - idle_us for t in times] for p in 1:3]
    return Dict{String, Any}(
        "case" => name,
        "family" => "launch",
        "dim" => 0,
        "size" => [Threads.nthreads()],
        "runs_us" => Dict(POLICIES[p] => runs[p] for p in 1:3),
        "order" => [[POLICIES[p] for p in o] for o in order],
        "ratios" => Dict(
            "team_over_threaded" => [runs[3][k] / runs[1][k] for k in eachindex(times)],
            "team_over_polyester" => [runs[3][k] / runs[2][k] for k in eachindex(times)]),
        "bytes" => Dict(POLICIES[p] => bytes[p] for p in 1:3),
        "team_regions" => regions,
        "regions" => regions,
        "body_us" => Float64(body_us),
        "idle_us" => Float64(idle_us))
end

default_dir() = joinpath(ROOT, "benchmark", "results")

"""
    run(; scale = :full, phase = "run", machine = nothing, dir) -> path

Time the launch and join of one region under `CpuThreaded`, `CpuPolyester` and
`CpuThreadTeams` and write `policy_parity_launch_<machine>-<os>_<n>t_<phase>.toml` into
`dir`, returning its path. Outside `:smoke` it throws below `-O2` or at one thread.
"""
function run(; scale::Symbol = :full, phase::AbstractString = "run",
        machine::Union{Nothing, AbstractString} = nothing, dir::AbstractString = default_dir())
    params = scale_params(scale)
    nbands = Threads.nthreads()
    if scale !== :smoke
        Base.JLOptions().opt_level >= 2 || throw(ArgumentError(
            "timings below -O2 are not figures: got -O$(Base.JLOptions().opt_level) (use scale = :smoke)"))
        nbands >= 2 || throw(ArgumentError("a region needs 2 threads or more, got $nbands"))
    end
    load1 = Sys.loadavg()[1]

    u = [sin(0.01 * i) for i in 1:(nbands * SLAB)]
    stencil = StencilBody(u, zero(u))
    body_us = time_us(() -> stencil(nbands, 1); params.budget, params.samples)
    idle_us = time_us(IdleOnly(); params.budget, params.samples)
    idle_row(name, thunks) = measure_row(name, thunks, params; regions = 1, body_us, idle_us)

    rows = Dict{String, Any}[]
    push!(rows, measure_row("empty region", regions(EmptyBody(), nbands, 1), params;
        regions = 1, body_us = 0.0))
    push!(rows, measure_row("small stencil band", regions(stencil, nbands, 1), params;
        regions = 1, body_us))
    push!(rows, measure_row("100 regions back to back", regions(stencil, nbands, LEVELS), params;
        regions = LEVELS, body_us))
    idle = map(AfterIdle, regions(stencil, nbands, 1))
    push!(rows, idle_row("first region after 1 ms idle", idle))
    ThreadTeams.parallel_phase() do
        push!(rows, idle_row("first region after 1 ms idle in parallel_phase", idle))
    end

    m = meta(; script = SCRIPT, phase, scale, load1_start = load1, machine)
    m["team_spin_s"] = ThreadTeams.spin_time()
    m["team_workers"] = ThreadTeams.nworkers()
    m["opt_level"] = Base.JLOptions().opt_level
    return write_toml(output_path(SCRIPT, m; dir), Dict{String, Any}("meta" => m, "rows" => rows))
end

function main(args)
    a = parse_args(args)
    path = run(; scale = Symbol(get(a, "scale", "full")), phase = get(a, "phase", "run"),
        machine = get(a, "machine", nothing), dir = get(a, "dir", default_dir()))
    println(path)
    return path
end

end # module

if abspath(PROGRAM_FILE) == @__FILE__
    PolicyParityLaunch.main(ARGS)
end
