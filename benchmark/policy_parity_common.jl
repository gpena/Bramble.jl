# The pieces every policy-parity harness shares (#1395): the run's metadata, the output file
# name, the paired timing of four policies in one process, the warm byte count and the
# command-line parser. `policy_parity_paths.jl` is the first user.
#
# Portable by construction: nothing here runs an external tool for the machine's state, so
# the same file gives the same keys on Linux and on macOS. `gethostname()`, `Sys` and
# `Sys.loadavg()` give the machine, the CPU and the load; the CPU governor is read from its
# file only where the file exists (Linux), else "n/a"; `JULIA_EXCLUSIVE` comes from `ENV`
# (Linux pins the threads with it, macOS ignores it). The commit is the one `git` call, and
# it falls back to "unknown".
#
# Timing protocol (the plan's WHY): per policy, two warm calls, then the minimum over at
# least `samples` batches and `budget` seconds; `runs` runs per cell; run k starts the
# policy rotation at policy k, with a pause before every policy so that Polyester's spin
# (about 47 ms) has ended. Every ratio is taken between the policies of one run.
module PolicyParityCommon

using TOML: TOML

export POLICY_NAMES, Call, bytes_of, time_us, paired_times, ratios, scale_params, meta,
       output_path, write_toml, parse_args, os_name, machine_name

# The four policies, in the order every table of this harness keeps.
const POLICY_NAMES = ("CpuSerial", "CpuThreaded", "CpuPolyester", "CpuThreadTeams")

# A case's `(f, args...)` as one callable of no arguments. The tuple's type is concrete, so
# the call is the whole measurement and `@allocated` sees only what `f` allocates.
struct Call{T <: Tuple}
    args::T
end
(c::Call)() = first(c.args)(Base.tail(c.args)...)

# ---------------------------------------------------------------------------------------
# Bytes and time

"""
    bytes_of(f) -> Int

The bytes one warm call of `f()` allocates: two calls first, then `@allocated`, all behind
this function's barrier so that `f`'s type is concrete (`bramble-verification` §1).
"""
function bytes_of(f::F) where {F}
    f()
    f()
    return @allocated f()
end

# Seconds per call of `f`, averaged over `reps` back-to-back calls.
function _batch_ns(f::F, reps::Int) where {F}
    t0 = time_ns()
    for _ in 1:reps
        f()
    end
    return (time_ns() - t0) / reps
end

"""
    time_us(f; budget, samples) -> Float64

The minimum, in microseconds, over at least `samples` timed batches of `f()` and at least
`budget` seconds, after two warm calls. A call shorter than 20 us runs in batches of up to
1000 so that the clock's own cost stays out of the figure.
"""
function time_us(f::F; budget::Real, samples::Integer) where {F}
    f()
    f()
    t1 = max(_batch_ns(f, 1), 1.0)
    reps = clamp(ceil(Int, 2.0e4 / t1), 1, 1000)
    best = Inf
    n = 0
    t0 = time_ns()
    budget_ns = 1.0e9 * budget
    while n < samples || time_ns() - t0 < budget_ns
        best = min(best, _batch_ns(f, reps))
        n += 1
    end
    return best / 1000
end

"""
    paired_times(thunks; runs, budget, samples, pause = 0.1) -> (times, order)

Time every callable of `thunks` (one per policy, in `POLICY_NAMES` order) `runs` times.
`times[k][p]` is policy `p`'s time in run `k`, in microseconds; run `k` visits the policies
in the order `order[k]` (policy indices), starting at policy `k` and wrapping round. A
`sleep(pause)` precedes every policy.
"""
function paired_times(thunks::Tuple; runs::Integer, budget::Real, samples::Integer,
        pause::Real = 0.1)
    P = length(thunks)
    times = [zeros(P) for _ in 1:runs]
    order = [[mod1(k + j, P) for j in 0:(P - 1)] for k in 1:runs]
    for k in 1:runs, p in order[k]

        sleep(pause)
        times[k][p] = time_us(thunks[p]; budget, samples)
    end
    return times, order
end

"""
    ratios(times, a, b) -> Vector{Float64}

`times[k][a] / times[k][b]` for every run `k`: the paired ratio of policy `a` over policy `b`.
"""
ratios(times, a::Integer, b::Integer) = [t[a] / t[b] for t in times]

"""
    scale_params(scale) -> NamedTuple

The protocol of a scale: `:full` is 5 runs of at least 5 samples and 0.3 s per policy;
`:smoke` is 3 runs and 0.02 s, for a structural check, never for a figure.
"""
function scale_params(scale::Symbol)
    scale === :full && return (; runs = 5, budget = 0.3, samples = 5)
    scale === :smoke && return (; runs = 3, budget = 0.02, samples = 5)
    throw(ArgumentError("scale must be :full or :smoke, got :$scale"))
end

# ---------------------------------------------------------------------------------------
# Metadata and output

os_name() = Sys.islinux() ? "linux" : Sys.isapple() ? "macos" : "other"

"""
    machine_name(override = nothing) -> String

The host name, lowercased and cut at its first dot, or `override` when given.
"""
function machine_name(override::Union{Nothing, AbstractString} = nothing)
    override === nothing || return String(override)
    return lowercase(String(first(split(gethostname(), '.'))))
end

function _commit()
    try
        dir = @__DIR__
        sha = strip(read(pipeline(Cmd(`git rev-parse --short HEAD`; dir); stderr = devnull), String))
        isempty(sha) && return "unknown"
        dirty = !isempty(strip(read(
            pipeline(Cmd(`git status --porcelain`; dir); stderr = devnull), String)))
        return dirty ? sha * "-dirty" : sha
    catch
        return "unknown"
    end
end

# The governor file exists on Linux only; elsewhere, or when the kernel has no frequency
# scaling, the answer is "n/a".
function _governor()
    path = "/sys/devices/system/cpu/cpu0/cpufreq/scaling_governor"
    return isfile(path) ? strip(read(path, String)) : "n/a"
end

"""
    meta(; script, phase, machine = nothing, scale, load1_start) -> Dict

The `[meta]` table of a result file. `load1_start` is the 1-minute load average taken
before the run; `load1_end` is taken here, so call this when the run is done.
"""
function meta(; script::AbstractString, phase::AbstractString, scale::Symbol,
        load1_start::Real, machine::Union{Nothing, AbstractString} = nothing)
    return Dict{String, Any}(
        "script" => String(script),
        "machine" => machine_name(machine),
        "os" => os_name(),
        "arch" => string(Sys.ARCH),
        "cpu" => string(Sys.cpu_info()[1].model),
        "julia" => string(VERSION),
        "threads" => Threads.nthreads(),
        "commit" => _commit(),
        "date" => Libc.strftime("%Y-%m-%dT%H:%M:%S", time()),
        "phase" => String(phase),
        "scale" => String(scale),
        "load1_start" => Float64(load1_start),
        "load1_end" => Sys.loadavg()[1],
        "julia_exclusive" => get(ENV, "JULIA_EXCLUSIVE", ""),
        "governor" => _governor()
    )
end

"""
    output_path(script, meta; dir) -> String

`<dir>/<script>_<machine>-<os>_<n>t_<phase>.toml`: the machine and the OS are in the name,
so a run on another machine never overwrites this one.
"""
function output_path(script::AbstractString, m::AbstractDict; dir::AbstractString)
    name = string(script, "_", m["machine"], "-", m["os"], "_", m["threads"], "t_", m["phase"],
        ".toml")
    return joinpath(dir, name)
end

"""
    write_toml(path, data) -> path

Write `data` through the TOML standard library, creating the directory.
"""
function write_toml(path::AbstractString, data::AbstractDict)
    mkpath(dirname(abspath(path)))
    open(path, "w") do io
        TOML.print(io, data; sorted = true)
    end
    return path
end

"""
    parse_args(args) -> Dict{String, String}

`--key value` pairs of a command line, as `key => value`. A flag with no value is `"true"`.
"""
function parse_args(args)
    out = Dict{String, String}()
    i = 1
    while i <= length(args)
        a = args[i]
        startswith(a, "--") || throw(ArgumentError("expected --key, got $a"))
        key = a[3:end]
        if i < length(args) && !startswith(args[i + 1], "--")
            out[key] = args[i + 1]
            i += 2
        else
            out[key] = "true"
            i += 1
        end
    end
    return out
end

end # module
