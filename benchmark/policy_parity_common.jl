# The pieces every policy-parity harness shares (#1395): the run's metadata, the output file
# name and folder, the paired timing of four policies in one process and the row entries made
# from it, the warm byte count, the comparison of results, the Enzyme environment and the
# command-line parser. It loads the standard library only, as the load and report scripts run
# without packages.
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

using SparseArrays: SparseMatrixCSC, nonzeros, rowvals
using TOML: TOML

export POLICY_NAMES, Call, bytes_of, time_us, paired_times, ratios, scale_params, meta,
       output_path, write_toml, parse_args, os_name, machine_name, default_dir, median,
       by_policy, timing_entries, push_enzyme_env!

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
    by_policy(names, values) -> Dict

`names[p] => values[p]`, the policy-keyed table of a row.
"""
by_policy(names, values) = Dict(names[p] => values[p] for p in eachindex(names))

"""
    timing_entries(names, times, order; idle_us = 0.0) -> Dict{String, Any}

The `runs_us`, `order` and `ratios` entries of a row, from what `paired_times` returned for
the policies `names`, with `idle_us` taken off every run first. `ratios` is CpuThreadTeams
over each other policy, run by run, and is absent when the team is not among `names`.
"""
function timing_entries(names, times, order; idle_us::Real = 0.0)
    runs = [t .- idle_us for t in times]
    d = Dict{String, Any}(
        "runs_us" => by_policy(names, [[t[p] for t in runs] for p in eachindex(names)]),
        "order" => [[names[p] for p in o] for o in order])
    team = findfirst(==("CpuThreadTeams"), names)
    team === nothing || (d["ratios"] = Dict(
        "team_over_" * lowercase(names[p][4:end]) => ratios(runs, team, p)
    for p in eachindex(names) if p != team))
    return d
end

# The middle value, or the mean of the two middle ones; NaN of no values.
function median(v)
    s = sort!(collect(Float64, v))
    n = length(s)
    n == 0 && return NaN
    return isodd(n) ? s[(n + 1) ÷ 2] : (s[n ÷ 2] + s[n ÷ 2 + 1]) / 2
end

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
# How two results compare

# 0 bitwise, 1 approximately (to `rtol` and `atol`), 2 different. `isequal` is `==` that also
# tells the sign of a zero and treats a NaN as itself, which is what bitwise means for a
# float result.
function _level(a, b; rtol::Real, atol::Real = 0.0)
    a isa Tuple && return b isa Tuple && length(a) == length(b) ?
                          maximum(_level.(a, b; rtol, atol); init = 0) : 2
    a === nothing && return b === nothing ? 0 : 2
    (a isa Number || a isa AbstractArray) && (b isa Number || b isa AbstractArray) || return 2
    size(a) == size(b) || return 2
    isequal(a, b) && return 0
    return isapprox(a, b; rtol, atol) ? 1 : 2
end

# `isapprox` on two sparse matrices takes minutes at 3D sizes: compare the pattern, then the
# stored values.
function _level(a::SparseMatrixCSC, b::SparseMatrixCSC; rtol::Real, atol::Real = 0.0)
    size(a) == size(b) && a.colptr == b.colptr && rowvals(a) == rowvals(b) || return 2
    return _level(nonzeros(a), nonzeros(b); rtol, atol)
end

_label(l) = l == 0 ? "bitwise" : l == 1 ? "approx" : "differs"

"""
    _first_line(err; cap = nothing, join_colon = false) -> AbstractString

The first line of `err`'s message. With `cap`, it is the first line that is not blank,
stripped, without unprintable characters and cut at `cap` characters, and an error that
prints nothing or cannot be printed is named by its type. `join_colon`, which needs `cap`,
adds the next line to one that ends in a colon, where Mooncake names the cause.
"""
function _first_line(err; cap::Union{Nothing, Integer} = nothing, join_colon::Bool = false)
    cap === nothing && return first(split(sprint(showerror, err), '\n'))
    text = try
        sprint(showerror, err)
    catch
        return "$(typeof(err)) (its message could not be printed)"
    end
    lines = filter(!isempty, strip.(split(text, '\n')))
    if isempty(lines)
        # With `join_colon` the type's name is not cut.
        join_colon && return string(typeof(err))
        return first(filter(isprint, string(typeof(err))), cap)
    end
    joins = join_colon && endswith(lines[1], ":") && length(lines) > 1
    return first(filter(isprint, joins ? lines[1] * " " * lines[2] : lines[1]), cap)
end

# ---------------------------------------------------------------------------------------
# The Enzyme environment

const ENZYME_UUID = "7da242da-08ed-463a-9acd-ee780be4f1d9"
const ENZYME_ENV = Ref("")

"""
    push_enzyme_env!(dir = nothing; extra = ()) -> String

Put an environment holding Enzyme and the packages of `extra` (name => UUID pairs) on
`LOAD_PATH` and return its folder. A new folder gets a copy of the root Manifest, so Enzyme
keeps the root's pin, and a child Julia adds `extra`, which the root does not pin. A `dir`
with a `Project.toml` is reused as it is. Without `dir` the folder is temporary, and a
second such call returns it again and pushes nothing.
"""
function push_enzyme_env!(dir::Union{Nothing, AbstractString} = nothing; extra = ())
    cached = dir === nothing
    if cached
        old = ENZYME_ENV[]
        !isempty(old) && old in LOAD_PATH && return old
        dir = mktempdir()
    end
    if !isfile(joinpath(dir, "Project.toml"))
        mkpath(dir)
        deps = ["Enzyme" => ENZYME_UUID; collect(extra)]
        write(joinpath(dir, "Project.toml"),
            "[deps]\n" * join(("$n = \"$u\"" for (n, u) in deps), "\n") * "\n")
        cp(joinpath(dirname(@__DIR__), "Manifest.toml"), joinpath(dir, "Manifest.toml");
            force = true)
        if !isempty(extra)
            script = "using Pkg; Pkg.add($(repr(String[first(e) for e in extra]))); " *
                     "Pkg.instantiate(); Pkg.precompile()"
            run(`$(Base.julia_cmd()) --startup-file=no --project=$dir -e $script`)
        end
    end
    dir in LOAD_PATH || push!(LOAD_PATH, String(dir))
    cached && (ENZYME_ENV[] = String(dir))
    return String(dir)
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

# `benchmark/results`, where a run writes unless told otherwise.
default_dir() = joinpath(@__DIR__, "results")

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
