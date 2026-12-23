# Enzyme, Zygote and Mooncake on the threaded policies, through DifferentiationInterface (#1346).
#
#     julia --project=test --threads=2 benchmark/ad_backends_team.jl \
#         [--machine NAME] [--phase NAME] [--scale full|smoke] [--backends a,b] [--policies a,b] \
#         [--cases a,b] [--skip-done] [--env DIR] [--dir DIR]
#
# The cases are the distinct builders of `THREADED_CASES` in test/ext/enzyme_policy_cases.jl,
# each a function `policy -> (f, x)`; the policies are `CpuSerial`, `CpuThreaded` and
# `CpuThreadTeams`. Run at two threads or more: under one, the threaded policies open no
# region and the team column measures nothing.
#
# Enzyme, Zygote and Mooncake are in no Project.toml. A temporary environment on `LOAD_PATH`
# holds them, resolved on top of a copy of the root Manifest by a child Julia, so Enzyme keeps
# the root's pin (`--env DIR` keeps that environment between runs). Every backend is
# DifferentiationInterface's reverse-mode gradient, prepared once per cell: Enzyme with runtime
# activity and a `Const` function, as test/ext/enzyme_policy_cases.jl calls it; `AutoZygote()`;
# `AutoMooncake(config = nothing)`.
#
# A row is one backend, one policy and one case. The rows of one backend and case form a
# group. Every policy's gradient is prepared, in the order asked for, and then those that did
# not throw are timed together, the policy that goes first rotating from run to run
# (`paired_times`, policy_parity_common.jl). A row holds
#   status        "ok", "wrong" (off ForwardDiff under CpuSerial by more than `TOL` relative)
#                 or "throws" (`error` holds the first line);
#   relerr        the worst relative error against ForwardDiff (NaN when it threw);
#   runs_us       the time of one gradient call in each run, a minimum over its samples;
#   order         the policies in the order each run timed them, the same in a group's rows;
#   warm_us       the minimum of `runs_us`; `bytes` the warm allocation of one call;
#   first_rank    1 for the first policy of the group to be prepared, 2 for the next;
#   first_s       prepare plus the first gradient, compilation included. It depends on
#                 `first_rank`: a later policy reuses what an earlier one compiled;
#   regions       the calls `Bramble._team_chunks!` takes during one warm gradient: 0 off the
#                 team by construction, and on it counted in a child process, because the
#                 redefinition that counts them invalidates compiled code (-1 until counted);
#   meta          the commit, date, load1_start, julia and versions of the run that timed it.
# A policy that throws keeps no timing keys, and the rest of its group is still timed. The
# file is rewritten after every group, and the regions are counted once all groups are done.
# `--skip-done` skips a group only when every policy asked for is already in the file, so a
# run in parts, or after a crash, continues. A row read from a file whose rows have no `meta`
# of their own takes that file's `[meta]`.
#
# The timings are from the machine in `[meta]`, at the load each row's `meta` records: they
# say how the backends compare there, not what they cost elsewhere.
#
# Does nothing on `include` beyond loading the three backends: only a run as a script reads the
# command line.

isdefined(Main, :PolicyParityCommon) ||
    Base.include(Main, joinpath(@__DIR__, "policy_parity_common.jl"))

module AdBackendsTeam

export push_env!, execute, BACKENDS, POLICIES

using Main.PolicyParityCommon: push_enzyme_env!

const ROOT = dirname(@__DIR__)
# What `push_env!` adds beside Enzyme.
const UUIDS = ("Zygote" => "e88e6eb3-aa80-5325-afca-941959d7151f",
    "Mooncake" => "da2b9cff-9c12-43a0-ae48-6db2b0edb7d6")

"""
    push_env!(dir = mktempdir()) -> String

Put an environment holding Enzyme, Zygote and Mooncake on `LOAD_PATH` and return its folder
(`push_enzyme_env!` of `policy_parity_common.jl`).
"""
push_env!(dir::AbstractString = mktempdir()) = push_enzyme_env!(dir; extra = UUIDS)

const ENV_DIR = let a = findfirst(==("--env"), ARGS)
    push_env!(a === nothing || a == length(ARGS) ? mktempdir() : ARGS[a + 1])
end

using Bramble
using Bramble: CpuSerial, CpuThreaded, CpuThreadTeams
using ADTypes: AutoEnzyme, AutoMooncake, AutoZygote
using Enzyme: Enzyme
using ForwardDiff: ForwardDiff
using Mooncake: Mooncake
using Zygote: Zygote
import DifferentiationInterface as DI
using Polyester: Polyester
using ThreadTeams: ThreadTeams
using Main.PolicyParityCommon
using Main.PolicyParityCommon: _first_line

Base.include(@__MODULE__, joinpath(ROOT, "test", "ext", "enzyme_policy_cases.jl"))
const E = EnzymePolicyCases

const SCRIPT = "ad_backends_team"
const TOL = E.TOL
const BACKENDS = ("Enzyme", "Zygote", "Mooncake")
const POLICIES = ("CpuSerial", "CpuThreaded", "CpuThreadTeams")
const ERROR_CHARS = 400

_policy(name::AbstractString) = getfield(Bramble, Symbol(name))()

function _autodiff(name::AbstractString)
    name == "Enzyme" && return AutoEnzyme(; mode = Enzyme.set_runtime_activity(Enzyme.Reverse),
        function_annotation = Enzyme.Const)
    name == "Zygote" && return AutoZygote()
    name == "Mooncake" && return AutoMooncake(; config = nothing)
    throw(ArgumentError("backend must be one of $BACKENDS, got $name"))
end

# ---------------------------------------------------------------------------------------
# One group

_relerr(g, ref) = maximum(abs, g .- ref) / max(maximum(abs, ref), floatmin(Float64))

_gradient(f, prep, ad, x) = DI.gradient(f, prep, ad, x)

# A row whose policy threw: the error, and none of the timing keys.
function _thrown!(row, err)
    delete!(row, "first_s")
    delete!(row, "bytes")
    row["status"] = "throws"
    row["relerr"] = NaN
    row["error"] = _first_line(err; cap = ERROR_CHARS, join_colon = true)
    return row
end

# The gradient of `c`'s function under `policy` by `backend`, prepared and run once: the row
# so far and the call to time, `nothing` when it threw. `ref` is ForwardDiff's gradient under
# CpuSerial.
function prepare_cell(backend, policy, c, ref, rank::Int)
    row = Dict{String, Any}("backend" => backend, "policy" => policy, "case" => c.hook,
        "first_rank" => rank)
    try
        f, x = c.build(_policy(policy))
        ad = _autodiff(backend)
        t0 = time_ns()
        prep = DI.prepare_gradient(f, ad, x)
        g = _gradient(f, prep, ad, x)
        row["first_s"] = (time_ns() - t0) / 1.0e9
        r = _relerr(g, ref)
        row["relerr"] = r
        row["status"] = isfinite(r) && r <= TOL ? "ok" : "wrong"
        call = Call((_gradient, f, prep, ad, x))
        GC.gc()
        row["bytes"] = bytes_of(call)
        return row, call
    catch err
        err isa InterruptException && rethrow()
        return _thrown!(row, err), nothing
    end
end

# A policy's call that records its place in the group, so that a throw inside `paired_times`
# names the policy that raised it.
struct Marked{C}
    call::C
    place::Int
    last::Base.RefValue{Int}
end
(m::Marked)() = (m.last[] = m.place; m.call())

# The rows of one backend on one case, one per policy of `policies`.
function group(backend, policies, c, ref; runs, budget, samples)
    cells = [prepare_cell(backend, p, c, ref, k) for (k, p) in enumerate(policies)]
    rows = map(first, cells)
    live = [k for k in eachindex(cells) if last(cells[k]) !== nothing]
    raised = Ref(0)
    while !isempty(live)
        thunks = Tuple(Marked(last(cells[k]), k, raised) for k in live)
        raised[] = 0
        GC.gc()
        times, order = try
            paired_times(thunks; runs, budget, samples)
        catch err
            (err isa InterruptException || raised[] == 0) && rethrow()
            # Time the others again, together.
            _thrown!(rows[raised[]], err)
            filter!(!=(raised[]), live)
            continue
        end
        names = [policies[k] for k in live]
        entries = timing_entries(names, times, order)
        for (k, name) in zip(live, names)
            us = entries["runs_us"][name]
            rows[k]["runs_us"] = us
            rows[k]["warm_us"] = minimum(us)
            rows[k]["order"] = entries["order"]
            rows[k]["regions"] = name == "CpuThreadTeams" ? -1 : 0
        end
        break
    end
    return rows
end

# ---------------------------------------------------------------------------------------
# The team's regions, counted in a child process

const REGIONS = Ref(0)

# The count of `test/ext/threadteams_ext.jl`: a method on `Function` is more specific than
# the extension's, counts the region and hands the chunks on to it.
function install_counter!()
    @eval Bramble function _team_chunks!(g::Function, n::Int)
        $(REGIONS)[] += 1
        return invoke(_team_chunks!, Tuple{Any, Int}, g, n)
    end
    return nothing
end

function count_regions(backend::AbstractString, hook::AbstractString)
    c = only(c for c in cases() if c.hook == hook)
    f, x = c.build(CpuThreadTeams())
    ad = _autodiff(backend)
    prep = DI.prepare_gradient(f, ad, x)
    _gradient(f, prep, ad, x)
    before = REGIONS[]
    _gradient(f, prep, ad, x)
    return REGIONS[] - before
end

# The child's body: read `backend<TAB>hook` lines, print `REGIONS<TAB>i<TAB>count`, or -1 for
# a line the child could not run.
function child_main(path::AbstractString)
    install_counter!()
    for (i, line) in enumerate(eachline(path))
        backend, hook = split(line, '\t')
        n = try
            Base.invokelatest(count_regions, backend, hook)
        catch err
            @warn "team_regions: $backend $hook failed" exception = err
            -1
        end
        println("REGIONS\t", i, "\t", n)
        flush(stdout)
    end
    return nothing
end

"""
    team_regions(cells) -> Vector{Int}

For `cells`, pairs of a backend and a case name, the number of `ThreadTeams` regions one warm
gradient opens under `CpuThreadTeams`, counted in one child `julia --project=test` with this
process's thread count and environment folder. A cell the child cannot run is `-1`.
"""
function team_regions(cells::AbstractVector)
    file = tempname()
    open(file, "w") do io
        for (backend, hook) in cells
            println(io, backend, '\t', hook)
        end
    end
    code = "append!(ARGS, [\"--env\", $(repr(ENV_DIR))]); include($(repr(@__FILE__))); " *
           "AdBackendsTeam.child_main($(repr(file)))"
    cmd = `$(Base.julia_cmd()) --startup-file=no --project=$(joinpath(ROOT, "test")) --threads=$(Threads.nthreads()) -e $code`
    out = try
        # A child that dies keeps the counts it printed.
        read(ignorestatus(cmd), String)
    finally
        rm(file; force = true)
    end
    counts = fill(-1, length(cells))
    for line in eachline(IOBuffer(out))
        startswith(line, "REGIONS\t") || continue
        _, i, n = split(line, '\t')
        counts[parse(Int, i)] = parse(Int, n)
    end
    return counts
end

# The distinct builders of `THREADED_CASES`, each under the first hook that names it.
function cases()
    seen = Set{Any}()
    out = []
    for c in E.THREADED_CASES
        c.build in seen && continue
        push!(seen, c.build)
        push!(out, c)
    end
    return out
end

# ---------------------------------------------------------------------------------------
# The run

_key(r) = (r["backend"], r["policy"], r["case"])

function _versions()
    pkgs = (Enzyme = Enzyme, Zygote = Zygote, Mooncake = Mooncake, ForwardDiff = ForwardDiff,
        DifferentiationInterface = DI, ThreadTeams = ThreadTeams, Bramble = Bramble)
    return Dict{String, Any}(String(k) => string(pkgversion(v)) for (k, v) in pairs(pkgs))
end

# What a row keeps of the `[meta]` of the run that timed it.
const ROW_META = ("commit", "date", "load1_start", "julia", "versions")

_row_meta(m) = Dict{String, Any}(k => m[k] for k in ROW_META if haskey(m, k))

# The rows of an earlier run. A row without a `meta` of its own takes the file's.
function _read_rows(path)
    isfile(path) || return Dict{String, Any}[]
    data = PolicyParityCommon.TOML.parsefile(path)
    rows = Dict{String, Any}[r for r in data["rows"]]
    own = _row_meta(data["meta"])
    foreach(r -> get!(r, "meta", own), rows)
    return rows
end

"""
    execute(; scale = :full, phase = "run", machine = nothing, backends = BACKENDS,
        policies = POLICIES, hooks = nothing, skip_done = false, dir) -> path

Measure every case under every backend and policy asked for and write
`ad_backends_team_<machine>-<os>_<n>t_<phase>.toml` into `dir`, returning its path. Rows
already in that file under other keys stay. A group (one backend and case) is timed again
unless `skip_done` and the file holds every policy of `policies` for it. `hooks` (names)
keeps part of the cases.
"""
function execute(; scale::Symbol = :full, phase::AbstractString = "run",
        machine::Union{Nothing, AbstractString} = nothing, backends = BACKENDS,
        policies = POLICIES, hooks = nothing, skip_done::Bool = false,
        dir::AbstractString = default_dir())
    Threads.nthreads() >= 2 ||
        error("the harness runs at 2 threads or more, got $(Threads.nthreads())")
    params = scale_params(scale)
    load1 = Sys.loadavg()[1]
    todo = [c for c in cases() if hooks === nothing || c.hook in hooks]
    isempty(todo) && error("no case selected; the cases are $([c.hook for c in cases()])")
    m = meta(; script = SCRIPT, phase, scale, load1_start = load1, machine)
    m["versions"] = _versions()
    m["tol"] = TOL
    path = output_path(SCRIPT, m; dir)
    rows = _read_rows(path)
    done = Set(_key(r) for r in rows)
    refs = Dict{String, Any}()
    n = length(backends) * length(todo)
    k = 0
    save() = write_toml(path,
        Dict{String, Any}("meta" => m, "rows" => sort!(rows; by = _key)))
    for b in backends
        warm = false
        for c in todo
            k += 1
            skip_done && all(p -> (b, p, c.hook) in done, policies) && continue
            if !warm
                # Pay the backend's own load-time compilation outside the cells.
                f0 = q -> sum(abs2, q)
                Base.invokelatest(DI.gradient, f0, _autodiff(b), [1.0, 2.0])
                warm = true
            end
            ref = get!(refs, c.hook) do
                f0, x0 = Base.invokelatest(c.build, CpuSerial())
                Base.invokelatest(ForwardDiff.gradient, f0, x0)
            end
            t = @elapsed new = Base.invokelatest(group, b, policies, c, ref; params...)
            for row in new
                row["meta"] = _row_meta(m)
                filter!(r -> _key(r) != _key(row), rows)
                push!(rows, row)
                println(stderr, "[$k/$n] $b $(row["policy"]) $(c.hook) ", row["status"],
                    haskey(row, "error") ? ": " * row["error"] : "")
            end
            println(stderr, "[$k/$n] $b $(c.hook) ", round(t; digits = 1), " s")
            flush(stderr)
            save()
        end
    end
    # Rows an interrupted run left uncounted are counted too.
    uncounted = [r for r in rows if get(r, "regions", 0) == -1]
    if !isempty(uncounted)
        counts = team_regions([(r["backend"], r["case"]) for r in uncounted])
        foreach((r, c) -> r["regions"] = c, uncounted, counts)
        save()
    end
    return path
end

function _list(a, key, default)
    haskey(a, key) ? String.(split(a[key], ',')) : default
end

function main(args)
    a = parse_args(args)
    path = execute(; scale = Symbol(get(a, "scale", "full")), phase = get(a, "phase", "run"),
        machine = get(a, "machine", nothing), backends = _list(a, "backends", BACKENDS),
        policies = _list(a, "policies", POLICIES),
        hooks = haskey(a, "cases") ? String.(split(a["cases"], ',')) : nothing,
        skip_done = haskey(a, "skip-done"), dir = get(a, "dir", default_dir()))
    println(path)
    return path
end

end # module

if abspath(PROGRAM_FILE) == @__FILE__
    AdBackendsTeam.main(ARGS)
end
