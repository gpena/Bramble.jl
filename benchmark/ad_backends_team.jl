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
# A row is one backend, one policy and one case:
#   status        "ok", "wrong" (off ForwardDiff under CpuSerial by more than `TOL` relative)
#                 or "throws" (`error` holds the first line);
#   relerr        the worst relative error against ForwardDiff (NaN when it threw);
#   regions       the calls `Bramble._team_chunks!` took during one warm gradient: 0 off the
#                 team, and on it the regions the gradient opened (see `count_regions!`);
#   warm_us       the minimum time of one gradient call, `bytes` its warm allocation;
#   first_s       prepare plus the first gradient, compilation included.
# A cell that throws has no timing keys. The file is rewritten after every cell and `--skip-done`
# skips the cells already in it, so a run in parts, or after a crash, continues.
#
# The timings are from the machine in `[meta]`, at the load it records: they say how the
# backends compare there, not what they cost elsewhere.
#
# Does nothing on `include` beyond loading the three backends: only a run as a script reads the
# command line.

isdefined(Main, :PolicyParityCommon) ||
    Base.include(Main, joinpath(@__DIR__, "policy_parity_common.jl"))

module AdBackendsTeam

export push_env!, execute, BACKENDS, POLICIES

const ROOT = dirname(@__DIR__)
const UUIDS = Dict("Enzyme" => "7da242da-08ed-463a-9acd-ee780be4f1d9",
    "Zygote" => "e88e6eb3-aa80-5325-afca-941959d7151f",
    "Mooncake" => "da2b9cff-9c12-43a0-ae48-6db2b0edb83b")

"""
    push_env!(dir = mktempdir()) -> String

Put an environment holding Enzyme, Zygote and Mooncake on `LOAD_PATH` and return its folder.
A folder with a `Project.toml` is reused as it is; otherwise the root Manifest is copied
into it and a child Julia adds the two packages the root does not pin.
"""
function push_env!(dir::AbstractString = mktempdir())
    if !isfile(joinpath(dir, "Project.toml"))
        mkpath(dir)
        write(joinpath(dir, "Project.toml"),
            "[deps]\n" * join(("$n = \"$u\"" for (n, u) in UUIDS), "\n") * "\n")
        cp(joinpath(ROOT, "Manifest.toml"), joinpath(dir, "Manifest.toml"); force = true)
        script = "using Pkg; Pkg.add([\"Zygote\", \"Mooncake\"]); Pkg.instantiate(); Pkg.precompile()"
        run(`$(Base.julia_cmd()) --startup-file=no --project=$dir -e $script`)
    end
    dir in LOAD_PATH || push!(LOAD_PATH, dir)
    return String(dir)
end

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
# The team's regions

const REGIONS = Threads.Atomic{Int}(0)

"""
    count_regions!()

Replace the `_team_chunks!` method of `BrambleThreadTeamsExt` by a copy that adds one to
`REGIONS` before it runs the chunks as the original does. Every team runner and every Enzyme
rule on the team goes through that hook, so the counter sees the primal sweeps and the
reverse ones alike. One atomic add per region stays in every team timing below.
"""
function count_regions!()
    ext = Base.get_extension(Bramble, :BrambleThreadTeamsExt)
    ext === nothing && error("BrambleThreadTeamsExt is not loaded")
    blocks, sched = ext._Blocks, ext._SCHED
    @eval function Bramble._team_chunks!(g::G, n::Int) where {G}
        n <= 0 && return nothing
        Threads.atomic_add!($REGIONS, 1)
        p = $ThreadTeams.nworkers()
        if n <= p
            $ThreadTeams.run_chunks(g, n, $sched)
        else
            $ThreadTeams.run_chunks($blocks(g, n, p), p, $sched)
        end
        return nothing
    end
    return nothing
end

# ---------------------------------------------------------------------------------------
# One cell

_relerr(g, ref) = maximum(abs, g .- ref) / max(maximum(abs, ref), floatmin(Float64))

function _first_line(err)
    text = try
        sprint(showerror, err)
    catch
        return "$(typeof(err)) (its message could not be printed)"
    end
    lines = filter(!isempty, strip.(split(text, '\n')))
    isempty(lines) && return string(typeof(err))
    # A message that ends in a colon names its cause on the next line (Mooncake's).
    line = endswith(lines[1], ":") && length(lines) > 1 ? lines[1] * " " * lines[2] : lines[1]
    return first(filter(isprint, line), ERROR_CHARS)
end

_gradient(f, prep, ad, x) = DI.gradient(f, prep, ad, x)

# A cell: the gradient of `c`'s function under `policy` by `backend`. `ref` is ForwardDiff's
# gradient under CpuSerial.
function cell(backend::AbstractString, policy::AbstractString, c, ref; budget, samples)
    row = Dict{String, Any}("backend" => backend, "policy" => policy, "case" => c.hook)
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
        row["warm_us"] = time_us(call; budget, samples)
        n0 = REGIONS[]
        call()
        row["regions"] = REGIONS[] - n0
    catch err
        err isa InterruptException && rethrow()
        row["status"] = "throws"
        row["relerr"] = NaN
        row["error"] = _first_line(err)
    end
    return row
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

default_dir() = joinpath(ROOT, "benchmark", "results")

_key(r) = (r["backend"], r["policy"], r["case"])

function _versions()
    pkgs = (Enzyme = Enzyme, Zygote = Zygote, Mooncake = Mooncake, ForwardDiff = ForwardDiff,
        DifferentiationInterface = DI, ThreadTeams = ThreadTeams, Bramble = Bramble)
    return Dict{String, Any}(String(k) => string(pkgversion(v)) for (k, v) in pairs(pkgs))
end

function _read_rows(path)
    isfile(path) || return Dict{String, Any}[]
    return Dict{String, Any}[r for r in PolicyParityCommon.TOML.parsefile(path)["rows"]]
end

"""
    execute(; scale = :full, phase = "run", machine = nothing, backends = BACKENDS,
        policies = POLICIES, hooks = nothing, skip_done = false, dir) -> path

Measure every case under every backend and policy asked for and write
`ad_backends_team_<machine>-<os>_<n>t_<phase>.toml` into `dir`, returning its path. Rows
already in that file under other keys stay; a cell it already holds is run again unless
`skip_done`. `hooks` (names) keeps part of the cases.
"""
function execute(; scale::Symbol = :full, phase::AbstractString = "run",
        machine::Union{Nothing, AbstractString} = nothing, backends = BACKENDS,
        policies = POLICIES, hooks = nothing, skip_done::Bool = false,
        dir::AbstractString = default_dir())
    Threads.nthreads() >= 2 ||
        error("the harness runs at 2 threads or more, got $(Threads.nthreads())")
    params = scale_params(scale)
    load1 = Sys.loadavg()[1]
    count_regions!()
    todo = [c for c in cases() if hooks === nothing || c.hook in hooks]
    isempty(todo) && error("no case selected; the cases are $([c.hook for c in cases()])")
    m = meta(; script = SCRIPT, phase, scale, load1_start = load1, machine)
    m["versions"] = _versions()
    m["tol"] = TOL
    path = output_path(SCRIPT, m; dir)
    rows = _read_rows(path)
    done = Set(_key(r) for r in rows)
    refs = Dict{String, Any}()
    n = length(backends) * length(todo) * length(policies)
    k = 0
    for b in backends
        warm = false
        for c in todo, p in policies

            k += 1
            skip_done && (b, p, c.hook) in done && continue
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
            # `invokelatest`: `execute`'s own world age predates the counting method.
            t = @elapsed row = Base.invokelatest(cell, b, p, c, ref;
                budget = params.budget, samples = params.samples)
            filter!(r -> _key(r) != _key(row), rows)
            push!(rows, row)
            println(stderr, "[$k/$n] $b $p $(c.hook) ", row["status"], " ", round(t; digits = 1),
                " s", haskey(row, "error") ? ": " * row["error"] : "")
            flush(stderr)
            sort!(rows; by = r -> (r["backend"], r["policy"], r["case"]))
            data = Dict{String, Any}("meta" => m, "rows" => rows)
            write_toml(path, data)
        end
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
