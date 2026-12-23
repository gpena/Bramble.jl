# What each policy costs to load, and what its first call costs (#1395).
#
#     julia --startup-file=no benchmark/policy_parity_load.jl \
#         [--machine NAME] [--phase NAME] [--scale full|smoke] [--dir DIR] \
#         [--project DIR] [--threads N]
#
# Plain Julia, Base and stdlib only, as `benchmark/threadteams_first_call.jl` is. It starts
# child `julia` processes from `Base.julia_cmd()` against the `test` environment (`--project`,
# default `<tree>/test`; it has Polyester and ThreadTeams) with `test/snoop` behind it for
# SnoopCompileCore and SnoopCompile (#1574; instantiate that project once), and
# with `--threads` threads (by default, this process's). Nothing is timed in the parent, whose
# packages are already loaded. Every number comes from a fresh child that did
# `using Bramble` first:
#
#   - `[load.<Pkg>]` for Polyester and ThreadTeams: `load_s`, the time of `using <Pkg>` with
#     the extension it triggers (the median of the runs, `load_runs_s` lists them);
#     `invalidations`, the unique method instances `@snoop_invalidations using <Pkg>` reports
#     invalidated (SnoopCompileCore, one child, as the count does not vary); and
#     `image_bytes`, the extension's `.ji` file plus its pkgimage library, read from the
#     file this process loaded the extension from (`Base.pkgorigins`), so no other tree's
#     image counts and no external tool runs.
#   - `[first_call.<Policy>]` for the four policies: `s`, the first `Rₕ!`, `innerₕ` and
#     `assemble!` of the stiffness matrix on a 2D graded mesh, each policy in its own child so
#     that one policy's compilation never pays for another's (`runs_s` lists the runs).
#   - `[skipped]`: what was not measured and why. Metal's load and first call run only where
#     `Sys.isapple()`, and there only when the `test` environment has Metal.
#
# A warm-up child per package runs first, so that no timed child pays for precompilation.
# `--scale smoke` takes one child per row, to check the structure and never to read a figure.
# Run a figure alone on a quiet machine.
#
# Does nothing on `include`: only a run as a script reads the command line.

isdefined(Main, :PolicyParityCommon) ||
    Base.include(Main, joinpath(@__DIR__, "policy_parity_common.jl"))

module PolicyParityLoad

using Main.PolicyParityCommon
using Main.PolicyParityCommon: _first_line

const SCRIPT = "policy_parity_load"
const ROOT = dirname(@__DIR__)

# The package each policy needs besides Bramble, and the extension it triggers.
const PACKAGES = ("Polyester", "ThreadTeams")
const EXTENSION = Dict("Polyester" => "BramblePolyesterExt", "ThreadTeams" => "BrambleThreadTeamsExt",
    "Metal" => "BrambleMetalExt")
const POLICY_PACKAGE = Dict("CpuSerial" => nothing, "CpuThreaded" => nothing,
    "CpuPolyester" => "Polyester", "CpuThreadTeams" => "ThreadTeams")

# ---------------------------------------------------------------------------------------
# The child: one `julia -e` program; `ARGS[1]` picks the mode. It prints `RESULT key=value`
# lines. Every statement is at top level, so a package loaded by one is visible to the next.

const CHILD = raw"""
using Bramble
mode = ARGS[1]

# SnoopCompile is in test/snoop only: behind the project, which keeps supplying the rest.
mode in ("warm", "inval") && insert!(LOAD_PATH, 2, joinpath(pkgdir(Bramble), "test", "snoop"))

# The size of the extension image this process loaded: the `.ji` file it came from plus the
# library beside it (`.so` or `.dylib`), 0 when there is none.
function image_bytes(extname)
    ext = Base.get_extension(Bramble, Symbol(extname))
    ext === nothing && error("$extname is not loaded")
    ji = Base.pkgorigins[Base.PkgId(ext)].cachepath
    ji === nothing && error("$extname was not loaded from a cache file")
    lib = string(first(splitext(ji)), ".", Base.BinaryPlatforms.platform_dlext())
    return filesize(ji) + (isfile(lib) ? filesize(lib) : 0)
end

if mode == "warm"
    for p in ARGS[2:end]
        @eval using $(Symbol(p))
    end
    println("RESULT warm=1")
elseif mode == "load"
    pkg, extname = ARGS[2], ARGS[3]
    t = @elapsed @eval using $(Symbol(pkg))
    println("RESULT load_s=", t)
    println("RESULT image_bytes=", image_bytes(extname))
elseif mode == "inval"
    @eval using SnoopCompileCore
    pkg = Symbol(ARGS[2])
    invs = @eval @snoop_invalidations using $pkg
    @eval using SnoopCompile
    n = length(Base.invokelatest(SnoopCompile.uinvalidated, invs))
    println("RESULT invalidations=", n)
elseif mode == "first"
    policy, pkg = ARGS[2], ARGS[3]
    pkg == "-" || (@eval using $(Symbol(pkg)))
    P = getfield(Bramble, Symbol(policy))()
    # A graded 2D mesh: the unit square, `t^(1 + d/4)` along axis `d`.
    n = (11, 9)
    Ω = mesh(domain(interval(0.0, 1.0) × interval(0.0, 1.0)), n, (false, false);
        backend = backend(policy = P))
    Bramble.change_points!(Ω, ntuple(d -> range(0.0, 1.0; length = n[d]) .^ (1 + 0.25d), 2))
    W = gridspace(Ω)
    f(x) = 1 + x[1] * x[2]
    a = form(W, W, (u, v) -> innerₕ(u, v) + inner₊(∇ₕ(u), ∇ₕ(v)))
    A = Bramble.allocate_system_matrix(a)
    u = element(W)
    function first_call!(u, A, a)
        Rₕ!(u, f)
        innerₕ(u, u)
        assemble!(A, a)
        return nothing
    end
    t = @elapsed first_call!(u, A, a)
    println("RESULT s=", t)
elseif mode == "metal"
    @eval using Metal
    Metal.functional() || error("Metal is installed but not functional on this machine")
    Ω = mesh(domain(interval(0.0, 1.0) × interval(0.0, 1.0)), (11, 9), (false, false);
        backend = metal_backend())
    u = element(gridspace(Ω))
    f(x) = 1 + x[1] * x[2]
    t = @elapsed Rₕ!(u, f)
    println("RESULT s=", t)
end
"""

# `key => value` of the `RESULT key=value` lines a child printed.
function results(out::AbstractString)
    d = Dict{String, String}()
    for m in eachmatch(r"^RESULT (\w+)=(.*)$"m, out)
        d[m[1]] = String(m[2])
    end
    return d
end

# Run one child; returns its `RESULT` lines, or throws with its error output.
function child(project, threads, args...)
    cmd = `$(Base.julia_cmd()) --project=$project --threads=$threads --startup-file=no -e $CHILD $(collect(args))`
    out = IOBuffer()
    err = IOBuffer()
    ok = success(pipeline(cmd; stdout = out, stderr = err))
    ok || error("child $(join(args, ' ')) failed:\n" * String(take!(err)))
    return results(String(take!(out)))
end

"""
    run(; scale = :full, phase = "run", machine = nothing, dir, project, threads) -> path

Measure the load and first-call cost of every policy in child processes and write
`policy_parity_load_<machine>-<os>_<n>t_<phase>.toml` into `dir`, returning its path.
`:full` takes the runs of `scale_params(:full)` per row, `:smoke` one.
"""
function run(; scale::Symbol = :full, phase::AbstractString = "run",
        machine::Union{Nothing, AbstractString} = nothing, dir::AbstractString = default_dir(),
        project::AbstractString = joinpath(ROOT, "test"), threads::Integer = Threads.nthreads())
    params = scale_params(scale)
    runs = scale === :smoke ? 1 : params.runs
    load1 = Sys.loadavg()[1]
    skipped = Dict{String, Any}()
    load = Dict{String, Any}()
    first_call = Dict{String, Any}()

    # Build every pkgimage first, so no timed child pays for precompilation.
    child(project, threads, "warm", PACKAGES..., "SnoopCompileCore", "SnoopCompile")

    for pkg in PACKAGES
        rs = [child(project, threads, "load", pkg, EXTENSION[pkg]) for _ in 1:runs]
        inv = child(project, threads, "inval", pkg)
        println(stderr, "load $pkg: ", round(median([parse(Float64, r["load_s"]) for r in rs]); digits = 3), " s")
        load[pkg] = Dict{String, Any}(
            "load_s" => median([parse(Float64, r["load_s"]) for r in rs]),
            "load_runs_s" => [parse(Float64, r["load_s"]) for r in rs],
            "invalidations" => parse(Int, inv["invalidations"]),
            "image_bytes" => parse(Int, rs[1]["image_bytes"]))
    end

    for policy in POLICY_NAMES
        pkg = something(POLICY_PACKAGE[policy], "-")
        rs = [parse(Float64, child(project, threads, "first", policy, pkg)["s"]) for _ in 1:runs]
        println(stderr, "first call $policy: ", round(median(rs); digits = 3), " s")
        first_call[policy] = Dict{String, Any}("s" => median(rs), "runs_s" => rs)
    end

    # Metal needs a Mac with a functional device and Metal in the `test` environment.
    if !Sys.isapple()
        skipped["Metal"] = "Metal runs only on macOS (Sys.isapple() is false on " * os_name() * ")"
    else
        try
            r = child(project, threads, "load", "Metal", EXTENSION["Metal"])
            s = child(project, threads, "metal")["s"]
            load["Metal"] = Dict{String, Any}("load_s" => parse(Float64, r["load_s"]),
                "image_bytes" => parse(Int, r["image_bytes"]))
            first_call["Metal"] = Dict{String, Any}("s" => parse(Float64, s))
        catch err
            err isa InterruptException && rethrow()
            skipped["Metal"] = _first_line(err)
        end
    end

    m = meta(; script = SCRIPT, phase, scale, load1_start = load1, machine)
    m["child_threads"] = Int(threads)
    data = Dict{String, Any}("meta" => m, "load" => load, "first_call" => first_call,
        "skipped" => skipped)
    return write_toml(output_path(SCRIPT, m; dir), data)
end

function main(args)
    a = parse_args(args)
    path = run(; scale = Symbol(get(a, "scale", "full")), phase = get(a, "phase", "run"),
        machine = get(a, "machine", nothing), dir = get(a, "dir", default_dir()),
        project = abspath(get(a, "project", joinpath(ROOT, "test"))),
        threads = parse(Int, get(a, "threads", string(Threads.nthreads()))))
    println(path)
    return path
end

end # module

if abspath(PROGRAM_FILE) == @__FILE__
    PolicyParityLoad.main(ARGS)
end
