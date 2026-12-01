#===========================================================================#
# One script that measures one mesh layout in one Bramble tree (gpena/Bramble.jl#787): the
# first call and the warm run of mesh construction, `change_points!`, `gridspace`, `form`,
# `assemble`, a runtime operator, a ghost-space assembly and (2D) a polygon-space assembly,
# the time-stepping loop `move_cycle` (move the points, then `gridspace`, `form`, `assemble`
# and an operator), plus Enzyme gradients through `assemble`, through the mesh points and
# through the same loop, plus Bramble's own precompile, load and invalidation cost. An arm
# is a tree and a layout:
#
#     julia --startup-file=no benchmark/one_mesh_ab.jl --arm main_old=~/worktrees/Bramble/one-mesh-787-base
#         --arm proto_old=~/worktrees/Bramble/one-mesh-787
#         --arm proto_unified=~/worktrees/Bramble/one-mesh-787:unified
#         [--smoke] [--ad [--ad-kind KIND]] [--launches 3] [--threads 1] [--workload-arm NAME]
#         [--out FILE] [--keep]
#
# `--arm <name>=<tree>[:unified]` is repeatable. The old layout calls `mesh`; an arm marked
# `:unified` calls `Bramble._unified_mesh` and stops, before it spends any precompile time,
# on a tree whose `src/` has no such function. Plain Julia, Base and TOML only: launch it with
# no `--project` of its own. Children run against a temporary environment per arm that
# holds the tree (its own `Manifest.toml`, so both arms see the same dependency versions),
# BenchmarkTools, SnoopCompileCore and, with `--ad`, Enzyme and Polyester.
#
# ## What is timed, and how
#
# - Every child is a fresh process. The depot is a fresh directory in front of `~/.julia`
#   (`JULIA_DEPOT_PATH`), so Bramble's pkgimage is missing and every dependency is not
#   (`JULIA_PKG_OFFLINE=true`, as in benchmark/ttfx.jl). The phases of one mesh dimension
#   run in one child, in this order: construct, change_points, gridspace, form, assemble,
#   operator, ghost_assemble, and in 2D polygon_assemble, then move_cycle. A phase's first
#   call is whatever the phases before it did not already compile, so it is the cost of that
#   step in a real session. One child per dimension, so 1D does not pay for 2D.
# - Each first call goes through `Base.inferencebarrier`, so inference of the driver does
#   not compile the callees before the phase's marker (benchmark/tracy_phases.jl). The
#   first-call seconds are wall time; the compile seconds are `Base.cumulative_compile_time_ns`
#   over the same call. The number of instances is the count of `--trace-compile` lines
#   between the phase's `#PHASE` marker and the next whose signature mentions Bramble
#   (benchmark/trace_compile.jl); `trace_lines` counts them all. The trace lists the roots
#   that were compiled (the phase's own call and what it did not inline), not every instance
#   inferred below them, so the count ranks layouts and is not a census of specialisations.
#   Warm runs start after the last first call, so BenchmarkTools' own compilation is charged
#   to no phase. `move_cycle` runs last, so its first call is the cost of the loop over what
#   its steps already compiled: the compile cost of each step is in that step's own row.
# - Warm seconds are the minimum of the BenchmarkTools samples (evals tuned, so a call
#   shorter than the timer tick is still timed), through a function barrier, with the memory
#   of that sample. Warm figures of the mutating phases
#   move the mesh between two graded point sets and rebuild what they build each sample.
#   `move_cycle` moves it to a new set of graded points each sample (the exponent of each
#   axis shifts by a golden-ratio sequence in the sample number, so no state can make a
#   repeated move free); the points are built inside the timed call and count in its bytes.
# - Every figure is the median over `--launches` launches (default 3, 1 with `--smoke`),
#   launches interleaved by round. Every mesh is non-uniform: seeded random points, then
#   points graded with an exponent that differs per axis. There is no threshold in this
#   script: it records.
# - The script refuses to time below -O2, sets `set_zero_subnormals(true)` in each timing
#   child, and records the load average, `BRAMBLE_TIMING_NOISY`, each tree's commit and its
#   own `git hash-object` as `script_sha`. Timings of a run while other jobs use the machine
#   are not measurements.
# - `precompile_workload = false` goes into a `LocalPreferences.toml` in the temporary
#   environment of every arm but the `--workload-arm`, so the layouts are compared on the
#   same script and neither is helped by a workload that covers only one of them.
#
# ## Results file (TOML)
#
#     [meta]       mode, sizes, uniform = false, precompile_workload = false, opt_level, ...
#     [[arm]]      name, tree, commit, dirty, unified, precompile_workload
#     [[row]]      arm, dim, phase, first_s, compile_s, instances, warm_s, warm_bytes, ...
#     [[package]]  arm, precompile_s, load_s, invalidations (unique invalidated instances)
#     [[ad]]       arm, kind, mode, policy, dim, status, first_s, warm_s, warm_bytes, grad_norm
#
# The `[[ad]]` kinds are `assemble` (a form coefficient through `assemble`), `mesh_points`
# (the points of a mesh, through `change_points!`) and `move_cycle` (a fresh mesh moved to
# graded points that change per call, then a form with a parameter-built coefficient
# assembled; reverse mode, per policy and dimension). The moved points are constants of
# the gradient, so `grad_norm` of a `move_cycle` row is the norm at the first call's points.
# `--ad-kind KIND` runs only the AD cases of that kind, for a quick look.
#
# An `[[ad]]` row whose status is not `ok` is a finding: a gradient that errors, aborts or
# is not finite is data, not a failure of the script. `grad_norm` is the one-norm of the
# gradient, so a reverse and a forward row of one case can be compared. `warm_bytes` is the
# memory of the minimum sample of the warm gradient call, as in `[[row]]`, and -1 on a row
# whose status is not `ok`.
#
# Its children run one at a time, so the caller's slot covers them: do not wrap the script
# in a deeper `julia_slot.sh`.
#===========================================================================#

using TOML
using Dates

# --- Settings -------------------------------------------------------------- #

const DIMS = (1, 2, 3)
const SIZES = (
    smoke = (n = ((65,), (17, 15), (7, 6, 5)), poly = (24, 22), ad = ((33,), (9, 7), (5, 4, 4))),
    full = (n = ((2049,), (129, 97), (33, 25, 17)), poly = (48, 44),
        ad = ((257,), (33, 25), (9, 8, 7)))
)
const POLICIES = ("CpuSerial", "CpuPolyester")
const CHILD_TIMEOUT_S = 3600.0

# --- Child sources ----------------------------------------------------------- #
# Each is written to a temporary file and run by a child with the tree's environment. A
# source is a separate file because its macros come from packages the parent does not load.

# `using Bramble`, timed in the process. Run in the fresh depot, the first one includes the
# precompile of Bramble.
const LOAD_SOURCE = raw"""
t0 = time_ns()
using Bramble
println("LOAD\t", (time_ns() - t0) / 1.0e9)
"""

# The invalidations `using Bramble` causes. Snooping slows the load, so this process does
# not report a load time.
const INVALIDATION_SOURCE = raw"""
using SnoopCompileCore
invs = @snoop_invalidations using Bramble
hit(x) = x isa Union{Core.MethodInstance, Core.CodeInstance}
edges, meths = unique(filter(hit, invs.logedges)), unique(filter(hit, invs.logmeths))
println("INVALIDATIONS\t", length(union(edges, meths)), "\t", length(edges), "\t", length(meths))
"""

# The phases of one dimension. Arguments: dim, n, mode, layout, polygon n.
const PHASE_SOURCE = raw"""
using Bramble
using BenchmarkTools
import Bramble: change_points!, D₋ₓ

const DIM = parse(Int, ARGS[1])
const N = Tuple(parse.(Int, split(ARGS[2], ",")))
const SMOKE = ARGS[3] == "smoke"
const UNIFIED = ARGS[4] == "unified"
const NPOLY = Tuple(parse.(Int, split(ARGS[5], ",")))
const SECS = SMOKE ? 0.2 : 1.0
const SAMPLES = SMOKE ? 20 : 200

const FIG = [(0.0, 2.0), (2.0, 0.0), (4.0, 0.0), (6.0, 2.0), (6.0, 3.0), (4.0, 3.0),
    (4.0, 5.0), (2.0, 5.0), (0.0, 3.0)]
const FORM = (u, v) -> innerₕ(u, v) + inner₊(∇ₕ(u), ∇ₕ(v))
const STIFFNESS = (u, v) -> inner₊(∇ₕ(u), ∇ₕ(v))
const FIELD = x -> sin(sum(x))
const BOUNDARY_VALUE = x -> 1 + x[1] * x[2]
const POLYGON_FORM = (u, v) -> innerₕ(-1.0 * Δₕ(u), v)

build_mesh(Ω, n, unif) = UNIFIED ? Bramble._unified_mesh(Ω, n, unif) : mesh(Ω, n, unif)

graded(n, axis, shift) = collect(range(0.0, 1.0; length = n)) .^ (1.2 + 0.2 * axis + shift)
points_set(shift) = DIM == 1 ? graded(N[1], 1, shift) : ntuple(d -> graded(N[d], d, shift), DIM)

# A seeded draw of the points of a non-uniform mesh, so that every arm builds the same one.
function op_construct(Ω, n, unif)
    Bramble._seed_mesh1d_rng!(1)
    return try
        build_mesh(Ω, n, unif)
    finally
        Bramble._unseed_mesh1d_rng!()
    end
end

function op_move!(Ωₕ, sets, k)
    k[] += 1
    change_points!(Ωₕ, sets[1 + k[] % 2])
    return nothing
end

op_gridspace(Ωₕ) = gridspace(Ωₕ)
op_form(W) = form(W, W, FORM)
op_assemble(a) = assemble(a)
op_operator(W) = collect(D₋ₓ(Rₕ(W, FIELD)))

graded_to(n, p) = collect(range(0.0, 1.0; length = n)) .^ p

# The graded points of the `k`th move: the exponent of each axis shifts by a golden-ratio
# sequence in `k`, so no two moves of a run reach the same set.
cycle_exponent(axis, k) = 1.2 + 0.2 * axis + 0.3 * mod(0.6180339887498949 * k, 1.0)
cycle_points(k) = DIM == 1 ? graded_to(N[1], cycle_exponent(1, k)) :
                  ntuple(d -> graded_to(N[d], cycle_exponent(d, k)), DIM)

# The time-stepping loop: move the points, rebuild the space and the form, assemble, apply
# an operator.
function op_cycle(Ωₕ, k)
    k[] += 1
    change_points!(Ωₕ, cycle_points(k[]))
    W = gridspace(Ωₕ)
    A = assemble(form(W, W, FORM))
    return A, collect(D₋ₓ(Rₕ(W, FIELD)))
end

# A ghost mesh built, the physical mesh moved, the padded mesh read (which refreshes it) and
# a form assembled on the ghost space.
function op_ghost(Ωₕ, sets, k)
    G = Bramble.GhostMesh(Ωₕ; ghosts = :boundary)
    op_move!(Ωₕ, sets, k)
    n = length(points(G))
    W = gridspace(Ωₕ; ghosts = :boundary)
    return n, assemble(form(W, W, STIFFNESS))
end

function op_polygon(Ωp, n)
    Bramble._seed_mesh1d_rng!(2)
    Ωₕ = try
        build_mesh(Ωp, n, (false, false))
    finally
        Bramble._unseed_mesh1d_rng!()
    end
    U, V = Bramble.polygon_spaces(Ωₕ, :P, BOUNDARY_VALUE)
    return assemble(form(U, V, POLYGON_FORM))
end

compile_ns() = (t = Base.cumulative_compile_time_ns(); t isa Tuple ? t[1] : t)

# One first call, between two markers of the trace. The barrier keeps inference of the
# caller from compiling `op` before the marker.
function first_call!(firsts, phase, op, args...)
    println(stderr, "#PHASE ", phase)
    flush(stderr)
    c0 = compile_ns()
    t0 = time_ns()
    val = Base.inferencebarrier(op)(args...)
    t1 = time_ns()
    c1 = compile_ns()
    println(stderr, "#PHASE between")
    flush(stderr)
    firsts[phase] = ((t1 - t0) / 1.0e9, (c1 - c0) / 1.0e9)
    return val
end

# The warm run, behind a function barrier: `args` has concrete types here.
function warm(op, args...)
    thunk = () -> op(args...)
    bench = @benchmarkable $thunk() samples = SAMPLES seconds = SECS
    tune!(bench)
    best = minimum(run(bench))
    return time(best) / 1.0e9, memory(best)
end

function run_phases()
    Ω = domain(reduce(×, ntuple(_ -> interval(0.0, 1.0), DIM)))
    unif = ntuple(_ -> false, DIM)
    sets = (points_set(0.15), points_set(0.0))
    Ωp = DIM == 2 ? domain(interval(0.0, 6.0) × interval(0.0, 5.0), :P => polygon(FIG)) : nothing
    firsts = Dict{String, Tuple{Float64, Float64}}()
    Ωₕ = first_call!(firsts, "construct", op_construct, Ω, N, unif)
    first_call!(firsts, "change_points", op_move!, Ωₕ, sets, Ref(0))
    W = first_call!(firsts, "gridspace", op_gridspace, Ωₕ)
    a = first_call!(firsts, "form", op_form, W)
    first_call!(firsts, "assemble", op_assemble, a)
    first_call!(firsts, "operator", op_operator, W)
    first_call!(firsts, "ghost_assemble", op_ghost, Ωₕ, sets, Ref(0))
    DIM == 2 && first_call!(firsts, "polygon_assemble", op_polygon, Ωp, NPOLY)
    first_call!(firsts, "move_cycle", op_cycle, Ωₕ, Ref(0))
    println(stderr, "#PHASE warm")
    flush(stderr)
    # The first calls moved the mesh under the space and the form. The warm runs take a
    # fresh mesh, and the phases that move it come last.
    Ωw = op_construct(Ω, N, unif)
    op_move!(Ωw, sets, Ref(0))
    Ww = op_gridspace(Ωw)
    aw = op_form(Ww)
    plan = Any[("construct", op_construct, (Ω, N, unif)), ("gridspace", op_gridspace, (Ωw,)),
        ("form", op_form, (Ww,)), ("assemble", op_assemble, (aw,)),
        ("operator", op_operator, (Ww,))]
    DIM == 2 && push!(plan, ("polygon_assemble", op_polygon, (Ωp, NPOLY)))
    push!(plan, ("change_points", op_move!, (Ωw, sets, Ref(0))),
        ("ghost_assemble", op_ghost, (Ωw, sets, Ref(0))),
        ("move_cycle", op_cycle, (op_construct(Ω, N, unif), Ref(0))))
    for (phase, op, args) in plan
        s, bytes = Base.invokelatest(warm, op, args...)
        first_s, compile_s = firsts[phase]
        println("ROW\t", phase, "\t", first_s, "\t", compile_s, "\t", s, "\t", bytes)
    end
    return nothing
end

Base.JLOptions().opt_level >= 2 ||
    error("timing needs -O2 or above, got -O$(Base.JLOptions().opt_level)")
UNIFIED && !isdefined(Bramble, :_unified_mesh) &&
    error("this arm is marked :unified, but its Bramble has no Bramble._unified_mesh")
set_zero_subnormals(true)
Base.cumulative_compile_timing(true)
run_phases()
"""

# One Enzyme gradient. Arguments: dim, n, policy, kind, mode, layout.
const AD_SOURCE = raw"""
using Bramble
using Enzyme
using Polyester
using BenchmarkTools
using Random
using SparseArrays
import Bramble: change_points!

const DIM = parse(Int, ARGS[1])
const N = Tuple(parse.(Int, split(ARGS[2], ",")))
const POLICY = ARGS[3] == "CpuPolyester" ? Bramble.CpuPolyester() : Bramble.CpuSerial()
const KIND = ARGS[4]
const MODE = ARGS[5]
const UNIFIED = ARGS[6] == "unified"
const SMOKE = ARGS[7] == "smoke"
const SECS = SMOKE ? 0.2 : 1.0
const SAMPLES = SMOKE ? 10 : 100

alpha(u) = 3 + 1 / (1 + u^2)
graded(n, axis) = collect(range(0.0, 1.0; length = n)) .^ (1.2 + 0.2 * axis)

graded_to(n, p) = collect(range(0.0, 1.0; length = n)) .^ p

# The graded points of the `k`th move: the exponent of each axis shifts by a golden-ratio
# sequence in `k`, so no two moves reach the same set.
cycle_exponent(axis, k) = 1.2 + 0.2 * axis + 0.3 * mod(0.6180339887498949 * k, 1.0)
cycle_points(k) = DIM == 1 ? graded_to(N[1], cycle_exponent(1, k)) :
                  ntuple(d -> graded_to(N[d], cycle_exponent(d, k)), DIM)

function build_mesh(Ω, n, unif)
    return UNIFIED ? Bramble._unified_mesh(Ω, n, unif; backend = backend(policy = POLICY)) :
           mesh(Ω, n, unif; backend = backend(policy = POLICY))
end

function build_mesh(Ω, n)
    return UNIFIED ? Bramble._unified_mesh(Ω, n; backend = backend(policy = POLICY)) :
           mesh(Ω, n; backend = backend(policy = POLICY))
end

# A diffusion form whose coefficient is averaged from four parameters: the gradient flows
# through the field, the form and `assemble`.
function objective_assemble(Ω)
    Bramble._seed_mesh1d_rng!(1234)
    Ωₕ = try
        build_mesh(Ω, N, ntuple(_ -> false, DIM))
    finally
        Bramble._unseed_mesh1d_rng!()
    end
    W = gridspace(Ωₕ)
    B = randn(MersenneTwister(1234), ndofs(W), 4)
    function f(p)
        u = element(W, eltype(p))
        parent(u) .= B * p
        a = form(W, W, (U, V) -> inner₊(map(c -> alpha.(c), Mₕ(u)) * ∇ₕ(U), ∇ₕ(V)))
        return sum(abs2, nonzeros(assemble(a)))
    end
    return f, [0.5 + 0.3 * sin(k) for k in 1:4]
end

# A fresh mesh whose first axis takes the parameters as its points, then one assembly: the
# gradient with respect to the mesh points goes through `change_points!`.
function objective_points(Ω)
    y = graded(N[2], 2)
    function f(x)
        Ωₕ = build_mesh(Ω, N)
        change_points!(Ωₕ, (x, y))
        W = gridspace(Ωₕ)
        a = form(W, W, (u, v) -> inner₊(∇ₕ(u), ∇ₕ(v)))
        return sum(abs2, nonzeros(assemble(a)))
    end
    return f, graded(N[1], 1)
end

# The time-stepping loop: a fresh mesh moved to graded points that change per call, then one
# assembly of a form whose coefficient is built from four parameters.
function objective_cycle(Ω)
    B = randn(MersenneTwister(1234), ndofs(gridspace(build_mesh(Ω, N))), 4)
    k = Ref(0)
    function f(p)
        k[] += 1
        Ωₕ = build_mesh(Ω, N)
        change_points!(Ωₕ, cycle_points(k[]))
        W = gridspace(Ωₕ)
        u = element(W, eltype(p))
        parent(u) .= B * p
        a = form(W, W, (U, V) -> inner₊(map(c -> alpha.(c), Mₕ(u)) * ∇ₕ(U), ∇ₕ(V)))
        return sum(abs2, nonzeros(assemble(a)))
    end
    return f, [0.5 + 0.3 * sin(j) for j in 1:4]
end

reverse_gradient(f, x) = Enzyme.gradient(
    Enzyme.set_runtime_activity(Enzyme.Reverse), Enzyme.Const(f), x)[1]
forward_gradient(f, x) = Enzyme.gradient(
    Enzyme.set_runtime_activity(Enzyme.Forward), Enzyme.Const(f), x)[1]

# The first line of an error, one line, no tabs.
function status_of(e)
    text = try
        sprint(showerror, e)
    catch
        string(typeof(e))
    end
    line = first(split(strip(text), '\n'))
    return first(replace(line, '\t' => ' '), 300)
end

@noinline function first_call(op, args...)
    return try
        t0 = time_ns()
        val = Base.inferencebarrier(op)(args...)
        (; ok = true, status = "ok", first_s = (time_ns() - t0) / 1.0e9, val)
    catch e
        (; ok = false, status = status_of(e), first_s = 0.0, val = nothing)
    end
end

function warm(op, args...)
    thunk = () -> op(args...)
    bench = @benchmarkable $thunk() samples = SAMPLES seconds = SECS
    tune!(bench)
    best = minimum(run(bench))
    return time(best) / 1.0e9, memory(best)
end

function run_ad()
    Ω = domain(reduce(×, ntuple(_ -> interval(0.0, 1.0), DIM)))
    f, x = KIND == "assemble" ? objective_assemble(Ω) :
           KIND == "move_cycle" ? objective_cycle(Ω) : objective_points(Ω)
    op = MODE == "reverse" ? reverse_gradient : forward_gradient
    r = first_call(op, f, x)
    status, warm_s, bytes, norm1 = r.status, 0.0, -1, 0.0
    if r.ok
        norm1 = sum(abs, r.val)
        isfinite(norm1) || (status = "not finite")
        warm_s, bytes = Base.invokelatest(warm, op, f, x)
        status == "ok" || (bytes = -1)
    end
    println("AD\t", status, "\t", r.first_s, "\t", warm_s, "\t", norm1, "\t", bytes)
    return nothing
end

Base.JLOptions().opt_level >= 2 ||
    error("timing needs -O2 or above, got -O$(Base.JLOptions().opt_level)")
UNIFIED && !isdefined(Bramble, :_unified_mesh) &&
    error("this arm is marked :unified, but its Bramble has no Bramble._unified_mesh")
set_zero_subnormals(true)
run_ad()
"""

# --- CLI ------------------------------------------------------------------- #

struct ScriptError <: Exception
    msg::String
end

fail(msg::AbstractString) = throw(ScriptError(msg))

struct Arm
    name::String
    tree::String
    unified::Bool
end

function parse_args(args::Vector{String})
    arms = Arm[]
    opts = Dict{String, Any}("smoke" => false, "ad" => false, "keep" => false,
        "launches" => nothing, "threads" => 1, "workload-arm" => nothing,
        "ad-kind" => nothing,
        "out" => joinpath(@__DIR__, "results", "one_mesh_ab.toml"))
    i = 1
    value(flag) = (i += 1; i <= length(args) || fail("$flag needs a value"); args[i])
    while i <= length(args)
        a = args[i]
        if a == "--arm"
            spec = value(a)
            name, eq, rest = partition(spec, "=")
            isempty(eq) && fail("--arm needs <name>=<tree>[:unified], got $spec")
            unified = endswith(rest, ":unified")
            tree = rstrip(abspath(expanduser(unified ? chop(rest; tail = length(":unified")) : rest)), '/')
            isfile(joinpath(tree, "Project.toml")) || fail("--arm $name: $tree has no Project.toml")
            isfile(joinpath(tree, "Manifest.toml")) ||
                fail("--arm $name: $tree has no Manifest.toml; instantiate the tree first")
            any(x -> x.name == name, arms) && fail("two arms are named $name")
            push!(arms, Arm(String(name), tree, unified))
        elseif a in ("--smoke", "--ad", "--keep")
            opts[a[3:end]] = true
        elseif a in ("--launches", "--threads")
            opts[a[3:end]] = parse(Int, value(a))
        elseif a in ("--workload-arm", "--out", "--ad-kind")
            opts[a[3:end]] = value(a)
        else
            fail("unknown argument: $a")
        end
        i += 1
    end
    isempty(arms) && fail("give at least one --arm <name>=<tree>[:unified]")
    wl = opts["workload-arm"]
    wl === nothing || any(x -> x.name == wl, arms) || fail("--workload-arm $wl names no arm")
    opts["launches"] === nothing && (opts["launches"] = opts["smoke"] ? 1 : 3)
    return arms, opts
end

# `split` at the first `sep`, as `(before, sep, after)`; `sep` is empty when absent.
function partition(s::AbstractString, sep::AbstractString)
    r = findfirst(sep, s)
    r === nothing && return (s, "", "")
    return (s[1:prevind(s, first(r))], sep, s[nextind(s, last(r)):end])
end

function has_unified(tree)
    for (root, _, files) in walkdir(joinpath(tree, "src"))
        for f in files
            endswith(f, ".jl") || continue
            occursin("_unified_mesh", read(joinpath(root, f), String)) && return true
        end
    end
    return false
end

# --- Processes and environments --------------------------------------------- #

median(v) = (s = sort(v); isodd(length(s)) ? s[(end + 1) ÷ 2] : (s[end ÷ 2] + s[end ÷ 2 + 1]) / 2)

struct Env
    dir::String
    depot::String
    third_party::Vector{String}
end

# The temporary environment of one arm: the tree's own manifest with its Bramble entry
# pointed at the tree, and the packages the children load as direct dependencies.
function make_env(arm::Arm, ad::Bool, workload::Bool)
    dir, depot = mktempdir(; cleanup = false), mktempdir(; cleanup = false)
    manifest = TOML.parsefile(joinpath(arm.tree, "Manifest.toml"))
    deps = manifest["deps"]
    project = TOML.parsefile(joinpath(arm.tree, "Project.toml"))
    third_party = sort!([d for d in keys(project["deps"])
                         if haskey(deps, d) && haskey(deps[d][1], "git-tree-sha1")])
    names = ["Bramble", "BenchmarkTools", "SnoopCompileCore", third_party...]
    ad && append!(names, ["Enzyme", "Polyester"])
    for n in unique(names)
        haskey(deps, n) || fail("$(arm.tree)/Manifest.toml has no $n; instantiate the tree")
    end
    ad && append!(names, ["Random", "SparseArrays"])
    deps["Bramble"][1]["path"] = arm.tree
    delete!(manifest, "project_hash")
    open(io -> TOML.print(io, manifest), joinpath(dir, "Manifest.toml"), "w")
    open(joinpath(dir, "Project.toml"), "w") do io
        TOML.print(io, Dict("deps" => Dict(n => deps[n][1]["uuid"] for n in unique(names))))
    end
    workload || write(joinpath(dir, "LocalPreferences.toml"),
        "[Bramble]\nprecompile_workload = false\n")
    return Env(dir, depot, third_party)
end

# One child. Returns its standard output, its standard error and its exit code. A child that
# runs past the timeout is killed. A start and a done line per child go to standard error,
# so a long run shows where it is.
function run_child(env::Env, source_args::Vector{String}, threads::Int; trace::Bool = false,
        label::AbstractString = basename(first(source_args)))
    println(stderr, "[child] start ", label)
    t_start = time()
    out, err = tempname(), tempname()
    cmd = `$(Base.julia_cmd()) --startup-file=no --project=$(env.dir) --threads=$threads
        $(trace ? ["--trace-compile=stderr"] : String[]) $source_args`
    cmd = addenv(cmd,
        "JULIA_DEPOT_PATH" => string(env.depot, ':', joinpath(homedir(), ".julia")),
        "JULIA_PKG_OFFLINE" => "true")
    proc = run(pipeline(ignorestatus(cmd); stdout = out, stderr = err); wait = false)
    timer = Timer(_ -> kill(proc), CHILD_TIMEOUT_S)
    wait(proc)
    close(timer)
    elapsed = round(time() - t_start; digits = 1)
    println(stderr, "[child] done ", label, " (", elapsed, " s, exit ", proc.exitcode, ")")
    result = (; out = read(out, String), err = read(err, String), code = proc.exitcode,
        signal = proc.termsignal)
    rm(out; force = true)
    rm(err; force = true)
    return result
end

# The last lines of a child's standard error, without its `--trace-compile` lines.
function tail(text, n = 30)
    lines = filter(l -> !startswith(l, "precompile("), split(text, '\n'))
    return join(last(lines, n), '\n')
end

function expect_ok(r, what)
    r.code == 0 && r.signal == 0 && return r
    fail("$what failed (exit $(r.code), signal $(r.signal)):\n$(tail(r.err))")
end

# A child that must succeed, labelled by what it does.
function child_ok(env, source_args, threads, what)
    return expect_ok(run_child(env, source_args, threads; label = what), what)
end

function script_file(dir, name, source)
    path = joinpath(dir, name)
    write(path, source)
    return path
end

# The lines `tag\t...` of a child's output, split at the tabs.
function tagged(out, tag)
    return [split(l, '\t')[2:end] for l in split(out, '\n') if startswith(l, tag * "\t")]
end

# --- The trace of a phase child ---------------------------------------------- #

# Per phase: the trace lines in it, and those whose signature mentions Bramble.
function count_instances(trace::AbstractString)
    counts = Dict{String, NamedTuple{(:lines, :instances), Tuple{Int, Int}}}()
    phase = ""
    for line in eachline(IOBuffer(trace))
        if startswith(line, "#PHASE ")
            phase = strip(line[8:end])
            continue
        end
        isempty(phase) && continue
        m = match(r"^precompile\((Tuple\{.*\})\)\s*$", line)
        m === nothing && continue
        c = get(counts, phase, (lines = 0, instances = 0))
        counts[phase] = (lines = c.lines + 1,
            instances = c.instances + occursin("Bramble", m[1]))
    end
    return counts
end

# --- Git and the machine --------------------------------------------------------------- #

function git(tree, args...)
    try
        return strip(read(`git -C $tree $args`, String))
    catch
        return "unknown"
    end
end

# --- Measurement ------------------------------------------------------------------------ #

function measure_package(arm::Arm, env::Env, opts)
    dir = mktempdir(; cleanup = false)
    threads = opts["threads"]
    loads = ["BenchmarkTools", "SnoopCompileCore", env.third_party...]
    warm_deps = script_file(dir, "deps.jl", "using " * join(loads, ", "))
    child_ok(env, [warm_deps], threads, "$(arm.name): precompiling the dependencies")
    load = script_file(dir, "load.jl", LOAD_SOURCE)
    cold = child_ok(env, [load], threads, "$(arm.name): the first using Bramble")
    precompile_s = parse(Float64, only(tagged(cold.out, "LOAD"))[1])
    loads_s = Float64[]
    for _ in 1:max(opts["launches"], 1)
        r = child_ok(env, [load], threads, "$(arm.name): using Bramble")
        push!(loads_s, parse(Float64, only(tagged(r.out, "LOAD"))[1]))
    end
    inval = script_file(dir, "inval.jl", INVALIDATION_SOURCE)
    r = child_ok(env, [inval], threads, "$(arm.name): the invalidations")
    total, edges, meths = parse.(Int, only(tagged(r.out, "INVALIDATIONS")))
    if opts["ad"]
        both = script_file(dir, "ad_deps.jl", "using Bramble, Enzyme, Polyester, BenchmarkTools")
        child_ok(env, [both], threads, "$(arm.name): precompiling Enzyme")
    end
    return Dict{String, Any}("arm" => arm.name, "precompile_s" => precompile_s,
        "load_s" => median(loads_s), "load_s_all" => loads_s, "invalidations" => total,
        "invalidations_edges" => edges, "invalidations_methods" => meths)
end

function measure_phases(arm::Arm, env::Env, dim::Int, opts, dir)
    size = opts["smoke"] ? SIZES.smoke : SIZES.full
    source = script_file(dir, "phases.jl", PHASE_SOURCE)
    args = [source, string(dim), join(size.n[dim], ","), opts["smoke"] ? "smoke" : "full",
        arm.unified ? "unified" : "old", join(size.poly, ",")]
    r = expect_ok(
        run_child(env, args, opts["threads"]; trace = true,
            label = "$(arm.name) phases dim $dim"), "$(arm.name) dim $dim phases")
    counts = count_instances(r.err)
    rows = Dict{String, Any}[]
    for f in tagged(r.out, "ROW")
        phase = f[1]
        c = get(counts, phase, (lines = 0, instances = 0))
        push!(rows,
            Dict{String, Any}("arm" => arm.name, "dim" => dim, "phase" => phase,
                "first_s" => parse(Float64, f[2]), "compile_s" => parse(Float64, f[3]),
                "warm_s" => parse(Float64, f[4]), "warm_bytes" => parse(Int, f[5]),
                "instances" => c.instances, "trace_lines" => c.lines))
    end
    isempty(rows) && fail("$(arm.name) dim $dim printed no ROW:\n$(tail(r.err))")
    return rows
end

# The cases of the AD rows: assembly under both policies and both modes in every dimension,
# one gradient with respect to the mesh points, and the time-stepping loop per dimension and
# policy.
function ad_cases(kind = nothing)
    cases = [(dim, policy, "assemble", mode) for dim in DIMS for policy in POLICIES
             for mode in ("reverse", "forward")]
    push!(cases, (2, "CpuSerial", "mesh_points", "reverse"))
    append!(cases,
        [(dim, policy, "move_cycle", "reverse") for dim in DIMS for policy in POLICIES])
    return kind === nothing ? cases : filter(c -> c[3] == kind, cases)
end

function measure_ad(arm::Arm, env::Env, case, opts, dir)
    dim, policy, kind, mode = case
    size = opts["smoke"] ? SIZES.smoke : SIZES.full
    source = script_file(dir, "ad.jl", AD_SOURCE)
    args = [source, string(dim), join(size.ad[dim], ","), policy, kind, mode,
        arm.unified ? "unified" : "old", opts["smoke"] ? "smoke" : "full"]
    r = run_child(env, args, opts["threads"];
        label = "$(arm.name) ad $dim $policy $kind $mode")
    row = Dict{String, Any}("arm" => arm.name, "kind" => kind, "mode" => mode,
        "policy" => policy, "dim" => dim, "warm_bytes" => -1)
    fields = r.code == 0 && r.signal == 0 ? tagged(r.out, "AD") : []
    if isempty(fields)
        last_line = last(split(strip(r.err), '\n'))
        row["status"] = r.signal != 0 ? "child killed by signal $(r.signal)" :
                        "child exited $(r.code): $(first(last_line, 200))"
        return row
    end
    f = only(fields)
    row["status"] = f[1]
    if f[1] == "ok"
        row["first_s"] = parse(Float64, f[2])
        row["warm_s"] = parse(Float64, f[3])
        row["grad_norm"] = parse(Float64, f[4])
        row["warm_bytes"] = parse(Int, f[5])
    end
    return row
end

# --- Aggregation -------------------------------------------------------------------------- #

function aggregate_rows(launches::Vector{Vector{Dict{String, Any}}})
    out = Dict{String, Any}[]
    for key in unique((r["arm"], r["dim"], r["phase"]) for l in launches for r in l)
        rs = [r for l in launches for r in l if (r["arm"], r["dim"], r["phase"]) == key]
        row = Dict{String, Any}("arm" => key[1], "dim" => key[2], "phase" => key[3],
            "launches" => length(rs))
        for f in ("first_s", "compile_s", "warm_s")
            row[f] = median([r[f] for r in rs])
        end
        for f in ("warm_bytes", "instances", "trace_lines")
            row[f] = round(Int, median([r[f] for r in rs]))
        end
        insts = [r["instances"] for r in rs]
        row["instances_spread"] = maximum(insts) - minimum(insts)
        row["first_s_all"] = [r["first_s"] for r in rs]
        push!(out, row)
    end
    return out
end

function aggregate_ad(launches::Vector{Dict{String, Any}})
    out = Dict{String, Any}[]
    keys_ = unique((r["arm"], r["kind"], r["mode"], r["policy"], r["dim"]) for r in launches)
    for key in keys_
        rs = [r for r in launches if
              (r["arm"], r["kind"], r["mode"], r["policy"], r["dim"]) == key]
        bad = findfirst(r -> r["status"] != "ok", rs)
        row = Dict{String, Any}("arm" => key[1], "kind" => key[2], "mode" => key[3],
            "policy" => key[4], "dim" => key[5], "launches" => length(rs),
            "status" => bad === nothing ? "ok" : rs[bad]["status"])
        if bad === nothing
            for f in ("first_s", "warm_s", "grad_norm")
                row[f] = median([r[f] for r in rs])
            end
            row["warm_bytes"] = round(Int, median([r["warm_bytes"] for r in rs]))
        else
            row["warm_bytes"] = -1
        end
        push!(out, row)
    end
    return out
end

# --- Main -------------------------------------------------------------------------------- #

function main()
    arms, opts = parse_args(collect(ARGS))
    Base.JLOptions().opt_level >= 2 || fail(
        "this script times, and refuses below -O2 (this process runs -O$(Base.JLOptions().opt_level))")
    for arm in arms
        arm.unified && !has_unified(arm.tree) &&
            fail("arm $(arm.name) is marked :unified, but $(arm.tree)/src has no _unified_mesh")
    end
    smoke, ad, launches = opts["smoke"], opts["ad"], opts["launches"]
    println("one_mesh_ab: ", length(arms), " arm(s), ", launches, " launch(es), ",
        smoke ? "smoke" : "full", ad ? ", with AD" : "")
    loadavg_start = Sys.loadavg()
    scratch = mktempdir(; cleanup = false)
    envs = Dict{String, Env}()
    try
        for arm in arms
            envs[arm.name] = make_env(arm, ad, arm.name == opts["workload-arm"])
        end
        packages = Dict{String, Any}[]
        for arm in arms
            println("[", arm.name, "] precompile, load, invalidations")
            p = measure_package(arm, envs[arm.name], opts)
            p["precompile_workload"] = arm.name == opts["workload-arm"]
            push!(packages, p)
        end
        row_launches = Vector{Dict{String, Any}}[]
        ad_launches = Dict{String, Any}[]
        for launch in 1:launches
            for arm in arms, dim in DIMS

                println("[", arm.name, "] launch ", launch, ", dim ", dim)
                push!(row_launches, measure_phases(arm, envs[arm.name], dim, opts, scratch))
            end
            ad || continue
            for arm in arms, case in ad_cases(opts["ad-kind"])

                println("[", arm.name, "] launch ", launch, ", AD ", case)
                push!(ad_launches, measure_ad(arm, envs[arm.name], case, opts, scratch))
            end
        end
        size = smoke ? SIZES.smoke : SIZES.full
        meta = Dict{String, Any}("mode" => smoke ? "smoke" : "full", "uniform" => false,
            "precompile_workload" => false,
            "workload_arm" => something(opts["workload-arm"], ""),
            "opt_level" => Base.JLOptions().opt_level, "julia" => string(VERSION),
            "threads" => opts["threads"], "launches" => launches, "ad" => ad,
            "BRAMBLE_TIMING_NOISY" => get(ENV, "BRAMBLE_TIMING_NOISY", "unset"),
            "BRAMBLE_JULIA_TIMING" => get(ENV, "BRAMBLE_JULIA_TIMING", "unset"),
            "loadavg_start" => collect(loadavg_start), "loadavg_end" => collect(Sys.loadavg()),
            "script_sha" => git(@__DIR__, "hash-object", @__FILE__),
            "date" => string(Dates.now()), "cpu" => Sys.CPU_NAME,
            "n_1d" => collect(size.n[1]), "n_2d" => collect(size.n[2]),
            "n_3d" => collect(size.n[3]), "n_polygon" => collect(size.poly),
            "n_ad_1d" => collect(size.ad[1]), "n_ad_2d" => collect(size.ad[2]),
            "n_ad_3d" => collect(size.ad[3]))
        data = Dict{String, Any}("meta" => meta,
            "arm" => [Dict{String, Any}("name" => a.name, "tree" => a.tree,
                 "commit" => git(a.tree, "rev-parse", "HEAD"),
                 "dirty" => !isempty(git(a.tree, "status", "--porcelain",
                     "--untracked-files=no")),
                 "unified" => a.unified,
                 "precompile_workload" => a.name == opts["workload-arm"])
             for a in arms],
            "row" => aggregate_rows(row_launches), "package" => packages)
        ad && (data["ad"] = aggregate_ad(ad_launches))
        mkpath(dirname(abspath(opts["out"])))
        open(io -> TOML.print(io, data; sorted = true), opts["out"], "w")
        println("wrote ", opts["out"])
    finally
        if opts["keep"]
            println("kept ", scratch, " and ", join((e.dir for e in values(envs)), ", "))
        else
            rm(scratch; recursive = true, force = true)
            for e in values(envs)
                rm(e.dir; recursive = true, force = true)
                rm(e.depot; recursive = true, force = true)
            end
        end
    end
    return nothing
end

try
    main()
catch e
    e isa ScriptError || rethrow()
    println(stderr, "ERROR: ", e.msg)
    exit(1)
end
