# Every AD mode under the four execution policies, timed in one process (#1395).
#
#     julia --project=test --threads=N benchmark/policy_parity_ad.jl \
#         [--machine NAME] [--phase NAME] [--scale full|smoke] [--hooks a,b] [--dir DIR]
#
# N is 2 or 4: test/ext/enzyme_policy_cases.jl refuses to load on one thread. Enzyme is not
# in test/Project.toml (CI installs it weekly on purpose), so `push_enzyme_env!` puts a
# temporary environment on `LOAD_PATH` first, holding Enzyme and a copy of the root
# Manifest, as benchmark/enzyme_policy_census.jl does; Enzyme resolves to the root's pin.
#
# A row is one case and one mode. The cases are the builders `policy -> (f, x)` of
# `CASES`, `THREADED` and `THREADED_CASES` in enzyme_policy_cases.jl, plus the "gradient
# workload", a misfit through `assemble` and `pde_solve` on a 2D graded mesh, its diffusion
# coefficient from 4 parameters (the gradient docs/notes/threadteams_policy.md timed). The
# modes in `MODES` are ForwardDiff's gradient, Enzyme's forward and reverse gradients called
# directly, and DifferentiationInterface's forward and reverse ones on Enzyme. Per row, for
# each policy: the time of every run (`policy_parity_common.jl`'s protocol), the warm bytes,
# and the worst relative error against ForwardDiff under CpuSerial.
#
# A mode that throws under a policy is not a crash: the row gets `status = "error"` and the
# first line of the error, and the policies that ran are still timed. A gradient off the
# ForwardDiff one by more than `TOL` is an error too. Cases left out go to `[omitted]` with
# the reason: a case whose builder an earlier row already ran, and, at `--scale smoke`, all
# but `SMOKE_HOOKS` (every case costs one Enzyme compile per policy and mode).
#
# `check(family)` is what the S3.x probes call: it throws unless Enzyme's forward and reverse
# gradients match ForwardDiff under CpuSerial, CpuThreaded and CpuThreadTeams on every builder
# of `FAMILIES[family]`.
#
# Does nothing on `include` beyond loading Enzyme: only a run as a script reads the command
# line.

isdefined(Main, :PolicyParityCommon) ||
    Base.include(Main, joinpath(@__DIR__, "policy_parity_common.jl"))

module PolicyParityAD

export push_enzyme_env!, check, measure, FAMILIES, MODES

const ROOT = dirname(@__DIR__)
const ENZYME_UUID = "7da242da-08ed-463a-9acd-ee780be4f1d9"
const ENZYME_ENV = Ref("")

"""
    push_enzyme_env!() -> String

Put a temporary environment holding Enzyme, with a copy of the root Manifest, on
`LOAD_PATH`, and return its folder. A second call returns the same folder and pushes
nothing.
"""
function push_enzyme_env!()
    dir = ENZYME_ENV[]
    !isempty(dir) && dir in LOAD_PATH && return dir
    dir = mktempdir()
    write(joinpath(dir, "Project.toml"), "[deps]\nEnzyme = \"$ENZYME_UUID\"\n")
    cp(joinpath(ROOT, "Manifest.toml"), joinpath(dir, "Manifest.toml"))
    push!(LOAD_PATH, dir)
    ENZYME_ENV[] = dir
    return dir
end

push_enzyme_env!()

using Bramble
using Bramble: CpuSerial, CpuThreaded, CpuThreadTeams, divₕ!, v_cycle!
using Enzyme: Enzyme
using ForwardDiff: ForwardDiff
import DifferentiationInterface as DI
using Polyester: Polyester
using Random: MersenneTwister, randn
using ThreadTeams: ThreadTeams
using Main.PolicyParityCommon

Base.include(@__MODULE__, joinpath(ROOT, "test", "ext", "enzyme_policy_cases.jl"))
const E = EnzymePolicyCases

const SCRIPT = "policy_parity_ad"
const TOL = E.TOL
const MODES = (:forwarddiff, :enzyme_forward, :enzyme_reverse, :di_forward, :di_reverse)
const GRADIENT = "gradient workload"
const SMOKE_HOOKS = ("_batch_dot", GRADIENT)
const ERROR_CHARS = 400

_policy(name::AbstractString) = getfield(Bramble, Symbol(name))()
_policy(p) = p

# ---------------------------------------------------------------------------------------
# The gradient of each mode, behind a `Val` so that one mode compiles only its own
# derivative (enzyme_policy_cases.jl's `_gradient` does the same).

_di(mode) = DI.AutoEnzyme(; mode = Enzyme.set_runtime_activity(mode),
    function_annotation = Enzyme.Const)

_grad(::Val{:forwarddiff}, f, x) = ForwardDiff.gradient(f, x)
function _grad(::Val{:enzyme_forward}, f, x)
    return Enzyme.gradient(Enzyme.set_runtime_activity(Enzyme.Forward), Enzyme.Const(f), x)[1]
end
function _grad(::Val{:enzyme_reverse}, f, x)
    return Enzyme.gradient(Enzyme.set_runtime_activity(Enzyme.Reverse), Enzyme.Const(f), x)[1]
end
_grad(::Val{:di_forward}, f, x) = DI.gradient(f, _di(Enzyme.Forward), x)
_grad(::Val{:di_reverse}, f, x) = DI.gradient(f, _di(Enzyme.Reverse), x)

# ---------------------------------------------------------------------------------------
# Builders enzyme_policy_cases.jl has no case for

# A 2D mesh whose axis d has the nodes t^(1 + d/4) on [0, 1], as the #854 table's
# `graded_mesh`, on `policy`.
function _graded(policy, n::NTuple{2, Int})
    Ω = mesh(domain(interval(0.0, 1.0) × interval(0.0, 1.0)), n, (false, false);
        backend = backend(policy = policy))
    Bramble.change_points!(Ω, ntuple(d -> range(0.0, 1.0; length = n[d]) .^ (1 + 0.25d), 2))
    return Ω
end

# `divₕ!` on a non-uniform 11 x 9 mesh, both components from the parameters: the harness's
# `_divergence_case`, which adds both directions into one output.
function build_divh(policy)
    W = E._divergence_space(policy)
    f(p) = E._divergence_case(p, W, divₕ!)
    return f, E._start()
end

_diffusion_form(W) = form(W, W, (u, v) -> innerₕ(u, v) + inner₊(∇ₕ(u), ∇ₕ(v)))

# One V-cycle from zero for a right-hand side of the parameters, on the table's 2D multigrid
# mesh (17 x 9, graded, three levels). The preconditioner is built outside `f`.
function build_vcycle(policy)
    Ω = _graded(policy, (17, 9))
    P = gmg_preconditioner(_diffusion_form, Ω; levels = 3)
    n = npoints(Ω)
    B = randn(MersenneTwister(E.SEED), n, E.NPARAM)
    function f(p)
        x = zeros(eltype(p), n)
        v_cycle!(x, P, B * p)
        return sum(abs2, x)
    end
    return f, E._start()
end

# The gradient workload: κ = 2 + B p / 5 on an n x n graded mesh, the misfit of the solution
# of -div(κ ∇u) = 1 + x y with homogeneous Dirichlet conditions against a fixed field.
function build_gradient(policy, n::Int)
    W = gridspace(_graded(policy, (n, n)))
    B = randn(MersenneTwister(E.SEED), ndofs(W), E.NPARAM)
    l = form(W, v -> innerₕ(Rₕ(W, x -> 1 + x[1] * x[2]), v))
    obs = [0.01 * cos(i) for i in 1:ndofs(W)]
    function f(p::AbstractVector{T}) where {T}
        κ = element(W, T)
        parent(κ) .= 2.0 .+ 0.2 .* (B * p)
        a = form(W, W, (u, v) -> inner₊(κ * ∇ₕ(u), ∇ₕ(v)))
        A, F = assemble(a, l; dirichlet = :boundary => x -> 0.0)
        return sum(abs2, pde_solve(A, F) .- obs)
    end
    return f, E._start()
end

# The mesh side of the gradient workload: the note's 129² at full scale.
gradient_side(scale::Symbol) = scale === :full ? 129 : 17

"""
    FAMILIES

S1.1's family symbol => the builders `(name, build)` `check` differentiates. `:divh` and
`:vcycle` use this file's `build_divh` and `build_vcycle`; the rest are cases of
enzyme_policy_cases.jl. `:other` (factorisations and their solves) has none.
"""
const FAMILIES = let c = h -> (name = h, build = E.case(h).build)
    Dict{Symbol, Vector{NamedTuple{(:name, :build)}}}(
        :divh => [(name = "divₕ!", build = build_divh), c("_batch_difference_engine!"),
            c("_batch_average_engine!"), c("_batch_centered_average_engine!"),
            c("_batch_run_bands!")],
        :bilinear => [c("_batch_bilinear_band_replay!"), c("_batch_bilinear_colour_replay!")],
        :linear => [c("_batch_linear_band_sweep!"), c("_batch_linear_colour_sweep!")],
        :fills => [c("_batch_for!"), c("_batch_axis_for!"), c("_batch_scatter_for!"),
            c("_batch_broadcast!")],
        :reductions => [c("_batch_dot"), c("_threaded_dot_line"), c("_batch_dot_masked")],
        :matrix_free => [c("_batch_mf_bands!"), c("_batch_kron_lines!")],
        :ghost => [c("_threaded_ghost_backward"), c("_threaded_ghost_star"),
            c("_threaded_ghost_mf")],
        :vcycle => [(name = "v_cycle!", build = build_vcycle)],
        :semidiscrete => [c("_batch_csr_spmv!"), c("_team_csr_spmv")])
end

# ---------------------------------------------------------------------------------------
# One row

_relerr(g, ref) = maximum(abs, g .- ref) / max(maximum(abs, ref), floatmin(Float64))

function _first_line(err)
    text = try
        sprint(showerror, err)
    catch
        return "$(typeof(err)) (its message could not be printed)"
    end
    lines = filter(!isempty, strip.(split(text, '\n')))
    return first(filter(isprint, isempty(lines) ? string(typeof(err)) : first(lines)),
        ERROR_CHARS)
end

function _builder(hook::AbstractString; scale::Symbol = :full)
    hook == GRADIENT ? (p -> build_gradient(p, gradient_side(scale))) : E.case(hook).build
end

# The mode names `measure` takes besides `MODES`: enzyme_policy_cases.jl's `:reverse` and
# `:forward`, Enzyme's direct gradients.
const MODE_ALIASES = Dict(:reverse => :enzyme_reverse, :forward => :enzyme_forward)

_mode(mode::Symbol) = get(MODE_ALIASES, mode, mode)

_policy_name(name::AbstractString) = String(name)
_policy_name(p) = String(nameof(typeof(p)))

"""
    measure(hook; policies = POLICY_NAMES, mode = :enzyme_reverse, scale = :full) -> NamedTuple

The case `hook` (a hook of enzyme_policy_cases.jl, or "gradient workload") differentiated in
`mode` (one of `MODES`, or `:reverse` and `:forward` for Enzyme's direct gradients) under
each of `policies` (policy objects or their names). Returns `status` ("ok" when every policy
ran and agreed with ForwardDiff under CpuSerial to `TOL`, else "error"), the first `error`,
and, keyed by the policy's type name as a `Symbol`: `times` (microseconds per run), `bytes`
(the warm bytes of one gradient call) and `relerr`. `times` and `bytes` hold only the
policies whose gradient ran. `row` is the same result as `run` writes it.
"""
function measure(hook::AbstractString; kwargs...)
    row = measure_row(hook; kwargs...)
    sym(d) = Dict(Symbol(k) => v for (k, v) in d)
    return (status = row["status"], error = row["error"], times = sym(get(row, "runs_us", ())),
        bytes = sym(get(row, "bytes", ())), relerr = sym(row["relerr"]), row = row)
end

# One row of `run`'s file, with `String` keys: `measure`'s result before it is keyed by
# `Symbol`.
function measure_row(hook::AbstractString; policies = POLICY_NAMES,
        mode::Symbol = :enzyme_reverse, scale::Symbol = :full)
    mode = _mode(mode)
    mode in MODES || throw(ArgumentError("mode must be one of $MODES, got :$mode"))
    build = _builder(hook; scale)
    params = scale_params(scale)
    f0, x0 = build(CpuSerial())
    ref = ForwardDiff.gradient(f0, x0)
    names = String[]
    calls = Call[]
    status = Dict{String, Any}()
    relerr = Dict{String, Any}()
    first_error = ""
    for policy in policies
        name = _policy_name(policy)
        why = try
            f, x = build(_policy(policy))
            call = Call((_grad, Val(mode), f, x))
            r = _relerr(call(), ref)
            relerr[name] = r
            push!(names, name)
            push!(calls, call)
            isfinite(r) && r <= TOL ? "" : "gradient off ForwardDiff by $r relative"
        catch err
            err isa InterruptException && rethrow()
            relerr[name] = NaN
            _first_line(err)
        end
        status[name] = isempty(why) ? "ok" : "error"
        if !isempty(why) && isempty(first_error)
            first_error = "$name: $why"
        end
    end
    row = Dict{String, Any}("case" => hook, "mode" => String(mode), "policy_status" => status,
        "relerr" => relerr, "error" => first_error)
    try
        GC.gc()
        thunks = Tuple(calls)
        row["bytes"] = Dict(names[k] => bytes_of(thunks[k]) for k in eachindex(names))
        if !isempty(thunks)
            times, order = paired_times(thunks; params.runs, params.budget, params.samples)
            row["runs_us"] = Dict(names[k] => [t[k] for t in times] for k in eachindex(names))
            row["order"] = [[names[k] for k in o] for o in order]
        else
            row["runs_us"] = Dict{String, Any}()
        end
    catch err
        err isa InterruptException && rethrow()
        isempty(first_error) && (first_error = "timing: " * _first_line(err))
        row["error"] = first_error
    end
    ok = isempty(first_error) && length(names) == length(policies)
    row["status"] = ok ? "ok" : "error"
    row["agrees_forwarddiff"] = ok
    team = findfirst(==("CpuThreadTeams"), names)
    if ok && team !== nothing && haskey(row, "runs_us")
        t = row["runs_us"]
        row["ratios"] = Dict("team_over_" * lowercase(n[4:end]) =>
                                 t["CpuThreadTeams"] ./ t[n] for n in names if n != "CpuThreadTeams")
    end
    return row
end

# ---------------------------------------------------------------------------------------
# The run

default_dir() = joinpath(ROOT, "benchmark", "results")

# The versions of the AD packages in this process, for `[meta]`.
function _versions()
    return Dict{String, Any}(
        "Enzyme" => string(pkgversion(Enzyme)), "ForwardDiff" => string(pkgversion(ForwardDiff)),
        "DifferentiationInterface" => string(pkgversion(DI)),
        "Bramble" => string(pkgversion(Bramble)))
end

# Every case `run` covers, the gradient workload first, each hook once.
all_hooks() = [GRADIENT; [c.hook for c in (E.CASES..., E.THREADED..., E.THREADED_CASES...)]]

"""
    run(; scale = :full, phase = "run", machine = nothing, hooks = nothing, modes = MODES, dir) -> path

Measure every case in every mode and write `policy_parity_ad_<machine>-<os>_<n>t_<phase>.toml`
into `dir`, returning its path. `hooks` (names) keeps part of the cases; at `scale = :smoke`
only `SMOKE_HOOKS` run. A case whose builder an earlier case already ran is omitted with the
name of that case.
"""
function run(; scale::Symbol = :full, phase::AbstractString = "run",
        machine::Union{Nothing, AbstractString} = nothing, hooks = nothing, modes = MODES,
        dir::AbstractString = default_dir())
    Threads.nthreads() >= 2 ||
        error("the AD harness runs at 2 or 4 threads, got $(Threads.nthreads())")
    scale_params(scale)
    load1 = Sys.loadavg()[1]
    rows = Dict{String, Any}[]
    omitted = Dict{String, Any}()
    seen = Dict{Any, String}()
    todo = String[]
    for h in all_hooks()
        b = h == GRADIENT ? build_gradient : E.case(h).build
        if hooks !== nothing && !(h in hooks)
            omitted[h] = "not selected (hooks = $(join(hooks, ", ")))"
        elseif scale === :smoke && !(h in SMOKE_HOOKS)
            omitted[h] = "not measured at scale smoke: one Enzyme compile per policy and mode"
        elseif haskey(seen, b)
            omitted[h] = "same builder as $(seen[b]), measured there"
        else
            seen[b] = h
            push!(todo, h)
        end
    end
    n = length(todo) * length(modes)
    k = 0
    for h in todo, mode in modes

        k += 1
        t = @elapsed row = try
            measure_row(h; mode, scale)
        catch err
            err isa InterruptException && rethrow()
            Dict{String, Any}("case" => h, "mode" => String(mode), "status" => "error",
                "error" => "build: " * _first_line(err), "agrees_forwarddiff" => false)
        end
        push!(rows, row)
        println(stderr, "[$k/$n] $h $mode ", row["status"], " ", round(t; digits = 1), " s",
            isempty(row["error"]) ? "" : ": " * row["error"])
        flush(stderr)
    end
    m = meta(; script = SCRIPT, phase, scale, load1_start = load1, machine)
    m["versions"] = _versions()
    m["tol"] = TOL
    data = Dict{String, Any}("meta" => m, "rows" => rows)
    isempty(omitted) || (data["omitted"] = omitted)
    return write_toml(output_path(SCRIPT, m; dir), data)
end

# ---------------------------------------------------------------------------------------
# The check S3.x probes call

"""
    check(family::Symbol)

Throw unless, on every builder of `FAMILIES[family]`, Enzyme's forward and reverse gradients
under CpuSerial, CpuThreaded and CpuThreadTeams match ForwardDiff's under CpuSerial to `TOL`
relative. The error lists every builder, policy and mode that failed. A family missing from
`FAMILIES`, or one with no builders, throws an `ArgumentError`.
"""
function check(family::Symbol)
    haskey(FAMILIES, family) ||
        throw(ArgumentError("no family :$family; have $(sort(collect(keys(FAMILIES))))"))
    isempty(FAMILIES[family]) && throw(ArgumentError("family :$family has no builders"))
    failures = String[]
    for c in FAMILIES[family]
        f0, x0 = c.build(CpuSerial())
        ref = ForwardDiff.gradient(f0, x0)
        for policy in (CpuSerial(), CpuThreaded(), CpuThreadTeams())
            f, x = c.build(policy)
            for mode in (:enzyme_forward, :enzyme_reverse)
                why = try
                    r = _relerr(_grad(Val(mode), f, x), ref)
                    isfinite(r) && r <= TOL ? "" : "relerr $r"
                catch err
                    err isa InterruptException && rethrow()
                    _first_line(err)
                end
                isempty(why) ||
                    push!(failures, "$(c.name) under $(nameof(typeof(policy))), $mode: $why")
            end
        end
    end
    isempty(failures) ||
        error("check(:$family) failed on $(length(failures)) cell(s):\n" * join(failures, "\n"))
    return nothing
end

# ---------------------------------------------------------------------------------------
# The script

function main(args)
    a = parse_args(args)
    hooks = haskey(a, "hooks") ? String.(split(a["hooks"], ',')) : nothing
    path = run(; scale = Symbol(get(a, "scale", "full")), phase = get(a, "phase", "run"),
        machine = get(a, "machine", nothing), hooks, dir = get(a, "dir", default_dir()))
    println(path)
    return path
end

end # module

if abspath(PROGRAM_FILE) == @__FILE__
    PolicyParityAD.main(ARGS)
end
