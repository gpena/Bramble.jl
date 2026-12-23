module ExtEnzymeThreadTeamsOneThreadTests

# `CpuThreadTeams` at one thread under Enzyme and DifferentiationInterface (gpena/Bramble.jl
# #1555). At one thread a plain run takes the serial algorithm, but under Enzyme
# `EnzymeCore.within_autodiff()` (`_differentiating`, src/utils/team.jl) folds the
# one-thread branches to the threaded route, so a gradient still goes through the team
# hooks' rules.
# Each `THREADED_CASES` entry of test/ext/enzyme_policy_cases.jl runs in a child process at
# `--threads=1` under the team, in reverse, forward and `:di_reverse`, and must match
# ForwardDiff to 1e-10. Which rule ran is not asserted: test/ext/enzyme_threadteams_ext.jl
# does that at two threads. Enzyme is not in test/Project.toml. Load it first through a
# temporary environment (enzyme_policy_cases.jl says how). Without it the file runs nothing.

using Test
using Bramble
using ThreadTeams
using ..TestUtils: _have

const RUN_ENZYME = _have(:Enzyme)
RUN_ENZYME && @eval using Enzyme

# enzyme_policy_cases.jl refuses to load below two threads, which is right for the files that
# ask a threaded policy for a rule. Here the child runs at one thread on purpose, so the
# include drops that one guard (a `||` whose test reads `nthreads`) from the module.
const INCLUDE_UNGUARDED = raw"""
    function _drop_thread_guard(ex)
        ex isa Expr || return ex
        if ex.head === :block
            keep = filter(a -> !(a isa Expr && a.head === :(||) && occursin("nthreads", string(a.args[1]))),
                ex.args)
            return Expr(:block, map(_drop_thread_guard, keep)...)
        end
        return Expr(ex.head, map(_drop_thread_guard, ex.args)...)
    end
    _include_unguarded(m, path) = Base.include(_drop_thread_guard, m, path)
    """

RUN_ENZYME && include_string(@__MODULE__, INCLUDE_UNGUARDED)
RUN_ENZYME && _include_unguarded(@__MODULE__, joinpath(@__DIR__, "enzyme_policy_cases.jl"))

# The modes each case runs: reverse and forward by direct Enzyme or DifferentiationInterface,
# and DifferentiationInterface's reverse.
const MODES = (:reverse, :forward, :di_reverse)

# The source of one child: the harness loaded unguarded, then one `CASE_RESULT` line per mode.
# `CASE_THREADS` reports the child's thread count, so a child that did not start at one
# thread cannot pass for one that did. The rule is `nothing`: a mode is judged on its
# gradient alone.
function _child_source(hook, modes)
    return """
        _e = mktempdir()
        write(joinpath(_e, "Project.toml"), $(repr(EnzymePolicyCases.ENZYME_TOML)))
        push!(LOAD_PATH, _e)
        using Bramble, Polyester, ThreadTeams, Enzyme, ForwardDiff
        $INCLUDE_UNGUARDED
        _include_unguarded(Main, $(repr(EnzymePolicyCases.HARNESS_PATH)))
        println("CASE_THREADS ", Threads.nthreads())
        for m in $(repr(Tuple(modes)))
            r = EnzymePolicyCases.evaluate(EnzymePolicyCases.case($(repr(hook)));
                policy = Bramble.CpuThreadTeams(), mode = m, rule = nothing)
            println("CASE_RESULT ", m, " ", r.status, " ", r.relerr)
            isempty(r.error) || println("CASE_ERROR ", m, ": ", r.error)
            flush(stdout)
        end
        """
end

# One child at `--threads=1`, the parent's project and optimisation level. Returns its exit
# code, its thread count and each mode's `(status, relerr)`; a mode it did not reach is
# missing. A child that fails warns with the tail of its output.
function _run_child(hook, modes)
    opt = max(Base.JLOptions().opt_level, 0)
    cmd = `$(Base.julia_cmd()) --startup-file=no --project=$(Base.active_project()) --threads=1 --optimize=$opt -e $(_child_source(hook, modes))`
    println(stderr, "    ⋯ CpuThreadTeams, 1 thread, $hook  $(join(modes, ", "))")
    flush(stderr)
    t = time()
    out = IOBuffer()
    p = run(pipeline(ignorestatus(cmd); stdout = out, stderr = out))
    text = String(take!(out))
    threads = 0
    results = Dict{Symbol, @NamedTuple{status::Symbol, relerr::Float64}}()
    for line in split(text, '\n')
        if startswith(line, "CASE_THREADS ")
            threads = parse(Int, split(line)[2])
        elseif startswith(line, "CASE_RESULT ")
            mode, status, relerr = split(line)[2:4]
            results[Symbol(mode)] = (status = Symbol(status), relerr = parse(Float64, relerr))
        elseif startswith(line, "CASE_ERROR ")
            @warn "child for $hook, $(line[12:end])"
        end
    end
    ok = p.exitcode == 0 && p.termsignal == 0 && all(m -> haskey(results, m), modes) &&
         all(r -> r.status === :ok, values(results))
    ok || @warn "child for $hook: exit code $(p.exitcode), signal $(p.termsignal)" tail=last(text, 2000)
    println(stderr, "    $(ok ? "✓" : "✗") $hook  $(round(Int, time() - t)) s")
    flush(stderr)
    return p.exitcode, threads, results
end

# The ghost matrix-free case takes the longest to compile, 95 minutes of the 158 of
# test/ext/enzyme_threadteams_ext.jl at two threads, so each of its modes runs in a child of
# its own to keep the peak at one mode's.
const SEPARATE = ("_threaded_ghost_mf",)

@testset "Enzyme and DI, team at one thread" begin
    if RUN_ENZYME
        for c in EnzymePolicyCases.THREADED_CASES
            @testset "$(c.hook)" begin
                groups = c.hook in SEPARATE ? [(m,) for m in MODES] : [MODES]
                for g in groups
                    code, threads, results = _run_child(c.hook, g)
                    @test code == 0
                    @test threads == 1
                    for m in g
                        @test haskey(results, m)
                        haskey(results, m) || continue
                        @test results[m].status === :ok
                    end
                end
            end
        end
    end
end

end # module
