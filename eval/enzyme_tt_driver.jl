# eval/enzyme_tt_driver.jl: Enzyme, directly and through DifferentiationInterface, through the
# ThreadTeams hooks (S5.2, gpena/Bramble.jl#1125).
#
#     julia --startup-file=no --threads=4 --project=<env> eval/enzyme_tt_driver.jl [hook...]
#
# Each case of `test/ext/enzyme_policy_cases.jl` (`CASES` and `CAPTURES`, a copy that loads
# BrambleThreadTeams in place of Polyester) runs in a child process of its own, since one
# case's Enzyme compile can peak near 7 GB. The child takes the gradient under `CpuPolyester`,
# which runs on the team, in the modes `:reverse` (Enzyme directly), `:di_reverse` and
# `:forward` (through DifferentiationInterface), each against ForwardDiff under the same
# policy; and it prints how far that oracle is from ForwardDiff under `CpuSerial`. Polyester is
# not loaded, so `BrambleEnzymePolyesterExt` is not either: the only rules between Enzyme and
# the team are ThreadTeams' own. The child asserts that.
#
# With `S52_AD_POLICY=CpuThreaded` it runs the `THREADED` cases under `CpuThreaded` instead,
# with `eval/threaded_on_teams.jl` included: `CpuThreaded` on the team, Bramble's own
# `BrambleEnzymeExt` rules for its runners still in place.
const HARNESS = joinpath(@__DIR__, "enzyme_policy_cases_tt.jl")
const POLICY = get(ENV, "S52_AD_POLICY", "CpuPolyester")
# `S52_MODES` (comma-separated) restricts the modes, `reverse,di_reverse,forward` by default.
const MODES = Tuple(Symbol.(split(get(ENV, "S52_MODES", "reverse,di_reverse,forward"), ',')))
const EXTRA = POLICY == "CpuThreaded" ?
              "Base.include(Main, $(repr(joinpath(@__DIR__, "threaded_on_teams.jl"))))" : ""

function child_source(hook)
    return """
        using Bramble, BrambleThreadTeams, Enzyme, ForwardDiff
        import DifferentiationInterface as DI
        Base.get_extension(Bramble, :BrambleEnzymePolyesterExt) === nothing ||
            error("BrambleEnzymePolyesterExt is loaded")
        println("EXT BrambleEnzymeExt loaded: ", Base.get_extension(Bramble, :BrambleEnzymeExt) !== nothing)
        $(EXTRA)
        Base.include(Main, $(repr(HARNESS)))
        C = EnzymePolicyCases
        c = C.case($(repr(hook)))
        fs, xs = c.build(Bramble.CpuSerial())
        gs = DI.gradient(fs, DI.AutoForwardDiff(), xs)
        ft, xt = c.build(Bramble.$(POLICY)())
        gt = DI.gradient(ft, DI.AutoForwardDiff(), xt)
        println("ORACLE ", $(repr(hook)), " ", C._relerr(gt, gs))
        X = Base.get_extension(Bramble, :BrambleEnzymeExt)
        entries() = sum(values(X._ENTRIES); init = 0)
        for m in $(MODES)
            e0 = entries()
            t = @elapsed r = C.evaluate(c; policy = Bramble.$(POLICY)(), mode = m)
            println("CASE_RESULT ", $(repr(hook)), " ", m, " ", r.status, " ", r.relerr, " ",
                round(t; digits = 1), " bramble_rule_entries ", entries() - e0)
            isempty(r.error) || println("CASE_ERROR ", m, ": ", r.error)
            flush(stdout)
        end
        """
end

Base.include(Main, HARNESS)
hooks = !isempty(ARGS) ? ARGS : POLICY == "CpuThreaded" ?
        [c.hook for c in EnzymePolicyCases.THREADED] :
        [c.hook for c in (EnzymePolicyCases.CASES..., EnzymePolicyCases.CAPTURES...)]
julia = Base.julia_cmd()
for hook in hooks
    cmd = `$julia --startup-file=no --project=$(Base.active_project()) --threads=$(Threads.nthreads()) -e $(child_source(hook))`
    out = IOBuffer()
    p = run(pipeline(ignorestatus(cmd); stdout = out, stderr = out))
    text = String(take!(out))
    for line in split(text, '\n')
        any(k -> startswith(line, k), ("CASE_", "ORACLE", "EXT")) && println(line)
    end
    success(p) || println("CHILD_FAILED ", hook, " exit ", p.exitcode, " signal ", p.termsignal, "\n", last(text, 1500))
    flush(stdout)
end
