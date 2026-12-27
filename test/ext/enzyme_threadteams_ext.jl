module ExtEnzymeThreadTeamsExtTests

# BrambleEnzymeExt's rules under `CpuThreadTeams` (gpena/Bramble.jl#1293): the cases of
# `CpuThreaded`'s entries run again on the team, each entering the team's rule. Split out of
# test/ext/enzyme_threaded_ext.jl so the two run on separate `ad-*` shards, because together
# they took Weekly's `ad-3` past 3.5 hours. Enzyme is not in test/Project.toml. Load it first
# through a temporary environment (test/ext/enzyme_policy_cases.jl says how), with at least
# 2 threads. Without it the file runs nothing.

using Test
using Bramble
using ThreadTeams
using Base.ScopedValues: @with
using ..TestUtils: _have, THREADTEAMS_GHOST_MF_SHARD, TEST_SHARD

const RUN_ENZYME = _have(:Enzyme) && Threads.nthreads() >= 2
RUN_ENZYME && @eval using Enzyme
RUN_ENZYME && include(joinpath(@__DIR__, "enzyme_policy_cases.jl"))
RUN_ENZYME && include(joinpath(@__DIR__, "enzyme_lane_cases.jl"))

# On Weekly the `_threaded_ghost_mf` case runs on `THREADTEAMS_GHOST_MF_SHARD`, about 95 of
# the file's 158 minutes, and every other case on `ad-11` (test/TestUtils.jl). Another shard,
# or none, runs them all. `BRAMBLE_THREADTEAMS_PART` (1 or 2) then halves the cases of each
# list: part 1 takes the odd positions and the derivative loop below, part 2 the even ones.
# Unset runs every case.
const THREADTEAMS_PART = parse(Int, get(ENV, "BRAMBLE_THREADTEAMS_PART", "0"))
THREADTEAMS_PART in 0:2 ||
    throw(ArgumentError("BRAMBLE_THREADTEAMS_PART must be 1 or 2, got $THREADTEAMS_PART"))

function _in_this_shard(hook, position)
    ghost = hook == "_threaded_ghost_mf"
    TEST_SHARD == THREADTEAMS_GHOST_MF_SHARD && return ghost
    TEST_SHARD == "ad-11" && ghost && return false
    return THREADTEAMS_PART == 0 || isodd(position) == (THREADTEAMS_PART == 1)
end

# Runs `hook`'s case of enzyme_policy_cases.jl under `policy` in child processes
# (`run_isolated`) and checks every mode: the child exited cleanly, reported the mode,
# matched ForwardDiff and entered the rule the case names.
function _check_children(hook, modes; separate = (), policy = :CpuThreadTeams,
        rule = get(EnzymePolicyCases.case(hook), :rule, hook))
    codes, results = EnzymePolicyCases.run_isolated(hook, modes; policy, separate, rule)
    @test all(==(0), codes)
    for m in modes
        @test haskey(results, m)
        haskey(results, m) || continue
        if haskey(EnzymePolicyCases.BROKEN_MODES, (hook, m))
            @test_broken results[m].status == :ok
            continue
        end
        @test results[m].status == :ok
        @test results[m].entered
    end
    return nothing
end

# The derivative loop `_each_task` runs its tasks on the team only where the primal did: a
# task there finds the team's region held (`runs_serially`), one of a `Threads.@threads` loop
# does not.
@testset "Derivative loop on the team" begin
    if RUN_ENZYME && TEST_SHARD != THREADTEAMS_GHOST_MF_SHARD && THREADTEAMS_PART in (0, 1)
        ext = Base.get_extension(Bramble, :BrambleEnzymeExt)
        sched = ThreadTeams.StaticSchedule(; busy = :serial)
        function held(team::Bool)
            seen = zeros(Bool, 4)
            @with ext._ON_TEAM => team ext._each_task(4) do b
                seen[b] = ThreadTeams.runs_serially(sched)
            end
            return seen
        end
        @test all(held(true))
        @test !any(held(false))
    end
end

# Each `THREADED` and `THREADED_CASES` entry again under the team (gpena/Bramble.jl#1293),
# in the modes `CpuThreaded` runs plus `:di_gap`, each in a child process of its own and
# entering the team's rule (`team_rule`). A mode must match ForwardDiff under the same
# policy to 1e-10, and `:di_gap` DifferentiationInterface's reverse gradient must equal
# direct Enzyme's to 1e-13. The cut-walk entry is left out as under `CpuThreaded`: its
# case's rectangle never takes the cut walk, so the batch modes would report `bypassed`.
@testset "Enzyme rules under CpuThreadTeams" begin
    if RUN_ENZYME
        # The modes CpuThreaded's own loops run (test/ext/enzyme_threaded_ext.jl): the
        # reproducers in reverse, forward and batch, the nested cases in nested modes, the
        # engine entries in reverse and forward (batch on the two that carry it), and
        # DI's reverse beside direct Enzyme's on every case.
        for (i, c) in enumerate(EnzymePolicyCases.THREADED_CASES)
            _in_this_shard(c.hook, i) || continue
            modes = startswith(c.hook, "_threaded_nested_") ?
                    EnzymePolicyCases.NESTED_MODES :
                    (:reverse, :forward, EnzymePolicyCases.BATCH_MODES..., :di_gap)
            @testset "$(c.hook)" begin
                _check_children(c.hook, modes; rule = EnzymePolicyCases.team_rule(c),
                    separate = ("_threaded_ghost_mf",))
            end
        end
        for (i, c) in enumerate(EnzymePolicyCases.THREADED)
            c.hook == "_static_cut_band_colour!" && continue
            _in_this_shard(c.hook, i) || continue
            modes = c.hook in ("_run_bands!", "_static_for!") ?
                    (:reverse, :forward, EnzymePolicyCases.BATCH_MODES..., :di_gap) :
                    (:reverse, :forward, :di_gap)
            @testset "$(c.hook)" begin
                _check_children(c.hook, modes; rule = EnzymePolicyCases.team_rule(c),
                    separate = ("_static_band_colour!", "_static_colour!"))
            end
        end
    end
end

# The bands writing two arrays (gpena/Bramble.jl#1405) on the team, entering `_run_bands!`'s
# rule, reverse and forward against ForwardDiff.
@testset "Bands writing two arrays (#1405)" begin
    if RUN_ENZYME
        for (i, c) in enumerate(EnzymePolicyCases.TWO_ARRAY_CASES)
            _in_this_shard(c.hook, i) || continue
            @testset "$(c.hook)" begin
                _check_children(c.hook, (:reverse, :forward);
                    rule = EnzymePolicyCases.team_rule(c))
            end
        end
    end
end

# An array a band reaches through two arguments (gpena/Bramble.jl#1598), on the team. It
# runs in this process, so it goes with the derivative loop above.
@testset "Bands reaching one array twice (#1598)" begin
    if RUN_ENZYME && TEST_SHARD != THREADTEAMS_GHOST_MF_SHARD && THREADTEAMS_PART in (0, 1)
        @test isempty(EnzymePolicyCases.aliased_band_failures(Bramble.CpuThreadTeams()))
    end
end

# Bands whose `out` and an input are views of one vector (gpena/Bramble.jl#1645), on the
# team, in this process as above.
@testset "Views of one vector (#1645)" begin
    if RUN_ENZYME && TEST_SHARD != THREADTEAMS_GHOST_MF_SHARD && THREADTEAMS_PART in (0, 1)
        @test isempty(EnzymeLaneCases.view_failures(Bramble.CpuThreadTeams()))
    end
end

# A band whose `out` has no shadow while a second array it writes has one
# (gpena/Bramble.jl#1640), on the team, in this process as above.
@testset "Bands whose output has no shadow (#1640)" begin
    if RUN_ENZYME && TEST_SHARD != THREADTEAMS_GHOST_MF_SHARD && THREADTEAMS_PART in (0, 1)
        @test isempty(EnzymeLaneCases.no_shadow_out_failures(Bramble.CpuThreadTeams()))
    end
end

# More bands than threads, several of them on one copy of the shadows (gpena/Bramble.jl#1612).
@testset "Bands sharing a shadow copy (#1612)" begin
    if RUN_ENZYME && TEST_SHARD != THREADTEAMS_GHOST_MF_SHARD && THREADTEAMS_PART in (0, 1)
        @test isempty(EnzymeLaneCases.shared_copy_failures(Bramble.CpuThreadTeams()))
    end
end

# The fused bands of the vector operators, whose tasks share the shadows of every array they
# write, on the team, in this process as above, and which arrays the driver names as written.
@testset "Fused bands writing several arrays" begin
    if RUN_ENZYME && TEST_SHARD != THREADTEAMS_GHOST_MF_SHARD && THREADTEAMS_PART in (0, 1)
        @test isempty(EnzymeLaneCases.fused_band_failures(Bramble.CpuThreadTeams()))
        @test isempty(EnzymeLaneCases.fused_keep_failures())
    end
end

# What a load's reverse allocates against serial's (gpena/Bramble.jl#1612), on the
# team, in this process as above.
@testset "Load reverse, bytes (#1612)" begin
    if RUN_ENZYME && TEST_SHARD != THREADTEAMS_GHOST_MF_SHARD && THREADTEAMS_PART in (0, 1)
        @test isempty(EnzymeLaneCases.load_reverse_failures(Bramble.CpuThreadTeams()))
    end
end

end # module
