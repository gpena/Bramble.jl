# test/ext/zero_allocations_threadteams.jl: the warm in-place calls of #854 allocate 0 B under
# `CpuThreadTeams()` too (gpena/Bramble.jl#1293). It runs the table of
# test/zero_allocation_cases.jl, the one the `Serial()` test in test/form/zero_allocations.jl
# and the `CpuPolyester` test in test/ext/zero_allocations_polyester.jl run, plus
# `THREADED_CASES`, so the three policies cannot drift apart. The long-stencil `assemble!`
# cases of #853 and the 3D, ghost and multigrid cases are in that table. `TEAM_CASES`, the
# cases of this policy alone (test/zero_allocation_team/), run the same way.
#
# Every case is measured once in each of two compile orders (#1651), since whichever caller
# Julia compiles first fixes the specialisation of a kernel for the rest of the process. The
# direct order runs here: the test's own call is the first. The closure order runs in one
# child process that this file starts, where a closure over the case's arguments calls first.
#
# Every case is `== 0` in both orders, except `_mf_colour_mul!` in the closure order, a
# `@test_broken` of #1649, and the cases of `TEAM_BROKEN`, each with its issue. A case that
# fails is a defect in `src/` to fix, never an entry to add here. A name in `FRESH_CLOSURE` is
# also measured in the closure order in a process that builds no other case.
#
# Gated like every other ext/*.jl file (test/runtests.jl reaches this group under
# BRAMBLE_TEST_GROUP=ext or full). Standalone:
#
#   julia --project=test -t 2 -e 'using Bramble, Test; include("test/TestUtils.jl");
#     include("test/ext/zero_allocations_threadteams.jl")'
module ZeroAllocationsThreadTeamsTests

using Test
using Bramble
using Bramble: Bramble, CpuThreadTeams
using ThreadTeams: ThreadTeams
using ..TestUtils: alloc_test, WITH_3D_TESTS

isdefined(Main, :ZeroAllocationCases) ||
    Base.include(Main, joinpath(@__DIR__, "..", "zero_allocation_cases.jl"))
using Main.ZeroAllocationCases: CASES, THREADED_CASES, TEAM_CASES, TEAM_BROKEN, FRESH_CLOSURE

# Bytes of the second call: `setup` builds the arguments, `alloc_test` warms and measures
# behind a function barrier.
bytes_of(setup, policy) = alloc_test(setup(policy)...)

# The closure order of #1649: a generator's closure over the case's arguments is the first
# caller, then `alloc_test` makes the direct call. One turn, so one measurement. The
# generator is that issue's reproducer: after a plain `() -> f(x...)` the product reads 0 B.
closure_first_bytes(args::T) where {T} = minimum(alloc_test(args...) for _ in 1:1)

# Set by the child processes that `closure_order_bytes` starts: the name of the one case to
# measure, or "" for all.
const CLOSURE_CHILD = isdefined(Main, :ZERO_ALLOCATIONS_CLOSURE_CHILD)

# Runs this file in a fresh process, which prints the bytes of every case in the closure
# order, or of the case `only` alone. Returns the process and the bytes by the case's
# position in `ALL_CASES`; a child that dies leaves positions missing.
function closure_order_bytes(only = "")
    src = """
    const ZERO_ALLOCATIONS_CLOSURE_CHILD = $(repr(only))
    include($(repr(joinpath(@__DIR__, "..", "TestUtils.jl"))))
    include($(repr(@__FILE__)))
    """
    opt = max(Base.JLOptions().opt_level, 0)
    julia = `$(Base.julia_cmd()) --startup-file=no --project=$(Base.active_project())`
    cmd = `$julia --threads=$(Threads.nthreads()) --optimize=$opt -e $src`
    out = IOBuffer()
    p = run(pipeline(ignorestatus(cmd); stdout = out, stderr = stderr))
    bytes = Dict{Int, Int}()
    for line in eachline(seekstart(out))
        startswith(line, "CLOSURE_BYTES ") || continue
        k, b = parse.(Int, split(line)[2:3])
        bytes[k] = b
    end
    return p, bytes
end

wanted(c) = c.dim < 3 || WITH_3D_TESTS

const ALL_CASES = filter(wanted, vcat(CASES, THREADED_CASES, TEAM_CASES))

# Allocate in the closure order until #1649 is fixed.
const CLOSURE_BROKEN = ("_mf_colour_mul! matrix-free 2D", "_mf_colour_mul! matrix-free 3D")

# The main thread's first `yield()` builds its work queue, 80 B once per process, which a
# team call that waits long enough would otherwise pay inside its measurement (#1651):
# docs/notes/threadteams_policy.md.
yield()

# The closure order's verdict. A case of `TEAM_BROKEN` is broken if either order allocates.
function test_closure_order(name, direct, closure)
    if haskey(TEAM_BROKEN, name)
        @test_broken direct == 0 && closure == 0
    elseif name in CLOSURE_BROKEN
        @test_broken closure == 0
    else
        @test closure == 0
    end
end

if CLOSURE_CHILD
    for (k, c) in enumerate(ALL_CASES)
        Main.ZERO_ALLOCATIONS_CLOSURE_CHILD in ("", c.name) || continue
        println("CLOSURE_BYTES ", k, " ", closure_first_bytes(c.setup(CpuThreadTeams())))
    end
else
    @testset "ThreadTeams is live: 2 threads" begin
        # With one thread the team runs its chunk inline and the allocating path is never
        # taken, so 0 B would prove nothing. Run with `--threads 2` or more.
        @test Threads.nthreads() > 1
        @test Base.get_extension(Bramble, :BrambleThreadTeamsExt) !== nothing
    end

    # `TEAM_BROKEN` and `FRESH_CLOSURE` go by name, so a name must be one case.
    @testset "case names" begin
        names = [c.name for c in vcat(CASES, THREADED_CASES, TEAM_CASES)]
        @test allunique(names)
        @test all(in(names), keys(TEAM_BROKEN))
        @test all(in(names), FRESH_CLOSURE)
    end

    direct = zeros(Int, length(ALL_CASES))
    @testset "CpuThreadTeams: 0 B, direct order" begin
        for (k, c) in enumerate(ALL_CASES)
            @testset "$(c.name)" begin
                direct[k] = bytes_of(c.setup, CpuThreadTeams())
                # A case of `TEAM_BROKEN` is judged with its closure order, below.
                haskey(TEAM_BROKEN, c.name) || @test direct[k] == 0
            end
        end
    end

    @testset "CpuThreadTeams: 0 B, closure order" begin
        p, bytes = closure_order_bytes()
        @test p.exitcode == 0 && p.termsignal == 0
        @test keys(bytes) == Set(eachindex(ALL_CASES))
        for (k, c) in enumerate(ALL_CASES)
            @testset "$(c.name)" begin
                test_closure_order(c.name, direct[k], get(bytes, k, -1))
            end
        end
    end

    @testset "CpuThreadTeams: 0 B, fresh process" begin
        for (k, c) in enumerate(ALL_CASES)
            c.name in FRESH_CLOSURE || continue
            @testset "$(c.name)" begin
                p, bytes = closure_order_bytes(c.name)
                @test p.exitcode == 0 && p.termsignal == 0
                @test collect(keys(bytes)) == [k]
                test_closure_order(c.name, direct[k], get(bytes, k, -1))
            end
        end
    end
end

end # module
