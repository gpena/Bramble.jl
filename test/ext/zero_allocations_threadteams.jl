# test/ext/zero_allocations_threadteams.jl: the warm in-place calls of #854 allocate 0 B under
# `CpuThreadTeams()` too (gpena/Bramble.jl#1293). It runs the table of
# test/zero_allocation_cases.jl, the one the `Serial()` test in test/form/zero_allocations.jl
# and the `CpuPolyester` test in test/ext/zero_allocations_polyester.jl run, plus
# `THREADED_CASES`, so the three policies cannot drift apart. The long-stencil `assemble!`
# cases of #853 and the 3D, ghost and multigrid cases are in that table.
#
# Every case is measured once in each of two compile orders (#1651), since whichever caller
# Julia compiles first fixes the specialisation of a kernel for the rest of the process. The
# direct order runs here: the test's own call is the first. The closure order runs in one
# child process that this file starts, where a closure over the case's arguments calls first.
#
# Every case is `== 0` in both orders, except `_mf_colour_mul!` in the closure order, a
# `@test_broken` of #1649. There is no table of cases allowed to allocate: a case that fails
# is a defect in `src/` to fix, never an entry to add here.
#
# The table has no semidiscrete case built with `coefficients`, and that path (the coefficient
# refill of `semidiscretize`, then the right-hand side) once allocated 864 B under the team.
# The two cases at the end of this file pin it.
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
using Main.ZeroAllocationCases: CASES, THREADED_CASES, Case, f_of_x, space

# Bytes of the second call: `setup` builds the arguments, `alloc_test` warms and measures
# behind a function barrier.
bytes_of(setup, policy) = alloc_test(setup(policy)...)

# The closure order of #1649: a generator's closure over the case's arguments is the first
# caller, then `alloc_test` makes the direct call. One turn, so one measurement. The
# generator is that issue's reproducer: after a plain `() -> f(x...)` the product reads 0 B.
closure_first_bytes(args::T) where {T} = minimum(alloc_test(args...) for _ in 1:1)

# Set by the child process that `closure_order_bytes` starts.
const CLOSURE_CHILD = isdefined(Main, :ZERO_ALLOCATIONS_CLOSURE_CHILD)

# Runs this file in a fresh process, which prints the bytes of every case in the closure
# order. Returns the process and the bytes by the case's position in `ALL_CASES`; a child
# that dies leaves positions missing.
function closure_order_bytes()
    src = """
    const ZERO_ALLOCATIONS_CLOSURE_CHILD = true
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

# A semidiscrete problem whose coefficients `ax` and `ay` are refilled from the state `u`:
# `pick2` and `pick1` read one component of `Mₕ(U)`, and `coefficient_law` maps it.
coefficient_law(s) = 3 + 1 / (1 + s^2)
pick2(U) = Mₕ(U)[2]
pick1(U) = Mₕ(U)[1]

function coefficient_problem(policy)
    W = space(policy, 2)
    g = element(W, 1.0)
    ax = element(W)
    ay = element(W)
    a = form(W, W, (U, V) -> inner₊((ax * ∇ₕ(U)[1], ay * ∇ₕ(U)[2]), ∇ₕ(V)))
    sd = semidiscretize(a, form(W, v -> innerₕ(g, v)); dirichlet = :boundary,
        coefficients = (ax => (pick2, coefficient_law), ay => (pick1, coefficient_law)))
    u = [0.3 + 0.7 * sin(0.37 * i) for i in 1:ndofs(W)]
    return sd, u
end

refill_coefficients(sd, u) = Bramble._sd_refill_coefficients!(sd.jacobian_form, u)
semidiscrete_rhs(sd, du, u) = sd(du, u, nothing, 0.0)

const COEFFICIENT_CASES = Case[
    Case("coefficient refill semidiscrete 2D", 2) do policy
        sd, u = coefficient_problem(policy)
        (refill_coefficients, sd, u)
    end,
    Case("right-hand side with coefficients 2D", 2) do policy
        sd, u = coefficient_problem(policy)
        (semidiscrete_rhs, sd, zeros(length(u)), u)
    end
]

const ALL_CASES = filter(wanted, vcat(CASES, THREADED_CASES, COEFFICIENT_CASES))

# Allocate in the closure order until #1649 is fixed.
const CLOSURE_BROKEN = ("_mf_colour_mul! matrix-free 2D", "_mf_colour_mul! matrix-free 3D")

# The main thread's first `yield()` builds its work queue, 80 B once per process, which a
# team call that waits long enough would otherwise pay inside its measurement (#1651):
# docs/notes/threadteams_policy.md.
yield()

if CLOSURE_CHILD
    for (k, c) in enumerate(ALL_CASES)
        println("CLOSURE_BYTES ", k, " ", closure_first_bytes(c.setup(CpuThreadTeams())))
    end
else
    @testset "ThreadTeams is live: 2 threads" begin
        # With one thread the team runs its chunk inline and the allocating path is never
        # taken, so 0 B would prove nothing. Run with `--threads 2` or more.
        @test Threads.nthreads() > 1
        @test Base.get_extension(Bramble, :BrambleThreadTeamsExt) !== nothing
    end

    @testset "CpuThreadTeams: 0 B, direct order" begin
        for c in ALL_CASES
            @testset "$(c.name)" begin
                @test bytes_of(c.setup, CpuThreadTeams()) == 0
            end
        end
    end

    @testset "CpuThreadTeams: 0 B, closure order" begin
        p, bytes = closure_order_bytes()
        @test p.exitcode == 0 && p.termsignal == 0
        @test keys(bytes) == Set(eachindex(ALL_CASES))
        for (k, c) in enumerate(ALL_CASES)
            @testset "$(c.name)" begin
                if c.name in CLOSURE_BROKEN
                    @test_broken get(bytes, k, -1) == 0
                else
                    @test get(bytes, k, -1) == 0
                end
            end
        end
    end
end

end # module
