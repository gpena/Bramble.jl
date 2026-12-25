# test/ext/zero_allocations_threadteams.jl: the warm in-place calls of #854 allocate 0 B under
# `CpuThreadTeams()` too (gpena/Bramble.jl#1293). It runs the table of
# test/zero_allocation_cases.jl, the one the `Serial()` test in test/form/zero_allocations.jl
# and the `CpuPolyester` test in test/ext/zero_allocations_polyester.jl run, plus
# `THREADED_CASES`, so the three policies cannot drift apart. The long-stencil `assemble!`
# cases of #853 and the 3D, ghost and multigrid cases are in that table.
#
# Every case is `== 0`. There is no table of cases allowed to allocate: a case that fails is
# a defect in `src/` to fix, never an entry to add here.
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

# The fewest bytes of three measurements. ThreadTeams, with no Bramble code loaded, now and
# then allocates a stray 80 B in one warm call. An allocation that every call makes shows in
# all three, so it still fails the test.
fewest_bytes(setup, policy) = minimum(bytes_of(setup, policy) for _ in 1:3)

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

@testset "ThreadTeams is live: 2 threads" begin
    # With one thread the team runs its chunk inline and the allocating path is never taken,
    # so 0 B would prove nothing. Run with `--threads 2` or more.
    @test Threads.nthreads() > 1
    @test Base.get_extension(Bramble, :BrambleThreadTeamsExt) !== nothing
end

@testset "CpuThreadTeams: 0 B once warm" begin
    for c in vcat(CASES, THREADED_CASES, COEFFICIENT_CASES)
        wanted(c) || continue
        @testset "$(c.name)" begin
            @test fewest_bytes(c.setup, CpuThreadTeams()) == 0
        end
    end
end

end # module
