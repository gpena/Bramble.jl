# test/ext/threadteams_one_thread.jl: at one thread `CpuThreadTeams` runs the serial algorithm
# (gpena/Bramble.jl#1555). `ThreadTeams.run_chunks` already runs one worker's chunks in order,
# so what a one-thread team cost over `CpuSerial` was the threaded algorithm: guarded replay
# entries in two colour passes, the parallel linear core, the row-gather product.
#
# A child process at `--threads=1` runs every case of test/zero_allocation_cases.jl, the
# team's own `TEAM_CASES` included, under `Serial()` and under `CpuThreadTeams()`, and reports
# per case whether the team's result is `isequal` to the serial one and the bytes of a warm
# call. The parent runs at two threads or
# more and could not see either. It also checks, in its own process, that the replay mode is
# one concrete type and that the serial route follows the thread count.
#
# Gated like every other ext/*.jl file. Standalone:
#
#   julia --project=test -t 2 -e 'using Bramble, Test; include("test/TestUtils.jl");
#     include("test/ext/threadteams_one_thread.jl")'
module TestThreadTeamsOneThread

using Test
using Bramble
using Bramble: CpuThreadTeams, _replay_mode, _team_serial, _TeamReplay
using ThreadTeams: ThreadTeams
using ..TestUtils: WITH_3D_TESTS

const CASES_FILE = joinpath(@__DIR__, "..", "zero_allocation_cases.jl")

# One line per case: `name <TAB> bytes <TAB> compared <TAB> equal <TAB> broken`. `compared` is
# the number of numeric arrays the case's arguments held after the call, so a case that
# exposes none shows as 0 and cannot pass on an empty comparison. `broken` says the case is in
# `TEAM_BROKEN`.
const CHILD = raw"""
using Bramble, ThreadTeams
using Bramble: D₋ₓ
using LinearAlgebra: mul!
Base.include(Main, ARGS[1])
using Main.ZeroAllocationCases: CASES, THREADED_CASES, TEAM_CASES, TEAM_BROKEN
const WITH_3D = ARGS[2] == "3d"

snap(x::AbstractArray{<:Number}) = copy(x)
snap(x::Tuple) = map(snap, x)
snap(x) = nothing
count_arrays(x::AbstractArray{<:Number}) = 1
count_arrays(x::Tuple) = sum(count_arrays, x; init = 0)
count_arrays(x) = 0
same(a::Tuple, b::Tuple) = length(a) == length(b) && all(map(same, a, b))
same(a, b) = isequal(a, b)

# Two measured calls behind a function barrier, the second figure kept (TestUtils.alloc_test).
function measure(f::F, args...) where {F}
    bytes = 0
    for _ in 1:2
        bytes = @allocated f(args...)
    end
    return bytes
end

function run_case(c, policy)
    f, args... = c.setup(policy)
    f(args...)
    return snap(args), measure(f, args...)
end

# The row-parallel ILU cases assert a threaded level under a team, which a one-thread team
# does not have until its sweep takes the serial path too (S4.1 of the same plan).
is_ilu_rows(c) = occursin("ilu0! rows", c.name) || occursin("ldiv! ilu rows", c.name)

for c in vcat(CASES, THREADED_CASES, TEAM_CASES)
    (c.dim < 3 || WITH_3D) || continue
    is_ilu_rows(c) && continue
    serial, _ = run_case(c, Bramble.Serial())
    team, bytes = run_case(c, Bramble.CpuThreadTeams())
    println(c.name, '\t', bytes, '\t', count_arrays(team), '\t', same(serial, team), '\t',
        haskey(TEAM_BROKEN, c.name))
end

# The matrix-free product of an unfused composite form: two meshes of one grid family, a
# four-summand form. No case of the table builds one, and it took the threaded plan under a
# one-thread team (sums in another order, 4e-16 off).
function composite_mesh(policy, n)
    Ω = mesh(domain(interval(0.0, 1.0) × interval(0.0, 1.0)), n, (false, false);
        backend = backend(policy = policy))
    Bramble.change_points!(Ω, ntuple(d -> collect(range(0.0, 1.0; length = n[d]) .^ (1 + 0.25d)), 2))
    return Ω
end
const COMPOSITE = (name = "matrix-free composite 2D", dim = 2, setup = function (policy)
    V = gridspace(composite_mesh(policy, (7, 6))) × gridspace(composite_mesh(policy, (11, 9)))
    a = form(V, V, (u, v) -> inner₊(∇ₕ(u(1)), ∇ₕ(v(1))) + innerₕ(D₋ₓ(u(2)), v(2)) +
                             2.0 * innerₕ(u(2), D₋ₓ(v(2))) + innerₕ(u(2), v(2)))
    op = Bramble.matrix_free_operator(a; dirichlet = :boundary)
    n = size(op, 2)
    return (mul!, zeros(n), op, [sin(0.7i) + 0.3 for i in 1:n])
end)
serial, _ = run_case(COMPOSITE, Bramble.Serial())
team, bytes = run_case(COMPOSITE, Bramble.CpuThreadTeams())
println(COMPOSITE.name, '\t', bytes, '\t', count_arrays(team), '\t', same(serial, team), "\tfalse")
println("replay\t", Bramble._team_serial())
"""

@testset "CpuThreadTeams at one thread runs serial" begin
    # The replay mode is one concrete singleton at any thread count; the serial or threaded
    # replay is chosen where the fill is called, which Enzyme's reverse through `assemble!`
    # needs (a runtime Union here broke it).
    @testset "replay mode is concrete" begin
        @test @inferred(_replay_mode(CpuThreadTeams())) isa _TeamReplay
        @test _team_serial() == (Threads.nthreads() == 1)
    end

    # `semidiscretize_rhs` keeps one concrete return type under the team at any thread count:
    # the one-thread route is chosen at the call, not in the pattern it builds.
    @testset "semidiscretize_rhs is inferred" begin
        Ω = mesh(domain(interval(0.0, 1.0) × interval(0.0, 1.0)), (9, 11), (true, true);
            backend = backend(policy = CpuThreadTeams()))
        W = gridspace(Ω)
        sd = semidiscretize(form(W, W, (u, v) -> inner₊(∇ₕ(u), ∇ₕ(v))),
            form(W, v -> innerₕ(Rₕ(W, x -> 1 + sum(x)), v)))
        @test @inferred(Bramble.semidiscretize_rhs(sd)) isa Bramble.SemidiscretizeRHS
    end

    @testset "child at --threads=1" begin
        project = Base.active_project()
        dims = WITH_3D_TESTS ? "3d" : "2d"
        cmd = `$(Base.julia_cmd()) --startup-file=no --threads=1 --project=$project -e $CHILD $CASES_FILE $dims`
        rows = [split(l, '\t') for l in split(read(cmd, String), '\n') if occursin('\t', l)]
        replay = only(filter(r -> r[1] == "replay", rows))
        cases = filter(r -> r[1] != "replay", rows)
        @test replay[2] == "true"
        @test length(cases) > 100
        for r in cases
            @testset "$(r[1])" begin
                # A case of `TEAM_BROKEN` may or may not allocate on the serial route:
                # the two-thread file is where it stays `@test_broken`.
                @test parse(Int, r[2]) == 0 skip=(r[5] == "true")
                @test r[4] == "true"
            end
        end
        # An empty comparison would pass; most cases write an array the test reads back.
        @test count(r -> parse(Int, r[3]) > 0, cases) > length(cases) ÷ 2
    end
end

end # module
