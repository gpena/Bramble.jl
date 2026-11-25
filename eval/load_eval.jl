# eval/load_eval.jl: side effects of loading each backend, one fresh process per call (S5.2).
#
#     julia --startup-file=no --threads=4 --project=<env> eval/load_eval.jl KIND CONFIG
#
# KIND
#     load   seconds to load CONFIG after `using Bramble`, then seconds of the first warm-up
#            call of `D₋ₓ!` under its policy (a 65 × 65 graded mesh)
#     inval  invalidations from loading CONFIG after `using Bramble` (SnoopCompile)
#     metal  seconds of Metal's first operation with CONFIG loaded before Metal: a broadcast
#            on an `MtlArray`, then a Bramble `D₋ₓ!` on a Metal mesh
# CONFIG
#     none          nothing more
#     polyester     `using Polyester` (with `BramblePolyesterExt`)
#     threadteams   `using ThreadTeams` alone
#     prototype     `using BrambleThreadTeams` (ThreadTeams and the hooks)
#     threaded      the prototype and `eval/threaded_on_teams.jl` (a run-time include)
const KIND, CONFIG = ARGS[1], ARGS[2]

function load_config()
    CONFIG == "none" && return nothing
    CONFIG == "polyester" && return @eval Main using Polyester
    CONFIG == "threadteams" && return @eval Main using ThreadTeams
    CONFIG in ("prototype", "threaded") && @eval Main using BrambleThreadTeams
    CONFIG == "threaded" && Base.include(Main, joinpath(@__DIR__, "threaded_on_teams.jl"))
    return nothing
end

policy() = CONFIG == "polyester" || CONFIG == "prototype" ? Bramble.CpuPolyester() :
           CONFIG == "threaded" ? Bramble.CpuThreaded() : Bramble.CpuSerial()

if KIND == "load"
    using Bramble
    t = @elapsed load_config()
    X = interval(0.0, 1.0) × interval(0.0, 1.0)
    Ω = mesh(domain(X), (65, 65), (false, false); backend = backend(policy = policy()))
    W = gridspace(Ω)
    u = Rₕ(W, x -> 1 + sum(abs2, x))
    w = similar(u)
    t1 = @elapsed Bramble.D₋ₓ!(w, u)
    println("LOAD\t$CONFIG\t$t\t$t1")
elseif KIND == "inval"
    using Bramble
    using SnoopCompileCore
    invs = @eval Main SnoopCompileCore.@snoop_invalidations load_config()
    using SnoopCompile
    trees = invalidation_trees(invs)
    n = length(uinvalidated(invs))
    println("INVAL\t$CONFIG\t$n\t$(length(trees))")
    for t in trees
        println("TREE\t", t.method, "\t", length(t.backedges) + length(t.mt_backedges))
    end
elseif KIND == "metal"
    using Bramble
    load_config()
    using Metal
    a = MtlArray(ones(Float32, 1 << 16))
    t1 = @elapsed (b = a .* 2.0f0 .+ 1.0f0; Array(b))
    t2 = @elapsed begin
        Ω = mesh(domain(interval(0.0f0, 1.0f0)), 1001, false; backend = metal_backend(Float32))
        W = gridspace(Ω)
        u = element(W, 1.0f0)
        w = similar(u)
        Bramble.D₋ₓ!(w, u)
        Array(parent(w))
    end
    println("METAL\t$CONFIG\t$t1\t$t2")
end
