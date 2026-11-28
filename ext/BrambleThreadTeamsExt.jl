# ext/BrambleThreadTeamsExt.jl: the `ThreadTeams` team behind `CpuThreadTeams`.
#
# One hook crosses from `src/utils/team.jl`: `_team_chunks!`. It goes through
# `ThreadTeams.run_chunks`, one of the two calls ThreadTeams has Enzyme rules for.
# `busy = :serial` runs a region that finds the team held, or is nested in a threaded loop,
# in order on the caller, as `CpuThreaded`'s `_static_or_serial` does; no call spawns a task.
module BrambleThreadTeamsExt

using Bramble: Bramble, _band_range
using ThreadTeams: ThreadTeams, run_chunks, StaticSchedule, nworkers

const _SCHED = StaticSchedule(; busy = :serial)

# Block `c` of `p` blocks of `m` chunks, applying `g` to each chunk in order.
struct _Blocks{G}
    g::G
    m::Int
    p::Int
end
@inline function (b::_Blocks)(c::Int)
    for k in _band_range(1:(b.m), b.p, c)
        b.g(k)
    end
    return nothing
end

# A `StaticSchedule` takes at most `nworkers()` chunks: more are split into `nworkers()`
# contiguous blocks.
function Bramble._team_chunks!(g::G, n::Int) where {G}
    n <= 0 && return nothing
    p = nworkers()
    if n <= p
        run_chunks(g, n, _SCHED)
    else
        run_chunks(_Blocks(g, n, p), p, _SCHED)
    end
    return nothing
end

end
