# ext/BrambleThreadTeamsExt.jl: the `ThreadTeams` team behind `CpuThreadTeams`.
#
# One hook crosses from `src/utils/team.jl`: `_team_chunks!`. It goes through
# `ThreadTeams.run_chunks`, one of the two calls ThreadTeams has Enzyme rules for.
# `busy = :serial` runs a region that finds the team held, or is nested in a threaded loop,
# in order on the caller, as `CpuThreaded`'s `_static_or_serial` does; no call spawns a task.
module BrambleThreadTeamsExt

using Bramble: Bramble, _band_range
using ThreadTeams: ThreadTeams, run_chunks, StaticSchedule, nworkers
using LinearAlgebra: mul!
using PrecompileTools: @setup_workload, @compile_workload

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

# The team regions a first call would compile (gpena/Bramble.jl#1293): one 2D call per team
# method, on a non-uniform mesh, made from inside a function that takes its arguments as
# plain values so the closure types are the ones user code infers. ThreadTeams runs every
# loop serially while a package precompiles, which still caches `run_chunks` for these
# closures. Assembly and the matrix-free and Kronecker products are cached for this form's
# terms only. Left out: a region whose closure carries a user function or expression
# (`Rₕ!`, `avgₕ!`, a broadcast, the semidiscrete coefficient refill), which no workload can
# name; `jacobian!`, which needs ForwardDiff; and the other directions and dimensions (one
# call per method, never per type or dimension).
function _tw_first_calls(u, w, A, a, b, l, x, y, gv, C)
    Bramble.D₋ₓ!(w, u)
    Bramble.Mₓ!(w, u)
    Bramble.Mcₓ!(w, u)
    Bramble.Dcₓ!(w, u)
    Bramble.innerₕ(u, w)
    Bramble.inner₊(u, w, Val(()); markers = (:boundary,))
    Bramble.assemble!(A, a)
    Bramble.assemble!(b, l)
    mul!(y, Bramble.matrix_free_operator(a), x)
    mul!(y, Bramble.kronecker_operator(a), x)
    Bramble.update_ghosts!(gv, C, 0.4)
    return nothing
end
_tw_ghost_data(x, t) = sin(t) + x[2] * cos(t)

if Bramble.PRECOMPILE_WORKLOAD
    @setup_workload begin
        @compile_workload begin
            B = Bramble
            Ω(n) = B.mesh(B.domain(B.box((0.0, 0.0), (1.0, 1.0))), n, (false, false);
                backend = B.backend(policy = B.CpuThreadTeams()))
            W = B.gridspace(Ω((5, 4)))
            u = B.Rₕ(W, x -> x[1] + x[2])
            w = B.element(W, 1.0)
            a = B.form(W, W, (U, V) -> B.innerₕ(U, V) + B.inner₊(B.∇ₕ(U), B.∇ₕ(V)))
            l = B.form(W, V -> B.innerₕ(u, V))
            G = B.gridspace(Ω((6, 7)); ghosts = (:xmin, :xmax))
            C = B.constrained(G, U -> (:xmin => B.∂ₙ(U) => _tw_ghost_data,
                :xmax => U + 0.5 * B.∂ₙ(U) => _tw_ghost_data))
            x = ones(B.ndofs(W))
            _tw_first_calls(u, w, B.assemble(a), a, B.assemble(l), l, x, similar(x),
                B.GhostVector(C, zeros(B.ndofs(C))), C)
        end
    end
end

end
