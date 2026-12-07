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

# The team regions a first call would compile (gpena/Bramble.jl#1293, #1444). A team region
# is typed on its dimension. In a dimension the workload never ran, a first operator or inner
# product cost 0.3 s and a first assembly or matrix-free product 0.9 to 7 s, against 0.1 s or
# less in the dimension it ran. So the calls run on a non-uniform mesh in 2D and 3D, and the
# right-hand side of a semidiscretization joins them in 3D, where it cost 5 s. Left out, by
# measurement (docs/notes/simplification-v4.4.0-part4.md): 1D, and the right-hand side in 2D
# (0.6 s). Either leaves in the image an instance of the assembly sweep that a user's
# `assemble!` of a lone `inner₊(∇ₕ(u), ∇ₕ(v))` reuses, and that is 37% slower when warm than
# the instance it compiles itself; so would a lone Laplacian in the workload. `update_ghosts!`
# stays 2D, as its first call in 1D or 3D costs 68 ms. ThreadTeams runs every loop serially
# while a package precompiles, which still caches `run_chunks` for these closures; a call at
# the top of the workload also caches its entry method. Assembly and the matrix-free and
# Kronecker products are cached for this form's terms only. Left out besides: a region whose
# closure carries a user function or expression (`Rₕ!`, `avgₕ!`, a broadcast, the
# semidiscrete coefficient refill, the ghost time-datum band (`_TimeDatumBand`), which
# carries the user's boundary data function), which no workload can name (0.3 s in every
# dimension); and `jacobian!`, which needs ForwardDiff.
if Bramble.PRECOMPILE_WORKLOAD
    @setup_workload begin
        @compile_workload begin
            B = Bramble
            Ω(n) = B.mesh(B.domain(B.box(map(_ -> 0.0, n), map(_ -> 1.0, n))), n, map(_ -> false, n);
                backend = B.backend(policy = B.CpuThreadTeams()))
            for n in ((5, 4), (5, 4, 3))
                W = B.gridspace(Ω(n))
                u = B.Rₕ(W, x -> x[1] + x[end])
                w = B.element(W, 1.0)
                a = B.form(W, W, (U, V) -> B.innerₕ(U, V) + B.inner₊(B.∇ₕ(U), B.∇ₕ(V)))
                l = B.form(W, V -> B.innerₕ(u, V))
                x = ones(B.ndofs(W))
                y = similar(x)
                A = B.assemble(a)
                b = B.assemble(l)
                B.D₋ₓ!(w, u)
                B.Mₓ!(w, u)
                B.Mcₓ!(w, u)
                B.Dcₓ!(w, u)
                B.innerₕ(u, w)
                B.inner₊(u, w, Val(()); markers = (:boundary,))
                B.assemble!(A, a)
                B.assemble!(b, l)
                mul!(y, B.matrix_free_operator(a), x)
                mul!(y, B.kronecker_operator(a), x)
                length(n) == 3 && B.semidiscretize_rhs(B.semidiscretize(a, l))(y, x, nothing, 0.0)
            end
            G = B.gridspace(Ω((6, 7)); ghosts = (:xmin, :xmax))
            gd = (x, t) -> sin(t) + x[2] * cos(t)
            C = B.constrained(G, U -> (:xmin => B.∂ₙ(U) => gd, :xmax => U + 0.5 * B.∂ₙ(U) => gd))
            gv = B.GhostVector(C, zeros(B.ndofs(C)))
            B.update_ghosts!(gv, C, 0.4)
        end
    end
end

end
