# The `CpuThreadTeams` runners (gpena/Bramble.jl#1293): `BrambleThreadTeamsExt` supplies the
# one hook, `_team_chunks!`, and these run a sweep, a banded engine or a reduction on it.
# Each takes the arguments of its `_static_*` namesake in `threading.jl`, so a band body
# written for `CpuThreaded` runs here unchanged. Each hands the hook a plain closure over
# its arguments: the team keeps it in a slot typed on it, so nothing allocates.

# The message the hook gives without `ThreadTeams` loaded. Mirrors
# `_throw_cpubatch_without_polyester`.
@noinline function _throw_team_without_threadteams(fname::Symbol)
    throw(
        ArgumentError(
        "CpuThreadTeams requires ThreadTeams.jl. Add `using ThreadTeams` before calling " *
        "$(fname) under a CpuThreadTeams backend.",
    ),
    )
end

"""
    _team_chunks!(g, n::Int) -> Nothing

Call `g(c)` for every `c in 1:n` on the `ThreadTeams` team, in order on the caller when the
team is held or the call is nested in a threaded loop. Its `src/` method only throws, naming
ThreadTeams; `BrambleThreadTeamsExt` defines the one that runs.
"""
@noinline function _team_chunks!(g, n)
    return _throw_team_without_threadteams(:_team_chunks!)
end

# At one thread the team runs the serial algorithm: each runner below, and the replay mode
# and the linear and product branches that read this, call the work inline as `CpuSerial`
# does. `run_chunks` already runs one worker's chunks in order, so the cost saved is the
# threaded algorithm's (guarded entries, two colour passes, the row-gather product).
#
# Not while Enzyme compiles a derivative. It compiles both sides of a run-time branch, so a
# differentiated assembly would carry the serial replay as well as the threaded one (2.6
# times the compile time of a three-summand form, and a `jacobian!` form that does not
# finish). Enzyme's interpreter folds `_differentiating()` to `true`, so a differentiated
# team keeps its threaded route at one thread, the one its rules cover.
@inline _team_serial() = !_differentiating() && Threads.nthreads() == 1

# Whether the code being compiled is a derivative. `src/` asks `EnzymeCore` itself: a hook
# method added by `BrambleEnzymeExt` would invalidate the team's compiled code when Enzyme
# loads. It did so for 337 instances, and with Enzyme loaded the first calls of the team
# extension's workload took 2.19 s. They take 1.54 s this way, and 1.50 s without Enzyme
# (iMac M4, Julia 1.13.5, 2 threads; #1617).
@inline _differentiating() = EnzymeCore.within_autodiff()

# Run `f(args..., nbands, b)` for every band `b in 1:nbands`: `_static_bands!` on the team.
@inline function _team_bands!(f::F, nbands::Int, args::Vararg{Any, N}) where {F, N}
    _late(_team_chunks!, b -> (f(args..., nbands, b); nothing), nbands)
    return nothing
end

# `CpuThreadTeams`'s `_run_bands!` (the others are in utils/threading.jl) runs
# `CpuThreaded`'s bands on the team, one per chunk (`_team_bands!`); the single band inline
# at one thread, as `_run_bands!(::CpuPolicy)` does.
@noinline function _run_bands!(::CpuThreadTeams, f::F, args::Vararg{Any, N}) where {F, N}
    if _team_serial()
        f(args..., 1, 1)
        return nothing
    end
    return _team_bands!(f, Threads.nthreads(), args...)
end

# Fill `partials[k] = band(args..., k)` for `k in 1:n`: `_static_partials!` on the team.
@inline function _team_partials!(partials, n::Int, band::F, args::Vararg{Any, N}) where {F, N}
    _team_serial() && return _serial_partials!(partials, n, band, args...)
    _late(_team_chunks!, k -> (@inbounds partials[k] = band(args..., k); nothing), n)
    return nothing
end

# `v[i] = f(i)` for every `i in idxs`: `_static_for!` on the team, in `nthreads()` slabs of
# `idxs`, each a plain loop the compiler can vectorise. The kernel behind a `Ref` is
# unwrapped here, before the region, as `_static_for_ref!` does, so the `Ref` never reaches
# the closure.
# shortcut: `idxs[k]` with `k in 1:length(idxs)` assumes 1-based `idxs`; an offset range (an
# `IdentityUnitRange`) is mis-indexed. No caller passes one. Index from `firstindex(idxs)`
# once one does.
@inline function _team_for!(v, idxs, f::F) where {F}
    nb = Threads.nthreads()
    slab = b -> begin
        @inbounds for k in _band_range(1:length(idxs), nb, b)
            i = idxs[k]
            v[i] = f(i)
        end
        return nothing
    end
    _team_serial() ? slab(1) : _late(_team_chunks!, slab, nb)
    return nothing
end
@inline _team_for!(v, idxs, r::Base.RefValue) = _team_for!(v, idxs, r[])
