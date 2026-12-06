# The `CpuThreadTeams` runners (gpena/Bramble.jl#1293): `BrambleThreadTeamsExt` supplies the
# one hook, `_team_chunks!`, and these run a sweep, a banded engine or a reduction on it.
# Each takes the arguments of its `_static_*` namesake in `linear_algebra.jl`, so a band body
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

# Run `f(args..., nbands, b)` for every band `b in 1:nbands`: `_static_bands!` on the team.
@inline function _team_bands!(f::F, nbands::Int, args::Vararg{Any, N}) where {F, N}
    _late(_team_chunks!, b -> (f(args..., nbands, b); nothing), nbands)
    return nothing
end

# `CpuThreadTeams`'s `_run_bands!` (the others are in utils/linear_algebra.jl) runs
# `CpuThreaded`'s bands on the team, one per chunk (`_team_bands!`, utils/team.jl).
@noinline function _run_bands!(::CpuThreadTeams, f::F, args::Vararg{Any, N}) where {F, N}
    return _team_bands!(f, Threads.nthreads(), args...)
end

# Fill `partials[k] = band(args..., k)` for `k in 1:n`: `_static_partials!` on the team.
@inline function _team_partials!(partials, n::Int, band::F, args::Vararg{Any, N}) where {F, N}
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
    _late(_team_chunks!, slab, nb)
    return nothing
end
@inline _team_for!(v, idxs, r::Base.RefValue) = _team_for!(v, idxs, r[])

# `_write_components!(mats, g(i), i)` for every `i in idxs`: `_static_scatter_for!` on the
# team, in slabs as `_team_for!`.
@inline function _team_scatter_for!(mats::Tuple, idxs, g::G) where {G}
    nb = Threads.nthreads()
    slab = b -> begin
        @inbounds for k in _band_range(1:length(idxs), nb, b)
            i = idxs[k]
            _write_components!(mats, g(i), i)
        end
        return nothing
    end
    _late(_team_chunks!, slab, nb)
    return nothing
end
@inline _team_scatter_for!(mats::Tuple, idxs, r::Base.RefValue) = _team_scatter_for!(
    mats, idxs, r[])
