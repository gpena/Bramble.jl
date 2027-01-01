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

# A dense array of isbits elements (an `Array`, a contiguous view of one, a reshape of one) as
# its pointer and dimensions: a loop indexes it with no array object to reload after a store.
# It roots nothing. Whoever builds one keeps the array under `GC.@preserve` while it is used.
struct _Raw{T, N} <: AbstractArray{T, N}
    p::Ptr{T}
    dims::NTuple{N, Int}
end
Base.size(a::_Raw) = a.dims
Base.IndexStyle(::Type{<:_Raw}) = IndexLinear()
Base.@propagate_inbounds function Base.getindex(a::_Raw, i::Int)
    @boundscheck checkbounds(a, i)
    return unsafe_load(a.p, i)
end
# Converted before the store: a value the kernel's inference left abstract would otherwise
# reach `unsafe_store!` and dispatch on it.
Base.@propagate_inbounds function Base.setindex!(a::_Raw{T}, x, i::Int) where {T}
    @boundscheck checkbounds(a, i)
    unsafe_store!(a.p, convert(T, x)::T, i)
    return a
end
const _Rawable{T} = Union{Array{T}, Base.FastContiguousSubArray{T, <:Any, <:Array{T}},
    Base.ReshapedArray{T, <:Any, <:Array{T}}}
@inline _raw(a::_Rawable{T}) where {T} = _Raw{T, ndims(a)}(pointer(a), size(a))
@inline _takes_raw(v) = false
@inline _takes_raw(v::_Rawable{T}) where {T} = isbitstype(T) && !Base.has_offset_axes(v)
# A scatter's destinations go together: one that cannot keeps them all as arrays.
@inline _raw(d::_ScatterTo) = _ScatterTo(map(_raw, d.mats))
@inline _takes_raw(d::_ScatterTo) = all(_takes_raw, d.mats)
# The destinations of a sweep on pointers.
const _RawDest = Union{_Raw, _ScatterTo{<:Tuple{Vararg{_Raw}}}}

# Whether a kernel of type `K` may be split and rebuilt around other arrays: one Bramble
# defines, around a user function that is isbits, so no user code sees the arrays change
# type. Each kernel's file adds its method. A type test, so it folds.
_splits_kernel(::Type) = false

# `v[i] = f(i)` for every `i in idxs`: `_static_for!` on the team, in `nthreads()` slabs of
# `idxs`, each a plain loop the compiler can vectorise. The kernel behind a `Ref` is
# unwrapped here, before the region, as `_static_for_ref!` does, so the `Ref` never reaches
# the closure.
#
# An unmasked `Rₕ!` or `avgₕ!` sweep (a unit range, dense destinations, a kernel that
# splits) runs on raw pointers, as `CpuPolyester`'s `_split_slab!` does. Types alone choose,
# so a new user function compiles one region. The team joins every chunk before
# `_team_chunks!` returns or throws, so the `GC.@preserve` outlives each use of a pointer.
# An exception outlives both, so no store may throw one that holds its destination.
# The Enzyme rules on `_team_for!` sit above this choice and never see a `_Raw`.
@inline function _team_for!(v, idxs, f::F) where {F}
    if _splits_kernel(F) && _batch_splittable(F) && _takes_raw(v) &&
       idxs isa AbstractUnitRange
        skel, arrays = _batch_split(f)
        GC.@preserve v f _team_slabs!(_raw(v), idxs, _rejoin(skel, map(_raw, arrays)))
    else
        _team_slabs!(v, idxs, f)
    end
    return nothing
end
@inline _team_for!(v, idxs, r::Base.RefValue) = _team_for!(v, idxs, r[])

# The sweep `_team_for!` launches. On pointers, a range from 1 (every `Rₕ!` and `avgₕ!` has
# one) is cut from `Base.OneTo` and walked by its own index. The branch folds for an array,
# which keeps the plain loop: cut so, a fill through a `SubArray` ran 4 to 6% slower on x86.
# shortcut: `idxs[k]` with `k in 1:length(idxs)` assumes 1-based `idxs`; an offset range (an
# `IdentityUnitRange`) is mis-indexed. No caller passes one. Index from `firstindex(idxs)`
# once one does.
@inline function _team_slabs!(v, idxs, f::F) where {F}
    nb = Threads.nthreads()
    slab = b -> begin
        if v isa _RawDest && first(idxs) == 1
            @inbounds for i in _band_range(Base.OneTo(last(idxs)), nb, b)
                v[i] = f(i)
            end
        else
            @inbounds for k in _band_range(1:length(idxs), nb, b)
                i = idxs[k]
                v[i] = f(i)
            end
        end
        return nothing
    end
    _team_serial() ? slab(1) : _late(_team_chunks!, slab, nb)
    return nothing
end
