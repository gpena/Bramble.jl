# threaded_tasks.jl: the closure route's tasks, the written arrays and the shadow copies
# (see threaded.jl).

# --- Closure kernels: the tasks ---------------------------------------------------------- #
#
# Each entry's loop body as a task `task(n, b, args...)`, `args` the entry's arguments in
# its own order.

@inline function _bands_task(n::Int, b::Int, f::F, nbands::Int, args::Vararg{Any, N}) where {F, N}
    f(args..., nbands, b)
    return nothing
end

# `_run_bands!(::CpuThreadTeams, f, args...)`'s band `b` of `n`.
@inline function _run_bands_task(n::Int, b::Int, policy, f::F, args::Vararg{Any, N}) where {F, N}
    f(args..., n, b)
    return nothing
end

# A sweep's kernel arrives as the closure itself, or behind a `Ref` (`_unref`): a closure
# that captures an array and a plain value fails Enzyme's calling convention by value.
@inline function _for_task(n::Int, b::Int, v, idxs, f::F) where {F}
    k = _unref(f)
    for i in _slab(idxs, n, b)
        @inbounds v[i] = k(i)
    end
    return nothing
end

@inline function _partials_task(n::Int, k::Int, partials, nn::Int, band::F,
        args::Vararg{Any, N}) where {F, N}
    @inbounds partials[k] = band(args..., k)
    return nothing
end

@inline function _band_colour_task(n::Int, k::Int, point::P, ax, bidx, nbands, rest) where {P}
    _band_slab!(_unref(point), _band_range(ax, nbands, @inbounds bidx[k]), rest)
    return nothing
end

# The slab loop behind its own barrier. Inlined under `--check-bounds=yes`, the unwrapped
# point is spilled with untyped padding (`EnzymeNoTypeError`); passed as an argument it is
# not.
@noinline function _band_slab!(pt::P, band, rest) where {P}
    for I in CartesianIndices((rest..., band))
        pt(I)
    end
    return nothing
end

# A colour's points cut by position into `n` balanced slabs.
@inline function _colour_task(n::Int, b::Int, point::P, idxs) where {P}
    pt = _unref(point)
    for j in _band_range(Base.OneTo(length(idxs)), n, b)
        pt(@inbounds idxs[j])
    end
    return nothing
end

@inline function _cut_task(n::Int, k::Int, point::P, span, bidx, nbands) where {P}
    Bramble._cut_band!(_unref(point), nbands, span, @inbounds bidx[k])
    return nothing
end

@inline function _kron_task(n::Int, b::Int, loc, y, K, x, cs::Tuple, β)
    dims = K.dims
    ss = Base.front(cumprod(dims))::Tuple{Vararg{Int}}
    lines = CartesianIndices(Base.tail(dims))
    Bramble._kron_line_band!(y, K.terms, cs, x, β, ss, lines, dims[1], n, b)
    return nothing
end

# The same band of a fused product whose sink, plan and form parts each cross behind their
# own `Ref`, `CpuPolyester`'s layout: the band reads the form through its own parts
# `(Wu, Wv, ast)`, whose shadow the operator's form carries (a scalar in the AST included),
# and the plan only through `info`, constant.
@inline function _mf_parts_task(n::Int, b::Int, policy, s::Base.RefValue, info::Base.RefValue,
        form::Base.RefValue, nbands::Int)
    Wu, Wv, ast = form[]
    walk, geom, omin, omax, len = info[]
    own = _band_range(1:len, nbands, b)
    Bramble._mf_apply_parts!(
        Bramble._MFPass(Bramble._MF_BAND, own, omin, omax, Bramble._MF_NO_COLLECT),
        Bramble._mf_with_geom(s[], geom), Wu, Wv, ast, walk)
    return nothing
end

# What a band reads of the plan and the walk, constant: the walk, the plan's geometry and row
# reach, and the banded axis's length.
@inline function _mf_info(parts::Base.RefValue)
    plan, walk = parts[]
    return Ref((walk, plan.geom, plan.omin, plan.omax, last(plan.dims)))
end

# --- Closure kernels: the written arrays -------------------------------------------------- #
#
# The arrays a task writes, found in its primal arguments or, the same way, in a lane's
# shadows of them: a band kernel's first argument, a `_FillBlock`'s destination, a sweep's
# `v` or `mats`, `partials`, and a point's matrix storage or right-hand side.

@inline _point_out(p::Bramble._LinearPoint) = (p.b,)
@inline _point_out(p::Bramble._BilinearPoint) = (_target_out(p.target),)
@inline _target_out(t::Bramble._ReplayTarget) = t.nzval
@inline _target_out(t::Bramble._ActionTarget) = t.y
@noinline function _target_out(t)
    throw(ArgumentError("the Enzyme rules for the `CpuThreaded` sweeps write a matrix's \
        storage or an action sink, not a $(typeof(t))"))
end

# Which argument holds the written arrays (`_holder`, from the primal values) and the arrays
# in it (`_written`, of the primal or of a shadow of it).
@inline _holder(::Val{:bands}, vals) = vals[1] isa Bramble._FillBlock ? 1 : 3
@inline _holder(::Val{:kron}, vals) = 2
@inline _holder(::Val{:run}, vals) = 3
@inline _holder(::Val{:mfparts}, vals) = 2
@inline _holder(::Val, vals) = 1

@inline _written(::Val{:bands}, h::Bramble._FillBlock) = (h.v,)
@inline _written(::Val{:bands}, h::Bramble._FillBlock{<:Bramble._ScatterTo}) = h.v.mats
@inline _written(::Val{:point}, h) = _point_out(h)
@inline _written(::Val{:mfparts}, h::Bramble.ActionSink) = (h.y,)
@inline _written(::Val, h) = (h,)

# The mutable storage under an array: a view's or a reshape's parent, down to the buffer a
# shadow copy must share.
@inline _root(x) = x
@inline _root(x::AbstractArray) = (p = parent(x); p === x ? x : _root(p))

# The written arrays of the primal call, or of lane `w`'s shadows: `nothing` where their
# shadow is missing or is the primal itself, inactive under runtime activity.
@inline function _outs(hook::Val, ins::Tuple)
    vals = map(a -> a.val, ins)
    return _written(hook, _unref(vals[_holder(hook, vals)]))
end
function _outs(hook::Val, ins::Tuple, w::Int)
    k = _holder(hook, map(a -> a.val, ins))
    s = _shadow(ins[k], w)
    s === nothing && return nothing
    outs = map(_root, _written(hook, _unref(s)))
    all(map(===, outs, map(_root, _outs(hook, ins)))) && return nothing
    return outs
end

# --- Closure kernels: shadow copies and their merge ------------------------------------ #
#
# A task's copy of a shadow starts with the shadow's values: a band may write an argument
# besides the written arrays (`jacobian!`'s value band writes `β` and the coefficient's
# values), and its reverse then reads that argument's cotangent where it writes and clears
# it there. After the join each entry gains every copy's change from a snapshot taken before
# the tasks (`_merged`). ext/BrambleEnzymePolyesterExt/engines.jl does the same for
# `CpuPolyester` (`_bands_seeded`, `_bands_merge`); an extension cannot load another, so the
# steps are repeated here. The walkers' steps are Bramble's, src/utils/graph_copy.jl.

# A copy of the shadow `s` of `primal` with `s`'s values: the written arrays in `keep`
# shared, a buffer holding no floats shared, and a mutable object of `s` that is its own
# primal (runtime activity's inactive data) zeroed, since a task writing there must not
# read the primal's values as a cotangent. The snapshot is one such copy too.
function _seeded(s::Array{<:Union{AbstractFloat, Complex}}, primal, keep)
    any(o -> o === s, keep) && return s
    return s === primal ? zero(s) : copy(s)
end
function _seeded(s, primal, keep)
    q = s isa Base.RefValue && !(primal isa Base.RefValue) ? Ref(primal) : primal
    seen = IdDict{Any, Any}()
    foreach(o -> o === nothing || (seen[o] = o), keep)
    _inactive!(seen, s, q)
    return _copy_into(s, false, seen)
end

# `x` copied as `_graph_copy(x, zero)` copies it, with `seen` filled beforehand.
function _copy_into(x, zero::Bool, seen)
    work = Any[]
    y = Bramble._copy_value(x, zero, seen, work)
    while !isempty(work)
        Bramble._fill_copy!(pop!(work)..., zero, seen, work)
    end
    return y
end

# Walks `s` beside `q` (its primal, or `nothing` where they part) and enters in `seen` the
# objects a copy does not copy: a zeroed copy of each mutable object that is its own primal,
# not entered, and each buffer holding no floats as itself. A plain field holds no object,
# so it is skipped before `getfield` boxes it.
function _inactive!(seen, s, q)
    walked, work = Base.IdSet{Any}(), Any[(s, q)]
    while !isempty(work)
        x, y = pop!(work)
        T = typeof(x)
        (isbitstype(T) || x isa Bramble._Opaque) && continue
        if ismutabletype(T)
            x in walked && continue
            push!(walked, x)
            if x === y
                haskey(seen, x) || _copy_into(x, true, seen)
                continue
            end
        end
        if x isa Bramble._Buffer
            E = eltype(x)
            if isbitstype(E)
                _has_float(E) || haskey(seen, x) || (seen[x] = x)
                continue
            end
            for i in eachindex(x)
                isassigned(x, i) || continue
                push!(work, (x[i], y isa T && isassigned(y, i) ? y[i] : nothing))
            end
            continue
        end
        for i in 1:nfields(x)
            (isbitstype(fieldtype(T, i)) || !isdefined(x, i)) && continue
            push!(work,
                (getfield(x, i), y isa T && isdefined(y, i) ? getfield(y, i) : nothing))
        end
    end
    return nothing
end

# `x` plus every copy's change from `x0`. `x` is one entry of a shadow, `x0` that entry in
# the snapshot, `ys` the entry in each task's copy (each began as `x0`). A copy equal to
# `x0` adds nothing; while the sum still equals `x0` a changed copy is taken whole, so an
# entry one task changed gets exactly that task's value. Changes count from `x0`, not `x`:
# a shadow two inputs share is merged once per input. Tuples and immutable structs go field
# by field; fields that are not floats stay as in `x`.
@inline function _merged(x::T, x0::T, ys) where {T <: Union{AbstractFloat, Complex}}
    acc = x
    for y in ys
        y::T == x0 && continue
        acc = acc == x0 ? y : acc + (y - x0)
    end
    return acc
end
_merged(x::Tuple, x0::Tuple, ys) = ntuple(i -> _merged(x[i], x0[i], (y[i] for y in ys)), length(x))
function _merged(x::T, x0::T, ys) where {T}
    (isbitstype(T) || !ismutabletype(T)) && fieldcount(T) > 0 || return x
    vals = Any[_merged(getfield(x, i), getfield(x0, i), (getfield(y, i) for y in ys))
               for i in 1:fieldcount(T)]
    return ccall(:jl_new_structv, Any, (Any, Ptr{Any}, UInt32), T, vals, fieldcount(T))::T
end
_merged(x, x0, ys) = x

# The per-task copies `cs` of the shadow `d` merged into it, `d0` its snapshot: an array of
# numbers a band of its indices per thread, anything else by a walk as `_accumulate!`'s, an
# object shared in `d` merged once. A written array in `keep`, which the tasks shared, and a
# shadow that is its own primal are skipped.
function _merge_copies!(d::Array{<:Union{AbstractFloat, Complex}}, d0, cs, primal, keep)
    (d === primal || any(o -> o === d, keep)) && return nothing
    n = Threads.nthreads()
    _each_task(n) do b
        for i in _band_range(Base.OneTo(length(d)), n, b)
            @inbounds d[i] = _merged(d[i], d0[i], (c[i] for c in cs))
        end
    end
    return nothing
end
function _merge_copies!(d, d0, cs, primal, keep)
    q = d isa Base.RefValue && !(primal isa Base.RefValue) ? Ref(primal) : primal
    seen, work = Base.IdSet{Any}(), Any[(d, d0, cs, q)]
    foreach(o -> o === nothing || push!(seen, o), keep)
    while !isempty(work)
        _merge_node!(pop!(work)..., seen, work)
    end
    return nothing
end

# One node of `_merge_copies!`'s walk. Floats merge where they are stored mutably: in a
# buffer, or in a mutable object's field, an immutable value there rebuilt.
function _merge_node!(d::T, d0, cs, q, seen, work) where {T}
    (d0 isa T && all(c -> c isa T, cs)) || return nothing
    (isbitstype(T) || d isa Bramble._Opaque || d === q) && return nothing
    if ismutabletype(T)
        d in seen && return nothing
        push!(seen, d)
    end
    if d isa Bramble._Buffer
        E = eltype(d)
        if isbitstype(E)
            _has_float(E) || return nothing
            for i in eachindex(d)
                @inbounds d[i] = _merged(d[i], d0[i], (c[i] for c in cs))
            end
        else
            for i in eachindex(d)
                (isassigned(d, i) && isassigned(d0, i) && all(c -> isassigned(c, i), cs)) ||
                    continue
                qi = q isa T && isassigned(q, i) ? q[i] : nothing
                push!(work, (d[i], d0[i], [c[i] for c in cs], qi))
            end
        end
        return nothing
    end
    for i in 1:nfields(d)
        (isdefined(d, i) && isdefined(d0, i) && all(c -> isdefined(c, i), cs)) || continue
        di, d0i, ci = getfield(d, i), getfield(d0, i), [getfield(c, i) for c in cs]
        qi = q isa T && isdefined(q, i) ? getfield(q, i) : nothing
        if ismutabletype(T) && !ismutable(di)
            new = _merged(di, d0i, ci)
            new === di || ccall(:jl_set_nth_field, Cvoid, (Any, Csize_t, Any), d, i - 1, new)
            di = new
        end
        isbits(di) || push!(work, (di, d0i, ci, qi))
    end
    return nothing
end
