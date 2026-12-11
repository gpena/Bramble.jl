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

@inline function _scatter_task(n::Int, b::Int, mats::Tuple, idxs, g::G) where {G}
    k = _unref(g)
    for i in _slab(idxs, n, b)
        @inbounds Bramble._write_components!(mats, k(i), i)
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
@inline _written(::Val{:scatter}, h::Tuple) = h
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

# --- Closure kernels: shadow copies and their reduction --------------------------------- #
#
# The walkers (`_graph_copy`, `_accumulate!`) are Bramble's, src/utils/graph_copy.jl.

# The per-task copies `cs` of an array of numbers added into its shadow `d`, a band of its
# indices per thread.
function _sum_copies!(d::Array{<:Union{AbstractFloat, Complex}}, cs, primal, keep)
    any(o -> o === d, keep) && return nothing
    n = Threads.nthreads()
    _each_task(n) do b
        for i in _band_range(Base.OneTo(length(d)), n, b)
            acc = @inbounds d[i]
            for c in cs
                acc += @inbounds c[i]
            end
            @inbounds d[i] = acc
        end
    end
    return nothing
end
function _sum_copies!(d, cs, primal, keep)
    foreach(c -> _accumulate!(d, c, primal, keep), cs)
    return nothing
end
