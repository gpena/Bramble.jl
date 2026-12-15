# graph_copy.jl: what the Enzyme rules for the threaded engines (BrambleEnzymeExt, for
# `CpuThreaded` and `CpuThreadTeams`) and the `CpuPolyester` hooks (BrambleEnzymePolyesterExt)
# share. None of it uses Enzyme, so it lives here and each extension calls it: an extension
# cannot load another.
#
# - the shadow copies and their reduction (`_graph_copy`, `_accumulate!`, `_add`);
# - the cuts of a band's slab and of a spacing (`_slab`, `_slab_block`, `_zero_lane!`,
#   `_spacing_target`, `_copy_spacing`);
# - the lane bodies of the difference and average bands (`_difference_tangent!`,
#   `_difference_adjoint!`, `_average_tangent!`, `_zero_slab!`) and the difference tape
#   (`_difference_tape`), which every threaded driver runs on values already unboxed;
# - the counter of rule entries (`_entered!`, `_rule_entries`) the tests read to tell that
#   a rule ran.

# --- Shadow copies and their reduction --------------------------------------------------- #
#
# `Enzyme.make_zero`, `Base.deepcopy` and a recursive reduction all recurse once per object,
# so a closure holding a long linked structure overflows the stack (a 200_000-node list
# does). These walk with an explicit work list instead. Only a chain of immutable values
# nested by reference still recurses, one level per value.

# Values a copy keeps as they are: they hold no floating-point data of the closure's.
const _Opaque = Union{Symbol, String, Type, Module, Method, Core.MethodInstance, Task, IO,
    Base.AbstractLock}
const _Buffer = Union{Array, GenericMemory}

# A copy of `x` with its sharing and cycles kept: every float zeroed when `zero` (a shadow's
# zeroed copy, as `Enzyme.make_zero` builds), every value copied otherwise (as `deepcopy`).
# A mutable object is allocated before its fields are filled (`work`), so a cycle through it
# closes on the copy (`seen`). An object in `keep` is shared, not copied: the written arrays,
# whose one shadow every task reads its cotangent from.
function _graph_copy(x, zero::Bool, keep::Tuple = ())
    seen, work = IdDict{Any, Any}(), Any[]
    foreach(o -> o === nothing || (seen[o] = o), keep)
    y = _copy_value(x, zero, seen, work)
    while !isempty(work)
        _fill_copy!(pop!(work)..., zero, seen, work)
    end
    return y
end

function _copy_value(x, zero::Bool, seen, work)
    T = typeof(x)
    isbitstype(T) && return zero ? _zero_bits(x) : x
    x isa _Opaque && return x
    if ismutabletype(T)
        haskey(seen, x) && return seen[x]
        y = _shell(x, zero)
        seen[x] = y
        y === x || push!(work, (x, y))
        return y
    end
    n = nfields(x)
    all(i -> isdefined(x, i), 1:n) || return x
    vals = Any[_copy_value(getfield(x, i), zero, seen, work) for i in 1:n]
    return ccall(:jl_new_structv, Any, (Any, Ptr{Any}, UInt32), T, vals, n)::T
end

# The copy of a mutable `x` before its contents are filled: a buffer of plain elements
# comes back whole (zeroed or copied, or `x` itself when it holds no floats to zero).
function _shell(x::_Buffer, zero::Bool)
    E = eltype(x)
    isbitstype(E) || return similar(x)
    zero || return copy(x)
    _has_float(E) || return x
    y = similar(x)
    for i in eachindex(x)
        @inbounds y[i] = _zero_bits(x[i])
    end
    return y
end
_shell(x::T, zero::Bool) where {T} = ccall(:jl_new_struct_uninit, Any, (Any,), T)::T

function _fill_copy!(x::_Buffer, y, zero::Bool, seen, work)
    isbitstype(eltype(x)) && return nothing
    for i in eachindex(x)
        isassigned(x, i) && (y[i] = _copy_value(x[i], zero, seen, work))
    end
    return nothing
end
function _fill_copy!(x, y, zero::Bool, seen, work)
    for i in 1:nfields(x)
        isdefined(x, i) || continue
        v = _copy_value(getfield(x, i), zero, seen, work)
        ccall(:jl_set_nth_field, Cvoid, (Any, Csize_t, Any), y, i - 1, v)
    end
    return nothing
end

# A plain value with its floats zeroed; its other fields kept.
_zero_bits(x::Union{AbstractFloat, Complex}) = zero(x)
function _zero_bits(x::T) where {T}
    (fieldcount(T) == 0 || !_has_float(T)) && return x
    return ccall(:jl_new_structv, Any, (Any, Ptr{Any}, UInt32), T,
        Any[_zero_bits(getfield(x, i)) for i in 1:fieldcount(T)], fieldcount(T))::T
end
_has_float(::Type{<:Union{AbstractFloat, Complex}}) = true
_has_float(::Type{T}) where {T} = any(_has_float, fieldtypes(T))

# Adds the per-task shadow `src` into the caller's shadow `dst`, `primal` its primal, with a
# work list as `_graph_copy` walks. Floats add where they are stored mutably: in a buffer, in
# a mutable object's field, or, for an immutable value held in such a field, by rebuilding it
# (`_add`). A shadow that is its own primal (runtime activity's inactive data), an object
# shared in the shadow (added once, `seen`) and an object in `keep` are skipped.
function _accumulate!(dst, src, primal, keep::Tuple = ())
    # A `MixedDuplicated` shadow is a `Ref` to the closure's shadow; match its primal to it.
    q = dst isa Base.RefValue && !(primal isa Base.RefValue) ? Ref(primal) : primal
    seen, work = Base.IdSet{Any}(), Any[(dst, src, q)]
    foreach(o -> o === nothing || push!(seen, o), keep)
    while !isempty(work)
        _accumulate_node!(pop!(work)..., seen, work)
    end
    return nothing
end

function _accumulate_node!(d::T, s, q, seen, work) where {T}
    s isa T || return nothing
    (isbitstype(T) || d isa _Opaque || d === q) && return nothing
    if ismutabletype(T)
        d in seen && return nothing
        push!(seen, d)
    end
    if d isa _Buffer
        E = eltype(d)
        if isbitstype(E)
            _has_float(E) || return nothing
            for i in eachindex(d)
                @inbounds d[i] = _add(d[i], s[i])
            end
        else
            for i in eachindex(d)
                (isassigned(d, i) && isassigned(s, i)) || continue
                qi = q isa T && isassigned(q, i) ? q[i] : nothing
                push!(work, (d[i], s[i], qi))
            end
        end
        return nothing
    end
    for i in 1:nfields(d)
        (isdefined(d, i) && isdefined(s, i)) || continue
        di, si = getfield(d, i), getfield(s, i)
        qi = q isa T && isdefined(q, i) ? getfield(q, i) : nothing
        if ismutabletype(T) && !ismutable(di)
            # An immutable value stored in a mutable object: its floats add by rebuilding it.
            new = _add(di, si)
            new === di || ccall(:jl_set_nth_field, Cvoid, (Any, Csize_t, Any), d, i - 1, new)
            di = new
        end
        isbits(di) || push!(work, (di, si, qi))
    end
    return nothing
end

# `x + y` over the float fields of an immutable value, every other field kept from `x`: a
# number, or a tuple or an immutable struct of them (the ghost operators' `_FacetFix` pairs).
# A mutable value or one with no fields comes back as `x`.
_add(x, y) = x
_add(x::T, y::T) where {T <: Union{AbstractFloat, Complex}} = x + y
_add(x::Tuple, y::Tuple) = map(_add, x, y)
function _add(x::T, y::T) where {T}
    (ismutabletype(T) || fieldcount(T) == 0) && return x
    return ccall(:jl_new_structv, Any, (Any, Ptr{Any}, UInt32), T,
        Any[_add(getfield(x, i), getfield(y, i)) for i in 1:fieldcount(T)], fieldcount(T))::T
end

# --- Slabs and spacings ------------------------------------------------------------------ #

# Slab `b` of `n` of `idxs`, cut by position: a sub-range of a range, a slab of a
# `CartesianIndices`' last axis, or a view of any other index vector.
@inline _slab(idxs::AbstractRange, n::Int, b::Int) = _band_range(idxs, n, b)
@inline function _slab(idxs::CartesianIndices, n::Int, b::Int)
    ax = idxs.indices
    return CartesianIndices((Base.front(ax)..., _band_range(last(ax), n, b)))
end
@inline function _slab(idxs::AbstractVector, n::Int, b::Int)
    return view(idxs, (firstindex(idxs) - 1) .+ _band_range(Base.OneTo(length(idxs)), n, b))
end
@noinline function _slab(idxs, n::Int, b::Int)
    throw(ArgumentError("Enzyme differentiates a sweep over a range, a `CartesianIndices` \
        or an index vector, not a $(typeof(idxs))"))
end

# The linear indices of band `b`'s slab, the block a band kernel writes: a cut of the last
# axis of a column-major grid is one contiguous block.
@inline function _slab_block(dims::Tuple, n::Int, b::Int)
    stride = prod(Base.front(dims))
    band = _band_range(Base.OneTo(last(dims)), n, b)
    return ((first(band) - 1) * stride + 1):(last(band) * stride)
end

# Zeroes band `b` of `n` of a shadow lane `d_out`; a lane with no shadow is `nothing`.
@inline function _zero_lane!(d_out, n, b)
    d_out === nothing && return nothing
    for i in _band_range(Base.OneTo(length(d_out)), n, b)
        @inbounds d_out[i] = zero(eltype(d_out))
    end
    return nothing
end

# Where a spacing cotangent gathers: `d_h` itself. A callable spacing has no shadow to
# write.
@inline _spacing_target(::Nothing) = nothing
@inline _spacing_target(d_h::AbstractVector) = d_h
@noinline function _spacing_target(d_h)
    throw(ArgumentError("the Enzyme rule for the difference engine (`_run_bands!`) \
        differentiates a vector spacing, not a $(typeof(d_h)); pass the spacing as a vector"))
end

# A copy of the spacing values, for a tape that must outlive a later overwrite.
@inline _copy_spacing(h) = h
@inline _copy_spacing(h::AbstractVector) = copy(h)

# --- Lane bodies of the difference and average bands -------------------------------------- #
#
# One lane on band `b` of `n`. The drivers differ (`_each_task` under `CpuThreaded`, `@batch`
# under `CpuPolyester`) and stay in their extensions; only unboxed values reach these.

# Zeroes band `b`'s slab of `d_out`, for an inactive input.
@inline function _zero_slab!(d_out, dims, n, b)
    for i in _slab_block(dims, n, b)
        @inbounds d_out[i] = zero(eltype(d_out))
    end
    return nothing
end

# One lane's difference tangent on band `b`: `A(h)` applied to the tangent of `in_ref` (zero
# where `in_ref` is inactive), plus the term through the spacing tangent.
@inline function _difference_tangent!(d_out, d_in, d_h, in_ref, h, dims, dir, dim_val, n, b)
    d_out === nothing && return nothing
    if d_in === nothing
        _zero_slab!(d_out, dims, n, b)
    else
        _difference_band!(d_out, d_in, h, dims, dir, dim_val, n, b)
    end
    d_h === nothing ||
        _difference_band_spacing_tangent!(d_out, in_ref, h, d_h, dims, dir, dim_val, n, b)
    return nothing
end

@inline function _difference_adjoint!(d_out, d_in, d_hv, in_ref, h, dims, dir, dim_val, n, b)
    d_out === nothing && return nothing
    d_in === nothing || _difference_band_adjoint!(d_in, d_out, h, dims, dir, dim_val, n, b)
    d_hv === nothing ||
        _difference_spacing_adjoint!(d_hv, in_ref, d_out, h, dims, dir, dim_val, n, b)
    return nothing
end

# An average band's tangent: the band kernel on the tangent of `in_ref`, or zero over the
# slab where `in_ref` is inactive. `extra` is `(dir, dim_val)` or `(dim_val,)`.
@inline function _average_tangent!(band!::K, d_out, d_in, dims, extra, n, b) where {K}
    d_out === nothing && return nothing
    d_in === nothing && return _zero_slab!(d_out, dims, n, b)
    band!(d_out, d_in, dims, extra..., n, b)
    return nothing
end

# The difference tape: `in_ref`'s values when the spacing cotangent will read them, and the
# spacing's, when later code overwrites them. `ow5` and `ow6` are the `overwritten` entries
# of `in_ref` and `h`. Enzyme flags a later write to a plain `Array` (pinned in
# test/ext/enzyme_threaded_ext.jl), but not a write to the parent of a `SubArray`, so any
# other array is copied regardless of the flag. A uniform spacing is `nothing`, which
# `_copy_spacing` returns as it is. `h_val` is the spacing unboxed.
@inline function _difference_tape(ow5::Bool, ow6::Bool, in_val, h_const::Bool, h_val)
    in_tape = (ow5 || !(in_val isa Array)) && !h_const ? copy(in_val) : nothing
    h_tape = (ow6 || !(h_val isa Array)) ? _copy_spacing(h_val) : nothing
    return (in_tape, h_tape)
end

# --- Rule entries ------------------------------------------------------------------------ #

# How many times each rule has been entered (forward, or the augmented primal of reverse),
# one table for both extensions: their keys differ per rule. test/ext/enzyme_policy_cases.jl
# reads it to tell that a rule ran, not a route around it. Rules run on the calling task,
# never inside a `@batch` task.
const _ENTRIES = Dict{Symbol, Int}()
const _ENTRIES_LOCK = ReentrantLock()
function _entered!(hook::Symbol)
    @lock _ENTRIES_LOCK _ENTRIES[hook] = get(_ENTRIES, hook, 0) + 1
    return nothing
end
_rule_entries(hook::Symbol) = @lock _ENTRIES_LOCK get(_ENTRIES, hook, 0)
