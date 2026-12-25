# graph_copy.jl: what the Enzyme rules for the threaded engines (BrambleEnzymeExt, for
# `CpuThreaded` and `CpuThreadTeams`) and the `CpuPolyester` hooks (BrambleEnzymePolyesterExt)
# share. None of it uses Enzyme, so it lives here and each extension calls it: an extension
# cannot load another.
#
# - the shadow copies and their reduction (`_graph_copy`, `_accumulate!`, `_add`);
# - the copies of a reverse's shadows each task works on, and their merge back
#   (`_seed_shadows`, `_merge_shadows!`);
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
    seen = IdDict{Any, Any}()
    foreach(o -> o === nothing || (seen[o] = o), keep)
    return _copy_into(x, zero, seen)
end

# `x` copied as `_graph_copy(x, zero)` copies it, with `seen` filled beforehand.
function _copy_into(x, zero::Bool, seen)
    work = Any[]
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

# --- Per-task copies of the shadows and their merge -------------------------------------- #
#
# A band may write an argument besides `out` (`jacobian!`'s value band writes `β` and the
# coefficient's values), and its reverse then reads that argument's cotangent where it writes
# and clears it there. So each task works on a copy of the shadows that starts with their
# values (`_seed_shadows`), and after the join each entry gains every copy's change from a
# snapshot taken before the tasks (`_merge_shadows!`). The snapshot is one more such copy.
#
# One walk covers all of a call's inputs, a shadow beside its primal, because a task must see
# an array that reaches it through two arguments as one array, as the primal did. What an
# object is to the copy depends on where the walk reaches it, the first that applies:
#
# 1. The same object as its primal there, runtime activity's inactive data: a zeroed copy,
#    one per task, thrown away after the join. A task writing there must not read the
#    primal's values as a cotangent, and a write followed by a read must still link up. A
#    written array's shadow in `keep` is no exception: read there, it is plain data, and a
#    shared one would take every task's cotangent of the data.
# 2. In `keep`, a written array's shadow: the storage under it is shared by the tasks, never
#    copied or merged, because each task clears only the entries it writes. This holds only
#    while no other array over that storage reaches the tasks, whether the written one is a
#    view, a wrapper or the storage itself. The same array reached twice, or two egal views,
#    still share, so such an input read by BLAS is wrong when a band writes only part of it.
#    Through another array every task would add an input's cotangent into the shared storage
#    at once (gpena/Bramble.jl#1645), so the storage then falls under 3 for every array over
#    it, the written one included, and an input that overlaps `out` still sees what `out`
#    wrote.
# 3. Anything else: a copy with the shadow's values, one per task however many arguments
#    reach it, merged once.
#
# An array can be one argument's shadow and another's plain data (a cotangent the kernel also
# reads), so 1 and 3 keep separate tables and it gets one copy per role. For the same reason
# an object that holds others has one copy per primal it stands beside: its parts may be
# data beside one and shadows beside the other. A buffer holding no floats is shared. Two
# `Array`s over one memory (a `reshape` of a `Vector`) are two objects, so they still get two
# copies, here as in `_graph_copy`.
#
# Roles are decided in the seed alone. It logs every copy of role 3 in the order it makes
# them, which is the same for every task, and the merge goes down the logs side by side.

# The mutable storage under an array: a view's or a reshape's parent, down to the buffer a
# shadow copy must share.
@inline _root(x) = x
@inline _root(x::AbstractArray) = (p = parent(x); p === x ? x : _root(p))

# The primal to walk beside the shadow `s`: a `MixedDuplicated` shadow is a `Ref` to the
# value's shadow, so its primal goes behind one too.
@inline _peer(s, primal) = s isa Base.RefValue && !(primal isa Base.RefValue) ? Ref(primal) : primal

# An object's copy beside `primal`, `next` its copy beside another one. `primal` is `nothing`
# for an object that holds no others (`_holds_none`) or whose primal is of another type.
struct _SeedCopy
    primal::Any
    copy::Any
    next::Union{Nothing, _SeedCopy}
end
_holds_none(x::_Buffer) = isbitstype(eltype(x))
_holds_none(x::T) where {T} = all(isbitstype, fieldtypes(T))

# One seeding walk. `keep` holds the written arrays' shadows still shared and `roots` the
# storage under each; `hit` gets the storage the walk reached past its written array. `seen`
# holds the copies of role 3 (`_SeedCopy`), `idle` those of role 1, `log` is the caller's.
struct _Seed
    keep::Vector{Any}
    roots::Vector{Any}
    hit::Vector{Any}
    seen::IdDict{Any, Any}
    idle::IdDict{Any, Any}
    log::Vector{Any}
end
function _Seed(keep, log)
    return _Seed(keep, Any[_root(o) for o in keep], Any[], IdDict{Any, Any}(),
        IdDict{Any, Any}(), log)
end

# One task's copies of `shadows`, by the rule above: a tuple in their order, `nothing` where
# an input has no shadow. `primals` are the inputs' values and `keep` the written arrays'
# shadows. `log`, empty at first, gets a triple `(object, copy, primal)` per copy of role 3,
# which `_merge_shadows!` reads; it is also the list of copies still to fill.
#
# A walk that reaches a written array's storage through another array starts again without
# the arrays over that storage in `keep`. Each new walk has at least one fewer, so there are
# at most `length(keep)` of them. The walk is the same for every task, and so is its log.
function _seed_shadows(shadows::Tuple, primals::Tuple, keep, log::Vector{Any} = Any[])
    kept = Any[o for o in keep]
    while true
        walk = _Seed(kept, log)
        copies = map((s, p) -> _seed_value(s, _peer(s, p), walk), shadows, primals)
        k = 0
        while k < length(log)
            k += 1
            _seed_fill!(log[k]..., walk)
        end
        isempty(walk.hit) && return copies
        filter!(o -> !_among(_root(o), walk.hit), kept)
        empty!(log)
    end
end
_among(x, os) = any(o -> o === x, os)

# The copy of `x`, `primal` its primal or `nothing` where the two part. A mutable object is
# allocated here and filled later, as `_copy_value` does. `kept` says that `x` is a written
# array or an array that one wraps, down to the storage they share; what else such a wrapper
# holds (a grid function's space) is copied as anywhere.
function _seed_value(x::T, primal, walk::_Seed, kept::Bool = false) where {T}
    (isbitstype(T) || x isa _Opaque) && return x
    kept = kept || _among(x, walk.keep)
    if !kept && x isa AbstractArray
        # Another array over a written array's storage, unless it is constant data. It is
        # shared for now: this walk's copies are dropped.
        r = _root(x)
        _among(r, walk.roots) && r !== _root(primal) && (push!(walk.hit, r); return x)
    end
    if ismutabletype(T)
        x === primal && return _copy_into(x, true, walk.idle)
        # A mutable wrapper is no storage: a copy takes what else it holds, and reaches its
        # storage as another array would, so that is copied too.
        kept && x === _root(x) && return x
        x isa _Buffer && isbitstype(eltype(x)) && !_has_float(eltype(x)) && return x
        q = primal isa T && !_holds_none(x) ? primal : nothing
        known = e = get(walk.seen, x, nothing)::Union{Nothing, _SeedCopy}
        while e !== nothing
            e.primal === q && return e.copy
            e = e.next
        end
        y = _shell(x, false)
        walk.seen[x] = _SeedCopy(q, y, known)
        push!(walk.log, (x, y, q))
        return y
    end
    n = nfields(x)
    all(i -> isdefined(x, i), 1:n) || return x
    under = kept && x isa AbstractArray ? parent(x) : nothing
    vals = Vector{Any}(undef, n)
    for i in 1:n
        v = getfield(x, i)
        vals[i] = _seed_value(v, _primal_field(primal, T, i), walk, kept && v === under)
    end
    return ccall(:jl_new_structv, Any, (Any, Ptr{Any}, UInt32), T, vals, n)::T
end
_primal_field(q, T, i::Int) = q isa T && isdefined(q, i) ? getfield(q, i) : nothing

# The contents of the copy `y` of a mutable `x`, `q` its primal or `nothing`.
function _seed_fill!(x::T, y, q, walk::_Seed) where {T <: _Buffer}
    isbitstype(eltype(x)) && return nothing
    for i in eachindex(x)
        isassigned(x, i) || continue
        qi = q isa T && isassigned(q, i) ? q[i] : nothing
        y[i] = _seed_value(x[i], qi, walk)
    end
    return nothing
end
function _seed_fill!(x::T, y, q, walk::_Seed) where {T}
    for i in 1:nfields(x)
        isdefined(x, i) || continue
        v = _seed_value(getfield(x, i), _primal_field(q, T, i), walk)
        ccall(:jl_set_nth_field, Cvoid, (Any, Csize_t, Any), y, i - 1, v)
    end
    return nothing
end

# Each task's change of its copies merged into the shadows they were made from. `snap` is
# the snapshot's log and `logs` the tasks', all filled by `_seed_shadows` on the same
# arguments. Each object merges its own contents; what it refers to has an entry of its own.
# `run!(task, n, p)` is the runner of adjoint_kernels.jl: `task(p, b)` for each `b in 1:n`.
function _merge_shadows!(run!::R, snap::Vector{Any}, logs) where {R}
    for k in eachindex(snap)
        d, d0, _ = snap[k]
        _merge_object!(run!, d, d0, [log[k][2] for log in logs])
    end
    return nothing
end

# The longest buffer merged on the calling task. Starting a `Threads.@threads` loop takes
# about 19 µs and an entry merges in about 1 ns, so with two threads the loop wins from about
# this length on. The team's loop starts faster and would win from a few hundred entries, but
# below this length it saves at most about 15 µs a buffer.
const _MERGE_SERIAL = 2^15

# One object's merge, `d0` its snapshot and `cs` the tasks' copies. Plain elements merge a
# band of the indices per thread, or all at once in a short buffer: a shadow can hold
# thousands of them. Elsewhere the immutable values that `d` stores are rebuilt.
function _merge_object!(run!::R, d::_Buffer, d0, cs) where {R}
    if isbitstype(eltype(d))
        if length(d) <= _MERGE_SERIAL
            _merge_band!(_ShadowMerge(d, d0, cs, 1), 1)
        else
            n = Threads.nthreads()
            run!(_merge_band!, n, _ShadowMerge(d, d0, cs, n))
        end
        return nothing
    end
    for i in eachindex(d)
        (isassigned(d, i) && isassigned(d0, i) && all(c -> isassigned(c, i), cs)) || continue
        new = _merged_value(d[i], d0[i], [c[i] for c in cs])
        new === d[i] || (d[i] = new)
    end
    return nothing
end
function _merge_object!(run!::R, d, d0, cs) where {R}
    for i in 1:nfields(d)
        (isdefined(d, i) && isdefined(d0, i) && all(c -> isdefined(c, i), cs)) || continue
        new = _merged_value(getfield(d, i), getfield(d0, i), [getfield(c, i) for c in cs])
        new === getfield(d, i) ||
            ccall(:jl_set_nth_field, Cvoid, (Any, Csize_t, Any), d, i - 1, new)
    end
    return nothing
end
function _merged_value(x::T, x0, ys) where {T}
    (ismutable(x) || !(x0 isa T && all(y -> y isa T, ys))) && return x
    return _merged(x, x0, ys)
end

# One buffer's merge, handed whole to the runner: the shadow `d`, its snapshot `d0`, the
# tasks' copies `cs` and the band count `n`.
struct _ShadowMerge{D, C}
    d::D
    d0::D
    cs::C
    n::Int
end
@inline function _merge_band!(p::_ShadowMerge, b::Int)
    for i in _band_range(Base.OneTo(length(p.d)), p.n, b)
        @inbounds p.d[i] = _merged(p.d[i], p.d0[i], (c[i] for c in p.cs))
    end
    return nothing
end

# `x` plus every copy's change from `x0`. `x` is one entry of a shadow, `x0` that entry in
# the snapshot, `ys` the entry in each task's copy (each began as `x0`). A copy equal to
# `x0` adds nothing; while the sum still equals `x0` a changed copy is taken whole, so an
# entry one task changed gets exactly that task's value. Changes count from `x0`, not `x`:
# an object with a copy per primal is merged once for each. Tuples and immutable structs go
# field by field; fields that are not floats stay as in `x`, as does a struct with an
# undefined field, which the seed shares.
#
# `==` never finds a `NaN` unchanged, and a `NaN` that its task cleared would stay. So a sum
# that comes out `NaN` is taken again with `isequal`, which on every entry would cost more.
@inline function _merged(x::T, x0::T, ys) where {T <: Union{AbstractFloat, Complex}}
    acc = _add_changes(==, x, x0, ys)
    return acc == acc ? acc : _add_changes(isequal, x, x0, ys)
end
@inline function _add_changes(same::S, x::T, x0, ys) where {S, T}
    acc = x
    for y in ys
        same(y::T, x0) && continue
        acc = same(acc, x0) ? y : acc + (y - x0)
    end
    return acc
end
_merged(x::Tuple, x0::Tuple, ys) = ntuple(i -> _merged(x[i], x0[i], (y[i] for y in ys)), length(x))
function _merged(x::T, x0::T, ys) where {T}
    (isbitstype(T) || !ismutabletype(T)) && fieldcount(T) > 0 || return x
    all(i -> isdefined(x, i), 1:fieldcount(T)) || return x
    vals = Any[_merged(getfield(x, i), getfield(x0, i), (getfield(y, i) for y in ys))
               for i in 1:fieldcount(T)]
    return ccall(:jl_new_structv, Any, (Any, Ptr{Any}, UInt32), T, vals, fieldcount(T))::T
end
_merged(x, x0, ys) = x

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

# --- Lane bodies of the difference and average bands ---------------------------------- #
#
# One lane on band `b` of `n`. The drivers differ (`_each_task` under `CpuThreaded`,
# `@batch` under `CpuPolyester`) and stay in their extensions; only unboxed values reach
# these.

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
