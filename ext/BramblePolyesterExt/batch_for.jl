# ext/BramblePolyesterExt/batch_for.jl: the exception guard `@_task`, the kernel split and
# erased payload, and the `_batch_for!`, `_batch_axis_for!` and `_batch_scatter_for!` hooks.
# The sweeps in replay_sweeps.jl and engine_hooks.jl reuse its `@_task`.

# --- Exceptions inside the split hooks' tasks ---------------------------------------- #
#
# An exception thrown inside a `@batch` task must not leave it. When the host's own chunk
# throws, Polyester's `batch.jl` skips waiting on the worker tasks and ends the
# `GC.@preserve` around their `PtrArray`s while they still run (a segfault in 8 of 12 runs of
# a missing-pattern sweep), and never frees the threads it reserved. So each split hook's
# task body catches, records the failure in an isbits `|` reduction (a scalar Polyester
# keeps in its task buffers, so success allocates nothing, where a flag array would be one
# allocation per call), and once `@batch` has joined every task the host reruns the same
# iterations in order on the original arguments. That raises the exception of the first
# iteration that fails, as a serial sweep of the same colour or band would. Work that threw
# in a task but not on the host is still refused rather than returned.
#
# `@_task function f!(args...) ... end` defines the task's work `f!` and its guard
# `f_threw(args...)`, both `@noinline`; the guard runs `f!` inside the `try` and returns
# whether it threw. LLVM compiles a function that calls `setjmp` conservatively, so the walk
# stays out of it: a `try` around the walk inlined into the `@batch` body ran a 65² fused
# product 1.2x slower (3.0 against 2.5 µs, 4 threads).
macro _task(def)
    call = def.args[1]
    name, args = call.args[1], call.args[2:end]
    guard = Symbol(chopsuffix(string(name), "!"), "_threw")
    # Each argument typed on its own parameter: Julia does not specialise on a `Function`
    # argument a method only passes on, and a bare closure kernel would then be called
    # dynamically, boxing the arrays and ranges it is called with.
    Ts = [Symbol("_T_", a) for a in args]
    targs = [:($a::$T) for (a, T) in zip(args, Ts)]
    def.args[1] = Expr(:where, Expr(:call, name, targs...), Ts...)
    return esc(quote
        @noinline $def
        @noinline function $guard($(targs...)) where {$(Ts...)}
            try
                $name($(args...))
            catch
                return true
            end
            return false
        end
    end)
end

@noinline function _rerun_on_host(f::F, iter) where {F}
    foreach(f, iter)
    throw(ErrorException("a CpuPolyester task threw, but its work did not throw again \
        when rerun on the host"))
end

# --- _batch_for!/_batch_axis_for! (src/utils/threading.jl) ----------------------- #
#
# The counterparts of `_threaded_for!`/`_threaded_axis_for!`: `v[i] = f(i)` over `idxs`, a
# linear range for `_batch_for!` and a `CartesianIndices` for `_batch_axis_for!`, one band of
# `Threads.nthreads()` per `@batch` task (`_put_slab!`: a slab of the range, or of the last
# axis of the `CartesianIndices`, as `Polyester` splits it itself).
#
# `v::AbstractArray` (rather than an unconstrained `v`) so each of these is a genuine
# specialisation of its `src/` stub, not a redefinition of the identical, fully unconstrained
# signature -- precompilation refuses that ("Method overwriting is not permitted"), the same
# reason `ext/BrambleSparseMatricesCSRExt.jl` bounds its own `_csr_backend` with `T <: Number`.
#
# A kernel Bramble defines does not cross `@batch` whole: `_RₕKernel` holds the coordinate
# vectors and a `_MaskedKernel` its `BitVector`s, and any GC reference puts Polyester's
# argument box on the heap. `v` crosses as a top-level loop argument and the kernel as one
# `_batch_split` (`_split_or_whole`, in `replay_sweeps.jl` and `engine_hooks.jl`), each task
# rebuilding it around the `PtrArray`s: the `_RₕKernel` points, the `_AvgKernel` half points
# and the weight build's `Fix1(__prod, factors)` vectors in place. A `_MaskedKernel`'s masks first become
# their 64-bit word vectors (`_for_host_raw`), each rebuilt as `_ChunkBits`, a bit test over
# the words. A single-iteration `@batch` runs its body inline on the plain `Vector`s, which
# the rebuild accepts as well.
#
# Only those kernel types split (`_splits_kernel`), and only around a user function with
# nothing to split (isbits: no captured arrays). A user closure over an array crosses whole
# with its kernel, in the erased payload (`_erased_batch` below): rebuilt, it would capture
# a `PtrArray` in place of its `Vector`, which a method typed on `Vector` rejects and an
# `isa Vector` branch reads differently. So does any other kernel, and a kernel the split
# cannot take apart (a `BigFloat` target). A throwing kernel (a user function evaluated per
# point) is caught in the task and rerun on the host (`@_task` below), so its exception
# reaches the caller unchanged. An index collection other than a unit range or a
# `CartesianIndices` (a `Vector{Int}`, a stepped range) is cut into bands of positions
# (`_batch_each!`).
#
# The kernel argument is `::F where {F}` because `Base.Fix1 <: Function`: Julia does not
# specialise on an unannotated `Function` argument it only passes on, so the split was
# built from an abstractly typed kernel and boxed on the heap on every weight build.

# One mask's 64-bit words, indexed as the `BitVector` they came from (`_mask_bit`, in `batch_reductions.jl`).
struct _ChunkBits{C}
    chunks::C
end
@inline Base.getindex(b::_ChunkBits, i::Int) = _mask_bit((b.chunks,), i)

_for_host_raw(f) = f
function _for_host_raw(k::_MaskedKernel{K, <:Tuple{Vararg{BitVector}}}) where {K}
    return _MaskedKernel(k.kernel, map(m -> _ChunkBits(m.chunks), k.masks), k.zeroval)
end

# Whether a kernel of type `K` crosses `@batch` split: one Bramble defines, around a user
# function `F` that is isbits. A type test, so it folds.
_splits_kernel(::Type) = false
_splits_kernel(::Type{<:_RₕKernel{F}}) where {F} = isbitstype(F)
_splits_kernel(::Type{<:_AvgKernel{F}}) where {F} = isbitstype(F)
_splits_kernel(::Type{<:Base.Fix1{typeof(__prod), <:Tuple{Vararg{AbstractVector}}}}) = true
_splits_kernel(::Type{<:_MaskedKernel{K}}) where {K} = _splits_kernel(K)

# The kernel as the tasks receive it: split when `_splits_kernel` allows it, whole otherwise.
@inline function _kernel_parts(f::F, hot...) where {F}
    raw = _for_host_raw(f)
    _splits_kernel(F) && return _split_or_whole(raw, hot...)
    return _Whole(), raw
end

# Band `b` of `n` of `idxs`: a slab of a range, or of a `CartesianIndices`' last axis.
@inline _slab(idxs::AbstractRange, n::Int, b::Int) = _band_range(idxs, n, b)
@inline function _slab(idxs::CartesianIndices, n::Int, b::Int)
    ax = idxs.indices
    return CartesianIndices((Base.front(ax)..., _band_range(last(ax), n, b)))
end

# The store each sweep makes at index `i`: `v[i] = k(i)` for `_batch_for!` and
# `_write_components!(mats, k(i), i)` for `_batch_scatter_for!`. One isbits tag names it, and
# one set of tasks and runners below serves both sweeps (`_put!` one index, `_put_slab!` a
# slab). The destination, `v` or `mats`, stays a payload argument of its own: only an
# argument, or an element of a tuple argument, crosses as `_Raw`; inside a struct it would
# cross as `_Obj`, and each store would go through the array object.
struct _Fill end
struct _Scat end
@inline _put!(::_Fill, v, k::K, i) where {K} = (@inbounds v[i] = k(i); nothing)
@inline function _put!(::_Scat, mats, k::K, i) where {K}
    @inbounds _write_components!(mats, k(i), i)
    return nothing
end
# The arrays the split takes as `hot`.
@inline _hot(::_Fill, v) = (v,)
@inline _hot(::_Scat, mats) = mats

# The store over a slab, a `CartesianIndices` one walked as `Polyester` walks it, a plain
# loop over its last axis around one over the others. A loop over the slab as one
# `CartesianIndices` ran the weight build 1.3x slower at 1025² (210 against 160 µs, 4
# threads). The loops store directly, not through `_put!`: each call a new kernel reaches
# is one more instance to infer.
@inline function _put_slab!(::_Fill, v, k::K, r) where {K}
    for i in r
        @inbounds v[i] = k(i)
    end
    return nothing
end
@inline function _put_slab!(::_Fill, v, k::K, c::CartesianIndices) where {K}
    ax = c.indices
    inner = CartesianIndices(Base.front(ax))
    for j in last(ax), J in inner

        I = CartesianIndex(J, j)
        @inbounds v[I] = k(I)
    end
    return nothing
end
@inline function _put_slab!(::_Scat, mats, k::K, r) where {K}
    for i in r
        @inbounds _write_components!(mats, k(i), i)
    end
    return nothing
end

# Each task copies its destination and rebuilt kernel through a local `Ref` before the loop.
# A task body reads its arguments through pointers, and LLVM reloads a field read that way
# after every store through `v`, which might alias it: the weight build's fill reloaded both
# vectors' pointers per point and took 163 µs at 1025² (4 threads, -O1), about what the
# boxed parent took. Copied into the `Ref`, the fields load once and the same build ran in
# 90 µs. Written out in each task, not behind a helper: inlined through
# one, the `Ref` was elided and the reloads came back.
#
# A unit range starting at 1 (every `Rₕ!`/`avgₕ!` sweep) gets its own copy of the loop, its
# slab cut from `Base.OneTo`, so LLVM sees the start and runs one counter for the index and
# for `i - 1`. Cut from the range as the payload holds it, the counter took one more
# instruction per point, and a masked `Rₕ!` at 1025² ran 6% slower (111 against 105 µs,
# 4 threads).
@_task function _split_slab!(tag, skel, arrays, dst, idxs, n, b)
    w, k = Ref((dst, _rejoin(skel, arrays)))[]
    if _from_one(idxs)
        _put_slab!(tag, w, k, _slab(Base.OneTo(last(idxs)), n, b))
    else
        _put_slab!(tag, w, k, _slab(idxs, n, b))
    end
    return nothing
end
@inline _from_one(idxs::AbstractUnitRange) = first(idxs) == 1
@inline _from_one(idxs) = false

# Which index collections a sweep cuts into slabs: the fill takes unit ranges and
# `CartesianIndices`, the scatter any range (stepped, descending). A type test, so it folds.
_slabbed(::_Fill, ::Union{AbstractUnitRange, CartesianIndices}) = true
_slabbed(::_Scat, ::AbstractRange) = true
_slabbed(tag, idxs) = false

# The sweep both entries share: per index for any other collection or on offset axes, else
# by slabs, the kernel split or whole. The fill's entry has one method, as the stub's
# `RefValue` method beside it needs (two would be ambiguous with it), so `_slabbed` sorts its
# index collections here.
function _batch_sweep!(tag, dst, idxs, f::F) where {F}
    (!_slabbed(tag, idxs) || _offset(idxs, _hot(tag, dst)...)) &&
        return _batch_each!(tag, dst, idxs, f)
    skel, arrays = _kernel_parts(f, _hot(tag, dst)...)
    a, n = _ascending(idxs), Threads.nthreads()
    failed = GC.@preserve f _erased_batch(_split_slab_threw, n, tag, skel, arrays, dst, a, n)
    failed && Base.inferencebarrier(_rerun!)(tag, dst, f, idxs)
    return nothing
end
# The sweeps' `@batch` loop is typed on nothing that depends on the kernel, so a new user
# function compiles no Polyester method. The guarded task and its arguments (the kernel,
# split or whole, its arrays, the destinations, the index range) are encoded as one payload
# of plain data, from the declared types (`_enc_type`): isbits values as they are; each
# value held by reference (a mutable object, a type, a `Symbol`, a `String`, any field of a
# non-concrete declared type) as its address (`_Obj`); a field declared as a union of isbits
# types inline (`_U`); a tuple element by element; and any other immutable value (a
# `SubArray`, a closure) field by field (`_Fields`). Only an argument itself, or an element
# of a tuple argument, crosses as `_Raw` (below); a field inside `_Fields` crosses as `_Obj`,
# `_U` or `_Fields` again, never as `_Raw`, so `_dec` rebuilds the value with its own field
# types. One generated function per argument type emits the whole nested encode as one flat
# expression, and one the decode, so inference meets no recursion: a recursive encoder
# widened three levels down and boxed the payload. The caller roots the arguments with
# `GC.@preserve` for the whole loop and holds the payload in a `Ref`. The loop captures only
# two pointers, the payload's and that of a C-callable entry compiled for the payload's type,
# which decodes the arguments (`unsafe_pointer_to_objref`) and runs the task. `_erased_run`
# and Polyester's machinery under it are compiled once, in this extension's image, for every
# kernel and user function. A throwing task is rerun on the host through the original
# arguments, behind `Base.inferencebarrier`, so the caller does not infer the rerun's
# closure over the user function.
struct _Obj{A}
    p::Ptr{Cvoid}
end
struct _Fields{T, E}
    e::E
end
# A field declared as a union of isbits types, held inline as the field holds it.
struct _U{U}
    x::U
end
# A dense array of isbits elements (an `Array`, a contiguous view of one, a reshape of one)
# crosses as `_Raw`, its pointer and dimensions: the band bodies index it with no array
# object to reload. It stays rooted through `GC.@preserve` on the caller's arguments.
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
# The address of an object held by reference: no box, as the value is one already.
@inline _vptr(x) = ccall(:jl_value_ptr, Ptr{Cvoid}, (Any,), x)
# At generation time: how a value declared `T` crosses.
function _enc_type(@nospecialize(T))
    isbitstype(T) && return T
    isconcretetype(T) || return Base.isbitsunion(T) ? _U{T} : _Obj{T}
    Base.allocatedinline(T) || return _Obj{T}
    return _Fields{T, Tuple{(_enc_type(fieldtype(T, i)) for i in 1:fieldcount(T))...}}
end
function _enc_expr(@nospecialize(T), ex)
    E = _enc_type(T)
    E === T && return ex
    E <: _U && return :($E($ex))
    E <: _Obj && return :($E(_vptr($ex)))
    fs = [_enc_expr(fieldtype(T, i), :(getfield($ex, $i))) for i in 1:fieldcount(T)]
    return :($E($(Expr(:tuple, fs...))))
end
function _dec_expr(@nospecialize(E), ex)
    E <: _U && return :(getfield($ex, :x))
    E <: _Obj && return :(unsafe_pointer_to_objref(getfield($ex, :p))::$(E.parameters[1]))
    E <: _Fields || return ex
    T, F = E.parameters
    fs = [_dec_expr(fieldtype(F, i), :(getfield(getfield($ex, :e), $i)))
          for i in 1:fieldcount(F)]
    return T <: Tuple ? Expr(:call, :tuple, fs...) : Expr(:new, T, fs...)
end
@generated function _enc_value(x)
    return Expr(:block, Expr(:meta, :inline), _enc_expr(x, :x))
end
@inline _enc(x) = _enc_value(x)
@inline _enc(x::Tuple) = map(_enc, x)
@inline function _enc(x::_Rawable{T}) where {T}
    return isbitstype(T) ? _Raw{T, ndims(x)}(pointer(x), size(x)) : _enc_value(x)
end
# An array the task must index as the caller does (offset axes): field by field, never `_Raw`.
struct _Keep{A}
    a::A
end
@inline _enc(k::_Keep) = _enc_value(k.a)
@generated function _dec(x)
    return Expr(:block, Expr(:meta, :inline), _dec_expr(x, :x))
end
@inline _dec(t::Tuple) = map(_dec, t)
function _slab_entry(p::Ptr{P}, b::Int) where {P}
    t = _dec(unsafe_load(p))
    return Cint(first(t)(Base.tail(t)..., b))
end
@inline _slab_fptr(::Type{P}) where {P} = @cfunction(_slab_entry, Cint, (Ptr{P}, Int))
# Polyester's `@batch` reads `ccall` in its body as a captured variable: call it here.
@inline _call_entry(fp::Ptr{Cvoid}, p::Ptr{Cvoid}, b::Int) = ccall(fp, Cint,
    (Ptr{Cvoid}, Int), p, b) != Cint(0)
# SIGINT is deferred across the launch and the join (see the header): a Ctrl-C raises its
# `InterruptException` from `sigatomic_end`, once the tasks have joined.
@noinline function _erased_run(fp::Ptr{Cvoid}, p::Ptr{Cvoid}, n::Int)
    failed = false
    Base.sigatomic_begin()
    @batch reduction=((|, failed),) for b in 1:n
        failed |= _call_entry(fp, p, b)
    end
    Base.sigatomic_end()
    return failed
end
@inline function _erased_batch(task::T, n::Int, args...) where {T}
    pay = _enc((task, args...))
    r = Ref(pay)
    return GC.@preserve args r _erased_run(_slab_fptr(typeof(pay)),
        Ptr{Cvoid}(pointer_from_objref(r)), n)
end
@noinline _rerun!(tag, dst, f, idxs) = _rerun_on_host(i -> _put!(tag, dst, f, i), idxs)

# Any other index collection (a `Vector{Int}`, a stepped range), and any destination or
# index range with offset axes, which the slabs (`_band_range` counts positions from 1)
# would misplace: bands of positions in `idxs` (`_batch_each!` below).
@inline _offset(arrays...) = any(Base.has_offset_axes, arrays)

# `@batch` splits its range assuming a positive step: on a descending range (`9:-1:1`) it
# skips every index, and on a `CartesianIndices` with a descending axis it hangs. The slabs
# are cut from `_ascending(idxs)`, the same indices in ascending order: `_band_range` of a
# descending `StepRange{UInt, Int}` comes back with a corrupt step, which `@batch` reads as
# empty. Order does not matter, since each sweep writes distinct entries. `_rerun_on_host`
# keeps the original collection, so a throwing kernel raises the same first exception as
# `CpuSerial`.
@inline _ascending(r::AbstractUnitRange) = r
@inline _ascending(r::AbstractRange) = step(r) < 0 ? reverse(r) : r
@inline _ascending(c::CartesianIndices) = CartesianIndices(map(_ascending, c.indices))
@inline _ascending(idxs) = idxs

# Bands of positions in `idxs`, not of indices, so any collection in any order splits. The
# destinations and `idxs` cross as `_Keep`, so a view with offset axes keeps them: a 1-based
# `_Raw` in its place wrote other cells of the parent.
@_task function _each_slab!(tag, skel, arrays, dst, idxs, n, b)
    w, k = Ref((dst, _rejoin(skel, arrays)))[]
    o = firstindex(idxs) - 1
    for j in _band_range(1:length(idxs), n, b)
        @inbounds _put!(tag, w, k, idxs[o + j])
    end
    return nothing
end
@inline _keep(::_Fill, v) = _Keep(v)
@inline _keep(::_Scat, mats) = map(_Keep, mats)

function _batch_each!(tag, dst, idxs, f::F) where {F}
    skel, arrays = _kernel_parts(f, _hot(tag, dst)...)
    n = Threads.nthreads()
    failed = GC.@preserve f _erased_batch(_each_slab_threw, n, tag, skel, arrays,
        _keep(tag, dst), _Keep(idxs), n)
    failed && Base.inferencebarrier(_rerun!)(tag, dst, f, idxs)
    return nothing
end

Bramble._batch_for!(v::AbstractArray, idxs, f::F) where {F} = _batch_sweep!(_Fill(), v, idxs, f)

function Bramble._batch_axis_for!(v::AbstractArray, idxs::CartesianIndices, f::F) where {F}
    return _batch_sweep!(_Fill(), v, idxs, f)
end

# --- _batch_scatter_for! (src/utils/threading.jl) --------------------------------- #
#
# Mirrors `_threaded_scatter_for!`: `g` is evaluated once per index and its tuple of results
# is unpacked into every destination array in `mats` by `_write_components!` (unrolled at
# compile time, so this stays a single scalar write per component, not a tuple allocation).
# `mats` crosses as top-level arrays and `g` as `_batch_for!`'s kernels do above.

# `idxs::AbstractRange` and `idxs::AbstractArray` both specialise the stub's fully
# unconstrained signature (`_batch_scatter_for!(mats::Tuple, idxs, g)`). The range method
# serves `project!` (operators/projection.jl), which passes `1:n`; any other index set, a
# `Vector{Int}` or a `CartesianIndices`, takes the per-index loop of the array method below.
function Bramble._batch_scatter_for!(mats::Tuple, idxs::AbstractRange, g::G) where {G}
    return _batch_sweep!(_Scat(), mats, idxs, g)
end

function Bramble._batch_scatter_for!(mats::Tuple, idxs::AbstractArray, g::G) where {G}
    return _batch_each!(_Scat(), mats, idxs, g)
end
