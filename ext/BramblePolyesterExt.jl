# ext/BramblePolyesterExt.jl: the Polyester-batched sweeps behind `CpuPolyester`.
#
# Fourteen hooks in `src/` are `@noinline` methods that error naming Polyester. This file
# defines each of them, as the `Polyester.@batch` counterpart of an existing
# `Threads.@threads` body, called from the identical call site once `execution_policy`
# resolves to `CpuPolyester()` instead of `CpuThreaded()`. The colouring, the band splitting
# and, critically, the matrix/vector zeroing that happens in the *callers*
# (`_assemble_bilinear!`, `assemble_parallel!`, `_assemble_linear!`) are untouched by this
# file: it only supplies what runs once the caller has already zeroed and dispatched.
#
# `src/utils/linear_algebra.jl`: `_batch_for!`, `_batch_axis_for!`, `_batch_scatter_for!`,
# `_batch_dot` and `_batch_dot_masked`.
#
# `src/assembly/bilinear_execution.jl`: `_batch_bilinear_colour_replay!` and
# `_batch_bilinear_band_replay!`.
#
# `src/assembly/linear.jl`: `_batch_linear_colour_sweep!` and `_batch_linear_band_sweep!`.
#
# `src/utils/linear_algebra.jl`: `_batch_run_bands!`, the `@batch` counterpart of
# `_run_bands!`'s `CpuThreaded` arm, generic over the band function `f`. The difference and
# average engines (`src/operators/difference.jl`, `src/operators/average.jl`) reach it as
# the divergence, curl, shift and multigrid engines do, with `_difference_band!`,
# `_average_band!` or `_centered_average_band!` as `f`.
#
# `src/assembly/matrix_free.jl`: `_batch_mf_bands!`, the fused matrix-free product, one band
# per `@batch` task.
#
# `src/space/vectorelement.jl`: `_batch_broadcast!`, one `_broadcast_band!` per band of a
# fused broadcast.
#
# `src/assembly/kronecker.jl`: `_batch_kron_lines!`, which runs a `KroneckerLinearOperator`
# product's grid lines under `@batch` when the operator's own policy is `CpuPolyester`.
#
# `src/problems/semidiscrete_rhs.jl`: `_batch_csr_spmv!`, which runs the explicit
# right-hand side's product `du .-= A u` one compressed row per `@batch` iteration.
#
# A threaded refill replays recorded `nzval` positions instead of searching, for every unit.
# `_batch_bilinear_band_replay!`/`_batch_bilinear_colour_replay!` are the `@batch`
# counterparts of the `Threads.@threads` bodies `_launch_band_colour!` and `_launch_colour!`
# run under `CpuThreaded` (bilinear_execution.jl): the colouring is identical,
# `_replay_point!` reads the recording at each point.
#
# `Polyester.@batch` accepts a `CartesianIndices` directly (`closure.jl`'s own `splitloop`
# already splits it along its last axis, the same trick `_threaded_axis_for!` hand-rolls for
# `Threads.@threads`), so none of the manual axis-chunking `src/utils/linear_algebra.jl` uses
# for the threaded path is reproduced here. Axis-chunking helps `Threads.@threads` (it removes a linear-index conversion `Threads`
# cannot avoid on its own) but hurts `@batch`, which already does the equivalent split
# internally -- chunking on top would split twice. The reductions are the exception: they
# run `CpuThreaded`'s own bands (`_last_axis_chunks` included), so their sums equal
# `CpuThreaded`'s bitwise.
#
# Allocation. A warm `CpuPolyester` call allocates 0 B, on any grid, bar the limits
# below. Polyester's argument box is the only source, bar a task's first reduction of an
# eltype, which allocates that task's `Threads.nthreads()` partial sums once (`_partials`).
# `@batch` copies the arguments its loop captures into a `ManualMemory.Reference` on every
# call. The box is on the stack when it holds only plain arrays and isbits values (arrays
# become `PtrArray`s), and on the heap when it holds one GC reference. So no loop captures a
# form, a space, a mesh, a sink or a `SparseMatrixCSC` whole. Bramble's own kernels and walk
# arguments go through `_batch_split` (`src/utils/batch_split.jl`): the arrays cross as
# top-level loop arguments, the rest as an isbits skeleton, and each task calls
# `_batch_rebuild` on them (`_batch_for!`, the replay, linear and bilinear sweeps,
# `_batch_mf_bands!`). `_batch_run_bands!` and `_batch_csr_spmv!` capture only
# arrays and isbits values: `Dcₓ!`, `D̃ₓ!` and `divcₕ!` hand `_batch_run_bands!` the mesh's
# own spacings array and average it per point (gpena/Bramble.jl#998, #1062), the jacobian
# refill's space and stencils cross as one `_batch_split` (`_jf_values!`), and
# `_batch_broadcast!`, `_batch_kron_lines!` and `_batch_dot` rebuild their light structs
# inside each task (`_bc_host_rebuild`, `_kron_host_rebuild`, `_weights`). The test file's
# "allocation under CpuPolyester" testset asserts 0 B for each path.
#
# A kernel the split cannot take apart (a user closure over an array, or data it cannot
# split) crosses `@batch` whole, so that a method typed on `Vector` and an `isa Vector`
# branch in user code still see the `Vector` and not a `PtrArray` (`_splits_kernel` below).
# Captured by the loop, it would put a GC reference in the box and heap-allocate it. So it
# crosses in the type-erased payload the split kernels use (`_erased_batch` below): every
# object it holds crosses as its address, and each task rebuilds the kernel around the same
# objects. `avgₕ!` over such a closure allocates 0 B, and user code sees its own `Vector`.
#
# Boxing remains, and never gives a wrong result, for a `BigFloat`, a `Dict` or a `String`
# in a form (`_batch_splittable`), and for a reduction over storage other than a dense
# vector or a contiguous view of one (`_Opaque`). A task body runs under an exception guard
# (`@_task` below), so a throw inside a task reaches the caller with `CpuSerial`'s
# exception type and text, never as a crash. No `CpuPolyester` call reaches
# `Threads.@threads` or `Threads.@spawn`.
#
# Interrupts. Every `@batch` loop in this file defers SIGINT from its launch to its join: a
# guarded loop between `Base.sigatomic_begin()` and `Base.sigatomic_end()`, an unguarded one
# inside `Base.disable_sigint`. So do the Enzyme rules' task loops (`_handed`,
# BrambleEnzymePolyesterExt/sweeps.jl); their other derivative loops do not. A Ctrl-C
# during a sweep then raises an `InterruptException` from `sigatomic_end`, after every task
# has joined and Polyester has freed its workers.
# Undeferred, it could unwind out of the join and leave Polyester's worker reserved for the
# rest of the session, or land in a guarded task and come back as a serial rerun and an
# `ErrorException`. The limit: Ctrl-C takes effect only when the sweep ends. When the work
# sits in a worker and the host's band is short, the sweep runs to its end first (a 6 s
# worker band signalled at 1.5 s threw at 6.05 s, against 1.55 s undeferred), and a kernel
# that never returns is interrupted only by a forced (repeated) Ctrl-C, which can leave the
# worker reserved.
module BramblePolyesterExt

using Bramble
using Bramble: MarkedIndicesUnion, SeparableWeights, _throw_dot_dim_error,
               _mask_word, _mask_nwords, _mask_length,
               _write_components!, _band_range, _scatter_linear_point!,
               CpuPolyester, _ReplayTarget, _ActionTarget, _replay_point!,
               _broadcast_band!, _kron_line_init!,
               _kron_line_terms!, _kron_host_raw, _kron_host_rebuild, _bc_host_raw,
               _bc_host_rebuild, _MaskedKernel, __prod, _RₕKernel, _AvgKernel,
               ReplaySink, _PairReplaySink, _DiagonalReplayTarget, ActionSink,
               _PairActionSink, _Whole, _split_or_whole, _rejoin, _MFFusedPlan, _MFPass,
               _MF_BAND, _MF_NO_COLLECT, _mf_apply_parts!, _mf_host_ast,
               _threaded_dot, _last_axis_chunks, _partials,
               _separable_line_band, _separable_block_band
using Polyester: Polyester, @batch
using LinearAlgebra: mul!
using PrecompileTools: @setup_workload, @compile_workload

# --- _batch_dot/_batch_dot_masked (src/utils/linear_algebra.jl) -------------------- #
#
# The Polyester counterparts of `CpuThreaded`'s reductions, with the same result. Each cuts
# the work into `Threads.nthreads()` fixed bands, runs the very band bodies `CpuThreaded`
# runs (`_separable_line_band`, `_separable_block_band`), one band per `@batch`
# iteration, stores each band's sum in `partials[b]`, and sums `partials` on the host as
# `CpuThreaded` does. So the result depends on the data and `Threads.nthreads()` only, never
# on how many workers `@batch` finds free: a reduction nested in another `CpuPolyester`
# sweep, which runs every band on one worker, returns the top-level value bitwise. A
# `@batch reduction=((+, s),)` would not: it splits the range by
# the free workers and adds their sums, so a nested call associated differently. The bands
# run here on the `PtrArray`s `@batch` makes, compiled into this extension's image, and
# under `CpuThreaded` on the arrays, from Bramble's. Their sum order is fixed in the source
# (`_fixed_order_sum`), whatever level each image is built at. At
# one thread the unmasked hook calls `_threaded_dot`, which runs `CpuSerial`'s `_dot`, so
# the three policies agree bitwise.
#
# `partials` is this task's own reused buffer, `Bramble._partials(T)`
# (src/utils/linear_algebra.jl), so a warm call allocates nothing.

# The arrays a reduction's bands read cross `@batch` as they are only when the `PtrArray`
# Polyester turns them into runs the band body's loop as the array itself does: a dense
# vector or a contiguous view of one. Any other storage (a strided view in a
# `VectorElement`, say) crosses inside `_Opaque`, which `@batch` passes through untouched,
# and each band unwraps it (`_take`).
# Otherwise the top-level call would run the band body on a strided `PtrArray`, and a nested
# one, which `@batch` runs on the host without converting, on the view itself: two compiled
# bodies, which associated differently while the bands were `@simd` loops
# (their order is fixed in the source). The opaque form
# costs a heap-boxed argument tuple per call, never a different sum.
const _PtrAlike = Union{DenseVector, Base.FastContiguousSubArray{<:Any, 1, <:DenseVector}}

struct _Opaque{A}
    a::A
end

@inline _hand_arrays(xs::Tuple{Vararg{Union{_PtrAlike, Tuple{Vararg{_PtrAlike}}}}}) = xs
@inline _hand_arrays(xs::Tuple) = map(_Opaque, xs)
@inline _take(o::_Opaque) = o.a
# The Enzyme rules' task kernels cross whole and read back through this identity.
@inline _take(k) = k

# A mask crosses `@batch` as a tuple of its 64-bit word vectors, never as the `BitVector` or
# `MarkedIndicesUnion` itself: a struct holding a GC reference puts Polyester's argument box
# on the heap, while each word vector becomes a `PtrArray` (`_mask_chunks`). A `BitVector`
# is the one-vector case.
@inline _mask_chunks(mask::BitVector) = (mask.chunks,)
@inline _mask_chunks(mask::MarkedIndicesUnion) = mask.chunks

# The word accessors are `Bramble`'s own (`_mask_word`, `_mask_nwords`, `_mask_length`,
# utils/linear_algebra.jl): `_mask_word` also takes the tuple of word vectors a band here
# gets, and ORs it unrolled by recursion over the tuple.

# One-based bit test against the word vectors. `MarkedIndicesUnion` has no `getindex` by
# design (see its docstring), so this also spares collecting it into an indexable mask,
# which would allocate on every call.
@inline function _mask_bit(chunks::Tuple, i::Int)
    word = _mask_word(chunks, ((i - 1) >> 6) + 1)
    return ((word >> ((i - 1) & 63)) & 0x1) != 0
end

# The masked band body: `_dot_masked_band` for a `SeparableWeights` weight
# (src/utils/linear_algebra.jl, src/space/inner_product.jl) over the mask's words rather
# than the mask, the same walk and the same `muladd`s in the same order.
# The sums agree when both copies fuse alike, as from `-O1` up, the gate's level. On
# aarch64 a `muladd` does not fuse at `-O0`, so an `-O0` extension image loaded beside an
# `-O2` Bramble image sums a mask differently; that gap is known and no gate exercises it.
# The `muladd` stays spelled out here: calling a shared term helper from this `@batch` body
# ran the boundary-mask reduction about 6% slower (2 threads, 401²).
@noinline function _separable_masked_band(u, w::SeparableWeights, v, cart, chunks::Tuple,
        ax, nb::Int, b::Int)
    T = promote_type(eltype(u), eltype(w), eltype(v))
    s = zero(T)
    @inbounds for widx in _band_range(ax, nb, b)
        word = _mask_word(chunks, widx)
        base = (widx - 1) * 64
        while word != zero(UInt64)
            i = base + trailing_zeros(word) + 1
            s = muladd(conj(T(u[i])) * T(v[i]), T(w[cart[i]]), s)
            word &= word - 1
        end
    end
    return s
end

# The `SeparableWeights` hooks. `inner₊(uₕ, vₕ, Val(S))` passes the weight as the
# *second* positional argument (space/inner_product.jl), so under `CpuPolyester` it is
# `_batch_dot`'s own second parameter -- these dispatch on that position, mirroring the
# `CpuThreaded` methods of `_threaded_dot`/`_threaded_dot_masked` in
# space/inner_product.jl, whose band bodies they run. The weight crosses `@batch` as its
# factor vectors and `dims`, not as the struct, for the reason the masks do above, and each
# band rebuilds it from them (`_weights`).
@inline _weights(factors::NTuple{D, VT}, dims) where {D, VT} = SeparableWeights{
    D, eltype(VT), VT}(factors, dims)

function Bramble._batch_dot(u::AbstractVector, w::SeparableWeights{D}, v::AbstractVector) where {D}
    n = length(w)
    (length(u) == n == length(v)) || _throw_dot_dim_error(length(u), n, length(v))
    T = promote_type(eltype(u), eltype(w), eltype(v))
    nb = Threads.nthreads()
    nb == 1 && return _threaded_dot(u, w, v)
    partials = _partials(T)
    dims = w.dims
    hu, hf, hv = _hand_arrays((u, w.factors, v))
    if D == 1
        ax = 1:first(dims)
        Base.disable_sigint() do
            @batch for b in 1:nb
                @inbounds partials[b] = _separable_line_band(
                    _take(hu), _weights(_take(hf), dims), _take(hv), ax, nb, b)
            end
        end
    else
        # `_last_axis_chunks` clamps the block count to the last axis, as in `CpuThreaded`,
        # whose surplus partial sums stay zero.
        tail = Base.tail(dims)
        lin = LinearIndices(tail)
        blocks = _last_axis_chunks(CartesianIndices(tail), nb)
        fill!(partials, zero(T))
        Base.disable_sigint() do
            @batch for b in 1:length(blocks)
                @inbounds partials[b] = _separable_block_band(
                    _take(hu), _weights(_take(hf), dims), _take(hv), lin, blocks, b)
            end
        end
    end
    return sum(partials)
end

function Bramble._batch_dot_masked(
        u::AbstractVector, w::SeparableWeights{D}, v::AbstractVector,
        mask::Union{BitVector, MarkedIndicesUnion}
) where {D}
    n = length(w)
    (length(u) == n == length(v) == _mask_length(mask)) ||
        _throw_dot_dim_error(length(u), n, length(v), _mask_length(mask))
    T = promote_type(eltype(u), eltype(w), eltype(v))
    nb = Threads.nthreads()
    partials = _partials(T)
    dims = w.dims
    hu, hf, hv = _hand_arrays((u, w.factors, v))
    cart = CartesianIndices(dims)
    chunks = _mask_chunks(mask)
    ax = 1:_mask_nwords(mask)
    Base.disable_sigint() do
        @batch for b in 1:nb
            @inbounds partials[b] = _separable_masked_band(
                _take(hu), _weights(_take(hf), dims), _take(hv), cart, chunks, ax, nb, b)
        end
    end
    return sum(partials)
end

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

# --- _batch_for!/_batch_axis_for! (src/utils/linear_algebra.jl) -------------------- #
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
# `_batch_split` (`_split_or_whole` below), each task rebuilding it around the `PtrArray`s:
# the `_RₕKernel` points, the `_AvgKernel` half points and the weight build's
# `Fix1(__prod, factors)` vectors in place. A `_MaskedKernel`'s masks first become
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

# One mask's 64-bit words, indexed as the `BitVector` they came from (`_mask_bit` below).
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

# --- _batch_scatter_for! (src/utils/linear_algebra.jl) ------------------------------ #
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

# --- _batch_bilinear_band_replay!/_batch_bilinear_colour_replay! ---- #
# (src/assembly/bilinear_execution.jl)
#
# `target::_ReplayTarget` -- rather than the stub's unconstrained `target` -- is what makes
# each of these a genuine specialisation of its `src/` stub, so a redefinition of the stub's
# own signature cannot abort the module body partway. A matrix-free product
# (`MatrixFreeOperator`, src/assembly/matrix_free.jl) sweeps through
# the same two hooks with an `_ActionTarget`, the sink adding `α * w * x[col]` into
# `y[row]`: the colouring and the per-point step (`_replay_point!`) are the same.
#
# Neither hook lets `@batch` capture the target, the space or the term whole: each holds GC
# references (a mesh, a sink's vectors), which put the argument box on the heap. The target's
# storage, `nzval` for a replay target and `y`, `x` for an action target, crosses as
# top-level loop arguments (`_replay_parts`). A `PtrArray` wrapped in a struct ran 1.11×
# slower. The target's other fields cross with `sp`, `term` and `mesh_markers` as one
# `_batch_split`, and each task rebuilds the four (`_batch_rebuild`) and joins the target
# back around its storage (`_replay_join`). A single-iteration `@batch` runs its body
# inline on the plain `Vector`s, which the rebuild and the join accept as well. The caller
# (`_sweep_bilinear!`) has already bound the term and checked the weights on the host.
#
# A value `_batch_split` cannot take apart (a `BigFloat` coefficient, an array of
# `BigFloat`s) does not throw: `_split_or_whole` decides from the types, at compile time,
# that the split does not apply, and the loop captures the parts whole, which boxes. The
# storage vectors join the test (`hot`), so a `BigFloat` matrix or vector falls back too.
# Which target type `_replay_join` rebuilds, an isbits tag the split keeps as it is.
struct _Hot{K} end

# A target as its storage vectors (the second `nothing` for a replay target) and the tuple
# of its other fields, led by its tag.
@inline function _replay_parts(t::ReplaySink)
    return t.nzval, nothing, (_Hot{:replay}(), t.point_ptr, t.positions, t.α)
end
@inline function _replay_parts(t::_PairReplaySink)
    cold = (_Hot{:pair}(), t.point_ptr, t.positions, t.positions_t, t.α1, t.α2, t.half)
    return t.nzval, nothing, cold
end
@inline function _replay_parts(t::_DiagonalReplayTarget)
    cold = (_Hot{:diagonal}(), t.point_ptr, t.positions, t.base, t.stride, t.interior, t.α)
    return t.nzval, nothing, cold
end
@inline _replay_parts(s::ActionSink) = s.y, s.x, (_Hot{:action}(), s.α, s.mask, s.geom)
@inline function _replay_parts(s::_PairActionSink)
    cold = (_Hot{:pair_action}(), s.α1, s.α2, s.mask, s.dr, s.dc, s.half, s.geom)
    return s.y, s.x, cold
end

# The inverse of `_replay_parts`, around the arrays a task received.
@inline function _replay_join(h1, _, c::Tuple{_Hot{:replay}, Vararg})
    _, pp, pos, α = c
    return ReplaySink{typeof(h1), typeof(pp), typeof(α)}(h1, pp, pos, α)
end
@inline function _replay_join(h1, _, c::Tuple{_Hot{:pair}, Vararg})
    _, pp, pos, pos_t, α1, α2, half = c
    return _PairReplaySink{typeof(h1), typeof(pp), typeof(α1), typeof(α2)}(
        h1, pp, pos, pos_t, α1, α2, half)
end
@inline _replay_join(h1, _, c::Tuple{_Hot{:diagonal}, Vararg}) = _DiagonalReplayTarget(
    h1, Base.tail(c)...)
@inline _replay_join(y, x, c::Tuple{_Hot{:action}, Vararg}) = ActionSink(
    y, x, Base.tail(c)...)
@inline _replay_join(y, x, c::Tuple{_Hot{:pair_action}, Vararg}) = _PairActionSink(
    y, x, Base.tail(c)...)

# The sweep hooks' shared body. A replay and a right-hand-side scatter differ only in the
# step each task runs per point, `_point(kind, ...)`, which each task builds around the
# arrays it received. So one `@batch` body walks bands and one walks a colour's points, for
# all four hooks, as `_sweep_coloured!` and its loops (bilinear_execution.jl) do for
# `CpuThreaded`. `h1`, `h2` are the storage vectors crossing as top-level loop arguments,
# `cold` the parts crossing as one `_batch_split`, and `lin_indices`, `k1`, `k2` the step's
# isbits rest (`row_offset`, `col_offset` for a replay, `offset`, `α` for a scatter). They
# cross one by one: as one tuple, a 401² `CpuPolyester` right-hand side ran 1.1x slower.
#
# The steps are callable structs rather than closures: a closure was not inlined into the
# band loop, which ran a 401² `CpuPolyester` assembly 1.57x slower.
struct _Replay end
struct _Scatter end

struct _ReplayStep{T, M, S, L, K}
    target::T
    term::M
    sp::S
    lin_indices::L
    mesh_markers::K
    row_offset::Int
    col_offset::Int
end
@inline (p::_ReplayStep)(I) = _replay_point!(
    p.target, p.term, p.sp, I, p.lin_indices, p.mesh_markers, p.row_offset, p.col_offset)

struct _ScatterStep{B, S, M, L, K, A}
    b::B
    sp::S
    term::M
    lin_indices::L
    mesh_markers::K
    offset::Int
    α::A
end
@inline (p::_ScatterStep)(I) = _scatter_linear_point!(
    p.b, p.sp, p.term, I, p.lin_indices, p.mesh_markers, p.offset, p.α)

@inline _point(::_Replay, h1, h2, (c, s, tm, mm), lin_indices, ro, co) = _ReplayStep(
    _replay_join(h1, h2, c), tm, s, lin_indices, mm, ro, co)
@inline _point(::_Scatter, b, _, (s, tm, mm), lin_indices, offset, α) = _ScatterStep(
    b, s, tm, lin_indices, mm, offset, α)

@_task function _sweep_band!(kind, skel, arrays, h1, h2, lin_indices, k1, k2, rest, ax,
        nbands, b)
    point = _point(kind, h1, h2, _rejoin(skel, arrays), lin_indices, k1, k2)
    for I in CartesianIndices((rest..., _band_range(ax, nbands, b)))
        point(I)
    end
    return nothing
end

function _batch_bands!(kind, h1, h2, cold, lin_indices, k1, k2, ax, bidx, nbands, rest)
    skel, arrays = _split_or_whole(cold, h1, h2)
    failed = false
    Base.sigatomic_begin()
    GC.@preserve cold begin
        @batch reduction=((|, failed),) for b in _ascending(bidx)
            failed |= _sweep_band_threw(kind, skel, arrays, h1, h2, lin_indices, k1, k2,
                rest, ax, nbands, b)
        end
    end
    Base.sigatomic_end()
    failed && _rerun_on_host(bidx) do b
        point = _point(kind, h1, h2, cold, lin_indices, k1, k2)
        for I in CartesianIndices((rest..., _band_range(ax, nbands, b)))
            point(I)
        end
    end
    return nothing
end

@_task function _sweep_one!(kind, skel, arrays, h1, h2, lin_indices, k1, k2, I)
    _point(kind, h1, h2, _rejoin(skel, arrays), lin_indices, k1, k2)(I)
    return nothing
end

function _batch_points!(kind, h1, h2, cold, lin_indices, k1, k2, idxs)
    skel, arrays = _split_or_whole(cold, h1, h2)
    failed = false
    Base.sigatomic_begin()
    GC.@preserve cold begin
        @batch reduction=((|, failed),) for I in _ascending(idxs)
            failed |= _sweep_one_threw(kind, skel, arrays, h1, h2, lin_indices, k1, k2, I)
        end
    end
    Base.sigatomic_end()
    failed && _rerun_on_host(I -> _point(kind, h1, h2, cold, lin_indices, k1, k2)(I), idxs)
    return nothing
end

function Bramble._batch_bilinear_band_replay!(
        target::Union{_ReplayTarget, _ActionTarget}, sp, term, ax, bidx, nbands, rest,
        lin_indices, mesh_markers, row_offset, col_offset
)
    h1, h2, c = _replay_parts(target)
    return _batch_bands!(_Replay(), h1, h2, (c, sp, term, mesh_markers), lin_indices,
        row_offset, col_offset, ax, bidx, nbands, rest)
end

function Bramble._batch_bilinear_colour_replay!(
        target::Union{_ReplayTarget, _ActionTarget}, sp, term, idxs, lin_indices, mesh_markers,
        row_offset, col_offset
)
    h1, h2, c = _replay_parts(target)
    return _batch_points!(_Replay(), h1, h2, (c, sp, term, mesh_markers), lin_indices,
        row_offset, col_offset, idxs)
end

# --- _batch_linear_colour_sweep!/_batch_linear_band_sweep! (src/assembly/linear.jl) ---- #
#
# As above, for the right-hand-side sweep: `_scatter_linear_point!` is the shared entry rule
# with the `CpuThreaded` sweep's `_LinearPoint`, and the bodies are the replay's own
# (`_batch_bands!`, `_batch_points!`).
#
# `b::AbstractVector` (matching the `CpuThreaded` reference signature in linear.jl), for the
# same reason the bilinear pair above is now constrained on `A`.
#
# As the replay hooks do, neither captures the space or the term whole: `b` crosses as a
# top-level loop argument, and `sp`, `term` and `mesh_markers` as one `_batch_split` that
# each task rebuilds (`_batch_rebuild`), so the box stays on the stack. The caller
# (`_sweep_parallel!`) has already bound the term to its leaf's marker ids and checked the
# weights on the host (`_bind_walk`), so no `Symbol` region reaches the split. A
# single-iteration `@batch` runs its body inline on the plain `Vector`s, which the rebuild
# accepts as well. Parts that do not split cross whole (`_split_or_whole` above).

function Bramble._batch_linear_colour_sweep!(b::AbstractVector, sp, term, idxs, lin_indices, mesh_markers, offset, α)
    return _batch_points!(
        _Scatter(), b, nothing, (sp, term, mesh_markers), lin_indices, offset, α, idxs)
end

function Bramble._batch_linear_band_sweep!(
        b::AbstractVector, sp, term, ax, bidx, nbands, rest, lin_indices, mesh_markers, offset, α
)
    return _batch_bands!(_Scatter(), b, nothing, (sp, term, mesh_markers), lin_indices,
        offset, α, ax, bidx, nbands, rest)
end

# --- _batch_run_bands! (src/utils/linear_algebra.jl) -------------------- #
#
# `CpuPolyester`'s `_run_bands!`: `f` is whichever band engine (`_difference_band!`, with its
# `_AddScaled` writer for the divergences and curls or without one for the difference
# engine, `_average_band!`, `_avg_backward_inplace!`, ...) the caller passed to
# `_run_bands!` itself, so this stays generic over `f` rather than naming one. The writer is
# isbits and crosses `@batch` by value. `out::AbstractVector` is always the first of
# `args...` at every `_run_bands!` call site (difference.jl, average.jl, kronecker.jl,
# vector_calculus.jl, the ghost operators), the same constraint that
# makes this a genuine specialisation of the `src/` stub rather than a redefinition of its
# fully unconstrained signature. The jacobian
# refill (`_jf_values!`, `_jf_betas!`) splits its space and stencils itself. Its `f` comes
# in a 1-tuple, because a bare function in `rest` is not specialised on.
function Bramble._batch_run_bands!(f::F, nbands::Int, out::AbstractVector, rest::Vararg{Any, N}) where {F, N}
    Base.disable_sigint() do
        @batch for b in 1:nbands
            f(out, rest..., nbands, b)
        end
    end
    return nothing
end

# --- _batch_mf_bands! (src/assembly/matrix_free.jl) -------------------- #
#
# `CpuPolyester`'s fused matrix-free sweep runs one band per `@batch` task, each walking
# every unit over its band, as `_mf_band_task!` does. No plan, form or sink crosses whole,
# since each holds GC references (the spaces' meshes, the form's mutable cache), which put
# the argument box on the heap. `y` and `x` cross as top-level loop arguments, as the replay
# hooks' do (`_replay_parts`), the plan's band cut as its isbits fields, and the sink's `α`
# and mask with the form's walked parts and the plan's geometry as one `_batch_split`. Each
# task rebuilds them and walks `_mf_apply_parts!`. The form's regions are bound on the host
# (`_mf_host_ast`), because a `Symbol` region would not split and the task's rebuilt walk
# state has no label table to bind it against. The rebuilt geometry still names its mesh by
# the walk state's `uid` and version, so it answers the rebuilt space (`_mf_evaluator`). A
# single-iteration `@batch` runs its body inline on the plain `Vector`s, which the rebuild
# accepts as well. The caller (`_mf_product!`) has checked on the host that the plan is the
# product's form's. Parts that do not split cross whole, the host-bound AST among them
# (`_split_or_whole` above). The walk each unit is cut to (`_WalkCut`, or `nothing`)
# crosses with them, its line ranges as `PtrArray`s.
@_task function _mf_band!(skel, arrays, y, x, len, nbands, b, omin, omax)
    (α, mask), Wu, Wv, ast, geom, walk = _rejoin(skel, arrays)
    own = _band_range(1:len, nbands, b)
    _mf_apply_parts!(_MFPass(_MF_BAND, own, omin, omax, _MF_NO_COLLECT),
        ActionSink(y, x, α, mask, geom), Wu, Wv, ast, walk)
    return nothing
end

function Bramble._batch_mf_bands!(
        s::ActionSink, plan::_MFFusedPlan, nbands::Int, walk)
    a = plan.form
    y, x = s.y, s.x
    parts = ((s.α, s.mask), a.trial_space, a.test_space, _mf_host_ast(a), plan.geom, walk)
    skel, arrays = _split_or_whole(parts, y, x)
    len, omin, omax = last(plan.dims), plan.omin, plan.omax
    failed = false
    Base.sigatomic_begin()
    GC.@preserve parts begin
        @batch reduction=((|, failed),) for b in 1:nbands
            failed |= _mf_band_threw(skel, arrays, y, x, len, nbands, b, omin, omax)
        end
    end
    Base.sigatomic_end()
    failed && _rerun_on_host(1:nbands) do b
        _mf_apply_parts!(
            _MFPass(_MF_BAND, _band_range(1:len, nbands, b), omin, omax, _MF_NO_COLLECT),
            ActionSink(y, x, s.α, s.mask, plan.geom), a.trial_space, a.test_space,
            _mf_host_ast(a), walk)
    end
    return nothing
end

# --- _batch_broadcast! (src/space/vectorelement.jl) --------------------------------- #
#
# `CpuPolyester`'s counterpart of `_threaded_broadcast!`: one `_broadcast_band!` per band
# under `@batch`, exactly the shape of the engine hooks above. `v::AbstractVector` (matching
# the `CpuThreaded` reference body), the same reasoning as those hooks, so this is a genuine
# specialisation of the `src/` stub rather than a redefinition of its fully unconstrained
# signature.
#
# Only plain arrays and isbits values cross `@batch`, the tree's leaves as `_bc_host_raw`
# gives them, which each task rebuilds into a `Broadcasted` with `_bc_host_rebuild`
# (vectorelement.jl), so a warm broadcast allocates 0 B. Capturing `bc` whole fails, since
# `@batch` gc-preserves every free variable through `StrideArraysCore.object_and_preserve`,
# whose `Broadcast.Broadcasted` method rebuilds the tree through the 3-argument
# `Broadcasted(f, args, axes)` constructor, and that recomputes the style over the
# already-`preprocess`ed args, where an `Extruded` leaf has no `BroadcastStyle`
# (`MethodError: no method matching ndims(::Type{Extruded{...}})`). A `Ref` box around `bc`
# works but puts Polyester's box on the heap (128 B per call), so it was rejected.
function Bramble._batch_broadcast!(v::AbstractVector, bc, ax)
    n = Threads.nthreads()
    raw = _bc_host_raw(bc)
    Base.disable_sigint() do
        @batch for b in 1:n
            _broadcast_band!(v, _bc_host_rebuild(raw), ax, n, b)
        end
    end
    return nothing
end

# --- _batch_kron_lines! (src/assembly/kronecker.jl) -------------------------------- #
#
# `CpuPolyester`'s host `KroneckerLinearOperator` product: one grid line along axis 1 per
# `@batch` iteration, each line `_kron_line_init!` then `_kron_line_terms!`, exactly the
# serial `_kron_fused!` loop.
#
# Only plain arrays and isbits values cross `@batch`. Those are `y`, `x`, the coefficients,
# `β`, the strides, the line indices, `m`, and each term's factors as `_kron_host_raw`
# gives them (nested tuples of diagonals, CSC `colptr`/`rowval`/`nzval` and `_KronTridiag`
# bands). `@batch` turns every one of those arrays into a `PtrArray` under its own
# `GC.@preserve`, so its argument box holds no GC reference and stays on the stack, and a
# warm product allocates 0 B. Each task rebuilds the light structs (`Diagonal`, `_KronCSC`,
# `_KronTridiag`) around the `PtrArray`s with `_kron_host_rebuild`. Rejected: a `Ref` box
# around the terms (it put Polyester's box on the heap, 272 B per call), and capturing the
# terms whole (the kernels ran at half speed on a struct-wrapped `PtrArray`,
# benchmark/batch_survey.jl candidate 1). `y::AbstractVector` and
# `lines::CartesianIndices` make this a genuine specialisation of the `src/` stub, the same
# reasoning as the hooks above.
function Bramble._batch_kron_lines!(
        y::AbstractVector, terms::Tuple, cs::Tuple, x::AbstractVector, β, ss::Tuple,
        lines::CartesianIndices, m::Int
)
    raw = map(_kron_host_raw, terms)
    Base.disable_sigint() do
        @batch for o in 1:length(lines)
            off = (o - 1) * m
            _kron_line_init!(y, β, off, m)
            _kron_line_terms!(y, map(_kron_host_rebuild, raw), cs, x, Tuple(lines[o]), ss, off,
                m)
        end
    end
    return nothing
end

# --- _batch_csr_spmv! (src/problems/semidiscrete_rhs.jl) ---------------------------- #
#
# `SemidiscretizeRHS`'s product under `CpuPolyester`: row `i` sums
# `nzval[perm[k]] * u[colval[k]]` over its compressed-row slice and subtracts it from `du[i]`,
# so each iteration writes one entry of `du` and none races. `nzval` is `nonzeros(A)` itself,
# gathered through `perm`, so the values are always `A`'s current ones. The arrays are plain arguments, captured directly: `@batch`
# turns each into a `PtrArray`, and with no struct to rebuild around them the row loop runs
# at full speed (benchmark/batch_survey.jl, candidate 3). The accumulator starts from
# `z`, the zero of the promoted element type, computed outside the loop so the sum is
# type-stable for `Dual` and other element types.
function Bramble._batch_csr_spmv!(
        du::AbstractVector, rowptr::AbstractVector{<:Integer},
        colval::AbstractVector{<:Integer}, perm::AbstractVector{<:Integer},
        nzval::AbstractVector, u::AbstractVector
)
    z = zero(promote_type(eltype(du), eltype(nzval), eltype(u)))
    Base.disable_sigint() do
        @batch for i in 1:(length(rowptr) - 1)
            acc = z
            @inbounds for k in rowptr[i]:(rowptr[i + 1] - 1)
                acc += nzval[perm[k]] * u[colval[k]]
            end
            @inbounds du[i] -= acc
        end
    end
    return nothing
end

# The threaded matrix-free apply: `matrix_free_operator` under
# `CpuPolyester` in 1D-3D on non-uniform meshes, in the forms the tests and users reach --
# the policy passed to the operator or carried by the mesh backend, with and without
# `dirichlet = :boundary`, and the 3- and 5-argument `mul!`; then the other first-call
# paths of benchmark/polyester_first_call.jl that cost 100 ms or more.
#
# The calls of benchmark/polyester_first_call.jl, except its `_newf` rows, which time a user
# function no workload can name, made from inside functions that take their arguments as
# ordinary values. Code in a user's function is inferred statically, so its
# call sites carry the partly abstract types inference sees there (`<:Tuple{...}`,
# unbound `_MFFusedPlan` parameters). Calls made at top level are dispatched at run time on
# the concrete values and cache other instances, which leave the first call to infer these.
function _pw_first_calls(u, w, g, a, l, x, y)
    avgₕ!(u, g)
    innerₕ(u, w)
    w .= 2.0 .* u .+ w
    A = Bramble.allocate_system_matrix(a)
    assemble!(A, a)
    assemble!(A, a)
    Bramble.semidiscretize_rhs(semidiscretize(a, l))(y, x, nothing, 0.0)
    return nothing
end
_pw_kron_call(a, x, y) = (mul!(y, kronecker_operator(a), x); nothing)
_pw_mf_call(a, x, y) = (mul!(y, matrix_free_operator(a), x); nothing)
# The eager operators on a grid function, the composite projection and the masked inner
# product, whose first calls each took 150 to 300 ms with nothing cached.
function _pw_operator_calls(u, w, U, g)
    Bramble.D₋ₓ(u)
    Bramble.M₊ₓ(u)
    Bramble.Mcₕ(u, 1)
    Bramble.S₋ₓ(u)
    Rₕ!(U, x -> (g(x), x[1]))
    inner₊(u, w, Val(()); markers = (:boundary,))
    return nothing
end

if Bramble.PRECOMPILE_WORKLOAD
    @setup_workload begin
        _pw_form(W) = form(W, W, (u, v) -> innerₕ(u, v) + inner₊(∇ₕ(u), ∇ₕ(v)))
        @compile_workload begin
            for (X, n) in (
                (interval(0.0, 1.0), 6),
                (interval(0.0, 1.0) × interval(0.0, 1.0), (5, 4)),
                (box((0.0, 0.0, 0.0), (1.0, 1.0, 1.0)), (4, 3, 3))
            )
                nu = map(_ -> false, n)
                W = gridspace(mesh(domain(X), n, nu))
                Wp = gridspace(mesh(domain(X), n, nu; backend = backend(policy = CpuPolyester())))
                x = ones(ndofs(W))
                y = similar(x)
                mul!(y, matrix_free_operator(_pw_form(W); policy = CpuPolyester()), x)
                mul!(y, matrix_free_operator(_pw_form(Wp)), x)
                op = matrix_free_operator(_pw_form(Wp); dirichlet = :boundary)
                mul!(y, op, x)
                mul!(y, op, x, 0.5, 2.0)
                # The other paths whose first call paid 100 ms or more.
                g(x) = sum(x)
                u = Rₕ(Wp, g)
                w = Rₕ(Wp, x -> x[1])
                a = _pw_form(Wp)
                l = form(Wp, v -> innerₕ(u, v))
                xp = ones(ndofs(Wp))
                yp = similar(xp)
                _pw_first_calls(u, w, g, a, l, xp, yp)
                _pw_mf_call(a, xp, yp)
                length(n) > 1 && _pw_kron_call(a, xp, yp)
                _pw_operator_calls(u, w, element(Wp × Wp), g)
            end
        end
    end
end

end
