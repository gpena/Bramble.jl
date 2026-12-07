# ext/BramblePolyesterExt/batch_reductions.jl: `_batch_dot` and `_batch_dot_masked`, the
# `@batch` reductions of `BramblePolyesterExt` (the module is in ../BramblePolyesterExt.jl).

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
