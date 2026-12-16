# ext/BramblePolyesterExt/batch_reductions.jl: `_batch_dot` and `_batch_dot_masked`, the
# `@batch` reductions of `BramblePolyesterExt` (the module is in ../BramblePolyesterExt.jl).

# --- _batch_dot/_batch_dot_masked (src/space/dot_kernels.jl) ----------------------- #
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
# (src/space/dot_kernels.jl), so a warm call allocates nothing.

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

# A mask crosses `@batch` as a tuple of its 64-bit word vectors (`Bramble._mask_chunks`),
# never as the `BitVector` or `MarkedIndicesUnion` itself, and the weight as its factor
# vectors (`Bramble._factor_weights`); space/dot_kernels.jl has the reason.

# The word accessors are `Bramble`'s own (`_mask_word`, `_mask_nwords`, `_mask_length`,
# utils/marked_indices.jl): `_mask_word` also takes the tuple of word vectors a band here
# gets, and ORs it unrolled by recursion over the tuple. `_mask_bit`, the one-based bit test
# over them, is `Bramble`'s too.

# The masked band body: `_dot_masked_band` for a `SeparableWeights` weight
# (src/space/dot_kernels.jl) over the mask's words rather than the mask, the same line walk
# as `_masked_line_dot` and its terms in the same order, rounded as `CpuPolyester`'s were
# before gpena/Bramble.jl#872 (`_batch_masked_form`).
# Real sums agree with `CpuThreaded`'s when both copies fuse alike, as from `-O1` up, the
# gate's level. On aarch64 a `muladd` does not fuse at `-O0`, so an `-O0` extension image
# loaded beside an `-O2` Bramble image sums a mask differently; that gap is known and no gate
# exercises it. `ComplexF64` sums differ from `CpuThreaded`'s by design (`_masked_madd`).
# The loop stays spelled out here: calling the whole term helper of an earlier version from
# this `@batch` body ran the boundary-mask reduction about 6% slower (2 threads, 401²).
# `_masked_madd` is only the `@inline` multiply-add.
@noinline function _separable_masked_band(u, w::SeparableWeights{D}, v, chunks::Tuple,
        ax, nb::Int, b::Int) where {D}
    T = promote_type(eltype(u), eltype(w), eltype(v))
    form = Bramble._batch_masked_form(T)
    f₁ = first(w.factors)
    n₁ = first(w.dims)
    tail = CartesianIndices(Base.tail(w.dims))
    lo = hi = 0
    g = ntuple(_ -> zero(eltype(w)), Val(D - 1))
    s = zero(T)
    @inbounds for widx in _band_range(ax, nb, b)
        word = _mask_word(chunks, widx)
        base = (widx - 1) * 64
        while word != zero(UInt64)
            i = base + trailing_zeros(word) + 1
            if i > hi
                q = (i - 1) ÷ n₁
                lo = q * n₁
                hi = lo + n₁
                J = tail[q + 1]
                g = ntuple(d -> @inbounds(w.factors[d + 1][J[d]]), Val(D - 1))
            end
            s = Bramble._masked_madd(
                form, s, conj(T(u[i])) * T(v[i]), real(T)(prod((f₁[i - lo], g...))))
            word &= word - 1
        end
    end
    return s
end

# The `SeparableWeights` hooks. `inner₊(uₕ, vₕ, Val(S))` passes the weight as the
# *second* positional argument (space/dot_kernels.jl), so under `CpuPolyester` it is
# `_batch_dot`'s own second parameter -- these dispatch on that position, mirroring the
# `CpuThreaded` methods of `_threaded_dot`/`_threaded_dot_masked` in
# space/dot_kernels.jl, whose band bodies they run. The weight crosses `@batch` as its
# factor vectors and `dims`, not as the struct, for the reason the masks do above, and each
# band rebuilds it from them (`_factor_weights`).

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
                    _take(hu), _factor_weights(_take(hf), dims), _take(hv), ax, nb, b)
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
                    _take(hu), _factor_weights(_take(hf), dims), _take(hv), lin, blocks, b)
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
    chunks = _mask_chunks(mask)
    ax = 1:_mask_nwords(mask)
    Base.disable_sigint() do
        @batch for b in 1:nb
            @inbounds partials[b] = _separable_masked_band(
                _take(hu), _factor_weights(_take(hf), dims), _take(hv), chunks, ax, nb, b)
        end
    end
    return sum(partials)
end
