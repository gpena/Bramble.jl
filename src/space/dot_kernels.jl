# dot_kernels.jl

# The `_dot` table in `dot_kernels.jl`: the separable, masked, threaded and device kernels, and
# the entries that dispatch on the execution policy. Moved out of `inner_product.jl` and
# `linear_algebra.jl` (now `utils/threading.jl`).

# Weight-side specializations of `_dot`/`_dot_masked` (below, in `dot_kernels.jl`) for a
# lazy `SeparableWeights` (scalar_gridspace.jl): `weights(Wₕ, Val(S))` returns one of these
# for every staggered set `S` that is neither `()` nor a singleton (gpena/Bramble.jl#115,
# #234).
#
# The unmasked `_dot` walks the grid one axis-1 line at a time. The outer loop runs over
# `CartesianIndices(w.dims[2:D])`; for each line it forms the scalar
# `c = ∏_{d ≥ 2} factors[d][I_d]` once, then sums the line's contiguous `dims[1]` terms
# `conj(u[k]) * v[k] * factors[1][i₁]` in the fixed order of `_fixed_order_sum`, as the
# threaded bands do (gpena/Bramble.jl#942). Each term, and then `c` times the line sum, is
# added with `_dot_fma`: `fma` for a real `T`, rounded once at every optimisation level, and
# `_band_madd` for a complex one. A `muladd` loop rounds differently at `-O2
# --check-bounds=yes`, so plain and ghost `normₕ` differed in the last bit
# (gpena/Bramble.jl#1486).
# For D = 1 there is one line and `c = one(T)`. Nothing is allocated and the weight tensor
# is never formed.
#
# The masked methods only visit marked indices, through `_masked_line_dot` below: it finds
# the axis-1 line of a marked index once per line and reads `factors[1]` by offset inside it.
#
# `CpuSerial` and `CpuThreaded` reach these methods by dispatch on the weight type;
# `CpuPolyester` goes to `_batch_dot`/`_batch_dot_masked` before the weight is consulted, and
# `CpuThreadTeams` to its own `_dot`/`_dot_masked` methods further down in
# `dot_kernels.jl`.
@inline function _dot(
        u::AbstractVector, w::SeparableWeights{D, <:Any, VT}, v::AbstractVector
) where {D, VT}
    # The factors are indexed directly below, so repeat `getindex`'s device guard (#310).
    locality(VT) isa DeviceLocality && _throw_device_scalar_weights()
    n = length(w)
    (length(u) == n == length(v)) || _throw_dot_dim_error(length(u), n, length(v))
    T = promote_type(eltype(u), eltype(w), eltype(v))
    s = zero(T)
    f₁ = first(w.factors)
    n₁ = first(w.dims)
    @inbounds for (line, J) in enumerate(CartesianIndices(Base.tail(w.dims)))
        c = one(T)
        for d in 2:D
            c *= T(w.factors[d][J[d - 1]])
        end
        offset = (line - 1) * n₁
        line_sum = _fixed_order_sum(1:n₁, T) do t, i₁
            k = offset + i₁
            return @inbounds _dot_fma(conj(T(u[k])) * T(v[k]), T(f₁[i₁]), t)
        end
        s = _dot_fma(c, line_sum, s)
    end
    return s
end

@inline function _dot_masked(
        u::AbstractVector, w::SeparableWeights{D}, v::AbstractVector,
        mask::Union{BitVector, MarkedIndicesUnion}
) where {D}
    n = length(w)
    (length(u) == n == length(v) == _mask_length(mask)) ||
        _throw_dot_dim_error(length(u), n, length(v), _mask_length(mask))
    T = promote_type(eltype(u), eltype(w), eltype(v))
    form = _serial_masked_form(T, eltype(u), eltype(v), eltype(w), Val(D))
    return _masked_line_dot(zero(T), u, w, v, mask, 1:_mask_nwords(mask), T, form)
end

# What crosses `@batch` in place of the weight and the mask, for the `CpuPolyester` hooks
# (`BramblePolyesterExt`) and their Enzyme rules (`BrambleEnzymePolyesterExt`). A struct
# that holds a GC reference puts Polyester's argument box on the heap
# (JuliaSIMD/Polyester.jl#173), so the weight goes as its factor vectors and `dims`, and
# each band rebuilds it with `_factor_weights`. A mask goes as the tuple of its 64-bit word
# vectors (`_mask_chunks`), each of which becomes a `PtrArray`; a `BitVector` is the
# one-vector case, and `nothing` is no mask.
@inline _factor_weights(factors::NTuple{D, VT}, dims) where {D, VT} = SeparableWeights{
    D, eltype(VT), VT}(factors, dims)
@inline _mask_chunks(::Nothing) = nothing
@inline _mask_chunks(mask::BitVector) = (mask.chunks,)
@inline _mask_chunks(mask::MarkedIndicesUnion) = mask.chunks

# `CpuThreaded` counterparts of the methods above, reached by dispatch on the weight
# type, so a `SeparableWeights` is never read through its linear `getindex`.
#
# The dense method splits `CartesianIndices(Base.tail(w.dims))` along its last axis into
# `Threads.nthreads()` static bands via `_last_axis_chunks` (`src/utils/threading.jl`,
# already used by `_threaded_axis_for!` to split the same way), each band's task
# walking its lines with the serial line-sum structure -- the trailing-factor product `c`
# and a line sum over axis 1, in a fixed order (`_separable_block_band` below) -- and
# landing one partial sum in a fixed `Threads.nthreads()`-length buffer, summed serially at
# the end (the same shape `_threaded_dot_masked` in `dot_kernels.jl` uses). A line's
# offset into `u`/`v` is `(LinearIndices(tail_dims)[J] - 1) * n₁`, computed directly from
# `J` rather than accumulated across iterations as the serial loop does, since bands are
# visited out of order. `D == 1` has no tail axis to split -- `Base.tail((n₁,))` is `()` --
# so that case instead splits the single line itself (`1:n₁`) into bands via `_band_range`,
# with the trailing product `c` fixed at `one(T)`. At one thread both return the serial
# `_dot` above, as the vector-weight method does.
#
# The masked reduction is `_threaded_dot_masked` (below, in `dot_kernels.jl`) itself: its
# band reads `w` line by line (`_masked_line_dot`), never through the linear `Int`
# `getindex` this specialization exists to avoid.
@noinline function _threaded_dot(
        u::AbstractVector, w::SeparableWeights{D, <:Any, VT}, v::AbstractVector
) where {D, VT}
    # The factors are indexed directly below, so repeat `getindex`'s device guard (#310).
    locality(VT) isa DeviceLocality && _throw_device_scalar_weights()
    n = length(w)
    (length(u) == n == length(v)) || _throw_dot_dim_error(length(u), n, length(v))
    T = promote_type(eltype(u), eltype(w), eltype(v))
    Threads.nthreads() == 1 && return _dot(u, w, v)
    return _separable_dot_driver(_static_band_partials!, zeros(T, Threads.nthreads()), u, w, v)
end

# `CpuThreaded`'s band runner for `_separable_dot_driver`: static tasks, or the serial loop
# `_static_or_serial` (src/utils/threading.jl) falls back to.
@inline function _static_band_partials!(partials, nbands, band, args...)
    return _static_or_serial(_static_partials!, _serial_partials!, partials, nbands, band, args...)
end

# The split shared by the three policies' dense `SeparableWeights` reductions (`_threaded_dot`
# above, `CpuThreadTeams`' `_dot` below and `BramblePolyesterExt`'s `_batch_dot`): cut the
# weight into `Threads.nthreads()` bands (one block of lines each, or the single line itself
# when `D == 1`), have `spawn(partials, nbands, band, args...)` run
# `partials[b] = band(args..., b)` for each, and sum `partials` serially in index order.
# `_last_axis_chunks` can return fewer blocks than threads, so the surplus sums are zeroed
# first. Only `spawn` and the `partials` buffer differ per policy, so the three agree bitwise
# (gpena/Bramble.jl#473). The serial `_dot` stays apart: its fma tree rounds differently
# (gpena/Bramble.jl#1486).
@inline function _separable_dot_driver(spawn, partials, u, w::SeparableWeights{D}, v) where {D}
    nchunks = Threads.nthreads()
    if D == 1
        spawn(partials, nchunks, _separable_line_band, u, w, v, 1:first(w.dims), nchunks)
    else
        tail_dims = Base.tail(w.dims)
        lin = LinearIndices(tail_dims)
        blocks = _last_axis_chunks(CartesianIndices(tail_dims), nchunks)
        fill!(partials, zero(eltype(partials)))
        spawn(partials, length(blocks), _separable_block_band, u, w, v, lin, blocks)
    end
    return sum(partials)
end

# The per-band partial sums of the dense `SeparableWeights` `_threaded_dot` above: one band
# of the single line when `D == 1`, one block of lines otherwise. Each is one compiled body
# shared by the threaded loop and the serial one `_static_or_serial`
# (src/utils/threading.jl) falls back to, so both return the same partial sums bitwise.
# `BramblePolyesterExt`'s `_batch_dot` runs them too, one band per `@batch` iteration, which
# is what makes a `CpuPolyester` reduction equal `CpuThreaded`'s bitwise
# (gpena/Bramble.jl#473): a change here changes both policies. They sum through
# `_fixed_order_sum` (`dot_kernels.jl`, gpena/Bramble.jl#942).
@noinline function _separable_line_band(u, w::SeparableWeights, v, ax, nchunks::Int, b::Int)
    T = promote_type(eltype(u), eltype(w), eltype(v))
    f₁ = first(w.factors)
    rng = _band_range(ax, nchunks, b)
    return _fixed_order_sum(rng, T) do s, i₁
        return @inbounds _band_madd(s, conj(T(u[i₁])) * T(v[i₁]), T(f₁[i₁]))
    end
end

@noinline function _separable_block_band(
        u, w::SeparableWeights{D}, v, lin, blocks, b::Int
) where {D}
    T = promote_type(eltype(u), eltype(w), eltype(v))
    block = blocks[b]
    f₁ = first(w.factors)
    n₁ = first(w.dims)
    s = zero(T)
    @inbounds for J in block
        c = one(T)
        for d in 2:D
            c *= T(w.factors[d][J[d - 1]])
        end
        offset = (lin[J] - 1) * n₁
        line_sum = _fixed_order_sum(1:n₁, T) do t, i₁
            k = offset + i₁
            return @inbounds _band_madd(t, conj(T(u[k])) * T(v[k]), T(f₁[i₁]))
        end
        s = _band_madd(s, c, line_sum)
    end
    return s
end

# `CpuThreadTeams`' dense `SeparableWeights` reduction: `_threaded_dot` above with its bands
# on the team (`_team_partials!`) and its sums in `_partials(T)` (`dot_kernels.jl`). The
# work is `_team_dot`, which takes no policy so that `BrambleEnzymeExt` can give it a rule
# with the argument list of `_batch_dot`.
@inline function _dot(
        ::CpuThreadTeams, u::AbstractVector, w::SeparableWeights, v::AbstractVector
)
    return _team_dot(u, w, v)
end

@noinline function _team_dot(
        u::AbstractVector, w::SeparableWeights{D, <:Any, VT}, v::AbstractVector
) where {D, VT}
    locality(VT) isa DeviceLocality && _throw_device_scalar_weights()
    n = length(w)
    (length(u) == n == length(v)) || _throw_dot_dim_error(length(u), n, length(v))
    T = promote_type(eltype(u), eltype(w), eltype(v))
    Threads.nthreads() == 1 && return _dot(u, w, v)
    return _separable_dot_driver(_team_partials!, _partials(T), u, w, v)
end

# Adds to `s`, in increasing `i`, the masked terms `conj(u[i]) v[i] w[i]` of the mask words
# in `rng`, skipping zero words (gpena/Bramble.jl#872). Serial `_dot_masked` passes every
# word; the threaded `_dot_masked_band` passes its band. On reaching a new axis-1 line, the
# walk finds its offset `lo` and transverse factors `g` once, then reads `factors[1][i - lo]`.
# Each weight is still `prod((f₁[i₁], g...))`, the `(f₁ f₂) f₃` that `w`'s `getindex` forms,
# so the bits match `w[CartesianIndices(w.dims)[i]]`; hoisting `f₂ f₃` would change them in
# 3D. `BramblePolyesterExt` keeps a copy in `_separable_masked_band`: change both together
# (gpena/Bramble.jl#473). `form` picks how a complex term rounds (`_masked_madd` below).
@inline function _masked_line_dot(
        s, u, w::SeparableWeights{D, <:Any, VT}, v, mask, rng, ::Type{T}, form
) where {D, VT, T}
    # The factors are indexed directly below, so repeat `getindex`'s device guard (#310).
    locality(VT) isa DeviceLocality && _throw_device_scalar_weights()
    f₁ = first(w.factors)
    n₁ = first(w.dims)
    tail = CartesianIndices(Base.tail(w.dims))
    lo = hi = 0
    g = ntuple(_ -> zero(eltype(w)), Val(D - 1))
    @inbounds for widx in rng
        word = _mask_word(mask, widx)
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
            s = _masked_madd(form, s, conj(T(u[i])) * T(v[i]), real(T)(prod((f₁[i - lo], g...))))
            word &= word - 1
        end
    end
    return s
end

# One masked term `s + z w`, `w` real. A real `s` takes `muladd`. A complex one is Base's
# `muladd(z, Complex(w), s)` written out, since the compiler contracted that `muladd`
# differently per kernel, and the masked dots keep the bits each policy had before #872:
# `_FusedMadd` rounds as if every inner `muladd` were an `fma` (`CpuThreaded`, and every
# `ComplexF32` sum), `_SplitMadd` as if none were (`CpuPolyester`'s `ComplexF64` sums, and
# `CpuSerial`'s, except 3D ones over `Float64` weights, which split only when both data
# vectors are complex and neither is `ComplexF64`). Spelled out, each form rounds the same
# at every optimisation level.
struct _FusedMadd end
struct _SplitMadd end
@inline _masked_madd(_, s::Real, z::Real, w::Real) = muladd(z, w, s)
@inline function _masked_madd(::_FusedMadd, s::Complex, z::Complex, w::Real)
    return Complex(fma(real(z), w, -fma(imag(z), zero(w), -real(s))),
        fma(real(z), zero(w), fma(imag(z), w, imag(s))))
end
@inline function _masked_madd(::_SplitMadd, s::Complex, z::Complex, w::Real)
    return Complex(real(z) * w - (imag(z) * zero(w) - real(s)),
        real(z) * zero(w) + (imag(z) * w + imag(s)))
end

# The forms the serial and `CpuPolyester` masked dots had before #872 (see above).
@inline _split_complex(::Type{T}) where {T} = T <: Complex{Float64}
@inline function _serial_masked_form(
        ::Type{T}, ::Type{TU}, ::Type{TV}, ::Type{TW}, ::Val{D}) where {T, TU, TV, TW, D}
    narrow = TU <: Complex && TV <: Complex && real(TU) !== Float64 && real(TV) !== Float64
    fused3 = D == 3 && TW === Float64 && !narrow
    return _split_complex(T) && !fused3 ? _SplitMadd() : _FusedMadd()
end
@inline _batch_masked_form(::Type{T}) where {T} = _split_complex(T) ? _SplitMadd() : _FusedMadd()

# Device counterparts of the specializations above (gpena/Bramble.jl#94, #174).
# A device-backed space's `SeparableWeights.factors` are themselves device arrays, so the
# `CartesianIndices`/scalar-`getindex` walk above would scalar-index the device once per
# grid point -- not merely slow, an error under `GPUArrays`' default scalar-indexing guard.
#
# `_separable_weights_full` materializes the D-dimensional weight tensor instead, one
# reshape-and-broadcast per axis rather than a `@kernel`. Each `factors[d]` is reshaped to
# broadcast only along its own axis (singleton elsewhere), and multiplying the D reshaped
# factors together broadcasts out to the full `dims` shape, exactly `SeparableWeights`'s own
# `__prod`, computed once for the whole grid instead of once per point. `reshape(u, dims)`
# is a view, not a copy, so the reduction below is one `GPUArrays` `sum` over a broadcasted
# expression, so the reductions need no kernel.
# The tensor product of `K` factors as one broadcast array: factor `k` is reshaped to run
# along axis `k` alone (singleton elsewhere), so multiplying them broadcasts out to the
# full shape. The three device reductions share it.
@inline function _outer_product(fs::NTuple{K, AbstractVector}) where {K}
    shaped = ntuple(k -> reshape(fs[k], ntuple(j -> j == k ? length(fs[k]) : 1, Val(K))), Val(K))
    return reduce((a, b) -> a .* b, shaped)
end

@inline function _separable_weights_full(w::SeparableWeights{D}) where {D}
    return _outer_product(w.factors)
end

"""
    _dot(::GpuPolicy, u, w::SeparableWeights, v) -> Number

The device counterpart of [`_dot`](@ref)`(u, w::SeparableWeights, v)` above: the weight
tensor is materialized once via `_separable_weights_full`, then the product with
`u` and `v` (reshaped to the grid's own `dims`, not copied) is one broadcasted reduction.
"""
@noinline function _dot(
        ::GpuPolicy, u::AbstractVector, w::SeparableWeights{D}, v::AbstractVector
) where {D}
    n = length(w)
    (length(u) == n == length(v)) || _throw_dot_dim_error(length(u), n, length(v))
    dims = w.dims
    wfull = _separable_weights_full(w)
    return sum(conj.(reshape(u, dims)) .* reshape(v, dims) .* wfull)
end

"""
    _dot_masked(::GpuPolicy, u, w::SeparableWeights, v, mask::BitVector) -> Number

The device counterpart of the `BitVector`-masked specialization above: `mask` (always host
memory, gpena/Bramble.jl#298) is copied onto `u`'s own device once, reshaped to `dims`
alongside `u` and `v`, and the masked sum is one broadcasted reduction.
"""
@noinline function _dot_masked(
        ::GpuPolicy, u::AbstractVector, w::SeparableWeights{D},
        v::AbstractVector, mask::BitVector
) where {D}
    n = length(w)
    (length(u) == n == length(v) == length(mask)) ||
        _throw_dot_dim_error(length(u), n, length(v), length(mask))
    dims = w.dims
    wfull = _separable_weights_full(w)
    md = similar(u, Bool)
    copyto!(md, Vector{Bool}(mask))
    return sum(conj.(reshape(u, dims)) .* reshape(v, dims) .* wfull .* reshape(md, dims))
end

"""
    _dot_masked(::GpuPolicy, u, w::SeparableWeights, v, mask::MarkedIndicesUnion) -> Number

The multi-marker counterpart: `mask` is walked once, on the host, into a plain `BitVector`,
then passed to the `BitVector` method above.
"""
@noinline function _dot_masked(
        policy::GpuPolicy, u::AbstractVector, w::SeparableWeights{D},
        v::AbstractVector, mask::MarkedIndicesUnion
) where {D}
    n = length(w)
    (length(u) == n == length(v) == mask.len) ||
        _throw_dot_dim_error(length(u), n, length(v), mask.len)
    hostmask = falses(mask.len)
    @inbounds for i in mask
        hostmask[i] = true
    end
    return _dot_masked(policy, u, w, v, hostmask)
end

@noinline function _throw_dot_dim_error(lu::Integer, lv::Integer, lw::Integer)
    throw(
        DimensionMismatch(
        "Vectors must have matching lengths, but got lengths ($lu, $lv, $lw)."
    ),
    )
end

@noinline function _throw_dot_dim_error(lu::Integer, lv::Integer, lw::Integer, lm::Integer)
    throw(
        DimensionMismatch(
        "Vectors and mask must have matching lengths, but got lengths ($lu, $lv, $lw, $lm).",
    ),
    )
end
# The bands' sum (`_separable_line_band` and `_separable_block_band` in
# src/space/dot_kernels.jl) and the serial `_dot`'s line sum. `step(s, i)` adds the `i`-th
# term to `s` through `_band_madd` (`_dot_fma` in `_dot`). Eight running sums take every
# eighth index, the leftover indices go on the first in turn, and the eight are combined as
# a fixed tree. There is no `@simd` and no `muladd`. LLVM reassociates a `@simd` sum when it
# vectorizes it, at `-O2` and not at `-O1`, and a `muladd` may fuse at one level and not
# another, so the same band gave different last bits from package images built at different
# levels (gpena/Bramble.jl#942). LLVM may still pack the eight sums into vector lanes, which
# keeps the order. `step` reads its arrays under its own `@inbounds`, which does not reach
# through this call.
@inline function _fixed_order_sum(step::F, rng::AbstractUnitRange, ::Type{T}) where {F, T}
    s₁ = s₂ = s₃ = s₄ = s₅ = s₆ = s₇ = s₈ = zero(T)
    i = first(rng)
    l = last(rng)
    while i <= l - 7
        s₁ = step(s₁, i)
        s₂ = step(s₂, i + 1)
        s₃ = step(s₃, i + 2)
        s₄ = step(s₄, i + 3)
        s₅ = step(s₅, i + 4)
        s₆ = step(s₆, i + 5)
        s₇ = step(s₇, i + 6)
        s₈ = step(s₈, i + 7)
        i += 8
    end
    while i <= l
        s₁ = step(s₁, i)
        i += 1
    end
    return ((s₁ + s₂) + (s₃ + s₄)) + ((s₅ + s₆) + (s₇ + s₈))
end

# `s + a * b` for the bands above, rounded the same at every optimisation level: a plain
# multiply and add.
@inline _band_madd(s, a, b) = s + a * b

# `fma(a, b, s)` for the serial `SeparableWeights` `_dot` above: always fused and rounded
# once, so it rounds the same at every optimisation level. Base has no complex `fma`, so a
# complex `T` takes `_band_madd`.
@inline _dot_fma(a::Real, b::Real, s::Real) = fma(a, b, s)
@inline _dot_fma(a, b, s) = _band_madd(s, a, b)

# --- Execution-policy-dispatched reduction entries (gpena/Bramble.jl#190, #301) #
#
# `inner₊` (`src/space/inner_product.jl`) passes a policy into `_dot`/`_dot_masked`, always
# with a `SeparableWeights` weight, whose methods are in `dot_kernels.jl`. `CpuSerial` runs the
# serial kernel. `CpuThreaded` reduces over `Threads.nthreads()` static chunks
# (`_threaded_dot`, `_threaded_dot_masked`) into a buffer sized by the thread count and
# sums it serially. `CpuPolyester` reaches the
# `_batch_dot`/`_batch_dot_masked` hooks below, which `BramblePolyesterExt` supplies,
# `CpuThreadTeams` runs `CpuThreaded`'s bands on the team (`_team_partials!`), and
# `GpuPolicy` the device methods further down.
#
# `CpuPolyester` and `CpuThreadTeams` sum into `_partials(T)`: this task's own `Vector{T}` of
# `Threads.nthreads()` entries, built on the task's first reduction of eltype `T` and reused
# after, so a warm call allocates nothing. It is task-local, never shared: two tasks reducing
# at once (a nested call on every worker of an outer sweep) each write their own, and one
# task never runs two reductions at once, since a band body calls no user code.
struct _PartialsKey{T} end

@inline function _partials(::Type{T}) where {T}
    p = get(task_local_storage(), _PartialsKey{T}(), nothing)
    p === nothing && return _new_partials(T)
    return p::Vector{T}
end

@noinline function _new_partials(::Type{T}) where {T}
    p = Vector{T}(undef, Threads.nthreads())
    task_local_storage(_PartialsKey{T}(), p)
    return p
end

"""
    _threaded_dot_masked(u::AbstractVector, w::AbstractVector, v::AbstractVector, mask::Union{BitVector, MarkedIndicesUnion}) -> Number

[`CpuThreaded`](@ref)'s own counterpart of `_dot_masked`: partitions the mask's
64-bit *words* (not `1:length(u)`) into `Threads.nthreads()` static bands, so the work stays
proportional to the number of set bits rather than to `length(u)` -- masks here are typically
a mesh marker such as `:boundary`, `O(perimeter)` set bits inside an `O(n^D)` index range, and
walking every index (as an earlier version of this function did) turned that sparsity into a
slowdown under `CpuThreaded` relative to plain `CpuSerial`.

Each task loads its band's words once (`_mask_word`: `mask.chunks[w]` for a `BitVector`, joined
across markers for a [`MarkedIndicesUnion`](@ref)), skips whole zero
words, and walks a nonzero word's set bits with `trailing_zeros`/`word & (word - 1)`, the same
walk [`MarkedIndices`](@ref)/[`MarkedIndicesUnion`](@ref) use. No bounds guard against
`length(u)` is needed for the padding bits of the final word, for the same reason
[`MarkedIndices`](@ref) needs none: a `BitVector`'s own invariant guarantees they are zero,
and a [`MarkedIndicesUnion`](@ref) ORs only `BitVector`s of that same length together.

# Throws
- `DimensionMismatch`: If vector or mask lengths do not match.
"""
@noinline function _threaded_dot_masked(
        u::AbstractVector, w::AbstractVector, v::AbstractVector,
        mask::Union{BitVector, MarkedIndicesUnion}
)
    (length(u) == length(w) == length(v) == _mask_length(mask)) ||
        _throw_dot_dim_error(length(u), length(w), length(v), _mask_length(mask))
    T = promote_type(eltype(u), eltype(w), eltype(v))
    nchunks = Threads.nthreads()
    partials = zeros(T, nchunks)
    ax = 1:_mask_nwords(mask)
    _static_or_serial(_static_partials!, _serial_partials!, partials, nchunks,
        _dot_masked_band, u, w, v, mask, ax, nchunks)
    return sum(partials)
end

"""
    _dot_masked_band(u, w, v, mask::Union{BitVector, MarkedIndicesUnion}, ax, nchunks::Int, k::Int) -> Number

The `k`-th of `nchunks` partial sums of [`_threaded_dot_masked`](@ref), over the mask words
[`_band_range`](@ref)`(ax, nchunks, k)`. One compiled body serves the threaded loop and the
serial one [`_static_or_serial`](@ref) falls back to. The weight is a `SeparableWeights`
(`src/space/dot_kernels.jl`). The band reads it one axis-1 line at a time
(`_masked_line_dot`), never through the linear `getindex`. `BramblePolyesterExt`
keeps a copy of `_dot_masked_band` over the mask's words (`_separable_masked_band`), so a
change here must be made there too
(gpena/Bramble.jl#473).
"""
@noinline function _dot_masked_band(
        u, w, v, mask::Union{BitVector, MarkedIndicesUnion}, ax, nchunks::Int, k::Int)
    T = promote_type(eltype(u), eltype(w), eltype(v))
    return _masked_line_dot(zero(T), u, w, v, mask, _band_range(ax, nchunks, k), T, _FusedMadd())
end

"""
    _batch_dot(u, w, v) -> Number

[`CpuPolyester`](@ref)'s counterpart of `_dot`, filled by `BramblePolyesterExt`.
Its `src/` method only throws, naming Polyester; `BramblePolyesterExt` defines the one that
runs.
"""
@noinline function _batch_dot(u, w, v)
    return _throw_cpubatch_without_polyester(:_batch_dot)
end

"""
    _batch_dot_masked(u, w, v, mask) -> Number

[`CpuPolyester`](@ref)'s counterpart of [`_dot_masked`](@ref), filled by
`BramblePolyesterExt`. Its `src/` method only throws, naming Polyester;
`BramblePolyesterExt` defines the one that runs.
"""
@noinline function _batch_dot_masked(u, w, v, mask)
    return _throw_cpubatch_without_polyester(:_batch_dot_masked)
end

#===========================================================================#
# Device reductions (gpena/Bramble.jl#94, #174).
#
# `_dot` and `_dot_masked` dispatch on the policy alone: each policy has its own method, the
# host ones below, the `GpuPolicy` ones in `src/space/dot_kernels.jl`. The locality comes
# from the policy (`locality(::CpuPolicy) = HostLocality()`, `locality(::GpuPolicy) =
# DeviceLocality()`, `src/utils/backend.jl`), so the pair is always `(Host, Cpu)` or
# `(Device, Gpu)` and no mismatched pair exists to throw on.
#
# No `@kernel` is needed for either reduction: `GPUArrays` already provides `sum` and
# broadcasting over device arrays, so the weighted sum is one broadcasted reduction rather
# than a scalar loop. `mask` always comes from a mesh marker (`index_in_marker`), which is
# host memory regardless of backend, so it is copied onto `u`'s own device once before the
# masked reduction, rather than walked index by index (which would scalar-index the device
# array once per set bit).
#===========================================================================#

"""
    _dot(policy::ExecutionPolicy, u, w, v) -> Number

Policy-dispatched [`_dot`](@ref), one method per policy. The weight is a `SeparableWeights`,
whose methods are in `src/space/dot_kernels.jl`. [`CpuSerial`](@ref) reaches the serial
method, [`CpuThreaded`](@ref) reaches `_threaded_dot`, [`CpuPolyester`](@ref) reaches
[`_batch_dot`](@ref) and [`CpuThreadTeams`](@ref) runs `_threaded_dot`'s bands on the team; a
[`GpuPolicy`](@ref) reaches the device methods.
"""
@inline _dot(::CpuSerial, u, w, v) = _dot(u, w, v)
@inline _dot(::CpuThreaded, u, w, v) = _threaded_dot(u, w, v)
@noinline _dot(::CpuPolyester, u, w, v) = _late(_batch_dot, u, w, v)

"""
    _dot_masked(policy::ExecutionPolicy, u, w, v, mask) -> Number

Policy-dispatched [`_dot_masked`](@ref): as [`_dot`](@ref)`(policy, u, w, v)`, with the serial
masked method, [`_threaded_dot_masked`](@ref) and [`_batch_dot_masked`](@ref) on the host.
"""
@inline _dot_masked(::CpuSerial, u, w, v, mask) = _dot_masked(u, w, v, mask)
@inline _dot_masked(::CpuThreaded, u, w, v, mask) = _threaded_dot_masked(u, w, v, mask)
@noinline _dot_masked(::CpuPolyester, u, w, v, mask) = _late(_batch_dot_masked, u, w, v, mask)

# `_threaded_dot_masked` with its bands on the team, for a `SeparableWeights` weight. As
# `_dot` above, the work is `_team_dot_masked`, the one `BrambleEnzymeExt` rules.
@inline _dot_masked(::CpuThreadTeams, u, w, v, mask) = _team_dot_masked(u, w, v, mask)

@noinline function _team_dot_masked(u, w, v, mask)
    (length(u) == length(w) == length(v) == _mask_length(mask)) ||
        _throw_dot_dim_error(length(u), length(w), length(v), _mask_length(mask))
    T = promote_type(eltype(u), eltype(w), eltype(v))
    nchunks = Threads.nthreads()
    partials = _partials(T)
    _team_partials!(partials, nchunks, _dot_masked_band, u, w, v, mask,
        1:_mask_nwords(mask), nchunks)
    return sum(partials)
end
