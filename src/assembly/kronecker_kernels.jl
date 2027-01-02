# kronecker_kernels.jl

# Device factors, the fused host application and the device launches of the Kronecker
# operator. The type and its build are in `kronecker.jl`; `mul!`, `getindex`, `show` and the
# sparse conversion, which use these kernels, are in `kronecker_apply.jl`.

# --- Device-resident factors (gpena/Bramble.jl#323) ---------------------------------- #
#
# On a device-backed space the host-built factors move to device storage, each wrapped in a
# type of its own so `mul!` dispatches on the factor, never on a GPU array type (this file
# names no GPU package). The sparse factor keeps its CSC arrays separately
# (`Int32` indices) because a kernel is handed the raw arrays, never a struct nesting a
# device array -- see `docs/notes/internals/gpu.md`. `_kron_check_device` admits only a
# symmetric sparse factor, so column `j` of the CSC storage is also row `j`: the kernel
# gathers row `j` from column `j` without a transpose.

struct _KronDeviceDiagonal{V <: AbstractVector}
    diag::V
end

struct _KronDeviceSparse{V <: AbstractVector, IV <: AbstractVector}
    colptr::IV
    rowval::IV
    nzval::V
end

@inline _kron_to_storage(::HostLocality, be, F) = F

function _kron_device_vector(be, h::AbstractVector)
    v = vector(be, length(h))
    copyto!(v, Array(h))  # `h` may be a lazy `SeparableWeights`: tabulate it on the host
    return v
end

function _kron_device_index(like::AbstractVector, h::AbstractVector)
    v = similar(like, Int32, length(h))
    copyto!(v, Int32.(h))
    return v
end

function _kron_to_storage(::DeviceLocality, be, F::Diagonal)
    return _KronDeviceDiagonal(_kron_device_vector(be, F.diag))
end

function _kron_to_storage(::DeviceLocality, be, F::SparseMatrixCSC)
    nz = _kron_device_vector(be, nonzeros(F))
    return _KronDeviceSparse(
        _kron_device_index(nz, SparseArrays.getcolptr(F)), _kron_device_index(nz, rowvals(F)), nz
    )
end

# The element type of a device factor is that of its values, as for any matrix factor.
Base.eltype(::Type{<:_KronDeviceDiagonal{V}}) where {V} = eltype(V)
Base.eltype(::Type{<:_KronDeviceSparse{V}}) where {V} = eltype(V)
Base.eltype(F::Union{_KronDeviceDiagonal, _KronDeviceSparse}) = eltype(typeof(F))

# The inverse of `_kron_to_storage`: a host factor stays as it is, a device one is copied
# back to a `Diagonal` or a `SparseMatrixCSC{T, Int}`. They are the 1D factors, O(n_d) per
# axis, so the copy is negligible.
_kron_host_factor(F) = F
_kron_host_factor(F::_KronDeviceDiagonal) = Diagonal(Array(F.diag))
function _kron_host_factor(F::_KronDeviceSparse)
    m = length(F.colptr) - 1
    return SparseMatrixCSC(
        m, m, Vector{Int}(Array(F.colptr)), Vector{Int}(Array(F.rowval)), Array(F.nzval)
    )
end

# A host term's factors moved to the device; the host kernels' `line` and `rows` stay
# behind.
function _kron_to_storage(loc::DeviceLocality, be, t::KroneckerTerm)
    F = map(f -> _kron_to_storage(loc, be, f), t.factors)
    return KroneckerTerm{typeof(t.scales), typeof(F), Nothing, Nothing}(
        t.scales, F, nothing, nothing, t.symmetric
    )
end

@noinline function _throw_kron_device_entry()
    throw(
        ArgumentError(
        "this KroneckerLinearOperator holds device-resident factors; reading single " *
        "entries (getindex) or materialising SparseMatrixCSC(K) is host-only. Build the " *
        "operator from a host-backed form for inspection.",
    ),
    )
end

@inline _kron_entry(F::AbstractMatrix, i::Int, j::Int) = F[i, j]

_kron_factor_size(F::AbstractMatrix) = size(F)
_kron_factor_size(F::_KronDeviceDiagonal) = (length(F.diag), length(F.diag))
# Built from a square host factor (`_kron_term` checked it): the column count is the size.
_kron_factor_size(F::_KronDeviceSparse) = (length(F.colptr) - 1, length(F.colptr) - 1)
_kron_entry(::Union{_KronDeviceDiagonal, _KronDeviceSparse}, ::Int, ::Int) = _throw_kron_device_entry()

# --- Fused application: one pass over `y` -------------------------------------------- #
#
# Entry `I = (i_1, ..., i_D)` of `K * x` is
#
#     sum_t c_t * sum_{j_1, ..., j_D} prod_e A^t_e[i_e, j_e] * x[j_1, ..., j_D]
#
# and on the host `mul!` evaluates it one grid line along axis 1 at a time
# (`off + 1:off + m`, contiguous), writing each entry of `y` once. Per term, the diagonal factors on axes
# `2:D` fold into one scalar line weight. Each non-diagonal factor on an axis `e >= 2`
# contributes the stored entries of its row `i_e`: the term loops over the product of those
# rows, reading the neighbour line `sum_e (j_e - i_e) * stride_e` away with the product of
# the entries as its weight, and applies the axis-1 factor to each neighbour line with a
# `@simd` pass (diagonal), a tridiagonal sweep or five-band pass (`_KronTridiag`) or a row
# gather. The line is the only part of `y` those passes revisit, so `y` goes through memory
# once and the product needs no scratch. Which factors are non-diagonal is read off the factor types, so the
# whole evaluation is resolved at compile time; the tuples are peeled recursively for the
# same reason `_fold_taps` (`stencil_eval.jl`) peels its taps. Every shape runs this one
# kernel, the mass (every factor diagonal) and one sparse factor too, since with no neighbour
# axis the peel is empty. Those shapes had methods of their own until #1061; the A/B that merged
# them (benchmark/kronecker_lines_ab.jl, docs/notes/simplification-v4.4.0-part3.md, 4
# threads, 2026-12-05) kept every product bitwise and 50 of 52 rows inside the old spread,
# but the serial 2D 3000² `Float32` mass product is 0.3% slower in all six launches (1.226
# against 1.223 ms) and the serial 3D 200³ `D₋ᵧ` row sits 0.2% out. The kernels read a
# term's `rows`, never its `factors`: column `i` of `rows[e]` is row `i` of the factor
# whether or not it is symmetric (`_kron_term`).

@inline _kron_diag(F::Diagonal) = F.diag
# The mass factor's diagonal is a one-axis `SeparableWeights`: index its own vector rather
# than going through its `CartesianIndex` `getindex` in the inner loop.
@inline _kron_diag(F::Diagonal{<:Any, <:SeparableWeights{1}}) = F.diag.factors[1]

# A CSC factor rebuilt around the arrays `Polyester.@batch` hands each task
# (`_kron_host_rebuild`): the line kernels read only these three fields, which a
# `SparseMatrixCSC` has under the same names, so both run the same kernel.
struct _KronCSC{CP <: AbstractVector, RV <: AbstractVector, NV <: AbstractVector}
    colptr::CP
    rowval::RV
    nzval::NV
end

const _KronCSCLike = Union{SparseMatrixCSC, _KronCSC}

# One axis `e >= 2` of a term on the line whose axis-`e` index is `i`: a diagonal factor
# contributes its entry to the line weight; a sparse one contributes weight one and is
# returned, with `i` and the axis stride, as one of the line's neighbour axes.
@inline _kron_line_split(F::Diagonal, i::Int, ::Int) = (_kron_diag(F)[i], nothing)
@inline _kron_line_split(F::_KronCSCLike, i::Int, stride::Int) = (one(eltype(F.nzval)), (F, i, stride))

# Two or more neighbour axes of one term, each an `(F, i, stride)` tuple. One neighbour axis
# stays a bare tuple; `_kron_nbs` reads either as the tuple of axes.
struct _KronNeighbours{T <: Tuple}
    axes::T
end

@inline _kron_pick(::Nothing, ::Nothing) = nothing
@inline _kron_pick(a, ::Nothing) = a
@inline _kron_pick(::Nothing, b) = b
@inline _kron_pick(a::Tuple, b::Tuple) = _KronNeighbours((a, b))
@inline _kron_pick(a::Tuple, b::_KronNeighbours) = _KronNeighbours((a, b.axes...))

@inline _kron_line_fold(::Tuple{}, ::Tuple{}, ::Tuple{}) = (true, nothing)
@inline function _kron_line_fold(Fs::Tuple, Js::Tuple, ss::Tuple)
    w, sp = _kron_line_split(Fs[1], Js[1], ss[1])
    wr, spr = _kron_line_fold(Base.tail(Fs), Base.tail(Js), Base.tail(ss))
    return (w * wr, _kron_pick(sp, spr))
end

# The line of a host non-diagonal axis-1 factor. A symmetric tridiagonal one, such as the
# `inner₊(D₋ₓ(u), D₋ₓ(v))` matrix `kronecker_operator` builds, is stored as its
# diagonal and sub-diagonal, so the axis-1 term runs as a `@simd` loop along the line rather
# than a CSC row gather, which took 18-20 ms of a 23-26 ms 2D 3000^2 / 3D 200^3 `Float32`
# `mul!` (2026-09-24). `sub[i] = F[i + 1, i]`, which equals `F[i, i + 1]` since the factor
# is symmetric. Any other factor whose stored entries all lie within two places of the
# diagonal, symmetric or not, leaves `dg` and `sub` empty and fills `band` instead (#871):
# `band[k][i] = F[i, i + k - 3]`, and bit `k - 1` of `mask[i]` is set when the factor
# stores that entry, so the band pass never reads `x` where the gather would not. Such are
# the axis-1 factors of `innerₕ(D₋ₓ(u), v)`, `innerₕ(D₋ₓ(u), D₊ₓ(v))` and
# `innerₕ(D₋ₓ(Mₓ(u)), D₋ₓ(Mₓ(v)))`, which gathered rows before. Any wider factor leaves all
# of them empty, and the kernel gathers from its rows (`_kron_rows`). One line type
# whatever the values, so the term's type does not depend on them: Enzyme's reverse fails
# on a `Union` field (#1524).
struct _KronTridiag{V <: AbstractVector, M <: AbstractVector{UInt8}}
    dg::V
    sub::V
    band::NTuple{5, V}
    mask::M
end

_kron_line_operator(::Diagonal, ::Bool) = nothing
function _kron_line_operator(R::SparseMatrixCSC, sym::Bool)
    e = similar(nonzeros(R), 0)
    none = ntuple(_ -> copy(e), Val(5))
    m = size(R, 1)
    rows = rowvals(R)
    w = 0  # the largest `|row - col|` of a stored entry
    for j in 1:m, k in nzrange(R, j)

        w = max(w, abs(rows[k] - j))
    end
    sym && w <= 1 &&
        return _KronTridiag([R[i, i] for i in 1:m], [R[i + 1, i] for i in 1:(m - 1)], none,
            UInt8[])
    w <= 2 || return _KronTridiag(e, copy(e), none, UInt8[])
    # Column `j` of `R` is row `j` of the factor (`_kron_rows`).
    band = ntuple(_ -> zeros(eltype(e), m), Val(5))
    mask = zeros(UInt8, m)
    vals = nonzeros(R)
    for j in 1:m, k in nzrange(R, j)

        band[rows[k] - j + 3][j] = vals[k]
        mask[j] |= 0x01 << (rows[k] - j + 2)
    end
    return _KronTridiag(e, copy(e), band, mask)
end

# Whether a `_KronTridiag` line holds its tridiagonal bands, or its five bands.
@inline _kron_has_sweep(L::_KronTridiag) = !isempty(L.dg)
@inline _kron_has_band(L::_KronTridiag) = !isempty(L.band[3])

# A `_KronTridiag` line known to hold its bands: the sweep with no check for empty ones.
# Only `_kron_line_kinds` makes one, for the length of one host `mul!`.
struct _KronSweep{V <: AbstractVector}
    dg::V
    sub::V
end

# A `_KronTridiag` line known to hold its five bands, made the same way.
struct _KronBand{V <: AbstractVector, M <: AbstractVector{UInt8}}
    band::NTuple{5, V}
    mask::M
end

# The neighbour axes of a line as the tuple `_kron_line_product!` peels: none, one or several.
@inline _kron_nbs(::Nothing) = ()
@inline _kron_nbs(t::Tuple) = (t,)
@inline _kron_nbs(n::_KronNeighbours) = n.axes

# Peel one neighbour axis per level: each stored entry of its row `ie` scales the weight and
# moves the read offset by `(j - ie) * stride`; with none left, apply the axis-1 factor.
@inline function _kron_line_product!(
        y, F1, L, ::Tuple{}, x, c, off::Int, xoff::Int, m::Int
)
    return _kron_line_apply!(y, F1, L, x, c, off, xoff, m)
end
@inline function _kron_line_product!(y, F1, L, nbs::Tuple, x, c, off::Int, xoff::Int, m::Int)
    F, ie, stride = nbs[1]
    rows = F.rowval
    vals = F.nzval
    @inbounds for k in F.colptr[ie]:(F.colptr[ie + 1] - 1)
        _kron_line_product!(y, F1, L, Base.tail(nbs), x, c * vals[k], off,
            xoff + (rows[k] - ie) * stride, m)
    end
    return y
end

# `y[off + i] += c * (A_1 * x[xoff .+ (1:m)])[i]` for the axis-1 factor `A_1`: a `@simd`
# pass (diagonal), a sweep with the ends by hand (tridiagonal), a five-band pass (bandwidth
# at most two) or a row gather (any other sparsity). The sweep and the band pass read only
# `line`, and the gather the CSC it is handed in its place. A `_KronTridiag` checks its bands
# on every call; `_kron_line_kinds` swaps it for a `_KronSweep`, a `_KronBand` or `F1` when
# it is the operator's only such line. Its method is not inlined, so the terms of a product
# that share its argument types share one compile of every branch: inlined, the first
# `mul!` on 21 mixed terms compiled for 0.38 s against 0.24 s on main and 0.16 s with the
# call.
@inline function _kron_line_apply!(y, F1::Diagonal, ::Nothing, x, c, off::Int, xoff::Int, m::Int)
    h = _kron_diag(F1)
    @inbounds @simd for i in 1:m
        y[off + i] += (c * h[i]) * x[xoff + i]
    end
    return y
end
@noinline function _kron_line_apply!(y, F1::_KronCSCLike, L::_KronTridiag, x, c, off::Int, xoff::Int, m::Int)
    _kron_has_sweep(L) && return _kron_line_apply!(y, F1, _KronSweep(L.dg, L.sub), x, c, off, xoff, m)
    _kron_has_band(L) && return _kron_line_apply!(y, F1, _KronBand(L.band, L.mask), x, c, off, xoff, m)
    return _kron_line_apply!(y, nothing, F1, x, c, off, xoff, m)
end
@inline function _kron_line_apply!(y, ::Any, L::_KronSweep, x, c, off::Int, xoff::Int, m::Int)
    dg, sub = L.dg, L.sub
    m == 0 && return y
    @inbounds if m == 1
        y[off + 1] += c * (dg[1] * x[xoff + 1])
    else
        y[off + 1] += c * (dg[1] * x[xoff + 1] + sub[1] * x[xoff + 2])
        @simd for i in 2:(m - 1)
            y[off + i] += c * (sub[i - 1] * x[xoff + i - 1] + dg[i] * x[xoff + i] + sub[i] * x[xoff + i + 1])
        end
        y[off + m] += c * (sub[m - 1] * x[xoff + m - 1] + dg[m] * x[xoff + m])
    end
    return y
end
# Each row sums its stored products from zero, lowest column first, as the gather below
# does: a band entry the factor does not store is skipped by a select on its `mask` bit,
# never multiplied, so an `Inf` or `NaN` in `x` reaches only the rows that store its column
# and the product is the gather's bit for bit. The first two and last two rows skip the
# columns outside the line.
@inline function _kron_line_apply!(y, ::Any, L::_KronBand, x, c, off::Int, xoff::Int, m::Int)
    b1, b2, b3, b4, b5 = L.band
    mask = L.mask
    z = _kron_acc_zero(y, b1, x)
    lo = min(2, m)
    hi = max(lo, m - 2)
    _kron_band_ends!(y, L, x, c, off, xoff, m, 1:lo)
    _kron_band_ends!(y, L, x, c, off, xoff, m, (hi + 1):m)
    @inbounds @simd for i in (lo + 1):hi
        s = mask[i]
        acc = z
        acc = ifelse(_kron_stores(s, 1), acc + b1[i] * x[xoff + i - 2], acc)
        acc = ifelse(_kron_stores(s, 2), acc + b2[i] * x[xoff + i - 1], acc)
        acc = ifelse(_kron_stores(s, 3), acc + b3[i] * x[xoff + i], acc)
        acc = ifelse(_kron_stores(s, 4), acc + b4[i] * x[xoff + i + 1], acc)
        acc = ifelse(_kron_stores(s, 5), acc + b5[i] * x[xoff + i + 2], acc)
        y[off + i] += c * acc
    end
    return y
end
# The zero a row sum starts from: in the type `y`, the factors and `x` promote to, so the
# sum keeps one type through the loop and is rounded once, when it is added to `y`. Typed
# from `y` alone, it was a `Union` when `y` is `Float32` and the factors `Float64`, which
# Enzyme's type analysis rejects (#1624); from the factors and `x` alone, a `Float64` `y`
# got a `Float32` sum. An abstract promotion (`x` of eltype `Any`) keeps `y`'s zero.
@inline function _kron_acc_zero(y, vals, x)
    T = promote_type(eltype(y), eltype(vals), eltype(x))
    return isconcretetype(T) ? zero(T) : zero(eltype(y))
end
# Whether a row with mask `s` stores band `k`.
@inline _kron_stores(s::UInt8, k::Int) = !iszero(s & (0x01 << (k - 1)))
# Rows `is` of a band line, near an end: band `k` of row `i` reads column `i + k - 3`,
# so only the stored bands whose column lies in `1:m`.
@inline function _kron_band_ends!(y, L::_KronBand, x, c, off::Int, xoff::Int, m::Int, is::UnitRange{Int})
    @inbounds for i in is
        acc = _kron_acc_zero(y, L.band[1], x)
        for k in max(1, 4 - i):min(5, m + 3 - i)
            _kron_stores(L.mask[i], k) && (acc += L.band[k][i] * x[xoff + i + k - 3])
        end
        y[off + i] += c * acc
    end
    return y
end
@inline function _kron_line_apply!(y, ::Any, F1::_KronCSCLike, x, c, off::Int, xoff::Int, m::Int)
    rows = F1.rowval
    vals = F1.nzval
    @inbounds for i in 1:m
        acc = _kron_acc_zero(y, vals, x)
        for k in F1.colptr[i]:(F1.colptr[i + 1] - 1)
            acc += vals[k] * x[xoff + rows[k]]
        end
        y[off + i] += c * acc
    end
    return y
end

@inline _kron_line_terms!(y, ::Tuple{}, ::Tuple{}, x, Js::Tuple, ss::Tuple, off::Int, m::Int) = y
@inline function _kron_line_terms!(
        y, terms::Tuple{KroneckerTerm, Vararg{KroneckerTerm}}, cs::Tuple, x, Js::Tuple, ss::Tuple,
        off::Int, m::Int
)
    # A host term's `rows` is a `Tuple`; the assertion keeps inference off the device
    # terms' `nothing`.
    F = terms[1].rows::Tuple
    w, sp = _kron_line_fold(Base.tail(F), Js, ss)
    _kron_line_product!(y, F[1], terms[1].line, _kron_nbs(sp), x, cs[1] * w, off, off, m)
    return _kron_line_terms!(y, _kron_tail(terms), _kron_tail(cs), x, Js, ss, off, m)
end

# `β == 0` overwrites the line (a `NaN` in `y` does not survive), `β == 1` leaves it.
@inline function _kron_line_init!(y, β, off::Int, m::Int)
    if iszero(β)
        @inbounds @simd for i in 1:m
            y[off + i] = zero(eltype(y))
        end
    elseif !isone(β)
        @inbounds @simd for i in 1:m
            y[off + i] *= β
        end
    end
    return y
end

# `f(terms)`. When `terms` holds one `_KronTridiag` line, its bands are checked here, once
# per product, and `f` gets the line as a `_KronSweep` when it holds its tridiagonal bands,
# as a `_KronBand` when it holds its five, or as its axis-1 rows, the CSC the gather reads,
# when it holds neither. With the check on every grid line, the 3D `Float32` `CpuPolyester`
# Poisson `mul!` in `benchmark/kronecker_lines_ab.jl` is 7% slower than with the line type
# picked at build from the values, which Enzyme's reverse rejects (#1524). Each kind is a
# separate compile of the whole line kernel, and a 2D `CpuSerial` Poisson operator compiles
# all three. With several lines the per-line check stays: resolving every combination
# makes the first `mul!` on 70 terms compile 4-5 times longer.
@inline function _kron_line_kinds(f::F, terms::Tuple) where {F}
    _kron_count_lines(terms) == 1 || return f(terms)
    _kron_count_gathers(terms) == 0 || return f(_kron_map_terms(_kron_gathered, terms))
    _kron_count_bands(terms) == 0 || return f(_kron_map_terms(_kron_banded, terms))
    return f(_kron_map_terms(_kron_swept, terms))
end

# The number of `_KronTridiag` lines, a constant once inferred, of those with five bands,
# and of those with no bands at all.
@inline _kron_count_lines(::Tuple{}) = 0
@inline _kron_count_lines(t::Tuple) = (t[1].line isa _KronTridiag) + _kron_count_lines(_kron_tail(t))
@inline _kron_count_bands(::Tuple{}) = 0
@inline function _kron_count_bands(t::Tuple)
    L = t[1].line
    return (L isa _KronTridiag && _kron_has_band(L)) + _kron_count_bands(_kron_tail(t))
end
@inline _kron_count_gathers(::Tuple{}) = 0
@inline function _kron_count_gathers(t::Tuple)
    L = t[1].line
    return (L isa _KronTridiag && !_kron_has_sweep(L) && !_kron_has_band(L)) +
           _kron_count_gathers(_kron_tail(t))
end

# `map` and `Base.tail` for tuples of any length. From 32 terms on `map` is not inferred, and
# `tail`, which splats, is a dynamic call from 33: a product then allocated, and Enzyme failed
# on it once `mul!` was inlined. (Under `CpuPolyester` it still allocates, through a `map` in
# `BramblePolyesterExt`.) Shorter tuples keep Base's functions, which compile faster than a
# generated one.
@inline _kron_map_terms(f::F, t::Tuple) where {F} = length(t) < 32 ? map(f, t) : _kron_map_long(f, t)
@inline _kron_tail(t::Tuple) = length(t) < 32 ? Base.tail(t) : _kron_tail_long(t)
@inline @generated function _kron_map_long(f::F, t::Tuple) where {F}
    return Expr(:tuple, (:(f(getfield(t, $i))) for i in 1:fieldcount(t))...)
end
@inline @generated function _kron_tail_long(t::Tuple)
    return Expr(:tuple, (:(getfield(t, $i)) for i in 2:fieldcount(t))...)
end

@inline function _kron_with_line(t::KroneckerTerm, L)
    return KroneckerTerm{typeof(t.scales), typeof(t.factors), typeof(L), typeof(t.rows)}(
        t.scales, t.factors, L, t.rows, t.symmetric)
end
@inline _kron_swept(t::KroneckerTerm) = _kron_with_line(t, _kron_swept(t.line))
@inline _kron_swept(L) = L
@inline _kron_swept(L::_KronTridiag) = _KronSweep(L.dg, L.sub)
@inline _kron_banded(t::KroneckerTerm) = _kron_with_line(t, _kron_banded(t.line))
@inline _kron_banded(L) = L
@inline _kron_banded(L::_KronTridiag) = _KronBand(L.band, L.mask)
@inline _kron_gathered(t::KroneckerTerm) = _kron_with_line(t, _kron_gathered(t.line, t.rows))
@inline _kron_gathered(L, ::Tuple) = L
@inline _kron_gathered(::_KronTridiag, rows::Tuple) = rows[1]

function _kron_fused!(::HostLocality, y, K::KroneckerLinearOperator, x, cs::Tuple, β)
    return _kron_line_kinds(terms -> _kron_lines!(y, terms, K.dims, x, cs, β), K.terms)
end

# The body of main's serial `_kron_fused!`, behind a call of its own, so it compiles to
# the same native code. As a closure, or handed `m` and `ss` as arguments, it compiled to
# a longer loop, and the 3D `CpuSerial` rows of `benchmark/kronecker_lines_ab.jl` moved
# by up to 5%.
@noinline function _kron_lines!(y, terms, dims, x, cs, β)
    m = dims[1]
    ss = Base.front(cumprod(dims))::Tuple{Vararg{Int}}  # strides of axes 2:D
    for (o, J) in enumerate(CartesianIndices(Base.tail(dims)))
        off = (o - 1) * m
        _kron_line_init!(y, β, off, m)
        _kron_line_terms!(y, terms, cs, x, Tuple(J), ss, off, m)
    end
    return y
end

# Under `CpuThreaded` the lines are cut into one contiguous chunk per thread, run in one
# `Threads.@threads :static` loop through `_run_bands!`, so a call nested in a user's
# threaded loop runs the same chunks in order on the calling task; `CpuThreadTeams` runs the
# same chunks on the ThreadTeams team through its own `_run_bands!`. Each line writes only its
# own slice of `y` and reads `x`, so the result is bitwise the serial loop's.
@noinline function _kron_fused!(
        ::HostLocality, y,
        K::KroneckerLinearOperator{<:Any, <:Any, <:Tuple, <:Union{CpuThreaded, CpuThreadTeams}},
        x, cs::Tuple, β
)
    dims = K.dims
    ss = Base.front(cumprod(dims))::Tuple{Vararg{Int}}
    lines = CartesianIndices(Base.tail(dims))
    _kron_line_kinds(K.terms) do terms
        _run_bands!(K.policy, _kron_line_band!, y, terms, cs, x, β, ss, lines, dims[1])
    end
    return y
end

# Lines `_band_range(1:length(lines), nbands, b)` of the product: band `b` of `nbands`.
# Not inlined, so the loop compiles on its own arguments and not inside the region's closure.
# The Cartesian index of a line is stepped from the one before: in 3D `lines[o]` costs an
# integer division on every line. Inlined and with `lines[o]`, `CpuThreadTeams` took 1.14 to
# 1.24 times as long as `CpuPolyester` on 33² to 33³ grids at 4 threads (#1550).
@noinline function _kron_line_band!(y, terms, cs, x, β, ss, lines, m::Int, nbands::Int, b::Int)
    r = _band_range(1:length(lines), nbands, b)
    isempty(r) && return nothing
    J = @inbounds lines[first(r)]
    for o in r
        off = (o - 1) * m
        _kron_line_init!(y, β, off, m)
        _kron_line_terms!(y, terms, cs, x, Tuple(J), ss, off, m)
        next = iterate(lines, J)
        next === nothing || (J = next[1])
    end
    return nothing
end

# Under `CpuPolyester` the lines run as `Polyester.@batch` tasks (`_batch_kron_lines!`,
# filled by `BramblePolyesterExt`). Each line writes only its own slice of `y` and reads `x`,
# so the result is bitwise the serial loop's. Inlined so that Enzyme meets `_batch_kron_lines!`,
# which has the rule, and not this method, which has none (`mul!`, `kronecker_apply.jl`).
@inline function _kron_fused!(
        ::HostLocality, y, K::KroneckerLinearOperator{<:Any, <:Any, <:Tuple, CpuPolyester}, x,
        cs::Tuple, β
)
    dims = K.dims
    ss = Base.front(cumprod(dims))::Tuple{Vararg{Int}}
    lines = CartesianIndices(Base.tail(dims))
    _kron_line_kinds(K.terms) do terms
        _late(_batch_kron_lines!, y, Ref(terms), cs, x, β, ss, lines, dims[1])
    end
    return y
end

# `_kron_fused!` hands the terms behind a `Ref`: a term mixes arrays with a `Bool`, and such
# a by-value argument fails Enzyme's calling convention before a rule runs
# (BrambleEnzymePolyesterExt). This method unwraps them and inlines, so a plain call
# allocates nothing.
@inline function _batch_kron_lines!(
        y, terms::Base.RefValue{<:Tuple}, cs, x, β, ss, lines, m)
    return _late(_batch_kron_lines!, y, terms[], cs, x, β, ss, lines, m)
end

# What a term's line kernels read (its `rows` and `line`), as plain arrays only: a diagonal
# as its vector, a CSC as `(colptr, rowval, nzval)`, a `_KronSweep` as `(dg, sub)`, a
# `_KronBand` as its five bands and its mask and a `_KronTridiag` as
# `((dg, sub, band, mask),)`, so each rebuilds as the type it was.
# `@batch` turns every array in these nested tuples into a `PtrArray` under its own
# `GC.@preserve`, and each task puts the light structs back around them with
# `_kron_host_rebuild` (its `factors` are the rebuilt rows, which the kernels never read);
# the coefficients stay out, since `cs` carries them.
_kron_host_raw(::Nothing) = nothing
_kron_host_raw(F::Diagonal) = _kron_diag(F)
_kron_host_raw(F::SparseMatrixCSC) = (F.colptr, F.rowval, F.nzval)
_kron_host_raw(L::_KronSweep) = (L.dg, L.sub)
_kron_host_raw(L::_KronBand) = (L.band..., L.mask)
_kron_host_raw(L::_KronTridiag) = ((L.dg, L.sub, L.band, L.mask),)
_kron_host_raw(t::KroneckerTerm) = (map(_kron_host_raw, t.rows), _kron_host_raw(t.line))

@inline _kron_host_rebuild(::Nothing) = nothing
@inline _kron_host_rebuild(v::AbstractVector) = Diagonal(v)
@inline _kron_host_rebuild(r::NTuple{3, AbstractVector}) = _KronCSC(r...)
@inline _kron_host_rebuild(r::NTuple{2, AbstractVector}) = _KronSweep(r...)
@inline _kron_host_rebuild(r::NTuple{6, AbstractVector}) = _KronBand(Base.front(r), r[6])
@inline function _kron_host_rebuild(
        r::Tuple{Tuple{AbstractVector, AbstractVector, NTuple{5, AbstractVector}, AbstractVector}})
    return _KronTridiag(r[1]...)
end
@inline function _kron_host_rebuild(r::Tuple{Tuple, Any})
    F = map(_kron_host_rebuild, r[1])
    L = _kron_host_rebuild(r[2])
    return KroneckerTerm{Tuple{}, typeof(F), typeof(L), typeof(F)}((), F, L, F, false)
end

"""
    _batch_kron_lines!(y, terms, cs, x, β, ss, lines, m) -> Nothing

[`CpuPolyester`](@ref)'s host `KroneckerLinearOperator` product, filled by
`BramblePolyesterExt`: line `o` of `lines` (the `CartesianIndices` of axes `2:D`) starts at
offset `(o - 1) * m` and gets `_kron_line_init!` then `_kron_line_terms!`, one line per
`Polyester.@batch` iteration. Its `src/` method only throws, naming Polyester;
`BramblePolyesterExt` defines the one that runs.
"""
@noinline function _batch_kron_lines!(y, terms, cs, x, β, ss, lines, m)
    return _throw_cpubatch_without_polyester(:_batch_kron_lines!)
end

# Device: one work item per entry of `y`, in `BrambleKernelAbstractionsExt`. The kernel is
# handed raw arrays -- a diagonal factor as its vector, a sparse one as its
# `(colptr, rowval, nzval)` tuple -- because a struct nesting a device array fails
# `KernelAbstractions` kernel compilation (`docs/notes/internals/gpu.md`).
@inline _kron_raw(F::_KronDeviceDiagonal) = F.diag
@inline _kron_raw(F::_KronDeviceSparse) = (F.colptr, F.rowval, F.nzval)

"""
    _launch_kron_fused!(y, x, dims, strides, cs, facs, β, βzero) -> Nothing

Device `y = sum_t cs[t] * (term t of a KroneckerLinearOperator) * x + β * y` in one kernel,
one work item per entry of `y` (so no write conflicts and no atomics). `dims` and
`strides` are the grid shape and the column-major stride of each axis; `facs[t][e]` is term
`t`'s axis-`e` factor as raw arrays, a diagonal as its vector and a symmetric sparse factor
as its `(colptr, rowval, nzval)` CSC tuple, at most one of the latter per term. `βzero`
drops the `β * y` read, so a `NaN` in `y` does not survive.

Requires `using KernelAbstractions`; the real method is supplied by
`BrambleKernelAbstractionsExt`.

# Throws
- `ErrorException`: if `KernelAbstractions` is not loaded.
"""
function _launch_kron_fused!(y, x, dims, strides, cs, facs, β, βzero)
    return error(
        "_launch_kron_fused! has no method loaded. Add `using KernelAbstractions` " *
        "before applying a device-backed KroneckerLinearOperator.",
    )
end

function _kron_fused!(::DeviceLocality, y, K::KroneckerLinearOperator, x, cs::Tuple, β)
    dims = K.dims
    strides = (1, Base.front(cumprod(dims))...)
    facs = map(t -> map(_kron_raw, t.factors), K.terms)
    _launch_kron_fused!(y, x, dims, strides, cs, facs, convert(eltype(y), β), iszero(β))
    return y
end
