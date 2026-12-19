# adjoint_kernels.jl: the kernels of the fixed Enzyme rules for the inner products and the
# compressed-row product, shared by `BrambleEnzymePolyesterExt` and the `CpuThreadTeams`
# rules of `BrambleEnzymeExt`. None of it uses Enzyme or Polyester, so it lives here and each
# extension calls it: an extension cannot load another (the precedent of `graph_copy.jl` and
# `ad_hooks.jl`).
#
# A rule's derivative loop is a band or row kernel here, and a launcher below it that hands
# the kernel to a runner. The runner is the one argument that differs per policy:
#
#     run!(f, n, args...)
#
# calls `f(args..., i)` for every `i in 1:n`, each call writing only its own entries, in any
# order and on any task. `BrambleEnzymePolyesterExt` runs it as a `Polyester.@batch` loop; a
# team runs it on `_team_chunks!` (`_late(_team_chunks!, i -> f(args..., i), n)`). The
# kernels take the index last for that reason, and cross the runner as plain arrays, tuples
# of them and isbits values, never as a struct that holds an array (JuliaSIMD/Polyester.jl#173).
#
# An element type crosses the runner as `Val(T)`, not `T`: a `Type` inside the argument tuple
# puts Polyester's argument box on the heap (the dot adjoint measured 4.9 KB a call, against
# 0.4 KB with `Val(T)`).
#
# The Enzyme-typed drivers that call these (`_forward_dot` and the rest, below) are defined
# in `BrambleEnzymeExt` (ext/BrambleEnzymeExt/fixed_adjoints.jl); the stubs here let
# `BrambleEnzymePolyesterExt` reach them.

# --- Drivers: stubs filled by BrambleEnzymeExt -------------------------------------------- #

"""
    _forward_dot(run!, config, ::Type{RT}, hook, func, u, w, v, mask)
    _augmented_dot(run!, config, hook, func, u, w, v, mask)
    _reverse_dot(run!, config, dret, tape, u, w, v, mask)

The forward, augmented and reverse bodies of the Enzyme rules of `_batch_dot` and
`_batch_dot_masked` (`mask` is `nothing` for the first): `u`, `w`, `v` and `mask` are the
annotated arguments, `func` the annotated hook and `hook` the key it counts under
(`_entered!`), `run!` the loop runner above. Defined in `BrambleEnzymeExt`.
"""
function _forward_dot end
function _augmented_dot end
function _reverse_dot end

"""
    _forward_csr(run!, config, hook, func, du, rowptr, colval, perm, nzval, u)
    _augmented_csr(run!, config, hook, func, du, rowptr, colval, perm, nzval, u)
    _reverse_csr(run!, config, tape, du, rowptr, colval, perm, nzval, u)

The forward, augmented and reverse bodies of the Enzyme rule of the compressed-row product
`du -= A u`, with the annotated arguments of `_batch_csr_spmv!` and the runner `run!`.
Defined in `BrambleEnzymeExt`.
"""
function _forward_csr end
function _augmented_csr end
function _reverse_csr end

# --- Inner products: _batch_dot and _batch_dot_masked ------------------------------------- #
#
# The value is z = Σᵢ conj(uᵢ) wᵢ vᵢ over the indices the mask keeps (all of them without a
# mask). Every derivative loop runs in bands over the linear indices, and each band writes
# only its own entries. A forward band sums its share of every lane's tangent into its own
# row of `partials`. A reverse band adds into ū and v̄ at its own indices. The weight is the
# product of its factors, so its factor cotangents are gathered over the slice of the grid
# each factor index owns: one launch per factor, a band of that factor's index per task. Its
# forward tangent is the product rule applied at each index, in the same band as the others.
#
# The conjugations follow Enzyme's rules for `conj`: ū += conj(z̄) w v, v̄ += z̄ u conj(w),
# w̄ += z̄ u conj(v). For real data these are the plain products. The harness is real, so
# no test covers complex data.

# The weight at linear index `i`: the product of the factors at the index's `CartesianIndex`.
@inline function _dot_weight_at(w::SeparableWeights, cart::CartesianIndices, i)
    return _factor_product(w.factors, @inbounds cart[i])
end
@inline function _factor_product(factors::Tuple, I::CartesianIndex{D}) where {D}
    return prod(ntuple(l -> @inbounds(factors[l][I[l]]), Val(D)))
end

# Whether index `i` survives the mask (every index without one).
@inline _dot_kept(::Nothing, i::Int) = true
@inline _dot_kept(mask, i::Int) = _mask_bit(mask, i)

@inline _dot_geometry(w::SeparableWeights) = CartesianIndices(w.dims)

# The product rule for a `SeparableWeights` tangent at `I`: each factor's tangent times the
# other factors.
@inline function _factor_tangent_at(dfs::Tuple, factors::Tuple, I::CartesianIndex{D}) where {D}
    return sum(ntuple(
        d -> dfs[d][I[d]] * prod(ntuple(
            l -> l == d ? one(eltype(factors[l])) : factors[l][I[l]], Val(D))),
        Val(D)))
end

# The weight's tangent term at index `i` of `s + ui dw vi`: the factor product rule, or
# nothing when the weight is inactive.
@inline _dw_term(s, ::Nothing, w, cart, ui, vi, i, ::Type{T}) where {T} = s
@inline function _dw_term(s, dfs::Tuple, w::SeparableWeights, cart, ui, vi, i,
        ::Type{T}) where {T}
    return muladd(ui * T(_factor_tangent_at(dfs, w.factors, cart[i])), vi, s)
end

# One band's share of one lane's tangent: `conj(du) w v + conj(u) w dv + conj(u) dw v` over
# the kept indices of band `b`. A `nothing` shadow contributes nothing.
@noinline function _tangent_band(u, w, cart, v, du, dw, dv, mask, n::Int, nb::Int, b::Int,
        ::Type{T}) where {T}
    s = zero(T)
    @inbounds for i in _band_range(Base.OneTo(n), nb, b)
        _dot_kept(mask, i) || continue
        ui = conj(T(u[i]))
        vi = T(v[i])
        wi = T(_dot_weight_at(w, cart, i))
        du === nothing || (s = muladd(conj(T(du[i])) * wi, vi, s))
        dv === nothing || (s = muladd(ui * wi, T(dv[i]), s))
        s = _dw_term(s, dw, w, cart, ui, vi, i, T)
    end
    return s
end

@inline function _tangent_lanes(u, w, cart, v, dus::Tuple, dws::Tuple, dvs::Tuple, mask,
        n::Int, nb::Int, b::Int, ::Type{T}) where {T}
    return map((du, dw, dv) -> _tangent_band(u, w, cart, v, du, dw, dv, mask, n, nb, b, T),
        dus, dws, dvs)
end

@inline function _store_lanes!(partials::AbstractMatrix, b::Int, sums::Tuple)
    for k in eachindex(sums)
        @inbounds partials[b, k] = sums[k]
    end
    return nothing
end

# Band `b` of every lane's tangent, into row `b` of `partials`. The weight arrives as its
# factors and `dims` and is rebuilt here (`_factor_weights`), the mask as its word tuple.
@noinline function _dot_tangent_band!(partials, u, factors, dims, cart, v, dus, dws, dvs, mask,
        n::Int, nb::Int, ::Val{T}, b::Int) where {T}
    _store_lanes!(partials, b,
        _tangent_lanes(u, _factor_weights(factors, dims), cart, v, dus, dws, dvs, mask, n, nb,
            b, T))
    return nothing
end

# Every lane's tangent in one launch, each band summing its share of every lane.
function _dot_tangents(run!::R, uval, wval, vval, mask, dus, dws, dvs, ::Val{W},
        ::Type{T}) where {R, W, T}
    n = length(uval)
    nb = Threads.nthreads()
    partials = Matrix{T}(undef, nb, W)
    run!(_dot_tangent_band!, nb, partials, uval, wval.factors, wval.dims, _dot_geometry(wval),
        vval, dus, dws, dvs, _mask_chunks(mask), n, nb, Val(T))
    return ntuple(k -> sum(view(partials, :, k)), Val(W))
end

# One band's adjoint of one lane: ū and v̄ at the kept indices of band `b`.
@noinline function _adjoint_band!(u, w, cart, v, du, dw, dv, mask, z, n::Int, nb::Int, b::Int,
        ::Type{T}) where {T}
    zt = T(z)
    @inbounds for i in _band_range(Base.OneTo(n), nb, b)
        _dot_kept(mask, i) || continue
        ui = T(u[i])
        vi = T(v[i])
        wi = T(_dot_weight_at(w, cart, i))
        du === nothing || (du[i] += conj(zt) * wi * vi)
        dv === nothing || (dv[i] += zt * ui * conj(wi))
    end
    return nothing
end

@inline function _adjoint_lanes!(u, w, cart, v, dus::Tuple, dws::Tuple, dvs::Tuple, mask,
        zs::Tuple, n::Int, nb::Int, b::Int, ::Type{T}) where {T}
    foreach((du, dw, dv, z) -> _adjoint_band!(u, w, cart, v, du, dw, dv, mask, z, n, nb, b, T),
        dus, dws, dvs, zs)
    return nothing
end

@noinline function _dot_adjoint_band!(u, factors, dims, cart, v, dus, dws, dvs, mask, zs,
        n::Int, nb::Int, ::Val{T}, b::Int) where {T}
    _adjoint_lanes!(u, _factor_weights(factors, dims), cart, v, dus, dws, dvs, mask, zs, n, nb,
        b, T)
    return nothing
end

# The sum over the slice of the grid where the `d`-th index is `j`, of `ui conj(vi)` times
# the other factors conjugated: the gathered cotangent of factor `d` at `j`, per unit seed.
@inline function _factor_slice_sum(u, v, factors::Tuple, d::Int, j::Int, dims::Tuple, lin,
        mask, ::Type{T}) where {T}
    D = length(dims)
    slice = CartesianIndices(ntuple(l -> l == d ? (j:j) : (1:dims[l]), Val(D)))
    s = zero(T)
    for I in slice
        i = lin[I]
        _dot_kept(mask, i) || continue
        p = prod(ntuple(l -> l == d ? one(T) : conj(T(factors[l][I[l]])), Val(D)))
        s = muladd(T(u[i]) * conj(T(v[i])), p, s)
    end
    return s
end

@noinline function _factor_adjoint!(df::AbstractVector, d::Int, u, v, factors::Tuple,
        dims::Tuple, lin, mask, z, nb::Int, b::Int, ::Type{T}) where {T}
    @inbounds for j in _band_range(Base.OneTo(length(df)), nb, b)
        df[j] += T(z) * _factor_slice_sum(u, v, factors, d, j, dims, lin, mask, T)
    end
    return nothing
end

@inline _factor_adjoint_lane!(::Nothing, args...) = nothing
@inline _factor_adjoint_lane!(dfs::Tuple, d::Int, args...) = _factor_adjoint!(dfs[d], d, args...)

@inline function _factor_adjoint_lanes!(dws::Tuple, d::Int, u, v, factors::Tuple, dims::Tuple,
        lin, mask, zs::Tuple, nb::Int, b::Int, ::Type{T}) where {T}
    foreach((dfs, z) -> _factor_adjoint_lane!(dfs, d, u, v, factors, dims, lin, mask, z, nb,
            b, T), dws, zs)
    return nothing
end

@noinline function _dot_factor_band!(dws, d::Int, u, v, factors, dims, lin, mask, zs, nb::Int,
        ::Val{T}, b::Int) where {T}
    _factor_adjoint_lanes!(dws, d, u, v, factors, dims, lin, mask, zs, nb, b, T)
    return nothing
end

# Every lane's adjoint in launches: one for the elementwise cotangents, then one per factor
# of a `SeparableWeights` weight.
function _dot_adjoints!(run!::R, uval, wval, vval, mask, dus, dws, dvs, zs::Tuple,
        ::Type{T}) where {R, T}
    n = length(uval)
    nb = Threads.nthreads()
    factors, dims, hmask = wval.factors, wval.dims, _mask_chunks(mask)
    run!(_dot_adjoint_band!, nb, uval, factors, dims, _dot_geometry(wval), vval, dus, dws, dvs,
        hmask, zs, n, nb, Val(T))
    lin = LinearIndices(dims)
    for d in eachindex(factors)
        run!(_dot_factor_band!, nb, dws, d, uval, vval, factors, dims, lin, hmask, zs, nb, Val(T))
    end
    return nothing
end

# --- Compressed rows: _batch_csr_spmv! ---------------------------------------------------- #
#
# `du -= A u`: `du` only accumulates, so its cotangent passes through. The reverse in `u` is
# `ū -= Aᴴ d̄u`; a row-parallel loop would scatter it, so the augmented primal builds the
# transpose pattern (`A`'s columns, from the row pattern and `perm`) on the host, the tape
# keeps it, and one launch gathers each `ū[j]` over its column. The reverse in the values,
# `nz̄[perm[k]] -= d̄u[i] conj(u[colval[k]])`, writes each value once (`perm` is a
# permutation), one launch over the rows. Forward adds `A u̇ + Ȧ u` in one launch.

# The columns of the row pattern `(rowptr, colval, perm)`: for column `j`, the entries
# `colptr[j]:(colptr[j + 1] - 1)` of `rowT` (their rows) and `permT` (their positions in
# `nzval`). A counting sort over the stored entries, on the host.
#
# The columns depend only on the pattern, and an ODE adjoint runs the augmented primal
# thousands of times for one operator, so they are built once per pattern
# (gpena/Bramble.jl#1271). `_CSR_SLOTS` keeps the last few patterns served, keyed by the
# identity of their arrays: a hit needs `perm`, `rowptr` and `colval` to be the very arrays
# a slot was built from, and `ncols` to match. Nothing is hashed or compared by content, so
# two operators with equal patterns in different arrays each keep their own slot.
#
# A slot holds the three arrays weakly and its columns strongly. A slot whose `perm` has
# been collected drops its columns at the next call and is filled first; otherwise the
# slots are reused in turn. Four slots cover a right-hand side with a few operators and
# bound what a dead operator can leave behind to four patterns' columns. One lock covers
# the scan and the fill, since rules may run on several tasks.
const _CsrColumns = NTuple{3, Vector{Int}}
const _CSR_NO_COLUMNS = (Int[], Int[], Int[])

mutable struct _CsrSlot
    perm::WeakRef
    rowptr::WeakRef
    colval::WeakRef
    ncols::Int
    cols::_CsrColumns
end

const _CSR_SLOTS = ntuple(
    _ -> _CsrSlot(WeakRef(), WeakRef(), WeakRef(), 0, _CSR_NO_COLUMNS), 4)
const _CSR_NEXT_SLOT = Ref(1)
const _CSR_COLUMNS_LOCK = ReentrantLock()

function _csr_columns(rowptr::Vector{Int}, colval::Vector{Int}, perm::Vector{Int},
        ncols::Int)
    @lock _CSR_COLUMNS_LOCK begin
        free = 0
        for (s, slot) in enumerate(_CSR_SLOTS)
            p = slot.perm.value
            p === perm && slot.rowptr.value === rowptr && slot.colval.value === colval &&
                slot.ncols == ncols && return slot.cols
            if p === nothing
                slot.cols = _CSR_NO_COLUMNS
                free == 0 && (free = s)
            end
        end
        if free == 0
            free = _CSR_NEXT_SLOT[]
            _CSR_NEXT_SLOT[] = mod1(free + 1, length(_CSR_SLOTS))
        end
        cols = _csr_columns_build(rowptr, colval, perm, ncols)
        slot = _CSR_SLOTS[free]
        slot.perm, slot.rowptr = WeakRef(perm), WeakRef(rowptr)
        slot.colval, slot.ncols, slot.cols = WeakRef(colval), ncols, cols
        return cols
    end
end

_csr_columns(rowptr, colval, perm, ncols::Int) = _csr_columns_build(rowptr, colval, perm,
    ncols)

function _csr_columns_build(rowptr, colval, perm, ncols::Int)
    colptr = zeros(Int, ncols + 1)
    for k in eachindex(colval)
        @inbounds colptr[colval[k] + 1] += 1
    end
    colptr[1] = 1
    for j in 1:ncols
        @inbounds colptr[j + 1] += colptr[j]
    end
    next = colptr[1:ncols]
    rowT = Vector{Int}(undef, length(colval))
    permT = Vector{Int}(undef, length(colval))
    for i in 1:(length(rowptr) - 1)
        for k in rowptr[i]:(rowptr[i + 1] - 1)
            @inbounds j = colval[k]
            @inbounds q = next[j]
            @inbounds rowT[q], permT[q] = i, perm[k]
            @inbounds next[j] = q + 1
        end
    end
    return colptr, rowT, permT
end

# Row `i` of every lane's tangent: `d_du[i] -= Σₖ nzval[perm[k]] d_u[colval[k]] +
# d_nz[perm[k]] u[colval[k]]`, an inactive `d_u` or `d_nz` left out.
@inline function _csr_tangent_lane!(d_du, d_u, d_nz, rowptr, colval, perm, nzval, u, i)
    d_du === nothing && return nothing
    acc = zero(eltype(d_du))
    @inbounds for k in rowptr[i]:(rowptr[i + 1] - 1)
        d_u === nothing || (acc += nzval[perm[k]] * d_u[colval[k]])
        d_nz === nothing || (acc += d_nz[perm[k]] * u[colval[k]])
    end
    @inbounds d_du[i] -= acc
    return nothing
end

@inline function _csr_tangent_row!(d_dus, d_us, d_nzs, rowptr, colval, perm, nzval, u, i)
    map((a, b, c) -> _csr_tangent_lane!(a, b, c, rowptr, colval, perm, nzval, u, i),
        d_dus, d_us, d_nzs)
    return nothing
end

function _csr_forward!(run!::R, d_dus, d_us, d_nzs, rowptr, colval, perm, nzval,
        u) where {R}
    run!(_csr_tangent_row!, length(rowptr) - 1, d_dus, d_us, d_nzs, rowptr, colval, perm, nzval,
        u)
    return nothing
end

# Column `j` of every lane's `ū -= Aᴴ d̄u`, gathered over the column's entries.
@inline function _csr_gather_lane!(d_u, d_du, colptr, rowT, permT, nzval, j)
    (d_u === nothing || d_du === nothing) && return nothing
    acc = zero(eltype(d_u))
    @inbounds for q in colptr[j]:(colptr[j + 1] - 1)
        acc += conj(nzval[permT[q]]) * d_du[rowT[q]]
    end
    @inbounds d_u[j] -= acc
    return nothing
end

@inline function _csr_gather_column!(d_us, d_dus, colptr, rowT, permT, nzval, j)
    map((a, b) -> _csr_gather_lane!(a, b, colptr, rowT, permT, nzval, j), d_us, d_dus)
    return nothing
end

# Row `i` of every lane's `nz̄[perm[k]] -= d̄u[i] conj(u[colval[k]])`.
@inline function _csr_values_lane!(d_nz, d_du, rowptr, colval, perm, u, i)
    (d_nz === nothing || d_du === nothing) && return nothing
    @inbounds g = d_du[i]
    @inbounds for k in rowptr[i]:(rowptr[i + 1] - 1)
        d_nz[perm[k]] -= g * conj(u[colval[k]])
    end
    return nothing
end

@inline function _csr_values_row!(d_nzs, d_dus, rowptr, colval, perm, u, i)
    map((a, b) -> _csr_values_lane!(a, b, rowptr, colval, perm, u, i), d_nzs, d_dus)
    return nothing
end

function _csr_reverse!(run!::R, d_dus, d_us, d_nzs, rowptr, colval, perm, nzval, u,
        cols) where {R}
    if cols !== nothing
        colptr, rowT, permT = cols
        run!(_csr_gather_column!, length(colptr) - 1, d_us, d_dus, colptr, rowT, permT, nzval)
    end
    if !all(isnothing, d_nzs)
        run!(_csr_values_row!, length(rowptr) - 1, d_nzs, d_dus, rowptr, colval, perm, u)
    end
    return nothing
end
