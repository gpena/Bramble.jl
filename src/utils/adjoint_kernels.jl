# adjoint_kernels.jl: the kernels of the fixed Enzyme rules for the inner products, the
# compressed-row product and the Kronecker lines, shared by `BrambleEnzymePolyesterExt` and
# the `CpuThreadTeams` rules of `BrambleEnzymeExt`. None of it uses Enzyme or Polyester, so
# it lives here and each extension calls it: an extension cannot load another (the
# precedent of `graph_copy.jl` and `ad_hooks.jl`).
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

"""
    _forward_kron(run!, kron!, config, hook, y, terms, cs, x, β, ss, lines, m)
    _augmented_kron(run!, kron!, config, hook, y, terms, cs, x, β, ss, lines, m, xi)
    _reverse_kron(run!, kron!, config, tape, y, terms, cs, x, β, ss, lines, m)

The forward, augmented and reverse bodies of the Enzyme rules of the Kronecker lines
`y = β y + Σₜ cₜ Kₜ x`. `terms` is the annotated `Ref` of the terms or of the operator that
holds them, `ss`, `lines` and `m` the plain line geometry, `kron!(y, terms, cs, x, β, ss,
lines, m)` the policy's line product and `xi` the entry of `x` in `overwritten`. The
augmented body returns the tape and the reverse body `(c̄, β̄)`, each `nothing` where
inactive. Defined in `BrambleEnzymeExt`.
"""
function _forward_kron end
function _augmented_kron end
function _reverse_kron end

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

# --- Kronecker lines: _batch_kron_lines! -------------------------------------------------- #
#
# `y = β y + Σₜ cₜ Kₜ x`. Forward runs the line product itself on the tangents (each line
# writes only its own slice), plus the terms through `ċ` and `β̇ y`. Reverse gathers
# `x̄ += Σₜ conj(cₜ) Kₜᴴ ȳ` through the product on adjoint terms, built once on the host and
# kept on the tape; a line of the adjoint product is a line again, so the gather is the
# primal's own line loop and races nowhere. `c̄ₜ = ⟨Kₜ x, ȳ⟩` and `β̄ = ⟨y_old, ȳ⟩` reduce in
# bands, then `ȳ` is scaled by `conj(β)` (cleared for `β == 0`, which overwrote `y`). An
# operator built inside the differentiated function has factors with shadows of their own
# (gpena/Bramble.jl#1583). The product is linear in each factor, so forward adds one product
# per term and shadowed factor, that factor swapped for its shadow. Reverse adds
# `F̄ₑ[i, j] += conj(cₜ) Σ ȳ[I] conj(z[J])` on the factor's stored entries, `z` the term's
# product of `x` with the identity on axis `e` and `I`, `J` the points with `Iₑ = i`,
# `Jₑ = j` and equal elsewhere, one row `i` per runner index. On axis 1 the shadow is the
# line's (diagonal, sweep, five bands or CSC).
#
# The line product `kron!` is the policy's own, as the runner is: `CpuPolyester` passes
# `_batch_kron_lines!`, the team its bands on `_team_chunks!`.

# The terms behind a rule's `Ref`: the terms themselves, or the operator's.
_kron_unref_terms(t::Tuple) = t
_kron_unref_terms(K::KroneckerLinearOperator) = K.terms

# Each lane's shadow terms, from the lanes of the terms' `Ref` (`nothing` where inactive).
_kron_shadow_terms(lanes::Tuple) = map(d -> d === nothing ? nothing : _kron_unref_terms(d[]),
    lanes)

# A factor's adjoint as a host factor: a `Diagonal`'s conjugate, any other factor's adjoint
# as a CSC.
_kron_adjoint(F::Diagonal) = Diagonal(conj.(_kron_diag(F)))
_kron_adjoint(F::AbstractMatrix) = sparse(adjoint(F))

# The terms of `Kᴴ`, term by term (`(⊗ Fₐ)ᴴ = ⊗ Fₐᴴ`), built once on the host.
_kron_adjoint_terms(terms::Tuple) = map(
    t -> _kron_term(t.scales, map(_kron_adjoint, t.factors)), terms)

# A term's factor shadows. The line kernels read a term's `rows` and `line`, never its
# `factors`, so those carry the shadows: `rows[e]` on an axis `e >= 2`, and on axis 1 the
# line, or `rows[1]` when the line is `nothing` (a diagonal). A `_KronTridiag` line is
# resolved to the kind its primal holds, read off the primal's bands: a `_KronSweep`, a
# `_KronBand` or its rows' CSC. A shadow piece that is its primal's own array (runtime
# activity's inactive data) carries no derivative.
_kron_vals(F::Diagonal) = (_kron_diag(F),)
_kron_vals(F::SparseMatrixCSC) = (nonzeros(F),)
_kron_vals(L::_KronSweep) = (L.dg, L.sub)
_kron_vals(L::_KronBand) = L.band
_kron_shadowed(q, p) = any(map(!==, _kron_vals(q), _kron_vals(p)))

_kron_resolve(p, q, ::Any, ::Any) = (p, q)
function _kron_resolve(p::_KronTridiag, q::_KronTridiag, F1, dF1)
    _kron_has_sweep(p) && return (_KronSweep(p.dg, p.sub), _KronSweep(q.dg, q.sub))
    _kron_has_band(p) && return (_KronBand(p.band, p.mask), _KronBand(q.band, p.mask))
    return (F1, dF1)
end

# The primal and shadow of axis `e` of a term, as the kernels read them.
function _kron_axis_pair(term, dterm, e::Int)
    e == 1 && term.line !== nothing &&
        return _kron_resolve(term.line, dterm.line, term.rows[1], dterm.rows[1])
    return (term.rows[e], dterm.rows[e])
end

# A shadow array where it carries a derivative, a zero array where it is the primal's.
_kron_live_shadow(d, p) = d === p ? zero(p) : d

# A factor's shadow as a host factor of its primal's kind, the pattern the primal's.
_kron_tangent(q::Diagonal, p::Diagonal) = Diagonal(_kron_live_shadow(_kron_diag(q), _kron_diag(p)))
function _kron_tangent(q::SparseMatrixCSC, p::SparseMatrixCSC)
    return SparseMatrixCSC(size(p)..., p.colptr, p.rowval, _kron_live_shadow(nonzeros(q), nonzeros(p)))
end
function _kron_tangent(q::_KronSweep, p::_KronSweep)
    return _KronSweep(_kron_live_shadow(q.dg, p.dg), _kron_live_shadow(q.sub, p.sub))
end
_kron_tangent(q::_KronBand, p::_KronBand) = _KronBand(map(_kron_live_shadow, q.band, p.band), p.mask)

# A term the kernels read with its `rows` and `line` (scales and factors unread).
function _kron_bare(rows::Tuple, line)
    return KroneckerTerm{Tuple{}, typeof(rows), typeof(line), typeof(rows)}((), rows, line, rows, false)
end

# `rows` with entry `e` replaced by `F`.
_kron_replace(rows::Tuple, e::Int, F) = ntuple(a -> a == e ? F : rows[a], Val(length(rows)))

# `term` with axis `e` swapped for `F`: the line on axis 1 when the term has one.
function _kron_swap(term, e::Int, F)
    e == 1 && term.line !== nothing && return _kron_bare(term.rows, F)
    return _kron_bare(_kron_replace(term.rows, e, F), term.line)
end

# `term` with the identity on axis `e`: `x` with every other factor applied.
function _kron_unit(term, e::Int, ::Type{T}) where {T}
    I = Diagonal(ones(T, size(term.rows[e], 1)))
    return _kron_bare(_kron_replace(term.rows, e, I), e == 1 ? nothing : term.line)
end

# Whether the terms `d` shadow any factor of `t`, and whether any lane's do.
function _kron_terms_shadowed(t::Tuple, d::Tuple)
    return any(map(t, d) do term, dterm
        any(ntuple(e -> _kron_shadowed(_kron_axis_pair(term, dterm, e)...), Val(length(term.rows))))
    end)
end
_kron_lanes_shadowed(t::Tuple, d_ts::Tuple) = any(
    d -> d !== nothing && _kron_terms_shadowed(t, d), d_ts)

# Forward, through the factors: `ẏ += Σₜ cₜ Σₑ Kₜ[Fₑ → Ḟₑ] x`, one product per term and
# shadowed factor, the factor swapped for its shadow (the product is linear in each).
function _kron_factor_tangents!(kron!::P, dy, t::Tuple, d::Tuple, cs::Tuple, x, ss, lines,
        m) where {P}
    map(t, d, cs) do term, dterm, c
        ntuple(Val(length(term.rows))) do e
            p, q = _kron_axis_pair(term, dterm, e)
            _kron_shadowed(q, p) &&
                kron!(dy, (_kron_swap(term, e, _kron_tangent(q, p)),), (c,), x, true, ss, lines, m)
            return nothing
        end
    end
    return nothing
end

# `Σ ȳ[I] conj(z[J])` over the grid points `I` with `Iₑ = i` and `J` the same point with
# `Jₑ = j`, for axis `e` of stride `s` and length `n`, with `nhi` blocks above it, given as
# `ax = (s, n, nhi)`.
@inline function _kron_pair(dy, z, ax::NTuple{3, Int}, i::Int, j::Int)
    s, n, nhi = ax
    acc = zero(promote_type(eltype(dy), eltype(z)))
    oi, oj = (i - 1) * s, (j - 1) * s
    @inbounds for h in 0:(nhi - 1), l in 1:s

        b = h * s * n + l
        acc += dy[b + oi] * conj(z[b + oj])
    end
    return acc
end

# `F̄ₑ[i, j] += c ⟨z along j, ȳ along i⟩` on the stored entries of axis `e`'s factor, one
# row `i` per runner index, which writes only that row's entries. `c` is the term's
# conjugated coefficient and `z` the product with the identity on axis `e`. The factor
# crosses the runner as its arrays.
function _kron_factor_cotangent!(run!::R, q::Diagonal, p::Diagonal, c, dy, z, ax) where {R}
    g = _kron_live_shadow(_kron_diag(q), _kron_diag(p))
    run!(_kron_diag_row_cotangent!, ax[2], g, c, dy, z, ax)
    return nothing
end
@inline function _kron_diag_row_cotangent!(g, c, dy, z, ax, i)
    @inbounds g[i] += c * _kron_pair(dy, z, ax, i, i)
    return nothing
end
# Column `i` of a rows CSC is row `i` of the factor (`_kron_rows`).
function _kron_factor_cotangent!(run!::R, q::SparseMatrixCSC, p::SparseMatrixCSC, c, dy, z,
        ax) where {R}
    g = _kron_live_shadow(nonzeros(q), nonzeros(p))
    run!(_kron_csc_row_cotangent!, ax[2], g, p.colptr, p.rowval, c, dy, z, ax)
    return nothing
end
@inline function _kron_csc_row_cotangent!(g, ptr, rws, c, dy, z, ax, i)
    @inbounds for k in ptr[i]:(ptr[i + 1] - 1)
        g[k] += c * _kron_pair(dy, z, ax, i, rws[k])
    end
    return nothing
end
# `sub[i]` is both `F[i + 1, i]` and `F[i, i + 1]`.
function _kron_factor_cotangent!(run!::R, q::_KronSweep, p::_KronSweep, c, dy, z, ax) where {R}
    gd, gs = _kron_live_shadow(q.dg, p.dg), _kron_live_shadow(q.sub, p.sub)
    run!(_kron_sweep_row_cotangent!, ax[2], gd, gs, c, dy, z, ax)
    return nothing
end
@inline function _kron_sweep_row_cotangent!(gd, gs, c, dy, z, ax, i)
    @inbounds gd[i] += c * _kron_pair(dy, z, ax, i, i)
    if i < ax[2]
        @inbounds gs[i] += c * (_kron_pair(dy, z, ax, i, i + 1) + _kron_pair(dy, z, ax, i + 1, i))
    end
    return nothing
end
# `band[k][i]` is `F[i, i + k - 3]`, read where the row's mask stores band `k`.
function _kron_factor_cotangent!(run!::R, q::_KronBand, p::_KronBand, c, dy, z, ax) where {R}
    gb = map(_kron_live_shadow, q.band, p.band)
    run!(_kron_band_row_cotangent!, ax[2], gb, p.mask, c, dy, z, ax)
    return nothing
end
@inline function _kron_band_row_cotangent!(gb, mask, c, dy, z, ax, i)
    for k in 1:5
        j = i + k - 3
        @inbounds if 1 <= j <= ax[2] && _kron_stores(mask[i], k)
            gb[k][i] += c * _kron_pair(dy, z, ax, i, j)
        end
    end
    return nothing
end

# Reverse, through the factors: each shadowed factor's cotangent from `ȳ` and the product
# of `x` with the identity on its axis.
function _kron_factor_adjoints!(run!::R, kron!::P, t::Tuple, d::Tuple, cs::Tuple, dy, x, ss,
        lines, m) where {R, P}
    dims = (m, size(lines)...)
    N = prod(dims)
    map(t, d, cs) do term, dterm, c
        ntuple(Val(length(term.rows))) do e
            p, q = _kron_axis_pair(term, dterm, e)
            _kron_shadowed(q, p) || return nothing
            z = similar(dy)
            kron!(z, (_kron_unit(term, e, eltype(z)),), (one(eltype(z)),), x, false, ss, lines, m)
            s = e == 1 ? 1 : ss[e - 1]
            n = dims[e]
            _kron_factor_cotangent!(run!, q, p, conj(c), dy, z, (s, n, N ÷ (s * n)))
            return nothing
        end
    end
    return nothing
end

@inline function _kron_axpy_band!(y, a, x, n::Int, b::Int)
    for i in _band_range(Base.OneTo(length(y)), n, b)
        @inbounds y[i] += a * x[i]
    end
    return nothing
end

# `y .+= a .* x`, one band per runner index.
function _kron_axpy!(run!::R, y, a, x) where {R}
    n = Threads.nthreads()
    run!(_kron_axpy_band!, n, y, a, x, n)
    return nothing
end

@inline function _kron_dot_band(a, b, n::Int, k::Int)
    s = zero(promote_type(eltype(a), eltype(b)))
    for i in _band_range(Base.OneTo(length(a)), n, k)
        @inbounds s += conj(a[i]) * b[i]
    end
    return s
end
@inline function _kron_dot_part!(parts, a, b, n::Int, k::Int)
    @inbounds parts[k] = _kron_dot_band(a, b, n, k)
    return nothing
end

# `⟨a, b⟩`, a band's partial sum per runner index.
function _kron_dot(run!::R, a, b) where {R}
    n = Threads.nthreads()
    parts = zeros(promote_type(eltype(a), eltype(b)), n)
    run!(_kron_dot_part!, n, parts, a, b, n)
    return sum(parts)
end

# `c̄ₜ = ⟨Kₜ x, ȳ⟩` for each term, through one product of the term alone.
function _kron_coefficient_adjoints(run!::R, kron!::P, t::Tuple, dy, x, ss, lines,
        m) where {R, P}
    z = similar(dy)
    return map(t) do term
        kron!(z, (term,), (one(eltype(z)),), x, false, ss, lines, m)
        _kron_dot(run!, z, dy)
    end
end
