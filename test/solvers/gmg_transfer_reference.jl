# The multigrid transfers as they were before #870 (main at 5e210020): the runtime 3^D loop
# of `coarsen!` and the per-point weights of `prolongate!`. The kernels below are verbatim
# copies; `coarsen!` and `prolongate!` run them as one serial band. The unrolled kernels in
# src/solvers/gmg_transfer.jl must equal these bit for bit (test/solvers/gmg_transfer_kernels.jl).
module GMGTransferReference

using Bramble: Bramble, GeometricMeshHierarchy, npoints
using Bramble: _gmg_axis_points, _gmg_band_last, _gmg_coarse_npoints, _gmg_inject_band!

@inline function _gmg_weights(x::AbstractVector, m::Int)
    @inbounds x₋, x₀, x₊ = x[m - 1], x[m], x[m + 1]
    h = x₊ - x₋
    return (x₊ - x₀) / h, (x₀ - x₋) / h
end

@inline function _gmg_axis_band!(
        fd, x::AbstractVector, nf::NTuple{D, Int}, d::Int, nbands::Int, b::Int
) where {D}
    R = ntuple(k -> k < d ? (1:1:nf[k]) : k == d ? (2:2:(nf[k] - 1)) : (1:2:nf[k]), Val(D))
    R = _gmg_band_last(R, nbands, b)
    lf = LinearIndices(nf)
    s = prod(ntuple(k -> k < d ? nf[k] : 1, Val(D)))
    @inbounds for I in CartesianIndices(R)
        q = lf[I]
        w₋, w₊ = _gmg_weights(x, I[d])
        fd[q] = w₋ * fd[q - s] + w₊ * fd[q + s]
    end
    return nothing
end

@inline function _gmg_coarse_weights(x::AbstractVector{T}, i::Int, n::Int) where {T}
    w₋ = i > 1 ? _gmg_weights(x, i - 1)[2] : zero(T)
    w₊ = i < n ? _gmg_weights(x, i + 1)[1] : zero(T)
    return (w₋, one(T), w₊)
end

@inline function _gmg_coarsen_band!(
        cd, fd, xs::NTuple{D, Any}, nf::NTuple{D, Int}, nbands::Int, b::Int
) where {D}
    nc = _gmg_coarse_npoints(nf)
    lf, lc = LinearIndices(nf), LinearIndices(nc)
    R = _gmg_band_last(ntuple(k -> 1:1:nc[k], Val(D)), nbands, b)
    offsets = CartesianIndices(ntuple(_ -> -1:1, Val(D)))
    S = promote_type(eltype(fd), eltype(first(xs)))
    @inbounds for J in CartesianIndices(R)
        i = map(j -> 2j - 1, Tuple(J))
        w = ntuple(k -> _gmg_coarse_weights(xs[k], i[k], nf[k]), Val(D))
        acc = zero(S)
        for O in offsets
            o = Tuple(O)
            all(ntuple(k -> 1 <= i[k] + o[k] <= nf[k], Val(D))) || continue
            ω = prod(ntuple(k -> w[k][o[k] + 2], Val(D)))
            acc += ω * fd[lf[CartesianIndex(i .+ o)]]
        end
        cd[lc[J]] = acc
    end
    return nothing
end

# `Bramble.coarsen!` with the reference kernel, serial, on plain vectors.
function coarsen!(xc::AbstractVector, H::GeometricMeshHierarchy, l::Integer, xf::AbstractVector)
    Ωf = H[l]
    _gmg_coarsen_band!(xc, xf, _gmg_axis_points(Ωf), npoints(Ωf, Tuple), 1, 1)
    return xc
end

# `Bramble.prolongate!` with the reference sweeps, serial, on plain vectors.
function prolongate!(xf::AbstractVector, H::GeometricMeshHierarchy, l::Integer, xc::AbstractVector)
    Ωf = H[l]
    nf = npoints(Ωf, Tuple)
    _gmg_inject_band!(xf, xc, nf, 1, 1)
    xs = _gmg_axis_points(Ωf)
    for d in 1:length(xs)
        _gmg_axis_band!(xf, xs[d], nf, d, 1, 1)
    end
    return xf
end

end # module GMGTransferReference
