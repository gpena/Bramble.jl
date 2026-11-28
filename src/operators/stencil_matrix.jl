##############################################################################
#                                                                            #
#                       Single-pass operator matrix synthesis               #
#                                                                            #
##############################################################################

#=
# stencil_matrix.jl

`stencil_matrix` and its CSC and dense backends, and the per-family
`_stencil_taps`/`_stencil_weights` over `StencilOp`. Included right after `stencil.jl`.
=#

"""
    _stencil_taps(op::StencilOp) -> NTuple{K,Int}

The fixed neighbour offsets along `op`'s axis that its stencil reads, in the same order
[`_stencil_weights`](@ref) returns their coefficients. A tap whose neighbour falls outside
the grid contributes no entry at all (checked in [`stencil_matrix`](@ref)). A tap that
stays on the grid is always stored, even where its weight is exactly zero: the stencil, not
the value, decides the pattern.
"""
@inline _stencil_taps(::BackwardFiniteDiffOp) = (0, -1)
@inline _stencil_taps(::ForwardFiniteDiffOp) = (1, 0)
@inline _stencil_taps(::UnscaledBackwardDiffOp) = (0, -1)
@inline _stencil_taps(::UnscaledForwardDiffOp) = (1, 0)
@inline _stencil_taps(::StarDiffOp) = (1, 0)
@inline _stencil_taps(::CenteredDiffOp) = (1, -1)
@inline _stencil_taps(::CrossWeightedDiffOp) = (1, 0, -1)
@inline _stencil_taps(::BackwardAvgOp) = (0, -1)
@inline _stencil_taps(::ForwardAvgOp) = (1, 0)
@inline _stencil_taps(::CenteredAvgOp) = (-1, 0, 1)
@inline _stencil_taps(::ForwardShiftOp) = (1,)
@inline _stencil_taps(::BackwardShiftOp) = (-1,)

# --- Host mirror for the dense fallback's per-point weight reads --------------------- #
#
# `_stencil_weights` reads its mesh through four queries alone (checked against every
# method below): the spacing at a point, the spacing to its forward neighbour, the point
# count along one axis, and the element type. The five difference nodes of `difference.jl`
# call these same methods with their space's mesh, so these are the one copy of the
# difference weights, and the three average nodes of `average.jl` take their weights from
# the `AvgOp` methods below. For a device-backed mesh (Metal.jl), reading spacing straight
# off the mesh scalar-indexes a device array and is refused outright by the scalar-indexing
# guard: not merely slow, an error before the dense fallback (below,
# `_stencil_matrix`) ever gets to write anything (gpena/Bramble.jl#94, measured on a Metal
# device). The dense fallback only ever needs `op`'s own axis, so this mirrors *that axis
# alone* to the host once per `_stencil_matrix` call, via `host_spacings` (`mesh1d.jl`,
# gpena/Bramble.jl#94) -- one bulk transfer, not one scalar read per point, and free on a
# host-backed mesh since `host_spacings` returns the existing array there instead of copying
# it.
#
# Neither an `AbstractMeshType` nor a `spacing`/`npoints` overload: either one made JET's
# `report_package` widen unrelated mesh calls to include it (gpena/Bramble.jl#94).
# The `_axis_*` accessors are called by nothing else, and the nodes never pass the mirror:
# they pass the mesh.
struct _HostAxisSpacings{T}
    h::Vector{T}
end

@inline _axis_eltype(Ωₕ::AbstractMeshType) = eltype(Ωₕ)
@inline _axis_eltype(::_HostAxisSpacings{T}) where {T} = T

@inline _axis_npoints(Ωₕ::AbstractMeshType, dim::Int) = npoints(Ωₕ, Tuple)[dim]
@inline _axis_npoints(m::_HostAxisSpacings, ::Int) = length(m.h)

@inline _axis_spacing(Ωₕ::AbstractMeshType, I::CartesianIndex, dim::Int) = spacing(Ωₕ, I, dim)
@inline _axis_spacing(m::_HostAxisSpacings, I::CartesianIndex, dim::Int) = @inbounds m.h[I[dim]]

@inline _axis_forward_spacing(Ωₕ::AbstractMeshType, I::CartesianIndex, dim::Int) = forward_spacing(
    Ωₕ, I, dim
)
@inline function _axis_forward_spacing(m::_HostAxisSpacings, I::CartesianIndex, dim::Int)
    n = length(m.h)
    i = I[dim]
    return @inbounds m.h[i == n ? n : i + 1]
end

"""
    _stencil_weights(op::StencilOp{Dim}, Ωₕ::AbstractMeshType, I::CartesianIndex) -> NTuple{K}

The coefficients matching [`_stencil_taps`](@ref)`(op)` at `I`. The unscaled families'
self-weight is always ±1 regardless of boundary -- their truncation is entirely the "tap
falls outside the grid" exclusion `stencil_matrix` applies -- while the scaled and averaged
families additionally zero their own weight at a boundary that a Kronecker construction
would reach through a since-zeroed weight vector rather than exclude, which this reproduces
explicitly.

`Ωₕ` is typed as `Union{AbstractMeshType, _HostAxisSpacings}` rather than `AbstractMeshType`
alone: every method below reads its mesh through `_axis_spacing`/`_axis_forward_spacing`/
`_axis_npoints`/`_axis_eltype` only, and `_HostAxisSpacings` answers exactly those
four without claiming to be a mesh (see the comment above it).
"""
@inline _stencil_weights(
    ::UnscaledBackwardDiffOp, Ωₕ::Union{AbstractMeshType, _HostAxisSpacings}, I::CartesianIndex
) = (1, -1)
@inline _stencil_weights(
    ::UnscaledForwardDiffOp, Ωₕ::Union{AbstractMeshType, _HostAxisSpacings}, I::CartesianIndex
) = (1, -1)

@inline function _stencil_weights(
        ::BackwardFiniteDiffOp{Dim}, Ωₕ::Union{AbstractMeshType, _HostAxisSpacings}, I::CartesianIndex
) where {Dim}
    h = _axis_spacing(Ωₕ, I, Dim)
    # select, not `mask / h`: a collapsed axis has h == 0 and only edge points (#622)
    if I[Dim] == 1
        z = zero(inv(h))
        return (z, z)
    end
    c = inv(h)
    return (c, -c)
end

@inline function _stencil_weights(
        ::ForwardFiniteDiffOp{Dim}, Ωₕ::Union{AbstractMeshType, _HostAxisSpacings}, I::CartesianIndex
) where {Dim}
    n = _axis_npoints(Ωₕ, Dim)
    h = _axis_forward_spacing(Ωₕ, I, Dim)
    if I[Dim] == n
        z = zero(inv(h))
        return (z, z)
    end
    c = inv(h)
    return (c, -c)
end

@inline function _stencil_weights(
        ::StarDiffOp{Dim}, Ωₕ::Union{AbstractMeshType, _HostAxisSpacings}, I::CartesianIndex
) where {Dim}
    n = _axis_npoints(Ωₕ, Dim)
    s = _axis_spacing(Ωₕ, I, Dim) + _axis_forward_spacing(Ωₕ, I, Dim)
    # the averaged spacing, which is what D̃ divides by; `2 / s`, the weight of the forward
    # star difference
    if I[Dim] == n
        z = zero(2 / s)
        return (z, z)
    end
    c = 2 / s
    return (c, -c)
end

@inline function _stencil_weights(
        ::CenteredDiffOp{Dim}, Ωₕ::Union{AbstractMeshType, _HostAxisSpacings}, I::CartesianIndex
) where {Dim}
    n = _axis_npoints(Ωₕ, Dim)
    # no neighbour on one side at either end
    s = _axis_spacing(Ωₕ, I, Dim) + _axis_forward_spacing(Ωₕ, I, Dim)
    if I[Dim] == 1 || I[Dim] == n
        z = zero(inv(s))
        return (z, z)
    end
    c = inv(s)
    return (c, -c)
end

# Expanding the definition over the two one-sided differences gives a three-point stencil.
# With S = h + hf,
#
#   D_h(u)_i = h/(S·hf) · u_{i+1} + (hf/(S·h) - h/(S·hf)) · u_i - hf/(S·h) · u_{i-1}
#
# which is where the two coefficients below come from: `a` is the weight of the forward
# neighbour and `b` the magnitude of the backward one.
@inline function _stencil_weights(
        ::CrossWeightedDiffOp{Dim}, Ωₕ::Union{AbstractMeshType, _HostAxisSpacings}, I::CartesianIndex
) where {Dim}
    n = _axis_npoints(Ωₕ, Dim)
    if I[Dim] == 1
        # No point behind the first one: D̽ₕ has no truncated-boundary convention of its
        # own, so it collapses to the one-sided difference the near side still gives,
        # D₊(u)_1 = (u_2 - u_1)/h_1 (gpena/Bramble.jl#183). A one-point axis has h_1 == 0
        # and no neighbour at all, so the weights are zero there (#622).
        h = _axis_spacing(Ωₕ, I, Dim)
        a = inv(h)
        z = zero(a)
        n == 1 && return (z, z, z)
        return (a, -a, z)
    elseif I[Dim] == n
        # No point past the last one: collapses to D₋(u)_n = (u_n - u_{n-1})/h_n.
        b = inv(_axis_spacing(Ωₕ, I, Dim))
        return (zero(b), b, -b)
    else
        h = _axis_spacing(Ωₕ, I, Dim)
        hf = _axis_forward_spacing(Ωₕ, I, Dim)
        total = h + hf
        a = h / (total * hf)
        b = hf / (total * h)
        return (a, b - a, -b)
    end
end

@inline function _stencil_weights(
        ::BackwardAvgOp{Dim}, Ωₕ::Union{AbstractMeshType, _HostAxisSpacings}, I::CartesianIndex
) where {Dim}
    T = _axis_eltype(Ωₕ)
    mask = I[Dim] == 1 ? zero(T) : T(1) / 2
    return (mask, mask)
end

@inline function _stencil_weights(
        ::ForwardAvgOp{Dim}, Ωₕ::Union{AbstractMeshType, _HostAxisSpacings}, I::CartesianIndex
) where {Dim}
    T = _axis_eltype(Ωₕ)
    n = _axis_npoints(Ωₕ, Dim)
    mask = I[Dim] == n ? zero(T) : T(1) / 2
    return (mask, mask)
end

# Both end slices lack a neighbour on one side, so both rows are zeroed, as `CenteredDiffOp`
# zeroes them.
@inline function _stencil_weights(
        ::CenteredAvgOp{Dim}, Ωₕ::Union{AbstractMeshType, _HostAxisSpacings}, I::CartesianIndex
) where {Dim}
    T = _axis_eltype(Ωₕ)
    n = _axis_npoints(Ωₕ, Dim)
    q = (I[Dim] == 1 || I[Dim] == n) ? zero(T) : T(1) / 4
    return (q, 2q, q)
end

# The shifts relabel values and measure nothing, so the one weight is 1 on every row. The
# row with no neighbour has no entry at all, which leaves the pattern `spdiagm` stores.
@inline _stencil_weights(
    ::Union{ForwardShiftOp, BackwardShiftOp}, Ωₕ::Union{AbstractMeshType, _HostAxisSpacings},
    I::CartesianIndex
) = (one(_axis_eltype(Ωₕ)),)

# --- Single-pass operator matrices: stencil_matrix ----------------------------------- #
#
# `stencil_matrix` fills one family's matrix in one sweep (count, then fill), with no
# intermediate Kronecker products. The five difference nodes of `difference.jl` and the
# three average nodes of `average.jl` take their weights from the operators here. The
# Kronecker oracle in `test/space/kronecker_oracle.jl` checks the matrices entrywise.

"""
    stencil_matrix(Ωₕ::AbstractMeshType, op::StencilOp)
    stencil_matrix(Wₕ::AbstractSpaceType, op::StencilOp)

Builds `op`'s operator matrix in one pass over `Ωₕ`'s grid points, in the matrix type
`matrix_type(backend(Ωₕ))` picked: a `SparseMatrixCSC` backend writes `colptr`/`rowval`/
`nzval` directly (two passes, count then fill; no intermediate matrix, no broadcast), any
other `AbstractMatrix` backend falls back to a plain dense fill, built on the host and
handed to the backend's matrix type in one `copyto!` -- never one scalar write per stored
entry into device memory (gpena/Bramble.jl#94). `Ωₕ` may be a mesh or a grid space, taken
as `mesh(Wₕ)`.

Checked entrywise, `nnz` included, against the Kronecker-product construction every
operator family used before (gpena/Bramble.jl#185), kept as the oracle in
`test/space/kronecker_oracle.jl`.
"""
@inline function stencil_matrix(Ωₕ::AbstractMeshType, op::StencilOp{Dim}) where {Dim}
    _check_stencil_dim(Dim, dim(Ωₕ))
    return _stencil_matrix(matrix_type(backend(Ωₕ)), Ωₕ, op)
end

@inline stencil_matrix(Wₕ::AbstractSpaceType, op::StencilOp) = stencil_matrix(mesh(Wₕ), op)

function _stencil_matrix(
        ::Type{<:SparseMatrixCSC{Tv, Ti}}, Ωₕ::AbstractMeshType, op::StencilOp{Dim}
) where {Tv, Ti, Dim}
    dims = npoints(Ωₕ, Tuple)
    D = length(dims)
    n = dims[Dim]
    N = prod(dims)
    li = LinearIndices(dims)
    step = _stencil_step(Val(Dim), Val(D))
    taps = _stencil_taps(op)
    K = length(taps)

    # Pass 1: how many stored entries land in each column -- one per (row, tap) whose
    # neighbour stays on the grid, tallied at `colptr[col + 1]` and turned into the standard
    # CSC column-start array by the running sum below.
    #
    # The weight is not consulted: only an off-grid tap contributes nothing. A family's
    # zeroed boundary weight (a `BackwardFiniteDiffOp`'s row 1, an average's row 1 or `n`)
    # is stored as an explicit zero, so the pattern is the stencil's whatever the mesh, and
    # the Kronecker oracle's `_scale_rows!` keeps the same entries (#662).
    colptr = zeros(Ti, N + 1)
    @inbounds for I in CartesianIndices(dims)
        idim = I[Dim]
        w = _stencil_weights(op, Ωₕ, I)
        for k in 1:K
            j = idim + taps[k]
            (1 <= j <= n) || continue
            col = li[I + taps[k] * step]
            colptr[col + 1] += 1
        end
    end
    colptr[1] = 1
    @inbounds for col in 1:N
        colptr[col + 1] += colptr[col]
    end

    # Pass 2: fill, walking the same rows in the same order, so a column's entries land
    # sorted by row (row increases monotonically across the whole sweep, and each column's
    # entries are the subsequence of rows that happen to reach it). `colptr` itself doubles
    # as the fill cursor -- `colptr[col]` is incremented as each of the column's entries is
    # placed -- rather than a second copy of it, so this needs one array fewer than the
    # count-then-fill idiom usually does; the loop below it undoes the shift that leaves it
    # in afterwards.
    nz = colptr[N + 1] - 1
    rowval = Vector{Ti}(undef, nz)
    nzval = Vector{Tv}(undef, nz)

    @inbounds for I in CartesianIndices(dims)
        idim = I[Dim]
        w = _stencil_weights(op, Ωₕ, I)
        row = li[I]
        for k in 1:K
            j = idim + taps[k]
            (1 <= j <= n) || continue
            col = li[I + taps[k] * step]
            pos = colptr[col]
            rowval[pos] = row
            nzval[pos] = Tv(w[k])
            colptr[col] = pos + 1
        end
    end

    # `colptr[col]` (1 <= col <= N) now holds what `colptr[col + 1]` held before the fill
    # pass (each column's cursor walked from its start to its end, which is the next
    # column's start); shift it back into the column-start array `SparseMatrixCSC` expects.
    @inbounds for col in N:-1:2
        colptr[col] = colptr[col - 1]
    end
    colptr[1] = 1

    return SparseMatrixCSC{Tv, Ti}(N, N, colptr, rowval, nzval)
end

# --- Dense fallback: mirror the axis to the host, then copy in one shot --------------- #
#
# `_HostAxisSpacings`, defined above (before `_stencil_weights`, which is typed to accept
# it) alongside the other `StencilOp` scaffolding, is what the dense fallback below mirrors
# `op`'s axis onto.

function _stencil_matrix(
        ::Type{MT}, Ωₕ::AbstractMeshType, op::StencilOp{Dim}
) where {T, MT <: AbstractMatrix{T}, Dim}
    dims = npoints(Ωₕ, Tuple)
    D = length(dims)
    n = dims[Dim]
    N = prod(dims)
    li = LinearIndices(dims)
    step = _stencil_step(Val(Dim), Val(D))
    taps = _stencil_taps(op)
    K = length(taps)

    # Built on the host, where `setindex!` is a plain memory write, and handed to `MT` in
    # one `copyto!` -- not one device-side scalar write per stored entry (gpena/Bramble.jl#94;
    # the Kronecker oracle's `_shift_ones` makes the same trade). `mirror` (above) is what
    # makes `_stencil_weights` itself safe to call in this loop despite `Ωₕ` possibly being
    # device-backed.
    h = host_spacings(Ωₕ(Dim))
    mirror = _HostAxisSpacings(h)
    host = zeros(T, N, N)
    @inbounds for I in CartesianIndices(dims)
        idim = I[Dim]
        w = _stencil_weights(op, mirror, I)
        row = li[I]
        for k in 1:K
            j = idim + taps[k]
            (1 <= j <= n) || continue
            host[row, li[I + taps[k] * step]] = T(w[k])
        end
    end
    A = MT(undef, N, N)
    copyto!(A, host)
    return A
end
