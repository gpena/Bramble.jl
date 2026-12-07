# scatter_seam.jl: the storage and device scatter seam (`_scatter_position`, `_scatter_add!`
# and the helpers around them), moved out of `bilinear_traversal.jl`. It is included right
# before `bilinear_traversal.jl`, as the leading chunk of its source.

# --- Utility helpers -------------------------------------------------------------- #

"""
    _scatter_position(A::AbstractMatrix, row::Int, col::Int) -> Int

Where entry `(row, col)` lives in `A`'s own storage, or `0` for a matrix type that can
answer "not stored" (a CSC or CSR search, host or mirror, does; the dense fallback
always answers a valid position).

The seam a new backend's matrix type implements to plug into assembly
(gpena/Bramble.jl#12): `DiagonalReplaySink`, the positions search of the
coordinate walk (`_coordinates_to_positions!`) reduce to this and [`_scatter_add!`](@ref) once
the raw `nzval`/linear-index field access each used to do directly is factored out here. `ReplaySink` and
its kin replay those positions into `_scatter_storage(A)`, the array `_scatter_add!` writes.

The `SparseMatrixCSC` method is exactly the position search this file always ran: a linear
scan of the column when it holds few entries, a binary search otherwise -- both rely on
`SparseMatrixCSC`'s own invariant that `rowval` is sorted within each column. It returns `Int`
whatever the matrix's index type. The column bounds are converted before the search, so an
`Int32` matrix answers the same `Int` positions as an `Int` one. The generic
`AbstractMatrix` fallback needs no search at all: every `(row, col)` inside the matrix's
bounds is "stored" for a dense backend, at `LinearIndices(A)[row, col]`.
"""
@inline _scatter_position(A::SparseMatrixCSC, row::Int, col::Int) = _csc_position(
    A.colptr, A.rowval, row, col)

# The search itself, over a CSC's `colptr` and `rowval`.
@inline function _csc_position(colptr, rowval, row::Int, col::Int)
    p1 = Int(@inbounds colptr[col])
    p2 = Int(@inbounds colptr[col + 1]) - 1

    if (p2 - p1) < 32
        idx = p1
        @inbounds while idx <= p2
            rowval[idx] == row && return idx
            idx += 1
        end
    else
        lo = p1
        hi = p2
        @inbounds while lo <= hi
            mid = (lo + hi) >>> 1
            mid_row = rowval[mid]
            if mid_row < row
                lo = mid + 1
            elseif mid_row > row
                hi = mid - 1
            else
                return mid
            end
        end
    end
    return 0
end

@inline _scatter_position(A::AbstractMatrix, row::Int, col::Int) = _scatter_position(locality(typeof(A)), A, row, col)
@inline _scatter_position(::HostLocality, A::AbstractMatrix, row::Int, col::Int) = LinearIndices(A)[row, col]

"""
    _scatter_add!(A::AbstractMatrix, pos::Integer, val) -> Nothing

Add `val` at the position [`_scatter_position`](@ref) named in `A`'s own storage.

`SparseMatrixCSC`'s method writes `nzval[pos]`; the generic `AbstractMatrix` fallback writes
`A[pos]` directly (linear indexing into the backing array), the other half of the seam
[`_scatter_position`](@ref) documents. `pos::Integer` on every method: a `DeviceLocality`
matrix's own mirror (gpena/Bramble.jl#313) searches in its own index type, which need not be
`Int`.
"""
@inline function _scatter_add!(A::SparseMatrixCSC, pos::Integer, val)
    @inbounds A.nzval[pos] += val
    return nothing
end
@inline _scatter_add!(A::AbstractMatrix, pos::Integer, val) = _scatter_add!(locality(typeof(A)), A, pos, val)
@inline function _scatter_add!(::HostLocality, A::AbstractMatrix, pos::Integer, val)
    @inbounds A[pos] += val
    return nothing
end

"""
    _scatter_storage(A::AbstractMatrix) -> AbstractArray

The array that [`_scatter_add!`](@ref) writes into, indexed by the same positions
[`_scatter_position`](@ref) answers. Storage and position agree type by type: `A.nzval` for
a `SparseMatrixCSC` (and for `SparseMatrixCSR{1}`, in its extension), whose position is an
`nzval` index; `A.mirror.nzval` for a device matrix (gpena/Bramble.jl#313); and `A` itself
for every other host matrix, whose position is a linear index (`A[pos]`). A backend that
answers `nzval` indices from its own `_scatter_position` adds its own method here too.

The host fallback returns `A` rather than `vec(A)`: on a `Matrix`, `vec` builds a new array
header, one allocation per sink. Any other host sparse matrix (`FixedSparseCSC`, say) takes
that fallback too, since its `_scatter_position` is the linear-index one.

What the replay sinks ([`ReplaySink`](@ref), `_PairReplaySink`, `_StrideReplaySink`,
`_DiagonalReplayTarget`) hold instead of `A`, so a sparse sink carries plain vectors only and
a threaded sweep can hand it across a task boundary as is (gpena/Bramble.jl#437). Each sink
adds through [`_replay_add!`](@ref), the same `+=` as `_scatter_add!`, so a replay stores the
same bits as before.
"""
@inline _scatter_storage(A::SparseMatrixCSC) = A.nzval
@inline _scatter_storage(A::AbstractMatrix) = _scatter_storage(locality(typeof(A)), A)
@inline _scatter_storage(::HostLocality, A::AbstractMatrix) = A

"""
    _replay_add!(nzval::AbstractArray, pos::Integer, val) -> Nothing

Add `val` at `nzval[pos]` (linear indexing), where `nzval` is a matrix's
[`_scatter_storage`](@ref): the write every replay sink makes.
"""
@inline function _replay_add!(nzval::AbstractArray, pos::Integer, val)
    @inbounds nzval[pos] += val
    return nothing
end

# --- device-resident CSR: search and scatter without scalar indexing (gpena/Bramble.jl#94,
# gpena/Bramble.jl#313) --------------------------------------------------------------- #
#
# A Bramble-owned device CSR (`BrambleMetalExt.MetalSparseMatrixCSR`, say) is not a
# `SparseMatrixCSC`, so the generic `AbstractMatrix` fallbacks above would scalar-index its
# backing array and throw `Scalar indexing is disallowed` once `assemble!` or
# `assemble_parallel!` reach it.
#
# This file has no dependency on Metal (or on `GPUArrays`), so it cannot name
# `MetalSparseMatrixCSR`. Every device method keys on `::DeviceLocality` (derived from
# storage, `Bramble.locality`), never on a concrete backend type. What *is* named here is a
# field layout, not a type: a device sparse matrix that wants to plug into assembly carries
# a field named `mirror`, of type [`_DeviceSparseMirror`](@ref) (below), holding the host
# staging copies the search and the scatter need. `docs/notes/internals/gpu.md` states this
# contract for a reader without this file open.
#
# The mirror is built once, when the matrix itself is (`BrambleMetalExt.metal_sparse_csr`).
# The host CSR arrays it needs are ordinary `Vector{Ti}`s at that point, on their way to
# being uploaded with `mtl(...)`, so `rowptr`/`colval` are reused outright, with no
# conversion and no separate device-to-host transfer. Only `nzval` is a new allocation. It
# starts at all zeros; `_zero_stored!` (below) resets it the same way before every
# `assemble!`, and `A.nzVal` on the device side is not touched until
# `_flush_device_scatter!` copies `nzval` across in one bulk `copyto!`.
#
# `visit_bilinear_stencil`'s own sinks (`ReplaySink` and its kin) write
# `_scatter_storage(A)`, which for a device matrix is `A.mirror.nzval`, the same vector. A
# `GpuPolicy` backend's assembly runs on the threaded path (see `_coerce_serial_to_threaded`
# below). Its recording fill searches the mirror once per matrix
# (`_coordinates_to_positions!`), and every later fill replays those mirror positions through
# the same band-coloured sweep, writing `_scatter_add!` only.
#
# `A.mirror` is read straight off the matrix and never resolved from a cache keyed on `A`.
# A keyed lookup inside the hot scatter loop can be rebuilt mid-sweep while another thread
# still reads it, which silently drops the entries already scattered into the discarded
# instance. Holding the mirror as a field of `A` leaves nothing to rebuild or key on.
"""
    _DeviceSparseMirror{Tv, Ti}(rowptr::Vector{Ti}, colval::Vector{Ti}, nzval::Vector{Tv})

The host staging area behind a device sparse matrix's own `mirror` field.

`rowptr`/`colval` are host copies of the matrix's CSR structure, carried in the matrix's own
index type `Ti` rather than widened to `Int`: on a device where the index and value arrays
share physical memory with the host (Apple Silicon's unified DRAM), a mirror hardcoded to
`Int` costs more host memory than the device arrays it mirrors the moment `Ti` is narrower
than `Int` (`Int32`, say -- half the footprint per index). `nzval` is what every scatter into
that matrix actually accumulates into -- the device array itself is left untouched until
[`_flush_device_scatter!`](@ref) copies `nzval` across in one bulk `copyto!`. Any device
sparse matrix type that wants to plug into assembly carries exactly this shape in a field
named `mirror`: [`_scatter_position`](@ref)/[`_scatter_add!`](@ref) below duck-type it off
`A.mirror` directly, so no file under `src/` needs to name the concrete matrix type
(`BrambleMetalExt.MetalSparseMatrixCSR` today). See `docs/notes/internals/gpu.md`.
"""
struct _DeviceSparseMirror{Tv, Ti}
    rowptr::Vector{Ti}
    colval::Vector{Ti}
    nzval::Vector{Tv}
end

"""
    _flush_device_scatter!(A::AbstractMatrix) -> Nothing

Copy `A`'s own host-staged mirror (`A.mirror.nzval`) back to its device storage in one bulk
`copyto!`, and block until that copy has actually landed.

A no-op for a host matrix. `bilinear_execution.jl` calls this exactly once, after its
band-coloured sweep returns.

One `copyto!` of the whole array per assembly, not one per entry (the first version
scattered each entry straight to `A.nzVal` piecemeal; correct, but hundreds of thousands of
4-byte device transfers on a real matrix).

The `copyto!` alone was not enough either: a device write queues
asynchronously exactly like a `@kernel` launch does, and every kernel launch in this
milestone is followed by a `synchronize` -- this one was not, so `assemble`/`assemble!` could
return before the copy had actually landed, and a caller reading `A` right after got
whatever was there so far. [`ka_synchronize`](@ref) is the fix, following that same
kernel-launch idiom for a caller that has a device array but no kernel of its own.
"""
@inline _flush_device_scatter!(A::AbstractMatrix) = _flush_device_scatter!(locality(typeof(A)), A)
@inline _flush_device_scatter!(::HostLocality, A::AbstractMatrix) = nothing
@inline function _flush_device_scatter!(::DeviceLocality, A::AbstractMatrix)
    copyto!(A.nzVal, A.mirror.nzval)
    ka_synchronize(A.nzVal)
    return nothing
end

# The CSR mirror image of the `SparseMatrixCSC` search above: `row` picks the slice of
# `colVal` (sorted ascending within it, `BrambleMetalExt.metal_sparse_csr`'s own invariant,
# built from `SparseMatrixCSC(transpose(A))`) and the search is for `col` inside it.
#
# `mirror` is duck-typed, not `::_DeviceSparseMirror`: it is read straight off `A.mirror` by
# the `::DeviceLocality` method below, and nothing here needs it to be the concrete type this
# file happens to define, only to carry `rowptr`/`colval`/`nzval` fields of that shape.
#
# `row`/`col` arrive as `Int` (every grid index in this file is), but `rowptr`/`colval` carry
# the mirror's own `Ti` (gpena/Bramble.jl#313) -- `col` is converted to `Ti` once, outside
# both loops, so every comparison and increment inside them stays `Ti`-to-`Ti`. Widening back
# to `Int` on every iteration (`idx += 1` where `idx::Ti` promotes to `Int` the moment the
# literal `1` is `Int`) would make `idx`/`lo`/`hi`/`mid` a `Union{Ti,Int}` across iterations --
# the exact kind of type instability this file's zero-allocation design (gpena/Bramble.jl#50)
# does not tolerate. `one(Ti)` and `Ti(32)` keep every intermediate concretely `Ti`; the
# position returned is `Ti` on a hit and `zero(Ti)` (not a bare `0`) on a miss, for the same
# reason.
@inline function _scatter_position_mirror(mirror, row::Int, col::Int)
    rowptr = mirror.rowptr
    colval = mirror.colval
    Ti = eltype(colval)
    col_ti = Ti(col)
    p1 = rowptr[row]
    p2 = rowptr[row + 1] - one(Ti)

    if (p2 - p1) < Ti(32)
        idx = p1
        @inbounds while idx <= p2
            colval[idx] == col_ti && return idx
            idx += one(Ti)
        end
    else
        lo = p1
        hi = p2
        @inbounds while lo <= hi
            mid = (lo + hi) >>> 1
            mid_col = colval[mid]
            if mid_col < col_ti
                lo = mid + one(Ti)
            elseif mid_col > col_ti
                hi = mid - one(Ti)
            else
                return mid
            end
        end
    end
    return zero(Ti)
end

@inline _scatter_position(::DeviceLocality, A::AbstractMatrix, row::Int, col::Int) = _scatter_position_mirror(
    A.mirror, row, col)

# Accumulates into the host mirror only -- never a device scalar read or write: `+=` would
# need the former, and `A.nzVal` is left untouched until `_flush_device_scatter!` copies the
# whole mirror across once, after the sweep that calls this returns. The device array is
# stale for the duration of that sweep, but nothing reads it before then: the pattern this
# file guarantees ("every scattered entry is in the pattern") says where an entry lands, not
# when `A` itself becomes readable, and `bilinear_execution.jl` never hands `A` back to a
# caller mid-sweep.
#
# Takes the mirror directly, duck-typed like `_scatter_position_mirror` just above. `pos` is
# `::Integer`, not `::Int`: [`_scatter_position_mirror`](@ref) answers in the mirror's own
# `Ti`, and `Vector` indexing accepts any `Integer` regardless.
@inline function _scatter_add_mirror!(mirror, pos::Integer, val)
    @inbounds mirror.nzval[pos] += val
    return nothing
end

@inline _scatter_add!(::DeviceLocality, A::AbstractMatrix, pos::Integer, val) = _scatter_add_mirror!(A.mirror, pos, val)
@inline _scatter_storage(::DeviceLocality, A::AbstractMatrix) = A.mirror.nzval

# The other half of `_zero_stored!`'s matrix-type seam (`bilinear.jl`): any
# `AbstractSparseMatrix` that is not the concrete `SparseMatrixCSC` above zeros its stored
# values, generically. That includes a device CSR, since `MetalSparseMatrixCSR <: ... <:
# AbstractSparseMatrix` through `GPUArrays.AbstractGPUSparseArray`. The plain
# `AbstractMatrix` fallback in `bilinear.jl` would reach `fill!(A, ...)`, which tries
# `setindex!` at every `(i, j)`, including positions no sparse format stores at all. That is
# wrong for any sparse matrix, not only a device one, so this needs its own method.
#
# A device matrix needs a `DeviceLocality` split: `nonzeros(A)` resolves to `A.nzVal`, and
# `fill!` on an `MtlVector` is an asynchronous device kernel, a second, unordered writer
# racing `_flush_device_scatter!`'s `copyto!` at the end of the same assembly. Nothing
# orders "queue the zeroing kernel" against "sweep the host mirror, then blit it over
# `A.nzVal`", so the zero-fill could land *after* the flush and silently wipe entries the
# sweep had just written correctly. `ka_synchronize` after the flush does not help: the
# corruption is already committed to `A.nzVal` before anything reads it.
#
# So the assembly has one writer, not two ordered ones: `_flush_device_scatter!`
# unconditionally overwrites every stored entry of `A.nzVal` from `mirror.nzval`, which
# makes zeroing the device array redundant. Zeroing the *mirror* (host memory, no device
# kernel, no timing to get wrong) is what the sweep reads and writes, so that alone is
# correct and costs no device kernel per assembly. `_scatter_add!` accumulates into it with
# `+=`, so without this reset a second `assemble!` on the same `A` would double the first
# assembly's contribution at every entry the new one also touches.
@inline _zero_stored!(A::SparseArrays.AbstractSparseMatrix) = _zero_stored!(locality(typeof(A)), A)
@inline function _zero_stored!(::HostLocality, A::SparseArrays.AbstractSparseMatrix)
    fill!(nonzeros(A), zero(eltype(A)))
    return A
end
@inline function _zero_stored!(::DeviceLocality, A::SparseArrays.AbstractSparseMatrix)
    ka_synchronize(nonzeros(A))
    fill!(A.mirror.nzval, zero(eltype(A.mirror.nzval)))
    return A
end

# `_effective_parallel_policy` (`linear_algebra.jl`) coerces `CpuSerial` to `CpuThreaded` so
# a forced-threaded sweep always threads; it has no answer for a `GpuPolicy` backend, which
# reaches it because `_assemble_bilinear!` (`bilinear.jl`) sends anything that is not
# `CpuSerial` down the same forced-parallel path. The band-coloured sweep itself is already
# matrix-type generic: it reaches storage only through `_scatter_position`/`_scatter_add!`
# above, and launches through `_sweep_bands!`/`_sweep_points!` (`bilinear_execution.jl`),
# whose `CpuThreaded` methods hand the point functor to the `Threads.@threads` runners
# (`CpuPolyester` alone spreads it into `_sweep_band_colour!`/`_sweep_bilinear_colour!`).
# So a `GpuPolicy` backend, coerced to `CpuThreaded`, runs the exact same sweep as any CPU
# one: coloring already keeps two concurrently-swept points from writing the same row,
# which is the only safety property either side of this seam needs.
@inline _coerce_serial_to_threaded(::GpuPolicy) = CpuThreaded()

