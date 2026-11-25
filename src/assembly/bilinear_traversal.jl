# bilinear_traversal.jl: one shared walk over a term's local stencils
# (`visit_bilinear_stencil`), and the sinks that plug into it (`_CoordSink`,
# `ReplaySink`). Kept as a single file deliberately: the walk and its sinks are a tightly
# coupled design for guaranteeing allocation-free inner loops (gpena/Bramble.jl#50), and
# splitting them further would scatter that coupling across files without a readability
# gain (gpena/Bramble.jl#116).

# --- Utility helpers -------------------------------------------------------------- #

"""
    _scatter_position(A::AbstractMatrix, row::Int, col::Int) -> Int

Where entry `(row, col)` lives in `A`'s own storage, or `0` for a matrix type that can
answer "not stored" (a CSC or CSR search, host or mirror, does; the dense fallback
always answers a valid position).

The seam a new backend's matrix type implements to plug into assembly
(gpena/Bramble.jl#12): `DiagonalReplaySink`, the positions search of the
coordinate walk (`_coordinates_to_positions!`) and [`add_to_sparse!`](@ref) reduce to this and [`_scatter_add!`](@ref) once the raw `nzval`/
linear-index field access each used to do directly is factored out here. `ReplaySink` and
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
# A Bramble-owned device CSR (`BrambleMetalExt.MetalSparseMatrixCSR` today, a future
# `CuSparseMatrixCSR`/etc. tomorrow) is not a `SparseMatrixCSC`, so unmodified it fell into
# the generic `AbstractMatrix` fallbacks above, which scalar-index the backing array and
# throw `Scalar indexing is disallowed` the moment `assemble!`/`assemble_parallel!` reach it.
#
# This file has no dependency on Metal (or on `GPUArrays`), so it cannot name
# `MetalSparseMatrixCSR` and dispatch on it directly -- exactly the reason every new device
# method in this milestone keys on `::DeviceLocality` (derived from storage,
# `Bramble.locality`), never on a concrete backend type. What *is* named here is a field
# layout, not a type: a device sparse matrix that wants to plug into assembly carries a field
# named `mirror`, of type [`_DeviceSparseMirror`](@ref) (below), holding the host staging
# copies the search and the scatter need. `docs/notes/internals/gpu.md` states this contract
# for a reader without this file open.
#
# The mirror is built once, when the matrix itself is (`BrambleMetalExt.metal_sparse_csr`).
# The host CSR arrays it needs are already ordinary `Vector{Ti}`s at that point, on their way
# to being uploaded with `mtl(...)`, so `rowptr`/`colval` are reused outright, with no
# conversion and no separate device-to-host transfer. Only `nzval` is a new allocation. It
# starts at all zeros; `_zero_stored!` (below) resets it the same way before every later
# `assemble!`, and `A.nzVal` on the device side is never touched until
# `_flush_device_scatter!` copies `nzval` across in one bulk `copyto!`.
#
# `visit_bilinear_stencil`'s own sinks (`ReplaySink` and its kin) write
# `_scatter_storage(A)`, which for a device matrix is `A.mirror.nzval`, the same vector. A
# `GpuPolicy` backend's assembly is forced into the threaded path (see
# `_coerce_serial_to_threaded` below). Its recording fill searches the mirror once per matrix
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
# `AbstractSparseMatrix` that is not the concrete `SparseMatrixCSC` above -- a device CSR
# included, since `MetalSparseMatrixCSR <: ... <: AbstractSparseMatrix` through
# `GPUArrays.AbstractGPUSparseArray` -- zeros its stored values, generically. The plain
# `AbstractMatrix` fallback in `bilinear.jl` would otherwise reach `fill!(A, ...)`, which
# tries `setindex!` at every `(i, j)` including positions no sparse format stores at all --
# wrong for any sparse matrix, not only a device one, and the reason this needs to be its own
# method.
#
# This DOES need a `DeviceLocality` split, unlike the first two attempts at the device
# scatter assumed: `nonzeros(A)` resolves to `A.nzVal` on a device matrix, and `fill!` on an
# `MtlVector` is an asynchronous device kernel -- a second, unordered writer racing
# `_flush_device_scatter!`'s `copyto!` at the end of the same assembly. Nothing orders
# "queue the zeroing kernel" against "sweep the host mirror, then blit it over `A.nzVal`",
# so the zero-fill could land *after* the flush and silently wipe entries the sweep had just
# written correctly -- reproduced at `n = 1025` (2-3 wrong matrices per 40, worst element
# error `2048.0`, matching `2/h` at `h = 1/1024`), invisible at small `n` only because the
# fill kernel happens to finish before the host-side sweep does. `ka_synchronize` after the
# flush does not touch this: the corruption is already committed to `A.nzVal` before
# anything reads it, so no amount of synchronising a *read* afterwards helps.
#
# The fix removes the second writer instead of ordering the two: `_flush_device_scatter!`
# unconditionally overwrites every stored entry of `A.nzVal` from `mirror.nzval`, so zeroing
# the device array first is redundant work as well as the race's other half. Zeroing the
# *mirror* -- host memory, no device kernel, no timing to get wrong -- is what the sweep
# actually reads and writes, so that alone is both correct and one fewer device kernel per
# assembly. `_scatter_add!` accumulates into it with `+=`, so a second `assemble!` on the
# same `A` would double the first assembly's contribution at every entry the new one also
# touches, without this reset.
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
# matrix-type generic (`_sweep_bilinear_colour!`/`_sweep_band_colour!`, `bilinear_execution.jl`
# -- both dispatch on `CpuThreaded`/`CpuPolyester` and reach storage only through
# `_scatter_position`/`_scatter_add!` above), so a `GpuPolicy` backend can run the exact same
# `Threads.@threads` sweep as any CPU one: coloring already keeps two concurrently-swept
# points from writing the same row, which is the only safety property either side of this
# seam needs.
@inline _coerce_serial_to_threaded(::GpuPolicy) = CpuThreaded()

"""
    add_to_sparse!(A::AbstractMatrix, row::Int, col::Int, val::Number, term) -> Nothing

Add `val` to `A[row, col]`, which the preallocated sparsity pattern is required to contain.

# Throws
- `ArgumentError`: `(row, col)` is not a stored entry of `A`.

This used to return quietly on a missing entry, which let a matrix whose pattern cannot hold
the form assemble to a plausible wrong answer instead of failing. That is how a term naming
both components of a composite space once vanished without a word: the pattern held the
diagonal blocks only, so every off-diagonal contribution was discarded. The regression test
for that is `test/form/bilinear.jl`, "Composite blocks".

`term` is carried only to name the offending node in the message, and read only on the
branch that throws.

Dispatches through [`_scatter_position`](@ref)/[`_scatter_add!`](@ref) on `A`'s own
locality: a host matrix searches/writes `A` directly, a device one searches/writes
`A.mirror` (gpena/Bramble.jl#313) -- either way this function itself carries no
device-specific branch or parameter.

See also: [`allocate_system_matrix`](@ref), whose positions search raises the same way on
the serial path.
"""
@inline function add_to_sparse!(
        A::AbstractMatrix, row::Int, col::Int, val::Number, term)
    pos = _scatter_position(A, row, col)
    pos == 0 && _throw_missing_pattern_entry(term)
    _scatter_add!(A, pos, val)
    return nothing
end

# Whether an earlier entry already named the same pair of offsets. `entries` is anything
# whose `k`-th element starts with `(off_u, off_v)`. The callers are the two pattern
# builders in jacobian_pattern.jl, which pass the raw stencil and never read a weight;
# `entry_offsets(stencil)` (ast/common.jl), which keeps offsets and weights in separate
# containers for Enzyme's sake, is the other accepted shape.
@inline function _offsets_seen_before(entries, k::Int, off_u, off_v)
    @inbounds for l in 1:(k - 1)
        entries[l][1] == off_u && entries[l][2] == off_v && return true
    end
    return false
end

"""
    _trial_column(lin_indices, I::CartesianIndex, off_u) -> Int

Which column of the trial block a stencil entry's trial slot names, or `0` for none.

An ordinary offset is bounds-checked against the grid and answers `0` on a boundary, so the
entry is dropped. An interpolation entry carries an [`AbsoluteColumn`](@ref) instead, naming
a source column outright, because the trial degrees of freedom it reaches live on a
different mesh and which ones depends on where the point falls.

See also: [`_entry_target`](@ref).
"""
Base.@propagate_inbounds function _trial_column(lin_indices, I::CartesianIndex, off_u)
    Iu = I + CartesianIndex(off_u)
    return checkbounds(Bool, lin_indices, Iu) ? lin_indices[Iu] : 0
end

@inline _trial_column(lin_indices, I::CartesianIndex, off_u::AbsoluteColumn) = off_u.col

"""
    _trial_inbounds(lin_indices, I::CartesianIndex, off_u) -> Bool

Whether `off_u`'s trial index survives, without computing the linear index
[`_trial_column`](@ref) would return -- for sinks that only need to know whether the entry
lands, not where ([`_sink_needs_coordinates`](@ref)). An [`AbsoluteColumn`](@ref) always
survives, matching `_trial_column`: it names a source column directly and is never `0`.
"""
Base.@propagate_inbounds function _trial_inbounds(lin_indices, I::CartesianIndex, off_u)
    Iu = I + CartesianIndex(off_u)
    return checkbounds(Bool, lin_indices, Iu)
end
@inline _trial_inbounds(lin_indices, I::CartesianIndex, off_u::AbsoluteColumn) = true

"""
    _test_row(lin_indices, I::CartesianIndex, off_v) -> Int

Which row of the test block a stencil entry's test slot names, or `0` for none.

The mirror of [`_trial_column`](@ref). An ordinary offset is bounds-checked against the grid
and answers `0` outside it; a test-side interpolation carries an [`AbsoluteRow`](@ref)
instead, naming a row of the other mesh outright (gpena/Bramble.jl#263).
"""
Base.@propagate_inbounds function _test_row(lin_indices, I::CartesianIndex, off_v)
    Iv = I + CartesianIndex(off_v)
    return checkbounds(Bool, lin_indices, Iv) ? lin_indices[Iv] : 0
end

@inline _test_row(lin_indices, I::CartesianIndex, off_v::AbsoluteRow) = off_v.row

"""
    _test_inbounds(lin_indices, I::CartesianIndex, off_v) -> Bool

Whether `off_v`'s test index survives, without computing the row [`_test_row`](@ref) would
return. An [`AbsoluteRow`](@ref) always survives, matching `_test_row`.
"""
Base.@propagate_inbounds function _test_inbounds(lin_indices, I::CartesianIndex, off_v)
    return checkbounds(Bool, lin_indices, I + CartesianIndex(off_v))
end
@inline _test_inbounds(lin_indices, I::CartesianIndex, off_v::AbsoluteRow) = true

"""
    _test_row_unguarded(lin_indices, I::CartesianIndex, off_v) -> Int

[`_test_row`](@ref), without the bounds check: the interior-core counterpart, matching
[`_trial_column_unguarded`](@ref).
"""
Base.@propagate_inbounds _test_row_unguarded(lin_indices, I::CartesianIndex, off_v) = lin_indices[I + CartesianIndex(off_v)]
@inline _test_row_unguarded(lin_indices, I::CartesianIndex, off_v::AbsoluteRow) = off_v.row

"""
    _trial_column_unguarded(lin_indices, I::CartesianIndex, off_u) -> Int

[`_trial_column`](@ref), without the bounds check.

Only called from the interior core of [`visit_bilinear_stencil`](@ref), where
[`_stencil_margin`](@ref) has already guaranteed `I + CartesianIndex(off_u)` lands inside
`lin_indices` for every entry the term's stencil can produce. An `AbsoluteColumn` names a
source column outright either way, matching `_trial_column`.
"""
Base.@propagate_inbounds _trial_column_unguarded(lin_indices, I::CartesianIndex, off_u) = lin_indices[I + CartesianIndex(off_u)]
@inline _trial_column_unguarded(lin_indices, I::CartesianIndex, off_u::AbsoluteColumn) = off_u.col

# --- one traversal, pluggable sinks (gpena/Bramble.jl#50) -------------------------- #

#=
Five sweeps used to re-derive this same walk: `mesh` -> `markers` -> `LinearIndices`, loop
the grid, evaluate `local_stencil`, decide each entry's (row, col), guard it, act. Two of
them recorded the sparsity pattern and three wrote values into it, and the property that
matters -- *every (row, col) the scatter touches is present in the pattern* -- held only
because two independently written traversals agreed.

The walk is now written once. A sink says what to do per entry; repeated offsets within
one point's stencil are all delivered, because value sinks must accumulate them.

Every rule that used to live in five places lives here: which entries are dropped
(out-of-range rows, and `_trial_column` answering 0), that `off_u` may be an
`AbsoluteColumn` while `off_v` never is, and that the fifth argument to `local_stencil` is
the *leaf's* linear index -- the wrong leaf reads the wrong `SourceVector`, silently.
=#

"""
    _sink_needs_coordinates(sink) -> Bool

Whether `sink` reads the `(row, col)` an entry computes, rather than discarding it.

The default is `true`. [`ReplaySink`](@ref) answers `false`: its [`_sink_entry!`](@ref)
ignores `row` and `col` entirely, since the `nzval` position is already recorded in
`sink.positions`. `false` lets [`_step_entry!`](@ref) skip the linear-index lookups and
offset additions that would only be discarded, while still running the bounds checks that
decide whether the entry survives at all -- dropped entries must match the record pass
exactly, or `slot` drifts out of step with `positions`.

See also: [`_step_entry!`](@ref), [`_trial_inbounds`](@ref).
"""
@inline _sink_needs_coordinates(::Any) = true

"""
    _sink_point!(sink, lin_idx::Int, I::CartesianIndex) -> Int

Announce grid point `lin_idx` (at cartesian index `I`) to `sink`, and answer the base slot
for its entries.

The default answers `0`. `_CoordSink` uses the call to open that point's slice of the
position list; [`ReplaySink`](@ref) answers the start of that slice, which the traversal
then adds the entry ordinal to. Addressing each point from its own base is what lets a
replay stay correct regardless of the order grid points are visited in, without any sink
having to carry a mutable cursor. `I` is passed alongside `lin_idx` for
[`DiagonalReplaySink`](@ref), which addresses a point by its rank in `LinearIndices(interior)`
rather than by `lin_idx` -- every other sink ignores it.

See also: [`visit_bilinear_stencil`](@ref), [`_sink_entry!`](@ref).
"""
@inline _sink_point!(::Any, ::Int, ::CartesianIndex) = 0

"""
    _entry_target(lin_indices, I::CartesianIndex, off_u, off_v,
                  row_offset::Int, col_offset::Int) -> Tuple{Int,Int}

The matrix position a stencil entry writes to, or `(0, 0)` when it writes nowhere.

The row comes from the test offset `off_v` and is dropped when it leaves the grid. The
column comes from [`_trial_column`](@ref), which answers `0` for a trial offset outside the
grid and reads an [`AbsoluteColumn`](@ref) directly, since an interpolation entry names its
source column rather than an offset from `I`. Both are then shifted into the block by
`row_offset` and `col_offset`.

`(0, 0)` is a sentinel rather than `nothing` so the return type stays concrete. This is
the reference form the tests pin; it is not on the hot path, where `_step_entry!` fuses it.

# Returns
- `Tuple{Int,Int}`: The `(row, col)` to write, or `(0, 0)` to skip the entry.
"""
Base.@propagate_inbounds function _entry_target(
        lin_indices, I::CartesianIndex, off_u, off_v, row_offset::Int, col_offset::Int
)
    row = _test_row(lin_indices, I, off_v)
    row == 0 && return (0, 0)
    col = _trial_column(lin_indices, I, off_u)
    col == 0 && return (0, 0)
    return (row + row_offset, col + col_offset)
end

"""
    _step_entry!(sink, lin_indices, I, off_u, off_v, weight, row_offset::Int, col_offset::Int, slot::Int) -> Bool

One entry: guard it, and hand it to the sink if it lands inside. Answers whether it did, so
the caller can advance the slot.

Fused rather than "compute the target, then act on it" ([`_entry_target`](@ref), which the
tests use) because returning a `(row, col)` sentinel tuple has to
be merged from three return points: measured against the hand-written loop it cost 5 extra
phi nodes, 4 integer adds and 3 comparisons per entry, with identical loads, stores and calls.
"""
Base.@propagate_inbounds function _step_entry!(
        sink::SINK,
        lin_indices,
        I,
        off_u,
        off_v,
        weight,
        row_offset::Int,
        col_offset::Int,
        slot::Int
) where {SINK}
    if _sink_needs_coordinates(sink)
        row = _test_row(lin_indices, I, off_v)
        row == 0 && return false
        col = _trial_column(lin_indices, I, off_u)
        col == 0 && return false
        _sink_entry!(sink, row + row_offset, col + col_offset, weight, slot)
    else
        _test_inbounds(lin_indices, I, off_v) || return false
        _trial_inbounds(lin_indices, I, off_u) || return false
        _sink_entry!(sink, 0, 0, weight, slot)
    end
    return true
end

"""
    _step_entry_unguarded!(sink, lin_indices, I, off_u, off_v, weight, row_offset::Int, col_offset::Int, slot::Int) -> Nothing

[`_step_entry!`](@ref), without the guard: the interior-core counterpart, called only where
[`_stencil_margin`](@ref) already guarantees every offset lands inside the grid. Always
accepts its entry, so it has nothing to answer back and the caller advances `slot`
unconditionally rather than being told to.
"""
Base.@propagate_inbounds function _step_entry_unguarded!(
        sink::SINK,
        lin_indices,
        I,
        off_u,
        off_v,
        weight,
        row_offset::Int,
        col_offset::Int,
        slot::Int
) where {SINK}
    if _sink_needs_coordinates(sink)
        row = _test_row_unguarded(lin_indices, I, off_v)
        col = _trial_column_unguarded(lin_indices, I, off_u)
        _sink_entry!(sink, row + row_offset, col + col_offset, weight, slot)
    else
        _sink_entry!(sink, 0, 0, weight, slot)
    end
    return nothing
end

# One point's entries.
#
# The offsets and the weights are read from two separate containers ([`entry_offsets`](@ref)
# /[`entry_weights`](@ref), ast/common.jl) rather than from the stencil's own mixed
# `Int`/`Float64` tuples. That is what lets `Enzyme` differentiate assembly with respect to
# an operator's own coefficient (gpena/Bramble.jl#249): this function reads both halves of
# every entry and is inlined into `_visit_guarded_region!` rather than into whatever closure
# is being differentiated, which is exactly the combination Enzyme's type analysis cannot
# handle on the entries as they come out of `local_stencil`.
#
# Both loops now index by `k`, where the value-sink branch used to iterate the stencil tuple
# directly: indexing a *heterogeneous* tuple by a loop variable cost 8% on the stiffness
# replay and 17% on the mass one (measured, gpena/Bramble.jl#50), because it defeats the
# unrolling direct iteration gets. `entry_offsets`/`entry_weights` are homogeneous, which is
# what makes indexing them affordable -- re-measured on the same replay benchmarks, not
# assumed.
Base.@propagate_inbounds function _visit_entries(
        sink::SINK, stencil, lin_indices, I, row_offset::Int, col_offset::Int, slot::Int
) where {SINK}
    offs = entry_offsets(stencil)
    wts = _padded_all(entry_weights(stencil))
    for k in eachindex(wts)
        w = wts[k]
        _present(w) || continue
        off_u, off_v = offs[k]
        _step_entry!(
            sink, lin_indices, I, off_u, off_v, _value(w), row_offset, col_offset, slot
        ) && (slot += 1)
    end
    return nothing
end

# The interior-core counterpart of `_visit_entries`: every entry survives, so `slot`
# advances unconditionally instead of on `_step_entry_unguarded!`'s answer -- it has none to
# give. Kept as its own loop rather than branching inside `_visit_entries` per entry, which
# would reintroduce exactly the per-entry branch peeling exists to remove.
Base.@propagate_inbounds function _visit_entries_unguarded(
        sink::SINK, stencil, lin_indices, I, row_offset::Int, col_offset::Int, slot::Int
) where {SINK}
    offs = entry_offsets(stencil)
    wts = _padded_all(entry_weights(stencil))
    for k in eachindex(wts)
        w = wts[k]
        _present(w) || continue
        off_u, off_v = offs[k]
        _step_entry_unguarded!(
            sink, lin_indices, I, off_u, off_v, _value(w), row_offset, col_offset, slot
        )
        slot += 1
    end
    return nothing
end

# --- products walked factor by factor (gpena/Bramble.jl#765) ----------------------- #
#
# A product's stencil is the outer product of its two factor stencils. `local_stencil`
# (operators/inner.jl) builds every `(off_u, off_v, l * r * vol)` entry into one tuple, which
# `_visit_entries` then splits into offsets and weights and walks by index. For two factors
# of 8 entries (the 3D `inner₊(divₘₕ(u), divₘₕ(v))` blocks) that tuple has 64 entries, built
# and stored at every grid point before one of them is added. Walking the two factors in a
# double loop forms each entry where it is added and stores nothing. The entries are the
# same, in the same order (left-major, as `multiply_stencils_bilinear` lays them out), with
# the same arithmetic, `(l * r) * vol` and then each scale above the product, innermost
# first, as `scale_stencil` applies them. A symmetric product (`_same_operator_shape` with
# `_SameStencil()`) evaluates its one factor once, as `multiply_stencils_bilinear_symmetric`
# does, and its mirrored entry `r * l` is `l * r` bit for bit, since floating-point
# multiplication commutes. So the matrix is unchanged, bit for bit. Warm `assemble!` of the
# 3D elasticity form on 31x30x29 points, one thread: 1674 ns per unknown with the product
# stencil, 839 factored; 46x45x44 points: 1736 and 920 (#765).
#
# Taken by the recording and the value replays only (`_factored_walk`): the coordinate walk
# and the replays must enumerate one unit's entries identically, and they do either way, but
# a walk that compiles one path for both compiles the product stencil for neither.
# `matrix_free_operator`'s sinks keep the stencil walk, so the two stay independent checks
# of each other. Off for a term that may restrict (a restriction's stencil length varies by
# point) and an interpolating term (absolute rows or columns): each keeps the stencil walk
# unchanged. On a ghost space each product makes the absent-read check its stencil method
# makes (`_check_product_reads`, `stencil_eval.jl`), at the same points and before the same
# reads, so a refused read throws on either walk (#876).

# Whether `T` is products of factor stencils under constant or pointwise scales and sums,
# which `_factored_point!` walks: decided from the type alone, one compiled instance.
Base.@nospecializeinfer Base.@assume_effects :foldable function _factored_type(
        @nospecialize(T))
    T isa DataType || return false
    T <: BilinearProduct && return true
    T <: _Scale &&
        return _factored_type(fieldtype(T, :inner_op))
    T <: OperatorAdd &&
        return _factored_type(fieldtype(T, :left_op)) && _factored_type(fieldtype(T, :right_op))
    return false
end

# Whether `T` holds no interpolation, which would name rows or columns absolutely.
Base.@nospecializeinfer Base.@assume_effects :foldable function _interp_free_type(
        @nospecialize(T))
    T isa DataType || return false
    T <: InterpolationNode && return false
    for F in fieldtypes(T)
        F <: LazyOp && !_interp_free_type(F) && return false
    end
    return true
end

# Whether a walk with a sink of type `S` over a term of type `T` skips the absent-read check
# (#876). The check at a point reads the term's scales and the space's weights; the
# recording walk (`_CoordSink`) makes it at every point, and the replays of the same form
# (`cache.ast === ast`, the markers unchanged or it re-records) read the same weights'
# zeros: the padded indices are fixed, and moving a mesh's points stales the weights. So a
# value replay of a term whose every scale is a Base number (`_constant_scales`), fixed
# since the recording, would make the same checks and pass them all. Any other scale (a
# `Ref`, a grid function, a `Real` reading memory of its own) is checked on every walk.
Base.@nospecializeinfer Base.@assume_effects :foldable function _replays_unchecked(
        @nospecialize(S), @nospecialize(T))
    return S <: Union{ReplaySink, _PairReplaySink} && _constant_scales(T)
end

# The scale types whose value cannot change once recorded: Base's own numbers, not a
# subtype a user can define (an `isbits` `Real` may still read a global or a pointer), and
# of the irrationals only `Base.MathConstants`' five, as `Irrational` takes any symbol.
const _ConstantReal = Union{Bool, Int8, Int16, Int32, Int64, Int128, UInt8, UInt16, UInt32,
    UInt64, UInt128, Float16, Float32, Float64}
const _ConstantNumber = Union{_ConstantReal, Rational{<:_ConstantReal},
    Complex{<:_ConstantReal}, Complex{<:Rational{<:_ConstantReal}}, Irrational{:π},
    Irrational{:ℯ}, Irrational{:γ}, Irrational{:φ}, Irrational{:catalan}}

# Whether every scale in a term of type `T` is a `_ConstantNumber`, walking its operator
# fields and tuples of them; a grid-function scale, or a field of abstract type, is not.
Base.@nospecializeinfer Base.@assume_effects :foldable function _constant_scales(
        @nospecialize(T))
    T isa DataType || return false
    T <: GridFunctionScale && return false
    T <: OperatorScale && !(fieldtype(T, :scalar) <: _ConstantNumber) && return false
    for F in fieldtypes(T)
        (F <: LazyOp || F <: Tuple) && !_constant_scales(F) && return false
    end
    return true
end

# Whether a walk with a sink of type `S` over a term of type `T` on a leaf of type `P` is
# factored. Types, not values, and one compiled instance for every walk: each answer folds
# where the walk is compiled.
Base.@nospecializeinfer Base.@assume_effects :foldable function _factored_walk(
        @nospecialize(S), @nospecialize(T), @nospecialize(P))
    S <: Union{_CoordSink, ReplaySink, _PairReplaySink} || return false
    isconcretetype(P) || return false
    return !_may_restrict(T) && _factored_type(T) && _interp_free_type(T)
end

# The products of a factored term of type `T`, read at generation time: each as the
# expression reaching it from `path` and the expressions reaching the scales above it,
# innermost first, a sum's summands left to right as `_summands` flattens them.
function _factored_products!(acc::Vector{Any}, @nospecialize(T), path, scales::Vector{Any})
    if T <: _Scale
        _factored_products!(
            acc, fieldtype(T, :inner_op), :($path.inner_op), Any[path, scales...])
    elseif T <: OperatorAdd
        _factored_products!(acc, fieldtype(T, :left_op), :($path.left_op), scales)
        _factored_products!(acc, fieldtype(T, :right_op), :($path.right_op), scales)
    else
        push!(acc, (path, scales))
    end
    return acc
end

# One point's entries of a factored term from base slot `slot`, answering the next slot:
# each product in turn, under the values its scales take at the point. Generated, so a term
# is one compiled body whatever its depth: a method recursing down the tree would meet
# itself at a deeper type at every scale, which inference widens.
#
# Each product first makes its absent-read check (`_check_product_reads`, a no-op off a
# ghost space), except in a value replay of a term of constant scales
# (`_replays_unchecked`).
@generated function _factored_point!(
        sink, term, sp, I, markers, lin_indices, lin_idx::Int, row_offset::Int,
        col_offset::Int, slot::Int, g::Val
)
    body = Expr(:block, Expr(:meta, :inline), Expr(:meta, :propagate_inbounds))
    # Decided in the body, where it folds: the generator may run before the sinks exist.
    push!(body.args, :(check = !_replays_unchecked(typeof(sink), typeof(term))))
    for (p, scales) in _factored_products!(Any[], term, :term, Any[])
        push!(body.args, :(check && _check_product_reads($p, sp, I, lin_idx)))
        values = Expr(:tuple, (:(_scale_value($sc, lin_idx)) for sc in scales)...)
        push!(body.args,
            :(slot = _factored_product!(sink, $p, $values, sp, I, markers, lin_indices,
                lin_idx, row_offset, col_offset, slot, g)))
    end
    push!(body.args, :(return slot))
    return body
end

Base.@propagate_inbounds function _factored_product!(
        sink, op::BilinearProduct{D, InnerType}, scales::Tuple, sp, I, markers,
        lin_indices, lin_idx::Int, row_offset::Int, col_offset::Int, slot::Int, g::Val
) where {D, InnerType}
    vol = compute_weight(op.inner, sp, I, lin_idx)
    left = local_stencil(op.left_op, sp, I, markers, lin_idx)
    if _same_operator_shape(op.left_op, op.right_op, _SameStencil())
        _loops_symmetric(left) && return _product_entries(
            sink, left, left, vol, scales, lin_indices, I, row_offset, col_offset, slot, g)
        return _stencil_entries(sink, multiply_stencils_bilinear_symmetric(left, vol),
            scales, lin_indices, I, row_offset, col_offset, slot, g)
    end
    right = local_stencil(op.right_op, sp, I, markers, lin_idx)
    _uniform_weights(left) && _uniform_weights(right) &&
        return _product_entries(
            sink, left, right, vol, scales, lin_indices, I, row_offset, col_offset, slot, g)
    return _stencil_entries(sink, multiply_stencils_bilinear(left, right, vol), scales,
        lin_indices, I, row_offset, col_offset, slot, g)
end

# Whether a symmetric product walks its factor in the double loop. It forms all `N²`
# weights where `multiply_stencils_bilinear_symmetric` forms `N(N + 1)/2` and stores them,
# which for a short factor is the cheaper of the two: warm `assemble!` of the 3D vector
# Laplacian on 31x30x29 points, two-entry factors, 1.735 ms looped against 1.672 ms through
# the symmetric stencil (#765). Elasticity's four- and eight-entry factors win looped: 71 ms
# with both looped, 83 ms with the four-entry ones through the symmetric stencil. The
# length is in the type, so the choice folds.
@inline _loops_symmetric(stencil::Tuple) = length(stencil) >= _MIN_LOOPED_FACTOR &&
                                           _uniform_weights(stencil)
const _MIN_LOOPED_FACTOR = 3

# Whether a factor's weights share one bits type. Mixed ones (an `Int` beside a `Float64`)
# would be indexed by a loop variable in `_product_entries` and boxed at every point, and
# a `BigFloat` is not bits, so such a product is built as `local_stencil` builds it, its
# weights multiplied by `vol` into one type first, and walked entry by entry
# (`_stencil_entries`). Decided by the type.
@inline function _uniform_weights(stencil::Tuple)
    T = eltype(typeof(entry_weights(stencil)))
    return isconcretetype(T) && isbitstype(T)
end

# A product's own stencil under `scales`, entry by entry as `_visit_entries` and
# `_visit_entries_unguarded` walk it, answering the next slot.
Base.@propagate_inbounds function _stencil_entries(
        sink, stencil, scales::Tuple, lin_indices, I, row_offset::Int, col_offset::Int,
        slot::Int, ::Val{G}
) where {G}
    offs = entry_offsets(stencil)
    wts = entry_weights(stencil)
    for k in eachindex(wts)
        off_u, off_v = offs[k]
        w = _apply_scales(wts[k], scales)
        if G
            _step_entry!(
                sink, lin_indices, I, off_u, off_v, w, row_offset, col_offset, slot
            ) && (slot += 1)
        else
            _step_entry_unguarded!(
                sink, lin_indices, I, off_u, off_v, w, row_offset, col_offset, slot
            )
            slot += 1
        end
    end
    return slot
end

@inline _apply_scales(w, ::Tuple{}) = w
@inline _apply_scales(w, scales::Tuple) = _apply_scales(w * first(scales), Base.tail(scales))

# The double loop over two factor stencils, guarded (`Val(true)`, as `_visit_entries`) or
# not (`Val(false)`, as `_visit_entries_unguarded`). Offsets and weights read apart, for
# Enzyme's sake as there. A guarded entry survives when its column and its row both land
# (`_step_entry!`); a sink that reads no coordinates asks each factor entry once, a left
# one per row of the loop and the right ones before it, not both per entry.
Base.@propagate_inbounds function _product_entries(
        sink, left, right, vol, scales::Tuple, lin_indices, I, row_offset::Int,
        col_offset::Int, slot::Int, ::Val{G}
) where {G}
    loffs = entry_offsets(left)
    lwts = entry_weights(left)
    roffs = entry_offsets(right)
    rwts = entry_weights(right)
    if G && !_sink_needs_coordinates(sink)
        rows_in = _each_entry(o -> _test_inbounds(lin_indices, I, o[1]), roffs)
        for i in eachindex(lwts)
            _trial_inbounds(lin_indices, I, loffs[i][1]) || continue
            wl = lwts[i]
            for j in eachindex(rwts)
                rows_in[j] || continue
                _sink_entry!(sink, 0, 0, _apply_scales(wl * rwts[j] * vol, scales), slot)
                slot += 1
            end
        end
        return slot
    end
    for i in eachindex(lwts)
        off_u = loffs[i][1]
        wl = lwts[i]
        for j in eachindex(rwts)
            off_v = roffs[j][1]
            w = _apply_scales(wl * rwts[j] * vol, scales)
            if G
                _step_entry!(
                    sink, lin_indices, I, off_u, off_v, w, row_offset, col_offset, slot
                ) && (slot += 1)
            else
                _step_entry_unguarded!(
                    sink, lin_indices, I, off_u, off_v, w, row_offset, col_offset, slot
                )
                slot += 1
            end
        end
    end
    return slot
end

# --- interior/boundary geometry (gpena/Bramble.jl#160) ----------------------------- #
#
# `visit_bilinear_stencil` used to guard every point alike: a `checkbounds` and a
# `_trial_column` lookup per entry, everywhere, even though on a 200x200 grid 98% of points
# (every one at least `_stencil_margin(term)` cells from every face) can never fail either
# guard. That thrashes the branch predictor and stops LLVM from unrolling the inner
# accumulation, for a check whose answer is "yes" almost everywhere it runs.
#
# The fix is geometric, not a per-point shortcut: split `indices(Ωₕ)` into a rectangular
# interior box, `margin` cells in from every face, where every offset the term can produce is
# statically guaranteed in bounds, and a boundary shell outside it, where the guarded path
# from before still runs unchanged. `margin` is `_stencil_margin(term)` (`stencil_pattern.jl`)
# -- the widest offset the term's whole AST can reach (a marked function aside, whose margin
# is its function's), trial and test sides combined, not a hardcoded 1: a nested difference
# or a multi-cell `Shift` reaches further than a single tap, and treating a 1-cell rim as
# always safe for those would silently corrupt the boundary rows instead of merely running
# slower.
#
# The shell is walked as `2D` axis-aligned slabs, one per `(dimension, low/high face)` pair.
# Slab `2d-1`/`2d` covers dimension `d`'s low/high margin, at the box's full extent in every
# dimension not yet peeled and the box's own interior range in every dimension an
# earlier-numbered slab already claimed. That is what keeps a corner from being visited
# twice: dimension 1's slabs claim the corner outright, dimension 2's slabs skip the range
# dimension 1 already spoke for, and so on -- together with the interior box, the slabs cover
# `indices(Ωₕ)` exactly once.
#
# Peeling only happens when it is geometrically sound: `_peelable` requires every axis to be
# at least `2 * margin` points wide, or a term's own margin could make its low and high rim
# overlap (a 3-point axis with a margin-2 term has no way to keep them apart) and a shared
# point would be scattered into twice. A term or grid that fails this falls back to the one
# guarded loop over the whole grid this file always ran before -- unchanged behaviour, not a
# regression, for exactly the sizes where peeling would not be safe.

@inline _interior_range(r::AbstractUnitRange{Int}, margin::Int) = (first(r) + margin):(last(r) - margin)
# A margin per face, `(low, high)` (`_face_margins`), today the term's one margin on every
# face: the facet rule widens none (#902). The `Int` forms are the one margin on every face.
@inline _interior_range(r::AbstractUnitRange{Int}, m::NTuple{2, Int}) = (first(r) + m[1]):(last(r) - m[2])
@inline _interior_box(ax::NTuple{D, AbstractUnitRange{Int}}, margin::Int) where {D} = CartesianIndices(
    map(r -> _interior_range(r, margin), ax))
@inline _interior_box(ax::NTuple{D, AbstractUnitRange{Int}}, M::NTuple{D, NTuple{2, Int}}) where {D} = CartesianIndices(
    map(_interior_range, ax, M))
@inline _low_rim(r::AbstractUnitRange{Int}, margin::Int) = first(r):(first(r) + margin - 1)
@inline _high_rim(r::AbstractUnitRange{Int}, margin::Int) = (last(r) - margin + 1):last(r)
# The unrestricted case in `_boundary_shell_slabs` below, normalized to the same
# `UnitRange{Int}` the three range-builders above already return: `ax[k]` on its own is
# whatever concrete range type the mesh's `CartesianIndices` axes happen to carry (typically
# `Base.OneTo{Int}`), and mixing that with `UnitRange{Int}` across an `ntuple`'s branches
# makes the tuple's element type a `Union` -- which is exactly what made the first version of
# this function allocate 672 B per call instead of 0.
@inline _full_range(r::AbstractUnitRange{Int}) = first(r):last(r)

@inline _peelable(ax::NTuple{D, AbstractUnitRange{Int}}, margin::Int) where {D} = all(r -> 2 * margin <= length(r), ax)
@inline _peelable(ax::NTuple{D, AbstractUnitRange{Int}}, M::NTuple{D, NTuple{2, Int}}) where {D} = all(
    map((r, m) -> m[1] + m[2] <= length(r), ax, M))

# The `2D` non-overlapping slabs partitioning `indices(Ωₕ)`'s rim, described above. `Val(2D)`
# and the inner `Val(D)` are both resolved from `term`/`sp`'s own type parameters, so both
# `ntuple`s unroll at compile time -- no closure captures a runtime dimension count the way
# `_vectorial_expr`'s comment (`operators/stencil.jl`) warns a `Val(i)` built
# from a loop variable would.
@inline _boundary_shell_slabs(ax::NTuple{D, AbstractUnitRange{Int}}, margin::Int) where {D} = _boundary_shell_slabs(
    ax, ntuple(_ -> (margin, margin), Val(D)))
@inline function _boundary_shell_slabs(
        ax::NTuple{D, AbstractUnitRange{Int}}, M::NTuple{D, NTuple{2, Int}}
) where {D}
    return ntuple(Val(2D)) do s
        d = (s + 1) >>> 1
        ranges = ntuple(Val(D)) do k
            if k < d
                _interior_range(ax[k], M[k])
            elseif k > d
                _full_range(ax[k])
            else
                isodd(s) ? _low_rim(ax[k], M[k][1]) : _high_rim(ax[k], M[k][2])
            end
        end
        CartesianIndices(ranges)
    end
end

# One point's stencil, guarded -- shared by the whole-grid fallback, every boundary slab and
# the coordinate walk's interior box. `@noinline`, and every region passed as the same
# `CartesianIndices` of `UnitRange{Int}`s, so all of them and every sink pairing that shares
# this `(sink, term)` compile one copy of the term's stencil between them; the call happens
# once per region, never per point.
@noinline function _visit_guarded_region!(
        sink::SINK,
        term::TERM,
        sp,
        mesh_markers,
        lin_indices,
        region,
        row_offset::Int,
        col_offset::Int
) where {SINK, TERM}
    if _factored_walk(typeof(sink), typeof(term), typeof(sp))
        @inbounds for I in region
            lin_idx = lin_indices[I]
            slot = _sink_point!(sink, lin_idx, I)
            _factored_point!(
                sink, term, sp, I, mesh_markers, lin_indices, lin_idx, row_offset,
                col_offset, slot, Val(true)
            )
        end
        return nothing
    end
    @inbounds for I in region
        lin_idx = lin_indices[I]
        stencil = local_stencil(term, sp, I, mesh_markers, lin_idx)
        slot = _sink_point!(sink, lin_idx, I)
        _visit_entries(sink, stencil, lin_indices, I, row_offset, col_offset, slot)
    end
    return nothing
end

# One point's stencil, unguarded -- the interior core, safe only where `_peelable` held.
@inline function _visit_interior!(
        sink::SINK,
        term::TERM,
        sp,
        mesh_markers,
        lin_indices,
        interior,
        row_offset::Int,
        col_offset::Int
) where {SINK, TERM}
    if _factored_walk(typeof(sink), typeof(term), typeof(sp))
        @inbounds for I in interior
            lin_idx = lin_indices[I]
            slot = _sink_point!(sink, lin_idx, I)
            _factored_point!(
                sink, term, sp, I, mesh_markers, lin_indices, lin_idx, row_offset,
                col_offset, slot, Val(false)
            )
        end
        return nothing
    end
    @inbounds for I in interior
        lin_idx = lin_indices[I]
        stencil = local_stencil(term, sp, I, mesh_markers, lin_idx)
        slot = _sink_point!(sink, lin_idx, I)
        _visit_entries_unguarded(
            sink, stencil, lin_indices, I, row_offset, col_offset, slot
        )
    end
    return nothing
end

"""
    visit_bilinear_stencil(sink, term, sp, row_offset::Int, col_offset::Int) -> sink
    visit_bilinear_stencil(interior_sink, boundary_sink, term, sp, row_offset::Int, col_offset::Int) -> boundary_sink

Walk every grid point of `sp`, evaluate `term`'s local stencil there, and hand each entry
that lands inside the matrix to a sink.

The walk that five separate sweeps used to re-derive: mesh, markers, linear indices, the
loop over grid points, the stencil evaluation, and the decision of where each entry lands
([`_step_entry!`](@ref), which fuses [`_entry_target`](@ref)). A sink supplies only what to do with an entry, so the pattern
passes and the value passes share one traversal instead of agreeing by coincidence.

The fifth argument handed to `local_stencil` is the *leaf's* linear index. A term routed to
the wrong leaf reads the wrong `SourceVector` without complaint, which is why the index is
derived here rather than by each caller.

Splits into an interior core and a boundary shell when the margins of
[`_face_margins`](@ref) and the grid size allow it (see the comment above `_peelable`), so
most points skip the bounds guard entirely; every point still gets exactly one visit either
way, so a sink sees the same set of entries regardless of which path ran, in a possibly
different order. The one exception is a term under the facet rule: the core walks it
unmarked (`_interior_term`), without the zero-weight entries of the marked
function's extra stencil parts. The same values land, and the recording
(`_coord_walk!`) and every replay split the same way, so their entries still agree.
[`ReplaySink`](@ref) is unaffected by that: it addresses each point by its own linear
index, not by visit order (see its docstring).

For the recording and replay sinks a product term is walked factor by factor, never built
into its product stencil (`_factored_walk`): the same entries, in the same order and to
the bit, handed to the sink as they are formed.

The two-sink form lets the interior and the boundary shell be handled by different sinks --
only [`DiagonalReplaySink`](@ref) needs this, pairing itself (interior) with an ordinary
[`ReplaySink`](@ref) (boundary shell), so the one-sink form below is the thin, common case.

# Arguments
- `sink` (or `interior_sink`/`boundary_sink`): What to do per entry. The sinks are
  `_CoordSink` (pattern and positions), [`ReplaySink`](@ref), `_PairReplaySink` and
  [`DiagonalReplaySink`](@ref) (values); the
  contract is in [`_sink_entry!`](@ref) and [`_sink_point!`](@ref).
- `term`: The AST node whose stencil is evaluated at each point.
- `sp`: The test leaf. Its grid is walked, and the stencil sees its markers.
- `row_offset`, `col_offset`: The block's origin in the assembled matrix, `0` for a scalar
  space.

# Returns
- The boundary-shell sink (`sink` itself, in the one-sink form), so a caller can read what
  it collected.

See also: [`allocate_system_matrix`](@ref), [`add_to_sparse!`](@ref).
"""
@inline visit_bilinear_stencil(
    interior_sink, boundary_sink, term, sp, row_offset::Int, col_offset::Int) = _visit_stencil!(
    interior_sink, boundary_sink, term, sp, row_offset, col_offset)

# The ordinary one-sink call: the same sink plays both roles.
@inline visit_bilinear_stencil(sink, term, sp, row_offset::Int, col_offset::Int) = _visit_stencil!(
    sink, sink, term, sp, row_offset, col_offset)

# The space the walk reads: a ghost space around its mesh's walk state (`_walk_mesh`), whose
# padded mesh is a field and not the version check `_padded(::GhostMesh)` makes at each tap
# (#876), built after `weights(sp)` brings the weights up to date. Any other space is its
# own.
@inline _walk_space(sp) = sp
@inline function _walk_space(sp::ScalarGridSpace{D, T, VT, <:GhostMesh}) where {D, T, VT}
    s = _walk_mesh(mesh(sp))
    return ScalarGridSpace{D, T, VT, typeof(s)}(s, sp.weights)
end

# The space a walk of a term of type `T` reads: `sp` itself for a term reading a component
# of a composite space (`u(i)`, `v(i)`), whose every tap re-evaluates its operand out of
# line (`_wraps_leaf`, `ast/common.jl`) and so passes the space to a call per tap. A
# `GhostMesh` passes as a pointer, but its walk state is an immutable of nested states,
# copied at each such call: 2D padded vector Laplacian, 200x200 random, warm `assemble!`,
# 2.62 ms through the state and 1.23 ms through `sp`, the plain composite 0.97 ms (#876).
# A scalar term's taps on a bare leaf are inlined and keep the state. Any other space is
# its own walk space whatever `T`, so that method infers once, not once per term type
# (21 instances of the 3D elasticity's first `assemble`, #855).
Base.@nospecializeinfer @inline _walk_space(sp, @nospecialize(T::Type)) = sp
@inline function _walk_space(
        sp::ScalarGridSpace{D, E, VT, <:GhostMesh}, ::Type{T}) where {D, E, VT, T}
    _reads_component(T) ? sp : _walk_space(sp)
end

# Whether a term of type `T` holds a component leaf, walking its fields and tuples of them.
# A type it cannot see through answers `true`, so the walk reads `sp`.
Base.@nospecializeinfer Base.@assume_effects :foldable function _reads_component(
        @nospecialize(T))
    (T isa DataType && isconcretetype(T)) || return true
    T <: Union{IndexedTrialFunction, IndexedTestFunction} && return true
    for F in fieldtypes(T)
        (F <: LazyOp || F <: Tuple) && _reads_component(F) && return true
    end
    return false
end

# The walk itself, which the replay calls directly: one method instance per (sink, term)
# where the two `visit_bilinear_stencil` methods above, the one calling the other, compiled
# two.
@inline function _visit_stencil!(
        interior_sink::SINK1,
        boundary_sink::SINK2,
        term::TERM,
        sp,
        row_offset::Int,
        col_offset::Int
) where {SINK1, SINK2, TERM}
    Ωₕ = mesh(sp)
    # `_bind_walk(term, sp)`, its mesh method reached only by a term that may restrict:
    # a term type fewer to compile it for (`_may_restrict`).
    weights(sp)
    bound, mesh_markers = _may_restrict(typeof(term)) ? _bind_walk(term, mesh(sp)) :
                          (term, nothing)
    wsp = _walk_space(sp, TERM)
    grid_inds = indices(Ωₕ)
    lin_indices = LinearIndices(grid_inds)
    ax = axes(grid_inds)
    # Per-face margins only for a term with a mark: an unmarked one keeps the one margin
    # and walks itself inside, compiling none of the facet machinery (`_has_marks`, #763).
    margins = _has_marks(TERM) ? _face_margins(term, ax) : _stencil_margin(term)

    # `@inbounds` here (and inside `_visit_guarded_region!`/`_visit_interior!`) is what the
    # hand-written sweeps had wrapping their whole nested loop. It does not cross a function
    # call on its own, so `_visit_entries`, `_visit_entries_unguarded`, `_step_entry!` and
    # `_trial_column` are `Base.@propagate_inbounds` to inherit it -- without that, the bounds
    # checks come back and the replay path costs 8-17% more.
    if _peelable(ax, margins)
        interior = _interior_box(ax, margins)
        # The term unmarked inside, which `margins` keeps off every marked ghost (#813).
        _visit_interior!(
            interior_sink,
            _has_marks(TERM) ? _interior_term(bound) : bound,
            wsp,
            mesh_markers,
            lin_indices,
            interior,
            row_offset,
            col_offset
        )
        @inbounds for slab in _boundary_shell_slabs(ax, margins)
            _visit_guarded_region!(
                boundary_sink,
                bound,
                wsp,
                mesh_markers,
                lin_indices,
                slab,
                row_offset,
                col_offset
            )
        end
    else
        _visit_guarded_region!(
            boundary_sink,
            bound,
            wsp,
            mesh_markers,
            lin_indices,
            CartesianIndices(map(_full_range, ax)),
            row_offset,
            col_offset
        )
    end
    return boundary_sink
end

# --- a walk over some of the grid's points (#884) ---------------------------------- #
#
# A form on ghost spaces whose test closure reads only some padded rows (`polygon_spaces`
# reads the interior nodes) walks only the points writing those rows. The points are held
# line by line along axis 1, as ranges, so each region of the walk above (the interior box,
# each boundary slab) is cut into pieces of whole ranges and each piece walked as the region
# was: a test per range, none per point or entry. The recording and every replay cut the
# same regions alike, so their entries still agree point by point.

# Points of `grid` by line along axis 1: line `l` (the linear index of its other indices,
# `lines[J]`) holds the ranges `lo[s]:hi[s]`, `s in ptr[l]:(ptr[l + 1] - 1)`, increasing and
# disjoint. The vectors' type is a parameter, so that a `CpuPolyester` task rebuilds them
# around the `PtrArray`s `@batch` passes (`_batch_rebuild`).
struct _GridLines{C <: CartesianIndices, L <: LinearIndices, V <: AbstractVector{Int}}
    grid::C
    lines::L
    ptr::V
    lo::V
    hi::V
end

# The points of `grid` set in `mask`, a vector in the grid's linear order.
function _GridLines(mask::AbstractVector{Bool}, grid::CartesianIndices)
    r1 = _full_range(first(axes(grid)))
    lines = LinearIndices(Base.tail(axes(grid)))
    lin = LinearIndices(grid)
    ptr = Vector{Int}(undef, length(lines) + 1)
    lo, hi = Int[], Int[]
    for (l, J) in enumerate(CartesianIndices(Base.tail(axes(grid))))
        ptr[l] = length(lo) + 1
        open = false
        for i in r1
            m = mask[lin[CartesianIndex(i, Tuple(J)...)]]
            m && !open && push!(lo, i)
            !m && open && push!(hi, i - 1)
            open = m
        end
        open && push!(hi, last(r1))
    end
    ptr[end] = length(lo) + 1
    return _GridLines(grid, lines, ptr, lo, hi)
end

"""
    _WalkRows

The part of the padded grid a form on ghost spaces walks: the points `points` whose stencil
writes a row of `rows`, the padded rows its test closure reads, and the columns `cols` those
points read (`_ghost_walk`, ghost_assembly.jl). `whole` when the closure reads every row, a
ghost box: the walk is then the plain one. `salt` tells a recording of this walk from one
of the whole grid on one matrix (`_walk_stamp`). `starts` moves the fused matrix-free
product's bands so that each holds as many walked points (`_walk_own`), and `bands[span]`
holds the starts of the replay's balanced bands for a unit of row reach `span`
(`_cut_slices`); both are empty on a whole walk.

Mutable, so that a threaded sweep's task captures it as one pointer: inline, its three
`_GridLines` grew each `Threads.@threads` closure of a `CpuThreaded` refill by 144 bytes.
A `CpuPolyester` task, which takes no mutable value, receives its `_WalkCut` instead.
"""
mutable struct _WalkRows{P <: _GridLines, R <: _GridLines, Q <: _GridLines}
    const whole::Bool
    const points::P
    const rows::R
    const cols::Q
    const salt::UInt64
    const starts::Vector{Int}
    const bands::Vector{Vector{Int}}
end

# The points, rows and band starts of a `_WalkRows`, all a walk reads, as an immutable
# value that `_batch_split` takes apart (`_mf_run_bands!` under `CpuPolyester`).
struct _WalkCut{P <: _GridLines, R <: _GridLines, V <: AbstractVector{Int}}
    points::P
    rows::R
    starts::V
end
@inline _walk_cut(::Nothing) = nothing
@inline _walk_cut(w::_WalkRows) = _WalkCut(w.points, w.rows, w.starts)

# The slices of the last axis a fused product's band owns on a cut walk: its even share
# `own` (`_band_range`) moved by the walk's `starts`, which `_ghost_walk` sets for
# `min(Threads.nthreads(), len)` bands so that each holds as many walked points. An even
# split leaves the bands of Figure 1, wide below and narrow above, 33 and 20 µs apart.
@inline function _walk_own(w, own::UnitRange{Int})
    s = w.starts
    isempty(s) && return own
    return @inbounds s[first(own)]:(s[last(own) + 1] - 1)
end

# The starts of `nbands` bands of the last axis (`len = length(cum)` slices), each holding
# about a `1 / nbands` share of the walked points (`cum`, their running count by slice) and
# `span` slices at least, which keeps two bands of one colour apart as the even split
# (`_band_range`, `_band_count`) does: band `b` is `starts[b]:(starts[b + 1] - 1)`.
function _balanced_starts(cum::Vector{Int}, nbands::Int, span::Int)
    len = length(cum)
    starts = Vector{Int}(undef, nbands + 1)
    starts[1], starts[nbands + 1] = 1, len + 1
    for c in 2:nbands
        starts[c] = clamp(searchsortedfirst(cum, cld((c - 1) * cum[len], nbands)) + 1,
            starts[c - 1] + span, len - (nbands - c + 1) * span + 1)
    end
    return starts
end

# The slices of band `b` of `nbands` of a cut walk's replay for a unit of row reach `span`:
# balanced (`bands`, which `_ghost_walk` fills for the band count `_band_count` gives each
# span), or, for a span or band count it did not fill, the even split. Figure 1 on 40×36
# points, wide below and narrow above, walks 1288, 2854, 1638 and 837 points in its four
# even bands, which leaves one of two threads 4142 and the other 2475.
@inline function _cut_slices(w, len::Int, nbands::Int, span::Int, b::Int)
    s = _cut_starts(w, nbands, span)
    isempty(s) && return _band_range(1:len, nbands, b)
    return @inbounds s[b]:(s[b + 1] - 1)
end
@inline function _cut_starts(w, nbands::Int, span::Int)
    (1 <= span <= length(w.bands) && length(@inbounds w.bands[span]) == nbands + 1) ||
        return _NO_STARTS
    return @inbounds w.bands[span]
end
const _NO_STARTS = Int[]

# The band axis of a cut walk's replay (`_sweep_bilinear!`): its unit's row reach `span`.
struct _CutAxis
    span::Int
end

# The walked leaf `sp` with the walk `w` it is cut to, or `sp` itself.
struct _RowRestricted{S, W <: Union{_WalkRows, _WalkCut}}
    space::S
    walk::W
end
@inline _restrict_walk(sp, ::Nothing) = sp
@inline _restrict_walk(sp, w::Union{_WalkRows, _WalkCut}) = _RowRestricted(sp, w)

# The leaf a walk is cut from, and `f(I)` for each point `I` of `region` the walk keeps:
# all of them on a whole leaf, the pieces of a cut one (`_each_piece`) in the region's
# order. The `CpuThreaded` sweeps' bands go through it (`_static_cut_band_colour!`).
@inline _unwalk(sp) = sp
@inline _unwalk(rsp::_RowRestricted) = rsp.space
@inline function _each_walked(f::F, _, region::CartesianIndices) where {F}
    for I in region
        f(I)
    end
    return nothing
end
@inline function _each_walked(f::F, rsp::_RowRestricted, region::CartesianIndices) where {F}
    _each_piece(region, rsp.walk.points) do piece
        for I in piece
            f(I)
        end
    end
    return nothing
end

# A recording's marker stamp, moved by a cut walk: the cache replays a recording only under
# the walk it was made with.
@inline _walk_stamp(stamp::UInt64, ::Nothing) = stamp
@inline _walk_stamp(stamp::UInt64, w::_WalkRows) = hash(w.salt, stamp)

# `f(piece)` for each piece of `region` (`CartesianIndices` of `UnitRange{Int}`s) in `g`:
# the ranges of each line along axis 1 cut to `region`, in the region's own order.
# The tail of the region is walked as one loop over its linear index, in the same
# column-major order: in 3D the nested loop's inner trip count changes with each slab,
# and Enzyme's reverse of that nest fails LLVM verification ("Instruction does not
# dominate all uses!", gpena/Bramble.jl#1177).
@inline function _each_piece(f::F, region::CartesianIndices, g::_GridLines) where {F}
    r1 = first(region.indices)
    tail = CartesianIndices(Base.tail(region.indices))
    for k in 1:length(tail)
        J = @inbounds tail[k]
        l = @inbounds g.lines[J]
        for s in @inbounds(g.ptr[l]:(g.ptr[l + 1] - 1))
            r = max(first(r1), @inbounds g.lo[s]):min(last(r1), @inbounds g.hi[s])
            isempty(r) || f(CartesianIndices((r, map(j -> j:j, Tuple(J))...)))
        end
    end
    return nothing
end

# `_each_piece` with `visit(sink, term, wsp, …, piece, …)` for `f`, its arguments passed
# and not captured: a `do` block holding the walk space by value is an aggregate of ~750
# bytes for a ghost space, whose pieces past Enzyme's 512-byte type offset it cannot type
# ("Cannot deduce type of copy", `CpuSerial`, gpena/Bramble.jl#1152). Its tail loop is
# `_each_piece`'s, one loop over the linear index, for the same reason (#1177).
@inline function _visit_pieces!(visit::V, sink, term, wsp, mesh_markers, lin_indices,
        region::CartesianIndices, g::_GridLines, row_offset::Int, col_offset::Int) where {V}
    r1 = first(region.indices)
    tail = CartesianIndices(Base.tail(region.indices))
    for k in 1:length(tail)
        J = @inbounds tail[k]
        l = @inbounds g.lines[J]
        for s in @inbounds(g.ptr[l]:(g.ptr[l + 1] - 1))
            r = max(first(r1), @inbounds g.lo[s]):min(last(r1), @inbounds g.hi[s])
            isempty(r) || visit(sink, term, wsp, mesh_markers, lin_indices,
                CartesianIndices((r, map(j -> j:j, Tuple(J))...)), row_offset, col_offset)
        end
    end
    return nothing
end

# `_visit_stencil!` over the points of the walk alone: the same regions, cut into pieces.
@inline function _visit_stencil!(
        interior_sink::SINK1,
        boundary_sink::SINK2,
        term::TERM,
        rsp::_RowRestricted,
        row_offset::Int,
        col_offset::Int
) where {SINK1, SINK2, TERM}
    sp = rsp.space
    pts = rsp.walk.points
    Ωₕ = mesh(sp)
    weights(sp)
    bound, mesh_markers = _may_restrict(typeof(term)) ? _bind_walk(term, mesh(sp)) :
                          (term, nothing)
    wsp = _walk_space(sp, TERM)
    grid_inds = indices(Ωₕ)
    lin_indices = LinearIndices(grid_inds)
    ax = axes(grid_inds)
    margins = _has_marks(TERM) ? _face_margins(term, ax) : _stencil_margin(term)
    if _peelable(ax, margins)
        inner = _has_marks(TERM) ? _interior_term(bound) : bound
        _visit_pieces!(_visit_interior!, interior_sink, inner, wsp, mesh_markers,
            lin_indices, _interior_box(ax, margins), pts, row_offset, col_offset)
        for slab in _boundary_shell_slabs(ax, margins)
            _visit_pieces!(_visit_guarded_region!, boundary_sink, bound, wsp, mesh_markers,
                lin_indices, slab, pts, row_offset, col_offset)
        end
    else
        _visit_pieces!(_visit_guarded_region!, boundary_sink, bound, wsp, mesh_markers,
            lin_indices, CartesianIndices(map(_full_range, ax)), pts, row_offset,
            col_offset)
    end
    return boundary_sink
end

# --- the sinks --------------------------------------------------------------------- #

"""
    _sink_entry!(sink, row::Int, col::Int, weight, slot::Int) -> Nothing

Act on one stencil entry landing at `(row, col)` with coefficient `weight`.

The one method each sink has to supply. Called by [`visit_bilinear_stencil`](@ref) only for
entries that land inside the matrix, so a sink never has to guard the index itself. `slot`
counts accepted entries from this point's base ([`_sink_point!`](@ref)) and matters only to
[`ReplaySink`](@ref); the others ignore it.
"""
function _sink_entry! end

# Raised by the positions search that builds the replay cache
# (`_coordinates_to_positions!`) and by `add_to_sparse!`: a pattern that
# cannot hold the form is reported rather than skipped. `@nospecialize`: an error path, not
# worth one compiled copy per term type.
@noinline function _throw_missing_pattern_entry(@nospecialize(term))
    throw(
        ArgumentError(
        "assembling $(typeof(term)) reached a matrix entry outside its preallocated " *
        "sparsity pattern. `A` was not built by `allocate_system_matrix` for this exact " *
        "form, or its pattern does not hold every entry this form writes, or the form's " *
        "`ast` changed after `A` was built.",
    ),
    )
end

"""
    _CoordSink(point_ptr, I, J, base, tbase, dr, dc, half, fill, n)

The coordinate walk's sink (`_coord_walk!`, bilinear_pattern.jl): opens each grid point's
slice of the unit's entries in `point_ptr` (counting pass) or writes each entry's `(row,
col)` into `I[base + n]`/`J[base + n]` (filling pass, `fill = true`), `n` counting the unit's
entries. For a transposed pair's unit (`half >= 0`) the filling pass also writes the
transposed coordinate `(col + dr, row + dc)` at `tbase + n`; `half = 1` writes the direct
coordinate only and `half = 2` the transposed only, as `_PairReplaySink` scatters them.

One concrete type for both passes and every unit, so a term's walk compiles once. Entries
are written with `setindex!` into vectors sized by the counting pass, never grown with
`push!`: `push!` in a recording pass is what made `Enzyme` unable to compile it when a
term's own coefficient is differentiated (gpena/Bramble.jl#240).

See also: [`visit_bilinear_stencil`](@ref), [`ReplaySink`](@ref).
"""
mutable struct _CoordSink
    const point_ptr::Vector{Int}
    const I::Vector{Int}
    const J::Vector{Int}
    const base::Int
    const tbase::Int
    const dr::Int
    const dc::Int
    const half::Int
    const fill::Bool
    n::Int
end
# Not `@inline`: `@inline` on a recording sink's methods is what made `Enzyme` unable to
# compile the recording pass (`EnzymeNoTypeError`, gpena/Bramble.jl#240).
function _sink_point!(s::_CoordSink, lin_idx::Int, ::CartesianIndex)
    s.fill || (@inbounds s.point_ptr[lin_idx] = s.n + 1)
    return 0
end
function _sink_entry!(s::_CoordSink, row::Int, col::Int, _, ::Int)
    s.n += 1
    if s.fill
        n = s.n
        if s.half != 2
            @inbounds s.I[s.base + n] = row
            @inbounds s.J[s.base + n] = col
        end
        if s.half == 0 || s.half == 2
            @inbounds s.I[s.tbase + n] = col + s.dr
            @inbounds s.J[s.tbase + n] = row + s.dc
        end
    end
    return nothing
end

"""
    ReplaySink(A::AbstractMatrix, point_ptr::AbstractVector{Int}, positions::AbstractVector{Int}, α)

Add a term's values to `A` using slots the coordinate walk recorded (`_CoordSink`, searched
in `A` by `_coordinates_to_positions!`).

Holds `A`'s storage ([`_scatter_storage`](@ref): the `nzval` vector of a sparse matrix) and
its positions as any `AbstractVector{Int}`, so a sparse sink is plain vectors throughout
(gpena/Bramble.jl#437).

The same walk and the same fresh stencil evaluation, because weights may be live: a
coefficient grid function updated in place through `Rₕ!` is seen by the next assembly. Only
the slot lookup is skipped, taken from `positions` rather than searched for, which is what
the cache buys. `row` and `col` are ignored for that reason, and
[`_sink_needs_coordinates`](@ref) tells [`_step_entry!`](@ref) as much, so it skips computing
them at all rather than computing and discarding them.

Immutable: the walk's position advances as a loop-local in
[`visit_bilinear_stencil`](@ref), handed back through `slot`, rather than as a field of the
sink. Carrying it as a mutable field measured about 20% slower on the cheapest replays.

See also: [`visit_bilinear_stencil`](@ref).
"""
struct ReplaySink{V <: AbstractArray, P <: AbstractVector{Int}, S}
    nzval::V
    point_ptr::P
    positions::P
    α::S
    # Inner, so no untyped storage constructor overlaps the matrix one below: a dense
    # matrix is both an `AbstractMatrix` and its own storage.
    function ReplaySink{V, P, S}(nzval, point_ptr, positions, α) where {V, P, S}
        return new{V, P, S}(nzval, point_ptr, positions, α)
    end
end
function ReplaySink(A::AbstractMatrix, point_ptr::P, positions::P, α::S) where {P, S}
    nzval = _scatter_storage(A)
    return ReplaySink{typeof(nzval), P, S}(nzval, point_ptr, positions, α)
end
@inline _sink_point!(sink::ReplaySink, lin_idx::Int, ::CartesianIndex) = @inbounds(sink.point_ptr[lin_idx])
@inline _sink_needs_coordinates(::ReplaySink) = false
Base.@propagate_inbounds function _sink_entry!(
        sink::ReplaySink, ::Int, ::Int, weight, slot::Int
)
    @inbounds _replay_add!(sink.nzval, sink.positions[slot], sink.α * weight)
    return nothing
end

"""
    _PairReplaySink(A, point_ptr, positions, positions_t, α1, α2, half::Int)

[`ReplaySink`](@ref) for a transposed pair ⟨Au, Bv⟩ + ⟨Bu, Av⟩, walking ⟨Au, Bv⟩ only. An
entry adds `α1 * weight` at its recorded position and `α2 * weight` at its recorded
transposed one, the entry `(col + dr, row + dc)` the second term writes (`_CoordSink`): at a
grid point the second term's stencil is the first's with trial and test offsets exchanged.

`half` is `0` for both entries, `1` for the first term's only and `2` for the transposed only:
a pair whose two blocks sit on different leaf objects walks ⟨Au, Bv⟩ once per leaf, one half
each, since the second term's stencil is the first's exchanged only on its own leaf. The
skipped half's positions are never read.
"""
struct _PairReplaySink{V <: AbstractArray, P <: AbstractVector{Int}, S1, S2}
    nzval::V
    point_ptr::P
    positions::P
    positions_t::P
    α1::S1
    α2::S2
    half::Int
    # Inner for the same reason as `ReplaySink`'s.
    function _PairReplaySink{V, P, S1, S2}(
            nzval, point_ptr, positions, positions_t, α1, α2, half
    ) where {V, P, S1, S2}
        return new{V, P, S1, S2}(nzval, point_ptr, positions, positions_t, α1, α2, half)
    end
end
function _PairReplaySink(
        A::AbstractMatrix, point_ptr::P, positions::P, positions_t::P, α1::S1, α2::S2,
        half::Int
) where {P, S1, S2}
    nzval = _scatter_storage(A)
    return _PairReplaySink{typeof(nzval), P, S1, S2}(
        nzval, point_ptr, positions, positions_t, α1, α2, half)
end
@inline _sink_point!(sink::_PairReplaySink, lin_idx::Int, ::CartesianIndex) = @inbounds(sink.point_ptr[lin_idx])
@inline _sink_needs_coordinates(::_PairReplaySink) = false
Base.@propagate_inbounds function _sink_entry!(
        sink::_PairReplaySink, ::Int, ::Int, weight, slot::Int
)
    sink.half != 2 && @inbounds _replay_add!(sink.nzval, sink.positions[slot], sink.α1 * weight)
    sink.half != 1 && @inbounds _replay_add!(sink.nzval, sink.positions_t[slot], sink.α2 * weight)
    return nothing
end

# `n` is mutable, unlike every other field: `_sink_point!` sets it once per point and
# `_sink_entry!` reads it for every one of that point's `P` taps, recovering the tap number
# as `slot - n * P` (a multiply and a subtract). The alternative -- reconstructing `n` from
# `slot` alone via `divrem(slot, P)` -- needs a genuine integer division every entry, because
# `P` is a runtime field (it varies per term/segment, so it cannot be a type parameter
# without reopening the boxing `Segment`'s docstring already describes for a
# per-element-varying parameter). Measured: the `divrem` version replayed a 1D interior
# 30-40% *slower* than the flat `ReplaySink` it was meant to beat, even though it read no
# `positions` array at all -- division dominated the saving.
#
# A comment block here, between the docstring below and the struct it documents, silently
# detaches the docstring from `DiagonalReplaySink` entirely -- `Docs.doc` and every `@ref`
# to it then resolve to nothing, with no error at load time to catch it (found only by
# building the docs: `docs/make.jl` reported four unresolved `@ref`s this struct's own
# docstring and others' made to it and to its neighbours, all silently broken the same way).
# The docstring must be the last thing before the struct, so this note moved above it.
"""
    DiagonalReplaySink(A::AbstractMatrix, interior::CartesianIndices, base::Vector{Int}, stride::Vector{Int}, P::Int, α)

Add a term's values to `A`'s interior core using [`Segment`](@ref)'s per-tap stride
instead of a stored position per entry.

Paired with an ordinary [`ReplaySink`](@ref) for the boundary shell through the two-sink
form of [`visit_bilinear_stencil`](@ref): this sink is only ever handed the interior region,
so `_sink_point!` addresses a point by its rank `n` in `interior`'s own iteration order
(zero-based, via an incrementing counter on the sink itself) rather than by `lin_idx`, matching the order
`_try_diagonal_segment` validated the stride against. The `k`-th tap of that point
(`1`-based, `k in 1:P`) then lands at `base[k] + stride[k] * n`, recovered from the running
`slot` the shared walk already threads (`slot = n * P + (k - 1)`), so no per-entry lookup
runs at all.

See also: [`visit_bilinear_stencil`](@ref), `_replay_segment!`.
"""
mutable struct DiagonalReplaySink{M <: AbstractMatrix, D, R, S}
    const A::M
    const interior::CartesianIndices{D, R}
    const base::Vector{Int}
    const stride::Vector{Int}
    const P::Int
    const α::S
    n::Int
end
function DiagonalReplaySink(A, interior, base, stride, P, α)
    return DiagonalReplaySink(A, interior, base, stride, P, α, -1)
end

# `interior::CartesianIndices{D,R}` on the struct names *both* type parameters deliberately:
# `CartesianIndices{D}` alone is still a `UnionAll` over the ranges-tuple type `R`, not a
# concrete type, and a struct field declared that way is stored boxed -- this is what made
# every `DiagonalReplaySink`/`Segment` built from it allocate (measured 144-384 B per replay
# before this was named).
#
# `_sink_point!` no longer derives a point's rank from `I` at all (that used to be
# `_interior_rank`, an O(D) recompute of `interior`'s per-axis strides on every call,
# gpena/Bramble.jl#290): `_visit_interior!` (above) always walks this same `interior` in the
# same column-major order (`for I in interior`), and a fresh sink is built once per
# `_replay_segment!` call with no concurrent access, so the rank a point gets is simply its
# 0-based position in that walk -- an incrementing counter on the sink, starting at `-1` so
# the first call lands on `0`.
@inline _sink_needs_coordinates(::DiagonalReplaySink) = false
@inline function _sink_point!(sink::DiagonalReplaySink, ::Int, ::CartesianIndex)
    sink.n += 1
    return sink.n * sink.P
end
Base.@propagate_inbounds function _sink_entry!(
        sink::DiagonalReplaySink, ::Int, ::Int, weight, slot::Int
)
    n = sink.n
    k0 = slot - n * sink.P
    @inbounds _scatter_add!(sink.A, sink.base[k0 + 1] + sink.stride[k0 + 1] * n, sink.α * weight)
    return nothing
end
