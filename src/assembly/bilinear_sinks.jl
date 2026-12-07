# bilinear_sinks.jl: the sinks that plug into the traversal (`_CoordSink`, `ReplaySink` and
# the others), moved out of `bilinear_traversal.jl`.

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
# (`_coordinates_to_positions!`): a pattern that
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
# as `slot - n * P` (a multiply and a subtract). Reconstructing `n` from `slot` alone via
# `divrem(slot, P)` needs a genuine integer division every entry, because `P` is a runtime
# field (it varies per term/segment, so it cannot be a type parameter without reopening the
# boxing `Segment`'s docstring already describes for a per-element-varying parameter). That
# version replayed a 1D interior 30-40% *slower* than the flat `ReplaySink`, though it reads
# no `positions` array at all: division dominates the saving.
#
# This note sits above the docstring below, not between it and the struct: a comment block
# there silently detaches the docstring from `DiagonalReplaySink`, and `Docs.doc` and every
# `@ref` to it then resolve to nothing, with no error at load time.
"""
    DiagonalReplaySink(A::AbstractMatrix, interior::CartesianIndices, base::Vector{Int}, stride::Vector{Int}, P::Int, α)

Add a term's values to `A`'s interior core using [`Segment`](@ref)'s per-tap stride
instead of a stored position per entry.

Paired with an ordinary [`ReplaySink`](@ref) for the boundary shell through the two-sink
walk `_visit_stencil!`: this sink is only ever handed the interior region,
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
# concrete type, and a struct field declared that way is stored boxed, so every
# `DiagonalReplaySink`/`Segment` built from it would allocate.
#
# `_sink_point!` does not derive a point's rank from `I` (that is an O(D) recompute of
# `interior`'s per-axis strides on every call, gpena/Bramble.jl#290): `_visit_interior!`
# (above) always walks this same `interior` in the same column-major order
# (`for I in interior`), and a fresh sink is built once per `_replay_segment!` call with no
# concurrent access, so the rank a point gets is simply its 0-based position in that walk:
# an incrementing counter on the sink, starting at `-1` so the first call lands on `0`.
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
