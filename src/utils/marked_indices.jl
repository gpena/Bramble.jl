# marked_indices.jl

# `marked_indices.jl` holds `MarkedIndices` and `MarkedIndicesUnion`, the chunk-skipping walk
# over a mask's set bits. Moved out of `linear_algebra.jl` (now `utils/threading.jl`).

#===========================================================================#
# Walking a boundary mask
#
# The general-purpose chunk-skipping walk over a `BitVector`'s set bits. Lives here, not
# in `form/dirichlet_constraints.jl` where it used to be written out by hand a second time
# (as `_each_marked`) and a third (inside `_dot_masked`, twice): a bit-walk is a
# linear-algebra utility, with Dirichlet boundary conditions one caller among several
# (gpena/Bramble.jl#71).
#===========================================================================#

"""
    MarkedIndices(mask::BitVector, offset::Int = 0)

Lazily iterates the 1-based positions where `mask` is set, each shifted by `offset` (so a
leaf's mask, consulted at its offset into a global vector, yields global indices without
copying). Walks whole 64-bit words at a time, skipping zero chunks entirely and extracting
set bits via `trailing_zeros`, so the work is proportional to the number of set bits, not
to `length(mask)`.

No bounds guard against `length(mask)` is needed: `BitVector` guarantees the padding bits
of its final chunk are zero, so the walk never yields an index past the mask's own length.
"""
struct MarkedIndices
    chunks::Vector{UInt64}
    offset::Int
end

@inline MarkedIndices(mask::BitVector, offset::Int = 0) = MarkedIndices(mask.chunks, offset)

@inline function Base.iterate(m::MarkedIndices, (chunk_idx, rest) = (0, zero(UInt64)))
    chunks = m.chunks
    @inbounds while rest == zero(UInt64)
        chunk_idx += 1
        chunk_idx > length(chunks) && return nothing
        rest = chunks[chunk_idx]
    end
    i = m.offset + (chunk_idx - 1) * 64 + trailing_zeros(rest) + 1
    return i, (chunk_idx, rest & (rest - 1))
end

Base.IteratorSize(::Type{MarkedIndices}) = Base.SizeUnknown()
Base.eltype(::Type{MarkedIndices}) = Int

"""
    MarkedIndicesUnion(masks::NTuple{N,BitVector}, offset::Int = 0) where N

Lazily iterates the 1-based positions where the union of `masks` is set.

The multi-marker counterpart of [`MarkedIndices`](@ref): `_combined_mask` (mesh/marker_masks.jl)
used to materialize the union into a fresh `BitVector` via `copy` + `.|=` before walking it,
one heap allocation per call (gpena/Bramble.jl#149). This ORs each mask's 64-bit chunk on the
fly instead, so the union is never materialized -- still proportional to the number of set
bits, still a whole-word skip wherever every mask's chunk is zero, and allocates nothing.

All `masks` must have the same length, which becomes `len`; the constructor throws a
`DimensionMismatch` otherwise, since a shorter mask would be read past its last word.

`offset` is added to every position the iteration yields, as for [`MarkedIndices`](@ref); the
reaction walk uses it to shift a leaf's positions into the parent vector. It applies to
iteration only. The masked dots (`space/dot_kernels.jl`) and the word accessors below read `chunks` and `len` and
never `offset`, so a union built with a non-zero offset must not reach them: only
`_reaction_marked` (postprocessing/reaction.jl) builds one, and it only iterates.
"""
struct MarkedIndicesUnion{N}
    chunks::NTuple{N, Vector{UInt64}}
    len::Int
    offset::Int
end

@inline MarkedIndicesUnion(chunks::NTuple{N, Vector{UInt64}}, len::Int) where {N} = MarkedIndicesUnion{N}(
    chunks, len, 0)

# The mask tuple is non-empty by type, so `(::Tuple{}, ::Int)` cannot match both this and the
# chunk constructor above.
@inline function MarkedIndicesUnion(masks::Tuple{BitVector, Vararg{BitVector, M}}, offset::Int = 0) where {M}
    len = length(masks[1])
    all(m -> length(m) == len, masks) || _throw_union_length_error(map(length, masks))
    return MarkedIndicesUnion{M + 1}(map(m -> m.chunks, masks), len, offset)
end

@noinline function _throw_union_length_error(lens::Tuple)
    throw(DimensionMismatch("MarkedIndicesUnion masks must have equal lengths, got $lens"))
end

# Word accessors for the masked dot bands (`_dot_masked_band`), the same three for both mask
# types. `_mask_word(mask, w)` returns the `w`-th 64-bit word of the mask: for a
# `MarkedIndicesUnion`, the OR of every marker's. `_mask_nwords(mask)` counts the words, and
# `_mask_length(mask)` gives the length of the index range the mask selects from.
#
# A tuple of word vectors counts as a mask too, whatever its array type: `BramblePolyesterExt`
# hands the words across `@batch` as `PtrArray`s. The OR is unrolled by recursion over the
# tuple, since `reduce` over an `ntuple` ran the masked `innerₕ` about 1.2x slower once the
# words were `PtrArray`s (gpena/Bramble.jl#473).
@inline _mask_word(chunks::Tuple{Any}, w::Int) = @inbounds chunks[1][w]
@inline function _mask_word(chunks::Tuple, w::Int)
    return @inbounds chunks[1][w] | _mask_word(Base.tail(chunks), w)
end
@inline _mask_word(mask::BitVector, w::Int) = @inbounds mask.chunks[w]
@inline _mask_word(mask::MarkedIndicesUnion, w::Int) = _mask_word(mask.chunks, w)

# One-based bit test of index `i` against any of those masks. `MarkedIndicesUnion` has no
# `getindex` by design (see its docstring), so this also spares collecting it into an
# indexable mask, which would allocate on every call.
@inline function _mask_bit(mask, i::Int)
    word = _mask_word(mask, ((i - 1) >> 6) + 1)
    return ((word >> ((i - 1) & 63)) & 0x1) != 0
end

@inline _mask_nwords(mask::BitVector) = length(mask.chunks)
@inline _mask_nwords(mask::MarkedIndicesUnion) = length(mask.chunks[1])

@inline _mask_length(mask::BitVector) = length(mask)
@inline _mask_length(mask::MarkedIndicesUnion) = mask.len

# The mask's own iterator over its set positions, for the serial host masked dot.
@inline _mask_indices(mask::BitVector) = MarkedIndices(mask)
@inline _mask_indices(mask::MarkedIndicesUnion) = mask

@inline function Base.iterate(
        m::MarkedIndicesUnion{N}, (chunk_idx, rest) = (0, zero(UInt64))
) where {N}
    nchunks = length(m.chunks[1])
    @inbounds while rest == zero(UInt64)
        chunk_idx += 1
        chunk_idx > nchunks && return nothing
        rest = _mask_word(m.chunks, chunk_idx)
    end
    i = m.offset + (chunk_idx - 1) * 64 + trailing_zeros(rest) + 1
    return i, (chunk_idx, rest & (rest - 1))
end

Base.IteratorSize(::Type{<:MarkedIndicesUnion}) = Base.SizeUnknown()
Base.eltype(::Type{<:MarkedIndicesUnion}) = Int
