# marker_masks.jl

# Per-marker masks: the union of the labelled regions as a `BitVector` or a lazy
# `MarkedIndicesUnion`. Moved out of `space/inner_product.jl`.

@inline function _combined_mask(Ωₕ, markers::NTuple{1, Symbol})
    return index_in_marker(Ωₕ, markers[1])
end

# `N > 1`: the stored per-marker masks are combined by union into a fresh `BitVector`, since
# a sum (unlike `Rₕ!`'s per-marker write) must not double-count a point two markers both
# cover. `N == 1` above skips this allocation, since the mesh's own stored mask can be read
# directly without being unioned with anything.
#
# `dirichlet_bc!` (assembly/dirichlet_constraints.jl) is the other caller of this exact function,
# and its `SparseMatrixCSC` path needs random-access `getindex` on the result (`index_in_marker[j]`
# for an arbitrary column `j`, not a walk), which a lazy union can't offer without also
# duplicating `BitVector`'s own bit-indexing math. So this stays eager; `_combined_marked_indices`
# below is the allocation-free replacement (gpena/Bramble.jl#149) for its caller
# `inner₊(..., ::Val{S})`, which only walks the result instead of indexing into it.
function _combined_mask(Ωₕ, markers::NTuple{N, Symbol}) where {N}
    mask = copy(index_in_marker(Ωₕ, markers[1]))
    for k in 2:N
        mask .|= index_in_marker(Ωₕ, markers[k])
    end
    return mask
end

# The same union written into `dest`, a `BitVector` the caller keeps between calls (the
# Dirichlet scratch of a form's cache, assembly/bilinear.jl), so a warm call builds
# nothing (gpena/Bramble.jl#994). Word by word over the stored masks' chunks: they share
# `dest`'s length, and a `BitVector`'s unused tail bits are zero, so the OR keeps them so.
function _combined_mask!(dest::BitVector, Ωₕ, markers::NTuple{N, Symbol}) where {N}
    masks = map(m -> index_in_marker(Ωₕ, m), markers)
    d = dest.chunks
    @inbounds for k in eachindex(d)
        d[k] = mapreduce(m -> m.chunks[k], |, masks)
    end
    return dest
end

@inline function _combined_marked_indices(Ωₕ, markers::NTuple{1, Symbol})
    return index_in_marker(Ωₕ, markers[1])
end

# `N > 1`: its caller `inner₊(..., ::Val{S})` (space/inner_product.jl) only walks the result and never indexes
# into it, so the union can stay a lazy `MarkedIndicesUnion` (utils/marked_indices.jl)
# instead of a freshly allocated `BitVector` -- unlike `_combined_mask` above
# (gpena/Bramble.jl#149).
@inline function _combined_marked_indices(Ωₕ, markers::NTuple{N, Symbol}) where {N}
    return MarkedIndicesUnion(ntuple(k -> index_in_marker(Ωₕ, markers[k]), Val(N)))
end
