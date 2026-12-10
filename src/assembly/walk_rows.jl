# walk_rows.jl: the walk over some of the grid's points (#884), moved out of
# `bilinear_traversal.jl`. It follows the walk's interior and boundary geometry there.

# --- a walk over some of the grid's points (#884) ---------------------------------- #
#
# A form on ghost spaces whose test closure reads only some padded rows (`polygon_spaces`
# reads the interior nodes) walks only the points writing those rows. The points are held
# line by line along axis 1, as ranges, so each region of the walk in
# bilinear_traversal.jl (the interior box, each boundary slab) is cut into pieces of whole ranges and each piece walked as the region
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
points read (`_ghost_walk`, ghost_form_construction.jl). `whole` when the closure reads every row, a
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

# The rows of one colour of the grid, the parity of their zero-based index sum (`0` red,
# `1` black, as `_rb_update!` reads it in gmg_smoothers.jl): the walk of a red-black sweep's
# product (`_mf_colour_mul!`). It visits every point and gathers only the colour's rows,
# stepping by 2 along axis 1 (`_mf_gather_rows!`), so it holds no lines and no bands: an
# isbits value, which a `CpuPolyester` task takes as it is.
struct _ColourRows
    colour::Int
end
@inline _walk_cut(w::_ColourRows) = w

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
# A `_WalkCut` or `_ColourRows` carries no `bands`: a `_WalkCut` is built only for the band
# pass and reaches only `_mf_visit_band!`, and a colour walk holds no bands. This method gives
# the even split so inference sees no field miss.
@inline _cut_starts(::Union{_WalkCut, _ColourRows}, ::Int, ::Int) = _NO_STARTS
const _NO_STARTS = Int[]

# The band axis of a cut walk's replay (`_sweep_bilinear!`): its unit's row reach `span`.
struct _CutAxis
    span::Int
end

# The walked leaf `sp` with the walk `w` it is cut to, or `sp` itself.
struct _RowRestricted{S, W <: Union{_WalkRows, _WalkCut, _ColourRows}}
    space::S
    walk::W
end
# The leaf cut to a list of rows (`_WalkRows`, `_WalkCut`), which holds `points`, `rows` and
# `starts`, as a `_ColourRows` does not. The methods that read those fields take this type,
# so that inference does not follow a colour walk into them.
const _CutRestricted = _RowRestricted{<:Any, <:Union{_WalkRows, _WalkCut}}
@inline _restrict_walk(sp, ::Nothing) = sp
@inline _restrict_walk(sp, w::Union{_WalkRows, _WalkCut, _ColourRows}) = _RowRestricted(sp, w)

# The leaf a walk is cut from, and `f(I)` for each point `I` of `region` the walk keeps:
# all of them on a whole leaf, the pieces of a cut one (`_each_piece`) in the region's
# order. The `CpuThreaded` sweeps' bands go through it (`_static_cut_band_colour!`).
@inline _unwalk(sp) = sp
@inline _unwalk(rsp::_RowRestricted) = rsp.space
# The points a walk keeps: every one on a whole leaf or a colour walk, the walk's lines on
# a cut one.
@inline _walk_points(_) = nothing
@inline _walk_points(rsp::_CutRestricted) = rsp.walk.points
@inline function _each_walked(f::F, _, region::CartesianIndices) where {F}
    for I in region
        f(I)
    end
    return nothing
end
@inline function _each_walked(f::F, rsp::_CutRestricted, region::CartesianIndices) where {F}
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
# The whole region in one visit, for a walk that keeps every point.
@inline _visit_pieces!(visit::V, sink, term, wsp, mesh_markers, lin_indices,
    region::CartesianIndices, ::Nothing, row_offset::Int, col_offset::Int) where {V} = visit(
    sink, term, wsp, mesh_markers, lin_indices, region, row_offset, col_offset)
