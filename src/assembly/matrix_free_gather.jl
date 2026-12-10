# matrix_free_gather.jl

# The gathered interior: row-by-row stencils for an action sink's units, split out of
# `matrix_free.jl`. The cached geometry they read is in matrix_free_geometry.jl.

# --- The gathered interior ---------------------------------------------------------- #
#
# The scatter in matrix_free.jl adds each entry into its row as its point is walked. A row
# collects its entries from several points (`⟨D₋u, D₋v⟩` writes rows `I` and `I - e`), and
# two consecutive points write one row, so the loop carries a dependence through `y`. An action sink's unit
# walks its interior the other way round. Each row `R` sums its own entries, from the points
# `P = R - o_v` of their test offsets `o_v` (trial offsets, for a pair's transposed half),
# and adds the sum into `y[R]` once, with one Dirichlet test, in a loop along axis 1.
#
# A row reads a point's stencil once per distinct offset. Along axis 1 it also reads, for
# `D₋ₓ`, the point the previous row read, so the line carries each point's stencil to the
# next row and evaluates every point once (`_mf_line_stencils`). On #428's form over graded
# 512² and 64³ grids, the `D₋ₓ` unit took 1.15 ms scattered, 0.58 gathered row by row and
# 0.27 carried (64³: 0.67, 0.64 and 0.37). Units sharing no point along axis 1 (`innerₕ`,
# `D₋` along another axis) ran the same either way, so every line carries.
#
# Every entry of a point of the interior box (the points `visit_bilinear_stencil` walks
# unguarded) is gathered, and the boundary shell is still scattered. A row at least twice the
# margin from every face takes all its entries from interior points, unguarded; a row nearer
# a face tests each point against the box. The entries of a stencil are indexed by their
# place in it, read off the first interior point: so a unit gathers only when its stencil has
# the same short list of entries everywhere (`_mf_gathers`). Other units, and grids too
# small to peel, keep the scatter. A unit whose weights the operator's cached geometry
# answers gathers its shell too (see "The cached geometry" in matrix_free_geometry.jl).
# Each row's sum is the same whichever loop computed it, and the serial walk and every band of the fused sweep gather it, so the
# threaded product stays bitwise the serial one.

# Whether a unit's interior can be gathered (see above): a sum asks each of its terms, and a
# term must have at most `_MF_GATHER_ENTRIES` entries by `_mf_entries`.
@inline _mf_gathers(op::OperatorAdd) = _mf_gathers(op.left_op) && _mf_gathers(op.right_op)
@inline _mf_gathers(term) = _mf_entries(term) <= _MF_GATHER_ENTRIES

# A row's sum is unrolled over the stencil's entries. Two entries share one evaluation of
# their point only when the compiler sees the stencil whole. A sum under a product (its
# stencil's length depends on the point, so it is boxed) or a long nested stencil does not
# get that. On a 40×41 grid `innerₕ(L(u), L(v))` with `L = D₋ₓD₊ₓ + D₋ᵧD₊ᵧ` (36 entries) took
# 10 s to compile its first product and 4.5 times the scatter's time and bytes after, and
# `innerₕ(D₋ₓD₊ₓu, D₋ᵧD₊ᵧv)` (16 entries, unboxed) took 1 s to compile against 0.06 s. A tap
# over another tap re-evaluates its operand out of line (`_reevaluated_shift`,
# ast/common.jl), so its entries share nothing either. On a 200×201 grid the gather ran
# `innerₕ(D₋ₓD₊ₓD₋ᵧu, v)` 5 times slower than the scatter, and `innerₕ(D₋ₓ(κD₊ₓu), v)` 1.1
# times, while `innerₕ(D₋ₓ(κu), D₋ₓv)` ran in 0.75 of it. So the gather takes a tap over a
# leaf or a scaled leaf, a scale, and a product, up to 9 entries (`inner₊(∇ₕu, ∇ₕv)` has 4, a
# 3-tap average on both sides 9). Everything else, including a nested tap, a region
# restriction (an empty stencil outside its region), an interpolation (rows and columns
# named through `locate_cell`) and a shift, keeps the scatter. Answered from the node types
# alone: it folds to a constant, and a unit that scatters never compiles the gather.
const _MF_GATHER_ENTRIES = 9
const _MF_LONG = 1 << 20
_mf_entries(::_AnyLeaf) = 1
_mf_entries(op::TappedNode) = length(_stencil_taps(op)) * _mf_tapped(op.inner_op)
_mf_entries(op::_Scale) = _mf_entries(op.inner_op)
_mf_entries(op::BilinearProduct) = min(_mf_entries(op.left_op) * _mf_entries(op.right_op), _MF_LONG)
_mf_entries(_) = _MF_LONG
# The operand of a tap: a leaf, or a scaled one, counts one entry; anything else is long.
_mf_tapped(::_AnyLeaf) = 1
_mf_tapped(op::_Scale) = _mf_tapped(op.inner_op)
_mf_tapped(_) = _MF_LONG

# A serial unit: the interior gathered and the shell scattered, or, when it cannot be
# gathered, `visit_bilinear_stencil`'s scatter. Whether it gathers is a type, not a `Bool`:
# a `false` argument still lets inference reach the gather, and on a long stencil (a
# product of two nested differences, hundreds of entries) its unrolled rows took minutes to
# compile for a unit that never runs them.
@inline _mf_walk!(s, term, sp, ro::Int, co::Int, ::Val{false}) = (
    visit_bilinear_stencil(s, term, sp, ro, co); nothing)
@inline function _mf_walk!(s, term::TERM, sp, ro::Int, co::Int, ::Val{true}) where {TERM}
    leaf = _unwalk(sp)
    grid_inds = indices(mesh(leaf))
    if _peelable(axes(grid_inds), _stencil_margin(term))
        _mf_gather_unit!(
            s, term, leaf, ro, co, _full_range(last(axes(grid_inds))), _mf_live_lines(sp))
        _mf_whole(s.geom, term, leaf) || _mf_scatter_shell!(s, term, sp, ro, co)
    else
        visit_bilinear_stencil(s, term, sp, ro, co)
    end
    return nothing
end

# The updating unit of a red-black half-sweep (`_RBSink`, matrix_free.jl): the gather with
# the update store in place of `y`, which finishes every row. `_rb_sink_unit` picks only a
# unit the cached geometry answers, and a mesh moved since then makes the sweep throw first
# (stale weights), so the other branch, the colour product's walk then the update of every
# row of the colour as `_rb_update!` does it, is a guard no test mesh reaches. The
# `Val{false}` method exists only so that the code compiles, and never runs: the updating
# unit always gathers (`_rb_sink_unit` checks `_mf_gathers`).
@inline function _mf_rb_walk!(s::_RBSink, term, sp, ro::Int, co::Int, ::Val{false})
    visit_bilinear_stencil(s.action, term, sp, ro, co)
    _mf_rb_rows!(s, sp, ro)
    return nothing
end
@inline function _mf_rb_walk!(s::_RBSink, term, sp, ro::Int, co::Int, ::Val{true})
    leaf = _unwalk(sp)
    grid_inds = indices(mesh(leaf))
    a = s.action
    ev = _mf_evaluator(a.geom, term, leaf)
    if ev === nothing || !_peelable(axes(grid_inds), _stencil_margin(term)) ||
       isempty(_mf_whole_box(ev, map(_full_range, axes(grid_inds))))
        _mf_walk!(a, term, sp, ro, co, Val(true))
        _mf_rb_rows!(s, sp, ro)
    else
        _mf_gather!(s.store, a.x, a.α, a.mask, a.geom, term, leaf, ro, co, Val(false),
            _full_range(last(axes(grid_inds))), _mf_live_lines(sp))
    end
    return nothing
end

# `x[q] += dinv[q] * (b[q] - r[q])` on the live rows of the colour, in the line order of
# `_mf_gather_rows!`.
@inline function _mf_rb_rows!(s::_RBSink, sp, ro::Int)
    st, mask = s.store, s.action.mask
    grid_inds = indices(mesh(_unwalk(sp)))
    lin = LinearIndices(grid_inds)
    ax = map(_full_range, axes(grid_inds))
    r1 = first(ax)
    @inbounds for J in CartesianIndices(Base.tail(ax))
        i0 = first(r1) +
             mod(first(r1) - 1 + sum(Tuple(J); init = 0) - length(J) - s.colour, 2)
        for i in i0:2:last(r1)
            q = lin[CartesianIndex(i, Tuple(J)...)] + ro
            _mf_live(mask, q) && (st.x[q] += st.dinv[q] * (st.b[q] - st.r[q]))
        end
    end
    return nothing
end

# What a walked space `sp` cuts a unit to. A cut walk (`_RowRestricted`) gives the rows the
# gather keeps, the points the walk visits (`_GridLines`), and a band's slices moved to
# balance those points (`_walk_own`); a whole leaf gives `nothing`, `nothing` and the band's
# own slices. A cut walk gathers its rows and scatters its points of the shell. Each row it
# keeps takes every entry, from the box's points and from the shell's, each of which is a
# point of the walk.
@inline _mf_live_lines(_) = nothing
@inline _mf_live_lines(rsp::_RowRestricted) = rsp.walk.rows
@inline _mf_walked_lines(_) = nothing
@inline _mf_walked_lines(rsp::_RowRestricted) = rsp.walk.points
@inline _mf_own(_, own::UnitRange{Int}) = own
@inline _mf_own(rsp::_RowRestricted, own::UnitRange{Int}) = _walk_own(rsp.walk, own)
# A colour walk (`_ColourRows`) gives itself for the rows, every point, and the band's own
# slices: its rows are a stride of every line, not a list of ranges.
@inline _mf_live_lines(rsp::_RowRestricted{<:Any, _ColourRows}) = rsp.walk
@inline _mf_walked_lines(::_RowRestricted{<:Any, _ColourRows}) = nothing
@inline _mf_own(::_RowRestricted{<:Any, _ColourRows}, own::UnitRange{Int}) = own

# `visit_bilinear_stencil`'s boundary shell alone, on a cut walk its points alone, each slab
# cut into the walk's pieces. It reads the leaf through its walk state (`_walk_space`).
@noinline function _mf_scatter_shell!(s::SINK, term::TERM, sp, ro::Int, co::Int) where {SINK, TERM}
    leaf = _unwalk(sp)
    bound, mesh_markers = _mf_bind_walk(term, leaf)
    wsp = _walk_space(leaf, TERM)
    pts = _mf_walked_lines(sp)
    grid_inds = indices(mesh(leaf))
    lin_indices = LinearIndices(grid_inds)
    @inbounds for slab in _boundary_shell_slabs(axes(grid_inds), _stencil_margin(term))
        _visit_pieces!(_visit_guarded_region!, s, bound, wsp, mesh_markers, lin_indices,
            slab, pts, ro, co)
    end
    return nothing
end

# The rows whose last index lies in `cut`, gathered: an entry's own row, and a pair's
# transposed row at the transposed block's origin `co + dr`, reading `x` at `ro + dc`.
# `live` (`_GridLines`) keeps the rows of a cut walk only, or is `nothing`.
@inline function _mf_gather_unit!(
        s::ActionSink, term, sp, ro::Int, co::Int, cut::UnitRange{Int}, live = nothing)
    _mf_gather!(s.y, s.x, s.α, s.mask, s.geom, term, sp, ro, co, Val(false), cut, live)
    return nothing
end

@inline function _mf_gather_unit!(
        s::_PairActionSink, term, sp, ro::Int, co::Int, cut::UnitRange{Int}, live = nothing
)
    s.half != 2 &&
        _mf_gather!(s.y, s.x, s.α1, s.mask, s.geom, term, sp, ro, co, Val(false), cut, live)
    if s.half != 1
        _mf_gather!(s.y, s.x, s.α2, s.mask, s.geom, term, sp, co + s.dr, ro + s.dc,
            Val(true), cut, live)
    end
    return nothing
end

# `rs` and `cs` shift a row and a column of the walked grid into the matrix; `Val(true)`
# swaps the roles of the trial and test offsets (a pair's transposed half). Each line along
# axis 1 is unguarded where it and every row on it lie at least `2 * margin` from every
# face, guarded elsewhere. The entries' offsets are read here, in the function the rows'
# loop is compiled into, so that they are constants there. Weights are live. When the
# operator's cached geometry `geom` answers the term (`_mf_evaluator`), they come from it
# instead, over every point with a stencil (`_mf_whole_box`), and no shell is left to scatter.
# The stencils read a ghost space as the walk does (`_walk_space`): through its walk state.
@noinline function _mf_gather!(
        y, x, α, mask, geom, term::TERM, sp0, rs::Int, cs::Int, tr::Val,
        cut::UnitRange{Int}, live = nothing
) where {TERM}
    Ωₕ = mesh(sp0)
    bound, mesh_markers = _mf_bind_walk(term, sp0)
    sp = _walk_space(sp0, TERM)
    grid_inds = indices(Ωₕ)
    lin = LinearIndices(grid_inds)
    margin = _stencil_margin(term)
    ax = map(_full_range, axes(grid_inds))
    rows = (Base.front(ax)..., intersect(last(ax), cut))
    ev = _mf_evaluator(geom, term, sp0)
    if ev === nothing
        box = CartesianIndices(map(r -> _interior_range(r, margin), ax))
        isempty(box) && return nothing
        I0 = first(box)
        offs = entry_offsets(local_stencil(bound, sp, I0, mesh_markers, lin[I0]))
        inner = map(r -> _interior_range(r, 2 * margin), ax)
        _mf_gather_rows!(
            (y, x, α, mask, bound, sp, mesh_markers, lin, offs, rs, cs, tr, nothing), box,
            rows, inner, live)
    else
        box = _mf_whole_box(ev, ax)
        isempty(box) && return nothing
        I0 = first(box)
        offs = entry_offsets(local_stencil(bound, sp, I0, mesh_markers, lin[I0]))
        inner = _mf_unguarded_rows(box, offs, tr)
        _mf_gather_rows!(
            (y, x, α, mask, bound, sp, mesh_markers, lin, offs, rs, cs, tr, ev), box, rows,
            inner, live)
    end
    return nothing
end

# The rows every one of whose entries' points lies in `box`: each axis of `box` narrowed by
# the entries' row offsets along it.
@inline function _mf_unguarded_rows(box::CartesianIndices{D}, offs, tr::Val) where {D}
    return ntuple(Val(D)) do d
        @inline
        os = map(o -> _mf_row_offset(o, tr)[d], offs)
        r = box.indices[d]
        (first(r) + maximum(os)):(last(r) + minimum(os))
    end
end

# The rows `rows` of `_mf_gather!`, with its arguments `args` and the evaluator last in them.
@inline function _mf_gather_rows!(args, box, rows, inner, ::Nothing)
    r1 = first(rows)
    c1 = intersect(r1, first(inner))
    lo1, hi1 = isempty(c1) ? (r1, 1:0) : (first(r1):(first(c1) - 1), (last(c1) + 1):last(r1))
    @inbounds for J in CartesianIndices(Base.tail(rows))
        if all(map(in, Tuple(J), Base.tail(inner)))
            for i in lo1
                _mf_guarded_row!(args..., box, CartesianIndex(i, Tuple(J)...))
            end
            _mf_gather_line!(args..., c1, J)
            for i in hi1
                _mf_guarded_row!(args..., box, CartesianIndex(i, Tuple(J)...))
            end
        else
            for i in r1
                _mf_guarded_row!(args..., box, CartesianIndex(i, Tuple(J)...))
            end
        end
    end
    return nothing
end

# The rows of a cut walk (`live`) among `rows`: each range of a line cut to them, then split
# as above into its rows nearer a face, guarded, and its unguarded run.
@inline function _mf_gather_rows!(args, box, rows, inner, live::_GridLines)
    r1 = first(rows)
    i1 = first(inner)
    @inbounds for J in CartesianIndices(Base.tail(rows))
        l = live.lines[J]
        unguarded = all(map(in, Tuple(J), Base.tail(inner)))
        for t in live.ptr[l]:(live.ptr[l + 1] - 1)
            g = max(first(r1), live.lo[t]):min(last(r1), live.hi[t])
            c = unguarded ? intersect(g, i1) : 1:0
            if isempty(c)
                for i in g
                    _mf_guarded_row!(args..., box, CartesianIndex(i, Tuple(J)...))
                end
                continue
            end
            for i in first(g):(first(c) - 1)
                _mf_guarded_row!(args..., box, CartesianIndex(i, Tuple(J)...))
            end
            _mf_gather_line!(args..., c, J)
            for i in (last(c) + 1):last(g)
                _mf_guarded_row!(args..., box, CartesianIndex(i, Tuple(J)...))
            end
        end
    end
    return nothing
end

# The rows of one colour (`live`, `_ColourRows`) among `rows`: on each line every other row,
# from the line's first row of the colour, split as above into its rows nearer a face,
# guarded, and its unguarded run. The run carries no stencil from one row to the next, as
# two rows of a colour share no point along axis 1 (`_mf_gather_colour_line!`).
@inline function _mf_gather_rows!(args, box, rows, inner, live::_ColourRows)
    r1 = first(rows)
    c1 = intersect(r1, first(inner))
    @inbounds for J in CartesianIndices(Base.tail(rows))
        i0 = first(r1) +
             mod(first(r1) - 1 + sum(Tuple(J); init = 0) - length(J) - live.colour, 2)
        if !isempty(c1) && all(map(in, Tuple(J), Base.tail(inner)))
            # The rows after the run start past its last one, or at its start when it is
            # empty: `last` of an empty stride is `last(c1)`, which skips a row.
            s = first(c1) + mod(first(c1) - i0, 2)
            run = s:2:last(c1)
            for i in i0:2:(s - 1)
                _mf_guarded_row!(args..., box, CartesianIndex(i, Tuple(J)...))
            end
            _mf_gather_colour_line!(args..., run, J)
            for i in (s + 2 * length(run)):2:last(r1)
                _mf_guarded_row!(args..., box, CartesianIndex(i, Tuple(J)...))
            end
        else
            for i in i0:2:last(r1)
                _mf_guarded_row!(args..., box, CartesianIndex(i, Tuple(J)...))
            end
        end
    end
    return nothing
end

# The unguarded rows `run` (a stride of 2) of the line `J`, each row's stencils evaluated
# afresh, with the line's evaluator built once.
@inline function _mf_gather_colour_line!(
        y, x, α, mask, term, sp, mesh_markers, lin, offs, rs::Int, cs::Int, tr::Val, ev,
        run::StepRange{Int, Int}, J::CartesianIndex
)
    isempty(run) && return nothing
    ev = _mf_line_evaluator(ev, offs, tr, J)
    for i in run
        R = CartesianIndex(i, Tuple(J)...)
        st = _mf_line_stencils(nothing, ev, term, sp, mesh_markers, lin, offs, R, tr)
        _mf_row_sum!(y, x, α, mask, lin, offs, st, R, rs, cs, tr)
    end
    return nothing
end

# The unguarded rows `c1` of the line `J`, each point's stencil carried to the next row.
@inline function _mf_gather_line!(
        y, x, α, mask, term, sp, mesh_markers, lin, offs, rs::Int, cs::Int, tr::Val, ev,
        c1::UnitRange{Int}, J::CartesianIndex
)
    isempty(c1) && return nothing
    ev = _mf_line_evaluator(ev, offs, tr, J)
    R = CartesianIndex(first(c1), Tuple(J)...)
    st = _mf_line_stencils(nothing, ev, term, sp, mesh_markers, lin, offs, R, tr)
    _mf_row_sum!(y, x, α, mask, lin, offs, st, R, rs, cs, tr)
    for i in (first(c1) + 1):last(c1)
        R = CartesianIndex(i, Tuple(J)...)
        st = _mf_line_stencils(st, ev, term, sp, mesh_markers, lin, offs, R, tr)
        _mf_row_sum!(y, x, α, mask, lin, offs, st, R, rs, cs, tr)
    end
    return nothing
end

# The row offset of an entry `(off_u, off_v)`: `off_v`, or `off_u` for a transposed half.
@inline _mf_row_offset(o, ::Val{TR}) where {TR} = TR ? o[1] : o[2]
@inline _mf_col_offset(o, ::Val{TR}) where {TR} = TR ? o[2] : o[1]

# The first entry whose row offset is `o` moved one point back along axis 1, or 0: the entry
# whose point, on the previous row of a line, is the point of `o` on this one. Foldable, so
# that over constant offsets it is answered when the line's loop is compiled.
Base.@assume_effects :foldable function _mf_behind(offs, o, tr::Val)
    t = ntuple(k -> k == 1 ? o[1] - 1 : o[k], Val(length(o)))
    for j in 1:length(offs)
        _mf_row_offset(offs[j], tr) == t && return j
    end
    return 0
end

# The weights of the stencil at each entry's point `R - o_row`, in entry order, unrolled so
# that each entry's offsets are constants and two entries at one point share its evaluation.
# A stencil the previous row of the line evaluated (`prev`, `nothing` on a line's first row)
# is taken from it. The points lie in the interior box, so every read is in bounds.
#
# On a ghost space an entry at the point of an earlier one takes that entry's stencil, so
# each point is evaluated once: its evaluation holds the absent-read check, a call that may
# throw, which the compiler does not merge (#884; `innerₕ(Dcₓ(u), v)` on `polygon_spaces`,
# two entries at one point, 3.4 against 2.8 ns per row). Elsewhere it merges them, and a
# plain space keeps the `ntuple` (the same form on a plain 200×201 grid, 1.42 against
# 1.65 ns).
@inline function _mf_line_stencils(prev, ev, term, sp, mesh_markers, lin, offs, R, tr::Val)
    return ntuple(Val(length(offs))) do k
        @inline
        o = _mf_row_offset(offs[k], tr)
        j = prev === nothing ? 0 : _mf_behind(offs, o, tr)
        if j == 0
            _mf_line_weights(ev, term, sp, R, o, mesh_markers, lin, offs, tr)
        else
            prev[j]
        end
    end
end
@inline _mf_line_stencils(prev, ev, term, sp::_GhostSpace, mesh_markers, lin, offs, R,
    tr::Val) = _mf_line_stencils_once(prev, ev, term, sp, mesh_markers, lin, offs, R, tr)

# Generated so that entry `k` names the earlier ones; the choices fold, as the offsets are
# constants where the line is compiled.
@generated function _mf_line_stencils_once(
        prev, ev, term, sp, mesh_markers, lin, offs::Tuple, R, tr::Val)
    N = fieldcount(offs)
    body = Expr(:block, Expr(:meta, :inline))
    ws = [Symbol(:w, k) for k in 1:N]
    for k in 1:N
        o, j, f = Symbol(:o, k), Symbol(:j, k), Symbol(:f, k)
        push!(body.args, :($o = _mf_row_offset(offs[$k], tr)))
        push!(body.args, :($j = prev === nothing ? 0 : _mf_behind(offs, $o, tr)))
        push!(body.args, :($f = _mf_first_at(offs, $o, tr)))
        w = :(_mf_line_weights(ev, term, sp, R, $o, mesh_markers, lin, offs, tr))
        for e in (k - 1):-1:1
            w = :($f == $e ? $(ws[e]) : $w)
        end
        push!(body.args, :($(ws[k]) = $j != 0 ? prev[$j] : $w))
    end
    push!(body.args, :(return ($(ws...),)))
    return body
end

# Row `R` from its points' stencils `st`: entry `k` is `st[k][k]` times `x` at its column.
@inline function _mf_row_sum!(y, x, α, mask, lin, offs, st, R, rs::Int, cs::Int, tr::Val)
    T = eltype(y)
    terms = ntuple(Val(length(offs))) do k
        @inline
        P = R - CartesianIndex(_mf_row_offset(offs[k], tr))
        @inbounds c = lin[P + CartesianIndex(_mf_col_offset(offs[k], tr))] + cs
        @inbounds convert(T, st[k][k] * x[c])
    end
    _mf_add_row!(y, α, mask, @inbounds(lin[R]) + rs, foldl(+, terms))
    return nothing
end

# Row `R` of a line nearer a face, entry by entry: an entry whose point lies outside the
# interior box `box` adds zero, since the shell scatters it. The same sum as `_mf_row_sum!`
# over the entries kept.
@inline function _mf_guarded_row!(
        y, x, α, mask, term, sp, mesh_markers, lin, offs, rs::Int, cs::Int, tr::Val, ev,
        box, R::CartesianIndex
)
    T = eltype(y)
    terms = ntuple(Val(length(offs))) do k
        @inline
        P = R - CartesianIndex(_mf_row_offset(offs[k], tr))
        P in box || return zero(T)
        @inbounds begin
            w = _mf_point_weights(ev, term, sp, P, mesh_markers, lin, offs)[k]
            c = lin[P + CartesianIndex(_mf_col_offset(offs[k], tr))] + cs
            return convert(T, w * x[c])
        end
    end
    _mf_add_row!(y, α, mask, @inbounds(lin[R]) + rs, foldl(+, terms))
    return nothing
end

# `α * acc` added into `y[row]`, a live row; a Dirichlet row is rewritten with its own value,
# so the loop keeps no branch. `mul!` checked `y` against the matrix's size.
@inline function _mf_add_row!(y, α, mask, row::Int, acc)
    @inbounds yr = y[row]
    @inbounds y[row] = ifelse(_mf_live(mask, row), yr + α * acc, yr)
    return nothing
end
