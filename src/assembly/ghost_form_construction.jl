# ghost_form_construction.jl: building a form on ghost spaces: `form`, the guarded walk, the
# conflict moves, and the maps that reduce the padded matrix and lift the load. The form
# types stay in `ghost_assembly.jl`, which also describes the whole design; the assembly
# that runs these maps is in `ghost_assembly_bilinear.jl` and `ghost_assembly_linear.jl`.

# --- Construction -------------------------------------------------------------------- #

function form(Wₕ::GhostGridSpace, Vₕ::GhostGridSpace, f::F) where {F}
    Vₕ.rows.trial_only && _throw_polygon_trial_as_test()
    _check_ghost_host(Wₕ)
    _check_ghost_host(Vₕ)
    _check_same_ghosts(Wₕ, Vₕ)
    a = form(padded_space(Wₕ), padded_space(Vₕ), f)
    # A rank-one term makes `a` a `RankOneForm`, whose parts are reduced one by one; behind
    # an inference barrier as in `form`, so a form without one still infers.
    if a isa RankOneForm
        (Wₕ.rows.polygon || Vₕ.rows.polygon) && _throw_polygon_rank_one()
        return Base.inferencebarrier(_ghost_rank_one_form)(Wₕ, Vₕ, a)  # rank_one.jl
    end
    return _ghost_bilinear_form(Wₕ, Vₕ, a)
end

# The ghost form of `a`, a form on the padded spaces of `Wₕ` and `Vₕ`.
function _ghost_bilinear_form(Wₕ::GhostGridSpace, Vₕ::GhostGridSpace, a::BilinearForm)
    walk = _ghost_walk(Vₕ, a)
    maps = _ghost_maps(Wₕ, Vₕ, a, walk)
    return GhostBilinearForm(a, Wₕ, Vₕ, Base.front(maps)...,
        _RowsDirichlet((Vₕ, Wₕ), last(maps)), walk)
end
function _ghost_bilinear_form(Wₕ::_CompositeClosure, Vₕ::_CompositeClosure,
        a::BilinearForm)
    _has_trial_only(Vₕ) && _throw_polygon_trial_as_test()
    return GhostCompositeBilinearForm(a, Wₕ, Vₕ, _ghost_maps(Wₕ, Vₕ, a)...)
end

# The part of the padded grid a form on `Vₕ` walks (#884): the rows its test closure reads,
# those with a stored entry in `E_v` (on `polygon_spaces`, the interior nodes), the points
# whose stencil writes one of them, each such row moved back by every test offset of the
# form (`_row_bounds`, the reach the threaded assembly colours by), and the columns those
# points read, within the form's margin of one (on another trial mesh, every trial padded
# point, #1576). A row of `A_pad` that no column of `E_v` reads drops out of the reduction,
# so `A_pad` stores these rows only, and the rows the walked points reach beyond them.
#
# The whole grid is walked (`whole`) by a form naming its rows by interpolation, and one
# whose walk would keep more than 7/8 of the points: cut into pieces, a walk costs 5 to 9%
# more per point than whole (a Robin ghost box on 200×201 points, whose four absent corners
# no column of `E_v` reads). A threaded policy cuts its bands to the walk's points
# (`_sweep_bilinear!`, `_mf_visit_band!`).
function _ghost_walk(Vₕ::GhostGridSpace, a::BilinearForm)
    grid = indices(mesh(padded_space(Vₕ)))
    none = _GridLines(grid, LinearIndices(Base.tail(axes(grid))), Int[], Int[], Int[])
    whole = _WalkRows(true, none, none, none, UInt64(0), Int[], Vector{Int}[])
    _has_test_interp(a.ast) && return whole
    cp = SparseArrays.getcolptr(Vₕ.Et)
    live = BitVector(undef, length(grid))
    for i in eachindex(live)
        live[i] = cp[i + 1] > cp[i]
    end
    lo, hi = _row_bounds(a.ast)
    pts = _moved_mask(live, grid, CartesianIndices(map((l, h) -> (-h):(-l), lo, hi)))
    8 * count(pts) > 7 * length(grid) && return whole
    # The columns are trial padded points, read by the trial closure. On another mesh than
    # the test one, a stencil's reach is not a box of offsets on the test grid (#1576): it
    # reads any trial padded point.
    tgrid = indices(mesh(a.trial_space))
    if _same_mesh(mesh(a.trial_space), mesh(padded_space(Vₕ)))
        m = _stencil_margin(a.ast)
        cols = _moved_mask(pts, grid, CartesianIndices(ntuple(_ -> (-m):m, length(lo))))
    else
        cols = trues(length(tgrid))
    end
    rows = _GridLines(live, grid)
    walked = pts == live ? rows : _GridLines(pts, grid)
    salt = UInt64(objectid(rows.ptr))
    len = last(size(grid))
    cum = cumsum(vec(sum(reshape(pts, :, len); dims = 1)))
    starts = _band_starts(cum, min(Threads.nthreads(), len))
    # The replay's bands for each span up to the form's row reach along the last axis.
    bands = map(1:(last(hi) - last(lo) + 1)) do span
        nb = _band_count(len, span, Threads.nthreads())
        return nb == 0 ? Int[] : _balanced_starts(cum, nb, span)
    end
    return _WalkRows(false, walked, rows, _GridLines(cols, tgrid), salt, starts, bands)
end

# The band starts `_walk_own` reads: `starts[a]`, for `a` the first slice of band `b` of the
# even split of the last axis into `nbands`, is the first slice of balanced band `b`
# (`_balanced_starts`, with `cum` the walked points counted up to each slice); every other
# entry is its own index.
function _band_starts(cum::Vector{Int}, nbands::Int)
    len = length(cum)
    starts = collect(1:(len + 1))
    balanced = _balanced_starts(cum, nbands, 1)
    for b in 2:nbands
        starts[first(_band_range(1:len, nbands, b))] = balanced[b]
    end
    return starts
end

# The points `I + o` of `grid`, for `I` set in `mask` and `o` in `steps`.
function _moved_mask(mask::BitVector, grid::CartesianIndices, steps::CartesianIndices)
    moved = falses(length(mask))
    lin = LinearIndices(grid)
    for I in grid
        mask[lin[I]] || continue
        for o in steps
            I + o in grid && (moved[lin[I + o]] = true)
        end
    end
    return moved
end

# The padded matrix of `a` over the walk `walk` (`nothing` on a composite, the whole grid),
# the map of its reduction and the map of `A_pad d_u`, and whether a tested row reads a
# conflict node: a move is made for each such entry and none other. All of it hangs on the
# pattern of `A_pad`, which `assemble!` refills in place.
function _ghost_maps(Wₕ::_GhostSide, Vₕ::_GhostSide, a::BilinearForm, walk = nothing)
    _check_ghost_eltype(_matrix_eltype(a, a.ast))
    # A `SparseMatrixCSC`, by `_check_ghost_host`.
    A_pad = _allocate_walked(a, a.ast, _cut_walk(walk))::SparseMatrixCSC
    moves = _exterior_moves(Wₕ, Vₕ, A_pad)
    src, dst, coef, colptr, rowval = _ghost_reduction_map(
        backend(Vₕ), A_pad, Vₕ.E, Wₕ.E, moves)
    liftptr, liftsrc, liftcol = _ghost_lift_map(backend(Vₕ), A_pad, _affine_support(Wₕ),
        moves)
    return (A_pad, src, dst, coef, colptr, rowval, liftptr, liftsrc, liftcol,
        !isempty(moves[1]))
end

# The moves of the entries of `A_pad` at conflict columns, `(k, j, s)`: stored entry `k`, at
# a tested row `i` and a conflict column, enters the reduction as `s` times an entry at
# column `j` (polygon_space.jl). There are none on a space without a polygon trial side.
const _Moves = Tuple{Vector{Int}, Vector{Int}, Vector{Int}}
_exterior_moves(::_GhostSide, ::_GhostSide, ::SparseMatrixCSC) = (Int[], Int[], Int[])

# The reach guard and the moves on a polygon_spaces trial side.
# With the test space of polygon_spaces as trial side, every exterior node is unclosed.
# A tested row (one `E_v` reads) may read an exterior node only at a diagonal neighbour the
# (3.2) extension gives. An entry at an unclosed node, or at an extended one off the
# diagonals, is a stencil wider than the scheme's, and throws. An entry `a` of row `i` at a
# conflict node `i + (sx, sy)` moves onto the reader's own (3.2) row: `+a` at `i + (sx, 0)`
# and `i + (0, sy)`, the two Γ corners, and `−a` at `i`.
function _exterior_moves(Wₕ::GhostGridSpace, Vₕ::GhostGridSpace, A_pad::SparseMatrixCSC)
    moves = (Int[], Int[], Int[])
    Wₕ.rows.polygon || return moves
    _polygon_moves!(moves, Wₕ.rows, npoints(mesh(Wₕ), Tuple),
        SparseArrays.getcolptr(Vₕ.Et), A_pad, 0, 0)
    return moves
end

# On composites, each polygon component of the trial side is read over its column block of
# `A_pad`, against every row block of the test side: a row `i` of the block at `roff` is
# the node `i - roff` of every component, as the column `j` of the block at `coff` is node
# `j - coff`; all components share one padded grid (`_check_composite_ghosts`).
function _exterior_moves(Wₕ::_CompositeClosure, Vₕ::_CompositeClosure,
        A_pad::SparseMatrixCSC)
    moves = (Int[], Int[], Int[])
    cp = SparseArrays.getcolptr(Vₕ.Et)
    for (C, _, coff) in _padded_leaves(Wₕ.space), (_, _, roff) in _padded_leaves(Vₕ.space)

        C.rows.polygon || continue
        _polygon_moves!(moves, C.rows, npoints(mesh(C), Tuple), cp, A_pad, coff, roff)
    end
    return moves
end

# The reach guard and the moves of the entries of `A_pad` in the rows `roff + 1:roff + n`
# and the columns `coff + 1:coff + n`, `n` the nodes of the grid `shape` and `rows` the
# masks of the trial component of the columns; a move's columns are nodes of that block.
function _polygon_moves!(moves::_Moves, rows::_RowsDirichlet, shape::Tuple,
        cp::AbstractVector{<:Integer}, A_pad::SparseMatrixCSC, coff::Int, roff::Int)
    un, ext, cf = rows.unclosed, rows.extended, rows.conflict
    car = CartesianIndices(shape)
    lin = LinearIndices(car)
    rv = rowvals(A_pad)
    for j in 1:length(car)
        (un[j] || ext[j]) || continue
        for k in nzrange(A_pad, coff + j)
            i = rv[k] - roff
            1 <= i <= length(car) || continue        # a row of another test block
            cp[roff + i + 1] > cp[roff + i] || continue   # a row no test function reads
            un[j] && _throw_polygon_reach(car[i], car[j])
            sx, sy = Tuple(car[j] - car[i])
            abs(sx) == 1 && abs(sy) == 1 || _throw_polygon_reach(car[i], car[j])
            cf[j] || continue
            I = car[i]
            for (q, s) in ((lin[I[1] + sx, I[2]], 1), (lin[I[1], I[2] + sy], 1), (i, -1))
                (un[q] || ext[q]) && _throw_polygon_reach(car[i], car[j])
                push!(moves[1], k), push!(moves[2], coff + q), push!(moves[3], s)
            end
        end
    end
    return moves
end

@noinline function _throw_polygon_reach(I::CartesianIndex, J::CartesianIndex)
    throw(
        ArgumentError(
        "the form reads, in the equation of the interior node $(Tuple(I)), the exterior " *
        "node $(Tuple(J)), to which the trial space gives no value: only the trial space " *
        "of polygon_spaces extends exterior nodes, by (3.2), and only the diagonal " *
        "neighbours of interior nodes. Pose the form as form(U, V, f) with " *
        "`U, V = polygon_spaces(...)`, reading the 5-point and diagonal neighbours, as " *
        "Δₕ, Dcₓ(Dcᵧ(u)) and first differences do.",
    ),
    )
end

@noinline function _throw_polygon_trial_as_test()
    throw(
        ArgumentError(
        "the trial space of polygon_spaces is not a test space: its closure extends " *
        "the exterior nodes, and the equations are those of the interior nodes alone. " *
        "Pass the test space polygon_spaces returns, `U, V = polygon_spaces(...)`, " *
        "form(U, V, f) and form(V, f).",
    ),
    )
end

@noinline function _throw_polygon_rank_one()
    throw(
        ArgumentError(
        "form(U, V, f) on the spaces of polygon_spaces holds a rank-one term (a product of " *
        "two integrals), which polygon forms do not support: assemble the form without it " *
        "and add the term as a `RankOneUpdate` of the matrix.",
    ),
    )
end

# `f::F` here and on every ghost `form` that only passes `f` on: unspecialised, the call
# reaches Enzyme as a dynamic one, whose shadow of a captured space has NULL fields (#1159).
function form(Vₕ::GhostGridSpace, f::F) where {F}
    Vₕ.rows.trial_only && _throw_polygon_trial_as_test()
    _check_ghost_host(Vₕ)
    return _ghost_linear_form(Vₕ, form(padded_space(Vₕ), f))
end

# The ghost form of `l`, a form on the padded space of `Vₕ`.
function _ghost_linear_form(Vₕ::GhostGridSpace, l::LinearForm)
    rows = _RowsDirichlet((Vₕ,), false)
    return GhostLinearForm(l, Vₕ, _ghost_load_buffer(Vₕ, l), rows)
end
function _ghost_linear_form(Vₕ::_CompositeClosure, l::LinearForm)
    _has_trial_only(Vₕ) && _throw_polygon_trial_as_test()
    return GhostCompositeLinearForm(l, Vₕ, _ghost_load_buffer(Vₕ, l))
end

# Whether a composite side has a trial space of `polygon_spaces` as a component, which is no
# test space (`_throw_polygon_trial_as_test`).
_has_trial_only(C::_CompositeClosure) = any(W -> W.rows.trial_only,
    _ghost_components(C.space))

# The padded load vector of `l`.
function _ghost_load_buffer(Vₕ::_GhostSide, l::LinearForm)
    T = _assembled_eltype(l.ast, padded_space(Vₕ))
    _check_ghost_eltype(T)
    return _backend_vector(backend(Vₕ), T, ndofs(padded_space(Vₕ)))
end

form(::GhostGridSpace, Vₕ, f) = _throw_ghost_mixed("test", Vₕ)
form(Wₕ, ::GhostGridSpace, f) = _throw_ghost_mixed("trial", Wₕ)

# `side` names the side without ghosts, `Xₕ` the space it holds.
@noinline function _throw_ghost_mixed(side::String, Xₕ)
    throw(
        ArgumentError(
        "a form takes ghost spaces on both sides or on neither: the reduction to the " *
        "degrees of freedom needs a closure on each, and the $side space, " *
        "$(summary(Xₕ)), has no ghosts. Build both spaces with " *
        "gridspace(Ωₕ; ghosts = ...).",
    ),
    )
end

# A composite space that mixes ghost and plain components, or nests a composite with a ghost
# component: only a flat composite of ghost spaces has a closure (ghost_composite.jl).
@noinline function _throw_ghost_composite()
    throw(
        ArgumentError(
        "a composite space with a ghost-space component takes ghost spaces only, side by " *
        "side: build it as C₁ × C₂ or C^Val(n) from spaces built by " *
        "gridspace(Ωₕ; ghosts = ...) or constrained, not mixed with plain spaces and not " *
        "nested in another CompositeGridSpace.",
    ),
    )
end

# Padded index `k` names the same point on both sides only when both pad the same facets:
# `(:ymin,)` and `(:ymax,)` pad grids of one size whose rows are shifted by one node.
function _check_same_ghosts(Wₕ::GhostGridSpace, Vₕ::GhostGridSpace)
    Gw, Gv = mesh(padded_space(Wₕ)), mesh(padded_space(Vₕ))
    Gw === Gv || Gw.active == Gv.active || _throw_ghost_sets(Gw.active, Gv.active)
    return nothing
end

@noinline function _throw_ghost_sets(aw, av)
    throw(
        ArgumentError(
        "the trial and test ghost spaces ghost different facets ($aw and $av as per-axis " *
        "(min, max) flags), so a padded index names different points on each side. " *
        "Forms coupling different ghost sets are not supported: build both spaces with " *
        "the same `ghosts`.",
    ),
    )
end

function _check_ghost_host(Wₕ::GhostGridSpace)
    P = padded_space(Wₕ)
    locality(backend(P)) isa DeviceLocality && _throw_ghost_unsupported("a device backend")
    matrix_type(backend(P)) <: SparseMatrixCSC ||
        _throw_ghost_unsupported("the matrix type $(matrix_type(backend(P)))")
    return nothing
end

# Any number type: floats, complex numbers and AD types such as `ForwardDiff.Dual`. The
# reduction only multiplies and adds entries, so it needs no BLAS type.
_check_ghost_eltype(::Type{<:Number}) = nothing
_check_ghost_eltype(T::Type) = _throw_ghost_unsupported("the element type $T (a Number is required)")

@noinline function _throw_ghost_unsupported(what)
    throw(ArgumentError("forms on a ghost space do not support $what yet."))
end

# The map of `A = E_vᵀ A_pad E_u`: `A[r, c] = Σ E_v[i, r] A_pad[i, j] E_u[j, c]`, one
# contribution per stored `(i, j)` of `A_pad` and pair of stored entries in rows `i` of
# `E_v` and `j` of `E_u`. The reduced pattern holds every such `(r, c)`.
# Closures of different element types (a Float32 and a Float64 space) give weights of the
# promoted type. The map is built on the host and stored in the backend's vector type.
# The contributions are then grouped by reduced entry, in the order the walk met them (a
# stable sort), and `dst` is the pointer over the groups, so a band owns whole entries.
# Each move `(k, j, s)` (`_exterior_moves`) adds the contributions of stored entry `k` as
# if it sat, times `s`, at column `j` of its row.
function _ghost_reduction_map(be, A_pad::SparseMatrixCSC, Ev::SparseMatrixCSC,
        Eu::SparseMatrixCSC, moves::_Moves = (Int[], Int[], Int[]))
    Evt = sparse(transpose(Ev))
    Eut = sparse(transpose(Eu))
    src, rs, cs = Int[], Int[], Int[]
    coef = promote_type(eltype(Ev), eltype(Eu))[]
    rv, ev, eu = rowvals(A_pad), nonzeros(Evt), nonzeros(Eut)
    @inline function contribute!(k, i, j, s)
        for p in nzrange(Evt, i), q in nzrange(Eut, j)

            push!(src, k)
            push!(rs, rowvals(Evt)[p])
            push!(cs, rowvals(Eut)[q])
            push!(coef, s * ev[p] * eu[q])
        end
    end
    for j in axes(A_pad, 2), k in nzrange(A_pad, j)

        contribute!(k, rv[k], j, true)
    end
    for (k, j, s) in zip(moves...)
        contribute!(k, rv[k], j, s)
    end
    S = sparse(rs, cs, trues(length(rs)), size(Ev, 2), size(Eu, 2), |)
    srv = rowvals(S)
    entry = similar(src)
    for t in eachindex(entry)
        range = nzrange(S, cs[t])
        entry[t] = first(range) - 1 + searchsortedfirst(view(srv, range), rs[t])
    end
    p = sortperm(entry)                 # stable
    return map(v -> copyto!(_backend_vector(be, eltype(v), length(v)), v),
        (src[p], _group_pointer(entry, length(srv)), coef[p], SparseArrays.getcolptr(S),
            srv))
end

# The pointer over `n` groups of `keys`, each in `1:n`: group `g` is the entries
# `ptr[g]:(ptr[g + 1] - 1)` of `keys` once sorted.
function _group_pointer(keys::Vector{Int}, n::Int)
    ptr = zeros(Int, n + 1)
    for g in keys
        ptr[g + 1] += 1
    end
    ptr[1] = 1
    return cumsum!(ptr, ptr)
end

# `A_pad d` by padded row, over the columns `j` where `d[j]` can be nonzero only (`support`,
# `_affine_support`): the stored position of each term and its column, in column order
# within a row, as `A_pad * d` adds them. A move `(k, j, 1)` adds stored entry `k` at
# column `j` after them; a move `(k, j, -1)` lands on its reader, a degree of freedom,
# where `d` is 0.
function _ghost_lift_map(be, A_pad::SparseMatrixCSC, support::AbstractVector{Bool},
        moves::_Moves = (Int[], Int[], Int[]))
    rv = rowvals(A_pad)
    rows, src, cols = Int[], Int[], Int[]
    for j in axes(A_pad, 2)
        support[j] || continue
        for k in nzrange(A_pad, j)
            push!(rows, rv[k])
            push!(src, k)
            push!(cols, j)
        end
    end
    for (k, j, s) in zip(moves...)
        (s == 1 && support[j]) || continue
        push!(rows, rv[k])
        push!(src, k)
        push!(cols, j)
    end
    p = sortperm(rows)                  # stable
    return map(v -> copyto!(_backend_vector(be, eltype(v), length(v)), v),
        (_group_pointer(rows, size(A_pad, 1)), src[p], cols[p]))
end
