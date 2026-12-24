# matrix_free_threaded.jl

# The fused threaded sweep: one band per thread, each walking every unit over its slab,
# split out of `matrix_free.jl`. The per-unit colour-band sweep stays in `matrix_free.jl`.

# --- The fused threaded sweep ------------------------------ #
#
# Sweeping each unit in its own colour bands, as above, costs two parallel regions per unit
# and walks every point through the guarded entry walk: on 4 threads the product was at most
# 1.8x serial, and slower than serial below about 65k unknowns, where the regions' launches
# alone outweighed the walk. The fused sweep turns the loops inside out: the grid is cut into
# one band per thread along its last axis, and each band's task walks every unit over its
# own slab of the grid, the interior of the slab unguarded and its share of the boundary shell
# guarded, exactly as `visit_bilinear_stencil` splits the whole grid. A product is one
# parallel region whatever the unit count, and a point costs what it costs serially.
#
# One region, not two colours: each task owns the rows of its band's points and adds only
# into those, so no two tasks write one entry of `y` and no colour has to wait for another.
# A point near a band's edge also writes rows of the next band (the walk scatters to
# test-offset rows), so a task walks its band widened by the rows' reach, `[a - omax,
# b - omin]` along the last axis for owned slices `a:b`, and keeps, on the widened rim only,
# the entries whose row it owns (`_OwnedAction`). Every entry is then added exactly once, by
# its row's owner. Its core, the points all of whose rows fall in the band, is walked with
# the plain sink. Two colours of alternate bands cost a second region instead, and on this
# host a `Threads.@threads :static` region launched right after another costs about 30 us:
# the two alone were slower than the serial product at 4096 unknowns (see `_mf_run_bands!`
# for the one region's own mechanism).
#
# `omin`/`omax` bound every unit's row offsets along the last axis (`stencil_offsets`, a
# pair's two terms together, since its transposed entries land on the first term's columns).
# `stencil_offsets` allocates, so they are collected once, when the operator is built
# (`_mf_plan`), by the same unit walk the product runs. Units writing different row blocks
# (a composite's leaves) own the same slices of their own block.
#
# The fused sweep needs one band cut every unit agrees on: every unit it takes walks a grid of
# the same size, under the same effective policy (the mechanism, `_run_bands!`, is chosen
# once). A form that fails this (a composite on leaves of different sizes, or mixed backends)
# keeps the per-unit sweep above. Units with a test-side interpolation name their rows through
# `locate_cell`, which no offset bounds; they are walked serially after the bands, as in the
# per-unit sweep.

"""
    _MFFusedPlan{D, EP, G}

The fused threaded sweep's plan, fixed when a [`MatrixFreeOperator`](@ref) is built: the
grid size `dims` every fused unit walks, the least and greatest row offset `omin`, `omax`
of any fused unit along the last axis, the effective parallel policy `policy` every fused
unit's leaf carries (or the operator's own, when that is [`CpuPolyester`](@ref) or
[`CpuThreadTeams`](@ref)), whether some unit walks serially (`interp`, a test-side
interpolation), the identity of the form it was built for (`built_for`, `_mf_form_id`) and
the cached geometry `geom` (`_MFGeometry` or `nothing`).

The plan does not hold the form: every reader takes it from its caller, and
`_mf_product!` compares `built_for` to fall back on a plan built for another form. The
plan's build is inactive to Enzyme, and a form held inside it gave the compiler a
constant copy of the AST's coefficients to read after the check: the derivative of a
scalar the AST holds by value came out zero (gpena/Bramble.jl#1168).

No band task captures the plan whole under `CpuPolyester`: `Polyester.@batch` copies its
arguments into a box, and one GC reference (the form's spaces, its mutable cache) puts that
box on the heap. `_batch_mf_bands!` passes the plan's isbits fields, `y` and `x` as they
are, and the form's walked parts with the geometry as one `_batch_split`; the check that
the plan is `a`'s (`_mf_product!`) runs on the host, before the region.
"""
struct _MFFusedPlan{D, EP <: CpuPolicy, G}
    dims::NTuple{D, Int}
    omin::Int
    omax::Int
    policy::EP
    interp::Bool
    built_for::UInt
    geom::G
end

# A form's identity: the `objectid` of its assembly cache, which every constructor makes
# afresh (`form`, `_replace_grid_function`, `_private_padded`), so no two live forms share
# it. The form's own `objectid` hashes all its fields, about 37 ns a product against 4 for
# the cache's, 2% of a warm 99-unknown `CpuThreaded` product.
@inline _mf_form_id(a::BilinearForm) = objectid(a.cache)

# Whether `plan` was built for `a`.
@inline _mf_plan_for(plan::_MFFusedPlan, a::BilinearForm) = plan.built_for == _mf_form_id(a)

# A deepcopy copies the form's cache, so the copied plan's `built_for` would name the
# original's: the copy would walk per unit. A plan built for the original's form is keyed to
# the copy's instead, the rest of it fitting the copy as it fits the original. A plan built
# for another form stays as it was. A ghost operator's padded operator comes through here.
# The copied mesh has a fresh `uid`, so a cached geometry naming the original's mesh is
# renamed to the copy's, or the copy would evaluate its weights live. Both go on the copy
# held in `dict`, so `deepcopy((op, op))` keeps one operator.
function Base.deepcopy_internal(op::MatrixFreeOperator, dict::IdDict)
    c = invoke(Base.deepcopy_internal, Tuple{Any, IdDict}, op, dict)::typeof(op)
    c.geom = _mf_rekey(c.geom, op.form, c.form)
    p = c.plan
    (p isa _MFFusedPlan && _mf_plan_for(op.plan, op.form)) || return c
    c.plan = _MFFusedPlan(p.dims, p.omin, p.omax, p.policy, p.interp, _mf_form_id(c.form),
        _mf_rekey(p.geom, op.form, c.form))
    return c
end

# `g` named after the mesh of `b` when it names the mesh of `a`; otherwise `g` as it is. A
# cell table keeps naming the original's meshes, so the copy's first product rebuilds it.
_mf_rekey(g, _, _) = g
function _mf_rekey(c::_MFInterpCache, a::BilinearForm, b::BilinearForm)
    _MFInterpCache(
        _mf_rekey(c.geom, a, b), c.trial, c.test)
end
function _mf_rekey(g::_MFGeometry, a::BilinearForm, b::BilinearForm)
    uid = _mf_mesh_uid(trial_space(b))
    (uid isa UInt64 && _mf_mesh_uid(trial_space(a)) == g.uid) || return g
    return _MFGeometry(uid, g.version, g.scaled)
end
_mf_mesh_uid(W::ScalarGridSpace) = _walk_mesh(mesh(host_weights(W))).uid
_mf_mesh_uid(_) = nothing

# What the build-time walk collects: every fused unit's row offsets, the grid size and
# effective policy of the first fused unit's leaf, whether every other one agrees, and
# whether some unit walks serially. `forced`, when not `nothing`, is the effective policy of
# every leaf instead (the operator's `CpuPolyester` or `CpuThreadTeams`). Build time only,
# so untyped.
mutable struct _MFCollected
    offsets::Vector{Any}
    dims::Any
    policy::Any
    agree::Bool
    interp::Bool
    forced::Any
end
_MFCollected(forced = nothing) = _MFCollected(Any[], nothing, nothing, true, false, forced)

# The unit walk's `policy` inside the fused sweep: `_mf_apply!` runs its usual recursion, and
# each unit is collected (`_MF_COLLECT`, build time), walked over one band (`_MF_BAND`: owned
# slices `own`, row reach `omin:omax`) or, if it walks serially, walked whole (`_MF_SERIAL`).
# One type for the three, so the unit walk compiles once for them.
const _MF_COLLECT = 0
const _MF_BAND = 1
const _MF_SERIAL = 2

struct _MFPass
    mode::Int
    own::UnitRange{Int}
    omin::Int
    omax::Int
    acc::_MFCollected
end

# Read by no band or serial pass: those never collect. It is mutable and shared by every
# task, so a pass that writes to it would race; only the collect pass, which runs once and
# alone in `_mf_plan`, may write to its own `_MFCollected`.
const _MF_NO_COLLECT = _MFCollected()

# The plan for `a` under `policy`: `nothing` for a serial policy, or a form the fused sweep
# cannot take (no fused unit, or units that disagree on the grid or policy). Under
# `CpuPolyester` or `CpuThreadTeams` every leaf's effective policy is the operator's, whatever
# its backend, so the bands reach that policy's runner; any other takes each leaf's own.
#
# The plan is structure, so under each parallel policy its build is inactive to Enzyme: it
# walks the form with untyped collectors that Enzyme's type analysis cannot bound (a scalar
# in the AST crashed it, a segfault in its dead-code pass). The rules read the form through
# the hook's own argument, whose shadow carries every coefficient's; the plan keeps only the
# form's identity (`_MFFusedPlan` says why).
_mf_plan(::CpuSerial, ::BilinearForm, _ = nothing) = nothing
function _mf_plan(policy::CpuPolicy, a::BilinearForm, geom = _mf_geometry(a))
    acc = _MFCollected(policy isa Union{CpuPolyester, CpuThreadTeams} ? policy : nothing)
    T = _matrix_eltype(a, a.ast)
    _mf_apply!(_MFPass(_MF_COLLECT, 1:0, 0, 0, acc), ActionSink(T[], T[], true, nothing), a)
    (acc.agree && acc.dims !== nothing) || return nothing
    # A `CpuPolyester` band binds the form's regions on the host (`_mf_host_ast`), against
    # one mesh: a composite's leaves each bind against their own, so such a form walks per
    # unit, whose hooks bind each unit on the host.
    (acc.policy isa CpuPolyester && _is_block_pair(trial_space(a), test_space(a)) &&
     !isempty(_collect_region_labels(a.ast))) && return nothing
    dims = acc.dims::NTuple
    D = length(dims)
    last_offsets = Int[o[D] for o in acc.offsets]
    return _MFFusedPlan(
        dims, minimum(last_offsets; init = 0), maximum(last_offsets; init = 0), acc.policy,
        acc.interp, _mf_form_id(a), geom
    )
end
EnzymeRules.inactive(::typeof(_mf_plan), ::Union{CpuThreaded, CpuThreadTeams}, args...) = nothing
EnzymeRules.inactive(::typeof(_mf_plan), ::CpuPolyester, args...) = nothing

function _mf_collect!(acc::_MFCollected, offsets, sp)
    grid_inds = indices(mesh(sp))
    dims = size(grid_inds)
    policy = execution_policy(sp)
    # The bands cut `1:dims[D]`, and `_mf_run_bands!` threads them under a CPU policy.
    if all(r -> first(r) == 1, axes(grid_inds)) && policy isa CpuPolicy
        policy = acc.forced === nothing ? _coerce_serial_to_threaded(policy) : acc.forced
    else
        acc.agree = false
    end
    if acc.dims === nothing
        acc.dims = dims
        acc.policy = policy
    elseif acc.dims != dims || acc.policy != policy
        acc.agree = false
    end
    append!(acc.offsets, offsets)
    return nothing
end

# The collect branch takes `_unwalk(sp)`, the identity on the plain leaf a collect pass walks:
# `p.mode` is a run-time value, so inference keeps the branch live in a band pass on a cut leaf.
@inline function _mf_visit!(p::_MFPass, s, term::TERM, sp, ro::Int, co::Int) where {TERM}
    if _has_test_interp(term)
        p.mode == _MF_SERIAL && visit_bilinear_stencil(s, term, sp, ro, co)
        p.mode == _MF_COLLECT && (p.acc.interp = true)
    elseif p.mode == _MF_BAND
        _mf_visit_band!(p, s, term, sp, ro, co)
    elseif p.mode == _MF_COLLECT
        _mf_collect!(p.acc, stencil_offsets(term), _unwalk(sp))
    end
    return nothing
end

@inline function _mf_visit_pair!(
        p::_MFPass, s, p1::P1, p2::P2, sp, ro::Int, co::Int
) where {P1, P2}
    if _has_test_interp(p1) || _has_trial_interp(p1) || _has_test_interp(p2)
        p.mode == _MF_SERIAL && visit_bilinear_stencil(s, p1, sp, ro, co)
        p.mode == _MF_COLLECT && (p.acc.interp = true)
    elseif p.mode == _MF_BAND
        _mf_visit_band!(p, s, p1, sp, ro, co)
    elseif p.mode == _MF_COLLECT
        _mf_collect!(p.acc, union(stencil_offsets(p1), stencil_offsets(p2)), _unwalk(sp))
    end
    return nothing
end

"""
    _OwnedAction(s, lo, hi, lo2, hi2)

An action sink (`ActionSink` or `_PairActionSink`) that keeps only the entries whose row
the calling task owns: `lo:hi` for an entry's own row, `lo2:hi2` for a pair's transposed
row. The fused sweep's widened band rim walks through it (see the section comment).
"""
struct _OwnedAction{S}
    s::S
    lo::Int
    hi::Int
    lo2::Int
    hi2::Int
end

# The rows of block-local linear indices `lo:hi`: at `ro` for an entry's own row, at the
# transposed block's origin `co + dr` for a pair's transposed one.
@inline _mf_owned(s::ActionSink, lo::Int, hi::Int, ro::Int, ::Int) = _OwnedAction(
    s, lo + ro, hi + ro, 0, -1)
@inline _mf_owned(s::_PairActionSink, lo::Int, hi::Int, ro::Int, co::Int) = _OwnedAction(
    s, lo + ro, hi + ro, lo + co + s.dr, hi + co + s.dr)

@inline function _sink_entry!(o::_OwnedAction{<:ActionSink}, row::Int, col::Int, weight, slot::Int)
    o.lo <= row <= o.hi && _sink_entry!(o.s, row, col, weight, slot)
    return nothing
end

@inline function _sink_entry!(
        o::_OwnedAction{<:_PairActionSink}, row::Int, col::Int, weight, ::Int
)
    s = o.s
    if s.half != 2 && o.lo <= row <= o.hi && _mf_live(s.mask, row)
        @inbounds s.y[row] += s.α1 * weight * s.x[col]
    end
    if s.half != 1
        r2 = col + s.dr
        if o.lo2 <= r2 <= o.hi2 && _mf_live(s.mask, r2)
            @inbounds s.y[r2] += s.α2 * weight * s.x[row + s.dc]
        end
    end
    return nothing
end

# One unit over one band: the owned slices `a:b` widened to every point that writes one of
# their rows, `[a - omax, b - omin]`. Its core `[a - omin, b - omax]`, whose rows all fall in
# `a:b`, goes through the plain sink, and the rim on either side through `_OwnedAction`.
# `lo`, `core` and `hi` are the widened range cut in three, in increasing order (the whole
# range is `lo` when the band is too narrow to have a core). A gathered unit cuts only its
# shell this way. Each of its interior rows is summed from every point it reads, so the band
# gathers exactly the rows it owns, with no rim. On a cut walk (`_RowRestricted`, #884) the
# band's slices are moved to balance the walk's points (`_mf_own`), the gather keeps the
# walk's rows, and each piece below is cut to the walk's line pieces in the region's own
# order, so a row the walk keeps still takes its entries in the serial cut walk's order.
@inline function _mf_visit_band!(p::_MFPass, s, term::TERM, sp, ro::Int, co::Int) where {TERM}
    leaf = _unwalk(sp)
    dims = size(indices(mesh(leaf)))
    len = last(dims)
    stride = prod(Base.front(dims))
    own = _mf_own(sp, p.own)
    a, b = first(own), last(own)
    vlo, vhi = max(1, a - p.omax), min(len, b - p.omin)
    clo, chi = max(vlo, a - p.omin), min(vhi, b - p.omax)
    owned = _mf_owned(s, (a - 1) * stride + 1, b * stride, ro, co)
    lo, core, hi = clo > chi ? (vlo:vhi, 1:0, 1:0) : (vlo:(clo - 1), clo:chi, (chi + 1):vhi)
    if _mf_gathers(term) && _peelable(axes(indices(mesh(leaf))), _stencil_margin(term))
        _mf_gather_unit!(s, term, leaf, ro, co, own, _mf_live_lines(sp))
        _mf_whole(s.geom, term, leaf) ||
            _mf_visit_shell!(s, owned, term, sp, ro, co, lo, core, hi)
    else
        _mf_visit_slab!(s, owned, term, sp, ro, co, lo, core, hi)
    end
    return nothing
end

# `visit_bilinear_stencil` restricted to the points of `sp`'s grid whose last index lies in
# `lo`, `core` or `hi`: the interior box and each boundary slab of the whole grid, in the
# whole-grid walk's order, each cut to the three ranges in turn, the interior unguarded.
# Every row a band owns therefore receives its entries in the order the serial walk adds
# them, since within a piece the points are visited column-major, the last axis slowest, as
# serially: the threaded product is bitwise the serial one. The regions are the same
# `CartesianIndices` of `UnitRange{Int}`s the whole-grid walk passes, so the two share their
# compiled walks. The leaf is read through its walk state (`_walk_space`), as serially; on
# a cut walk, only its points are visited.
@noinline function _mf_visit_slab!(
        s::SINK, owned::OWNED, term::TERM, sp, ro::Int, co::Int, lo::UnitRange{Int},
        core::UnitRange{Int}, hi::UnitRange{Int}
) where {SINK, OWNED, TERM}
    leaf = _unwalk(sp)
    bound, mesh_markers = _mf_bind_walk(term, leaf)
    wsp = _walk_space(leaf, TERM)
    pts = _mf_walked_lines(sp)
    grid_inds = indices(mesh(leaf))
    lin_indices = LinearIndices(grid_inds)
    margin = _stencil_margin(term)
    ax = axes(grid_inds)
    if _peelable(ax, margin)
        interior = map(r -> _interior_range(r, margin), ax)
        front, r = Base.front(interior), last(interior)
        _mf_piece!(owned, bound, wsp, mesh_markers, lin_indices, front, r, lo, ro, co, true,
            pts)
        _mf_piece!(s, bound, wsp, mesh_markers, lin_indices, front, r, core, ro, co, true,
            pts)
        _mf_piece!(owned, bound, wsp, mesh_markers, lin_indices, front, r, hi, ro, co, true,
            pts)
        _mf_visit_shell!(s, owned, term, sp, ro, co, lo, core, hi)
    else
        front, r = map(_full_range, Base.front(ax)), _full_range(last(ax))
        _mf_piece!(owned, bound, wsp, mesh_markers, lin_indices, front, r, lo, ro, co, false,
            pts)
        _mf_piece!(s, bound, wsp, mesh_markers, lin_indices, front, r, core, ro, co, false,
            pts)
        _mf_piece!(owned, bound, wsp, mesh_markers, lin_indices, front, r, hi, ro, co, false,
            pts)
    end
    return nothing
end

# The boundary shell of a peelable grid, each slab cut to `lo`, `core` and `hi` as above.
@noinline function _mf_visit_shell!(
        s::SINK, owned::OWNED, term::TERM, sp, ro::Int, co::Int, lo::UnitRange{Int},
        core::UnitRange{Int}, hi::UnitRange{Int}
) where {SINK, OWNED, TERM}
    leaf = _unwalk(sp)
    bound, mesh_markers = _mf_bind_walk(term, leaf)
    wsp = _walk_space(leaf, TERM)
    pts = _mf_walked_lines(sp)
    grid_inds = indices(mesh(leaf))
    lin_indices = LinearIndices(grid_inds)
    @inbounds for shell in _boundary_shell_slabs(axes(grid_inds), _stencil_margin(term))
        front, r = Base.front(shell.indices), last(shell.indices)
        _mf_piece!(owned, bound, wsp, mesh_markers, lin_indices, front, r, lo, ro, co, false,
            pts)
        _mf_piece!(s, bound, wsp, mesh_markers, lin_indices, front, r, core, ro, co, false,
            pts)
        _mf_piece!(owned, bound, wsp, mesh_markers, lin_indices, front, r, hi, ro, co, false,
            pts)
    end
    return nothing
end

# One piece of the whole-grid walk (`front` by `r`), cut to the last-axis range `cut`, and
# to the line pieces of the walk's points `pts` (`_GridLines`) unless it is `nothing`.
@inline function _mf_piece!(
        sink, term, sp, mesh_markers, lin_indices, front, r, cut, ro, co, unguarded::Bool,
        pts
)
    region = CartesianIndices((front..., intersect(r, cut)))
    isempty(region) && return nothing
    if unguarded
        _visit_pieces!(_mf_interior_visit(pts), sink, term, sp, mesh_markers, lin_indices,
            region, pts, ro, co)
    else
        _visit_pieces!(_visit_guarded_region!, sink, term, sp, mesh_markers, lin_indices,
            region, pts, ro, co)
    end
    return nothing
end

# The unguarded walk of a piece: inlined on a whole leaf, behind its own call on a cut walk.
@inline _mf_interior_visit(::Nothing) = _visit_interior!
@inline _mf_interior_visit(::_GridLines) = _mf_interior_piece!

# An unguarded piece, behind a call of its own as the guarded walk is: inlined into the
# piece loop of a `CpuPolyester` band, the stencil's evaluation was left out of line and the
# cut product ran 2 times slower than over the whole grid.
@noinline function _mf_interior_piece!(
        sink, term, sp, mesh_markers, lin_indices, piece, ro, co)
    _visit_interior!(sink, term, sp, mesh_markers, lin_indices, piece, ro, co)
    return nothing
end

# One product. Without a plan, the unit walk under the operator's own policy: serial, or the
# per-unit threaded sweep. A plan built for another form (an operator rebuilt around
# another form) walks per unit too, since its band cut need not fit `a`. `ast` is the AST
# the units walk, `a`'s with the operator's cell tables (`_mf_stamped_ast`). `walk` cuts
# every unit to its points (`_mf_walked_mul!`), or is `nothing`.
@inline function _mf_product!(::Nothing, policy, s, a::BilinearForm, ast, walk = nothing)
    return _mf_apply_parts!(policy, s, trial_space(a), test_space(a), ast, walk)
end

function _mf_product!(plan::_MFFusedPlan, policy, s::ActionSink, a::BilinearForm, ast,
        walk = nothing)
    Wu, Wv = trial_space(a), test_space(a)
    _mf_plan_for(plan, a) || return _mf_apply_parts!(policy, s, Wu, Wv, ast, walk)
    nbands = _mf_nbands(plan)
    _mf_run_bands!(plan.policy, s, (Wu, Wv, ast), plan, nbands, walk)
    plan.interp && _mf_apply_parts!(_MFPass(_MF_SERIAL, 1:0, 0, 0, _MF_NO_COLLECT), s,
        Wu, Wv, ast, walk)
    return nothing
end

# Task `k` of `ntasks` (`_run_bands!`'s trailing pair): bands `k`, `k + ntasks`, ... of
# `nbands`, every unit walked over each. `y` is `s.y`, first for `_run_bands!`'s sake. The
# third argument is the walk each unit is cut to (`_WalkRows`, `_ColourRows`, a half-sweep's
# `_RBWalk`), or `nothing`; `form` is the form's walked parts `(Wu, Wv, ast)`
# (`_mf_form_parts`), which the plan does not hold. `CpuPolyester` runs `_batch_mf_bands!`
# instead, which captures no plan.
@noinline function _mf_band_task!(
        _y, s, walk, form::Tuple, plan::_MFFusedPlan, nbands::Int, ntasks::Int, k::Int
)
    Wu, Wv, ast = form
    s = _mf_with_geom(s, plan.geom)
    len = last(plan.dims)
    for b in k:ntasks:nbands
        own = _band_range(1:len, nbands, b)
        _mf_apply_parts!(_MFPass(_MF_BAND, own, plan.omin, plan.omax, _MF_NO_COLLECT), s,
            Wu, Wv, ast, walk)
    end
    return nothing
end

# The parts of `a` a band walks: its spaces and AST. A product passes them as a tuple, its
# AST carrying the operator's cell tables (`_mf_stamped_ast`).
@inline _mf_form_parts(a::BilinearForm) = (trial_space(a), test_space(a), a.ast)
@inline _mf_form_parts(parts::Tuple) = parts

# The AST a `CpuPolyester` band task walks (`_batch_mf_bands!`): `a`'s, with each summand's
# regions bound on the host to the marker ids of the leaf that summand walks (`_bind_walk`,
# which also checks the leaf's weights), since a task's rebuilt walk state has no label
# table to bind against. Bound against one leaf, `⟨πₕu, restrict_to(:r, v)⟩ + ⟨u, πₕv⟩`
# read one mesh's marker words with the other's ids (#398). A composite form's AST is
# returned as it is: with regions, it has no plan under `CpuPolyester` (`_mf_plan`).
_mf_host_ast(a::BilinearForm) = _mf_host_ast(trial_space(a), test_space(a), a.ast)
function _mf_host_ast(Wu, Wv, ast)
    _is_block_pair(Wu, Wv) && return ast
    # Typed for the reason `_pattern_size_hint` gives (`bilinear_pattern.jl`): an untyped leaf
    # lets JET reach `_bind_walk(::Any, ::SeparableWeights)` through `host_weights`.
    trs, tes = _summand_leaves(
        leaf -> host_weights(leaf::ScalarGridSpace), _bind_interp_spaces(ast, Wu, Wv), Wu, Wv)
    return _map_regions(_MFBoundRegion, _mf_host_bind(ast, trs, tes))
end

# `op` with each summand's regions bound against its own leaf (`_walked_leaf`), splitting
# at `OperatorAdd` as `_has_test_interp` does.
function _mf_host_bind(op::OperatorAdd{D}, trs, tes) where {D}
    left, right = _mf_host_bind(op.left_op, trs, tes), _mf_host_bind(op.right_op, trs, tes)
    return OperatorAdd{D, typeof(left), typeof(right)}(left, right)
end
_mf_host_bind(term, trs, tes) = first(_bind_walk(term, _summand_leaf(term, trs, tes)))

# A region `_mf_host_ast` bound on the host: its marker ids, in a type nothing else makes,
# so a walk entry tells it from a bare id. `restrict_to(1, u)` is refused at construction,
# and `_bind_walk` still refuses any id that reaches it, on every route.
struct _MFBoundRegion{R}
    ids::R
end
@inline _is_marked(words::AbstractMatrix{UInt64}, r::_MFBoundRegion, lin_idx::Int) = _is_marked(
    words, r.ids, lin_idx)

# A walk entry's `_bind_walk`, but a term `_mf_host_ast` bound passes through, with the
# marker words of the mesh `sp` walks, which a task's rebuilt walk state carries as the host
# mesh does. One bind tags every region of a term, so one tagged region means all are.
@inline function _mf_bind_walk(term, sp)
    return _mf_prebound(term) ? (term, _marker_words(mesh(sp))) : _bind_walk(term, sp)
end
_mf_prebound(::RegionRestriction{D, R}) where {D, R} = R <: _MFBoundRegion
_mf_prebound(op::UnaryWrapper) = _mf_prebound(op.inner_op)
function _mf_prebound(op::Union{BilinearProduct, LinearProduct, OperatorAdd})
    _mf_prebound(
        op.left_op) || _mf_prebound(op.right_op)
end
_mf_prebound(_) = false

# The fused product's band count.
@inline _mf_nbands(plan::_MFFusedPlan) = min(Threads.nthreads(), last(plan.dims))

# Band `b` of a `CpuThreaded` fused product, from the sink, form parts and plan its spawn
# shares, cut to `walk`. Its band count is the plan's (`_mf_nbands`), taken here rather than
# captured, so the walk leaves a spawned task's closure no larger than a whole walk's.
@noinline function _mf_spawned_band!(shared::Base.RefValue, walk, b::Int)
    s, form, plan = shared[]
    nbands = _mf_nbands(plan)
    _mf_band_task!(s.y, s, walk, form, plan, nbands, nbands, b)
    return nothing
end

# A band task's sink with the plan's geometry, which the sink did not carry across.
@inline _mf_with_geom(s::ActionSink, geom) = ActionSink(s.y, s.x, s.α, s.mask, geom)

# --- The update sink in the bands (#875) -------------------------------------------- #
#
# A red-black half-sweep under a threaded policy (`_mf_colour_update!`) runs the fused
# sweep's bands with its walk (`_RBWalk`), and each band's walk of the units takes an
# `_RBSink` (`_mf_apply_parts!`): it walks the earlier units into `r` over its slab as the
# colour product does, then gathers the updating unit's rows it owns into `x`. The rows of a
# band are final once the band has walked them, since it walks every point that writes them.
# The walk crosses `CpuPolyester`'s region as it is, as a colour does. This call skips
# `_mf_product!`'s guards (a plan for another form, a serial `interp` unit after the bands):
# `_rb_sink_unit` checked `_rb_plan_takes_sink` when the smoother was built, and gives no
# updating unit to an operator whose plan fails it.
@inline _mf_rb_units!(plan::_MFFusedPlan, _, s::ActionSink, a, ast, w::_RBWalk) = _mf_run_bands!(
    plan.policy, s, (trial_space(a), test_space(a), ast), plan, _mf_nbands(plan), w)
@inline _walk_cut(w::_RBWalk) = w

# The updating unit over the band's own slices, as `_mf_rb_walk!` walks the whole grid. As
# there, the branch that walks the colour product and then updates the band's rows is a
# guard no test mesh reaches (`_rb_sink_unit` picks only a unit the cached geometry answers),
# and the `Val{false}` method only compiles.
@inline function _mf_rb_unit!(p::_MFPass, s::_RBSink, term, sp, ro::Int, co::Int, ::Val{false})
    _mf_visit_band!(p, s.action, term, sp, ro, co)
    _mf_rb_band_rows!(s, sp, ro, _mf_own(sp, p.own))
    return nothing
end
@inline function _mf_rb_unit!(p::_MFPass, s::_RBSink, term, sp, ro::Int, co::Int, ::Val{true})
    leaf = _unwalk(sp)
    grid_inds = indices(mesh(leaf))
    a = s.action
    own = _mf_own(sp, p.own)
    ev = _mf_evaluator(a.geom, term, leaf)
    if ev === nothing || !_peelable(axes(grid_inds), _stencil_margin(term)) ||
       isempty(_mf_whole_box(ev, map(_full_range, axes(grid_inds))))
        _mf_visit_band!(p, a, term, sp, ro, co)
        _mf_rb_band_rows!(s, sp, ro, own)
    else
        _mf_gather!(s.store, a.x, a.α, a.mask, a.geom, term, leaf, ro, co, Val(false), own,
            _mf_live_lines(sp))
    end
    return nothing
end

# `x[q] += dinv[q] * (b[q] - r[q])` on the live rows of the colour whose last index lies in
# `cut`, in the line order of `_mf_gather_rows!`. `_mf_rb_walk!` passes the full range.
@inline function _mf_rb_band_rows!(s::_RBSink, sp, ro::Int, cut::UnitRange{Int})
    st, mask = s.store, s.action.mask
    grid_inds = indices(mesh(_unwalk(sp)))
    lin = LinearIndices(grid_inds)
    ax = map(_full_range, axes(grid_inds))
    ax = (Base.front(ax)..., intersect(last(ax), cut))
    r1 = first(ax)
    @inbounds for J in CartesianIndices(Base.tail(ax))
        i0 = _rb_first_row(first(r1), J, s.colour)
        for i in i0:2:last(r1)
            q = lin[CartesianIndex(i, Tuple(J)...)] + ro
            _mf_live(mask, q) && (st.x[q] += st.dinv[q] * (st.b[q] - st.r[q]))
        end
    end
    return nothing
end

# The region's mechanism. `CpuPolyester` takes `_batch_mf_bands!`, `CpuThreadTeams`
# `_team_bands!`, any other CPU policy `_run_bands!`, as the engines do. `CpuThreaded`
# spawns one task per band and walks the first band on the calling task, rather than
# `_run_bands!`'s `Threads.@threads :static`, whose region start costs more than a spawn when
# it follows another closely (a product repeated in a solver), and is a large part of a small
# product's time. Nothing on the path reads `threadid()`, so a task may run on, or move to,
# any thread. A spawn nests inside a user's `Threads.@threads` loop, which `:static` cannot
# (`_static_or_serial`), so no fallback is needed. `@sync` waits by yielding, and the waiting
# thread runs the bands itself if every other one is busy. Each band writes only its own
# rows, in the serial order, so the result does not depend on where a band runs. The
# spawned tasks share one `Ref` to the sink, the form's parts and the plan, so each task's
# closure holds a pointer rather than a copy of them.
@inline function _mf_run_bands!(policy::CpuPolicy, s, a, plan, nbands::Int, walk = nothing)
    return _run_bands!(policy, _mf_band_task!, s.y, s, walk, _mf_form_parts(a), plan, nbands)
end

# The sink, the plan with its walk, and the form's walked parts (its spaces and AST) each
# cross behind a `Ref`: an Enzyme rule cannot take a by-value struct that mixes arrays with
# plain values (the sink, the plan), which fails Enzyme's calling convention before the rule
# runs (EnzymeAD/Enzyme.jl#3875, BrambleEnzymePolyesterExt). The form's parts cross on
# their own so that a rule reads the coefficients through the form's derivative, and never
# copies the whole form (its assembly cache). The `Ref` method below unwraps them and
# inlines, so a plain call allocates nothing.
@noinline _mf_run_bands!(::CpuPolyester, s, a, plan, nbands::Int, walk = nothing) = _late(
    _batch_mf_bands!, Ref(s), Ref((plan, _walk_cut(walk))), Ref(_mf_form_parts(a)), nbands)

@inline function _batch_mf_bands!(
        s::Base.RefValue{<:ActionSink}, parts::Base.RefValue{<:Tuple},
        form::Base.RefValue{<:Tuple}, nbands::Int)
    plan, walk = parts[]
    return _late(_batch_mf_bands!, s[], form[], plan, nbands, walk)
end

"""
    _batch_mf_bands!(s::ActionSink, form::Tuple, plan::_MFFusedPlan, nbands::Int, walk) -> Nothing

[`CpuPolyester`](@ref)'s fused sweep, filled by `BramblePolyesterExt`: one `Polyester.@batch`
task per band of `nbands`, each walking every unit of the form whose parts `form` holds
(`_mf_form_parts`) over its band of `plan`, cut to `walk` (`_WalkCut`, `_ColourRows`, a
half-sweep's `_RBWalk`, or `nothing`), as `_mf_band_task!` does. Its `src/` method only
throws, naming Polyester;
`BramblePolyesterExt` defines the one that runs.
"""
@noinline function _batch_mf_bands!(s, form, plan, nbands::Int, walk)
    return _throw_cpubatch_without_polyester(:_batch_mf_bands!)
end

# The sink, the plan with its walk, and the form's walked parts (its spaces and AST) each
# reach the `CpuThreaded` method behind a `Ref`, as `_batch_mf_bands!`'s do above: an Enzyme
# rule cannot take the sink or the plan by value (EnzymeAD/Enzyme.jl#3875), and
# `BrambleEnzymeExt`'s rule reads the coefficients through the form's parts, the plan's
# build being inactive. The bands take the form from the parts' `Ref`, never from the plan,
# which holds only the form's identity (`_MFFusedPlan`), so the method that makes the `Ref`s
# inlines. `CpuThreadTeams` takes the same `Ref`s and runs the bands on the team.
@inline _mf_run_bands!(p::Union{CpuThreaded, CpuThreadTeams}, s, a, plan, nbands::Int,
    walk = nothing) = _mf_run_bands!(
    p, Ref(s), Ref((plan, walk)), Ref(_mf_form_parts(a)), nbands)

@inline function _mf_run_bands!(::CpuThreaded, sink::Base.RefValue, parts::Base.RefValue,
        form::Base.RefValue, nbands::Int)
    plan, walk = parts[]
    return _mf_spawn_bands!(sink[], form[], plan, walk, nbands)
end

# One team chunk per band. The `Ref`s are unwrapped before the region, so none reaches the
# closure the team runs.
@inline function _mf_run_bands!(::CpuThreadTeams, sink::Base.RefValue,
        parts::Base.RefValue, form::Base.RefValue, nbands::Int)
    plan, walk = parts[]
    s = sink[]
    return _team_bands!(_mf_band_task!, nbands, s.y, s, walk, form[], plan, nbands)
end

# The spawned tasks share one `Ref` to the sink, the form's parts and the plan.
@noinline function _mf_spawn_bands!(s, form, plan, walk, nbands::Int)
    shared = Ref((s, form, plan))
    @sync begin
        for b in 2:nbands
            Threads.@spawn _mf_spawned_band!(shared, walk, b)
        end
        _mf_band_task!(s.y, s, walk, form, plan, nbands, nbands, 1)
    end
    return nothing
end
