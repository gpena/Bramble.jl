# bilinear_sweep.jl

# The band-then-colour sweep (`_sweep_bilinear!` and its threaded and serial runners), the
# `CpuPolyester` replay hooks, and the refill entry `_assemble_bilinear_cached!`.
# The replay targets the sweep writes through are in bilinear_replay_targets.jl; the
# record/replay cache is in bilinear_execution.jl.

# --- One band-then-colour sweep, bilinear and linear -------------------------------- #
#
# A threaded sweep runs its assembly's per-point step over a band-then-colour walk of the
# grid. The step is a functor, `_BilinearPoint` below and `_LinearPoint` (linear_sweeps.jl) for a
# right-hand side, so the walk (`_sweep_coloured!`) and its `Threads.@threads` loops
# (`_static_band_colour!`, `_static_colour!` and their serial pairs) are written once. The
# driver reaches them through `_sweep_bands!`/`_sweep_points!`, dispatched on the policy:
# `CpuThreaded` and `CpuThreadTeams` hand the functor whole to their runners, and
# `CpuPolyester` spreads it into its own `_batch_*` hooks, which keep their arguments
# (`_sweep_band_colour!`/`_sweep_bilinear_colour!` here, `_sweep_linear_band_colour!` and
# `_sweep_colour!` in linear_sweeps.jl). The matrix-free product's batched target unwraps in
# matrix_free.jl.

# One point of a bilinear sweep: `_sweep_point!` through `target` at `I`. `sp` is the walked
# leaf, or a cut walk of it (`_RowRestricted`), whose bands visit its points alone
# (`_each_walked`); each point reads the leaf.
struct _BilinearPoint{T, S, M, L, K}
    target::T
    sp::S
    term::M
    lin_indices::L
    mesh_markers::K
    row_offset::Int
    col_offset::Int
end
@inline (p::_BilinearPoint)(I) = _sweep_point!(
    p.target, p.term, _unwalk(p.sp), I, p.lin_indices, p.mesh_markers, p.row_offset,
    p.col_offset)

# One colour of bands or of points, threaded. Each method stays out of line, as the
# per-policy methods it replaces did, so a launch is one call; `point::P` makes the method
# specialise on the functor and so on the term's type.
@noinline _sweep_bands!(::CpuThreaded, point::P, ax, bidx, nbands::Int, rest) where {P} = _threaded_bands!(
    point, ax, bidx, nbands, rest)
@noinline _sweep_bands!(::CpuThreadTeams, point::P, ax, bidx, nbands::Int, rest) where {P} = _team_bands_colour!(
    point, ax, bidx, nbands, rest)
@noinline _sweep_points!(::CpuThreaded, point::P, idxs) where {P} = _threaded_colour!(
    point, idxs)
@noinline _sweep_points!(::CpuThreadTeams, point::P, idxs) where {P} = _team_colour!(
    Ref(point), idxs)

# `CpuPolyester` keeps the spread: its hooks and the Enzyme rules written for them take the
# parts, not the functor.
@inline _sweep_bands!(policy::CpuPolyester, p::_BilinearPoint, ax, bidx, nbands::Int, rest) = _sweep_band_colour!(
    policy, p.target, p.sp, p.term, ax, bidx, nbands, rest, p.lin_indices, p.mesh_markers,
    p.row_offset, p.col_offset)
@inline _sweep_points!(policy::CpuPolyester, p::_BilinearPoint, idxs) = _sweep_bilinear_colour!(
    policy, p.target, p.sp, p.term, idxs, p.lin_indices, p.mesh_markers, p.row_offset,
    p.col_offset)

# The `Threads.@threads :static` loop over the slabs of one band colour and the same bands
# run in order on the calling task, the pair `_static_or_serial` picks between. `point` is
# the sweep's per-point functor.
#
# Each threaded runner hands its loop to a `_launch_*` function of the same arguments.
# `BrambleEnzymeExt` rules the runner, and the launch is inactive to Enzyme: every
# differentiated call meets the runner's rule, so no derivative passes through a launch.
# Where a sweep is inactive (a ghost form's constant `A_pad` replay), Enzyme clones the
# caller without frees, callees included, and a rule does not stop the clone. An inactive
# function does, before Base's scheduler under `Threads.@threads`, whose runtime calls
# Enzyme cannot clone (gpena/Bramble.jl#1157).
@noinline _static_band_colour!(point::P, ax, bidx, nbands, rest) where {P} = _launch_band_colour!(
    point, ax, bidx, nbands, rest)
@noinline function _launch_band_colour!(point::P, ax, bidx, nbands, rest) where {P}
    Threads.@threads :static for b in bidx
        for I in CartesianIndices((rest..., _band_range(ax, nbands, b)))
            point(I)
        end
    end
    return nothing
end
EnzymeRules.inactive(::typeof(_launch_band_colour!), args...) = nothing

@noinline function _serial_band_colour!(point::P, ax, bidx, nbands, rest) where {P}
    for b in bidx
        for I in CartesianIndices((rest..., _band_range(ax, nbands, b)))
            point(I)
        end
    end
    return nothing
end

# The same pair over the points of one colour.
@noinline _static_colour!(point::P, idxs) where {P} = _launch_colour!(point, idxs)
@noinline function _launch_colour!(point::P, idxs) where {P}
    Threads.@threads :static for I in idxs
        point(I)
    end
    return nothing
end
EnzymeRules.inactive(::typeof(_launch_colour!), args...) = nothing

@noinline function _serial_colour!(point::P, idxs) where {P}
    for I in idxs
        point(I)
    end
    return nothing
end

# One band colour, or one point colour, under `CpuThreaded`. The point crosses
# `_static_or_serial` behind a `Ref` on both sides (`_threaded_bands_ref!` before its
# `try`, `_static_band_colour_ref!` after), each unwrapped inline so a plain call allocates
# nothing. `BrambleEnzymeExt` rules both: Enzyme's calling convention refuses a by-value
# point mixing arrays with plain values (EnzymeAD/Enzyme.jl#3875), and compiling the `try`
# puts the point in a volatile slot whose `Bool` padding Enzyme cannot type. Reverse and
# forward differentiate without the rules, but a batch reverse aborts in LLVM verification.
# #1179 upstream: EnzymeAD/Enzyme.jl#4192
@inline _threaded_bands!(point::P, ax, bidx, nbands::Int, rest) where {P} = _threaded_bands_ref!(
    Ref(point), ax, bidx, nbands, rest)
@inline _threaded_bands_ref!(r::Base.RefValue, ax, bidx, nbands::Int, rest) = _static_or_serial(
    _static_band_colour_ref!, _serial_band_colour!, r[], ax, bidx, nbands, rest)
@inline _static_band_colour_ref!(point::P, ax, bidx, nbands, rest) where {P} = _static_band_colour!(
    Ref(point), ax, bidx, nbands, rest)
@inline _static_band_colour!(r::Base.RefValue, ax, bidx, nbands, rest) = _static_band_colour!(
    r[], ax, bidx, nbands, rest)

# A cut walk's band colour (#884): each band balanced (`_cut_slices`), its slab visiting
# the walk's points in it alone (`_each_walked`). Its tasks take the band from the walk the
# point holds and `span`, rather than capture the axes or the band starts: the
# `Threads.@threads` closure is then no larger than a whole walk's.
@inline function _threaded_bands!(point::_BilinearPoint{T, <:_RowRestricted},
        ax::_CutAxis, bidx, nbands::Int, _) where {T}
    return _static_or_serial(
        _static_cut_band_colour_ref!, _serial_cut_band_colour!, point, ax.span, bidx, nbands)
end
@inline _static_cut_band_colour_ref!(point::P, span, bidx, nbands) where {P} = _static_cut_band_colour!(
    Ref(point), span, bidx, nbands)
@inline _static_cut_band_colour!(r::Base.RefValue, span, bidx, nbands) = _static_cut_band_colour!(
    r[], span, bidx, nbands)

@noinline _static_cut_band_colour!(point::P, span, bidx, nbands) where {P} = _launch_cut_band_colour!(
    point, span, bidx, nbands)
@noinline function _launch_cut_band_colour!(point::P, span, bidx, nbands) where {P}
    Threads.@threads :static for b in bidx
        _cut_band!(point, nbands, span, b)
    end
    return nothing
end
EnzymeRules.inactive(::typeof(_launch_cut_band_colour!), args...) = nothing

@noinline function _serial_cut_band_colour!(point::P, span, bidx, nbands) where {P}
    for b in bidx
        _cut_band!(point, nbands, span, b)
    end
    return nothing
end

# The point reads the leaf as the walk does (`_walk_space`), built here in the task: through
# its walk state, a component term's too (#995). Held in the point, the state's meshes grew
# the closure of an L-shaped 13×13 refill to 1008 bytes.
@inline function _cut_band!(point, nbands::Int, span::Int, b::Int)
    ax = axes(point.lin_indices)
    slices = _cut_slices(point.sp.walk, length(last(ax)), nbands, span, b)
    band = CartesianIndices((Base.front(ax)..., slices))
    rsp = _RowRestricted(_walk_space(point.sp.space, typeof(point.term)), point.sp.walk)
    p = _BilinearPoint(point.target, rsp, point.term, point.lin_indices, point.mesh_markers,
        point.row_offset, point.col_offset)
    _each_walked(p, rsp, band)
    return nothing
end
@inline _threaded_colour!(point::P, idxs) where {P} = _static_or_serial(
    _static_colour_ref!, _serial_colour!, point, idxs)
@inline _static_colour_ref!(point::P, idxs) where {P} = _static_colour!(Ref(point), idxs)
@inline _static_colour!(r::Base.RefValue, idxs) = _static_colour!(r[], idxs)

# The same three runners under `CpuThreadTeams`, each loop a team region (`_team_bands!`).
# The point crosses behind a `Ref`, unwrapped inline, as under `CpuThreaded`, with no `try`:
# a held team, or a call nested in a threaded loop, runs the region in order on the caller.
# Each runner hands its region to a `CpuThreadTeams` method of its `_launch_*`, which the
# launch's `EnzymeRules.inactive` already covers (#1157). `_team_bands_colour!` picks the
# band or the cut runner, as `_threaded_bands!` does.
@inline _team_bands_colour!(point::P, ax, bidx, nbands::Int, rest) where {P} = _team_band_colour!(
    Ref(point), ax, bidx, nbands, rest)
@inline _team_bands_colour!(point::_BilinearPoint{T, <:_RowRestricted}, ax::_CutAxis, bidx,
    nbands::Int, _) where {T} = _team_cut_band_colour!(Ref(point), ax.span, bidx, nbands)

@inline _team_band_colour!(r::Base.RefValue, ax, bidx, nbands, rest) = _team_band_colour!(
    r[], ax, bidx, nbands, rest)
@noinline _team_band_colour!(point::P, ax, bidx, nbands, rest) where {P} = _launch_band_colour!(
    CpuThreadTeams(), point, ax, bidx, nbands, rest)
# The band itself is out of line and takes the point's parts one by one, the target's fields
# too, and rebuilds the point around them. With the point read through the region's closure,
# `innerₕ(Δₕ(Δₕ(u)), Δₕ(Δₕ(v)))` in 2D replayed in 1.17 to 1.29 times `CpuPolyester`'s time
# (33² and 129², 2 and 4 threads, iMac M4); this way it takes 0.94 to 1.06 times. The band
# out of line with the target passed whole gained nothing (#1395).
@noinline function _launch_band_colour!(::CpuThreadTeams, point::_BilinearPoint{T}, ax, bidx,
        nbands, rest) where {T}
    _team_bands!(length(bidx)) do _, k
        inds = CartesianIndices((rest..., _band_range(ax, nbands, @inbounds bidx[k])))
        _team_replay_band!(T, inds, point.sp, point.term, point.lin_indices,
            point.mesh_markers, point.row_offset, point.col_offset, _fields(point.target)...)
    end
    return nothing
end
@noinline function _team_replay_band!(::Type{T}, inds, sp, term, lin_indices, mesh_markers,
        row_offset::Int, col_offset::Int, fields::Vararg{Any, N}) where {T, N}
    point = _BilinearPoint(
        T(fields...), sp, term, lin_indices, mesh_markers, row_offset, col_offset)
    for I in inds
        point(I)
    end
    return nothing
end
@inline _fields(t::T) where {T} = ntuple(i -> getfield(t, i), Val(fieldcount(T)))

@inline _team_cut_band_colour!(r::Base.RefValue, span, bidx, nbands) = _team_cut_band_colour!(
    r[], span, bidx, nbands)
@noinline _team_cut_band_colour!(point::P, span, bidx, nbands) where {P} = _launch_cut_band_colour!(
    CpuThreadTeams(), point, span, bidx, nbands)
@noinline function _launch_cut_band_colour!(::CpuThreadTeams, point::P, span, bidx,
        nbands) where {P}
    _team_bands!((_, k) -> _cut_band!(point, nbands, span, @inbounds bidx[k]), length(bidx))
    return nothing
end

# A point colour in `nthreads()` slabs of its points, as `Threads.@threads :static` cuts it.
@inline _team_colour!(r::Base.RefValue, idxs) = _team_colour!(r[], idxs)
@noinline _team_colour!(point::P, idxs) where {P} = _launch_colour!(CpuThreadTeams(), point,
    idxs)
@noinline function _launch_colour!(::CpuThreadTeams, point::P, idxs) where {P}
    _team_bands!(Threads.nthreads()) do n, b
        for j in _band_range(Base.OneTo(length(idxs)), n, b)
            point(@inbounds idxs[j])
        end
    end
    return nothing
end

"""
    _sweep_coloured!(policy, point, grid_inds::CartesianIndices, strides) -> Nothing

Call `point(I)` once for every `I` in `grid_inds`, across threads, so that no two points
closer than `strides` run at once. `policy` is the *effective* policy
([`_effective_parallel_policy`](@ref)), and `point` a `_BilinearPoint` or a `_LinearPoint`,
whose `_sweep_bands!` and `_sweep_points!` methods pick the mechanism.

Bands come first: a colour is then a slab of whole rows, walked contiguously, and there are
two of them however wide the stencil is. Point colouring strides every axis and costs
`prod(strides)` barriers, which on a nine-colour form was slower than not threading at all
(`Dcₓ + Dcᵧ` at 1000x1000: 16.6 ms threaded against 16.4 ms serial, and 8.1 ms banded). A
grid too short to band (a small grid, or a stencil reaching most of the last axis) is point
coloured, which has no width requirement.
"""
function _sweep_coloured!(policy, point::P, grid_inds::CartesianIndices, strides) where {P}
    inds = grid_inds.indices
    D = length(strides)
    ax = inds[D]
    nbands = _band_count(length(ax), strides[D], Threads.nthreads())

    if nbands != 0
        rest = Base.front(inds)
        # A term reaching only its own point cannot collide, so one pass takes every band:
        # contiguous slabs without the second barrier, which such a term would otherwise
        # pay for nothing (it doubled `assemble_parallel!`'s task allocations). The colour
        # is a `StepRange` either way, odd bands before even, so its type never depends on
        # the runtime test (a tuple of one or two ranges would be a Union, #549).
        step = prod(strides) == 1 ? 1 : 2
        for start in 1:step
            _sweep_bands!(policy, point, ax, start:step:nbands, nbands, rest)
        end
        return nothing
    end

    if prod(strides) == 1
        _sweep_points!(policy, point, grid_inds)
        return nothing
    end

    for c in CartesianIndices(strides)
        _sweep_points!(policy, point, _colour_subgrid(grid_inds, c, strides))
    end
    return nothing
end

# The call the sweeps make, their point behind a `Ref` and unwrapped inline, so a plain call
# allocates nothing. `BrambleEnzymeExt` rules it under `CpuThreaded` in forward mode, and
# Enzyme's calling convention refuses the by-value point there (`_threaded_bands!` above).
@inline _sweep_coloured!(policy, r::Base.RefValue, grid_inds::CartesianIndices, strides) = _sweep_coloured!(
    policy, r[], grid_inds, strides)

# One colour under `CpuPolyester`, writing through `target` (a `_ReplayTarget`, or an action
# target, matrix_free.jl). `_sweep_points!` reaches it on the *effective* policy
# (`_sweep_bilinear!` computes it), so a `CpuPolyester` sweep never silently threads with the
# wrong mechanism. `CpuSerial` never reaches the sweeps: `_effective_parallel_policy` hands
# it any policy but `CpuSerial`.
@noinline function _sweep_bilinear_colour!(
        ::CpuPolyester,
        target::_ReplayTarget,
        sp,
        term::TERM,
        idxs,
        lin_indices,
        mesh_markers,
        row_offset::Int,
        col_offset::Int
) where {TERM}
    return _late(
        _batch_bilinear_colour_replay!,
        Ref(target), Ref((sp, term, mesh_markers)), idxs, lin_indices, row_offset, col_offset
    )
end

"""
    _batch_bilinear_colour_replay!(target, sp, term, idxs, lin_indices, mesh_markers, row_offset, col_offset) -> Nothing

[`CpuPolyester`](@ref)'s counterpart of the `Threads.@threads` body in
`_launch_colour!` when it replays: the same loop over `idxs`,
calling [`_replay_point!`](@ref)`(target, term, sp, I, lin_indices, mesh_markers, row_offset,
col_offset)` per point. `target` is a [`_ReplayTarget`](@ref) or an action target. The
loop captures none of them whole: the target's storage vector (`nzval`, or `y` and `x`)
crosses as a top-level argument, the rest of `target`, `sp`, `term` and `mesh_markers` as one
[`_batch_split`](@ref), rebuilt in each task. Its `src/` method only throws, naming
Polyester; `BramblePolyesterExt` defines the one that runs.
"""
@noinline function _batch_bilinear_colour_replay!(
        target, sp, term, idxs, lin_indices, mesh_markers, row_offset, col_offset
)
    return _throw_cpubatch_without_polyester(:_batch_bilinear_colour_replay!)
end

# Both replay hooks take the target and the parts `(sp, term, mesh_markers)` behind a `Ref`
# from their `CpuPolyester` callers. An Enzyme rule cannot take a by-value struct that mixes
# arrays with plain values (the target, the term's functor): the call fails Enzyme's calling
# convention before the rule runs, and a `Ref` passes it (BrambleEnzymePolyesterExt). These
# methods unwrap them for `BramblePolyesterExt`'s sweep. They inline, so a plain call builds
# no `Ref` and allocates nothing; Enzyme does not inline a call that has a rule, so a
# differentiated call reaches the rule with the `Ref`s.
@inline function _batch_bilinear_colour_replay!(
        target::Base.RefValue, parts::Base.RefValue{<:Tuple}, idxs, lin_indices,
        row_offset, col_offset
)
    sp, term, mesh_markers = parts[]
    return _launch_colour_replay!(target[], sp, term, idxs, lin_indices, mesh_markers,
        row_offset, col_offset)
end

# The hook's call into `BramblePolyesterExt`'s sweep, out of line for the reason the
# `CpuThreaded` launches are (`_launch_band_colour!`), and inactive to Enzyme: where the
# replay is inactive (a ghost form's constant `A_pad`), Enzyme clones the caller without
# frees, a hook's body too since its rule does not stop the clone, and the `@batch`
# scheduler holds runtime calls it cannot clone (gpena/Bramble.jl#1157). Only the hooks'
# `Ref` methods call the launches, so every differentiated call meets a rule first. Its
# arguments are the unwrapped values, each typed so the method specializes on it and `_late`
# keeps its static call.
@noinline function _launch_colour_replay!(target::T, sp::S, term::M, idxs::I,
        lin_indices::L, mesh_markers::K, row_offset, col_offset) where {T, S, M, I, L, K}
    return _late(_batch_bilinear_colour_replay!, target, sp, term, idxs, lin_indices,
        mesh_markers, row_offset, col_offset)
end
EnzymeRules.inactive(::typeof(_launch_colour_replay!), args...) = nothing

"""
    _sweep_band_colour!(policy, A, sp, term, ax, bidx, nbands, rest, lin_indices, mesh_markers, row_offset, col_offset) -> Nothing

Scatter one band colour of `term` into `A` under [`CpuPolyester`](@ref), the spread
`_sweep_bands!` makes of a point. `A` is a [`_ReplayTarget`](@ref), whose recorded positions
are written, or an action target.

Each thread takes one slab of the last axis and walks it whole. Two grid points can only
reach the same matrix entry when they are closer than `strides[D]` along that axis -- their
stencil footprints cannot meet otherwise -- so slabs of at least that width, taken every
other one, never write the same entry concurrently, whatever the remaining axes do. A term
that reaches only its own point cannot collide at all, and then `bidx` is every band at
once.
"""
@noinline function _sweep_band_colour!(
        ::CpuPolyester,
        target::_ReplayTarget,
        sp,
        term::TERM,
        ax,
        bidx,
        nbands::Int,
        rest,
        lin_indices,
        mesh_markers,
        row_offset::Int,
        col_offset::Int
) where {TERM}
    wsp, wax, wrest = _batch_walk(sp, ax, rest, nbands)
    return _late(
        _batch_bilinear_band_replay!,
        Ref(target), Ref((wsp, term, mesh_markers)), wax, bidx, nbands, wrest, lin_indices,
        row_offset, col_offset
    )
end

"""
    _batch_bilinear_band_replay!(target, sp, term, ax, bidx, nbands, rest, lin_indices, mesh_markers, row_offset, col_offset) -> Nothing

[`CpuPolyester`](@ref)'s counterpart of the `Threads.@threads` body in
`_launch_band_colour!` when it replays: for each band `b` in
`bidx`, every `I` in `CartesianIndices((rest..., _band_range(ax, nbands, b)))` gets
[`_replay_point!`](@ref)`(target, term, sp, I, lin_indices, mesh_markers, row_offset,
col_offset)`. `target` is a [`_ReplayTarget`](@ref) or an action target, crossing `@batch`
as [`_batch_bilinear_colour_replay!`](@ref) describes. Its `src/` method only throws,
naming Polyester; `BramblePolyesterExt` defines the one that runs.
"""
@noinline function _batch_bilinear_band_replay!(
        target, sp, term, ax, bidx, nbands, rest, lin_indices, mesh_markers, row_offset,
        col_offset
)
    return _throw_cpubatch_without_polyester(:_batch_bilinear_band_replay!)
end

# The `Ref` method, as `_batch_bilinear_colour_replay!`'s above.
@inline function _batch_bilinear_band_replay!(
        target::Base.RefValue, parts::Base.RefValue{<:Tuple}, ax, bidx, nbands, rest,
        lin_indices, row_offset, col_offset
)
    sp, term, mesh_markers = parts[]
    return _launch_band_replay!(target[], sp, term, ax, bidx, nbands, rest, lin_indices,
        mesh_markers, row_offset, col_offset)
end

# The band hook's launch, as `_launch_colour_replay!`.
@noinline function _launch_band_replay!(target::T, sp::S, term::M, ax::A, bidx::B, nbands,
        rest::R, lin_indices::L, mesh_markers::K, row_offset, col_offset
) where {T, S, M, A, B, R, L, K}
    return _late(_batch_bilinear_band_replay!, target, sp, term, ax, bidx, nbands, rest,
        lin_indices, mesh_markers, row_offset, col_offset)
end
EnzymeRules.inactive(::typeof(_launch_band_replay!), args...) = nothing

# The serial fallback for a term whose rows are not a fixed reach from the point being
# visited.
#
# Colouring keeps two concurrently-swept points from writing the same row, and it decides
# which points may run together from the term's own offsets (`_colour_strides` over
# `stencil_offsets`). A test-side interpolation names its rows
# absolutely, through `locate_cell`, so no offset set describes them and two points in
# different colours can land on the same row. The term is swept on one thread instead, which
# is correct at the cost of the threading, and `_has_test_interp` decides it from the type,
# so an ordinary term pays nothing for the choice.
function _sweep_bilinear_serial!(
        A, sp, term::TERM, row_offset::Int, col_offset::Int
) where {TERM}
    Ωₕ = mesh(sp)
    grid_inds = indices(Ωₕ)
    lin_indices = LinearIndices(grid_inds)
    bound, mesh_markers = _bind_walk(term, sp)
    walked = _has_marks(typeof(bound)) ? _split_term(A, bound, term, grid_inds) : bound

    @inbounds for I in grid_inds
        _sweep_point!(A, walked, sp, I, lin_indices, mesh_markers, row_offset, col_offset)
    end
    return nothing
end

# The same over the points of a cut walk (`_RowRestricted`), line piece by line piece.
function _sweep_bilinear_serial!(
        A, rsp::_RowRestricted, term::TERM, row_offset::Int, col_offset::Int
) where {TERM}
    sp = rsp.space
    grid_inds = indices(mesh(sp))
    lin_indices = LinearIndices(grid_inds)
    bound, mesh_markers = _bind_walk(term, sp)
    walked = _has_marks(typeof(bound)) ? _split_term(A, bound, term, grid_inds) : bound
    wrsp = _RowRestricted(_walk_space(sp, typeof(walked)), rsp.walk)
    point = _BilinearPoint(
        A, wrsp, walked, lin_indices, mesh_markers, row_offset, col_offset)
    _each_walked(point, wrsp, grid_inds)
    return nothing
end

# Every colour in turn (`_sweep_coloured!`). `policy` is the *effective* policy
# (`_effective_parallel_policy(sp)`, computed once here): `CpuSerial` is coerced to
# `CpuThreaded` since only a `_ThreadedReplay()` fill calls this function, and a
# `CpuSerial` form reaches it only through `assemble_parallel!`'s "regardless of policy"
# contract (or a leaf whose policy differs from the trial space's); `CpuPolyester` and
# `CpuThreadTeams` pass through unchanged so the colour/band sweeps reach their own runners
# instead of `Threads.@threads`.
function _sweep_bilinear!(
        A, sp, term::TERM, strides, row_offset::Int, col_offset::Int
) where {TERM}
    grid_inds = indices(mesh(sp))
    bound, mesh_markers = _bind_walk(term, sp)
    walked = _has_marks(typeof(bound)) ? _split_term(A, bound, term, grid_inds) : bound
    point = _BilinearPoint(
        A, sp, walked, LinearIndices(grid_inds), mesh_markers, row_offset, col_offset)
    _sweep_coloured!(_effective_parallel_policy(sp), Ref(point), grid_inds, strides)
    return A
end

# The bands of a cut walk (`_RowRestricted`, #884): the bands and colours of the whole grid,
# each band walking only the walk's points in it (`_each_walked`) and reading the leaf as
# the serial cut walk does (`_cut_band!`): through its walk state. Bands still own whole
# slices of the last axis, each holding about as many points (`_cut_slices`). A grid too
# short to band walks its points on one thread, because a point colour is strided and the
# walk's line pieces do not cut it.
function _sweep_bilinear!(
        A, rsp::_RowRestricted, term::TERM, strides, row_offset::Int, col_offset::Int
) where {TERM}
    sp = rsp.space
    grid_inds = indices(mesh(sp))::CartesianIndices
    ax = last(grid_inds.indices)
    nbands = _band_count(length(ax), last(strides), Threads.nthreads())
    if nbands == 0
        _sweep_bilinear_serial!(A, rsp, term, row_offset, col_offset)
        return A
    end
    bound, mesh_markers = _bind_walk(term, sp)
    walked = _has_marks(typeof(bound)) ? _split_term(A, bound, term, grid_inds) : bound
    point = _BilinearPoint(
        A, rsp, walked, LinearIndices(grid_inds), mesh_markers, row_offset, col_offset)
    policy = _effective_parallel_policy(sp)
    rest = Base.front(grid_inds.indices)
    cut = _CutAxis(last(strides))
    step = prod(strides) == 1 ? 1 : 2
    for start in 1:step
        _sweep_bands!(policy, point, cut, start:step:nbands, nbands, rest)
    end
    return A
end

# The one refill entry of every bilinear path (`assemble!`, `assemble_add!`,
# `assemble_parallel!`, a ghost form's cut walk). `mode` comes from `_replay_mode` of the
# trial space's policy, or is `_ThreadedReplay()` for `assemble_parallel!`. Replays the
# form's recording in that mode, recording first when `cache` does not hold one for this
# exact `A` and `ast` (the recording is serial; its own first fill already replays). Under
# `CpuPolyester` without Polyester loaded the threaded replay hooks throw naming it. A device
# matrix replays too: its recording holds positions in its own `mirror`'s CSR layout, so
# only the recording fill searches the mirror, and each fill ends in one bulk flush of the
# mirror to the device. The flush does nothing for a host matrix.
function _assemble_bilinear_cached!(
        mode::_ReplayMode, A::AbstractMatrix, trial_space, test_space, ast,
        cache::_AssemblyCache, α = true, walk = nothing
)
    _assemble_bilinear_core_cached!(
        mode, A, trial_space, test_space, ast, cache, α, walk
    )
    _flush_device_scatter!(A)
    return A
end
