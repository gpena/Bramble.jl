# linear_sweeps.jl

# The linear form's point scatter, Polyester bridge and parallel core.

# The threaded pass over one colour, writing directly into `b`.
"""
    _scatter_linear_point!(b, sp, term, I, lin_indices, mesh_markers, offset, α = true) -> Nothing

Add one grid point's stencil contributions to `b`.

Shared by the banded and the point-coloured sweep, so the two cannot drift apart.
"""
@inline function _scatter_linear_point!(
        b::AbstractVector,
        sp,
        term::TERM,
        I::CartesianIndex,
        lin_indices,
        mesh_markers,
        offset::Int,
        α = true
) where {TERM}
    stencil = local_stencil(term, sp, I, mesh_markers, lin_indices[I])

    for (off_v, weight) in stencil
        Iv = I + CartesianIndex(off_v)

        if checkbounds(Bool, lin_indices, Iv)
            @inbounds b[lin_indices[Iv] + offset] += α * weight
        end
    end
    return nothing
end

# One point of a right-hand-side sweep (`_sweep_coloured!`, bilinear_sweep.jl):
# `_scatter_linear_point!` into `b` at `I`.
struct _LinearPoint{B, S, M, L, K, A}
    b::B
    sp::S
    term::M
    lin_indices::L
    mesh_markers::K
    offset::Int
    α::A
end
@inline (p::_LinearPoint)(I) = _scatter_linear_point!(
    p.b, p.sp, p.term, I, p.lin_indices, p.mesh_markers, p.offset, p.α)

# A right-hand side's band under `CpuThreadTeams` walks one loop per axis, the last axis
# outermost, in the order `CartesianIndices` gives (#1548). Walked as one
# `CartesianIndices`, `assemble!` of a 3D right-hand side took 1.36 to 1.66 times
# Polyester's time at 33³ and 65³ (graded mesh, 2 threads); with these loops, 0.48 to 0.52
# as the team extension caches it and 0.86 to 0.89 compiled in a session. Reading the
# point's fields into locals in the task first changed it by 2% at most, alone or with
# these loops.
@noinline function _launch_band_colour!(::CpuThreadTeams, point::_LinearPoint, ax, bidx,
        nbands, rest)
    _team_bands!(length(bidx)) do _, k
        for j in _band_range(ax, nbands, @inbounds bidx[k])
            _each_axis(point, rest, (j,))
        end
    end
    return nothing
end

# `point` at every index whose trailing coordinates are `J`, the leading ones walked over
# `rs`, the first fastest.
@inline _each_axis(point::P, ::Tuple{}, J) where {P} = point(CartesianIndex(J))
@inline function _each_axis(point::P, rs::Tuple, J) where {P}
    for i in last(rs)
        _each_axis(point, Base.front(rs), (i, J...))
    end
    return nothing
end

@inline _sweep_bands!(policy::CpuPolyester, p::_LinearPoint, ax, bidx, nbands::Int, rest) = _sweep_linear_band_colour!(
    policy, p.b, p.sp, p.term, ax, bidx, nbands, rest, p.lin_indices, p.mesh_markers,
    p.offset, p.α)
@inline _sweep_points!(policy::CpuPolyester, p::_LinearPoint, idxs) = _sweep_colour!(
    policy, p.b, p.sp, p.term, idxs, p.lin_indices, p.mesh_markers, p.offset, p.α)

"""
    _sweep_linear_band_colour!(policy, b, sp, term, ax, bidx, nbands, rest, lin_indices, mesh_markers, offset, α = true) -> Nothing

Scatter one band colour of `term` into `b` under [`CpuPolyester`](@ref), the spread
`_sweep_bands!` makes of a point.

Two points collide only when they write the same entry of `b`, which needs their difference
to lie inside the stencil's reach in every axis at once. Being at least `strides[D]` apart
along the banded axis rules that out on its own, so alternate slabs never race. A term that
reaches only its own point cannot collide at all, and then `bidx` is every band at once.
"""
@noinline function _sweep_linear_band_colour!(
        ::CpuPolyester,
        b::AbstractVector,
        sp,
        term::TERM,
        ax,
        bidx,
        nbands::Int,
        rest,
        lin_indices,
        mesh_markers,
        offset::Int,
        α = true
) where {TERM}
    return _late(
        _batch_linear_band_sweep!,
        b, Ref((sp, term, mesh_markers, α)), ax, bidx, nbands, rest, lin_indices, offset
    )
end

"""
    _batch_linear_band_sweep!(b, sp, term, ax, bidx, nbands, rest, lin_indices, mesh_markers, offset, α) -> Nothing

[`CpuPolyester`](@ref)'s counterpart of the `Threads.@threads` body in
`_launch_band_colour!`, filled by `BramblePolyesterExt`.
Its `src/` method only throws, naming Polyester; `BramblePolyesterExt` defines the one that
runs.
"""
@noinline function _batch_linear_band_sweep!(
        b, sp, term, ax, bidx, nbands, rest, lin_indices, mesh_markers, offset, α
)
    return _throw_cpubatch_without_polyester(:_batch_linear_band_sweep!)
end

# Both sweep hooks take the parts `(sp, term, mesh_markers, α)` behind a `Ref` from their
# `CpuPolyester` callers, for Enzyme's calling convention, as the replay hooks take theirs
# (`_batch_bilinear_colour_replay!`, bilinear_sweep.jl). These methods unwrap them; they
# inline, so a plain call builds no `Ref` and allocates nothing.
@inline function _batch_linear_band_sweep!(
        b, parts::Base.RefValue{<:Tuple}, ax, bidx, nbands, rest, lin_indices, offset
)
    sp, term, mesh_markers, α = parts[]
    return _late(_batch_linear_band_sweep!, b, sp, term, ax, bidx, nbands, rest,
        lin_indices, mesh_markers, offset, α)
end

# One colour under `CpuPolyester`, reached from `_sweep_points!` on the *effective*
# execution policy (`_sweep_parallel!` computes it), so a `CpuPolyester` sweep never
# silently threads with the wrong mechanism. `CpuSerial` never reaches the sweeps:
# `_effective_parallel_policy` hands it any policy but `CpuSerial`.
@noinline function _sweep_colour!(
        ::CpuPolyester, b::AbstractVector, sp, term::TERM, idxs, lin_indices, mesh_markers, offset::Int, α = true
) where {TERM}
    return _late(
        _batch_linear_colour_sweep!, b, Ref((sp, term, mesh_markers, α)), idxs, lin_indices,
        offset)
end

"""
    _batch_linear_colour_sweep!(b, sp, term, idxs, lin_indices, mesh_markers, offset, α) -> Nothing

[`CpuPolyester`](@ref)'s counterpart of the `Threads.@threads` body in `_launch_colour!`,
filled by `BramblePolyesterExt`. Its `src/` method only throws,
naming Polyester; `BramblePolyesterExt` defines the one that runs.
"""
@noinline function _batch_linear_colour_sweep!(b, sp, term, idxs, lin_indices, mesh_markers, offset, α)
    return _throw_cpubatch_without_polyester(:_batch_linear_colour_sweep!)
end

# The `Ref` method, as `_batch_linear_band_sweep!`'s above.
@inline function _batch_linear_colour_sweep!(
        b, parts::Base.RefValue{<:Tuple}, idxs, lin_indices, offset)
    sp, term, mesh_markers, α = parts[]
    return _late(_batch_linear_colour_sweep!, b, sp, term, idxs, lin_indices, mesh_markers,
        offset, α)
end

# Every colour in turn (`_sweep_coloured!`, bilinear_sweep.jl). `policy` is the
# *effective* policy (`_effective_parallel_policy(sp)`, computed once here): `CpuSerial` is
# coerced to `CpuThreaded` since every call into this function is already on the
# forced-threaded path (`_assemble_linear_parallel_core!`, entered from a non-`CpuSerial`
# branch, or from `assemble_parallel!`'s own "regardless of policy" contract);
# `CpuPolyester` and `CpuThreadTeams` pass through unchanged so the colour/band sweeps reach
# their own runners instead of `Threads.@threads`. Dirac summands are scattered after the
# sweep, serially, at their points' cells (`_scatter_term!`, linear.jl).
function _sweep_parallel!(
        b::AbstractVector, sp, term::TERM, grid_inds, strides, offset::Int, α = true
) where {TERM}
    rest, points = _split_point_terms(term)
    _sweep_rest!(b, sp, rest, grid_inds, strides, offset, α)
    return _scatter_point_terms!(b, sp, points, offset, α)
end

@inline _sweep_rest!(b::AbstractVector, sp, ::Nothing, grid_inds, strides, offset::Int, α) = b
function _sweep_rest!(
        b::AbstractVector, sp, term::TERM, grid_inds, strides, offset::Int, α
) where {TERM}
    lin_indices = LinearIndices(indices(mesh(sp)))
    bound, mesh_markers = _bind_walk(term, sp)
    point = _LinearPoint(b, sp, bound, lin_indices, mesh_markers, offset, α)
    _sweep_coloured!(_effective_parallel_policy(sp), Ref(point), grid_inds, strides)
    return b
end

function _assemble_linear_parallel_core!(
        b::AbstractVector, space, ast::AST_TYPE, α = true
) where {AST_TYPE}
    _each_walk_unit(ast, eltype(space)) do t
        strides = _term_colour_strides(t)
        return _sweep_parallel!(b, space, t, indices(mesh(space)), strides, 0, α)
    end
    return b
end

function _assemble_linear_core!(
        b::AbstractVector, space::CompositeGridSpace{N}, ast::AST_TYPE, α = true
) where {N, AST_TYPE}
    return _route_terms!(b, ast, _form_leaves(space), α)
end
