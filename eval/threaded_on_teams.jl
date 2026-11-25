# eval/threaded_on_teams.jl: `CpuThreaded` backed by ThreadTeams, for S5.2 (gpena/Bramble.jl#1125).
#
# Include after `using BrambleThreadTeams`. It replaces, at run time, the bodies of the seven
# functions that hold every `Threads.@threads` loop of `src/` and the two that `@spawn` the
# matrix-free bands, so a `CpuThreaded` call runs on the team instead. Method overwriting is
# refused during precompilation, so this cannot be a package: a real port would edit `src/`.
# Bramble's Enzyme rules for these runners stay in place, so no gradient taken with this file
# loaded says anything about ThreadTeams' rules.
using BrambleThreadTeams: _each!

@noinline function Bramble._static_partials!(partials, n::Int, band::F,
        args::Vararg{Any, N}) where {F, N}
    _each!(k -> (@inbounds partials[k] = band(args..., k); nothing), n)
    return nothing
end

@noinline function Bramble._static_bands!(f::F, nbands::Int, args::Vararg{Any, N}) where {F, N}
    _each!(b -> f(args..., nbands, b), nbands)
    return nothing
end

@noinline function Bramble._static_for!(v, idxs, f::F) where {F}
    _each!(k -> (i = @inbounds idxs[k]; @inbounds v[i] = f(i); nothing), length(idxs))
    return nothing
end

@noinline function Bramble._static_scatter_for!(mats::Tuple, idxs, g::G) where {G}
    _each!(length(idxs)) do k
        i = @inbounds idxs[k]
        @inbounds Bramble._write_components!(mats, g(i), i)
        return nothing
    end
    return nothing
end

@noinline function Bramble._launch_band_colour!(point::P, ax, bidx, nbands, rest) where {P}
    _each!(length(bidx)) do k
        for I in CartesianIndices((rest..., Bramble._band_range(ax, nbands, bidx[k])))
            point(I)
        end
        return nothing
    end
    return nothing
end

@noinline function Bramble._launch_colour!(point::P, idxs) where {P}
    _each!(k -> (point(@inbounds idxs[k]); nothing), length(idxs))
    return nothing
end

@noinline function Bramble._launch_cut_band_colour!(point::P, span, bidx, nbands) where {P}
    _each!(k -> (Bramble._cut_band!(point, nbands, span, bidx[k]); nothing), length(bidx))
    return nothing
end

@noinline function Bramble._mf_spawn_bands!(s, plan, walk, nbands::Int)
    _each!(b -> Bramble._mf_band_task!(s.y, s, walk, plan, nbands, nbands, b), nbands)
    return nothing
end

function Bramble._ghost_mf_bands!(y, op::Bramble.GhostMatrixFreeOperator, x, α, β)
    nb = length(op.outcut) - 1
    Et, cols = op.trial_space.Et, op.walk.cols
    Bramble._closure_columns_band!(op.xpad, Bramble.SparseArrays.getcolptr(Et),
        Bramble.SparseArrays.rowvals(Et), Bramble.SparseArrays.nonzeros(Et), x, cols.ptr,
        cols.lo, cols.hi, cols.grid, cols.lines, 1, 1)
    fill!(op.ypad, zero(eltype(op.ypad)))
    s = Bramble.ActionSink(op.ypad, op.xpad, Bramble._mf_alpha(eltype(op.padded), true),
        nothing, nothing)
    shared = Ref((y, op, α, β, s))
    _each!(b -> Bramble._ghost_mf_walk_band!(shared, b), nb)
    return nothing
end
