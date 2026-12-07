# mesh1d_points.jl: random point generation for a 1D mesh: the opt-in `_MESH1D_RNG` and its
# seeding, the draws and the redraw of tied points. The mesh type and its accessors stay in
# `mesh1d.jl`; metrics are in `mesh1d_metrics.jl`, building and refining in `mesh1d_build.jl`.

# Draws come from the global RNG unless `_seed_mesh1d_rng!` armed `_MESH1D_RNG`. Device
# kernel launches consume global draws (#320), and existing `Random.seed!` calls before a
# mesh build must keep controlling it, so the isolated RNG is opt-in.
const _MESH1D_RNG = Random.Xoshiro()
const _MESH1D_RNG_ARMED = Ref(false)

"""
    _seed_mesh1d_rng!(seed) -> Nothing

Seed the package-local RNG `_generate_random_points!` can draw from, and switch it
onto that RNG instead of `Random.default_rng()` (gpena/Bramble.jl#320). A device backend's
kernel launches (for metrics, fused init, and other work) consume draws from the global RNG
as a side effect of launching, so seeding `Random.default_rng()` alone does not make a host
and device build of the "same" non-uniform mesh agree.

Call this immediately before building one or more non-uniform [`Mesh1D`](@ref)s that must
reproduce the same interior coordinates for a given seed regardless of what any kernel
launch does to the global stream, then call [`_unseed_mesh1d_rng!`](@ref) once done. Code
that never calls this is unaffected: `_generate_random_points!` keeps drawing from
`Random.default_rng()` exactly as it always did, so an existing `Random.seed!(N)` call
immediately before a non-uniform mesh build keeps controlling it.
"""
function _seed_mesh1d_rng!(seed)
    Random.seed!(_MESH1D_RNG, seed)
    _MESH1D_RNG_ARMED[] = true
    return nothing
end

"""
    _unseed_mesh1d_rng!() -> Nothing

Switch `_generate_random_points!` back onto `Random.default_rng()`, undoing
[`_seed_mesh1d_rng!`](@ref). Call this once code that opted into the package-local RNG is
done building its non-uniform mesh(es), so no later, unrelated code silently keeps reading
from it.
"""
function _unseed_mesh1d_rng!()
    _MESH1D_RNG_ARMED[] = false
    return nothing
end

@inline function _generate_random_points!(v)
    _draw_random_points!(v)
    sort!(v)
    return nothing
end

# The unsorted draw behind `_generate_random_points!`, shared with `_redraw_tied_points!`
# so a redraw consumes the same stream, in the same way, as the first draw.
@inline function _draw_random_points!(v)
    if _MESH1D_RNG_ARMED[]
        # Canonical `Float64` draws converted to `eltype(v)`, rather than
        # `rand!(_MESH1D_RNG, v)` directly on `v` itself: Julia's `Float32` and `Float64`
        # samplers consume a different number of bits per draw from the same `Xoshiro`
        # stream, so a `Float32` destination (Metal's only type, gpena/Bramble.jl#308) and a
        # `Float64` one would disagree on the same seed even with the RNG itself perfectly
        # isolated from kernel-launch side effects.
        draws = Vector{Float64}(undef, length(v))
        rand!(_MESH1D_RNG, draws)
        v .= draws
    elseif eltype(v) <: AbstractFloat
        rand!(v)
    else
        # A coordinate type `Random` has no sampler for (a `ForwardDiff.Dual`, #1131) takes
        # `Float64` draws converted, as the seeded branch does; floats keep their stream.
        v .= rand(Float64, length(v))
    end
    return nothing
end

# Redraw rounds `_redraw_tied_points!` tries before giving up.
const _MAX_REDRAW_ROUNDS = 100

# Whether the mapped points `x` fail to increase strictly anywhere.
@inline function _has_tied_points(x)
    @inbounds for k in 2:length(x)
        x[k] <= x[k - 1] && return true
    end
    return false
end

# Interior indices of `x` to redraw: `k` for each tie `x[k] <= x[k - 1]` with `k`
# interior, and `n - 1` when the last interior point rounded onto `x[n]`.
function _tied_interior_indices(x)
    n = length(x)
    tied = Int[]
    @inbounds for k in 2:(n - 1)
        x[k] <= x[k - 1] && push!(tied, k)
    end
    if n >= 3 && x[n] <= x[n - 1] && (isempty(tied) || last(tied) != n - 1)
        push!(tied, n - 1)
    end
    return tied
end

# Random draws on a small eltype collide, and so does the map onto [a, b], which rounds
# distinct canonical draws onto one stored value (gpena/Bramble.jl#494). Redraw only the
# tied interior entries, map them, re-sort the interior and repeat, so a collision-free mesh
# draws nothing extra and a seeded mesh keeps its points. The rounds are bounded: past the
# values representable in (a, b) no draw can succeed.
function _redraw_tied_points!(x, a, b)
    n = length(x)
    for _ in 1:_MAX_REDRAW_ROUNDS
        _has_tied_points(x) || return nothing
        tied = _tied_interior_indices(x)
        u = Vector{eltype(x)}(undef, length(tied))
        _draw_random_points!(u)
        @inbounds for (j, k) in enumerate(tied)
            x[k] = a + u[j] * (b - a)
        end
        sort!(view(x, 2:(n - 1)))
    end
    _has_tied_points(x) || return nothing
    msg = "could not draw $n distinct points in [$a, $b] with eltype $(eltype(x)) " *
          "after $_MAX_REDRAW_ROUNDS redraw rounds; use fewer points, a wider interval " *
          "or a wider eltype"
    throw(ArgumentError(msg))
end
