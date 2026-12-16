# interpolation.jl
#
# The numerical half of the interpolation family: the operators that act on grid functions and
# build matrices. The AST nodes the same names build when handed a `LazyOp` live in
# `interpolation_node.jl`, which is included after the AST core (`ast/ast.jl`, `common.jl`,
# `expression.jl`, `operators/node_family.jl`) that the node half needs.

#===========================================================================#
# Interpolation between two grid functions built over different meshes.
#
# Enables transfers of grid functions between distinct leaf meshes within
# composite spaces. The numeric operators (`πₕ` / `πₕ!`) live here, alongside
# the other operators over `VectorElement`, following the `Xₕ` / `Xₕ!` in-place
# convention used by `Rₕ` / `Rₕ!` and `avgₕ` / `avgₕ!`. The symbolic AST wrapper `πₕ` (taking
# one argument) is defined in `interpolation_node.jl`, distinguished by dispatch arity.
#===========================================================================#

#===========================================================================#
# Out-of-domain policy
#
# `locate_cell` clamps which *cell* an outside point is read against to the boundary
# cell, but not the fraction `x` is weighted by inside it, so a point beyond the boundary
# would otherwise interpolate as a silent linear extrapolation along that cell's own slope,
# with blend weights that still sum to one. `outside` names that choice explicitly.
#
# The accepted values are
#
#     :error        -- (the default) throw, naming the point and the domain extent
#     :clamp        -- clamp the point to the domain, then interpolate there
#     :extrapolate  -- extend the end cells' linear blend
#     a Number      -- return this value outright (e.g. 0.0, NaN), bypassing the blend
#
# A point outside by no more than a handful of `eps`, relative to the domain extent, is
# treated as exactly on the boundary under *every* policy, `:error` included: this is what
# keeps `πₕ` between two meshes over the same nominal domain from tripping over floating-
# point endpoint noise (the acceptance criterion of the out-of-domain policy).
#
# The fill-value policy is pointwise-only, by mathematical necessity, not by omission:
# `interpolation_matrix`/`InterpolationNode` (both below) represent
# interpolation as a *linear* map, `P * parent(src)`, and a row that returns a constant
# regardless of `src` cannot be written as a weighted combination of `src`'s own entries
# unless that constant is exactly zero. Those two paths accept only the three symbols and
# reject a Number outright, with a message saying why; `interpolate_at`/`πₕ`/`πₕ!` and the
# one-argument symbolic `πₕ(uₕ)` (a source, not a matrix) accept all four.
#===========================================================================#

# 8, not 1: measured against the actual boundary mismatch two independently constructed
# meshes over the same nominal domain can carry (a handful of ULPs from unrelated rounding
# in each mesh's own point generation), with margin -- a tolerance that just barely covers
# today's worst case is one rounding-mode change away from failing again.
@inline function _interp_tol(lo, hi)
    T = promote_type(typeof(lo), typeof(hi))
    return 8 * eps(T) * max(one(T), abs(hi - lo))
end

@inline function _interp_near_boundary(lo, hi, x)
    tol = _interp_tol(lo, hi)
    return (lo - tol) <= x <= (hi + tol)
end

@noinline function _throw_outside_domain(x, lo, hi)
    throw(
        ArgumentError(
        "interpolation point $x lies outside the domain [$lo, $hi] (outside = :error, " *
        "the default). Pass outside = :clamp, outside = :extrapolate, or an explicit " *
        "fill value (e.g. outside = 0.0 or outside = NaN) to choose what happens there " *
        "instead.",
    ),
    )
end

@noinline function _throw_invalid_outside(outside)
    throw(
        ArgumentError(
        "outside = $(repr(outside)) is not recognised: expected :error, :clamp, " *
        ":extrapolate, or a Number (the fill value returned for an out-of-domain point).",
    ),
    )
end

# `interpolate_at` fetches the 2^D corner values around a single query point one scalar
# read at a time -- fine on the host, but a device transfer hidden inside a scalar call on
# a device-backed element, and one this package refuses rather than perform silently.
# Named after `_throw_no_scalar_point` (mesh/mesh1d.jl), guarding
# before any corner is read rather than mid-blend.
@noinline function _throw_no_scalar_interpolate_at()
    throw(
        ArgumentError(
        "interpolate_at scalar-indexes a device-backed element's corner values one at a " *
        "time, which its own scalar-indexing guard refuses. Use πₕ!/πₕ to interpolate " *
        "onto another grid space's points in bulk, or bring the element to the host first " *
        "with Array(parent(u)) and call interpolate_at on that.",
    ),
    )
end

@noinline function _throw_outside_domain_linear(outside)
    throw(
        ArgumentError(
        "outside = $(repr(outside)) cannot be represented here: interpolation_matrix and " *
        "the symbolic bilinear πₕ(u) are linear maps, P * parent(src), and a row " *
        "that returns a constant regardless of src cannot be written as a weighted " *
        "combination of src's own entries unless that constant is zero. Use :error, " *
        ":clamp, or :extrapolate here; a fill value is only meaningful for the pointwise " *
        "interpolate_at/πₕ/πₕ! and the symbolic source πₕ(uₕ).",
    ),
    )
end

# Validated once, at each public entry point, rather than resolved lazily on first use:
# a bad `outside` should fail before any work is done, not after `_interp_cell_frac` has
# already walked partway through a multi-dimensional point.
@inline _validate_outside(outside::Symbol) = outside in (:error, :clamp, :extrapolate) ||
                                             _throw_invalid_outside(outside)
@inline _validate_outside(::Number) = nothing
@inline _validate_outside(outside) = _throw_invalid_outside(outside)

@inline function _validate_outside_linear(outside::Symbol)
    outside in (:error, :clamp, :extrapolate) || _throw_invalid_outside(outside)
    return nothing
end
@inline _validate_outside_linear(outside) = _throw_outside_domain_linear(outside)

# The three named policies as an isbits value, for the nodes that store one (`GridInterpolant`,
# `InterpolationNode`): a `Symbol` field would make those nodes non-isbits. The public keyword
# stays a `Symbol` (or a fill `Number`); the internals above keep reading it as one, so the
# nodes convert on the way in and back on the way out.
@enum OutsidePolicy::UInt8 OutsideError OutsideClamp OutsideExtrapolate

@inline function _outside_policy(outside::Symbol)
    outside === :error && return OutsideError
    outside === :clamp && return OutsideClamp
    outside === :extrapolate && return OutsideExtrapolate
    return _throw_invalid_outside(outside)
end
@inline _outside_policy(outside::Number) = outside

@inline function _outside_symbol(policy::OutsidePolicy)
    policy === OutsideError && return :error
    policy === OutsideClamp && return :clamp
    return :extrapolate
end
@inline _outside_symbol(outside::Number) = outside

# One coordinate against one axis's domain `[lo, hi]`, already known not to need the
# fill-value short-circuit (that is decided one layer up, in `_interp_cell_frac`, before
# any axis is visited, so this only ever sees the three symbols). A near-boundary point is
# snapped exactly onto the boundary under every policy, `:error` included. Every branch
# returns the promoted type, as `clamp` does: a Float32 point on a Float64 mesh would
# otherwise infer a Union and allocate in the per-axis `ntuple` of the callers (#525).
@inline function _interp_resolve_coord(xd, lo, hi, outside::Symbol)
    _interp_near_boundary(lo, hi, xd) && return clamp(xd, lo, hi)
    outside === :clamp && return clamp(xd, lo, hi)
    outside === :extrapolate && return convert(promote_type(typeof(xd), typeof(lo), typeof(hi)), xd)
    return _throw_outside_domain(xd, lo, hi)
end

@inline function _interp_in_domain(pts::NTuple{D}, x) where {D}
    return all(ntuple(d -> _interp_near_boundary(pts[d][1], pts[d][end], x[d]), Val(D)))
end

"""
    interpolate_at(uₕ::VectorElement, x; outside = :error)

The piecewise (multi)linear interpolant of `uₕ` at the physical point `x`, using `uₕ`'s
own mesh.

Locates the cell of `mesh(space(uₕ))` containing `x` ([`locate_cell`](@ref)) and blends the
``2^D`` grid values at that cell's corners, weighted by `x`'s relative position within it
(the standard bilinear/trilinear construction), exact for any affine function of the
coordinates and correct on a non-uniform mesh, since it reads the mesh's own point
coordinates rather than assuming a fixed step.

`outside` names what happens when `x` falls outside the domain:

  - `:error` (the default): throw an `ArgumentError` naming `x` and the domain extent.
  - `:clamp`: clamp `x` to the domain first, then interpolate there.
  - `:extrapolate`: blend with the boundary cell's own corner weights and slope, unclamped:
    a linear extrapolation rather than a hold.
  - a `Number` (e.g. `0.0`, `NaN`): return this value outright, bypassing the blend.

A point outside by no more than a few `eps`, relative to the domain extent, is always
treated as exactly on the boundary, regardless of `outside` -- this is what keeps `πₕ`
between two meshes over the same nominal domain from tripping over floating-point endpoint
noise at the rim.

`uₕ`'s mesh is read as it is now, so once an in-place mutator (`set_points!`,
`change_points!`, `iterative_refinement!`) has moved it, this throws an `ArgumentError`
(the one [`weights`](@ref) throws) rather than locating `x` on a mesh `uₕ`'s values were
never computed on; call [`gridspace`](@ref) again and rebuild `uₕ` on it.
The same check covers [`πₕ!`](@ref), `πₕ(Wₕ, src)` and the symbolic
source `πₕ(uₕ)`, which all evaluate through here.

On a [`GhostGridSpace`](@ref) it interpolates the physical nodes on the physical mesh, the
first `npoints(Ωₕ)` degrees of freedom: the ghost values never enter, and `x` is outside
the domain of `Ωₕ`, not of the ghosts. A constrained space whose degrees of freedom omit
fixed nodes or whose relations carry data has no grid function in them: `interpolate_at`
throws an `ArgumentError`, and `interpolate_at(Bramble.lift(Cₕ, u), x)` is its
interpolant.

This is the building block both `πₕ!`/`πₕ` (below, the numeric operator) and the
one-argument, symbolic `πₕ` use: `x -> interpolate_at(uₕ, x)` is itself a valid source
function, usable anywhere one is accepted, including directly as [`Rₕ`](@ref)'s own argument:
`πₕ(Wₕ, src)` is `Rₕ` applied to this one function, not a separate mechanism. `Rₕ(Wₕ, f)`
restricts an arbitrary continuous `f`; when `f` happens to be another grid function's own
interpolant, restricting it is interpolating it, which is why `πₕ` generalises `Rₕ` for the
case the source is discrete rather than a closed-form function.

See also [`interpolation_matrix`](@ref), whose `outside` accepts only `:error`, `:clamp`
and `:extrapolate` -- a fill value cannot be represented as a linear map (see the note atop
this file).
"""
function interpolate_at(uₕ::VectorElement{<:ScalarGridSpace{D}}, x; outside = :error) where {D}
    locality(typeof(parent(uₕ))) isa DeviceLocality && _throw_no_scalar_interpolate_at()
    _validate_outside(outside)
    weights(space(uₕ))   # throws once uₕ's mesh has moved
    return _interp_values(uₕ, mesh(space(uₕ)), x, outside)
end

# A ghost space interpolates its physical nodes, the first `npoints` degrees of freedom, on
# the physical mesh: the ghosts are never read, so the cells are those of `Ωₕ` and the
# domain is its own. A space whose degrees of freedom are not a grid function refuses.
function interpolate_at(uₕ::VectorElement{<:GhostGridSpace}, x; outside = :error)
    locality(typeof(parent(uₕ))) isa DeviceLocality && _throw_no_scalar_interpolate_at()
    u = _physical_values(:interpolate_at, uₕ)
    _validate_outside(outside)
    weights(uₕ.space.padded)   # throws once the mesh has moved
    return _interp_values(u, physical_mesh(mesh(uₕ.space)), x, outside)
end

# The blend of the corner values `u[linear index]` of the cell of `Ωₕ` holding `x`.
@inline function _interp_values(u, Ωₕ::AbstractMeshType{1}, x, outside)
    frac = _interp_cell_frac(Ωₕ, x, outside)
    frac === nothing && return outside
    i, t = frac
    # A one-point mesh has no far corner: `t = 0`, so read the near one twice (#860).
    return _interp_lerp(u[i], u[min(i + 1, npoints(Ωₕ))], t)
end

@inline function _interp_values(u, Ωₕ::AbstractMeshType{D}, x, outside) where {D}
    frac = _interp_cell_frac(Ωₕ, x, outside)
    frac === nothing && return outside
    idx, ts = frac
    li = LinearIndices(indices(Ωₕ))

    T = promote_type(eltype(u), typeof(first(ts)))
    # Outside the mesh, fold axis by axis instead (#625): see `_interp_fold`.
    all(t -> zero(t) <= t <= one(t), ts) ||
        return _interp_fold(u, li, idx, ts, 0, Val(D), T)
    acc = zero(T)
    # No far corner along a collapsed axis: it has a single point. Its slot reads the near
    # node and adds nothing, so the sum keeps the bits (and NaNs) of the corners it has.
    for corner in _interp_corners(Val(D))
        w = _interp_corner_weight(ts, corner, Val(D))
        term = acc + w * u[li[idx + _interp_slot(corner, li)]]
        acc = ifelse(_interp_collapsed(corner, li), acc, term)
    end
    return acc
end

# One axis of the blend. Inside the cell (`0 <= t <= 1`) the weighted form, as before.
# Outside it the difference form: once `|t| > 1/eps`, `1 - t` rounds to `-t` and the two
# weighted terms cancel, so a constant field extrapolated far out returned zero (#625).
@inline function _interp_lerp(a, b, t)
    return zero(t) <= t <= one(t) ? (1 - t) * a + t * b : a + t * (b - a)
end

# The `2ᴰ` corner values folded axis by axis in the difference basis: along axis `d`,
# `near + tᵈ * diff`, where `near` folds the axes below `d` on the near face and `diff`
# folds the corner differences across axis `d`. Every subtraction is between corner
# values (or differences of them), never between values already extrapolated: those are
# huge far out, and their difference rounds away (#625). A constant field has every
# difference exactly 0, so it comes back exact, with no `∏ tᵈ` to overflow to `Inf`.
# `mask` has bit `d - 1` set for each axis `d` already differenced. A collapsed axis has
# no far corner and is skipped. Recursion on `Val`, so it allocates nothing.
@inline function _interp_fold(uₕ, li, idx, ts, mask, ::Val{0}, ::Type{T}) where {T}
    return _interp_mixed_diff(uₕ, li, idx, zero(idx), mask, T)
end

@inline function _interp_fold(uₕ, li, idx, ts, mask, ::Val{d}, ::Type{T}) where {d, T}
    size(li, d) == 1 && return _interp_fold(uₕ, li, idx, ts, mask, Val(d - 1), T)
    near = _interp_fold(uₕ, li, idx, ts, mask, Val(d - 1), T)
    diff = _interp_fold(uₕ, li, idx, ts, mask | (1 << (d - 1)), Val(d - 1), T)
    return near + ts[d] * diff
end

# The mixed difference of the corner values across every axis in `mask`, at the corner
# `idx + c`: `mask == 0` is that corner's own value.
function _interp_mixed_diff(
        uₕ, li, idx, c::CartesianIndex{D}, mask, ::Type{T}
)::T where {D, T}
    mask == 0 && return convert(T, uₕ[li[idx + c]])
    k = trailing_zeros(mask) + 1
    rest = mask & (mask - 1)
    far = c + CartesianIndex(ntuple(j -> j == k ? 1 : 0, Val(D)))
    return _interp_mixed_diff(uₕ, li, idx, far, rest, T) -
           _interp_mixed_diff(uₕ, li, idx, c, rest, T)
end

# --- The corner blend, in one place ------------------------------------------------- #
#
# Which cell of `Ωₕ` holds `x`, and where inside it, per direction. Three callers want
# exactly this and nothing more: `interpolate_at` above blends grid *values* with the
# weights, `interpolation_matrix` emits them as matrix entries, and the symbolic
# `InterpolationNode` (below) emits them as stencil entries against
# absolute trial columns. All three go through the one `_interp_cell_frac(Ωₕ, pts, x,
# outside)`, so they cannot drift; they differ only in the coordinates `pts` they hand it:
# the flat vector (1D) or per-axis tuple (D-dim) of `points` on the pointwise and stencil
# paths (the three-argument methods below), `host_points` on the matrix path, which reads
# host arrays whichever device `Ωₕ` lives on.
#
# Returns `(i, t)`/`(idx, ts)` as before, or the sentinel `nothing` when `outside isa
# Number` *and* `x` is genuinely outside the domain -- the one shape change the fill value brings,
# read by `interpolate_at` alone (the only caller a fill value is meaningful for; the
# linear callers validate `outside` down to the three symbols before ever reaching here,
# so `nothing` never arises on those paths).
@inline function _interp_cell_frac(Ωₕ::AbstractMeshType{1}, pts, x, outside)
    lo, hi = pts[1], pts[end]
    if outside isa Number && !_interp_near_boundary(lo, hi, x)
        return nothing
    end
    xc = _interp_resolve_coord(x, lo, hi, outside isa Number ? :extrapolate : outside)
    i = locate_cell(Ωₕ, xc)
    # One point: no cell, `t = 0`, as on a collapsed axis below (#860).
    length(pts) == 1 && return i, zero(xc - pts[1])
    plo, phi = pts[i], pts[i + 1]
    t = phi > plo ? (xc - plo) / (phi - plo) : zero(xc - plo)
    return i, t
end

@inline function _interp_cell_frac(
        Ωₕ::AbstractMeshType{D}, pts::NTuple{D}, x, outside
) where {D}
    if outside isa Number && !_interp_in_domain(pts, x)
        return nothing
    end
    # Every axis is now known to be resolvable without the fill-value short-circuit --
    # either genuinely in bounds, or `outside` is one of the three symbols -- so each
    # per-axis resolution reads a concrete `Symbol`, keeping `ntuple` below uniformly
    # typed (a `Number`/`nothing` mix would not be).
    outside_sym = outside isa Number ? :extrapolate : outside
    xc = ntuple(Val(D)) do d
        _interp_resolve_coord(x[d], pts[d][1], pts[d][end], outside_sym)
    end
    idx = locate_cell(Ωₕ, xc)
    # A collapsed axis (one point) has no cell: `t = 0` there, and every caller drops or
    # zero-weights its far corner, so the axis is a 1×1 identity factor.
    ts = ntuple(Val(D)) do d
        pd = pts[d]
        length(pd) == 1 && return zero(xc[d] - pd[1])
        i = idx[d]
        lo, hi = pd[i], pd[i + 1]
        hi > lo ? (xc[d] - lo) / (hi - lo) : zero(xc[d] - lo)
    end
    return idx, ts
end

# Inference cannot rule out `points` of a 1D mesh being a 1-tuple of coordinates; forward it.
@inline _interp_cell_frac(Ωₕ::AbstractMeshType{1}, pts::Tuple{Any}, x, outside) = _interp_cell_frac(
    Ωₕ, pts[1], x, outside
)

# The pointwise and stencil paths read the mesh's own `points`.
@inline _interp_cell_frac(Ωₕ::AbstractMeshType{1}, x, outside) = _interp_cell_frac(
    Ωₕ, points(Ωₕ), x, outside
)
@inline function _interp_cell_frac(Ωₕ::AbstractMeshType{D}, x, outside) where {D}
    return _interp_cell_frac(Ωₕ, ntuple(d -> points(Ωₕ(d)), Val(D)), x, outside)
end

# A ghost mesh resolves `x` against its physical mesh, as `interpolate_at` on a ghost space
# does: the padded points reach past the domain, so against them a ghost point is inside and
# `outside` never applies. The cell is then shifted into the padded index space the stencil
# columns name. `_padded` first brings the padded mesh up to date with the physical one, as
# `locate_cell` does.
@inline function _interp_cell_frac(G::_GhostMeshLike{1}, x, outside)
    _padded(G)
    frac = _interp_cell_frac(physical_mesh(G), x, outside)
    frac === nothing && return nothing
    i, t = frac
    return i + G.lo[1], t
end
@inline function _interp_cell_frac(G::_GhostMeshLike{D}, x, outside) where {D}
    _padded(G)
    frac = _interp_cell_frac(physical_mesh(G), x, outside)
    frac === nothing && return nothing
    idx, ts = frac
    return idx + CartesianIndex(G.lo), ts
end

# The `2ᴰ` cell corners as a static tuple, in `CartesianIndices` order (axis 1 fastest).
@inline function _interp_corners(::Val{D}) where {D}
    return ntuple(k -> CartesianIndex(ntuple(d -> ((k - 1) >> (d - 1)) & 1, Val(D))), Val(1 << D))
end

# Whether `corner` steps past the last node of some axis of `li`, and its slot clamped there.
@inline function _interp_collapsed(corner::CartesianIndex{D}, li) where {D}
    return any(ntuple(d -> corner[d] > size(li, d) - 1, Val(D)))
end
@inline function _interp_slot(corner::CartesianIndex{D}, li) where {D}
    return CartesianIndex(ntuple(d -> min(corner[d], size(li, d) - 1), Val(D)))
end

# The multilinear weight of one corner: `tᵈ` where the corner is on the far side of
# direction `d`, `1 - tᵈ` where it is on the near side. Over all `2ᴰ` corners these sum to
# one, which is what keeps the interpolant from overshooting.
@inline function _interp_corner_weight(ts::NTuple{D}, corner, ::Val{D}) where {D}
    w = one(eltype(ts))
    for d in 1:D
        w *= corner[d] == 1 ? ts[d] : (1 - ts[d])
    end
    return w
end

"""
    πₕ!(dest::VectorElement, src::VectorElement; outside = :error) -> VectorElement

Fills `dest` with the piecewise (multi)linear interpolant of `src`, sampled at `dest`'s own
mesh points, providing the in-place numeric interpolation operator named after the [`Rₕ!`](@ref)/
[`avgₕ!`](@ref) convention.

`interpolate_at(src, ·)` is a genuine function of a physical point (evaluable anywhere,
not only at `src`'s own grid points), so this is equivalent to `Rₕ!(dest, x -> interpolate_at(src, x; outside))`.
`dest` and `src` may be built over entirely different meshes. `Rₕ!` handles evaluating the interpolant
at each of `dest`'s grid points, following `dest`'s backend [`execution_policy`](@ref).
`outside` is forwarded to [`interpolate_at`](@ref) unchanged; see its docstring for the
policy this decides among.

Every call here re-locates, via [`locate_cell`](@ref), which cell of `src`'s mesh each of
`dest`'s points falls in. Interpolating repeatedly between the same two meshes (a time loop
transferring a coefficient between two composite leaves, say) should build that once instead:
see the [`interpolation_matrix`](@ref)-based method below, following the same "build the
pattern once" shape [`allocate_system_matrix`](@ref)/[`assemble!`](@ref) already use.

When `dest` and `src` are both host-backed, this evaluates `interpolate_at` pointwise as
described above. When either is device-backed, the pointwise path
would compile a device kernel around the host closure `x -> interpolate_at(src, x)` --
which cannot compile, since `interpolate_at` dispatches, calls `locate_cell` and reads
`src`'s own coefficients on the host. Instead, this assembles
`interpolation_matrix(space(dest), space(src); outside)` once and runs it through the
`mul!`-based method below, which uploads `P` and `src` next to `dest` as needed -- so a
fill value (`outside::Number`, meaningless as a linear map) throws the same
`ArgumentError` [`interpolation_matrix`](@ref) itself throws, naming that function.
"""
@inline function πₕ!(dest::VectorElement, src::VectorElement; outside = :error)
    return _πₕ!(locality(typeof(parent(dest))), locality(typeof(parent(src))), dest, src, outside)
end

# Through `GridInterpolant`, not a closure: a fill converts to the blend's type, so the
# call never returns a `Union` and the result's type never hangs on which node is probed.
@inline function _πₕ!(::HostLocality, ::HostLocality, dest, src, outside)
    _validate_outside(outside)
    return Rₕ!(dest, GridInterpolant(src, _outside_policy(outside)))
end

# At least one of dest/src is device-backed: assemble the matrix once and reuse the
# mul!-based method below rather than launching a host closure inside a device kernel.
function _πₕ!(dest_loc, src_loc, dest, src, outside)
    _validate_outside_linear(outside)
    weights(space(src))   # the host path checks inside interpolate_at
    P = interpolation_matrix(space(dest), space(src); outside)
    return πₕ!(dest, P, src)
end

"""
    πₕ!(dest::VectorElement, P::AbstractMatrix, src::VectorElement) -> VectorElement

Fills `dest` via a precomputed [`interpolation_matrix`](@ref) `P` instead of re-locating
each destination point's cell: `parent(dest) .= P * parent(src)`, computed in place via
`mul!`.

`P` must be `interpolation_matrix(space(dest), space(src))` (or an equal-shape matrix
built the same way) -- a mismatched size throws the usual `DimensionMismatch` from `mul!`.
`interpolation_matrix` always returns a host `SparseMatrixCSC`, regardless of `dest`'s own
backend: passing it straight to a device-backed `dest`/`src` would
otherwise fall through `SparseArrays`' own generic sparse-times-vector method, which
scalar-indexes the device vectors one entry at a time. So `P` and `src` are each brought
to `dest`'s own locality first -- `P` uploaded with [`metal_sparse_csr`](@ref) if `dest` is
device-backed and `P` is not already, `src` copied wholesale (never scalar-read) if its
locality disagrees with `dest`'s -- and only then does `mul!` run, zero-allocation once
`P` already lives next to `dest` and `src` (the loop in [`πₕ!`](@ref)'s own docstring
above).

Repeated interpolation between the same two meshes should build `P` once and reuse it here
every subsequent call, exactly as `allocate_system_matrix`/`assemble!` split the sparsity
pattern (expensive, built once) from refilling values (cheap, every step):

```julia
using Bramble: interpolation_matrix
P = interpolation_matrix(space(dest), space(src))
for step in 1:nsteps
    Rₕ!(src, coefficient_at(step))
    πₕ!(dest, P, src)   # no locate_cell search, zero allocations
end
```
"""
@inline function πₕ!(dest::VectorElement, P::AbstractMatrix, src::VectorElement)
    dest_loc = locality(typeof(parent(dest)))
    Pm = _πₕ_matrix(dest_loc, P)
    xs = _πₕ_vector(dest_loc, parent(dest), parent(src))
    mul!(parent(dest), Pm, xs)
    return dest
end

# `P` already lives at `dest`'s locality: nothing to move.
@inline _πₕ_matrix(dest_loc, P) = _πₕ_matrix_at(dest_loc, locality(typeof(P)), P)
@inline _πₕ_matrix_at(loc, ::T, P) where {T} = P

# `dest` is device-backed and `P` the host `SparseMatrixCSC`: uploaded as one bulk
# transfer, on every call. Pass a device `P` to pay it once.
@inline _πₕ_matrix_at(::DeviceLocality, ::HostLocality, P) = metal_sparse_csr(P)

@inline _πₕ_vector(dest_loc, dest_parent, v) = _πₕ_vector_at(dest_loc, locality(typeof(v)), dest_parent, v)
@inline _πₕ_vector_at(loc, ::T, dest_parent, v) where {T} = v

# `src`'s locality disagrees with `dest`'s: move it in one bulk transfer (never a scalar
# read/write) rather than have `mul!` fail trying to read across localities itself.
@inline _πₕ_vector_at(::HostLocality, ::DeviceLocality, dest_parent, v) = Array(v)
@inline function _πₕ_vector_at(::DeviceLocality, ::HostLocality, dest_parent, v)
    xs = similar(dest_parent, length(v))
    copyto!(xs, v)
    return xs
end

"""
    πₕ(Wₕ::ScalarGridSpace, src::VectorElement; outside = :error) -> VectorElement

Evaluates `Rₕ(Wₕ, x -> interpolate_at(src, x; outside))`; see [`πₕ!`](@ref). Distinguished
by multiple dispatch from the one-argument symbolic wrapper `πₕ(uₕ)`, defined below. The
element type is promoted from `Wₕ`'s and `src`'s own, so interpolating a `Dual`-valued
`src` yields a `Dual`-valued result on an undifferentiated `Wₕ`. `outside` is forwarded to
[`interpolate_at`](@ref) unchanged; a fill value joins that promotion and is converted to
the result's element type, whichever grid points fall outside `src`'s domain.
"""
@inline function πₕ(Wₕ::ScalarGridSpace, src::VectorElement; outside = :error)
    _validate_outside(outside)
    return Rₕ(Wₕ, GridInterpolant(src, _outside_policy(outside)))
end

# --- Triplet assembly shared by both dimensionalities of interpolation_matrix ---
#
# The same corner-weight arithmetic interpolate_at uses, emitting (row, col, weight)
# triplets instead of accumulating a value against one src's data, so the two are kept in
# step by construction. `outside` is already validated down to `:error`, `:clamp` or `:extrapolate`
# by `interpolation_matrix` before this runs (see this file's header note on why a fill
# value cannot be represented here). So the fraction helpers below never see the fill-value
# short-circuit `_interp_cell_frac` carries for `interpolate_at` alone.
#
# `point(Ωdest, ·)` and the three-argument `_interp_cell_frac` both read straight off
# `points`/`points(Ωₕ(d))`, which throws outright on a device-backed mesh rather than
# scalar-indexing it one point at a time. So this path hands the four-argument
# `_interp_cell_frac` the `host_points` instead, called exactly once per
# mesh below -- not once per destination point -- so the whole assembly is a host loop over
# host arrays regardless of where `Ωdest`/`Ωsrc` actually live; `locate_cell` is
# the one per-point mesh query left, already safe on a device mesh by construction.

function _interpolation_triplets!(
        rows, cols, vals, Ωdest::AbstractMeshType, Ωsrc::AbstractMeshType{1}, outside::Symbol
)
    li_dest = LinearIndices(indices(Ωdest))
    pts_dest = host_points(Ωdest)
    pts_src = host_points(Ωsrc)
    # A one-point source has no far corner: its zero weight lands on the near column, and
    # `sparse` sums the pair (#860).
    far = length(pts_src) > 1 ? 1 : 0
    for i in indices(Ωdest)
        row = li_dest[i]
        x = pts_dest[row]
        j, t = _interp_cell_frac(Ωsrc, pts_src, x, outside)
        push!(rows, row, row)
        push!(cols, j, j + far)
        push!(vals, 1 - t, t)
    end
end

function _interpolation_triplets!(
        rows, cols, vals, Ωdest::AbstractMeshType, Ωsrc::AbstractMeshType{D}, outside::Symbol
) where {D}
    li_dest = LinearIndices(indices(Ωdest))
    li_src = LinearIndices(indices(Ωsrc))
    pts_dest = host_points(Ωdest)
    pts_src = host_points(Ωsrc)
    for I in indices(Ωdest)
        row = li_dest[I]
        x = ntuple(d -> pts_dest[d][I[d]], Val(D))
        idx, ts = _interp_cell_frac(Ωsrc, pts_src, x, outside)

        # No far corner along a collapsed source axis: it has a single point.
        for corner in _interp_corners(Val(D))
            _interp_collapsed(corner, li_src) && continue
            push!(rows, row)
            push!(cols, li_src[idx + corner])
            push!(vals, _interp_corner_weight(ts, corner, Val(D)))
        end
    end
end

"""
    interpolation_matrix(Wdest::ScalarGridSpace, Wsrc::ScalarGridSpace; outside = :error) -> SparseMatrixCSC

The piecewise (multi)linear interpolant of [`πₕ`](@ref)/[`interpolate_at`](@ref) as
a sparse matrix `P` rather than applied pointwise:
`P * parent(src) ≈ parent(πₕ(Wdest, src))` for any `src::VectorElement` over
`Wsrc`. `P` is `ndofs(Wdest) × ndofs(Wsrc)`, generally rectangular (since `Wdest` and
`Wsrc` are built over different meshes), with at most ``2^D`` nonzero entries per row:
the corner weights of the source cell [`locate_cell`](@ref) places that destination point in.

`outside` accepts only `:error` (the default), `:clamp`, and
`:extrapolate` -- not a fill value, unlike [`interpolate_at`](@ref): `P` is a linear map,
and a row that returns a constant regardless of `src` cannot be written as a weighted
combination of `src`'s own entries unless that constant is exactly zero. Passing a `Number`
throws, naming this. Agrees entry-for-entry with pointwise `interpolate_at` under each of
the three policies it does accept, except far outside the domain under `:extrapolate`:
once a cell fraction `t` passes `1/eps`, `1 - t` rounds to `-t` and `P`'s corner weights
cancel, while `interpolate_at` blends differences there and keeps a constant constant.

Unlike [`D₋ₓ`](@ref)`(Wₕ)` and the other operator matrices, this is always a
`SparseMatrixCSC`, regardless of either space's own backend `matrix_type`. Those matrices
are built by [`stencil_matrix`](@ref) from a fixed stencil of diagonal offsets, but which
source cell a destination point falls in has no such regular structure across two
independent meshes: it is genuinely sparse and irregular, assembled directly from `locate_cell`
rather than read off a fixed stencil. Converting the result to another matrix type,
where that is meaningful, is left to the caller.
"""
function interpolation_matrix(
        Wdest::ScalarGridSpace{D}, Wsrc::ScalarGridSpace{D}; outside = :error
) where {D}
    _validate_outside_linear(outside)
    Ωdest, Ωsrc = mesh(Wdest), mesh(Wsrc)
    ndest, nsrc = ndofs(Wdest), ndofs(Wsrc)
    T = promote_type(eltype(Wdest), eltype(Wsrc))
    nnz_hint = ndest * 2^D

    rows = sizehint!(Int[], nnz_hint)
    cols = sizehint!(Int[], nnz_hint)
    vals = sizehint!(T[], nnz_hint)

    _interpolation_triplets!(rows, cols, vals, Ωdest, Ωsrc, outside)

    return sparse(rows, cols, vals, ndest, nsrc)
end
