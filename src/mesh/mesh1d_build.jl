# mesh1d_build.jl: building a 1D mesh (`_mesh`), refining it, `change_points!`, `copy`,
# `deepcopy` and `show`. The mesh type and its accessors stay in `mesh1d.jl`; point
# generation is in `mesh1d_points.jl`, metrics in `mesh1d_metrics.jl`.

# Whether the axis [a, b] meshes to a single point: its endpoints are equal once stored in
# the backend's eltype. A Float64 interval narrower than a Float32 ulp is a point in Float32
# storage; both `_mesh` methods (1D here, nD in meshnd.jl) decide collapse through this.
@inline function _storage_collapsed(a, b, backend)
    Tb = eltype(backend)
    return is_collapsed(convert(Tb, a), convert(Tb, b))
end

# A uniform fill of more points than [a, b] holds in the storage eltype rounds neighbours
# onto one value: refuse it, as the non-uniform fill does. One O(n) scan on host; a device
# vector is read once through a host copy.
function _check_uniform_distinct(pts, set)
    _has_tied_points(_host_array(pts)) || return nothing
    a, b = extrema(set)
    return _throw_uniform_ties(length(pts), a, b, eltype(pts))
end

@noinline function _throw_uniform_ties(n, a, b, T)
    msg = "cannot place $n distinct uniform points in [$a, $b] with eltype $T; use " *
          "fewer points, a wider interval or a wider eltype"
    throw(ArgumentError(msg))
end

@noinline function _throw_no_mesh_points(n)
    throw(ArgumentError("a mesh needs at least one point per axis; got $n"))
end

function _mesh(
        Ω::Domain{CartesianProduct{1, T}},
        npts::Tuple{Int},
        unif::Tuple{Bool},
        backend;
        warn_marker_mismatch::Bool = true
) where {T}
    (; set, markers) = Ω
    n_points, = npts
    n_points >= 1 || _throw_no_mesh_points(n_points)

    # Check if the domain is a single point in the storage eltype.
    is_collapsed = _storage_collapsed(extrema(set)..., backend)

    if is_collapsed
        n_points = 1
    end

    is_uniform, = unif

    pts = vector(backend, n_points)

    _half_pts = vector(backend, n_points + 1)
    _half_spacings = vector(backend, n_points)
    _spacings = vector(backend, n_points)

    # A uniform, non-collapsed, device-backed mesh fills all four arrays above in the one
    # fused kernel (gpena/Bramble.jl#303); every other mesh fills `pts` below, then its
    # three derived arrays through `_fill_metrics!`.
    fused_uniform_device = is_uniform && n_points >= 2 && !(pts isa Array)

    if fused_uniform_device
        # in the storage eltype, unlike the host fill's wider type: a device kernel cannot
        # take a Float64 `a` or `h` on a Float32-only device such as Metal
        S = eltype(pts)
        a, b = convert.(S, extrema(set))
        h = (b - a) / (n_points - 1)
        _launch_uniform_mesh1d_init!(
            pts,
            _half_pts,
            _spacings,
            _half_spacings,
            a,
            b,
            h,
            n_points
        )
    elseif pts isa Array
        _points!(pts, set, is_uniform)
    else
        # A device mesh here has one point or is non-uniform: fill a host scratch vector of
        # the storage eltype and copy it over, so the tie redraw sees exactly the values that
        # reach `pts`. Device `rand!`/`sort!` exist, but host generation keeps a seeded mesh
        # identical across backends, at a one-time O(n) construction cost.
        cpu_pts = Vector{eltype(pts)}(undef, n_points)
        _points!(cpu_pts, set, is_uniform)
        copyto!(pts, cpu_pts)
    end
    is_uniform && n_points >= 2 && _check_uniform_distinct(pts, set)

    idxs = CartesianIndices((n_points,))

    # Instantiate the Mesh1D struct with initial (empty) markers. The uniformity flag is set
    # below, once the spacings it is read from are filled.
    state = Mesh1DState(set, idxs, backend, pts, _half_pts, _half_spacings, _spacings,
        is_collapsed, 0, false, _no_marker_words(n_points), _next_mesh_uid())
    mesh = Mesh1D(MeshMarkers(), Dict{Symbol, Int}(), state)

    # The fused uniform path above already filled spacings/half_pts/half_spacings.
    fused_uniform_device || _fill_metrics!(mesh)
    _set_state!(mesh, _restate(_st(mesh); uniform = _computed_uniform(_st(mesh))))

    # A half-point `(a + b) * 0.5` overflows when `a + b` does, even with both points finite
    # (gpena/Bramble.jl#636); `all` reduces on the device for a device vector.
    if !all(isfinite, half_points(mesh))
        a, b = extrema(set)
        _throw_mesh_overflow("half-point", n_points, a, b, eltype(pts))
    end
    # A spacing `b - a` overflows too, with both points finite (gpena/Bramble.jl#867).
    if !all(isfinite, spacings(mesh))
        a, b = extrema(set)
        _throw_mesh_overflow("spacing", n_points, a, b, eltype(pts))
    end
    # A cell measure sums two finite half-spacings and overflows on its own (#970).
    if !all(isfinite, half_spacings(mesh))
        a, b = extrema(set)
        _throw_mesh_overflow("cell measure", n_points, a, b, eltype(pts))
    end

    set_markers!(mesh, markers; warn_marker_mismatch)
    return mesh
end

# `what` names the quantity that overflowed: "half-point", "spacing" or "cell measure".
@noinline function _throw_mesh_overflow(what, n, a, b, T)
    msg = "a mesh of $n points in [$a, $b] with eltype $T makes a $what overflow " *
          "$T. Use a wider eltype"
    throw(ArgumentError(msg))
end

# The refinement fill itself, split out so it can dispatch on the destination: a CPU loop
# for an `Array`, a kernel otherwise.
@inline function _refine_indices_fill!(new_points::Array, old_points, N_old)
    @inbounds @simd for i in 1:N_old
        new_points[2i - 1] = old_points[i]
        if i < N_old
            new_points[2i] = (old_points[i] + old_points[i + 1]) * 0.5
        end
    end
    return nothing
end

function _refine_indices_fill!(new_points::AbstractVector, old_points, N_old)
    _launch_refine_indices!(new_points, old_points, N_old)
    return nothing
end

# The refined points of `Ωₕ`, filled and checked but not committed, or `nothing` when
# there is nothing to refine. A midpoint, spacing or half-point that overflows, or a
# midpoint that rounds onto a neighbour, in the storage eltype throws here, before any
# mutation, so a failed refinement leaves the mesh unchanged; a device vector is read once
# through a host copy.
function _refined_points(Ωₕ::Mesh1D)
    _nothing_to_refine(Ωₕ) && return nothing

    N_old = npoints(Ωₕ)

    N_new = 2 * N_old - 1

    new_points = vector(backend(Ωₕ), N_new)
    old_points = points(Ωₕ)

    _refine_indices_fill!(new_points, old_points, N_old)

    host_points = _host_array(new_points)
    # the half-points and spacings the commit fills, `(x[i] + x[i-1]) * 0.5` and
    # `x[i] - x[i-1]` (gpena/Bramble.jl#867)
    if !all(isfinite, host_points) ||
       any(i -> !isfinite((host_points[i] + host_points[i - 1]) * 0.5), 2:N_new) ||
       any(i -> !isfinite(host_points[i] - host_points[i - 1]), 2:N_new)
        a, b = extrema(set(Ωₕ))
        _throw_refinement_overflow(N_new, a, b, eltype(new_points))
    end
    if _has_tied_points(host_points)
        a, b = extrema(set(Ωₕ))
        _throw_refinement_ties(N_new, a, b, eltype(new_points))
    end
    return new_points
end

@noinline function _throw_refinement_overflow(n, a, b, T)
    msg = "refining to $n points in [$a, $b] with eltype $T makes a midpoint, spacing " *
          "or half-point overflow $T; the mesh is left unrefined. Use a wider eltype"
    throw(ArgumentError(msg))
end

@noinline function _throw_refinement_ties(n, a, b, T)
    msg = "refining to $n points in [$a, $b] with eltype $T rounds a midpoint onto " *
          "a neighbouring point; the mesh is left unrefined. Use fewer refinements, a " *
          "wider interval or a wider eltype"
    throw(ArgumentError(msg))
end

# Commit points from `_refined_points`, with new indices to match.
function _commit_refined_points!(Ωₕ::Mesh1D, new_points)
    new_points === nothing && return nothing
    set_indices!(Ωₕ, CartesianIndices((length(new_points),)))
    _set_points_geometry!(Ωₕ, new_points)
    return nothing
end

# The geometric refinement alone, with markers left untouched: shared by both public
# methods below, neither of which wants the *other*'s marker handling as an intermediate
# step of its own.
function _refine_indices!(Ωₕ::Mesh1D)
    _commit_refined_points!(Ωₕ, _refined_points(Ωₕ))
    return nothing
end

# A `Mesh1D` has nothing to refine when it is collapsed, or is a genuine single-point mesh
# over a non-degenerate domain (both leave `_refine_indices!` a no-op). The one real
# difference from `MeshnD`, which always has something to refine; the rest of the
# refinement/`change_points!` plumbing is shared, in `mesh/interface.jl`
# (gpena/Bramble.jl#68).
@inline _nothing_to_refine(Ωₕ::Mesh1D) = is_collapsed(Ωₕ) || npoints(Ωₕ) <= 1

function change_points!(Ωₕ::Mesh1D, pts)
    _check_not_submesh_of_predicate_parent(Ωₕ, "change_points!(Ωₕ, pts) was asked to move")
    _check_no_predicate_labels(Ωₕ,
        "change_points!(Ωₕ, pts) was asked to move",
        "change_points!(Ωₕ, markers(Ω), pts)")
    return _change_points!(Ωₕ, pts)
end

# The geometry alone, with markers left as they are: what the three-argument form moves the
# points with before it re-evaluates every marker.
function _change_points!(Ωₕ::Mesh1D, pts)
    npts = npoints(Ωₕ)
    npts == length(pts) || _throw_point_count_mismatch(npts, length(pts))

    _check_set_points(Ωₕ, pts)
    return _set_points!(Ωₕ, pts)
end

"""
    Base.copy(Ωₕ::Mesh1D) -> Mesh1D

Create a copy of mesh `Ωₕ`. The copy is shallow with respect to immutable fields
(`set`, `indices`, `backend`, `collapsed`), but deep with respect to mutable data fields
(`pts`, `half_pts`, `half_spacings`, `spacings`, `markers`). The copy keeps the version and
gets an identity of its own.
"""
function Base.copy(Ωₕ::Mesh1D)
    s = _st(Ωₕ)
    c = _restate(s; pts = copy(s.pts), half_pts = copy(s.half_pts),
        half_spacings = copy(s.half_spacings), spacings = copy(s.spacings),
        uid = _next_mesh_uid())
    return _mesh1d_with_markers(_copy_markers(Ωₕ), c, copy(_predicate_labels(Ωₕ)))
end

# An independent copy of the markers of `Ωₕ`, for `copy`. A function of its own, inactive
# to Enzyme while the coordinates `copy` takes stay active: the markers are `BitVector`s
# with no derivative, and Enzyme's own `deepcopy` rule has no forward method for a batch of
# width two or more, the width DifferentiationInterface uses for a gradient, while
# `polygon_spaces` copies the axes of the mesh inside the differentiated function (#1212).
_copy_markers(Ωₕ::AbstractMeshType) = deepcopy(markers(Ωₕ))
EnzymeRules.inactive(::typeof(_copy_markers), args...) = nothing

# A deepcopy is an independent mutable mesh, so it gets a fresh identity: with the uid
# copied, the original and the copy would share (uid, version) after one point change each
# while holding different points. Its marker stamp is fresh too, as `copy`'s is.
function Base.deepcopy_internal(Ωₕ::Mesh1D, dict::IdDict)
    haskey(dict, Ωₕ) && return dict[Ωₕ]::typeof(Ωₕ)
    c = invoke(Base.deepcopy_internal, Tuple{Any, IdDict}, Ωₕ, dict)::typeof(Ωₕ)
    s = _st(c)
    _set_state!(c,
        typeof(s)(s.set, s.indices, s.backend, s.pts, s.half_pts,
            s.half_spacings, s.spacings, s.collapsed, s.version, s.uniform, s.words,
            _next_mesh_uid()))
    setfield!(c, :marker_stamp, _next_mesh_uid())
    return c
end

@inline Base.getindex(Ωₕ::_Mesh1DLike, i::Int) = point(Ωₕ, i)
@inline Base.getindex(Ωₕ::_Mesh1DLike, i::CartesianIndex{1}) = point(Ωₕ, i)

"""
    Base.show(io::IO, Ωₕ::Mesh1D) -> Nothing

Custom display for `Mesh1D` objects with detailed mesh summary, domain information, and markers.
"""
function Base.show(io::IO, Ωₕ::Mesh1D)
    print(io, "Mesh1D{", npoints(Ωₕ), " pts}")
    return nothing
end

function Base.show(io::IO, ::MIME"text/plain", Ωₕ::Mesh1D{BT, CI, VT, T}) where {BT, CI, VT, T}
    return show_block(io) do io
        pp = PrettyPrinter(io)

        n_pts = npoints(Ωₕ)
        topodim = topo_dim(Ωₕ)
        collapsed = is_collapsed(Ωₕ)

        print_mesh_header(pp, "Mesh1D", 1, T)
        println(io)

        print_mesh_summary(pp, n_pts, topodim, collapsed)

        print_mesh_domain_info(pp, set(Ωₕ))

        if !collapsed
            print_mesh_spacing_info(pp, is_uniform(Ωₕ), hₘₐₓ(Ωₕ))
        end

        print_mesh_markers(pp, markers(Ωₕ))
        return nothing
    end
end
