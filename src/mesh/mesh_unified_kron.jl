# mesh_unified_kron.jl
#
# The Kronecker projection (`assembly/kronecker_projection.jl`) on a unified `Mesh`
# (gpena/Bramble.jl#787): the methods `is_separable` and `kronecker_operator` reach, typed
# on `MeshnD` there, with the same bodies on `Mesh`. Each axis factor is assembled on a
# `Mesh{1}` built from the axis data (`_kron_axis_mesh`), so the 1D assembly path runs
# unchanged. The ghost Kronecker path (`_ghost_kron_project`) is not covered.
#
# See also: `mesh_unified.jl`, `_kron_project`

_kron_coef(::Any, ::Mesh) = nothing
_kron_coef(g::Number, Ωₕ::Mesh) = _KronCoef(1, fill(g, npoints(Ωₕ, Tuple)[1]))
function _kron_coef(g::VectorElement, Ωₕ::Mesh)
    space(g) isa ScalarGridSpace && mesh(space(g)) === Ωₕ || return nothing
    return _kron_coef(parent(g), Ωₕ)
end
function _kron_coef(g::AbstractVector, Ωₕ::Mesh{D}) where {D}
    np = npoints(Ωₕ, Tuple)
    length(g) == prod(np) || return nothing
    A = reshape(collect(g), np)
    # Whether every value equals the one at index 1 along axis `e`, the same point otherwise.
    same_along(e) = all(
        I -> isequal(A[I], A[ntuple(k -> k == e ? 1 : I[k], Val(D))...]), CartesianIndices(A))
    varying = filter(e -> !same_along(e), 1:D)
    length(varying) > 1 && return nothing
    d = isempty(varying) ? 1 : only(varying)
    return _KronCoef(d, A[ntuple(e -> e == d ? Colon() : 1, Val(D))...])
end

_kron_coefs(op::Union{TrialFunction, TestFunction}, ::Mesh) = op
function _kron_coefs(op::LazyOp, Ωₕ::Mesh)
    inner = _kron_coefs(op.inner_op, Ωₕ)
    inner === nothing && return nothing
    return _kron_rewrap(op, inner)
end
function _kron_coefs(op::GridFunctionScale{D}, Ωₕ::Mesh) where {D}
    c = _kron_coef(op.grid_function, Ωₕ)
    c === nothing && return nothing
    inner = _kron_coefs(op.inner_op, Ωₕ)
    inner === nothing && return nothing
    return GridFunctionScale{D, typeof(c), typeof(inner)}(c, inner)
end
function _kron_coefs(chains::Tuple, Ωₕ::Mesh)
    out = map(op -> _kron_coefs(op, Ωₕ), chains)
    return any(isnothing, out) ? nothing : map(something, out)
end

_kron_inners(::Type, ::Mesh) = nothing
_kron_inners(w::AbstractInnerProduct, Ωₕ::Mesh) = _kron_inners(typeof(w), Ωₕ)
_kron_inners(::Type{InnerH}, ::Mesh{D}) where {D} = (ntuple(_ -> innerₕ, Val(D)),)
function _kron_inners(::Type{InnerPlus{Dim}}, ::Mesh{D}) where {Dim, D}
    1 <= Dim <= D || return nothing
    return (ntuple(d -> d == Dim ? inner₊ : innerₕ, Val(D)),)
end
function _kron_inners(w::InnerGamma, Ωₕ::Mesh{D}) where {D}
    np = npoints(Ωₕ, Tuple)
    mask = w.mask
    any(d -> mask[d][1] && mask[d][2] && np[d] < 2, 1:D) && return nothing
    return [ntuple(e -> _KronFaceInner(e == d ? s : 0), Val(D))
            for d in 1:D for s in 1:2 if mask[d][s]]
end

# The axis markers are those of the `Mesh{1}` each factor is assembled on.
function _kron_interior_is_tensor(Ωₕ::Mesh{D}) where {D}
    m = markers(Ωₕ)
    haskey(m, :interior) || return false
    axes_m = ntuple(d -> markers(mesh(_kron_axis_space(Ωₕ, d))), Val(D))
    all(md -> haskey(md, :interior), axes_m) || return false
    return m[:interior] == foldl(kron, reverse(map(md -> Vector(md[:interior]), axes_m)))
end

# A `Mesh{1}` over axis `d` of `Ωₕ`, sharing its arrays, with the geometric markers and an
# identity of its own: the submesh a `MeshnD` keeps per axis. The view `Ωₕ(d)` will not do:
# it shares the parent's backend, so it cannot assemble serially under a threaded `Ωₕ`, and
# the assembly walk has no methods for it. The backend is serial on the host when `Ωₕ` runs
# another policy, as `_kron_axis_space` on a `MeshnD` arranges.
function _kron_axis_mesh(Ωₕ::Mesh, d::Int)
    s = _st(Ωₕ)
    be = execution_policy(s.backend) isa CpuSerial ? s.backend : backend(eltype(Ωₕ))
    ax = s.axes[d]
    st = MeshState(projection(s.set, d), be, (ax,), _no_marker_words(length(ax.pts)),
        s.version, _next_mesh_uid())
    m = Mesh(st, MeshMarkers(), Dict{Symbol, Int}())
    mm = MeshMarkers()
    _ensure_geometric_markers!(mm, m)
    _store_markers!(m, mm)
    return m
end

_kron_axis_spaces(Ωₕ::Mesh{D}) where {D} = ntuple(
    d -> gridspace(_kron_axis_mesh(Ωₕ, d)), Val(D))

# The axis spaces of each mesh, with the state they were built from. A `MeshnD` stores its
# submeshes; a `Mesh` has no field for them, and building them afresh at every call cost
# `is_separable` a third more bytes than the old layout. The keys are weak, so an entry
# lives as long as its mesh, and any point or marker change stores a new state, which the
# `===` test sees, so a stale entry is rebuilt rather than read.
const _KRON_AXIS_SPACES = WeakKeyDict{Mesh, Any}()

function _kron_axis_space(Ωₕ::Mesh, d::Int)
    s = _st(Ωₕ)
    E = Tuple{typeof(s), Base.promote_op(_kron_axis_spaces, typeof(Ωₕ))}
    entry = get(_KRON_AXIS_SPACES, Ωₕ, nothing)
    if !(entry isa E && entry[1] === s)
        entry = (s, _kron_axis_spaces(Ωₕ))
        _KRON_AXIS_SPACES[Ωₕ] = entry
    end
    return (entry::E)[2][d]
end

function _kron_project(term::BilinearProduct{D}, Ωₕ::Mesh{D}) where {D}
    inners = _kron_inners(term.inner, Ωₕ)
    inners === nothing && return nothing
    ls = _kron_split(term.left_op)
    ls === nothing || (ls = _kron_coefs(ls, Ωₕ))
    ls === nothing && return nothing
    rs = _kron_split(term.right_op)
    rs === nothing || (rs = _kron_coefs(rs, Ωₕ))
    rs === nothing && return nothing
    if any(_kron_restricts, ls) || any(_kron_restricts, rs)
        _kron_interior_is_tensor(Ωₕ) || return nothing
    end
    spaces = ntuple(d -> _kron_axis_space(Ωₕ, d), Val(D))
    return _kron_project_terms(ls, rs, inners, spaces)
end
