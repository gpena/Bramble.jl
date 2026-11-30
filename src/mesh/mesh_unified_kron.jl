# mesh_unified_kron.jl
#
# The Kronecker projection (`assembly/kronecker_projection.jl`) on a unified `Mesh`
# (gpena/Bramble.jl#787): the methods `is_separable` and `kronecker_operator` reach, typed
# on `MeshnD` there, with the same bodies on `Mesh`. Each axis factor is assembled on the
# axis mesh the `Mesh` keeps, as on a submesh of a `MeshnD`, so the 1D assembly path runs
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

# The axis markers are those of the axis mesh each factor is assembled on.
function _kron_interior_is_tensor(Ωₕ::Mesh{D}) where {D}
    m = markers(Ωₕ)
    haskey(m, :interior) || return false
    axes_m = ntuple(d -> markers(_axis_mesh(Ωₕ, d)), Val(D))
    all(md -> haskey(md, :interior), axes_m) || return false
    return m[:interior] == foldl(kron, reverse(map(md -> Vector(md[:interior]), axes_m)))
end

# The space of the axis mesh `d` of `Ωₕ`, as `_kron_axis_space` of a `MeshnD` gives the
# space of a submesh. Under a policy other than `CpuSerial` it is built on a serial host axis
# mesh sharing the arrays, since a threaded 1D assembly rounds differently.
function _kron_axis_space(Ωₕ::Mesh, d::Int)
    m = _axis_mesh(Ωₕ, d)
    execution_policy(backend(m)) isa CpuSerial && return gridspace(m)
    return gridspace(_new_axis_mesh(_st(Ωₕ), d, backend(eltype(Ωₕ))))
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
