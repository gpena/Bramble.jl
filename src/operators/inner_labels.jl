# inner_labels.jl

# Label resolution for the inner products, moved out of `inner.jl`. It sits before
# `inner.jl`.

# A bare symbol is the common spelling and reads better than a one-tuple. Normalized here
# rather than by a second method, since a keyword's type does not take part in dispatch.
@inline _as_labels(s::Symbol) = (s,)
@inline _as_labels(t::NTuple{N, Symbol}) where {N} = t

# The labels `markers` names, as the type every surface weight holds until `form`, which
# knows the mesh a label is defined on (gpena/Bramble.jl#660): resolving them there is a
# runtime computation producing the face mask, made once per form, not once per grid point,
# held as a field so the node that comes out has a type the labels' type fixes
# (gpena/Bramble.jl#895). The normal and facet weights (operators/inner_weights.jl) take theirs here.
@inline function _label_set(markers)
    labels = _as_labels(markers)
    isempty(labels) && _throw_no_surface_labels()
    return _canonical_labels(_SurfaceLabels{labels})
end

# The labels a surface weight names, before `form` resolves them to faces through
# `_surface_mask` (mesh/queries.jl), the resolution the numeric `inner_Γ` makes.
struct _SurfaceLabels{L} end

# One type per label set, whatever the order or repeats: `L` sorted and de-duplicated on
# the type, so the constant the builder propagates folds through it and `form` compiles
# once for `(:xmax, :ymax)` and `(:ymax, :xmax)` (gpena/Bramble.jl#1001). Sorting the
# runtime tuple instead may stop that propagation and leave `form` a `Union`.
@generated function _canonical_labels(::Type{_SurfaceLabels{L}}) where {L}
    return _SurfaceLabels{Tuple(sort!(unique(collect(L))))}
end

# The faces of every surface product in `ast`, resolved on the mesh of the leaf its sweep
# walks: a leaf of the test space `Vₕ`, or of the trial space `Wₕ` when the product
# interpolates on the test side (`_walked_leaf`, operators/interpolation_node.jl). A linear form
# passes its test space twice. Runs before `simplify_ast`.
@inline function _resolve_surfaces_for_space(ast, Vₕ, Wₕ = Vₕ)
    _has_surface_labels(ast) || return ast
    resolved = _resolve_surfaces(ast, (Wₕ, Vₕ))
    _has_surface_labels(resolved) && _throw_surface_unresolved(typeof(resolved))
    return resolved
end

_resolve_surfaces(op, spaces) = op
function _resolve_surfaces(op::OperatorAdd{D}, spaces) where {D}
    l = _resolve_surfaces(op.left_op, spaces)
    r = _resolve_surfaces(op.right_op, spaces)
    return OperatorAdd{D, typeof(l), typeof(r)}(l, r)
end
function _resolve_surfaces(op::OperatorScale{D}, spaces) where {D}
    i = _resolve_surfaces(op.inner_op, spaces)
    return OperatorScale{D, typeof(op.scalar), typeof(i)}(op.scalar, i)
end
function _resolve_surfaces(op::GridFunctionScale{D}, spaces) where {D}
    i = _resolve_surfaces(op.inner_op, spaces)
    return GridFunctionScale{D, typeof(op.grid_function), typeof(i)}(op.grid_function, i)
end
function _resolve_surfaces(op::RegionRestriction, spaces)
    return _rebuild_restriction(op, op.region, _resolve_surfaces(op.inner_op, spaces))
end
function _resolve_surfaces(op::BilinearProduct{D}, spaces) where {D}
    w = _resolved_on_walked(op, op.inner, spaces...)
    W = typeof(w)
    return BilinearProduct{D, W}(w, op.left_op, op.right_op)
end
function _resolve_surfaces(op::LinearProduct{D}, spaces) where {D}
    w = _resolved_on_walked(op, op.inner, spaces...)
    W = typeof(w)
    return LinearProduct{D, W}(w, op.left_op, op.right_op)
end

# Routed as `_check_centered_meshes` (assembly/form_checks.jl) routes: a product naming a
# component of the walked side is resolved on that leaf's mesh; one naming none reaches the
# diagonal blocks, so each leaf it walks there has to read its labels as the same faces. A
# product naming a component of the other side alone is resolved on the first leaf, and the
# block routing refuses it at assembly, by name.
function _resolved_on_walked(op, w, Wₕ, Vₕ)
    _has_surface_labels(op) || return w
    unnamed = trial_component_or_nothing(op) === nothing &&
              test_component_or_nothing(op) === nothing
    nmax = unnamed ? min(leaf_count(Wₕ), leaf_count(Vₕ)) : 1
    _has_test_interp(op) &&
        return _resolved_on_side(op, w, Wₕ, trial_component_or_nothing, nmax)
    return _resolved_on_side(op, w, Vₕ, test_component_or_nothing, nmax)
end

_resolved_on_side(op, w, space, side_component::F, nmax) where {F} = _resolved_inner(
    w, mesh(space), op)

# A component outside the space is resolved on the first `nmax` leaves, and left to the
# block routing to refuse by name.
function _resolved_on_side(
        op, w, space::CompositeGridSpace, side_component::F, nmax) where {F}
    leaves = leaf_spaces_offsets(space)
    k = side_component(op)
    if k isa Int && 1 <= k <= length(leaves)
        return _resolved_inner(w, mesh(first(leaves[k])), op)
    end
    r = _resolved_inner(w, mesh(first(first(leaves))), op)
    for c in 2:min(nmax, length(leaves))
        _resolved_inner(w, mesh(first(leaves[c])), op) === r ||
            _throw_surface_leaves_disagree(typeof(w), 1, c)
    end
    return r
end

# The weight `w` of the product `op`, resolved on `Ωₕ`. A weight that checks the
# product's operands (`InnerGammaFacet`, operators/inner_weights.jl) reads `op`; the others need
# only the mesh.
_resolved_inner(w, Ωₕ, op) = _resolved_inner(w, Ωₕ)
_resolved_inner(w, Ωₕ) = w
function _resolved_inner(::InnerGamma{_SurfaceLabels{L}}, Ωₕ) where {L}
    return InnerGamma(_surface_mask(Ωₕ, L))
end

# Whether a type holds a `_SurfaceLabels` anywhere in its parameters. Decided when `form` is
# compiled, so a form with no surface term pays nothing for asking.
_type_has_labels(::Type{<:_SurfaceLabels}) = true
_type_has_labels(T::DataType) = any(p -> p isa Type && _type_has_labels(p), T.parameters)
_type_has_labels(::Any) = false
@generated _has_surface_labels(::T) where {T} = _type_has_labels(T)

# The labels an unresolved surface weight holds.
_surface_labels(::Type{<:AbstractInnerGamma{_SurfaceLabels{L}}}) where {L} = L

@noinline function _throw_surface_leaves_disagree(::Type{W}, a::Int, b::Int) where {W}
    held = join((":$s" for s in _surface_labels(W)), ", ")
    throw(
        ArgumentError(
        "inner_Γ: a term naming no component reaches leaves $a and $b, whose meshes " *
        "read the markers $held as different faces; name the component the term is " *
        "for (`v(i)`).",
    ),
    )
end

@noinline function _throw_surface_unresolved(T)
    throw(
        ArgumentError(
        "inner_Γ: a surface label was left unresolved in $(T); this is a Bramble bug, " *
        "please report it.",
    ),
    )
end

