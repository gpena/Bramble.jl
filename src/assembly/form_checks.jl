# form_checks.jl

# Form expression and mesh checks, moved out of `linear.jl`. Retained code calls them at run
# time only.

# The kind (`Val(:linear)` or `Val(:bilinear)`) only picks the error message, so the
# success path builds no string. The throwers take it untyped here, which keeps the
# matching-dimension method the most specific one for every kind.
@inline _validate_form_expression(::LazyOp{D}, ::Val{D}, ::Val) where {D} = nothing
@inline _validate_form_expression(bad, ::Val, kind) = _throw_form_value(bad, kind)
@inline _validate_form_expression(::LazyOp{E}, ::Val{D}, kind) where {E, D} = _throw_form_dimension(E, D, kind)

@noinline function _throw_form_value(bad, ::Val{:linear})
    throw(
        ArgumentError(
        "a linear form's expression has to build an operator over its test argument, and " *
        "this one returned a $(typeof(bad)). Write it as a function of the test argument (`v -> innerₕ(fₕ, v)`) " *
        "rather than as a value.",
    ),
    )
end

@noinline function _throw_form_value(bad, ::Val{:bilinear})
    throw(
        ArgumentError(
        "the expression of a bilinear form has to build an operator over its trial and test " *
        "arguments, and this one returned a $(typeof(bad)). Write it as a function of both " *
        "(`(u, v) -> innerₕ(u, v)`) rather than as a value.",
    ),
    )
end

@noinline function _throw_form_dimension(E, D, ::Val{:linear})
    throw(
        ArgumentError(
        "a linear form's expression is $(E)-dimensional and its test space is $(D). The " *
        "operators in the expression have to come from the same space the form is built " *
        "over.",
    ),
    )
end

@noinline function _throw_form_dimension(E, D, ::Val{:bilinear})
    throw(
        ArgumentError(
        "the expression of a bilinear form is $(E)-dimensional and its trial space is $(D). " *
        "The operators in the expression have to come from the spaces the form is built " *
        "over.",
    ),
    )
end
# --- A VectorElement source must live on the leaf it is read on --- #
#
# `local_stencil(::SourceVector)` reads `op.vec[lin_idx]` at the walked leaf's linear index,
# and `local_stencil(::GridFunctionScale)` its `grid_function[lin_idx]`, so a source or a
# coefficient from another mesh is read at the wrong points: a finer one silently, a coarser
# one past its end. Only an array that kept its `VectorElement` (`_as_source`,
# operators/inner_builders.jl, or `Rₕ` as a coefficient) knows its mesh; a plain vector, from a
# lowered closure or built by hand, carries none and is skipped. Routed as
# `_check_centered_meshes` routes, on the leaf the sweep walks; a linear form's test
# components outside the space never reach here, as `_lower_sources_for_space` runs first
# in `form` and throws for them. The walk reaches what `_host_sources` does. Once, at
# `form`: points moved later (`change_points!`) are not caught, as in `_same_mesh`.
_check_source_meshes(ast, Wₕ) = _check_walked_meshes(
    Base.Fix1(_each_mesh_node, _check_source_mesh), ast, Wₕ, Wₕ)

# One node's check; `_each_mesh_node` walks the term.
_check_source_mesh(op, Ωₕ) = nothing

function _check_source_mesh(op::SourceVector{D, <:VectorElement}, Ωₕ) where {D}
    _check_not_ghost(space(op.vec))
    Ωs = mesh(space(op.vec))
    _same_mesh(Ωs, Ωₕ) || _throw_source_mesh(Ωs, Ωₕ)
    return nothing
end

function _check_source_mesh(op::GridFunctionScale{D, <:VectorElement}, Ωₕ) where {D}
    _is_multi_block(space(op.grid_function)) && _throw_composite_coefficient()
    _check_not_ghost(space(op.grid_function))
    Ωs = mesh(space(op.grid_function))
    _same_mesh(Ωs, Ωₕ) || _throw_source_mesh(Ωs, Ωₕ)
    return nothing
end

# An element of a `GhostGridSpace` holds one value per degree of freedom (physical nodes,
# then ghosts by facet), while the walk reads one per padded point, so it reads past its
# end or at the wrong points. Refused rather than lifted at each assembly (dense work in
# three walks) or snapshotted at `form` (stale under `update_coefficients!`). A composite
# view of ghost leaves reaches here through its components.
_check_not_ghost(Wₕ) = Wₕ isa GhostGridSpace && _throw_ghost_coefficient()

@noinline function _throw_ghost_coefficient()
    throw(
        ArgumentError(
        "a grid function of a ghost space cannot be a coefficient or source of a form: its " *
        "values are one per degree of freedom, while the form reads one per padded point. " *
        "Use an element of the padded space, `element(padded_space(Wₕ), …)`, or " *
        "`lift(Wₕ, u)` for the padded values of a solution.",
    ),
    )
end

# A coefficient is read as one value per point, and an element of a composite space holds
# one block per component, so it has no single value to scale by (gpena/Bramble.jl#978).
# Checked here, after `resolve_ast`, so the thunk spelling `(() -> wₕ) * u` is caught too.
# A constrained composite is a multi-block space as well; its type is defined later
# (ghost_assembly.jl), which a method body may name, as it binds at call time.
_is_multi_block(Wₕ) = Wₕ isa Union{CompositeGridSpace, ConstrainedCompositeSpace}

@noinline function _throw_composite_coefficient()
    throw(
        ArgumentError(
        "a grid function of a composite space cannot scale a term: it holds one block " *
        "per component, not one value per point. Scale by one of its components, as in " *
        "`wₕ(i) * u(i)`.",
    ),
    )
end

@noinline function _throw_source_mesh(Ωs, Ωₕ)
    ns, nh = npoints(Ωs, Tuple), npoints(Ωₕ, Tuple)
    # Equal counts would print two equal tuples, which show no reason for the refusal.
    which = ns == nh ? "the source is on another mesh of the same shape, $(ns) points" :
            "the source's mesh has $(ns) points and the one it is read on $(nh)"
    throw(
        ArgumentError(
        "a grid-function source or coefficient of the form lives on another mesh than the " *
        "space it is read on: $(which). It is read at that space's own points, which " *
        "name other places on another mesh. Interpolate it, as in `innerₕ(πₕ(uₕ), v)` " *
        "or `πₕ(Wₕ, uₕ) * u`, or build it with `Rₕ` on the space the form walks.",
    ),
    )
end

# --- A centered difference needs three points along its direction --- #
#
# `Dc` and `D̽` read a neighbour on each side, so on an axis with fewer than three points
# their symbolic stencils truncate at every point and the form assembles to zero, where the
# runtime operators throw (gpena/Bramble.jl#629). Checked once, at `form`, per term, on the
# leaf the sweep walks (`_walked_leaf`): the test leaf, or the trial leaf when the term
# interpolates on the test side. Routed as `each_routed_leaf` and `blocks` route: a term
# naming a component goes to that leaf alone, one naming none to every leaf the assembly
# walks, so a composite whose collapsed leaf the term never touches still forms. A
# component outside the space matches no leaf here and is refused where it was before. The
# operand of an `InterpolationNode` lives on another mesh, so it is not entered. A linear
# form walks its test space; `bilinear.jl`'s `form` passes both of its spaces and routes
# each term once for both checks (`_check_form_meshes`), since no source is lowered between
# them there.
# The walk is `_check_walked_meshes`, shared with `_check_source_meshes` above.
_check_centered_meshes(ast, Vₕ) = _check_centered_meshes(ast, Vₕ, Vₕ)
function _check_centered_meshes(ast, Wₕ, Vₕ)
    _check_walked_meshes(
        Base.Fix1(_each_mesh_node, _check_centered_mesh), ast, Wₕ, Vₕ)
end

_check_form_meshes(ast, Wₕ, Vₕ) = _check_walked_meshes(_check_term_meshes, ast, Wₕ, Vₕ)

function _check_term_meshes(term, Ωₕ)
    _each_mesh_node(_check_centered_mesh, term, Ωₕ)
    _each_mesh_node(_check_source_mesh, term, Ωₕ)
    return nothing
end

# Calls `check(node, Ωₕ)` on every node of the term `op` the mesh checks read: a wrapper
# before its operand, the two sides of a sum or product, never a product itself. The
# operand of an `InterpolationNode` lives on another mesh, so it is not entered.
_each_mesh_node(check::C, op, Ωₕ) where {C} = check(op, Ωₕ)
_each_mesh_node(check::C, op::InterpolationNode, Ωₕ) where {C} = nothing

function _each_mesh_node(check::C, op::UnaryWrapper, Ωₕ) where {C}
    check(op, Ωₕ)
    return _each_mesh_node(check, op.inner_op, Ωₕ)
end

function _each_mesh_node(
        check::C, op::Union{OperatorAdd, LinearProduct, BilinearProduct}, Ωₕ) where {C}
    _each_mesh_node(check, op.left_op, Ωₕ)
    _each_mesh_node(check, op.right_op, Ωₕ)
    return nothing
end

# Calls `check(term, Ωₕ)` for each term of `ast` on the mesh of every leaf the sweep walks
# it over, routed as described above. A sum's terms are visited from one generated body
# (`_foldl_summands`), not one method per partial sum, and a term whose type holds no node
# either check reads (`_reads_meshes`) is routed but not checked, so neither the leaf loop
# nor the checks compile for it (gpena/Bramble.jl#763). The routing queries stay:
# `assemble` compiles the same ones per term (`block_of`), so skipping them here only moves
# them there.
function _check_walked_meshes(check::C, ast, Wₕ, Vₕ) where {C}
    return _foldl_summands(_summands_by_path(ast), nothing) do term, _
        _check_summand_meshes(check, term, Wₕ, Vₕ)
        return nothing
    end
end

# The summands of `op`, as `_summands` gives them, gathered by one generated tuple of field
# reads, each node read once (`_bound_summands!`, common.jl). `form` runs the mesh checks
# before any assembly, and `_summands` there compiled one instance of itself and of
# `concatenate_stencils` per partial sum: 91 more method instances at the first `form` of
# 3D elasticity.
@generated function _summands_by_path(op)
    body = Expr[]
    leaves = _bound_summands!(body, [], op, :op, _is_sum)
    return Expr(:block, body..., Expr(:tuple, first.(leaves)...))
end

# Whether a node of type `T` may hold one the checks above read: a centered or
# cross-weighted difference (`_check_centered_mesh`), or a field holding a `VectorElement`
# (`_check_source_mesh`). Read off the type alone and folded at compile time, as
# `_may_restrict` is (block_extract.jl); a field whose type is not concrete answers `true`.
Base.@nospecializeinfer Base.@assume_effects :foldable function _reads_meshes(
        @nospecialize(T))
    return _type_any(_reads_mesh_node, T, true)
end
function _reads_mesh_node(@nospecialize(T))
    T <: Union{CenteredDifference, CrossWeightedDifference} && return true
    isconcretetype(T) || return false
    for i in 1:fieldcount(T)
        fieldtype(T, i) <: VectorElement && return true
    end
    return false
end

function _check_summand_meshes(check::C, term, Wₕ, Vₕ) where {C}
    # A term naming neither side is assembled on the diagonal blocks alone, the first
    # `min` of the two leaf counts (`_diagonal_blocks`), so only those leaves are checked.
    # A linear form passes its test space twice: every leaf, as `each_routed_leaf` routes.
    unnamed = trial_component_or_nothing(term) === nothing &&
              test_component_or_nothing(term) === nothing
    nmax = unnamed ? min(leaf_count(Wₕ), leaf_count(Vₕ)) : typemax(Int)
    _has_test_interp(term) &&
        return _check_on_side(check, term, Wₕ, trial_component_or_nothing, nmax)
    return _check_on_side(check, term, Vₕ, test_component_or_nothing, nmax)
end

@inline function _check_on_side(check::C, term, space, side_component::F,
        nmax) where {C, F}
    _reads_meshes(typeof(term)) || return nothing
    return check(term, mesh(space))
end

@inline function _check_on_side(check::C, term, space::CompositeGridSpace,
        side_component::F, nmax) where {C, F}
    target = side_component(term)
    _reads_meshes(typeof(term)) || return nothing
    _foldl_leaves(nothing, leaf_spaces_offsets(space)) do _, c, leaf
        (target === nothing ? c <= nmax : target == c) && check(term, mesh(first(leaf)))
        return nothing
    end
    return nothing
end

_check_centered_mesh(op, Ωₕ) = nothing

function _check_centered_mesh(
        op::Union{CenteredDifference{D, Dim}, CrossWeightedDifference{D, Dim}},
        Ωₕ
) where {D, Dim}
    n = npoints(Ωₕ, Tuple)[Dim]
    n >= 3 || _throw_centered_too_few_points(Dim, n)
    return nothing
end
