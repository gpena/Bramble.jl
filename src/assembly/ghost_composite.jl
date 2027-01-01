# ghost_composite.jl: composite spaces whose components are ghost spaces (#781).
#
# `C₁ × C₂` and `C^Val(n)` of `GhostGridSpace`s give a flat `CompositeGridSpace` of them.
# Its degrees of freedom are the components' in order (`component_range`), its padded space
# is `padded(C₁) × padded(C₂)` and its closure `(blockdiag(E₁, E₂), vcat(d₁, d₂))`: each
# component is constrained by its own relations. A form on it is the form on the padded
# composite with that closure as its sides (`_CompositeClosure`), a
# `GhostCompositeBilinearForm` or `GhostCompositeLinearForm`, so the reduction and the load
# of ghost_assembly.jl assemble it unchanged.
#
# `constrained(C₁ × C₂, u -> (:xmin => t₁ => g₁, :xmin => t₂ => g₂, :ymin => u(2) => h, …))`
# constrains the composite as a whole, and a relation may read several components, as the
# traction `tᵢ = Σⱼ ∂ₙ(u(j); K = Kᵢⱼ)` does (gpena/Bramble.jl#793). A Dirichlet relation
# `u(i) => g` names its component; a facet's ghost relations are not keyed (one per
# component where one reads several), and the rows of all of them are solved once on the
# padded composite (ghost_relations.jl), each node's together. The
# `ConstrainedCompositeSpace` it returns stores a closure `(E, d)` of its own, which couples
# the components wherever a relation does and which its forms, `closure` and `lift` read.
# With relations of one component each it equals `constrained(C₁, r₁) × constrained(C₂,
# r₂)`. At a corner of two facets with relations reading several components, each facet's
# relations read the other's ghosts through a one-sided difference along the facet, so the
# corner closes facet by facet (a joint block is singular for isotropic tractions). A form
# on it reads the ghosts of a facet with a relation reading several components through its
# mixed differences by extrapolation from the nodes inward (the facet rule of
# ghost_stencil_rules.jl, `_with_facet_rule` below): through the relation's tangential difference,
# they gave eigenvalues of negative real part on cells stretched across the facet. Beyond
# the refusals below, it refuses data depending on time, the `dirichlet` rows and
# `GhostVector`.
#
# The components of a form's spaces must ghost the same facets of meshes of one size: a term
# coupling `u(1)` and `v(2)` reads both at one padded index, which names different points on
# padded grids of different shapes or shifted by one node. Components ghosting different
# facets are refused, coupled or not.
#
# Components from `polygon_spaces` (gpena/Bramble.jl#1162) pair with polygon spaces of the
# same mesh, which ghost no facet, and each trial component is read in the reduction through
# its own reach guard and conflict moves (`_exterior_moves`, ghost_form_construction.jl), against the
# rows of every test component, as on a scalar polygon form. Their test spaces are the test
# side, their trial spaces the trial side (`form` refuses a trial space as a test side).
# `a(u, v)` refuses a form reading a conflict node of a V-notch, as on the scalar form. Their
# boundary is fixed by each component's `g`: `constrained` and `dirichlet` are refused.
#
# The `dirichlet` keyword, `dirichlet_bc!` and `symmetrize!` replace rows of the components
# `dirichlet_components` selects (all by default), each of whose unknowns must be its
# physical nodes in mesh order, as on a scalar ghost space; `u => g` relations give
# Dirichlet conditions per component in `constrained`.
#
# Refused with an `ArgumentError`: a composite mixing ghost and plain components or nesting
# a composite with a ghost component (where a form or `u(i)` walks its leaves:
# `_leaf_spaces_offsets` below), forms between a composite and a scalar space, a rank-one
# term, `dirichlet` rows of a component placed differently on the trial and test sides,
# `semidiscretize` and `ode_problem` with a composite form on either side, `reaction`, the
# matrix-free and Kronecker operators and the `fdm_*`, Jacobi, Chebyshev and AMG entry
# points that take the form, and `Rₕ`/`avgₕ`. `gmg_preconditioner` refuses the form as a
# level form of no kind it takes.
#
# See also: `GhostGridSpace`, `CompositeGridSpace`, `_CompositeClosure`

# Either kind of composite of ghost spaces a form takes as a side.
const _GhostCompositeSide = Union{_GhostCompositeSpace, ConstrainedCompositeSpace}

# The ghost spaces of a side, unconstrained for a `ConstrainedCompositeSpace`.
@inline _ghost_components(Vₕ::_GhostCompositeSpace) = Vₕ.spaces
@inline _ghost_components(Vₕ::ConstrainedCompositeSpace) = Vₕ.space.spaces

# --- Building the space -------------------------------------------------------------- #

"""
    ×(C₁::GhostGridSpace, C₂::GhostGridSpace) -> CompositeGridSpace

The composite of two ghost spaces, flat as for plain spaces: `C₁ × C₂ × C₃` has three
components. Its degrees of freedom are those of `C₁` then those of `C₂`, and its closure
is block diagonal, each component constrained by its own relations, so forms on it
assemble a vector problem with per-component relations (see [`GhostGridSpace`](@ref)).
Relations coupling the components, such as a traction, are given on the product of the
unconstrained ghost spaces, `constrained(C₁ × C₂, relations)`, whose closure is solved
for all of them at once. `Bramble.padded_space` and `Bramble.closure` give the padded
composite and the closure, and [`lift`](@ref) the padded grid functions of a solution.

A ghost space and a plain one do not combine: the product refuses with an `ArgumentError`.
Forms couple the components only when they ghost the same facets of meshes of one size.
"""
@inline ×(X::GhostGridSpace, Y::GhostGridSpace) = CompositeGridSpace((X, Y))
@inline ×(X::_GhostCompositeSpace, Y::GhostGridSpace) = CompositeGridSpace((X.spaces..., Y))
@inline ×(X::GhostGridSpace, Y::_GhostCompositeSpace) = CompositeGridSpace((X, Y.spaces...))
@inline ×(X::_GhostCompositeSpace, Y::_GhostCompositeSpace) = CompositeGridSpace((
    X.spaces..., Y.spaces...))

×(::GhostGridSpace, ::Union{ScalarGridSpace, CompositeGridSpace}) = _throw_ghost_composite()
×(::Union{ScalarGridSpace, CompositeGridSpace}, ::GhostGridSpace) = _throw_ghost_composite()
×(::_GhostCompositeSpace, ::ScalarGridSpace) = _throw_ghost_composite()
×(::ScalarGridSpace, ::_GhostCompositeSpace) = _throw_ghost_composite()
×(::_GhostCompositeSpace, ::CompositeGridSpace) = _throw_ghost_composite()
×(::CompositeGridSpace, ::_GhostCompositeSpace) = _throw_ghost_composite()

"""
    ^(Cₕ::GhostGridSpace, ::Val{N}) where N -> CompositeGridSpace{N}
    ^(Cₕ::GhostGridSpace, N::Int) -> CompositeGridSpace{N}

The composite of `N` copies of the ghost space `Cₕ`, as `Wₕ^N` of a plain space: `Cₕ^1` is
`Cₕ`, and the `Int` spelling takes `1 <= N <= 3`.
"""
@inline Base.:^(Cₕ::GhostGridSpace, ::Val{N}) where {N} = CompositeGridSpace(ntuple(_ -> Cₕ,
    Val(N)))
@inline Base.:^(Cₕ::GhostGridSpace, ::Val{1}) = Cₕ

Base.@constprop :aggressive function Base.:^(Cₕ::GhostGridSpace, N::Int)
    N == 1 && return Cₕ
    N == 2 && return Cₕ^Val(2)
    N == 3 && return Cₕ^Val(3)
    throw(
        ArgumentError(
        "Power N must satisfy 1 <= N <= 3 for Cₕ^N; got $N. Use Cₕ^Val(N) for N > 3."
    ),
    )
end

# The components and their offsets, as for a plain composite. A ghost space anywhere else,
# beside a plain one or inside a nested composite, is refused by the walk.
@inline leaf_spaces_offsets(Vₕ::_GhostCompositeSpace) = first(_ghost_leaves(Vₕ.spaces, 0))
@inline _ghost_leaves(::Tuple{}, offset::Int) = ((), offset)
@inline function _ghost_leaves(spaces::Tuple, offset::Int)
    C = first(spaces)
    tail, final = _ghost_leaves(Base.tail(spaces), offset + ndofs(C))
    return (((C, offset), tail...), final)
end

@inline first_space(Vₕ::_GhostCompositeSpace) = first(Vₕ.spaces)

_leaf_spaces_offsets(::GhostGridSpace, ::Int) = _throw_ghost_composite()
first_space(::GhostGridSpace) = _throw_ghost_composite()

"""
    padded_space(Vₕ::CompositeGridSpace) -> CompositeGridSpace

The padded space of a composite of ghost spaces: the composite of its components' padded
spaces, the space its forms assemble on and its [`lift`](@ref)s live on.
"""
@inline padded_space(Vₕ::_GhostCompositeSpace) = CompositeGridSpace(map(padded_space,
    Vₕ.spaces))

"""
    closure(Vₕ::CompositeGridSpace) -> (E::SparseMatrixCSC, d::Vector)
    closure(Vₕ::ConstrainedCompositeSpace) -> (E::SparseMatrixCSC, d::Vector)

The closure of a composite of ghost spaces: `E = blockdiag(E₁, E₂, …)` and
`d = vcat(d₁, d₂, …)` from the components' closures, so the padded values of its degrees of
freedom `u` are `E * u + d`, component by component. It is built on each call. On a
composite constrained as a whole, `constrained(C₁ × C₂, relations)`, it is the closure
`constrained` stored, whose `E` couples the components wherever a relation reads several
of them (a traction): a component's padded values then depend on the others' degrees of
freedom.
"""
function closure(Vₕ::_GhostCompositeSpace)
    return (SparseArrays.blockdiag(map(C -> sparse(C.E), Vₕ.spaces)...), vcat(map(C -> C.d,
        Vₕ.spaces)...))
end
@inline closure(Vₕ::ConstrainedCompositeSpace) = (Vₕ.E, Vₕ.d)

# --- The closure as a form's side ---------------------------------------------------- #

function _CompositeClosure(Vₕ::_GhostCompositeSpace)
    foreach(_check_ghost_host, Vₕ.spaces)
    E, d = closure(Vₕ)
    return _CompositeClosure(Vₕ, padded_space(Vₕ), E, d, _closure_transpose(E))
end
function _CompositeClosure(Vₕ::ConstrainedCompositeSpace)
    foreach(_check_ghost_host, _ghost_components(Vₕ))
    return _CompositeClosure(Vₕ, Vₕ.padded, Vₕ.E, Vₕ.d, Vₕ.Et)
end

@inline padded_space(W::_CompositeClosure) = W.padded
@inline backend(W::_CompositeClosure) = backend(W.padded)
@inline ndofs(W::_CompositeClosure) = size(W.E, 2)
@inline _ghost_policy(W::_CompositeClosure) = execution_policy(W.padded)
@inline _is_time_dependent(W::_CompositeClosure) = _is_time_dependent(W.space)
@inline _is_time_dependent(Vₕ::_GhostCompositeSpace) = any(_is_time_dependent, Vₕ.spaces)
@inline _is_time_dependent(::ConstrainedCompositeSpace) = false   # refused by `constrained`
_affine_support(W::_CompositeClosure) = _affine_support(W.space)
_affine_support(Vₕ::_GhostCompositeSpace) = vcat(map(_affine_support, Vₕ.spaces)...)
_affine_support(Vₕ::ConstrainedCompositeSpace) = map(!iszero, Array(Vₕ.d))
Base.show(io::IO, W::_CompositeClosure) = show(io, W.space)

trial_space(a::GhostCompositeBilinearForm) = a.trial_space.space
test_space(a::GhostCompositeBilinearForm) = a.test_space.space
test_space(l::GhostCompositeLinearForm) = l.test_space.space

function Base.show(io::IO, a::GhostCompositeBilinearForm{D}) where {D}
    print(io, "GhostCompositeBilinearForm{$(D)D}(", a.trial_space, " → ", a.test_space, ")")
    return nothing
end

function Base.show(io::IO, l::GhostCompositeLinearForm{D}) where {D}
    print(io, "GhostCompositeLinearForm{$(D)D}(", l.test_space, ")")
    return nothing
end

# --- Forms --------------------------------------------------------------------------- #

"""
    form(Wₕ::CompositeGridSpace, Vₕ::CompositeGridSpace, f) -> GhostCompositeBilinearForm
    form(Vₕ::CompositeGridSpace, f) -> GhostCompositeLinearForm

Forms on composites of ghost spaces (`C₁ × C₂`, `C^Val(n)`, or `constrained(C₁ × C₂,
relations)`): the form on their padded spaces, reduced through the closure, block diagonal
on a product, coupling the components on a composite constrained as a whole wherever a
relation reads several of them. `f` addresses the components as on a
plain composite, `u(1)`, `v(2)`. `assemble(a)`, `assemble(a, l)`, `assemble!` and their
`dirichlet` and `dirichlet_components` keywords act as on a scalar ghost space, the rows of
each selected component replaced through its physical mesh. `a(u, v)`, `l(v)` and
`evaluate!` give `vᴴ A u` and `Fᵀ v` as on a scalar ghost space.

Every component of both spaces must ghost the same facets of meshes of one size; an
`ArgumentError` names the fix otherwise. Components built by `polygon_spaces` pair with
polygon spaces of one mesh: the trial components of a form are read with the reach guard and
the conflict moves of a scalar polygon form, and a trial space is refused as a test side. A
rank-one term, a scalar space on the other side, `semidiscretize`, and the matrix-free,
Kronecker and multigrid operators are refused with an `ArgumentError`, as is `a(u, v)` on a
form reading a conflict node of a polygon trial component.
"""
function form(Wₕ::_GhostCompositeSide, Vₕ::_GhostCompositeSide, f::F) where {F}
    _check_composite_ghosts(_ghost_components(Wₕ)..., _ghost_components(Vₕ)...)
    W, V = _CompositeClosure(Wₕ), _CompositeClosure(Vₕ)
    a = form(W.padded, V.padded, _with_facet_rule(Wₕ, f))
    a isa RankOneForm &&
        _throw_ghost_composite_unsupported("a rank-one term", _COMPOSITE_RANK_ONE_ROUTE)
    return _ghost_bilinear_form(W, V, a)
end

function form(Vₕ::_GhostCompositeSide, f::F) where {F}
    _check_composite_ghosts(_ghost_components(Vₕ)...)
    V = _CompositeClosure(Vₕ)
    return _ghost_linear_form(V, form(V.padded, f))
end

# The form's function with the facet rule of stencil_eval.jl on the left argument of each
# product, the matrix columns: on a composite constrained as a whole, a mixed difference
# reads the ghosts of a facet with a relation reading several components by extrapolation
# from the nodes inward (`_mark_mixed`). Decided by the space's facets, a value: without
# such a facet the function is left as it is. Refused where such a facet has fewer than
# three nodes across it.
_with_facet_rule(::_GhostCompositeSpace, f) = f
function _with_facet_rule(Wₕ::ConstrainedCompositeSpace, f)
    facets = Wₕ.facets
    any(any, facets) || return f
    n = npoints(physical_mesh(mesh(first(Wₕ.space.spaces))), Tuple)
    for d in eachindex(n), t in 1:2

        facets[d][t] && n[d] < 3 && _throw_facet_axis_too_short(_facet_name(d, t), d, n[d])
    end
    return (u, v) -> _mark_mixed(f(u, v), facets)
end

@noinline function _throw_facet_axis_too_short(name::Symbol, d::Int, n::Int)
    throw(
        ArgumentError(
        "the relations on :$name read several components, so a mixed difference of a " *
        "form reads its ghosts by extrapolation from three nodes along axis $d, which " *
        "has $n. Use a mesh with at least three nodes along axis $d.",
    ),
    )
end

# `a(u, v)`, `l(v)` and `evaluate!` take these forms in ghost_contract.jl, one method each
# for both kinds of form.

form(::_GhostCompositeSide, Vₕ, f) = _throw_ghost_composite_side("test", Vₕ)
form(Wₕ, ::_GhostCompositeSide, f) = _throw_ghost_composite_side("trial", Wₕ)
function form(::_GhostCompositeSide, Vₕ::GhostGridSpace, f::F) where {F}
    return _throw_ghost_composite_side("test", Vₕ)
end
function form(Wₕ::GhostGridSpace, ::_GhostCompositeSide, f::F) where {F}
    return _throw_ghost_composite_side("trial", Wₕ)
end

# `side` names the side that is not a composite of ghost spaces, `Xₕ` the space it holds.
@noinline function _throw_ghost_composite_side(side::String, Xₕ)
    throw(
        ArgumentError(
        "a form on a composite of ghost spaces takes such a composite on both sides: the " *
        "$side space, $(summary(Xₕ)), is a scalar or plain space. Build both as products " *
        "of ghost spaces, C₁ × C₂, of the same mesh and ghosts.",
    ),
    )
end

# One padded index names one point in every component: the same ghosted facets of meshes of
# one size. Inactive to Enzyme, as it only compares the meshes: its loop over them gave
# three components an `EnzymeNoTypeError` on an integer phi (#1515).
function _check_composite_ghosts(C::GhostGridSpace, rest::GhostGridSpace...)
    G = mesh(C)
    for Cᵢ in rest
        Gᵢ = mesh(Cᵢ)
        Gᵢ === G || (Gᵢ.active == G.active && npoints(Gᵢ, Tuple) == npoints(G, Tuple)) ||
            _throw_composite_ghost_sets(G, Gᵢ, C, Cᵢ)
    end
    return nothing
end
EnzymeRules.inactive(::typeof(_check_composite_ghosts), args...) = nothing

@noinline function _throw_composite_ghost_sets(G::GhostMesh, Gᵢ::GhostMesh,
        C::GhostGridSpace, Cᵢ::GhostGridSpace)
    (C.rows.polygon || Cᵢ.rows.polygon) && throw(
        ArgumentError(
        "a component of these composite spaces is a polygon space, which ghosts no facet, " *
        "so it pairs with polygon spaces of the same mesh alone, not with a space ghosting " *
        "$(G.active) and $(Gᵢ.active) (per-axis (min, max) flags) or of another size. " *
        "Build the other components with polygon_spaces(Ωₕ, label, g) on that mesh.",
    ),
    )
    throw(
        ArgumentError(
        "the components of these composite ghost spaces ghost different facets " *
        "($(G.active) and $(Gᵢ.active) as per-axis (min, max) flags) or lie on meshes of " *
        "different sizes, so one padded index names different points in each. Build every " *
        "component from one mesh with the same `ghosts`, gridspace(Ωₕ; ghosts = ...), and " *
        "give each component its own relations on those facets in constrained.",
    ),
    )
end

# The routes that work instead: for an operator or a preconditioner, the assembled system.
const _COMPOSITE_ASSEMBLE_ROUTE = "Assemble the system, A, F = assemble(a, l), and " *
                                  "solve it with pde_solve(A, F) or a preconditioner " *
                                  "built from A, or pose the problem on each scalar " *
                                  "ghost space."
const _COMPOSITE_RANK_ONE_ROUTE = "Pose the rank-one term on each scalar ghost space."
const _COMPOSITE_TIME_ROUTE = "Pose the time problem with semidiscretize on each scalar " *
                              "ghost space."

@noinline function _throw_ghost_composite_unsupported(what::String,
        route::String = _COMPOSITE_ASSEMBLE_ROUTE)
    throw(
        ArgumentError("$what on a composite of ghost spaces is not supported yet. $route"),
    )
end

function matrix_free_operator(::GhostCompositeBilinearForm; kwargs...)
    return _throw_ghost_composite_unsupported("matrix_free_operator")
end
function kronecker_operator(::GhostCompositeBilinearForm)
    return _throw_ghost_composite_unsupported("kronecker_operator")
end
# The solvers and preconditioners that take the form read it through those operators, or
# assemble it for one (amg); their functions are declared in solvers/, included later.
function fdm_solve(::GhostCompositeBilinearForm, ::AbstractVector; kwargs...)
    return _throw_ghost_composite_unsupported("fdm_solve")
end
function fdm_factorize(::GhostCompositeBilinearForm; kwargs...)
    return _throw_ghost_composite_unsupported("fdm_factorize")
end
function fdm_preconditioner(::GhostCompositeBilinearForm; kwargs...)
    return _throw_ghost_composite_unsupported("fdm_preconditioner")
end
function chebyshev_preconditioner(::GhostCompositeBilinearForm; kwargs...)
    return _throw_ghost_composite_unsupported("chebyshev_preconditioner")
end
function amg_preconditioner(::GhostCompositeBilinearForm; kwargs...)
    return _throw_ghost_composite_unsupported("amg_preconditioner")
end
function jacobi_preconditioner(::GhostCompositeBilinearForm; kwargs...)
    return _throw_ghost_composite_unsupported("jacobi_preconditioner")
end
# With any other operator, load or `build` beside it: a composite form on either side.
function semidiscretize(::GhostCompositeBilinearForm, ::GhostCompositeLinearForm; kwargs...)
    return _throw_ghost_composite_unsupported("semidiscretize", _COMPOSITE_TIME_ROUTE)
end
function semidiscretize(::GhostCompositeBilinearForm, l; kwargs...)
    return _throw_ghost_composite_unsupported("semidiscretize", _COMPOSITE_TIME_ROUTE)
end
function semidiscretize(a, ::GhostCompositeLinearForm; kwargs...)
    return _throw_ghost_composite_unsupported("semidiscretize", _COMPOSITE_TIME_ROUTE)
end
function ode_problem(::GhostCompositeBilinearForm, ::GhostCompositeLinearForm, u₀, I;
        kwargs...)
    return _throw_ghost_composite_unsupported("ode_problem", _COMPOSITE_TIME_ROUTE)
end
function ode_problem(::GhostCompositeBilinearForm, l, u₀, I; kwargs...)
    return _throw_ghost_composite_unsupported("ode_problem", _COMPOSITE_TIME_ROUTE)
end
function ode_problem(a, ::GhostCompositeLinearForm, u₀, I; kwargs...)
    return _throw_ghost_composite_unsupported("ode_problem", _COMPOSITE_TIME_ROUTE)
end

# A reaction reads the plain rows the relations replaced, as on a scalar ghost space.
function reaction(::GhostCompositeBilinearForm, ::GhostCompositeLinearForm, ::VectorElement;
        marker, components = nothing, dirichlet_components = nothing)
    return _throw_ghost_reaction()  # ghost_contract.jl
end

# `Rₕ` and `avgₕ` refuse as on a ghost component. Without these methods a composite whose
# components share one ghost mesh would take the plain scatter over its padded mesh.
function project!(uₕ::VectorElement{<:_GhostCompositeSpace}, ::ProjectionRule,
        ::NTuple{N, Symbol} = NTuple{0, Symbol}()) where {N}
    return _throw_composite_projection(space(uₕ))
end
function project!(uₕ::VectorElement{<:_GhostCompositeSpace}, ::Tuple,
        ::NTuple{N, Symbol} = NTuple{0, Symbol}()) where {N}
    return _throw_composite_projection(space(uₕ))
end

# A composite constrained as a whole is no `CompositeGridSpace`: it refuses at the entry
# points, as a ghost space does (ghost_gridspace.jl).
Rₕ(Vₕ::ConstrainedCompositeSpace, f; kwargs...) = _throw_composite_projection(Vₕ)
function Rₕ!(uₕ::VectorElement{<:ConstrainedCompositeSpace}, f; kwargs...)
    return _throw_composite_projection(uₕ.space)
end
avgₕ(Vₕ::ConstrainedCompositeSpace, f; kwargs...) = _throw_composite_projection(Vₕ)
function avgₕ!(uₕ::VectorElement{<:ConstrainedCompositeSpace}, f, rest...; kwargs...)
    return _throw_composite_projection(uₕ.space)
end

# The degrees of freedom of a composite constrained as a whole are no grid function: `E u + d`
# is. Its norms refuse and name `lift`, as the scalar constrained space does.
norminf(uₕ::VectorElement{<:ConstrainedCompositeSpace}) = _throw_composite_norm(:norminf, uₕ)
normₕ(uₕ::VectorElement{<:ConstrainedCompositeSpace}) = _throw_composite_norm(:normₕ, uₕ)
snorm₁ₕ(uₕ::VectorElement{<:ConstrainedCompositeSpace}) = _throw_composite_norm(:snorm₁ₕ, uₕ)
norm₁ₕ(uₕ::VectorElement{<:ConstrainedCompositeSpace}) = _throw_composite_norm(:norm₁ₕ, uₕ)

@noinline function _throw_composite_norm(op::Symbol, uₕ::VectorElement)
    throw(
        ArgumentError(
        "$op reads a grid function, and a vector of the degrees of freedom of " *
        "$(uₕ.space) is not one: its relations set the ghost values from them. Build " *
        "the grid function with `Bramble.lift(Vₕ, parent(uₕ))` and call $op on that.",
    ),
    )
end

@noinline function _throw_composite_projection(Vₕ::_GhostCompositeSide)
    throw(
        ArgumentError(
        "Rₕ or avgₕ is not defined on a composite of ghost spaces, $(Vₕ), as on each " *
        "ghost space: what a restriction holds at the ghost points is not decided yet. " *
        "Apply it on the plain composite of gridspace(Ωₕ) instead, or lift a solution " *
        "with Bramble.lift(Vₕ, u).",
    ),
    )
end

# --- Dirichlet by row replacement, per component ------------------------------------- #

function _check_rows(a::GhostCompositeBilinearForm, labels, components)
    _check_whole_rows(test_space(a), labels)
    _check_whole_rows(trial_space(a), labels)
    return _check_component_rows(_row_leaves(test_space(a)), _row_leaves(trial_space(a)),
        labels, components)
end
function _check_rows(l::GhostCompositeLinearForm, labels, components)
    _check_whole_rows(test_space(l), labels)
    return _check_component_rows(_row_leaves(test_space(l)), nothing, labels, components)
end

# A composite constrained as a whole has no rows of a component to replace: its unknowns
# are not split into components' closures. With no labels there is nothing to replace, so
# its leaves are none.
@inline _row_leaves(Vₕ::_GhostCompositeSpace) = leaf_spaces_offsets(Vₕ)
@inline _row_leaves(::ConstrainedCompositeSpace) = ()
@inline _check_whole_rows(::_GhostCompositeSpace, labels) = nothing
@inline _check_whole_rows(::ConstrainedCompositeSpace, ::Nothing) = nothing
@inline function _check_whole_rows(::ConstrainedCompositeSpace, labels::Tuple)
    isempty(labels) || _throw_whole_rows(labels)
    return nothing
end

@noinline function _throw_whole_rows(labels::Tuple)
    throw(
        ArgumentError(
        "`dirichlet`, `dirichlet_bc!` and `symmetrize!` replace rows by facet label, " *
        "and a composite constrained as a whole, constrained(C₁ × C₂, relations), does " *
        "not take them (given dirichlet = $(labels)). Give each Dirichlet condition as a " *
        "relation of its component in constrained, `:F => u(i) => g`, and assemble with " *
        "assemble(a, l).",
    ),
    )
end

# Each selected component, on the test side and, at the same position, the trial side, must
# have its physical nodes as unknowns; `components` names the test side's. A row replaced by
# `dirichlet` gets its 1 in the column of its own index, so on a form the selected component
# must also start at the same degree of freedom and hold as many on both sides: otherwise
# that column is another unknown, or none. `trial` is `nothing` for a load or a space alone.
@inline _check_component_rows(test, trial, ::Nothing, components) = nothing
function _check_component_rows(test::Tuple, trial, labels::Tuple, components)
    isempty(labels) && return nothing
    _validate_dirichlet_components(components, length(test))
    _check_leaf_rows(test, labels, components)
    trial === nothing || _check_paired_rows(test, trial, labels, components)
    return nothing
end

@inline _check_leaf_rows(::Tuple{}, labels, components, i::Int = 1) = nothing
@inline function _check_leaf_rows(leaves::Tuple, labels, components, i::Int = 1)
    C = first(first(leaves))
    _leaf_selected(components, i) && !C.rows.physical && _throw_rows_dirichlet((C,), labels)
    return _check_leaf_rows(Base.tail(leaves), labels, components, i + 1)
end

@inline _check_paired_rows(::Tuple{}, ::Tuple, labels, components, i::Int = 1) = nothing
@inline function _check_paired_rows(test::Tuple, trial::Tuple, labels, components,
        i::Int = 1)
    if _leaf_selected(components, i)
        isempty(trial) && _throw_unpaired_rows(i, first(test), nothing)
        Cu, ou = first(trial)
        Cv, ov = first(test)
        Cu.rows.physical || _throw_rows_dirichlet((Cu,), labels)
        (ou == ov && ndofs(Cu) == ndofs(Cv)) || _throw_unpaired_rows(i, first(test),
            first(trial))
    end
    return _check_paired_rows(Base.tail(test), isempty(trial) ? trial : Base.tail(trial),
        labels, components, i + 1)
end

@noinline function _throw_unpaired_rows(i::Int, (Cv, ov), trial)
    what = trial === nothing ? "the trial space has no component $i" :
           "component $i holds degrees of freedom $(ov + 1):$(ov + ndofs(Cv)) of the " *
           "test space and $(trial[2] + 1):$(trial[2] + ndofs(trial[1])) of the trial space"
    throw(
        ArgumentError(
        "`dirichlet` replaces a row of component $i by the identity at the column of the " *
        "same index, and $what, so that column is not the row's own unknown. Give the " *
        "condition as a relation `u => g` of the component in constrained, or build the " *
        "components before it alike on both sides.",
    ),
    )
end

function _component_rows!(A::AbstractMatrix, leaves::Tuple, labels::Tuple, components)
    for lbl in labels
        # each component's facet mask on its physical mesh, one sweep per label
        mask_of = (C, i) -> _label_mask(physical_mesh(mesh(C)), C.rows, lbl)
        _dirichlet_bc_rows!(A, _leaf_entries_impl(leaves, mask_of, components, 1))
    end
    return A
end

function _component_conditions!(v::AbstractVector, leaves::Tuple, bcs, labels::Tuple,
        components)
    _check_labels_have_conditions(conditions(bcs), labels)
    _each_selected_leaf(leaves, components) do C, offset
        _rows_conditions!(conditions(bcs), v, physical_mesh(mesh(C)), C.rows, labels, offset)
    end
    return v
end

function _component_symmetrize!(A::AbstractMatrix, F::AbstractVector, leaves::Tuple,
        labels::Tuple, components)
    _check_symmetrize_square(A)
    _each_selected_leaf(leaves, components) do C, offset
        Ωₕ = physical_mesh(mesh(C))
        for lbl in labels
            symmetrize!(A, F, _label_mask(Ωₕ, C.rows, lbl), offset)
        end
    end
    return nothing
end

function _form_rows!(A::AbstractMatrix, a::GhostCompositeBilinearForm, labels::Tuple,
        components)
    return _component_rows!(A, _row_leaves(test_space(a)), labels, components)
end

function _form_rows!(b::AbstractVector, l::GhostCompositeLinearForm, labels::Tuple, bcs,
        components)
    isempty(labels) && return b
    bcs === nothing && _throw_labels_without_conditions(labels)
    return _component_conditions!(b, _row_leaves(test_space(l)), bcs, labels, components)
end

function _form_symmetrize!(A, F, a::GhostCompositeBilinearForm, labels::Tuple, components)
    return _component_symmetrize!(A, F, _row_leaves(test_space(a)), labels, components)
end

"""
    dirichlet_bc!(A::AbstractMatrix, Vₕ::CompositeGridSpace, labels::Symbol...; components = nothing)
    dirichlet_bc!(v::AbstractVector, Vₕ::CompositeGridSpace, bcs, labels::Symbol...; components = nothing)
    symmetrize!(A, F, Vₕ::CompositeGridSpace, labels::Symbol...; components = nothing)

Row replacement by hand on a composite of ghost spaces, as the `dirichlet` keyword of
`assemble` does it: the rows of the nodes of `labels` (markers or facet names of the
physical mesh) in each component `components` selects (all by default). Each selected
component's unknowns must be its physical nodes: every ghost eliminated by a relation and
no node fixed by `u => g`; an `ArgumentError` names the route otherwise.
"""
function dirichlet_bc!(A::AbstractMatrix, Vₕ::_GhostCompositeSpace, labels::Symbol...;
        components = nothing)
    leaves = leaf_spaces_offsets(Vₕ)
    _check_component_rows(leaves, nothing, labels, components)
    return _component_rows!(A, leaves, labels, components)
end

function dirichlet_bc!(v::AbstractVector, Vₕ::_GhostCompositeSpace,
        bcs::DomainMarkers, labels::Symbol...;
        components = nothing)
    leaves = leaf_spaces_offsets(Vₕ)
    _check_component_rows(leaves, nothing, labels, components)
    return _component_conditions!(v, leaves, bcs, labels, components)
end

function symmetrize!(A::AbstractMatrix, F::AbstractVector, Vₕ::_GhostCompositeSpace,
        labels::Symbol...; components = nothing)
    leaves = leaf_spaces_offsets(Vₕ)
    _check_component_rows(leaves, nothing, labels, components)
    return _component_symmetrize!(A, F, leaves, labels, components)
end

function dirichlet_bc!(::AbstractMatrix, ::ConstrainedCompositeSpace, labels::Symbol...;
        components = nothing)
    return _throw_whole_rows(labels)
end
function dirichlet_bc!(::AbstractVector, ::ConstrainedCompositeSpace,
        ::DomainMarkers, labels::Symbol...;
        components = nothing)
    return _throw_whole_rows(labels)
end
function symmetrize!(::AbstractMatrix, ::AbstractVector, ::ConstrainedCompositeSpace,
        labels::Symbol...; components = nothing)
    return _throw_whole_rows(labels)
end

# No form on these spaces holds a rank-one term (`form` refuses it).
function symmetrize!(::RankOneUpdate, ::AbstractVector, ::_GhostCompositeSpace,
        labels::Symbol...; components = nothing)
    return _throw_ghost_composite_unsupported("a rank-one term", _COMPOSITE_RANK_ONE_ROUTE)
end

# --- Lifting a solution -------------------------------------------------------------- #

# Each component with its offsets into the degrees of freedom and into the padded values.
@inline _padded_leaves(Vₕ::_GhostCompositeSpace) = _padded_leaves(Vₕ.spaces, 0, 0)
@inline _padded_leaves(::Tuple{}, ::Int, ::Int) = ()
@inline function _padded_leaves(spaces::Tuple, offset::Int, poffset::Int)
    C = first(spaces)
    return ((C, offset, poffset),
        _padded_leaves(Base.tail(spaces), offset + ndofs(C), poffset + length(C.d))...)
end

@inline _padded_leaves(Vₕ::ConstrainedCompositeSpace) = _padded_leaves(Vₕ.space)

@inline _padded_length(Vₕ::_GhostCompositeSpace) = sum(C -> length(C.d), Vₕ.spaces)

"""
    lift(Vₕ::CompositeGridSpace) -> VectorElement
    lift(Vₕ::CompositeGridSpace, u::AbstractVector) -> VectorElement
    lift(Vₕ::CompositeGridSpace, u::AbstractVector, t::Number) -> VectorElement

[`lift`](@ref) on a composite of ghost spaces (`C₁ × C₂`): the grid function on
`Bramble.padded_space(Vₕ)` whose component `i` is `lift(Cᵢ, uᵢ)` (`d`, `E u + d` or
`E u + d(t)`) for the slice `uᵢ` of `u` at `component_range(Vₕ, i)`. Each component is
checked, and refused, as `lift` on it is. `Bramble.lift!(uₕ, Vₕ, u)` and
`Bramble.lift!(uₕ, Vₕ, u, t)` refill a grid function `lift` returned.

On a composite constrained as a whole, `constrained(C₁ × C₂, relations)`, they give
`d` and `E u + d` from its stored closure over the whole padded composite, as a relation
reading several components (a traction) makes a component's ghosts depend on the others'
degrees of freedom; its data do not depend on time, so `t` changes nothing.
"""
function lift(Vₕ::_GhostCompositeSpace)
    foreach(C -> (_check_lift_fresh(C); _check_lift_static(C, "lift(Vₕ)")), Vₕ.spaces)
    return VectorElement(vcat(map(C -> C.d, Vₕ.spaces)...), padded_space(Vₕ))
end

@noinline function lift(Vₕ::_GhostCompositeSide, u, rest...)
    throw(
        ArgumentError(
        "lift on a composite of ghost spaces takes lift(Vₕ), lift(Vₕ, u) or " *
        "lift(Vₕ, u, t), u a vector of its $(ndofs(Vₕ)) degrees of freedom and t a " *
        "number; got $(1 + length(rest)) arguments after $(Vₕ).",
    ),
    )
end

function lift(Vₕ::_GhostCompositeSpace, u::AbstractVector)
    foreach(C -> _check_lift_static(C, "lift(Vₕ, u)"), Vₕ.spaces)
    _check_composite_lift(Vₕ, u)
    T = promote_type(eltype(u), map(C -> eltype(C.d), Vₕ.spaces)...)
    U = similar(first(Vₕ.spaces).d, T, _padded_length(Vₕ))
    return VectorElement(_lift_components!(U, _padded_leaves(Vₕ), u), padded_space(Vₕ))
end

function lift(Vₕ::_GhostCompositeSpace, u::AbstractVector, t::Number)
    _check_composite_lift(Vₕ, u)
    T = promote_type(eltype(u), map(C -> _affine_eltype(C, t), Vₕ.spaces)...)
    U = similar(first(Vₕ.spaces).d, T, _padded_length(Vₕ))
    return VectorElement(_lift_components!(U, _padded_leaves(Vₕ), u, t, Val(true)),
        padded_space(Vₕ))
end

# `_check_lift_static` on every component, by recursion. `foreach` over a tuple is a `foldl`:
# with it, a `lift!` first compiled inside another reduction was dispatched at run time and
# boxed its arguments, 592 B per call (gpena/Bramble.jl#1651).
@inline _check_leaves_static(::Tuple{}, call::String) = nothing
@inline function _check_leaves_static(spaces::Tuple, call::String)
    _check_lift_static(first(spaces), call)
    return _check_leaves_static(Base.tail(spaces), call)
end

function lift!(uₕ::VectorElement, Vₕ::_GhostCompositeSpace, u::AbstractVector)
    _check_leaves_static(Vₕ.spaces, "lift!(uₕ, Vₕ, u)")
    _check_composite_lift(Vₕ, u)
    _check_composite_lift_into(uₕ, Vₕ, promote_type(eltype(u),
        map(C -> eltype(C.d), Vₕ.spaces)...))
    _lift_components!(parent(uₕ), _padded_leaves(Vₕ), u)
    return uₕ
end

function lift!(uₕ::VectorElement, Vₕ::_GhostCompositeSpace, u::AbstractVector, t::Number)
    _check_composite_lift(Vₕ, u)
    _check_composite_lift_into(uₕ, Vₕ, promote_type(eltype(u),
        map(C -> _affine_eltype(C, t), Vₕ.spaces)...))
    _lift_components!(parent(uₕ), _padded_leaves(Vₕ), u, t, Val(false))
    return uₕ
end

function _check_composite_lift(Vₕ::_GhostCompositeSide, u::AbstractVector)
    foreach(_check_lift_fresh, _ghost_components(Vₕ))
    length(u) == ndofs(Vₕ) || _throw_composite_lift_length(Vₕ, u)
    return nothing
end

function _check_composite_lift_into(uₕ::VectorElement, Vₕ::_GhostCompositeSide,
        ::Type{T}) where {T}
    uₕ.space === padded_space(Vₕ) || _throw_composite_lift_target(Vₕ)
    promote_type(eltype(uₕ), T) === eltype(uₕ) || _throw_lift_eltype(uₕ, T)
    return nothing
end

# `U = E u + d` (or `d(t)`), component by component, on the slices of `U` and `u`; with a
# time, `own` gives each component a data buffer of its own (`lift`) instead of its stored
# one (`lift!`).
@inline _lift_components!(U, ::Tuple{}, u) = U
@inline function _lift_components!(U, leaves::Tuple, u)
    C, offset, poffset = first(leaves)
    _lift_values!(view(U, (poffset + 1):(poffset + length(C.d))), C,
        view(u, (offset + 1):(offset + ndofs(C))))
    return _lift_components!(U, Base.tail(leaves), u)
end

@inline _lift_components!(U, ::Tuple{}, u, t, ::Val) = U
@inline function _lift_components!(U, leaves::Tuple, u, t, ::Val{own}) where {own}
    C, offset, poffset = first(leaves)
    g = own ? _affine_buffer(C, _affine_eltype(C, t)) : _stored_buffer(C.td, t)
    _lift_values!(view(U, (poffset + 1):(poffset + length(C.d))), C,
        view(u, (offset + 1):(offset + ndofs(C))), t, g)
    return _lift_components!(U, Base.tail(leaves), u, t, Val(own))
end

@noinline function _throw_composite_lift_length(Vₕ::_GhostCompositeSide, u)
    throw(
        ArgumentError(
        "lift takes one value per degree of freedom of $(Vₕ), $(ndofs(Vₕ)) of them, the " *
        "components' in order; got $(length(u)). Pass the solution of a system assembled " *
        "on Vₕ.",
    ),
    )
end

@noinline function _throw_composite_lift_target(Vₕ::_GhostCompositeSide)
    throw(
        ArgumentError(
        "lift!(uₕ, Vₕ, u) writes into a grid function on the padded space of $(Vₕ), and " *
        "uₕ lives on another space. Build it once with uₕ = Bramble.lift(Vₕ, u).",
    ),
    )
end

# `U = E u + d` from the stored closure of a composite constrained as a whole, over the
# whole padded composite: a relation coupling two components makes a component's padded
# values read the other's degrees of freedom, so no slice of `u` lifts alone.
function lift(Vₕ::ConstrainedCompositeSpace)
    foreach(_check_lift_fresh, _ghost_components(Vₕ))
    return VectorElement(copy(Vₕ.d), Vₕ.padded)
end

function lift(Vₕ::ConstrainedCompositeSpace, u::AbstractVector)
    _check_composite_lift(Vₕ, u)
    U = similar(Vₕ.d, promote_type(eltype(u), eltype(Vₕ.d)))
    return VectorElement(_lift_whole!(U, Vₕ, u), Vₕ.padded)
end
lift(Vₕ::ConstrainedCompositeSpace, u::AbstractVector, ::Number) = lift(Vₕ, u)

function lift!(uₕ::VectorElement, Vₕ::ConstrainedCompositeSpace, u::AbstractVector)
    _check_composite_lift(Vₕ, u)
    _check_composite_lift_into(uₕ, Vₕ, promote_type(eltype(u), eltype(Vₕ.d)))
    _lift_whole!(parent(uₕ), Vₕ, u)
    return uₕ
end
function lift!(uₕ::VectorElement, Vₕ::ConstrainedCompositeSpace, u::AbstractVector,
        ::Number)
    return lift!(uₕ, Vₕ, u)
end

function _lift_whole!(U::AbstractVector, Vₕ::ConstrainedCompositeSpace, u::AbstractVector)
    Et = Vₕ.Et
    _run_bands!(execution_policy(Vₕ.padded), _lift_band!, U, Vₕ.d,
        SparseArrays.getcolptr(Et), rowvals(Et), nonzeros(Et), u)
    return U
end

# --- Constrained as a whole ---------------------------------------------------------- #

"""
    constrained(Vₕ::CompositeGridSpace, relations) -> ConstrainedCompositeSpace

A composite of ghost spaces (`C₁ × C₂`, each built by `gridspace(Ωₕ; ghosts = ...)` with
the same ghosts) constrained as a whole. `relations(u)` returns the pairs
`facet => operator => data` of [`constrained`](@ref) on a ghost space, written of the
components `u(i)`. A Dirichlet relation names its component: `:ymin => u(2) => 0.0` fixes
the nodes of `:ymin` in component 2, at most one per component and facet. A ghost relation
may read one component, `:xmin => ∂ₙ(u(1)) => g`, or several, as the traction of
component `i`, `Σⱼ ∂ₙ(u(j); K = Kᵢⱼ)`, does; its tangential terms are the conormal's.
A facet's ghost relations are not keyed by component. Relations of one component each
take at most one per component, and a component without one keeps its ghosts on that
facet as unknowns, as on the product; a facet with a relation reading several components
has one ghost relation per component. Each is attached to the ghosts of one component
(the one it reads alone, if any), and the relations of a node, or of a corner, are solved
together, so a traction closes jointly with its partner.

The relations of all the components are solved together on the padded composite, and the
result stores the closure `(E, d)` they give (`Bramble.closure`), whose `E` couples the
components wherever a relation does. Its degrees of freedom are component 1's, then
component 2's, …, each in the order `constrained` gives on the component alone, so with
relations of one component each it equals `constrained(C₁, r₁) × constrained(C₂, r₂)`.
Forms on it, `assemble(a, l)` and [`lift`](@ref) work as on that product.

A displacement facet beside a traction facet carries ghosts, which the traction's
tangential difference reads at their corner: close them by `∂ₙₙ(u(i)) => 0` besides
`u(i) => g`. At a corner of two facets that each have a relation reading several
components (two tractions), the tangential difference of each facet's relations is
one-sided into the domain, second order over the three nodes along the facet, so each
facet's relations read its own ghosts alone and the corner closes facet by facet: solved
together, isotropic tractions would give a singular block, their shear relations being
one equation there (the stress is symmetric). Elsewhere the difference stays centred.

A form on it reads the ghosts of a facet with a relation reading several components through
second differences as the closure gives them, and, in the left argument of a product,
through a first difference along one axis of a first difference along another (under sums
and scales only, such as `Dcₓ(Dcᵧ(u(2)))` or `Dcₓ(2.0 * Dcᵧ(u(2)))`) as the quadratic
through the three nodes inward along the facet's normal, extrapolated to the ghost: the
difference across the facet is then one-sided, second order on the non-uniform spacing. The
right argument reads the closure's ghosts; an average or shift between the two differences
has no facet rule and reads past a corner of the padded grid, so a form with one is refused
with an `ArgumentError`. Read through the traction's tangential difference, the ghosts made
the collocated elasticity operator unstable on cells longer across the facet than along it.
Relations of one component each leave every form as on the product.

Refused with an `ArgumentError`, besides what `constrained` and the product refuse: a
relation naming no component, two ghost relations of one component on a facet, a facet
with a relation reading several components but not one ghost relation per component,
relations whose block at a node is singular, a corner of two tractions with fewer than
three nodes along a facet, a facet with a relation reading several components and fewer
than three nodes across it (refused by `form`), data depending on time (constrain the
components apart and take the product), the `dirichlet` keyword of `assemble`,
`dirichlet_bc!` and `symmetrize!` (give `u(i) => g` instead), and `GhostVector` and
`update_ghosts!`.

# Examples

```julia
Ωₕ = mesh(domain(interval(0.0, 1.0) × interval(0.0, 1.0)), (7, 9), (false, false))
Sₕ = gridspace(Ωₕ; ghosts = (:xmin, :xmax))
Vₕ = constrained(Sₕ × Sₕ, u -> (:xmin => ∂ₙ(u(1)) => 1.0, :xmax => ∂ₙ(u(1)) => 0.0,
    :xmin => ∂ₙ(u(2)) => 0.0, :xmax => u(2) + ∂ₙ(u(2)) => 0.0))
E, d = Bramble.closure(Vₕ)

# isotropic traction on :xmin, displacement on the other facets
λ, μ = 2.0, 0.5
K(i, j) = [λ * (i == d) * (j == e) + μ * ((i == j) * (d == e) + (i == e) * (j == d))
           for d in 1:2, e in 1:2]
t(u, i) = ∂ₙ(u(1); K = K(i, 1)) + ∂ₙ(u(2); K = K(i, 2))
disp(F) = u -> (F => u(1) => 0.0, F => u(2) => 0.0, F => ∂ₙₙ(u(1)) => 0.0,
    F => ∂ₙₙ(u(2)) => 0.0)
Wₕ = gridspace(Ωₕ; ghosts = :boundary)
Tₕ = constrained(Wₕ × Wₕ, u -> (:xmin => t(u, 1) => 1.0, :xmin => t(u, 2) => 0.0,
    disp(:ymin)(u)..., disp(:xmax)(u)..., disp(:ymax)(u)...))
```
"""
function constrained(Vₕ::_GhostCompositeSpace, relations)
    any(C -> C.rows.polygon, Vₕ.spaces) && _throw_constrained_polygon()
    foreach(_check_unconstrained, Vₕ.spaces)
    _check_composite_ghosts(Vₕ.spaces...)
    P = padded_space(Vₕ)
    comps = map(((C, _, poffset),) -> (mesh(C), poffset), _padded_leaves(Vₕ))
    rels = _composite_relations(map(first, comps), relations(trial_function(P)))
    E, d = _composite_closure(P, comps, _ghost_relations(rels), _dirichlet_relations(rels))
    T, be = eltype(P), backend(P)
    Ec = _closure_matrix(be, _closure_data_eltype(T, eltype(E)), E)
    # `d` keeps the type of the relations' data: a `Dual` or complex value widens it.
    D = _closure_data(be, _closure_data_eltype(T, eltype(d)), d)
    return ConstrainedCompositeSpace(Vₕ, P, Ec, D,
        _closure_transpose(Ec), _multi_component_facets(rels, first(first(comps))))
end

@noinline function _throw_constrained_polygon()
    throw(
        ArgumentError(
        "constrained does not take a composite with a polygon space: a polygon space " *
        "has no ghosts to constrain, and polygon_spaces(Ωₕ, label, g) fixes the boundary " *
        "of each component to its own g. Pass each component's g to polygon_spaces.",
    ),
    )
end

# `facets[d][s]`: whether facet `(d, s)` has a ghost relation reading several components,
# read off its operator (`_relation_component` is `0`), so `∂ₙ(u(1)) + 0.0 * u(2)` counts.
function _multi_component_facets(rels::Tuple, ::GhostMesh{D}) where {D}
    keys = map(_ghost_relations(rels)) do r
        return (r.d, r.s, _relation_component(r.op, r.d, r.s, r.name) == 0)
    end
    several(d, s) = (d, s, true) in keys
    return ntuple(d -> (several(d, 1), several(d, 2)), Val(D))
end

@noinline function constrained(Vₕ::ConstrainedCompositeSpace, relations)
    throw(
        ArgumentError(
        "constrained takes the composite of gridspace(Ωₕ; ghosts = ...) spaces, and " *
        "$(Vₕ) is already constrained. Give every relation in one call on the " *
        "unconstrained composite.",
    ),
    )
end

# Built in one call from the unconstrained composite: it takes no further component.
×(::ConstrainedCompositeSpace, ::AbstractSpaceType) = _throw_whole_product()
×(::AbstractSpaceType, ::ConstrainedCompositeSpace) = _throw_whole_product()
×(::ConstrainedCompositeSpace, ::ConstrainedCompositeSpace) = _throw_whole_product()
Base.:^(::ConstrainedCompositeSpace, ::Integer) = _throw_whole_product()
Base.:^(::ConstrainedCompositeSpace, ::Val) = _throw_whole_product()

@noinline function _throw_whole_product()
    throw(
        ArgumentError(
        "a composite constrained as a whole, constrained(C₁ × C₂, relations), takes no " *
        "further component: its closure is solved once for all of them. Build the whole " *
        "product of ghost spaces first, C₁ × C₂ × C₃, and constrain it in one call.",
    ),
    )
end

# A component of an element has no space of its own: no component's closure maps its
# degrees of freedom alone to its padded values once a relation couples the components.
@noinline function (uₕ::VectorElement{<:ConstrainedCompositeSpace})(i::Int)
    return _throw_whole_component(space(uₕ))
end
@noinline function components(uₕ::VectorElement{<:ConstrainedCompositeSpace})
    return _throw_whole_component(space(uₕ))
end

@noinline function _throw_whole_component(Vₕ::ConstrainedCompositeSpace)
    throw(
        ArgumentError(
        "an element of $(Vₕ) has no component of its own, uₕ(i): its closure (E, d) may " *
        "tie a component's padded values to the degrees of freedom of the others, so no " *
        "component space maps a slice of them alone. For the values of component i, its " *
        "ghosts included, lift the element and take the component: " *
        "Bramble.lift(Vₕ, parent(uₕ))(i).",
    ),
    )
end

@inline padded_space(Vₕ::ConstrainedCompositeSpace) = Vₕ.padded
@inline ndofs(Vₕ::ConstrainedCompositeSpace) = size(Vₕ.E, 2)
@inline backend(Vₕ::ConstrainedCompositeSpace) = backend(Vₕ.padded)
@inline execution_policy(Vₕ::ConstrainedCompositeSpace) = execution_policy(backend(Vₕ))
@inline eltype(Vₕ::ConstrainedCompositeSpace) = eltype(Vₕ.padded)
@inline dim(Vₕ::ConstrainedCompositeSpace) = dim(Vₕ.padded)

function Base.show(io::IO, Vₕ::ConstrainedCompositeSpace{N}) where {N}
    print(io, "ConstrainedCompositeSpace{$N components, ", ndofs(Vₕ), " dofs}")
    return nothing
end
Base.summary(Vₕ::ConstrainedCompositeSpace) = sprint(show, Vₕ)

# A `GhostVector` holds one scalar ghost space's values, which a closure coupling the
# components does not split into.
@noinline function GhostVector(Vₕ::ConstrainedCompositeSpace, u...)
    return _throw_whole_ghost_vector("GhostVector")
end
@noinline function update_ghosts!(v, Vₕ::ConstrainedCompositeSpace, rest...)
    return _throw_whole_ghost_vector("update_ghosts!")
end

@noinline function _throw_whole_ghost_vector(call::String)
    throw(
        ArgumentError(
        "$call takes a scalar ghost space, and a composite constrained as a whole, " *
        "constrained(C₁ × C₂, relations), has no ghost vector of its own. Lift a " *
        "solution with Bramble.lift(Vₕ, u), whose padded values hold every component's " *
        "ghosts.",
    ),
    )
end
