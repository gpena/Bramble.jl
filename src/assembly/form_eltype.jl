# form_eltype.jl

# Element-type probing of form stencils, moved out of `linear.jl`. Retained code calls it at
# run time only.

# A Dirichlet condition can return a richer type than the form does: a boundary value built
# from a `ForwardDiff.Dual` or a complex number, say, while every weight in the form stays
# `Float64`. Each condition is probed on its label on each leaf it binds (every leaf, or
# those `dirichlet_components` names), and the vector's element type is promoted against it
# (`_datum_eltype`), so `dirichlet_bc!` writes it without a failed `setindex!`. An
# `assemble!` into the caller's vector never comes here: the caller chose its element type.
@inline _dirichlet_probed_eltype(::Nothing, space, components, T) = T

function _dirichlet_probed_eltype(
        dirichlet_conditions::DomainMarkers, space, components, T
)
    leaves = _leaves_of(space)
    _validate_dirichlet_components(components, length(leaves))
    return _leaves_probed_eltype(
        conditions(dirichlet_conditions), leaves, components, T, 1
    )
end

@inline _leaves_probed_eltype(markers, ::Tuple{}, components, T, i::Int) = T

@inline function _leaves_probed_eltype(markers, leaves::Tuple, components, T, i::Int)
    if _leaf_selected(components, i)
        T = _conditions_probed_eltype(markers, first(first(leaves)), T)
    end
    return _leaves_probed_eltype(markers, Base.tail(leaves), components, T, i + 1)
end

@inline _conditions_probed_eltype(::Tuple{}, leaf, T) = T

# A condition may be defined on its own region only, so it is evaluated at the points its
# label marks on the leaf (the set `dirichlet_bc!` writes), never elsewhere: the first one,
# or all of them where its type does not infer (`_datum_eltype`). The mesh and the mask are
# the leaf's own (`_probe_mesh`, `_probe_mask`): the ghost spaces give theirs in
# ghost_assembly_linear.jl.
@inline function _conditions_probed_eltype(markers::Tuple, leaf, T)
    marker = first(markers)
    T = _datum_eltype(
        identifier(marker), _probe_mesh(leaf), _probe_mask(leaf, label(marker)), T
    )
    return _conditions_probed_eltype(Base.tail(markers), leaf, T)
end

@inline _probe_mesh(leaf) = mesh(leaf)
@inline _probe_mask(leaf, label) = index_in_marker(mesh(leaf), label)

# `T` promoted with the type of the datum `g` on the points of `Ωₕ` that `mask` marks: its
# value at the first of them and the type inferred for it, `Union` members promoted
# (`_union_promoted`, ghost_closure_solve.jl). A datum that is `0.0` there and a `Dual` or
# complex further along widens `T` all the same. Where inference gives no concrete type (a
# datum reading an untyped global, say), `g` is evaluated at every marked point instead.
# An empty mask widens nothing.
function _datum_eltype(g, Ωₕ, mask, T)
    i = findfirst(mask)
    i === nothing && return T
    x = point(Ωₕ, indices(Ωₕ)[i])
    S = promote_type(_union_promoted(Base.promote_op(g, typeof(x))), typeof(g(x)))
    isconcretetype(S) && return promote_type(T, S)
    for j in eachindex(mask)
        mask[j] && (T = promote_type(T, typeof(g(point(Ωₕ, indices(Ωₕ)[j])))))
    end
    return T
end

# The element type of the assembled vector is the one the form's own weights have, promoted
# against the space's (not the space's outright), supporting autodiff types like `ForwardDiff.Dual`.
function _assembled_eltype(ast, space)
    return _folded_eltype(ast, space, eltype(space))
end

# Composite: terms naming components are routed and folded on their respective leaf spaces,
# and a term naming none on every leaf.
function _assembled_eltype(ast, space::CompositeGridSpace)
    leaves = leaf_spaces_offsets(space)
    return _routed_summands_eltype(
        _routed_eltype, _summands(ast), leaves, leaves, eltype(space))
end

# A space's leaves as a tuple, a scalar space being its own one leaf.
@inline _leaves_of(space::CompositeGridSpace) = leaf_spaces_offsets(space)
@inline _leaves_of(space) = ((space, 0),)

# The leading entries of `a` that have a partner in `b`: the diagonal blocks. Dispatch on
# the tuple lengths keeps it static.
@inline _paired(::Tuple{}, ::Tuple{}) = ()
@inline _paired(::Tuple{}, ::Tuple) = ()
@inline _paired(::Tuple, ::Tuple{}) = ()
@inline _paired(a::Tuple, b::Tuple) = (first(a), _paired(Base.tail(a), Base.tail(b))...)

# The type every leaf of `term` can put in an entry, promoted against `T`.
#
# Read from the node types wherever they carry it (a `Number` or `Ref{T}` scale, an array
# coefficient or source), and from a value only where nothing else reveals it: a thunk is
# called once, and so is every strength of a `Vector{Function}` Dirac source. Never from a
# stencil probed at an arbitrary point (a restricted source is probed inside its region,
# below): a restricted term, or a Dirac point far from that point, answers there with
# nothing, or with a narrower type than it writes elsewhere, and the
# vector it is assembled into cannot hold what the other points write. Static types keep
# `@inferred assemble` stable; `assemble!` sizes nothing, so a refill never comes here.
#
# `sp` is the leaf the term is routed to (each leaf in turn for a term naming no component,
# `_every_leaf_eltype`), and its own type is promoted in: a composite's
# `eltype` is its first leaf's alone, so a Float64 or `Dual` second leaf would otherwise be
# rounded or refused. `sp` is typed `::ScalarGridSpace` for the reason `_pattern_size_hint`
# gives (`bilinear_pattern.jl`): an untyped `sp` lets JET reach `host_weights(::SeparableWeights)`.
@inline _folded_eltype(term, sp::ScalarGridSpace, T) = _leaf_eltype(
    promote_type(T, eltype(sp)), term, sp)

# A leaf that carries no coefficient: trial and test functions, identity, zero.
@inline _leaf_eltype(T, op, sp) = T

# One operand, and nothing of its own that is not already in `T` (the space's spacings).
const _ELTYPE_WRAPPERS = Union{StencilNode, InterpolationNode}

@inline _leaf_eltype(T, op::_ELTYPE_WRAPPERS, sp) = _leaf_eltype(T, op.inner_op, sp)

# A restricted source is typed at the point `form` probed it (`_typed_restrictions`), the
# first point of its region the walk reads, not the middle point a bare `SourceFunction` is
# sampled at, where a source defined only on its region may throw or answer another type.
# A probed node holds a zero stencil of that value, so its coefficient types are read and
# nothing is called. An unprobed one (a term naming no component on a composite, which
# `_lower_sources_over_leaves` leaves alone) is left as it was built and read on the leaf
# `sp`. Its operand is evaluated, as the walk does, at the points of its region in turn
# until one answers a non-empty stencil (an enclosed restriction or a shift off the grid
# answers `()` without calling the source). Whether one does is known only at run time, so
# the answer starts from the type the operand's stencil infers with its restrictions taken
# off (`_static_coeff_eltype`). An empty region and a found point then give the same type,
# and `@inferred assemble` holds.
# A device leaf is not probed by `form` either, so its restriction still types its operand.
@inline _leaf_eltype(T, op::RegionRestriction{<:Any, <:Any, <:Any, <:Tuple}, sp) = _stencil_eltype(
    T, op.zero_stencil)
@inline _leaf_eltype(T, op::RegionRestriction{<:Any, <:Any, <:Any, Nothing}, sp) = _unprobed_eltype(
    locality(backend(sp)), T, op, sp)

_unprobed_eltype(::DeviceLocality, T, op, sp) = _leaf_eltype(T, op.inner_op, sp)
function _unprobed_eltype(::HostLocality, T, op, sp)
    _is_source_only(op.inner_op) || return _leaf_eltype(T, op.inner_op, sp)
    Ωₕ = mesh(sp)
    cart = CartesianIndices(indices(Ωₕ))
    S = _static_coeff_eltype(T, op.inner_op, sp, first(cart))
    bound, mk = _bind_walk(op.inner_op, Ωₕ)
    inside = _probe_reach(_marker_words(Ωₕ), _probe_ids(op.region, Ωₕ), trues(length(cart)))
    for lin in findall(inside)
        s = local_stencil(bound, sp, cart[lin], mk, lin)
        s === () || return _stencil_eltype(S, s)
    end
    return S
end

# `T` promoted with the coefficient types `op`'s stencil infers once its restrictions are
# taken off (a restriction answers `()` outside its region, so its stencil infers a
# `Union`). The type comes from broadcasting over no point: the source is not called.
function _static_coeff_eltype(T, op, sp, I)
    bound, mk = _bind_walk(_unrestricted(op), mesh(sp))
    return _stencil_type_eltype(T, eltype((lin -> local_stencil(bound, sp, I, mk, lin)).(Int[])))
end

_unrestricted(op) = op
_unrestricted(op::UnaryWrapper) = _rewrap_inner(op, _unrestricted(op.inner_op))
_unrestricted(op::RegionRestriction) = _unrestricted(op.inner_op)
function _unrestricted(op::OperatorAdd{D}) where {D}
    left, right = _unrestricted(op.left_op), _unrestricted(op.right_op)
    return OperatorAdd{D, typeof(left), typeof(right)}(left, right)
end

# `T` promoted with the coefficient types of a concrete stencil type. Only concrete number
# types count; anything else is left to the value read at the probe point. The generator
# only lists the types: `promote_type` runs in the caller's world, where the promotion
# rules of packages loaded after Bramble (`ForwardDiff.Dual`) are seen.
# The stencil type comes as a `Val`, so 1.14 runs the generator in inference (ast/restricted_split.jl,
# before `_needs_rewrite`).
@inline _stencil_type_eltype(T, ::Type{S}) where {S} = _stencil_type_eltype(T, Val(S))
@generated function _stencil_type_eltype(::Type{T}, ::Val{S}) where {T, S}
    Cs = Any[]
    for E in (S <: Tuple && isconcretetype(S) ? fieldtypes(S) : ())
        C = E <: Tuple && fieldcount(E) > 0 ? fieldtype(E, fieldcount(E)) : Any
        isconcretetype(C) && C <: Number && push!(Cs, C)
    end
    return :(promote_type(T, $(Cs...)))
end

@inline _stencil_eltype(T, ::Tuple{}) = T
@inline _stencil_eltype(T, s::Tuple) = _stencil_eltype(
    promote_type(T, typeof(first(s)[end])), Base.tail(s))

@inline _leaf_eltype(T, op::Union{OperatorAdd, BilinearProduct, LinearProduct}, sp) = _leaf_eltype(
    _leaf_eltype(T, op.left_op, sp), op.right_op, sp)

@inline _leaf_eltype(T, op::OperatorScale, sp) = _leaf_eltype(
    _value_eltype(T, op.scalar), op.inner_op, sp)
@inline _leaf_eltype(T, op::GridFunctionScale, sp) = _leaf_eltype(
    _value_eltype(T, op.grid_function), op.inner_op, sp)

@inline _leaf_eltype(T, op::SourceVector, sp) = _value_eltype(T, op.vec)
@inline _leaf_eltype(T, op::SourceConstant, sp) = _value_eltype(T, op.value)

# A function of position reveals its type only through a value: sampled once, at an
# interior grid point, on the host copy of the mesh (`host_weights`).
# Interior, not the first point: a function defined on a smaller mesh (an interpolant
# `πₕ(uₕ; outside = fill)` under a difference) answers a boundary point with its fill,
# whose type need not be its values'.
@inline function _leaf_eltype(T, op::SourceFunction, sp::ScalarGridSpace)
    Ωₕ = mesh(host_weights(sp))
    grid_inds = indices(Ωₕ)
    I = grid_inds[length(grid_inds) ÷ 2 + 1]
    return promote_type(T, typeof(op.func(point(Ωₕ, I))))
end

# An interpolant `πₕ(uₕ)` is left unsampled, so probing it at a
# point would answer with the fill's type wherever that point lies outside `uₕ`'s mesh:
# its type is read off `uₕ`, the walked mesh's coordinates and the fill instead.
@inline _leaf_eltype(T, op::SourceFunction{D, <:GridInterpolant}, sp::ScalarGridSpace) where {D} = promote_type(
    T, _interpolant_type(op.func, eltype(sp)))

# Each strength's weight type (`_dirac_weight_type`, `stencil_eval.jl`), every one of them.
@inline _leaf_eltype(T, op::DiracSource, sp) = promote_type(
    T, eltype(mesh(sp)), _strengths_eltype(op.strengths))

@inline _strengths_eltype(s) = typeof(_point_strength_val(s))
@inline _strengths_eltype(s::AbstractVector{<:Number}) = _value_eltype(Union{}, s)
@inline _strengths_eltype(s::AbstractVector{<:Base.RefValue{<:Number}}) = isconcretetype(eltype(s)) ?
                                                                          eltype(eltype(s)) :
                                                                          _each_strength_eltype(s)
@inline _strengths_eltype(s::AbstractVector) = _each_strength_eltype(s)

function _each_strength_eltype(s)
    R = Union{}
    for sₖ in s
        R = promote_type(R, typeof(_point_strength_val(sₖ)))
    end
    return R
end

# The type a coefficient's values have: its own for a number, its element type for a `Ref` or
# an array, a thunk's result for a thunk. Only an abstract element type is read value by value.
@inline _value_eltype(T, x::Number) = promote_type(T, typeof(x))
@inline _value_eltype(T, x::Base.RefValue) = isconcretetype(eltype(x)) ?
                                             promote_type(T, eltype(x)) : _value_eltype(T, x[])
@inline _value_eltype(T, x::AbstractArray) = isconcretetype(eltype(x)) ?
                                             promote_type(T, eltype(x)) :
                                             mapreduce(typeof, promote_type, x; init = T)
@inline _value_eltype(T, f::Function) = _value_eltype(T, f())
@inline _value_eltype(T, x) = promote_type(T, typeof(x))

# The promotion of `route(t, leaves, diagonal, T)` over every summand `t` in `ts`, `route`
# being `_routed_eltype` or `_trial_routed_eltype`. A fold over types: the accumulator is
# taken as `::Type{A}` so each step specializes on it and the whole fold infers a constant.
# `diagonal` holds the leaves an unnamed term is assembled on: every leaf for a linear form,
# those with a trial partner for a bilinear one.
@inline function _routed_summands_eltype(
        route::F, ts::Tuple, leaves, diagonal, ::Type{T}) where {F, T}
    step = function (t, ::Type{A}) where {A}
        return promote_type(A, route(t, leaves, diagonal, T))
    end
    return _foldl_summands(step, ts, Union{})
end

function _routed_eltype(term, leaves, diagonal, T)
    target = test_component_or_nothing(term)
    _check_component(target, length(leaves), "test")
    target === nothing && return _every_leaf_eltype(term, diagonal, T)
    return _at_leaf(leaf -> _folded_eltype(term, first(leaf), T), leaves, target)
end

# A term naming no component is assembled on every diagonal block, so each of their leaves
# decides its type, not the first alone: a wider later leaf (Float64 behind Float32, a
# `Dual`-coordinate mesh) would otherwise be rounded or refused. Tail
# recursion over the leaf tuple keeps the fold static.
@inline _every_leaf_eltype(term, leaves::Tuple{Any}, T) = _folded_eltype(
    term, first(first(leaves)), T)
@inline _every_leaf_eltype(term, leaves::Tuple, T) = _every_leaf_eltype(
    term, Base.tail(leaves), _folded_eltype(term, first(first(leaves)), T))

function _trial_routed_eltype(term, leaves, diagonal, T)
    target = trial_component_or_nothing(term)
    _check_component(target, length(leaves), "trial")
    target === nothing && return _every_leaf_type(diagonal, T)
    return _at_leaf(leaf -> promote_type(T, eltype(first(leaf))), leaves, target)
end

# An unnamed trial function stands on every diagonal block, so each of their leaves' types
# counts.
@inline _every_leaf_type(leaves::Tuple, T) = promote_type(
    T, map(eltype ∘ first, leaves)...)
