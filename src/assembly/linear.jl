# linear.jl: LinearForm's struct, construction, contraction against a vector, and the
# assemble/assemble!/assemble_parallel! routing of its terms to the test space's leaves.
# The rest moved out: the restricted-product split to `ast/restricted_split.jl`; form
# checks to `form_checks.jl`; source lowering to `form_lowering.jl`; element-type probing
# to `form_eltype.jl`; colour strides to `colouring.jl`; the point scatter and parallel
# sweeps to `linear_sweeps.jl`.

# --- Struct definitions ----------------------------------------------------------- #

"""
    LinearForm{D, TestSpace, AST}

Represents a linear form defined over a test space.

# Arguments
- `test_space::TestSpace`: Space for the test function.
- `ast::AST`: Resolved expression tree.

The form resolves its expression tree `ast` once at construction, referencing the underlying
storage of any coefficient grid functions (`VectorElement`). In-place updates via `Rₕ!(fₕ, ...)`
or `parent(fₕ) .= ...` are automatically seen by subsequent assemblies with zero heap allocations.
The expression itself is not retained: downstream routines evaluate the resolved AST directly.

Constant scalar coefficients can be written directly as numbers (e.g. `2.5 * innerₕ(fₕ, v)`).
`Ref` is only needed if a dynamic scalar coefficient changes across loop iterations:
```julia
α = Ref(1.0)
l = form(Wₕ, v -> α * innerₕ(fₕ, v))
# Inside time loop:
α[] = 2.5
assemble!(b, l) # zero allocations, evaluates with α = 2.5
```
"""
struct LinearForm{D, TestSpace, AST}
    test_space::TestSpace
    ast::AST
end

"""
    test_space(form::LinearForm)

Return the test space of the linear form.
"""
test_space(form::LinearForm) = form.test_space

# A linear form is a functional on its test space, contracting against an element of that space.
#
# Requiring a `VectorElement` prevents errors on composite spaces where bare vector lengths
# do not convey block alignments.
@inline function (form::LinearForm)(vₕ::VectorElement)
    v = parent(vₕ)
    _check_contract_length(form.test_space, v)
    return _contract_linear(locality(backend(form.test_space)), form, v)
end

@inline function _contract_linear(::HostLocality, form::LinearForm, v::AbstractVector)
    ast = form.ast
    space = form.test_space
    T = promote_type(_assembled_eltype(ast, space), eltype(v))

    return _contract_linear_core(space, ast, v, zero(T))
end

# The fused sweep reads `v` and the space one grid point at a time, which a device array
# refuses. A device test space assembles the vector instead (`assemble`, a host-mirror
# sweep and one upload) and contracts it against `v` without conjugating: a real vector
# through `dot`, the device's own reduction, anything else on host copies of both.
function _contract_linear(::DeviceLocality, form::LinearForm, v::AbstractVector)
    b = assemble(form)
    eltype(b) <: Real && return _contract_values(b, v)
    return _contract_values(Array(b), Array(v))
end

# The contraction reads `v` with `@inbounds` at the rows the sweep reaches, so an element of
# another space must be refused before it starts: a short one would be read out of bounds, a
# long one would be summed as if its tail were absent.
@inline function _check_contract_length(space, v::AbstractVector)
    Base.require_one_based_indexing(v)
    length(v) == ndofs(space) || _throw_contract_length(ndofs(space), length(v))
    return nothing
end

@noinline function _throw_contract_length(expected::Int, actual::Int)
    throw(
        DimensionMismatch(
        "a linear form on a test space with $expected degrees of freedom cannot contract " *
        "a vector of length $actual",
    ),
    )
end

@noinline function (form::LinearForm)(v::AbstractVector)
    throw(
        ArgumentError(
        "a linear form contracts against an element of its test space, not a bare vector: " *
        "the length of a vector says nothing about whether its blocks match the components " *
        "the form routes to. Name the space first, with l(element(test_space(l), v)).",
    ),
    )
end

"""
    evaluate!(scratch::AbstractVector, form::LinearForm, vₕ::VectorElement) -> Number

Evaluate `form` at `vₕ`, assembling into `scratch` rather than into a newly allocated vector, and
return the resulting contracted scalar value.

Useful when both the assembled vector and the scalar value are needed (such as a Newton step
requiring the residual vector and its norm). `scratch` is overwritten and contains the right-hand
side upon return.

For the scalar value alone, `form(vₕ)` fuses the contraction into the assembly sweep in a single pass.

# Examples
```julia
using Bramble: evaluate!
l = form(Wₕ, v -> innerₕ(fₕ, v))
scratch = zeros(ndofs(Wₕ))
for step in 1:nsteps
    Rₕ!(fₕ, source_at(step))          # modified in-place
    value = evaluate!(scratch, l, uₕ)
end
```
"""
@inline function evaluate!(
        scratch::AbstractVector, form::LinearForm, vₕ::VectorElement
)
    _assemble_linear!(scratch, form, form.ast, nothing, nothing)
    return _contract_values(scratch, parent(vₕ))
end

# `l(vₕ)` contracts without conjugating, so neither may this: `dot` conjugates its first
# argument and would return conj(l(vₕ)) for a complex source. A real `a` has nothing to
# conjugate, and keeps `dot` (BLAS on the host, and a device array's own reduction).
_contract_values(a::AbstractVector{<:Real}, b::AbstractVector) = dot(a, b)

function _contract_values(a::AbstractVector, b::AbstractVector)
    acc = zero(promote_type(eltype(a), eltype(b)))
    @inbounds @simd for i in eachindex(a, b)
        acc += a[i] * b[i]
    end
    return acc
end

@noinline function evaluate!(::AbstractVector, ::LinearForm, v::AbstractVector)
    throw(
        ArgumentError(
        "a linear form contracts against an element of its test space, not a bare vector: " *
        "the length of a vector says nothing about whether its blocks match the components " *
        "the form routes to. Name the space first, with " *
        "evaluate!(scratch, l, element(test_space(l), v)).",
    ),
    )
end

"""
    resolve_form_ast(form::LinearForm)

Return the resolved AST stored inside the linear form.
"""
@inline resolve_form_ast(form::LinearForm) = form.ast

"""
    form(Wₕ, f) -> LinearForm

Construct a `LinearForm` over the test space `Wₕ` using the linear expression `f`.

Construction resolves the AST once and runs [`simplify_ast`](@ref) over it -- dropping zero
terms, folding nested constant scalings, lifting scalars out of inner products, and
distributing sums that mix components -- before it is stored; a sum is otherwise kept as
written.
Grid partitioning for parallel assembly is determined from the resolved AST during assembly
(see `_term_colour_strides`).

Every `SourceFunction` reachable from the simplified AST -- a source term built directly from
a plain function, `f(x)`, rather than a [`VectorElement`](@ref) or a `Ref` -- is then
sampled once against its own leaf's space and lowered to a `SourceVector`
because a brand-new closure passed as a source would force a full
recompilation of the assembly pipeline on every distinct closure, since
Julia gives it its own type; assembling against the fixed `SourceVector` shape instead means
that cost is paid once, here, not on every later `assemble!`/`assemble` call. This changes
what a raw closure that captures mutable state does: it is evaluated once, now, not
re-evaluated on later assemblies. `VectorElement` and `Ref` coefficients are unaffected --
see the note on `_lower_sources` in `ast/common.jl` for why, and for the documented
alternative (`update_coefficients!`) a source meant to keep varying should use instead.

The one exception is an interpolant [`πₕ`](@ref)`(uₕ)`, which is never sampled: every
`assemble`/`assemble!` evaluates it on `uₕ`'s current values, and throws an `ArgumentError`
once `uₕ`'s mesh has moved.

A source under `restrict_to` is also called once here, at the first point of its region
that the assembly reads (inside every enclosing region, moved by every enclosing shift), so
that outside its region it answers a zero of the type it has inside and its stencil keeps
one type at every point. It is never called at a point no assembly reads, with one
exception: the point comes from the markers as they stand at `form`, so after `markers!`
moves the region the source has been called once at a point of the old one. A region with
no such point at `form` keeps the empty stencil. In return:

  - a source that throws at a point of its region throws here, not at the first assembly;
  - a coefficient that is not finite outside the region gives `NaN` there when it scales a
    shift, a difference, an average or a sum holding the restricted source (directly over
    the restriction, or over restrictions and scales nested in it, it still gives 0);
  - [`assemble_add!`](@ref) into entries holding `-0.0` may turn them into `+0.0` there.

# Examples

```jldoctest
using Bramble
Wₕ = gridspace(mesh(domain(interval(0.0, 1.0)), 11))
fₕ = Rₕ(Wₕ, x -> 1.0)
l = form(Wₕ, v -> innerₕ(fₕ, v))    # l(v) = (fₕ, v)ₕ
isapprox(sum(assemble(l)), 1.0; atol = 1.0e-12)

# output
true
```
"""
function form(Wₕ, f)
    D = dim(Wₕ)
    raw_ast = f(test_function(Wₕ))
    _validate_form_expression(raw_ast, Val(D), Val(:linear))
    E = eltype(Wₕ)
    # Signs lowered and real coefficients made `Float64` where that keeps the bits, in one
    # walk (ast/restricted_split.jl, #912).
    ast = _split_linear_sum(
        _normalise_scalars(
            simplify_ast(_resolve_surfaces_for_space(resolve_ast(raw_ast), Wₕ)),
            _leaf_eltype(Wₕ)),
        Val(E))
    _check_centered_meshes(ast, Wₕ)
    ast = _lower_sources_for_space(ast, Wₕ)
    _check_source_meshes(ast, Wₕ)
    return LinearForm{D, typeof(Wₕ), typeof(ast)}(Wₕ, ast)
end

# --- Assembly implementations ----------------------------------------------------- #

# Nothing to do unless labels are provided. `dirichlet_conditions` defaults to `nothing`
# to prevent allocations when boundary constraints are absent.
function apply_dirichlet_conditions!(
        b::AbstractVector,
        form::LinearForm,
        dirichlet_conditions,
        dirichlet_labels,
        dirichlet_components = nothing
)
    dirichlet_labels === nothing && return b
    # `dirichlet = ()` normalises to `((), nothing)`: no labels, so no constraint. Not
    # `isempty`, which throws on the bare `Symbol` a caller may pass here.
    dirichlet_labels isa Tuple{} && return b

    dirichlet_conditions === nothing && _throw_labels_without_conditions(dirichlet_labels)

    if !isempty(dirichlet_labels)
        dirichlet_bc!(
            b,
            test_space(form),
            dirichlet_conditions,
            dirichlet_labels...;
            components = dirichlet_components
        )
    end
    return b
end

@noinline function _throw_labels_without_conditions(labels)
    throw(
        ArgumentError(
        "dirichlet names label(s) $labels but carries no values for them. A linear " *
        "form needs both: pass a `label => f` Pair (or a Tuple of them, or constraints " *
        "from dirichlet_constraints) as `dirichlet`, not a bare label.",
    ),
    )
end

"""
    assemble(form::LinearForm; dirichlet = nothing, dirichlet_components = nothing) -> AbstractVector

Assemble the system vector of the `LinearForm`, applying the boundary values `dirichlet`
carries on the regions it names. `dirichlet` accepts a `label => f` `Pair`, a `Tuple` of
such `Pair`s, or constraints from [`dirichlet_constraints`](@ref) -- a bare label or
`Tuple` of labels has no values to write and raises an error (see
[`_normalize_dirichlet`](@ref) for every accepted form). `dirichlet_components` restricts
which leaf components of a composite test space they bind to (see [`dirichlet_bc!`](@ref)).

Runs serially or across threads following `test_space(form)`'s backend
[`execution_policy`](@ref): [`Serial`](@ref) (the default) or [`Parallel`](@ref).
[`assemble_parallel!`](@ref) always threads regardless of the backend policy.
"""
function assemble(
        form::LinearForm; dirichlet = nothing, dirichlet_components = nothing
)
    space = test_space(form)
    _, dirichlet_conditions = _normalize_dirichlet(dirichlet)
    T = _dirichlet_probed_eltype(
        dirichlet_conditions, space, dirichlet_components, _assembled_eltype(form.ast, space)
    )
    # `parent(element(space, T))` reuses the space's backend container type.
    b = parent(element(space, T))
    return _assemble_linear!(b, form, form.ast, dirichlet, dirichlet_components)
end

# --- Helper cores for function barrier optimization ------------------------------- #

# The scalar case is `_scatter_term!` (below) at offset zero: one leaf, the whole space.
@inline function _assemble_linear_core!(
        b::AbstractVector, space, ast::AST_TYPE, α = true) where {AST_TYPE}
    _each_walk_unit(t -> _scatter_term!(b, space, t, 0, α), ast, eltype(space))
    return b
end

# --- Walk units (gpena/Bramble.jl#727) --------------------------------------------- #
#
# A scalar space walks its whole form at once, every term's stencil concatenated at each
# point, so the shapes of all restricted summands multiply: past two the `Union` is not
# split and every point boxes, however `form` split the products
# (`_split_restricted_products`). Such a form is walked one summand at a time instead,
# each summand a walk of its own, as a composite space's terms already are. A form with at
# most two restricted summands, the count read off its type, is walked once, as before.
#
# Terms whose weights differ in type (`innerₕ(f, 2 * v) + innerₕ(1.0, v)` on a Float32
# mesh, Float32 and Float64) are walked one value type at a time too, each group of terms
# of one type a walk of its own (`_value_groups`): concatenated, the stencil's entries
# differ in type and the loop over them boxed at every point (27216 B on a 7x9 grid). Both
# are read off the types (`_type_value`), so a form of one weight type walks as before.
#
# The units are visited by `_foldl_summands`, not `map`, and gathered by
# `concatenate_stencils` and `_each_entry`, not a splat and `map`: past `_INLINED_ENTRIES`
# summands those run generically, and a warm `assemble!` of 40 restricted products
# allocated 22288 B on 9x11 (#853).
@inline function _each_walk_unit(f::F, ast, ::Type{E}) where {F, E}
    _fold_walk_units((t, _) -> (f(t); nothing), ast, nothing, E)
    return nothing
end
@inline function _fold_walk_units(f::F, ast, acc, ::Type{E}) where {F, E}
    _unit_bits(ast) > 2 && return _foldl_summands(f, _walk_summands(ast), acc)
    _values_differ(_walk_summands(ast), Val(E)) &&
        return _foldl_summands(f, _value_groups(_walk_summands(ast), Val(E)), acc)
    return f(ast, acc)
end

# Whether the terms `ts` have weights of more than one type, each known. `E` comes as a
# `Val` here and below (ast/restricted_split.jl, before `_needs_rewrite`).
@generated function _values_differ(ts::Tuple, ::Val{E}) where {E}
    values = Any[_type_weight(T, E) for T in fieldtypes(ts)]
    return all(isconcretetype, values) && !allequal(values)
end
# The terms `ts` summed in groups of one weight type, in the order each type first comes.
@generated function _value_groups(ts::Tuple, ::Val{E}) where {E}
    values = Any[_type_weight(T, E) for T in fieldtypes(ts)]
    groups = Expr(:tuple)
    for v in unique(values)
        idx = findall(isequal(v), values)
        ex = :(ts[$(idx[1])])
        for i in idx[2:end]
            ex = :(OperatorAdd($ex, ts[$i]))
        end
        push!(groups.args, ex)
    end
    return groups
end

# The body that gathers the summands of a sum of type `T`, read at `op`, left to right
# (`_bound_summands!`, common.jl). Consecutive summands that walk whole (`_walks_whole`) go
# into one `tuple(...)`, never a splat, and any other summand into a runtime
# `_walk_summands` call, the pieces joined by `concatenate_stencils`.
function _walk_summands_expr(@nospecialize(T))
    body, pieces, run = Expr[], Any[], Expr(:tuple)
    for (s, S) in _bound_summands!(body, [], T, :op, _is_concrete_sum)
        if _walks_whole(S)
            push!(run.args, s)
        else
            isempty(run.args) || push!(pieces, run)
            run = Expr(:tuple)
            push!(pieces, :(_walk_summands($s)))
        end
    end
    isempty(run.args) || push!(pieces, run)
    result = foldl((l, r) -> :(concatenate_stencils($l, $r)), pieces)
    return Expr(:block, body..., result)
end

# Whether `_walk_summands` of a node of type `T` is `(node,)`: no sum reached through scales.
function _walks_whole(@nospecialize(T))
    isconcretetype(T) && !(T <: OperatorAdd) &&
        (!(T <: _Scale) || _walks_whole(fieldtype(T, :inner_op)))
end

# The summands walked apart: a scale over a sum (`2.0 * (l₁ + l₂ + l₃)`, `-(l₁ + l₂ + l₃)`)
# is looked through, each summand walked under its own copy of the scale. The tree `form`
# stored is not changed, so the scale is rebuilt per summand only here, in the walk.
# A sum's summands go into one tuple from one generated body (`_walk_summands_expr`): a
# concatenation per partial sum compiled one `_concatenate_outlined` per length past
# `_INLINED_ENTRIES`, about 1.0 s of the first `assemble` at n = 65 restricted products
# (gpena/Bramble.jl#1419).
@inline function _walk_summands(op::OperatorAdd)
    if @generated
        return _walk_summands_expr(op)
    else
        return concatenate_stencils(_walk_summands(op.left_op), _walk_summands(op.right_op))
    end
end
@inline function _walk_summands(op::_Scale)
    ts = _walk_summands(op.inner_op)
    return ts isa Tuple{Any} ? (op,) : _each_entry(t -> _rewrap_inner(op, t), ts)
end
@inline _walk_summands(op) = (op,)

# The restricted summands of a linear form, as `_shape_bits` (ast/restricted_split.jl) counts an
# operand's, over both sides of each product and every restriction wrapping a product.
@inline _unit_bits(op::OperatorAdd) = _unit_bits(op.left_op) + _unit_bits(op.right_op)
@inline _unit_bits(op::LinearProduct) = _shape_bits(op.left_op) + _shape_bits(op.right_op)
@inline _unit_bits(op::RegionRestriction) = (op.zero_stencil === nothing) +
                                            _unit_bits(op.inner_op)
@inline _unit_bits(op::UnaryWrapper) = _unit_bits(op.inner_op)
@inline _unit_bits(op) = _shape_bits(op)

# A term naming a component the space does not have used to contribute nothing, in silence:
# the loops below match `target` against each leaf in turn, so a target past the end simply
# never matched. On a two-block space `innerₕ(1.0, v(3))` assembled to zeros, and
# `innerₕ(1.0, v(1)) + innerₕ(2.0, v(9))` dropped the second term and kept the first.
#
# That is the failure mode the composite tests exist to prevent, so it is checked once per
# term rather than left to the reader of the answer.
# `side` ("test" or "trial") names the space the component is counted against.
@inline _check_component(::Nothing, ::Int, ::String) = nothing

@inline function _check_component(target::Int, nblocks::Int, side::String)
    1 <= target <= nblocks || _throw_component_out_of_range(target, nblocks, side)
    return nothing
end

@noinline function _throw_component_out_of_range(target::Int, nblocks::Int, side::String)
    throw(
        ArgumentError(
        "a term of this form names component $target, and its $side space has $nblocks. " *
        "Components are numbered 1 to $nblocks; a term written for a space with more of " *
        "them contributes nothing here, which is why this is an error rather than a zero.",
    ),
    )
end

# --- the routing rule ------------------------------------------------------------- #

#=
The rule that carries the semantics of composite linear forms: **a term naming no component
goes to every leaf; a term naming one goes to that leaf alone.** It is written once, here;
the three consumers (scatter into `b`, contract into an accumulator, sweep threaded) differ
only in what they do per leaf.

Folding over the summands rather than collecting them into a vector first avoids allocation
(see `_summands` and `_foldl_summands` in ast/traits.jl). The three consumers all fold with
`_foldl_summands`: through `_map_entries`, a sum of 32 terms or more went to an outlined
`ntuple` closure, and the 40-term scatter then allocated or not depending on what had
compiled first (gpena/Bramble.jl#1329).
=#

# Which leaves a term goes to. Resolved once per term, not once per (term, leaf).
@inline function _routed_target(term, nleaves::Int)
    target = test_component_or_nothing(term)
    _check_component(target, nleaves, "test")
    return target
end

@inline _goes_to_leaf(::Nothing, ::Int) = true
@inline _goes_to_leaf(target::Int, c::Int) = target == c

# Both walkers recurse over the leaves (`_foldl_leaves_from`) even when they share a type:
# the runtime-indexed loop of `_foldl_leaves` makes Enzyme 0.13.223 abort the reverse pass
# of a composite ghost load ("Illegal address space propagation").
# The recursion costs first-call compile time on wide spaces: at 32 leaves, 9-38% more
# than the loop. Up to 8 leaves the two compile in the same time.

# `f(leaf_space, offset)`, for each leaf the term routes to.
@inline function each_routed_leaf(f::F, term, leaves) where {F}
    target = _routed_target(term, length(leaves))
    _foldl_leaves_from(nothing, leaves, 1) do _, c, leaf
        _goes_to_leaf(target, c) && f(first(leaf), last(leaf))
        return nothing
    end
    return nothing
end

# `acc = f(leaf_space, offset, acc)`, for each leaf the term routes to. Separate from
# `each_routed_leaf` rather than expressed through it: threading the accumulator as a return
# value is what keeps it concretely typed instead of captured and boxed.
@inline function fold_routed_leaves(f::F, term, leaves, acc::T) where {F, T}
    target = _routed_target(term, length(leaves))
    return _foldl_leaves_from(acc, leaves, 1) do a, c, leaf
        return _goes_to_leaf(target, c) ? f(first(leaf), last(leaf), a) : a
    end
end

# --- the three consumers ---------------------------------------------------------- #

function _route_terms!(b::AbstractVector, op::OperatorAdd, leaves, α = true)
    _foldl_summands(_summands(op), nothing) do term, _
        _route_terms!(b, term, leaves, α)
        return nothing
    end
    return b
end

function _route_terms!(b::AbstractVector, term::TERM, leaves, α = true) where {TERM}
    _is_point(term) && return _route_point_term!(b, term, leaves, α)
    each_routed_leaf(term, leaves) do sp, offset
        return _scatter_term!(b, sp, term, offset, α)
    end
    return b
end

# A Dirac term reaching several leaves: each point's strength is read once and the point
# added to every leaf the term goes to, rather than the term scattered leaf by leaf, which
# reads every strength once per leaf. Each leaf is written as `_scatter_term!` writes it.
function _route_point_term!(b::AbstractVector, term, leaves, α)
    each_routed_leaf((sp, _) -> weights(sp), term, leaves)
    _each_dirac_point(_point_source(term)) do pt, s
        each_routed_leaf(term, leaves) do sp, offset
            Ωsp = mesh(sp)
            _scatter_dirac_point!(b, Ωsp, LinearIndices(indices(Ωsp)), term, pt, s, offset, α)
        end
    end
    return b
end

# --- Contraction: accumulating a scalar without vector allocation ------------------ #

# `l(vₕ)` evaluates to a scalar by fusing the stencil evaluation with contraction against `vₕ`.
# The scalar case is `_contract_term` (below) at offset zero: one leaf, the whole space.
@inline _contract_linear_core(
    space, ast::AST_TYPE, v::AbstractVector, acc::T
) where {AST_TYPE, T} = _fold_walk_units(
    (t, a) -> _contract_term(space, t, 0, v, a), ast, acc, eltype(space))

# The leaves of a form's composite space. A form never holds a ghost composite (it is
# wrapped, `ghost_composite.jl`), so every leaf is scalar; the assertion tells inference.
@inline _form_leaves(space) = leaf_spaces_offsets(space)::Tuple{Vararg{Tuple{ScalarGridSpace, Int}}}

function _contract_linear_core(
        space::CompositeGridSpace{N}, ast::AST_TYPE, v::AbstractVector, acc::T
) where {N, AST_TYPE, T}
    return _route_terms_contract(ast, acc, _form_leaves(space), v)
end

# The counterpart of `_scatter_term!`, functioning as a barrier.
function _contract_term(
        sp, term::TERM, offset::Int, v::AbstractVector, acc::T
) where {TERM, T}
    Ωsp = mesh(sp)
    lin_indices = LinearIndices(indices(Ωsp))
    bound, mesh_markers = _bind_walk(term, sp)
    for I in indices(Ωsp)
        acc = _contract_point(bound, sp, I, lin_indices, mesh_markers, offset, v, acc)
    end
    return acc
end

# `acc` plus one point's stencil against `v`. A sum with two or more restricted summands
# (`_scatters_apart`) is contracted summand by summand, as `_scatter_linear_point!` scatters
# one, the same products added in the same order (gpena/Bramble.jl#1289).
@inline _contract_point(term, sp, I, lin_indices, mesh_markers, offset::Int,
    v::AbstractVector, acc) = _contract_stencil(
    local_stencil(term, sp, I, mesh_markers, lin_indices[I]), I, lin_indices, offset, v, acc)
@inline function _contract_point(term::OperatorAdd, sp, I, lin_indices, mesh_markers,
        offset::Int, v::AbstractVector, acc)
    _scatters_apart(term) || return _contract_stencil(
        local_stencil(term, sp, I, mesh_markers, lin_indices[I]), I, lin_indices, offset, v, acc)
    return _fold_point_summands(_summands(term), acc) do t, a
        return _contract_point(t, sp, I, lin_indices, mesh_markers, offset, v, a)
    end
end
@inline function _contract_stencil(stencil, I, lin_indices, offset::Int, v::AbstractVector, acc)
    for (off_v, weight) in stencil
        Iv = I + CartesianIndex(off_v)

        if checkbounds(Bool, lin_indices, Iv)
            @inbounds acc += weight * v[lin_indices[Iv] + offset]
        end
    end
    return acc
end

function _route_terms_contract(op::OperatorAdd, acc, leaves, v)
    return _foldl_summands(_summands(op), acc) do term, a
        return _route_terms_contract(term, a, leaves, v)
    end
end

function _route_terms_contract(term::TERM, acc::T, leaves, v) where {TERM, T}
    return fold_routed_leaves(term, leaves, acc) do sp, offset, a
        return _contract_term(sp, term, offset, v, a)
    end
end

# Threaded routing by term: hoists component resolution outside the inner loop.
function _route_terms_parallel!(b::AbstractVector, op::OperatorAdd, leaves, α = true)
    _foldl_summands(_summands(op), nothing) do term, _
        _route_terms_parallel!(b, term, leaves, α)
        return nothing
    end
    return b
end

function _route_terms_parallel!(b::AbstractVector, term::TERM, leaves, α = true) where {TERM}
    _is_point(term) && return _route_point_term!(b, term, leaves, α)
    # Hoisted out of the per-leaf call, as before: the colouring depends on the term's
    # stencil, not on which leaf it lands in.
    strides = _term_colour_strides(term)
    each_routed_leaf(term, leaves) do sp, offset
        return _sweep_parallel!(b, sp, term, indices(mesh(sp)), strides, offset, α)
    end
    return b
end

# A sum's point. With two or more restricted summands (`_scatters_apart`) it goes summand
# by summand in `_summands` order: the same writes to `b`, in the same order, as the sum's
# concatenated stencil (`local_stencil(::OperatorAdd)`), but each summand's stencil
# scattered at its own call. A restricted summand's stencil is `()` or a full tuple by the
# point's marker, and that `Union` is split at its own call, never multiplied by another's:
# concatenated, `Rₕ(:b, D₋ₓ(v))` and `Rₕ(:b, v)` in one sum gave four stencil types, more
# than inference keeps apart, and every point boxed (87744 B on 9x11,
# gpena/Bramble.jl#1289). Any other sum scatters its concatenated stencil in one pass, as
# the generic method in linear_sweeps.jl does, since summand by summand ran 3x slower on
# `innerₕ(f, v) + innerₕ(g, D₋ₓ(v))`. The serial, threaded and Polyester sweeps all reach
# here.
#
# The concatenated stencil is read entry by entry, each at a constant position of the tuple,
# not by a loop. Enzyme's type analysis cannot name the bytes a loop's run-time index reads
# when a restricted summand makes the stencil a `Union` of two layouts, or in 3D for a source
# plus a gradient: reverse mode threw `EnzymeNoTypeError` or aborted (gpena/Bramble.jl#1638).
# The target is `lin_indices[I]` plus the entry's shift, not `lin_indices[Iv]`: from the
# shift LLVM sees that the entry at `-1` leaves `b[I]` alone and keeps that value in a
# register. With `lin_indices[Iv]` a source plus a gradient at 129² took 1.18 times the
# loop's time, with the shift 0.97.
@inline function _scatter_linear_point!(
        b::AbstractVector, sp, term::OperatorAdd, I::CartesianIndex, lin_indices,
        mesh_markers, offset::Int, α = true)
    if !_scatters_apart(term)
        lin = lin_indices[I]
        at = lin + offset
        stencil = local_stencil(term, sp, I, mesh_markers, lin)
        return _fold_point_summands(stencil, nothing) do (off_v, weight), _
            if checkbounds(Bool, lin_indices, I + CartesianIndex(off_v))
                @inbounds b[at + _linear_shift(off_v, size(lin_indices))] += α * weight
            end
            return nothing
        end
    end
    return _fold_point_summands(_summands(term), nothing) do t, _
        return _scatter_linear_point!(b, sp, t, I, lin_indices, mesh_markers, offset, α)
    end
end

# What adding the offset `off` does to a linear index into an array of size `dims`.
@inline _linear_shift(::Tuple{}, ::Tuple{}) = 0
@inline function _linear_shift(off::Tuple, dims::Tuple)
    return first(off) + first(dims) * _linear_shift(Base.tail(off), Base.tail(dims))
end

# `acc = f(t, acc)` for each summand, or stencil entry, `t` of `ts` at one point, left to
# right. Inlined, as `_concat_summand_stencils` (stencil_eval.jl) is, so the per-point body
# is the summands' own, and split past `_INLINED_ENTRIES` the same way, where `Base.tail`
# stops unrolling.
@inline _fold_point_summands(f::F, ::Tuple{}, acc) where {F} = acc
@inline _fold_point_summands(f::F, ts::Tuple, acc) where {F} = _fold_point_summands(
    f, Base.tail(ts), f(first(ts), acc))
@inline function _fold_point_summands(f::F, ts::_LongStencil, acc) where {F}
    head, rest = _split_long_summands(ts)
    return _fold_point_summands(f, rest, _fold_point_summands(f, head, acc))
end

# Function barrier for term scattering. Dirac summands skip the walk and are scattered
# after it, at their points' cells (`_split_point_terms`, stencil_eval.jl, #993).
function _scatter_term!(b::AbstractVector, sp, term::TERM, offset::Int, α = true) where {TERM}
    rest, points = _split_point_terms(term)
    _walk_term!(b, sp, rest, offset, α)
    return _scatter_point_terms!(b, sp, points, offset, α)
end

@inline _walk_term!(b::AbstractVector, sp, ::Nothing, offset::Int, α) = b
function _walk_term!(b::AbstractVector, sp, term::TERM, offset::Int, α) where {TERM}
    Ωsp = mesh(sp)
    lin_indices = LinearIndices(indices(Ωsp))
    bound, mesh_markers = _bind_walk(term, sp)
    # `CartesianIndices` order, with the first axis as a loop of its own. Time against one
    # loop over `indices(Ωsp)` (M4, Julia 1.13.5) is about 0.6 for a source at 129², 0.4 at
    # 33³, 0.93 to 1 for a source plus a gradient, and unchanged in 1D. Two slower cases are
    # accepted, a source plus a `D₋ₓ` term at 129² (1.18) and 3D meshes with 2 or 3 points
    # on the first axis (a source 1.2 to 1.5, a source plus a gradient up to 1.2).
    # `_contract_term` keeps the single loop, since this shape took 1.2 to 1.34 of its time
    # on 2D gradient terms (#1597).
    axs = indices(Ωsp).indices
    for J in CartesianIndices(Base.tail(axs)), i in first(axs)

        _scatter_linear_point!(
            b, sp, bound, CartesianIndex(i, J), lin_indices, mesh_markers, offset, α)
    end
    return b
end

function _assemble_linear_parallel_core!(
        b::AbstractVector, space::CompositeGridSpace{N}, ast::AST_TYPE, α = true
) where {N, AST_TYPE}
    return _route_terms_parallel!(b, ast, _form_leaves(space), α)
end

"""
    assemble!(b::AbstractVector, form::LinearForm; dirichlet = nothing,
              dirichlet_components = nothing) -> AbstractVector

Refill `b` with the assembled `form` and return it with zero allocations (**0 bytes**).
A product with three or more region-restricted summands on its test side is split by `form`
into products of at most two (gpena/Bramble.jl#727); one it leaves whole, as it would split
into more than 16 or its constant scales keep several types, allocates per grid point.

On a test space whose backend lives on a device (a Metal space, say), `b` is filled on the
host and uploaded in one `copyto!`, as system matrices are: that path
allocates a host buffer and host mirrors of the space on every call, so the zero-allocation
guarantee is the host path's alone.

`assemble!` uses the pre-resolved `form.ast` stored directly inside the form.

## Live coefficients
- Grid functions: the stored AST retains references to source `VectorElement` storage. Mutating values in-place (`Rₕ!(uₕ, ...)` or `parent(uₕ) .= ...`) between steps automatically updates the assembled vector without needing to rebuild the form. Nested scales such as `uₕ * (wₕ * v)` stay live too, because each grid function is read at assembly time and never fused into a copy when the form is built.
- Dynamic scalars: plain numbers work directly for constant scalars. To update a scalar dynamically across loop iterations, wrap it in a `Ref(val)` (e.g. `α = Ref(1.0); l = form(Wₕ, v -> α * innerₕ(uₕ, v))`). Mutating `α[] = new_val` evaluates live during assembly with 0 allocations.

# Arguments
- `b`: Vector to refill, with length `ndofs(test_space(form))`; any other length raises a `DimensionMismatch` before anything is written.
- `form`: Linear form to assemble.

# Keywords
- `dirichlet`: Boundary values to impose after assembly, and the labels to impose them on, together -- a `label => f` `Pair`, a `Tuple` of such `Pair`s, or constraints from [`dirichlet_constraints`](@ref) (default: `nothing`; see [`_normalize_dirichlet`](@ref) for every accepted form).
- `dirichlet_components`: Restricts which leaf components of a composite `test_space(form)` the labels bind to (see [`dirichlet_bc!`](@ref); default: `nothing`, targeting all leaves).

Runs serially or across threads following `test_space(form)`'s backend [`execution_policy`](@ref):
[`Serial`](@ref) or [`Parallel`](@ref). [`assemble_parallel!`](@ref) forces threaded execution
regardless of backend policy.

See also [`assemble`](@ref), [`assemble_parallel!`](@ref), and [`evaluate!`](@ref).
"""
function assemble!(
        b::AbstractVector,
        form::LinearForm;
        dirichlet = nothing,
        dirichlet_components = nothing
)
    return _assemble_linear!(b, form, form.ast, dirichlet, dirichlet_components)
end

# The shared core behind `assemble!` and `assemble`: takes `ast` positionally, the public
# entry points passing `form.ast`, the device path its host-sourced copy (`_host_sources`).
# Split on where the test space lives, a type-level choice the compiler folds away: a host
# space sweeps `b` directly, a device one goes through a host buffer (the `DeviceLocality`
# method, below). The length check comes first, before any write and before the device
# path builds its buffer.
@inline function _assemble_linear!(
        b::AbstractVector, form::LinearForm, ast, dirichlet, dirichlet_components
)
    _check_linear_length(b, form.test_space)
    return _assemble_linear!(
        locality(backend(form.test_space)), b, form, ast, dirichlet, dirichlet_components
    )
end

function _assemble_linear!(
        ::HostLocality, b::AbstractVector, form::LinearForm, ast, dirichlet,
        dirichlet_components
)
    dirichlet_labels, dirichlet_conditions = _normalize_dirichlet(dirichlet)
    fill!(b, zero(eltype(b)))
    _assemble_add_linear!(HostLocality(), b, form.test_space, ast)
    apply_dirichlet_conditions!(
        b, form, dirichlet_conditions, dirichlet_labels, dirichlet_components
    )
    return b
end

# --- Device test spaces: host fill, one upload ---------------- #
#
# The sweep reads weights, spacings and source values one grid point at a time, which a
# device-backed space refuses. So a device test space is assembled the way matrices are:
# the whole sweep, Dirichlet values included, runs on a host mirror of the space
# (`host_weights` per leaf) into a host buffer, and `b` receives it in one `copyto!`. Not a
# device scatter kernel, and not scalar writes under `allowscalar`, which would be correct
# and silently slow. The buffer and the mirrors are rebuilt on every call, so unlike the
# host path this one allocates; a mirror is a snapshot, which is also what keeps live
# coefficients live: a `SourceVector` over device storage is copied fresh each time.
function _assemble_linear!(
        ::DeviceLocality, b::AbstractVector, form::LinearForm{D}, ast, dirichlet,
        dirichlet_components
) where {D}
    hspace = _host_mirror_space(form.test_space)
    hast = _host_sources(ast)
    hform = LinearForm{D, typeof(hspace), typeof(hast)}(hspace, hast)
    return _via_host_mirror(b) do hb
        _assemble_linear!(HostLocality(), hb, hform, hast, dirichlet, dirichlet_components)
    end
end

# The sweep writes `b` with `@inbounds`, so a vector of the wrong length would be written out
# of bounds (a short one) or left with a stale tail (a long one). Every linear entry point
# (`assemble!`, `assemble_add!`, `assemble_parallel!`) checks it before writing anything.
@inline function _check_linear_length(b::AbstractVector, space)
    length(b) == ndofs(space) || _throw_linear_length(length(b), ndofs(space))
    return nothing
end

@noinline function _throw_linear_length(actual::Int, expected::Int)
    throw(
        DimensionMismatch(
        "the vector has length $actual, but the form's test space has $expected degrees of freedom",
    ),
    )
end

# The storage a device path downloads from and uploads to. A `VectorElement` passed as `b`
# is unwrapped, since copying through the wrapper indexes the device array one scalar at a
# time; any other vector (a device vector, or a strided view of one) is copied as it is.
# Not `parent` in general: a view's parent is the whole array, not the vector.
@inline _vector_storage(b::AbstractVector) = b
@inline _vector_storage(b::VectorElement) = parent(b)

# Every device-vector path (`assemble!`, `assemble_parallel!`, `assemble_add!`): `f` fills
# the host buffer `hb`, which then goes to `b` in one `copyto!`. `hb` defaults to a fresh
# uninitialised buffer; `assemble_add!` passes a download of `b` so the sum accumulates.
@inline function _via_host_mirror(
        f::F, b::AbstractVector, hb::AbstractVector = Vector{eltype(b)}(undef, length(b))
) where {F}
    f(hb)
    copyto!(_vector_storage(b), hb)
    return b
end

# Leaf by leaf, so a composite mirror keeps the leaf order (and so the offsets) the lowered
# sources were sampled against.
@inline _host_mirror_space(Wₕ::ScalarGridSpace) = host_weights(Wₕ)
@inline _host_mirror_space(Wₕ::CompositeGridSpace) = CompositeGridSpace(
    map(_host_mirror_space, Wₕ.spaces))

# Host copies of the per-point data a linear form's AST carries: `SourceVector` storage (a
# lowered `f(x)` sampled on the device space, or a `VectorElement` source) and a
# `GridFunctionScale`'s coefficient (`u * v`, where `u` is a `VectorElement` whose own type
# says nothing about where its storage lives, so its `parent` decides; the copy is a plain
# `Vector`, which `_grid_function_value` indexes the same way). The walk covers the nodes a
# source reaches through (`_lower_sources`'s own set plus `RegionRestriction`) and every
# `@node_family` node, so a coefficient under `Mₓ(u * v)` or `D₋ₓ(u * v)` is reached too;
# a node outside it is returned as it is, and device data left inside
# one fails loudly at its first scalar read rather than assembling wrong numbers.
@inline _host_sources(op) = op

# A host `VectorElement` stays itself, so a bilinear walk binding it (`stencil_eval.jl`)
# keeps its type and copies nothing; only device storage is copied, to a plain `Vector`.
@inline _host_array(v::VectorElement) = _host_array(locality(typeof(parent(v))), v)
@inline _host_array(::DeviceLocality, v::VectorElement) = Array(parent(v))

function _host_sources(op::SourceVector{D}) where {D}
    vec = _host_array(op.vec)
    return SourceVector{D, typeof(vec)}(vec)
end

function _host_sources(op::GridFunctionScale{D}) where {D}
    gf = _host_array(op.grid_function)
    inner = _host_sources(op.inner_op)
    return GridFunctionScale{D, typeof(gf), typeof(inner)}(gf, inner)
end

function _host_sources(op::OperatorAdd{D}) where {D}
    left = _host_sources(op.left_op)
    right = _host_sources(op.right_op)
    return OperatorAdd{D, typeof(left), typeof(right)}(left, right)
end

function _host_sources(op::LinearProduct{D, W}) where {D, W}
    left = _host_sources(op.left_op)
    right = _host_sources(op.right_op)
    return LinearProduct{D, W}(op.inner, left, right)
end

# The nodes holding one `inner_op` and nothing to copy: `OperatorScale`, `ShiftNode`,
# `RegionRestriction` (its region and zero stencil kept) and the `@node_family` nodes
# (`operators/node_family.jl`), each rebuilt around the walked operand by `_rewrap_inner`.
function _host_sources(op::Union{OperatorScale, ShiftNode, RegionRestriction, TappedNode})
    return _rewrap_inner(op, _host_sources(op.inner_op))
end

"""
    assemble_parallel!(b::AbstractVector, form::LinearForm) -> AbstractVector

Refill `b` with the assembled `form` across threads and return it, regardless of
`test_space(form)`'s backend execution policy. Unlike [`assemble!`](@ref), does not
apply Dirichlet conditions. A stencil reaching neighbours is swept by colour, so the entries
can differ from the serial sweep in the last bits; repeated threaded calls agree exactly.
On a device test space the threaded sweep runs on a host
mirror into a host buffer, uploaded to `b` in one `copyto!`, as in [`assemble!`](@ref).
"""
function assemble_parallel!(b::AbstractVector, form::LinearForm)
    _check_linear_length(b, form.test_space)
    return _assemble_linear_parallel!(
        locality(backend(form.test_space)), b, form.test_space, form.ast)
end

function _assemble_linear_parallel!(::HostLocality, b::AbstractVector, space, ast)
    _validate_term_markers(ast, markers(mesh(space)), "the form's space")

    fill!(b, zero(eltype(b)))
    _assemble_linear_parallel_core!(b, space, ast)

    return b
end

function _assemble_linear_parallel!(::DeviceLocality, b::AbstractVector, space, ast)
    return _via_host_mirror(b) do hb
        _assemble_linear_parallel!(
            HostLocality(), hb, _host_mirror_space(space), _host_sources(ast))
    end
end
