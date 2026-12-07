# ghost_stencil_rules.jl: the stencil rules of a ghost mesh: `_GhostSpace`, the corner rule
# of a mixed difference, the facet rule of a composite constrained as a whole, the walk over
# the terms of an operand and the refusal of absent reads. They extend the evaluator of
# `stencil_eval.jl`, which keeps the fixed-length restricted taps.

# --- The corner rule of a ghost mesh ------------------------------------------------- #
#
# A mixed difference `A_d(B_e(w))` (two first differences along different axes, `w` a trial
# or test function under any constant or grid-function scales) at a 2D corner node, or a 3D
# edge node, of a ghost mesh reads the padded corner beyond it. `A`'s tap to the facet ghost
# along `d` re-evaluates `B` there, and `B`'s tap along `e` lands outside along both axes, a
# point that is no node and no ghost (`is_absent`). At such a node the mixed difference is
# the inward one-sided one along both axes, `D_{s_d,d}(D_{s_e,e}(w))` with `s = +1` (`D₊`) at
# a first node and `-1` (`D₋`) at a last, which reads physical nodes only. `A`'s operand may
# be a linear combination of such terms and others. The rule distributes over it
# (`_rule_terms`): each mixed term that reads the corner takes the one-sided difference, and
# every other term `A`'s own taps. Elsewhere `A` reads the ghosts as the closure gives them,
# but across a facet of the facet rule below (a composite constrained as a whole, whose
# relations there read several components). Off a ghost mesh the predicate is a constant
# `false`.
#
# The one-sided stencil keeps the node's own stencil type: entry for entry in the order of
# `A`'s taps and, within each, of the terms, `A`'s taps past the two it uses and `B`'s
# likewise carry a zero weight on `I`'s own offsets, and each weight is converted to the
# type of the entry it replaces (`_like_entries`), so the walk sees one type at every point.
const _FirstDifference{D, Dim} = Union{
    BackwardDifference{D, Dim},
    ForwardDifference{D, Dim},
    CenteredDifference{D, Dim},
    StarDifference{D, Dim},
    CrossWeightedDifference{D, Dim}
}

# The terms of a difference's operand, in the order its stencil concatenates them: sums
# flattened, and a scale over a sum distributed over the summands.
@inline _rule_terms(op::OperatorAdd) = (_rule_terms(op.left_op)..., _rule_terms(op.right_op)...)
@inline _rule_terms(op::_Scale) = map(t -> _rewrap_inner(op, t), _rule_terms(op.inner_op))
@inline _rule_terms(op) = (op,)

# The axis of a term that is a first difference of a scaled trial or test function, under
# any scales; `0` for any other term. Decided by type.
@inline _cross_axis(op::_FirstDifference{D, E}) where {D, E} = _scaled_leaf(op.inner_op) ? E : 0
@inline _cross_axis(op::_Scale) = _cross_axis(op.inner_op)
@inline _cross_axis(::Any) = 0

@inline _scaled_leaf(::_AnyLeaf) = true
@inline _scaled_leaf(op::_Scale) = _scaled_leaf(op.inner_op)
@inline _scaled_leaf(::Any) = false

@inline _under_scales(op::_Scale) = _under_scales(op.inner_op)
@inline _under_scales(op) = op

# Whether a first difference along `Dim` has a mixed term across another axis to rewrite.
@inline _rule_applies(op::_FirstDifference{D, Dim}) where {D, Dim} = _has_relative_offsets(op) &&
                                                                     !_holds_restriction(op) &&
                                                                     any(
                                                                         t -> _cross_axis(t) ∉ (0, Dim), _rule_terms(op.inner_op))

# Whether the term `t` of a difference along `Dim` with taps `ataps` reads an absent point
# at `I` (`_reads_absent`, `ast/common.jl`).
@inline _term_reads_absent(t, G, I, vdim, ataps) = _cross_reads_absent(
    _under_scales(t), Val(_cross_axis(t)), G, I, vdim, ataps)
@inline _cross_reads_absent(B, ::Val{0}, G, I, ::Val, ataps) = false
@inline _cross_reads_absent(B, ::Val{E}, G, I, ::Val{Dim}, ataps) where {E, Dim} = E != Dim &&
                                                                                   _reads_absent(
    G, I, Val(Dim), ataps, Val(E), _stencil_taps(B))

@inline _any_reads_absent(::Tuple{}, G, I, vdim, ataps) = false
@inline _any_reads_absent(ts::Tuple, G, I, vdim, ataps) = _term_reads_absent(
    first(ts), G, I, vdim, ataps) || _any_reads_absent(Base.tail(ts), G, I, vdim, ataps)

@inline _needs_onesided(op, m, I::CartesianIndex) = false

@inline function _needs_onesided(
        op::_FirstDifference{D, Dim}, G::_GhostMeshLike{D}, I::CartesianIndex{D}
) where {D, Dim}
    _rule_applies(op) || return false
    I in physical_indices(G) || return false
    return _any_reads_absent(_rule_terms(op.inner_op), G, I, Val(Dim), _stencil_taps(op))
end

# The one-sided taps of a node of `N` taps along `d` at `I`, step `s`: `D_s` on taps `0` and
# `s`, `(u_{I+s} - u_I) / (x_{I+s} - x_I)`, and a zero weight on tap `0` for the rest.
@inline function _onesided_taps(m, I::CartesianIndex, d::Int, s::Int, ::Val{N}) where {N}
    h = s == 1 ? forward_spacing(m, I, d) : spacing(m, I, d)
    c = s / h
    taps = ntuple(k -> k == 2 ? s : 0, Val(N))
    ws = ntuple(k -> k == 1 ? -c : (k == 2 ? c : zero(c)), Val(N))
    return taps, ws
end

@noinline function _onesided_mixed(
        op::TappedNode{D, Dim}, space, I::CartesianIndex{D}, markers, lin_idx::Int
) where {D, Dim}
    G = mesh(space)
    terms = _rule_terms(op.inner_op)
    taps = _stencil_taps(op)
    hits = map(t -> _term_reads_absent(t, G, I, Val(Dim), taps), terms)
    as, αs = _onesided_taps(G, I, Dim, _inward_step(G, I, Dim), Val(length(taps)))
    at = (space, I, markers, LinearIndices(indices(G)))
    return _rule_fold(op, terms, hits, at, taps, _stencil_weights(op, space, I), as, αs)
end

# `A`'s taps in order, each the concatenation of the terms' contributions to it.
@inline _rule_fold(op, terms, hits, at, taps::Tuple{Any}, ws, as, αs) = _rule_tap(
    op, terms, hits, at, taps[1], ws[1], as[1], αs[1])
@inline _rule_fold(op, terms, hits, at, taps::Tuple, ws, as, αs) = concatenate_stencils(
    _rule_tap(op, terms, hits, at, taps[1], ws[1], as[1], αs[1]),
    _rule_fold(op, terms, hits, at, Base.tail(taps), Base.tail(ws), Base.tail(as),
        Base.tail(αs)))

@inline _rule_tap(op, terms::Tuple{Any}, hits, at, tap, w, a, α) = _term_tap(
    op, terms[1], hits[1], at, tap, w, a, α)
@inline _rule_tap(op, terms::Tuple, hits, at, tap, w, a, α) = concatenate_stencils(
    _term_tap(op, terms[1], hits[1], at, tap, w, a, α),
    _rule_tap(op, Base.tail(terms), Base.tail(hits), at, tap, w, a, α))

# One term's contribution to one tap of `A`: `A`'s own tap over the term (`_tap_stencil`),
# or, for a mixed term that reads the corner, the one-sided tap `a` (weight `α`) over the
# term's one-sided difference, with the entry types of the tap it replaces (whose values,
# read through the corner, are discarded).
@inline function _term_tap(
        op::TappedNode{D, Dim}, t, hit::Bool, at, tap, w, a::Int, α
) where {D, Dim}
    space, I, markers, lins = at
    S = _tap_stencil(_rewrap_inner(op, t), local_stencil(t, space, I, markers, lins[I]),
        space, I, markers, Val(Dim), tap, w)
    (_cross_axis(t) ∈ (0, Dim) || !hit) && return S
    return _like_entries(S, _onesided_term(t, space, I, markers, lins, Val(Dim), a, α))
end

@inline function _onesided_term(
        t, space, I::CartesianIndex{D}, markers, lins, ::Val{Dim}, a::Int, α
) where {D, Dim}
    G = mesh(space)
    B = _under_scales(t)
    E = _cross_axis(t)
    bs, βs = _onesided_taps(G, I, E, _inward_step(G, I, E), Val(length(_stencil_taps(B))))
    P = CartesianIndex(ntuple(k -> k == Dim ? I[k] + a : I[k], Val(D)))
    inner = _onesided_operand(t, space, P, markers, lins, Val(E), bs, βs)
    return scale_stencil(shift_stencil(inner, Val(Dim), a), α)
end

# `B`'s one-sided stencil at `P` (taps `bs`, weights `βs` along `E`), its offsets from `P`,
# with the scales above it read at `P`.
@inline _onesided_operand(op::_Scale, space, P, markers, lins, vE, bs, βs) = scale_stencil(
    _onesided_operand(op.inner_op, space, P, markers, lins, vE, bs, βs),
    _scale_value(op, lins[P]))

@inline _onesided_operand(op::_FirstDifference, space, P, markers, lins, vE, bs, βs) = _onesided_fold(
    op.inner_op, space, P, markers, lins, vE, bs, βs)

@inline _onesided_fold(w, space, P, markers, lins, vE, bs::Tuple{Any}, βs) = _onesided_leaf(
    w, space, P, markers, lins, vE, bs[1], βs[1])
@inline _onesided_fold(w, space, P, markers, lins, vE, bs::Tuple, βs) = concatenate_stencils(
    _onesided_leaf(w, space, P, markers, lins, vE, bs[1], βs[1]),
    _onesided_fold(w, space, P, markers, lins, vE, Base.tail(bs), Base.tail(βs)))

@inline function _onesided_leaf(
        w, space, P::CartesianIndex{D}, markers, lins, ::Val{E}, b::Int, β
) where {D, E}
    J = CartesianIndex(ntuple(i -> i == E ? P[i] + b : P[i], Val(D)))
    return scale_stencil(shift_stencil(local_stencil(w, space, J, markers, lins[J]), Val(E), b), β)
end

# `O`'s offsets with the entry types of `S`, the regular stencil of the same term and tap.
@inline function _like_entries(S::Tuple, O::Tuple)
    length(S) == length(O) || _throw_onesided_length(length(S), length(O))
    return ntuple(k -> (O[k][1], convert(typeof(S[k][2]), O[k][2])), Val(length(S)))
end

@noinline function _throw_onesided_length(n::Int, m::Int)
    throw(
        ArgumentError(
        "the one-sided corner stencil has $m entries where the mixed difference has $n. " *
        "This is a bug in Bramble's corner rule; please report it with the form.",
    ),
    )
end

# --- The facet rule of a composite constrained as a whole ---------------------------- #
#
# On `constrained(C₁ × C₂, relations)` a facet whose relations read several components (a
# traction) closes its ghosts by a relation with a tangential difference: `u_g` of one
# component is the mirror node's value plus the spacing across the facet times the centred
# tangential difference of another. A mixed difference `A_d(B_e(u(j)))` of the form at a
# node of that facet reads those ghosts, so its row carries a centred tangential difference
# of a centred tangential difference, of the opposite sign to the row's own second
# difference along the facet (`-λ ∂ₑₑ` in elasticity). Once the spacing across the facet is
# about 1.5 times the spacing along it, the reduced matrix has eigenvalues of negative real
# part (traction on one facet, uniform cells; #793).
#
# There `form` (ghost_composite.jl) marks the functions of every mixed difference in a
# product's left argument, the side of the matrix columns (`_FacetExtrapolated`,
# `_mark_mixed`): read at a ghost beyond a node of a marked facet, it is the quadratic
# through its values at the three nodes inward along the normal, evaluated at the ghost
# (`_one_sided_weights`, ghost_relation_rows.jl), and elsewhere its own value. The centred
# difference across the facet then reads the derivative of that quadratic at the node,
# second order on the non-uniform spacing, and no ghost of the facet, whichever of `A` and
# `B` crosses it. The second differences and the relations read the closure's ghosts, and
# at a corner node the corner rule above comes first. Every other space, and a composite
# whose relations each read one component, assembles without the rule. A marked function
# has three entries at every point, the last two zero away from a marked ghost, so the
# walk sees one length.

# A marked function is the corner rule's operand as the function is.
@inline _scaled_leaf(op::_FacetExtrapolated) = _scaled_leaf(op.inner_op)

@inline _three_parts(S₁, S₂, S₃, w) = concatenate_stencils(scale_stencil(S₁, w[1]),
    concatenate_stencils(scale_stencil(S₂, w[2]), scale_stencil(S₃, w[3])))

@inline function local_stencil(
        op::_FacetExtrapolated{D}, space, P::CartesianIndex{D}, markers, lin_idx::Int
) where {D}
    d, s = _marked_ghost(op.facets, mesh(space), P)
    iszero(d) || return _extrapolated(op.inner_op, space, P, markers, d, s)
    S = local_stencil(op.inner_op, space, P, markers, lin_idx)
    T = eltype(space)
    return _three_parts(S, S, S, (one(T), zero(T), zero(T)))
end

# The axis `d` and inward step `s` of the marked facet whose ghost `P` is, with three nodes
# inward; `(0, 0)` if it is none (a node, a padded corner point, an unmarked facet's ghost).
@inline function _marked_ghost(
        facets::NTuple{D, NTuple{2, Bool}}, G, P::CartesianIndex{D}) where {D}
    phys = physical_indices(G)
    P in phys && return (0, 0)
    for d in 1:D, t in 1:2

        facets[d][t] || continue
        s = t == 1 ? 1 : -1
        _step(P, d, s) in phys && _step(P, d, 3s) in phys && return (d, s)
    end
    return (0, 0)
end

@inline _step(P::CartesianIndex{D}, d::Int, k::Int) where {D} = CartesianIndex(
    ntuple(a -> a == d ? P[a] + k : P[a], Val(D)))

# The function `w` at the ghost `P` extrapolated from the nodes `P + k s` along `d`, `k` 1
# to 3: their stencils relabelled to offsets from `P` and weighted by the quadratic through
# them evaluated at `P`.
@inline function _extrapolated(
        w, space, P::CartesianIndex{D}, markers, d::Int, s::Int) where {D}
    G = mesh(space)
    T = eltype(space)
    x₁ = _inward_spacing(G, P, d, s)
    x₂ = x₁ + _inward_spacing(G, _step(P, d, s), d, s)
    x₃ = x₂ + _inward_spacing(G, _step(P, d, 2s), d, s)
    c = map(a -> convert(T, a), _one_sided_weights(zero(x₁), x₁, x₂, x₃))
    lins = LinearIndices(indices(G))
    S₁ = _part(w, space, P, markers, lins, d, s)
    S₂ = _part(w, space, P, markers, lins, d, 2s)
    return _three_parts(S₁, S₂, _part(w, space, P, markers, lins, d, 3s), c)
end

@inline _inward_spacing(G, Q, d::Int, s::Int) = s == 1 ? forward_spacing(G, Q, d) :
                                                spacing(G, Q, d)
@inline function _part(w, space, P, markers, lins, d::Int, k::Int)
    Q = _step(P, d, k)
    return _shift_along(local_stencil(w, space, Q, markers, lins[Q]), d, k)
end

@inline _shift_along(S::Tuple, d::Int, k::Int) = _each_entry(
    t -> (shift_offset(t[1], d, k), t[2]), S)

# The facet rule's reads at `J`: the function's at the nodes it extrapolates from.
@inline function _reads_at(
        op::_FacetExtrapolated{D}, space, J::CartesianIndex{D}, facet::Bool) where {D}
    _at_absent(op, space, J) && return true
    d, s = _marked_ghost(op.facets, mesh(space), J)
    iszero(d) && return _reads_at(op.inner_op, space, J, facet)
    return _reads_at(op.inner_op, space, _step(J, d, s), facet) ||
           _reads_at(op.inner_op, space, _step(J, d, 2s), facet) ||
           _reads_at(op.inner_op, space, _step(J, d, 3s), facet)
end

# Its reach: the point, and one to three steps inward across each marked facet.
function stencil_offsets(op::_FacetExtrapolated{D}) where {D}
    inner = stencil_offsets(op.inner_op)
    out = copy(inner)
    for d in 1:D, t in 1:2

        op.facets[d][t] || continue
        for k in 1:3, o in inner

            p = shift_offset(o, d, t == 1 ? k : -k)
            p in out || push!(out, p)
        end
    end
    return sort!(out)
end
# Its margin is the function's: the reads by extrapolation, at a ghost, go inward to nodes,
# and the walk's interior reads no marked ghost without widening (`_face_margins`).
_stencil_margin(op::_FacetExtrapolated) = _stencil_margin(op.inner_op)
expression(op::_FacetExtrapolated) = expression(op.inner_op)

# --- The walk's interior: the term unmarked (#813) ------------------------------------ #
#
# The rule changes a read only at a ghost of a marked facet. The walk keeps its unguarded
# interior `m = _stencil_margin(term)` points in from every face (`_face_margins`). A marked
# function sits only inside a mixed difference (`_mark`), under taps along two axes, and `m`
# counts every tap whatever its axis, so the function reaches at most `m - 1` along any one
# axis: from the interior it reads the first node in from a face, never its ghost layer. So
# no read there reaches a marked ghost, and the walk takes the interior with the term
# unmarked (`_interior_term`): one stencil part where a marked function has three, and no
# `_marked_ghost` test per read. The guarded shell walks the marked term. The recording
# (`_coord_walk!`) and every replay (`_visit_stencil!`, `_SplitTerm`) split alike, so their
# entries agree one for one.

# Whether a term of type `T` holds a marked function where `_unmark` strips it, from the
# type alone (as `_may_restrict`). A field of abstract type answers `false`: that term is
# walked marked everywhere, which reads the same values.
Base.@nospecializeinfer Base.@assume_effects :foldable function _has_marks(
        @nospecialize(T))
    T isa DataType || return false
    T <: _FacetExtrapolated && return true
    T <: UnaryWrapper && return _has_marks(fieldtype(T, :inner_op))
    if T <: Union{BilinearProduct, OperatorAdd}
        return _has_marks(fieldtype(T, :left_op)) || _has_marks(fieldtype(T, :right_op))
    end
    return false
end

# `op` for the walk's interior: unmarked, or `op` itself when it holds no mark.
@inline _interior_term(op) = _has_marks(typeof(op)) ? _unmark(op) : op

_unmark(op) = op
_unmark(op::_FacetExtrapolated) = op.inner_op
_unmark(op::UnaryWrapper) = _rewrap_inner(op, _interior_term(op.inner_op))
# An interpolation reads its operand on another mesh, which this interior does not bound.
_unmark(op::InterpolationNode) = op
function _unmark(op::OperatorAdd{D}) where {D}
    left, right = _interior_term(op.left_op), _interior_term(op.right_op)
    return OperatorAdd{D, typeof(left), typeof(right)}(left, right)
end
function _unmark(op::BilinearProduct{D, W}) where {D, W}
    left, right = _interior_term(op.left_op), _interior_term(op.right_op)
    return BilinearProduct{D, W}(op.inner, left, right)
end

"""
    _face_margins(term, ax::NTuple{D, AbstractUnitRange{Int}}) -> NTuple{D, NTuple{2, Int}}

The walk's guarded margin on each face of the grid with axes `ax`, `(low, high)` per axis:
[`_stencil_margin`](@ref)`(term)` on every face. A marked function of `term` sits only
inside a mixed difference (`_mark`), so it reaches at most `m - 1` along any one axis,
`m = _stencil_margin(term)`, and an interior point `m` in from a marked face reads the first
node in from that face, never its ghost layer: the interior takes the term unmarked
(`_interior_term`) without widening the margin on a marked facet.
"""
function _face_margins(term, ::NTuple{D, AbstractUnitRange{Int}}) where {D}
    m = _stencil_margin(term)
    return ntuple(_ -> (m, m), Val(D))
end

# `op` with the functions of every mixed difference marked for the facet rule on `facets`,
# in the left argument of each product, through sums and wrappers. The left argument's
# stencil gives the matrix columns, the padded values the closure fills, whose ghosts the
# rule reads by extrapolation; the right argument's gives the rows, never marked. Bramble
# places a product's sides by position, not by the leaf type (`u` or `v`). A mixed
# difference is a first difference along one axis of a first difference along another,
# under any sums and scales between them, and the functions of the inner one are marked
# through its own sums and scales (`Dcₓ(Dcᵧ(u(1) + 2.0 * u(2)))` as
# `Dcₓ(Dcᵧ(u(1))) + 2.0 * Dcₓ(Dcᵧ(u(2)))`). `_face_margins` relies on this: under taps
# along two axes a marked function reaches at most `_stencil_margin - 1` along either, so
# the walk's interior reads no marked ghost. Marking the function of a single-axis
# difference (`Dcₓ(u)`) would let it reach the ghost layer from the interior, and
# `_face_margins` must then widen the margin by 1 on every marked facet again.
_mark_mixed(op, facets::NTuple{D, NTuple{2, Bool}}) where {D} = _mark(op, facets)
_mark(op, facets) = op
function _mark(op::OperatorAdd{D}, facets) where {D}
    left, right = _mark(op.left_op, facets), _mark(op.right_op, facets)
    return OperatorAdd{D, typeof(left), typeof(right)}(left, right)
end
function _mark(op::BilinearProduct{D, W}, facets) where {D, W}
    left = _mark(op.left_op, facets)
    return BilinearProduct{D, W}(op.inner, left, op.right_op)
end
_mark(op::UnaryWrapper, facets) = _rewrap_inner(op, _mark(op.inner_op, facets))
function _mark(op::_FirstDifference{D, Dim}, facets) where {D, Dim}
    return _rewrap_inner(op, _mark_operand(op.inner_op, Val(Dim), facets))
end

# The operand of a first difference along `Dim`: through its sums and scales, a first
# difference along another axis has its functions marked; any other term is walked on.
function _mark_operand(op::OperatorAdd{D}, vdim::Val, facets) where {D}
    left = _mark_operand(op.left_op, vdim, facets)
    right = _mark_operand(op.right_op, vdim, facets)
    return OperatorAdd{D, typeof(left), typeof(right)}(left, right)
end
_mark_operand(op::_Scale, vdim::Val, facets) = _rewrap_inner(
    op, _mark_operand(op.inner_op, vdim, facets))
function _mark_operand(op::_FirstDifference{D, E}, ::Val{Dim}, facets) where {D, E, Dim}
    E == Dim && return _mark(op, facets)
    return _rewrap_inner(op, _mark_leaves(op.inner_op, facets))
end
_mark_operand(op, ::Val, facets) = _mark(op, facets)

# The functions of `op` marked through its sums and scales; anything else as it is.
function _mark_leaves(op::OperatorAdd{D}, facets) where {D}
    left, right = _mark_leaves(op.left_op, facets), _mark_leaves(op.right_op, facets)
    return OperatorAdd{D, typeof(left), typeof(right)}(left, right)
end
_mark_leaves(op::_Scale, facets) = _rewrap_inner(op, _mark_leaves(op.inner_op, facets))
_mark_leaves(op::_AnyLeaf, facets) = _FacetExtrapolated(op, facets)
_mark_leaves(op, facets) = op

# --- The refusal: any other read of a point the padded grid lacks -------------------- #
#
# A nesting the corner rule does not cover (an average, jump or shift of a cross difference,
# a difference around a second difference, three levels deep, ...) may still read a point
# the padded grid lacks: an absent one near a 2D corner or 3D edge, or a nested operand's
# taps reaching on from a ghost. Under a facet product that includes a point outside the
# grid, beyond the one ghost layer or across a facet without ghosts, where a stencil reads a
# truncation and not the point.
#
# A product (`innerₕ`, `inner_Γ`, ...) on a ghost space asks, at every node of the boundary
# band where its weight is not zero, whether either operand reads one, and throws an
# `ArgumentError` naming it. A read that a zero weight multiplies (a facet operator's
# component off its facet) or a zero scale multiplies is no read. The walk follows the
# evaluation, the corner rule included, through every tap whose own weight is not zero. A
# volume product's operand truncated at the edge of the padded grid is the plain mesh's
# closure there and stands. Off a ghost space the stock `local_stencil` methods
# (`operators/inner.jl`) are the only ones, so a plain mesh compiles as before.
#
# The same rule holds for `πₕ`'s outside check (#1099): a ghost point lies outside the
# domain, so the default `:error` would throw wherever the walk reads `πₕ` there, even in
# `innerₕ(πₕ(u), v)`, whose weight at every ghost point is zero. At a node where the
# product's weight is zero, its operands are read under `:clamp` in place of `:error`
# (`_quiet_outside`), and the zero weight discards the values. Only near the edge of the
# padded grid, where a read can reach a ghost point, and only for a term holding an
# interpolation, so every other term compiles as before.
const _GhostSpace{D} = ScalarGridSpace{D, <:Any, <:Any, <:_GhostMeshLike}

@inline function local_stencil(
        op::BilinearProduct{D, InnerType}, space::_GhostSpace{D}, I::CartesianIndex{D},
        markers, lin_idx::Int
) where {D, InnerType}
    _check_product_reads(op, space, I, lin_idx)
    p = _zero_weight_interp(op, space, I, lin_idx) ? _quiet_outside(op) : op
    return @invoke local_stencil(p::BilinearProduct{D, InnerType}, space::Any,
        I::CartesianIndex{D}, markers::Any, lin_idx::Int)
end

# Whether `op` holds an interpolation and its weight at `I`, near the padded grid's edge, is
# zero. The first test is on the type, so it folds.
@inline function _zero_weight_interp(
        op::BilinearProduct{D}, space::_GhostSpace{D}, I::CartesianIndex{D}, lin_idx::Int
) where {D}
    _interp_free_type(typeof(op)) && return false
    _near_edge(mesh(space), I, _stencil_margin(op)) || return false
    return iszero(compute_weight(op.inner, space, I, lin_idx))
end

# The absent-read check of a product at one point, which the stencil walk of stencil_eval.jl
# and the factored walk (`_factored_product!`, `bilinear_traversal.jl`) both make before
# reading a factor. Off a ghost space there is nothing to check, and the no-op infers once, not once per
# product type (21 instances of the 3D elasticity's first `assemble`, #855).
Base.@nospecializeinfer @inline _check_product_reads(
    @nospecialize(op), @nospecialize(space), I, lin_idx::Int) = nothing
@inline function _check_product_reads(
        op::BilinearProduct{D}, space::_GhostSpace{D}, I::CartesianIndex{D}, lin_idx::Int
) where {D}
    _near_edge(mesh(space), I, _stencil_margin(op)) && _check_absent_reads(op, space, I, lin_idx)
    return nothing
end

@inline function local_stencil(
        op::LinearProduct{D, InnerType}, space::_GhostSpace{D}, I::CartesianIndex{D},
        markers, lin_idx::Int
) where {D, InnerType}
    _near_edge(mesh(space), I, _stencil_margin(op.right_op)) &&
        _check_absent_reads(op, space, I, lin_idx)
    return @invoke local_stencil(op::LinearProduct{D, InnerType}, space::Any,
        I::CartesianIndex{D}, markers::Any, lin_idx::Int)
end

# Whether `I` lies within `margin` steps of the edge of the padded grid.
@inline function _near_edge(G::_GhostMeshLike{D}, I::CartesianIndex{D}, margin::Int) where {D}
    n = size(indices(G))
    near = false
    for d in 1:D
        near |= (I[d] - 1 <= margin) | (n[d] - I[d] <= margin)
    end
    return near
end

# The facet products, whose operands are meant to read ghosts at the node.
@inline _facet_inner(::AbstractInnerGamma) = true
@inline _facet_inner(::Any) = false

@noinline function _check_absent_reads(
        op::BilinearProduct{D, InnerType}, space, I::CartesianIndex{D}, lin_idx::Int
) where {D, InnerType}
    iszero(compute_weight(op.inner, space, I, lin_idx)) && return false
    facet = _facet_inner(op.inner)
    (_reads_at(op.left_op, space, I, facet) || _reads_at(op.right_op, space, I, facet)) &&
        _throw_absent_read(op, I - CartesianIndex(mesh(space).lo))
    return false
end

@noinline function _check_absent_reads(
        op::LinearProduct{D, InnerType}, space, I::CartesianIndex{D}, lin_idx::Int
) where {D, InnerType}
    # A dirac's weight is not the volume, so its zero test is where it loads: on a ghost
    # mesh `locate_cell` places every point in a physical cell, so only physical nodes.
    if _is_dirac(op.left_op)
        I in physical_indices(mesh(space)) || return false
    else
        iszero(compute_weight(op.inner, space, I, lin_idx)) && return false
    end
    _reads_at(op.right_op, space, I, _facet_inner(op.inner)) &&
        _throw_absent_read(op, I - CartesianIndex(mesh(space).lo))
    return false
end

@noinline function _throw_absent_read(op, I::CartesianIndex)
    throw(
        ArgumentError(
        "on a ghost space, `$(expression(op))` reads, at the physical node $(Tuple(I)), a " *
        "padded point that does not exist: absent (beyond a 2D corner or a 3D edge, no " *
        "node and no ghost), or outside the padded grid (beyond the one ghost layer, or on " *
        "a facet without ghosts). Only a first difference of first differences of `u` " *
        "across two axes, or a sum or scale of them, has a corner rule (the inward " *
        "one-sided difference); write the term with no nesting that reaches past the " *
        "ghosts, give the space ghosts on the facets it reads, or assemble it on a space " *
        "without ghosts.",
    ),
    )
end

# Whether `op`, evaluated at the padded point `J`, reads a point the grid lacks: at an
# absent one any operand of a trial or test function has no value, and under a facet product
# (`facet`) a node whose taps leave the grid reads past it. One method per node,
# as `local_stencil` has, and the taps a loop over their steps: a recursion through one
# shared helper fails inference's recursion limit and dispatched at run time on every
# refill.
@inline _at_absent(op, space, J) = is_absent(mesh(space), J) && _has_relative_offsets(op)

# Whether a step `delta` along `Dim` from `J` leaves the grid where that counts as a read:
# under a facet product only, as a volume product keeps the plain mesh's truncation.
@inline function _leaves_grid(
        space, J::CartesianIndex, ::Val{Dim}, delta::Int, facet::Bool
) where {Dim}
    facet || return false
    return !(1 <= J[Dim] + delta <= size(indices(mesh(space)), Dim))
end

@inline _reads_at(op, space, J::CartesianIndex, facet::Bool) = _at_absent(op, space, J)
@inline _reads_at(op::RegionRestriction, space, J::CartesianIndex, facet::Bool) = _at_absent(
    op, space, J) || _reads_at(op.inner_op, space, J, facet)
# A zero scale is a zero weight: what it multiplies is no read.
@inline _reads_at(op::_Scale, space, J::CartesianIndex, facet::Bool) = _at_absent(
    op, space, J) ||
                                                                       !iszero(_scale_value(op, LinearIndices(indices(mesh(space)))[J])) &&
                                                                       _reads_at(op.inner_op, space, J, facet)
@inline _reads_at(op::OperatorAdd, space, J::CartesianIndex, facet::Bool) = _at_absent(
                                                                                op, space, J) ||
                                                                            _reads_at(op.left_op, space, J, facet) ||
                                                                            _reads_at(
                                                                                op.right_op, space, J, facet)

@inline function _reads_at(
        op::ShiftNode{D, Dim}, space, J::CartesianIndex{D}, facet::Bool
) where {D, Dim}
    _at_absent(op, space, J) && return true
    _leaves_grid(space, J, Val(Dim), op.shift_amount, facet) && return true
    K = CartesianIndex(ntuple(k -> k == Dim ? J[k] + op.shift_amount : J[k], Val(D)))
    return checkbounds(Bool, indices(mesh(space)), K) && _reads_at(op.inner_op, space, K, facet)
end

@inline function _reads_at(
        op::TappedNode{D, Dim}, space, J::CartesianIndex{D}, facet::Bool
) where {D, Dim}
    _at_absent(op, space, J) && return true
    G = mesh(space)
    taps = _stencil_taps(op)
    ds = map(_shift_delta, taps)
    for k in eachindex(ds)
        _leaves_grid(space, J, Val(Dim), ds[k], facet) && return true
    end
    ws = _stencil_weights(op, space, J)
    # The corner rule: a mixed term that reads the corner takes the one-sided difference,
    # which reads physical nodes only; every other term `A`'s own taps.
    rule = _needs_onesided(op, G, J)
    terms = _rule_terms(op.inner_op)
    for k in eachindex(ds)
        iszero(ws[k]) && continue
        K = CartesianIndex(ntuple(i -> i == Dim ? J[i] + ds[k] : J[i], Val(D)))
        checkbounds(Bool, indices(G), K) || continue
        if rule
            _terms_read(terms, space, J, K, Val(Dim), taps, facet) && return true
        else
            _reads_at(op.inner_op, space, K, facet) && return true
        end
    end
    return false
end

# The terms at `K` that the corner rule leaves to `A`'s taps at `J`.
@inline _terms_read(::Tuple{}, space, J, K, vdim, taps, facet) = false
@inline _terms_read(ts::Tuple, space, J, K, vdim, taps, facet) = (
    !_term_reads_absent(first(ts), mesh(space), J, vdim, taps) &&
    _reads_at(first(ts), space, K, facet)) ||
                                                                 _terms_read(
    Base.tail(ts), space, J, K, vdim, taps, facet)
