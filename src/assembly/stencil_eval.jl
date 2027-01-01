# stencil_eval.jl: the three-tap stencil evaluator, the restricted taps of fixed length, the
# Dirac stencils and the AST resolution with its thunk evaluation. The ghost corner and
# facet rules moved to `ghost_stencil_rules.jl`, the symbolic traits and the `OperatorAdd`
# walk to `ast/traits.jl`.

# ==============================================================================
# 1. Zero-Allocation Stencil Evaluators
# ==============================================================================

#=
The three-tap template (gpena/Bramble.jl#70).

Every difference, average and jump node evaluates to the same shape: ordered taps drawn
from {+1, 0, -1}, each the inner operator's stencil either as-is (tap 0) or relabelled to a
neighbour, scaled by a per-node weight and concatenated in order. Eight bodies wrote that
out; a node now declares `_stencil_taps` and `_stencil_weights` in its own file and this is
the only evaluator.

Two properties this has to preserve, both load-bearing:

  - **Taps are a compile-time ordered tuple.** They are `Val`s so `_tap_stencil` can
    dispatch the tap-0 case away from the shifted one -- `shifted_inner_stencil` needs its
    delta as a type. A node declares exactly its own taps and no padding: a zero-weight tap
    added to make shapes uniform would widen `stencil_offsets`, which sizes the sparsity
    pattern and the parallel colouring strides.
  - **Concatenation order is entry-for-entry what it was.** `concatenate_stencils` is
    `(left..., right...)`, so folding right-to-left gives the same flat order the
    hand-written left-nested calls did.

`stencil_offsets` (`ast/stencil_pattern.jl`) now reads the same `_stencil_taps`, so a
node's reach and its stencil cannot disagree.
=#

# One tap. Tap 0 is the inner stencil itself; any other is the inner stencil relabelled to
# that neighbour, which is exactly what `shifted_inner_stencil` decides by trait.
@inline _tap_stencil(op, inner, space, I, markers, ::Val{Dim}, ::Val{0}, w) where {Dim} = scale_stencil(inner, w)

@inline _tap_stencil(
    op, inner, space, I, markers, ::Val{Dim}, ::Val{Delta}, w
) where {Dim, Delta} = scale_stencil(
    shifted_inner_stencil(op.inner_op, inner, space, I, markers, Val(Dim), Val(Delta)),
    w
)

# Recursion rather than a `foldl`, so the tuple length is consumed at compile time and the
# stencil tuple type stays concrete through every step.
@inline _fold_taps(op, inner, space, I, markers, vdim, taps::Tuple{Any}, ws::Tuple{Any}) = _tap_stencil(
    op, inner, space, I, markers, vdim, taps[1], ws[1])

@inline _fold_taps(op, inner, space, I, markers, vdim, taps::Tuple, ws::Tuple) = concatenate_stencils(
    _tap_stencil(op, inner, space, I, markers, vdim, taps[1], ws[1]),
    _fold_taps(op, inner, space, I, markers, vdim, Base.tail(taps), Base.tail(ws))
)

# A node's weights in the type they join with the space's element type. A jump's are
# `Int`s, so over a restriction its tap 0 kept `Int` entries where its shifted tap, zeroed
# in that element type (`shifted_inner_stencil`), had `Float64` ones, and two such jumps
# summed (`jumpₓ(Rₕ(:l, v)) + jumpₓ(Rₕ(:r, v))`) had four stencil types, more than the
# walk splits (27360 B on a 7x9 grid). The conversion is exact; weights of that type are
# left as they are.
@inline _tap_weights(op, space, I) = map(
    w -> convert(promote_type(typeof(w), eltype(space)), w), _stencil_weights(op, space, I))

@inline function local_stencil(
        op::TappedNode{D, Dim}, space, I::CartesianIndex{D}, markers, lin_idx::Int
) where {D, Dim}
    # The corner rule of a ghost mesh (`_needs_onesided`, ghost_stencil_rules.jl); `false`
    # off a ghost mesh.
    _needs_onesided(op, mesh(space), I) &&
        return @noinline _onesided_mixed(op, space, I, markers)
    return _tapped_stencil(op, space, I, markers, lin_idx)
end

@inline function _tapped_stencil(
        op::TappedNode{D, Dim}, space, I::CartesianIndex{D}, markers, lin_idx::Int
) where {D, Dim}
    # A tapped operand over a restriction answers with one length (`_fixed_stencil` below).
    inner = _nests_fixed(op.inner_op) ?
            _fixed_operand(op.inner_op, space, I, markers, lin_idx, Val(Dim),
        _off_tap(_stencil_taps(op))) :
            local_stencil(op.inner_op, space, I, markers, lin_idx)
    return _fold_taps(
        op,
        inner,
        space,
        I,
        markers,
        Val(Dim),
        _stencil_taps(op),
        _tap_weights(op, space, I)
    )
end

# A tap reaching a tapped node over a restriction (`D̽ₓ(D̽ᵧ(restrict_to(:l, v)))`) re-evaluated
# it at the neighbour, where the restriction's own tap 0 answers `()` or a full tuple by the
# neighbour's marker; three such taps concatenate to more stencil shapes than inference
# splits, and every refill boxed (83232 B on 7x9, gpena/Bramble.jl#759). The node is instead
# evaluated at the neighbour with that restriction zeroed outside its region, so the tap has
# one length at every point, and relabelled as the trait path relabels it. The predicate
# reads types only, so the branch folds; a source-only operand keeps the trait path.
#
# A tapped node over a scale of bits values over a sum is fixed as one over the sum is
# (`_fixes_operand`). `Mₓ(D₋ₓ(2.0 * (Rₕ(:l, u) + Rₕ(:r, u))))`, where a paired average
# stays whole, boxed (53136 B on 7x9 against one `D₋ₓ(Rₕ(:l, v))`) while
# `Mₓ(D₋ₓ(Rₕ(:l, u) + Rₕ(:r, u)))` did not. Only another node's operand is fixed so. A
# node directly over such a scale, its taps padded, boxed more where its product boxes
# anyway (`innerₕ(2 * D₊ₓ(2.0 * Rₕ(:l, u) + 3 * Rₕ(:r, u)),
# M₊ᵧ(2.0 * (Rₕ(:l, v) + Rₕ(:r, v))))` 49536 -> 63072 B). A `BigFloat` scale is not fixed,
# as each padded zero is one more product that allocates (`Mₓ(D₋ₓ(g * (Rₕ(:l, u) +
# Rₕ(:r, u))))` with `g` a `BigFloat` grid function 557808 B as it was, 816576 B fixed).
@inline _fixes_restriction(op::RegionRestriction) = !_is_source_only(op)
@inline _fixes_restriction(op::_Scale) = !_is_source_only(op) &&
                                         (_scales_restriction(op) ||
                                          op.inner_op isa TappedNode &&
                                          _fixes_restriction(op.inner_op))
@inline _fixes_restriction(op::TappedNode) = _fixes_operand(op.inner_op)
@inline _fixes_restriction(op::OperatorAdd) = _fixes_restriction(op.left_op) ||
                                              _fixes_restriction(op.right_op)
@inline _fixes_restriction(::Any) = false
@inline _fixes_operand(op) = _fixes_restriction(op)
@inline _fixes_operand(op::_Scale) = _fixes_restriction(op) ||
                                     !_is_source_only(op) &&
                                     op.inner_op isa OperatorAdd &&
                                     _bits_weight(op) &&
                                     _fixes_restriction(op.inner_op)
@inline _bits_weight(op::OperatorScale) = isbits(_scale_value(op, 0))
@inline _bits_weight(op::GridFunctionScale) = _bits_values(op.grid_function)
@inline _bits_values(g::AbstractArray) = isbitstype(eltype(g))
@inline _bits_values(g) = isbits(g)

@inline function shifted_inner_stencil(
        inner_op::TappedNode{D}, inner, space, I::CartesianIndex{D}, markers, ::Val{Dim}, delta
) where {D, Dim}
    _fixes_restriction(inner_op) || return _shifted_inner_stencil(
        stencil_shift_trait(inner_op), inner_op, inner, space, I, markers, Val(Dim), delta)
    # Out of line, as `_reevaluated_shift` is for any operand deeper than a leaf.
    return @noinline _fixed_shift(inner_op, space, I, markers, Val(Dim), _shift_delta(delta))
end

# A leaf makes the generic method's call, but needs a method of its own. A `ShiftNode` takes
# the generic one with `inner = nothing`; when the leaf below it took that one too, its tuple
# made inference widen `inner` to `Any`, and with the `Int` of `_off_tap`
# `D₊ₓ(D₋ₓ(Rₕ(:c, S₋(D₊ₓ(Rₕ(:l, v)), Val(1)))))` boxed 46080 B on 9x8 (#1594).
@inline shifted_inner_stencil(
    leaf::_AnyLeaf, inner, space, I::CartesianIndex{D}, markers, ::Val{Dim}, delta
) where {D, Dim} = _shifted_inner_stencil(
    stencil_shift_trait(leaf), leaf, inner, space, I, markers, Val(Dim), delta)

# `_reevaluated_shift` with the node's stencil at the neighbour of fixed length.
@inline function _fixed_shift(
        op, space, I::CartesianIndex{D}, markers, ::Val{Dim}, delta::Int
) where {D, Dim}
    m = mesh(space)
    Ishift = _clamped_shift(m, I, Val(Dim), delta)
    at = _fixed_stencil(op, space, Ishift, markers, LinearIndices(indices(m))[Ishift])
    T = eltype(space)
    on_grid = Ishift[Dim] == I[Dim] + delta ? one(T) : zero(T)
    return scale_stencil(shift_stencil(at, Val(Dim), delta), on_grid)
end

# `op`'s stencil at `J`, of one length at every point. A tapped node over a restriction, or
# over a chain of scales and restrictions, takes as its tap 0 that chain shifted by zero
# (`_shifted_chain`); outside a region it takes that chain zeroed and relabelled onto one of
# its other taps, entries the point visits anyway, so the pattern gains none
# (`D₋ₓ(D₊ᵧ(Rₕ(:l, v)))` grew 131 -> 176 stored entries zeroed in place). Its other taps are
# fixed by the shift rules already, and any other operand already has one length. A node
# over such a node takes it as its own tap 0 too (`local_stencil` above): left a union of two
# lengths, the product of two sides compiled three long stencils, not one (first assemble of
# `D̽ₓ(D̽ᵧ(Rₕ(:l, D₋ₓ(u))))` on both sides 14.9 s, against 2.4 s with one).
@inline _fixed_stencil(op, space, J, markers, lin::Int) = local_stencil(
    op, space, J, markers, lin)
@inline function _fixed_stencil(
        op::TappedNode{D, Dim}, space, J::CartesianIndex{D}, markers, lin::Int
) where {D, Dim}
    _fixes_restriction(op) || return local_stencil(op, space, J, markers, lin)
    taps = _stencil_taps(op)
    inner = _fixed_operand(op.inner_op, space, J, markers, lin, Val(Dim), _off_tap(taps))
    return _fixed_taps(
        op, inner, space, J, markers, Val(Dim), taps, _tap_weights(op, space, J))
end

# `_fold_taps` for a fixed stencil. A node over a scale of bits values over a sum
# (`_fixes_operand`) shifts the sum by its summands' own rules and scales it, as a scale
# over a restriction is shifted (`shifted_inner_stencil`, region_restriction.jl), where the
# trait path re-evaluated the sum at the neighbour in one of several lengths. Any other
# operand is shifted as `_tap_stencil` shifts it.
@inline _fixed_taps(op, inner, space, I, markers, vdim, taps::Tuple{Any}, ws::Tuple{Any}) = _fixed_tap(
    op, inner, space, I, markers, vdim, taps[1], ws[1])
@inline _fixed_taps(op, inner, space, I, markers, vdim, taps::Tuple, ws::Tuple) = concatenate_stencils(
    _fixed_tap(op, inner, space, I, markers, vdim, taps[1], ws[1]),
    _fixed_taps(op, inner, space, I, markers, vdim, Base.tail(taps), Base.tail(ws)))
@inline _fixed_tap(op, inner, space, I, markers, vdim, ::Val{0}, w) = scale_stencil(inner, w)
@inline _fixed_tap(op, inner, space, I, markers, vdim, delta::Val, w) = scale_stencil(
    _fixed_shift_of(op.inner_op, inner, space, I, markers, vdim, delta), w)
@inline _fixed_shift_of(op, inner, space, I, markers, vdim, delta) = shifted_inner_stencil(
    op, inner, space, I, markers, vdim, delta)
@inline function _fixed_shift_of(op::OperatorScale, inner, space, I, markers, vdim, delta)
    !_fixes_restriction(op) && _fixes_operand(op) ||
        return shifted_inner_stencil(op, inner, space, I, markers, vdim, delta)
    return scale_stencil(
        shifted_inner_stencil(op.inner_op, nothing, space, I, markers, vdim, delta),
        _scale_value(op, 0))
end

# A node over such a node takes its tap 0 the same way (`local_stencil` above), through any
# sum, scale or restriction between them (`D̽ₓ(D̽ᵧ(R) + D₋ₓ(R))`, `D₋ₓ(Rₕ(:c, D₊ᵧ(…)))`):
# a tap 0 left a union made the product of two sides box harder than before (317696 ->
# 463040 B, 106784 -> 146752 B on 7x9) and compile three long stencils, not one.
@inline _nests_fixed(op::TappedNode) = _fixes_restriction(op)
@inline _nests_fixed(op::OperatorAdd) = _nests_fixed(op.left_op) || _nests_fixed(op.right_op)
@inline _nests_fixed(op::Union{RegionRestriction, OperatorScale, GridFunctionScale}) = _nests_fixed(
    op.inner_op) && _fixes_restriction(op)
@inline _nests_fixed(::Any) = false

# A tapped node's tap 0 at `J`, of one length, `off` its first other tap. A restriction (or a
# chain of scales over one) with `J` outside its region answers its own tap at `off` zeroed:
# the entries that tap visits, so the pattern gains none; zeros left in place at `J` stored
# more (`D₋ₓ(D₊ᵧ(Rₕ(:l, v)))` 131 -> 176, `Mₓ(D₊ᵧ(Rₕ(:c, Rₕ(:l, u) + Rₕ(:r, u))))` 189 ->
# 270, a restriction under a sum). Inside, the chain is walked at `J`, a sum or a tapped
# node below it summand by summand; the zero is never multiplied by a scale above it.
@inline _fixed_operand(op, space, J, markers, lin::Int, vdim, off) = local_stencil(
    op, space, J, markers, lin)
@inline _fixed_operand(op::TappedNode, space, J, markers, lin::Int, vdim, off) = _fixed_stencil(
    op, space, J, markers, lin)
@inline function _fixed_operand(op::OperatorAdd, space, J, markers, lin::Int, vdim, off)
    _fixes_restriction(op) || return local_stencil(op, space, J, markers, lin)
    return _concat_operands(_summands(op), space, J, markers, lin, vdim, off)
end
@inline _concat_operands(ts::Tuple{Any}, space, J, markers, lin::Int, vdim, off) = _fixed_operand(
    ts[1], space, J, markers, lin, vdim, off)
@inline _concat_operands(ts::Tuple, space, J, markers, lin::Int, vdim, off) = concatenate_stencils(
    _fixed_operand(ts[1], space, J, markers, lin, vdim, off),
    _concat_operands(Base.tail(ts), space, J, markers, lin, vdim, off))
@inline function _fixed_operand(
        op::Union{RegionRestriction, OperatorScale, GridFunctionScale}, space, J, markers,
        lin::Int, vdim, off
)
    _scales_restriction(op) || return _fixes_operand(op) ?
           scale_stencil(
        _fixed_operand(op.inner_op, space, J, markers, lin, vdim, off), _scale_value(op, lin)) :
           local_stencil(op, space, J, markers, lin)
    _fixes_restriction(op) || return local_stencil(op, space, J, markers, lin)
    _chain_out(op, markers, lin) && return _zero_entries(
        shifted_inner_stencil(op, nothing, space, J, markers, vdim, off))
    return _chain_in(op, space, J, markers, lin, vdim, off)
end

# Whether `lin` lies outside a restriction of the chain of scales and restrictions at `op`.
@inline _chain_out(op::_Scale, markers, lin::Int) = _chain_out(
    op.inner_op, markers, lin)
@inline function _chain_out(op::RegionRestriction, markers, lin::Int)
    _in_region(op, markers, lin) || return true
    return _scales_restriction(op.inner_op) && _chain_out(op.inner_op, markers, lin)
end

# The chain at `J`, every restriction on it holding `J`: scaled at `J`, and below the last
# restriction a sum or a tapped node fixed in turn, anything else shifted by zero there.
@inline _chain_in(op::_Scale, space, J, markers, lin::Int,
    vdim, off) = scale_stencil(
    _chain_in(op.inner_op, space, J, markers, lin, vdim, off), _scale_value(op, lin))
@inline function _chain_in(op::RegionRestriction, space, J, markers, lin::Int, vdim, off)
    inner = op.inner_op
    _scales_restriction(inner) && return _chain_in(inner, space, J, markers, lin, vdim, off)
    inner isa Union{OperatorAdd, TappedNode} && _fixes_restriction(inner) &&
        return _fixed_operand(inner, space, J, markers, lin, vdim, off)
    return shifted_inner_stencil(op, nothing, space, J, markers, vdim, Val(0))
end

# A node's first tap other than 0 (`D₋ₓ`'s is its second): every node with a tap 0 has one.
# It is an `Int`, not the tap's own `Val`: down an alternating chain `Val(1)` and `Val(-1)`
# take turns, which inference takes for a growing type and widens `_fixed_taps` to `Any`
# (six of `D₋ₓ`, `D₊ₓ` over a restriction boxed 2344896 B on 9x8, gpena/Bramble.jl#1594).
@inline _off_tap(taps::Tuple{Val{0}, Any, Vararg}) = _shift_delta(taps[2])
@inline _off_tap(taps::Tuple) = _shift_delta(taps[1])

@inline local_stencil(
    ::TrialFunction{D}, space, I::CartesianIndex{D}, markers, lin_idx::Int
) where {D} = ((zero_offset(Val(D)), 1),)
@inline local_stencil(
    ::TestFunction{D}, space, I::CartesianIndex{D}, markers, lin_idx::Int
) where {D} = ((zero_offset(Val(D)), 1),)
@inline local_stencil(
    ::IndexedTrialFunction{D}, space, I::CartesianIndex{D}, markers, lin_idx::Int
) where {D} = ((zero_offset(Val(D)), 1),)
@inline local_stencil(
    ::IndexedTestFunction{D}, space, I::CartesianIndex{D}, markers, lin_idx::Int
) where {D} = ((zero_offset(Val(D)), 1),)

@inline function local_stencil(
        op::SourceFunction{D}, space, I::CartesianIndex{D}, markers, lin_idx::Int
) where {D}
    m = mesh(space)
    x = point(m, I)
    return ((zero_offset(Val(D)), op.func(x)),)
end

@inline function local_stencil(
        op::SourceVector{D}, space, I::CartesianIndex{D}, markers, lin_idx::Int
) where {D}
    return ((zero_offset(Val(D)), op.vec[lin_idx]),)
end

@inline function local_stencil(
        op::SourceConstant{D}, space, I::CartesianIndex{D}, markers, lin_idx::Int
) where {D}
    return ((zero_offset(Val(D)), op.value),)
end

@inline function _point_strength_val(s)
    if s isa Function
        return s()
    elseif s isa Base.RefValue
        return s[]
    else
        return s
    end
end

# `outside = :extrapolate`, always: a `DiracSource` point is a modelling choice (where the
# source physically sits), not a query that #223's `outside` policy is about, and this
# keeps its behaviour exactly what it was before that policy existed -- #226's own note
# ("out-of-domain handling consistent with whatever #223 settles for interpolate_at") is
# deliberately left for a follow-up, not folded into #223's own scope (its own "Subsystems
# to Update" list never names this file).
@inline function _interp_cell_frac_pt(Ωₕ::AbstractMeshType{1}, pt::NTuple{1}, ::Val{1})
    c, t = _interp_cell_frac(Ωₕ, pt[1], :extrapolate)
    return (CartesianIndex(c), (t,))
end
@inline _interp_cell_frac_pt(Ωₕ::AbstractMeshType{D}, pt::NTuple{D}, ::Val{D}) where {D} = _interp_cell_frac(
    Ωₕ, pt, :extrapolate
)

@inline _is_corner_inbounds(corner::Tuple) = all(c -> 0 <= c <= 1, corner)

# The weight's type is the mesh's element type promoted with the strength's: a Float32
# space's vector stays Float32 (and so uploads to a Metal space), a `Dual` strength still
# promotes, and a Float64 strength on a Float32 space promotes the way any Float64
# coefficient does. The cell search and fraction stay in Float64, the stored points' own
# precision, so the location is not rounded before the weight is; only the finished product
# is converted, which on a Float64 space is the identity.
@inline _dirac_weight_type(Ωₕ, s) = promote_type(eltype(Ωₕ), typeof(s))

@inline function local_stencil(
        op::DiracSource{D, <:NTuple{D, Float64}}, space, I::CartesianIndex{D}, markers, lin_idx::Int
) where {D}
    Ωₕ = mesh(space)
    idx, ts = _interp_cell_frac_pt(Ωₕ, op.points, Val(D))
    corner = Tuple(I - idx)
    strength_val = _point_strength_val(op.strengths)
    T = _dirac_weight_type(Ωₕ, strength_val)
    if _is_corner_inbounds(corner)
        w = _interp_corner_weight(ts, corner, Val(D))
        return ((zero_offset(Val(D)), convert(T, strength_val * w)),)
    else
        return ((zero_offset(Val(D)), zero(T)),)
    end
end

@inline function local_stencil(
        op::DiracSource{D, <:AbstractVector}, space, I::CartesianIndex{D}, markers, lin_idx::Int
) where {D}
    Ωₕ = mesh(space)
    # Each product takes its own strength's type, never the first one's: a strengths vector
    # with an abstract eltype (thunks, mixed `Ref`s, `Real[...]`) may hold a `Dual` or a
    # wider float further along, and `acc` must widen to it rather than truncate it. It
    # widens at every node, not only near that point, so every node answers with the one
    # type the assembled vector is given from every strength (`_folded_eltype`,
    # gpena/Bramble.jl#370); the widening is a conversion, not an addition, so a concrete
    # strengths eltype sees the identity and HEAD's exact values.
    acc = zero(_dirac_weight_type(Ωₕ, _point_strength_val(first(op.strengths))))
    for k in eachindex(op.points)
        pt = op.points[k]
        s = _point_strength_val(op.strengths[k])
        Tₖ = _dirac_weight_type(Ωₕ, s)
        idx, ts = _interp_cell_frac_pt(Ωₕ, pt, Val(D))
        corner = Tuple(I - idx)
        if _is_corner_inbounds(corner)
            w = _interp_corner_weight(ts, corner, Val(D))
            acc += convert(Tₖ, s * w)
        else
            acc = convert(promote_type(typeof(acc), Tₖ), acc)
        end
    end
    return ((zero_offset(Val(D)), acc),)
end

# --- Dirac terms scattered after the walk (gpena/Bramble.jl#993) -------------------- #
#
# Walked, a Dirac term asks every grid point whether one of its K points sits in a cell
# touching it: O(N·K). A summand `⟨δ, v⟩` against the bare test function, under any
# scales, is taken out of the walk instead (`_split_point_terms`) and each point added to
# the 2ᴰ corners of its cell (`_scatter_dirac_point!`), with the weight the walk gives a corner
# it alone touches. A single-term form keeps its bits where no two points share a node.
# Where they do, the walk sums their weights before it scales and adds them, and here each
# is added in turn: rounding may move there, by up to 1 ulp in Float32 or about 4e-16 in
# Float64. Beside other terms only the order of the additions changes.

# Whether a summand of type `T` is a Dirac source against the test function, each under
# any scales, the product under any scales too. Read from the type alone, by the
# generators below.
function _is_point_term(::Type{<:LinearProduct{D, W, L, R}}) where {D, W, L, R}
    return _is_dirac_side(L) && _is_test_side(R)
end
_is_point_term(::Type{T}) where {T <: _Scale} = _is_point_term(fieldtype(T, :inner_op))
_is_point_term(::Type) = false
_is_dirac_side(::Type{<:DiracSource}) = true
_is_dirac_side(::Type{T}) where {T <: _Scale} = _is_dirac_side(fieldtype(T, :inner_op))
_is_dirac_side(::Type) = false
_is_test_side(::Type{<:Union{TestFunction, IndexedTestFunction}}) = true
_is_test_side(::Type{T}) where {T <: _Scale} = _is_test_side(fieldtype(T, :inner_op))
_is_test_side(::Type) = false
@generated _is_point(term) = _is_point_term(term)

# Whether a term of type `T` holds such a summand, under sums and scales, and whether it
# is made of them alone.
function _holds_point_term(@nospecialize(T))
    _is_point_term(T) && return true
    T <: OperatorAdd && return any(f -> _holds_point_term(fieldtype(T, f)), (:left_op, :right_op))
    T <: _Scale && return _holds_point_term(fieldtype(T, :inner_op))
    return false
end
function _all_point_terms(@nospecialize(T))
    _is_point_term(T) && return true
    T <: OperatorAdd && return all(f -> _all_point_terms(fieldtype(T, f)), (:left_op, :right_op))
    T <: _Scale && return _all_point_terms(fieldtype(T, :inner_op))
    return false
end

# `(rest, points)`: the term with its Dirac summands taken out (`nothing` if none is left,
# the term itself if it holds none) and those summands in a tuple, in order. A scale over a
# sum holding one stays a scale over the sum of the rest, and each Dirac summand gets its
# own copy of the scale.
@generated function _split_point_terms(term)
    _holds_point_term(term) || return :((term, ()))
    _is_point_term(term) && return :((nothing, (term,)))
    term <: _Scale && return :(_rescale_split(term, _split_point_terms(term.inner_op)))
    return :(_partition_points(_summands(term)))
end

@inline function _rescale_split(op, (rest, points))
    return (rest === nothing ? nothing : _rewrap_inner(op, rest),
        _each_entry(p -> _rewrap_inner(op, p), points))
end

# The summands `ts` of a sum split: a Dirac summand goes to the points, a summand holding
# one (a scale over a sum) is split in turn, and the rest are summed left to right.
@generated function _partition_points(ts::Tuple)
    rest, points, body = Any[], Any[], Expr[]
    for (i, T) in enumerate(fieldtypes(ts))
        if _is_point_term(T)
            push!(points, :((ts[$i],)))
        elseif _holds_point_term(T)
            r, p = Symbol(:r, i), Symbol(:p, i)
            push!(body, :(($r, $p) = _split_point_terms(ts[$i])))
            _all_point_terms(T) || push!(rest, r)
            push!(points, p)
        else
            push!(rest, :(ts[$i]))
        end
    end
    rest_ex = isempty(rest) ? :nothing : foldl((l, r) -> :(OperatorAdd($l, $r)), rest)
    points_ex = foldl((l, r) -> :(concatenate_stencils($l, $r)), points)
    return Expr(:block, body..., :(($rest_ex, $points_ex)))
end

@inline _point_source(op::LinearProduct) = _point_source(op.left_op)
@inline _point_source(op::_Scale) = _point_source(op.inner_op)
@inline _point_source(op::DiracSource) = op

# The corner weight `w` as `local_stencil` gives the product's one entry: each side's
# scales applied to its own stencil (`w` on the Dirac side, `1` on the test side), the
# sides multiplied with a unit measure (`multiply_stencils_linear`), then the product's
# own scales.
@inline _point_weight(op::LinearProduct, w, lin::Int) = _side_value(op.left_op, w, lin) *
                                                        _side_value(op.right_op, 1, lin) * 1
@inline _point_weight(op::_Scale, w, lin::Int) = _scaled(op, _point_weight(op.inner_op, w, lin), lin)
@inline _side_value(::Union{DiracSource, TestFunction, IndexedTestFunction}, w, ::Int) = w
@inline _side_value(op::_Scale, w, lin::Int) = _scaled(op, _side_value(op.inner_op, w, lin), lin)
@inline _scaled(op, w, lin::Int) = only(scale_stencil(((w,),), _scale_value(op, lin)))[1]

# `f(point, strength)` for each point of a Dirac source, each strength read once.
@inline _each_dirac_point(f::F, op::DiracSource{D, <:NTuple{D, Float64}}) where {F, D} = f(
    op.points, _point_strength_val(op.strengths))
@inline function _each_dirac_point(f::F, op::DiracSource{D, <:AbstractVector}) where {F, D}
    for k in eachindex(op.points)
        f(op.points[k], _point_strength_val(op.strengths[k]))
    end
    return nothing
end

# Each Dirac summand of `ts` added into `b` at the corners of its points' cells. The walk
# it replaces checks `sp`'s weights against its mesh (`_bind_walk`), and so does this.
@inline _scatter_point_terms!(b::AbstractVector, sp, ::Tuple{}, offset::Int, α) = b
@inline function _scatter_point_terms!(b::AbstractVector, sp, ts::Tuple, offset::Int, α)
    weights(sp)
    Ωₕ = mesh(sp)
    lin_indices = LinearIndices(indices(Ωₕ))
    _foldl_summands(ts, nothing) do term, _
        _each_dirac_point(_point_source(term)) do pt, s
            _scatter_dirac_point!(b, Ωₕ, lin_indices, term, pt, s, offset, α)
        end
        return nothing
    end
    return b
end

# One point of strength `s`: each corner of its cell inside the grid, in `CartesianIndices`
# order, gets `s` times the corner's multilinear weight, as `local_stencil` above gives it.
@inline function _scatter_dirac_point!(b::AbstractVector, Ωₕ::AbstractMeshType{D}, lin_indices,
        term, pt, s, offset::Int, α) where {D}
    idx, ts = _interp_cell_frac_pt(Ωₕ, pt, Val(D))
    T = _dirac_weight_type(Ωₕ, s)
    for c in _interp_corners(Val(D))
        I = idx + c
        checkbounds(Bool, lin_indices, I) || continue
        lin = lin_indices[I]
        w = convert(T, s * _interp_corner_weight(ts, Tuple(c), Val(D)))
        @inbounds b[lin + offset] += α * _point_weight(term, w, lin)
    end
    return nothing
end

# Every summand's stencil, concatenated in `_summands` order -- entry for entry what
# pairwise `concatenate_stencils` down the tree gives, walking the flat summand tuple rather
# than the left-deep tree, so no intermediate type carries a whole subtree.
@inline function local_stencil(
        op::OperatorAdd, space, I::CartesianIndex{D}, markers, lin_idx::Int
) where {D}
    return _concat_summand_stencils(_summands(op), space, I, markers, lin_idx)
end

# One call per summand rather than `_flatten_tuples(map(...))` over all of them: a
# `RegionRestriction` summand's stencil is `()` or a full tuple depending on the point's
# marker, so its inferred type is a `Union`, and a `map` collecting it beside the other
# summands' stencils builds a tuple with a non-concrete element, boxed at every grid point
# (6720 B on a 7x9 grid for `innerₕ(u, v) + innerₕ(u, restrict_to(:boundary, v))`, growing
# with the grid). Passed straight to `concatenate_stencils` instead, the `Union` is split
# at that call and each branch builds a concrete tuple. The split has a limit: the stencil
# has one shape per combination of restricted summands' markers, and past two restricted
# summands in one sum the compiler stops splitting. `form`, bilinear and linear alike,
# therefore splits a product with more than two into products of at most two
# (`_split_restricted_products`, ast/restricted_split.jl), each walked apart, and both
# paths assemble with 0 B. A product left whole, as it would split into more than 16 or
# its constant scales keep several types, still boxes per point (gpena/Bramble.jl#727).
#
# Past `_INLINED_ENTRIES` summands `Base.tail` splats generically and boxes a summand at
# every point (1648944 B per warm call for 40 products on 9x11, #853). A tuple that long is
# split at `_INLINED_ENTRIES` out of line (`_split_long_summands`) and each part recursed on,
# order kept; each summand's `Union` is still split at its own `concatenate_stencils` call.
@inline _concat_summand_stencils(::Tuple{}, space, I, markers, lin_idx::Int) = ()
@inline function _concat_summand_stencils(ts::Tuple, space, I, markers, lin_idx::Int)
    head = local_stencil(first(ts), space, I, markers, lin_idx)
    return concatenate_stencils(head, _concat_summand_stencils(Base.tail(ts), space, I, markers, lin_idx))
end
@inline function _concat_summand_stencils(ts::_LongStencil, space, I, markers, lin_idx::Int)
    head, rest = _split_long_summands(ts)
    return concatenate_stencils(_concat_summand_stencils(head, space, I, markers, lin_idx),
        _concat_summand_stencils(rest, space, I, markers, lin_idx))
end

@noinline _split_long_summands(ts::Tuple) = (ntuple(k -> ts[k], Val(_INLINED_ENTRIES)),
    ntuple(k -> ts[k + _INLINED_ENTRIES], Val(length(ts) - _INLINED_ENTRIES)))

@inline local_stencil(
    op::IdentityOperator{D}, space, I::CartesianIndex{D}, markers, lin_idx::Int
) where {D} = ((zero_offset(Val(D)), 1),)
# No entries at all, the same "contributes nothing here" `RegionRestriction` answers with.
# A one-entry `((offset, 0),)` is a linear-form entry only: a bilinear walk reads each entry
# as `(off_u, off_v, weight)`, and a form whose whole AST simplified to zero (`0 * a`, or a
# runtime `k = 0`) crashed destructuring it with a `BoundsError`.
@inline local_stencil(
    op::ZeroOperator{D}, space, I::CartesianIndex{D}, markers, lin_idx::Int
) where {D} = ()

# ==============================================================================
# 2. AST Resolution & Thunk Eval
# ==============================================================================

# Each child is resolved once and its value reused for the type parameter. Calling
# `resolve_ast` again inside `typeof(...)` doubles the work per level, `2^depth` calls on a
# left-deep sum: free without coverage, where the compiler removes the duplicate, but under
# `--code-coverage` a 27-term sum's `form` did not finish within 10 GB.
function resolve_ast(op::OperatorAdd{D}) where {D}
    left = resolve_ast(op.left_op)
    right = resolve_ast(op.right_op)
    return OperatorAdd{D, typeof(left), typeof(right)}(left, right)
end
function resolve_ast(op::OperatorScale{D}) where {D}
    inner = resolve_ast(op.inner_op)
    return OperatorScale{D, typeof(op.scalar), typeof(inner)}(op.scalar, inner)
end

function resolve_ast(op::GridFunctionScale{D, VType}) where {D, VType}
    inner = resolve_ast(op.inner_op)
    return GridFunctionScale{D, VType, typeof(inner)}(op.grid_function, inner)
end

# A function times a term is read as a zero-argument thunk (`SourceVector`'s docstring), so
# `f * innerₕ(1.0, v)` with `f(x)` a function of position would fail in the call below with
# a `MethodError` naming no cause. Checked here, once per form, never per point.
function resolve_ast(op::GridFunctionScale{D, <:Function}) where {D}
    applicable(op.grid_function) || _throw_not_a_thunk()
    vec = op.grid_function()
    inner = resolve_ast(op.inner_op)
    return GridFunctionScale{D, typeof(vec), typeof(inner)}(vec, inner)
end

resolve_ast(ops::NTuple{N, Any}) where {N} = map(resolve_ast, ops)

@noinline function _throw_not_a_thunk()
    throw(ArgumentError("a function times a term, `f * op`, is read as a zero-argument " *
                        "thunk returning the values to scale by, and this function has " *
                        "no zero-argument method. For a source that is a function of " *
                        "position write `innerₕ(f, v)`; for a coefficient restrict it to " *
                        "the grid first, `Rₕ(W, f) * op`."))
end

# The two scaling wrappers' half of `_bind_interp_spaces` (operators/interpolation_node.jl),
# beside their `resolve_ast` because they are the same walk. `GridFunctionScale`'s thunk
# form has already been evaluated by `resolve_ast` when binding runs, so one method covers
# both. An `OperatorScale`'s scalar is carried across untouched.
function _bind_interp_spaces(op::OperatorScale{D}, trial_leaf, test_leaf) where {D}
    inner = _bind_interp_spaces(op.inner_op, trial_leaf, test_leaf)
    return OperatorScale{D, typeof(op.scalar), typeof(inner)}(op.scalar, inner)
end

# A coefficient in device storage is read one point at a time by `local_stencil`, which the
# device refuses, so binding swaps it for a host copy (`_host_array`, `utils/device_kernels.jl`
# and, for a `VectorElement`, `assembly/linear.jl`;
# gpena/Bramble.jl#364). Every walk of every fill binds its term afresh (the same sites take
# the walked leaf's `host_weights`), so the copy is new each time and `assemble!` sees a
# coefficient changed on the device since the last call; it is never cached in the form, and
# a device fill allocates it per call. A host coefficient is returned as it is, so the host
# path neither copies nor changes type.
function _bind_interp_spaces(op::GridFunctionScale{D}, trial_leaf, test_leaf) where {D}
    gf = _host_array(op.grid_function)
    inner = _bind_interp_spaces(op.inner_op, trial_leaf, test_leaf)
    return GridFunctionScale{D, typeof(gf), typeof(inner)}(gf, inner)
end
# The catch-all every node above without its own method falls through to: TrialFunction,
# TestFunction, IndexedTrialFunction, IndexedTestFunction, SourceFunction, SourceVector,
# SourceConstant, IdentityOperator, ZeroOperator, and anything else with nothing to resolve.
# gpena/Bramble.jl#62: those nine used to have their own identity methods here, each
# decorative -- this catch-all made every one of them redundant, since a node not listed
# was never an error, only silently unresolved. Left as one line rather than nine.
resolve_ast(op::Any) = op
