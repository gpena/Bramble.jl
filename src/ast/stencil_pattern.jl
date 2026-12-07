# stencil_pattern.jl
#
# Grid offsets an operator reaches, read off its AST before assembling it.
#
# Every node here reaches a fixed set of neighbours: a backward difference reads the point
# and the one before it, a cross-weighted difference reads three in a row, an average reads
# two. Those offsets are a property of the tree, not of the grid point: truncation at a
# boundary zeroes the coefficients and keeps the offsets, which is what makes the set well
# defined. So the sparsity pattern of the assembled matrix is known before a single entry
# is computed.
#
# The pattern is used for preallocation. The sparsity pattern of an assembled operator
# matches the stencil's reach, and building the backend matrix with this pattern ensures
# assembly only updates stored values without structural inserts. The offsets inform how
# the backend matrix is preallocated; they do not dictate the concrete matrix type, which
# is configured by `Backend{VT, MT}`.

"""
    stencil_offsets(op) -> Vector{NTuple{D, Int}}

The grid offsets the operator `op` reaches, sorted and without repeats.

Read from the AST rather than from an evaluated stencil, and the two agree: a truncated
point keeps its offsets and zeroes its coefficients, so the set does not vary over the grid.
A [`RegionRestriction`](@ref) is the exception: outside its region it contributes no entry
at all, so the set is the reach wherever it contributes.
The one node whose reach is not fixed by its type is [`ShiftNode`](@ref), which carries its
step as a field; the value is available here because this walks the built tree.

For a `BilinearProduct` this is the row (test-side) reach only, not the full row/column
pattern -- see the note on that method.
"""
function stencil_offsets end

# --- the leaves: a single entry on the diagonal ------------------------------------ #
_origin(::LazyOp{D}) where {D} = [ntuple(_ -> 0, D)]

stencil_offsets(op::_LeafNode) = _origin(op)

# --- combining what a node's child reaches ----------------------------------------- #

# `op` reaches everything its child does, each moved by every step in `steps`.
@inline function _reach(inner::Vector, ::Val{Dim}, steps::Tuple) where {Dim}
    out = eltype(inner)[]
    for s in steps, o in inner

        p = shift_offset(o, Dim, s)
        p in out || push!(out, p)
    end
    return sort!(out)
end

# --- the operators ------------------------------------------------------------------ #

# A difference, an average or a jump reaches exactly its `_stencil_taps`, the same
# declaration its stencil is built from (gpena/Bramble.jl#70), so reach and stencil cannot
# drift. `_reach` sorts and de-duplicates, so tap order does not matter.
function stencil_offsets(op::TappedNode{D, Dim}) where {D, Dim}
    return _reach(
        stencil_offsets(op.inner_op), Val(Dim), map(_shift_delta, _stencil_taps(op))
    )
end

# a shift moves the whole reach and widens nothing
function stencil_offsets(op::ShiftNode{D, Dim}) where {D, Dim}
    return _reach(stencil_offsets(op.inner_op), Val(Dim), (op.shift_amount,))
end

# Scaling changes coefficients, not reach. A restriction empties the stencil outside its
# region and leaves it alone inside, so the reach is its child's wherever the operator
# contributes at all. Listed rather than `UnaryWrapper`, so the tapped, shift,
# interpolation and marked-function methods stay the more specific (gpena/Bramble.jl#930).
function stencil_offsets(op::Union{OperatorScale, GridFunctionScale, RegionRestriction})
    return stencil_offsets(op.inner_op)
end

# The test side's reach. A linear product contracts the left factor away
# (`multiply_stencils_linear` keeps only the right offsets). A bilinear product answers its
# row reach only: its one caller, `_colour_strides` (`assembly/colouring.jl`), needs rows
# alone, because two writes collide only if row and column both coincide. The full pattern
# is `_coord_walk!`'s (`assembly/bilinear_pattern.jl`).
stencil_offsets(op::Union{LinearProduct, BilinearProduct}) = stencil_offsets(op.right_op)

function stencil_offsets(op::OperatorAdd)
    return sort!(union(stencil_offsets(op.left_op), stencil_offsets(op.right_op)))
end

"""
    _stencil_margin(op) -> Int

The largest `|offset|` component anywhere in `op`'s stencil, trial and test sides combined.

Unlike [`stencil_offsets`](@ref), which keeps only the test-side (row) reach at a
`BilinearProduct` because that is all its one caller (`_colour_strides`) needs, this keeps
both. It exists for `visit_bilinear_stencil`'s interior/boundary split
(`assembly/bilinear_traversal.jl`, gpena/Bramble.jl#160), which has to guard every offset an
entry can carry -- trial and test alike, not just the row's -- before it can skip the guard
anywhere.

Answered as a scalar rather than the offset set `stencil_offsets` returns: the traversal
only needs a margin to build a rectangular interior box from, and a scalar costs no
allocation to compute, where reusing `stencil_offsets` (built on `union`-ing `Vector`s)
would mean paying that cost inside `visit_bilinear_stencil` itself on the `ReplaySink` path,
once per `assemble!` call rather than once per form.

A composed reach past magnitude 1 is not a hypothetical this ignores: `D₋ₓ(D₋ₓ(u))` and
`Shift(u, dim, 2)` both carry offsets wider than the one step a single difference or a unit
shift would suggest, which is why this walks the same tree `stencil_offsets` does rather
than assuming every node caps out at 1.

One exception: a marked function (`_FacetExtrapolated`) answers its function's margin, as
its reads by extrapolation go inward from a ghost to the three nodes `_marked_ghost`
requires; the walk's interior reads no marked ghost without widening (`_face_margins`).
"""
_stencil_margin(op::_LeafNode) = 0

# A tapped node's own step is always exactly 1: every `_stencil_taps` entry across every
# difference, average and jump is drawn from `{-1, 0, 1}` (the `_stencil_taps` methods in
# `operators/difference_nodes.jl`, `average.jl` and `jump.jl`), so composing margin here is `+1`
# regardless of which node it is -- the same fact `_reach` relies on to shift the offset
# set by one tap.
_stencil_margin(op::TappedNode) = _stencil_margin(op.inner_op) + 1

# A shift's step is its own field, unlike a tap's, and unbounded: `shift_op` takes any
# integer amount, and `simplify_ast` keeps a shift as built, so this has to read the value
# rather than assume magnitude 1.
_stencil_margin(op::ShiftNode) = _stencil_margin(op.inner_op) + abs(op.shift_amount)

# Scales and restrictions pass their operand's margin through; listed for the same reason
# as their `stencil_offsets` method.
function _stencil_margin(op::Union{OperatorScale, GridFunctionScale, RegionRestriction})
    return _stencil_margin(op.inner_op)
end

# Names an absolute column on another mesh via `locate_cell`, never a grid-relative offset on
# the mesh being walked -- see `stencil_offsets(::InterpolationNode)` in `operators/interpolation_node.jl`.
_stencil_margin(op::InterpolationNode) = 0

# The one place trial and test reach actually differ: `left_op` is what `off_u` (trial/column)
# ranges over, `right_op` what `off_v` (test/row) does (`multiply_stencils_bilinear`,
# `ast/common.jl`), so the margin has to cover whichever side reaches further.
function _stencil_margin(op::BilinearProduct)
    return max(_stencil_margin(op.left_op), _stencil_margin(op.right_op))
end

function _stencil_margin(op::OperatorAdd)
    return max(_stencil_margin(op.left_op), _stencil_margin(op.right_op))
end
