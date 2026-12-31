# common.jl

# ==============================================================================
# 1. Zero-Allocation Spacing & Tuple Utilities
# ==============================================================================

"""
    shift_offset(offset::NTuple{D, Int}, dim::Int, delta::Int) -> NTuple{D, Int}

Shifts a Cartesian offset tuple by `delta` in dimension `dim`.
"""
@inline shift_offset(offset::NTuple{D, Int}, dim::Int, delta::Int) where {D} = ntuple(
    i -> i == dim ?
         offset[i] + delta :
         offset[i], Val(D))

"""
    zero_offset(::Val{D}) -> NTuple{D, Int}

Zero-initialized offset tuple of dimension `D`.
"""
@inline zero_offset(::Val{D}) where {D} = ntuple(x -> 0, Val(D))

# `f` over every entry of a stencil. `ntuple` over `Val(length(s))`, never `map`: over a
# `Tuple` of more than 32 entries `map` collects into a `Vector{Any}` and allocates at every
# grid point. The closure is inlined so each `s[k]` reads at a constant `k`, which keeps a
# stencil whose entries differ in type (`Int` and `Float64` weights) from boxing.
#
# Past `_INLINED_ENTRIES` the unrolled tuple is built out of line, once per stencil type,
# rather than inlined at every caller. Inlined, the compiler's own passes over hundreds of
# unrolled entries at each call site took the first matrix-free product of
# `innerₕ(D̽ᵧD̽ₓD̽ₓu, D̽ᵧD̽ₓD̽ₓv)` (729 entries) on a 9x8 grid from 0.2 s to minutes.
@inline function _each_entry(f::F, s::Tuple) where {F}
    length(s) > _INLINED_ENTRIES && return _each_entry_outlined(f, s)
    return _each_entry_inlined(f, s)
end

@inline function _each_entry_inlined(f::F, s::Tuple) where {F}
    return ntuple(Val(length(s))) do k
        @inline
        return f(s[k])
    end
end

@inline _each_entry_outlined(f::F, s::Tuple) where {F} = _outlined_entries(f, s)

const _INLINED_ENTRIES = 32

# The outlined builders take each tuple of more than `_TYPED_BYTES` in chunks, one argument
# each. Enzyme types an argument's memory only up to its `maxtypeoffset`, 512 bytes, and an
# inlined caller stores a tap's offsets there as constants, which carry no type of their
# own: a stencil of more than 512 B passed whole failed with `EnzymeNoTypeError` in a
# threaded slab's reverse (#1575; 32 entries of 24 B from `D₊ₓ(D₋ₓ(…))` six deep). The
# chunks are spelled out by generated bodies, never splatted: past 32 a splat runs
# generically.
const _TYPED_BYTES = 512

# `t[k]` for every entry of a tuple of type `T`, grouped into tuples of at most
# `_TYPED_BYTES`. An entry that is not a bits type goes alone. `t` goes whole if it fits in
# one chunk, or if it holds more entries than an inline splat makes (`concatenate_stencils`,
# two operands of `_INLINED_ENTRIES`): such a tuple was built out of line, its stores typed
# there.
function _chunk_exprs(t, @nospecialize(T))
    n = fieldcount(T)
    size = maximum(S -> isbitstype(S) ? sizeof(S) : _TYPED_BYTES, fieldtypes(T); init = 1)
    m = max(1, _TYPED_BYTES ÷ size)
    (m >= n || n > 2 * _INLINED_ENTRIES) && return Any[t]
    return Any[Expr(:tuple, (:($t[$k]) for k in i:min(i + m - 1, n))...) for i in 1:m:n]
end

# The entries of `chunks[js]` as expressions, `Ts` the chunks' types.
_entry_exprs(Ts, js) = [:(chunks[$j][$k]) for j in js for k in 1:fieldcount(Ts[j])]

# `f` over every entry of the tuples `ts`, first to last, as one tuple built out of line. Each
# entry is read from its chunk by a literal index. Joining the chunks back into whole tuples
# first copied every entry once more: a warm `assemble!` of `innerₕ(Δₕ(Δₕ(Δₕ(u))), v)` on
# 129x129 took 2.7 times as long (gpena/Bramble.jl#1688).
@generated function _outlined_entries(f::F, ts::Vararg{Tuple, N}) where {F, N}
    chunks = reduce(vcat, [_chunk_exprs(:(ts[$i]), ts[i]) for i in 1:N])
    return Expr(:block, Expr(:meta, :inline), :(_entries_of(f, $(chunks...))))
end

@noinline @generated function _entries_of(f::F, chunks::Vararg{Tuple, M}) where {F, M}
    return Expr(:tuple, (:(@inline f($e)) for e in _entry_exprs(chunks, 1:M))...)
end

# The same over every pair, left-major, `left` being the first `L` chunks.
@generated function _outlined_pairs(f::F, left::Tuple, right::Tuple) where {F}
    ls, rs = _chunk_exprs(:left, left), _chunk_exprs(:right, right)
    return Expr(:block, Expr(:meta, :inline),
        :(_pairs_of(f, $(Val(length(ls))), $(ls...), $(rs...))))
end

@noinline @generated function _pairs_of(f::F, ::Val{L}, chunks::Vararg{Tuple, M}) where {F, L, M}
    ls, rs = _entry_exprs(chunks, 1:L), _entry_exprs(chunks, (L + 1):M)
    return Expr(:tuple, (:(@inline f($l, $r)) for l in ls for r in rs)...)
end

# `f` over each entry of a tuple, returning a tuple. Under `_INLINED_ENTRIES` entries this
# is `map`, which has a method per length. From there on the unrolled tuple is built out
# of line (`_each_entry_outlined`), because Base's `map` collects into a `Vector{Any}` and
# returns an abstract `Tuple` (288 B at 32 summands, 368 B at 40). `_each_entry` at every
# length does not fix it: the call into the linear core of a two-term composite
# semidiscretization then dispatched at run time (80 B per residual), likely because
# inference cuts short an `ntuple` called inside another (a leaf's stencil walk uses one).
@inline function _map_entries(f::F, entries::Tuple) where {F}
    length(entries) < _INLINED_ENTRIES && return map(f, entries)
    return _each_entry_outlined(f, entries)
end

"""
    shift_stencil(inner::Tuple, ::Val{Dim}, delta)

Shifts all coordinates in a stencil tuple by `delta` in dimension `Dim`.

`_each_entry` unrolls and stays type-stable at any stencil length, with zero allocations,
so code generation would buy nothing here.
"""
@inline shift_stencil(inner::Tuple, ::Val{Dim}, ::Val{Delta}) where {Dim, Delta} = _each_entry(
    t -> (
        shift_offset(t[1], Dim, Delta), t[2]), inner)

@inline shift_stencil(inner::Tuple, ::Val{Dim}, delta::Int) where {Dim} = _each_entry(
    t -> (
        shift_offset(t[1], Dim, delta), t[2]), inner)

# `(left..., right...)` unrolls while both operands hold at most `_INLINED_ENTRIES` entries;
# past that it runs generically, so the tuple is built out of line, once per stencil type, as
# `_each_entry` does (#853). The length is picked by dispatch, not by a branch on `length`:
# a restricted summand's stencil is a `Union` (`()` or a full tuple), the method is then
# compiled for the `Union`, and where the caller does not split it the branch stays, its
# out-of-line call widening the result (49536 B against 16992 B on 7x9 for
# `R(:c, D₋ₓ(2.0 * RR(v)))`, gpena/Bramble.jl#889).
const _LongStencil = Tuple{ntuple(_ -> Any, _INLINED_ENTRIES + 1)..., Vararg{Any}}

@inline concatenate_stencils(left::Tuple, right::Tuple) = (left..., right...)
@inline function concatenate_stencils(left::_LongStencil, right::Tuple)
    return _concatenate_outlined(left, right)
end
@inline function concatenate_stencils(left::Tuple, right::_LongStencil)
    return _concatenate_outlined(left, right)
end
@inline function concatenate_stencils(left::_LongStencil, right::_LongStencil)
    return _concatenate_outlined(left, right)
end

@inline _concatenate_outlined(left::Tuple, right::Tuple) = _outlined_entries(identity, left, right)

# Recursion on tuple structure (`_flatten_tuples`, below) rather than `Iterators.flatten`:
# the latter does not stay type-stable for a tuple-of-tuples
# and allocates (752 B for a 2×3 outer product), where this allocates 0.
@inline _flatten_tuples(::Tuple{}) = ()
@inline _flatten_tuples(t::Tuple) = (first(t)..., _flatten_tuples(Base.tail(t))...)

# Every (left, right) pair, left-major: entry `k` pairs `left[i]` with `right[j]`, the order
# `_flatten_tuples` of a nested `map` gave. One flat `ntuple` rather than `_each_entry` per
# left entry: nested, a right operand past 32 entries allocates. Out of line past
# `_INLINED_ENTRIES` pairs, as `_each_entry` is.
@inline function _each_pair(f::F, left::Tuple, right::Tuple) where {F}
    length(left) * length(right) > _INLINED_ENTRIES && return _each_pair_outlined(f, left, right)
    return _each_pair_inlined(f, left, right)
end

# One left entry (a linear product's contracted source) is read as `left[1]`, not by an index
# computed per pair: its weight may be a `Union` (`false` for an empty source stencil), and
# under `--code-coverage` the computed index boxed it on every refill (6048 B on 7x9).
@inline function _each_pair(f::F, left::Tuple{Any}, right::Tuple) where {F}
    l = left[1]
    return _each_entry(r -> f(l, r), right)
end

@inline _each_pair_outlined(f::F, left::Tuple, right::Tuple) where {F} = _outlined_pairs(
    f, left, right)

@inline function _each_pair_inlined(f::F, left::Tuple, right::Tuple) where {F}
    n = length(right)
    return ntuple(Val(length(left) * n)) do k
        @inline
        return f(left[(k - 1) ÷ n + 1], right[(k - 1) % n + 1])
    end
end

@inline function multiply_stencils_bilinear(left::Tuple, right::Tuple, vol::Number)
    _each_pair((l, r) -> (l[1], r[1], l[2] * r[2] * vol), left, right)
end

@inline function multiply_stencils_linear(left::Tuple, right::Tuple, vol::Number)
    _each_pair((l, r) -> (r[1], l[2] * r[2] * vol), left, right)
end

@inline scale_stencil(inner::Tuple, scalar::Number) = _each_entry(
    t -> (Base.front(t)..., t[end] * scalar), inner)
# The sign of `-` (`_MinusOne`, ast.jl) in an operator that never went through `form`, whose
# `_lower_scalars` would have made it the `Int` `-1` it stands for.
@inline scale_stencil(inner::Tuple, ::_MinusOne) = scale_stencil(inner, -1)

"""
    entry_offsets(stencil::Tuple)
    entry_weights(stencil::Tuple)

A stencil's offsets and its coefficients, as two separate containers: `entry_offsets` keeps
each entry's offsets alone (`(off_u, off_v)` for a bilinear entry, `(off_v,)` for a linear
one) and `entry_weights` keeps the coefficients.

Taken apart for `Enzyme`, which cannot type a stencil entry's mixed `Int`/`Float64` tuple
in a function that reads *both* halves of it and is not inlined into the function being
differentiated. All three conditions are needed, measured one at a
time: the same loop written inside the differentiated closure compiles, so does one that
reads only the offsets, and so does one that reads only the weights -- what fails is the
combination, with `EnzymeNoTypeError` inside `_visit_guarded_region!`. Reading the offsets
from a container of `Int`s and the weights from a container of `Float64`s removes it, for a
coefficient scaling the form and for a `VectorElement` coefficient alike, in 1D, 2D and 3D.

The stencil itself is unchanged: `local_stencil` returns what it always did, and the split
happens where the entries are consumed (`_stencil_entries`). That is enough, and the
narrower change: every `local_stencil` method, the stencil algebra above and the tests that
compare stencils against literal tuples all stay as they are. Enzyme differentiates
`local_stencil` and `scale_stencil` themselves correctly at any stencil size measured, up
to 63 machine words -- a failure at a large stencil is really
`_peelable` selecting the guarded walk, not an aggregate Enzyme cannot type.

Both are an `ntuple` over `Val(length(stencil))`, which unrolls at any length, so neither
call allocates whatever the stencil's size. `map` would not do: over a `Tuple` of more than
32 entries Base's `map` collects into a `Vector{Any}` and boxes, and a product of two
nested operands (`innerₕ(D̽ₓ(D₋ₓ(u)), D̽ₓ(D₋ₓ(v)))`) is that long at every grid point.
"""
@inline entry_offsets(stencil::Tuple) = _each_short_entry(Base.front, stencil)

@inline entry_weights(stencil::Tuple) = _each_short_entry(last, stencil)

# `_each_entry` kept inline up to what an inline splat makes, `2 * _INLINED_ENTRIES`: a
# looped product reads both halves of each factor at every point, and out of line each call
# handed the factor over in chunks again (`_outlined_entries`), a copy per call. A warm `assemble!`
# was 45% slower for `innerₕ(Δₕ(Δₕ(u)), v)` (36 entries) on 9x8, and 8% slower for
# `innerₕ(Δₕ(Δₕ(u)), Δₕ(Δₕ(v)))` on 65x65.
@inline function _each_short_entry(f::F, s::Tuple) where {F}
    length(s) > 2 * _INLINED_ENTRIES && return _each_entry_outlined(f, s)
    return _each_entry_inlined(f, s)
end

@doc (@doc entry_offsets) entry_weights

"""
    sum_stencil_values(stencil::Tuple)

The sum of a stencil's coefficients, ignoring its offsets entirely.

Required by `_contracted_left_stencil` (`operators/inner.jl`) for a source-only
subtree's own `local_stencil`. The offsets mean nothing for a value that
contributes no matrix structure, only their total. `false` rather than `0` or `zero(T)` is
the empty-stencil answer, since [`RegionRestriction`](@ref) can legitimately produce `()` for a
point outside its region, and there is no `T` to call `zero` on when there are no entries to
read one from; `false` promotes to whatever numeric type the other entries (or, empty, the
caller's own multiplication) turn out to have. That is exactly `sum(f, itr; init = false)`'s own
behavior, which is what this calls. A `@generated` unrolled fold would buy nothing: `sum`
already gives zero allocations and the same inferred type.
"""
@inline sum_stencil_values(stencil::Tuple) = sum(t -> t[end], stencil; init = false)

# ==============================================================================
# 2. Abstract Syntax Tree (AST) Nodes
# ==============================================================================

"""
    TrialFunction{D, N} <: LazyOp{D}

An AST node representing the symbolic trial function \$u\$ in a bilinear form over a
`D`-dimensional space with `N` components.
"""
struct TrialFunction{D, N} <: LazyOp{D} end

"""
    TestFunction{D, N} <: LazyOp{D}

An AST node representing the symbolic test function \$v\$ in a form over a
`D`-dimensional space with `N` components.
"""
struct TestFunction{D, N} <: LazyOp{D} end

@inline TrialFunction{D}() where {D} = TrialFunction{D, nothing}()
@inline TestFunction{D}() where {D} = TestFunction{D, nothing}()

"""
    IndexedTrialFunction{D, C} <: LazyOp{D}

An AST node representing the symbolic trial function for a specific **component**
of a composite trial space. The type parameter `C::Int` is the leaf scalar space it
belongs to (1-based, depth-first order). Used by a coupled form to route stencil
contributions to the correct block. `IndexedTrialFunction{D}(i)` builds the leaf for
component `i`.
"""
struct IndexedTrialFunction{D, C} <: LazyOp{D} end

"""
    IndexedTestFunction{D, C} <: LazyOp{D}

An AST node representing the symbolic test function for a specific **component**
of a composite test space, component `C::Int` in its type. Used by a coupled form to
route stencil contributions to the correct block. `IndexedTestFunction{D}(i)` builds the
leaf for component `i`.
"""
struct IndexedTestFunction{D, C} <: LazyOp{D} end

# The component sits in the type so that every query about it (which block a term goes
# to, whether a sum mixes components) is answered by dispatch, in any function compiled on
# its own, as Enzyme compiles a callee. A literal `u(1)` is a concrete leaf; a runtime
# index `u(i)` gives a leaf whose type inference cannot name.
# #1229 upstream: EnzymeAD/Enzyme.jl#4188
@inline IndexedTrialFunction{D}(i::Integer) where {D} = IndexedTrialFunction{D, Int(i)}()
@inline IndexedTestFunction{D}(i::Integer) where {D} = IndexedTestFunction{D, Int(i)}()

# The component an indexed leaf names, read from its type.
@inline _component_index(::IndexedTrialFunction{D, C}) where {D, C} = C
@inline _component_index(::IndexedTestFunction{D, C}) where {D, C} = C

"""
    SourceFunction{D,F} <: LazyOp{D}

An AST node representing a source term defined by a continuous function.
"""
struct SourceFunction{D, F} <: LazyOp{D}
    func::F
end

"""
    SourceVector{D,VType} <: LazyOp{D}

An AST node representing a source term defined by a discrete vector of values.

Note the division of labour with `GridFunctionScale`, which also carries values per
grid point. A `SourceFunction` holds a function of position, `f(x)`, evaluated at the
point. A `Function` inside a `GridFunctionScale` is something else entirely: a
zero-argument thunk returning the vector or number to scale by, called as `f()` both
here and in `resolve_ast`. It defers building that vector until the form is resolved.

So `(x -> x[1]) * D₋ₓ(u)` does not do what it reads as: the function wants a point, and
`resolve_ast` throws an `ArgumentError` naming both fixes. A function of position belongs
in a `SourceFunction`, or should be restricted to the grid with `Rₕ` first and passed as
the vector it becomes.
"""
struct SourceVector{D, VType <: AbstractVector} <: LazyOp{D}
    vec::VType
end

"""
    SourceConstant{D, T} <: LazyOp{D}

An AST node representing a source term that is the same number everywhere on the mesh.

`SourceFunction` reaches this value the general way, through `f(point(m, I))`: a real
cost when `f` is `x -> l`, discarding the point it just computed, at every grid point of
every assembly. `SourceConstant` skips `point` entirely; measured behind a function
barrier, assembling a constant source is 1.6–2.6× faster than through `SourceFunction`,
the ratio growing with `ndofs` rather than staying fixed, so this is a per-point saving
rather than one-off overhead. `source_number` is what builds one from a literal `Number`.
"""
struct SourceConstant{D, T} <: LazyOp{D}
    value::T
end

# --- Display ----------------------------------------------------------------------- #

expression(::TrialFunction) = "u"
expression(::TestFunction) = "v"
expression(op::IndexedTrialFunction) = "u($(_component_index(op)))"
expression(op::IndexedTestFunction) = "v($(_component_index(op)))"

# Anonymous closures get compiler-generated names like `#3` -- fall back to the placeholder.
function expression(op::SourceFunction)
    name = string(nameof(op.func))
    return startswith(name, "#") ? "f" : name
end

# No name to recover for a bare vector -- always the placeholder.
expression(op::SourceVector) = "vec"

expression(op::SourceConstant) = _format_scalar(op.value)

"""
    AbsoluteColumn

A stencil entry's trial slot, naming a column of the trial space directly rather than an
offset from the point being evaluated.

Every other node's stencil says "this many points from here, on the mesh being walked", which
is what lets `shift_stencil` compose operators by relabelling. An interpolation cannot say
that: the trial degrees of freedom it reaches live on a different mesh, and which ones
depends on where the point falls (`locate_cell`). So it names them outright, and the bilinear
consumers resolve the two kinds of entry by dispatch.
"""
struct AbsoluteColumn
    col::Int
end

"""
    AbsoluteRow

A stencil entry's test slot, naming a row of the test space directly rather than an offset
from the point being evaluated.

The mirror of [`AbsoluteColumn`](@ref), and it exists for the mirror reason: a test-side
interpolation (`innerₕ(u, πₕ(w))`) determines which rows a point's
contribution scatters into, on a mesh other than the one being walked, so it names them
outright. The walked mesh is then the trial function's -- whichever side stays native is the
side that supplies the quadrature weight and the grid being swept.
"""
struct AbsoluteRow
    row::Int
end

# --- Whether an operator's stencil may be shifted by relabelling its offsets -------- #
#
# Every wrapper that reaches a neighbour (the differences, the averages, Sₓ, the jumps)
# produces the neighbour's contribution by evaluating its inner operator at that neighbour
# (clamped to the mesh) and adding a constant to the offsets (`shift_stencil`). Plain
# relabelling of the stencil evaluated at the point itself is exact only for a bare trial or
# test leaf: any nested stencil operator carries the neighbour's own spacing and boundary
# mask, which the point's stencil does not.
#
# Two kinds of node break that. An interpolation's entries name absolute columns chosen by
# `locate_cell` from the point's own coordinates, and a source's entries carry the function's
# value at the point: for neither does adding one to an offset produce what the neighbour
# holds. Such a node has to be re-evaluated at the shifted point instead, which is what this
# trait selects between. `stencil_shift_trait`'s ladder lives in
# `operators/interpolation_node.jl`, after every node type it has to answer for exists:
# marking a source point-dependent there is also what a source-only subtree's own
# contraction (`_contracted_left_stencil`, `operators/inner.jl`) reads its values through.
#
# A Holy trait rather than a `Bool` predicate on purpose: the choice is made by dispatch on a
# singleton, so neither branch is ever compiled into the other's code path.
abstract type StencilShiftTrait end

"""
    TranslationInvariantStencil <: StencilShiftTrait

The operator's stencil has the same shape at every point, so a neighbour's contribution is
its stencil evaluated at the neighbour with the offsets relabelled ([`shift_stencil`](@ref)).
"""
struct TranslationInvariantStencil <: StencilShiftTrait end

"""
    PointDependentStencil <: StencilShiftTrait

The operator's stencil depends on *where* it is evaluated in a way relabelling cannot
express, so a neighbour's contribution has to be obtained by evaluating the operator again at
the neighbour's own point.
"""
struct PointDependentStencil <: StencilShiftTrait end

# A sum is translation invariant only if both summands are.
@inline _combine_shift_traits(
    ::TranslationInvariantStencil, ::TranslationInvariantStencil
) = TranslationInvariantStencil()
@inline _combine_shift_traits(::StencilShiftTrait, ::StencilShiftTrait) = PointDependentStencil()

@inline stencil_shift_trait(::LazyOp) = TranslationInvariantStencil()

@inline _shift_delta(::Val{Delta}) where {Delta} = Delta
@inline _shift_delta(delta::Int) = delta

# The point `delta` steps away in direction `Dim`, clamped to the mesh.
#
# Clamping is safe at most callers: an operator that reaches outside masks its own
# out-of-range half to a zero coefficient (`mask = I[Dim] == 1 ? 0 : 1` and its twins), so the
# clamped point's entries are multiplied by zero and only ever contribute an explicit zero.
# Evaluating without clamping is what is not safe: `point(m, I)` off the grid is out of
# bounds, where the offsets a translation-invariant shift produces are merely filtered later.
#
# `ShiftNode` is the one caller with no mask of its own (unlike every difference, average and
# jump), so the re-evaluating shift below (`_reevaluated_shift`) zeroes a clamped tap itself:
# relabelling a nested stencil evaluated at the clamped point would otherwise move its
# backward taps back onto the grid (`shift_op(D₋ₓ(u), 1, 1)` kept `-u_n/h` at the last point).
# For the masked callers that zero is one they already multiply in.
# A bare leaf needs no zero: relabelling it moves its one offset off the grid, and the
# assembly's own bounds check drops it. A source has no offset left for that check once a
# `PointDependentStencil` has reduced the shift to a bare value, so `ShiftNode` reads it at
# the clamped point and multiplies by [`_in_grid`](@ref) of the true one (a `Bool`, a strong
# zero, so a non-finite boundary value still gives 0), and zeroes any other point-dependent
# operand (an interpolation, say) with the same check after re-evaluating it there.
@inline function _clamped_shift(
        m, I::CartesianIndex{D}, ::Val{Dim}, delta::Int
) where {D, Dim}
    dims = npoints(m, Tuple)
    j = clamp(I[Dim] + delta, 1, dims[Dim])
    return CartesianIndex(ntuple(d -> d == Dim ? j : I[d], Val(D)))
end

# Whether a mixed difference `A_Dim(B_E(w))` at `I` reads an absent point of a ghost mesh
# (`is_absent`): `I + a e_Dim + b e_E` for a tap `a` of `A` (`ataps`) and `b` of `B`
# (`btaps`), the point the tap `a` re-evaluates `B` at and `B`'s tap `b` reads there. Only a
# physical node is asked: at a 2D corner node (a 3D edge node) the tap to the facet ghost
# reads the padded corner beyond it. Off a ghost mesh or its state there is no absent point
# and the answer is the constant `false`, so a plain mesh compiles the corner branch away.
@inline _reads_absent(m, I::CartesianIndex, ::Val, ataps, ::Val, btaps) = false

@inline function _reads_absent(
        G::_GhostMeshLike{D}, I::CartesianIndex{D}, ::Val{Dim}, ataps::Tuple, ::Val{E}, btaps::Tuple
) where {D, Dim, E}
    I in physical_indices(G) || return false
    as = map(_shift_delta, ataps)
    bs = map(_shift_delta, btaps)
    for a in as, b in bs

        J = CartesianIndex(ntuple(k -> k == Dim ? I[k] + a : (k == E ? I[k] + b : I[k]), Val(D)))
        checkbounds(Bool, indices(G), J) && is_absent(G, J) && return true
    end
    return false
end

"""
    _in_grid(space, I::CartesianIndex) -> Bool

Whether `I` names a real point of `space`'s mesh.

The check [`ShiftNode`](@ref)'s own `local_stencil` makes for a `PointDependentStencil` inner
operator, in place of trusting `_clamped_shift`'s clamp; see the note there for why that
trust does not extend to this one caller. For a source the `Bool` itself scales the stencil
read at the clamped point, so the stencil keeps one length and one type at every point.
"""
@inline _in_grid(space, I::CartesianIndex{D}) where {D} = checkbounds(Bool, LinearIndices(indices(mesh(space))), I)

"""
    shifted_inner_stencil(inner_op, inner, space, I, markers, ::Val{Dim}, delta)

The stencil `inner_op` contributes `delta` points away in direction `Dim`, given `inner`, its
stencil already evaluated at `I`. Called from a [`ShiftNode`](@ref), `inner` is that stencil
only for a trial or test leaf (`TrialFunction`, `TestFunction` or a component `u(i)`,
`v(i)`), and `nothing` for any other operand, whose paths below re-evaluate it at the
shifted point and never read `inner`.

The one place the "shift by relabelling" assumption is made, so the one place a node that
cannot be relabelled has to be handled. The default dispatches on
`stencil_shift_trait`: [`TranslationInvariantStencil`](@ref) evaluates `inner_op` at the
shifted point and relabels its offsets (a trial or test leaf relabels `inner` itself);
[`PointDependentStencil`](@ref) evaluates `inner_op` at the shifted point, relabelling its
offsets only when they are offsets (`_has_relative_offsets`): not for an interpolation's
absolute columns or a source's value.

Five node types override this default outright rather than answering through the trait
alone. Two are below; the others are `RegionRestriction` and `OperatorScale`
(operators/region_restriction.jl) and `TappedNode` (operators/node_family.jl, its method in
assembly/stencil_eval.jl). The trait's two stock branches cannot express what the two below
need. Re-evaluating the whole subtree at the shifted point is exact for a source, which
carries only a value, but wrong for anything that also carries a trial or test column,
since that column has to move by relabelling while whatever multiplies it has to be read
at the new point:

  - `GridFunctionScale` shifts its operand by the operand's own rule (a recursive call to
    this same function), then reads its coefficient at the shifted point and scales by it,
    so `D₋ₓ(cₕ * u)` moves the trial column *and* re-reads `cₕ` at the tap.
  - `OperatorAdd` recurses into each summand and `concatenate_stencils` the two results,
    since a sum can mix a point-dependent summand (one carrying a `GridFunctionScale`) with
    a translation-invariant one, and the generic point-dependent branch would re-evaluate
    the translation-invariant summand at the shifted point too, discarding its trial column.

Every branch -- the two default ones and the overrides -- produces a tuple of the same
static length, since it is the same operator either way, so the callers' `concatenate_stencils`
sees exactly the shape it always did.
"""
@inline function shifted_inner_stencil(
        inner_op, inner, space, I::CartesianIndex{D}, markers, ::Val{Dim}, delta
) where {D, Dim}
    return _shifted_inner_stencil(
        stencil_shift_trait(inner_op), inner_op, inner, space, I, markers, Val(Dim), delta
    )
end

# Re-evaluated at the clamped neighbour, then relabelled by `delta`: the inner stencil's
# weights (spacings, boundary masks) are the neighbour's, its offsets are made relative to
# `I`. Where the clamp bites the neighbour is off the grid and every weight is zeroed, since
# relabelling the stencil evaluated at the clamped point would put a nested operator's other
# taps back on the grid (see `_clamped_shift`).
@inline function _shifted_inner_stencil(
        ::TranslationInvariantStencil,
        inner_op,
        inner,
        space,
        I::CartesianIndex{D},
        markers,
        ::Val{Dim},
        delta
) where {D, Dim}
    _wraps_leaf(inner_op) &&
        return _reevaluated_shift(inner_op, space, I, markers, Val(Dim), _shift_delta(delta))
    return @noinline _reevaluated_shift(
        inner_op, space, I, markers, Val(Dim), _shift_delta(delta)
    )
end

# `delta` enters as an `Int` so every tap of a node shares one compiled instance.
@inline function _reevaluated_shift(
        inner_op, space, I::CartesianIndex{D}, markers, ::Val{Dim}, delta::Int
) where {D, Dim}
    m = mesh(space)
    Ishift = _clamped_shift(m, I, Val(Dim), delta)
    at_shift = local_stencil(inner_op, space, Ishift, markers, LinearIndices(indices(m))[Ishift])
    T = eltype(space)
    on_grid = Ishift[Dim] == I[Dim] + delta ? one(T) : zero(T)
    return scale_stencil(shift_stencil(at_shift, Val(Dim), delta), on_grid)
end

# Whether `op` wraps a trial or test leaf directly, of a scalar space or a component of a
# composite one (`_AnyLeaf`). Such an operand's re-evaluation is
# a handful of flops and is inlined into each tap; anything deeper is called out of line
# instead, since inlining a fresh evaluation per tap makes the generated code (and so the
# first-call compile time) grow like taps^depth. Answered by dispatch on the operand's type
# parameter, so it folds at compile time; the node files add the methods for their own
# wrappers (operators/average.jl).
const _BareLeaf = Union{TrialFunction, TestFunction}
# A trial or test function, of a scalar space or a component of a composite one (`u(i)`):
# what the corner rule (`assembly/stencil_eval.jl`) takes as a mixed difference's operand.
const _AnyLeaf = Union{_BareLeaf, IndexedTrialFunction, IndexedTestFunction}
# Every leaf of the tree: a node with no child, a single entry on the diagonal. The source,
# identity and zero leaves are defined in `ast.jl` and above, so all ten exist by now.
const _LeafNode = Union{_AnyLeaf, SourceFunction, SourceVector, SourceConstant, DiracSource,
    IdentityOperator, ZeroOperator}
@inline _wraps_leaf(::Any) = false
@inline _wraps_leaf(::Union{
    OperatorScale{D, S, <:_AnyLeaf}, GridFunctionScale{D, S, <:_AnyLeaf}}) where {D, S} = true

# A leaf's stencil is the same everywhere, so relabelling it is exact: a component leaf's
# too, `((zero_offset(Val(D)), 1),)` like the scalar one's (#995).
@inline _shifted_inner_stencil(
    ::TranslationInvariantStencil,
    inner_op::_AnyLeaf,
    inner,
    space,
    I::CartesianIndex{D},
    markers,
    ::Val{Dim},
    delta
) where {D, Dim} = shift_stencil(inner, Val(Dim), delta)

# A point-dependent operand is re-evaluated at the neighbour. Whether its offsets are then
# relabelled depends on what its entries name. An interpolation's name absolute columns or
# rows, and a source's carry a value with no column at all, so neither is relabelled. Every
# other operand lands here only because a coefficient somewhere inside it varies
# (`D₋ₓ(c * u)` inherits `GridFunctionScale`'s trait): its entries are offsets from the
# point it was evaluated at, so they move by `delta` exactly as a translation-invariant
# operand's do. Without the relabelling, `D₊ₓ(D₋ₓ(c * u))` put the neighbour's stencil on
# the point's own columns.
@inline function _shifted_inner_stencil(
        ::PointDependentStencil,
        inner_op,
        inner,
        space,
        I::CartesianIndex{D},
        markers,
        ::Val{Dim},
        delta
) where {D, Dim}
    _has_relative_offsets(inner_op) && return @noinline _reevaluated_shift(
        inner_op, space, I, markers, Val(Dim), _shift_delta(delta)
    )
    m = mesh(space)
    Ishift = _clamped_shift(m, I, Val(Dim), _shift_delta(delta))
    return local_stencil(
        inner_op, space, Ishift, markers, LinearIndices(indices(m))[Ishift]
    )
end

# Whether `op`'s stencil entries are offsets from the point it is evaluated at: neither a
# source (a value) nor anything holding an interpolation (absolute columns or rows). Decided
# by type alone, so the branch above folds away. The predicates live in
# `operators/interpolation_node.jl` and `ast/traits.jl`, which see every node type.
@inline _has_relative_offsets(op) = !(_is_source_only(op) || _has_trial_interp(op) || _has_test_interp(op))

"""
    _grid_function_value(grid_function, lin_idx::Int)

The value a [`GridFunctionScale`](@ref) coefficient contributes at linear index `lin_idx`.

`grid_function` is whatever `GridFunctionScale.grid_function` may hold: a zero-argument
`Function` thunk deferred until `resolve_ast` calls it (see [`SourceVector`](@ref)'s
docstring for why a thunk, not a plain vector, is the wire format), a bare `Number` for a
uniform scale, or an array of per-point values. Shared by `local_stencil(::GridFunctionScale,
...)` (`assembly/stencil_eval.jl`), which reads the coefficient at the point being visited, and
the `shifted_inner_stencil` override below, which reads it at the point a tap shifts to --
previously the same three-way branch, written out twice.
"""
@inline function _grid_function_value(grid_function, lin_idx::Int)
    if grid_function isa Function
        val = grid_function()
        return val isa Number ? val : val[lin_idx]
    else
        return grid_function isa Number ? grid_function : grid_function[lin_idx]
    end
end

# `GridFunctionScale` overrides the trait dispatch (see `shifted_inner_stencil`'s docstring):
# its operand shifts by its own rule and the coefficient is read at `Ishift`. `inner` was
# evaluated at `I` and is not used; the operand's own stencil at `I` is read only for a leaf
# (`_shift_operand_stencil`, operators/shift.jl).
@inline function shifted_inner_stencil(
        inner_op::GridFunctionScale, inner, space, I::CartesianIndex{D}, markers, ::Val{Dim}, delta
) where {D, Dim}
    m = mesh(space)
    lins = LinearIndices(indices(m))
    Ishift = _clamped_shift(m, I, Val(Dim), _shift_delta(delta))
    sub = _shift_operand_stencil(inner_op.inner_op, space, I, markers, lins[I])
    shifted = shifted_inner_stencil(inner_op.inner_op, sub, space, I, markers, Val(Dim), delta)
    return scale_stencil(shifted, _grid_function_value(inner_op.grid_function, lins[Ishift]))
end

# A sum is point-dependent once either side is (`_combine_shift_traits`), so each summand is
# shifted by its own rule; see `shifted_inner_stencil`'s docstring.
@inline function shifted_inner_stencil(
        inner_op::OperatorAdd, inner, space, I::CartesianIndex{D}, markers, ::Val{Dim}, delta
) where {D, Dim}
    lin_idx = LinearIndices(indices(mesh(space)))[I]
    left = shifted_inner_stencil(
        inner_op.left_op,
        _shift_operand_stencil(inner_op.left_op, space, I, markers, lin_idx),
        space, I, markers, Val(Dim), delta
    )
    right = shifted_inner_stencil(
        inner_op.right_op,
        _shift_operand_stencil(inner_op.right_op, space, I, markers, lin_idx),
        space, I, markers, Val(Dim), delta
    )
    return concatenate_stencils(left, right)
end

# ==============================================================================
# 3. Form API & Bramble Standard Mapping
# ==============================================================================

# Indexing a node by component (`v(1)`, and distribution through whatever is built on
# top of it) lives in ast/component.jl, included after the operator files because it needs
# every node type in its signatures.

"""
    trial_function(space::AbstractSpaceType) -> TrialFunction{dim(space), leaf_count(space)}

Constructs a `TrialFunction` for the grid `space`.
"""
@inline trial_function(space::AbstractSpaceType) = TrialFunction{dim(space), leaf_count(space)}()

"""
    test_function(space::AbstractSpaceType) -> TestFunction{dim(space), leaf_count(space)}

Constructs a `TestFunction` for the grid `space`.
"""
@inline test_function(space::AbstractSpaceType) = TestFunction{dim(space), leaf_count(space)}()

"""
    source_function(f, ::Val{D}) -> SourceFunction{D, typeof(f)}

Constructs a `SourceFunction` wrapping function `f`.
"""
source_function(f, ::Val{D}) where {D} = SourceFunction{D, typeof(f)}(f)

# --- Eager spatial lowering of source functions ------------- #
#
# `local_stencil(op::SourceFunction, space, I, markers, lin_idx)` calls `op.func(point(mesh(
# space), I))` fresh at every grid point of every assembly -- which is what lets a closure
# capturing a `Ref` or other mutable state stay live across repeated `assemble!` calls, but
# also means Julia treats each syntactically distinct closure as its own type, forcing full
# recompilation of the whole assembly pipeline the first time any new closure is used as a
# source (measured ~11ms per distinct closure).
#
# `_lower_sources(op, space) -> LazyOp` rewrites every `SourceFunction` reachable from `op`
# into a `SourceVector` sampled once, now, against `space` (`Rₕ(space, func)`, `parent(...)`
# of the result) -- so a form built from a brand-new closure pays that cost once, at
# construction, and every later `assemble!`/`assemble` call is a flat array read like any
# other `SourceVector`, regardless of how novel the closure's type is.
#
# So a `SourceFunction` closure reachable through the nodes this pass descends (below) is
# sampled once, at `form`, and never re-invoked. A source that changes afterwards goes
# through `update_coefficients!` and a `VectorElement`
# (`semidiscretize`'s docstring). `VectorElement` and `Ref` coefficients are never wrapped in
# a `SourceFunction` and stay live.
#
# One exception: the interpolant `πₕ(uₕ)`, whose function is a `GridInterpolant`
# (operators/interpolation_node.jl, which holds its method), is left unsampled and read at every
# fill. Its values are `uₕ`'s, which a caller changes in place, and
# only `interpolate_at` at fill time can see `uₕ`'s mesh move and refuse it; its type
# depends on `uₕ`'s element type only, so it costs no recompilation either.
#
# The pass descends `OperatorAdd` here, and `LinearProduct` and every `UnaryWrapper`
# (scales, differences, averages, jumps, shifts) in `assembly/form_lowering.jl` (whose
# `_lower_sources_for_space` routes `LinearProduct`/`OperatorAdd` across a
# `CompositeGridSpace`'s leaves), so `innerₕ(D₋ₓ(sf), v)` samples `sf` under the
# difference. Two wrappers are left unchanged. A `RegionRestriction` keeps its
# `SourceFunction`, called only where its region reaches, on every assembly, since the
# source may be undefined outside the region and `markers!` can move the region after
# `form`. An `InterpolationNode` keeps its operand too (test/form/source_operators.jl,
# "wrapped source: lowered under the node" and "restricted source: unlowered").
@inline _lower_sources(op::LazyOp, space) = op

@inline function _lower_sources(op::SourceFunction{D}, space) where {D}
    vec = parent(Rₕ(space, op.func))
    return SourceVector{D, typeof(vec)}(vec)
end

# The body that rebuilds a sum of type `T`, read at `path`, from one call `f(term, arg)`
# per summand: a pass over a sum compiles one method per sum type, not one per partial sum
# (gpena/Bramble.jl#1098, #975). A summand, or the sum, whose type `kept` answers `true`
# for is left as it is, with no call compiled for it. `_lower_scalars` (simplifier.jl)
# uses it too. Generators run in the world they were defined in, so it comes before both.
function _lowered_sum_expr(f::Symbol, arg::Symbol, @nospecialize(T), path,
        kept = Returns(false))
    body = Expr[]
    result = _lowered_sum_expr!(body, f, arg, T, path, kept)
    return Expr(:block, body..., result)
end

# Each node is read once into a local, from its parent's local: splicing the whole field
# path into every summand's call gave a left-nested sum of n terms about n²/2 `getfield`s
# on types of size up to n, and inference grew as n³ and more (gpena/Bramble.jl#1419).
# `_bound_summands!` (below) reads a sum's nodes the same way for the flat walks.
function _lowered_sum_expr!(body, f::Symbol, arg::Symbol, @nospecialize(T), path, kept)
    kept(T) && return path
    T <: OperatorAdd || return :($f($path, $arg))
    k = length(body)
    l, r, s = Symbol(:left_, k), Symbol(:right_, k), Symbol(:sum_, k)
    push!(body, :($l = $path.left_op), :($r = $path.right_op))
    left = _lowered_sum_expr!(body, f, arg, fieldtype(T, :left_op), l, kept)
    right = _lowered_sum_expr!(body, f, arg, fieldtype(T, :right_op), r, kept)
    push!(body, :($s = OperatorAdd($left, $right)))
    return s
end

# Statements pushed to `body` that read the nodes of a sum of type `T`, reached as `path`,
# into locals, each node once, and `leaves`, the `(local, type)` of each summand left to
# right. A node is entered when `descend(type)` holds.
function _bound_summands!(body, leaves, @nospecialize(T), path, descend)
    descend(T) || return push!(leaves, (path, T))
    k = length(body)
    l, r = Symbol(:left_, k), Symbol(:right_, k)
    push!(body, :($l = $path.left_op), :($r = $path.right_op))
    _bound_summands!(body, leaves, fieldtype(T, :left_op), l, descend)
    return _bound_summands!(body, leaves, fieldtype(T, :right_op), r, descend)
end
_is_concrete_sum(@nospecialize(T)) = isconcretetype(T) && T <: OperatorAdd

# One summand lowered out of line. Inlined, the n summands' sampling made one body that
# escape analysis and LLVM ran over whole: `_lower_sources` and `_lower_term` took 5.4 s
# and 5.1 s of `@snoop_inference` at n = 65 restricted products, 0.24 s and 0.16 s out
# of line (gpena/Bramble.jl#1419).
@noinline _lowered_summand(op, space) = _lower_sources(op, space)

# A sum whose type is not concrete cannot run the generator and takes the recursion, which
# hands back `op` itself when no summand changed. The generated body needs no such check: a
# sum rebuilt from unchanged summands is `===` to `op`.
function _lower_sources(op::OperatorAdd, space)
    if @generated
        return _lowered_sum_expr(:_lowered_summand, :space, op, :op)
    else
        left = _lower_sources(op.left_op, space)
        right = _lower_sources(op.right_op, space)
        return left === op.left_op && right === op.right_op ? op : OperatorAdd(left, right)
    end
end

# `ShiftNode` (operators/shift.jl) and `LinearProduct` (operators/inner_weights.jl) are
# both included after this file, so their `_lower_sources` methods -- naming the type in the
# signature, unlike everything above -- live in assembly/form_lowering.jl instead (bramble-performance
# skill, "include-order rule").
