# bilinear.jl: BilinearForm's struct, construction, mesh-compatibility checks shared by
# every downstream assembly path, and the public assemble/assemble!/assemble_parallel!
# dispatch. The shared traversal and its sinks live in `bilinear_traversal.jl`; sparsity
# pattern discovery in `bilinear_pattern.jl`; the serial (record/replay) and threaded
# (band-coloured) execution strategies in `bilinear_execution.jl`.
# Real-coefficient normalisation moved to `ast/scalar_normalise.jl`, the restricted-product
# split (at most two restricted summands per product) to `ast/restricted_split.jl`.

# --- Struct definitions ----------------------------------------------------------- #

"""
    Segment{D}

One term's recorded nzval positions for one block, on a `D`-dimensional structured grid.
A single concrete struct, with `is_diagonal` discriminating the two shapes (gpena/Bramble.jl#240):
`Enzyme`'s strict-aliasing type analysis rejects a `Union` return outright
(`IllegalTypeAnalysisException`), regardless of whether the segment itself is ever the target
of differentiation, so `_try_diagonal_segment` returns a type Enzyme can reason about, never
a two-branch `Union`.

`is_diagonal` selects which shape is populated:
- `false` (flat). `point_ptr`/`positions` cover every entry; `base`/`stride`/`interior` are
  unused placeholders (empty, zero).
- `true` (diagonal, gpena/Bramble.jl#160). `point_ptr`/`positions` cover only the boundary
  shell; `base`/`stride`/`P`/`interior` carry the interior's per-tap stride arithmetic --
  interior entries are `base[k] + stride[k] * n` for the `n`-th point `interior`'s own
  iteration order visits (`n` zero-based), rather than one stored `Int` per entry, so
  `positions` never carries the interior's `O(N * P)` share at all. 1D forms only
  (`_diagonal_replay`), since from 2D up no difference term's interior has a constant stride.

Built by `_try_diagonal_segment` only when every interior point produces the same number of
entries `P` and the same per-tap stride holds across the whole interior -- checked once, not
assumed, because a form summing terms of different margins can make a column's true `nzval`
footprint vary inside what this one term calls its own interior (see [`_stencil_margin`](@ref)).
Any point where the check fails falls back to the flat shape instead, the general case
[`ReplaySink`](@ref) already handles.

Parametrized by `D` alone -- `interior`'s ranges-tuple type is pinned to
`NTuple{D,UnitRange{Int}}` (what `_interior_range` always produces), never left as an
independent free parameter -- so that for one `BilinearForm`'s fixed dimension, `Segment{D}`
is concrete. A `CartesianIndices{D}` alone, or a `Segment` with `D` left to vary, is not
concrete (its ranges type is still a `UnionAll`) and stores boxed: exactly what made an early
version of this allocate 80-400 B on every replay, `@test_allocs`-checked paths included.

`positions_t` is empty except on a segment recorded for a transposed pair
⟨Au, Bv⟩ + ⟨Bu, Av⟩ (`_segments_from_positions`): there it holds, entry for entry, the `nzval`
position of the transposed entry the second term writes, so one walk of ⟨Au, Bv⟩ fills both.
The half a pair's unit does not write (`_PairReplaySink`) leaves `positions` or
`positions_t` empty. A pair segment is always flat.

See also: [`DiagonalReplaySink`](@ref).
"""
struct Segment{D}
    is_diagonal::Bool
    point_ptr::Vector{Int}
    positions::Vector{Int}
    base::Vector{Int}
    stride::Vector{Int}
    P::Int
    interior::CartesianIndices{D, NTuple{D, UnitRange{Int}}}
    positions_t::Vector{Int}
end

# A concrete, zero-length placeholder for `interior` on the flat path, where nothing reads
# it -- still has to be a real `CartesianIndices{D,NTuple{D,UnitRange{Int}}}` value, since
# `Segment{D}` has no field left optional (that is the entire point: one concrete shape,
# not a Union of two).
_empty_interior(::Val{D}) where {D} = CartesianIndices(ntuple(_ -> 1:0, D))

# The flat shape: built at every early return in `_try_diagonal_segment` (bilinear_execution.jl)
# where the interior/boundary split does not hold or is not worth it.
function _flat_segment(::Val{D}, point_ptr::Vector{Int}, positions::Vector{Int}) where {D}
    Segment{D}(false, point_ptr, positions, Int[], Int[], 0, _empty_interior(Val(D)), Int[])
end

# One `BilinearForm`'s nzval-position cache: valid only for the exact matrix object last
# assembled into, one `Segment{D}` per (term, block) the serial assembly walk visits, in
# visitation order. A companion *value*, not a type parameter of `BilinearForm` -- so it can
# be filled in lazily, on the first `assemble!` call, without the form itself needing to be
# mutable or its type to depend on whether a cache exists yet. `D` itself, though, is
# threaded in at construction (matching `BilinearForm`'s own `D`): without it, `segments`'s
# eltype would be the unparametrized (non-concrete) `Segment`, and every push/read would box
# (see [`Segment`](@ref)).
#
# `A_id::UInt` (`objectid(A)`), not `A::SparseMatrixCSC` compared with `===`: the field
# needs to be concrete for the same reason `Segment` does (gpena/Bramble.jl#240 -- one level
# up from the `Segment`/`AnySegment{D}` union that issue originally reported, surviving that
# fix because it sits here rather than in `_try_diagonal_segment`, and only showing up once
# a differentiated closure builds the `BilinearForm` itself, putting the cache on Enzyme's
# active graph). A bare `SparseMatrixCSC` field is already a `UnionAll` (unparametrized in
# `Tv`/`Ti`), and different backends genuinely use different matrix types (`matrix_type`,
# `src/utils/backend.jl`), so pinning the field to one concrete `SparseMatrixCSC{Tv,Ti}`
# would either be wrong for another backend or force threading a matrix-type parameter
# through `BilinearForm` itself. `objectid` needs none of that: identity comparison is all
# the cache ever wanted, `UInt` is concrete regardless of backend, and `UInt(0)` never
# collides with a real object's id under `valid = false`.
#
# `AST` is threaded in for the same reason `D` is, one paragraph up: the field has to be
# concrete or every cache hit loads it as `Any`. Leaving it untyped was measurable --
# `Base.getproperty(cache, :ast)::ANY` in `_assemble_bilinear_core_cached!`'s IR -- but only
# for an AST that *carries data* (a grid-function coefficient, a source array), since a
# singleton AST makes the whole `===` comparison a compile-time constant and the load folds
# away. Data-carrying is exactly the case a differentiated closure builds, so the untyped
# field cost nothing on the forms that did not need it and put boxed, untyped heap data on
# Enzyme's tape for the ones that did.
#
# The parameter costs nothing to supply: `BilinearForm` already carries `AST`, and `form`
# builds the cache where `typeof(ast)` is known. It also sharpens the guard -- an AST of a
# different type folds `cache.ast === ast` to `false` at compile time instead of comparing
# at run time.
#
# `stamp` is the recording's `_pattern_stamp`: `markers!` redraws a mesh's marker stamp, so
# a recording made before it no longer matches and the next fill re-records
# (gpena/Bramble.jl#465). A restricted term's walk reads the markers, so the recorded
# positions depend on them as much as on `A`.
#
# `stored` is `A`'s stored-entry count at the recording (`_pattern_length`): a
# `dirichlet_bc!` that inserts a missing diagonal shifts every later `nzval` position while
# `A` keeps its identity, so a grown count re-records (gpena/Bramble.jl#534).
#
# `m`, `colptr` and `rowval` are a private copy of the recorded `SparseMatrixCSC`'s pattern,
# kept by `assemble` (`_keep_pattern!`, bilinear_pattern.jl) and valid only while
# `has_pattern`: a repeated `assemble` builds its new matrix from them and replays the
# recording into it, since the positions depend only on the pattern.
# A copy, never `A`'s own vectors: the caller owns `A` and may change its pattern. Every
# recording (`_store_recording!`) clears `has_pattern`, as it may be against another pattern.
#
# `scratch` holds one `BitVector` per leaf of the test space: the union of two or more
# Dirichlet labels' masks, rewritten by every `assemble!` that asks for them
# (`_dirichlet_union!`) so the warm call allocates nothing (gpena/Bramble.jl#994). Rebuilt
# each call, never trusted from the last, so a `markers!` needs no invalidation here. It is
# per form, like the rest of the cache: two forms never share one.
#
# The cache is inactive to Enzyme. A form built inside the differentiated function holds a
# fresh one, whose fields are integers and a copy of the form's own AST, used only to
# recognise it again: no value `assemble` reads. Enzyme would give that fresh heap object a
# shadow, so a form of constant coefficients would reach a rule as an argument whose floats
# are constant and whose roots are not, and Enzyme would stop with
# `CallingConventionMismatchError` before any rule ran. Inactive, such a form is a `Const`.
# A coefficient that moves still gives the form a shadow through its AST.
mutable struct _AssemblyCache{D, AST}
    valid::Bool
    A_id::UInt
    ast::AST
    segments::Vector{Segment{D}}
    stamp::UInt64
    stored::Int
    has_pattern::Bool
    m::Int
    colptr::Vector{Int}
    rowval::Vector{Int}
    scratch::Vector{BitVector}
end
EnzymeRules.inactive_type(::Type{<:_AssemblyCache}) = true

# The stored-entry count a recording's positions index into. A `SparseMatrixCSC` can grow
# (`dirichlet_bc!` inserts a missing diagonal); any other matrix keeps `length(A)`, which
# never changes. No `AbstractSparseMatrix` method: the CSR extension never inserts, it
# refuses a missing diagonal instead.
@inline _pattern_length(A::SparseMatrixCSC) = length(nonzeros(A))
@inline _pattern_length(A::AbstractMatrix) = length(A)

# The newest marker stamp among `Wₕ`'s leaf meshes. The stamps come from one global counter,
# so a `markers!` on any leaf mesh makes it strictly larger, never equal to an older value.
@inline _marker_stamp(Wₕ::AbstractSpaceType) = maximum(
    map(((s, _),) -> _marker_stamp(mesh(s)), leaf_spaces_offsets(Wₕ)))

# The stamp a recording over `trial` and `test` is valid for: any `markers!` on either
# side's meshes changes it.
@inline _pattern_stamp(trial, test) = max(_marker_stamp(trial), _marker_stamp(test))

# One shared, never-written empty `segments` vector per dimension, so a fresh form's cache
# costs one allocation -- the mutable struct itself -- rather than two. Sharing is safe
# because nothing ever writes *through* this reference: a cache miss in
# `_assemble_bilinear_core_cached!` (`bilinear_execution.jl`) builds its own vector and
# assigns it, deliberately never `push!`ing into or `empty!`ing whatever `segments` points at.
#
# One constant per `D` rather than one shared `Segment[]`, because the eltype is
# dimension-parametric (gpena/Bramble.jl#161): an unparametrized `Segment` is not concrete,
# and storing into such a vector boxes every element (see [`Segment`](@ref)). Only the
# dimensions this package meshes get a constant; any other `D` falls back to allocating, which
# is what every `D` did before this.
const _NO_SEGMENTS_1 = Segment{1}[]
const _NO_SEGMENTS_2 = Segment{2}[]
const _NO_SEGMENTS_3 = Segment{3}[]

_no_segments(::Val{D}) where {D} = Segment{D}[]
_no_segments(::Val{1}) = _NO_SEGMENTS_1
_no_segments(::Val{2}) = _NO_SEGMENTS_2
_no_segments(::Val{3}) = _NO_SEGMENTS_3

# The pattern a fresh cache holds: shared and never written through, as `_NO_SEGMENTS_1..3`
# are; `_keep_pattern!` assigns its own copies.
const _NO_PATTERN = Int[]

# The Dirichlet scratch of a fresh cache, shared and never written through for the same
# reason: `_dirichlet_scratch` assigns the cache its own vector on first use.
const _NO_SCRATCH = BitVector[]

"""
    _zero_stored!(A::AbstractMatrix) -> AbstractMatrix

Zero every value a refill will touch, before `_assemble_bilinear_cached!` adds each term's
contribution back in.

Part of the matrix-type seam (gpena/Bramble.jl#12): `SparseMatrixCSC` only has to zero
its stored `nzval` entries (the sparsity pattern itself never changes between refills), while
a dense `Matrix` -- the seam's positive control -- has no such distinction and zeros the
whole backing array. A future backend (tridiagonal, banded, ...) implements whichever of the
two shapes its own storage has.
"""
@inline function _zero_stored!(A::SparseMatrixCSC)
    fill!(nonzeros(A), zero(eltype(A)))
    return A
end
@inline function _zero_stored!(A::AbstractMatrix)
    fill!(A, zero(eltype(A)))
    return A
end

# Deliberately policy-blind, and measured rather than assumed. Zeroing is the one serial
# stretch of an otherwise threaded refill, so it looks like the obvious candidate for a
# policy-dispatched sweep: it is 4.3% of `assemble_parallel!` at 1024^2 (0.40 ms of 9.48 ms,
# 5,238,784 stored entries), which by Amdahl's law alone would cap a four-thread speedup at
# 3.55x, close to the 3.47x actually measured. That reasoning is wrong, because the 4.3% is
# not compute. Writing 40 MB of zeros saturates memory bandwidth on one core, so splitting
# the write gains nothing: measured on the reference M2 at 1024^2, `fill!` takes 0.492 ms
# serially, 0.495 ms under `Threads.@threads :static` (0.99x) and 0.633 ms under
# `Polyester.@batch` (0.78x -- per-call overhead with no compute to hide behind). Even a free
# zeroing would take the sweep from 9.84 ms to about 8.5 ms and leave it behind `assemble!`'s
# cached replay at 6.9 ms. Dispatching this on the execution policy would also change a
# `public` seam method (gpena/Bramble.jl#12) that out-of-tree backends implement, for a gain
# that measures as zero. `benchmark/polyester_crossover.jl` carries the surrounding numbers.

# Takes the AST the form was built from, so the cache's own `AST` parameter comes from the
# same expression tree `BilinearForm` stores -- never `nothing`, which would have made the
# parameter a lie on the first cache miss.
function _AssemblyCache{D}(ast::AST) where {D, AST}
    return _AssemblyCache{D, AST}(
        false, UInt(0), ast, _no_segments(Val(D)), UInt64(0), 0, false, 0, _NO_PATTERN,
        _NO_PATTERN, _NO_SCRATCH)
end

"""
    BilinearForm{D, TrialSpace, TestSpace, AST}

Represents a bilinear form defined over a trial space and test space.

# Arguments
- `trial_space::TrialSpace`: Space for the trial function.
- `test_space::TestSpace`: Space for the test function.
- `ast::AST`: Resolved expression tree.

The form resolves its expression tree `ast` once at construction, referencing the underlying
storage of any coefficient grid functions (`VectorElement`). In-place updates via `Rₕ!(cₕ, ...)`
or `parent(cₕ) .= ...` are automatically seen by subsequent assemblies with zero heap allocations.
The expression itself is not kept: downstream routines evaluate the resolved AST directly.

Constant scalar coefficients can be written directly as numbers (e.g. `2.0 * innerₕ(D₋ₓ(u), D₋ₓ(v))`).
`Ref` is only needed if a dynamic scalar coefficient changes across loop iterations:
```julia
using Bramble: D₋ₓ
β = Ref(1.0)
a = form(Wₕ, Wₕ, (u, v) -> innerₕ(β * D₋ₓ(u), D₋ₓ(v)))
# Inside time loop:
β[] = 3.0
assemble!(A, a) # zero allocations, evaluates with β = 3.0
```
"""
struct BilinearForm{D, TrialSpace, TestSpace, AST}
    trial_space::TrialSpace
    test_space::TestSpace
    ast::AST
    cache::_AssemblyCache{D, AST}
end

"""
    trial_space(form::BilinearForm)

Return the trial space of the bilinear form.
"""
trial_space(form::BilinearForm) = form.trial_space

"""
    test_space(form::BilinearForm)

Return the test space of the bilinear form.
"""
test_space(form::BilinearForm) = form.test_space

"""
    (a::BilinearForm)(u, v) -> Number

The form evaluated at a trial function `u` and a test function `v`: `vᴴ A u` for
`A = assemble(a)`, without `A`. One walk of the form's stencil, the one
[`matrix_free_operator`](@ref)'s serial `mul!` makes, adds `conj(v[row]) * weight * u[col]`
for every entry into a single scalar. No Dirichlet rows are applied, as `assemble(a)`
applies none.

`u` and `v` are [`VectorElement`](@ref)s or plain vectors, of lengths `ndofs(trial_space(a))`
and `ndofs(test_space(a))`. The result's type is promoted from the element types of `A`, `u`
and `v`, so a `ForwardDiff.Dual` in either argument comes through.

On a CPU backend the call allocates only the one cell its sum runs in (a
`ContractionSink`'s), whatever the grid size. A product with three or more
region-restricted summands is split by `form` into products of at most two
(gpena/Bramble.jl#727); one it leaves whole, as it would split into more than 16 or its
constant scales keep several types, allocates per point, as in `assemble!`.
Each call has its own cell, so tasks may call one form at once. On a GPU backend the matrix
is assembled and multiplied, as the walk reads its vectors on the host.

# Throws
- `DimensionMismatch`: `u` or `v` has the wrong length.
- `ArgumentError`: `u` or `v` is not indexed from 1 (an offset-axes view, say).

# Examples
```jldoctest
using Bramble, LinearAlgebra
Wₕ = gridspace(mesh(domain(interval(0.0, 1.0)), 11, false))
a = form(Wₕ, Wₕ, (u, v) -> innerₕ(u, v) + inner₊(∇ₕ(u), ∇ₕ(v)))
uₕ = Rₕ(Wₕ, x -> sin(x[1]))
vₕ = Rₕ(Wₕ, x -> x[1] + 1)
a(uₕ, vₕ) ≈ dot(parent(vₕ), assemble(a) * parent(uₕ))

# output
true
```
"""
function (form::BilinearForm)(u, v)
    execution_policy(trial_space(form)) isa GpuPolicy &&
        return dot(v, assemble(form) * _mf_data(u))
    return _contract(form, _mf_data(u), _mf_data(v))
end

"""
    resolve_form_ast(form::BilinearForm)

Return the resolved AST stored inside the bilinear form.
"""
@inline resolve_form_ast(form::BilinearForm) = form.ast

"""
    form(Wₕ, Vₕ, f) -> BilinearForm

Construct a `BilinearForm` over the trial space `Wₕ` and the test space `Vₕ` from the
bilinear expression `f` (a function of trial and test arguments `(u, v)`). The AST is
resolved once and run through [`simplify_ast`](@ref) -- dropping zero terms, folding nested
constant scalings, lifting scalars out of inner products, and distributing sums that mix
components -- before it is stored; a sum is otherwise kept as written.

An expression may hold one rank-one term, a scalar times a functional of the trial function
times a functional of the test function (`σ * innerₕ(g, u) * innerₕ(h, v)`, `g` and `h`
data). Its matrix `σ wₛ wₜᵀ` is dense, so the term is kept apart from the stencil: `form`
then returns a `RankOneForm`, which [`assemble`](@ref) turns into a
[`RankOneUpdate`](@ref). A functional of one argument alone, a product of two functionals
of the same argument, or two rank-one terms throw an `ArgumentError`.

# Examples
```julia
using Bramble: D₋ₓ, inner₊ₓ
# a(u, v) = (∇ₕu, ∇ₕv)₊
a = form(Wₕ, Wₕ, (u, v) -> inner₊ₓ(D₋ₓ(u), D₋ₓ(v)))

# a coupled system, one term per block
a = form(Vₕ, Vₕ, (u, v) -> inner₊ₓ(D₋ₓ(u(1)), D₋ₓ(v(1))) + innerₕ(u(2), v(1)))

# a penalty on the discrete mean, (∇ₕu, ∇ₕv)₊ + σ (1, u)ₕ (1, v)ₕ
a = form(Wₕ, Wₕ, (u, v) -> inner₊(∇ₕ(u), ∇ₕ(v)) + σ * innerₕ(1, u) * innerₕ(1, v))
```
"""
function form(Wₕ, Vₕ, f)
    D = dim(Wₕ)
    raw_ast = f(trial_function(Wₕ), test_function(Vₕ))
    _validate_form_expression(raw_ast, Val(D), Val(:bilinear))
    # Behind an inference barrier: the branch is a constant `false` for an expression of known
    # type without the term, so such a form still infers as its `BilinearForm`. Where the
    # type is not known (generic code over abstract spaces) the result infers as `Any`, not
    # as a union every caller taking only a `BilinearForm` would have to accept. `::Bool`:
    # JET saw a runtime dispatch on a `UnionAll` operand here (#913); every method is `Bool`.
    _holds_rank_one(raw_ast)::Bool &&
        return Base.inferencebarrier(_rank_one_form)(Wₕ, Vₕ, raw_ast)  # rank_one.jl
    return _bilinear_form(Wₕ, Vₕ, raw_ast)
end

# `form` past the rank-one split: `raw_ast` holds no rank-one term. Propagates constants:
# a composite form's literal component indices (`u(1)`) are constants inside `raw_ast`,
# and `simplify_ast` reads them to decide its result's type.
Base.@constprop :aggressive function _bilinear_form(Wₕ, Vₕ, raw_ast)
    D = dim(Wₕ)
    _check_bilinear_terms(raw_ast)  # rank_one.jl
    resolved = _resolve_surfaces_for_space(resolve_ast(raw_ast), Vₕ, Wₕ)
    E = promote_type(eltype(Wₕ), eltype(Vₕ))
    N = _join_eltype(_leaf_eltype(Wₕ), _leaf_eltype(Vₕ))
    ast = _split_restricted_products(
        _normalise_scalars(simplify_ast(resolved), N), E)
    _check_space_components(ast, Wₕ, trial_component_or_nothing, "trial")
    _check_space_components(ast, Vₕ, test_component_or_nothing, "test")
    _check_form_meshes(ast, Wₕ, Vₕ)  # form_checks.jl (gpena/Bramble.jl#629, #685)
    return _new_bilinear_form(Val(D), Wₕ, Vₕ, ast)
end

# Function barrier: `AST` is bound by dispatch, so a union-typed `ast` (an unfolded ghost
# flag in a facet weight) cannot decorrelate from `typeof(ast)` (gpena/Bramble.jl#1365).
function _new_bilinear_form(::Val{D}, Wₕ::W, Vₕ::V, ast::AST) where {D, W, V, AST}
    return BilinearForm{D, W, V, AST}(Wₕ, Vₕ, ast, _AssemblyCache{D}(ast))
end

# A non-composite side has one component, so a term re-indexing its leaf past it
# (`u(1)(2)`) is refused here, at `form` (gpena/Bramble.jl#638). A composite side is
# checked at assembly, by `block_of`, as before.
_check_space_components(ast, space, side_component, side) = _check_scalar_components(
    ast, side_component, side)
_check_space_components(ast, ::CompositeGridSpace, side_component, side) = nothing

# --- Mesh compatibility checks ------------------------------------------------------ #
#
# Shared by pattern discovery (`bilinear_pattern.jl`) and both execution strategies
# (`bilinear_execution.jl`): every path that walks a term over a block needs the same
# guard, so it is stated once, here, rather than once per caller.

# Refuse cross-mesh coupling unless an explicit mapping (such as interpolation) is provided.
@noinline function _throw_cross_mesh_block(@nospecialize(term))
    throw(
        ArgumentError(
        "a bilinear term coupling two leaves over different meshes has no assembly: the " *
        "trial and test leaves must sit on one mesh, the same object or one with equal " *
        "points, or an index on one names no point on the other. Got $(typeof(term)). " *
        "Couple leaves that share a mesh, or wrap the trial or the test function in an " *
        "interpolation " *
        "operator: `πₕ(u)`, `πₕ(v)`.",
    ),
    )
end

@inline function _check_block_meshes(term, trial_leaf, test_leaf)
    # Either side interpolating is a mapping between the two index spaces, so the leaves need
    # not share one: the trial side names columns on its own mesh, the test side rows on its
    # own (gpena/Bramble.jl#263).
    _all_trial_interpolated(term) && return nothing
    _all_test_interpolated(term) && return nothing

    # The walk reads the trial leaf's mesh only here, so a trial leaf on another mesh that
    # moved in place would pass unnoticed: check its weights, as `_bind_walk` checks the
    # walked leaf's (gpena/Bramble.jl#466). A few integer loads per walk entry.
    weights(trial_leaf)
    Ωu = mesh(trial_leaf)
    Ωv = mesh(test_leaf)
    _same_mesh(Ωu, Ωv) || _throw_cross_mesh_block(term)
    return nothing
end

@inline _check_block_meshes(op::OperatorAdd, trial_leaf, test_leaf) = _visit_operator_add1(_check_block_meshes, op, trial_leaf, test_leaf)

# --- Assembly implementations ----------------------------------------------------- #

function apply_dirichlet_labels!(
        A::AbstractMatrix, form::BilinearForm, dirichlet_labels, dirichlet_components = nothing
)
    if dirichlet_labels !== nothing
        if length(dirichlet_labels) >= 2
            _dirichlet_union!(A, test_space(form), form.cache, dirichlet_labels,
                dirichlet_components)
        elseif !isempty(dirichlet_labels)
            dirichlet_bc!(
                A,
                test_space(form),
                dirichlet_labels...;
                components = dirichlet_components
            )
        end
    end
end

# Two or more labels: what `dirichlet_bc!` does, but with each leaf's union of the labels'
# masks written into the form's reused `scratch` (`_combined_mask!`, mesh/marker_masks.jl)
# instead of a fresh `BitVector`, then the same single-mask sweep (gpena/Bramble.jl#994).
# Testing every label's mask per stored entry instead builds nothing either, but reads a
# second mask for each of them and measured about 30% slower on a warm graded-mesh
# `assemble!`. The rows constrained, and so the matrix, are those of `dirichlet_bc!`.
function _dirichlet_union!(A::AbstractMatrix, Wₕ::ScalarGridSpace, cache, labels::Tuple,
        components)
    _validate_scalar_components(components)
    Ωₕ = mesh(Wₕ)
    mask = _dirichlet_scratch(cache, 1, 1, length(index_in_marker(Ωₕ, first(labels))))
    _dirichlet_bc_indices!(A, _combined_mask!(mask, Ωₕ, labels))
    return A
end

# One scratch per leaf, each over its own leaf's points, rather than one over all the
# rows: a leaf's offset is rarely a multiple of 64, so writing its union into a shared
# buffer would shift every word instead of OR-ing them. The entries are those the
# composite `dirichlet_bc!` sweeps, with the scratch in place of `_combined_mask`.
function _dirichlet_union!(A::AbstractMatrix, Wₕ::CompositeGridSpace, cache, labels::Tuple,
        components)
    leaves = leaf_spaces_offsets(Wₕ)
    nleaves = length(leaves)
    _validate_dirichlet_components(components, nleaves)
    mask_of = (sp, i) -> _combined_mask!(
        _dirichlet_scratch(cache, i, nleaves, length(index_in_marker(mesh(sp), first(labels)))),
        mesh(sp), labels)
    _dirichlet_bc_rows!(A, _leaf_entries_impl(leaves, mask_of, components, 1))
    return A
end

# Ghost and constrained spaces keep their own `dirichlet_bc!`.
function _dirichlet_union!(A::AbstractMatrix, Wₕ::_GhostCompositeSpace, cache, labels::Tuple,
        components)
    dirichlet_bc!(A, Wₕ, labels...; components = components)
end
function _dirichlet_union!(A::AbstractMatrix, Wₕ, cache, labels::Tuple, components)
    dirichlet_bc!(
        A, Wₕ, labels...; components = components)
end

# Leaf `i`'s scratch, of `n` bits: built by the first call, handed back by every later
# one. The length is checked anyway, as `_combined_mask!` indexes its words unchecked.
@inline function _dirichlet_scratch(cache, i::Int, nleaves::Int, n::Int)
    length(cache.scratch) == nleaves || (cache.scratch = [falses(n) for _ in 1:nleaves])
    s = cache.scratch
    length(@inbounds(s[i])) == n || (@inbounds s[i] = falses(n))
    return @inbounds s[i]
end

"""
    assemble(form::BilinearForm; dirichlet = nothing, dirichlet_components = nothing) -> AbstractMatrix

Allocate a matrix with the form's sparsity pattern and assemble into it. The matrix type is
`matrix_type(backend(test_space(form)))` -- `SparseMatrixCSC{Float64,Int}` by default, or
whatever [`backend`](@ref) the space's mesh was built with.

**Call this once, then assemble into what it returns.** The first call builds the sparsity
pattern, the larger part of the work. A repeated call copies the pattern the form recorded
and allocates about the matrix it returns. It re-records after the mesh markers change,
after another matrix is filled, when a Dirichlet row inserted a missing diagonal, and on
every call for a matrix type other than `SparseMatrixCSC{T, Int}`; a refill allocates
nothing.
A time loop or Newton iteration benefits from preallocating the pattern once:

```julia
A = assemble(a)                        # once: pattern, allocation and initial fill
for step in 1:nsteps
    Rₕ!(cₕ, coefficient_at(step))      # modified in-place
    assemble!(A, a)                    # or assemble_parallel!(A, a)
end
```

Runs serially or across threads following `form.trial_space`'s backend
[`execution_policy`](@ref): [`Serial`](@ref) by default. Optional `dirichlet` applies
boundary conditions to the matrix -- a label `Symbol`, a `Tuple` of labels, a `label => f`
`Pair` (values ignored on the matrix side), or constraints from
[`dirichlet_constraints`](@ref); see [`_normalize_dirichlet`](@ref) for every accepted
form. `dirichlet_components` restricts which leaf components of a composite test space
they bind to (see [`dirichlet_bc!`](@ref)).
"""
function assemble(form::BilinearForm; dirichlet = nothing, dirichlet_components = nothing)
    A = _allocate_assembled(form)
    _assemble_bilinear!(A, form, dirichlet, dirichlet_components)
    _keep_pattern!(form.cache, A)
    return A
end

"""
    assemble!(A::AbstractMatrix, form::BilinearForm; dirichlet = nothing, dirichlet_components = nothing) -> AbstractMatrix

Assemble the `BilinearForm` into the preallocated matrix `A`, allocating nothing (**0 bytes**)
when `A` is the default `SparseMatrixCSC`. A product with three or more region-restricted
summands is split by `form` into products of at most two (gpena/Bramble.jl#727); one it
leaves whole, as it would split into more than 16 or its constant scales keep several types,
allocates per grid point. An `A` whose size is not `(ndofs(test_space(form)),
ndofs(trial_space(form)))` raises a `DimensionMismatch` before anything is written.

Runs serially or across threads following `form.trial_space`'s backend
[`execution_policy`](@ref): [`Serial`](@ref) (the default) or [`Parallel`](@ref).
[`assemble_parallel!`](@ref) is a separate, lower-level entry point that always threads,
ignoring the backend's policy.

`assemble!` uses the pre-resolved `form.ast` stored directly inside the form.

## Live coefficients
- Grid functions. The stored AST retains references to source `VectorElement` storage. Mutating values in-place (`Rₕ!(cₕ, ...)` or `parent(cₕ) .= ...`) between steps automatically updates the matrix entries. Nested scales such as `uₕ * (wₕ * v)` stay live too: each grid function is read at assembly time, never fused into a copy when the form is built. On the host this costs 0 allocations; on a device-backed space each fill copies the coefficient to the host anew, so it stays live but is not allocation-free there.
- Dynamic scalars. Plain numbers work directly for constant scalars. To update a scalar dynamically across loop iterations, wrap it in a `Ref(val)` (e.g. `β = Ref(1.0); a = form(Wₕ, Wₕ, (u, v) -> innerₕ(β * D₋ₓ(u), D₋ₓ(v)))`). Mutating `β[] = new_val` evaluates live during assembly with 0 allocations on the host; the `Ref` itself adds nothing, but a device-backed space's call still allocates regardless of the scalar.
"""
function assemble!(
        A::AbstractMatrix,
        form::BilinearForm;
        dirichlet = nothing,
        dirichlet_components = nothing
)
    return _assemble_bilinear!(A, form, dirichlet, dirichlet_components)
end

# The shared core behind `assemble!` and `assemble`, reading the resolved tree off
# `form.ast`.
function _assemble_bilinear!(
        A::AbstractMatrix, form::BilinearForm, dirichlet, dirichlet_components
)
    _check_bilinear_size(A, form)
    ast = form.ast
    dirichlet_labels, _ = _normalize_dirichlet(dirichlet)
    _zero_stored!(A)

    _assemble_bilinear_cached!(_replay_mode(execution_policy(form.trial_space)), A,
        form.trial_space, form.test_space, ast, form.cache)

    apply_dirichlet_labels!(A, form, dirichlet_labels, dirichlet_components)
    return A
end

# The sweep reads and writes `A` with `@inbounds`, so a matrix smaller than the form's
# `(ndofs(test_space), ndofs(trial_space))` is read out of bounds and a larger one keeps
# stale rows and columns. Every bilinear entry point (`assemble!`, `assemble_add!`,
# `assemble_parallel!`) checks it before writing anything, as `_check_linear_length` does
# for a vector. It is not checked in `_assemble_bilinear_cached!`, which the ghost path
# calls with its padded matrix.
@inline function _check_bilinear_size(A::AbstractMatrix, form::BilinearForm)
    expected = (ndofs(form.test_space), ndofs(form.trial_space))
    size(A) == expected || _throw_bilinear_size(size(A), expected)
    return nothing
end

@noinline function _throw_bilinear_size(actual::NTuple{2, Int}, expected::NTuple{2, Int})
    throw(
        DimensionMismatch(
        "the matrix has size $actual, but the form needs $expected: its test space has " *
        "$(expected[1]) and its trial space $(expected[2]) degrees of freedom",
    ),
    )
end

"""
    assemble_parallel!(A::AbstractMatrix, form::BilinearForm) -> AbstractMatrix

Refill `A` with the assembled `form` across threads and return it, regardless of
`form.trial_space`'s backend policy. `A` must already carry the correct sparsity pattern from
[`allocate_system_matrix`](@ref) or a previous [`assemble`](@ref), and a wrong size raises a
`DimensionMismatch`, as in `assemble!`. Unlike `assemble!`, does not apply `dirichlet_labels`.

Colouring on the test side ensures thread safety when updating stored matrix values concurrently.
The band-coloured sweep runs for every matrix type: it reaches storage only through the
matrix-type seam (`_scatter_position`/`_scatter_add!`), so a dense, banded or CSR backend
colours exactly as `SparseMatrixCSC` does (gpena/Bramble.jl#12, #190).

Shares [`assemble!`](@ref)'s record/replay cache (gpena/Bramble.jl#338): once the form has
recorded where each entry of `A` lives -- `A` came from [`assemble`](@ref) or
[`allocate_system_matrix`](@ref) on a serial form, or an earlier fill into this same `A`
recorded it -- every sweep writes through those positions instead of searching for them.
The first fill into any other matrix object records once, serially, then replays across
threads. A device-resident matrix replays too, through positions recorded against its
host mirror, so only its recording fill searches (gpena/Bramble.jl#318).
"""
function assemble_parallel!(A::AbstractMatrix, form::BilinearForm)
    _check_bilinear_size(A, form)
    _zero_stored!(A)

    _assemble_bilinear_cached!(
        _ThreadedReplay(), A, form.trial_space, form.test_space, form.ast, form.cache
    )

    return A
end

"""
    assemble(a::BilinearForm, l::LinearForm; dirichlet = nothing, dirichlet_components = nothing, symmetrize::Bool = false) -> (A, F)

Assemble both the matrix and the vector in one call, applying the same `dirichlet`
constraints to each -- the common case of building a system to solve `A \\ F` against.
`a` and `l` should share the same test space; boundary values are read from `dirichlet`
once rather than once per form.

`symmetrize = true` additionally restores symmetry in `A` after `dirichlet_bc!` (which
only clears rows, not the columns) and updates `F` to match, via [`symmetrize!`](@ref).
Requires `dirichlet` to name at least one label -- there is nothing to symmetrize against
otherwise.

```julia
A, F = assemble(a, l; dirichlet = :boundary => sol, symmetrize = true)
u = A \\ F
```

is the one-call equivalent of assembling `a` and `l` separately and calling
[`symmetrize!`](@ref) by hand.
"""
function assemble(
        a::BilinearForm,
        l::LinearForm;
        dirichlet = nothing,
        dirichlet_components = nothing,
        symmetrize::Bool = false
)
    A = assemble(a; dirichlet = dirichlet, dirichlet_components = dirichlet_components)
    F = assemble(l; dirichlet = dirichlet, dirichlet_components = dirichlet_components)

    if symmetrize
        dirichlet_labels, _ = _normalize_dirichlet(dirichlet)
        (dirichlet_labels === nothing || dirichlet_labels isa Tuple{}) &&
            _throw_symmetrize_without_dirichlet()
        locality(typeof(A)) isa DeviceLocality &&
            throw(ArgumentError("symmetrize = true is not supported for a matrix in device memory."))
        # A real load takes a complex or `Dual` `A`'s Dirichlet columns: widen it first.
        T = promote_type(eltype(F), eltype(A))
        T === eltype(F) || (F = copyto!(similar(F, T), F))
        symmetrize!(
            A, F, test_space(a), dirichlet_labels...; components = dirichlet_components
        )
    end

    return A, F
end

@noinline function _throw_symmetrize_without_dirichlet()
    throw(
        ArgumentError(
        "symmetrize = true has nothing to symmetrize against without dirichlet naming " *
        "at least one label.",
    ),
    )
end
