# interpolation_node.jl

# The symbolic half of the interpolation family: the AST nodes the `πₕ` names build when handed a
# `LazyOp`. The numerical operators (`πₕ` / `πₕ!`, `interpolate_at`, `interpolation_matrix`)
# stay in `interpolation.jl`.

# ==============================================================================
# ==============================================================================
# The AST nodes: the symbolic interpolant
# ==============================================================================
# ==============================================================================

# Symbolic counterpart of interpolate_at / πₕ! / πₕ (in `interpolation.jl`):
# wraps a grid function's interpolant as a SourceFunction, so it composes with the rest of
# the AST layer exactly the way any other source does. This is a second method of the same
# `πₕ` the numeric layer defines (dispatch distinguishes them by arity), not a separate name.

"""
    πₕ(uₕ::VectorElement; outside = :error) -> LazyOp

The interpolant of `uₕ`, as a symbolic source term; usable anywhere a source is, including
inside another operator: `innerₕ(D₋ₓ(πₕ(uₕ)), D₋ₓ(v))` differentiates the interpolated field
the same way `D₋ₓ` differentiates any other source, `innerₕ(Mₓ(πₕ(uₕ)), v)` averages it,
and so on. This enables a coupled form to evaluate a leaf's grid function on a different
leaf's mesh.

Built as a `SourceFunction` whose function evaluates `interpolate_at(uₕ, x; outside)`: a
`SourceFunction`'s own `local_stencil` evaluates its function at the current point of
whichever mesh is being walked, so `uₕ` can originate from another leaf without special
handling; the interpolation occurs once per point inside `interpolate_at`, where ordinary
source function calls occur. `outside` is forwarded to
[`interpolate_at`](@ref) unchanged, fill values included -- this is a source (a function of
`uₕ`'s values), not a linear map, so unlike the operator [`πₕ`](@ref)`(op)` below it
carries no such restriction.

Unlike a plain function source, a [`form`](@ref) does not sample this one once when it is
built: every `assemble`/`assemble!` reads `uₕ`'s current values, and
throws an `ArgumentError` once `uₕ`'s mesh has moved (see [`interpolate_at`](@ref)).
"""
function πₕ(uₕ::VectorElement{<:ScalarGridSpace{D}}; outside = :error) where {D}
    _validate_outside(outside)
    return source_function(GridInterpolant(uₕ, _outside_policy(outside)), Val(D))
end

# The function inside `πₕ(uₕ)`'s `SourceFunction`: a named callable rather than a closure,
# so `form` can tell it apart from a plain function source and leave it unsampled
# (`_lower_sources` below). Its type depends on `uₕ`'s and `outside`'s types only, as the
# closure's did, so a new `πₕ(uₕ)` recompiles nothing. `outside` is an `OutsidePolicy` or a
# fill `Number`, never a `Symbol`, so the callable is isbits apart from `uₕ`.
struct GridInterpolant{E <: VectorElement, O} <: Function
    uₕ::E
    outside::O
end

# Converted to the one value type a point `x` of element type `X` can blend to, fill included:
# a fill of another type (`outside = 0` against `Float64` values) would otherwise make the
# call return a `Union`, evaluated at every point of every fill, which allocates there.
@inline function (f::GridInterpolant)(x)
    R = _interpolant_type(f, eltype(x))
    return convert(R, interpolate_at(f.uₕ, x; outside = _outside_symbol(f.outside)))::R
end

# The blend is `eltype(uₕ)` weighted by fractions of `x` against `uₕ`'s mesh; a `Number`
# fill joins it. Read without evaluating, so it holds wherever the walked point falls
# (`_leaf_eltype`, assembly/form_eltype.jl, asks it for a form's element type).
@inline _interpolant_type(f::GridInterpolant, ::Type{X}) where {X} = promote_type(
    eltype(f.uₕ), float(promote_type(X, eltype(space(f.uₕ)))), _fill_type(f.outside))
@inline _fill_type(outside::Number) = typeof(outside)
@inline _fill_type(::OutsidePolicy) = Union{}

# Read at every fill instead of sampled once into a `SourceVector`:
# sampling would keep `uₕ`'s old values after `uₕ .= ...`, and never see its mesh move.
@inline _lower_sources(op::SourceFunction{D, <:GridInterpolant}, space) where {D} = op

# `nameof` of a `GridInterpolant` is its type name; show the `"f"` an anonymous source gets.
expression(::SourceFunction{D, <:GridInterpolant}) where {D} = "f"

#===========================================================================#
# The interpolation operator: πₕ over a trial function.
#
# The source wrapper above requires concrete nodal values, so it cannot take a trial function:
# there are no values to blend. What a bilinear form requires instead is the operator itself: for
# each point of the test mesh, the `2ᴰ` trial degrees of freedom of the cell containing it,
# along with the corner weights. That matches one row of `interpolation_matrix`, produced a row
# at a time during the assembly sweep rather than as a separate matrix, which keeps `assemble!`
# refilling at zero allocations.
#
# The entries name absolute trial columns, not relative offsets. Every other node's stencil says
# "this many points from here, on the mesh being walked"; an interpolation says "these dofs
# of the other mesh", determined by where the point falls via `locate_cell`.
# `AbsoluteColumn` marks this distinction so bilinear assembly routines resolve each kind
# by dispatch rather than by a runtime flag.
#===========================================================================#

"""
    InterpolationNode{D, S, OpType} <: LazyOp{D}

The symbolic interpolation operator: `inner_op` lives on `src_space`, and this node evaluates
it at points of whatever mesh the assembly is walking.

`Side` is [`TrialSide`](@ref) or [`TestSide`](@ref), taken from the leaf `πₕ` wrapped. It
decides which leaf `_bind_interp_spaces` stamps into `src_space`, whether the stencil names
[`AbsoluteColumn`](@ref)s or [`AbsoluteRow`](@ref)s, and which leaf's grid the sweep walks:
always the other one, the side that stays native.

`src_space` is `nothing` until assembly binds it. `πₕ(op)` cannot name the space itself: on a
composite space the leaf a term interpolates from is only resolved block by block, so
`_bind_interp_spaces` stamps that leaf in at that point, once per block, and the
`S === Nothing` node exists only between construction and that binding.

Distinct from the source wrapper `πₕ(uₕ)`, which carries a grid function's values. This node
carries no values; it carries the map, and its stencil names degrees of freedom of the space
it interpolates from.

`outside` is one of `:error`, `:clamp` or `:extrapolate` -- never a fill value -- and is
stored as an isbits `OutsidePolicy` enum rather than the `Symbol` given to `πₕ`, so the
node holds no `Symbol`. A fill value is refused since this node's stencil is a *linear* map
(weighted trial columns), and a constant independent of the trial unknowns cannot be
written that way; see [`interpolation_matrix`](@ref)'s docstring for the same
restriction.
"""
struct InterpolationNode{D, S, OpType <: LazyOp{D}, Side} <: LazyOp{D}
    src_space::S
    inner_op::OpType
    outside::OutsidePolicy
end

"""
    TrialSide
    TestSide

Which side of a bilinear term an [`InterpolationNode`](@ref) sits on.

A trial-side interpolation names absolute *columns* and leaves the rows to the walked mesh; a
test-side one names absolute *rows* and leaves the columns to it. The
side is a type parameter rather than a field so the node stays a singleton, and so every
walk that reads it folds away at compile time.

The walked mesh is the native side's in both cases: it is the one carrying the quadrature
weight the product integrates against.
"""
struct TrialSide end

@doc (@doc TrialSide)
struct TestSide end

# Which leaf a node of each side binds to, and which slot type its stencil entries name.
@inline _interp_slot(::Type{TrialSide}) = AbsoluteColumn
@inline _interp_slot(::Type{TestSide}) = AbsoluteRow

# The side as a value, read off the type. Every side-dependent query goes through this rather
# than dispatching on the parameter directly: `UnaryWrapper` (ast/structure.jl) names
# `InterpolationNode{D}`, and a method fixing a *later* parameter than `D` is neither more
# nor less specific than that union, which makes the pair ambiguous. One method on the
# unparameterized type is not, and the branch still folds away, since `Side` is in the type.
@inline _interp_side(::InterpolationNode{D, S, O, Side}) where {D, S, O, Side} = Side

@noinline function _throw_interp_inner(op)
    throw(
        ArgumentError(
        "πₕ as a bilinear operator wraps a trial or test function directly (`πₕ(u)`, " *
        "`πₕ(u(2))`, `πₕ(v)`), but received $(typeof(op)). An operator applied before the " *
        "interpolation (`πₕ(D₋ₓ(u))`, differencing on the source mesh and then " *
        "interpolating) is a different operator and is not implemented; write the operator " *
        "outside instead, `D₋ₓ(πₕ(u))`, which differences on the mesh being integrated over.",
    ),
    )
end

# The side a leaf puts the interpolation on. Both leaf kinds are accepted, plain or indexed;
# anything else is the operator-inside-interpolation refusal above.
@inline _interp_side_of(::Union{TrialFunction, IndexedTrialFunction}) = TrialSide
@inline _interp_side_of(::Union{TestFunction, IndexedTestFunction}) = TestSide

"""
    πₕ(op::LazyOp{D}; outside = :error) -> InterpolationNode

The interpolation operator onto whichever mesh the form integrates over, applied to the
trial or the test function `op`. The space interpolated *from* is that function's own, and is
not written here: it is bound during assembly, once the concrete leaf is known
(`_bind_interp_spaces`), which is also what makes this work on a composite space, where the
leaf a term names is only resolved block by block.

This is the bilinear counterpart of `πₕ(uₕ)`: that one interpolates a grid function whose
values are already known, and belongs on the source side of a linear form; this one
interpolates the unknown, and so contributes matrix columns. `innerₕ(πₕ(u), v)` assembles
`Hᵥ · P`, with `P` the same matrix `interpolation_matrix` builds: computed a row at a time
during the sweep rather than as a matrix product, which allows `assemble!` to refill it with
zero allocations.

Operators wrap it from the outside, acting on the mesh being integrated over:
`inner₊(D₋ₓ(πₕ(u)), D₋ₓ(v))` is `D_x^⊤ H_+ D_x P`. Writing an operator inside is a different
operation and is refused, since it would difference on the source mesh instead.

`innerₕ(u, πₕ(w))` is the mirror: the test side interpolates, so the
*trial* mesh is the one integrated over and the entries name absolute rows instead of absolute
columns. The assembled matrix is `Pᵀ · H · (trial factor)`. A single term interpolating both
sides is refused -- one side has to stay native, since it is the side whose mesh carries the
quadrature weight.

`op` must be a trial- or test-function leaf, plain or indexed. `outside`
accepts only `:error` (the default), `:clamp` and `:extrapolate` -- see
[`InterpolationNode`](@ref)'s own docstring for why a fill value is refused here.

On a [`GhostGridSpace`](@ref) the blend reads the physical nodes, as
[`interpolate_at`](@ref) does, and a ghost point lies outside the domain. Where the
product's weight is zero, as at every ghost point in `innerₕ(πₕ(u), v)`, the value is
discarded and `outside` is not consulted, so the default `:error` assembles there. It
throws where a ghost value enters a row: `inner_Γ(∂ₙ(πₕ(u)), v)` and `D₋ₓ(πₕ(u))` read
`πₕ` at a ghost point from a physical node. Pass `outside = :clamp` or
`outside = :extrapolate` there.
"""
function πₕ(op::LazyOp{D}; outside = :error) where {D}
    _is_interp_leaf(op) || _throw_interp_inner(op)
    _validate_outside_linear(outside)
    return InterpolationNode{D, Nothing, typeof(op), _interp_side_of(op)}(
        nothing, op, _outside_policy(outside::Symbol)
    )
end

@inline _is_interp_leaf(op) = op isa TrialFunction || op isa IndexedTrialFunction ||
                              op isa TestFunction || op isa IndexedTestFunction

# --- The stencil: absolute trial columns, with the corner weights ------------------- #

@inline function local_stencil(
        op::InterpolationNode{D, S, OpType, Side}, space, I::CartesianIndex{D}, markers,
        lin_idx::Int
) where {D, S, OpType, Side}
    Ωsrc = mesh(_interp_src(op.src_space))
    Ωₕ = mesh(space)
    _same_mesh_rule(Ωsrc, Ωₕ) &&
        return _same_mesh_stencil(Ωsrc, I, Val(D), _interp_slot(Side))
    return _interp_lookup(
        op.src_space, Ωsrc, Ωₕ, I, Val(D), _outside_symbol(op.outside), _interp_slot(Side))
end

# --- The matrix-free operator's cell table (#999) ------------------------------------ #
#
# A matrix-free product evaluates the stencil above at every point on every `mul!`, and the
# cell search (`locate_cell`, one `searchsortedlast` per axis) was most of its cost. The
# operator caches the search's result instead, once per mesh version (`_MFInterpTable`,
# matrix_free_geometry.jl), and stamps it into its own copy of the AST before each product
# (`_MFStamp` below): the bound source is then a `_TabledSource`, which carries the table
# with the space. Riding the node, the table reaches every walk the AST reaches, the
# `Polyester.@batch` tasks and the Enzyme rules included, with no argument of its own.
#
# Entry `k` is `_interp_cell_frac`'s cell and fractions at the walked mesh's point of
# linear index `k`, computed by that same function, so a stencil read from it is bitwise
# the searched one. A point outside the source's domain holds cell `0` and is searched live,
# where `outside` decides it: the table is the same for every policy.

# A bound source with the cell table `cells` of the walked mesh; `space` is `nothing` until
# `_bind_interp_spaces` binds the stamped node to its leaf.
struct _TabledSource{S, E <: AbstractVector}
    space::S
    cells::E
end

# The space a bound source names, and the source `src` rebound with `t`'s table.
@inline _interp_src(s) = s
@inline _interp_src(t::_TabledSource) = t.space
@inline _retable(_, src) = src
@inline _retable(t::_TabledSource, src) = _TabledSource(src, t.cells)

# The stencil at `I` of the walked mesh `Ωₕ`: from the table when it holds the point,
# otherwise from the search.
@inline _interp_lookup(_, Ωsrc, Ωₕ, I, v::Val, outside::Symbol, Slot) = _interp_stencil(
    Ωsrc, point(Ωₕ, I), v, outside, Slot)
@inline function _interp_lookup(
        t::_TabledSource, Ωsrc, Ωₕ, I, v::Val, outside::Symbol, Slot)
    li = LinearIndices(indices(Ωₕ))
    if checkbounds(Bool, li, I)
        k = li[I]
        if checkbounds(Bool, t.cells, k)
            frac = @inbounds t.cells[k]
            _cell_first(frac[1]) == 0 || return _interp_corner_stencil(Ωsrc, frac, v, Slot)
        end
    end
    return _interp_stencil(Ωsrc, point(Ωₕ, I), v, outside, Slot)
end
@inline _cell_first(i::Int) = i
@inline _cell_first(idx::CartesianIndex) = idx[1]

# The `same_mesh` rule (gpena/Bramble.jl#771): interpolating from the mesh being walked is
# the identity, so the stencil names the walked point's own column with weight one, and
# skips the `locate_cell` search. It keeps the `2ᴰ` entries and their types, its other
# entries naming that same column with weight zero, so the node, the bound term and every
# fill infer as before, and the pattern, which merges repeated positions, reserves what
# the plain `u` reserves instead of the explicit zeros of the other corners.
#
# It is for `πₕ` written where the two meshes may coincide, as in one form over leaves on
# one or on different meshes, or two spaces sharing a mesh. Decided per stencil by the
# identity of the two meshes, a pointer compare: dropping the node in
# `_bind_interp_spaces` makes the bound term a `Union` (refills then allocate), and a
# flag stamped there is wrong for the Jacobian pattern, which binds `(leaf, leaf)` and
# walks another mesh. `@noinline` keeps the distinct-mesh first call fast.
@noinline function _same_mesh_stencil(
        Ωsrc::AbstractMeshType{D}, I::CartesianIndex{D}, ::Val{D}, Slot
) where {D}
    j = LinearIndices(indices(Ωsrc))[I]
    E = eltype(point(Ωsrc, I))
    T = typeof(one(E) / one(E))
    return ntuple(k -> (Slot(j), k == 1 ? one(T) : zero(T)), Val(1 << D))
end

# Plain meshes only. On a ghost space the operator outside `πₕ` reads the ghost layer, and
# there `πₕ` is not the identity: a ghost point lies outside the physical mesh, so the
# blend reads the physical nodes it clamps or extrapolates to, not the ghost column. The
# identity there would change the values, and make them depend on whether the source is
# the walked mesh or a twin with the same points. Excluded by dispatch on the mesh type,
# so the test folds at compile time and the bound term stays concrete.
@inline _same_mesh_rule(Ωsrc, Ωₕ) = Ωsrc === Ωₕ
@inline _same_mesh_rule(::_GhostMeshLike, Ωₕ) = false

# An unbound node reaching the sweep means an assembly path walked a term without calling
# `_bind_interp_spaces` first. Caught by dispatch rather than by a `nothing` check inside
# the bound method, so the common path carries no test, and loudly, since the alternative
# is a `MethodError` from `mesh(nothing)` several frames deeper.
@noinline function local_stencil(
        ::InterpolationNode{D, Nothing}, space, I::CartesianIndex{D}, markers, lin_idx::Int
) where {D}
    throw(
        ArgumentError(
        "an interpolation node reached the assembly sweep without a source space. Every " *
        "path that walks a bilinear term over a block binds one first with " *
        "`_bind_interp_spaces(term, trial_leaf)`; this one did not.",
    ),
    )
end

# `Slot` is `AbsoluteColumn` on the trial side and `AbsoluteRow` on the test side: the
# blend itself is the same map either way, and only which half of the matrix position it
# names differs.
@inline _interp_stencil(Ωsrc, x, v::Val, outside::Symbol, Slot) = _interp_corner_stencil(
    Ωsrc, _interp_cell_frac(Ωsrc, x, outside), v, Slot)

# The stencil of the cell and fractions `frac` (`_interp_cell_frac`'s result).
@inline function _interp_corner_stencil(Ωsrc::AbstractMeshType{1}, frac, ::Val{1}, Slot)
    j, t = frac
    # A one-point source: the far slot clamped onto the near one, where `t = 0` (#860).
    return ((Slot(j), 1 - t), (Slot(min(j + 1, npoints(Ωsrc))), t))
end

@inline function _interp_corner_stencil(
        Ωsrc::AbstractMeshType{D}, frac, ::Val{D}, Slot
) where {D}
    idx, ts = frac
    li = LinearIndices(indices(Ωsrc))
    # the `2ᴰ` corners, decoded from the bits of `k - 1` so the tuple length is static. A
    # collapsed axis (one point) has no far corner: its slot is clamped onto the near one,
    # where `t = 0` makes the far corner's weight exactly zero.
    return ntuple(Val(1 << D)) do k
        corner = CartesianIndex(ntuple(d -> ((k - 1) >> (d - 1)) & 1, Val(D)))
        slot = CartesianIndex(ntuple(d -> min(corner[d], size(li, d) - 1), Val(D)))
        (Slot(li[idx + slot]), _interp_corner_weight(ts, corner, Val(D)))
    end
end

# --- Traits: every walker that sees through a wrapper has to see through this one ---- #

# It carries a trial function, so it is never a source however it is wrapped:
# this ensures `innerₕ` constructs a `BilinearProduct` for it.
_is_source_only(::InterpolationNode) = false

function resolve_ast(op::InterpolationNode{D, S, OpType, Side}) where {D, S, OpType, Side}
    inner = resolve_ast(op.inner_op)
    return InterpolationNode{D, S, typeof(inner), Side}(op.src_space, inner, op.outside)
end

# `_collect_region_labels` (assembly/block_extract.jl) and `component` (ast/component.jl)
# for `InterpolationNode` come from its `UnaryWrapper` membership: each recursed the same
# way and needed no override.

# The reach on the mesh being walked is the inner leaf's (a single point). The columns this
# node names are on the other mesh and are not offsets, so they have no place in an
# offset set; a bilinear term's colouring only ever reads its test factor's reach anyway
# (`stencil_offsets(::BilinearProduct)`, ast/stencil_pattern.jl), and an interpolation
# names a trial-side space, not a test one.
stencil_offsets(op::InterpolationNode) = stencil_offsets(op.inner_op)

# Two interpolations are the same shape only when they interpolate from the same space
# under the same out-of-domain policy, since `:clamp` and `:extrapolate`
# disagree exactly at the points that matter, so treating them as interchangeable here
# would let symmetry detection paper over a real difference. The symmetry fast path
# compares the two sides of a product for structural equality, and an interpolation on one
# side only must not read as symmetric.
# Two interpolations on opposite sides are never the same shape either: one names columns and
# the other rows, so the symmetry fast path must not read such a product as symmetric.
function _same_operator_shape(a::InterpolationNode{D}, b::InterpolationNode{D}, m) where {D}
    return _interp_side(a) === _interp_side(b) && a.src_space === b.src_space &&
           a.outside === b.outside && _same_operator_shape(a.inner_op, b.inner_op, m)
end

# --- The shift trait: which nodes carry something a relabelled offset cannot express -- #
#
# `stencil_shift_trait`'s base method (ast/common.jl) indicates translation invariance, which
# holds for a trial or test function regardless of wrapper depth. An interpolation is not: its
# entries name absolute columns determined by `locate_cell` from the point's own coordinates, and
# adding one to an offset indicates nothing about which columns the neighbour reaches. This ladder
# discovers non-translation-invariant nodes under arbitrary wrappers. Each method is determined by
# the operator type alone, allowing the trait to fold away at compile time.
#
# A source is also point-dependent. Marking it here allows `_contracted_left_stencil`
# (operators/inner.jl) to avoid re-deriving masks and spacings manually: a source-only
# subtree's own `local_stencil`, read through this trait, re-evaluates at each neighbour as
# required by value contraction.
stencil_shift_trait(::InterpolationNode) = PointDependentStencil()
stencil_shift_trait(::SourceFunction) = PointDependentStencil()
stencil_shift_trait(::SourceVector) = PointDependentStencil()
stencil_shift_trait(::SourceConstant) = PointDependentStencil()
stencil_shift_trait(::DiracSource) = PointDependentStencil()

# A `GridFunctionScale` is point-dependent in its own right, whatever it wraps: the
# coefficient it reads varies from point to point exactly like a source's value does, so a
# neighbour's contribution needs the coefficient re-read there, not relabelled here. Without
# this, `UnaryWrapper`'s fallback (`stencil_shift_trait(op.inner_op)`, ast/structure.jl)
# forwards to whatever the wrapped trial/test function reports -- translation-invariant --
# and `D₋ₓ(cₕ * u)` reads the coefficient at the point being visited instead of the point
# the difference's tap reaches.
#
# This line alone is not enough, and briefly worse than the bug it targets: the generic
# `PointDependentStencil` branch (ast/common.jl) discards the operand's own stencil and
# re-evaluates the whole node at the shifted point, which for a `GridFunctionScale` loses
# the trial or test column the operand contributed -- `local_stencil(GridFunctionScale(c, u),
# ..., Ishift)` returns a single entry at offset zero, not the trial column shifted by
# `delta`. The five `shifted_inner_stencil` overrides (`GridFunctionScale` and `OperatorAdd`
# in ast/common.jl, `RegionRestriction` and `OperatorScale` in operators/region_restriction.jl,
# `TappedNode`, defined in operators/node_family.jl, in assembly/stencil_eval.jl) are what
# make this line correct: they shift the operand by its own rule and read the coefficient at
# the shifted point separately, instead of asking the trait's two stock branches to do both
# at once.
stencil_shift_trait(::GridFunctionScale) = PointDependentStencil()

function stencil_shift_trait(op::OperatorAdd)
    return _combine_shift_traits(
        stencil_shift_trait(op.left_op), stencil_shift_trait(op.right_op)
    )
end

# --- Which trial contributions interpolate, and from where --------------------------- #
#
# Two separate questions arise:
#
# `_all_trial_interpolated` verifies whether every trial column contributed by the term originates
# from an interpolation. Only in that case is the term exempt from the cross-mesh refusal
# (`_check_block_meshes`). A sum like `πₕ(u) + u` contributes absolute columns from one
# summand and ordinary offsets from the other; the offsets still require both leaves to share an
# index space.
#
# `_bind_interp_spaces` then supplies each interpolation with the leaf whose degrees of freedom
# it names -- the trial leaf for a trial-side node, the test leaf for a test-side one. Nothing
# validates the two against each other: the node is given that leaf and has no other space
# to disagree with.
#
# Both are decided by the operator's type alone, allowing each rung to fold to a constant.

# Both questions take the side as a value, `TrialSide()` or `TestSide()`. The four
# `_all_*_interpolated` and `_has_*_interp` one-liners keep the names the assembly and the
# solvers read.
const _InterpSide = Union{TrialSide, TestSide}

# Whether every column (trial side) or row (test side) the term names is named by an
# interpolation. A node that contributes none (such as a source, or the other side's function)
# answers `true` vacuously, as no mesh correspondence is required. That is how a block may
# straddle two meshes without the two leaves having to share an index space.
_all_interpolated(::_InterpSide, ::LazyOp) = false
_all_interpolated(side::_InterpSide, op::InterpolationNode) = _interp_side(op) === typeof(side)
_all_interpolated(::_InterpSide, ::SourceFunction) = true
_all_interpolated(::_InterpSide, ::SourceVector) = true
_all_interpolated(::_InterpSide, ::SourceConstant) = true
_all_interpolated(::_InterpSide, ::DiracSource) = true
_all_interpolated(::TrialSide, ::Union{TestFunction, IndexedTestFunction}) = true
_all_interpolated(::TestSide, ::Union{TrialFunction, IndexedTrialFunction}) = true

function _all_interpolated(side::_InterpSide, op::OperatorAdd)
    return _all_interpolated(side, op.left_op) && _all_interpolated(side, op.right_op)
end

# Only one factor of a product contributes the side's slots: the left one the columns, the right
# one the rows. A linear product contributes none: its left factor is contracted away
# (`multiply_stencils_linear`), which is why a source interpolation belongs there and an
# operator one does not.
_all_interpolated(::TrialSide, op::BilinearProduct) = _all_interpolated(TrialSide(), op.left_op)
_all_interpolated(::TestSide, op::BilinearProduct) = _all_interpolated(TestSide(), op.right_op)
_all_interpolated(::_InterpSide, ::LinearProduct) = true

@inline _all_trial_interpolated(op) = _all_interpolated(TrialSide(), op)
@inline _all_test_interpolated(op) = _all_interpolated(TestSide(), op)

# Whether the term carries an interpolation of that side anywhere. The test side decides which
# leaf's grid the sweep walks: the native side's, since that is the side whose mesh supplies
# the quadrature weight the product integrates against. The trial side is asked only by
# `_check_one_interpolated_side` (operators/inner_builders.jl): the walked leaf does not depend on it,
# since a trial-side interpolation leaves the test side native and that is where the sweep
# already walks.
_has_interp(::_InterpSide, ::LazyOp) = false
_has_interp(side::_InterpSide, op::InterpolationNode) = _interp_side(op) === typeof(side)

function _has_interp(side::_InterpSide, op::OperatorAdd)
    return _has_interp(side, op.left_op) || _has_interp(side, op.right_op)
end

function _has_interp(side::_InterpSide, op::BilinearProduct)
    return _has_interp(side, op.left_op) || _has_interp(side, op.right_op)
end

_has_interp(::_InterpSide, ::LinearProduct) = false

@inline _has_trial_interp(op) = _has_interp(TrialSide(), op)
@inline _has_test_interp(op) = _has_interp(TestSide(), op)

"""
    _walked_leaf(term, trial_leaf, test_leaf)

The leaf whose grid the assembly sweep walks for `term`, and whose weights and markers its
stencil sees.

The test leaf, unless the term interpolates on the test side: then the rows are named
absolutely and the trial leaf is the one that stays native, so it supplies the grid, the
quadrature weight and the columns.
"""
@inline function _walked_leaf(term, trial_leaf, test_leaf)
    return _has_test_interp(term) ? trial_leaf : test_leaf
end

# Bind every interpolation the term carries to the leaf whose columns it writes into.
#
# `πₕ(u)` names no space: the columns it produces are numbered in the trial function's own
# space, which is exactly `blk.trial_leaf`, and on a composite space that leaf is only known
# once `blocks` has resolved the term's component index. This pass stamps it in, with the
# recursion shape of `resolve_ast` -- the fallback returns the term untouched, so a term
# carrying no interpolation rebuilds nothing.
#
# Every method is decided by the operator's type alone, so the walk folds away at compile
# time and a bound term is as concrete as the one it came from. Pattern discovery and
# execution must bind identically, or the pattern reserves entries the sweep never fills.
_bind_interp_spaces(op::Any, trial_leaf, test_leaf) = op

# Each node binds to the leaf whose degrees of freedom it names: the trial leaf for a
# trial-side interpolation, the test leaf for a test-side one. Both
# leaves are threaded through the whole walk, so one form may interpolate on either side in
# different terms.
#
# The leaf is stored as its `host_weights` mirror: the stencil locates
# the cell by reading the source mesh's points one at a time, which a device mesh cannot serve,
# and the mirror numbers the same degrees of freedom. On a host leaf `host_weights` returns the
# leaf itself, so the host path binds exactly what it bound before. Binding happens once per
# fill, never at `form` construction, so a mirror never outlives a `change_points!`.
#
# The leaf's weights are read through `weights` first, for its staleness check alone: once
# the source mesh has moved, every fill, refill, matrix-free apply and pattern walk throws
# here, as it does for a moved walked leaf, instead of locating cells on the new points and
# scattering into a pattern built for the old ones. One integer
# comparison per fill.
function _bind_interp_spaces(
        op::InterpolationNode{D, S, OpType, TrialSide}, trial_leaf, test_leaf
) where {D, S, OpType}
    inner = _bind_interp_spaces(op.inner_op, trial_leaf, test_leaf)
    weights(trial_leaf)
    src = _retable(op.src_space, host_weights(trial_leaf))
    return InterpolationNode{D, typeof(src), typeof(inner), TrialSide}(
        src, inner, op.outside
    )
end

function _bind_interp_spaces(
        op::InterpolationNode{D, S, OpType, TestSide}, trial_leaf, test_leaf
) where {D, S, OpType}
    inner = _bind_interp_spaces(op.inner_op, trial_leaf, test_leaf)
    weights(test_leaf)
    src = _retable(op.src_space, host_weights(test_leaf))
    return InterpolationNode{D, typeof(src), typeof(inner), TestSide}(
        src, inner, op.outside
    )
end

# The same walk stamps the matrix-free operator's cell tables into a term
# (`_mf_stamped_ast`, matrix_free.jl): each node of a side whose `_MFStamp` holds a table
# takes it as a `_TabledSource`, which the binding above keeps. Only for a scalar form,
# whose every node of one side walks the one leaf its table was built for.
struct _MFStamp{E}
    cells::E
end

@inline _stamp_src(src, ::_MFStamp{Nothing}) = src
@inline _stamp_src(_, s::_MFStamp) = _TabledSource(nothing, s.cells)

function _bind_interp_spaces(
        op::InterpolationNode{D, S, OpType, TrialSide}, tr::_MFStamp, ::_MFStamp
) where {D, S, OpType}
    src = _stamp_src(op.src_space, tr)
    return InterpolationNode{D, typeof(src), OpType, TrialSide}(src, op.inner_op, op.outside)
end

function _bind_interp_spaces(
        op::InterpolationNode{D, S, OpType, TestSide}, ::_MFStamp, te::_MFStamp
) where {D, S, OpType}
    src = _stamp_src(op.src_space, te)
    return InterpolationNode{D, typeof(src), OpType, TestSide}(src, op.inner_op, op.outside)
end

# The same walk rebinds a term's interpolations with `:clamp` in place of `:error`, for the
# product on a ghost space to read at a node its zero weight discards (`local_stencil` on a
# `_GhostSpace`, `assembly/ghost_stencil_rules.jl`, #1099). The sentinel passes through every
# node's rebuild as the two leaves do; the nodes keep their bound source, so the term's
# type is unchanged.
struct _QuietOutside end

@inline _quiet_outside(op) = _bind_interp_spaces(op, _QuietOutside(), _QuietOutside())

@inline _quiet_policy(policy::OutsidePolicy) = ifelse(
    policy === OutsideError, OutsideClamp, policy)

function _bind_interp_spaces(
        op::InterpolationNode{D, S, OpType, TrialSide}, ::_QuietOutside, ::_QuietOutside
) where {D, S, OpType}
    return InterpolationNode{D, S, OpType, TrialSide}(
        op.src_space, op.inner_op, _quiet_policy(op.outside))
end

function _bind_interp_spaces(
        op::InterpolationNode{D, S, OpType, TestSide}, ::_QuietOutside, ::_QuietOutside
) where {D, S, OpType}
    return InterpolationNode{D, S, OpType, TestSide}(
        op.src_space, op.inner_op, _quiet_policy(op.outside))
end

function _bind_interp_spaces(op::OperatorAdd{D}, trial_leaf, test_leaf) where {D}
    left = _bind_interp_spaces(op.left_op, trial_leaf, test_leaf)
    right = _bind_interp_spaces(op.right_op, trial_leaf, test_leaf)
    return OperatorAdd{D, typeof(left), typeof(right)}(left, right)
end

# Both sides of a product are bound, since either may carry an interpolation: the trial side
# names columns and the test side rows. A `LinearProduct` contracts its left factor away and
# can hold no interpolation node at all (`_is_source_only` answers false for one, which is
# what makes `innerₕ` build a `BilinearProduct` instead), so it binds nothing.
function _bind_interp_spaces(
        op::BilinearProduct{D, InnerType}, trial_leaf, test_leaf
) where {D, InnerType}
    left = _bind_interp_spaces(op.left_op, trial_leaf, test_leaf)
    right = _bind_interp_spaces(op.right_op, trial_leaf, test_leaf)
    return BilinearProduct{D, InnerType}(op.inner, left, right)
end

function _bind_interp_spaces(ops::NTuple{N, Any}, trial_leaf, test_leaf) where {N}
    map(
        op -> _bind_interp_spaces(op, trial_leaf, test_leaf), ops
    )
end

# --- Expression rendering ----------------------------------- #

# Operand only: `src_space` is `nothing` until
# assembly binds it (`_bind_interp_spaces`) and carries no name a caller wrote, so rendering
# it would show either `nothing` or an internal leaf object instead of anything the caller
# recognizes.
expression(op::InterpolationNode) = "πₕ($(expression(op.inner_op)))"
