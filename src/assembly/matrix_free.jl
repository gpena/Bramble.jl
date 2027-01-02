# matrix_free.jl: `MatrixFreeOperator`, a `BilinearForm` applied to a vector without its
# matrix. `mul!` walks the form's (term, block) units exactly as the
# serial replay does (`_fold_units`, bilinear_execution.jl), through
# the same `visit_bilinear_stencil`, and hands each entry to an `ActionSink` that adds
# `α * weight * x[col]` into `y[row]` instead of into a stored `nzval`; the interior of most
# units is gathered row by row instead, from the same `local_stencil` (see "The gathered
# interior", matrix_free_gather.jl). Every AST node the assembly supports is therefore
# supported here, with no second stencil evaluator to keep in step with the first.
#
# This file holds the operator, its sink and the serial and per-unit sweeps. The gathered
# interior is in matrix_free_gather.jl, the cached geometry and separable terms in
# matrix_free_geometry.jl and the fused threaded sweep in matrix_free_threaded.jl.

"""
    ActionSink(y::AbstractVector, x::AbstractVector, α, mask, geom = nothing)

The matrix-free sink: an entry `(row, col, weight)` of the form's stencil adds
`α * weight * x[col]` to `y[row]`, so one walk of [`visit_bilinear_stencil`](@ref) adds
`α * A * x` to `y` without `A` ever being stored.

`mask` is `nothing` for a form with no Dirichlet rows, or a `BitVector` over the rows whose
set entries are skipped: those rows are identity rows, written after the walk (the
[`dirichlet_bc!`](@ref) contract). The sink keeps the `BitVector`'s chunk words
(`_MFMask`). `geom` is the operator's cached per-axis geometry (`_MFGeometry`), or
`nothing`; only the gathered interior reads it.
"""
struct ActionSink{Y <: AbstractVector, X <: AbstractVector, S, M, G}
    y::Y
    x::X
    α::S
    mask::M
    geom::G
end
ActionSink(y::AbstractVector, x::AbstractVector, α, mask) = ActionSink(y, x, α, mask, nothing)
function ActionSink(y::AbstractVector, x::AbstractVector, α, mask::BitVector, geom)
    return ActionSink(y, x, α, _MFMask(mask.chunks), geom)
end

# A Dirichlet row mask as the sinks hold it: a `BitVector`'s 64-bit words, with no
# `BitArray` left for a task that rebuilds the sink to wrap again. No length: every row the
# walk tests lies in the matrix, and one field keeps a task's sink copy as small as before.
struct _MFMask{C <: AbstractVector{UInt64}}
    chunks::C
end

# Whether row `row` takes stencil entries: always without a mask, off Γ_D with one. Bit
# `row` of the mask is bit `(row - 1) & 63` of word `(row - 1) >> 6 + 1`, as in `BitVector`.
@inline _mf_live(::Nothing, ::Int) = true
@inline function _mf_live(mask::_MFMask, row::Int)
    word = @inbounds mask.chunks[((row - 1) >> 6) + 1]
    return iszero((word >> ((row - 1) & 63)) & 0x1)
end

# `row` and `col` land inside the matrix (the walk's guard), and `mul!` checked `y` and `x`
# against the matrix's size, so both reads are in bounds.
@inline function _sink_entry!(s::ActionSink, row::Int, col::Int, weight, ::Int)
    _mf_live(s.mask, row) && @inbounds(s.y[row] += s.α * weight * s.x[col])
    return nothing
end

# A transposed pair ⟨Au, Bv⟩ + ⟨Bu, Av⟩ walked once, as `_PairReplaySink` does: an entry
# `(row, col)` of the first term also stands for the second term's entry `(col + dr, row + dc)`.
# `half` selects both (`0`), the first term's only (`1`) or the transposed only (`2`).
struct _PairActionSink{Y <: AbstractVector, X <: AbstractVector, S1, S2, M, G}
    y::Y
    x::X
    α1::S1
    α2::S2
    mask::M
    dr::Int
    dc::Int
    half::Int
    geom::G
end

@inline function _sink_entry!(s::_PairActionSink, row::Int, col::Int, weight, ::Int)
    if s.half != 2 && _mf_live(s.mask, row)
        @inbounds s.y[row] += s.α1 * weight * s.x[col]
    end
    if s.half != 1
        r2 = col + s.dr
        _mf_live(s.mask, r2) && @inbounds(s.y[r2] += s.α2 * weight * s.x[row + s.dc])
    end
    return nothing
end

@inline _pair_action_sink(s::ActionSink, α1, α2, dr::Int, dc::Int, half::Int) = _PairActionSink(
    s.y, s.x, α1, α2, s.mask, dr, dc, half, s.geom)

"""
    ContractionSink(v::AbstractVector, u::AbstractVector, acc::Base.RefValue)

The sink of the form call `a(u, v)`: an entry `(row, col, weight)` of the form's stencil adds
`conj(v[row]) * weight * u[col]` to `acc[]`, so one walk of [`visit_bilinear_stencil`](@ref)
sums `vᴴ A u` without `A` or `A * u` ever being stored. `acc` is the call's own cell, so
concurrent calls on one form do not share it.
"""
struct ContractionSink{V <: AbstractVector, U <: AbstractVector, T}
    v::V
    u::U
    acc::Base.RefValue{T}
end

# The form call checked `v` and `u` against the matrix's size, so both reads are in bounds.
@inline function _sink_entry!(s::ContractionSink, row::Int, col::Int, weight, ::Int)
    @inbounds s.acc[] += conj(s.v[row]) * weight * s.u[col]
    return nothing
end

# `vᴴ A u` for `A = assemble(a)`, through the serial unit walk below, in the element type
# promoted from `A`'s, `u`'s and `v`'s (`(a::BilinearForm)(u, v)`, bilinear.jl).
function _contract(a::BilinearForm, ud::AbstractVector, vd::AbstractVector)
    (length(ud) == ndofs(trial_space(a)) && length(vd) == ndofs(test_space(a))) ||
        _throw_contraction_dimmismatch(a, ud, vd)
    Base.require_one_based_indexing(ud, vd)
    T = promote_type(_matrix_eltype(a, a.ast), eltype(ud), eltype(vd))
    s = ContractionSink(vd, ud, Ref(zero(T)))
    _mf_apply!(CpuSerial(), s, a)
    return s.acc[]
end

@noinline function _throw_contraction_dimmismatch(a::BilinearForm, ud, vd)
    throw(
        DimensionMismatch(
        "a bilinear form of size $(ndofs(test_space(a)))×$(ndofs(trial_space(a))) " *
        "cannot contract a trial vector of length $(length(ud)) with a test vector of " *
        "length $(length(vd))",
    ),
    )
end

# Mutable on purpose: Enzyme then annotates it `Duplicated`, and its own `deepcopy` rule
# accumulates the gradient into the operator. As an immutable it is `MixedDuplicated` and a
# reverse gradient through `deepcopy(op)` throws (#1506, EnzymeAD/Enzyme.jl#4191).
"""
    MatrixFreeOperator{T, Form, DLabels, EP, Plan, Geom} <: AbstractMatrix{T}

A [`BilinearForm`](@ref) as a linear operator: `mul!(y, op, x)` computes `A * x`, and
`mul!(y, op, x, α, β)` computes `α * A * x + β * y`, for `A = assemble(a; dirichlet)`,
without ever storing `A`. Each product walks the form's stencil once, evaluated afresh, so a
coefficient updated in place (`Rₕ!`, a `Ref`) is seen by the next product. Build one with
[`matrix_free_operator`](@ref).

`x` and `y` are plain vectors or [`VectorElement`](@ref)s: `op * x` returns a new vector,
`op * uₕ` a new element of the form's test space. `mul!` allocates nothing on a serial
policy, a form with a region restriction (`restrict_to`) included.

On a [`CpuThreaded`](@ref), [`CpuPolyester`](@ref) or [`CpuThreadTeams`](@ref) policy the
grid is cut into one band per thread along its last axis, and each thread walks every term
over its band and adds only into the rows of its band's points, so no two threads add into
the same entry of `y` and the result does not depend on scheduling. A product is one
parallel region however many terms the form has; the terms' reach, which widens each band
by the points writing into it, is computed when the operator is built. Each row receives its
entries in the serial order, so the threaded product is bitwise the serial one (up to
rounding when a term runs serially, see below). The threads are those of the leaves' own
mechanism: `Polyester.@batch` on a `CpuPolyester` leaf, one team chunk per band on a
`CpuThreadTeams` one, one `Threads.@spawn`ed task per band otherwise; an operator built with
`CpuPolyester` or `CpuThreadTeams` uses its own for every leaf. A term with a
test-side interpolation runs serially. A form whose leaves walk grids of different sizes, or
carry different policies, is swept one term at a time instead, each in the colour bands the
threaded [`assemble!`](@ref) uses. A `CpuThreaded` product allocates its task
launches, a fixed cost that does not grow with the grid.

Dirichlet rows follow [`dirichlet_bc!`](@ref): a row in Γ_D is the identity row, so
`(A * x)[i] = x[i]` there and its columns are untouched. A row in Γ_D past the last column
(a rectangular form) is zero, as in the assembled matrix.

Subtypes `AbstractMatrix{T}` so it can stand in for the assembled matrix in a Krylov solve
(`LinearProblem` with `KrylovJL_CG`, say). `getindex` is supported for inspection and costs
one product per entry.

# Type parameters
- `T`: The element type of `assemble(a)`.
- `Form`: The form's type.
- `DLabels`: `Nothing`, or the `Tuple` of Dirichlet labels.
- `EP`: The [`ExecutionPolicy`](@ref) the operator was built with.
- `Plan`: `Nothing`, or the type of the threaded sweep's plan (the grid its bands cut and
  the terms' reach), fixed when the operator is built.
- `Geom`: `Nothing`, or the type of the per-axis mesh geometry cached when the operator is
  built (`_MFGeometry`, a scalar form's only). It holds no coefficient, and a product on a
  mesh moved since reads the mesh afresh, as it would without it. A scalar form with a `πₕ`
  between two meshes caches the cell each point falls in as well (`_MFInterpCache`),
  rebuilt before the first product on a mesh moved since.

See also: [`matrix_free_operator`](@ref), [`assemble`](@ref), [`KroneckerLinearOperator`](@ref).
"""
mutable struct MatrixFreeOperator{T, Form <: BilinearForm, DLabels, EP <: ExecutionPolicy, Plan, Geom} <:
               AbstractMatrix{T}
    form::Form
    labels::DLabels
    mask::BitVector
    policy::EP
    plan::Plan
    nrows::Int
    ncols::Int
    geom::Geom
end

@noinline function _throw_matrix_free_gpu(policy)
    throw(
        ArgumentError(
        "matrix_free_operator does not run on a GpuPolicy ($(typeof(policy))): a device " *
        "matrix-free mul! is tracked at https://github.com/gpena/Bramble.jl/milestone/38. Use a CPU policy, or assemble " *
        "the matrix with `assemble`.",
    ),
    )
end

"""
    matrix_free_operator(a::BilinearForm; dirichlet = nothing, dirichlet_components = nothing, policy = execution_policy(trial_space(a))) -> MatrixFreeOperator
    matrix_free_operator(a::GhostBilinearForm; dirichlet = nothing, dirichlet_components = nothing, policy = execution_policy(Bramble.padded_space(a.trial_space))) -> GhostMatrixFreeOperator

The linear operator of `a`, applied without assembling its matrix: `op * x` agrees with
`assemble(a; dirichlet, dirichlet_components) * x`.

A form on ghost spaces ([`GhostGridSpace`](@ref)) gives an operator that applies its
reduced matrix `E_vᵀ A_pad E_u`: the closure of the trial space without its affine part,
the operator of the form on the padded spaces, then the transpose of the test space's
closure. The affine part belongs to the load, as in `assemble(a, l)`. Its padded buffers
are built once, so a warm product allocates no vector. It applies one product at a time:
a product entered on it while another runs throws an `ArgumentError`, so build one
operator per task. `dirichlet` there takes what `assemble(a; dirichlet)` takes.

# Arguments
- `a`: The bilinear form. Any form [`assemble`](@ref) accepts, on scalar or composite spaces
  or on scalar ghost spaces, except one holding a rank-one term.

# Keywords
- `dirichlet`: The Dirichlet labels whose rows become identity rows, in any form `assemble`
  accepts (a symbol, a tuple of labels, a pair with its value, [`dirichlet_constraints`](@ref));
  boundary values are ignored, as they are by the matrix (default: `nothing`).

- `dirichlet_components`: The leaves of a composite test space the labels bind to, as in
  [`dirichlet_bc!`](@ref). It is an `Int`, a `Tuple` of `Int`s, or `nothing` for every leaf
  (default: `nothing`).

- `policy`: The [`ExecutionPolicy`](@ref) of `mul!` (default: the trial space's).
  [`CpuSerial`](@ref) walks the form on the calling task; [`CpuPolyester`](@ref) and
  [`CpuThreadTeams`](@ref) thread it with their own mechanism, any other CPU policy with
  each leaf's own (see [`MatrixFreeOperator`](@ref)).

# Returns
- [`MatrixFreeOperator`](@ref): of size `(ndofs(test_space(a)), ndofs(trial_space(a)))` and
  the element type of `assemble(a)`. On ghost spaces, a `GhostMatrixFreeOperator` of that
  size holding the padded form's `MatrixFreeOperator`.

# Throws
- `ArgumentError`: `policy` is a [`GpuPolicy`](@ref); device execution is tracked on
  [milestone 38](https://github.com/gpena/Bramble.jl/milestone/38).
- `ArgumentError`: `dirichlet_components` names a leaf the test space does not have.
- `ArgumentError`: `dirichlet` on ghost spaces whose unknowns are not the physical nodes,
  as for `assemble(a; dirichlet)`.
- `ArgumentError`: `a` holds a rank-one term.
- `ArgumentError`: `a` is a form over composite ghost spaces, which have no matrix-free operator.
- `ArgumentError`, from `mul!`: a product on a ghost-space operator while another task's
  product on it runs.

# Examples
```jldoctest
using Bramble, LinearAlgebra
Wₕ = gridspace(mesh(domain(interval(0.0, 1.0)), 11, false))
a = form(Wₕ, Wₕ, (u, v) -> innerₕ(u, v) + inner₊(∇ₕ(u), ∇ₕ(v)))
op = matrix_free_operator(a; dirichlet = :boundary)
x = rand(ndofs(Wₕ))
y = similar(x)
mul!(y, op, x)
y ≈ assemble(a; dirichlet = :boundary) * x

# output
true
```

See also: [`MatrixFreeOperator`](@ref), [`assemble`](@ref), [`kronecker_operator`](@ref).
"""
function matrix_free_operator(
        a::BilinearForm; dirichlet = nothing, dirichlet_components = nothing,
        policy = execution_policy(trial_space(a))
)
    policy isa GpuPolicy && _throw_matrix_free_gpu(policy)
    labels, _ = _normalize_dirichlet(dirichlet)
    Wv = test_space(a)
    nrows = ndofs(Wv)
    mask = falses(labels === nothing ? 0 : nrows)
    if labels !== nothing && !isempty(labels)
        _mf_fill_mask!(mask, Wv, labels, dirichlet_components)
    end
    T = _matrix_eltype(a, a.ast)
    geom = _mf_geometry(a)
    plan = _mf_closed_plan(policy, a, geom)
    ncols = ndofs(trial_space(a))
    return _mf_operator(T, a, labels, mask, policy, plan, nrows, ncols,
        _mf_interp_cache(a, geom))
end

# `_mf_plan`, with the plan's type closed where the types alone give it: a threaded policy on
# a form of two scalar spaces. The sweep's grid is then the test mesh's, and its policy the
# operator's under `CpuPolyester` and `CpuThreadTeams`, the test leaf's under `CpuThreaded`
# (`_mf_collect!`). `_mf_plan` reads both off its untyped build state, so it infers with open
# parameters, every call taking the operator is then dynamic, and Enzyme compiles those at
# run time (gpena/Bramble.jl#1543). Any other form or policy keeps the inferred type, and so
# does a form that reads the geometry or interpolates: what its operator caches depends on the
# meshes' state, so the operator's type stays open, and a closed plan would only have Enzyme
# differentiate members of the union that never run.
@inline _mf_closed_plan(policy, a, geom) = _mf_plan(policy, a, geom)
@inline function _mf_closed_plan(
        policy::Union{CpuThreaded, CpuPolyester, CpuThreadTeams},
        a::BilinearForm{<:Any, <:ScalarGridSpace, <:ScalarGridSpace{D}}, geom
) where {D}
    plan = _mf_plan(policy, a, geom)
    (_mf_reads_geometry(a.ast) || _has_trial_interp(a.ast) || _has_test_interp(a.ast)) &&
        return plan
    swept = _mf_sweep_policy(policy, execution_policy(test_space(a)))
    swept === nothing && return plan
    return plan::Union{Nothing, _MFFusedPlan{D, typeof(swept), typeof(geom)}}
end

# The policy the plan of an operator built with the first argument carries over a leaf of the
# second, or `nothing` where the types do not tell: a device leaf is walked as a host mirror.
@inline _mf_sweep_policy(policy::Union{CpuPolyester, CpuThreadTeams}, _) = policy
@inline _mf_sweep_policy(::CpuThreaded, leaf::CpuPolicy) = _coerce_serial_to_threaded(leaf)
@inline _mf_sweep_policy(::CpuThreaded, _) = nothing

# The operator from its parts, each type parameter read off the value passed. Whether
# `geom` (and so `plan`) is `nothing` depends on the mesh's state, not on a type, so the
# caller holds a union; this call takes each member on its own, so `Geom` is always the
# type of `geom`. `plan` is a Union too, of `nothing` and a plan whose type
# `_mf_closed_plan` closes where it can. This barrier resolves both: measured 0 B and ~3 ns
# per `mul!`, so the Union stays.
function _mf_operator(
        ::Type{T}, a, labels, mask, policy, plan, nrows, ncols, geom
) where {T}
    return MatrixFreeOperator{
        T, typeof(a), typeof(labels), typeof(policy), typeof(plan), typeof(geom)}(
        a, labels, mask, policy, plan, nrows, ncols, geom
    )
end

# The rows `dirichlet_bc!(A, Wv, labels...; components)` would constrain, validated the same way.
function _mf_fill_mask!(mask::BitVector, Wv, labels, components)
    leaves = leaf_spaces_offsets(Wv)
    if Wv isa ScalarGridSpace
        _validate_scalar_components(components)
    else
        _validate_dirichlet_components(components, length(leaves))
    end
    _foldl_leaves(nothing, leaves) do _, i, (sp, offset)
        _leaf_selected(components, i) || return nothing
        mask[(offset + 1):(offset + ndofs(sp))] .= _combined_mask(mesh(sp), labels)
        return nothing
    end
    return mask
end

Base.size(op::MatrixFreeOperator) = (op.nrows, op.ncols)

@inline _mf_mask(::MatrixFreeOperator{<:Any, <:BilinearForm, Nothing}) = nothing
@inline _mf_mask(op::MatrixFreeOperator) = op.mask

# The raw storage of a grid function, a plain vector as it is: the walk indexes it directly.
@inline _mf_data(x::VectorElement) = parent(x)
@inline _mf_data(x::AbstractVector) = x

# Only the five-argument method: `LinearAlgebra`'s three-argument `mul!` and `*` both reach
# it (with `α = true, β = false`). `β == 0` overwrites `y`, so a `NaN` in it does not survive.
function mul!(
        y::AbstractVector, op::MatrixFreeOperator, x::AbstractVector, α::Number, β::Number
)
    (length(x) == op.ncols && length(y) == op.nrows) ||
        _throw_mul_dimmismatch("MatrixFreeOperator", op, x, y)
    yd = _mf_data(y)
    xd = _mf_data(x)
    Base.require_one_based_indexing(yd, xd)
    _scale_only!(yd, β)
    mask = _mf_mask(op)
    # A `false` α walks with its own `Bool` sink, a strong zero as before (#991), reached
    # through `invokelatest`, which inference does not enter, so the `true` of the
    # three-argument `mul!` compiles no such walk.
    if α === false
        Base.invokelatest(_mf_sink_product!, yd, op, xd, false, mask)
    else
        _mf_sink_product!(yd, op, xd, _mf_alpha(eltype(op), α), mask)
    end
    _mf_identity_rows!(yd, xd, α, mask)
    return y
end

function _mf_sink_product!(yd, op::MatrixFreeOperator, xd, α, mask)
    ast = _mf_stamped_ast(op)
    if _mf_serial(op.policy)
        _mf_product!(nothing, CpuSerial(),
            ActionSink(yd, xd, α, mask, _mf_sink_geom(CpuSerial(), op.geom)), op.form, ast)
    else
        _mf_product!(
            op.plan, op.policy, ActionSink(yd, xd, α, mask, _mf_sink_geom(op.policy, op.geom)),
            op.form, ast)
    end
    return nothing
end

# Whether a product walks the form serially: under `CpuSerial`, and under `CpuThreadTeams`
# at one thread (`_team_serial`), where the fused plan's bands would sum in another order.
# Decided at the call, in a branch of its own, so each side stays concretely typed.
@inline _mf_serial(::CpuSerial) = true
@inline _mf_serial(::CpuThreadTeams) = _team_serial()
@inline _mf_serial(::CpuPolicy) = false

# The AST a product of `op` walks: the form's, with the operator's cell tables stamped into
# its interpolations when it caches some (`_MFInterpCache`, matrix_free_geometry.jl).
@inline _mf_stamped_ast(op::MatrixFreeOperator) = _mf_stamped_ast(op, op.geom)
@inline _mf_stamped_ast(op::MatrixFreeOperator, _) = op.form.ast

# The `α` a product's sink carries: an `Integer` or `true` in the operator's element
# type `T`, so `mul!(y, op, x, -1, 1)` and the `true` of the three-argument `mul!` walk
# the instance a `T` scale compiled (#991); `Int * w` promotes `Int` to `T` anyway, so no
# bit moves. `mul!` keeps a `false` α away from here. A `BigInt` passes through, since
# `big(3) * w` widens before the one rounding on store, and so does a float, `Dual` or
# complex `α`: converting a `Float64` one to a `Float32` operator's type would round it.
@inline _mf_alpha(::Type{T}, α::Integer) where {T} = convert(T, α)
@inline _mf_alpha(::Type, α::BigInt) = α
@inline _mf_alpha(::Type{T}, ::Bool) where {T} = one(T)
@inline _mf_alpha(_, α) = α

# The geometry the product's sink carries: the operator's on a serial policy, `nothing`
# otherwise. A threaded product's sink crosses into its tasks (`Polyester.@batch` copies it
# into a heap box), so it stays as small as it was; its band tasks take the geometry from
# the plan (`_MFFusedPlan`) instead, and the per-unit sweep does not read it.
@inline _mf_sink_geom(::CpuSerial, geom) = geom
@inline _mf_sink_geom(_, _) = nothing

# `mul!(y, op, x, true, false)` computed on the rows of the walk `walk` alone (`_WalkRows`,
# a form on ghost spaces whose test closure reads those rows only): the operator walks the
# walk's points and gathers its rows, serially or in the bands of its fused sweep, each band
# over the walk's rows and points in its slab (`_mf_visit_band!`); every other row of `y` is
# zero or a sum of some of its entries, which no reader of `y` reads. The whole grid
# (`nothing`) takes `mul!`.
_mf_walked_mul!(y, op::MatrixFreeOperator, x, ::Nothing) = mul!(y, op, x, true, false)
function _mf_walked_mul!(y, op::MatrixFreeOperator, x, walk::Union{_WalkRows, _ColourRows})
    walk isa _WalkRows && walk.whole && return mul!(y, op, x, true, false)
    (length(x) == op.ncols && length(y) == op.nrows) ||
        _throw_mul_dimmismatch("MatrixFreeOperator", op, x, y)
    fill!(y, zero(eltype(y)))
    mask = _mf_mask(op)
    a = op.form
    α = _mf_alpha(eltype(op), true)
    ast = _mf_stamped_ast(op)
    if _mf_serial(op.policy)
        _mf_apply_parts!(CpuSerial(), ActionSink(y, x, α, mask,
                _mf_sink_geom(CpuSerial(), op.geom)),
            trial_space(a), test_space(a), ast, walk)
    else
        _mf_product!(op.plan, op.policy,
            ActionSink(y, x, α, mask, _mf_sink_geom(op.policy, op.geom)), a, ast, walk)
    end
    _mf_identity_rows!(y, x, true, mask)
    return y
end

# `(A * x)[q]` into `y[q]` on the rows `q` of `colour` alone (`_ColourRows`: `0` red, `1`
# black), identity rows included, for a red-black sweep. A gathered unit sums only those
# rows; a unit that scatters (the boundary shell, an interpolation) still walks every point,
# so the other rows of `y` hold partial sums, which no reader of `y` reads.
_mf_colour_mul!(y, op::MatrixFreeOperator, x, colour::Int) = _mf_walked_mul!(
    y, op, x, _ColourRows(colour))

# --- The update sink of a red-black half-sweep (#875) -------------------------------- #
#
# `_mf_colour_mul!` followed by `x[q] += dinv[q] * (b[q] - r[q])` on the colour's rows, with
# the update written where the row's value is final instead of through `r`. A scalar form's
# units each add into `r` (`innerₕ(u, v) + inner₊(∇ₕu, ∇ₕv)` is three), so a row is final
# only in the last unit. The earlier units store into `r` as the colour product does, and
# the last one (`_RBSink.unit`) reads its row's partial sum `r[q]`, adds its own, and updates
# `x[q]` instead of storing (`_RBStore`). That unit must gather from the cached geometry,
# which leaves no shell to add into its rows after the gather. On live weights a pass over
# the shell's rows after the scatter cost more than it saved (`vdiff` on 57³ went 1.3%
# slower than the colour product), so such a smoother keeps it (`_rb_sink_unit`). The
# in-place write is safe, since a row reads its own `x[q]` before the write and no other row
# of the colour reads it, as the smoother refuses same-colour couplings. Same operations in
# the same order as `_rb_update!`, so the iterates are bitwise the colour product's.
#
# Which unit updates is a type as well as an index: only a unit of the last summand's type
# `L` tests the index, so the update walk compiles for that term alone. A runtime flag in the
# store instead cost 14 µs of the 246 µs colour product on 449² (`lap`), even off.

# The store of the updating unit's rows: `x[q] += dinv[q] * (b[q] - v)` for the row value
# `v`, the partial sum in `r[q]` plus the unit's own. Dirichlet rows are left to the
# smoother, which updates them after their identity rows.
struct _RBStore{R <: AbstractVector, X <: AbstractVector, B <: AbstractVector, V <: AbstractVector}
    r::R
    x::X
    b::B
    dinv::V
end
Base.eltype(::Type{<:_RBStore{R}}) where {R} = eltype(R)

@inline function _mf_add_row!(s::_RBStore, α, mask, row::Int, acc)
    if _mf_live(mask, row)
        @inbounds v = convert(eltype(s.r), s.r[row] + α * acc)
        @inbounds s.x[row] += s.dinv[row] * (s.b[row] - v)
    end
    return nothing
end

# A half-sweep's units: `action` the colour product's sink on `r`, `store` the update, `unit`
# the index of the unit that updates, `L` its term type.
struct _RBSink{L, A <: ActionSink, S <: _RBStore}
    action::A
    store::S
    colour::Int
    unit::Int
end
function _RBSink(action::A, store::S, colour::Int, unit::Int, ::L) where {L, A, S}
    return _RBSink{L, A, S}(action, store, colour, unit)
end

# The colour walk of a half-sweep (`_ColourRows(colour)`) with what its updating unit needs
# besides the product's sink: `b`, the inverse diagonal `dinv` and the unit's index. It
# reaches the walk of the units in place of a plain colour (`_mf_apply_parts!`), serially or
# in each band of the fused sweep, which turns it and the band's `ActionSink` into an
# `_RBSink`. Its arrays and integers split across `Polyester.@batch` as a colour does
# (`_batch_mf_bands!`). The Enzyme rules for `_mf_run_bands!` and `_batch_mf_bands!` treat
# every walk as `y += A x`: they do not see this walk's writes to `x` or its reads of `b` and
# `dinv`, so differentiating a red-black sweep under a threaded policy is not supported
# today. `gmg_solve`'s rule differentiates around the cycles and never enters them.
struct _RBWalk{B <: AbstractVector, V <: AbstractVector}
    colour::Int
    unit::Int
    b::B
    dinv::V
end

# `r = A x` on the colour's rows as `_mf_colour_mul!` computes it, with unit `unit`'s rows
# updated instead; the identity rows are the caller's. Serially one walk of the units, under
# a threaded policy the bands of the fused sweep, each walking every unit over its slab and
# updating the rows it owns (`_mf_band_task!`). A band writes `x` only at rows of the colour
# it owns and reads it at those rows and at points of the other colour, so the bands do not
# race, and each row takes the same sum as serially.
function _mf_colour_update!(r, op::MatrixFreeOperator, x, b, dinv, colour::Int, unit::Int)
    fill!(r, zero(eltype(r)))
    ast = _mf_stamped_ast(op)
    α = _mf_alpha(eltype(op), true)
    if _mf_serial(op.policy)
        s = ActionSink(r, x, α, _mf_mask(op), _mf_sink_geom(CpuSerial(), op.geom))
        _mf_rb_units!(nothing, CpuSerial(), s, op.form, ast, _RBWalk(colour, unit, b, dinv))
    else
        s = ActionSink(r, x, α, _mf_mask(op), _mf_sink_geom(op.policy, op.geom))
        _mf_rb_units!(op.plan, op.policy, s, op.form, ast, _RBWalk(colour, unit, b, dinv))
    end
    return nothing
end

# Serially, or with no plan, the units in turn; the plan's bands are in
# matrix_free_threaded.jl.
@inline _mf_rb_units!(::Nothing, policy, s::ActionSink, a, ast, w::_RBWalk) = _mf_apply_parts!(
    policy, s, trial_space(a), test_space(a), ast, w)

# A Dirichlet row of `α * A * x + β * y` is `α * x[i] + β * y[i]`; `β * y[i]` is already in
# place, since the walk skipped the row. A row past the last column (a rectangular form, say
# `πₕ` onto a finer test mesh) has no diagonal, and `dirichlet_bc!` leaves it all zero, so
# only `β * y[i]` remains there.
@inline _mf_identity_rows!(_, _, _, ::Nothing) = nothing
@inline function _mf_identity_rows!(yd, xd, α, mask::BitVector)
    n = length(xd)
    _each_marked(mask, 0) do i
        i <= n && @inbounds(yd[i] += α * xd[i])
    end
    return nothing
end

# `op` applied to a grid function: a new element of the form's test space, in the promoted
# element type of `op` and `uₕ`. A plain vector takes `LinearAlgebra`'s `*`, which allocates
# the result and calls the `mul!` above.
function Base.:*(op::MatrixFreeOperator{T}, uₕ::VectorElement) where {T}
    xd = parent(uₕ)
    y = similar(xd, promote_type(T, eltype(xd)), op.nrows)
    mul!(y, op, xd, true, false)
    return VectorElement(y, test_space(op.form))
end

# A one-line summary in both forms: the `AbstractMatrix` printers read every shown entry
# through `getindex`, one product each.
function Base.show(io::IO, op::MatrixFreeOperator{T}) where {T}
    print(io, op.nrows, "×", op.ncols, " MatrixFreeOperator{", T, "}")
    op.labels === nothing || print(io, " with Dirichlet rows on ", op.labels)
    return nothing
end
Base.show(io::IO, ::MIME"text/plain", op::MatrixFreeOperator) = show(io, op)

# --- The (term, block) units, walked as the serial replay walks them ----------------- #
#
# The replay's own fold (`_fold_units`, bilinear_execution.jl), sink for segment: a scalar
# form one summand at a time, a composite one block by block, a transposed pair in one walk.
# `policy` is the operator's, and decides only how each unit is walked (`_mf_visit!`,
# `_mf_visit_pair!`).
#
# The walk is generic over the sink: any sink with a `_sink_entry!` method (`ActionSink`,
# `ContractionSink`, `DiagonalSink`) walks the same units. Only an `ActionSink` fuses a
# transposed pair into one walk (`_PairActionSink`); any other sink walks the pair's two terms
# one after the other, which gives the same entries. A sink other than `ActionSink` walks
# under `CpuSerial` only: the threaded sweep (`_sweep_point!` and the Polyester hooks below)
# has methods for an action target (`_ActionTarget`) alone.

_mf_apply!(policy, s, a::BilinearForm) = _mf_apply_parts!(
    policy, s, trial_space(a), test_space(a), a.ast)

# `_mf_apply!` on the form's walked parts, which a `CpuPolyester` band task rebuilds from
# their split (`_batch_mf_bands!`): the form itself holds a mutable cache, which no task may
# capture without putting `Polyester.@batch`'s argument box on the heap. `walk` cuts a
# scalar form's serial walk to its points and rows (`_mf_walked_mul!`), or is `nothing`.
function _mf_apply_parts!(policy, s, Wu, Wv, ast, walk = nothing)
    _fold_units(_MFUnits(policy, s), nothing, Wu, Wv, ast, walk)
    return nothing
end

# A half-sweep's walk (`_RBWalk`): the units over the colour's rows, the last summand's type
# naming the updating unit (`_RBSink`), its store writing into `x` beside the sink's `r`.
function _mf_apply_parts!(policy, s::ActionSink, Wu, Wv, ast, w::_RBWalk)
    sink = _RBSink(s, _RBStore(s.y, s.x, w.b, w.dinv), w.colour, w.unit,
        last(_summands(ast)))
    _fold_units(_MFUnits(policy, sink), 1, Wu, Wv, ast, _ColourRows(w.colour))
    return nothing
end

# The product's units. Each summand walks its own leaf (`_summand_leaves`, `_walked_leaf`),
# as the assembly replay does: one leaf for the whole sum walked `⟨πₕu, v⟩ + ⟨u, πₕv⟩`
# between a fine and a coarse space on the fine grid, rows past the coarse space's count
# (#398). Only an `ActionSink` fuses a transposed pair (`_PairActionSink`); any other sink
# walks the pair's two terms one after the other, in that order, so `a(u, v)` sums as before.
struct _MFUnits{P, S}
    policy::P
    s::S
end
@inline _summand_prep(::_MFUnits, walk) = _host_walk(walk)
@inline _block_leaf(::_MFUnits, leaf) = host_weights(leaf::ScalarGridSpace)
@inline _fuses_pairs(::_MFUnits) = false
@inline _fuses_pairs(::_MFUnits{P, <:ActionSink}) where {P} = true
@inline _unit(m::_MFUnits, ::Nothing, term, sp, ro::Int, co::Int) = (
    _mf_visit!(m.policy, m.s, term, sp, ro, co); nothing)
@inline function _pair_unit(
        m::_MFUnits{P, <:ActionSink}, ::Nothing, t1, t2, p1, p2, sp, ro::Int, co::Int,
        dr::Int, dc::Int, half::Int
) where {P}
    s = m.s
    sink = _pair_action_sink(s, s.α * _term_scale(t1), s.α * _term_scale(t2), dr, dc, half)
    _mf_visit_pair!(m.policy, sink, p1, p2, sp, ro, co)
    return nothing
end

# The units of `_mf_colour_update!`, counted from 1 in the fold's accumulator. A pair walks
# as the colour product's (`_PairActionSink`); the smoother never has one update.
@inline _fuses_pairs(::_MFUnits{P, <:_RBSink}) where {P} = true
@inline function _unit(
        m::_MFUnits{P, <:_RBSink{L}}, k::Int, term::TERM, sp, ro::Int, co::Int
) where {P, L, TERM}
    if TERM === L && k == m.s.unit
        _mf_rb_unit!(m.policy, m.s, term, sp, ro, co, Val(_mf_gathers(term)))
    else
        _mf_visit!(m.policy, m.s.action, term, sp, ro, co)
    end
    return k + 1
end
# The updating unit over the whole grid; a band's (`_MFPass`) is in matrix_free_threaded.jl.
@inline _mf_rb_unit!(::CpuSerial, s::_RBSink, term, sp, ro::Int, co::Int, g::Val) = _mf_rb_walk!(
    s, term, sp, ro, co, g)
@inline function _pair_unit(
        m::_MFUnits{P, <:_RBSink}, k::Int, s1, s2, p1, p2, sp, ro::Int, co::Int,
        dr::Int, dc::Int, half::Int
) where {P}
    _pair_unit(_MFUnits(m.policy, m.s.action), nothing, s1, s2, p1, p2, sp, ro, co, dr, dc,
        half)
    return k + 1
end

# --- One unit, serial or threaded --------------------------------------------------- #
#
# Serially, one unit is one `visit_bilinear_stencil` walk, with its unguarded interior, or,
# for an action sink, the gathered interior and the scattered shell (`_mf_walk!`). Under
# a threaded policy whose form the fused sweep below cannot take (`_mf_plan` answered
# `nothing`), it is the colour-banded sweep the threaded assembly runs
# (`_sweep_bilinear!`, bilinear_sweep.jl), with the action sink in place of a replay
# target: two points swept at once never add into the same `y[row]`, because each colour
# keeps them farther apart than their rows reach. `_sweep_bilinear!` takes its mechanism from
# the walked leaf, as assembly does: `Threads.@threads` for a `CpuSerial` or `CpuThreaded`
# leaf, the Polyester hooks for a `CpuPolyester` one, the team for a `CpuThreadTeams` one.
# An operator whose own policy is `CpuPolyester` or `CpuThreadTeams` takes its runners for
# every leaf (`_mf_target`). A unit whose rows are not a fixed reach from the point (a
# test-side interpolation, which names rows through `locate_cell`) walks serially, as the
# threaded assembly's does (`_sweep_bilinear_serial!`).
#
# The colours are assembly's own, `_term_colour_strides(term)` (`_colour_strides` over the
# term's row reach, computed without a heap vector, colouring.jl), and a pair's take both terms'
# row reach, since its transposed entries land on the first term's columns.

const _ActionTarget = Union{ActionSink, _PairActionSink}

# An action target the sweep walks with `policy`'s runners whatever its leaf's backend:
# `_sweep_bilinear!` picks the mechanism from the leaf, and the `_sweep_bands!` and
# `_sweep_points!` methods below hand the unwrapped target to `policy`'s ones instead. Built
# only by `_mf_target`.
struct _BatchedAction{P <: Union{CpuPolyester, CpuThreadTeams}, S <: _ActionTarget}
    policy::P
    s::S
end

# The target a unit's threaded sweep writes through under the operator's policy.
@inline _mf_target(::CpuPolicy, s) = s
@inline _mf_target(p::Union{CpuPolyester, CpuThreadTeams}, s::_ActionTarget) = _BatchedAction(
    p, s)

# The point of a batched target, built around the unwrapped one. Each sweep goes to the
# wrapper's policy, whatever the effective one is.
@inline _unbatch(p::_BilinearPoint{<:_BatchedAction}) = _BilinearPoint(
    p.target.s, p.sp, p.term, p.lin_indices, p.mesh_markers, p.row_offset, p.col_offset)
for P in (CpuThreaded, CpuPolyester, CpuThreadTeams)
    @eval begin
        @inline _sweep_bands!(
            ::$P, p::_BilinearPoint{<:_BatchedAction}, ax, bidx, nbands::Int, rest) = _sweep_bands!(
            p.target.policy, _unbatch(p), ax, bidx, nbands, rest)
        @inline _sweep_points!(::$P, p::_BilinearPoint{<:_BatchedAction}, idxs) = _sweep_points!(
            p.target.policy, _unbatch(p), idxs)
    end
end

@inline _mf_visit!(::CpuSerial, s, term, sp, ro::Int, co::Int) = (
    visit_bilinear_stencil(s, term, sp, ro, co); nothing)
@inline _mf_visit!(::CpuSerial, s::_ActionTarget, term, sp, ro::Int, co::Int) = _mf_walk!(
    s, term, sp, ro, co, Val(_mf_gathers(term)))
@inline function _mf_visit!(p::CpuPolicy, s, term::TERM, sp, ro::Int, co::Int) where {TERM}
    if _has_test_interp(term)
        visit_bilinear_stencil(s, term, sp, ro, co)
    else
        _sweep_bilinear!(
            _mf_target(p, s), _mf_swept(sp), term, _term_colour_strides(term), ro, co)
    end
    return nothing
end

# The leaf a per-unit sweep walks: a colour walk's whole leaf, since the sweep cuts only to
# a walk's points and a colour walk keeps every point; any other leaf as it is.
@inline _mf_swept(sp) = sp
@inline _mf_swept(rsp::_RowRestricted{<:Any, _ColourRows}) = rsp.space

# A pair's entry writes its transpose too, so the serial fallback also takes an absolute
# column of `p1` (a trial-side interpolation, which becomes a transposed row), as
# `_replay_pair_unit!` does.
@inline _mf_visit_pair!(::CpuSerial, s, p1, _p2, sp, ro::Int, co::Int) = (
    visit_bilinear_stencil(s, p1, sp, ro, co); nothing)
@inline _mf_visit_pair!(::CpuSerial, s::_PairActionSink, p1, p2, sp, ro::Int, co::Int) = _mf_walk!(
    s, p1, sp, ro, co, Val(_mf_gathers(p1) && !_has_test_interp(p2)))
@inline function _mf_visit_pair!(
        p::CpuPolicy, s, p1::P1, p2::P2, sp, ro::Int, co::Int
) where {P1, P2}
    if _has_test_interp(p1) || _has_trial_interp(p1) || _has_test_interp(p2)
        visit_bilinear_stencil(s, p1, sp, ro, co)
    else
        _sweep_bilinear!(
            _mf_target(p, s), _mf_swept(sp), p1, _term_colour_strides(p1, p2), ro, co)
    end
    return nothing
end

# One point of a threaded sweep (`_sweep_point!`, bilinear_execution.jl): the stencil at `I`,
# through the guarded entry walk. The sink carries its own `α`. A batched target reaches a
# point only where a cut walk too short to band walks on one thread (`_sweep_bilinear!`).
@inline _sweep_point!(
    s::_ActionTarget, term, sp, I, lin_indices, mesh_markers, row_offset, col_offset) = _replay_point!(
    s, term, sp, I, lin_indices, mesh_markers, row_offset, col_offset)
@inline _sweep_point!(t::_BatchedAction, term, sp, I, lin_indices, mesh_markers, row_offset,
    col_offset) = _sweep_point!(
    t.s, term, sp, I, lin_indices, mesh_markers, row_offset, col_offset)

# `CpuPolyester`'s bands and colours, through the same hooks the threaded replay uses
# (`_batch_bilinear_band_replay!`, `_batch_bilinear_colour_replay!`), filled by
# `BramblePolyesterExt` for an action target too: `y` and `x` cross `@batch` as top-level
# arguments, the sink's other fields with the split space and term. The sink and the parts
# go behind a `Ref`, as a replay target's do (bilinear_execution.jl), for Enzyme's calling
# convention; the hooks' `Ref` methods unwrap them.
@noinline function _sweep_band_colour!(
        ::CpuPolyester, s::_ActionTarget, sp, term::TERM, ax, bidx, nbands::Int, rest,
        lin_indices, mesh_markers, row_offset::Int, col_offset::Int
) where {TERM}
    wsp, wax, wrest = _batch_walk(sp, ax, rest, nbands)
    return _late(
        _batch_bilinear_band_replay!,
        Ref(s), Ref((wsp, term, mesh_markers)), wax, bidx, nbands, wrest, lin_indices,
        row_offset, col_offset
    )
end

@noinline function _sweep_bilinear_colour!(
        ::CpuPolyester, s::_ActionTarget, sp, term::TERM, idxs, lin_indices, mesh_markers,
        row_offset::Int, col_offset::Int
) where {TERM}
    return _late(
        _batch_bilinear_colour_replay!,
        Ref(s), Ref((sp, term, mesh_markers)), idxs, lin_indices, row_offset, col_offset
    )
end
