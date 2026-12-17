# average.jl
#
# The file holds both halves of the average family: the numerical operators, which act on grid
# functions and build matrices, and then the AST nodes that the same names build when handed
# a `LazyOp`. It is included after the AST core (`ast/ast.jl`, `common.jl`,
# `expression.jl`, `operators/node_family.jl`), which the node half needs.

###############################################################
#                                                             #
#           Implementation of the average operators           #
#                                                             #
###############################################################

# Both directions average a point with its neighbour, so one method covers them. The
# kernels take `(cur, other)` in that order, matching _compute_difference, and the
# engine below hands them the pair without knowing which way the stencil runs.
#
# Dividing by 2 rather than multiplying by 0.5 keeps the element type: a Float32 grid
# would otherwise be promoted through Float64 on every point.
@inline @propagate_inbounds _compute_average(::GridDirection, ::Val{false}, cur, other) = (cur + other) / 2

# The one boundary slice has no neighbour, so the average is truncated to zero there.
# `zero(cur)` rather than a literal keeps the element type of the grid.
@inline @propagate_inbounds _compute_average(::GridDirection, ::Val{true}, cur) = zero(cur)

#------------------------------------------------------------------------------------------#
# Device kernel launch stub (gpena/Bramble.jl#94, #174)
#
# `_apply_averaged!` reaches this for a device-backed destination (`_average_on!`), instead of
# `_average_band!`'s scalar-indexing CPU sweep below. `ext/BrambleKernelAbstractionsExt.jl`
# fills it in with a `KernelAbstractions.@kernel` that calls the very `_compute_average`
# methods above, once per grid point -- see `operators/difference_engine.jl`'s matching stub for
# why that keeps the device and host answers identical by construction. Without the
# extension loaded, the launcher throws a named diagnostic instead of failing on a scalar
# index.
#------------------------------------------------------------------------------------------#

"""
    _launch_average_engine!(out::AbstractVector, in_ref, dims::Tuple, dir::GridDirection, dim_val::Val) -> Nothing

Fills `out` with the two-point average (`_compute_average`) of `in_ref` along the axis
`dim_val`, in direction `dir` (`Forward`/`Backward`), truncating the one boundary slice with
no neighbour to zero, via a `KernelAbstractions.@kernel` launch on `out`'s own device, filled by
`ext/BrambleKernelAbstractionsExt.jl`. The device counterpart of `_average_band!`'s CPU
sweep below.

# Throws
- `ErrorException`: no `KernelAbstractions` extension is loaded, so there is no device
  kernel to reach (`_throw_no_device_kernel`).
"""
function _launch_average_engine!(out, in_ref, dims, dir, dim_val)
    _throw_no_device_kernel(:average, "_launch_average_engine!")
end

# The checks both scalar `_apply_averaged!` methods make before their engine call (the
# centered one adds its device refusal), apart from it so that a composite runs them on
# every leaf before it writes any.
@inline _check_averaged(vₕ, uₕ, ::GridDirection, dim_val::Val) = _check_averaged(vₕ, uₕ, dim_val)
@inline function _check_averaged(vₕ, uₕ, ::Val{DIM}) where {DIM}
    _check_no_alias(vₕ, uₕ)
    _check_same_grid(vₕ, uₕ)
    # The direction check matters because a `Val` past the mesh dimension would otherwise
    # make `_stencil_ranges` treat every point as both interior and boundary and return all
    # zeros.
    _check_stencil_dim(DIM, length(_grid_dims(uₕ)))
    return nothing
end

# Shared by every averaging direction (gpena/Bramble.jl#44): the alias check and the engine
# call, once, rather than once per direction and again inside each one's composite closure.
@inline function _apply_averaged!(
        vₕ::VectorElement{<:ScalarGridSpace},
        uₕ::VectorElement{<:ScalarGridSpace},
        dir::GridDirection,
        dim_val::Val
)
    _check_averaged(vₕ, uₕ, dir, dim_val)
    return _averaged_unchecked!(vₕ, uₕ, dir, dim_val)
end

@inline function _averaged_unchecked!(vₕ, uₕ, dir::GridDirection, dim_val::Val)
    out = vₕ.data
    _average_on!(locality(typeof(out)), execution_policy(space(uₕ)), out, uₕ.data, _grid_dims(uₕ), dir, dim_val)
    return vₕ
end

# The device fork asks where the destination's storage lives (#1070), as the difference
# operators' `_stencil_on!` does.
@inline _average_on!(::DeviceLocality, pol, out, in_ref, dims, dir, dim_val) = _launch_average_engine!(
    out, in_ref, dims, dir, dim_val)
@inline _average_on!(::HostLocality, pol, out, in_ref, dims, dir, dim_val) = _average_engine!(
    pol, out, in_ref, dims, dir, dim_val)
@inline _average_on!(::HostLocality, ::GpuPolicy, out, in_ref, dims, dir, dim_val) = _throw_host_on_device(
    "an average operator (Mₓ, M₊ₓ, ...)")

# A composite grid function is averaged one component at a time. The scalar method's checks
# and write re-check aliasing and re-derive `_grid_dims` per leaf, every leaf checked before
# the first is written, same as the difference operators' `_apply_spaced!`
# (operators/difference_engine.jl).
@inline function _apply_averaged!(
        vₕ::VectorElement{<:CompositeGridSpace},
        uₕ::VectorElement{<:CompositeGridSpace},
        dir::GridDirection,
        dim_val::Val
)
    _apply_componentwise!(
        (v, u) -> _check_averaged(v, u, dir, dim_val),
        (v, u) -> _averaged_unchecked!(v, u, dir, dim_val), vₕ, uₕ
    )
    return vₕ
end

#------------------------------------------------------------------------------------------#
# Centered average (gpena/Bramble.jl#287)
#
# `(u(i-1) + 2u(i) + u(i+1))/4` along one direction, zero on both end slices of that
# direction, the truncation `Dc` uses. It reads both neighbours, so it traverses with
# `_centered_stencil_ranges` (operators/difference_engine.jl) rather than `_stencil_ranges`.
#------------------------------------------------------------------------------------------#

# Divided by 4 rather than multiplied by 0.25, for the element-type reason given at
# `_compute_average`.
@inline @propagate_inbounds _compute_average(::Centered, ::Val{false}, back, cur, fwd) = (back + 2 * cur + fwd) / 4

# Folding this into `_centered_average_band!(…, 1, 1)` measured about 8% slower serial
# `Mcₓ!` on a 2D 513² non-uniform grid (median 109.0 vs 101.3 µs, spreads 108.1–109.5 vs
# 101.0–101.8 over four alternating process pairs, 1-min load 2.6–3.5 on AC, 2026-10-14;
# level on 3D 65³, gpena/Bramble.jl#734), so it keeps its own loop.
function _centered_average_engine!(out, in_ref, dims::NTuple{D, Int}, ::Val{DIM}) where {D, DIM}
    li = LinearIndices(dims)
    step = _stencil_step(Val(DIM), Val(D))
    interior, lo, hi = _centered_stencil_ranges(axes(li), Val(DIM))

    @inbounds @simd for I in CartesianIndices(interior)
        idx = li[I]
        out[idx] = _compute_average(
            Centered(), Val(false), in_ref[li[I - step]], in_ref[idx], in_ref[li[I + step]]
        )
    end

    @inbounds for bnd in (lo, hi)
        @simd for I in CartesianIndices(bnd)
            idx = li[I]
            out[idx] = _compute_average(Centered(), Val(true), in_ref[idx])
        end
    end

    return nothing
end

#------------------------------------------------------------------------------------------#
# Policy-dispatched CPU average engines (gpena/Bramble.jl#356)
#
# The same split `_difference_engine!`'s policy methods make (operators/difference_engine.jl):
# `CpuSerial` runs the whole grid (the forward/backward average as the single band `1, 1`,
# the centered one through its own engine above), `CpuThreaded` runs one band of the grid's
# last axis per thread, `CpuPolyester` reaches the `_batch_…` hooks
# `BramblePolyesterExt` fills, and `CpuThreadTeams` runs `CpuThreaded`'s bands on the team.
#------------------------------------------------------------------------------------------#

# The weight pair of `_average_band!`'s point `cur` and its neighbour `other`: `(1/2, 1/2)`
# for the average, `(0, 1)` for the index shifts `S₊`/`S₋` (`shift.jl`). The pair is a type,
# so it folds away. A shift selects `other` rather than weigh it: `0 * cur + other` is NaN
# when `cur` is ±Inf or NaN, where the shift must still read `other` unchanged.
struct _AverageWeights{SHIFT} end
const _MEAN_WEIGHTS = _AverageWeights{false}()
const _SHIFT_WEIGHTS = _AverageWeights{true}()

@inline function _weigh(::_AverageWeights{SHIFT}, dir::GridDirection, cur, other) where {SHIFT}
    return ifelse(SHIFT, other, _compute_average(dir, Val(false), cur, other))
end

"""
    _average_band!(out, in_ref, dims::NTuple{D, Int}, dir::GridDirection, dim_val::Val, [w::_AverageWeights,] nbands::Int, b::Int) -> Nothing

Fills the `b`-th of `nbands` slabs of the grid cut along its last axis with the two-point
average of `in_ref` along `dim_val` in direction `dir`, zero on the one boundary slice with no
neighbour, as [`_difference_band!`](@ref) does for the difference; `1, 1` is the whole grid,
the serial `_average_engine!`. With `w` the `_SHIFT_WEIGHTS`, the band writes the neighbour
instead, the index shift. The traversal is shared with the difference engine; see
`_stencil_ranges` in operators/stencil.jl.
"""
@inline _average_band!(out, in_ref, dims::NTuple{D, Int}, dir::GridDirection, dim_val::Val,
    nbands::Int, b::Int) where {D} = _average_band!(
    out, in_ref, dims, dir, dim_val, _MEAN_WEIGHTS, nbands, b)

@inline function _average_band!(
        out, in_ref, dims::NTuple{D, Int}, dir::GridDirection, ::Val{DIM}, w::_AverageWeights,
        nbands::Int, b::Int
) where {D, DIM}
    li = LinearIndices(dims)
    step = _stencil_step(Val(DIM), Val(D))
    band = _band_range(axes(li, D), nbands, b)
    interior, boundary = _stencil_ranges(axes(li), Val(DIM), dir)
    interior, boundary = _band_slab(interior, band), _band_slab(boundary, band)

    @inbounds @simd for I in CartesianIndices(interior)
        idx = li[I]
        out[idx] = _weigh(w, dir, in_ref[idx], in_ref[li[_neighbour(dir, I, step)]])
    end

    _average_boundary!(out, in_ref, li, boundary, dir)

    return nothing
end

# The zero boundary slice of `_average_band!`, kept out of line (gpena/Bramble.jl#1155).
# LLVM turns this loop into an `llvm.memset`, which Enzyme types only from the pointer it
# writes. Inlined into a caller that allocates `out`, the memset's base is typed at offsets
# 0 and 8 alone, and an offset that is not 0 is unknown to Enzyme: a serial reverse of 3D
# `M₂`, every forward average with a memset (1D `M₊ₓ`, 2D and 3D `M₊ᵧ`, `M₊₂`), uniform
# meshes too, raised `EnzymeNoTypeError`. Here `out` is an argument, typed by its Julia type.
# See docs/notes/internals/ad_reductions/1155_m2_memset.md.
@noinline function _average_boundary!(out, in_ref, li, boundary, dir::GridDirection)
    @inbounds @simd for I in CartesianIndices(boundary)
        idx = li[I]
        out[idx] = _compute_average(dir, Val(true), in_ref[idx])
    end
    return nothing
end

"""
    _centered_average_band!(out, in_ref, dims::NTuple{D, Int}, dim_val::Val, nbands::Int, b::Int) -> Nothing

Runs `_centered_average_engine!`'s loops on the `b`-th of `nbands` slabs of the grid cut
along its last axis, as [`_difference_band!`](@ref) does for the difference.
"""
@inline function _centered_average_band!(
        out, in_ref, dims::NTuple{D, Int}, ::Val{DIM}, nbands::Int, b::Int
) where {D, DIM}
    li = LinearIndices(dims)
    step = _stencil_step(Val(DIM), Val(D))
    band = _band_range(axes(li, D), nbands, b)
    interior, lo, hi = _centered_stencil_ranges(axes(li), Val(DIM))
    interior, lo, hi = _band_slab(interior, band), _band_slab(lo, band), _band_slab(hi, band)

    @inbounds @simd for I in CartesianIndices(interior)
        idx = li[I]
        out[idx] = _compute_average(
            Centered(), Val(false), in_ref[li[I - step]], in_ref[idx], in_ref[li[I + step]]
        )
    end

    @inbounds for bnd in (lo, hi)
        @simd for I in CartesianIndices(bnd)
            idx = li[I]
            out[idx] = _compute_average(Centered(), Val(true), in_ref[idx])
        end
    end

    return nothing
end

"""
    _average_band_adjoint!(d_in, d_out, dims::NTuple{D, Int}, dir::Union{Forward, Backward}, dim_val::Val, [w::_AverageWeights,] nbands::Int, b::Int) -> Nothing

The transpose of [`_average_band!`](@ref), in gather form. For every point `j` of the `b`-th
of `nbands` slabs, adds to `d_in[j]` half of `d_out` at each output that reads `in_ref[j]`:
`j` itself and its neighbour along `DIM`, where that output is not the zeroed boundary slice.
Under the `_SHIFT_WEIGHTS` only the output that reads `j` as its neighbour counts, in full.
Only the band owning `j` writes `d_in[j]`, so every band may run concurrently. `d_out` is
read, never cleared.
"""
@inline _average_band_adjoint!(d_in, d_out, dims::NTuple{D, Int}, dir::Union{Forward, Backward},
    dim_val::Val, nbands::Int, b::Int) where {D} = _average_band_adjoint!(
    d_in, d_out, dims, dir, dim_val, _MEAN_WEIGHTS, nbands, b)

@inline function _average_band_adjoint!(
        d_in, d_out, dims::NTuple{D, Int}, dir::Union{Forward, Backward}, ::Val{DIM},
        ::_AverageWeights{SHIFT}, nbands::Int, b::Int
) where {D, DIM, SHIFT}
    li = LinearIndices(dims)
    step = _stencil_step(Val(DIM), Val(D))
    n = dims[DIM]
    slab = _band_slab(axes(li), _band_range(axes(li, D), nbands, b))

    @inbounds for J in CartesianIndices(slab)
        k = J[DIM]
        acc = zero(eltype(d_out))
        for t in _difference_taps(dir)
            i = k - t
            SHIFT && t == 0 && continue
            1 <= i <= n && _has_neighbour(dir, i, n) || continue
            acc += d_out[li[J - t * step]]
        end
        d_in[li[J]] += SHIFT ? acc : acc / 2
    end

    return nothing
end

"""
    _centered_average_band_adjoint!(d_in, d_out, dims::NTuple{D, Int}, dim_val::Val, nbands::Int, b::Int) -> Nothing

The transpose of [`_centered_average_band!`](@ref), in gather form: for every point `j` of
the `b`-th of `nbands` slabs, adds to `d_in[j]` the weights `1/4, 1/2, 1/4` times `d_out` at
the interior outputs `j - 1`, `j`, `j + 1` along `DIM` (both end slices are zero and read
nothing). Only the band owning `j` writes `d_in[j]`; `d_out` is read, never cleared.
"""
@inline function _centered_average_band_adjoint!(
        d_in, d_out, dims::NTuple{D, Int}, ::Val{DIM}, nbands::Int, b::Int
) where {D, DIM}
    li = LinearIndices(dims)
    step = _stencil_step(Val(DIM), Val(D))
    n = dims[DIM]
    slab = _band_slab(axes(li), _band_range(axes(li, D), nbands, b))

    @inbounds for J in CartesianIndices(slab)
        k = J[DIM]
        mid = 1 < k < n ? 2 * d_out[li[J]] : zero(eltype(d_out))
        lo = k > 2 ? d_out[li[J - step]] : zero(eltype(d_out))
        hi = k < n - 1 ? d_out[li[J + step]] : zero(eltype(d_out))
        d_in[li[J]] += (lo + mid + hi) / 4
    end

    return nothing
end

# The serial forward/backward engine: the band engine above over the single band `1, 1`,
# the whole grid.
@inline _average_engine!(out, in_ref, dims, dir, dim_val) = _average_band!(
    out, in_ref, dims, dir, dim_val, 1, 1)

@inline _average_engine!(::CpuSerial, out, in_ref, dims, dir, dim_val) = _average_engine!(
    out, in_ref, dims, dir, dim_val)
@inline _average_engine!(pol::CpuThreaded, out, in_ref, dims, dir, dim_val) = _run_bands!(
    pol, _average_band!, out, in_ref, dims, dir, dim_val)
@noinline _average_engine!(pol::CpuPolyester, out, in_ref, dims, dir, dim_val) = _run_bands!(
    pol, _average_band!, out, in_ref, dims, dir, dim_val)
@noinline _average_engine!(pol::CpuThreadTeams, out, in_ref, dims, dir, dim_val) = _run_bands!(
    pol, _average_band!, out, in_ref, dims, dir, dim_val)

@inline _centered_average_engine!(::CpuSerial, out, in_ref, dims, dim_val) = _centered_average_engine!(out, in_ref, dims, dim_val)
@inline _centered_average_engine!(pol::CpuThreaded, out, in_ref, dims, dim_val) = _run_bands!(
    pol, _centered_average_band!, out, in_ref, dims, dim_val)
@noinline _centered_average_engine!(pol::CpuPolyester, out, in_ref, dims, dim_val) = _run_bands!(
    pol, _centered_average_band!, out, in_ref, dims, dim_val)
@noinline _centered_average_engine!(pol::CpuThreadTeams, out, in_ref, dims, dim_val) = _run_bands!(
    pol, _centered_average_band!, out, in_ref, dims, dim_val)

@inline function _apply_averaged!(
        vₕ::VectorElement{<:ScalarGridSpace},
        uₕ::VectorElement{<:ScalarGridSpace},
        dir::Centered,
        dim_val::Val
)
    _check_averaged(vₕ, uₕ, dir, dim_val)
    return _averaged_unchecked!(vₕ, uₕ, dir, dim_val)
end

@inline function _check_averaged(vₕ, uₕ, ::Centered, dim_val::Val)
    _check_averaged(vₕ, uₕ, dim_val)
    (locality(backend(space(uₕ))) isa DeviceLocality || locality(typeof(vₕ.data)) isa DeviceLocality ||
     locality(typeof(uₕ.data)) isa DeviceLocality) && _throw_no_device_kernel(:centered_average)
    return nothing
end

@inline function _averaged_unchecked!(vₕ, uₕ, ::Centered, dim_val::Val)
    sp = space(uₕ)
    _centered_average_engine!(execution_policy(sp), vₕ.data, uₕ.data, _grid_dims(uₕ), dim_val)
    return vₕ
end

const _AVERAGE_OP_CONFIGS = [
    (
        average_name = :forward_average,
        dir_string_lowercase = "forward",
        math_op = "\\frac{u_{i} + u_{i+1}}{2}",
        stencil_op = :ForwardAvgOp
    ),
    (
        average_name = :backward_average,
        dir_string_lowercase = "backward",
        math_op = "\\frac{u_{i-1} + u_{i}}{2}",
        stencil_op = :BackwardAvgOp
    ),
    (
        average_name = :centered_average,
        dir_string_lowercase = "centered",
        math_op = "\\frac{u_{i-1} + 2 u_{i} + u_{i+1}}{4}",
        stencil_op = :CenteredAvgOp
    )
]

for config in _AVERAGE_OP_CONFIGS
    # Extract ALL values from `config` to avoid scope issues with @eval.
    average_name = config.average_name
    dir_string_lowercase = config.dir_string_lowercase
    math_op = config.math_op
    stencil_op = config.stencil_op

    @eval begin
        # --- Matrix operator functions (single-pass, gpena/Bramble.jl#185) ---
        @doc """
            $($(QuoteNode(average_name)))(arg, dim_val::Val)

        Constructs or applies the $($dir_string_lowercase) averaging operator, representing the operation ``$($math_op)``.
        """
        @inline $average_name(Ωₕ::AbstractMeshType, dim_val::Val{DIM}) where {DIM} = stencil_matrix(Ωₕ, $(stencil_op){DIM}())

        # --- Generic applicators ---
        #
        # Only the mesh-forwarding overload is generated here; the grid-function trio
        # (scalar `!`, composite `!`, allocating) comes from
        # `@operator_family` below, shared with `difference.jl`
        # (gpena/Bramble.jl#101).
        @inline $average_name(Wₕ::AbstractSpaceType, dim_val::Val) = $average_name(mesh(Wₕ), dim_val)
    end
end

# The grid-function forms and the alias surface, one `@operator_family` call per family.
# They sit outside the loop above because a macro is expanded where it is written: the
# family's configuration has to be literal at that point, not a `config.field` read at load
# time (gpena/Bramble.jl#258).
#
# An average divides by nothing the direction does not already say, so unlike the
# differences it needs no spacing function and no precondition: `_apply_averaged!` takes the
# direction alone, and the family passes no spacing or precheck.
#
# `dispatch_alias` is the one place these two differ from every other family
# (gpena/Bramble.jl#74). Elsewhere the dimensional entry point takes the family's stem --
# `D₋(uₕ, d)` next to `D₋ₓ` -- but the average's stem is `M`, and `M` is the most common
# local name in finite-element code for a mass matrix. Minting it would mean `using Bramble`
# reserved it, and a caller writing `M = assemble(a, Wₕ)` at top level would get "cannot
# assign a value to imported variable M" for their trouble. So the averages put the
# direction argument on the tuple-valued alias they already export instead: `Mₕ(uₕ)` is
# still the tuple, `Mₕ(uₕ, 2)` is the `y` average, and no new name enters the surface.
@operator_family(base=forward_average,
    stem=M₊,
    node=ForwardAverage,
    apply_fn=_apply_averaged!,
    direction=Forward(),
    dir_string="forward",
    what="average",
    formula="\\frac{u_{i} + u_{i+1}}{2}",
    dispatch_alias=M₊ₕ,
    vectorial_alias=M₊ₕ)

@operator_family(base=backward_average,
    stem=M,
    node=BackwardAverage,
    apply_fn=_apply_averaged!,
    direction=Backward(),
    dir_string="backward",
    what="average",
    formula="\\frac{u_{i-1} + u_{i}}{2}",
    dispatch_alias=Mₕ,
    vectorial_alias=Mₕ)

# The centered average follows the same rule: there is no bare `Mc`, and `Mcₕ(uₕ, d)` is the
# dimensional entry point (gpena/Bramble.jl#287).
@operator_family(base=centered_average,
    stem=Mc,
    node=CenteredAverage,
    apply_fn=_apply_averaged!,
    direction=Centered(),
    dir_string="centered",
    what="average",
    formula="\\frac{u_{i-1} + 2 u_{i} + u_{i+1}}{4}",
    trailing_note="The first and last points along `{direction}` are truncated "*
                  "to zero. On a device-backed grid function it throws, as there is "*
                  "no device kernel yet.",
    dispatch_alias=Mcₕ,
    vectorial_alias=Mcₕ)

# ==============================================================================
# ==============================================================================
# The AST nodes: discrete averaging operators for the Bramble lazy AST
# ==============================================================================
# ==============================================================================

# ==============================================================================
# Struct Definitions
# ==============================================================================

"""
    BackwardAverage{D,Dim,OpType<:LazyOp{D}} <: LazyOp{D}

An AST node representing a backward spatial averaging operator acting in dimension `Dim`.
"""
struct BackwardAverage{D, Dim, OpType <: LazyOp{D}} <: _AverageJumpNode{D, Dim, OpType}
    inner_op::OpType
end

"""
    ForwardAverage{D,Dim,OpType<:LazyOp{D}} <: LazyOp{D}

An AST node representing a forward spatial averaging operator acting in dimension `Dim`.
"""
struct ForwardAverage{D, Dim, OpType <: LazyOp{D}} <: _AverageJumpNode{D, Dim, OpType}
    inner_op::OpType
end

"""
    CenteredAverage{D,Dim,OpType<:LazyOp{D}} <: LazyOp{D}

An AST node representing the centered spatial averaging operator acting in dimension `Dim`,
``(u_{i-1} + 2 u_{i} + u_{i+1})/4``, zero on both end slices of `Dim`.
"""
struct CenteredAverage{D, Dim, OpType <: LazyOp{D}} <: _AverageJumpNode{D, Dim, OpType}
    inner_op::OpType
end

# ==============================================================================
# User-Facing API & Overloads
# ==============================================================================
#
# The two average families, generated by `@node_family` (`node_family.jl`), as the
# differences are (gpena/Bramble.jl#74). `avg_backward`/`avg_forward` and
# `vectorial_avg_backward`/`vectorial_avg_forward` were the hand-written constructors behind
# them; the first pair took the direction as a bare `Int` and wrote it straight into the
# node's type, which is type-unstable by construction, and the second pair was `Mₕ`/`M₊ₕ`
# under another name.
#
# `dispatch_alias` puts the direction argument on `Mₕ`/`M₊ₕ` rather than minting a bare `M`,
# for the reason `operators/average.jl` records: `M` is what finite-element code calls
# its mass matrix, and `using Bramble` would take the name away. `Mₕ(U)` is still the tuple;
# `Mₕ(U, Val(2))` is the `y` node. Both, and `Mₓ(U)`, reach the constructor `base=` puts on
# `backward_average` (gpena/Bramble.jl#1065).

@node_family(node=BackwardAverage,
    base=backward_average,
    stem=M,
    what="backward spatial average",
    dispatch_alias=Mₕ)

@node_family(node=ForwardAverage,
    base=forward_average,
    stem=M₊,
    what="forward spatial average",
    dispatch_alias=M₊ₕ)

@node_family(node=CenteredAverage,
    base=centered_average,
    stem=Mc,
    what="centered spatial average",
    dispatch_alias=Mcₕ)

# The space-layer `Mcₕ(uₕ, d)` takes the direction as an `Int`, and the forms in
# gpena/Bramble.jl#287 are written the same way, so the node takes one too. The `Val` it
# builds is decided at runtime; this runs once per form construction, not per entry. It
# calls the base function, which builds the node, rather than the widened `Mcₕ(op, ::Val)`
# that would only forward there (gpena/Bramble.jl#1065).
@inline Mcₕ(op::LazyOp{D}, d::Int) where {D} = centered_average(op, Val(d))

# ==============================================================================
# Zero-Allocation Stencil Evaluators
# ==============================================================================

# Both taps of an average carry the same weight, so the mask is the whole coefficient.
@inline _stencil_taps(::BackwardAverage) = (Val(0), Val(-1))
@inline _stencil_taps(::ForwardAverage) = (Val(1), Val(0))
@inline _stencil_taps(::CenteredAverage) = (Val(1), Val(0), Val(-1))

# The three nodes are the AST face of the operators `stencil_matrix.jl` assembles, so their
# weights are those operators' weights, read off the space's mesh as the differences read
# theirs. The taps above stay the nodes' own (`CenteredAverage` runs them in reverse, which
# the symmetric weights allow). The op answers in `eltype(mesh)`, while the public
# `ScalarGridSpace(mesh, weights)` accepts weights of another element type, so the weights
# are converted to `eltype(space)`: a no-op for every space `gridspace` builds.
@inline function _stencil_weights(
        ::BackwardAverage{D, Dim}, space, I::CartesianIndex{D}
) where {D, Dim}
    S = eltype(space)
    a, b = _stencil_weights(BackwardAvgOp{Dim}(), mesh(space), I)
    return (S(a), S(b))
end

@inline function _stencil_weights(
        ::ForwardAverage{D, Dim}, space, I::CartesianIndex{D}
) where {D, Dim}
    S = eltype(space)
    a, b = _stencil_weights(ForwardAvgOp{Dim}(), mesh(space), I)
    return (S(a), S(b))
end

@inline function _stencil_weights(
        ::CenteredAverage{D, Dim}, space, I::CartesianIndex{D}
) where {D, Dim}
    S = eltype(space)
    a, b, c = _stencil_weights(CenteredAvgOp{Dim}(), mesh(space), I)
    return (S(a), S(b), S(c))
end

# The wrappers whose operand is a trial or test leaf, a component one (`u(i)`) included (see
# `_wraps_leaf`, ast/common.jl).
@inline _wraps_leaf(::StencilNode{D, Dim, <:_AnyLeaf}) where {D, Dim} = true

# ==============================================================================
# Expression rendering (gpena/Bramble.jl#274)
# ==============================================================================

# The shared `expression` method is in `operators/vector_calculus_forms.jl`.
_expression_stem(::BackwardAverage) = "M"
_expression_stem(::ForwardAverage) = "M₊"
_expression_stem(::CenteredAverage) = "Mc"
