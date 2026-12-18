# difference.jl: Enzyme rules for the difference engine, `_run_bands!(::CpuPolyester,
# _difference_band!, out, in_ref, h, dims, dir, dim_val)` (src/operators/difference_engine.jl),
# which reaches `_batch_run_bands!` with the kernel behind a `Ref`.
#
# The engine writes `out = A(h) in_ref`, linear in `in_ref`, one `_difference_band!` per
# `@batch` band. Every family reaches it: one-sided with or without a spacing, `D̃`, `Dc` and
# `D̽ₕ`, with `h` as `nothing`, a vector or a view of one; `D̃` and `Dc` pass the mesh's
# raw spacings (gpena/Bramble.jl#1062). A vector or a view of one arrives as it is; a callable
# spacing, neither isbits nor an array, arrives boxed (`_band_box`), so the rules unbox `h`
# and its shadow. The rules are methods of `_batch_run_bands!`'s own rule, more specific in
# the kernel and its six arguments. A seventh, a writer, is the divergences' and curls'
# `_AddScaled`: it adds into `out` and takes `engines.jl`'s closure route, not this fixed
# one. A fixed rule counts its entries under the key of the engine it replaced.
#
# Forward: the tangent of `out` is `A(h)` applied to the tangent of `in_ref`, so each band
# runs the engine's own `_difference_band!` on the tangents, then adds the term through the
# spacing tangent when `h` is active (`_difference_band_spacing_tangent!`).
#
# Both rules take `Duplicated` or `BatchDuplicated` arguments, the width from
# `EnzymeRules.width(config)`: DI's sparse Jacobians seed several colours per pass. Every
# band runs every lane, so a launch serves the whole batch; no loop over lanes launches
# `@batch` once per lane.
#
# Reverse: `_difference_band_adjoint!` adds `A(h)ᵀ d_out` to `d_in` in gather form, each
# `d_in[j]` written by the band owning `j`; with `h` active, `_difference_spacing_adjoint!`
# gathers each spacing's cotangent over its own band of the spacing index, so no two tasks
# write one entry whichever axis is differenced. `out` was overwritten, so `d_out` is cleared
# after, in a second `@batch`: when the differenced axis is the banded one, a band reads its
# neighbour's `d_out` across the band edge, and clearing inside the first loop would race.

const _RunBands = typeof(Bramble._batch_run_bands!)
const _DifferenceKernel = Base.RefValue{typeof(Bramble._difference_band!)}

# An argument `_run_bands!` boxed (`_band_box`) as its value, and a shadow lane of it as the
# shadow of the value: a `MixedDuplicated` shadow is the `Ref` itself.
@inline _unboxed(a) = Bramble._band_unbox(a.val)
@inline _unboxed_lanes(a, ::Val{W}) where {W} = ntuple(
    w -> Bramble._band_unbox(_shadow(a, w)), Val(W))

@inline function _forward_band!(d_outs, d_ins, d_hs, in_ref, h, dims, dir, dim_val, n, b)
    map((o, i, s) -> _difference_tangent!(o, i, s, in_ref, h, dims, dir, dim_val, n, b),
        d_outs, d_ins, d_hs)
    return nothing
end

# Every lane's tangent in one `@batch` launch, each band running every lane.
function _difference_forward!(d_outs, d_ins, d_hs, in_ref, h, dims, dir, dim_val, n)
    @batch for b in 1:n
        _forward_band!(d_outs, d_ins, d_hs, in_ref, h, dims, dir, dim_val, n, b)
    end
    return nothing
end

@inline function _reverse_band!(d_outs, d_ins, d_hvs, in_ref, h, dims, dir, dim_val, n, b)
    map((o, i, s) -> _difference_adjoint!(o, i, s, in_ref, h, dims, dir, dim_val, n, b),
        d_outs, d_ins, d_hvs)
    return nothing
end

@inline function _zero_band!(d_outs, n, b)
    map(o -> _zero_lane!(o, n, b), d_outs)
    return nothing
end

# Every lane's adjoint, in two `@batch` launches that each run every lane: the gathers and
# clearing `d_out`.
function _difference_reverse!(d_outs, d_ins, d_hs, in_ref, h, dims, dir, dim_val, n)
    d_hvs = map(_spacing_target, d_hs)
    @batch for b in 1:n
        _reverse_band!(d_outs, d_ins, d_hvs, in_ref, h, dims, dir, dim_val, n, b)
    end
    @batch for b in 1:n
        _zero_band!(d_outs, n, b)
    end
    return nothing
end

function EnzymeRules.forward(config::FwdConfig, func::Const{_RunBands}, ::Type{RT},
        f::Annotation{_DifferenceKernel}, nbands::Annotation,
        out::Annotation{<:AbstractVector}, in_ref::Annotation, h::Annotation,
        dims::Annotation, dir::Annotation, dim_val::Annotation) where {RT}
    _entered!(:_batch_run_bands_difference)
    func.val(f.val, nbands.val, out.val, in_ref.val, h.val, dims.val, dir.val, dim_val.val)
    W = Val(EnzymeRules.width(config))
    d_outs = _lanes(out, W)
    all(isnothing, d_outs) && return nothing
    _difference_forward!(d_outs, _lanes(in_ref, W), _unboxed_lanes(h, W), in_ref.val,
        _unboxed(h), dims.val, dir.val, dim_val.val, nbands.val)
    return nothing
end

function EnzymeRules.augmented_primal(config::RevConfig, func::Const{_RunBands},
        ::Type{RT}, f::Annotation{_DifferenceKernel}, nbands::Annotation,
        out::Annotation{<:AbstractVector}, in_ref::Annotation, h::Annotation,
        dims::Annotation, dir::Annotation, dim_val::Annotation) where {RT}
    _entered!(:_batch_run_bands_difference)
    func.val(f.val, nbands.val, out.val, in_ref.val, h.val, dims.val, dir.val, dim_val.val)
    # `overwritten` counts `func` first, then `f`, `nbands` and `out`: `in_ref` is entry 5,
    # `h` entry 6. The tape is `Bramble._difference_tape`'s, on the unboxed spacing.
    ow = EnzymeRules.overwritten(config)
    in_tape, h_tape = _difference_tape(ow[5], ow[6], in_ref.val, h isa Const, _unboxed(h))
    return AugmentedReturn(nothing, nothing, (in_tape, h_tape))
end

function EnzymeRules.reverse(config::RevConfig, func::Const{_RunBands}, ::Type{RT},
        tape, f::Annotation{_DifferenceKernel}, nbands::Annotation,
        out::Annotation{<:AbstractVector}, in_ref::Annotation, h::Annotation,
        dims::Annotation, dir::Annotation, dim_val::Annotation) where {RT}
    W = Val(EnzymeRules.width(config))
    d_outs = _lanes(out, W)
    if !all(isnothing, d_outs)
        in_tape, h_tape = tape
        _difference_reverse!(d_outs, _lanes(in_ref, W), _unboxed_lanes(h, W),
            in_tape === nothing ? in_ref.val : in_tape,
            h_tape === nothing ? _unboxed(h) : h_tape, dims.val, dir.val, dim_val.val,
            nbands.val)
    end
    return ntuple(_ -> nothing, Val(8))
end
