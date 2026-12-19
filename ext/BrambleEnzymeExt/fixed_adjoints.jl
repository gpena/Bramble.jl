# fixed_adjoints.jl: the Enzyme-typed drivers of the fixed reverse and forward rules for the
# inner products (`_batch_dot`, `_batch_dot_masked`) and the compressed-row product
# (`_batch_csr_spmv!`). A driver reads the
# annotated arguments, builds what the pass needs on the host and hands the derivative loops
# to a runner argument, `run!(f, n, args...)`, which calls `f(args..., i)` for each
# `i in 1:n`. The kernels and the launchers over them have no Enzyme in them and are in
# src/utils/adjoint_kernels.jl, with the runner's contract.
#
# `BrambleEnzymePolyesterExt` passes a `Polyester.@batch` runner and gives each hook a rule
# whose methods call these; the `CpuThreadTeams` rules pass a runner on `_team_chunks!`. Both
# reach them through the stubs of src/utils/adjoint_kernels.jl, which an extension needs
# since it cannot load another and a call through `Base.get_extension` would infer as `Any`
# at an Enzyme rule.
#
# Every driver takes `Duplicated` or `BatchDuplicated` arguments, the width from
# `EnzymeRules.width(config)`. `hook` is the key the rule counts under (`_entered!`), `func`
# the annotated hook, whose value computes the primal.
#
# Inner products: a weight whose factors are active gets factor shadows; an inactive factor
# of an active weight gets a zero tangent, and its gathered cotangent is dropped. A rule
# whose result Enzyme marks inactive reaches the reverse driver as `Const`: no seed, nothing
# to pull back. The compressed-row mathematics is the header of its section in
# src/utils/adjoint_kernels.jl.

# --- Inner products ----------------------------------------------------------------------- #

@inline _mask_value(::Nothing) = nothing
@inline _mask_value(mask::Annotation) = mask.val

# A lane's factor shadows: the shadow factors, with a zero where a factor is inactive (its
# shadow is its primal); `nothing` where the weight is inactive.
@inline _factor_shadows(::Nothing, w::Bramble.SeparableWeights, ::Type{T}) where {T} = nothing
@inline function _factor_shadows(s::Bramble.SeparableWeights, w::Bramble.SeparableWeights,
        ::Type{T}) where {T}
    return map((df, f) -> df === f ? zeros(T, length(f)) : df, s.factors, w.factors)
end

# The weight's shadow in each lane: the factor shadows.
@inline function _weight_shadows(w::Annotation{<:Bramble.SeparableWeights}, ::Val{W},
        ::Type{T}) where {W, T}
    return map(s -> _factor_shadows(s, w.val, T), _lanes(w, Val(W)))
end

# An argument's primal value: the taped copy when the rule was overwritten, else the primal.
_taped(overwritten::Bool, x) = overwritten ? _tape_copy(x) : nothing
_tape_copy(x::AbstractArray) = copy(x)
_tape_copy(w::Bramble.SeparableWeights) = Bramble.SeparableWeights(map(copy, w.factors), w.dims)

_seeds(dret::Active, ::Val{1}) = (dret.val,)
_seeds(dret::Tuple, ::Val{W}) where {W} = ntuple(k -> dret[k].val, Val(W))
# An inactive return reaches the rule as the annotation's type: no seed, nothing to pull back.
_seeds(::Type, ::Val{W}) where {W} = nothing

function Bramble._forward_dot(run!::R, config, ::Type{RT}, hook::Symbol, func, u, w, v,
        mask) where {R, RT}
    _entered!(hook)
    mv = _mask_value(mask)
    val = mv === nothing ? func.val(u.val, w.val, v.val) : func.val(u.val, w.val, v.val, mv)
    if !EnzymeRules.needs_shadow(config)
        return EnzymeRules.needs_primal(config) ? val : nothing
    end
    W = EnzymeRules.width(config)
    T = promote_type(eltype(u.val), eltype(w.val), eltype(v.val))
    dvals = Bramble._dot_tangents(run!, u.val, w.val, v.val, mv, _lanes(u, Val(W)),
        _weight_shadows(w, Val(W), T), _lanes(v, Val(W)), Val(W), T)
    return _forward_result(config, RT, val, W == 1 ? dvals[1] : dvals)
end

function Bramble._augmented_dot(::R, config, hook::Symbol, func, u, w, v, mask) where {R}
    _entered!(hook)
    mv = _mask_value(mask)
    val = mv === nothing ? func.val(u.val, w.val, v.val) : func.val(u.val, w.val, v.val, mv)
    ow = EnzymeRules.overwritten(config)
    tape = (_taped(ow[2], u.val), _taped(ow[3], w.val), _taped(ow[4], v.val))
    return AugmentedReturn(EnzymeRules.needs_primal(config) ? val : nothing, nothing, tape)
end

function Bramble._reverse_dot(run!::R, config, dret, tape, u, w, v, mask) where {R}
    W = EnzymeRules.width(config)
    zs = _seeds(dret, Val(W))
    zs === nothing && return nothing
    uval = tape[1] === nothing ? u.val : tape[1]
    wval = tape[2] === nothing ? w.val : tape[2]
    vval = tape[3] === nothing ? v.val : tape[3]
    T = promote_type(eltype(uval), eltype(wval), eltype(vval))
    dus = _lanes(u, Val(W))
    dvs = _lanes(v, Val(W))
    dws = _weight_shadows(w, Val(W), T)
    any(!isnothing, dus) || any(!isnothing, dvs) || any(!isnothing, dws) || return nothing
    Bramble._dot_adjoints!(run!, uval, wval, vval, _mask_value(mask), dus, dws, dvs, zs, T)
    return nothing
end

# --- Compressed rows ---------------------------------------------------------------------- #

@inline function Bramble._forward_csr(run!::R, config, hook::Symbol, func, du, rowptr, colval, perm,
        nzval, u) where {R}
    _entered!(hook)
    func.val(du.val, rowptr.val, colval.val, perm.val, nzval.val, u.val)
    W = Val(EnzymeRules.width(config))
    d_dus = _lanes(du, W)
    all(isnothing, d_dus) && return nothing
    Bramble._csr_forward!(run!, d_dus, _lanes(u, W), _lanes(nzval, W), rowptr.val, colval.val,
        perm.val, nzval.val, u.val)
    return nothing
end

@inline function Bramble._augmented_csr(::R, config, hook::Symbol, func, du, rowptr, colval, perm,
        nzval, u) where {R}
    _entered!(hook)
    W = Val(EnzymeRules.width(config))
    live = !all(isnothing, _lanes(du, W))
    u_live = live && !all(isnothing, _lanes(u, W))
    nz_live = live && !all(isnothing, _lanes(nzval, W))
    # `overwritten` counts `func` first: `nzval` is entry 6, `u` entry 7.
    ow = EnzymeRules.overwritten(config)
    cols = u_live ? Bramble._csr_columns(rowptr.val, colval.val, perm.val, length(u.val)) :
           nothing
    nz_tape = u_live && ow[6] ? copy(nzval.val) : nothing
    u_tape = nz_live && ow[7] ? copy(u.val) : nothing
    func.val(du.val, rowptr.val, colval.val, perm.val, nzval.val, u.val)
    return AugmentedReturn(nothing, nothing, (cols, nz_tape, u_tape))
end

@inline function Bramble._reverse_csr(run!::R, config, tape, du, rowptr, colval, perm, nzval,
        u) where {R}
    W = Val(EnzymeRules.width(config))
    d_dus = _lanes(du, W)
    if !all(isnothing, d_dus)
        cols, nz_tape, u_tape = tape
        Bramble._csr_reverse!(run!, d_dus, _lanes(u, W), _lanes(nzval, W), rowptr.val,
            colval.val, perm.val, something(nz_tape, nzval.val), something(u_tape, u.val), cols)
    end
    return nothing
end
