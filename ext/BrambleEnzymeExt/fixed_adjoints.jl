# fixed_adjoints.jl: the Enzyme-typed drivers of the fixed reverse and forward rules for the
# inner products (`_batch_dot`, `_batch_dot_masked`), the compressed-row product
# (`_batch_csr_spmv!`) and the Kronecker lines (`_batch_kron_lines!`). A driver reads the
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
# to pull back. The compressed-row and Kronecker mathematics is the header of its section in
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

# --- Kronecker lines ---------------------------------------------------------------------- #

# The derivative lane `w` of a scalar or a tuple of scalars: `nothing` for a `Const`, the
# tangent of a `Duplicated` (forward) otherwise. Never compared with the primal, as
# `_shadow` compares arrays: a tangent may equal its value.
@inline _scalar_lane(::Const, ::Int) = nothing
@inline _scalar_lane(::Active, ::Int) = nothing
@inline _scalar_lane(x::Union{Duplicated, DuplicatedNoNeed}, ::Int) = x.dval
@inline _scalar_lane(x::Union{BatchDuplicated, BatchDuplicatedNoNeed}, w::Int) = x.dval[w]

# One lane's `Active` derivatives returned from a reverse rule: the value at width 1, a
# tuple of lanes otherwise.
@inline _active_return(d::Tuple, ::Val{1}) = only(d)
@inline _active_return(d::Tuple, ::Val) = d

function Bramble._forward_kron(run!::R, kron!::P, config, hook::Symbol, y, terms, cs, x, β,
        ss, lines, m) where {R, P}
    _entered!(hook)
    W = Val(EnzymeRules.width(config))
    t = Bramble._kron_unref_terms(terms.val[])
    d_ts = Bramble._kron_shadow_terms(_lanes(terms, W))
    d_ys = _lanes(y, W)
    d_βs = ntuple(w -> _scalar_lane(β, w), W)
    y0 = all(isnothing, d_ys) || all(isnothing, d_βs) ? nothing : copy(y.val)
    kron!(y.val, t, cs.val, x.val, β.val, ss, lines, m)
    for w in 1:EnzymeRules.width(config)
        dy = d_ys[w]
        dy === nothing && continue
        dx = _shadow(x, w)
        if dx === nothing
            kron!(dy, (), (), x.val, β.val, ss, lines, m)
        else
            kron!(dy, t, cs.val, dx, β.val, ss, lines, m)
        end
        dc = _scalar_lane(cs, w)
        dc === nothing || kron!(dy, t, dc, x.val, true, ss, lines, m)
        dβ = d_βs[w]
        dβ === nothing || Bramble._kron_axpy!(run!, dy, dβ, y0)
        dt = d_ts[w]
        dt === nothing ||
            Bramble._kron_factor_tangents!(kron!, dy, t, dt, cs.val, x.val, ss, lines, m)
    end
    return nothing
end

function Bramble._augmented_kron(::R, kron!::P, config, hook::Symbol, y, terms, cs, x, β, ss,
        lines, m, xi::Int) where {R, P}
    _entered!(hook)
    W = Val(EnzymeRules.width(config))
    t = Bramble._kron_unref_terms(terms.val[])
    live = !all(isnothing, _lanes(y, W))
    x_read = cs isa Active || Bramble._kron_lanes_shadowed(t,
        Bramble._kron_shadow_terms(_lanes(terms, W)))
    x_tape = live && x_read && EnzymeRules.overwritten(config)[xi] ? copy(x.val) : nothing
    y_old = live && β isa Active ? copy(y.val) : nothing
    adj = live && !all(isnothing, _lanes(x, W)) ? Bramble._kron_adjoint_terms(t) : nothing
    kron!(y.val, t, cs.val, x.val, β.val, ss, lines, m)
    return (adj, x_tape, y_old)
end

function Bramble._reverse_kron(run!::R, kron!::P, config, tape, y, terms, cs, x, β, ss, lines,
        m) where {R, P}
    V = Val(EnzymeRules.width(config))
    adj, x_tape, y_old = tape
    t = Bramble._kron_unref_terms(terms.val[])
    xv = something(x_tape, x.val)
    c̄ = map(c -> zero(c), cs.val)
    β̄ = zero(β.val)
    lanes = ntuple(V) do w
        dy = _shadow(y, w)
        dy === nothing && return (c̄, β̄)
        dx = _shadow(x, w)
        dx === nothing || kron!(dx, adj, map(conj, cs.val), dy, true, ss, lines, m)
        dc = cs isa Active ?
             Bramble._kron_coefficient_adjoints(run!, kron!, t, dy, xv, ss, lines, m) : c̄
        db = β isa Active ? Bramble._kron_dot(run!, y_old, dy) : β̄
        dt = _shadow(terms, w)
        dt === nothing || Bramble._kron_factor_adjoints!(run!, kron!, t,
            Bramble._kron_unref_terms(dt[]), cs.val, dy, xv, ss, lines, m)
        kron!(dy, (), (), dy, conj(β.val), ss, lines, m)
        return (convert(typeof(c̄), dc), db)
    end
    d_cs = cs isa Active ? _active_return(map(first, lanes), V) : nothing
    d_β = β isa Active ? _active_return(map(last, lanes), V) : nothing
    return (d_cs, d_β)
end
