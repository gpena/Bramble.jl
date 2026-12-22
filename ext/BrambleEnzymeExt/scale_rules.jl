# scale_rules.jl: the rules for the `y = β y` step of a five-argument `mul!`, which is
# `_scale_only!(y, β)` (src/assembly/rank_one.jl) for the plain matrix-free product, the idle
# rows of a `KroneckerBlockOperator` and a `RankOneUpdate` at `α = 0`, and
# `_kron_line_init!(y, β, off, m)` (src/assembly/kronecker_kernels.jl) on each line of a
# `KroneckerLinearOperator` under `CpuSerial` and `CpuThreaded` (#1622).
#
# At `β = 0` both overwrite `y` without reading it, so that a `NaN` in `y` does not survive,
# and Enzyme's own derivative of that branch loses `y_new`'s dependence on `β`, which is
# `y_old` (`dβ = 0`). The rules keep the primal as it is and add that term: forward, each
# lane's tangent becomes `β̇ y_old + β ẏ`; reverse, `dβ += ⟨y_old, ȳ⟩`, conjugated as
# `_kron_dot` is (the real part for a real `β`), then `ȳ ← conj(β) ȳ`. `y_old` is copied only
# when `β` carries a derivative, and a `NaN` in it gives a `NaN` derivative, as ForwardDiff
# does. The shadow is scaled by the primal function itself, so it takes the same branch.
#
# Only a floating-point `β` reaches the rules. A `Bool` or an integer one, as in every
# three-argument `mul!` (`β = false`), carries no derivative and keeps Enzyme's own code.

const _ScaleOnly = typeof(Bramble._scale_only!)
const _LineInit = typeof(Bramble._kron_line_init!)
const _ScaleStep = Union{_ScaleOnly, _LineInit}
const _ScaleBeta = Annotation{<:Union{AbstractFloat, Complex{<:AbstractFloat}}}

# The entries of `y` the step scales: all of them, or line `off + 1:off + m`.
@inline _scaled_part(::_ScaleOnly, y) = y
@inline _scaled_part(::_LineInit, y, off::Int, m::Int) = view(y, (off + 1):(off + m))

# `⟨y_old, ȳ⟩`, the real part for a real `β`.
function _scale_cotangent(β::T, yold, ȳ) where {T}
    s = dot(yold, ȳ)
    return convert(T, T <: Real ? real(s) : s)
end

function EnzymeRules.forward(config::FwdConfig, func::Const{<:_ScaleStep}, ::Type{RT},
        y::Annotation{<:AbstractArray}, β::_ScaleBeta, rest::Annotation{Int}...) where {RT}
    _entered!(:scale_step)
    W = Val(EnzymeRules.width(config))
    f = func.val
    r = map(a -> a.val, rest)
    d_ys = _lanes(y, W)
    d_βs = ntuple(w -> _scalar_lane(β, w), W)
    y0 = all(isnothing, d_ys) || all(isnothing, d_βs) ? nothing :
         copy(_scaled_part(f, y.val, r...))
    f(y.val, β.val, r...)
    for w in 1:EnzymeRules.width(config)
        dy = d_ys[w]
        dy === nothing && continue
        f(dy, β.val, r...)
        dβ = d_βs[w]
        dβ === nothing || (_scaled_part(f, dy, r...) .+= dβ .* y0)
    end
    return _forward_result(config, RT, y.val, y isa Const ? nothing : y.dval)
end

function EnzymeRules.augmented_primal(config::RevConfig, func::Const{<:_ScaleStep},
        ::Type{RT}, y::Annotation{<:AbstractArray}, β::_ScaleBeta,
        rest::Annotation{Int}...) where {RT}
    _entered!(:scale_step)
    W = Val(EnzymeRules.width(config))
    f = func.val
    r = map(a -> a.val, rest)
    live = !all(isnothing, _lanes(y, W))
    y_old = live && β isa Active ? copy(_scaled_part(f, y.val, r...)) : nothing
    f(y.val, β.val, r...)
    p = EnzymeRules.needs_primal(config) ? y.val : nothing
    s = !EnzymeRules.needs_shadow(config) ? nothing :
        y isa Const ? _constant_shadow(config, y.val) : y.dval
    return AugmentedReturn(p, s, y_old)
end

function EnzymeRules.reverse(config::RevConfig, func::Const{<:_ScaleStep}, ::Type{RT}, y_old,
        y::Annotation{<:AbstractArray}, β::_ScaleBeta, rest::Annotation{Int}...) where {RT}
    V = Val(EnzymeRules.width(config))
    f = func.val
    r = map(a -> a.val, rest)
    lanes = ntuple(V) do w
        dy = _shadow(y, w)
        dy === nothing && return zero(β.val)
        db = y_old === nothing ? zero(β.val) :
             _scale_cotangent(β.val, y_old, _scaled_part(f, dy, r...))
        f(dy, conj(β.val), r...)
        # The tape reaches the rule uninferred: the assert keeps the return concrete.
        return db::typeof(β.val)
    end
    d_β = β isa Active ? _active_return(lanes, V) : nothing
    return (nothing, d_β, map(_ -> nothing, rest)...)
end

# A `RankOneUpdate`'s product at `α = 0` returns `β Y` through `_rank_one_alpha_zero!`
# (src/assembly/rank_one.jl) and never forms `K X`, so Enzyme loses `Y_new`'s dependence on
# `α`, which is `K X` (#1623). The rules below run the `β` step through the rules above and
# add that term: forward, each lane's tangent gains `α̇ K X`; reverse, `dα += ⟨K X, Ȳ⟩`,
# conjugated as `dβ` is, read before the `β` step scales `Ȳ`. `K X` is formed only when `α`
# and `Y` both carry a derivative, and a lane whose `α̇` is zero adds nothing, so an `Inf`
# in `X` leaves its tangent as ForwardDiff does. Every other argument gets nothing: its term
# carries a factor `α = 0`. As for `β`, a `Bool` or integer `α` keeps Enzyme's own code.

const _AlphaZero = typeof(Bramble._rank_one_alpha_zero!)

# `K X` for the operator `_rank_one_mul!` reads from these arguments.
function _rank_one_kx(Y, A′, f, σ, wdot, wadd, X)
    return Bramble._rank_one_mul!(similar(Y), A′, f, σ, wdot, wadd, X, true, false)
end

# The `β` step's annotation: a `Bool` or integer `β` never carries a derivative, and as a
# float it scales `Y` the same way, so the rules above take it.
_float_beta(β::_ScaleBeta) = β
_float_beta(β::Annotation) = Const(float(β.val))

# What an argument other than `α` and `β` gets back: zero if it is `Active`.
_no_cotangent(a::Active, V::Val) = _active_return(ntuple(_ -> zero(a.val), V), V)
_no_cotangent(_, ::Val) = nothing

function EnzymeRules.forward(config::FwdConfig, ::Const{<:_AlphaZero}, ::Type{RT},
        Y::Annotation{<:AbstractVecOrMat}, A′::Annotation, f::Annotation, σ::Annotation,
        wdot::Annotation, wadd::Annotation, X::Annotation, α::_ScaleBeta,
        β::Annotation{<:Number}) where {RT}
    _entered!(:rank_one_alpha_zero)
    W = Val(EnzymeRules.width(config))
    d_Ys = _lanes(Y, W)
    # A zero `α̇` stands for no tangent: `0 * Inf` in `K X` would give a `NaN`.
    d_αs = ntuple(w -> (d = _scalar_lane(α, w); d === nothing || iszero(d) ? nothing : d), W)
    KX = all(isnothing, d_Ys) || all(isnothing, d_αs) ? nothing :
         _rank_one_kx(Y.val, A′.val, f.val, σ.val, wdot.val, wadd.val, X.val)
    res = EnzymeRules.forward(config, Const(Bramble._scale_only!), RT, Y, _float_beta(β))
    for w in 1:EnzymeRules.width(config)
        dY, dα = d_Ys[w], d_αs[w]
        dY === nothing || dα === nothing || (dY .+= dα .* KX)
    end
    return res
end

function EnzymeRules.augmented_primal(config::RevConfig, ::Const{<:_AlphaZero}, ::Type{RT},
        Y::Annotation{<:AbstractVecOrMat}, A′::Annotation, f::Annotation, σ::Annotation,
        wdot::Annotation, wadd::Annotation, X::Annotation, α::_ScaleBeta,
        β::Annotation{<:Number}) where {RT}
    _entered!(:rank_one_alpha_zero)
    W = Val(EnzymeRules.width(config))
    live = !all(isnothing, _lanes(Y, W))
    KX = live && α isa Active ?
         _rank_one_kx(Y.val, A′.val, f.val, σ.val, wdot.val, wadd.val, X.val) : nothing
    aug = EnzymeRules.augmented_primal(config, Const(Bramble._scale_only!), RT, Y,
        _float_beta(β))
    return AugmentedReturn(aug.primal, aug.shadow, (aug.tape, KX))
end

function EnzymeRules.reverse(config::RevConfig, ::Const{<:_AlphaZero}, ::Type{RT}, tape,
        Y::Annotation{<:AbstractVecOrMat}, A′::Annotation, f::Annotation, σ::Annotation,
        wdot::Annotation, wadd::Annotation, X::Annotation, α::_ScaleBeta,
        β::Annotation{<:Number}) where {RT}
    V = Val(EnzymeRules.width(config))
    β_tape, KX = tape
    lanes = ntuple(V) do w
        dY = _shadow(Y, w)
        d = dY === nothing || KX === nothing ? zero(α.val) : _scale_cotangent(α.val, KX, dY)
        return d::typeof(α.val)
    end
    # `nothing` for a `Bool` or integer `β`, which the rules above see as a `Const` float.
    d_β = EnzymeRules.reverse(config, Const(Bramble._scale_only!), RT, β_tape, Y,
        _float_beta(β))[2]
    d_α = α isa Active ? _active_return(lanes, V) : nothing
    rest = map(a -> _no_cotangent(a, V), (A′, f, σ, wdot, wadd, X))
    return (nothing, rest..., d_α, d_β)
end
