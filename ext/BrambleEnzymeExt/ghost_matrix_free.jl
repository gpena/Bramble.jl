# The reverse rule for the ghost matrix-free product, `mul!(y, op, x, α, β)` with
# `op::GhostMatrixFreeOperator` (gpena/Bramble.jl#1525). Reached through a dynamic call (`*`
# on an operator Enzyme cannot infer), `mul!`'s own body breaks Enzyme's split-mode tape:
# an "Illegal calling convention fixup" with the `busy` guard's try/finally, a segfault
# without it (EnzymeAD/Enzyme.jl#2798). This rule keeps the body out of that tape. Its
# primal is `mul!` itself, guard included, and its tape a boxed Julia object; the reverse
# differentiates the body (`Bramble._ghost_mf_mul!`) in a nested combined-mode `autodiff`,
# the mode an inferred call already passes in, holding `busy` as `mul!` does.
#
# The nested call differentiates the one branch the product takes (`_ghost_mf_route_mul!`),
# not the whole body: `autodiff` compiles at inference, so a body holding every branch made
# Enzyme compile all of them, each runner's split thunks too, for 90 to 120 minutes and 8
# to 9 GB a policy (gpena/Bramble.jl#1543). The branch reaches `_ghost_mf_lane` as a `Val`
# built at run time, so inference stops there and a gradient compiles only that branch.

# The reverse pass reads copies of `y` before the product (`nothing` for a constant `y`)
# and of `x`. `x` is always copied. The product overwrites it when it shares memory with
# `y` (`mul!(x, op, x, α, β)`, or overlapping views), and a caller may overwrite the memory
# behind a view after the call, which `overwritten` does not flag, since the view itself
# is unchanged. One copy costs far less than the product. `op` is not copied, as the
# product reads only what is fixed when it is built (the form, mask and walk); its padded
# buffers are scratch the nested call fills again.
function EnzymeRules.augmented_primal(
        config::RevConfig,
        func::Const{typeof(mul!)},
        ::Type{RT},
        y::Annotation{<:AbstractVector},
        op::Annotation{<:Bramble.GhostMatrixFreeOperator},
        x::Annotation{<:AbstractVector},
        α::Annotation{<:Number},
        β::Annotation{<:Number}
) where {RT}
    W = EnzymeRules.width(config)
    W == 1 || !(α isa Active || β isa Active) || _throw_batched("mul!", "reverse", W)
    _entered!(:ghost_matrix_free_mul)
    yd, xd = Bramble._mf_data(y.val), Bramble._mf_data(x.val)
    yold = y isa Const ? nothing : copy(yd)
    xc = copy(xd)
    func.val(y.val, op.val, x.val, α.val, β.val)
    primal = EnzymeRules.needs_primal(config) ? y.val : nothing
    shadow = EnzymeRules.needs_shadow(config) ? y.dval : nothing
    # The tape's type is left open, so Enzyme keeps a pointer to it, not its fields.
    ART = EnzymeRules.augmented_rule_return_type(typeof(config), RT, Any)
    return ART(primal, shadow, (yold, xc))::ART
end

# The operator's annotation in one lane's nested `autodiff`. A constant operator still needs
# a shadow when `x` is active: the product carries `x` through the operator's own padded
# buffers, and in a `Const` those hold no derivative, so the gradient in `x` would be zero.
# That shadow is zero, and what the nested call adds to it is dropped.
_operator_lane(op, dop, ::Nothing) = dop === nothing ? Const(op) : Duplicated(op, dop)
_operator_lane(op, dop, dx) = Duplicated(op, dop === nothing ? Enzyme.make_zero(op) : dop)

# Per lane: the cotangent `ȳ` of `y` after the product leaves the shadow, the nested
# `autodiff` takes it back through the body to `y` before it (`β ȳ`), `op` and the copy of
# `x`, and the shadows get those back. The copy has its own zeroed shadow `x̄`, of its type
# (a view's copy is a `Vector`), added into the lane's shadow of `x` afterwards; the adds
# commute, so shadows of `y` and `x` sharing memory each get their part. A lane without a
# shadow of `x` (`_lanes` gives `nothing`) passes it as a `Const`, and one without a
# shadow of `op` passes what `_operator_lane` gives, so no derivative lands in a primal.
# At `β = 0` the product overwrites `y` without reading it, so the nested call returns no
# `dβ`; the lane takes `⟨y_old, ȳ⟩` instead, from `ȳ` before the nested call overwrites it
# (gpena/Bramble.jl#1595). A `NaN` in `y_old` gives a `NaN` there, as ForwardDiff does.
function EnzymeRules.reverse(
        config::RevConfig,
        func::Const{typeof(mul!)},
        ::Type{RT},
        tape,
        y::Annotation{<:AbstractVector},
        op::Annotation{<:Bramble.GhostMatrixFreeOperator},
        x::Annotation{<:AbstractVector},
        α::Annotation{<:Number},
        β::Annotation{<:Number}
) where {RT}
    W = Val(EnzymeRules.width(config))
    yold, xc = tape
    mode = Enzyme.set_runtime_activity(Enzyme.Reverse, EnzymeRules.runtime_activity(config))
    αA = α isa Active ? Active(α.val) : Const(α.val)
    βA = β isa Active ? Active(β.val) : Const(β.val)
    dα = α isa Active ? zero(α.val) : nothing
    dβ = β isa Active ? zero(β.val) : nothing
    ys, ops, xs = _lanes(y, W), _lanes(op, W), _lanes(x, W)
    Threads.atomic_cas!(op.val.busy, false, true) && Bramble._throw_ghost_mf_busy()
    try
        for k in eachindex(ys)
            ys[k] === nothing && continue
            dy = Bramble._mf_data(ys[k])
            ȳ = copy(dy)
            dβ0 = β isa Active && iszero(β.val) ? _beta_cotangent(β.val, yold, ȳ) : nothing
            fill!(dy, zero(eltype(dy)))
            opA = _operator_lane(op.val, ops[k], xs[k])
            x̄ = xs[k] === nothing ? nothing : zero(xc)
            xA = x̄ === nothing ? Const(xc) : Duplicated(xc, x̄)
            route = Base.inferencebarrier(Val(Bramble._ghost_mf_route(op.val, xc)))
            d = _ghost_mf_lane(route, mode, Duplicated(copy(yold), ȳ), opA, xA, αA, βA)
            dy .+= ȳ
            x̄ === nothing || (Bramble._mf_data(xs[k]) .+= x̄)
            # The nested call's result is not inferred: the asserts keep the returns concrete.
            α isa Active && (dα += d[5]::typeof(α.val))
            β isa Active && (dβ += something(dβ0, d[6])::typeof(β.val))
        end
    finally
        op.val.busy[] = false
    end
    return (nothing, nothing, nothing, dα, dβ)
end

# One lane's nested reverse of branch `route` of the product. Called dynamically: its
# `autodiff` is compiled at the first call on each branch, not with the rule.
@noinline function _ghost_mf_lane(route::Val, mode, ys, opA, xA, αA, βA)
    return only(Enzyme.autodiff(mode, Const(Bramble._ghost_mf_route_mul!), Const,
        Const(route), ys, opA, xA, αA, βA))
end

# `⟨y_old, ȳ⟩`, conjugated as the Kronecker rules' `_kron_dot` is, in the type of `β`: a
# real `β` takes its real part.
function _beta_cotangent(β::T, yold, ȳ) where {T}
    s = dot(yold, ȳ)
    return convert(T, T <: Real ? real(s) : s)
end

# The forward rule for the same product, for any `β`: Enzyme registers a rule for `mul!` on
# this operator once a method intersects the call, so a constant `β`, as in every
# `mul!(y, op, x)` and `op * x`, must be taken here too, or the call throws a `MethodError`.
# The rule runs the nested forward `autodiff` of the branch the product takes, held under
# `busy` as the reverse is. At `β = 0` the product overwrites `y` without reading it, so the
# tangent misses `β̇ y_old` (#1595), and a lane whose `β̇` is nonzero gets it added. A lane
# with `β̇ = 0` adds nothing, so a `NaN` in `y` stays out of its tangent, as in ForwardDiff.
# Lanes run one at a time. Each starts from `y` as it was before the product, so with two
# lanes or more the rule copies `y` and puts it back between them; a lane without a shadow
# of `y` is skipped, and with none the product runs alone.
function EnzymeRules.forward(
        config::FwdConfig,
        func::Const{typeof(mul!)},
        ::Type{RT},
        y::Annotation{<:AbstractVector},
        op::Annotation{<:Bramble.GhostMatrixFreeOperator},
        x::Annotation{<:AbstractVector},
        α::Annotation{<:Number},
        β::Annotation{<:Number}
) where {RT}
    W = Val(EnzymeRules.width(config))
    _entered!(:ghost_matrix_free_mul)
    (length(x.val) == size(op.val, 2) && length(y.val) == size(op.val, 1)) ||
        throw(DimensionMismatch("the matrix-free operator of size $(size(op.val)) cannot " *
                                "multiply a vector of length $(length(x.val)) into one of " *
                                "length $(length(y.val))"))
    yd, xd = Bramble._mf_data(y.val), Bramble._mf_data(x.val)
    Base.require_one_based_indexing(yd, xd)
    ys = _lanes(y, W)
    if all(isnothing, ys)
        func.val(y.val, op.val, x.val, α.val, β.val)
    else
        _ghost_mf_forward!(yd, xd, ys, op, x, α, β, config)
    end
    RT <: Const && return EnzymeRules.needs_primal(config) ? y.val : nothing
    return _forward_result(config, RT, y.val, y isa Const ? nothing : y.dval)
end

# The forward rule's lanes, under `busy`.
function _ghost_mf_forward!(yd, xd, ys, op, x, α, β, config)
    W = Val(EnzymeRules.width(config))
    ops, xs = _lanes(op, W), _lanes(x, W)
    keep = (!(β isa Const) && iszero(β.val)) || count(!isnothing, ys) > 1
    yold = keep ? copy(yd) : nothing
    mode = Enzyme.set_runtime_activity(Enzyme.Forward, EnzymeRules.runtime_activity(config))
    Threads.atomic_cas!(op.val.busy, false, true) && Bramble._throw_ghost_mf_busy()
    try
        ran = false
        for k in eachindex(ys)
            ys[k] === nothing && continue
            ran && copyto!(yd, yold)
            dy = Bramble._mf_data(ys[k])
            opA = _operator_lane(op.val, ops[k], xs[k])
            xA = xs[k] === nothing ? Const(xd) : Duplicated(xd, Bramble._mf_data(xs[k]))
            α̇ = _scalar_lane(α, k)
            αA = α̇ === nothing ? Const(α.val) : Duplicated(α.val, α̇)
            β̇ = _scalar_lane(β, k)
            βA = β̇ === nothing ? Const(β.val) : Duplicated(β.val, β̇)
            route = Base.inferencebarrier(Val(Bramble._ghost_mf_route(op.val, xd)))
            _ghost_mf_lane_forward(route, mode, Duplicated(yd, dy), opA, xA, αA, βA)
            β̇ === nothing || !iszero(β.val) || iszero(β̇) || (dy .+= β̇ .* yold)
            ran = true
        end
    finally
        op.val.busy[] = false
    end
    return nothing
end

# One lane's nested forward of branch `route` of the product, compiled at its first call on
# each branch as `_ghost_mf_lane` is.
@noinline function _ghost_mf_lane_forward(route::Val, mode, ys, opA, xA, αA, βA)
    Enzyme.autodiff(mode, Const(Bramble._ghost_mf_route_mul!), Const, Const(route), ys, opA,
        xA, αA, βA)
    return nothing
end
