# Reduction of gpena/Bramble.jl#1168 with no Bramble in it. A reverse rule's derivative is
# lost when the function marked `inactive` builds a value that holds the active data, and an
# `===` check against that value lets the compiler read the active data from it.
#
# `make_plan` is marked inactive, as Bramble marks `_mf_plan`, yet the plan holds the form by
# value, `c` included. `product!` checks `plan.form === a`, a field-by-field comparison for
# immutables. Once it passes, the compiler may load `a`'s fields from the plan instead. With
# `run_inl!` inlined, the `Ref` handed to the rule is built from those loads, so the
# derivative the rule writes into the `Ref`'s shadow goes to the plan, which Enzyme treats
# as constant: the gradient is 0. With the check removed, `run_out!` out of line, or
# `make_plan` left active, it is 12.6.
#
# This follows from the `inactive` annotation, so it is Bramble's to fix, not Enzyme's.
#
# Run with Enzyme in an environment on the load path:
#
#     julia --threads=1 docs/notes/internals/ad_reductions/1168_inactive_plan_alias.jl

using Enzyme
import Enzyme.EnzymeRules: augmented_primal, reverse, AugmentedReturn, RevConfig, inactive
struct Space
    x::Vector{Float64}
end
struct Ast
    c::Float64
end
struct Form{A}
    Wu::Space
    Wv::Space
    ast::A
end
struct Plan{F}
    n::Int
    form::F
end
make_plan(a) = Plan(4, a)
inactive(::typeof(make_plan), args...) = nothing
struct Op{F, P}
    form::F
    plan::P
end

@noinline g!(y::Vector{Float64}, r::Base.RefValue) = (y[1] = 3.0 * r[][3].c * r[][1].x[1]; nothing)
function augmented_primal(::RevConfig, ::Const{typeof(g!)}, ::Type{<:Const}, y::Duplicated, r::Annotation)
    g!(y.val, r.val)
    return AugmentedReturn(nothing, nothing, nothing)
end
function reverse(::RevConfig, ::Const{typeof(g!)}, ::Type{<:Const}, tape, y::Duplicated, r::Annotation)
    d = r isa MixedDuplicated ? r.dval[] : r.dval
    Wu, Wv, a = d[]
    ccall(:jl_set_nth_field, Cvoid, (Any, Csize_t, Any), d, 0,
        (Wu, Wv, Ast(a.c + 3.0 * y.dval[1] * r.val[][1].x[1])))
    y.dval[1] = 0.0
    return (nothing, nothing)
end

@inline run_inl!(y, a) = g!(y, Ref((a.Wu, a.Wv, a.ast)))
@noinline run_out!(y, a) = g!(y, Ref((a.Wu, a.Wv, a.ast)))
fallback!(y, a) = (y[1] = 3.0 * a.ast.c * a.Wu.x[1]; nothing)
@inline function product!(y, plan, a, run, check)
    check && (plan.form === a || return fallback!(y, a))
    run(y, a)
    return nothing
end
@noinline apply!(y, op, run, check) = product!(y, op.plan, op.form, run, check)

const W = Space([1.0])
# d/dc (3c)² = 18c = 12.6 at 0.7.
for check in (true, false), (rname, run) in (("inline", run_inl!), ("noinline", run_out!))

    f = c -> (a = Form(W, W, Ast(c[1])); op = Op(a, make_plan(a)); y = [0.0];
        apply!(y, op, run, check); y[1]^2)
    g = try
        only(Enzyme.gradient(set_runtime_activity(Enzyme.Reverse), Const(f), [0.7]))
    catch e
        sprint(showerror, e)[1:min(end, 140)]
    end
    println("check=$check $rname: enzyme=", g, " exact=", 18 * 0.7)
end
