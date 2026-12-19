# A reverse rule for `Bramble._assemble_relation`, the forms of one relation of `constrained`
# (#1153).
#
# Enzyme's own reverse compiles one copy of the forms per facet and does not finish in
# practice; forward mode compiles the function once. The rule is the function's own call;
# its pullback takes one forward derivative of the function per float of the relation `r`
# (its datum, its Robin coefficient: the numbers `r` holds), the tangent a copy of `r` with
# that float one and every other zero, and contracts it with the cotangents of the matrix
# and the load. The relation's floats are the only inputs: the operators of a relation hold
# no data, and the space is not differentiated.

# The index sets of a composite closure carry no derivative. Enzyme's reverse mode, left
# to differentiate their loop, stops with an `EnzymeInternalError` at three components
# (#1508); the Dirichlet values and the rows stay active in `_composite_closure`.
# `_relation_ghosts!` loops over the components the same way and reads only meshes and
# relation keys, writing the integer vectors `ghosts` and `rel`. With a datum or a Robin
# coefficient that depends on the parameter it stopped the same way at two components
# (#1515). The values (`blocks`, `R`, `b`) stay active in `_relation_rows`.
# `_check_composite_ghosts` only compares the components' meshes; its loop over them gave
# three components an `EnzymeNoTypeError` on an integer phi (#1515).
# #1508 upstream: EnzymeAD/Enzyme.jl#3701
EnzymeRules.inactive(::typeof(Bramble._composite_structure), args...) = nothing
EnzymeRules.inactive(::typeof(Bramble._relation_ghosts!), args...) = nothing
EnzymeRules.inactive(::typeof(Bramble._check_composite_ghosts), args...) = nothing

@noinline function _throw_mesh_parameter()
    throw(
        ArgumentError(
        "reverse mode through `constrained` cannot differentiate the space of a relation, " *
        "which has a shadow of its own. That happens when a parameter reaches the mesh, " *
        "or when the differentiated function is annotated `Duplicated` (for example " *
        "DifferentiationInterface's `function_annotation = Enzyme.Duplicated`) and " *
        "captures the space. Annotate the function `Const` (`function_annotation = " *
        "Enzyme.Const`), or, for a parameter in the mesh, use forward mode.",
    ),
    )
end

@noinline function _throw_mutable_relation(r)
    throw(
        ArgumentError(
        "reverse mode through `constrained` cannot differentiate the relation on the " *
        "facet `$(r.name)`: its datum or coefficient captures an array or another mutable " *
        "object. Capture numbers instead (`g = p[1]` before the relation), or use " *
        "forward mode.",
    ),
    )
end

# The space is differentiated only if its shadow is not itself: a `Const`, or runtime
# activity's inactive data, a shadow that is the primal. A shadow of its own comes from a
# parameter in the mesh, or from a `Duplicated` function that captures the space; the rule
# cannot tell them apart, and dropping a mesh shadow would give wrong gradients.
# An `Active` value is the parameter itself.
_space_is_data(::Active, _) = false
_space_is_data(P::Annotation, W) = all(w -> _shadow(P, w) === nothing, 1:W)

# A relation reaches the rule as `Active` (an immutable of numbers) or `Const`; one that
# captures a mutable object is `Duplicated` or `MixedDuplicated`.
_check_relation(::Union{Const, Active}) = nothing
_check_relation(r::Annotation) = _throw_mutable_relation(r.val)

# `x` with each float replaced by `f(float, index)`, the floats counted in field order from
# `k`: a `Complex` is its two floats. Every other field is kept.
_remap_floats(f, x::AbstractFloat, k::Base.RefValue{Int}) = f(x, k[] += 1)
function _remap_floats(f, x::T, k::Base.RefValue{Int}) where {T}
    (fieldcount(T) == 0 || !_has_float(T)) && return x
    return ccall(:jl_new_structv, Any, (Any, Ptr{Any}, UInt32), T,
        Any[_remap_floats(f, getfield(x, i), k) for i in 1:fieldcount(T)], fieldcount(T))::T
end

# `_assemble_relation(P, r)` with `r`'s facet `(d, s)` and component `c` constants, the
# call inlined so that `_at_facet` and `_at_index` fold to the one branch they take. Called
# with `r`'s own facet and component, Enzyme's forward derivative compiles the forms of
# that facet alone, not the forms of every facet and component.
struct _AtFacet{d, s, c} end
_AtFacet(r) = _AtFacet{r.d, r.s, r.c}()

@inline function (::_AtFacet{d, s, c})(P, r) where {d, s, c}
    return @inline Bramble._assemble_relation(P,
        Bramble._FacetRelation(d, s, r.name, r.op, r.data, c))
end

# The cotangent of the relation `r`: the real inner product of each float's forward
# derivative of the matrix and the load with the matrix's and the load's cotangents.
function _relation_cotangent(config, func::_AtFacet, P, r, dR, db)
    mode = Enzyme.set_runtime_activity(Enzyme.Forward, EnzymeRules.runtime_activity(config))
    k = Ref(0)
    _remap_floats((x, _) -> x, r, k)
    n = k[]
    vals = zeros(n)
    for l in 1:n
        tangent = _remap_floats((x, i) -> i == l ? one(x) : zero(x), r, Ref(0))
        Ṙ, ḃ = only(Enzyme.autodiff(mode, Const(func), Duplicated, Const(P),
            Duplicated(r, tangent)))
        vals[l] = real(dot(nonzeros(Ṙ), nonzeros(dR))) + real(dot(ḃ, db))
    end
    return _remap_floats((x, i) -> oftype(x, vals[i]), r, Ref(0))
end

function EnzymeRules.augmented_primal(
        config::RevConfig,
        func::Const{typeof(Bramble._assemble_relation)},
        ::Type{RT},
        P::Annotation,
        r::Annotation
) where {RT}
    EnzymeRules.width(config) == 1 || _throw_batched("constrained", "reverse", EnzymeRules.width(config))
    _space_is_data(P, EnzymeRules.width(config)) || _throw_mesh_parameter()
    _check_relation(r)

    R, b = func.val(P.val, r.val)
    primal = EnzymeRules.needs_primal(config) ? (R, b) : nothing
    # The return's own cotangent accumulates in the shadows, and `reverse` reads it back off
    # the tape.
    shadow = RT <: Const ? nothing : (Enzyme.make_zero(R), Enzyme.make_zero(b))
    # The type is built from the return's annotation, the tape's type left open: the data
    # a function of a global, say, makes the return type abstract, and the concrete
    # `AugmentedReturn` of its values is no subtype of what Enzyme expects.
    ART = EnzymeRules.augmented_rule_return_type(typeof(config), RT, Any)
    return ART(primal, EnzymeRules.needs_shadow(config) ? shadow : nothing, shadow)::ART
end

function EnzymeRules.reverse(
        config::RevConfig,
        func::Const{typeof(Bramble._assemble_relation)},
        ::Type{RT},
        tape,
        P::Annotation,
        r::Annotation
) where {RT}
    if tape === nothing
        return (nothing, r isa Active ? _zero_bits(r.val) : nothing)
    end
    dR, db = tape
    # Behind a function barrier (`_AtFacet(r)` is known only at run time), so each
    # relation's forward derivative compiles when this rule first runs for it, and not
    # inside Enzyme's compile of the caller's reverse pass, which then held every facet of
    # every relation: under `CpuThreaded` that compile passed 10 GB on the one-sided
    # corner (#1507).
    r̄ = r isa Active ?
        Base.inferencebarrier(_relation_cotangent)(config, _AtFacet(r.val), P.val, r.val,
        dR, db)::typeof(r.val) : nothing
    # Enzyme's contract: a custom rule consumes the return cotangent it was handed.
    fill!(nonzeros(dR), zero(eltype(dR)))
    fill!(db, zero(eltype(db)))
    return (nothing, r̄)
end

# The rules for `Bramble._dense_block_solve`, `X = C⁻¹ B` and `x = C⁻¹ b` on one block of
# the ghosts that a conormal `∂ₙ(u; K)` couples (#1176). Enzyme has no derivative for
# LAPACK's `getrf`. Every tangent and adjoint solves against the primal's own LU: forward
# `Ẋ = C⁻¹(Ḃ − Ċ X)`, reverse `Λ = C⁻ᴴ X̄`, `B̄ += Λ`, `C̄ −= Λ Xᴴ`, and likewise for `x`.
# The reverse reads its own copies of `X` and `x` (#1185). The flag of `_nonsingular`
# passes through; a singular block gets zero tangents and cotangents, since its caller
# throws.

# The block's LU and `Bramble._dense_block_solve`'s result, solved on that LU.
function _block_primal(C, B, b)
    F = lu(C; check = false)
    Bramble._nonsingular(F, C) || return F, Bramble._dense_block_solve(C, B, b)
    return F, (F \ B, F \ b, true)
end

# `F \ (Ḃ − Ċ Y)` for one lane; a missing tangent is `nothing`.
function _block_tangent(F, Ċ, Ḃ, Y)
    rhs = Ḃ === nothing ? zero(Y) : copy(Ḃ)
    Ċ === nothing || mul!(rhs, Ċ, Y, -1, 1)
    return F \ rhs
end

function EnzymeRules.forward(
        config::FwdConfig,
        func::Const{typeof(Bramble._dense_block_solve)},
        ::Type{RT},
        C::Annotation,
        B::Annotation,
        b::Annotation
) where {RT}
    _entered!(:_dense_block_solve)
    F, (X, x, ok) = _block_primal(C.val, B.val, b.val)
    RT <: Const && return EnzymeRules.needs_primal(config) ? (X, x, ok) : nothing
    W = EnzymeRules.width(config)
    shadows = ntuple(Val(W)) do w
        ok || return (zero(X), zero(x), ok)
        Ċ = _shadow(C, w)
        return (_block_tangent(F, Ċ, _shadow(B, w), X),
            _block_tangent(F, Ċ, _shadow(b, w), x), ok)
    end
    return _forward_result(config, RT, (X, x, ok), W == 1 ? only(shadows) : shadows)
end

function EnzymeRules.augmented_primal(
        config::RevConfig,
        func::Const{typeof(Bramble._dense_block_solve)},
        ::Type{RT},
        C::Annotation,
        B::Annotation,
        b::Annotation
) where {RT}
    EnzymeRules.width(config) == 1 || _throw_batched("constrained", "reverse", EnzymeRules.width(config))
    _entered!(:_dense_block_solve)
    F, (X, x, ok) = _block_primal(C.val, B.val, b.val)
    primal = EnzymeRules.needs_primal(config) ? (X, x, ok) : nothing
    # The return's own cotangent accumulates in the shadows, and `reverse` reads it back off
    # the tape.
    shadow = RT <: Const ? nothing : (zero(X), zero(x), ok)
    tape = (F, copy(X), copy(x), shadow)
    needs_shadow = EnzymeRules.needs_shadow(config)
    return AugmentedReturn(primal, needs_shadow ? shadow : nothing, tape)
end

# `C̄ −= Λ Yᴴ`. The caller mixes real and complex blocks and data on purpose (`Tg` in
# `_block_solve`), so a real `C̄` can meet a complex product: it takes the real part.
function _subtract_outer!(C̄, Λ, Y)
    if eltype(C̄) <: Real && !(eltype(Λ) <: Real && eltype(Y) <: Real)
        C̄ .-= real.(Λ * Y')
    else
        mul!(C̄, Λ, Y', -1, 1)
    end
    return nothing
end

function EnzymeRules.reverse(
        config::RevConfig,
        func::Const{typeof(Bramble._dense_block_solve)},
        ::Type{RT},
        tape,
        C::Annotation,
        B::Annotation,
        b::Annotation
) where {RT}
    F, X, x, shadow = tape
    shadow === nothing && return (nothing, nothing, nothing)
    X̄, x̄, ok = shadow
    ok || return (nothing, nothing, nothing)
    Λ, λ = F' \ X̄, F' \ x̄
    C̄, B̄, b̄ = _shadow(C, 1), _shadow(B, 1), _shadow(b, 1)
    B̄ === nothing || _accumulate_shadow!(B.val, B̄, Λ)
    b̄ === nothing || _accumulate_shadow!(b.val, b̄, λ)
    if C̄ !== nothing
        _subtract_outer!(C̄, Λ, X)
        _subtract_outer!(C̄, λ, x)
    end
    # Enzyme's contract: a custom rule consumes the return cotangent it was handed.
    fill!(X̄, zero(eltype(X̄)))
    fill!(x̄, zero(eltype(x̄)))
    return (nothing, nothing, nothing)
end
