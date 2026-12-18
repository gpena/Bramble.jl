# The rules that let Enzyme's reverse mode differentiate `kronecker_operator` built inside
# the differentiated function, the form's coefficients the parameters (#1524).

# The operator's constructor checks every factor of every term against the grid, a loop
# over a tuple of terms of different types that only throws. Enzyme's type analysis fails
# on that loop in the ghost build (`IllegalTypeAnalysisException`).
EnzymeRules.inactive(::typeof(Bramble._kron_check_terms), args...) = nothing

@noinline function _throw_kron_mesh_parameter()
    throw(
        ArgumentError(
        "reverse mode through `kronecker_operator` on a ghost form cannot differentiate " *
        "its mesh, which has a shadow of its own. That happens when a parameter reaches " *
        "the mesh, or when the differentiated function is annotated `Duplicated` and " *
        "captures the space. Annotate the function `Const`, or, for a parameter in the " *
        "mesh, use forward mode.",
    ),
    )
end

# The padded 1D ghost space of one axis (`_ghost_kron_axis_space`): Enzyme's own reverse of
# it segfaults. The rule runs the primal and gives the space a zero shadow, so no cotangent
# reaches the mesh; a mesh with a shadow of its own (`_space_is_data`, relations.jl) is
# refused rather than given a zero gradient. A batch of width `W` gets `W` zero shadows.
# Forward mode keeps Enzyme's own derivative, which carries a parameter in the mesh.
function EnzymeRules.augmented_primal(
        config::RevConfig,
        func::Const{typeof(Bramble._ghost_kron_axis_space)},
        ::Type{RT},
        G::Annotation,
        d::Annotation
) where {RT}
    W = EnzymeRules.width(config)
    _space_is_data(G, W) || _throw_kron_mesh_parameter()
    S = func.val(G.val, d.val)
    primal = EnzymeRules.needs_primal(config) ? S : nothing
    shadow = if !EnzymeRules.needs_shadow(config)
        nothing
    elseif W == 1
        Enzyme.make_zero(S)
    else
        ntuple(_ -> Enzyme.make_zero(S), Val(W))
    end
    ART = EnzymeRules.augmented_rule_return_type(typeof(config), RT, Nothing)
    return ART(primal, shadow, nothing)
end

function EnzymeRules.reverse(
        config::RevConfig,
        func::Const{typeof(Bramble._ghost_kron_axis_space)},
        ::Type{RT},
        tape,
        G::Annotation,
        d::Annotation
) where {RT}
    return (nothing, nothing)
end
