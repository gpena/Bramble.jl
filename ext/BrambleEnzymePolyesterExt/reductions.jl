# reductions.jl: Enzyme rules for the `CpuPolyester` reductions `_batch_dot` and
# `_batch_dot_masked` (ext/BramblePolyesterExt/batch_reductions.jl), whose weight is a
# `SeparableWeights`. Each rule takes `Duplicated` or `BatchDuplicated` arguments, the width
# from `EnzymeRules.width(config)`.
#
# The kernels and launchers are `Bramble._dot_tangents` and `Bramble._dot_adjoints!`
# (src/utils/adjoint_kernels.jl), the drivers `Bramble._forward_dot`, `Bramble._augmented_dot`
# and `Bramble._reverse_dot` (ext/BrambleEnzymeExt/fixed_adjoints.jl). Every derivative loop
# runs as a `@batch` over bands through `_batch_run!`, below, each band writing only its own
# entries: a forward band sums its share of every lane's tangent into its own row of
# `partials`, a reverse band adds into ū and v̄ at its own indices, and one more loop per
# weight factor gathers that factor's cotangent over the slice of the grid it owns.
#
# What crosses `@batch` in place of the weight and the mask is JuliaSIMD/Polyester.jl#173's:
# a captured struct that holds an array puts Polyester's argument box on the heap, 48 B per
# call. The weight goes as its factor vectors and each band rebuilds it with
# `Bramble._factor_weights`; a mask goes as the tuple of its word vectors
# (`Bramble._mask_chunks`), which `Bramble._mask_word` reads too.

const _DotFn = typeof(Bramble._batch_dot)
const _MaskedDotFn = typeof(Bramble._batch_dot_masked)

# The runner of every fixed rule of this extension: `f(args..., i)` for each `i in 1:n`, one
# `@batch` iteration apiece (the contract of src/utils/adjoint_kernels.jl).
@inline function _batch_run!(f::F, n::Int, args::Vararg{Any, N}) where {F, N}
    @batch for i in 1:n
        f(args..., i)
    end
    return nothing
end

# The `SeparableWeights` methods of `_batch_dot`.
function EnzymeRules.forward(config::FwdConfig, func::Const{_DotFn}, ::Type{RT},
        u::Annotation{<:AbstractVector}, w::Annotation{<:Bramble.SeparableWeights},
        v::Annotation{<:AbstractVector}) where {RT}
    return Bramble._forward_dot(_batch_run!, config, RT, :_batch_dot, func, u, w, v, nothing)
end

function EnzymeRules.augmented_primal(config::RevConfig, func::Const{_DotFn}, ::Type,
        u::Annotation{<:AbstractVector}, w::Annotation{<:Bramble.SeparableWeights},
        v::Annotation{<:AbstractVector})
    return Bramble._augmented_dot(_batch_run!, config, :_batch_dot, func, u, w, v, nothing)
end

function EnzymeRules.reverse(config::RevConfig, func::Const{_DotFn}, dret, tape,
        u::Annotation{<:AbstractVector}, w::Annotation{<:Bramble.SeparableWeights},
        v::Annotation{<:AbstractVector})
    Bramble._reverse_dot(_batch_run!, config, dret, tape, u, w, v, nothing)
    return (nothing, nothing, nothing)
end

# The `SeparableWeights` methods of `_batch_dot_masked`.
function EnzymeRules.forward(config::FwdConfig, func::Const{_MaskedDotFn}, ::Type{RT},
        u::Annotation{<:AbstractVector}, w::Annotation{<:Bramble.SeparableWeights},
        v::Annotation{<:AbstractVector}, mask::Annotation) where {RT}
    return Bramble._forward_dot(_batch_run!, config, RT, :_batch_dot_masked, func, u, w, v, mask)
end

function EnzymeRules.augmented_primal(config::RevConfig, func::Const{_MaskedDotFn}, ::Type,
        u::Annotation{<:AbstractVector}, w::Annotation{<:Bramble.SeparableWeights},
        v::Annotation{<:AbstractVector}, mask::Annotation)
    return Bramble._augmented_dot(_batch_run!, config, :_batch_dot_masked, func, u, w, v, mask)
end

function EnzymeRules.reverse(config::RevConfig, func::Const{_MaskedDotFn}, dret, tape,
        u::Annotation{<:AbstractVector}, w::Annotation{<:Bramble.SeparableWeights},
        v::Annotation{<:AbstractVector}, mask::Annotation)
    Bramble._reverse_dot(_batch_run!, config, dret, tape, u, w, v, mask)
    return (nothing, nothing, nothing, nothing)
end
