module QualityInvalidationsTriggerSnoopTests

#===========================================================================#
# Run in a fresh process by invalidations.jl, with the package to load after
# Bramble as ARGS[1] (SciMLBase, AlgebraicMultigrid). Bramble loads first and
# `@snoop_invalidations` wraps the `using` of that package: what it
# invalidates in Bramble's compiled code is counted, the order
# invalidations_sciml_snoop.jl does not cover (#1416).
#
# Prints `TRIGGER_LOADED=<true|false>` (the package was not loaded before the
# snoop and is after it), `TRIGGER_OWNED_TREES=<n>` (trees whose triggering
# method is Bramble's or an extension's), `TRIGGER_OWNED_INVALIDATED=<n>`
# (the MethodInstances those trees invalidate), then each owned tree. The one
# tree `_is_exempt` names is left out and printed as `TRIGGER_EXEMPT=<tree>`.
#===========================================================================#

using Bramble
using SnoopCompileCore

const PKG = Symbol(ARGS[1])
const _LOADED_BEFORE = any(k -> k.name == ARGS[1], keys(Base.loaded_modules))

# Bound first: `@snoop_invalidations` assigns in a branch JET cannot see is always taken.
invalidations = nothing
invalidations = @snoop_invalidations begin
    @eval using $PKG
end

using SnoopCompile

trees = invalidation_trees(invalidations)

# On Julia 1.13 `t.method` can be a `Core.Binding`; `nothing` marks SnoopCompile's
# unknown-reason trees, which have no inserting method to blame.
_owner_module(m::Method) = m.module
_owner_module(b::Core.Binding) = b.globalref.mod

# SpecializedDeepcopy 0.3.1, which LinearSolve loads, brings compiled code that reduces an
# `AbstractArray` of unknown type with `eltype` and `promote_type`. Any package's `getindex` on
# its own array type invalidates that Base method and its caller, Bramble's for `VectorElement`
# too; 0.2.3 did not have it. Only that tree is exempt: a second backedge or any other method
# in it counts again.
const _EXEMPT_SIG = Tuple{typeof(getindex), AbstractArray, Base.SCartesianIndex2}
_is_mapreduce_impl(mi) = mi.def isa Method && mi.def.module === Base && mi.def.name === :mapreduce_impl
_only_mapreduce_impl(node) = _is_mapreduce_impl(node.mi) && all(_only_mapreduce_impl, node.children)
function _is_exempt(t)
    isempty(t.backedges) && length(t.mt_backedges) == 1 || return false
    sig, root = only(t.mt_backedges)
    return sig == _EXEMPT_SIG && _only_mapreduce_impl(root)
end

owned = empty(trees)
for t in trees
    t.method === nothing && continue
    startswith(string(_owner_module(t.method)), "Bramble") || continue
    _is_exempt(t) ? println("TRIGGER_EXEMPT=", t) : push!(owned, t)
end

loaded_after = any(k -> k.name == ARGS[1], keys(Base.loaded_modules))
println("TRIGGER_LOADED=", !_LOADED_BEFORE && loaded_after)
println("TRIGGER_OWNED_TREES=", length(owned))
println("TRIGGER_OWNED_INVALIDATED=", sum(SnoopCompile.countchildren, owned; init = 0))
for t in owned
    println(t)
end

end # module QualityInvalidationsTriggerSnoopTests
