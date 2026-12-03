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
# (the MethodInstances those trees invalidate), then each owned tree.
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

owned = empty(trees)
for t in trees
    t.method === nothing && continue
    startswith(string(_owner_module(t.method)), "Bramble") && push!(owned, t)
end

loaded_after = any(k -> k.name == ARGS[1], keys(Base.loaded_modules))
println("TRIGGER_LOADED=", !_LOADED_BEFORE && loaded_after)
println("TRIGGER_OWNED_TREES=", length(owned))
println("TRIGGER_OWNED_INVALIDATED=", sum(SnoopCompile.countchildren, owned; init = 0))
for t in owned
    println(t)
end

end # module QualityInvalidationsTriggerSnoopTests
