# mesh_unified_consumers.jl
#
# The methods a consumer of a mesh (a space, an operator, the assembly walk) needs on the
# unified `Mesh` (gpena/Bramble.jl#787), its `MeshState` or the axis view `_AxisView`, where
# today's method is typed on `Mesh1D` or `MeshnD`. It is included after every source, so it
# extends what they define without editing them, and the old layout keeps its behaviour.
#
# See also: `mesh_unified.jl`

#------------------------------------------------------------------------------------------#
# The batch split (`utils/batch_split.jl`)
#------------------------------------------------------------------------------------------#

# The type of `_walk_mesh(Ωₕ)` for a mesh of type `T`: the state type is a parameter of the
# mesh, and a state is its own, so no `fieldtype` is read.
_batch_state_type(::Type{Mesh{D, S}}) where {D, S} = S
_batch_state_type(::Type{T}) where {T <: MeshState} = T

#------------------------------------------------------------------------------------------#
# Stencil spacings (`operators/difference.jl`)
#------------------------------------------------------------------------------------------#

# The averaged spacings of the axis, as `star_spacings` of a `Mesh1D` gives them.
@inline star_spacings(v::_AxisView) = StarSpacings(spacings(v))
