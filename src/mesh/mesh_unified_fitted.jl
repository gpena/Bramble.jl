# mesh_unified_fitted.jl
#
# The fitted grid of a polygon or level-set domain on a unified `Mesh` (gpena/Bramble.jl#787):
# the grid lines are closed on plain vectors before the mesh exists, through a method of
# `_close_axes` for a non-empty tuple of regions.
#
# See also: `mesh_unified.jl`, `polygon_spaces`
