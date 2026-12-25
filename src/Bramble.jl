module Bramble

import Base: eltype, length
import Base: show, first, last, getindex, setindex!, iterate, size, firstindex, lastindex, axes, eachindex

using SparseArrays: SparseArrays, SparseMatrixCSC, spzeros, rowvals, nonzeros, nzrange, sparse, sparse!

using LinearAlgebra: I, Diagonal, svd, Adjoint, Transpose, Hermitian, Symmetric, cholesky!, lu!, diag, issuccess,
                     istril, istriu
import LinearAlgebra: mul!, issymmetric, isposdef, ldiv!, Factorization, ×, qr, dot, lu, cholesky, ⋅, norm, ishermitian,
                      factorize

import Base: copy
using Base: @propagate_inbounds
import Random
using Random: rand!

using PrecompileTools: @setup_workload, @compile_workload
using Preferences: @load_preference
using EnzymeCore: EnzymeCore, EnzymeRules
using QuadGK: gauss
import GPUArraysCore

include("api.jl")

# --- Submodule Includes ---
include("utils/backend.jl")
include("utils/device_kernels.jl")
include("utils/threading.jl")
include("utils/marked_indices.jl")
include("utils/team.jl")
include("utils/backend_profile.jl")
include("utils/pretty_print.jl")
include("utils/batch_split.jl")
include("utils/ad_hooks.jl")
include("utils/graph_copy.jl")

include("geometry/set.jl")
include("geometry/polygon.jl")
include("geometry/levelset.jl")
include("geometry/marker.jl")
include("geometry/domain.jl")

include("mesh/interface.jl")
include("mesh/indices.jl")
include("mesh/constructors.jl")
include("mesh/queries.jl")
include("mesh/marker.jl")
include("mesh/region_markers.jl")
include("mesh/marker_masks.jl")
include("mesh/pretty_print.jl")
include("mesh/mesh1d.jl")
include("mesh/mesh1d_points.jl")
include("mesh/mesh1d_metrics.jl")
include("mesh/mesh1d_build.jl")
include("mesh/meshnd.jl")
include("mesh/polygon_grid.jl")
include("mesh/levelset_class.jl")
include("mesh/levelset_grid.jl")
include("mesh/ghost_mesh.jl")

include("space/gridspace.jl")
include("space/scalar_gridspace.jl")
include("space/vector_gridspace.jl")
include("space/vectorelement.jl")
include("space/ghost_gridspace.jl")
include("space/ghost_vector.jl")
include("space/polygon_space.jl")
# After the last `_batch_state_type` and `_batch_split_twin` method (`utils/batch_split.jl`).
const _BATCH_HOOKS_LOADED = true

include("operators/projection.jl")
include("operators/restriction.jl")
include("operators/cell_average.jl")
include("operators/stencil.jl")
include("operators/stencil_matrix.jl")

# The AST core comes before the first merged operator family (gpena/Bramble.jl#350): a file
# under src/operators/ defines its stencil and its AST nodes together, and the nodes need
# `LazyOp` and `@node_family`. The numerical files that consume differences follow it.
include("ast/ast.jl")
include("ast/common.jl")
include("ast/expression.jl")
include("operators/node_family.jl")
include("operators/difference_engine.jl")
include("operators/difference.jl")
include("operators/difference_nodes.jl")
include("operators/vector_calculus_forms.jl")
include("operators/shift.jl")

include("operators/jump.jl")
include("operators/average.jl")
include("operators/vector_calculus.jl")
include("operators/vector_calculus_variants.jl")
include("operators/ghost_vector_operators.jl")
include("space/inner_product.jl")
include("space/inner_gamma.jl")
include("space/norms.jl")
include("space/dot_kernels.jl")

# The families whose AST half reads the symbolic inner products follow inner_weights.jl:
# interpolation's nodes extend `BilinearProduct`'s methods.
include("operators/region_restriction.jl")
include("operators/inner_weights.jl")
include("operators/inner_builders.jl")
include("operators/inner_labels.jl")
include("operators/inner_plus_builders.jl")
include("operators/inner.jl")
include("operators/normal.jl")
include("operators/skew.jl")
include("operators/interpolation.jl")
include("operators/interpolation_node.jl")
include("ast/structure.jl")
include("ast/traits.jl")
include("ast/component.jl")
include("ast/stencil_pattern.jl")
include("ast/simplifier.jl")
include("assembly/stencil_eval.jl")
include("assembly/ghost_stencil_rules.jl")
include("assembly/block_extract.jl")
include("assembly/dirichlet_constraints.jl")
include("ast/scalar_normalise.jl")
include("ast/restricted_split.jl")
include("assembly/linear.jl")
include("assembly/form_checks.jl")
include("assembly/form_lowering.jl")
include("assembly/form_eltype.jl")
include("assembly/colouring.jl")
include("assembly/linear_sweeps.jl")
include("assembly/bilinear.jl")
include("assembly/scatter_seam.jl")
include("assembly/bilinear_traversal.jl")
include("assembly/walk_rows.jl")
include("assembly/bilinear_sinks.jl")
include("assembly/bilinear_pattern.jl")
include("assembly/bilinear_execution.jl")
include("assembly/bilinear_replay_targets.jl")
include("assembly/bilinear_sweep.jl")
include("assembly/kronecker_projection.jl")
include("assembly/kronecker.jl")
include("assembly/kronecker_kernels.jl")
include("assembly/kronecker_apply.jl")
include("assembly/kronecker_block.jl")
# After `SeparableWeights`, `_factor_weights` and the Kronecker terms its kernels read.
include("utils/adjoint_kernels.jl")
include("assembly/assemble_add.jl")
include("assembly/jacobian_pattern.jl")
include("assembly/assembled_jacobian.jl")
include("assembly/type_cached_assemble.jl")
include("assembly/symmetry.jl")
include("assembly/matrix_free.jl")
include("assembly/matrix_free_gather.jl")
include("assembly/matrix_free_geometry.jl")
include("assembly/matrix_free_threaded.jl")
include("assembly/ghost_assembly.jl")
include("assembly/ghost_form_construction.jl")
include("assembly/ghost_assembly_bilinear.jl")
include("assembly/ghost_assembly_linear.jl")
include("assembly/ghost_relations.jl")
include("assembly/ghost_relation_rows.jl")
include("assembly/ghost_closure_solve.jl")
include("assembly/rank_one.jl")
include("assembly/ghost_matrix_free.jl")
include("assembly/ghost_kronecker.jl")
include("assembly/ghost_composite.jl")
include("assembly/ghost_contract.jl")
include("postprocessing/reaction.jl")
# After the form types it rebuilds, plain and ghost.
include("ast/rebind.jl")
include("problems/semidiscrete_constraints.jl")
include("problems/semidiscrete.jl")
include("problems/semidiscrete_rhs.jl")
include("problems/semidiscrete_problems.jl")
include("problems/ghost_semidiscrete.jl")
include("problems/nonlinear_problem.jl")
include("solvers/amg_preconditioner.jl")
include("solvers/ilu_preconditioner.jl")
include("solvers/ilu_rows.jl")
include("solvers/ic_preconditioner.jl")
include("solvers/matrix_free_preconditioners.jl")
include("solvers/fdm.jl")
include("solvers/chebyshev.jl")
include("solvers/gmg_hierarchy.jl")
include("solvers/gmg_transfer.jl")
include("solvers/gmg_smoothers.jl")
include("solvers/gmg_cycles.jl")
include("solvers/gmg_ghost.jl")
include("solvers/default_factorization.jl")
include("solvers/accelerate_solver.jl")
include("solvers/mumps_solver.jl")
include("solvers/sparse_solvers.jl")
include("solvers/pde_solve.jl")
include("solvers/ghost_gauge.jl")
include("solvers/neumann_compatibility.jl")

include("exporters/common.jl")
include("exporters/vtk_export.jl")
include("exporters/pgfplots_export.jl")

include("precompile.jl")
end
