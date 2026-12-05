# This file is Bramble's whole public interface: every `export` and `public` statement in
# the package lives here.

# --- Backend & Execution Policies ---
export backend, gpu_backend, metal_backend, csr_backend
export Serial, Parallel

public ExecutionPolicy, CpuPolicy, CpuSerial, CpuThreaded, CpuPolyester, CpuThreadTeams
public GpuOffload
public GpuPolicy, GpuKernel
public locality, Locality, HostLocality, DeviceLocality
public vector, matrix, metal_sparse_csr, metal_sparse_csc
public vector_type, matrix_type, backend_types, execution_policy
public profile_backends, BackendProfile
public Backend, supports_undef_construction, backend_eye, backend_zeros
public ka_device, ka_synchronize

# Read by every package extension's own `@compile_workload` gate, so a
# user's `set_preferences!(Bramble, "precompile_workload" => false)` disables the
# extensions' workloads along with the core one, not just the core one.
public PRECOMPILE_WORKLOAD

# --- Domain & Geometry ---
export box, interval, ×, dim, boundary_symbols
export domain, markers, labels
export polygon, levelset

public center, projection, point, topo_dim
public signed_distance

# --- Mesh ---
export mesh, npoints, points, hₘₐₓ, iterative_refinement!
export spacing, forward_spacing

public Mesh1D, MeshnD, hₘᵢₙ, normal_vector
public change_points!, set_points!, is_uniform
public half_spacing, spacings, cell_measure, half_point, half_points
public indices, boundary_indices, interior_indices, is_boundary_index, index_in_marker

# --- Spaces & Grid Functions ---
export gridspace, vector_gridspace, space, spaces, constrained
export GhostVector, update_ghosts!
export ndofs, ncomponents
export element, components
export Rₕ, Rₕ!, avgₕ, avgₕ!
export interpolate_at, πₕ, πₕ!

export innerₕ, inner_Γ, dirac
export η, ∂ₙ, ∂ₙₙ, jumpₙ
export inner₊
export norm, snorm₁ₕ, norm₁ₕ, normₕ, norminf

public ScalarGridSpace, CompositeGridSpace, VectorGridSpace, VectorElement
public lift, lift!, GhostGridSpace, GhostMesh
public polygon_spaces
public physical, ghost_values, ghost_kernel, neumann_compatibility
public component_range, component_ranges, skew_symmetric
public inner₊ₓ, inner₊ᵧ, inner₊₂
public norm₊
public weights, interpolation_matrix

# --- Discrete Differential & Difference Operators ---
export ∇ₕ, ⋅
export divₕ, divₘₕ, curlₕ, Δₕ, εₕ
export ∇̃ₕ, diṽₕ, curl̃ₕ
export ∇cₕ, divcₕ, curlcₕ, εcₕ
export ∇̽ₕ, div̽ₕ, curl̽ₕ, ε̽ₕ

export jumpₕ

export Mₕ, Mcₕ

export S₊ₕ, S₋ₕ

# Dimensional entry points (the direction as an argument; `∇ₕ[d]` is the exported route)
public D₋, D̃, Dc, D̽, jump
public S₊, S₋, forward_shift, backward_shift

# The `D*ₕ` spellings of the exported gradients (`D̃ₕ === ∇̃ₕ`, `Dcₕ === ∇cₕ`, `D̽ₕ === ∇̽ₕ`)
public D̃ₕ, Dcₕ, D̽ₕ

# In-place vector calculus
public divₕ!, curlₕ!, Δₕ!, εₕ!
public ∇̃ₕ!, diṽₕ!, curl̃ₕ!
public ∇cₕ!, divcₕ!, curlcₕ!, εcₕ!
public ∇̽ₕ!, div̽ₕ!, curl̽ₕ!, ε̽ₕ!

# Coordinate aliases (destructure from the vectorial entities above; public for tests and
# extensions, unexported from default namespace)
public D₋ₓ, D₋ᵧ, D₋₂, D₋ₓ!, D₋ᵧ!, D₋₂!
public D̃ₓ, D̃ᵧ, D̃₂, D̃ₓ!, D̃ᵧ!, D̃₂!
public Dcₓ, Dcᵧ, Dc₂, Dcₓ!, Dcᵧ!, Dc₂!
public D̽ₓ, D̽ᵧ, D̽₂, D̽ₓ!, D̽ᵧ!, D̽₂!
public jumpₓ, jumpᵧ, jump₂, jumpₓ!, jumpᵧ!, jump₂!
public Mₓ, Mᵧ, M₂, Mₓ!, Mᵧ!, M₂!, Mcₓ, Mcᵧ, Mc₂, Mcₓ!, Mcᵧ!, Mc₂!

# Forward operators (public for tests and extensions, unexported from default namespace)
public D₊ₓ, D₊ᵧ, D₊₂, ∇₊ₕ, D₊
public D₊ₓ!, D₊ᵧ!, D₊₂!
public div₊ₕ, div₊ₕ!, curl₊ₕ, curl₊ₕ!, ε₊ₕ, ε₊ₕ!
public M₊ₓ, M₊ᵧ, M₊₂, M₊ₕ
public M₊ₓ!, M₊ᵧ!, M₊₂!

# Index shifts (destructure from `S₊ₕ`/`S₋ₕ`; public, unexported)
public S₊ₓ, S₊ᵧ, S₊₂, S₊ₓ!, S₊ᵧ!, S₊₂!
public S₋ₓ, S₋ᵧ, S₋₂, S₋ₓ!, S₋ᵧ!, S₋₂!

# --- Forms, Assembly & Problems ---
export dirichlet_constraints, dirichlet_bc!, symmetrize!
export form, assemble, assemble!, assemble_add!
export expression
export is_separable, kronecker_operator
export matrix_free_operator
export pde_solve
export semidiscretize
export ode_problem, linear_problem, nonlinear_problem
export amg_preconditioner
export ilu_preconditioner
export jacobi_preconditioner
export chebyshev_preconditioner
export GeometricMeshHierarchy
export prolongate!, coarsen!
export jacobi_smoother, chebyshev_smoother, red_black_gauss_seidel, smooth!
export gmg_preconditioner, gmg_solve

public KroneckerLinearOperator, MatrixFreeOperator, ode_function
public RankOneUpdate
public ILU0Preconditioner, ilu0!
public AbstractMatrixFreePreconditioner, JacobiPreconditioner, ChebyshevPreconditioner
public FDMPreconditioner
public max_eigenvalue_estimate
public AbstractSmoother, JacobiSmoother, ChebyshevSmoother, RedBlackGaussSeidel
public GMGPreconditioner, v_cycle!, w_cycle!, fmg!
public jacobian!, jacobian_prototype, jacobian_pattern, ast_sparsity_detector
public jacobian_form, MissingJacobianRule
public reaction, reaction_density, reaction!, reaction_density!
public allocate_system_matrix, type_cached_assemble!, evaluate!, assemble_parallel!
public Semidiscretization, SemidiscretizeRHS
public mass_matrix, operator_matrix
public SuiteSparseFactorization, suitesparse_factorize
public AccelerateFactorization
public MUMPSFactorization
public SparspakFactorization
public sparse_factorize, sparse_refactor!, refactor!
public DirichletConstraint

# --- Exporters ---
export export_vtk
export export_pgfplots

# --- Extension Stubs ---
export fdm_solve
export fdm_preconditioner
export fdm_factorize, fdm_factorize!, fdm_solve!
