module QualityExplicitImportsTests

using Test
using Bramble
using ExplicitImports
using Polyester: Polyester
using Kronecker: Kronecker
using SparseMatricesCSR: SparseMatricesCSR
using ThreadTeams: ThreadTeams

include("explicit_imports_enzyme.jl")

# Whether the Enzyme extensions are loaded in this process. The quality group never loads
# Enzyme, so it usually is not and the "Enzyme extensions" testset checks them in a child
# process; `verify_subplan.sh --quality` loads every weak dependency, and then the checks
# of this file have to ignore the Enzyme extensions' own names, as the child does.
const _ENZYME_LOADED = all(p -> p.second !== nothing, enzyme_extensions())

# The kernels and drivers of the fixed Enzyme rules for the inner products and the
# compressed-row product (src/utils/adjoint_kernels.jl): `_dot_tangents`, `_dot_adjoints!`,
# `_csr_forward!`, `_csr_reverse!` and `_csr_columns` are the launchers BrambleEnzymeExt's
# drivers call and the transpose pattern BrambleEnzymePolyesterExt's tests read, and
# `_forward_dot`, `_augmented_dot`, `_reverse_dot`, `_forward_csr`, `_augmented_csr` and
# `_reverse_csr` are the stubs BrambleEnzymeExt fills and BrambleEnzymePolyesterExt's rules
# call. The Kronecker product's kernels and stubs (`_kron_*`, `_forward_kron`,
# `_augmented_kron`, `_reverse_kron`) follow the same split, as do the fill and scatter
# sweeps' (`_forward_sweep`, `_augmented_sweep`, `_reverse_sweep`, `_mats_lanes`, `_FOR_OPS`,
# `_SCATTER_OPS`, `_lane_eltype`, `_sweep_kernel`, `_sweep_at`) and the assembly sweeps'
# (`_asm_forward`, `_asm_reverse_tasks`, `_asm_reverse`, `_asm_tape`, the output methods
# `_asm_storage`, `_asm_scratch`, `_asm_output`, `_asm_add_output!`, `_asm_cold_float`, and
# the slab `_asm_scatter_bands!`), and `_LastAxisChunks`, which the team's rule reads the
# indices of a `_FillBlock` from. `_scale_only!` and `_kron_line_init!` are the `y = β y`
# steps the rules of ext/BrambleEnzymeExt/scale_rules.jl take; that file's rule on the
# rank-one product at `α = 0`, `_rank_one_alpha_zero!`, forms `K X` with `_rank_one_mul!`.
# They sit here and not in `ENZYME_EXT_IGNORE`; the child run below receives them too. None
# is public.
const _ENZYME_EXT_SHARED = (
    :_dot_tangents, :_dot_adjoints!, :_csr_forward!, :_csr_reverse!, :_csr_columns,
    :_forward_dot, :_augmented_dot, :_reverse_dot,
    :_forward_csr, :_augmented_csr, :_reverse_csr,
    :_forward_kron, :_augmented_kron, :_reverse_kron, :_kron_unref_terms,
    :_kron_shadow_terms, :_kron_lanes_shadowed, :_kron_adjoint_terms, :_kron_axpy!,
    :_kron_dot, :_kron_factor_tangents!, :_kron_factor_adjoints!,
    :_kron_coefficient_adjoints, :_kron_line_kinds,
    :_forward_sweep, :_augmented_sweep, :_reverse_sweep, :_mats_lanes, :_FOR_OPS,
    :_SCATTER_OPS, :_lane_eltype, :_sweep_kernel, :_sweep_at, :_LastAxisChunks,
    :_asm_forward, :_asm_reverse_tasks, :_asm_reverse, :_asm_tape, :_asm_storage,
    :_asm_scratch, :_asm_output, :_asm_add_output!, :_asm_cold_float, :_asm_scatter_bands!,
    :_scale_only!, :_kron_line_init!, :_rank_one_alpha_zero!, :_rank_one_mul!)
const _ENZYME_IGNORE = _ENZYME_LOADED ? (ENZYME_EXT_IGNORE..., _ENZYME_EXT_SHARED...) : ()

# A child Julia that loads Enzyme from a temporary environment on `LOAD_PATH`, as
# `test/ext/enzyme_policy_cases.jl` does, and runs `enzyme_ext_imports` there. Returns whether
# it exited 0 and what it printed. It prints `ENZYME_EXTS_CHECKED` and the two extension names
# only after both extensions were found and the checks were run, so the parent can tell a run
# that checked them from one that did not start.
const _ENZYME_TOML = "[deps]\nEnzyme = \"7da242da-08ed-463a-9acd-ee780be4f1d9\"\n"

function _enzyme_child(; timeout = 1800)
    code = """
        _e = mktempdir()
        write(joinpath(_e, "Project.toml"), $(repr(_ENZYME_TOML)))
        push!(LOAD_PATH, _e)
        using Bramble, Polyester, Enzyme, ExplicitImports
        Base.include(Main, $(repr(joinpath(@__DIR__, "explicit_imports_enzyme.jl"))))
        problems = Main.enzyme_ext_imports(ignore = (Main.ENZYME_EXT_IGNORE..., $(repr(_ENZYME_EXT_SHARED))...))
        for p in problems
            println(p.extension, ", ", p.check, ":")
            showerror(stdout, p.problem)
            println()
        end
        # With the ignore list emptied the checks must flag something, or they are not looking.
        isempty(Main.enzyme_ext_imports(ignore = ())) &&
            error("the Enzyme checks flagged nothing with the ignore list emptied")
        isempty(problems) || exit(1)
        println("ENZYME_EXTS_CHECKED ", join(first.(Main.enzyme_extensions()), " "))
        """
    out = IOBuffer()
    cmd = Cmd(
        `$(Base.julia_cmd()) --project=$(Base.active_project()) --startup-file=no --threads=1 -e $code`;
        ignorestatus = true)
    proc = run(pipeline(cmd; stdout = out, stderr = out); wait = false)
    timer = Timer(timeout) do _
        kill(proc)
    end
    wait(proc)
    close(timer)
    return success(proc), String(take!(out))
end

# What Bramble and its extensions take from other modules, and how.
#
# The package already writes every import as `using X: a, b` rather than bare `using X`, and
# already has none unused -- so this file is a ratchet, not a cleanup: it fails when a new
# import drifts from that, not today. Coverage depends on which extensions are loaded when
# this runs. `BramblePolyesterExt`, `BrambleKroneckerExt`, `BrambleSparseMatricesCSRExt`
# and `BrambleThreadTeamsExt` are always checked: this file loads `Polyester`, `Kronecker`,
# `SparseMatricesCSR` and `ThreadTeams` itself, then asserts the four extensions are there.
# `test/utils/backends.jl` loads Metal incidentally on Apple Silicon even in the unit group,
# so `BrambleMetalExt` is usually checked too; the rest are reached only when the "ext"/"full" group has loaded
# their triggers earlier in the same process. Every ignore entry below was verified against
# all of them loaded together, so the check is exact under "full" and a (harmless) subset of
# it otherwise -- an ignored name never encountered is not an error.
#
# The two checks worth having most are the cheap ones. `check_no_implicit_imports` keeps a
# bare `using X` from pulling in names nobody can see at the call site. `check_no_stale_
# explicit_imports` catches an import left behind after the code using it moved or went --
# the mistake a reviewer skims straight past, since an unused import breaks nothing and shows
# up in no test. Both are unconditional: nothing here is a deliberately-kept exception.

@testset "Explicit imports" begin
    # The `using` lines above load the triggers; this fails the file if an extension is still
    # not there, so the checks below can never pass vacuously for them.
    @testset "Extension triggers are loaded" begin
        @test Base.get_extension(Bramble, :BramblePolyesterExt) !== nothing
        @test Base.get_extension(Bramble, :BrambleKroneckerExt) !== nothing
        @test Base.get_extension(Bramble, :BrambleThreadTeamsExt) !== nothing
        @test Base.get_extension(Bramble, :BrambleSparseMatricesCSRExt) !== nothing
    end

    @testset "No implicit or stale imports" begin
        @test check_no_implicit_imports(Bramble) === nothing
        # `_rule_entries` (BrambleEnzymeExt), among the names of `ENZYME_EXT_IGNORE`: imported
        # only so the extension's tests read the shared rule counter; the module itself never
        # calls it.
        @test check_no_stale_explicit_imports(Bramble; ignore = _ENZYME_IGNORE) === nothing
    end

    # `libblastrampoline` (BrambleKroneckerExt): `LinearAlgebra.BLAS` re-exports the library
    # name `ccall` wants from `libblastrampoline_jll`, which Bramble does not depend on and
    # should not just to spell one `ccall` target; `LinearAlgebra.BLAS` is where the manual
    # documents it.
    @testset "Imports come from the owning module" begin
        @test check_all_explicit_imports_via_owners(
            Bramble; ignore = (:libblastrampoline,)
        ) === nothing
    end

    # Every name below is a deliberate reach into another module's internals -- spelling it
    # here means a *new* one fails this test instead of passing unremarked.
    #
    # - `sparse!`: `SparseArrays`' in-place `sparse`, never marked public there, and the
    #   whole point of `allocate_system_matrix`/`jacobian_pattern`: building a
    #   `SparseMatrixCSC` from `I`/`J`/`V` without the intermediate copies `sparse` makes.
    # - `Backend`, `_backend_eye`, `_backend_zeros` (BrambleMetalExt): Bramble's own backend
    #   type and the two hooks a new backend implements, reached from its own extension.
    # - `BilinearForm` (BrambleSparseADExt), `LinearForm` (BrambleSciMLExt),
    #   `CartesianProduct` (BrambleMeshesExt, BrambleSciMLExt): internal Bramble types named
    #   in a field or method signature, none of them exported.
    # - `trial_space` (BrambleSciMLExt): read back off a `BilinearForm` to unwrap a
    #   `LinearSolution` into a `VectorElement` over the right space.
    # - `semidiscretize_rhs` (BrambleSciMLExt): the `(du, u, p, t)` residual the extension
    #   warms with `NullParameters`; not declared `public` in Bramble.
    # - `_vtk_axes`, `_vtk_data` (BrambleVTKExt): reshape a mesh/field into what
    #   `vtk_grid`/`vtk[name] = ...` want. Neither touches a WriteVTK type, so both live in
    #   core `Bramble` (src/exporters/vtk_export.jl) rather than in the extension.
    # - `AAFactorization`, `SparseFactorizationCholesky`, `SparseFactorizationLDLT`,
    #   `SparseFactorizationLUTPP`, `SparseFactorizationQR` (BrambleAppleAccelerateExt):
    #   AppleAccelerate's own factorization type and the kind names its factorizations
    #   need, none of them public there.
    #   `SparseFactor`, `SparseCleanup`, `SparseNumericFactorOptions`, `SparseStatusOk`,
    #   `SparseSymbolicFactorOptions`, `_libsparse_throw`: the extension's own `factor!`,
    #   with libc's `malloc` and `free` in the options so no Julia callback runs on a
    #   libSparse thread (gpena/Bramble.jl#1201).
    #   `AASparseMatrix`, `ATT_ORDINARY`: build LU's and QR's untagged full storage (#653).
    #   `ATT_HERMITIAN`, `ATT_SYMMETRIC`, `ATT_LOWER_TRIANGLE`: tag Cholesky's and LDLᵀ's
    #   lower triangle, which AppleAccelerate 0.9's `AASparseMatrix(A)` no longer does.
    #   `LIBSPARSE`, `SparseMatrix`, `SparseOpaqueFactorization`,
    #   `_refactor_family`: the extension's own `refactor!`, which gives a complex matrix
    #   the doubled workspace `Sparse/Solve.h` asks for (gpena/Bramble.jl#1230).
    # - `finalize!`, `get_sol!`, `set_cntl!`, `set_icntl!`
    #   (BrambleMUMPSExt): MUMPS's own solver-control API, none of it public there.
    @testset "Non-public imports are the declared ones" begin
        @test check_all_explicit_imports_are_public(
            Bramble;
            ignore = (
                # BramblePolyesterExt reimplements the `CpuThreaded`
                # sweeps with `Polyester.@batch`, so it needs the same internals those sweeps
                # are built from: the colour/band geometry, the scatter primitives and the
                # masked-index iterator, and the weight rebuild and mask word tuple that
                # cross `@batch` (`_factor_weights`, `_mask_chunks`, shared with
                # BrambleEnzymePolyesterExt). None is public, and none should be.
                :MarkedIndicesUnion,
                :_band_range,
                :_mask_bit,
                :_mask_word,
                :_mask_nwords,
                :_mask_length,
                :_factor_weights,
                :_mask_chunks,
                # `_ReplayTarget`, `_replay_point!`: the warmed-refill
                # replay's target union and per-point step, called from
                # `_batch_bilinear_band_replay!`/`_batch_bilinear_colour_replay!` above the
                # same way `_sweep_point!` calls the latter. Neither is public.
                :_ReplayTarget,
                # `_ActionTarget`: the matrix-free product's sink union,
                # passed through the same two Polyester replay hooks as `_ReplayTarget`. Not
                # public.
                :_ActionTarget,
                :_replay_point!,
                :_scatter_linear_point!,
                :_throw_dot_dim_error,
                :_write_components!,
                # `SeparableWeights` (commit d8c34602): the Bramble internal `weights(Wₕ,
                # Val(S))` returns for `length(S) >= 2` (src/space/scalar_gridspace.jl) --
                # `_batch_dot`/`_batch_dot_masked` are specialised on it
                # (ext/BramblePolyesterExt/batch_reductions.jl) the same way the `CpuSerial`/`CpuThreaded`
                # methods in `space/dot_kernels.jl` already are, so a `CpuPolyester` inner
                # product avoids the same per-point `CartesianIndex` conversion cost. Not
                # exported or public.
                :SeparableWeights,
                :sparse!,
                # `_broadcast_band!`: the
                # per-band broadcast loop body `_batch_broadcast!` below runs under `@batch`,
                # the same body `_threaded_broadcast!` already runs under `Threads.@threads`
                # (src/space/vectorelement.jl). Neither exported nor public.
                :_broadcast_band!,
                # `ReplaySink`, `_PairReplaySink`, `_DiagonalReplayTarget`, `ActionSink`,
                # `_PairActionSink` (BramblePolyesterExt): the sink and target
                # types the warmed-refill replay and the matrix-free product pass between
                # Bramble's sweeps and the extension's `@batch` bodies, named in its method
                # signatures and in `_batch_split`'s skeletons. None is exported or public.
                :ReplaySink,
                :_PairReplaySink,
                :_DiagonalReplayTarget,
                :ActionSink,
                :_PairActionSink,
                # `_MaskedKernel`: the per-point kernel of a masked projection, run by the
                # extension's `@batch` bodies as the `CpuThreaded` sweeps run it.
                :_MaskedKernel,
                # `_Raw`, `_Rawable`, `_splits_kernel` (src/utils/team.jl): the pointer form of a
                # dense array and the test for a kernel that may be rebuilt around it, which
                # the extension's fills share with the team's.
                :_Raw,
                :_Rawable,
                :_splits_kernel,
                # `_split_or_whole`, `_rejoin`, `_Whole` (src/utils/batch_split.jl): `@batch`
                # cannot capture a struct that holds GC references, so the extension splits
                # one into a bits-only skeleton plus its arrays and rebuilds it inside the task,
                # or crosses it whole behind `_Whole` when a part does not split. Neither these
                # nor the host-side splitters below are public.
                :_Whole,
                :_split_or_whole,
                :_rejoin,
                # `_bc_host_raw`, `_kron_host_raw`, `_kron_host_rebuild`, `_bc_host_rebuild`:
                # the broadcast and Kronecker operands' `@batch`-crossing forms (the same
                # skeleton idea as above, spelled per operand type). `_kron_line_init!`,
                # `_kron_line_terms!`: the per-line bodies of the Kronecker product that
                # `_batch_kron_lines!` runs under `@batch`.
                :_bc_host_raw,
                :_bc_host_rebuild,
                :_kron_host_raw,
                :_kron_host_rebuild,
                :_kron_line_init!,
                :_kron_line_terms!,
                # `_MFFusedPlan`, `_MFPass`, `_MF_BAND`, `_MF_NO_COLLECT`, `_mf_apply_parts!`,
                # `_mf_host_ast` (src/assembly/matrix_free.jl, src/assembly/matrix_free_threaded.jl):
                # the matrix-free product's fused plan, its pass kinds and its host-side AST
                # copy, which `_batch_mf_bands!` runs under `@batch`; `_mf_apply_parts!` is the
                # method it extends.
                :_MFFusedPlan,
                :_MFPass,
                :_MF_BAND,
                :_MF_NO_COLLECT,
                :_mf_apply_parts!,
                :_mf_host_ast,
                # `_last_axis_chunks`, `_separable_line_band`, `_separable_block_band`
                # (src/utils/threading.jl, src/space/dot_kernels.jl): the per-band
                # bodies and the last-axis chunking of the separable inner product, shared
                # with the `CpuThreaded` methods so a `CpuPolyester` reduction cuts and sums
                # identically.
                :_last_axis_chunks,
                :_separable_line_band,
                :_separable_block_band,
                # `_threaded_dot` (src/space/dot_kernels.jl): the `CpuThreaded` reduction,
                # which the unmasked `_batch_dot` hooks return at one thread, so the three CPU
                # policies agree bitwise there.
                :_threaded_dot,
                # `_partials` (src/space/dot_kernels.jl): a task's reused partial-sum
                # buffer, shared with `CpuThreadTeams` so a warm reduction allocates nothing.
                :_partials,
                # `BlasInt`, `@blasfunc`, `libblastrampoline` (BrambleKroneckerExt): the `ccall`
                # vocabulary of its direct LAPACK bindings (`sygvd`, `potrf`, `gges3`, which
                # `LinearAlgebra.LAPACK` does not wrap for the shapes the fast diagonalisation
                # solve needs). `LinearAlgebra` documents none of the three as public.
                :BlasInt,
                Symbol("@blasfunc"),
                :libblastrampoline,
                :Backend,
                :_backend_eye,
                :_backend_zeros,
                :BilinearForm,
                :LinearForm,
                :CartesianProduct,
                # `_DeviceSparseMirror`: the host
                # staging buffer type named in `MetalSparseMatrixCSR`'s own `mirror` field,
                # the same "internal type in a field signature" shape as `BilinearForm` above.
                :_DeviceSparseMirror,
                :trial_space,
                :semidiscretize_rhs,
                :_vtk_axes,
                :_vtk_data,
                :AbstractSpaceType,
                :AAFactorization,
                # `AASparseMatrix`, `ATT_ORDINARY`: LU/QR's untagged full storage (#653)
                :AASparseMatrix,
                :ATT_ORDINARY,
                # Cholesky/LDLᵀ's tagged lower triangle (AppleAccelerate 0.9)
                :ATT_HERMITIAN,
                :ATT_SYMMETRIC,
                :ATT_LOWER_TRIANGLE,
                # `LIBSPARSE` and the names after it: the extension's `refactor!` with the
                # workspace a complex matrix needs (#1230)
                :LIBSPARSE,
                :SparseMatrix,
                :SparseOpaqueFactorization,
                :_refactor_family,
                # `SparseFactor` and the names after it: the extension's `factor!` with C
                # `malloc`/`free` (#1201)
                :SparseFactor,
                :SparseCleanup,
                :SparseNumericFactorOptions,
                :SparseStatusOk,
                :SparseOrderUser,
                :SparseSymbolicFactorOptions,
                :_libsparse_throw,
                :SparseFactorizationCholesky,
                :SparseFactorizationLDLT,
                :SparseFactorizationLUTPP,
                :SparseFactorizationQR,
                :finalize!,
                :get_sol!,
                :set_cntl!,
                :set_icntl!,
                # v3.12.0 narrowed the export/public surface; the names below are
                # Bramble's own extension hooks and internals, private since that release,
                # reached only from the extension that implements or specialises them.
                :AbstractMeshType,
                :ka_device,
                :ka_synchronize,
                :_launch_uniform_mesh1d_init!,
                :_launch_nonuniform_mesh1d_metrics!,
                :_launch_refine_indices!,
                :_gpu_for!,
                :_gpu_scatter_for!,
                :_launch_restriction!,
                :_launch_cell_average!,
                :_launch_difference_onesided!,
                :_launch_difference_centered!,
                :_launch_average_engine!,
                :_launch_spmv_csr!,
                :_launch_spmm_csr!,
                :_launch_dirichlet_rows_csr!,
                :_launch_kron_fused!,
                :_launch_fused_divergence!,
                :_launch_fused_curl2d!,
                :_launch_fused_curl3d!,
                :_launch_fused_laplacian!,
                :_launch_fused_strain_offdiag!,
                # `EnzymeCore.EnzymeRules` (src/Bramble.jl): the module whose `inactive`
                # and `inactive_type` the marks extend. EnzymeCore documents it and does
                # not declare it public.
                :EnzymeRules,
                # The Enzyme extensions' own names, when they are loaded.
                _ENZYME_IGNORE...
            )
        ) === nothing
    end

    # `VectorElement` is an `AbstractVector` and `ScalarGridSpace` hands out reshaped views,
    # so the broadcasting and array internals below have to be reached by name -- Base
    # exposes no public spelling for any of them.
    #
    # The rest are extension methods added to a function that is not itself exported by the
    # module supplying it, the same idiom as `Base.show`/`Base.size` above:
    #
    # - `expand_dimensions` (BrambleMakieExt): a Makie plotting-pipeline internal, overridden
    #   for `VectorElement` -- confirmed by rendering, see the file's own note.
    # - `_metal_backend`, `Metal.fill!` (BrambleMetalExt): the backend constructor hook and
    #   Metal's own `fill!` on an `MtlArray`.
    # - `_ast_sparsity_detector` (BrambleSparseADExt), `_ode_function`/`_ode_problem`/
    #   `_linear_problem`/`_nonlinear_problem` (BrambleSciMLExt), `_export_vtk`
    #   (BrambleVTKExt): the `_`-prefixed fallback idiom every weak-dependency entry point
    #   uses (`ast_sparsity_detector`, `ode_function`, `export_vtk`, ...): a helpful error by
    #   default in `Bramble`, overridden by a strict specialisation in the extension so
    #   loading it never tries to replace a method during precompilation.
    # - `AbstractSpaceType` (BrambleSciMLExt): narrows the `element`/`VectorElement` unwrap
    #   methods for a `LinearSolution`, the same reason the doctring next to them gives.
    # - `PkgId`, `loaded_modules` (BrambleSciMLExt): `Base`'s package registry, searched by
    #   `Base.PkgId` to find LinearSolve in `Base.loaded_modules` without importing it.
    # - `_element_coefficients`, `_as_csc` (BrambleSciMLExt): `_`-prefixed Bramble internals
    #   the extension extends for a `LinearSolution` and calls to get a CSC matrix, neither
    #   of them public.
    # - `_amg_operator` (BrambleAlgebraicMultigridExt): the preconditioner-building hook
    #   `solve`'s `preconditioner = :amg` keyword reaches.
    # - `_amg_preconditioner` (BrambleAlgebraicMultigridExt): the public
    #   `amg_preconditioner` function's own `_`-prefixed fallback.
    # - `_export_vtk_collection` (BrambleVTKExt): the same `_`-prefixed fallback idiom as
    #   `_export_vtk` above, for the `export_vtk` method that needs a weak dependency.
    # - `_value_and_derivative` (BrambleForwardDiffExt): `jacobian_form`'s hook for a
    #   coefficient function's value and derivative, whose `src/` method throws naming
    #   ForwardDiff; the same `_`-prefixed fallback idiom.
    # - `_accelerate_factorize`, `_accelerate_refactor!`, `_accelerate_solve`
    #   (BrambleAppleAccelerateExt): the same `_`-prefixed fallback idiom, one entry point
    #   per AppleAccelerate-backed `factorize`/`refactor!`/`\` method.
    # - `_mumps_factorize`, `_mumps_refactor!`, `_mumps_solve` (BrambleMUMPSExt): the same
    #   `_`-prefixed fallback idiom again, one entry point per MUMPS-backed
    #   `factorize`/`refactor!`/`\` method.
    # - `MPI`, `Init`, `Initialized` (BrambleMUMPSExt): MUMPS's own re-export of its MPI
    #   submodule, reached once to initialise MPI lazily on first use.
    # - `FACTOR`, `SOLVE`, `invoke_mumps!` (BrambleMUMPSExt): MUMPS's job-type constants and
    #   the low-level driver call its `ldiv!`/`refactor!` methods issue directly.
    # - `Finalized`, `is_finalized` (BrambleMUMPSExt): the finalizer skips the free once
    #   MPI has shut down and refuses a finalized instance (gpena/Bramble.jl#715); neither
    #   package makes them public.
    # - `_fdm_adjoint_symmetric` (BrambleKroneckerExt, BrambleEnzymeExt): the stub the
    #   Kronecker extension fills for its two factorization types and the Enzyme rule for
    #   `fdm_solve` asks. Not public.
    @testset "Non-public qualified accesses declared" begin
        @test check_all_qualified_accesses_are_public(
            Bramble;
            ignore = (
                # Internals this milestone's extensions reach into, the same way
                # `_metal_backend` below already is. `_csr_backend` is the stub
                # BrambleSparseMatricesCSRExt fills, exactly
                # `_metal_backend`'s shape; `_backend_eye`/`_backend_zeros`,
                # `_dirichlet_bc_rows!` and `_each_marked` are the
                # allocation and constraint internals a storage backend has to specialise;
                # `_kron_coeff` is the scale a
                # separable term carries, read when the extension rebuilds that sum as a
                # `Kronecker.jl` object, and `_kron_scalar` converts it to the operator's
                # element type there. None is something a user calls.
                :_csr_backend,
                :_backend_eye,
                :_backend_zeros,
                :_dirichlet_bc_rows!,
                :_each_marked,
                :_kron_coeff,
                :_kron_scalar,
                # `_kron_host_factor` (BrambleKroneckerExt): the FDM classification reads a
                # device factor back to the host through it. Not a user call.
                :_kron_host_factor,
                # `_throw_plot_composite`, `_throw_plot_dim` (BrambleMakieExt):
                # the shared refusals the plotting extension raises for a composite or a
                # non-2D element, called as `Bramble.name(...)`. Not a user call.
                :_throw_plot_composite,
                :_throw_plot_dim,
                # `_ghost_kron_polygon`, `_throw_ghost_kron_polygon` (BrambleKroneckerExt):
                # the polygon-space check and refusal `kronecker_operator` shares with the
                # `fdm_*` methods on ghost forms (gpena/Bramble.jl#880). Not a user call.
                :_ghost_kron_polygon,
                :_throw_ghost_kron_polygon,
                # `_kron_operator` (BrambleKroneckerExt): `kronecker_operator` without its
                # warning about a grid-function coefficient, for the `fdm_*` solvers that
                # build the operator for themselves. Not a user call.
                :_kron_operator,
                # `_accepts` (BrambleSciMLExt): the arity rule `dirichlet_constraints` reads its
                # conditions with, so `tgrad` and Dirichlet data share it (gpena/Bramble.jl#1186).
                :_accepts,
                # `_allocate_from_pattern` (BrambleMetalExt, BrambleSparseMatricesCSRExt): the
                # system-matrix allocation hook a storage backend specialises on its own sparse
                # type, same shape as `_csr_backend` above.
                :_allocate_from_pattern,
                # `_diagonal_or_throw` (BrambleSparseMatricesCSRExt): the diagonal-mass check
                # `semidiscretize_rhs` runs, specialised to walk CSR rows in O(nnz)
                # (gpena/Bramble.jl#1008). Not a user call.
                :_diagonal_or_throw,
                # `ka_device`, `_launch_spmv_csr!`, `_launch_spmm_csr!` (BrambleMetalExt): the
                # device-kernel substrate seam and the device SpMV/SpMM launch hooks it
                # specialises, each also reached as `Bramble.name(...)` alongside the
                # `import Bramble: ...` above -- both forms need declaring.
                :ka_device,
                :_launch_spmv_csr!,
                :_launch_spmm_csr!,
                # `_has_device_csr_mirror`: the trait
                # that opts a device CSR matrix into the Dirichlet row kernel.
                :_has_device_csr_mirror,
                # `_scatter_position`, `_scatter_add!`, `_zero_stored!`
                # (BrambleSparseMatricesCSRExt): the row-major CSR counterparts of the CSC
                # scatter/zero primitives `scatter_seam.jl`/`bilinear.jl` already reach.
                :_scatter_position,
                # `_scatter_storage`: the CSR extension's storage hook, same family
                :_scatter_storage,
                :_scatter_add!,
                :_zero_stored!,
                # `_csc_position`, `_rank_one_sparse`, `accelerate_factorize`,
                # `_check_symmetrize_square`, `_negate_into!`, `_negate_into_generic!`
                # (BrambleSparseMatricesCSRExt): the CSC helpers it reuses on a CSR matrix
                # (position search, rank-one conversion, factorization entry, symmetrize
                # check, negation and its generic fallback). None is public.
                :_csc_position,
                :_rank_one_sparse,
                :accelerate_factorize,
                # `accelerate_solve` (BrambleAppleAccelerateExt): the one call its
                # precompile workload runs (gpena/Bramble.jl#1563). Not public.
                :accelerate_solve,
                :_check_symmetrize_square,
                :_negate_into!,
                :_negate_into_generic!,
                # `_batch_for!`, `_batch_axis_for!`, `_batch_scatter_for!`, `_batch_dot`,
                # `_batch_dot_masked`, `_batch_linear_colour_sweep!`,
                # `_batch_linear_band_sweep!`: the
                # `Polyester.@batch` counterparts of the `CpuThreaded` sweeps and reductions in
                # `src/utils/linear_algebra.jl`, `src/assembly/bilinear_execution.jl` and
                # `src/assembly/linear.jl`, extended here rather than called.
                :_batch_for!,
                # `_slab` (src/utils/graph_copy.jl): the shared per-lane copy BramblePolyesterExt's
                # `batch_for.jl` calls. Not public.
                :_slab,
                :_batch_axis_for!,
                :_batch_scatter_for!,
                :_batch_dot,
                :_batch_dot_masked,
                # `_batch_masked_form`, `_masked_madd` (src/space/dot_kernels.jl): the masked
                # line walk's form selector and per-point accumulate, shared with the
                # `CpuSerial`/`CpuThreaded` masked dots (#872). Not public.
                :_batch_masked_form,
                :_masked_madd,
                # `_separable_dot_driver` (src/space/dot_kernels.jl): the band split and
                # fixed-order combine the threaded, team and Polyester dense dots share (#949).
                # Not public.
                :_separable_dot_driver,
                :_batch_linear_colour_sweep!,
                :_batch_linear_band_sweep!,
                # `_batch_bilinear_band_replay!`, `_batch_bilinear_colour_replay!`: the
                # `Polyester.@batch` counterparts of the `CpuThreaded` replay sweeps.
                :_batch_bilinear_band_replay!,
                :_batch_bilinear_colour_replay!,
                # `_batch_run_bands!`: the
                # `Polyester.@batch` counterpart of `_run_bands!`'s `CpuThreaded` arm in
                # `src/utils/threading.jl`, reached by the difference, average,
                # divergence, curl and strain-average engines. It stays generic over the
                # band function `f` instead of naming one, extended here rather than
                # called.
                :_batch_run_bands!,
                # `_batch_broadcast!`: the
                # `Polyester.@batch` counterpart of `_threaded_broadcast!`'s `CpuThreaded` arm
                # in `src/space/vectorelement.jl`, reached by `_polyester_broadcast!`,
                # extended here rather than called.
                :_batch_broadcast!,
                # `_batch_csr_spmv!` (src/problems/semidiscrete_rhs.jl), `_batch_kron_lines!`
                # (src/assembly/kronecker_kernels.jl), `_batch_mf_bands!`
                # (src/assembly/matrix_free_threaded.jl): the same `Polyester.@batch`
                # counterparts, one per CSR product, Kronecker line sweep and matrix-free band
                # sweep, extended here rather than called.
                :_batch_csr_spmv!,
                :_batch_kron_lines!,
                :_batch_mf_bands!,
                # `_team_chunks!` (BrambleThreadTeamsExt): the one hook `src/utils/team.jl`
                # hands the team its chunks through, extended here rather than called.
                :_team_chunks!,
                # `semidiscretize_rhs` (the precompile workload): called as
                # `Bramble.semidiscretize_rhs` to warm the right-hand-side closure; not public.
                :semidiscretize_rhs,
                # `Base.FastContiguousSubArray` (`_PtrAlike`, `_Rawable`): the
                # contiguous-view type a pointer-based reduction accepts and that
                # crosses the type-erased `@batch` loop as a raw pointer view; Base has
                # no public spelling for it.
                :FastContiguousSubArray,
                # `Base.generating_output` (BrambleThreadTeamsExt): tells the incremental
                # build that writes the extension's image, where it sets
                # `JULIA_IMAGE_THREADS`, from a sysimage build. Base has no public spelling.
                :generating_output,
                # `KroneckerBlockOperator`, `_kron_check_fresh`, `_kron_check_spaces`,
                # `_kron_is_fresh`, `_kron_leaves`, `_kron_reads_coef`, `resolve_form_ast`,
                # `test_space`, `trial_space` (BrambleKroneckerExt): the Bramble internals it
                # reads to turn a separable form into a Kronecker object and to refuse a
                # stale or mismatched one -- the block-operator type, the freshness and space
                # checks, the leaf and coefficient walkers over the form's AST. Not public.
                :KroneckerBlockOperator,
                :_kron_check_fresh,
                :_kron_check_spaces,
                :_kron_is_fresh,
                :_kron_leaves,
                :_kron_reads_coef,
                :resolve_form_ast,
                :test_space,
                :trial_space,
                # `GhostBilinearForm` (BrambleKroneckerExt, the `fdm_*` entry points on a
                # ghost-space form): the form type the extension dispatches on to read the
                # padded form it was built from. Not public.
                :GhostBilinearForm,
                # `GhostLinearForm` (BrambleSciMLExt): the ghost-space linear form
                # `linear_problem` accepts beside `LinearForm`. Not public.
                :GhostLinearForm,
                # `JacobianForm` (BrambleSciMLExt): what `jacobian_form` returns, the type
                # `nonlinear_problem` dispatches on to pass the exact Jacobian as `jac`. Not
                # public.
                :JacobianForm,
                # `LinearAlgebra.BLAS.get_config`, `LinearAlgebra.LAPACK.chklapackerror`,
                # `chkargsok`, `Base.Libc.Libdl` (BrambleKroneckerExt): the extension finds
                # the loaded LAPACK by name and looks up `zgges3_`/`cgges3_` in it, reporting
                # an error through LAPACK's own checker. None is public.
                :get_config,
                :chklapackerror,
                :chkargsok,
                :Libdl,
                # `BrambleKernelAbstractionsExt`: the stencil and
                # component helpers its `@kernel`s call so the device answer is computed by
                # the very same quadrature/stencil arithmetic the CPU sweep uses, rather than
                # a second implementation kept in sync by hand. None is a launch hook an
                # extension implements (those are the `public _launch_*`/`_gpu_*` contract in
                # `src/Bramble.jl`) -- these are plain internals the kernels reach into.
                :_cell_average,
                :_compute_average,
                :_compute_difference,
                :_neighbour,
                :_stencil_step,
                :_stencil_boundary_dim,
                :_write_components!,
                # `_check_int32_extent` (src/utils/device_kernels.jl): the host-side entry
                # count check every `Int32`-index launcher calls before it launches
                # (gpena/Bramble.jl#714). Not public.
                :_check_int32_extent,
                # The direction/stencil-kind dispatch types the fused vector-calculus and
                # difference kernels are parametrised over (src/operators/stencil.jl,
                # src/operators/difference.jl) -- named in the `@kernel`s' own method
                # signatures, the same way `CartesianProduct` below is, and none exported.
                :GridDirection,
                :Forward,
                :Backward,
                :Centered,
                :CrossWeighted,
                :ArrayStyle,
                :BroadcastStyle,
                :Broadcasted,
                :Extruded,
                :RefValue,
                # `Base.ReshapedArray` (src/space/vectorelement.jl; `_Rawable` in
                # BramblePolyesterExt): a reshape of an `Array` crosses the type-erased
                # `@batch` loop as a raw pointer view.
                :ReshapedArray,
                :SizeUnknown,
                :mightalias,
                # `broadcasted` (src/space/vectorelement.jl:510): the customization hook for
                # `copyto!(dest::VectorElement, src::VectorElement)`.
                :broadcasted,
                # `instantiate`, `preprocess`, `throwdm` (src/space/vectorelement.jl): Base's
                # own pre-loop steps the threaded broadcast copyto! repeats before banding
                #.
                :instantiate,
                :preprocess,
                :throwdm,
                :show,
                :expand_dimensions,
                :_metal_backend,
                Symbol("fill!"),
                :_ast_sparsity_detector,
                :CartesianProduct,
                :_linear_problem,
                :_ode_function,
                :_ode_problem,
                :_ode_storage,
                :_nonlinear_problem,
                :_export_vtk,
                :AbstractSpaceType,
                :PkgId,
                :loaded_modules,
                :_element_coefficients,
                :_as_csc,
                :_amg_operator,
                :_amg_preconditioner,
                :_export_vtk_collection,
                :_value_and_derivative,
                # `_solve_promoted` (core `pde_solve`'s dispatch point on the promoted element
                # type, which BrambleForwardDiffExt adds the `Dual` method to) and
                # `_primal_factorize` (the `Float64` factorization that method solves against):
                # the extension's own `Bramble` hooks, neither public.
                :_solve_promoted,
                :_primal_factorize,
                # `_solve_by_parts` (a linear solve split over the parts of its load, which
                # BrambleForwardDiffExt adds the `Dual` method to): a `Bramble` hook, not public.
                :_solve_by_parts,
                # `_check_tag_order` (refuses a nested `Dual` type against ForwardDiff's tag
                # order, which BrambleForwardDiffExt adds the `Dual` method to): a `Bramble` hook,
                # not public.
                :_check_tag_order,
                # `_bordered_promoted`, `_bordered_factorize`, `_bordered_system` and
                # `_bordered_eltype` (the same, for the bordered solve of `mean_zero` and
                # `gauge`): the dispatch point, the factor of the primal bordered matrix, and
                # the bordered system and element type that method builds, none public.
                :_bordered_promoted,
                :_bordered_factorize,
                :_bordered_system,
                :_bordered_eltype,
                :_rank_one_eltype,
                # `value`, `partials`, `npartials`, `Partials` (BrambleForwardDiffExt): the
                # accessors and partials constructor of a dual number, which ForwardDiff does
                # not declare public. The Dual solve reads the parts level by level.
                :value,
                :partials,
                :npartials,
                :Partials,
                # `Tag` (BrambleForwardDiffExt): the tag of the one `Dual` evaluation
                # `_value_and_derivative` makes, built as `ForwardDiff.derivative` builds it.
                :Tag,
                :_accelerate_factorize,
                :accelerate_refactor!,
                :_accelerate_solve,
                :_mumps_factorize,
                :mumps_refactor!,
                :_mumps_solve,
                :MPI,
                :Init,
                :Initialized,
                :FACTOR,
                :SOLVE,
                :invoke_mumps!,
                :Finalized,
                :is_finalized,
                # `SparseArrays.CHOLMOD`, `SparseArrays.UMFPACK` (src/solvers/default_factorization.jl):
                # the Cholesky and LU submodules the default factorization uses; the stdlib
                # does not make them public.
                :CHOLMOD,
                :UMFPACK,
                # `_check_rhs`, `_check_refactor_size`, `_form_solve`, `_release!`,
                # `_require_macos` (BrambleAppleAccelerateExt, BrambleMUMPSExt):
                # the length and size checks, the solve entry and its
                # release hook the sparse backends share, and the macOS refusal of the
                # Accelerate stubs. None is public.
                :_check_rhs,
                :_check_refactor_size,
                :_form_solve,
                :_release!,
                :_require_macos,
                # BrambleMetalExt reaching into Bramble's own internals:
                # `_gpu_functional` is the loaded-and-functional predicate `gpu_backend`
                # dispatches on by `Val`, more specific than the stub in `src/utils/backend.jl`
                # and not itself public. The `_profile_*` names are the `profile_backends`
                # extension point (`src/utils/backend_profile.jl`) the `GpuKernel` row
                # fills in: `_profile_available`, `_profile_eltype`, `_profile_label`,
                # `_profile_spelling`, `_profile_time`, and `_profile_sweeps`, the timing
                # loop its `_profile_time` hands the device vector type and `synchronize`
                # to. None is public.
                # `metal_sparse_csr`/`metal_sparse_csc` carry docstrings
                # on their `src/utils/backend.jl` stubs, but neither is exported nor declared
                # `public` in `src/Bramble.jl`, nor documented in `docs/src/api/` -- so today
                # they are unqualified internals too, the same as the extension's other entry
                # points above. `SparseArrays.sparse!` is that package's
                # in-place `sparse`, never marked public there, and how `_allocate_from_pattern`
                # builds the host-side CSR arrays it hands to `metal_sparse_csr` -- the same
                # combiner `SparseMatrixCSC`'s own method already reaches for by the same name.
                :_gpu_functional,
                :_profile_available,
                :_profile_eltype,
                :_profile_label,
                :_profile_spelling,
                :_profile_time,
                :_profile_sweeps,
                :metal_sparse_csr,
                :metal_sparse_csc,
                Symbol("sparse!"),
                # BrambleMetalExt's device sparse placeholder types
                # subtype `Metal.GPUArrays`'s own `AbstractGPUSparseMatrixCSR`/
                # `AbstractGPUSparseMatrixCSC` until tagged Metal.jl ships the real
                # `MtlSparseMatrixCSR`/`MtlSparseMatrixCSC` -- upstream internals that neither
                # `Metal` nor `GPUArrays` declares public, with no public alternative to reach
                # them by. Adapting those placeholders to the device
                # (`Metal.Adapt.adapt_structure`/`adapt`) reaches `Adapt` and `GPUArrays`
                # themselves the same way, through `Metal`'s own non-public re-export of each.
                :AbstractGPUSparseMatrixCSR,
                :AbstractGPUSparseMatrixCSC,
                :Adapt,
                :GPUArrays,
                # `Dual` (BrambleForwardDiffExt): ForwardDiff declares no public type for its
                # dual numbers, and the extension must dispatch on `ForwardDiff.Dual` itself.
                :Dual,
                # `_KronDeviceDiagonal`, `_KronDeviceSparse` (BrambleKroneckerExt, commit
                # ece71258): the device-resident factor types `mul!` dispatches on, named in
                # the extension's method signatures. Plain internals, not a launch hook.
                :_KronDeviceDiagonal,
                :_KronDeviceSparse,
                # `SparseArrays.getcolptr` (src/assembly/kronecker.jl, commit ece71258): copies a
                # factor's column pointers to the device; no public accessor exists.
                :getcolptr,
                # `Base.inferencebarrier` (src/assembly/bilinear_execution.jl): the fallback for a
                # transposed pair whose two block tuples differ in length, a case the types
                # already rule out, so the barrier keeps it from being inferred at all. In
                # BramblePolyesterExt, `_rerun!` sits behind it, so a sweep's caller does not
                # infer the host rerun over the user function.
                :inferencebarrier,
                # `Base.sigatomic_begin`, `Base.sigatomic_end` (BramblePolyesterExt): defer
                # SIGINT across each guarded `@batch` join (gpena/Bramble.jl#1066).
                # `Base.allocatedinline`, `Base.isbitsunion`: how the erased payload's encoder
                # tells a field held by reference, or an inline union, from its declared type.
                :sigatomic_begin,
                :sigatomic_end,
                :allocatedinline,
                :isbitsunion,
                # `Core.kwcall`: named in `precompile(Core.kwcall,
                # (...))` directives in `src/precompile/solver_sessions.jl` and
                # `src/precompile/form_sessions.jl`, caching the keyword-call entry
                # signature a REPL call dispatches to -- otherwise inlined into the
                # workload's static calls and never cached standalone. The documented
                # lowering target of a keyword call, but not declared public in `Core`.
                :kwcall,
                # `Base.indexed_iterate`: named in `precompile(Base.indexed_iterate, ...)`
                # in `src/precompile/form_sessions.jl`, caching the `(1, v)` destructure of
                # `simplify_ast`'s `_scale_parts` for a raw source naming no component.
                # Lowering target of tuple destructuring, not declared public in `Base`.
                :indexed_iterate,
                # `Base.deepcopy_internal` (src/mesh/mesh1d_build.jl): the method `deepcopy`
                # documents for a type that needs its own deep copy; a deep-copied mesh takes
                # a fresh identity there.
                :deepcopy_internal,
                # `Base.typename`, `Base.unwrap_unionall` (src/assembly/block_extract.jl): a
                # generated function rebuilds an operator wrapper around a new operand from
                # the wrapper's own type; Base has no public accessor for a type's wrapper.
                :typename,
                :promote_op,
                :unwrap_unionall,
                # `Base.Experimental.@max_methods` (src/space/vectorelement.jl): caps `element`
                # at one method so a method an extension adds invalidates none of its callers
                # (#755); neither the module nor the macro has a public spelling.
                :Experimental,
                Symbol("@max_methods"),
                # `Base.@nospecializeinfer` (src/assembly/bilinear_traversal.jl, the
                # factored-product predicates): keeps inference from specialising a
                # type-level predicate that folds to a constant (#763, #765); Base has no
                # public spelling for it.
                Symbol("@nospecializeinfer"),
                # The names below are reached only from extensions whose triggers the
                # quality group never loads (Makie, Meshes, ChainRulesCore), so this
                # list went unchecked for them until verify_subplan's `--quality` loaded
                # every trigger. The Enzyme extensions' own names live in
                # `explicit_imports_enzyme.jl`.
                #
                # `_pde_solve_adjoint`, `_check_square_for_adjoint` (BrambleChainRulesExt,
                # BrambleEnzymeExt): the adjoint solve and its squareness check that both AD
                # extensions' `pde_solve` rules share.
                :_pde_solve_adjoint,
                :_check_square_for_adjoint,
                :_fdm_adjoint_symmetric,
                # `Core.MethodInstance` (src/utils/graph_copy.jl): one member of the
                # `_Opaque` union of values `_graph_copy` treats as constants.
                :MethodInstance,
                # `SparseArrays.UMFPACK.UmfpackWS` (src/solvers/default_factorization.jl): the
                # UMFPACK solve workspace `DefaultFactorization` keeps on Julia 1.14, where
                # `ldiv!` takes it (JuliaSparse/SparseArrays.jl#1222); SparseArrays does not
                # make it public.
                :UmfpackWS,
                # `physical_mesh`, `_is_polygon_trial`, `_polygon_element`,
                # `_physical_values` (BrambleMakieExt): what `_ghost_plot_data` reads off a
                # ghost-space element to plot it.
                :physical_mesh,
                :_is_polygon_trial,
                :_polygon_element,
                :_physical_values,
                # `_ilu0_rows`, `_ilu0_refactor!`, `_ilu_same_pattern`, `_ILU_GRAIN`,
                # `_ilu_row_diagonals`, `_throw_ilu0_csc`, `_throw_ilu0_pattern`,
                # `_throw_ilu0_storage`, `_check_ilu0_eltype` (BrambleSparseMatricesCSRExt):
                # the row-engine constructor, refactor and pattern check, the row-diagonal
                # scan, the element-type check, and the shared error helpers a one-based CSR
                # matrix reaches so it skips the CSC copy.
                :_ilu0_rows,
                :_check_ilu0_eltype,
                :_ilu0_refactor!,
                :_ilu_same_pattern,
                :_ILU_GRAIN,
                :_ilu_row_diagonals,
                :_throw_ilu0_csc,
                :_throw_ilu0_pattern,
                :_throw_ilu0_storage,
                # `Base.CoreLogging` (BrambleMeshesExt): silences `Meshes.viz` in the
                # precompile workload with `with_logger(NullLogger())`.
                :CoreLogging,
                # `EnzymeRules.inactive`, `EnzymeRules.inactive_type` (src/): the marks
                # beside the functions and types they make inactive. EnzymeCore documents
                # extending both and declares neither public.
                :inactive,
                :inactive_type,
                _ENZYME_IGNORE...
            )
        ) === nothing
    end

    # `BrambleEnzymeExt` and `BrambleEnzymePolyesterExt` are checked on their own, with the
    # names `explicit_imports_enzyme.jl` lists: in this process when Enzyme is loaded here,
    # otherwise in a child that loads it, so Enzyme stays out of the quality files after this
    # one. The child run has to name both extensions, so a child that never reached the
    # checks cannot pass.
    @testset "Enzyme extensions" begin
        if _ENZYME_LOADED
            @test isempty(enzyme_ext_imports(; ignore = _ENZYME_IGNORE))
        else
            ok, output = _enzyme_child()
            ok || @info "the Enzyme extensions' import checks failed" output
            @test ok
            @test occursin("ENZYME_EXTS_CHECKED BrambleEnzymeExt BrambleEnzymePolyesterExt",
                output)
        end
    end

    @testset "Self-qualified accesses declared" begin
        @test check_no_self_qualified_accesses(Bramble) === nothing
    end
end

end # module QualityExplicitImportsTests
