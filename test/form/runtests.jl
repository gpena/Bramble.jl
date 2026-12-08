# Standalone entry point: `include("test/form/runtests.jl")` alone in a fresh session
# runs this subsystem's tests without going through the full test/runtests.jl.
isdefined(Main, :TestUtils) || include(joinpath(@__DIR__, "..", "TestUtils.jl"))

@testset "Forms" begin
    if TestUtils.in_shard("forms-1")
        include("dirichlet_constraints.jl")
        include("reaction_flux.jl")
        include("difference_ast.jl")
        include("operators.jl")
        include("inner_products.jl")
        include("linear.jl")
        include("linear_restriction.jl")
        include("dirac.jl")
        include("source_operators.jl")
        # Behind `slow`: `for (nm, op) in (("D₋ₓ", D₋ₓ), ("D₊ₓ", D₊ₓ), ...)` binds `op` to a
        # `Union` of the seven operator types being swept, and each iteration runs a full
        # `form()`/`assemble()` on it -- 417ms/test, 11.7s total, against a ~65-95ms/test median
        # elsewhere in this subsystem. Same class of bug as vector_calculus.jl below: a runtime
        # loop over a heterogeneous tuple of operators forces the Union through the whole
        # assembly pipeline. A cost of how the test is written, not of the feature.
        TestUtils.WITH_SLOW_TESTS && include("coefficient_shift.jl")
        include("interpolation.jl")
        include("bilinear.jl")
        include("assemble_add.jl")
        # Replay sinks hold the storage vector and array-parametric positions (#437).
        include("replay_sinks.jl")
        # A refill after `markers!` re-records instead of replaying stale positions (#465).
        include("replay_markers.jl")
        # An Int32 sparse target gets Int positions in the searching sweep (#469).
        include("int32_scatter.jl")
        include("zero_form.jl")
        include("coordinate_walk.jl")
        include("cross_mesh_blocks.jl")
        include("interpolation_operator.jl")
        include("normal.jl")
        include("skew.jl")
        include("symmetry.jl")
        include("markers.jl")
        # Restricted terms bound to marker ids, the walk reading word bits (#437).
        include("marker_ids.jl")
        include("extended_operators.jl")
        include("symmetrize.jl")
        include("autodiff.jl")
        include("forwarddiff_smoke.jl")
        # A grid-function coefficient swapped in a built form, Dual included (#985).
        include("rebind.jl")
        include("common.jl")
        # Real coefficients converted once at `form`, one AST type per value (#912).
        include("scalar_coefficients.jl")
        include("block_extract.jl")
        include("component.jl")
        include("centered_average.jl")
        include("nested_operators.jl")
        include("centered_vector_calculus.jl")
        # The ghost-point plan (v4.0.0): its files are split between the three shards by cost.
        include("laplacian_form.jl")
        # A stencil of more than 32 entries stays on the unrolled paths (#853).
        include("long_stencil_allocations.jl")
        # Every runtime in-place function, warm, at 0 B under `Serial()` (#854).
        include("zero_allocations.jl")
        include("repeated_assemble.jl")
        include("rank_one.jl")
        include("padding_zero.jl")
        include("vector_sums.jl")
    end

    # In `rest`, not forms-1, to even the two shards' wall time (TestUtils.TEST_SHARD).
    if TestUtils.in_shard("rest")
        # The exact Jacobian assembled from the form's AST, `a + ∂a` (#1141).
        include("assembled_jacobian.jl")
        # The same on composite spaces, routed per block (#1144).
        include("assembled_jacobian_blocks.jl")
        # The threaded refill replays the recorded nzval positions.
        include("threaded_replay.jl")
        # Code the part 5 file splits left under the Weekly per-file coverage floor.
        include("split_file_coverage.jl")
    end

    if TestUtils.in_shard("forms-2")
        include("stencil_pattern.jl")
        # Behind the `slow` group (TestUtils.WITH_SLOW_TESTS): at ~46s it is the most expensive
        # file in this subsystem, and most of that is the structural half -- the AST-derived
        # pattern checked against SparseConnectivityTracer's AD-traced one as ground truth, in
        # 1D, 2D and 3D. That is a cross-check against another package, so it moves when that
        # package or the simplifier moves rather than when an operator does. Daily on both
        # platforms, and in any run with no group set, including this file's own standalone one.
        TestUtils.WITH_SLOW_TESTS && include("jacobian_pattern.jl")
        # Mixed composite/scalar pairs: dependency-free, so on every push.
        include("jacobian_pattern_blocks.jl")
        include("type_cached_assemble.jl")
        include("semidiscrete.jl")
        # v3.3.0 plan (memory scaling): the dependency-free Kronecker operator (S5.1). It
        # needs no weak dependency, so it runs with the rest of this subsystem rather than
        # behind the `ext` group.
        include("kronecker.jl")
        include("kronecker_projection.jl")
        include("kronecker_block.jl")
        # The critics' edge cases for the general Kronecker operators (#427, #439, #442).
        include("kronecker_edge.jl")
        # Matrix-free application of any bilinear form.
        include("matrix_free.jl")
        include("expression.jl")
        # Composite trial/test functions through the symbolic `∇ₕ`/`εₕ`/`divₕ` builders (S6.5).
        # Behind `slow`: its hand-expanded comparison functions (`hand_strain`, in particular)
        # branch on `i == j` to return structurally different `LazyOp` subtrees, so Julia infers
        # their result as a `Union`; summing D² (9 in 3D) of those unioned subtrees through
        # `innerₕ`/`+`/`assemble` is what costs this file ~159s of its ~160s total -- 100%
        # compile, on meshes too small to cost anything at runtime. That is a cost of how the
        # *test* is written, not of the feature, so it is parked behind `slow` (daily on both
        # platforms) rather than paid on every push until the hand-expanded helpers are
        # rewritten to keep each term's type concrete (gpena/Bramble.jl -- compile-time issue).
        TestUtils.WITH_SLOW_TESTS && include("vector_calculus.jl")
        # Guards the linear compile cost of many-term forms by measuring it directly, rather than
        # waiting for a SIGKILLed CI job. Behind `slow`, like the files above: it catches a
        # regression that moves with the simplifier/assembly pipeline, not with a per-push change.
        TestUtils.WITH_SLOW_TESTS && include("compile_scaling.jl")
        # The ghost-point plan (v4.0.0): the rest of its files.
        include("ghost_facet_operators.jl")
        include("ghost_assembly.jl")
        include("ghost_dirichlet.jl")
        include("ghost_lift.jl")
        include("ghost_rank_one.jl")
        include("two_spaces.jl")
        include("warm_composite.jl")
        include("simplifier.jl")
        # Behind `slow`, like compile_scaling.jl: a compile bound on the assembly pipeline.
        TestUtils.WITH_SLOW_TESTS && include("compile_assembly.jl")
    end

    # The ghost shard also runs test/ghost/, which compiles the ghost paths these files use.
    if TestUtils.in_shard("ghost")
        include("ghost_mode_a.jl")
        include("ghost_corners.jl")
        include("ghost_constrained.jl")
        include("ghost_time_data.jl")
        include("ghost_semidiscrete.jl")
    end
end
