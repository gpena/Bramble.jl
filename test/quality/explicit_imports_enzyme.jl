# What `BrambleEnzymeExt` and `BrambleEnzymePolyesterExt` take from other modules, and how.
#
# The same checks as `explicit_imports.jl`, run on the two Enzyme extensions alone. Enzyme is
# not in `test/Project.toml`, and loading it into the quality process would reach `jet.jl`
# and every file after it, so `explicit_imports.jl` runs `enzyme_ext_imports` in a child
# Julia process that loads Enzyme from a temporary environment. When the Enzyme extensions
# are loaded in that process anyway (`verify_subplan.sh --quality` loads every weak
# dependency), it checks them in process and applies `ENZYME_EXT_IGNORE` to its own checks,
# so the two runs agree.
#
# This file is not a test module: it defines two names and is `include`d into the module
# that uses them, the quality file or the child's `Main`. It needs `Bramble` and `Polyester`
# loaded first, so that both extensions exist, and Enzyme.

using Bramble: Bramble
using ExplicitImports: check_all_explicit_imports_are_public,
                       check_all_explicit_imports_via_owners,
                       check_all_qualified_accesses_are_public,
                       check_no_implicit_imports, check_no_self_qualified_accesses,
                       check_no_stale_explicit_imports

# The two extensions as `name => module`, in the order the child reports them. A module is
# `nothing` when its triggers are not loaded.
function enzyme_extensions()
    (
        :BrambleEnzymeExt => Base.get_extension(Bramble, :BrambleEnzymeExt),
        :BrambleEnzymePolyesterExt => Base.get_extension(Bramble, :BrambleEnzymePolyesterExt))
end

# Every name below is a deliberate reach into a module's internals. None is public there, and
# none should be: the extensions run Bramble's own sweeps band by band to differentiate them,
# and extend Enzyme's custom-rule interface. Listing each one here makes a new one fail
# the check, not slip through. One list serves every check; a name is ignored
# wherever it shows up, as an import, a qualified access or a stale import.
#
# A name that another extension reaches too stays in the matching list of
# `explicit_imports.jl` as well: that file runs without Enzyme, and this one runs on
# the Enzyme extensions alone.
const ENZYME_EXT_IGNORE = (
    # `_graph_copy`, `_accumulate!`, `_add`, `_has_float`, `_zero_bits`, `_slab`,
    # `_slab_block`, `_zero_lane!`, `_spacing_target`, `_copy_spacing`, `_entered!`,
    # `_difference_tangent!`,
    # `_difference_adjoint!`, `_average_tangent!`, `_difference_tape`, `_factor_weights`,
    # `_mask_chunks`
    # (src/utils/graph_copy.jl): the copy walkers both extensions' rules run, copying a
    # value's graph to give a task its own shadow, the counter of rule entries, the
    # lane bodies and difference tape both threaded rules share, and the weight rebuild
    # and mask word tuple that cross `@batch` (src/space/dot_kernels.jl). Not public.
    :_graph_copy,
    :_accumulate!,
    :_add,
    :_has_float,
    :_zero_bits,
    :_slab,
    :_slab_block,
    :_zero_lane!,
    :_spacing_target,
    :_copy_spacing,
    :_entered!,
    :_difference_tangent!,
    :_difference_adjoint!,
    :_average_tangent!,
    :_difference_tape,
    :_factor_weights,
    :_mask_chunks,
    # `_Buffer`, `_Opaque`, `_copy_value`, `_fill_copy!` (BrambleEnzymePolyesterExt): the
    # walkers' wrapper types and leaf copies, which its `@batch` rules extend. Not public.
    :_Buffer,
    :_Opaque,
    :_copy_value,
    :_fill_copy!,
    # `_seed_shadows`, `_merge_shadows!`, `_root` (src/utils/graph_copy.jl): a task's copies
    # of a call's shadows, their merge after the join, and the storage under a written array.
    # Not public.
    :_seed_shadows,
    :_merge_shadows!,
    :_root,
    # `_shadow`, `_lanes`, `_forward_result` (BrambleEnzymeExt): the stubs it fills, which
    # BrambleEnzymePolyesterExt calls (`_forward_result`). Not public.
    :_shadow,
    :_lanes,
    :_forward_result,
    # `_rule_entries` (BrambleEnzymeExt): imported only so the extension's tests read the
    # shared rule counter as `ext._rule_entries`; the module itself never calls it, which
    # is what the stale-import check would report.
    :_rule_entries,
    # `_band_range`, `_difference_band_adjoint!`, `_difference_spacing_adjoint!`,
    # `_difference_band_spacing_tangent!` (src/operators/difference.jl): the per-band
    # bodies of the difference sweep and their transposes and tangents, which both
    # extensions run band by band under their rules. Not public.
    :_band_range,
    :_difference_band_adjoint!,
    :_difference_spacing_adjoint!,
    :_difference_band_spacing_tangent!,
    # `_difference_band!`, `_average_band!`, `_average_band_adjoint!`,
    # `_centered_average_band!`, `_centered_average_band_adjoint!`, `_band_unbox`,
    # `_cut_band!`, `_kron_line_band!`, `_kron_fused!`: the per-band bodies of the
    # difference, average, cut-cell and Kronecker sweeps that a rule names in a method
    # signature or inactivates. `_kron_diag`, `_kron_term`: a Kronecker factor's diagonal
    # and the constructor of a term, which the adjoint of a Kronecker product rebuilds its
    # terms with. Not public.
    :_difference_band!,
    :_average_band!,
    :_average_band_adjoint!,
    :_centered_average_band!,
    :_centered_average_band_adjoint!,
    :_band_unbox,
    :_cut_band!,
    :_kron_line_band!,
    :_kron_diag,
    :_kron_term,
    :_kron_fused!,
    # `_kron_check_terms`, `_ghost_kron_axis_space` (BrambleEnzymeExt): the Kronecker
    # constructor's factor check, which a rule marks inactive, and the padded 1D space of a
    # ghost axis, which a reverse rule replaces (#1524). Not public.
    :_kron_check_terms,
    :_ghost_kron_axis_space,
    # `KroneckerTerm`, `_KronSweep`, `_KronBand`, `_KronTridiag`, `_kron_has_sweep`,
    # `_kron_has_band`, `_kron_stores` (src/assembly/): a Kronecker term and the kinds of
    # its axis-1 line, which the `CpuPolyester` rule rebuilds with a factor's shadow in
    # place and whose stored entries its reverse writes (#1583). Not public.
    :KroneckerTerm,
    :_KronSweep,
    :_KronBand,
    :_KronTridiag,
    :_kron_has_sweep,
    :_kron_has_band,
    :_kron_stores,
    # `_run_bands!`, `_spawn_bands!`, `_threaded_bands_ref!`, `_static_bands!`,
    # `_static_for!`, `_static_band_colour!`, `_static_colour!`,
    # `_static_cut_band_colour!`, `_in_threaded_region`, `_mf_run_bands!`: the band,
    # colour and static runners of the threaded policies, whose types the rules in
    # `ext/BrambleEnzymeExt/threaded.jl` dispatch on. Not public.
    :_run_bands!,
    :_spawn_bands!,
    :_threaded_bands_ref!,
    :_static_bands!,
    :_static_for!,
    :_static_band_colour!,
    :_static_colour!,
    :_static_cut_band_colour!,
    :_in_threaded_region,
    :_mf_run_bands!,
    # `_team_bands!`, `_team_for!`, `_team_partials!`,
    # `_team_band_colour!`, `_team_colour!`, `_team_cut_band_colour!` are the
    # `CpuThreadTeams` namesakes of the `_static_*` runners, which the same rules cover
    # (gpena/Bramble.jl#1293). `_team_chunks!` is the hook the team's chunks go through,
    # which the derivative loops call. `_partials` is the per-type partials buffer the rule
    # pairs with a zeroed shadow.
    :_team_bands!,
    :_team_for!,
    :_team_partials!,
    :_team_band_colour!,
    :_team_colour!,
    :_team_cut_band_colour!,
    :_team_chunks!,
    :_partials,
    # `_team_dot`, `_team_dot_masked`, `_team_csr_spmv!`: the team's dot and compressed-row
    # kernels the fixed rules hook, and `_late`, the inference barrier `_team_run!` calls
    # `_team_chunks!` through.
    :_team_dot,
    :_team_dot_masked,
    :_team_csr_spmv!,
    :_late,
    # `_launch_band_colour!`, `_launch_colour!`, `_launch_cut_band_colour!`,
    # `_launch_band_replay!`, `_launch_colour_replay!`: the launches under the runners, which
    # a rule marks inactive or BrambleEnzymePolyesterExt replays. Not public.
    :_launch_band_colour!,
    :_launch_colour!,
    :_launch_cut_band_colour!,
    :_launch_band_replay!,
    :_launch_colour_replay!,
    # `_batch_for!`, `_batch_axis_for!`, `_batch_scatter_for!`, `_batch_dot`,
    # `_batch_dot_masked`, `_batch_linear_colour_sweep!`, `_batch_linear_band_sweep!`,
    # `_batch_bilinear_band_replay!`, `_batch_bilinear_colour_replay!`, `_batch_run_bands!`,
    # `_batch_broadcast!`, `_batch_csr_spmv!`, `_batch_kron_lines!`, `_batch_mf_bands!`:
    # the `Polyester.@batch` hooks that BrambleEnzymePolyesterExt gives a rule each. Not
    # public.
    :_batch_for!,
    :_batch_axis_for!,
    :_batch_scatter_for!,
    :_batch_dot,
    :_batch_dot_masked,
    :_batch_linear_colour_sweep!,
    :_batch_linear_band_sweep!,
    :_batch_bilinear_band_replay!,
    :_batch_bilinear_colour_replay!,
    :_batch_run_bands!,
    :_batch_broadcast!,
    :_batch_csr_spmv!,
    :_batch_kron_lines!,
    :_batch_mf_bands!,
    # `_MFFusedPlan`, `_MFPass`, `_MF_BAND`, `_MF_NO_COLLECT`, `_mf_apply_parts!`,
    # `_mf_plan`, `_mf_with_geom`, `_mf_data`: the matrix-free
    # product's fused plan, its pass kinds, the method the rules extend and the storage a load
    # hands a solver (`_mf_data`: `parent` for a `VectorElement`, the vector itself
    # otherwise; CHOLMOD takes dense `Vector`s only). Not public.
    :_MFFusedPlan,
    :_MFPass,
    :_MF_BAND,
    :_MF_NO_COLLECT,
    :_mf_apply_parts!,
    :_mf_plan,
    :_mf_with_geom,
    :_mf_data,
    # `_ActionTarget`, `_ReplayTarget`, `ActionSink`, `_replay_point!`,
    # `_scatter_linear_point!`, `_write_components!`, `_mask_bit`, `SeparableWeights`,
    # `_BandArg`, `MarkedIndicesUnion`: the assembly and replay
    # targets, sinks and per-point steps, the mask word reader and the separable weights
    # the `@batch` bodies take in their signatures. `_mask_chunks` passes a union mask's
    # word vectors across `@batch` for both Polyester extensions; the main list already
    # declares `MarkedIndicesUnion` for that extension. Not public.
    :_ActionTarget,
    :_ReplayTarget,
    :ActionSink,
    :_replay_point!,
    :_scatter_linear_point!,
    :_write_components!,
    :_mask_bit,
    :SeparableWeights,
    :_BandArg,
    :MarkedIndicesUnion,
    # `_AssemblyCache`, `_BilinearPoint`, `_LinearPoint`, `_FillBlock`, `_ScatterTo`,
    # `BilinearForm`, `GhostMatrixFreeOperator`, `AbstractMeshType` (BrambleEnzymeExt): the assembly types
    # the rules name in method signatures or read the fields of. None is exported or
    # public.
    :_AssemblyCache,
    :_BilinearPoint,
    :_LinearPoint,
    :_FillBlock,
    :_ScatterTo,
    :BilinearForm,
    :GhostMatrixFreeOperator,
    :AbstractMeshType,
    # `_assemble_relation`, `_dense_block_solve`, `_nonsingular`, `_copy_markers`,
    # `_refresh!`, `_composite_structure`, `_relation_ghosts!`, `_check_composite_ghosts`
    # (BrambleEnzymeExt): the ghost relation's assembly, its block solve and the flag of that
    # solve, which the relation rules replace, and five helpers they mark inactive. Not
    # public.
    :_assemble_relation,
    :_dense_block_solve,
    :_nonsingular,
    :_copy_markers,
    :_refresh!,
    :_composite_structure,
    :_relation_ghosts!,
    :_check_composite_ghosts,
    # `_pde_solve_adjoint` and `_check_square_for_adjoint` are the adjoint solve and its
    # squareness check that both AD extensions' `pde_solve` rules share.
    # `_fdm_adjoint_symmetric` is the stub the Kronecker extension fills and the rule for
    # `fdm_solve` asks. `_gmg_setup` and `_gmg_solve_loop` are `gmg_solve`'s keywords and
    # checks and its cycle loop, which the multigrid rules share. `DefaultFactorization` is
    # the type `:default` factors into, which the rules mark inactive and take the adjoint
    # factor from. None is public.
    :_pde_solve_adjoint,
    :_check_square_for_adjoint,
    :_fdm_adjoint_symmetric,
    :_gmg_setup,
    :_gmg_solve_loop,
    :DefaultFactorization,
    # `_levelset_grid`, `_levelset_box_bounds` (BrambleEnzymeExt): the level-set mesh's
    # grid fit and its box bounds, which the geometry rules differentiate. Not public.
    :_levelset_grid,
    :_levelset_box_bounds,
    # `_ghost_mf_mul!`, `_throw_ghost_mf_busy` (BrambleEnzymeExt): the ghost matrix-free
    # product's body, which its reverse rule differentiates, and the error of its `busy`
    # flag, which that rule takes as `mul!` does. Not public.
    :_ghost_mf_mul!,
    :_throw_ghost_mf_busy,
    # `_ilu0_refactor!`, `_ilu_sweep!`, `_ilu_forward_band!`, `_ilu_backward_band!`,
    # `_ldiv_start!` (BrambleEnzymeExt): the row engine's refactor and triangular sweeps,
    # which the reverse rules for `ilu0!` and `ldiv!` run and replay (#1492). Not public.
    :_ilu0_refactor!,
    :_ilu_sweep!,
    :_ilu_forward_band!,
    :_ilu_backward_band!,
    :_ldiv_start!,
    # `_ghost_mf_route`, `_ghost_mf_route_mul!` (BrambleEnzymeExt): the branch a ghost
    # matrix-free product takes and the product restricted to it, so the reverse rule
    # differentiates one branch (gpena/Bramble.jl#1543). Not public.
    :_ghost_mf_route,
    :_ghost_mf_route_mul!,
    # `_FacetRelation`, `Base.inferencebarrier` (BrambleEnzymeExt): the relation rebuilt
    # with its facet constant, and the barrier that compiles each relation's forward
    # derivative when the reverse rule first runs it (gpena/Bramble.jl#1507). Not public.
    :_FacetRelation,
    :inferencebarrier,
    # `Base.RefValue`, `Base.Broadcast.Broadcasted`, `Base.sigatomic_begin`,
    # `Base.sigatomic_end`: named in rule signatures for a `Ref` operand and a lazy
    # broadcast, and deferring SIGINT across a guarded `@batch` join. Base documents none
    # of them as public.
    :RefValue,
    :Broadcasted,
    :sigatomic_begin,
    :sigatomic_end,
    # `EnzymeRules.augmented_primal`/`reverse`/`forward`/`inactive`/`inactive_kwarg`/
    # `inactive_type`, `Enzyme.guess_activity`: the custom-rule interface, which Enzyme
    # documents extending this way and exports none of (an exported `reverse` would
    # shadow `Base`'s own for anyone who `using`s `EnzymeRules`).
    :augmented_primal,
    :reverse,
    :forward,
    :inactive,
    :inactive_kwarg,
    :inactive_type,
    :guess_activity
)

# The problems the checks of `explicit_imports.jl` find in the two Enzyme extensions, minus
# `ignore`: a vector of `(; extension, check, problem)`, empty when there are none. Errors
# when an extension is not loaded, since an extension that is not there would pass every
# check. `check` names the ExplicitImports function and `problem` is the exception it
# returns. With `ignore = ()` it is not empty, so a caller can tell a check that runs from
# one that finds nothing because it looked at nothing.
function enzyme_ext_imports(; ignore::Tuple = ENZYME_EXT_IGNORE)
    checks = (
        check_no_implicit_imports, check_no_stale_explicit_imports,
        check_all_explicit_imports_via_owners, check_all_explicit_imports_are_public,
        check_all_qualified_accesses_are_public, check_no_self_qualified_accesses)
    found = NamedTuple{(:extension, :check, :problem), Tuple{Symbol, Symbol, Any}}[]
    for (name, ext) in enzyme_extensions()
        ext === nothing && error("$name is not loaded: load Enzyme and Polyester before ",
            "checking it, or the checks below would pass for an extension that is not there")
        for check in checks
            problem = check(ext, pathof(ext); ignore, throw = false)
            problem === nothing || push!(found, (; extension = name, check = nameof(check), problem))
        end
    end
    return found
end
