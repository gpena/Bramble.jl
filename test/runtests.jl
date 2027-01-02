if abspath(PROGRAM_FILE) == @__FILE__
    using Pkg
    test_dir = @__DIR__
    bramble_dir = abspath(joinpath(test_dir, "../"))
    Pkg.activate(joinpath(test_dir, "."))
    Pkg.develop(; path = bramble_dir)
    Pkg.instantiate()
end

using Test
using Bramble

# Two Enzyme warnings flood Weekly's `ad-*` shards, hundreds per file, and say nothing a test
# does not already check.
# - "Cannot deduce type" means type analysis guessed a type. LLVM.jl logs it with `@warn`. A
#   bad guess gives a wrong gradient, and every gradient here is checked against a reference.
# - "Using fallback BLAS replacements" means Enzyme differentiates a BLAS call through a
#   generic Julia version. Only speed is at stake, and the file times show that.
# This logger drops both and, when the process exits, prints one line with the counts and the
# BLAS routines involved. The Enzyme child processes run this file too, so each file gets its
# own line. Enzyme 0.13 sends the BLAS one through GPUCompiler's `@safe_warn`, which writes to
# `Core.stderr` with a logger of its own, so this filter never sees it there.
# `__bramble_run_enzyme_child` drops it from the child's stderr instead.
struct __BrambleEnzymeWarningFilter{L <: Base.CoreLogging.AbstractLogger} <:
       Base.CoreLogging.AbstractLogger
    logger::L
    type_guesses::Threads.Atomic{Int}
    blas_fallbacks::Threads.Atomic{Int}
    blas_routines::Set{String}
    lock::ReentrantLock
end
function Base.CoreLogging.min_enabled_level(f::__BrambleEnzymeWarningFilter)
    Base.CoreLogging.min_enabled_level(f.logger)
end
function Base.CoreLogging.shouldlog(f::__BrambleEnzymeWarningFilter, args...)
    Base.CoreLogging.shouldlog(f.logger, args...)
end
function Base.CoreLogging.catch_exceptions(f::__BrambleEnzymeWarningFilter)
    Base.CoreLogging.catch_exceptions(f.logger)
end
function Base.CoreLogging.handle_message(f::__BrambleEnzymeWarningFilter, level, message,
        _module, args...; kwargs...)
    if level == Base.CoreLogging.Warn && message isa AbstractString
        path = fullname(_module)
        if :LLVM in path && occursin("Enzyme: Cannot deduce type", message)
            Threads.atomic_add!(f.type_guesses, 1)
            return nothing
        elseif :Enzyme in path && startswith(message, "Using fallback BLAS replacements")
            Threads.atomic_add!(f.blas_fallbacks, 1)
            @lock f.lock for m in eachmatch(r"\"(\w+)\"", message)
                push!(f.blas_routines, replace(m[1], r"_?64_$" => ""))
            end
            return nothing
        end
    end
    return Base.CoreLogging.handle_message(f.logger, level, message, _module, args...; kwargs...)
end
const __bramble_enzyme_warnings = __BrambleEnzymeWarningFilter(
    Base.CoreLogging.global_logger(), Threads.Atomic{Int}(0), Threads.Atomic{Int}(0),
    Set{String}(), ReentrantLock())
Base.CoreLogging.global_logger(__bramble_enzyme_warnings)
atexit() do
    f = __bramble_enzyme_warnings
    parts = String[]
    f.type_guesses[] > 0 && push!(parts, "$(f.type_guesses[]) type guesses")
    f.blas_fallbacks[] > 0 && push!(parts,
        "$(f.blas_fallbacks[]) BLAS fallbacks ($(join(sort!(collect(f.blas_routines)), ", ")))")
    isempty(parts) || println("  hidden Enzyme warnings: ", join(parts, "; "))
end

# The 8 shared test helpers (alloc_test, @test_allocs, _fd, _tri, _nonuniform_points,
# _zero_boundary!, _matches_fd, _run_example_page) used to live here, back when every test
# file was `include`d into bare `Main` and so already shared this namespace with them. Now
# that every test file is its own module, they live in their own module instead, reached
# explicitly via `using ..TestUtils: ...` from whichever file needs them.
include("TestUtils.jl")

# Read from TestUtils rather than from `ENV` directly, so that a subsystem's own
# `runtests.jl` -- a standalone entry point that never reaches this file -- resolves the
# group the same way this does.
const __bramble_test_group = TestUtils.TEST_GROUP

# `full` deliberately does *not* imply `quality`. No workflow runs `full`: nightly.yml splits
# it into its `slow` and `backends` halves, and a local `.claude/scripts/test.sh full` is its
# only caller. Aqua/JET/explicit-imports/exports/invalidations already run daily in
# `nightly.yml`'s own `quality` job, so repeating them under `full` would learn nothing the
# daily run had not already reported. `full` now means "everything the daily
# workflows do not already cover": the unit suite across both Julia versions, the expensive
# AD backends, the package extensions and the manual snippets.
#
# A local `.claude/scripts/test.sh` run with no argument gets `unit` (its own default,
# `.claude/scripts/test.sh`'s `ARG="${1:-${BRAMBLE_TEST_GROUP:-unit}}"`) -- deliberately the
# fast, every-push subset, not `quality` or `slow`. `unit` is only the *script's* default:
# `TestUtils.TEST_GROUP` itself falls back to `all` (see below) for any invocation that does
# not go through the script, e.g. a bare `Pkg.test()` or a subsystem's own standalone
# `runtests.jl` with no `BRAMBLE_TEST_GROUP` set.
const __bramble_with_quality = __bramble_test_group in ("all", "quality")
const __bramble_with_unit_tests = __bramble_test_group in ("all", "unit", "full", "slow")

# `slow` is `unit` plus the blocks whose cost is out of proportion to what a *push*
# learns from them: `unit` is the quick local group, and CI.yml and nightly.yml run `slow`.
# TestUtils holds the definition (WITH_SLOW_TESTS, read by the subsystem runtests.jl files and
# test files), and the list, with measured costs.

# GPU tests are off in every group until milestone 38 closes; TestUtils holds the switch and says how to
# turn them back on.
const __bramble_with_gpu_tests = TestUtils.WITH_GPU_TESTS

# The expensive differentiation backends (Enzyme and the policy crossings). Enzyme is not in
# test/Project.toml: nightly.yml installs it for the `ad-*` shards, and each file skips when it is
# absent, so a local run reports a skip rather than an error.
#
# The AD extension files (sparse AD and the AD backend verification) run here too, not under
# `ext`, so that `ext` is CPU extensions only.
#
# `backends` is `ad` plus `ext` with no unit suite: nightly.yml runs it as one half of the
# full suite and `slow` as the other, since the Julia 1.12 legs outgrew one 90-minute job.
const __bramble_with_ad_backends = __bramble_test_group in ("ad", "full", "backends")

# The Makie/Meshes weak deps: `test/Project.toml` lists them (so
# `Pkg.instantiate()` always resolves and can precompile them), but they are only ever
# `using`-d, and so only ever pay their compile cost, behind this group -- every push
# otherwise gets none of that weight. CPU extensions only: the AD extension files run in
# `ad`, the Metal files in `gpu` and the extension-dependent example pages in `examples`.
const __bramble_with_ext_backends = __bramble_test_group in ("ext", "full", "backends")

# The four Metal files, in their own group and only with GPU tests switched on (TestUtils
# says how). Each also skips its device kernels on a CI runner (`_run_gpu_tests()`).
const __bramble_with_gpu_group = __bramble_with_gpu_tests && __bramble_test_group == "gpu"

# The worked-example pages themselves, run rather than mirrored: each is a Literate script
# whose `#src` assertions pin the numbers it renders. What they uniquely catch is a
# number the documentation *publishes* going stale, which is the documentation build's
# concern, so they form their own group and no other group runs them: `pages.jl` (the
# pages that need only the test environment) and `ext_pages.jl` (the pages that load a
# stiff solver, `NonlinearSolve`, `LinearSolve` or `AlgebraicMultigrid`).
const __bramble_with_examples = __bramble_test_group == "examples"

# Every convergence study -- a refinement sequence with an observed order asserted -- lives
# under test/convergence/ and runs only here, in its own group, so CI.yml can give it a leg
# of its own beside the `slow` shards; nightly.yml runs it too, for coverage. `all` and
# `full` include them.
const __bramble_with_convergence = __bramble_test_group in ("all", "full", "convergence")

# The combinatorial grids in full (gpena/Bramble.jl#789): `unit` runs each grid's cover,
# `slow` the cover plus a random draw (TestUtils `_grid_sample`), and this group every
# combination, once a day (nightly.yml). Only the files holding such grids run here.
const __bramble_with_grids = __bramble_test_group == "grids"

# `manual/test_snippets.jl` checks that the code in the 12-chapter PDF manual still
# compiles and gives the answers it claims. Kept out of the every-push groups because it
# assembles several real PDE systems (seconds, not milliseconds) and, unlike the operator
# tests, doesn't catch anything a change to the manual's own prose wouldn't also need a
# human to re-read for.
#
# `manual/` is entirely gitignored (the manual is written and built outside version
# control, by request), so this file does not exist on a fresh checkout -- including CI's.
# `isfile` below makes this a local-only check: it runs when a maintainer has the manual
# checked out and asks for the `full` group, and skips with a clear `@info` (not silently)
# everywhere else, rather than erroring on a file that was never going to be there.
const __bramble_manual_snippets_path = joinpath(
    @__DIR__, "..", "manual", "test_snippets.jl"
)
const __bramble_with_manual_snippets = __bramble_test_group == "full" && isfile(__bramble_manual_snippets_path)
if __bramble_test_group == "full" && !__bramble_with_manual_snippets
    @info "Skipping manual snippets: manual/test_snippets.jl not found (manual/ is gitignored, so this is expected outside a machine that has it checked out locally)."
end

# `assemble_parallel!`/`Parallel()`-backend correctness is only genuinely exercised when
# more than one thread is actually available -- on one thread the multi-colour sweep never
# runs concurrently, so nothing can race, and the tests that check it degrade to
# `@test_skip` (test/form/linear.jl's "Parallel vs serial agreement", test/form/bilinear.jl's
# "Determinism under threads"). CI sets `JULIA_NUM_THREADS` above 1, so this only fires for a
# local `Pkg.test()`, which defaults to one thread -- without this, that run reads as "all
# green" with five-plus concurrency assertions quietly never having run at all.
if __bramble_with_unit_tests && Threads.nthreads() == 1
    @warn "Running on a single thread ($(Threads.nthreads())): concurrency assertions for assemble_parallel!/Parallel() are skipped (@test_skip), not passed. Run `julia --threads=auto` (or pass `julia_args = \`--threads=auto\`` to `Pkg.test`) to actually exercise them."
end

if __bramble_with_unit_tests
    @testset verbose=true "Core library" begin
        # `BRAMBLE_TEST_SHARD` (TestUtils) splits this block over CI runners: the form tests
        # run under `forms-1` and `forms-2` (test/form/runtests.jl divides them, gives
        # `ghost` its five ghost files and `rest` three Jacobian files), the ghost tests under
        # `ghost`, the three space/autodiff files under `autodiff`, everything else here, the
        # solver tests included, under `rest`, except the utilities, grid space and static
        # allocation tests, which run under `forms-2`. Unset, all of it runs.
        if TestUtils.in_shard("forms-2")
            include("utils/runtests.jl")
        end

        if TestUtils.in_shard("rest")
            include("geometry/runtests.jl")
            include("mesh/runtests.jl")
        end

        # vector_elements.jl stays in `rest`; no other file imports from it.
        if TestUtils.in_shard(("forms-2", "rest"))
            @testset "Grid spaces" begin
                if TestUtils.in_shard("forms-2")
                    include("space/gridspaces.jl")
                    include("space/weights_staleness.jl")
                end
                TestUtils.in_shard("rest") && include("space/vector_elements.jl")
                if TestUtils.in_shard("forms-2")
                    include("space/backend_profile.jl")
                    include("space/ghost_gridspace.jl")
                    include("space/ghost_vector.jl")
                    include("space/ghost_vector_operators.jl")
                end
            end
        end

        if TestUtils.in_shard("rest")
            @testset "Operators" begin
                include("space/difference.jl")
                include("space/star_difference.jl")
                include("space/star_vector_calculus.jl")
                include("space/centered_difference.jl")
                include("space/centered_vector_calculus.jl")
                include("space/cross_weighted_difference.jl")
                include("space/sbp_identities.jl")
                include("space/sobolev_inequalities.jl")
                include("space/discrete_calculus_identities.jl")
                include("space/commutation.jl")
                include("space/jump.jl")
                include("space/shift.jl")
                include("space/average.jl")
                include("space/centered_average.jl")
                include("space/dimensional_dispatch.jl")
                include("space/inplace_operators.jl")
                include("space/threaded_stencils.jl")
                include("space/threaded_vector_calculus.jl")
                include("space/threaded_broadcast.jl")
                include("space/operators.jl")
                include("space/operator_docstrings.jl")
                include("space/inner_product.jl")
                include("space/inner_plus_boundary.jl")
                include("space/conservation.jl")
                include("space/composite_operators.jl")
                include("space/interpolation.jl")
                include("space/interpolation_bounds.jl")
                include("space/interpolation_outside.jl")
                include("space/inference_allocation.jl")
                include("space/element_type.jl")
            end
        end

        if TestUtils.in_shard("autodiff")
            @testset "Autodiff" begin
                include("space/autodiff.jl")
                include("space/autodiff_backends.jl")
                include("space/ad_coverage.jl")
            end
        end

        if TestUtils.in_shard(("forms-1", "forms-2", "ghost", "rest"))
            include("form/runtests.jl")
        end

        if TestUtils.in_shard("ghost")
            include("ghost/runtests.jl")
        end

        if TestUtils.in_shard("rest")
            include("solvers/runtests.jl")
            # The default factorization's tests share the contract the `ext` group's
            # direct-solver files use, so the contract loads here when `ext` has not.
            isdefined(Main, :ExtSolverContracts) || include("ext/SolverContracts.jl")
            include("solvers/default_factorization.jl")
            include("exporters/runtests.jl")
        end

        if TestUtils.in_shard("forms-2")
            # Static allocation verification. Lives under `quality/` because that is what
            # it is, but runs with the unit group because it is the one quality gate cheap enough
            # to pay on every push (3 s, against minutes for JET), and an allocation regression
            # is exactly the kind of thing that should not wait for the nightly to surface it.
            # The `quality` group picks it up too, below, when the unit group is not running.
            @testset "Static allocations" begin
                include("quality/alloccheck.jl")
            end
        end
    end
end

if __bramble_with_convergence
    include("convergence/runtests.jl")
end

if __bramble_with_quality
    @testset verbose=true "\nQuality" begin
        include("quality/aqua.jl")
        include("quality/exports.jl")
        include("quality/public_docs.jl")
        include("quality/explicit_imports.jl")
        include("quality/source_imports.jl")
        include("quality/testset_names.jl")
        include("quality/jet.jl")
        # These two check the test suite itself, not the package. They stay out of `unit`
        # and run with the rest of this group in nightly.yml.
        include("quality/type_stability.jl")
        include("quality/test_env.jl")
        include("quality/invalidations.jl")
        include("quality/claude_plugin.jl")
        include("quality/coverage_exemptions.jl")
        # Already run above with the unit group; included here so a `quality`-only run
        # (nightly's second job) still covers it, without running it twice for `all`.
        __bramble_with_unit_tests || include("quality/alloccheck.jl")
    end
end

# One file of the `ENZYME_FILES`, with what it needs. `autodiff_heavy.jl` reuses
# `check_backend` and `_ad_problems`, so autodiff_backends.jl comes first (the unit suite
# has already included it when it runs in the same process). Every Enzyme file is reached
# through that list, never by its own `include` here: ext/enzyme_forward_assembly.jl (#1124)
# included directly would run a second time, in the parent process. The unit suite includes
# space/ad_coverage.jl for its ForwardDiff half, so a parent that ran it already (the `autodiff`
# shard is in this process) skips the second include; the Enzyme half runs only in the file's
# own child.
function __bramble_include_enzyme_file(file)
    file == "space/ad_coverage.jl" && isempty(TestUtils.TEST_FILE) &&
        __bramble_with_unit_tests && TestUtils.in_shard("autodiff") && return nothing
    file == "space/autodiff_heavy.jl" && !__bramble_with_unit_tests &&
        include("space/autodiff_backends.jl")
    include(file)
    return nothing
end

# The `ENZYME_FILES` of this run's `ad-*` shard, or all of them when no shard is set.
function __bramble_shard_enzyme_files()
    filter(
        file -> TestUtils.in_shard(TestUtils.ENZYME_FILE_SHARDS[file]), TestUtils.ENZYME_FILES)
end

# The Enzyme files that fail on Julia 1.14.0-rc1 with Enzyme 0.13.226 (Weekly run
# 50551337785): threaded reverse gradients segfault in the GC, and the rest hit the Enzyme
# errors gpena/Bramble.jl#1379 tracks. On 1.14 they skip and start no process, except in
# Weekly.yml's run (`TestUtils.RUN_VERSION_SKIPS`); the other Enzyme files run.
# enzyme_threadteams_ext.jl is here because its ad-11 half timed out.
# enzyme_relations_dense.jl was part of enzyme_relations.jl then and has not been tried alone.
const __BRAMBLE_ENZYME_FAILS_114 = ("space/ad_coverage.jl", "space/autodiff_policies.jl",
    "ext/enzyme_polyester_hooks.jl", "ext/enzyme_ghost_mf_dynamic.jl",
    "ext/enzyme_ghost_mf_beta_zero.jl", "ext/enzyme_threaded_ext.jl",
    "ext/enzyme_threadteams_ext.jl", "ext/enzyme_relations.jl", "ext/enzyme_relations_dense.jl",
    "ext/enzyme_relations_threaded.jl", "ext/chainrules_enzyme_ext.jl",
    "ext/enzyme_forward_assembly.jl", "ext/enzyme_threaded_corner.jl")

# Each Enzyme file in a Julia process of its own, never all in one: one rule file alone peaks
# near 7 GB and what it compiles stays resident (TestUtils, `ENZYME_FILES`). The child is this
# script again, with `BRAMBLE_TEST_FILE` set and the group `ad`, so it runs that one file and
# nothing else. `Base.julia_cmd()` carries this process's coverage, `--optimize` and
# `--check-bounds` flags; the thread count is passed beside it, and `--project` carries the
# test environment.
#
# The files known to fail run last and are stopped `__BRAMBLE_KNOWN_FAILURES_END` seconds
# after this process started, so one that hangs costs no other file its result.
const __BRAMBLE_KNOWN_FAILURES_END = 300 * 60
const __bramble_started = time()
function __bramble_run_enzyme_files()
    script = @__FILE__
    fails(file) = VERSION >= v"1.14-" && file in __BRAMBLE_ENZYME_FAILS_114
    for file in sort!(collect(__bramble_shard_enzyme_files()); by = fails)
        if fails(file) && !TestUtils.RUN_VERSION_SKIPS
            @testset "$file" begin
                @test_skip "Enzyme on Julia 1.14: gpena/Bramble.jl#1379"
            end
            continue
        end
        julia = `$(Base.julia_cmd()) --threads=$(Threads.nthreads())`
        cmd = `$julia --project=$(Base.active_project()) -e "include(ARGS[1])" $script`
        cmd = addenv(cmd, "BRAMBLE_TEST_GROUP" => "ad", "BRAMBLE_TEST_CHILD" => "true",
            "BRAMBLE_TEST_SHARD" => (isempty(TestUtils.TEST_SHARD) ? nothing : TestUtils.TEST_SHARD),
            "BRAMBLE_TEST_FILE" => file)
        @testset "$file" begin
            if fails(file)
                left = __BRAMBLE_KNOWN_FAILURES_END - (time() - __bramble_started)
                TestUtils.record_known_failure(
                    file, left > 0 && __bramble_run_enzyme_child(cmd; limit = left))
            else
                @test __bramble_run_enzyme_child(cmd)
            end
        end
    end
    return nothing
end

# Runs one Enzyme child and forwards its stderr, less Enzyme's "Using fallback BLAS
# replacements" warnings (two lines each: `┌ Warning: ...`, `└ @ Enzyme.Compiler ...`). One
# line after the file counts them and names the routines, as the logger above does for the
# warnings it sees. Returns whether the child succeeded. With a finite `limit` in seconds, the
# child gets a process group of its own, killed whole when the time is up: a grandchild left
# alive would hold the pipe open.
function __bramble_run_enzyme_child(cmd; limit = Inf)
    err = Pipe()
    proc = run(pipeline(Cmd(cmd; detach = isfinite(limit)); stdout = stdout, stderr = err);
        wait = false)
    close(err.in)
    timer = isfinite(limit) ? Timer(limit) do _
        println("  stopped after ", round(Int, limit), " s")
        ccall(:kill, Cint, (Cint, Cint), -getpid(proc), Base.SIGKILL)
    end : nothing
    count, routines, at = 0, Set{String}(), false
    for line in eachline(err; keep = true)
        plain = replace(line, r"\e\[[0-9;]*m" => "")
        at && startswith(lstrip(plain), "└") && (at = false; continue)
        m = match(r"Warning: Using fallback BLAS replacements for \((.*)\)", plain)
        at = m !== nothing
        if at
            count += 1
            for r in eachmatch(r"\"(\w+)\"", m[1])
                push!(routines, replace(r[1], r"_?64_$" => ""))
            end
            continue
        end
        print(stderr, line)
    end
    wait(proc)
    timer === nothing || close(timer)
    count > 0 && println("  hidden Enzyme BLAS fallbacks: ", count, " (",
        join(sort!(collect(routines)), ", "), ")")
    return success(proc)
end

if __bramble_with_ad_backends &&
   (!isempty(TestUtils.TEST_FILE) || any(TestUtils.in_shard, TestUtils.AD_SHARDS))
    @testset verbose=true "AD backends (expensive)" begin
        if !isempty(TestUtils.TEST_FILE)
            # A child of `__bramble_run_enzyme_files`: this one file.
            __bramble_include_enzyme_file(TestUtils.TEST_FILE)
        else
            # The files that need no Enzyme, in this process.
            if TestUtils.in_shard("ad-4")
                include("ext/sparse_ad_ext.jl")
                include("ext/ad_backend_verification.jl")
            end
            if TestUtils._have(:Enzyme)
                __bramble_run_enzyme_files()
            else
                # Each file skips its Enzyme parts and runs the rest here.
                foreach(__bramble_include_enzyme_file, __bramble_shard_enzyme_files())
            end
        end
    end
end

if __bramble_with_manual_snippets
    @testset verbose=true "Manual snippets" begin
        include(__bramble_manual_snippets_path)
    end
end

if __bramble_with_ext_backends
    @testset verbose=true "Package extensions" begin
        # The contract the direct-solver backend files share, loaded before them and
        # reached as `using ..ExtSolverContracts: ...`. The guard lives here rather than
        # inside those modules: an `include` executed inside one of them would define
        # `SolversDefaultFactorizationTests.ExtSolverContracts`, which
        # `using ..ExtSolverContracts` would not then resolve to. Same shape as the
        # `TestUtils` guards in the subsystem runtests.jl files.
        isdefined(Main, :ExtSolverContracts) || include("ext/SolverContracts.jl")

        if TestUtils.in_shard("ext-solvers")
            include("ext/makie_ext.jl")
            include("ext/meshes_ext.jl")
            include("ext/sciml_ext.jl")
            include("ext/algebraicmultigrid_ext.jl")
            include("ext/ilu_preconditioner_ext.jl")
            include("ext/ic_preconditioner_ext.jl")
            # Off macOS it checks the refusals; on macOS it needs a working AppleAccelerate.
            (TestUtils.WITH_ACCELERATE || !Sys.isapple()) &&
                include("ext/appleaccelerate_ext.jl")
            include("ext/mumps_ext.jl")
            # The `ForwardDiff.Dual` route of `pde_solve` (BrambleForwardDiffExt): the primal
            # factored once for every partial. Its oracle is a dense `lu` of the `Dual` matrix.
            include("ext/forwarddiff_ext.jl")
            # The memory-scaling milestone's own backend/operator extensions (v3.3.0 plan S3.1,
            # S5.2, S7.2): SparseMatrixCSR assembly and the Kronecker.jl fast-diagonalisation
            # solve; the Polyester-backed CpuPolyester sweeps follow in their own shard.
            # Grouped with the other package-extension files above rather than the every-push
            # suite because each needs its own weak dependency loaded.
            include("ext/sparse_csr_ext.jl")
            include("ext/kronecker_ext.jl")
            include("ext/kronecker_refactorize.jl")
            # BrambleChainRulesExt: the pde_solve rrule's own math, checked against finite
            # differences and by hand. It needs only ChainRulesCore (a test/Project.toml
            # dependency), so it runs here, not in "AD backends (expensive)". Enzyme/Mooncake
            # composition is chainrules_enzyme_ext.jl there.
            include("ext/chainrules_ext.jl")
        end
        if TestUtils.in_shard("ext-polyester")
            include("ext/polyester_ext.jl")
            include("ext/polyester_parity.jl")
            include("ext/ghost_polyester.jl")
            include("ext/ghost_vector_polyester.jl")
            include("ext/ghost_semidiscrete_polyester.jl")
            include("ext/zero_allocations_polyester.jl")
            include("ext/zero_allocations_threadteams.jl")
            include("ext/threadteams_ext.jl")
            include("ext/threadteams_one_thread.jl")
            include("ext/mf_interp_policies.jl")
            # Row-parallel ILU(0): needs Polyester, ThreadTeams and SparseMatricesCSR.
            include("ext/ilu_rows_ext.jl")
        end
    end
end

if __bramble_with_gpu_group
    @testset verbose=true "GPU (Metal)" begin
        include("ext/metal_ext.jl")
        include("ext/metal_fullstack.jl")
        include("ext/metal_form_assembly.jl")
    end
end

if __bramble_with_examples
    @testset verbose=true "Worked examples" begin
        include("examples/pages.jl")
        include("examples/ext_pages.jl")
        include("examples/claude_plugin.jl")
    end
end

if __bramble_with_grids
    # One testset per file, so the summary has a row per file, as the `ad-*` shards' have.
    @testset verbose=true "Full combinatorial grids" begin
        @testset "form/nested_operators.jl" begin
            include("form/nested_operators.jl")
        end
        @testset "form/operators.jl" begin
            include("form/operators.jl")
        end
        @testset "form/matrix_free.jl" begin
            include("form/matrix_free.jl")
        end
        # Each file below holds a grid whose non-cover rows run only here: the cover runs
        # in unit or slow (`_grid_sample`, TestUtils).
        # combinatorial tables, #759 caps per row
        @testset "form/bilinear.jl" begin
            include("form/bilinear.jl")
        end
        # the #759 composition grid
        @testset "form/simplifier.jl" begin
            include("form/simplifier.jl")
        end
        # stencil and D x shape grids; loads Polyester
        @testset "ext/polyester_ext.jl" begin
            include("ext/polyester_ext.jl")
        end
        # policy x type x dimension grids of the ghost backends
        @testset "ghost/backends.jl" begin
            include("ghost/backends.jl")
        end
        # the ghost-assembly cases outside the cover
        @testset "form/ghost_assembly.jl" begin
            include("form/ghost_assembly.jl")
        end
    end
end
