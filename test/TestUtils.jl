# Shared test helpers, in one place rather than duplicated per file.
#
# Every subsystem test file is now its own module (test/<dir>/<name>.jl ->
# module <Dir><Name>Tests ... end), so a name defined here is reached explicitly via
# `using ..TestUtils: name1, name2` -- never implicitly, matching this package's own
# explicit-import convention (STANDARDS.md, bramble-code-review).
#
# These used to live at the top of runtests.jl, back when every test file was included
# into bare Main and so already shared one namespace with them. Two of them, `_fd` and
# `_tri`, used to also be duplicated verbatim in individual files (space/autodiff.jl and
# form/autodiff.jl; form/symmetrize.jl and form/autodiff.jl) before that; hoisting them
# once here is what fixed the silent-overwrite hazard the first time.
module TestUtils

using Test
using LinearAlgebra: kron, mul!, norm
using SparseArrays: SparseMatrixCSC, nonzeros, spdiagm, spzeros
using DifferentiationInterface: AutoForwardDiff, derivative
using ForwardDiff
using Printf: @sprintf
using Random: Random, Xoshiro
import Bramble
using Bramble: ×, Rₕ, Rₕ!, Serial, VectorElement, assemble, backend, box, change_points!, components, domain,
               element, form, gridspace, inner₊, innerₕ, interval, iterative_refinement!, mesh, npoints, space,
               ∇ₕ
using Bramble: indices, point
using Bramble: Dcₓ, Dcᵧ, D₋ₓ, D₋ᵧ, assemble!, avgₕ, inner₊ₓ, inner₊ᵧ, levelset, matrix_free_operator, pde_solve,
               points, polygon, polygon_spaces, Δₕ, ∂ₙ, ∂ₙₙ

# The test group, read once here rather than in each entry point, so that a subsystem's own
# `runtests.jl` -- which is a standalone entry point and does not go through
# test/runtests.jl -- decides the same way the full suite does. test/runtests.jl reads these
# too; see its own comments for what each group means.
const TEST_GROUP = get(ENV, "BRAMBLE_TEST_GROUP", "all")

# `BRAMBLE_TEST_SHARD` narrows the `unit` block to one of five parts, so CI can run each on
# its own runner. `forms-1` and `forms-2` are the two halves of test/form/ (minus five ghost
# files) and forms-2 also the utilities, grid space and static allocation tests, `ghost` is
# test/ghost/ with those five test/form/ghost_*.jl files, and `rest` is the remainder of the
# unit block, test/solvers/ included. Whole files move between shards
# to even the leaf wall time. Over CI runs 42874843597, 42921380241 and 42924761109 the
# test files took a mean 12.9 min on forms-1, 21.2 on forms-2, 19.8 on ghost and 14.1 on
# rest. assembled_jacobian.jl, assembled_jacobian_blocks.jl and threaded_replay.jl then
# moved from forms-2 to forms-1 and test/solvers/ from ghost to rest, and run 43016874048
# measured 18.5, 21.1, 14.5 and 21.8. forms-2 kept its time. ghost_semidiscrete.jl took
# 339 s there, against a mean 216 s before, paying the compilation the moved files had
# paid. That file is in `ghost` now. By runs 46556539540 to 46707027799 rest had grown to
# about 31 min of tests, against 23.5 for forms-1, 18.6 for forms-2 and 18.3 for ghost, so
# the utilities, grid space (all but vector_elements.jl, which stayed in `rest`) and
# static allocation tests went to forms-2.
# Runs 46797006249 and 46846039985 measured 22.7 to 26.2 min on forms-1, 19.3 to 21.6 on
# forms-2, 17.7 to 19.0 on ghost and 24.9 to 26.6 on rest, about 11 min of it
# space/ad_coverage.jl alone, while the `convergence` leg sat at 8. So `autodiff`, a fifth
# shard, took ad_coverage.jl with autodiff.jl and autodiff_backends.jl, and has its own
# CI.yml leg (it ran after the convergence group until that leg grew to 33 min);
# assembled_jacobian.jl, assembled_jacobian_blocks.jl and threaded_replay.jl went from
# forms-1 to rest.
# A file's time depends on what its shard compiled
# before it, so the file times of one split do not add up to another's, so measure a move.
# It also narrows the package extensions block (the `ext` and
# `backends` groups) to one of two parts, and the `backends`
# group's AD block to one of eleven more, which Weekly.yml runs on separate runners: `ext-solvers`
# is the plotting, solver and Kronecker files, `ext-polyester` the Polyester files, and `ad-1`
# to `ad-11` the AD files (`ENZYME_FILE_SHARDS`). Unset runs everything, which is what every local run does; the quality, gpu,
# examples and grids blocks ignore it. The gate sits at the include sites in
# test/runtests.jl and test/form/runtests.jl, through `in_shard`.
const TEST_SHARD = get(ENV, "BRAMBLE_TEST_SHARD", "")

const TEST_SHARDS = ("forms-1", "forms-2", "ghost", "rest", "autodiff", "ext-solvers", "ext-polyester", "ad-1",
    "ad-2", "ad-3", "ad-4", "ad-5", "ad-6", "ad-7", "ad-8", "ad-9", "ad-10", "ad-11")

"""
    in_shard(name)
    in_shard(names::Tuple)

True when no shard is selected or the selected shard is `name` (one of `names`). Throws an
`ArgumentError` for a `name`, or a `BRAMBLE_TEST_SHARD`, outside `TEST_SHARDS`, since a
misspelt shard would select nothing and pass green.
"""
in_shard(names::Tuple) = any(in_shard, names)
function in_shard(name::AbstractString)
    unknown(shard) = ArgumentError("unknown test shard $(repr(shard)); expected one of $TEST_SHARDS")
    name in TEST_SHARDS || throw(unknown(name))
    isempty(TEST_SHARD) || TEST_SHARD in TEST_SHARDS || throw(unknown(TEST_SHARD))
    return isempty(TEST_SHARD) || TEST_SHARD == name
end

# `slow` is the every-push gate's overflow: the unit suite plus the files whose cost is out
# of proportion to what a *push* learns from them. CI.yml (macOS, per push) runs `unit` and
# so skips them; nightly.yml runs `slow` on both platforms once a day, and Weekly.yml
# runs `slow` as the suite half of its matrix. A run with no group set gets `all`, which includes them --
# so `.claude/scripts/test.sh` and a bare `Pkg.test` are unaffected.
#
# What is behind it, and why, with the measured cost of each on Julia 1.13, macOS, 4
# threads, against a 6m06s `unit` run:
#
# (The worked-example pages, 1m03.8s, used to sit here; they are the `examples` group now,
# which the documentation workflow runs and no other group does.)
#
#   form/jacobian_pattern.jl      ~46s   the AST-derived sparsity pattern checked against
#                                        SparseConnectivityTracer's AD-traced pattern as
#                                        ground truth in 1D/2D/3D, plus Newton solves that
#                                        use it. The expensive half is a cross-check against
#                                        another package, and it moves when that package or
#                                        the simplifier moves, not when an operator does.
#   form/nested_operators.jl             the full operator-pair grid (81/135 pairs, ~309s
#                                        locally). The cyclic cover of the same pairs
#                                        stays in `unit`.
#   form/vector_calculus.jl     ~159s   composite ∇ₕ/εₕ/divₕ checked against a hand-expanded
#                                        form (S6.5). The cost is 100% compile: the
#                                        hand-expanded helpers branch on `i == j` to return
#                                        structurally different `LazyOp` subtrees, so Julia
#                                        infers a `Union`, then sums D² (9 in 3D) of them
#                                        through `innerₕ`/`+`/`assemble`. A cost of how the
#                                        test is written, not of the feature -- see its own
#                                        comment in form/runtests.jl.
#   form/coefficient_shift.jl   ~11.7s  a coefficient inside a shifting node, swept over
#                                        seven operator kinds via `for (nm, op) in ((...))`.
#                                        `op` is a `Union` of all seven, so each iteration's
#                                        `form()`/`assemble()` infers over the whole Union --
#                                        417ms/test against a ~65-95ms/test median elsewhere
#                                        in this subsystem. Same class of cost as
#                                        vector_calculus.jl above, smaller in absolute terms.
#   the 15 Supposition testsets   ~20s   named `... (Supposition)`, plus meshnd.jl's
#                                        "Refinement invariants", gridspaces.jl's "Partition
#                                        of unity" and jump.jl's "Leibniz product rule",
#                                        which are `@check` blocks under a plainer name.
#                                        719 of the suite's assertions, and they are a
#                                        search: running them more often beats running them
#                                        sooner, because each run draws different inputs.
#                                        The deterministic tests each one sits beside stay
#                                        on the gate, so a property moving here never leaves
#                                        its operator uncovered.
#
# Each Supposition testset is gated at its own site rather than centrally, with
# `WITH_SLOW_TESTS && @testset ...` so the block keeps its indentation. The `Non-vacuous`
# guards nested inside two of them travel with their property, which is right: a guard that
# a property is not vacuously true has no job in a run where the property does not execute.
const WITH_SLOW_TESTS = TEST_GROUP in ("all", "slow", "full", "grids")

# Whether the tests load AppleAccelerate and call it: on macOS.
const WITH_ACCELERATE = Sys.isapple()

# Combinatorial grids (gpena/Bramble.jl#789). A test that checks every combination of a few
# lists (operator pairs, taps over operands, form cases) compiles a form per combination, so
# its cost grows with the product of the lists. `_grid_sample` runs such a grid at three
# sizes:
#
#   unit    the cover alone: a deterministic subset, chosen by the test, that puts every
#           item through on each side. No randomness on the push gate.
#   slow    the cover plus `budget` more, drawn at random from the rest (nightly.yml).
#   grids   every combination (Weekly.yml; `.claude/scripts/test.sh grids` locally). The
#           group runs only the files that hold such grids, listed in test/runtests.jl.
#
# The draw is seeded by `GRID_SEED` mixed with the grid's name, so each grid draws
# independently of the others and of the order they run in. `GRID_SEED` is
# `BRAMBLE_TEST_GRID_SEED` when set, else drawn afresh per run, so successive nightlies
# reach different parts of each grid. A draw is rerun exactly, on the same Julia version,
# with `BRAMBLE_TEST_GRID_SEED=<seed> .claude/scripts/test.sh slow`.
const WITH_FULL_GRIDS = TEST_GROUP == "grids"
const GRID_SEED = let s = get(ENV, "BRAMBLE_TEST_GRID_SEED", "")
    isempty(s) ? rand(Random.RandomDevice(), UInt32) : parse(UInt32, s)
end

"""
    _grid_sample(name, items, incover, budget)

The combinations of `items` to run in this group: those satisfying `incover` under `unit`,
those plus `budget` drawn from the rest under `slow`, and all of them under `grids`. Order
within `items` is kept.
"""
function _grid_sample(name::AbstractString, items, incover, budget::Integer)
    all_items = collect(items)
    WITH_FULL_GRIDS && return all_items
    WITH_SLOW_TESTS || return filter(incover, all_items)
    rest = findall(!incover, all_items)
    rng = Xoshiro(hash(name, UInt64(GRID_SEED)))
    drawn = rest[Random.randperm(rng, length(rest))[1:min(budget, length(rest))]]
    keep = map(incover, all_items)
    keep[drawn] .= true
    return all_items[keep]
end

# Whether a 3D mesh may be built: every group but `unit` (gpena/Bramble.jl#650). It is keyed
# on `unit` itself and not on `WITH_SLOW_TESTS`, which is also false in `ext` and `backends`,
# where the Polyester and Metal files still run their 3D cases. `TEST_DIMS` is the dimension
# loop for a test that covers each dimension: `for D in TEST_DIMS`, or
# `filter(>=(2), TEST_DIMS)` for one that starts at 2D. A case that is 3D only takes
# `WITH_3D_TESTS && @testset ...`, with a comment that it runs nightly.
const WITH_3D_TESTS = TEST_GROUP != "unit"
const TEST_DIMS = WITH_3D_TESTS ? (1, 2, 3) : (1, 2)

# The guard: under `unit`, building a 3D mesh is an error that names the gate to use, so a
# 3D case added to a unit file later fails on its first run and not at the next timing
# measurement. It is a more specific method of the constructor `mesh` ends in (every 3D mesh
# goes through it), and it does not exist in the other groups.
if !WITH_3D_TESTS
    function Bramble.MeshnD(
            ::Bramble.CartesianProduct{3}, ::Bramble.MeshMarkers, ::CartesianIndices{3},
            ::Bramble.Backend, ::Tuple
    )
        error("a 3D mesh is built under the `unit` group (gpena/Bramble.jl#650): loop over ",
            "`TEST_DIMS` or gate the case with `WITH_3D_TESTS && @testset`; it runs in `slow`")
    end
end

# GPU tests are switched off in every group until milestone 38 closes, bringing the device path to
# parity with the CPU (below). Automatic differentiation tests run. The ForwardDiff and
# DifferentiationInterface ones are in `unit`, their packages being in test/Project.toml. The
# Enzyme ones are in the `backends` group, each file that needs Enzyme in its own Julia
# process (`ENZYME_FILES` below, test/runtests.jl). Enzyme is not in test/Project.toml, so
# Weekly.yml installs it for the `backends` group's `ad-*` shards, and a file run where it is
# absent skips (`_have(:Enzyme)`) rather than erroring.
#   whole files, `unit` (and slow/full/all)
#     space/autodiff.jl, space/autodiff_backends.jl   test/runtests.jl
#     space/ad_coverage.jl (its ForwardDiff half; the Enzyme half is an `ENZYME_FILES` entry)
#     form/autodiff.jl                                test/form/runtests.jl
#     form/jacobian_pattern.jl (also needs `slow`)    test/form/runtests.jl
#   whole files, groups `ad`, `full`, `backends` ("AD backends (expensive)" in runtests.jl)
#     the `ENZYME_FILES`, plus ext/sparse_ad_ext.jl and ext/ad_backend_verification.jl, which
#     need no Enzyme and run in the parent process
#   not gated: ext/chainrules_ext.jl runs in the `ext` group (it needs only ChainRulesCore)
#
# Switched off until milestone 38 (Metal GPU) closes. To turn back on, add Metal, GPUArrays and
# KernelAbstractions to test/Project.toml, set `BRAMBLE_TEST_GPU=true` and run the `gpu`
# group on an Apple Silicon Mac (outside CI, or with `CI` unset, where `_run_gpu_tests()` below
# skips device kernels on a CI runner), then remove this switch once milestone 38 closes.
#   whole files, group `gpu`, ext/metal_ext.jl (which now also holds the "Metal GPU
#     backend" testset that used to sit inline in utils/backends.jl),
#     ext/metal_fullstack.jl, ext/metal_form_assembly.jl.
const WITH_GPU_TESTS = get(ENV, "BRAMBLE_TEST_GPU", "false") == "true"

# Per-file trace, active only under CI (which sets `CI=true`) or `BRAMBLE_TEST_TRACE=1`,
# silent otherwise -- a maintainer's local run stays quiet by default. Exists because macOS
# CI's unit job was once SIGKILLed by a single test file's compile blowing past the runner's
# memory budget (a 27-term 3D form under `--code-coverage`): the job's log ended mid-file with no
# indication which one was running, and no memory figure to compare against. A start line
# printed (and flushed) before each file names the file that was running if the job dies
# partway through; an end line's `maxrss` shows which file actually holds the peak memory,
# since `Sys.maxrss()` is cumulative for the process and so only distinguishes files when
# read at each file's own boundary.
const TRACE_TESTS = get(ENV, "CI", "false") == "true" ||
                    get(ENV, "BRAMBLE_TEST_TRACE", "0") == "1"

# The trace also reports the JIT compile time spent inside each file, read from Julia's
# process-wide counter (summed over threads), so the counter has to be on for the trace.
TRACE_TESTS && Base.cumulative_compile_timing(true)

# Turns the trace above into a budget: unset (the default) is today's behaviour, no check at
# all. Set, `Sys.maxrss()` is the process peak (see the comment on `TRACE_TESTS`), so the
# first file whose *end-of-file* peak crosses the budget is the one that fails -- not
# necessarily the file that allocated the most, only the one that tipped the running total
# over. Parsed once here rather than in every call to `traced_include`.
#
# The budget is a fraction of the machine's memory, not a fixed figure: the peak follows the
# runner's size, since the GC lets the heap grow further before collecting where there is
# more memory. The same forms-1 shard peaked at 2.70 GB on a 7 GB macOS runner and 6.13 GB on
# a 14 GB one (nightly runs 39943360340 and 40009578770), and a fixed budget low enough to
# fail by name on the first is too low for the second.
const MAXRSS_BUDGET_GB = let v = get(ENV, "BRAMBLE_TEST_MAXRSS_FRACTION", "")
    isempty(v) ? nothing : round(parse(Float64, v) * Sys.total_memory() / 1024^3; digits = 2)
end

# The machine's memory and the `--heap-size-hint` the test process got, once at the top of
# the trace, so a high run can be checked against the runner it got. A hint of 0 means none
# was passed. The Enzyme children of runtests.jl (`BRAMBLE_TEST_CHILD`) inherit the parent's
# flags, so the parent's line covers them.
if TRACE_TESTS && !haskey(ENV, "BRAMBLE_TEST_CHILD")
    let total_gb = Sys.total_memory() / 1024^3
        hint_gb = Base.JLOptions().heap_size_hint / 1024^3
        hint = hint_gb == 0 ? "none" : @sprintf("%.2f GB", hint_gb)
        budget = MAXRSS_BUDGET_GB === nothing ? "none" : "$(MAXRSS_BUDGET_GB) GB"
        println(@sprintf("memory: total %.2f GB, heap-size-hint ", total_gb), hint,
            ", maxrss budget ", budget)
        println("columns: wall time, peak RSS in GB (G), its growth in the file, ",
            "compile time summed over threads (can exceed wall); ✗ marks a file with failures")
    end
    flush(stdout)
end

# Prints the start/end trace lines around one `Base.include(Main, path)` call, when active.
# Broken out so the `include` override below (installed once, outside this module) is a
# one-line forward into it.
#
# Format: `▸ path` before the file, then `✓ path  time  peak (+growth)  jit` after it (`✗`
# and a trailing `N failed` when the file's tests recorded failures or errors), with the
# columns aligned and nested includes indented two spaces per level, with the directory left
# off a file that sits in its parent's (`test/timing.jl` restores it). The growth is how far
# the process peak rose during this file, which is what tells files apart. `jit` is the
# compile time spent inside the file, nested files included, summed over threads.
# `test/timing.jl` parses these lines (from a pipe, so it sees both lines, at this precision).
#
# On a terminal the line is shorter (66 columns): the `k/N` progress leads the `✓` line, times
# have one decimal, and a name over 26 characters is cut in the middle. A leaf file's `▸` line
# is overwritten by its `✓` line.
const TRACE_DEPTH = Ref(0)

# On a terminal a leaf file's `▸` line stays unfinished until its `✓` line overwrites it, so a
# file takes one line. Anything else (a pipe, CI) gets both lines, so a crash still names the
# running file. True while such a `▸` line is the last thing printed.
const TRACE_PENDING = Ref(false)

# The files being included, innermost last, each with the testset that was current when it
# began: a testset recorded into that testset is a top-level testset of the file, whatever
# wrapper testsets enclose the include. `test/timing.jl` reads it. Only kept while tracing.
const INCLUDE_STACK = Tuple{String, Any}[]

# `path` as `include` resolves it (against the including file's directory), shown relative to
# the test directory, so `form/matrix_free.jl` and `ghost/matrix_free.jl` are told apart.
function trace_path(path)
    full = normpath(isabspath(path) ? path : joinpath(Base.source_dir(), path))
    root = @__DIR__
    return startswith(full, root * Base.Filesystem.path_separator) ? relpath(full, root) :
           full
end

# The run's progress, `[k/N]` on each test file's start line: `N` counts the leaf files (those
# that include no other test file; a helper with no `@testset` does not count) the suite will reach, found once by walking runtests.jl's syntax and
# evaluating its `if`, `&&` and `||` conditions in `Main`; a condition that cannot be
# evaluated there counts as true. Only the shards and groups decide the count, so it is exact
# unless a file is included from a loop or a computed path.
const TRACE_DONE = Ref(0)
const TRACE_HELPERS = Set{String}()
const TRACE_LEAVES = Ref{Union{Nothing, Set{String}}}(nothing)

function _trace_cond(ex)
    return try
        Core.eval(Main, ex) === true
    catch
        true
    end
end

function _trace_walk!(leaves, file)
    ex = try
        Meta.parseall(read(file, String); filename = file)
    catch
        return false
    end
    found = Ref(false)
    function walk(e)
        e isa Expr || return
        if e.head === :call && e.args[1] === :include && length(e.args) == 2 &&
           e.args[2] isa String
            child = normpath(joinpath(dirname(file), e.args[2]))
            # TestUtils.jl is included before tracing starts, so it never ticks the count.
            child == normpath(@__FILE__) && return
            isfile(child) || return
            # A file with no `@testset` (shared cases, an oracle) is a helper: it is neither
            # counted nor traced, and the file that includes it can still be a leaf.
            if !occursin("@testset", read(child, String))
                push!(TRACE_HELPERS, child)
                return
            end
            found[] = true
            !_trace_walk!(leaves, child) && push!(leaves, child)
        elseif e.head === :if || e.head === :elseif
            _trace_cond(e.args[1]) ? walk(e.args[2]) : length(e.args) > 2 && walk(e.args[3])
        elseif e.head === :&&
            _trace_cond(e.args[1]) && walk(e.args[2])
        elseif e.head === :||
            _trace_cond(e.args[1]) || walk(e.args[2])
        elseif e.head !== :function && e.head !== :macro
            foreach(walk, e.args)
        end
    end
    walk(ex)
    return found[]
end

function _trace_leaves()
    if TRACE_LEAVES[] === nothing
        leaves = Set{String}()
        _trace_walk!(leaves, joinpath(@__DIR__, "runtests.jl"))
        TRACE_LEAVES[] = leaves
    end
    return TRACE_LEAVES[]
end

# One line per `@test_broken` or `@test_skip` result recorded under `ts` that no earlier
# file's line named, with the testsets it sits in, so the summary's Broken count can be
# traced to its tests. A result's expression is all `Test` keeps of it, no line number.
const TRACE_BROKEN_SEEN = Base.IdSet{Any}()

# How many `@test` failures and errors are recorded under `ts`, nested testsets included.
function _trace_failures(ts)
    ts isa Test.DefaultTestSet || return 0
    return sum(ts.results; init = 0) do r
        r isa Union{Test.Fail, Test.Error} ? 1 : r isa Test.AbstractTestSet ? _trace_failures(r) : 0
    end
end

function _trace_broken(ts, path = String[])
    ts isa Test.DefaultTestSet || return nothing
    path = [path; ts.description]
    for r in ts.results
        if r isa Test.Broken && !(r in TRACE_BROKEN_SEEN)
            push!(TRACE_BROKEN_SEEN, r)
            what = r.orig_expr isa AbstractString ? r.orig_expr : "`$(r.orig_expr)`"
            println("  broken (", r.test_type === :skipped ? "@test_skip" : "@test_broken",
                "): ", what, "  (", join(path, " / "), ")")
        elseif r isa Test.AbstractTestSet
            _trace_broken(r, path)
        end
    end
    return nothing
end

# `s` cut to `width` characters by replacing its middle with `…`, so the extension survives.
function _trace_cut(s, width)
    length(s) <= width && return s
    head = (width - 1) ÷ 2 - 1
    tail = width - 1 - head
    return first(s, head) * "…" * last(s, tail)
end

# Watchdog for a file that runs past its limit. It prints a line naming the file and the last
# testset it finished while the job is still stuck, and Julia cannot print that line itself.
# A file stuck in C code (a solver) holds its thread, libuv's event loop runs on the main
# thread, and a stop-the-world GC that a worker asks for waits on the stuck thread. Any
# Julia code that has to run while the hang lasts may never run. A `sh` process prints the
# line instead. It sleeps in a loop, reads two small state files and writes to the job's own
# standard output. `test/timing.jl` parses `▸` and `✓` lines, and the `⏱` line is neither. It
# prints and never kills, since the job's own timeout does that.
#
# Julia keeps the state files current. `ctl`, written by the including thread alone, names
# the innermost file, when it began its own code and when it began at all. `last` holds the
# description of the last testset the file finished. A POSIX thread that Julia adopts for its
# callback writes it, so it takes none of the workers the tests use. That thread may itself
# stall in a GC, and the file then keeps the last state, which stays right because nothing
# finishes while the including thread is stuck. Everything it runs is concrete and compiled
# by a call on the including thread first, and it catches every exception, since an
# uncaught one in an adopted thread ends the process.
#
# One watchdog serves an outermost traced include and every file nested in it. Windows has no
# watchdog.

# Seconds a file's own code may run before a line is printed, and the interval it is printed
# again at (`BRAMBLE_TEST_WATCHDOG_S`, default 600). Read when a watchdog starts, and a
# value that is not a positive number is the default.
function _watchdog_seconds()
    v = tryparse(Float64, get(ENV, "BRAMBLE_TEST_WATCHDOG_S", ""))
    return v === nothing || !isfinite(v) || v <= 0 ? 600.0 : v
end

# What the updating thread reads: the testset that was current when a file began (only a
# `DefaultTestSet` is described), how many results it held then, and the file's id.
struct _WatchdogFile
    testset::Union{Test.DefaultTestSet, Nothing}
    n0::Int
    id::Int
end

# `last` is written through `tmp` from `buf`. `wid` and `wdesc` are the file id and the
# description object it holds (`nothing` for none), so an unchanged round writes nothing.
mutable struct _Watchdog
    dir::String
    last::String
    tmp::String
    buf::Vector{UInt8}
    wid::Int
    wdesc::Union{String, Nothing}
    cur::_WatchdogFile
    stop::Threads.Atomic{Bool}
    exited::Threads.Atomic{Bool}
    printer::Union{Base.Process, Nothing}
end

# The files being included, innermost last: each one's id, start (whole seconds), name as the
# trace shows it, and what the updating thread reads for it. And the running watchdog.
const WATCHDOG_FILES = Tuple{Int, Int, String, _WatchdogFile}[]
const WATCHDOG = Ref{Union{Nothing, _Watchdog}}(nothing)
const WATCHDOG_ID = Ref(0)

# Watchdogs whose thread has not yet said it left, kept reachable for that thread.
const WATCHDOGS = _Watchdog[]

# `text` into `path` by writing a neighbour and renaming it, so a reader never sees half of
# it. Plain libc, no Julia IO: the updating thread must not wait on libuv.
function _put_file(path::String, text::String)::Nothing
    tmp = path * ".tmp"
    f = ccall(:fopen, Ptr{Cvoid}, (Cstring, Cstring), tmp, "w")
    f == C_NULL && return nothing
    GC.@preserve text ccall(:fwrite, Csize_t, (Ptr{UInt8}, Csize_t, Csize_t, Ptr{Cvoid}),
        pointer(text), 1, sizeof(text), f)
    ccall(:fclose, Cint, (Ptr{Cvoid},), f)
    ccall(:rename, Cint, (Cstring, Cstring), tmp, path)
    return nothing
end

# The results `testset` holds, or 0 where it keeps none, read under its lock.
function _result_count(testset)::Int
    testset isa Test.DefaultTestSet || return 0
    return @lock testset.results_lock length(testset.results)
end

# Writes `id`, a space, `desc` (`none` for `nothing`) and a newline into `last`, through
# `buf` and plain libc so that nothing is allocated. The description stops before its first
# newline and within 200 bytes, never inside a character. False if the file can't be opened.
function _write_last(w::_Watchdog, id::Int, desc::Union{String, Nothing})::Bool
    buf = w.buf
    k = ndigits(id)
    x = id
    for i in k:-1:1
        buf[i] = UInt8('0') + (x % 10) % UInt8
        x ÷= 10
    end
    buf[k += 1] = UInt8(' ')
    s = desc === nothing ? "none" : desc
    m = ncodeunits(s)
    n = 0
    while n < m && n < 200 && codeunit(s, n + 1) != UInt8('\n')
        n += 1
    end
    while 0 < n < m && codeunit(s, n + 1) & 0xc0 == 0x80
        n -= 1
    end
    for i in 1:n
        buf[k + i] = codeunit(s, i)
    end
    k += n
    buf[k += 1] = UInt8('\n')
    f = ccall(:fopen, Ptr{Cvoid}, (Cstring, Cstring), w.tmp, "w")
    f == C_NULL && return false
    GC.@preserve buf ccall(:fwrite, Csize_t, (Ptr{UInt8}, Csize_t, Csize_t, Ptr{Cvoid}),
        pointer(buf), 1, k, f)
    ccall(:fclose, Cint, (Ptr{Cvoid},), f)
    ccall(:rename, Cint, (Cstring, Cstring), w.tmp, w.last)
    return true
end

# One round of the updating thread. It finds the last top-level testset the current file has
# finished, after the first `n0` results of the testset it began in. `Test` has no hook at
# testset start, so a testset still running is not in the results and the one before it is
# named. `last` is rewritten only when the file or that description object has changed, and
# a held lock skips the round. Allocates nothing when nothing changed. Never throws.
function _watchdog_update(w::_Watchdog)::Nothing
    try
        cur = w.cur
        testset = cur.testset
        found = nothing
        if testset !== nothing
            lk = testset.results_lock
            trylock(lk) || return nothing
            try
                results = testset.results
                for i in lastindex(results):-1:(cur.n0 + 1)
                    r = results[i]
                    if r isa Test.DefaultTestSet
                        found = r.description
                        break
                    end
                end
            finally
                unlock(lk)
            end
        end
        cur.id == w.wid && found === w.wdesc && return nothing
        _write_last(w, cur.id, found) || return nothing
        w.wid = cur.id
        w.wdesc = found
    catch
    end
    return nothing
end

# The updating thread: every 0.05 s, in a nap in C that stays out of the garbage collector's
# way, until `stop` is set.
function _watchdog_main(arg::Ptr{Cvoid})::Ptr{Cvoid}
    w = unsafe_pointer_to_objref(arg)::_Watchdog
    try
        while !w.stop[]
            @ccall gc_safe = true usleep(50_000::Cuint)::Cint
            _watchdog_update(w)
        end
    catch
    end
    w.exited[] = true
    return C_NULL
end

# The printer, run by `sh`. Once the innermost file has run `s` seconds of its own code it
# prints a line, then again every `s` seconds; it ends when `ctl` says `x` or when the Julia
# process is gone. For the testset it prints `last`'s text if that file is the innermost
# one's, else `none`. `$4` is the Julia pid, `$5` is 1 on a terminal, where the line starts
# a fresh line.
const WATCHDOG_PRINTER = raw"""
ctl=$1; last=$2; s=$3; p=$4; tty=$5; cur=; due=0
while kill -0 "$p" 2>/dev/null; do
  sleep 1
  read -r id since start rel < "$ctl" 2>/dev/null || continue
  [ "$id" = x ] && exit 0
  [ "$id:$since" = "$cur" ] || { cur="$id:$since"; due=$((since + s)); }
  now=$(date +%s)
  [ "$now" -ge "$due" ] || continue
  d=none
  read -r lid ld < "$last" 2>/dev/null && [ "$lid" = "$id" ] && d=$ld
  [ "$tty" = 1 ] && printf '\n'
  printf '⏱ %s  running %ss, last finished testset: %s\n' "$rel" "$((now - start))" "$d"
  due=$((now + s))
done
"""

# `ctl` for the innermost file: its id, when it began its own code, when it began, its name.
function _watchdog_ctl(w::_Watchdog, id, since, start, rel)
    return _put_file(joinpath(w.dir, "ctl"), string(id, ' ', since, ' ', start, ' ', rel, '\n'))
end

# Starts the printer and the updating thread of `w`, which is already `WATCHDOG[]`.
function _watchdog_launch!(w::_Watchdog)
    secs = max(1, ceil(Int, _watchdog_seconds()))
    cmd = Cmd(["sh", "-c", WATCHDOG_PRINTER, "sh", joinpath(w.dir, "ctl"), w.last,
        string(secs), string(getpid()), stdout isa Base.TTY ? "1" : "0"])
    w.printer = run(
        pipeline(cmd; stdin = devnull, stdout = stdout, stderr = stderr); wait = false)
    filter!(x -> !x.exited[], WATCHDOGS)
    push!(WATCHDOGS, w)
    tid = Ref{UInt}(0)
    entry = @cfunction(_watchdog_main, Ptr{Cvoid}, (Ptr{Cvoid},))
    rc = GC.@preserve w ccall(:pthread_create, Cint,
        (Ptr{UInt}, Ptr{Cvoid}, Ptr{Cvoid}, Ptr{Cvoid}),
        tid, C_NULL, entry, pointer_from_objref(w))
    if rc == 0
        ccall(:pthread_detach, Cint, (UInt,), tid[])
    else
        w.exited[] = true
    end
    return nothing
end

# A file begins: starts the watchdog if it is the outermost one, else hands it the file.
# Never throws, and always leaves `WATCHDOG_FILES` one longer.
function _watchdog_enter(rel::String, testset)
    id = (WATCHDOG_ID[] += 1)
    now = floor(Int, time())
    n0 = try
        _result_count(testset)
    catch
        0
    end
    cur = _WatchdogFile(testset isa Test.DefaultTestSet ? testset : nothing, n0, id)
    push!(WATCHDOG_FILES, (id, now, rel, cur))
    Sys.iswindows() && return nothing
    try
        w = WATCHDOG[]
        if w === nothing
            dir = mktempdir()
            last = joinpath(dir, "last")
            w = _Watchdog(dir, last, last * ".tmp", Vector{UInt8}(undef, 256), 0, nothing,
                cur, Threads.Atomic{Bool}(false), Threads.Atomic{Bool}(false), nothing)
            WATCHDOG[] = w
            _watchdog_ctl(w, id, now, now, rel)
            # compiles what the updating thread runs, before it runs it
            _watchdog_update(w)
            _watchdog_launch!(w)
        else
            w.cur = cur
            _watchdog_ctl(w, id, now, now, rel)
        end
    catch
    end
    return nothing
end

# A file ends: hands the watchdog back to the file that holds it, or stops it if none is
# left. Never throws.
function _watchdog_leave()
    pop!(WATCHDOG_FILES)
    w = WATCHDOG[]
    w === nothing && return nothing
    try
        if isempty(WATCHDOG_FILES)
            WATCHDOG[] = nothing
            _put_file(joinpath(w.dir, "ctl"), "x\n")
            w.stop[] = true
            w.printer === nothing || kill(w.printer)
            rm(w.dir; recursive = true, force = true)
        else
            id, start, rel, cur = WATCHDOG_FILES[end]
            w.cur = cur
            _watchdog_ctl(w, id, floor(Int, time()), start, rel)
        end
    catch
    end
    return nothing
end

function traced_include(real_include::F, path) where {F}
    TRACE_TESTS || return real_include(Main, path)
    full = normpath(isabspath(path) ? path : joinpath(Base.source_dir(), path))
    _trace_leaves()
    full in TRACE_HELPERS && return real_include(Main, path)
    indent = "  "^TRACE_DEPTH[]
    full_rel = trace_path(path)
    parent_dir = isempty(INCLUDE_STACK) ? "" : dirname(INCLUDE_STACK[end][1])
    prefix = parent_dir * Base.Filesystem.path_separator
    rel = !isempty(parent_dir) && startswith(full_rel, prefix) ? full_rel[(length(prefix) + 1):end] :
          full_rel
    leaves = _trace_leaves()
    k = full in leaves ? (TRACE_DONE[] += 1) : 0
    progress = k == 0 ? "" : "  [$k/$(length(leaves))]"
    tty = stdout isa Base.TTY
    TRACE_PENDING[] && println()
    TRACE_PENDING[] = false
    if tty && k > 0
        # Left open for the `✓` line to overwrite; it carries the progress then.
        print("▸ ", indent, rel, progress)
        TRACE_PENDING[] = true
    else
        println("▸ ", indent, rel, tty ? "" : progress)
    end
    flush(stdout)
    rss0_gb = Sys.maxrss() / 1024^3
    compile0 = Base.cumulative_compile_time_ns()[1]
    t0 = time()
    TRACE_DEPTH[] += 1
    testset = Test.get_testset()
    failed0 = _trace_failures(testset)
    push!(INCLUDE_STACK, (full_rel, testset))
    _watchdog_enter(rel, testset)
    result = try
        real_include(Main, path)
    catch
        TRACE_PENDING[] && println()
        TRACE_PENDING[] = false
        rethrow()
    finally
        _watchdog_leave()
        pop!(INCLUDE_STACK)
        TRACE_DEPTH[] -= 1
    end
    elapsed = time() - t0
    compile_s = (Base.cumulative_compile_time_ns()[1] - compile0) / 1e9
    maxrss_gb = Sys.maxrss() / 1024^3
    if TRACE_PENDING[]
        print("\r\e[2K")
        TRACE_PENDING[] = false
    end
    failed = _trace_failures(testset) - failed0
    mark = failed > 0 ? "✗ " : "✓ "
    tail = failed > 0 ? "  $failed failed" : ""
    if tty
        w = 2 * ndigits(length(leaves)) + 1
        println(
            mark, lpad(k == 0 ? "" : "$k/$(length(leaves))", w), " ",
            rpad(indent * _trace_cut(rel, 26 - length(indent)), 26),
            @sprintf("%5.1fs %5.2fG +%.2f %4.1fs jit",
                elapsed, maxrss_gb, maxrss_gb - rss0_gb, compile_s), tail
        )
    else
        println(
            mark, rpad(indent * rel, 36), " ",
            @sprintf("%7.2fs %5.2fG +%.2f %6.2fs jit",
                elapsed, maxrss_gb, maxrss_gb - rss0_gb, compile_s), tail
        )
    end
    _trace_broken(testset)
    flush(stdout)
    # A named, failing `@test` beats a SIGKILL with no indication which file was running --
    # the whole reason the trace above exists (see its comment). A `@testset` whose
    # description carries the message is the only way to attach one to a `@test` failure:
    # the `@test` macro itself takes no message argument.
    if MAXRSS_BUDGET_GB !== nothing && maxrss_gb > MAXRSS_BUDGET_GB
        @testset "maxrss $(round(maxrss_gb; digits = 2)) GB > $(MAXRSS_BUDGET_GB) GB: $path" begin
            @test false
        end
    end
    return result
end

# Measure the same call twice and keep the second figure. From Julia 1.14 a `ccall` into a
# lazily loaded library (BLAS through libblastrampoline, so `dot`) allocates 16 B the first
# time each call site runs, while `dlopen` resolves the library's dependencies
# (JuliaLang/julia#65311). Inlining gives every textual call its own site, so a separate
# warm-up call, however many, warms a different site from the one measured.
# `Profile.Allocs` showed the 16 B on each of three calls to `evaluate!` in one function.
# With no keywords, measure `f(args...)` itself: forwarding empty `kwargs...` costs more
# for some calls (`f * u` with a closure `f` in test/form/source_operators.jl).
@inline function alloc_test(f::F, args...; kwargs...) where {F}
    isempty(kwargs) && return _alloc_test_positional(f, args...)
    bytes = 0
    for _ in 1:2
        bytes = @allocated(f(args...; kwargs...))
    end
    return bytes
end

@inline function _alloc_test_positional(f::F, args...) where {F}
    bytes = 0
    for _ in 1:2
        bytes = @allocated(f(args...))
    end
    return bytes
end

# The allocation and bitwise guarantees are stated at `--optimize=1`. At `-O0` nothing is
# inlined, so a wrapper that is free at `-O1` boxes a few hundred bytes (a Kronecker `mul!`
# measured 528 B), and two kernels that round alike from `-O1` up can differ in the last bit
# (`normₕ(u)` against `sqrt(innerₕ(u, u))`: no fused multiply-add, no SIMD reduction).
# `@test alloc_ok(bytes)` and `@test bits_eq(a, b)` demand 0 B and bitwise equality from
# `-O1` up, where every group runs, and tolerate that much at `-O0`, so a run there still
# passes.
const OPTIMIZED = Base.JLOptions().opt_level >= 1
alloc_ok(bytes::Integer) = !OPTIMIZED || bytes == 0
bits_eq(a::T, b::T) where {T <: AbstractFloat} = OPTIMIZED ? a === b : isapprox(a, b; rtol = 4eps(T))

# Allocation test helper: uses a function barrier to avoid @testset closure boxing.
#
# These run under code coverage as well. They used to skip there, on the assumption that
# the instrumentation would perturb the counts, and that assumption cost the suite its
# allocation guarantees exactly where they were most useful: CI runs with coverage, so
# every one of them was skipped there and only ever checked by hand locally.
#
# Measured on Julia 1.12 with --code-coverage=user, the counts are identical either way,
# and the whole suite passes with 0 failures. If a future Julia does perturb them, these
# will fail rather than quietly not run, which is the outcome to prefer: the boxing
# regressions this suite exists to catch are invisible to both JET's optimisation analysis
# and AllocCheck (a reproduction of the original bug allocating 23,824 B against 0 B for
# the fix draws no report from either), so a runtime count is the only thing that sees
# them.
macro test_allocs(call_expr)
    if Meta.isexpr(call_expr, :call)
        fn = call_expr.args[1]
        args = call_expr.args[2:end]
        quote
            @test alloc_test($(esc(fn)), $(map(esc, args)...)) == 0
        end
    elseif Meta.isexpr(call_expr, :ref)
        target = call_expr.args[1]
        indices = call_expr.args[2:end]
        quote
            @test alloc_test(getindex, $(esc(target)), $(map(esc, indices)...)) == 0
        end
    else
        quote
            let
                $(esc(call_expr))
                @test (@allocated $(esc(call_expr))) == 0
            end
        end
    end
end

# Two comparison helpers, shared by the files that need them rather than defined in each.

# Central difference of a scalar functional, to compare an AD derivative against. Every
# AD test checks the derivative against this rather than merely checking that it ran.
_fd(f, a; h = 1e-6) = (f(a + h) - f(a - h)) / (2h)

# Is a package resolvable from this environment? The files behind the `ad` and `ext`
# groups use it to `@test_skip` rather than error on a backend the environment does not
# have. It was defined five times over -- once per such file, plus once in
# space/autodiff_backends.jl, which autodiff_heavy.jl then imported by name, coupling the
# two files' include order to a one-line predicate.
_have(mod::Symbol) = Base.identify_package(String(mod)) !== nothing

# Runs the test file `file` in a child Julia process with the variables `env` set, Enzyme
# loaded through a temporary environment, for a file whose compiled code would pass 10 GB in
# one process. Returns whether the file ran to its end with every test passing: a killed child
# can exit 0, so the child prints a line after the file.
function run_enzyme_child(file::AbstractString, label::AbstractString, env::Pair...)
    src = """
        _e = mktempdir()
        write(joinpath(_e, "Project.toml"),
            "[deps]\\nEnzyme = \\"7da242da-08ed-463a-9acd-ee780be4f1d9\\"\\n")
        push!(LOAD_PATH, _e)
        include($(repr(@__FILE__)))
        include($(repr(file)))
        println("CHILD_DONE")
        """
    julia = `$(Base.julia_cmd()) --startup-file=no --threads=$(Threads.nthreads())`
    cmd = `$julia --project=$(Base.active_project()) -e $src`
    out = IOBuffer()
    println(stderr, "    ⋯ $label")
    flush(stderr)
    t = time()
    p = run(pipeline(ignorestatus(addenv(cmd, env...)); stdout = out, stderr = stderr))
    text = String(take!(out))
    print(text)
    ok = p.exitcode == 0 && occursin("CHILD_DONE", text)
    println(stderr, "    $(ok ? "✓" : "✗") $label  $(round(Int, time() - t)) s")
    flush(stderr)
    return ok
end

# The files that load Enzyme, relative to test/. One Enzyme rule file alone peaks near 7 GB and
# its compiled code stays resident, so the `ad-*` shards run each in a Julia process of its
# own: the parent (test/runtests.jl) spawns one child per file with `BRAMBLE_TEST_FILE` set to
# the file's name, and `TEST_FILE` is that name in the child, empty in the parent. A name
# outside this list throws, so a misspelt file cannot select nothing and pass green.
const ENZYME_FILES = (
    "ext/enzyme_polyester_ext.jl",
    "ext/enzyme_polyester_hooks.jl",
    "ext/enzyme_threaded_ext.jl",
    "ext/enzyme_threadteams_ext.jl",
    "ext/enzyme_threadteams_one_thread.jl",
    "ext/enzyme_forward_assembly.jl",
    "ext/enzyme_relations.jl",
    "ext/enzyme_relations_dense.jl",
    "ext/enzyme_relations_composite.jl",
    "ext/enzyme_relations_composite3.jl",
    "ext/enzyme_relations_parameter.jl",
    "ext/enzyme_relations_parameter3.jl",
    "ext/enzyme_relations_corner.jl",
    "ext/enzyme_relations_corner_reverse.jl",
    "ext/enzyme_relations_threaded.jl",
    "ext/enzyme_threaded_corner.jl",
    "ext/chainrules_enzyme_ext.jl",
    "ext/enzyme_gmg_solve.jl",
    "ext/enzyme_ghost_mf_dynamic.jl",
    "ext/enzyme_ghost_mf_beta_zero.jl",
    "ext/enzyme_beta_zero.jl",
    "ext/enzyme_kron_mixed_precision.jl",
    "ext/enzyme_constant_destination.jl",
    "ext/enzyme_kron_inside.jl",
    "ext/enzyme_3d_store.jl",
    "ext/enzyme_kron_leaves.jl",
    "space/autodiff_policies.jl",
    "space/autodiff_heavy.jl",
    "space/ad_coverage.jl",
    "examples/inverse_diffusion.jl",
    "ext/enzyme_upstream_pins.jl"
)
const TEST_FILE = get(ENV, "BRAMBLE_TEST_FILE", "")
isempty(TEST_FILE) || TEST_FILE in ENZYME_FILES ||
    throw(ArgumentError("unknown BRAMBLE_TEST_FILE $(repr(TEST_FILE)); expected one of $ENZYME_FILES"))

# The `ad-*` shard of each of the `ENZYME_FILES`. GitHub runs at most five macOS jobs at a
# time, so a Weekly run queues its jobs, and the one that starts last and runs longest sets
# its end: on the 2026-12-01 run seven shards took 74 to 171 minutes and the run 5.7 hours.
# These eleven are balanced by that run's per-child times to about 75 to 95 minutes each, so
# the last wave ends together. Every unit moved is a child process of its own, so a split
# adds no compilation: ad_coverage.jl's groups (`AD_COVERAGE_SHARDS`) and
# enzyme_threadteams_ext.jl's cases (`THREADTEAMS_GHOST_MF_SHARD`). `ad-4` also runs
# ext/sparse_ad_ext.jl and ext/ad_backend_verification.jl, which need no Enzyme.
#
# Measured on that run, in minutes: enzyme_polyester_hooks.jl 61 and the two corner files
# 13 each (`ad-1`); enzyme_threaded_ext.jl 79 (`ad-3`); the six small files of `ad-4` 70;
# ad_coverage.jl 133 to 148 a policy; enzyme_threadteams_ext.jl 158, of which the
# `_threaded_ghost_mf` case's five children took 95; enzyme_polyester_ext.jl 35 and the
# relation and gmg files 11 to 16 each. ext/enzyme_relations_composite3.jl came after that
# run (#1508) and went to `ad-4`, the lightest shard whose figure holds every file it runs.
# ext/enzyme_relations_parameter.jl (#1515, 8 minutes) went to `ad-3`, which then held one file
# of 79, and enzyme_relations_parameter3.jl (15 minutes, a footprint near 10 GB) to `ad-8`,
# among the lightest at about 80.
# ext/enzyme_ghost_mf_dynamic.jl (#1525) runs one policy a shard (`GHOST_MF_DYNAMIC_SHARDS`),
# CpuSerial on `ad-7`, CpuThreaded on `ad-6`, CpuPolyester on `ad-5`, CpuThreadTeams on
# `ad-2`. Alone, at 2 threads on the imac (2026-12-25), CpuSerial with the inferred cell took
# 27 minutes and 5.7 GB, CpuThreaded 16 and 5.0 GB, CpuPolyester 15 and 5.3 GB and
# CpuThreadTeams 16 and 6.0 GB. All four in one process went over julia_slot's 10 GB cap, so a
# run that holds them all starts a child process for each.
# ext/enzyme_ghost_mf_beta_zero.jl (#1595, split off the file above for #1643) runs each
# part of each policy in a child process of its own (`GHOST_MF_BETA_ZERO_SHARDS`). The three
# of CpuSerial run on `ad-7`, 20 minutes in all and up to 2.9 GB, and the three of CpuThreaded
# on `ad-6`, 32 minutes and up to 6.8 GB (the same day and machine).
# CpuSerial left `ad-10` for `ad-7` after `kronecker_many` grew that shard's ad_coverage.jl
# half to 3.3 hours: on the 2026-12-20 Weekly a slow runner took ad-10 past its 300 minutes.
# ext/enzyme_beta_zero.jl (#1622) went to `ad-1`, which held 87 minutes.
# ext/enzyme_kron_mixed_precision.jl (#1624, 3.5 minutes and 2.2 GB at 2 threads locally)
# went to `ad-3`, which held 87 minutes.
# ext/enzyme_constant_destination.jl (#1630, about 8 minutes at 2 threads locally) joined it.
# ext/enzyme_kron_inside.jl (#1599 to #1601, 21 minutes and a footprint of 8.4 GB at 2
# threads locally) went to `ad-4`.
# ext/enzyme_threadteams_one_thread.jl left `ad-9` for `ad-1`, the shortest at 59 to 80 minutes.
# Its 59 minutes (95 on a slow runner) took `ad-9` past its 300 minutes on 2026-12-22.
# ext/enzyme_kron_leaves.jl (#1653 and #1654, 10 minutes and a footprint of 6.4 GB at 2
# threads locally) went to `ad-1`, the shortest on the 2026-12-25 Weekly at 127 minutes.
# ext/enzyme_threaded_corner.jl (#1507, about 10 minutes and a footprint of 8.3 GB at 2 threads
# locally) went to `ad-9`, one of the lightest without that hour.
# ext/enzyme_3d_store.jl (#1657, about 7 minutes at 2 threads locally) went to `ad-7`, whose
# mean job time over the three green Weekly runs of 2026-12-25 to 27 was the lowest.
# ext/enzyme_relations_dense.jl was split off ext/enzyme_relations.jl on 2026-12-28 and stays on
# `ad-5` with it. At 2 threads on the imac (Enzyme 0.13.238) the one file peaked at a footprint
# of 8.4 GB, and the two peak at 3.4 and 6.6 GB.
const AD_SHARDS = ("ad-1", "ad-2", "ad-3", "ad-4", "ad-5", "ad-6", "ad-7", "ad-8", "ad-9",
    "ad-10", "ad-11")
const ENZYME_FILE_SHARDS = Dict(
    "ext/enzyme_polyester_hooks.jl" => "ad-1",
    "ext/enzyme_relations_corner.jl" => "ad-1",
    "ext/enzyme_relations_corner_reverse.jl" => "ad-1",
    "ext/enzyme_beta_zero.jl" => "ad-1",
    "ext/enzyme_kron_leaves.jl" => "ad-1",
    "space/ad_coverage.jl" => ("ad-2", "ad-5", "ad-6", "ad-8", "ad-9", "ad-10"),
    "ext/enzyme_threaded_ext.jl" => "ad-3",
    "ext/enzyme_relations_parameter.jl" => "ad-3",
    "ext/enzyme_kron_mixed_precision.jl" => "ad-3",
    "ext/enzyme_constant_destination.jl" => "ad-3",
    "ext/enzyme_relations_parameter3.jl" => "ad-8",
    "ext/enzyme_forward_assembly.jl" => "ad-4",
    "ext/chainrules_enzyme_ext.jl" => "ad-4",
    "space/autodiff_policies.jl" => "ad-4",
    "space/autodiff_heavy.jl" => "ad-4",
    "examples/inverse_diffusion.jl" => "ad-4",
    "ext/enzyme_upstream_pins.jl" => "ad-4",
    "ext/enzyme_relations_composite3.jl" => "ad-4",
    "ext/enzyme_kron_inside.jl" => "ad-4",
    "ext/enzyme_3d_store.jl" => "ad-7",
    "ext/enzyme_relations.jl" => "ad-5",
    "ext/enzyme_relations_dense.jl" => "ad-5",
    "ext/enzyme_threadteams_ext.jl" => ("ad-7", "ad-11"),
    "ext/enzyme_threadteams_one_thread.jl" => "ad-1",
    "ext/enzyme_relations_threaded.jl" => "ad-8",
    "ext/enzyme_relations_composite.jl" => "ad-9",
    "ext/enzyme_threaded_corner.jl" => "ad-9",
    "ext/enzyme_gmg_solve.jl" => "ad-10",
    "ext/enzyme_ghost_mf_dynamic.jl" => ("ad-2", "ad-5", "ad-6", "ad-7"),
    "ext/enzyme_ghost_mf_beta_zero.jl" => ("ad-6", "ad-7"),
    "ext/enzyme_polyester_ext.jl" => "ad-11"
)
issetequal(keys(ENZYME_FILE_SHARDS), ENZYME_FILES) ||
    error("ENZYME_FILE_SHARDS must give every one of the ENZYME_FILES a shard")

# The policy and half of ad_coverage.jl's Enzyme cells each of its shards runs; an unset
# shard runs them all. Half `:b` is the groups in `AD_COVERAGE_B_GROUPS`. Half `:a` is the
# rest, with the sparse Jacobians and, under CpuSerial, the DI settings. On the 2026-12-01
# run the halves measure 62 and 72 minutes under CpuSerial, 66 and 66 under CpuPolyester,
# 77 and 71 under CpuThreaded. The ForwardDiff half of the file, every policy in this
# process, runs on the CpuSerial `:a` shard only. It took 12 to 17 minutes on each of the
# three shards before. `kronecker_many` (a 33-term reverse of 16 to 18 minutes and a forward
# that throws after about 10 minutes, a policy at 1 thread, 2026-12-13) joined `:b` after
# those figures.
const AD_COVERAGE_SHARDS = Dict("ad-2" => (:CpuSerial, :a), "ad-8" => (:CpuSerial, :b),
    "ad-5" => (:CpuPolyester, :a), "ad-9" => (:CpuPolyester, :b),
    "ad-6" => (:CpuThreaded, :a), "ad-10" => (:CpuThreaded, :b))
const AD_COVERAGE_B_GROUPS = (:threed, :ghost_fast, :ghost_composite, :relation_data,
    :relation_robin, :relation_conormal, :relation_composite, :kronecker_many)

# The policy of ext/enzyme_ghost_mf_dynamic.jl's cells each of its shards runs, `ad-7` with
# the inferred cell too; an unset shard runs each of these in a child process of its own.
const GHOST_MF_DYNAMIC_SHARDS = Dict("ad-7" => :CpuSerial, "ad-6" => :CpuThreaded,
    "ad-5" => :CpuPolyester, "ad-2" => :CpuThreadTeams)

# The policy and part of ext/enzyme_ghost_mf_beta_zero.jl each of its shards runs, a child
# process each; an unset shard runs all six, one after another.
const GHOST_MF_BETA_ZERO_SHARDS = Dict(
    "ad-7" => ((:CpuSerial, :loop), (:CpuSerial, :constants), (:CpuSerial, :float32)),
    "ad-6" => ((:CpuThreaded, :loop), (:CpuThreaded, :constants), (:CpuThreaded, :float32)))
issetequal(Iterators.flatten(values(GHOST_MF_BETA_ZERO_SHARDS)),
    Iterators.product((:CpuSerial, :CpuThreaded), (:loop, :constants, :float32))) ||
    error("GHOST_MF_BETA_ZERO_SHARDS must give every policy's three parts a shard")

# enzyme_threadteams_ext.jl's `_threaded_ghost_mf` case runs on this shard and its other
# cases on `ad-11`; an unset shard runs them all.
const THREADTEAMS_GHOST_MF_SHARD = "ad-7"

# Should a GPU-backed testset actually run its device kernels? test/ext/metal_ext.jl and
# metal_fullstack.jl used to gate solely on `Metal.functional()`, on the assumption that a
# CI runner has no working device -- true for a nested VM, but not for GitHub's hosted
# macOS runners, which are real Apple Silicon hardware and expose a functional Metal device
# for headless compute. Weekly.yml's `backends` group therefore risks actually executing GPU
# kernels, unattended, on a shared CI runner. `_run_gpu_tests()` adds an explicit opt-out on
# top of `Metal.functional()`: `BRAMBLE_SKIP_GPU_TESTS=true` (set by intent) or `CI=true`
# (GitHub Actions sets this on every runner) forces a skip regardless of what the host
# reports, so the GPU path only ever runs where a maintainer runs it by hand.
_run_gpu_tests() = get(ENV, "BRAMBLE_SKIP_GPU_TESTS", "false") != "true" &&
                   get(ENV, "CI", "false") != "true"

# Refines a manufactured problem and checks it converges at second order. `errfn(n)`
# returns `(error, spacing)` for an n-point grid; the observed order between consecutive
# refinements must clear `order`, and the errors themselves must fall monotonically -- a
# rate alone can look right while the errors sit on a plateau. Returns the observed orders
# so a caller can pin the finest one further.
#
# This sweep was written out five times (four in ext/sciml_ext.jl, once in
# form/semidiscrete.jl), differing only in the closure it measured.
function _check_eoc(errfn, ns; order = 1.9)
    errors = Float64[]
    spacings = Float64[]
    for n in ns
        e, h = errfn(n)
        push!(errors, e)
        push!(spacings, h)
    end
    eoc = [log(errors[i] / errors[i + 1]) / log(spacings[i] / spacings[i + 1])
           for i in 1:(length(errors) - 1)]
    @test all(>(order), eoc)
    @test issorted(errors; rev = true)
    return eoc
end

# The printed tables of observed orders: `_order_header` once per study, then `_order_row`
# once per case, so a nightly log reads as aligned columns. `cells` label the case, one per
# entry of `widths`; `gate` is the order the case must clear, or `nothing` for a case that is
# only printed; the errors print as `%.2e`, one column per level.
function _order_header(title, labels, widths)
    println("\n", title)
    println("  ", join(rpad.(labels, widths)), rpad("order", 7), rpad("gate", 9), "errors")
    return nothing
end

function _order_row(cells, order, errs, widths; gate = nothing)
    mark = gate === nothing ? "—" : (order > gate ? "> $gate ✓" : "> $gate ✗")
    println("  ", join(rpad.(string.(cells), widths)), rpad(@sprintf("%.3f", order), 7),
        rpad(mark, 9), join((@sprintf("%.2e", e) for e in errs), "  "))
    return nothing
end

# The heat equation `uₜ = uₓₓ + f` on (0, 1) with the manufactured solution
# `exp(-t) sin(πx)` and zero Dirichlet data. form/semidiscrete.jl and ext/sciml_ext.jl check
# the semidiscretisation on it; test/convergence/heat_1d.jl measures its orders.
_heat_uex(x, t) = exp(-t) * sinpi(x[1])
_heat_src(x, t) = (pi^2 - 1) * exp(-t) * sinpi(x[1])

# Its forms on an `n`-point uniform mesh, the source a live element `fₕ`.
function _sd_problem(n)
    Ωₕ = mesh(domain(interval(0.0, 1.0)), n)
    Wₕ = gridspace(Ωₕ)
    fₕ = element(Wₕ, 0.0)
    a = form(Wₕ, Wₕ, (u, v) -> inner₊(∇ₕ(u), ∇ₕ(v)))
    l = form(Wₕ, v -> innerₕ(fₕ, v))
    return Ωₕ, Wₕ, fₕ, a, l
end

# The same, semidiscretised on [0, T], `fₕ` refilled from `t` before each assembly.
function _sciml_setup(n; T = 1.0)
    Ωₕ, Wₕ, fₕ, a, l = _sd_problem(n)
    I = interval(0.0, T)
    bcs = Bramble.dirichlet_constraints(Ωₕ, I, :boundary => (x, t) -> 0.0)
    sd = Bramble.semidiscretize(
        a, l; dirichlet = bcs, (update_coefficients!) = t -> Bramble.Rₕ!(fₕ, x -> _heat_src(x, t))
    )
    return Ωₕ, Wₕ, I, a, l, sd
end

# Error of `op` against the exact derivative `df`, over the points whose stencil is not
# truncated. The max norm is used so the result does not depend on the quadrature weights.
function _interior_error(Ωₕ, op, f, df, drop)
    Wₕ = gridspace(Ωₕ)
    e = parent(op(Rₕ(Wₕ, f))) .- parent(Rₕ(Wₕ, df))
    dims = npoints(Ωₕ, Tuple)
    return maximum(abs, drop(reshape(e, dims)))
end

# Successive halvings of the mesh give log2 of the error ratio as the observed order. The
# caller owns the mesh, the seed and the number of `steps`; `drop` selects the interior the
# error is measured on. Returns the per-step ratios alongside the raw errors, so a caller
# can also fit a slope across every level rather than only reading the last pair. Mutates
# `Ωₕ`, which ends refined `steps` times.
function _observed_orders(Ωₕ, op, f, df, drop; steps = 4)
    errs = Float64[]
    for k in 0:steps
        k > 0 && iterative_refinement!(Ωₕ)
        push!(errs, _interior_error(Ωₕ, op, f, df, drop))
    end
    ords = [log2(errs[k] / errs[k + 1]) for k in 1:(length(errs) - 1)]
    return ords, errs
end

# The marker-mask oracle: the predicate `pred` evaluated at every grid point of `Ωₕ`, in
# index order. `index_in_marker(Ωₕ, label)` is compared against it, with `pred` the function
# the marker was declared with, so the check does not depend on where the points fall.
function _marker_mask(Ωₕ, pred)
    return BitVector(pred(point(Ωₕ, I)) for I in vec(indices(Ωₕ)))
end

# A symmetric, structurally symmetric operator to constrain.
_tri(m) = spdiagm(0 => fill(4.0, m), 1 => fill(-1.0, m - 1), -1 => fill(-1.0, m - 1))

# `assemble` and `allocate_system_matrix` infer a union that includes a dense `Matrix`, which
# has no `nonzeros`; the matrices filled here are always `SparseMatrixCSC`, so the assertion
# narrows the type for JET.
function refill_nonzeros!(A, v)
    @assert A isa SparseMatrixCSC
    return fill!(nonzeros(A), v)
end
const _fillnz! = refill_nonzeros!

# A grid function with standard normal entries, from the global RNG.
_random_element(Wₕ) = (uₕ = element(Wₕ); parent(uₕ) .= Random.randn(length(parent(uₕ))); uₕ)

# A box mesh of `n` points on [0, 1]^D on `backend`: uniform, then moved by `change_points!`
# to `t^(1 + d/4)` along axis `d` (as benchmark/operator_routes.jl builds one), so no two
# axes share their nodes.
function _graded_mesh(n::NTuple{D, Int}; backend = backend()) where {D}
    Ωₕ = mesh(domain(reduce(×, ntuple(_ -> interval(0.0, 1.0), D))), n, ntuple(_ -> true, D);
        backend = backend)
    change_points!(Ωₕ, ntuple(d -> range(0.0, 1.0; length = n[d]) .^ (1 + 0.25d), D))
    return Ωₕ
end

# The Poisson fixture the ext solver files share: the unit `D`-cube, its sine source and a
# grid of `n` points per axis on `backend`.
_unit_cube(::Val{D}) where {D} = reduce(×, ntuple(_ -> interval(0.0, 1.0), Val(D)))
_sine_source(::Val{1}) = x -> sin(π * x)
_sine_source(::Val{D}) where {D} = x -> prod(sin(π * xᵢ) for xᵢ in x)

_grid(::Val{1}, Ωd, n; backend = backend()) = mesh(Ωd, n, true; backend = backend)
function _grid(::Val{D}, Ωd, n; backend = backend()) where {D}
    return mesh(
        Ωd, ntuple(_ -> n, Val(D)), ntuple(_ -> true, Val(D)); backend = backend
    )
end

# The points of an arbitrary non-uniform partition of [0, 1], from a vector of positive
# step sizes: cumulative sums, normalised by the last one. Every Supposition check of a
# discrete integration-by-parts identity builds its mesh this way
# (space/star_difference.jl, space/centered_difference.jl, space/sbp_identities.jl), so
# the construction lives here rather than once per file.
function _nonuniform_points(h::AbstractVector{<:Real})
    pts = zeros(Float64, length(h) + 1)
    for (i, hᵢ) in enumerate(h)
        pts[i + 1] = pts[i] + hᵢ
    end
    pts ./= pts[end]
    return pts
end

# Zeroes the boundary planes of a field laid out on the mesh's point grid, along every
# direction, which is what puts it in V_{H,0} (homogeneous Dirichlet). Works in 1D, 2D and
# 3D through `selectdim`, so the identity checks do not spell the slices out per dimension.
function _zero_boundary!(a::AbstractArray{<:Real, N}) where {N}
    for d in 1:N
        selectdim(a, d, 1) .= 0
        selectdim(a, d, size(a, d)) .= 0
    end
    return a
end

# A field on the unit domain vanishing on every boundary plane, from a raw draw: the first
# `prod(dims)` entries of `raw`, laid out on the `dims` point grid with the boundary zeroed.
function _boundary_vanishing(Wₕ, raw, dims)
    a = reshape(copy(raw[1:prod(dims)]), dims)
    return element(Wₕ, vec(_zero_boundary!(a)))
end

# Half-cell width at node `i` of the points `x`, from the points alone: the oracle against
# which half spacings and weights on non-uniform meshes are checked, so it must not call the
# code under test.
function _half_spacing_oracle(x, i)
    i == 1 ? (x[2] - x[1]) / 2 :
    i == length(x) ? (x[end] - x[end - 1]) / 2 : (x[i + 1] - x[i - 1]) / 2
end

# Backward spacing at node `i` of the points `x`, zero at the first node (the weight of a
# staggered axis).
_backward_spacing_oracle(x, i) = i == 1 ? 0.0 : x[i] - x[i - 1]

# Random non-uniform meshes on the unit cube in 1D, 2D and 3D, and one smooth field per
# spatial dimension on each. Returns the mesh, its grid space, the fields and the point
# counts. The mesh draws from the global RNG, so the caller seeds it.
function _fixture(D)
    dom = D == 1 ? domain(interval(0.0, 1.0)) :
          D == 2 ? domain(interval(0.0, 1.0) × interval(0.0, 1.0)) :
          domain(box((0.0, 0.0, 0.0), (1.0, 1.0, 1.0)))
    n = (11, 9, 7)
    Ωₕ = D == 1 ? mesh(dom, n[1], false) : mesh(dom, n[1:D], ntuple(_ -> false, D))
    Wₕ = gridspace(Ωₕ)
    fs = (x -> sin(3x[1]) + (D > 1 ? x[2]^2 : 0.0) + (D > 2 ? x[3] : 0.0),
        x -> cos(2x[D]) + x[1]^3,
        x -> x[1] * x[D] + sin(x[1]))
    u = ntuple(k -> Rₕ(Wₕ, D == 1 ? (x -> fs[k]((x,))) : fs[k]), D)
    return Ωₕ, Wₕ, u, npoints(Ωₕ, Tuple)
end

# The same field, spelled as a `D`-leaf composite grid function.
function _composite(Ωₕ, u, D)
    uc = element(gridspace(Ωₕ, Val(D)), 0.0)
    for d in 1:D
        parent(components(uc)[d]) .= parent(u[d])
    end
    return uc
end

# `u` with its boundary planes zeroed, on the `dims` point grid.
function _bubble(u, dims)
    w = copy(u)
    _zero_boundary!(reshape(parent(w), dims))
    return w
end

_field(u, D) = D == 1 ? u[1] : u

# `f` must be a scalar functional of one parameter, evaluated through the library. Checks
# that the AD derivative is right, not merely that it ran. Was `_matches_finite_difference`
# in space/autodiff.jl and `_matches_fd` in form/autodiff.jl (same body, two names, so no
# overwrite warning pointed at it).
function _matches_fd(f, a = 1.3; rtol = 1e-5)
    return isapprox(derivative(f, AutoForwardDiff(), a), _fd(f, a); rtol = rtol)
end

# --- Thread spy ------------------------------------------------------------------------ #
#
# A storage vector recording which threads read it: proves a banded or batched path ran on
# several threads, rather than trusting the dispatch. It was defined six times (the threaded
# stencil, vector-calculus, broadcast and nested-threading tests, and twice in
# ext/polyester_ext.jl), one per file, each with its own global counter. A test calls
# `_reset_seen!()` right before the call it measures and reads `_threads_seen()` after it:
# the counter is shared, so the reset has to stay at every site.
const _SEEN = Threads.Atomic{UInt64}(0)
struct _Spy{T} <: AbstractVector{T}
    x::Vector{T}
end
Base.size(s::_Spy) = size(s.x)
Base.IndexStyle(::Type{<:_Spy}) = IndexLinear()
Base.@propagate_inbounds function Base.getindex(s::_Spy, i::Int)
    Threads.atomic_or!(_SEEN, UInt64(1) << ((Threads.threadid() - 1) % 64))
    return s.x[i]
end

# A grid function whose storage is a spy over a copy of `u`'s.
_spy(u) = VectorElement(_Spy(copy(parent(u))), space(u))

_reset_seen!() = (_SEEN[] = 0)

# How many distinct threads have read a spy since the last reset.
_threads_seen() = count_ones(_SEEN[])

# --- Thread marks ----------------------------------------------------------------------- #

# A vector that marks, per thread, every task that reads or writes it: a band function that
# runs on more than one thread marks more than one, a path left serial marks one. Unlike
# `_Spy` it counts per instance, so one form can mark each of its arrays apart.
struct ThreadMarks{T, V <: AbstractVector{T}} <: AbstractVector{T}
    data::V
    seen::Vector{Bool}
end
ThreadMarks(v::AbstractVector) = ThreadMarks(v, fill(false, Threads.maxthreadid()))
Base.size(r::ThreadMarks) = size(r.data)
Base.IndexStyle(::Type{<:ThreadMarks}) = IndexLinear()
@inline function Base.getindex(r::ThreadMarks, i::Int)
    @inbounds r.seen[Threads.threadid()] = true
    return r.data[i]
end
@inline function Base.setindex!(r::ThreadMarks, x, i::Int)
    @inbounds r.seen[Threads.threadid()] = true
    return setindex!(r.data, x, i)
end
nthreads_seen(r::ThreadMarks) = count(r.seen)

# The form `a` with its map's arrays marked, so that each path's band function reads one.
function marked_form(a)
    marks = (k, v) -> v isa AbstractVector && k !== :A_pad ? ThreadMarks(v) : v
    fields = map(k -> marks(k, getfield(a, k)), fieldnames(typeof(a)))
    return Bramble.GhostBilinearForm(fields...)
end

# --- Device-array mock ------------------------------------------------------------------ #

# Minimal DenseArray mock simulating a vendor GPU array type (MtlArray, CuArray) to check
# generic backend dispatch with no GPU hardware or optional dependency. It answers
# `DeviceLocality()` although the storage underneath is a plain host `Array`: that is what
# makes the `Backend` constructor's locality rejection, the offloaded projection path
# (`GpuOffload`) and the sweep guard testable on a host. It claims device locality the same
# way a real vendor array would, so pairing it with a CpuPolicy or a host matrix type must be
# refused exactly as it would be for MtlVector/MtlMatrix. Defined once for every file that
# needs one, so the `Bramble.locality` method is added once too.
struct MockDeviceArray{T, N} <: DenseArray{T, N}
    data::Array{T, N}
end
function MockDeviceArray{T, N}(::UndefInitializer, dims::Vararg{Integer, N}) where {T, N}
    return MockDeviceArray(Array{T, N}(undef, dims...))
end
function MockDeviceArray{T, N}(::UndefInitializer, dims::NTuple{N, Integer}) where {T, N}
    return MockDeviceArray(Array{T, N}(undef, dims))
end
Base.size(A::MockDeviceArray) = size(A.data)
Base.getindex(A::MockDeviceArray, i::Int...) = getindex(A.data, i...)
Base.setindex!(A::MockDeviceArray, v, i::Int...) = setindex!(A.data, v, i...)
Base.IndexStyle(::Type{<:MockDeviceArray}) = IndexLinear()
Base.fill!(A::MockDeviceArray{T}, v) where {T} = (fill!(A.data, v); A)
Bramble.locality(::Type{<:MockDeviceArray}) = Bramble.DeviceLocality()

const MockDeviceVector{T} = MockDeviceArray{T, 1}
const MockDeviceMatrix{T} = MockDeviceArray{T, 2}

# --- Zero-based vector ------------------------------------------------------------------ #

# A `Float64` vector indexed from 0, standing in for an `OffsetVector`: the transfers,
# smoothers, preconditioners and the Kronecker products must refuse offset axes, and this is
# the smallest array that has them. `IdentityUnitRange` keeps the axes a valid index set for
# `Base.require_one_based_indexing` to reject.
struct ZeroBasedVector <: AbstractVector{Float64}
    p::Vector{Float64}
end
Base.size(z::ZeroBasedVector) = size(z.p)
Base.axes(z::ZeroBasedVector) = (Base.IdentityUnitRange(0:(length(z.p) - 1)),)
Base.getindex(z::ZeroBasedVector, i::Int) = z.p[i + 1]
Base.setindex!(z::ZeroBasedVector, v, i::Int) = (z.p[i + 1] = v)

# --- Multigrid fixtures ----------------------------------------------------------------- #
#
# Shared by test/solvers/multigrid.jl and the Polyester multigrid testset of
# test/ext/polyester_ext.jl, which runs the same meshes and the same form under CpuPolyester
# and compares with Serial. Non-uniform throughout: on a uniform mesh rebuilding each level
# from the domain would nest too, and hide a hierarchy that does not take every other point.
const MG_SEED = 3291

# Non-uniform meshes in 1D, 2D and 3D, and two with a collapsed axis (which also cover
# `interpolation_matrix` on collapsed axes), with a level count each. Without
# `WITH_3D_TESTS` the two 3D entries are not built, so the tuple is (1D, 2D, collapsed 2D):
# a caller that indexes it past the second entry gates itself on `WITH_3D_TESTS`.
function _mg_transfer_meshes(bk = backend())
    Random.seed!(MG_SEED)
    unit(a = 0.0, b = 1.0) = interval(a, b)
    return (
        (mesh(domain(unit()), 33, false; backend = bk), 4),
        (mesh(domain(unit() × unit(0.0, 2.0)), (17, 9), false; backend = bk), 3),
        (WITH_3D_TESTS ?
         ((mesh(domain(unit() × unit(-1.0, 1.0) × unit(0.0, 2.0)), (9, 5, 9), false; backend = bk), 3),) :
         ())...,
        (mesh(domain(unit() × unit(0.5, 0.5)), (17, 4), false; backend = bk), 3),
        (WITH_3D_TESTS ?
         ((mesh(domain(unit() × unit(0.5, 0.5) × unit()), (9, 4, 5), false; backend = bk), 2),) :
         ())...
    )
end

# Uniform points jittered by up to ±0.3h along each axis: non-uniform everywhere, with
# bounded cell aspect ratio. `markers` are the pairs `domain` takes after the box, or a
# function of the box that returns them. In 1D `change_points!` takes the vector, not a tuple
# of one.
function _mg_jitter_mesh(D, n; bk = backend(), seed = MG_SEED, markers = ())
    rng = Xoshiro(seed)
    X = reduce(×, ntuple(_ -> interval(0.0, 1.0), D))
    pairs = markers isa Function ? markers(X) : markers
    Ω = mesh(domain(X, pairs...), D == 1 ? n : ntuple(_ -> n, D),
        D == 1 ? true : ntuple(_ -> true, D); backend = bk)
    h = 1 / (n - 1)
    function pts()
        x = collect(range(0.0, 1.0; length = n)) .+ 0.3h .* (2 .* rand(rng, n) .- 1)
        x[1], x[end] = 0.0, 1.0
        return sort!(x)
    end
    change_points!(Ω, D == 1 ? pts() : ntuple(_ -> pts(), D))
    return Ω
end

# Mass plus variable diffusion, κ = 1 + |x|²: symmetric positive definite with natural
# boundary conditions.
_mg_spd(W) = (κ = Rₕ(W, x -> 1 + sum(abs2, x)); form(W, W, (u, v) -> innerₕ(u, v) + inner₊(κ * ∇ₕ(u), ∇ₕ(v))))

# --- Threaded stencil fixtures ----------------------------------------------------------- #
#
# Under a threaded policy every CPU stencil engine (the one-sided and centered difference
# engines and both average engines) runs banded along the grid's last axis, one band per
# thread or `@batch` task. Every point is still computed by the very loop body the serial
# engine runs, so the answer must equal the `Serial()` one exactly, not merely to a
# tolerance. The meshes are non-uniform: on a uniform mesh a band that picked up the wrong
# spacing index would still give the right number. test/space/threaded_stencils.jl runs this
# under `Parallel()` and test/ext/polyester_ext.jl under `CpuPolyester()`.

# Every family reaching `_apply_stencil!` or `_apply_averaged!`, spelled from the operator's
# base name so no Unicode is retyped here.
const _STENCIL_FAMILIES = (:D₋, :D₊, :diff₋, :diff₊, :jump, :Dc, :D̃, :D̽, :M, :M₊, :Mc)
# What `unit` runs of them: one per engine (one-sided difference, jump, centered difference,
# average, centered average); `slow` runs them all.
const _STENCIL_UNIT_FAMILIES = (:D₋, :diff₊, :jump, :Dc, :M₊, :Mc)
const _STENCIL_CENTERED = (:Dc, :D̽, :Mc)   # need three points along their direction
const _STENCIL_SUFFIXES = ("ₓ", "ᵧ", "₂")

_stencil_op(fam, d) = getproperty(Bramble, Symbol(fam, _STENCIL_SUFFIXES[d]))
_stencil_op!(fam, d) = getproperty(Bramble, Symbol(fam, _STENCIL_SUFFIXES[d], :!))

function _stencil_domain(D)
    D == 1 ? domain(interval(0.0, 1.0)) :
    D == 2 ? domain(interval(0.0, 1.0) × interval(0.0, 1.0)) :
    domain(box((0.0, 0.0, 0.0), (1.0, 1.0, 1.0)))
end

# The same non-uniform mesh twice, once per policy: the seed fixes the random points.
function _stencil_mesh_pair(n::NTuple{D, Int}, policy; seed = 356) where {D}
    dom = _stencil_domain(D)
    npts = D == 1 ? n[1] : n
    unif = D == 1 ? false : ntuple(_ -> false, D)
    Random.seed!(seed)
    Ωs = mesh(dom, npts, unif; backend = backend(policy = Serial()))
    Random.seed!(seed)
    Ωp = mesh(dom, npts, unif; backend = backend(policy = policy))
    return Ωs, Ωp
end

const _STENCIL_F = (x -> sin(3x) + x^2, x -> sin(3x[1] + 2x[2]) + x[1] * x[2],
    x -> sin(3x[1] + 2x[2] - x[3]) + x[1] * x[3])
const _STENCIL_G = (x -> cos(2x), x -> exp(x[1]) * x[2], x -> x[1] + x[2]^2 * x[3])

# Compare every applicable family and direction, in place and allocating, scalar and
# composite, between `Serial()` and `policy`. `full = false` keeps one family per engine and
# leaves the 3D composite out, the costliest to compile; it is what `unit` runs.
function _check_stencils(n::NTuple{D, Int}, policy; full::Bool = WITH_SLOW_TESTS) where {D}
    Ωs, Ωp = _stencil_mesh_pair(n, policy)
    Ws, Wp = gridspace(Ωs), gridspace(Ωp)
    Vs, Vp = gridspace(Ωs, Val(2)), gridspace(Ωp, Val(2))
    us, up = Rₕ(Ws, _STENCIL_F[D]), Rₕ(Wp, _STENCIL_F[D])
    vs, vp = Rₕ(Vs, (_STENCIL_F[D], _STENCIL_G[D])), Rₕ(Vp, (_STENCIL_F[D], _STENCIL_G[D]))
    @test parent(us) == parent(up)
    for d in 1:D, fam in (full ? _STENCIL_FAMILIES : _STENCIL_UNIT_FAMILIES)

        fam in _STENCIL_CENTERED && n[d] < 3 && continue
        f, f! = _stencil_op(fam, d), _stencil_op!(fam, d)
        @testset "$(fam)$(_STENCIL_SUFFIXES[d]) n=$n" begin
            ws, wp = similar(us), similar(up)
            parent(wp) .= NaN               # every point must be written
            f!(ws, us)
            @test f!(wp, up) === wp
            @test parent(wp) == parent(ws)
            @test parent(f(up)) == parent(f(us))

            # The composite dispatches the same banded engines whatever the dimension.
            if full || D < 3
                ws2, wp2 = similar(vs), similar(vp)
                f!(ws2, vs)
                f!(wp2, vp)
                @test parent(wp2) == parent(ws2)
                @test parent(f(vp)) == parent(f(vs))
            end
        end
    end
end

# --- Threaded broadcast fixtures --------------------------------------------------------- #
#
# `dest .= expr` into a `VectorElement` runs in static bands of the destination's storage,
# one per thread or `@batch` task. Every point runs the very loop body the serial broadcast
# runs, so the answer must equal the `Serial()` one exactly, including when `dest` itself
# appears on the right-hand side. The meshes are non-uniform, so the operands differ from
# point to point in a way a uniform mesh would not show. test/space/threaded_broadcast.jl
# runs this under `Parallel()` and test/ext/polyester_ext.jl under `CpuPolyester()`.

function _broadcast_domain(D)
    D == 1 ? domain(interval(0.0, 1.0)) :
    D == 2 ? domain(interval(0.0, 1.0) × interval(0.0, 2.0)) :
    domain(box((0.0, 0.0, 0.0), (1.0, 1.0, 1.0)))
end

# The same non-uniform mesh under the given policy: the seed fixes the random points.
function _broadcast_space(n::NTuple{D, Int}, policy; seed = 357) where {D}
    Random.seed!(seed)
    npts = D == 1 ? n[1] : n
    unif = D == 1 ? false : ntuple(_ -> false, D)
    return gridspace(mesh(_broadcast_domain(D), npts, unif; backend = backend(policy = policy)))
end

const _BROADCAST_SIZES = (
    (1,), (2,), (7,), (1001,), (5, 3), (40, 37), (WITH_3D_TESTS ? ((4, 3, 5), (13, 11, 9)) : ())...)

# Every broadcast shape, each writing into a fresh `NaN` destination (or
# updating a copy in place): VectorElements only, a plain vector, literal scalars, a `Ref`
# and a runtime `Float64`, and `dest` on its own right-hand side.
function _broadcast_results(n, policy)
    Wₕ = _broadcast_space(n, policy)
    uₕ = Rₕ(Wₕ, x -> sin(3sum(x)) + prod(x))
    wₕ = Rₕ(Wₕ, x -> exp(first(x)) * last(x))
    plain = [cos(0.3i) for i in eachindex(parent(uₕ))]
    r = Ref(0.25)
    α = 1.5
    fresh() = (v = similar(uₕ); parent(v) .= NaN; v)
    out = Dict{String, Vector{Float64}}()

    v = fresh()
    v .= 2.0 .* uₕ .+ wₕ
    out["axpy"] = copy(parent(v))
    v = fresh()
    v .= uₕ .* plain .- r[] .* wₕ .+ 1
    out["mixed"] = copy(parent(v))
    v = fresh()
    v .= α .* sin.(uₕ) ./ (1 .+ wₕ .^ 2)
    out["nested"] = copy(parent(v))
    v = fresh()
    v .= r
    out["fill"] = copy(parent(v))
    v = fresh()
    v .= uₕ
    out["copy"] = copy(parent(v))
    a = copy(uₕ)
    a .= a .+ 0.5 .* wₕ
    out["self"] = copy(parent(a))
    a = copy(uₕ)
    a .= wₕ .- a .* a
    out["self twice"] = copy(parent(a))
    a = copy(uₕ)
    a .*= α
    out["scale"] = copy(parent(a))
    return out
end

function _check_broadcast_equal(n, policy)
    s, p = _broadcast_results(n, Serial()), _broadcast_results(n, policy)
    for key in keys(s)
        @test p[key] == s[key]
    end
end

# Runs one worked-example page. The pages under docs/src/examples/ (or `dir`, for the ones kept
# in docs/notes/examples/) are Literate scripts:
# docs/make.jl renders each to the markdown Documenter publishes, and the suite runs the same
# file, so the numbers a reader sees are the numbers asserted here. Their `#src` lines are
# those assertions -- stripped on the way to the page, executed from here.
#
# Each page gets its own module rather than sharing `Main`: the pages write the bare
# `domain`/`mesh`/`element` a reader would type, they define names like `sol` and `residual`
# that would collide across pages, and the ext group shares one `Main` with Meshes.jl, which
# exports three of those names itself. Anchored to `Main` explicitly rather than the calling
# module, since the caller is now its own per-file test module rather than `Main` itself.
function _run_example_page(
        name::Symbol, dir::AbstractString = joinpath(@__DIR__, "..", "docs", "src", "examples"))
    path = joinpath(dir, string(name, ".jl"))
    @test isfile(path)
    @eval Main module $(Symbol(:Page_, name))
    using Test
    include($path)
    end
    return nothing
end

# --- One problem, a plain and a ghost space ---------------------------------------------- #

# A system the shared bodies of test/form/two_spaces.jl run over: the forms `a`, `l`, how
# the Dirichlet data enter (`route`), and where the Dirichlet nodes sit among the nodes in
# mesh order (`fixed`, with `gfixed` their data; `free` the rest).
struct SpaceCase{S, A, L, T <: Tuple, P, N <: Tuple}
    name::String
    route::Symbol            # :rows (`dirichlet` keyword) or :relations (`u => g`)
    space::S
    a::A
    l::L
    labels::T                # the `dirichlet` labels of the :rows route
    pairs::P                 # `label => g`, for the `dirichlet` keyword of `assemble!`
    free::Vector{Int}
    fixed::Vector{Int}
    gfixed::Vector{Float64}
    dims::N
end

# Nodes of `dims` (mesh order, first axis fastest) lying on one of the named facets.
function _facet_node_mask(dims::NTuple{D, Int}, facets) where {D}
    mask = falses(prod(dims))
    for (k, I) in enumerate(CartesianIndices(dims)), F in facets

        s = String(F)
        d = findfirst(==(s[1]), "xyz")
        I[d] == (endswith(s, "min") ? 1 : dims[d]) && (mask[k] = true)
    end
    return mask
end

"""
    plain_and_ghost_spaces(Ωₕ, data) -> (SpaceCase, SpaceCase)

The one problem `-Δu = f` with `u = g` on the facets `data.dirichlet`, on a plain and on a
ghost space, for the shared bodies to run over.

`data` is a `NamedTuple` with `f`, `g` and `h(facet, p)` (functions of the point `p`),
`dirichlet` (facet names such as `:xmin`) and optionally `robin`, a tuple of
`(facet, α, β, r)` for `α u + β ∂ₙ(u) = r` on the remaining facets (`α = 0` is Neumann).

  - Without `robin` the first case is `gridspace(Ωₕ)` with row Dirichlet on `:boundary`.
    With it, it is the ghost space of the Robin facets only, the Dirichlet rows through the
    `dirichlet` keyword.
  - The second case ghosts every facet: `u => g` and `∂ₙₙ(u) => h` on the Dirichlet facets,
    the Robin relations on the others, so its unknowns are the free nodes only.

Where the two should agree is `A[free, free]` and `F[free]` of the first, symmetrized, with
the second's system (departure 8 of the v4.0.0-rest plan).
"""
function plain_and_ghost_spaces(Ωₕ, data)
    dims = npoints(Ωₕ, Tuple)
    D = length(dims)
    ax = D == 1 ? (Bramble.points(Ωₕ),) : Bramble.points(Ωₕ)
    pts = [ntuple(d -> ax[d][I[d]], D) for I in CartesianIndices(dims)]
    mask = _facet_node_mask(dims, data.dirichlet)
    free, fixed = findall(!, mask), findall(mask)
    gfixed = Float64[data.g(pts[k]) for k in fixed]
    robin = get(data, :robin, ())
    lap(u, v) = innerₕ(-1.0 * Bramble.Δₕ(u), v)
    rob(u, (F, α, β, r)) = F => (iszero(α) ? β * Bramble.∂ₙ(u) : α * u + β * Bramble.∂ₙ(u)) => r
    lin(W) = form(W, v -> innerₕ(data.f, v))
    if isempty(robin)
        W = gridspace(Ωₕ)
        labels = (:boundary,)
    else
        Wr = gridspace(Ωₕ; ghosts = Tuple(r[1] for r in robin))
        W = Bramble.constrained(Wr, u -> map(r -> rob(u, r), robin))
        labels = Tuple(data.dirichlet)
    end
    pairs = map(L -> L => data.g, labels)
    plain = SpaceCase("plain space, row Dirichlet", :rows, W, form(W, W, lap), lin(W),
        labels, pairs, free, fixed, gfixed, dims)
    Wg = gridspace(Ωₕ; ghosts = :boundary)
    C = Bramble.constrained(Wg,
        u -> (map(F -> F => u => data.g, data.dirichlet)...,
            map(F -> F => Bramble.∂ₙₙ(u) => (p -> data.h(F, p)), data.dirichlet)...,
            map(r -> rob(u, r), robin)...))
    ghost = SpaceCase("ghost space, u => g and ∂ₙₙ(u) => h", :relations, C,
        form(C, C, lap), lin(C), labels, pairs, free, fixed, gfixed, dims)
    return plain, ghost
end

# --- Meshes and spaces the ghost test files share ------------------------------------ #

"""
    random_mesh(ns; seed = 11, lengths = ones, level = 0)

A seeded random non-uniform mesh of `ns` points per axis on the box `[0, lengths[d]]ᴰ`
(`ns` a tuple, one entry for 1D), halved `level` times by `iterative_refinement!`.
"""
function random_mesh(ns::NTuple{D, Int}; seed = 11, lengths = ntuple(_ -> 1.0, D),
        level = 0) where {D}
    Ωd = domain(foldl(×, ntuple(d -> interval(0.0, Float64(lengths[d])), D)))
    Bramble._seed_mesh1d_rng!(seed)
    Ω = try
        D == 1 ? mesh(Ωd, ns[1], false) : mesh(Ωd, ns, ntuple(_ -> false, D))
    finally
        Bramble._unseed_mesh1d_rng!()
    end
    foreach(_ -> iterative_refinement!(Ω), 1:level)
    return Ω
end

"""
    seeded_mesh(ns; seed, T = Float64, uniform = false, lengths = ones, policy = Serial())

A random mesh of `ns` points per axis on the box `[0, lengths[d]]ᴰ` (the unit cube by
default), with intervals of type `T` and `backend(T; policy)`. `uniform` is a Bool or one
Bool per axis; the default is non-uniform. It seeds the global RNG with `seed` once and draws
from it, so what a test draws next from the global stream is fixed too. `random_mesh` draws
from the package RNG.
"""
function seeded_mesh(ns::NTuple{D, Int}; seed, T = Float64, uniform = false,
        lengths = ntuple(_ -> 1, D), policy = Serial()) where {D}
    Random.seed!(seed)
    Ω = domain(foldl(×, ntuple(d -> interval(zero(T), T(lengths[d])), D)))
    unif = uniform isa Bool ? ntuple(_ -> uniform, D) : uniform
    return mesh(Ω, D == 1 ? ns[1] : ns, D == 1 ? only(unif) : unif; backend = backend(T; policy = policy))
end

# The ends of axis `d` an accumulating difference leaves alone: the slice a one-sided
# stencil truncates on, both for `Centered`, none for `CrossWeighted`, which takes a real
# one-sided difference there.
_untouched(::Bramble.Backward, i, n) = i == 1
_untouched(::Union{Bramble.Forward, Bramble.Star}, i, n) = i == n
_untouched(::Bramble.Centered, i, n) = i == 1 || i == n
_untouched(::Bramble.CrossWeighted, i, n) = false

# One direction of a divergence (`_accumulate_one!`) into a destination prefilled with
# `-0.0`, then with `1.0` and the sign `-1`, against the serial difference engine's values.
# An untouched end must keep its `-0.0` bit for bit: adding the band's zero there would turn
# it into `0.0`, which `==` cannot see. Every other point must hold exactly `-0.0 + v` and
# `1.0 - v`, so a band that stored rather than added shows on the second fill.
# test/space/threaded_vector_calculus.jl runs it under `CpuSerial` and `CpuThreaded`,
# test/ext/polyester_ext.jl under `CpuPolyester`.
function _check_untouched_ends(n::NTuple{D, Int}, pol) where {D}
    Ωₕ = random_mesh(n; seed = 3564)
    u = randn(Xoshiro(7), prod(n))
    for dir in (Bramble.Backward(), Bramble.Forward(), Bramble.Star(), Bramble.Centered(),
            Bramble.CrossWeighted()),
        d in 1:D

        v = zeros(prod(n))
        h = Bramble._derivative_spacings(dir, Ωₕ(d))
        Bramble._difference_engine!(Bramble.CpuSerial(), v, u, h, n, dir, Val(d))
        neg, pos = fill(-0.0, prod(n)), ones(prod(n))
        Bramble._accumulate_one!(pol, neg, u, Ωₕ, n, dir, Val(d), 1)
        Bramble._accumulate_one!(pol, pos, u, Ωₕ, n, dir, Val(d), -1)
        ends = vec([_untouched(dir, I[d], n[d]) for I in CartesianIndices(n)])
        @test all(neg[ends] .=== -0.0)
        @test all(pos[ends] .=== 1.0)
        @test all(neg[.!ends] .=== -0.0 .+ v[.!ends])
        @test all(pos[.!ends] .=== 1.0 .+ -1 .* v[.!ends])
        dir isa Bramble.CrossWeighted && @test !iszero(v[1])
    end
end

"""
    ghost_mesh(policy, ns; T = Float64, seed = 11)

A seeded random non-uniform mesh on `[0, 1] × [0, 2] × [0, 3]` (its first `length(ns)` axes)
of element type `T`, under the threading `policy`.
"""
function ghost_mesh(pol, ns::NTuple{D, Int}; T = Float64, seed = 11) where {D}
    Bramble._seed_mesh1d_rng!(seed)
    be = backend(vector_type = Vector{T}, matrix_type = SparseMatrixCSC{T, Int},
        policy = pol)
    Ωd = domain(foldl(×, ntuple(d -> interval(T(0), T(d)), D)))
    Ω = mesh(Ωd, D == 1 ? only(ns) : ns, D == 1 ? false : ntuple(_ -> false, D);
        backend = be)
    Bramble._unseed_mesh1d_rng!()
    return Ω
end

# The padded space of `gridspace(Ωₕ; ghosts)`: the ghost nodes as plain unknowns.
padded(Ωₕ; ghosts = :boundary) = Bramble.padded_space(gridspace(Ωₕ; ghosts = ghosts))

# An oracle's per-facet Robin data as `facet => α u + β ∂ₙ(u) => g` pairs.
robin_pairs(u, rels) = map(keys(rels)) do F
    r = rels[F]
    F => r.α * u + r.β * Bramble.∂ₙ(u) => r.g
end

# Shared coefficient functions, so a closure body repeated across test files is compiled
# once rather than once per file (test compile reuse, see docs/notes/test-closure-reuse.md).
# Only closures whose body is byte-identical are replaced by these. Each is a singleton
# type, as a non-capturing closure is: Bramble folds like terms and pairs symmetric
# summands only for singleton node types (`simplify_ast`, `_pairable_type`). `_Const`
# carries its value in the type, so `1` and `1.0`, `0.0` and `-0.0` stay distinct types.
struct _Const{C} <: Function end
(::_Const{C})(x) where {C} = C
_Const(c) = _Const{c}()

_x1(x) = x[1]
_x2(x) = x[2]
_x3(x) = x[3]
_one_plus_x1(x) = 1 + x[1]
_x1_lt_half(x) = x[1] < 0.5
_x1_plus_x2(x) = x[1] + x[2]
_sin_x1_times_x2(x) = sin(x[1]) * x[2]
_x1_times_x2(x) = x[1] * x[2]
_exp_x1(x) = exp(x[1])
_x1_squared(x) = x[1]^2
_sin_x1(x) = sin(x[1])

# A child process, run under a time limit (gpena/Bramble.jl#1201: a stuck solver in a child
# blocked the suite for hours, and `read(cmd, String)` has no limit). Returns
# `(; out, exited, pid, success)`: the child's standard output, whether it ended within
# `timeout` seconds, its pid, and whether it exited with code 0 (never after a timeout).
# The output is read while the child runs, so a child that fills the pipe does not block.
# On expiry the child gets SIGKILL, since the stuck one ignored SIGTERM and a test child
# has nothing to clean up, and the call returns once it is reaped, with the output printed
# so far. `check = true` makes a timeout or a non-zero exit throw an error carrying the
# output, as `read(cmd, String)` did.
function child_output(cmd::Base.AbstractCmd; timeout::Real, check::Bool = false)
    proc = open(cmd, "r")
    pid = getpid(proc)
    buf = IOBuffer()
    reader = @async while !eof(proc)
        write(buf, readavailable(proc))
    end
    exited = timedwait(() -> process_exited(proc), Float64(timeout)) === :ok
    exited || kill(proc, Base.SIGKILL)
    wait(proc)
    # a grandchild that kept the pipe open must not hold the call
    timedwait(() -> istaskdone(reader), 10.0)
    istaskdone(reader) || close(proc.out)
    out = String(take!(buf))
    ok = exited && success(proc)
    check && !ok && error("child process ", exited ? "failed" : "timed out after $timeout s", ", output:\n", out)
    return (; out, exited, pid, success = ok)
end

# A logger that drops the warnings whose message matches `pattern` and passes every other
# record on. test/ext/kronecker_ext.jl and kronecker_refactorize.jl build operators from forms
# with grid-function coefficients on purpose, and `kronecker_operator` warns about each one,
# 88 times on a run: `drop_warnings` before a file's testset and `global_logger` with what it
# returns after. `@test_logs` installs a logger of its own for its call, so a test that
# checks such a warning still sees it.
struct _DropWarnings{L <: Base.CoreLogging.AbstractLogger} <: Base.CoreLogging.AbstractLogger
    logger::L
    pattern::Regex
end
Base.CoreLogging.min_enabled_level(f::_DropWarnings) = Base.CoreLogging.min_enabled_level(f.logger)
Base.CoreLogging.shouldlog(f::_DropWarnings, args...) = Base.CoreLogging.shouldlog(f.logger, args...)
Base.CoreLogging.catch_exceptions(f::_DropWarnings) = Base.CoreLogging.catch_exceptions(f.logger)
function Base.CoreLogging.handle_message(f::_DropWarnings, level, message, args...; kwargs...)
    level == Base.CoreLogging.Warn && message isa AbstractString &&
        occursin(f.pattern, message) && return nothing
    return Base.CoreLogging.handle_message(f.logger, level, message, args...; kwargs...)
end

"""
    drop_warnings(pattern::Regex) -> previous logger

Installs a global logger that drops the warnings matching `pattern`, and returns the one it
replaced, for `Base.CoreLogging.global_logger` to put back.
"""
function drop_warnings(pattern::Regex)
    previous = Base.CoreLogging.global_logger()
    Base.CoreLogging.global_logger(_DropWarnings(previous, pattern))
    return previous
end

# --- Helpers the test files used to copy ------------------------------------------------- #
#
# Each was defined, verbatim or nearly, in several files (#1324, #1325, #1433). Not exported:
# a file imports what it uses with `using ..TestUtils: name`.

# The error `f()` throws, or `nothing`. `@noinline` with `f` unspecialised: an inlined `try`
# that returns a value built after the `catch` miscompiles on some Julia versions
# (JuliaLang/julia#64996).
@noinline function thrown(@nospecialize f)
    try
        f()
    catch e
        return e
    end
    return nothing
end

# Whether `f()` throws an `ArgumentError` whose message holds every needle.
function refuses(@nospecialize(f), needles...)
    e = thrown(f)
    e isa ArgumentError || return false
    msg = sprint(showerror, e)
    return all(n -> occursin(n, msg), needles)
end

# The message of the `ArgumentError` `f()` throws, `"no error"` when it throws nothing and
# `"wrong error T"` when it throws a `T` that is not one, so a refusal test names its cause.
@noinline function refusal_message(@nospecialize f)
    e = thrown(f)
    e === nothing && return "no error"
    e isa ArgumentError || return "wrong error $(typeof(e))"
    return sprint(showerror, e)
end

# Whether `f()` throws an `ArgumentError` whose message contains `needle`: the stale-operator
# error by default (gpena/Bramble.jl#442), or a stale space's with its remedy as `needle`.
@noinline function kron_stale(@nospecialize(f), needle = "KroneckerLinearOperator's factors")
    try
        f()
        return false
    catch e
        msg = sprint(showerror, e)
        return e isa ArgumentError && occursin("change_points!", msg) && occursin(needle, msg)
    end
end

# Bytes allocated by a warm call of `f`: two warm-ups, then one measured call. `alloc_test`
# warms once.
alloc(f::F) where {F} = (f(); f(); @allocated f())

# The relative error `‖x - ref‖ₚ / max(‖ref‖ₚ, floor)`. Each call site states its norm and its
# floor, so a floored group and an unfloored one never share a definition: `p = Inf` is
# `maximum(abs, x - ref)`, and `floor = eps()` or `floatmin(Float64)` guards a zero `ref`.
relerr(x, ref; p = 2, floor = 0) = norm(x - ref, p) / max(norm(ref, p), floor)

# The datum `f` as given (`t === nothing`) or frozen at `t`, a function of the point.
datum_at(f, ::Nothing) = f
datum_at(f::Number, t) = f
datum_at(f, t) = x -> f(x, t)

# Runs `f()` with the package's mesh RNG seeded, and disarms it again after, throwing or not:
# a random mesh built inside `f` is the same each time.
function with_mesh_seed(f::F, seed) where {F}
    Bramble._seed_mesh1d_rng!(seed)
    try
        return f()
    finally
        Bramble._unseed_mesh1d_rng!()
    end
end

# A 2D mesh on [0, 1] × [0, 2] with the points `x^1.5` along the first axis and their double
# along the second.
function graded_mesh_2d(n)
    Ω = mesh(domain(interval(0.0, 1.0) × interval(0.0, 2.0)), n, (true, true))
    Bramble.change_points!(Ω, (collect(range(0.0, 1.0; length = n[1])) .^ 1.5,
        2 .* collect(range(0.0, 1.0; length = n[2])) .^ 1.5))
    return Ω
end

# The least-squares slope of `log errs` against `log hs`.
function loglog_slope(hs, errs)
    X, Y = log.(hs), log.(errs)
    X̄, Ȳ = sum(X) / length(X), sum(Y) / length(Y)
    return sum((X .- X̄) .* (Y .- Ȳ)) / sum(abs2, X .- X̄)
end

# The geometric mean of `v`.
gmean(v) = exp(sum(log, v) / length(v))

# The discrete H¹ error over the edges with both ends in the closure Ω̄ (the interior `inn`
# and the boundary `Γ`, bit vectors over the grid `xs × ys`) and the max error over the
# interior nodes, of the grid function `uh` against the exact solution `u`, a function of the
# point. Returns `(h1, max)`.
function hand_h1_max_errors(u, xs, ys, inn, Γ, uh)
    nx, ny = length(xs), length(ys)
    E = reshape(uh, nx, ny) .- [u((x, y)) for x in xs, y in ys]
    In = reshape(inn, nx, ny)
    Ω̄ = In .| reshape(Γ, nx, ny)
    half(z, j) = ((j < length(z) ? z[j + 1] : z[j]) - (j > 1 ? z[j - 1] : z[j])) / 2
    s = 0.0
    for l in 1:ny, j in 1:(nx - 1)

        Ω̄[j, l] && Ω̄[j + 1, l] || continue
        s += half(ys, l) * (E[j + 1, l] - E[j, l])^2 / (xs[j + 1] - xs[j])
    end
    for l in 1:(ny - 1), j in 1:nx

        Ω̄[j, l] && Ω̄[j, l + 1] || continue
        s += half(xs, j) * (E[j, l + 1] - E[j, l])^2 / (ys[l + 1] - ys[l])
    end
    return sqrt(s), maximum(abs, E[In])
end

# A child Julia process running `code` with `args`, under the time limit of `child_output`
# (the result is its `(; out, exited, pid, success)`; `check = true` throws on a failed or
# timed-out child, see `child_output`). One thread, no startup file, `project` the
# active one by default; `env` are the `"VAR" => value` pairs added to the parent's
# environment. `stderr = devnull` (or a file) redirects the child's standard error; by
# default it goes to the parent's. `Base.julia_cmd()` keeps the parent's coverage flag.
function child_julia(code::AbstractString, args...; project = dirname(something(Base.active_project())),
        env = (), timeout::Real = 600, stderr = nothing, check::Bool = false)
    cmd = `$(Base.julia_cmd()) --project=$project --startup-file=no --threads=1 -e $code $args`
    isempty(env) || (cmd = addenv(cmd, env...))
    stderr === nothing || (cmd = pipeline(cmd; stderr = stderr))
    return child_output(cmd; timeout, check)
end

# Loads the oracle module `name` (a file `test/ghost/<name>.jl`) into `Main` once and returns
# it. `Base.include(Main, …)`: the oracle modules must not depend on Bramble or on a test
# module, and a second load would define a second, unequal copy of every type.
function load_oracle(name::Symbol)
    isdefined(Main, name) || Base.include(Main, joinpath(@__DIR__, "ghost", string(name, ".jl")))
    return Base.invokelatest(getfield, Main, name)
end

# The Poisson problem `-Δu = src` on `Ωₕ` with Dirichlet data `sol` on the whole boundary,
# solved on a plain grid space. Returns `(Wₕ, a, l, uₕ)`: the space, its two forms and the
# solution. It never seeds an RNG: a random `Ωₕ` is built by the caller.
function poisson_dirichlet(Ωₕ, src, sol)
    Wₕ = gridspace(Ωₕ)
    a = form(Wₕ, Wₕ, (u, v) -> inner₊(∇ₕ(u), ∇ₕ(v)))
    l = form(Wₕ, v -> innerₕ(Rₕ(Wₕ, src), v))
    A, F = assemble(a, l; dirichlet = :boundary => sol)
    uₕ = element(Wₕ)
    uₕ .= A \ F
    return Wₕ, a, l, uₕ
end

# The coefficient-weighted sum of every leaf's Kronecker products of the form `a`, or
# `nothing` when some leaf is refused (`Bramble._kron_project`, gpena/Bramble.jl#427).
function kron_project_sum(a)
    Ωₕ = mesh(Bramble.trial_space(a))
    n = Bramble.ndofs(Bramble.trial_space(a))
    B = spzeros(eltype(assemble(a)), n, n)
    for (scales, term) in Bramble._kron_leaves(Bramble.resolve_form_ast(a), ())
        P = Bramble._kron_project(term, Ωₕ)
        P === nothing && return nothing
        for (live, factors) in P
            @assert all(F -> F isa SparseMatrixCSC, factors)
            B += Bramble._kron_coeff((scales..., live...)) * foldl(kron, reverse(factors))
        end
    end
    return B
end

# The keywords of the Supposition generators the property tests share, for
# `Data.Floats{Float64}(; POSITIVE_H_KW...)`: a step size and a field value. Keywords rather
# than the generators, so that TestUtils loads no Supposition.
const POSITIVE_H_KW = (; minimum = 0.01, maximum = 10.0, nans = false, infs = false)
const FIELD_VAL_KW = (; minimum = -100.0, maximum = 100.0, nans = false, infs = false)

# The grid, space and a sample element on `[-1, 4]ᴰ` with four non-uniform points per axis.
function setup_test_grid(::Val{D}) where {D}
    # Tuples indexed by D hold the dimension-specific settings
    npts_options = ((4,), (4, 4), (4, 4, 4))
    unif_options = ((false,), (false, false), (false, false, false))

    dims = npts_options[D]
    unif = unif_options[D]

    intervals = ntuple(_ -> interval(-1.0, 4.0), Val(D))
    Ω = domain(reduce(×, intervals))

    Ωₕ = mesh(Ω, dims, unif)
    Wₕ = gridspace(Ωₕ)
    uₕ = element(Wₕ, 1)

    return dims, Wₕ, uₕ
end

# The index ranges of the points an operator along axis `i` defines: all but the first of
# axis `i`, every point of the others.
function valid_interior_range(i::Int, dims::NTuple{D}) where {D}
    return ntuple(k -> k == i ? (2:dims[k]) : (1:dims[k]), Val(D))
end

# Compares operator application to explicit matrix-vector multiplication
function test_operator_matrix_equivalence(op_generator)
    for D in TEST_DIMS
        @testset "$(D)D" begin
            _, W, U = setup_test_grid(Val(D))
            Rₕ!(U, x -> exp(-sum(x)))

            u₁ₕ = similar(U.data)
            u₂ₕ = similar(u₁ₕ)

            for op in unique(op_generator(Val(D)))
                u₁ₕ .= op(U).data
                u₂ₕ .= op(W) * U.data
                @test u₁ₕ ≈ u₂ₕ
            end
        end
    end
end

# The Kronecker construction of the operator matrices, compiled once here for the seven test
# files that check `stencil_matrix` against it. Not exported: they import what they use.
include("space/kronecker_oracle.jl")

# --- Ghost and geometry fixtures -------------------------------------------------------- #
#
# The vertex lists, level sets, relation fixtures and oracle harnesses that test/ghost,
# test/mesh and test/ext used to copy (#1324, #1433). Only identical variants share a name:
# a file whose fixture differs keeps its own.

# Figure 1 of the paper, its three oblique edges of slope ±1 apart; the V-notch, a reflex
# vertex at (1, 2) between two oblique edges, whose exterior node (0, 2) is read through the
# diagonals by two interior nodes; a convex octagon.
const FIG1 = [(0.0, 2.0), (2.0, 0.0), (4.0, 0.0), (6.0, 2.0), (6.0, 3.0), (4.0, 3.0),
    (4.0, 5.0), (2.0, 5.0), (0.0, 3.0)]
const VNOTCH = [(0.0, 0.0), (4.0, 0.0), (4.0, 4.0), (0.0, 4.0), (0.0, 3.0), (1.0, 2.0),
    (0.0, 1.0)]
const OCTAGON = [(1.0, 0.0), (3.0, 0.0), (4.0, 1.0), (4.0, 3.0), (3.0, 4.0), (1.0, 4.0),
    (0.0, 3.0), (0.0, 1.0)]
const FIG1_BOX = interval(0.0, 6.0) × interval(0.0, 5.0)
const VNOTCH_BOX = interval(0.0, 4.0) × interval(0.0, 4.0)

# Level sets φ, negative inside: the unit disk, the ellipse of semi-axes 1 and 0.6 with its
# major axis at angle θ, an egg turned by θ about (0.1, -0.05), and the dented egg
# r = 1 + 0.12 cos θ + 0.05 cos 2θ − 0.06 exp(−(Δθ/0.25)²), Δθ the angle to the diagonal
# direction 3π/4 (wrapped), the whole curve rotated by `tilt`: non-convex, orthogonally
# convex.
disk(p) = hypot(p[1], p[2]) - 1

function ellipse(θ)
    c, s = cos(θ), sin(θ)
    return p -> (c * p[1] + s * p[2])^2 + ((-s * p[1] + c * p[2]) / 0.6)^2 - 1
end

function egg(θ)
    c, s = cos(θ), sin(θ)
    return function (p)
        x, y = p[1] - 0.1, p[2] + 0.05
        u, v = c * x + s * y, -s * x + c * y
        return u^2 + v^2 * (1 + 0.4u) / 0.36 - 1
    end
end

function dented_egg(tilt)
    return function (p)
        θ = atan(p[2], p[1]) - tilt
        Δ = mod(θ - 3π / 4 + π, 2π) - π
        return hypot(p[1], p[2]) - (1 + 0.12 * cos(θ) + 0.05 * cos(2θ) - 0.06 * exp(-(Δ / 0.25)^2))
    end
end

const BOX_DISK = interval(-1.25, 1.25) × interval(-1.25, 1.25)
const BOX_DENTED = interval(-1.35, 1.35) × interval(-1.35, 1.35)

# The jittered `n × n` mesh of `box` with the level set `:D => φ`, the global RNG seeded
# with `seed`.
function levelset_mesh(φ, box, n, seed)
    Random.seed!(seed)
    return mesh(domain(box, :D => levelset(φ)), (n, n), (false, false))
end

# --- Curves on typed-policy meshes ---

policy_backend(pol) = backend(vector_type = Vector{Float64},
    matrix_type = SparseMatrixCSC{Float64, Int}, policy = pol)

# Not `box`, which Bramble exports.
curve_box(x0, x1, y0, y1) = interval(1.0 * x0, 1.0 * x1) × interval(1.0 * y0, 1.0 * y1)

# The jittered mesh of `box` with the curve `:P => shape` (a polygon or a level set).
function curve_mesh(pol, shape, box, n, seed)
    Random.seed!(seed)
    return mesh(domain(box, :P => shape), n, (false, false); backend = policy_backend(pol))
end

# (name, conflict nodes expected, matrix-free form, mesh builder of the policy): the
# jittered Figure 1, the V-notch, whose exterior node (0, 2) is read by two interior nodes
# (a conflict node, which a matrix-free mixed form refuses), the convex octagon and a
# level-set disk.
const CURVES = (
    (name = "Figure 1", conflict = false, f_free = :mixed,
        build = pol -> curve_mesh(pol, polygon(FIG1), curve_box(0, 6, 0, 5), (10, 9), 2)),
    (name = "V-notch", conflict = true, f_free = :laplacian,
        build = pol -> curve_mesh(pol, polygon(VNOTCH), curve_box(0, 4, 0, 4), (6, 7), 7)),
    (name = "octagon", conflict = false, f_free = :mixed,
        build = pol -> curve_mesh(pol, polygon(OCTAGON), curve_box(-1, 5, -1, 5), (19, 19), 2)),
    (name = "level-set disk", conflict = false, f_free = :mixed,
        build = pol -> curve_mesh(pol, levelset(disk), curve_box(-1.25, 1.25, -1.25, 1.25),
            (20, 20), 2)))

# --- Ghost relation fixtures ---

# The conormal matrix of the relations below.
const GHOST_K = [2.0 1.0; 1.0 2.0]

ghost_robin1(u) = (:xmin => u + ∂ₙ(u) => 2.0, :xmax => ∂ₙ(u) => x -> x[1])
function ghost_conormal2(u)
    (:xmin => ∂ₙ(u; K = GHOST_K) => 1.0, :xmax => u + ∂ₙ(u; K = GHOST_K) => x -> x[2],
        :ymin => ∂ₙ(u; K = GHOST_K) => 0.0, :ymax => 2.0 * u + ∂ₙ(u; K = GHOST_K) => 1.0)
end
# `:ymin` has no ghosts, its Dirichlet datum fixes its nodes.
function ghost_dirichlet2(u)
    (:xmin => ∂ₙ(u) => 1.0, :xmax => ∂ₙₙ(u) => x -> x[1],
        :ymin => u => x -> 1.0 + x[1], :ymax => ∂ₙ(u) => 1.0)
end
function ghost_robin2(u)
    (:xmin => u + ∂ₙ(u) => 1.0, :xmax => 3.0 * u + ∂ₙ(u) => x -> x[2],
        :ymin => 0.5 * u + ∂ₙ(u) => 0.0, :ymax => 2.0 * u + ∂ₙ(u) => 1.0)
end

ghost_mixed(w) = Dcₓ(Dcᵧ(w)) + Dcᵧ(Dcₓ(w))
# Separable-additive (u_xy = 0), so (3.2) is exact, with −Δu = −4.
ghost_uq(x) = x[1]^2 + x[2]^2 + x[1] + 2x[2]
ghost_bvar(x) = 0.3 + 0.1 * x[1] * x[2]

laplacian_mixed(u, v) = innerₕ(-1.0 * Δₕ(u) - 0.4 * ghost_mixed(u), v)
boundary_data(x) = 1 + x[1] - 2x[2] + x[1] * x[2]

curve_laplacian(u, v) = innerₕ(-Δₕ(u), v)
curve_source(v) = innerₕ(x -> 1.0 + x[1], v)

# Matrix, load, refilled matrix, refilled pair, solution, its lift and the matrix-free
# product of the form with `f_free` on one mesh, under `pol`. With `bytes = true` it adds the
# warm bytes of the refills and of the product, `A_pad` and the whole-band flag of the form.
function curve_by(build, pol, f_free; bytes = false)
    Ω = build(pol)
    U, W = polygon_spaces(Ω, :P, boundary_data)
    a, l = form(U, W, laplacian_mixed), form(W, curve_source)
    A, F = assemble(a, l)
    A2 = copy(A)
    fill!(nonzeros(A2), 0.0)
    assemble!(A2, a)
    A3, F3 = copy(A), copy(F)
    fill!(nonzeros(A3), 0.0)
    fill!(F3, 0.0)
    assemble!(A3, F3, a, l)
    u = pde_solve(A, F)
    af = form(U, W, f_free === :mixed ? laplacian_mixed : curve_laplacian)
    op = matrix_free_operator(af)
    x = collect(range(-1.0, 2.0; length = size(op, 2)))
    z = zeros(size(op, 1))
    mul!(z, op, x)
    result = (A = A, F = F, A2 = A2, A3 = A3, F3 = F3, u = u, U = Bramble.lift(U, u).data,
        z = z, zA = assemble(af) * x, conflicts = count(U.rows.conflict),
        policy = Bramble.execution_policy(Ω))
    bytes || return result
    extra = (
        bytes = (matrix = alloc(() -> assemble!(A2, a)),
            pair = alloc(() -> assemble!(A3, F3, a, l)), mul = alloc(() -> mul!(z, op, x))),
        A_pad = a.A_pad, whole = a.walk.whole)
    return merge(result, extra)
end

# --- Reduced-system oracles ---

# The interior and boundary node masks of the marker `L` (the boundary marker is `L_boundary`).
marker_labels(Ωₕ, L) = (Bramble.index_in_marker(Ωₕ, L), Bramble.index_in_marker(Ωₕ, Symbol(L, :_boundary)))

# A block `(t, c)` of the plain matrix `Bp`, each exterior column `p = i + (sx, sy)` of a row
# `i` tested in component `t` (`It`) moved as `+1` on `i + (sx, 0)` and `i + (0, sy)` and
# `−1` on `i`, columns of the same block, exterior to component `c` (`Ic`, `Γc`); any other
# exterior read is an error.
function substitute(Ωₕ, It, Ic, Γc, Bp)
    car = CartesianIndices(Bramble.npoints(Ωₕ, Tuple))
    lin = LinearIndices(car)
    B = copy(Bp)
    for i in findall(It), p in findall(.!(Ic .| Γc))

        a = Bp[i, p]
        iszero(a) && continue
        sx, sy = Tuple(car[p] - car[i])
        @assert abs(sx) == 1 && abs(sy) == 1
        B[i, p] = 0
        B[i, lin[car[i] + CartesianIndex(sx, 0)]] += a
        B[i, lin[car[i] + CartesianIndex(0, sy)]] += a
        B[i, i] -= a
    end
    return B
end

# The reduced system from the plain space's matrix and load, sharing no closure code: rows
# and columns of the interior nodes of the marker `L`, the boundary columns times `g` to the
# load, and each exterior column substituted as in `substitute`.
function reduced_oracle(Ωₕ, L, f_a, f_l, g)
    Wp = gridspace(Ωₕ)
    Ap = Matrix(assemble(form(Wp, Wp, f_a)))
    Fp = assemble(form(Wp, f_l))
    I, Γ = marker_labels(Ωₕ, L)
    car = CartesianIndices(Bramble.npoints(Ωₕ, Tuple))
    gv = [Γ[k] ? g(Bramble.point(Ωₕ, car[k])) : 0.0 for k in eachindex(I)]
    B = substitute(Ωₕ, I, I, Γ, Ap)
    return B[I, I], Fp[I] .- B[I, Γ] * gv[Γ]
end

# --- Ferreira and Grigorieff oracle harness ---
#
# The library's side of test/ghost/polygon_oracle.jl and levelset_oracle.jl, against the
# Bramble-free test/ghost/FGOracle.jl.

fg_lines(Ωₕ) = (collect(points(Ωₕ(1))), collect(points(Ωₕ(2))))

# The library's labels of the marker `L` in the oracle's encoding.
function fg_library_classes(Ωₕ, L)
    xs, ys = fg_lines(Ωₕ)
    cls = fill(-1, length(xs), length(ys))
    I, Γ = marker_labels(Ωₕ, L)
    cls[reshape(I, size(cls))] .= 1
    cls[reshape(Γ, size(cls))] .= 0
    return cls
end

# Exterior diagonal reads of interior nodes, and the nodes read by more than one.
function fg_exterior_reads(cls)
    reads = Dict{CartesianIndex{2}, Int}()
    for k in findall(==(1), cls), s in ((1, 1), (1, -1), (-1, 1), (-1, -1))

        p = k + CartesianIndex(s)
        cls[p] == -1 && (reads[p] = get(reads, p, 0) + 1)
    end
    return sum(values(reads); init = 0), count(>(1), values(reads))
end

# The library's system on the marker `L`: a and c at the midpoint of the edge behind each
# node, b, d and q at the nodes; `b === nothing` drops the mixed term, `d` and `q` likewise.
# The matrix is built by `matrix`, `Matrix` or `SparseMatrixCSC`.
function fg_library_system(Ωₕ, L, a, b, c, f, g; d = nothing, q = nothing, matrix = Matrix)
    U, W = polygon_spaces(Ωₕ, L, g)
    S = Bramble.padded_space(U)
    xs, ys = fg_lines(Ωₕ)
    behind(x, j) = (x[max(j - 1, 1)] + x[j]) / 2
    aₕ, cₕ = element(S), element(S)
    aₕ .= vec([a((behind(xs, j), ys[l])) for j in eachindex(xs), l in eachindex(ys)])
    cₕ .= vec([c((xs[j], behind(ys, l))) for j in eachindex(xs), l in eachindex(ys)])
    bₕ = b === nothing ? nothing : Rₕ(S, b)
    dₕ = d === nothing ? nothing : Rₕ(S, d)
    qₕ = q === nothing ? nothing : Rₕ(S, q)
    function bilinear(w, v)
        t = inner₊ₓ(aₕ * D₋ₓ(w), D₋ₓ(v)) + inner₊ᵧ(cₕ * D₋ᵧ(w), D₋ᵧ(v))
        bₕ === nothing || (t += innerₕ(-1.0 * Dcₓ(bₕ * Dcᵧ(w)) - Dcᵧ(bₕ * Dcₓ(w)), v))
        dₕ === nothing || (t += innerₕ(Dcₓ(dₕ * w), v))
        qₕ === nothing || (t += innerₕ(qₕ * w, v))
        return t
    end
    fₕ = avgₕ(S, f)
    A, F = assemble(form(U, W, bilinear), form(W, v -> innerₕ(fₕ, v)))
    return matrix(A), collect(F)
end

# The norms on Ω̄ₕ of #879 by hand: the values `v` at the interior nodes `int`, 0 on Γ and
# outside. The squared L² norm sums the dual-cell areas; the squared H¹ seminorm sums, over
# the grid edges with both ends in Ω̄ (`cls ≥ 0`), the dual length times the squared
# difference over the edge length.
function fg_hand_norms(xs, ys, cls, int, v)
    V = zeros(length(xs), length(ys))
    V[int] .= v
    half(z, j) = ((j < length(z) ? z[j + 1] : z[j]) - (j > 1 ? z[j - 1] : z[j])) / 2
    s = 0.0
    for l in eachindex(ys), j in 1:(length(xs) - 1)

        cls[j, l] >= 0 && cls[j + 1, l] >= 0 || continue
        s += half(ys, l) * (V[j + 1, l] - V[j, l])^2 / (xs[j + 1] - xs[j])
    end
    for l in 1:(length(ys) - 1), j in eachindex(xs)

        cls[j, l] >= 0 && cls[j, l + 1] >= 0 || continue
        s += half(xs, j) * (V[j, l + 1] - V[j, l])^2 / (ys[l + 1] - ys[l])
    end
    areas = Base.invokelatest(load_oracle(:FGOracle).dual_areas, xs, ys, int)
    return sqrt(sum(areas .* v .^ 2)), sqrt(s), maximum(abs, v)
end

end # module TestUtils

# Installs the per-file trace by overriding Main's own `include`, once, when this file loads
# (guarded, like TestUtils itself, by the `isdefined(Main, :TestUtils) || include(...)` line
# at the top of test/runtests.jl and every test/*/runtests.jl) -- so every already-existing
# `include(path)` call in those files traces automatically, with no call site changed.
#
# `include` in Main is a `const` binding to a callable that forwards to `Base.include(Main,
# path)`; it cannot be redefined with `function include(...)` or a plain assignment (both
# error, the latter suggesting `const`), only reassigned via `const`. Calling
# `Base.include(Main, path)` directly, as the replacement does, resolves `path` exactly like
# a bare `include(path)` would -- relative to whichever file is *currently* being included --
# including through a nested `include` chain (test/runtests.jl -> mesh/runtests.jl ->
# constructors.jl), since that resolution is tracked per-task, not by which callable name
# was used to trigger it.
const include = function (path)
    TestUtils.traced_include(Base.include, path)
end
