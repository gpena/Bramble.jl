# ext/BramblePolyesterExt.jl: the Polyester-batched sweeps behind `CpuPolyester`.
#
# This file holds the module, the `using` block, the threaded matrix-free apply and the
# precompile workload. The hooks are in BramblePolyesterExt/, included below in this order:
# batch_reductions.jl, batch_for.jl, replay_sweeps.jl and engine_hooks.jl. The notes below
# are about the hooks as a whole.
#
# Fourteen hooks in `src/` are `@noinline` methods that error naming Polyester. This file
# defines each of them, as the `Polyester.@batch` counterpart of an existing
# `Threads.@threads` body, called from the identical call site once `execution_policy`
# resolves to `CpuPolyester()` instead of `CpuThreaded()`. The colouring, the band splitting
# and, critically, the matrix/vector zeroing that happens in the *callers*
# (`_assemble_bilinear!`, `assemble_parallel!`, `_assemble_linear!`) are untouched by this
# file: it only supplies what runs once the caller has already zeroed and dispatched.
#
# `src/utils/threading.jl`: `_batch_for!`, `_batch_axis_for!`, `_batch_scatter_for!`,
# `_batch_dot` and `_batch_dot_masked`.
#
# `src/assembly/bilinear_sweep.jl`: `_batch_bilinear_colour_replay!` and
# `_batch_bilinear_band_replay!`.
#
# `src/assembly/linear_sweeps.jl`: `_batch_linear_colour_sweep!` and `_batch_linear_band_sweep!`.
#
# `src/utils/threading.jl`: `_batch_run_bands!`, the `@batch` counterpart of
# `_run_bands!`'s `CpuThreaded` arm, generic over the band function `f`. The difference and
# average engines (`src/operators/difference_engine.jl`, `src/operators/average.jl`) reach it as
# the divergence, curl, shift and multigrid engines do, with `_difference_band!`,
# `_average_band!` or `_centered_average_band!` as `f`.
#
# `src/assembly/matrix_free_threaded.jl`: `_batch_mf_bands!`, the fused matrix-free product,
# one band per `@batch` task.
#
# `src/space/vectorelement.jl`: `_batch_broadcast!`, one `_broadcast_band!` per band of a
# fused broadcast.
#
# `src/assembly/kronecker_kernels.jl`: `_batch_kron_lines!`, which runs a `KroneckerLinearOperator`
# product's grid lines under `@batch` when the operator's own policy is `CpuPolyester`.
#
# `src/problems/semidiscrete_rhs.jl`: `_batch_csr_spmv!`, which runs the explicit
# right-hand side's product `du .-= A u` one compressed row per `@batch` iteration.
#
# A threaded refill replays recorded `nzval` positions instead of searching, for every unit.
# `_batch_bilinear_band_replay!`/`_batch_bilinear_colour_replay!` are the `@batch`
# counterparts of the `Threads.@threads` bodies `_launch_band_colour!` and `_launch_colour!`
# run under `CpuThreaded` (bilinear_sweep.jl): the colouring is identical,
# `_replay_point!` reads the recording at each point.
#
# `Polyester.@batch` accepts a `CartesianIndices` directly (`closure.jl`'s own `splitloop`
# already splits it along its last axis, the same trick `_threaded_axis_for!` hand-rolls for
# `Threads.@threads`), so none of the manual axis-chunking `src/utils/threading.jl` uses
# for the threaded path is reproduced here. Axis-chunking helps `Threads.@threads` (it removes a linear-index conversion `Threads`
# cannot avoid on its own) but hurts `@batch`, which already does the equivalent split
# internally -- chunking on top would split twice. The reductions are the exception: they
# run `CpuThreaded`'s own bands (`_last_axis_chunks` included), so their sums equal
# `CpuThreaded`'s bitwise.
#
# Allocation. A warm `CpuPolyester` call allocates 0 B, on any grid, bar the limits
# below. Polyester's argument box is the only source, bar a task's first reduction of an
# eltype, which allocates that task's `Threads.nthreads()` partial sums once (`_partials`).
# `@batch` copies the arguments its loop captures into a `ManualMemory.Reference` on every
# call. The box is on the stack when it holds only plain arrays and isbits values (arrays
# become `PtrArray`s), and on the heap when it holds one GC reference. So no loop captures a
# form, a space, a mesh, a sink or a `SparseMatrixCSC` whole. Bramble's own kernels and walk
# arguments go through `_batch_split` (`src/utils/batch_split.jl`): the arrays cross as
# top-level loop arguments, the rest as an isbits skeleton, and each task calls
# `_batch_rebuild` on them (`_batch_for!`, the replay, linear and bilinear sweeps,
# `_batch_mf_bands!`). `_batch_run_bands!` and `_batch_csr_spmv!` capture only
# arrays and isbits values: `Dcₓ!`, `D̃ₓ!` and `divcₕ!` hand `_batch_run_bands!` the mesh's
# own spacings array and average it per point (gpena/Bramble.jl#998, #1062), the jacobian
# refill's space and stencils cross as one `_batch_split` (`_jf_values!`), and
# `_batch_broadcast!`, `_batch_kron_lines!` and `_batch_dot` rebuild their light structs
# inside each task (`_bc_host_rebuild`, `_kron_host_rebuild`, `_factor_weights`). The test file's
# "allocation under CpuPolyester" testset asserts 0 B for each path.
#
# A kernel the split cannot take apart (a user closure over an array, or data it cannot
# split) crosses `@batch` whole, so that a method typed on `Vector` and an `isa Vector`
# branch in user code still see the `Vector` and not a `PtrArray` (`_splits_kernel`, batch_for.jl).
# Captured by the loop, it would put a GC reference in the box and heap-allocate it. So it
# crosses in the type-erased payload the split kernels use (`_erased_batch`, batch_for.jl): every
# object it holds crosses as its address, and each task rebuilds the kernel around the same
# objects. `avgₕ!` over such a closure allocates 0 B, and user code sees its own `Vector`.
#
# Boxing remains, and never gives a wrong result, for a `BigFloat`, a `Dict` or a `String`
# in a form (`_batch_splittable`), and for a reduction over storage other than a dense
# vector or a contiguous view of one (`_Opaque`). A task body runs under an exception guard
# (`@_task`, batch_for.jl), so a throw inside a task reaches the caller with `CpuSerial`'s
# exception type and text, never as a crash. No `CpuPolyester` call reaches
# `Threads.@threads` or `Threads.@spawn`.
#
# Interrupts. Every `@batch` loop in this extension defers SIGINT from its launch to its join: a
# guarded loop between `Base.sigatomic_begin()` and `Base.sigatomic_end()`, an unguarded one
# inside `Base.disable_sigint`. So do the Enzyme rules' task loops (`_handed`,
# BrambleEnzymePolyesterExt/sweeps.jl); their other derivative loops do not. A Ctrl-C
# during a sweep then raises an `InterruptException` from `sigatomic_end`, after every task
# has joined and Polyester has freed its workers.
# Undeferred, it could unwind out of the join and leave Polyester's worker reserved for the
# rest of the session, or land in a guarded task and come back as a serial rerun and an
# `ErrorException`. The limit: Ctrl-C takes effect only when the sweep ends. When the work
# sits in a worker and the host's band is short, the sweep runs to its end first (a 6 s
# worker band signalled at 1.5 s threw at 6.05 s, against 1.55 s undeferred), and a kernel
# that never returns is interrupted only by a forced (repeated) Ctrl-C, which can leave the
# worker reserved.
module BramblePolyesterExt

using Bramble
using Bramble: MarkedIndicesUnion, SeparableWeights, _throw_dot_dim_error,
               _mask_word, _mask_bit, _mask_nwords, _mask_length, _factor_weights, _mask_chunks,
               _write_components!, _band_range, _scatter_linear_point!,
               CpuPolyester, _ReplayTarget, _ActionTarget, _replay_point!,
               _broadcast_band!, _kron_line_init!,
               _kron_line_terms!, _kron_host_raw, _kron_host_rebuild, _bc_host_raw,
               _bc_host_rebuild, _MaskedKernel, __prod, _RₕKernel, _AvgKernel,
               ReplaySink, _PairReplaySink, _DiagonalReplayTarget, ActionSink,
               _PairActionSink, _Whole, _split_or_whole, _rejoin, _MFFusedPlan, _MFPass,
               _MF_BAND, _MF_NO_COLLECT, _mf_apply_parts!, _mf_host_ast,
               _threaded_dot, _last_axis_chunks, _partials,
               _separable_line_band, _separable_block_band
using Polyester: Polyester, @batch
using LinearAlgebra: mul!
using PrecompileTools: @setup_workload, @compile_workload

# The reductions (`_batch_dot`, `_batch_dot_masked`).
include("BramblePolyesterExt/batch_reductions.jl")

# The `_batch_for!`, `_batch_axis_for!` and `_batch_scatter_for!` hooks and the exception
# guard their tasks share.
include("BramblePolyesterExt/batch_for.jl")

# The bilinear replay and the bilinear and linear sweeps.
include("BramblePolyesterExt/replay_sweeps.jl")

# The band engines' hooks: `_batch_run_bands!`, `_batch_mf_bands!`, `_batch_broadcast!`,
# `_batch_kron_lines!` and `_batch_csr_spmv!`.
include("BramblePolyesterExt/engine_hooks.jl")

# The threaded matrix-free apply: `matrix_free_operator` under
# `CpuPolyester` in 1D-3D on non-uniform meshes, in the forms the tests and users reach --
# the policy passed to the operator or carried by the mesh backend, with and without
# `dirichlet = :boundary`, and the 3- and 5-argument `mul!`; then the other first-call
# paths of benchmark/polyester_first_call.jl that cost 100 ms or more.
#
# The calls of benchmark/polyester_first_call.jl, except its `_newf` rows, which time a user
# function no workload can name, made from inside functions that take their arguments as
# ordinary values. Code in a user's function is inferred statically, so its
# call sites carry the partly abstract types inference sees there (`<:Tuple{...}`,
# unbound `_MFFusedPlan` parameters). Calls made at top level are dispatched at run time on
# the concrete values and cache other instances, which leave the first call to infer these.
function _pw_first_calls(u, w, g, a, l, x, y)
    avgₕ!(u, g)
    innerₕ(u, w)
    w .= 2.0 .* u .+ w
    A = Bramble.allocate_system_matrix(a)
    assemble!(A, a)
    assemble!(A, a)
    Bramble.semidiscretize_rhs(semidiscretize(a, l))(y, x, nothing, 0.0)
    return nothing
end
_pw_kron_call(a, x, y) = (mul!(y, kronecker_operator(a), x); nothing)
_pw_mf_call(a, x, y) = (mul!(y, matrix_free_operator(a), x); nothing)
# The eager operators on a grid function, the composite projection and the masked inner
# product, whose first calls each took 150 to 300 ms with nothing cached.
function _pw_operator_calls(u, w, U, g)
    Bramble.D₋ₓ(u)
    Bramble.M₊ₓ(u)
    Bramble.Mcₕ(u, 1)
    Bramble.S₋ₓ(u)
    Rₕ!(U, x -> (g(x), x[1]))
    inner₊(u, w, Val(()); markers = (:boundary,))
    return nothing
end

if Bramble.PRECOMPILE_WORKLOAD
    @setup_workload begin
        _pw_form(W) = form(W, W, (u, v) -> innerₕ(u, v) + inner₊(∇ₕ(u), ∇ₕ(v)))
        @compile_workload begin
            for (X, n) in (
                (interval(0.0, 1.0), 6),
                (interval(0.0, 1.0) × interval(0.0, 1.0), (5, 4)),
                (box((0.0, 0.0, 0.0), (1.0, 1.0, 1.0)), (4, 3, 3))
            )
                nu = map(_ -> false, n)
                W = gridspace(mesh(domain(X), n, nu))
                Wp = gridspace(mesh(domain(X), n, nu; backend = backend(policy = CpuPolyester())))
                x = ones(ndofs(W))
                y = similar(x)
                mul!(y, matrix_free_operator(_pw_form(W); policy = CpuPolyester()), x)
                mul!(y, matrix_free_operator(_pw_form(Wp)), x)
                op = matrix_free_operator(_pw_form(Wp); dirichlet = :boundary)
                mul!(y, op, x)
                mul!(y, op, x, 0.5, 2.0)
                # The other paths whose first call paid 100 ms or more.
                g(x) = sum(x)
                u = Rₕ(Wp, g)
                w = Rₕ(Wp, x -> x[1])
                a = _pw_form(Wp)
                l = form(Wp, v -> innerₕ(u, v))
                xp = ones(ndofs(Wp))
                yp = similar(xp)
                _pw_first_calls(u, w, g, a, l, xp, yp)
                _pw_mf_call(a, xp, yp)
                length(n) > 1 && _pw_kron_call(a, xp, yp)
                _pw_operator_calls(u, w, element(Wp × Wp), g)
            end
        end
    end
end

end
