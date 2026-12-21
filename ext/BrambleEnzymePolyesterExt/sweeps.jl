# sweeps.jl: Enzyme rules for `_batch_for!` (src/utils/threading.jl), which writes
# `v[i] = f(i)` for `i` in `idxs`, `f` a closure the caller passes, and for the hooks that
# share its slab shape: `_batch_axis_for!` (a `CartesianIndices`), `_batch_scatter_for!`
# (`mats[k][i] = g(i)[k]`, a tuple of destinations) and `_batch_broadcast!` (`v[i] = bc[i]`,
# a `Broadcasted` behind a `Ref`). The rules of the four share the drivers
# `Bramble._forward_sweep`, `Bramble._augmented_sweep` and `Bramble._reverse_sweep`
# (ext/BrambleEnzymeExt/fixed_adjoints.jl, which holds the mathematics); each hook's kernels
# sit in `Bramble._FOR_OPS` or `Bramble._SCATTER_OPS` (src/utils/adjoint_kernels.jl).
#
# The drivers cut `idxs` into `Threads.nthreads()` slabs and run one Enzyme derivative per
# slab, one slab per `@batch` task, through `_batch_run_whole!` below. The task's arguments
# (the thunk, `v`, the closure and its shadows) are not isbits, and `@batch` would turn their
# arrays into `PtrArray`s that the thunk's signature rejects; they cross whole in one struct
# (`_handed` below, read back in the task with `BramblePolyesterExt._take`). That extension
# is looked up when a rule runs (`_polyester_ext`): an extension cannot import another, and
# both load with Polyester.
#
# `_sweep_for!` passes the kernel behind a `Ref`, since a by-value closure that mixes an array
# with a plain number fails Enzyme's calling convention at the hook. The rules carry the `Ref`
# through as the closure (its shadow a `Ref` of the closure's shadow), and the slab functions
# unwrap it (`_kernel`), so a captured `Float64` gets its derivative too. Reverse hands a
# kernel that mixes the two to its slab thunk by value instead (`_slab_primal`, and
# `_sweep_primal` in the driver).

const _BatchFor = typeof(Bramble._batch_for!)

@inline function _polyester_ext()
    pe = Base.get_extension(Bramble, :BramblePolyesterExt)
    pe === nothing && error("BramblePolyesterExt is not loaded, though Polyester is")
    return pe
end

# `run!(args..., k)`: the task kernel `k` (the thunk, the arrays and shadows it reads)
# crosses `@batch` whole, in Polyester's heap-allocated box, and each task reads it back
# with `BramblePolyesterExt._take`, the identity on it. Crossing whole keeps every array
# the thunk's signature names a `Vector` and not a `PtrArray`. SIGINT is deferred across
# the launch and the join, as in `BramblePolyesterExt` (see its header), so a Ctrl-C
# raises from `sigatomic_end`, once no task reads `k` any more. A throw out of `run!`
# needs no `try`, since the `catch` that stops it restores the deferral count.
@inline function _handed(run!::R, k::K, args...) where {R, K}
    Base.sigatomic_begin()
    out = run!(args..., k)
    Base.sigatomic_end()
    return out
end

# The one task runner: `threw(take(h), n, b)` for each task `b` of `n`, true if any task
# threw (it left its exception in the kernel's `errs`). `threw` is a function of the
# kernel, one per rule family. The runner is one plain function, not a macro that
# generates one per rule, so the `@batch` closure's captures stay in view
# (JuliaSIMD/Polyester.jl#173: a captured struct that holds an array allocates per call).
@noinline function _tasks_run!(threw::TW, take::T, n::Int, h::H) where {TW, T, H}
    failed = false
    @batch reduction=((|, failed),) for b in 1:n
        failed |= threw(take(h), n, b)
    end
    return failed
end

# The fill and scatter drivers' runner (the contract of src/utils/adjoint_kernels.jl, with
# one struct `p` for the tasks): `task(p, b)` for each `b in 1:n`, one `@batch` iteration
# apiece, `p` crossing whole (`_handed`). A task leaves its exception in `p.errs`, which the
# driver rethrows.
@noinline function _tasks_each!(task::TK, take::T, n::Int, h::H) where {TK, T, H}
    @batch for b in 1:n
        task(take(h), b)
    end
    return nothing
end
@inline function _batch_run_whole!(task::TK, n::Int, p::P) where {TK, P}
    _handed(_tasks_each!, p, task, _polyester_ext()._take, n)
    return nothing
end

# The kernel itself, or the one `_sweep_for!` hands over behind a `Ref`.
const _kernel = Bramble._sweep_kernel

# What a task's exception leaves behind: the first one is rethrown on the host after the
# join, whatever task raised it.
@noinline function _rethrow_first(errs::Vector{Any})
    for e in errs
        e === nothing || throw(e)
    end
    error("a CpuPolyester derivative task failed without an exception")
end

# The closure as the slab thunk takes it: the kernel itself where the call site's `Ref` holds
# one that mixes arrays with active numbers (its thunk annotation `MixedDuplicated`, the
# `Ref` shadow its shadow), else as it came. See the header for why.
@inline _slab_primal(f) = f
@inline function _slab_primal(r::Base.RefValue{K}) where {K}
    return Enzyme.guess_activity(K, Enzyme.Reverse) <: MixedDuplicated ? r[] : r
end

# --- The hooks ---------------------------------------------------------------------- #
#
# Each hook's rules pass its operands to the generic rules in their closure order: the
# destination `v`, the index collection `idxs` and the closure `f` (for `_batch_broadcast!`,
# `ax` and `bc`). `prim` is that hook's own primal call, so a call that takes its operands in
# another order still reaches the hook as it is called.

function EnzymeRules.forward(config::FwdConfig, func::Const{_BatchFor}, ::Type{RT},
        v::Annotation{<:AbstractArray}, idxs::Annotation, f::Annotation) where {RT}
    return Bramble._forward_sweep(
        _batch_run_whole!, config, :_batch_for!, Bramble._FOR_OPS, () -> func.val(v.val, idxs.val, f.val),
        v, idxs, f)
end

function EnzymeRules.augmented_primal(config::RevConfig, func::Const{_BatchFor},
        ::Type{RT}, v::Annotation{<:AbstractArray}, idxs::Annotation,
        f::Annotation) where {RT}
    return Bramble._augmented_sweep(_batch_run_whole!, config, :_batch_for!, Bramble._FOR_OPS,
        () -> func.val(v.val, idxs.val, f.val), v, idxs, f)
end

function EnzymeRules.reverse(config::RevConfig, ::Const{_BatchFor}, ::Type{RT}, tape,
        v::Annotation{<:AbstractArray}, idxs::Annotation, f::Annotation) where {RT}
    Bramble._reverse_sweep(_batch_run_whole!, config, Bramble._FOR_OPS, tape, v, idxs, f)
    return (nothing, nothing, nothing)
end

const _AxisFor = typeof(Bramble._batch_axis_for!)

function EnzymeRules.forward(config::FwdConfig, func::Const{_AxisFor}, ::Type{RT},
        v::Annotation{<:AbstractArray}, idxs::Annotation, f::Annotation) where {RT}
    return Bramble._forward_sweep(_batch_run_whole!, config, :_batch_axis_for!, Bramble._FOR_OPS,
        () -> func.val(v.val, idxs.val, f.val), v, idxs, f)
end

function EnzymeRules.augmented_primal(config::RevConfig, func::Const{_AxisFor},
        ::Type{RT}, v::Annotation{<:AbstractArray}, idxs::Annotation,
        f::Annotation) where {RT}
    return Bramble._augmented_sweep(_batch_run_whole!, config, :_batch_axis_for!, Bramble._FOR_OPS,
        () -> func.val(v.val, idxs.val, f.val), v, idxs, f)
end

function EnzymeRules.reverse(config::RevConfig, ::Const{_AxisFor}, ::Type{RT}, tape,
        v::Annotation{<:AbstractArray}, idxs::Annotation, f::Annotation) where {RT}
    Bramble._reverse_sweep(_batch_run_whole!, config, Bramble._FOR_OPS, tape, v, idxs, f)
    return (nothing, nothing, nothing)
end

const _ScatterFor = typeof(Bramble._batch_scatter_for!)

function EnzymeRules.forward(config::FwdConfig, func::Const{_ScatterFor}, ::Type{RT},
        mats::Annotation{<:Tuple}, idxs::Annotation, g::Annotation) where {RT}
    return Bramble._forward_sweep(_batch_run_whole!, config, :_batch_scatter_for!, Bramble._SCATTER_OPS,
        () -> func.val(mats.val, idxs.val, g.val), mats, idxs, g)
end

function EnzymeRules.augmented_primal(config::RevConfig, func::Const{_ScatterFor},
        ::Type{RT}, mats::Annotation{<:Tuple}, idxs::Annotation, g::Annotation) where {RT}
    return Bramble._augmented_sweep(_batch_run_whole!, config, :_batch_scatter_for!, Bramble._SCATTER_OPS,
        () -> func.val(mats.val, idxs.val, g.val), mats, idxs, g)
end

function EnzymeRules.reverse(config::RevConfig, ::Const{_ScatterFor}, ::Type{RT}, tape,
        mats::Annotation{<:Tuple}, idxs::Annotation, g::Annotation) where {RT}
    Bramble._reverse_sweep(_batch_run_whole!, config, Bramble._SCATTER_OPS, tape, mats, idxs, g)
    return (nothing, nothing, nothing)
end

# `_batch_broadcast!(v, bc, ax)`: the `Broadcasted` arrives behind a `Ref` (the call site's
# `_late`), so the destination, `ax` and `bc` are passed on in the rules' order.
const _BroadcastFor = typeof(Bramble._batch_broadcast!)

function EnzymeRules.forward(config::FwdConfig, func::Const{_BroadcastFor}, ::Type{RT},
        v::Annotation{<:AbstractVector}, bc::Annotation, ax::Annotation) where {RT}
    return Bramble._forward_sweep(_batch_run_whole!, config, :_batch_broadcast!, Bramble._FOR_OPS,
        () -> func.val(v.val, bc.val, ax.val), v, ax, bc)
end

function EnzymeRules.augmented_primal(config::RevConfig, func::Const{_BroadcastFor},
        ::Type{RT}, v::Annotation{<:AbstractVector}, bc::Annotation, ax::Annotation) where {RT}
    return Bramble._augmented_sweep(_batch_run_whole!, config, :_batch_broadcast!, Bramble._FOR_OPS,
        () -> func.val(v.val, bc.val, ax.val), v, ax, bc)
end

function EnzymeRules.reverse(config::RevConfig, ::Const{_BroadcastFor}, ::Type{RT}, tape,
        v::Annotation{<:AbstractVector}, bc::Annotation, ax::Annotation) where {RT}
    Bramble._reverse_sweep(_batch_run_whole!, config, Bramble._FOR_OPS, tape, v, ax, bc)
    return (nothing, nothing, nothing)
end
