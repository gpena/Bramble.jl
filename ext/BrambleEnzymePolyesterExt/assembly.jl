# assembly.jl: Enzyme rules for the `CpuPolyester` assembly sweeps. The bilinear replays
# (`_batch_bilinear_band_replay!`, `_batch_bilinear_colour_replay!`,
# src/assembly/bilinear_sweep.jl) add each point's stencil into a replay target's `nzval`;
# the linear sweeps (`_batch_linear_band_sweep!`, `_batch_linear_colour_sweep!`,
# src/assembly/linear_sweeps.jl) add it into `b`. Each hook call is one colour, so no two
# points of a call write one entry.
#
# The rules take the calls `src/` makes through the hooks' `Ref` methods: the target (a
# bilinear sweep's) and the parts `(sp, term, mesh_markers)` (and `α`, a linear sweep's) each
# behind a `Ref`, since a by-value struct that mixes arrays with plain values fails Enzyme's
# calling convention at the hook. The form term's functor is a closure over its coefficient
# elements, so the rules take the closure route of `_batch_for!` (sweeps.jl): one Enzyme
# derivative of a serial slab of the hook's loop per `@batch` task, through a thunk built on
# the host and handed to the tasks whole (`_handed`, sweeps.jl). A band hook
# runs one task per band of its colour, as its primal does; a colour hook cuts its colour's
# points into `Threads.nthreads()` slabs, one `@batch` per colour as its primal.
#
# Forward: each task runs Enzyme's forward derivative of its slab on the caller's arguments,
# which adds the slab's values and their tangents into the output and its shadow.
#
# Reverse: the output only accumulates (`+=`), so its cotangent passes through unchanged and
# the reverse adds into the parts' shadow alone. Each task runs Enzyme's split reverse
# derivative of its slab with the output's shadow seeded by the caller's cotangent, shared by
# the tasks (the colour keeps their entries apart). Its augmented forward adds the slab once
# more, so it writes a scratch output (`similar`, one per call) and the user's never moves.
# The parts' shadow (the coefficient elements a term captures, and the space's data) is
# written by every task, so each task accumulates into its own zeroed copy (`_graph_copy`),
# and the host adds the copies into the caller's shadow after the join (`_accumulate!`), as
# sweeps.jl does for a closure. The same holds for a replay target's own `α`: each task gets a
# zeroed copy of the target's shadow around the shared cotangent, added back on the host.
#
# Batch width: forward passes `BatchDuplicated` arguments through, so each task runs every
# lane in one call. Reverse runs a width-1 thunk per lane in each task of one launch.
#
# A matrix-free product reaches the bilinear hooks with an action target behind a `Ref`
# (src/assembly/matrix_free.jl). Its rules are in operators.jl and reuse these slabs.

const _AsmBandReplay = typeof(Bramble._batch_bilinear_band_replay!)
const _AsmColourReplay = typeof(Bramble._batch_bilinear_colour_replay!)
const _AsmBandSweep = typeof(Bramble._batch_linear_band_sweep!)
const _AsmColourSweep = typeof(Bramble._batch_linear_colour_sweep!)

# The replay hooks' launches into `BramblePolyesterExt`'s sweep, inactive: where a replay is
# inactive (a ghost form's constant `A_pad`), Enzyme clones the caller without frees,
# callees included, a hook's body too since its rule does not stop the clone, and the
# `@batch` scheduler holds runtime calls it cannot clone (gpena/Bramble.jl#1157). Only the
# hooks' `Ref` methods call the launches, so every differentiated call meets a rule first.
EnzymeRules.inactive(::typeof(Bramble._launch_band_replay!), args...) = nothing
EnzymeRules.inactive(::typeof(Bramble._launch_colour_replay!), args...) = nothing

const _AsmTarget = Annotation{<:Base.RefValue{<:Bramble._ReplayTarget}}
const _ActTarget = Annotation{<:Base.RefValue{<:Bramble._ActionTarget}}
const _AsmParts = Annotation{<:Base.RefValue{<:Tuple}}

# --- Slabs: a serial run of each hook's loop over the items `r` ---------------------- #

function _asm_replay_bands!(target::Base.RefValue, parts::Base.RefValue, ax, bidx, nbands,
        rest, lin_indices, row_offset, col_offset, r)
    t = target[]
    sp, term, mesh_markers = parts[]
    for k in r
        for I in CartesianIndices((rest..., _band_range(ax, nbands, @inbounds bidx[k])))
            Bramble._replay_point!(
                t, term, sp, I, lin_indices, mesh_markers, row_offset, col_offset)
        end
    end
    return nothing
end

function _asm_replay_points!(target::Base.RefValue, parts::Base.RefValue, idxs, lin_indices,
        row_offset, col_offset, r)
    t = target[]
    sp, term, mesh_markers = parts[]
    for k in r
        Bramble._replay_point!(t, term, sp, @inbounds(idxs[k]), lin_indices, mesh_markers,
            row_offset, col_offset)
    end
    return nothing
end

function _asm_scatter_bands!(b, parts::Base.RefValue, ax, bidx, nbands, rest, lin_indices,
        offset, r)
    sp, term, mesh_markers, α = parts[]
    for k in r
        for I in CartesianIndices((rest..., _band_range(ax, nbands, @inbounds bidx[k])))
            Bramble._scatter_linear_point!(b, sp, term, I, lin_indices, mesh_markers, offset, α)
        end
    end
    return nothing
end

function _asm_scatter_points!(b, parts::Base.RefValue, idxs, lin_indices, offset, r)
    sp, term, mesh_markers, α = parts[]
    for k in r
        Bramble._scatter_linear_point!(
            b, sp, term, @inbounds(idxs[k]), lin_indices, mesh_markers, offset, α)
    end
    return nothing
end

# The items of task `b` of `n` over `len` items: one band each for a band hook (`n == len`),
# a balanced slab of the colour's points for a colour hook.
@inline _asm_items(len::Int, n::Int, b::Int) = _band_range(1:len, n, b)

# --- Forward ----------------------------------------------------------------------- #

struct _AsmForward{TH, F, A}
    thunk::TH
    slab::F
    args::A
    len::Int
    errs::Vector{Any}
end

@noinline function _asm_forward_threw(p::_AsmForward, n::Int, b::Int)
    try
        p.thunk(Const(p.slab), p.args..., Const(_asm_items(p.len, n, b)))
    catch e
        p.errs[b] = e
        return true
    end
    return false
end

function _asm_forward!(config, slab::F, n::Int, len::Int, args...) where {F}
    mode = Enzyme.set_runtime_activity(Enzyme.Forward, EnzymeRules.runtime_activity(config))
    thunk = Enzyme.autodiff_thunk(mode, Const{F}, Const, map(typeof, args)...,
        Const{UnitRange{Int}})
    p = _AsmForward(thunk, slab, args, len, Vector{Any}(nothing, n))
    pe = _polyester_ext()
    _handed(_tasks_run!, p, _asm_forward_threw, pe._take, n) && _rethrow_first(p.errs)
    return nothing
end

# --- Reverse ----------------------------------------------------------------------- #

# `args[j, b]` holds the slab's arguments for the `j`-th active lane in task `b`.
struct _AsmReverse{FW, RV, F, A}
    fwd::FW
    rev::RV
    slab::F
    args::Matrix{A}
    len::Int
    errs::Vector{Any}
end

@noinline function _asm_reverse_threw(p::_AsmReverse, n::Int, b::Int)
    try
        r = Const(_asm_items(p.len, n, b))
        for j in axes(p.args, 1)
            a = p.args[j, b]
            tape, _, _ = p.fwd(Const(p.slab), a..., r)
            p.rev(Const(p.slab), a..., r, tape)
        end
    catch e
        p.errs[b] = e
        return true
    end
    return false
end

# The one reverse driver of the assembly and the action hooks. The caller has set up the
# live lanes `live`: `task(w)` is lane `w`'s arguments for one task, and `add!(j, w, args)`
# adds the tasks' results (`args[j, b]` for each task `b`) into the caller's shadows of the
# `j`-th live lane `w`, once the join is done. Those two are all that an assembly target
# (`_asm_reverse!`) and an action target (`_act_reverse!`) do differently.
function _reverse_tasks!(config, slab::F, n::Int, len::Int, live, task::TK,
        add!::AD) where {F, TK, AD}
    args = [task(w) for w in live, _ in 1:n]
    mode = Enzyme.set_runtime_activity(Enzyme.ReverseSplitNoPrimal,
        EnzymeRules.runtime_activity(config))
    fwd, rev = Enzyme.autodiff_thunk(mode, Const{F}, Const, map(typeof, first(args))...,
        Const{UnitRange{Int}})
    p = _AsmReverse(fwd, rev, slab, args, len, Vector{Any}(nothing, n))
    pe = _polyester_ext()
    _handed(_tasks_run!, p, _asm_reverse_threw, pe._take, n) && _rethrow_first(p.errs)
    for (j, w) in enumerate(live)
        add!(j, w, args)
    end
    return nothing
end

# The output's storage: a replay target's `nzval`, or `b` itself.
@inline _asm_storage(t::Base.RefValue) = first(_polyester_ext()._replay_parts(t[]))
@inline _asm_storage(b::AbstractArray) = b

# The output's cotangent in lane `w`, `nothing` where it is inactive.
@inline function _asm_cotangent(x, w::Int)
    d = _shadow(x, w)
    d === nothing && return nothing
    s = _asm_storage(d)
    return s === _asm_storage(x.val) ? nothing : s
end

# A task's output argument: the scratch `out` as primal, seeded by the cotangent `d`. A
# target's shadow is rebuilt around `d` with its other fields' shadow zeroed for the task.
@inline _asm_output(out::AbstractArray, d, _) = Duplicated(out, d)
function _asm_output(out::Base.RefValue, d, dt::Base.RefValue)
    pe = _polyester_ext()
    _, _, cold = pe._replay_parts(dt[])
    return Duplicated(out, Ref(pe._replay_join(d, nothing, _graph_copy(cold, true))))
end

# Adds a task's target shadow (its `α`'s, say) into the caller's, around the cotangent.
@inline _asm_add_output!(_, _) = nothing
function _asm_add_output!(dt::Base.RefValue, task::Duplicated{<:Base.RefValue})
    pe = _polyester_ext()
    d, _, cold = pe._replay_parts(dt[])
    _, _, add = pe._replay_parts(task.dval[])
    dt[] = pe._replay_join(d, nothing, _add(cold, add))
    return nothing
end

# Whether the output's other fields hold a float that may carry a derivative: a replay
# target's `α`, unless it is a `Bool`.
@inline _asm_cold_float(::AbstractArray) = false
@inline _asm_cold_float(t::Base.RefValue) = _has_float(
    typeof(last(_polyester_ext()._replay_parts(t[]))))

# A scratch the tasks' augmented forwards write in place of the user's output, of the
# output's type, since `Duplicated` pairs it with the output's shadow. `similar` keeps the
# type of an `Array` only. A view of an `Array` gets the same indices into a new parent, one
# wide along each `Integer` index; any other array gets a zeroed copy.
@inline _asm_scratch(b::Array) = similar(b)
function _asm_scratch(b::SubArray{<:Any, <:Any, <:Array})
    a, I = parent(b), parentindices(b)
    length(I) == ndims(a) || return view(similar(a), I...)
    dims = ntuple(d -> I[d] isa Integer ? 1 : size(a, d), Val(ndims(a)))
    return view(similar(a, dims), map(i -> i isa Integer ? one(i) : i, I)...)
end
_asm_scratch(b::AbstractArray) = Enzyme.make_zero(b)
function _asm_scratch(t::Base.RefValue)
    pe = _polyester_ext()
    h1, _, cold = pe._replay_parts(t[])
    return Ref(pe._replay_join(_asm_scratch(h1), nothing, cold))
end

# The lanes whose reverse reads the parts: the output carries a cotangent there (`d_outs`),
# and the parts (`d_parts`) or the output's other fields (a target's `α`) a shadow.
function _asm_live(config, out, parts,
        d_outs = ntuple(w -> _asm_cotangent(out, w), Val(EnzymeRules.width(config))),
        d_parts = _lanes(parts, Val(EnzymeRules.width(config))))
    cold = _asm_cold_float(out.val)
    return [w for w in 1:EnzymeRules.width(config)
            if d_outs[w] !== nothing && (cold || d_parts[w] !== nothing)]
end

# The reverse of an assembly hook whose output is `out` and whose parts are `parts`, the
# rest of its arguments `rest` (indices and offsets, constant). `parts_tape` holds the parts
# from before the primal for a live call (`_asm_tape`).
function _asm_reverse!(config, slab::F, n::Int, len::Int, out, parts, parts_tape,
        rest::Tuple) where {F}
    W = Val(EnzymeRules.width(config))
    d_outs = ntuple(w -> _asm_cotangent(out, w), W)
    d_parts = _lanes(parts, W)
    live = _asm_live(config, out, parts, d_outs, d_parts)
    isempty(live) && return nothing
    scratch = _asm_scratch(out.val)
    pp = parts_tape === nothing ? parts.val : parts_tape
    cs = map(Const, rest)
    # Inactive parts in a live lane (only a target's `α` is shadowed) get a zeroed copy of
    # their own, which keeps every lane one type and is dropped after the join.
    task(w) = (_asm_output(scratch, d_outs[w], _shadow(out, w)),
        Duplicated(pp, _graph_copy(something(d_parts[w], pp), true)), cs...)
    function add!(j, w, args)
        for b in 1:n
            a = args[j, b]
            _asm_add_output!(_shadow(out, w), a[1])
            d_parts[w] === nothing || _accumulate!(d_parts[w], a[2].dval, parts.val)
        end
        return nothing
    end
    return _reverse_tasks!(config, slab, n, len, live, task, add!)
end

# The parts from before the primal whenever some lane is live, else `nothing`. Later code
# may overwrite the data they hold, and `overwritten` does not say so: the parts arrive
# behind a fresh `Ref`, whose entry stays false when a coefficient is written after the call.
@inline function _asm_tape(config, out, parts)
    parts isa Const && return nothing
    return isempty(_asm_live(config, out, parts)) ? nothing : _graph_copy(parts.val, false)
end

# The per-unit replays take an assembly target or an action target: the rules below serve
# both, and only the tape and the reverse differ (`_asm_*` here, `_act_*` in operators.jl).
# The slabs call `_replay_point!` on whatever target the `Ref` holds.
@inline _replay_tape(config, target::_AsmTarget, parts) = _asm_tape(config, target, parts)
@inline _replay_tape(config, target::_ActTarget, parts) = _act_tape(config, target, parts)
@inline function _replay_reverse!(config, slab, n, len, target::_AsmTarget, parts, tape, rest)
    return _asm_reverse!(config, slab, n, len, target, parts, tape, rest)
end
@inline function _replay_reverse!(config, slab, n, len, target::_ActTarget, parts, tape, rest)
    return _act_reverse!(config, slab, n, len, target, parts, tape, rest)
end

# --- The rules ----------------------------------------------------------------------- #
#
# Every hook's reverse returns no derivative for an argument: the output and the parts are
# shadowed, and the rest are indices and offsets.

function EnzymeRules.forward(config::FwdConfig, func::Const{_AsmBandReplay}, ::Type{RT},
        target::Union{_AsmTarget, _ActTarget}, parts::_AsmParts, ax::Annotation, bidx::Annotation,
        nbands::Annotation, rest::Annotation, lin_indices::Annotation,
        row_offset::Annotation, col_offset::Annotation) where {RT}
    _entered!(:_batch_bilinear_band_replay!)
    len = length(bidx.val)
    _asm_forward!(config, _asm_replay_bands!, len, len, target,
        parts, ax, bidx, nbands, rest, lin_indices, row_offset, col_offset)
    return nothing
end

function EnzymeRules.augmented_primal(config::RevConfig, func::Const{_AsmBandReplay},
        ::Type{RT}, target::Union{_AsmTarget, _ActTarget}, parts::_AsmParts, ax::Annotation, bidx::Annotation,
        nbands::Annotation, rest::Annotation, lin_indices::Annotation,
        row_offset::Annotation, col_offset::Annotation) where {RT}
    _entered!(:_batch_bilinear_band_replay!)
    tape = _replay_tape(config, target, parts)
    func.val(target.val, parts.val, ax.val, bidx.val, nbands.val, rest.val, lin_indices.val,
        row_offset.val, col_offset.val)
    return AugmentedReturn(nothing, nothing, tape)
end

function EnzymeRules.reverse(config::RevConfig, func::Const{_AsmBandReplay}, ::Type{RT},
        tape, target::Union{_AsmTarget, _ActTarget}, parts::_AsmParts, ax::Annotation, bidx::Annotation,
        nbands::Annotation, rest::Annotation, lin_indices::Annotation,
        row_offset::Annotation, col_offset::Annotation) where {RT}
    len = length(bidx.val)
    _replay_reverse!(config, _asm_replay_bands!, len, len, target,
        parts, tape, (ax.val, bidx.val, nbands.val, rest.val, lin_indices.val,
            row_offset.val, col_offset.val))
    return ntuple(_ -> nothing, Val(9))
end

function EnzymeRules.forward(config::FwdConfig, func::Const{_AsmColourReplay}, ::Type{RT},
        target::Union{_AsmTarget, _ActTarget}, parts::_AsmParts, idxs::Annotation, lin_indices::Annotation,
        row_offset::Annotation, col_offset::Annotation) where {RT}
    _entered!(:_batch_bilinear_colour_replay!)
    _asm_forward!(config, _asm_replay_points!, Threads.nthreads(),
        length(idxs.val), target, parts, idxs, lin_indices, row_offset, col_offset)
    return nothing
end

function EnzymeRules.augmented_primal(config::RevConfig, func::Const{_AsmColourReplay},
        ::Type{RT}, target::Union{_AsmTarget, _ActTarget}, parts::_AsmParts, idxs::Annotation,
        lin_indices::Annotation, row_offset::Annotation, col_offset::Annotation) where {RT}
    _entered!(:_batch_bilinear_colour_replay!)
    tape = _replay_tape(config, target, parts)
    func.val(target.val, parts.val, idxs.val, lin_indices.val, row_offset.val,
        col_offset.val)
    return AugmentedReturn(nothing, nothing, tape)
end

function EnzymeRules.reverse(config::RevConfig, func::Const{_AsmColourReplay}, ::Type{RT},
        tape, target::Union{_AsmTarget, _ActTarget}, parts::_AsmParts, idxs::Annotation,
        lin_indices::Annotation, row_offset::Annotation, col_offset::Annotation) where {RT}
    _replay_reverse!(config, _asm_replay_points!, Threads.nthreads(),
        length(idxs.val), target, parts, tape,
        (idxs.val, lin_indices.val, row_offset.val, col_offset.val))
    return ntuple(_ -> nothing, Val(6))
end

function EnzymeRules.forward(config::FwdConfig, func::Const{_AsmBandSweep}, ::Type{RT},
        b::Annotation{<:AbstractVector}, parts::_AsmParts, ax::Annotation,
        bidx::Annotation, nbands::Annotation, rest::Annotation, lin_indices::Annotation,
        offset::Annotation) where {RT}
    _entered!(:_batch_linear_band_sweep!)
    len = length(bidx.val)
    _asm_forward!(config, _asm_scatter_bands!, len, len, b, parts,
        ax, bidx, nbands, rest, lin_indices, offset)
    return nothing
end

function EnzymeRules.augmented_primal(config::RevConfig, func::Const{_AsmBandSweep},
        ::Type{RT}, b::Annotation{<:AbstractVector}, parts::_AsmParts, ax::Annotation,
        bidx::Annotation, nbands::Annotation, rest::Annotation, lin_indices::Annotation,
        offset::Annotation) where {RT}
    _entered!(:_batch_linear_band_sweep!)
    tape = _asm_tape(config, b, parts)
    func.val(b.val, parts.val, ax.val, bidx.val, nbands.val, rest.val, lin_indices.val,
        offset.val)
    return AugmentedReturn(nothing, nothing, tape)
end

function EnzymeRules.reverse(config::RevConfig, func::Const{_AsmBandSweep}, ::Type{RT},
        tape, b::Annotation{<:AbstractVector}, parts::_AsmParts, ax::Annotation,
        bidx::Annotation, nbands::Annotation, rest::Annotation, lin_indices::Annotation,
        offset::Annotation) where {RT}
    len = length(bidx.val)
    _asm_reverse!(config, _asm_scatter_bands!, len, len, b, parts,
        tape, (ax.val, bidx.val, nbands.val, rest.val, lin_indices.val, offset.val))
    return ntuple(_ -> nothing, Val(8))
end

function EnzymeRules.forward(config::FwdConfig, func::Const{_AsmColourSweep}, ::Type{RT},
        b::Annotation{<:AbstractVector}, parts::_AsmParts, idxs::Annotation,
        lin_indices::Annotation, offset::Annotation) where {RT}
    _entered!(:_batch_linear_colour_sweep!)
    _asm_forward!(config, _asm_scatter_points!, Threads.nthreads(),
        length(idxs.val), b, parts, idxs, lin_indices, offset)
    return nothing
end

function EnzymeRules.augmented_primal(config::RevConfig, func::Const{_AsmColourSweep},
        ::Type{RT}, b::Annotation{<:AbstractVector}, parts::_AsmParts, idxs::Annotation,
        lin_indices::Annotation, offset::Annotation) where {RT}
    _entered!(:_batch_linear_colour_sweep!)
    tape = _asm_tape(config, b, parts)
    func.val(b.val, parts.val, idxs.val, lin_indices.val, offset.val)
    return AugmentedReturn(nothing, nothing, tape)
end

function EnzymeRules.reverse(config::RevConfig, func::Const{_AsmColourSweep}, ::Type{RT},
        tape, b::Annotation{<:AbstractVector}, parts::_AsmParts, idxs::Annotation,
        lin_indices::Annotation, offset::Annotation) where {RT}
    _asm_reverse!(config, _asm_scatter_points!, Threads.nthreads(),
        length(idxs.val), b, parts, tape, (idxs.val, lin_indices.val, offset.val))
    return ntuple(_ -> nothing, Val(5))
end
