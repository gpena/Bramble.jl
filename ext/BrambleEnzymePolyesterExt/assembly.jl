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
# elements, so each rule runs the assembly drivers of ext/BrambleEnzymeExt/fixed_adjoints.jl
# (`Bramble._asm_forward`, `Bramble._asm_reverse`, which hold the mathematics) with the
# `@batch` runner `_batch_run_whole!` (sweeps.jl): one Enzyme derivative of a serial slab of
# the hook's loop per task. A band hook runs one task per band of its colour, as its primal
# does; a colour hook cuts its colour's points into `Threads.nthreads()` slabs, one `@batch`
# per colour as its primal. The drivers' output methods for a vector are in
# BrambleEnzymeExt; a replay or action target's, behind a `Ref`, are below.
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

function _asm_scatter_points!(b, parts::Base.RefValue, idxs, lin_indices, offset, r)
    sp, term, mesh_markers, α = parts[]
    for k in r
        Bramble._scatter_linear_point!(
            b, sp, term, @inbounds(idxs[k]), lin_indices, mesh_markers, offset, α)
    end
    return nothing
end

# The assembly drivers on the `@batch` runner (Bramble's stubs, BrambleEnzymeExt's
# methods). operators.jl calls the first two for the action hooks.
@inline function _asm_forward!(config, slab::F, n::Int, len::Int, args...) where {F}
    return Bramble._asm_forward(_batch_run_whole!, config, slab, n, len, args...)
end
@inline function _reverse_tasks!(config, slab::F, n::Int, len::Int, live, task::TK,
        add!::AD) where {F, TK, AD}
    return Bramble._asm_reverse_tasks(_batch_run_whole!, config, slab, n, len, live, task,
        add!)
end
@inline function _asm_reverse!(config, slab::F, n::Int, len::Int, out, parts, parts_tape,
        rest::Tuple) where {F}
    return Bramble._asm_reverse(_batch_run_whole!, config, slab, n, len, out, parts,
        parts_tape, rest)
end
const _asm_tape = Bramble._asm_tape
const _asm_scratch = Bramble._asm_scratch

# A replay or action target behind a `Ref` as the drivers' output: its storage is the
# target's `nzval` (or sink), and its other fields (a replay target's `α`) carry a shadow of
# their own.
@inline Bramble._asm_storage(t::Base.RefValue) = first(_polyester_ext()._replay_parts(t[]))

# A task's output argument: the scratch `out` as primal, seeded by the cotangent `d`. A
# target's shadow is rebuilt around `d` with its other fields' shadow zeroed for the task.
function Bramble._asm_output(out::Base.RefValue, d, dt::Base.RefValue)
    pe = _polyester_ext()
    _, _, cold = pe._replay_parts(dt[])
    return Duplicated(out, Ref(pe._replay_join(d, nothing, _graph_copy(cold, true))))
end

# Adds a task's target shadow (its `α`'s, say) into the caller's, around the cotangent.
function Bramble._asm_add_output!(dt::Base.RefValue, task::Duplicated{<:Base.RefValue})
    pe = _polyester_ext()
    d, _, cold = pe._replay_parts(dt[])
    _, _, add = pe._replay_parts(task.dval[])
    dt[] = pe._replay_join(d, nothing, _add(cold, add))
    return nothing
end

# Whether a target's other fields hold a float that may carry a derivative: its `α`, unless
# it is a `Bool`.
@inline Bramble._asm_cold_float(t::Base.RefValue) = _has_float(
    typeof(last(_polyester_ext()._replay_parts(t[]))))

function Bramble._asm_scratch(t::Base.RefValue)
    pe = _polyester_ext()
    h1, _, cold = pe._replay_parts(t[])
    return Ref(pe._replay_join(_asm_scratch(h1), nothing, cold))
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
    _asm_forward!(config, Bramble._asm_scatter_bands!, len, len, b, parts,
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
    _asm_reverse!(config, Bramble._asm_scatter_bands!, len, len, b, parts,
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
