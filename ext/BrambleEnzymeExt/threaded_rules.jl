# threaded_rules.jl: the forward and reverse rules of every `CpuThreaded` runner, with the
# `inactive` declarations beside them (see threaded.jl).

# --- The rules ----------------------------------------------------------------------------- #

const _BANDS = Val(:bands)

function EnzymeRules.forward(config::FwdConfig, func::Const{<:_StaticBands}, ::Type{RT},
        f::Annotation, nbands::Annotation, args::Vararg{Annotation, N}) where {RT, N}
    @with _ON_TEAM => _on_team(func.val) begin
        _entered!(nameof(func.val))
        _closure_forward(config, () -> func.val(f.val, nbands.val, _vals(args)...),
            _bands_task, nbands.val, _BANDS, (f, nbands, args...))
        return nothing
    end
end

function EnzymeRules.augmented_primal(config::RevConfig, func::Const{<:_StaticBands},
        ::Type{RT}, f::Annotation, nbands::Annotation, args::Vararg{Annotation, N}) where {
        RT, N}
    _entered!(nameof(func.val))
    prim() = func.val(f.val, nbands.val, _vals(args)...)
    return _closure_augmented(config, prim, _BANDS, (f, nbands, args...))
end

function EnzymeRules.reverse(config::RevConfig, func::Const{<:_StaticBands}, ::Type{RT}, tape,
        f::Annotation, nbands::Annotation, args::Vararg{Annotation, N}) where {RT, N}
    @with _ON_TEAM => _on_team(func.val) begin
        return _closure_reverse(config, _bands_task, nbands.val, _BANDS, (f, nbands, args...), tape)
    end
end

# `_run_bands!(::CpuThreaded, f, out, args...)`, the difference, average, accumulating,
# shift, ghost and multigrid band engines: a rule above `_static_or_serial`, so Enzyme never
# compiles that function's `try`/`catch` around these arguments (the ghost operators'
# `Active` `_FacetFix` tuples there fail LLVM's verifier, "PHI nodes not grouped at top of
# basic block"). One band per thread, `out` the written array: a fixed kernel takes the
# fixed route (`_fixed_route`), every other `f` the closure route, as `_static_bands!`
# does. An accumulating difference band, `_difference_band!` with a writer, is not fixed.
const _RunBands = typeof(Bramble._run_bands!)
const _RUN = Val(:run)

function EnzymeRules.forward(config::FwdConfig, func::Const{_RunBands}, ::Type{RT},
        policy::Annotation{<:_Threaded}, f::Annotation, args::Vararg{Annotation, N}) where {
        RT, N}
    @with _ON_TEAM => _on_team(policy.val) begin
        ins = (policy, f, args...)
        if _fixed_route(f, args)
            _entered!(:_run_bands_fixed)
            func.val(_vals(ins)...)
            _fixed_forward(config, f, Threads.nthreads(), args)
            return nothing
        end
        _entered!(:_run_bands!)
        _closure_forward(config, () -> func.val(_vals(ins)...), _run_bands_task,
            Threads.nthreads(), _RUN, ins)
        return nothing
    end
end

function EnzymeRules.augmented_primal(config::RevConfig, func::Const{_RunBands},
        ::Type{RT}, policy::Annotation{<:_Threaded}, f::Annotation,
        args::Vararg{Annotation, N}) where {RT, N}
    ins = (policy, f, args...)
    if _fixed_route(f, args)
        _entered!(:_run_bands_fixed)
        tape = _fixed_tape(config, f, args)
        func.val(_vals(ins)...)
        return AugmentedReturn(nothing, nothing, tape)
    end
    _entered!(:_run_bands!)
    return _closure_augmented(config, () -> func.val(_vals(ins)...), _RUN, ins)
end

function EnzymeRules.reverse(config::RevConfig, func::Const{_RunBands}, ::Type{RT}, tape,
        policy::Annotation{<:_Threaded}, f::Annotation, args::Vararg{Annotation, N}) where {
        RT, N}
    @with _ON_TEAM => _on_team(policy.val) begin
        if _fixed_route(f, args)
            _fixed_reverse(config, f, Threads.nthreads(), args, tape)
            return ntuple(_ -> nothing, Val(N + 2))
        end
        return _closure_reverse(config, _run_bands_task, Threads.nthreads(), _RUN,
            (policy, f, args...), tape)
    end
end

# `_static_for!(v, idxs, f)` and `_static_scatter_for!(mats, idxs, g)`: one slab of `idxs`
# per thread.
for (F, task, shape) in ((_StaticFor, _for_task, Val(:for)),
    (_StaticScatter, _scatter_task, Val(:scatter)))
    @eval begin
        function EnzymeRules.forward(config::FwdConfig, func::Const{<:$F}, ::Type{RT},
                v::Annotation, idxs::Annotation, f::Annotation) where {RT}
            @with _ON_TEAM => _on_team(func.val) begin
                _entered!(nameof(func.val))
                _closure_forward(config, () -> func.val(v.val, idxs.val, f.val), $task,
                    Threads.nthreads(), $shape, (v, idxs, f))
                return nothing
            end
        end

        function EnzymeRules.augmented_primal(config::RevConfig, func::Const{<:$F},
                ::Type{RT}, v::Annotation, idxs::Annotation, f::Annotation) where {RT}
            _entered!(nameof(func.val))
            return _closure_augmented(config, () -> func.val(v.val, idxs.val, f.val),
                $shape, (v, idxs, f))
        end

        function EnzymeRules.reverse(config::RevConfig, func::Const{<:$F}, ::Type{RT}, tape,
                v::Annotation, idxs::Annotation, f::Annotation) where {RT}
            @with _ON_TEAM => _on_team(func.val) begin
                return _closure_reverse(config, $task, Threads.nthreads(), $shape,
                    (v, idxs, f), tape)
            end
        end
    end
end

# `_partials(T)`, the buffer a team reduction sums into, looks it up in task-local storage, an
# `IdDict` read Enzyme cannot differentiate in forward mode (`jl_eqtable_get`). Both modes get
# the primal's buffer with a zeroed shadow for each lane, which the `_team_partials!` rule
# then fills. Differentiated in reverse, a warm lookup returns a buffer allocated outside the
# call, whose shadow is the buffer itself under runtime activity: the gradient was zero.
function _partials_shadow(config, T)
    p = Bramble._partials(T)
    W = EnzymeRules.width(config)
    shadows = ntuple(_ -> zero(p), Val(W))
    return (; val = p, dval = W == 1 ? only(shadows) : shadows)
end

function EnzymeRules.forward(config::FwdConfig, func::Const{typeof(Bramble._partials)},
        ::Type{RT}, T::Const) where {RT}
    return _kron_return(config, RT, _partials_shadow(config, T.val))
end

function EnzymeRules.augmented_primal(config::RevConfig,
        func::Const{typeof(Bramble._partials)}, ::Type{RT}, T::Const) where {RT}
    y = _partials_shadow(config, T.val)
    p = EnzymeRules.needs_primal(config) ? y.val : nothing
    s = EnzymeRules.needs_shadow(config) ? y.dval : nothing
    return AugmentedReturn(p, s, nothing)
end

function EnzymeRules.reverse(config::RevConfig, func::Const{typeof(Bramble._partials)},
        ::Type{RT}, tape, T::Const) where {RT}
    return (nothing,)
end

# `_static_partials!(partials, n, band, args...)`: `partials[k] = band(args..., k)`, one `k`
# per task.
const _PARTIALS = Val(:partials)

function EnzymeRules.forward(config::FwdConfig, func::Const{<:_StaticPartials}, ::Type{RT},
        partials::Annotation, n::Annotation, band::Annotation,
        args::Vararg{Annotation, N}) where {RT, N}
    @with _ON_TEAM => _on_team(func.val) begin
        _entered!(nameof(func.val))
        _closure_forward(config, () -> func.val(partials.val, n.val, band.val, _vals(args)...),
            _partials_task, n.val, _PARTIALS, (partials, n, band, args...))
        return nothing
    end
end

function EnzymeRules.augmented_primal(config::RevConfig, func::Const{<:_StaticPartials},
        ::Type{RT}, partials::Annotation, n::Annotation, band::Annotation,
        args::Vararg{Annotation, N}) where {RT, N}
    _entered!(nameof(func.val))
    return _closure_augmented(config,
        () -> func.val(partials.val, n.val, band.val, _vals(args)...), _PARTIALS,
        (partials, n, band, args...))
end

function EnzymeRules.reverse(config::RevConfig, func::Const{<:_StaticPartials}, ::Type{RT},
        tape, partials::Annotation, n::Annotation, band::Annotation,
        args::Vararg{Annotation, N}) where {RT, N}
    @with _ON_TEAM => _on_team(func.val) begin
        return _closure_reverse(config, _partials_task, n.val, _PARTIALS,
            (partials, n, band, args...), tape)
    end
end

# The bilinear and linear sweeps' runners: `point` holds the written storage and the term,
# and arrives behind a `Ref` (`_threaded_bands!`, src/assembly/bilinear_sweep.jl).
# `_threaded_bands_ref!` is the band runner's caller, ruled as the runner is, so Enzyme
# never compiles `_static_or_serial`'s `try` around the point: a facet weight's `Bool`
# mask spilled there with its padding stopped it with `EnzymeNoTypeError` (#1179).
const _POINT = Val(:point)

for (F, task, ntasks) in (
    (_StaticBandColour, _band_colour_task, :(length(ins[3].val))),
    (_ThreadedBandsRef, _band_colour_task, :(length(ins[3].val))),
    (_StaticColour, _colour_task, :(Threads.nthreads())),
    (_StaticCutBandColour, _cut_task, :(length(ins[3].val))))
    @eval begin
        function EnzymeRules.forward(config::FwdConfig, func::Const{<:$F}, ::Type{RT},
                point::Annotation, args::Vararg{Annotation, N}) where {RT, N}
            @with _ON_TEAM => _on_team(func.val) begin
                _entered!(nameof(func.val))
                ins = (point, args...)
                _closure_forward(config, () -> func.val(_vals(ins)...), $task, $ntasks, _POINT,
                    ins)
                return nothing
            end
        end

        function EnzymeRules.augmented_primal(config::RevConfig, func::Const{<:$F},
                ::Type{RT}, point::Annotation, args::Vararg{Annotation, N}) where {RT, N}
            _entered!(nameof(func.val))
            ins = (point, args...)
            return _closure_augmented(config, () -> func.val(_vals(ins)...), _POINT, ins)
        end

        function EnzymeRules.reverse(config::RevConfig, func::Const{<:$F}, ::Type{RT}, tape,
                point::Annotation, args::Vararg{Annotation, N}) where {RT, N}
            @with _ON_TEAM => _on_team(func.val) begin
                ins = (point, args...)
                return _closure_reverse(config, $task, $ntasks, _POINT, ins, tape)
            end
        end
    end
end

# `_kron_fused!(loc, y, K, x, cs, β)` under `CpuThreaded`, which returns `y`: its lines cut
# into one band per thread, each band `_kron_line_band!`.
const _KRON = Val(:kron)

# The return as `RT` asks for it, from `y`'s value and shadow (`y.val`, `y.dval`): a `Const`
# `y` has no shadow to return. `_partials`' forward rule uses it too.
function _kron_return(config, ::Type{RT}, y) where {RT}
    return _forward_result(config, RT, y.val, y isa Const ? nothing : y.dval)
end

function EnzymeRules.forward(config::FwdConfig, func::Const{_KronFused}, ::Type{RT},
        loc::Annotation, y::Annotation, K::_ThreadedKron, x::Annotation, cs::Annotation,
        β::Annotation) where {RT}
    @with _ON_TEAM => _on_team(K.val) begin
        _entered!(:_kron_fused!)
        ins = (loc, y, K, x, cs, β)
        _closure_forward(config, () -> func.val(_vals(ins)...), _kron_task, Threads.nthreads(),
            _KRON, ins)
        return _kron_return(config, RT, y)
    end
end

function EnzymeRules.augmented_primal(config::RevConfig, func::Const{_KronFused},
        ::Type{RT}, loc::Annotation, y::Annotation, K::_ThreadedKron, x::Annotation,
        cs::Annotation, β::Annotation) where {RT}
    _entered!(:_kron_fused!)
    ins = (loc, y, K, x, cs, β)
    tape = _closure_tape(config, () -> func.val(_vals(ins)...), _KRON, ins)
    p = EnzymeRules.needs_primal(config) ? y.val : nothing
    s = EnzymeRules.needs_shadow(config) ? y.dval : nothing
    return AugmentedReturn(p, s, tape)
end

function EnzymeRules.reverse(config::RevConfig, func::Const{_KronFused}, ::Type{RT}, tape,
        loc::Annotation, y::Annotation, K::_ThreadedKron, x::Annotation, cs::Annotation,
        β::Annotation) where {RT}
    @with _ON_TEAM => _on_team(K.val) begin
        return _closure_reverse(config, _kron_task, Threads.nthreads(), _KRON,
            (loc, y, K, x, cs, β), tape)
    end
end

const _MFRunBands = typeof(Bramble._mf_run_bands!)

# `_mf_run_bands!(::CpuThreaded, s, parts, form, nbands)`: the sink, the plan with its
# walk, and the form's parts `(Wu, Wv, ast)` each behind a `Ref`, as under `CpuPolyester`.
# The plan is structure built once, so the tasks read it as a constant `_mf_info`, and the
# form through `form`, whose shadow carries every coefficient's. The plan's build walks the
# form with untyped collectors that Enzyme cannot compile (a scalar in the AST crashed it,
# a segfault in its dead-code pass), so the build is inactive, as under `CpuPolyester`. An
# inactive plan must not hold the form: when it did, the compiler read the form's fields
# from the plan once the check that the plan's form `===` the product's had passed, Enzyme
# sent the rule's derivative for a scalar the AST holds by value to that constant copy, and
# the gradient was zero (gpena/Bramble.jl#1168). The plan keeps only the form's identity
# (`_MFFusedPlan`).
EnzymeRules.inactive(::typeof(Bramble._mf_plan), ::_Threaded, args...) = nothing
const _MFPARTS = Val(:mfparts)
const _MFSinkRef = Annotation{<:Base.RefValue{<:Bramble.ActionSink}}

function EnzymeRules.forward(config::FwdConfig, func::Const{_MFRunBands}, ::Type{RT},
        policy::Annotation{<:_Threaded}, s::_MFSinkRef, parts::Annotation{<:Base.RefValue},
        form::Annotation{<:Base.RefValue}, nbands::Annotation{Int}) where {RT}
    @with _ON_TEAM => _on_team(policy.val) begin
        _entered!(:_mf_run_bands!)
        ins = (policy, s, Const(_mf_info(parts.val)), form, nbands)
        _closure_forward(config, () -> func.val(policy.val, s.val, parts.val, form.val, nbands.val),
            _mf_parts_task, nbands.val, _MFPARTS, ins)
        return nothing
    end
end

function EnzymeRules.augmented_primal(config::RevConfig, func::Const{_MFRunBands},
        ::Type{RT}, policy::Annotation{<:_Threaded}, s::_MFSinkRef,
        parts::Annotation{<:Base.RefValue}, form::Annotation{<:Base.RefValue},
        nbands::Annotation{Int}) where {RT}
    _entered!(:_mf_run_bands!)
    ins = (policy, s, Const(_mf_info(parts.val)), form, nbands)
    return _closure_augmented(config,
        () -> func.val(policy.val, s.val, parts.val, form.val, nbands.val), _MFPARTS, ins)
end

function EnzymeRules.reverse(config::RevConfig, func::Const{_MFRunBands}, ::Type{RT}, tape,
        policy::Annotation{<:_Threaded}, s::_MFSinkRef, parts::Annotation{<:Base.RefValue},
        form::Annotation{<:Base.RefValue}, nbands::Annotation{Int}) where {RT}
    @with _ON_TEAM => _on_team(policy.val) begin
        ins = (policy, s, Const(_mf_info(parts.val)), form, nbands)
        return _closure_reverse(config, _mf_parts_task, nbands.val, _MFPARTS, ins, tape)
    end
end
