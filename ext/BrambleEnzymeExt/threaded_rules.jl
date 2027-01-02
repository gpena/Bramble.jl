# threaded_rules.jl: the forward and reverse rules of every `CpuThreaded` runner (see
# threaded.jl).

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

# `_run_bands!(::CpuThreadTeams, f, out, args...)`, the difference, average, accumulating,
# shift, ghost and multigrid band engines, ruled above the team's `_team_bands!`. One band
# per thread, `out` the written array: a fixed kernel takes the fixed route
# (`_fixed_route`), every other `f` the closure route, as `_static_bands!` does. An
# accumulating difference band, `_difference_band!` with a writer, is not fixed.
const _RunBands = typeof(Bramble._run_bands!)
const _RUN = Val(:run)

function EnzymeRules.forward(config::FwdConfig, func::Const{_RunBands}, ::Type{RT},
        policy::Annotation{CpuThreadTeams}, f::Annotation,
        args::Vararg{Annotation, N}) where {RT, N}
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
        ::Type{RT}, policy::Annotation{CpuThreadTeams}, f::Annotation,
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
        policy::Annotation{CpuThreadTeams}, f::Annotation,
        args::Vararg{Annotation, N}) where {RT, N}
    @with _ON_TEAM => _on_team(policy.val) begin
        if _fixed_route(f, args)
            _fixed_reverse(config, f, Threads.nthreads(), args, tape)
            return ntuple(_ -> nothing, Val(N + 2))
        end
        return _closure_reverse(config, _run_bands_task, Threads.nthreads(), _RUN,
            (policy, f, args...), tape)
    end
end

# `_static_for!(v, idxs, f)`: one slab of `idxs` per thread. A scatter sweep takes it with
# its destinations as one `_ScatterTo` for `v`.
const _FOR = Val(:for)

function EnzymeRules.forward(config::FwdConfig, func::Const{<:_StaticFor}, ::Type{RT},
        v::Annotation, idxs::Annotation, f::Annotation) where {RT}
    @with _ON_TEAM => _on_team(func.val) begin
        _entered!(nameof(func.val))
        _closure_forward(config, () -> func.val(v.val, idxs.val, f.val), _for_task,
            Threads.nthreads(), _FOR, (v, idxs, f))
        return nothing
    end
end

function EnzymeRules.augmented_primal(config::RevConfig, func::Const{<:_StaticFor},
        ::Type{RT}, v::Annotation, idxs::Annotation, f::Annotation) where {RT}
    _entered!(nameof(func.val))
    return _closure_augmented(config, () -> func.val(v.val, idxs.val, f.val), _FOR,
        (v, idxs, f))
end

function EnzymeRules.reverse(config::RevConfig, func::Const{<:_StaticFor}, ::Type{RT}, tape,
        v::Annotation, idxs::Annotation, f::Annotation) where {RT}
    @with _ON_TEAM => _on_team(func.val) begin
        return _closure_reverse(config, _for_task, Threads.nthreads(), _FOR,
            (v, idxs, f), tape)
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

# `_team_partials!(partials, n, band, args...)`: `partials[k] = band(args..., k)`, one `k`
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

# The team's inner products `_team_dot` and `_team_dot_masked` and its compressed-row
# product `_team_csr_spmv!` (src/space/dot_kernels.jl, src/problems/semidiscrete_rhs.jl),
# the work of `_dot(::CpuThreadTeams, ...)`, `_dot_masked` and `_csr_spmv!`. Each has the
# arguments of its `CpuPolyester` counterpart (`_batch_dot`, `_batch_dot_masked`,
# `_batch_csr_spmv!`), so their fixed adjoints (`_forward_dot`, `_forward_csr` and the rest,
# fixed_adjoints.jl) serve with a runner on the team's `_team_chunks!`, and none of the
# closure route's tape of every argument, zeroed shadow copies and thunk is built.
#
# The runner is the contract of src/utils/adjoint_kernels.jl: `f(args..., i)` for each
# `i in 1:n`, one team chunk apiece, in order on the caller where the team is held.
@inline function _team_run!(f::F, n::Int, args::Vararg{Any, N}) where {F, N}
    Bramble._late(Bramble._team_chunks!, i -> (f(args..., i); nothing), n)
    return nothing
end

const _TeamDot = typeof(Bramble._team_dot)
const _TeamDotMasked = typeof(Bramble._team_dot_masked)
const _TeamCsr = typeof(Bramble._team_csr_spmv!)

function EnzymeRules.forward(config::FwdConfig, func::Const{_TeamDot}, ::Type{RT},
        u::Annotation{<:AbstractVector}, w::Annotation{<:Bramble.SeparableWeights},
        v::Annotation{<:AbstractVector}) where {RT}
    return Bramble._forward_dot(_team_run!, config, RT, :_team_dot, func, u, w, v, nothing)
end

function EnzymeRules.augmented_primal(config::RevConfig, func::Const{_TeamDot}, ::Type,
        u::Annotation{<:AbstractVector}, w::Annotation{<:Bramble.SeparableWeights},
        v::Annotation{<:AbstractVector})
    return Bramble._augmented_dot(_team_run!, config, :_team_dot, func, u, w, v, nothing)
end

function EnzymeRules.reverse(config::RevConfig, func::Const{_TeamDot}, dret, tape,
        u::Annotation{<:AbstractVector}, w::Annotation{<:Bramble.SeparableWeights},
        v::Annotation{<:AbstractVector})
    Bramble._reverse_dot(_team_run!, config, dret, tape, u, w, v, nothing)
    return (nothing, nothing, nothing)
end

function EnzymeRules.forward(config::FwdConfig, func::Const{_TeamDotMasked}, ::Type{RT},
        u::Annotation{<:AbstractVector}, w::Annotation{<:Bramble.SeparableWeights},
        v::Annotation{<:AbstractVector}, mask::Annotation) where {RT}
    return Bramble._forward_dot(_team_run!, config, RT, :_team_dot_masked, func, u, w, v, mask)
end

function EnzymeRules.augmented_primal(config::RevConfig, func::Const{_TeamDotMasked}, ::Type,
        u::Annotation{<:AbstractVector}, w::Annotation{<:Bramble.SeparableWeights},
        v::Annotation{<:AbstractVector}, mask::Annotation)
    return Bramble._augmented_dot(_team_run!, config, :_team_dot_masked, func, u, w, v, mask)
end

function EnzymeRules.reverse(config::RevConfig, func::Const{_TeamDotMasked}, dret, tape,
        u::Annotation{<:AbstractVector}, w::Annotation{<:Bramble.SeparableWeights},
        v::Annotation{<:AbstractVector}, mask::Annotation)
    Bramble._reverse_dot(_team_run!, config, dret, tape, u, w, v, mask)
    return (nothing, nothing, nothing, nothing)
end

function EnzymeRules.forward(config::FwdConfig, func::Const{_TeamCsr}, ::Type{RT},
        du::Annotation{<:AbstractVector}, rowptr::Annotation, colval::Annotation,
        perm::Annotation, nzval::Annotation, u::Annotation) where {RT}
    return Bramble._forward_csr(_team_run!, config, :_team_csr_spmv!, func, du, rowptr,
        colval, perm, nzval, u)
end

function EnzymeRules.augmented_primal(config::RevConfig, func::Const{_TeamCsr},
        ::Type{RT}, du::Annotation{<:AbstractVector}, rowptr::Annotation,
        colval::Annotation, perm::Annotation, nzval::Annotation,
        u::Annotation) where {RT}
    return Bramble._augmented_csr(_team_run!, config, :_team_csr_spmv!, func, du, rowptr,
        colval, perm, nzval, u)
end

function EnzymeRules.reverse(config::RevConfig, func::Const{_TeamCsr}, ::Type{RT}, tape,
        du::Annotation{<:AbstractVector}, rowptr::Annotation, colval::Annotation,
        perm::Annotation, nzval::Annotation, u::Annotation) where {RT}
    Bramble._reverse_csr(_team_run!, config, tape, du, rowptr, colval, perm, nzval, u)
    return ntuple(_ -> nothing, Val(6))
end

# The bilinear and linear sweeps' runners. `point` holds the written storage and the term,
# and arrives behind a `Ref` (`_threaded_bands!`, src/assembly/bilinear_sweep.jl).
# `_threaded_bands_ref!` is the band runner's caller, ruled as the runner is, so Enzyme
# never compiles `_static_or_serial`'s `try` around the point. A facet weight's `Bool`
# mask spilled there with its padding stopped it with `EnzymeNoTypeError`.
# #1179 upstream: EnzymeAD/Enzyme.jl#4192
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

# `_sweep_coloured!(::CpuThreaded, point, grid_inds, strides)`, the walk of an assembly sweep
# above the runners, in forward mode only (gpena/Bramble.jl#1507). Below it are a band
# branch, a branch for each of two kinds of point colour, and the serial pair of the colour
# runner. A form runs one of them, but Enzyme's forward derivative compiled them all, twice
# the time and memory of the walk ruled whole. The rule walks the colours itself and gives
# every one to `_asm_forward` as a list of `_PointBox`es, so one thunk serves the form. A
# band is one box, and a point colour is cut along its longest axis into a box per thread.
# Each launch counts under the runner whose loop it stands for. The reverse keeps the
# runners' rules above. The point arrives behind a `Ref`: by value it fails Enzyme's calling
# convention for some forms (a constant-scaled summand, enzyme_forward_assembly.jl).
# `_WalkPoint` names the points it takes. A `_BatchedAction` target is not among them: its walk
# has a leaf's policy, but `_sweep_bands!` and `_sweep_points!` hand it to the runners of its
# operator's own policy (src/assembly/matrix_free.jl), whose rules then apply.
const _PointBox{D} = CartesianIndices{D, NTuple{D, StepRange{Int, Int}}}
const _WalkPoint = Union{Bramble._LinearPoint,
    Bramble._BilinearPoint{<:Union{Bramble._ReplayTarget, Bramble._ActionTarget}}}
@inline function _point_box(rs::NTuple{D, AbstractRange{Int}}) where {D}
    return CartesianIndices(map(r -> StepRange{Int, Int}(first(r), step(r), last(r)), rs))
end

function _colour_boxes(idxs::CartesianIndices{D}, n::Int) where {D}
    rs = idxs.indices
    d = argmax(map(length, rs))
    cut = b -> rs[d][_band_range(Base.OneTo(length(rs[d])), n, b)]
    return _PointBox{D}[_point_box(ntuple(e -> e == d ? cut(b) : rs[e], Val(D))) for b in 1:n]
end

# The slab `_asm_forward` differentiates: the point at every index of the boxes `r`.
function _asm_boxes!(point::Base.RefValue, boxes, r)
    for k in r
        rs = @inbounds(boxes[k]).indices
        _band_slab!(point[], last(rs), Base.front(rs))
    end
    return nothing
end

function EnzymeRules.forward(config::FwdConfig, func::Const{typeof(Bramble._sweep_coloured!)},
        ::Type{RT}, policy::Annotation{CpuThreaded},
        point::Annotation{<:Base.RefValue{<:_WalkPoint}}, grid_inds::Annotation,
        strides::Annotation) where {RT}
    _entered!(:_sweep_coloured!)
    inds, s = grid_inds.val, strides.val
    if !any(w -> _lane_live(_POINT, (point,), w), 1:EnzymeRules.width(config))
        func.val(policy.val, point.val, inds, s)
        return nothing
    end
    function launch(hook, boxes)
        _entered!(hook)
        n = length(boxes)
        Bramble._asm_forward(_task_run!, config, _asm_boxes!, n, n, point, Const(boxes))
        return nothing
    end
    rest, ax = Base.front(inds.indices), last(inds.indices)
    nbands = Bramble._band_count(length(ax), last(s), Threads.nthreads())
    if nbands != 0
        step = prod(s) == 1 ? 1 : 2
        for start in 1:step
            launch(:_threaded_bands_ref!,
                [_point_box((rest..., _band_range(ax, nbands, b))) for b in start:step:nbands])
        end
        return nothing
    end
    for c in CartesianIndices(s)
        launch(:_static_colour!,
            _colour_boxes(Bramble._colour_subgrid(inds, c, s), Threads.nthreads()))
    end
    return nothing
end

# `_kron_fused!(loc, y, K, x, cs, β)` under `CpuThreaded`, which returns `y`: its lines cut
# into one band per thread, each band `_kron_line_band!`. `K` arrives behind a `Ref`
# (`_kron_ruled`, src/assembly/kronecker_apply.jl): by value it is a mixed argument, which
# fails Enzyme's batch reverse of a rule before the rule runs. `CpuThreadTeams` takes the
# fixed rule below, whose `_TeamKron` is the more specific method.
const _KRON = Val(:kron)

@inline function _kron_ref_task(n::Int, b::Int, loc, y, K::Base.RefValue, x, cs::Tuple, β)
    _kron_task(n, b, loc, y, K[], x, cs, β)
    return nothing
end

# The return as `RT` asks for it, from the destination `y` or, for `_partials`' forward rule,
# from the value and shadow that rule built.
_kron_return(config, ::Type{RT}, y::Annotation) where {RT} = _forward_destination(config, RT, y)
function _kron_return(config, ::Type{RT}, y::NamedTuple) where {RT}
    return _forward_result(config, RT, y.val, y.dval)
end

function EnzymeRules.forward(config::FwdConfig, func::Const{_KronFused}, ::Type{RT},
        loc::Annotation, y::Annotation, K::_ThreadedKron, x::Annotation, cs::Annotation,
        β::Annotation) where {RT}
    @with _ON_TEAM => _on_team(K.val[]) begin
        _entered!(:_kron_fused!)
        ins = (loc, y, K, x, cs, β)
        _closure_forward(config, () -> func.val(_vals(ins)...), _kron_ref_task,
            Threads.nthreads(), _KRON, ins)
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
    return AugmentedReturn(p, _destination_shadow(config, y), tape)
end

function EnzymeRules.reverse(config::RevConfig, func::Const{_KronFused}, ::Type{RT}, tape,
        loc::Annotation, y::Annotation, K::_ThreadedKron, x::Annotation, cs::Annotation,
        β::Annotation) where {RT}
    @with _ON_TEAM => _on_team(K.val[]) begin
        return _closure_reverse(config, _kron_ref_task, Threads.nthreads(), _KRON,
            (loc, y, K, x, cs, β), tape)
    end
end

# `_kron_fused!` under `CpuThreadTeams`: the fixed Kronecker drivers (`_forward_kron` and
# the rest, fixed_adjoints.jl) with the team's runner, `_team_run!`, and the team's line
# product, `_TeamKronLines`, so none of the closure route's tape and shadow copies is built.
# `K` arrives behind a `Ref`, as under `CpuThreaded`, and its terms are the drivers'
# `terms`; a shadow of `K` (an operator built inside the differentiated function) carries
# the factors' shadows.
const _TeamKron = Annotation{
    <:Base.RefValue{<:KroneckerLinearOperator{<:Any, <:Any, <:Tuple, CpuThreadTeams}}}

# The team's line product `y = β y + Σₜ cs[t] Kₜ x` on the terms `t`: the bands of
# `_kron_fused!`'s team method.
struct _TeamKronLines{P}
    policy::P
end
@inline function (k::_TeamKronLines)(y, t, cs, x, β, ss, lines, m)
    Bramble._kron_line_kinds(t) do terms
        Bramble._run_bands!(k.policy, Bramble._kron_line_band!, y, terms, cs, x, β, ss, lines,
            m)
    end
    return nothing
end

# The line geometry `_kron_fused!` reads off the operator: the strides of axes `2:D`, the
# lines and the length of one.
@inline function _kron_geometry(K::KroneckerLinearOperator)
    dims = K.dims
    ss = Base.front(cumprod(dims))::Tuple{Vararg{Int}}
    return (ss, CartesianIndices(Base.tail(dims)), dims[1])
end

function EnzymeRules.forward(config::FwdConfig, func::Const{_KronFused}, ::Type{RT},
        loc::Annotation, y::Annotation, K::_TeamKron, x::Annotation, cs::Annotation,
        β::Annotation) where {RT}
    k = K.val[]
    Bramble._forward_kron(_team_run!, _TeamKronLines(k.policy), config, :_team_kron_lines,
        y, K, cs, x, β, _kron_geometry(k)...)
    return _kron_return(config, RT, y)
end

function EnzymeRules.augmented_primal(config::RevConfig, func::Const{_KronFused},
        ::Type{RT}, loc::Annotation, y::Annotation, K::_TeamKron, x::Annotation,
        cs::Annotation, β::Annotation) where {RT}
    k = K.val[]
    # `overwritten` counts `func` first: `x` is entry 5.
    tape = Bramble._augmented_kron(_team_run!, _TeamKronLines(k.policy), config,
        :_team_kron_lines, y, K, cs, x, β, _kron_geometry(k)..., 5)
    p = EnzymeRules.needs_primal(config) ? y.val : nothing
    return AugmentedReturn(p, _destination_shadow(config, y), tape)
end

function EnzymeRules.reverse(config::RevConfig, func::Const{_KronFused}, ::Type{RT}, tape,
        loc::Annotation, y::Annotation, K::_TeamKron, x::Annotation, cs::Annotation,
        β::Annotation) where {RT}
    k = K.val[]
    d_cs, d_β = Bramble._reverse_kron(_team_run!, _TeamKronLines(k.policy), config, tape, y,
        K, cs, x, β, _kron_geometry(k)...)
    return (nothing, nothing, nothing, nothing, d_cs, d_β)
end

# The team's fill and scatter sweeps: `_team_for!(v, idxs, f)` (`v[i] = f(i)` for `i in idxs`,
# `v` an array or a `_ScatterTo`, `f` the closure behind a `Ref`) and `_team_bands!` over a
# `_FillBlock`, which is what `_sweep_for!` on a `CartesianIndices` runs. Both take the fixed
# sweep drivers (`_forward_sweep` and the rest, fixed_adjoints.jl) that `CpuPolyester`'s
# `_batch_for!`, `_batch_axis_for!` and `_batch_scatter_for!` take, with the runner
# `_team_run!`: each slab differentiates a scalar dot, in place of the closure route's store
# loop in a task body. They sit apart from `_StaticFor`'s and `_StaticBands`' closure rules,
# of which they are the more specific methods; the closure route keeps `CpuThreaded`, and a
# `_FillBlock` that holds a closure mixing arrays and plain numbers by value (a
# `MixedDuplicated`), which these rules do not take.
const _TeamFor = typeof(Bramble._team_for!)
const _TeamBands = typeof(Bramble._team_bands!)
const _TeamFillBlock = Union{
    Const{<:Bramble._FillBlock{<:Any, <:Bramble._LastAxisChunks}},
    Duplicated{<:Bramble._FillBlock{<:Any, <:Bramble._LastAxisChunks}},
    BatchDuplicated{<:Bramble._FillBlock{<:Any, <:Bramble._LastAxisChunks}}}
const _TeamDest = Annotation{<:Union{AbstractArray, Bramble._ScatterTo}}

# `g` applied to the value of `x` and to each shadow, as an annotation of the same kind.
@inline _part(g::G, x::Const) where {G} = Const(g(x.val))
@inline _part(g::G, x::Duplicated) where {G} = Duplicated(g(x.val), g(x.dval))
@inline function _part(g::G, x::BatchDuplicated) where {G}
    return BatchDuplicated(g(x.val), map(g, x.dval))
end

# The kernels of a destination and the destination as the drivers take it: a scatter's
# `_ScatterTo` is its tuple of arrays.
@inline _sweep_dest(v::Annotation{<:AbstractArray}) = (Bramble._FOR_OPS, v)
@inline function _sweep_dest(v::Annotation{<:Bramble._ScatterTo})
    return (Bramble._SCATTER_OPS, _part(s -> s.mats, v))
end

# The indices a `_FillBlock` covers, whole.
@inline _fill_indices(k::Bramble._FillBlock) = CartesianIndices((k.blocks.rest..., k.blocks.ax))

function EnzymeRules.forward(config::FwdConfig, func::Const{_TeamFor}, ::Type{RT},
        v::_TeamDest, idxs::Annotation, f::Annotation) where {RT}
    ops, d = _sweep_dest(v)
    return Bramble._forward_sweep(_team_run!, config, :_team_for_slabs, ops,
        () -> func.val(v.val, idxs.val, f.val), d, idxs, f)
end

function EnzymeRules.augmented_primal(config::RevConfig, func::Const{_TeamFor}, ::Type{RT},
        v::_TeamDest, idxs::Annotation, f::Annotation) where {RT}
    ops, d = _sweep_dest(v)
    return Bramble._augmented_sweep(_team_run!, config, :_team_for_slabs, ops,
        () -> func.val(v.val, idxs.val, f.val), d, idxs, f)
end

function EnzymeRules.reverse(config::RevConfig, func::Const{_TeamFor}, ::Type{RT}, tape,
        v::_TeamDest, idxs::Annotation, f::Annotation) where {RT}
    ops, d = _sweep_dest(v)
    Bramble._reverse_sweep(_team_run!, config, ops, tape, d, idxs, f)
    return (nothing, nothing, nothing)
end

# `_team_bands!` over a `_FillBlock`: the block's destination and closure are the drivers' `v`
# and `f`, the closure behind a `Ref` as `_team_for!` takes it, and the indices are the ones
# its blocks cover whole.
@inline function _fill_sweep(fb::_TeamFillBlock)
    ops, d = _sweep_dest(_part(k -> k.v, fb))
    return ops, d, Const(_fill_indices(fb.val)), _part(k -> Ref(k.f), fb)
end

function EnzymeRules.forward(config::FwdConfig, func::Const{_TeamBands}, ::Type{RT},
        fb::_TeamFillBlock, nbands::Annotation) where {RT}
    ops, d, idxs, f = _fill_sweep(fb)
    return Bramble._forward_sweep(_team_run!, config, :_team_fill_blocks, ops,
        () -> func.val(fb.val, nbands.val), d, idxs, f)
end

function EnzymeRules.augmented_primal(config::RevConfig, func::Const{_TeamBands}, ::Type{RT},
        fb::_TeamFillBlock, nbands::Annotation) where {RT}
    ops, d, idxs, f = _fill_sweep(fb)
    return Bramble._augmented_sweep(_team_run!, config, :_team_fill_blocks, ops,
        () -> func.val(fb.val, nbands.val), d, idxs, f)
end

function EnzymeRules.reverse(config::RevConfig, func::Const{_TeamBands}, ::Type{RT}, tape,
        fb::_TeamFillBlock, nbands::Annotation) where {RT}
    ops, d, idxs, f = _fill_sweep(fb)
    Bramble._reverse_sweep(_team_run!, config, ops, tape, d, idxs, f)
    return (nothing, nothing)
end

# The team's linear band sweep: `_team_band_colour!(Ref(point), ax, bidx, nbands, rest)` with a
# `_LinearPoint`, the band runner `_sweep_bands!` reaches for a right-hand side. Its reverse
# takes the assembly drivers (`_asm_tape`, `_asm_reverse`, fixed_adjoints.jl) that
# `CpuPolyester`'s `_batch_linear_band_sweep!` takes, on the same slab (`_asm_scatter_bands!`),
# with the runner `_team_run!`, in place of the closure route's tape of every argument and
# its shadow copies. It runs one task per thread, each over a slab of the colour's bands, not
# one per band as `CpuPolyester` does, since each task copies the parts' shadow once (886 KB
# a gradient against 982 KB in `_batch_linear_band_sweep!`'s case at 2 threads). The point
# is split into the hook's arguments, `b` and the parts `(sp, term, mesh_markers, α)` behind
# a fresh `Ref`. That `Ref`'s shadow is not the point's, so after the reverse each lane's
# point shadow takes the parts' shadow back. The arrays are shared and hold their cotangents
# already, but a float the parts hold by value (`α`, a scalar in the term) is rebuilt. The
# bilinear point keeps the closure rule.
const _TeamBandColour = typeof(Bramble._team_band_colour!)
const _TeamLinearPoint = Union{
    Const{<:Base.RefValue{<:Bramble._LinearPoint}},
    Duplicated{<:Base.RefValue{<:Bramble._LinearPoint}},
    BatchDuplicated{<:Base.RefValue{<:Bramble._LinearPoint}}}

@inline _point_parts(r::Base.RefValue) = (p = r[]; Ref((p.sp, p.term, p.mesh_markers, p.α)))

# `b` and the parts as the drivers take them, each lane's shadows from the point's. A lane
# whose point shadow is the point itself (inactive under runtime activity) gets the primal
# `Ref` of the parts, so the drivers see that lane inactive.
function _linear_args(point::_TeamLinearPoint)
    b = _part(r -> r[].b, point)
    pv = _point_parts(point.val)
    sh(d) = d === point.val ? pv : _point_parts(d)
    parts = point isa Const ? Const(pv) :
            point isa Duplicated ? Duplicated(pv, sh(point.dval)) :
            BatchDuplicated(pv, map(sh, point.dval))
    return b, parts
end

# Each live lane's point shadow rebuilt around its parts' shadow, `parts` as `_linear_args`
# made them.
function _linear_back!(point::_TeamLinearPoint, parts, ::Val{W}) where {W}
    for w in 1:W
        d = _shadow(point, w)
        dp = _shadow(parts, w)
        (d === nothing || dp === nothing) && continue
        p = d[]
        sp, term, mesh_markers, α = dp[]
        d[] = Bramble._LinearPoint(p.b, sp, term, p.lin_indices, mesh_markers, p.offset, α)
    end
    return nothing
end

# The plain arguments of the slab after `b` and the parts.
@inline function _linear_rest(point, ax, bidx, nbands, rest)
    p = point.val[]
    return (ax.val, bidx.val, nbands.val, rest.val, p.lin_indices, p.offset)
end

# Forward keeps the closure route's task body (`_band_colour_task`), which writes no tape and
# allocated less than the drivers' forward: 217,456 B a gradient against `CpuPolyester`'s
# 218,208, where the drivers took 218,752 (`_batch_linear_band_sweep!`'s case, 2 threads).
function EnzymeRules.forward(config::FwdConfig, func::Const{_TeamBandColour}, ::Type{RT},
        point::_TeamLinearPoint, ax::Annotation, bidx::Annotation, nbands::Annotation,
        rest::Annotation) where {RT}
    @with _ON_TEAM => true begin
        _entered!(:_team_linear_bands)
        ins = (point, ax, bidx, nbands, rest)
        _closure_forward(config, () -> func.val(_vals(ins)...), _band_colour_task,
            length(bidx.val), _POINT, ins)
        return nothing
    end
end

function EnzymeRules.augmented_primal(config::RevConfig, func::Const{_TeamBandColour},
        ::Type{RT}, point::_TeamLinearPoint, ax::Annotation, bidx::Annotation,
        nbands::Annotation, rest::Annotation) where {RT}
    _entered!(:_team_linear_bands)
    b, parts = _linear_args(point)
    tape = Bramble._asm_tape(config, b, parts)
    func.val(point.val, ax.val, bidx.val, nbands.val, rest.val)
    return AugmentedReturn(nothing, nothing, tape)
end

function EnzymeRules.reverse(config::RevConfig, func::Const{_TeamBandColour}, ::Type{RT}, tape,
        point::_TeamLinearPoint, ax::Annotation, bidx::Annotation, nbands::Annotation,
        rest::Annotation) where {RT}
    b, parts = _linear_args(point)
    len = length(bidx.val)
    n = max(1, min(len, Threads.nthreads()))
    Bramble._asm_reverse(_team_run!, config, Bramble._asm_scatter_bands!, n, len, b, parts,
        tape, _linear_rest(point, ax, bidx, nbands, rest))
    _linear_back!(point, parts, Val(EnzymeRules.width(config)))
    return ntuple(_ -> nothing, Val(5))
end

const _MFRunBands = typeof(Bramble._mf_run_bands!)

# `_mf_run_bands!(::CpuThreaded, s, parts, form, nbands)`: the sink, the plan with its
# walk, and the form's parts `(Wu, Wv, ast)` each behind a `Ref`, as under `CpuPolyester`.
# The plan is structure built once (its build is inactive, at `_mf_plan`), so the tasks
# read it as a constant `_mf_info`, and the form through `form`, whose shadow carries every
# coefficient's.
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

# --- Action targets ------------------------------------------------------------------- #
#
# `y += α A x` with the sink behind a `Ref`: `ȳ` is only read, and the tasks share it. Each
# task replays its items into a scratch `y` and pulls `ȳ` back into its own zeroed copies of
# `x̄` and of the parts' shadow (the coefficient elements), which the host adds into the
# caller's after the join. The tape is `x` and the parts, once a call. These are the methods
# of `_asm_tape` and `_asm_reverse` for a sink: the team's band rule below takes them with
# its own launcher, and `BrambleEnzymePolyesterExt`'s products with `@batch`'s.
const _ActRef = Annotation{<:Base.RefValue{<:Bramble._ActionTarget}}

# A sink as the two arrays a task gets its own of and the rest, and back around them.
@inline _act_parts(s::Bramble.ActionSink) = s.y, s.x, (s.α, s.mask, s.geom)
@inline function _act_parts(s::Bramble._PairActionSink)
    return s.y, s.x, (s.α1, s.α2, s.mask, s.dr, s.dc, s.half, s.geom)
end
@inline _act_join(::Bramble.ActionSink, y, x, cold) = Bramble.ActionSink(y, x, cold...)
@inline _act_join(::Bramble._PairActionSink, y, x, cold) = Bramble._PairActionSink(y, x, cold...)

# Whether some lane carries a cotangent for `y`.
function _act_live(target, W::Val)
    y = first(_act_parts(target.val[]))
    return any(d -> d !== nothing && first(_act_parts(d[])) !== y, _lanes(target, W))
end

# The parts the slab reads and `x`, whenever a lane is live. `overwritten` does not see
# writes made through the target's or the parts' `Ref`, so neither is trusted.
function Bramble._asm_tape(config, target::_ActRef, parts)
    live = _act_live(target, Val(EnzymeRules.width(config)))
    parts_tape = live && !(parts isa Const) ? _graph_copy(parts.val, false) : nothing
    x_tape = live ? copy(_act_parts(target.val[])[2]) : nothing
    return (parts_tape, x_tape)
end

# `slab` the serial walk of items `r`, `n` tasks over `len` items, `parts` the shadowed parts
# it reads, `rest` its constant arguments. `launch!` runs the tasks, `_asm_reverse_tasks` on
# its runner, and `add_input!(dx, copies)` adds the tasks' `x̄`. Each task's parts shadow adds
# into the caller's `Ref` itself, so a float the parts hold by value (a scalar in the AST)
# reaches the caller's shadow too.
function Bramble._asm_reverse(launch!::L, config, slab::F, n::Int, len::Int, target::_ActRef,
        parts, tape, rest::Tuple, add_input!::AI = _act_add_input!) where {L, F, AI}
    W = EnzymeRules.width(config)
    sink = target.val[]
    y, x, cold = _act_parts(sink)
    live = [w for w in 1:W
            if (dt = _shadow(target, w)) !== nothing && first(_act_parts(dt[])) !== y]
    isempty(live) && return nothing
    parts_tape, x_tape = tape
    xp = x_tape
    p0 = parts.val
    pp = something(parts_tape, p0)
    scratch = Ref(_act_join(sink, Bramble._asm_scratch(y), xp, cold))
    d_parts = _lanes(parts, Val(W))
    cs = map(Const, rest)
    function task(w)
        dy, _, dcold = _act_parts(_shadow(target, w)[])
        dt = Ref(_act_join(sink, dy, zero(xp), _graph_copy(dcold, true)))
        return (Duplicated(scratch, dt),
            Duplicated(pp, _graph_copy(something(d_parts[w], pp), true)), cs...)
    end
    function add!(j, w, args)
        dt = _shadow(target, w)
        dy, dx, dcold = _act_parts(dt[])
        sinks = [args[j, b][1].dval[] for b in 1:n]
        dx === x || add_input!(dx, [_act_parts(s)[2] for s in sinks])
        for s in sinks
            c = _act_parts(s)[3]
            Bramble._accumulate!(dcold, c, cold)
            dcold = _add(dcold, c)
        end
        dt[] = _act_join(sink, dy, dx, dcold)
        d_parts[w] === nothing ||
            foreach(b -> Bramble._accumulate!(d_parts[w], args[j, b][2].dval, p0), 1:n)
        return nothing
    end
    return launch!(config, slab, n, len, live, task, add!)
end

@inline function _team_reverse_tasks!(config, slab::F, n::Int, len::Int, live, task::TK,
        add!::AD) where {F, TK, AD}
    return Bramble._asm_reverse_tasks(_team_run!, config, slab, n, len, live, task, add!)
end

function _act_add_input!(dx, copies)
    foreach(c -> dx .+= c, copies)
    return nothing
end

# The team's matrix-free bands in reverse, on the action target's tape and reverse, as
# `CpuPolyester`'s are: the closure route's tape of every argument and its shadow copies
# allocated more (gpena/Bramble.jl#1613). Forward keeps the closure rule above.
function EnzymeRules.augmented_primal(config::RevConfig, func::Const{_MFRunBands},
        ::Type{RT}, policy::Annotation{CpuThreadTeams}, s::_MFSinkRef,
        parts::Annotation{<:Base.RefValue}, form::Annotation{<:Base.RefValue},
        nbands::Annotation{Int}) where {RT}
    _entered!(:_mf_run_bands!)
    tape = Bramble._asm_tape(config, s, form)
    func.val(policy.val, s.val, parts.val, form.val, nbands.val)
    return AugmentedReturn(nothing, nothing, tape)
end

function EnzymeRules.reverse(config::RevConfig, func::Const{_MFRunBands}, ::Type{RT}, tape,
        policy::Annotation{CpuThreadTeams}, s::_MFSinkRef,
        parts::Annotation{<:Base.RefValue}, form::Annotation{<:Base.RefValue},
        nbands::Annotation{Int}) where {RT}
    n = nbands.val
    Bramble._asm_reverse(_team_reverse_tasks!, config, _mf_bands_slab!, n, n, s, form, tape,
        (_mf_info(parts.val), n))
    return ntuple(_ -> nothing, Val(5))
end
