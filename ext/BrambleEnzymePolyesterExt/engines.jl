# engines.jl: Enzyme rules for the average, centred average and band engines under
# `CpuPolyester` (`_run_bands!` over `_average_band!` and `_centered_average_band!`, and
# `_batch_run_bands!` itself).
#
# The two average engines take `difference.jl`'s fixed-kernel route: methods of
# `_batch_run_bands!`'s rule more specific in the kernel, which arrives behind a `Ref`
# (src/utils/threading.jl), and its arguments. They count their entries under the key
# of the engine each replaced. Each writes `out = A in_ref` with `A` constant, one
# `_average_band!`/`_centered_average_band!` per `@batch` band. Forward runs the same band
# kernel on the tangents, every lane in each band.
# Reverse runs the gather-form `_average_band_adjoint!`/`_centered_average_band_adjoint!`
# (src/operators/average.jl), each `d_in[j]` written by the band owning `j`, then clears
# `d_out` in a second `@batch`, since a band reads its neighbour's `d_out` across the band
# edge when the averaged axis is the banded one. `A` reads no data, so the tape is empty.
#
# `_batch_run_bands!` takes `sweeps.jl`'s closure route: its kernel `f` is whichever banded
# engine the caller passes (the `_accumulate_*!` engines, the in-place averages, the ghost,
# multigrid and matrix-free bands, and the shifts, `_average_band!` with the weight pair
# the average rule above does not take), most of them outside this file's reach, so no
# fixed adjoint covers it. Each `@batch` task runs an Enzyme derivative of
# its own band, `f(out, rest..., nbands, b)`, through a thunk built on the host and handed
# to the task whole (`_handed`, read back with `_take`), as `sweeps.jl` does.
#
# - Forward: each task runs Enzyme's forward derivative of its band, writing `out` and its
#   tangent at the band's points only; a batched thunk runs every lane in one call.
# - Reverse: each task runs Enzyme's split reverse of its band, every lane through its own
#   width-1 thunk. `d_out`'s storage is shared: a band reads and clears it only at the points
#   it writes, the disjointness the primal's bands already rely on. Every other shadow is
#   read across band edges, so each task works on its own copy of it, made and merged back by
#   the rule of src/utils/graph_copy.jl (`_seed_shadows`, `_merge_shadows!`). `d_out` goes
#   through that walk with the inputs, because its storage is copied too where an input is
#   another array over it. An input with no shadow reaches the tasks as `Const`. An
#   `Active` argument (a scalar weight) has its per-task derivatives summed on the host. A
#   lane is differentiated when `out` or any input has a shadow there: a kernel may write an
#   input whose cotangent must reach the caller even when `out`'s has none.
#
# The reverse pass replays each band's primal on values from before the call: the `+=`
# engines and the in-place averages read `out` itself. The tape is a copy of `out`, the
# kernel and every other argument, `Const` ones too since the reverse reads them, taken
# before the primal in one walk, so arrays they share stay shared and an `out` passed again
# as an input is one array in the replay. The replay writes that copy and never the caller's
# `out`. Lanes run in turn, and each lane after the first replays on its own copy of the
# tape, since a kernel whose derivative reads `out` would otherwise differentiate the
# previous lane's writes. The arguments' `overwritten` entries do not say whether later code
# writes the data they hold: the kernel arrives behind a fresh `Ref`, and a closure or a
# tuple of spacing arrays passed as an argument reaches its arrays by reference.
#
# `_run_bands!` hands the kernel behind a `Ref`, and every argument that may mix arrays with
# plain numbers behind a `Ref` of a `_BandArg` (src/utils/threading.jl), for the
# calling-convention reason `_sweep_for!` does; the task unwraps them (`_kernel`,
# `_band_unbox`). Reverse hands the band thunks, by value as a `MixedDuplicated` whose
# shadow is that `Ref`, the kernel and each `_BandArg` whose value mixes arrays with active
# numbers (`_slab_primal`, sweeps.jl, `_bands_primal`); every other input, a caller's own
# `Ref` included, reaches them as the rule got it. Behind the `Ref`, the thunks gave a
# captured `Float32` a zero derivative; passed by value at the hook, a closure argument
# lost it too, and a batched call stopped Enzyme.

const _AverageKernel = Base.RefValue{typeof(Bramble._average_band!)}
const _CenteredKernel = Base.RefValue{typeof(Bramble._centered_average_band!)}

# --- The average engines ----------------------------------------------------------- #

@inline function _avg_tangent_band!(band!::K, d_outs, d_ins, dims, extra, n, b) where {K}
    map((o, i) -> _average_tangent!(band!, o, i, dims, extra, n, b), d_outs, d_ins)
    return nothing
end

function _avg_forward!(band!::K, d_outs, d_ins, dims, extra, n) where {K}
    @batch for b in 1:n
        _avg_tangent_band!(band!, d_outs, d_ins, dims, extra, n, b)
    end
    return nothing
end

@inline function _avg_adjoint_band!(adj!::K, d_outs, d_ins, dims, extra, n, b) where {K}
    map(d_outs, d_ins) do d_out, d_in
        (d_out === nothing || d_in === nothing) && return nothing
        return adj!(d_in, d_out, dims, extra..., n, b)
    end
    return nothing
end

# Every lane's adjoint in one `@batch` launch, then `d_out` cleared in a second.
function _avg_reverse!(adj!::K, d_outs, d_ins, dims, extra, n) where {K}
    @batch for b in 1:n
        _avg_adjoint_band!(adj!, d_outs, d_ins, dims, extra, n, b)
    end
    @batch for b in 1:n
        _zero_band!(d_outs, n, b)
    end
    return nothing
end

function EnzymeRules.forward(config::FwdConfig, func::Const{_RunBands}, ::Type{RT},
        f::Annotation{_AverageKernel}, nbands::Annotation,
        out::Annotation{<:AbstractVector}, in_ref::Annotation, dims::Annotation,
        dir::Annotation, dim_val::Annotation) where {RT}
    _entered!(:_batch_run_bands_average)
    func.val(f.val, nbands.val, out.val, in_ref.val, dims.val, dir.val, dim_val.val)
    W = Val(EnzymeRules.width(config))
    d_outs = _lanes(out, W)
    all(isnothing, d_outs) && return nothing
    _avg_forward!(Bramble._average_band!, d_outs, _lanes(in_ref, W), dims.val,
        (dir.val, dim_val.val), nbands.val)
    return nothing
end

function EnzymeRules.augmented_primal(config::RevConfig, func::Const{_RunBands},
        ::Type{RT}, f::Annotation{_AverageKernel}, nbands::Annotation,
        out::Annotation{<:AbstractVector}, in_ref::Annotation, dims::Annotation,
        dir::Annotation, dim_val::Annotation) where {RT}
    _entered!(:_batch_run_bands_average)
    func.val(f.val, nbands.val, out.val, in_ref.val, dims.val, dir.val, dim_val.val)
    return AugmentedReturn(nothing, nothing, nothing)
end

function EnzymeRules.reverse(config::RevConfig, func::Const{_RunBands}, ::Type{RT},
        tape, f::Annotation{_AverageKernel}, nbands::Annotation,
        out::Annotation{<:AbstractVector}, in_ref::Annotation, dims::Annotation,
        dir::Annotation, dim_val::Annotation) where {RT}
    W = Val(EnzymeRules.width(config))
    d_outs = _lanes(out, W)
    all(isnothing, d_outs) || _avg_reverse!(Bramble._average_band_adjoint!, d_outs,
        _lanes(in_ref, W), dims.val, (dir.val, dim_val.val), nbands.val)
    return ntuple(_ -> nothing, Val(7))
end

function EnzymeRules.forward(config::FwdConfig, func::Const{_RunBands}, ::Type{RT},
        f::Annotation{_CenteredKernel}, nbands::Annotation,
        out::Annotation{<:AbstractVector}, in_ref::Annotation, dims::Annotation,
        dim_val::Annotation) where {RT}
    _entered!(:_batch_run_bands_centered)
    func.val(f.val, nbands.val, out.val, in_ref.val, dims.val, dim_val.val)
    W = Val(EnzymeRules.width(config))
    d_outs = _lanes(out, W)
    all(isnothing, d_outs) && return nothing
    _avg_forward!(Bramble._centered_average_band!, d_outs, _lanes(in_ref, W), dims.val,
        (dim_val.val,), nbands.val)
    return nothing
end

function EnzymeRules.augmented_primal(config::RevConfig, func::Const{_RunBands},
        ::Type{RT}, f::Annotation{_CenteredKernel}, nbands::Annotation,
        out::Annotation{<:AbstractVector}, in_ref::Annotation, dims::Annotation,
        dim_val::Annotation) where {RT}
    _entered!(:_batch_run_bands_centered)
    func.val(f.val, nbands.val, out.val, in_ref.val, dims.val, dim_val.val)
    return AugmentedReturn(nothing, nothing, nothing)
end

function EnzymeRules.reverse(config::RevConfig, func::Const{_RunBands}, ::Type{RT},
        tape, f::Annotation{_CenteredKernel}, nbands::Annotation,
        out::Annotation{<:AbstractVector}, in_ref::Annotation, dims::Annotation,
        dim_val::Annotation) where {RT}
    W = Val(EnzymeRules.width(config))
    d_outs = _lanes(out, W)
    all(isnothing, d_outs) || _avg_reverse!(Bramble._centered_average_band_adjoint!,
        d_outs, _lanes(in_ref, W), dims.val, (dim_val.val,), nbands.val)
    return ntuple(_ -> nothing, Val(6))
end

# --- _batch_run_bands! --------------------------------------------------------------- #

# What each task differentiates: band `b` of `n` of the kernel `f`.
@inline function _bands_task!(f::F, out, n::Int, b::Int, rest::Vararg{Any, N}) where {F, N}
    _kernel(f)(out, map(Bramble._band_unbox, rest)..., n, b)
    return nothing
end

@inline _bands_values(args::Tuple) = map(a -> a.val, args)

# Forward: one batched thunk, every lane in each task's one call.

struct _BandsForward{TH, FA, OA, RA}
    thunk::TH
    f::FA
    out::OA
    rest::RA
    errs::Vector{Any}
end

@noinline function _bands_forward_threw(p::_BandsForward, n::Int, b::Int)
    try
        p.thunk(Const(_bands_task!), p.f, p.out, Const(n), Const(b), p.rest...)
    catch e
        p.errs[b] = e
        return true
    end
    return false
end

function EnzymeRules.forward(config::FwdConfig, func::Const{_RunBands}, ::Type{RT},
        f::Annotation, nbands::Annotation, out::Annotation{<:AbstractVector},
        rest::Vararg{Annotation, N}) where {RT, N}
    _entered!(:_batch_run_bands!)
    n = nbands.val
    if !any(_bands_live(out, (f, rest...), Val(EnzymeRules.width(config))))
        func.val(f.val, n, out.val, _bands_values(rest)...)
        return nothing
    end
    mode = Enzyme.set_runtime_activity(Enzyme.Forward, EnzymeRules.runtime_activity(config))
    thunk = Enzyme.autodiff_thunk(mode, Const{typeof(_bands_task!)}, Const, typeof(f),
        typeof(out), Const{Int}, Const{Int}, map(typeof, rest)...)
    p = _BandsForward(thunk, f, out, rest, Vector{Any}(nothing, n))
    pe = _polyester_ext()
    _handed(_tasks_run!, p, _bands_forward_threw, pe._take, n) && _rethrow_first(p.errs)
    return nothing
end

# `out`'s shadow in each lane, `nothing` where it is `out` itself (runtime activity's
# inactive data), and whether each lane has anything to differentiate: `out`'s shadow, or
# the shadow of an input the kernel may write besides `out`.
@inline function _bands_d_outs(out, V::Val)
    return map(d -> d === out.val ? nothing : d, _lanes(out, V))
end
@inline function _bands_live(out, ins, V::Val{W}) where {W}
    d_outs = _bands_d_outs(out, V)
    return ntuple(w -> d_outs[w] !== nothing ||
                       any(a -> _shadow(a, w) !== nothing, ins), V)
end

# A task's annotation of an input, given its per-task shadow copy `c`.
@inline _bands_annotation(a, v, ::Nothing) = a isa Active ? Active(v) : Const(v)
@inline _bands_annotation(a, v, c) = Duplicated(v, c)
@inline function _bands_annotation(
        a::Union{MixedDuplicated, BatchMixedDuplicated}, v, c::Base.RefValue)
    return MixedDuplicated(v, c)
end
# The kernel's `Ref` unwrapped by `_slab_primal`: the kernel by value, its shadow the `Ref`.
@inline function _bands_annotation(
        a::Union{Duplicated{<:Base.RefValue{K}}, BatchDuplicated{<:Base.RefValue{K}}},
        v::K, c::Base.RefValue{K}) where {K}
    return MixedDuplicated(v, c)
end

# One lane: its thunks, the values its replay reads (`vals`, in the inputs' order) and writes
# (`out`), and `copies[b]`, task `b`'s copies of the lane's shadows of `out` and the inputs
# (`nothing` for one with none). `logs[b]` lists the objects those copies hold and `snap`
# those of a copy taken before the tasks, as `_merge_shadows!` reads them. `act[b]` holds what
# task `b`'s reverse returned, read for the `Active` inputs.
struct _BandsLane{FW, RV, A, O, C}
    fwd::FW
    rev::RV
    vals::A
    out::O
    copies::Vector{C}
    logs::Vector{Vector{Any}}
    snap::Vector{Any}
    act::Vector{Any}
end

# `ins` the inputs `(f, rest...)` as annotated.
struct _BandsReverse{A, L}
    ins::A
    lanes::L
    errs::Vector{Any}
end

@inline function _bands_lane!(p::_BandsReverse, lane::_BandsLane, n::Int, b::Int)
    d_out, copies... = lane.copies[b]
    anns = map(_bands_annotation, p.ins, lane.vals, copies)
    fa, ra = first(anns), Base.tail(anns)
    oa = d_out === nothing ? Const(lane.out) : Duplicated(lane.out, d_out)
    tape, _, _ = lane.fwd(Const(_bands_task!), fa, oa, Const(n), Const(b), ra...)
    r = lane.rev(Const(_bands_task!), fa, oa, Const(n), Const(b), ra..., tape)
    lane.act[b] = first(r)
    return nothing
end

@noinline function _bands_reverse_threw(p::_BandsReverse, n::Int, b::Int)
    try
        foreach(lane -> lane === nothing || _bands_lane!(p, lane, n, b), p.lanes)
    catch e
        p.errs[b] = e
        return true
    end
    return false
end

# The per-task copies `cs` of a shadow `d` added into it: an array of numbers under
# `@batch`, each band summing its own indices over the copies; anything else by
# `_accumulate!`, which skips data that is its own primal (`primal` the input as the caller
# passed it). For copies that started at zero (operators.jl's `_act_add_input!`).
struct _BandsSum{D, C}
    d::D
    cs::C
end

@inline function _bands_sum_band!(p::_BandsSum, n::Int, b::Int)
    d = p.d
    for i in _band_range(Base.OneTo(length(d)), n, b)
        acc = @inbounds d[i]
        for c in p.cs
            acc += @inbounds c[i]
        end
        @inbounds d[i] = acc
    end
    return nothing
end

@noinline function _bands_sum_run!(take::T, n::Int, h::H) where {T, H}
    @batch for b in 1:n
        _bands_sum_band!(take(h), n, b)
    end
    return false
end

function _bands_reduce!(handed::HD, take::TK, d::Array{<:Union{AbstractFloat, Complex}},
        cs, primal) where {HD, TK}
    handed(_bands_sum_run!, _BandsSum(d, cs), take, Threads.nthreads())
    return nothing
end
function _bands_reduce!(handed::HD, take::TK, d, cs, primal) where {HD, TK}
    foreach(c -> _accumulate!(d, c, primal), cs)
    return nothing
end

# What `Active` input `k`'s derivative is: the sum of its per-task derivatives, a lane each;
# `nothing` for any other input. Dispatch on the annotation, unrolled over the inputs by
# `_bands_actives`, keeps each slot's type its own: `ins[k]` under `ntuple(k -> ...)` is not
# const-propagated, and every slot came back `Union{Nothing, T}`, which Enzyme rejects.
@inline _bands_slot(k::Int) = k == 1 ? 1 : k + 3
@inline _bands_active(lanes, a, k::Int, ::Val{W}) where {W} = nothing
function _bands_active(lanes, a::Active{T}, k::Int, ::Val{W}) where {T, W}
    d = ntuple(Val(W)) do w
        lane = lanes[w]
        lane === nothing && return Enzyme.make_zero(a.val)::T
        return reduce(_add, (r[_bands_slot(k)]::T for r in lane.act))::T
    end
    return W == 1 ? only(d) : d
end

@inline _bands_actives(lanes, ::Tuple{}, k::Int, V::Val) = ()
@inline function _bands_actives(lanes, ins::Tuple, k::Int, V::Val)
    return (_bands_active(lanes, first(ins), k, V),
        _bands_actives(lanes, Base.tail(ins), k + 1, V)...)
end

@inline _bands_zero_active(a, ::Val{W}) where {W} = nothing
@inline function _bands_zero_active(a::Active{T}, ::Val{W}) where {T, W}
    z = Enzyme.make_zero(a.val)::T
    return W == 1 ? z : ntuple(_ -> z, Val(W))
end

# A rest argument as the thunks take it: `_slab_primal` of a `_band_box` box, else as is.
@inline _bands_primal(v) = v
@inline _bands_primal(r::Base.RefValue{<:Bramble._BandArg}) = _slab_primal(r)

# `tape` holds the values of `(out, f, rest...)` from before the call and `out_val` the
# caller's own `out`. The kernel and the boxed arguments reach the thunks as the header says.
function _bands_reverse!(handed::HD, take::TK, mode::M, n::Int, ins, out_val, tape, d_outs,
        live, V::Val{W}) where {HD, TK, M, W}
    primals = (out_val, map(a -> a.val, ins)...)
    lanes = ntuple(V) do w
        live[w] || return nothing
        out, f, rest... = w == 1 ? tape : _graph_copy(tape, false)::typeof(tape)
        vals = (_slab_primal(f), map(_bands_primal, rest)...)
        d_out = d_outs[w]
        keep = d_out === nothing ? () : (d_out,)
        shadows = (d_out, map(a -> _shadow(a, w), ins)...)
        logs, snap = [Any[] for _ in 1:n], Any[]
        copies = [Bramble._seed_shadows(shadows, primals, keep, log) for log in logs]
        Bramble._seed_shadows(shadows, primals, keep, snap)
        anns = map(_bands_annotation, ins, vals, Base.tail(first(copies)))
        OA = d_out === nothing ? Const{typeof(out)} : Duplicated{typeof(out)}
        fwd, rev = Enzyme.autodiff_thunk(mode, Const{typeof(_bands_task!)}, Const,
            typeof(first(anns)), OA, Const{Int}, Const{Int},
            map(typeof, Base.tail(anns))...)
        return _BandsLane(fwd, rev, vals, out, copies, logs, snap,
            Vector{Any}(nothing, n))
    end
    p = _BandsReverse(ins, lanes, Vector{Any}(nothing, n))
    handed(_tasks_run!, p, _bands_reverse_threw, take, n) && _rethrow_first(p.errs)
    foreach(lanes) do lane
        lane === nothing || Bramble._merge_shadows!(_batch_run_whole!, lane.snap, lane.logs)
    end
    return _bands_actives(lanes, ins, 1, V)
end

function EnzymeRules.augmented_primal(config::RevConfig, func::Const{_RunBands},
        ::Type{RT}, f::Annotation, nbands::Annotation, out::Annotation{<:AbstractVector},
        rest::Vararg{Annotation, N}) where {RT, N}
    _entered!(:_batch_run_bands!)
    tape = nothing
    if any(_bands_live(out, (f, rest...), Val(EnzymeRules.width(config))))
        vals = (out.val, f.val, _bands_values(rest)...)
        tape = _graph_copy(vals, false)::typeof(vals)
    end
    func.val(f.val, nbands.val, out.val, _bands_values(rest)...)
    return AugmentedReturn(nothing, nothing, tape)
end

function EnzymeRules.reverse(config::RevConfig, func::Const{_RunBands}, ::Type{RT}, tape,
        f::Annotation, nbands::Annotation, out::Annotation{<:AbstractVector},
        rest::Vararg{Annotation, N}) where {RT, N}
    W = Val(EnzymeRules.width(config))
    ins = (f, rest...)
    d_outs = _bands_d_outs(out, W)
    live = _bands_live(out, ins, W)
    d = if !any(live)
        map(a -> _bands_zero_active(a, W), ins)
    else
        mode = Enzyme.set_runtime_activity(Enzyme.ReverseSplitNoPrimal,
            EnzymeRules.runtime_activity(config))
        _bands_reverse!(_handed, _polyester_ext()._take, mode, nbands.val, ins, out.val,
            tape, d_outs, live, W)
    end
    return (first(d), nothing, nothing, Base.tail(d)...)
end
