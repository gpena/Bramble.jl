# threaded_driver.jl: the closure route's forward and reverse driver (see threaded.jl).

# --- Closure kernels: forward and reverse ----------------------------------------------- #

# A task's annotation of an input, given its per-task shadow copy `c`.
@inline _task_annotation(a, v, ::Nothing) = a isa Active ? Active(v) : Const(v)
@inline _task_annotation(a, v, c) = Duplicated(v, c)
@inline function _task_annotation(
        a::Union{MixedDuplicated, BatchMixedDuplicated}, v, c::Base.RefValue)
    return MixedDuplicated(v, c)
end

# Every task's forward derivative, one task per thread, on the caller's annotations. A
# batched annotation makes a batched thunk, so each task runs every lane in one call.
function _tasks_forward!(config, task::T, n::Int, ins::Tuple) where {T}
    mode = Enzyme.set_runtime_activity(Enzyme.Forward, EnzymeRules.runtime_activity(config))
    thunk = Enzyme.autodiff_thunk(mode, Const{T}, Const, Const{Int}, Const{Int},
        map(typeof, ins)...)
    _each_task(b -> thunk(Const(task), Const(n), Const(b), ins...), n)
    return nothing
end

# One lane of a reverse: its thunks, `vals`, the inputs' values its replay reads and writes,
# `copies[b]`, task `b`'s shadow copies of the inputs (`nothing` for an input with none),
# the written arrays' storage shared among them unless an input is another array over it
# (`_seed_shadows`), `logs[b]` the objects those copies hold and
# `snap` the same log of a copy taken before the tasks, which the merge counts each copy's
# change from (`_merge_shadows!`).
# `act[b]` holds what task `b`'s reverse returned, read for the `Active` inputs. Each lane
# replays on its own copy of the values: a replay writes the written arrays, and an entry
# such as `β y` reads them first.
struct _Lane{FW, RV, V, C}
    fwd::FW
    rev::RV
    vals::V
    copies::Vector{C}
    logs::Vector{Vector{Any}}
    snap::Vector{Any}
    act::Vector{Any}
end

@inline function _lane_reverse!(lane::_Lane, task::T, ins, n::Int, b::Int) where {T}
    anns = map(_task_annotation, ins, lane.vals, lane.copies[b])
    tape, _, _ = lane.fwd(Const(task), Const(n), Const(b), anns...)
    lane.act[b] = first(lane.rev(Const(task), Const(n), Const(b), anns..., tape))
    return nothing
end

# What input `k`'s derivative is: for an `Active` input the sum of its per-task
# derivatives, a lane each (the task's derivative tuple starts with `n` and `b`), `nothing`
# for any other.
# Dispatch on the annotation keeps the rule's return type inferable, as Enzyme requires.
@inline _active_sum(lanes, a, k::Int, ::Val{W}) where {W} = nothing
function _active_sum(lanes, a::Active{T}, k::Int, ::Val{W}) where {T, W}
    d = ntuple(Val(W)) do w
        lane = lanes[w]
        lane === nothing && return Enzyme.make_zero(a.val)::T
        return reduce(_add, (r[k + 2]::T for r in lane.act))::T
    end
    return W == 1 ? only(d) : d
end

# Every input's `_active_sum`, in order, unrolled over the tuple so its type is inferred.
@inline _active_sums(lanes, ::Tuple{}, k::Int, V::Val) = ()
@inline function _active_sums(lanes, ins::Tuple, k::Int, V::Val)
    return (_active_sum(lanes, first(ins), k, V), _active_sums(lanes, Base.tail(ins), k + 1, V)...)
end

# Whether the primal under rule ran on the ThreadTeams team: set by a rule over a team
# runner, read by `_each_task`, so a gradient is as parallel as its primal.
const _ON_TEAM = ScopedValue(false)
_on_team(::Any) = false
_on_team(::CpuThreadTeams) = true
_on_team(::KroneckerLinearOperator{<:Any, <:Any, <:Tuple, CpuThreadTeams}) = true
function _on_team(::Union{typeof(Bramble._team_bands!), typeof(Bramble._team_partials!),
        typeof(Bramble._team_for!), typeof(Bramble._team_band_colour!),
        typeof(Bramble._team_cut_band_colour!), typeof(Bramble._team_colour!)})
    true
end

# Runs `body(b)` for every task `b in 1:n`: on the team when the primal ran there (in order
# on the caller when the team is held or the call is nested, as the primal's), else one per
# thread under `Threads.@threads :static`.
# Inside a threaded region a `:static` loop cannot start, and the entry's primal ran its
# bands in order on the calling task (`_static_or_serial`); the derivative follows that
# same branch. Every derivative loop of this file goes through it: the rules above
# `_static_or_serial` (`_run_bands!`, `_kron_fused!`) are entered inside a user's region.
@inline function _each_task(body::B, n::Int) where {B}
    if _ON_TEAM[]
        Bramble._team_chunks!(body, n)
    elseif Bramble._in_threaded_region()
        for b in 1:n
            body(b)
        end
    else
        Threads.@threads :static for b in 1:n
            body(b)
        end
    end
    return nothing
end

# `_each_task` as the runner `run!(task, n, p)` of src/utils/adjoint_kernels.jl.
_task_run!(task::T, n::Int, p::P) where {T, P} = _each_task(b -> task(p, b), n)

# Every task's split reverse, every lane in each task of one loop, then each lane's per-task
# shadow copies merged into the caller's shadows. `vals` are the inputs' values for the
# replay, `keeps[w]` lane `w`'s written arrays' shadows (`_lane_keep`).
function _tasks_reverse!(config, task::T, n::Int, ins::Tuple, vals::Tuple, keeps,
        V::Val{W}) where {T, W}
    mode = Enzyme.set_runtime_activity(Enzyme.ReverseSplitNoPrimal,
        EnzymeRules.runtime_activity(config))
    primals = map(a -> a.val, ins)
    lanes = ntuple(V) do w
        keep = keeps[w]
        keep === nothing && return nothing
        shadows = map(a -> _shadow(a, w), ins)
        logs, snap = [Any[] for _ in 1:n], Any[]
        copies = [Bramble._seed_shadows(shadows, primals, keep, log) for log in logs]
        Bramble._seed_shadows(shadows, primals, keep, snap)
        lane_vals = w == 1 ? vals : _graph_copy(vals, false)
        anns = map(_task_annotation, ins, lane_vals, first(copies))
        fwd, rev = Enzyme.autodiff_thunk(mode, Const{T}, Const, Const{Int}, Const{Int},
            map(typeof, anns)...)
        return _Lane(fwd, rev, lane_vals, copies, logs, snap, Vector{Any}(nothing, n))
    end
    _each_task(n) do b
        foreach(lane -> lane === nothing || _lane_reverse!(lane, task, ins, n, b), lanes)
    end
    for w in 1:W
        lane = lanes[w]
        lane === nothing && continue
        Bramble._merge_shadows!(_task_run!, lane.snap, lane.logs)
    end
    return _active_sums(lanes, ins, 1, V)
end

# Whether lane `w` has a derivative to compute. A band kernel may write an argument besides
# `out` (`jacobian!`'s value band does), so its lane is live when any input has a shadow
# (gpena/Bramble.jl#1640). A `_FillBlock` and every other hook's task write the arrays of
# `_written` alone, so without a shadow of theirs the lane is dead: a constant destination
# gives a zero derivative (gpena/Bramble.jl#1630). Differentiated, a block's constant `v`
# would be a zero cotangent and not an inactive store, and `0 * Inf` a `NaN`.
@inline _lane_live(hook::Val, ins::Tuple, w::Int) = _outs(hook, ins, w) !== nothing
@inline function _lane_live(::Union{Val{:bands}, Val{:run}}, ins::Tuple, w::Int)
    return any(a -> _shadow(a, w) !== nothing, ins)
end
@inline function _lane_live(hook::Val{:bands},
        ins::Tuple{Annotation{<:Bramble._FillBlock}, Vararg}, w::Int)
    return _outs(hook, ins, w) !== nothing
end

# The shadows whose storage lane `w`'s reverse tasks may share: its written arrays', none
# where a live lane's written arrays have no shadow, and `nothing` in a dead lane.
@inline function _lane_keep(hook::Val, ins::Tuple, w::Int)
    _lane_live(hook, ins, w) || return nothing
    outs = _outs(hook, ins, w)
    return outs === nothing ? () : outs
end

# The forward rule of a closure entry: `prim()` its primal, `hook` the shape of its written
# arrays (`_written`), `ins` its arguments as annotated.
function _closure_forward(config, prim::P, task::T, n::Int, hook::Val, ins::Tuple) where {P, T}
    W = EnzymeRules.width(config)
    if !any(w -> _lane_live(hook, ins, w), 1:W)
        prim()
        return nothing
    end
    _tasks_forward!(config, task, n, ins)
    return nothing
end

# The augmented primal of a closure entry. The tape is a copy of every argument's values
# from before the primal, taken whole in one walk so that arguments sharing an array (an
# in-place average's `out` and `in_ref`) still share it in the copy. `overwritten` is not
# consulted: an argument can hold data by reference (a `Broadcasted`'s arrays, an action
# target's `x`) that later code overwrites while its own entry says it does not. The
# replay reads the copy, and its writes land there, so the caller's arrays never move.
function _closure_tape(config, prim::P, hook::Val, ins::Tuple) where {P}
    W = EnzymeRules.width(config)
    live = any(w -> _lane_live(hook, ins, w), 1:W)
    tape = live ? _graph_copy(map(a -> a.val, ins), false) : nothing
    prim()
    return tape
end
function _closure_augmented(config, prim::P, hook::Val, ins::Tuple) where {P}
    return AugmentedReturn(nothing, nothing, _closure_tape(config, prim, hook, ins))
end

# The reverse of a closure entry: its derivative for each `Active` argument, `nothing` for
# every other, in argument order.
function _closure_reverse(config, task::T, n::Int, hook::Val, ins::Tuple, tape) where {T}
    V = Val(EnzymeRules.width(config))
    keeps = ntuple(w -> _lane_keep(hook, ins, w), V)
    all(isnothing, keeps) && return map(a -> _zero_active(a, V), ins)
    return _tasks_reverse!(config, task, n, ins, tape, keeps, V)
end

@inline _zero_active(a, ::Val{W}) where {W} = nothing
@inline function _zero_active(a::Active{T}, ::Val{W}) where {T, W}
    z = Enzyme.make_zero(a.val)::T
    return W == 1 ? z : ntuple(_ -> z, Val(W))
end
