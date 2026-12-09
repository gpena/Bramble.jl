# threaded.jl: Enzyme rules for the `CpuThreaded` engine entries (gpena/Bramble.jl#369).
#
# Enzyme cannot differentiate these entries' `Threads.@threads` loops (an LLVM verifier
# abort; docs/notes/internals/enzyme_threaded.md). Each `CpuThreaded` engine entry, the
# function whose only work is that loop (`_static_bands!`, `_static_for!`,
# `_static_scatter_for!`, `_static_partials!`, the three bilinear and linear colour
# runners, `_kron_fused!`, and the `Threads.@spawn` runners `_mf_run_bands!` and
# `_spawn_bands!`), gets rules here whose own derivative loops run under
# `Threads.@threads :static`. No derivative loop calls a `_serial_*` engine or
# `_static_or_serial`; a rule's primal is the entry's own call.
#
# This file holds the runner types, the helpers every route shares and the fixed kernels'
# rules. The closure route's tasks and shadow copies are in threaded_tasks.jl, its forward
# and reverse driver in threaded_driver.jl, and the rules of every runner in
# threaded_rules.jl, included after this file in that order.
#
# `CpuThreadTeams` (gpena/Bramble.jl#1293) shares these rules. Each `_team_*` runner takes its
# `_static_*` namesake's arguments, and the `Annotation{CpuThreaded}` rules take either
# policy, so a team method is `CpuThreaded`'s task under one rule. The derivative loops run
# on the team (`_each_task`, through Bramble's `_team_chunks!` hook) when the primal did.
#
# `_threaded_bands_ref!`, the band runner's caller around `_static_or_serial`, gets the
# runner's rules too, so Enzyme never compiles that `try` around the sweep's point (#1179).
#
# Two routes, as `BrambleEnzymePolyesterExt` takes them for its `@batch` hooks:
#
# - Fixed kernels: `_run_bands!` running `_difference_band!` (as a store, with no writer
#   argument), `_average_band!` or `_centered_average_band!`. Each is linear in `in_ref`,
#   so forward runs the same band
#   kernel on the tangents, and reverse runs its gather-form adjoint
#   (`_difference_band_adjoint!`, `_average_band_adjoint!`,
#   `_centered_average_band_adjoint!`, src/operators), each `d_in[j]` written by the one
#   band that owns `j`. `d_out` is cleared in a second loop, since a band reads its
#   neighbour's `d_out` across the band edge.
# - Closure kernels: every other entry. Its loop body is a task `task(n, b, args...)`, `b`
#   one of `n` tasks, `args` the entry's own arguments. Forward runs Enzyme's forward
#   derivative of each task, one task per thread, on the caller's annotations: a task writes
#   its tangents where its primal writes, so the tasks race no more than the primal does.
#   Reverse runs Enzyme's split reverse of each task, every lane through its own width-1
#   thunk. The written array (`out`) keeps one shadow, shared by the tasks, since its
#   entries are split between them as the primal's are; every other shadow is read across
#   task edges, so each task gathers into its own zeroed copy, added into the caller's
#   after the join. An `Active` argument's per-task derivatives are summed on the host.
#
# A task replays its primal in reverse, on a copy of every argument's values taken before
# the primal, in one walk so that arguments sharing an array still share it. The replay
# never writes the caller's arrays (an accumulating sweep would otherwise add twice), and
# reads what the primal read even when later code overwrites data an argument holds by
# reference.
#
# The difference, average, ghost, shift and multigrid band engines get their rule on
# `_run_bands!` itself, above `_static_or_serial`, as `_kron_fused!` does; inside a user's
# threaded region those rules' derivative takes the primal's own branch, the tasks in order
# (`_each_task`).
#
# Every rule takes `Duplicated` or `BatchDuplicated` arguments, the width from
# `EnzymeRules.width(config)`: DI's sparse Jacobians seed several colours per pass. A
# forward thunk is batched, so each task runs every lane in one call; reverse runs every
# lane in each task of one `Threads.@threads` loop.
#
# The shadow-copy helpers (`_graph_copy`, `_accumulate!`, `_add`, `_active_sum`) repeat
# those of ext/BrambleEnzymePolyesterExt/sweeps.jl and engines.jl, since an extension
# cannot load another; these add `keep`, the shadows a copy shares rather than zeroes.
#
# Accepted limits, as for the `CpuPolyester` rules: the closure route needs
# `Enzyme.set_runtime_activity`, and a closure that reaches `out` only through a global gets
# no gradient through that path.

# Each runner's type, with its `_team_*` namesake where `CpuThreadTeams` has one (S1.2 kept
# the arguments equal), so one rule serves both policies. `_threaded_bands_ref!` has none:
# the team has no `try` to avoid. `_spawn_bands!`, the ghost matrix-free product's spawned
# region, takes `_static_bands!`'s arguments and shares its rule.
const _StaticBands = Union{typeof(Bramble._static_bands!), typeof(Bramble._team_bands!),
    typeof(Bramble._spawn_bands!)}
const _StaticFor = Union{typeof(Bramble._static_for!), typeof(Bramble._team_for!)}
const _StaticScatter = Union{typeof(Bramble._static_scatter_for!),
    typeof(Bramble._team_scatter_for!)}
const _StaticPartials = Union{typeof(Bramble._static_partials!),
    typeof(Bramble._team_partials!)}
const _StaticBandColour = Union{typeof(Bramble._static_band_colour!),
    typeof(Bramble._team_band_colour!)}
const _StaticColour = Union{typeof(Bramble._static_colour!), typeof(Bramble._team_colour!)}
const _StaticCutBandColour = Union{typeof(Bramble._static_cut_band_colour!),
    typeof(Bramble._team_cut_band_colour!)}
const _ThreadedBandsRef = typeof(Bramble._threaded_bands_ref!)
const _KronFused = typeof(Bramble._kron_fused!)
const _Threaded = Union{CpuThreaded, CpuThreadTeams}
const _ThreadedKron = Annotation{<:KroneckerLinearOperator{<:Any, <:Any, <:Tuple, <:_Threaded}}

# Where a sweep is inactive (a ghost form's constant `A_pad` replay), Enzyme clones the
# caller without frees, callees included, and stops at a runtime call it cannot clone
# (gpena/Bramble.jl#1157): `_static_or_serial`'s query, a ccall Julia 1.13 emits as
# `ijl_in_threaded_region` (Enzyme knows only `jl_in_threaded_region`), and Base's
# scheduler under a runner's `Threads.@threads`, since a rule does not stop the clone. An
# inactive function does. The launches run only under the runners, whose rules take every
# differentiated call, so no derivative passes through them.
EnzymeRules.inactive(::typeof(Bramble._in_threaded_region)) = nothing
EnzymeRules.inactive(::typeof(Bramble._launch_band_colour!), args...) = nothing
EnzymeRules.inactive(::typeof(Bramble._launch_colour!), args...) = nothing
EnzymeRules.inactive(::typeof(Bramble._launch_cut_band_colour!), args...) = nothing

# How many times each entry's rule has been entered (forward, or the augmented primal of
# reverse). test/ext/enzyme_policy_cases.jl reads it to tell that the rule ran. The fixed
# kernels count under `:_run_bands_fixed`, apart from `_run_bands!`'s closure route.
const _ENTRIES = Dict{Symbol, Int}()
const _ENTRIES_LOCK = ReentrantLock()
function _entered!(hook::Symbol)
    @lock _ENTRIES_LOCK _ENTRIES[hook] = get(_ENTRIES, hook, 0) + 1
    return nothing
end
_rule_entries(hook::Symbol) = @lock _ENTRIES_LOCK get(_ENTRIES, hook, 0)

# `ẋ`, the shadow of `x`, or `nothing` where it is the primal itself: under runtime activity a
# value Enzyme proves constant gets itself as its shadow, a zero tangent and not a direction.
# The one place a shadow is told from its primal.
@inline _shadow_value(x, ẋ) = ẋ === x ? nothing : ẋ

# The shadow of `x` in lane `w`, or `nothing` where `x` has none to write: a `Const`, an
# `Active` value, or under runtime activity a shadow that is the primal itself. An immutable
# value with active fields (`MixedDuplicated`) has its shadow behind a `Ref`.
@inline _shadow(x::Union{Const, Active}, w::Int) = nothing
@inline _shadow(x::Union{Duplicated, DuplicatedNoNeed}, w::Int) = _shadow_value(x.val, x.dval)
@inline _shadow(x::Union{BatchDuplicated, BatchDuplicatedNoNeed}, w::Int) = _shadow_value(x.val, x.dval[w])
@inline _shadow(x::MixedDuplicated, w::Int) = x.dval
@inline _shadow(x::BatchMixedDuplicated, w::Int) = x.dval[w]

@inline _lanes(x, ::Val{W}) where {W} = ntuple(w -> _shadow(x, w), Val(W))

# --- Fixed kernels: the difference and average bands --------------------------------- #

# The linear indices of band `b`'s slab, the block a band kernel writes: a cut of the last
# axis of a column-major grid is one contiguous block.
@inline function _slab_block(dims::Tuple, n::Int, b::Int)
    stride = prod(Base.front(dims))
    band = _band_range(Base.OneTo(last(dims)), n, b)
    return ((first(band) - 1) * stride + 1):(last(band) * stride)
end

@inline function _zero_slab!(d_out, dims, n, b)
    for i in _slab_block(dims, n, b)
        @inbounds d_out[i] = zero(eltype(d_out))
    end
    return nothing
end

@inline function _zero_lane!(d_out, n, b)
    d_out === nothing && return nothing
    for i in _band_range(Base.OneTo(length(d_out)), n, b)
        @inbounds d_out[i] = zero(eltype(d_out))
    end
    return nothing
end

function _zero_outs!(d_outs::Tuple, n::Int)
    _each_task(n) do b
        foreach(d -> _zero_lane!(d, n, b), d_outs)
    end
    return nothing
end

# Where a spacing cotangent gathers: `d_h` itself.
@inline _spacing_target(::Nothing) = nothing
@inline _spacing_target(d_h::AbstractVector) = d_h
@noinline function _spacing_target(d_h)
    throw(ArgumentError("the Enzyme rule for `_run_bands!` differentiates a vector \
        spacing, not a $(typeof(d_h)); pass the spacing as a vector"))
end

@inline _copy_spacing(h) = h
@inline _copy_spacing(h::AbstractVector) = copy(h)

# One lane's difference tangent on band `b`: `A(h)` applied to the tangent of `in_ref` (zero
# where `in_ref` is inactive), plus the term through the spacing tangent.
@inline function _difference_tangent!(d_out, d_in, d_h, in_ref, h, dims, dir, dim_val, n, b)
    d_out === nothing && return nothing
    if d_in === nothing
        _zero_slab!(d_out, dims, n, b)
    else
        Bramble._difference_band!(d_out, d_in, h, dims, dir, dim_val, n, b)
    end
    d_h === nothing ||
        _difference_band_spacing_tangent!(d_out, in_ref, h, d_h, dims, dir, dim_val, n, b)
    return nothing
end

@inline function _difference_adjoint!(d_out, d_in, d_hv, in_ref, h, dims, dir, dim_val, n, b)
    d_out === nothing && return nothing
    d_in === nothing || _difference_band_adjoint!(d_in, d_out, h, dims, dir, dim_val, n, b)
    d_hv === nothing ||
        _difference_spacing_adjoint!(d_hv, in_ref, d_out, h, dims, dir, dim_val, n, b)
    return nothing
end

function _difference_forward!(d_outs, d_ins, d_hs, in_ref, h, dims, dir, dim_val, n::Int)
    _each_task(n) do b
        foreach((o, i, s) -> _difference_tangent!(o, i, s, in_ref, h, dims, dir, dim_val, n, b),
            d_outs, d_ins, d_hs)
    end
    return nothing
end

# The gathers, then `d_out` cleared: two loops, every lane in each.
function _difference_reverse!(d_outs, d_ins, d_hs, in_ref, h, dims, dir, dim_val, n::Int)
    d_hvs = map(_spacing_target, d_hs)
    _each_task(n) do b
        foreach((o, i, s) -> _difference_adjoint!(o, i, s, in_ref, h, dims, dir, dim_val, n, b),
            d_outs, d_ins, d_hvs)
    end
    _zero_outs!(d_outs, n)
    return nothing
end

# An average band's tangent: the band kernel on the tangent of `in_ref`, or zero over the
# slab where `in_ref` is inactive. `extra` is `(dir, dim_val)` or `(dim_val,)`.
@inline function _average_tangent!(band!::K, d_out, d_in, dims, extra, n, b) where {K}
    d_out === nothing && return nothing
    d_in === nothing && return _zero_slab!(d_out, dims, n, b)
    band!(d_out, d_in, dims, extra..., n, b)
    return nothing
end

function _average_forward!(band!::K, d_outs, d_ins, dims, extra, n::Int) where {K}
    _each_task(n) do b
        foreach((o, i) -> _average_tangent!(band!, o, i, dims, extra, n, b), d_outs, d_ins)
    end
    return nothing
end

function _average_reverse!(adj!::K, d_outs, d_ins, dims, extra, n::Int) where {K}
    _each_task(n) do b
        foreach(d_outs, d_ins) do d_out, d_in
            (d_out === nothing || d_in === nothing) && return nothing
            adj!(d_in, d_out, dims, extra..., n, b)
            return nothing
        end
    end
    _zero_outs!(d_outs, n)
    return nothing
end

const _DifferenceBand = Const{typeof(Bramble._difference_band!)}
const _AverageBand = Const{typeof(Bramble._average_band!)}
const _CenteredBand = Const{typeof(Bramble._centered_average_band!)}
const _FixedBand = Union{_DifferenceBand, _AverageBand, _CenteredBand}

# Whether `_run_bands!(policy, f, args...)` takes the fixed route. A difference band does
# only with its six arguments, as a store. With a seventh, a writer, it adds into `out`
# (`_AddScaled`, the divergences and curls), and the fixed reverse, which clears `d_out`
# and ignores the sign, would be wrong for it, so it takes the closure route. The
# `NTuple{6}` methods below make a seventh argument a `MethodError` rather than a silently
# dropped one.
@inline _fixed_route(f, args::Tuple) = f isa _FixedBand
@inline _fixed_route(::_DifferenceBand, args::Tuple) = length(args) == 6

_vals(args::Tuple) = map(a -> a.val, args)

function _fixed_forward(config, ::_DifferenceBand, n::Int, args::NTuple{6, Any})
    out, in_ref, h, dims, dir, dim_val = args
    W = Val(EnzymeRules.width(config))
    d_outs = _lanes(out, W)
    all(isnothing, d_outs) && return nothing
    _difference_forward!(d_outs, _lanes(in_ref, W), _lanes(h, W), in_ref.val, h.val,
        dims.val, dir.val, dim_val.val, n)
    return nothing
end

function _fixed_forward(config, f::Union{_AverageBand, _CenteredBand}, n::Int, args)
    out, in_ref, dims = args[1], args[2], args[3]
    W = Val(EnzymeRules.width(config))
    d_outs = _lanes(out, W)
    all(isnothing, d_outs) && return nothing
    _average_forward!(f.val, d_outs, _lanes(in_ref, W), dims.val, _vals(args[4:end]), n)
    return nothing
end

# The difference tape: `in_ref`'s values when the spacing cotangent will read them, and the
# spacing's, when later code overwrites them. `overwritten` counts `func` first, then
# `policy` and `f`, so `in_ref` is entry 5 and `h` entry 6. Enzyme flags a later write to
# a plain `Array` (pinned in test/ext/enzyme_threaded_ext.jl), but not a write to the
# parent of a `SubArray`, so any other array is copied regardless of the flag. A uniform
# spacing is `nothing`, which `_copy_spacing` returns as it is. Data behind a `Ref` or
# inside a `Broadcasted` slips past the flag too, so the closure entries copy always.
function _fixed_tape(config, ::_DifferenceBand, args::NTuple{6, Any})
    _, in_ref, h = args
    ow = EnzymeRules.overwritten(config)
    in_tape = (ow[5] || !(in_ref.val isa Array)) && !(h isa Const) ? copy(in_ref.val) :
              nothing
    h_tape = (ow[6] || !(h.val isa Array)) ? _copy_spacing(h.val) : nothing
    return (in_tape, h_tape)
end
_fixed_tape(config, ::Union{_AverageBand, _CenteredBand}, args) = nothing

function _fixed_reverse(config, ::_DifferenceBand, n::Int, args::NTuple{6, Any}, tape)
    out, in_ref, h, dims, dir, dim_val = args
    W = Val(EnzymeRules.width(config))
    d_outs = _lanes(out, W)
    all(isnothing, d_outs) && return nothing
    in_tape, h_tape = tape
    _difference_reverse!(d_outs, _lanes(in_ref, W), _lanes(h, W),
        in_tape === nothing ? in_ref.val : in_tape, h_tape === nothing ? h.val : h_tape,
        dims.val, dir.val, dim_val.val, n)
    return nothing
end

_adjoint_of(::typeof(Bramble._average_band!)) = Bramble._average_band_adjoint!
_adjoint_of(::typeof(Bramble._centered_average_band!)) = Bramble._centered_average_band_adjoint!

function _fixed_reverse(config, f::Union{_AverageBand, _CenteredBand}, n::Int, args, tape)
    out, in_ref, dims = args[1], args[2], args[3]
    W = Val(EnzymeRules.width(config))
    d_outs = _lanes(out, W)
    all(isnothing, d_outs) && return nothing
    _average_reverse!(_adjoint_of(f.val), d_outs, _lanes(in_ref, W), dims.val,
        _vals(args[4:end]), n)
    return nothing
end

@inline _unref(x) = x
@inline _unref(r::Base.RefValue) = r[]
