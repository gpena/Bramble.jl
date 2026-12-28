# fixed_adjoints.jl: the Enzyme-typed drivers of the fixed reverse and forward rules for the
# inner products (`_batch_dot`, `_batch_dot_masked`), the compressed-row product
# (`_batch_csr_spmv!`), the Kronecker lines (`_batch_kron_lines!`), the fill and scatter
# sweeps (`_batch_for!` and its kin) and the assembly sweeps (`_batch_linear_band_sweep!` and
# its kin). A driver reads the
# annotated arguments, builds what the pass needs on the host and hands the derivative loops
# to a runner argument, `run!(f, n, args...)`, which calls `f(args..., i)` for each
# `i in 1:n`. The kernels and the launchers over them have no Enzyme in them and are in
# src/utils/adjoint_kernels.jl, with the runner's contract.
#
# `BrambleEnzymePolyesterExt` passes a `Polyester.@batch` runner and gives each hook a rule
# whose methods call these; the `CpuThreadTeams` rules pass a runner on `_team_chunks!`. Both
# reach them through the stubs of src/utils/adjoint_kernels.jl, which an extension needs
# since it cannot load another and a call through `Base.get_extension` would infer as `Any`
# at an Enzyme rule.
#
# Every driver takes `Duplicated` or `BatchDuplicated` arguments, the width from
# `EnzymeRules.width(config)`. `hook` is the key the rule counts under (`_entered!`), `func`
# the annotated hook, whose value computes the primal.
#
# Inner products: a weight whose factors are active gets factor shadows; an inactive factor
# of an active weight gets a zero tangent, and its gathered cotangent is dropped. A rule
# whose result Enzyme marks inactive reaches the reverse driver as `Const`: no seed, nothing
# to pull back. The compressed-row and Kronecker mathematics is the header of its section in
# src/utils/adjoint_kernels.jl.

# --- Inner products ----------------------------------------------------------------------- #

@inline _mask_value(::Nothing) = nothing
@inline _mask_value(mask::Annotation) = mask.val

# A lane's factor shadows: the shadow factors, with a zero where a factor is inactive (its
# shadow is its primal); `nothing` where the weight is inactive.
@inline _factor_shadows(::Nothing, w::Bramble.SeparableWeights, ::Type{T}) where {T} = nothing
@inline function _factor_shadows(s::Bramble.SeparableWeights, w::Bramble.SeparableWeights,
        ::Type{T}) where {T}
    return map((df, f) -> df === f ? zeros(T, length(f)) : df, s.factors, w.factors)
end

# The weight's shadow in each lane: the factor shadows.
@inline function _weight_shadows(w::Annotation{<:Bramble.SeparableWeights}, ::Val{W},
        ::Type{T}) where {W, T}
    return map(s -> _factor_shadows(s, w.val, T), _lanes(w, Val(W)))
end

# An argument's primal value: the taped copy when the rule was overwritten, else the primal.
_taped(overwritten::Bool, x) = overwritten ? _tape_copy(x) : nothing
_tape_copy(x::AbstractArray) = copy(x)
_tape_copy(w::Bramble.SeparableWeights) = Bramble.SeparableWeights(map(copy, w.factors), w.dims)

_seeds(dret::Active, ::Val{1}) = (dret.val,)
_seeds(dret::Tuple, ::Val{W}) where {W} = ntuple(k -> dret[k].val, Val(W))
# An inactive return reaches the rule as the annotation's type: no seed, nothing to pull back.
_seeds(::Type, ::Val{W}) where {W} = nothing

function Bramble._forward_dot(run!::R, config, ::Type{RT}, hook::Symbol, func, u, w, v,
        mask) where {R, RT}
    _entered!(hook)
    mv = _mask_value(mask)
    val = mv === nothing ? func.val(u.val, w.val, v.val) : func.val(u.val, w.val, v.val, mv)
    if !EnzymeRules.needs_shadow(config)
        return EnzymeRules.needs_primal(config) ? val : nothing
    end
    W = EnzymeRules.width(config)
    T = promote_type(eltype(u.val), eltype(w.val), eltype(v.val))
    dvals = Bramble._dot_tangents(run!, u.val, w.val, v.val, mv, _lanes(u, Val(W)),
        _weight_shadows(w, Val(W), T), _lanes(v, Val(W)), Val(W), T)
    return _forward_result(config, RT, val, W == 1 ? dvals[1] : dvals)
end

function Bramble._augmented_dot(::R, config, hook::Symbol, func, u, w, v, mask) where {R}
    _entered!(hook)
    mv = _mask_value(mask)
    val = mv === nothing ? func.val(u.val, w.val, v.val) : func.val(u.val, w.val, v.val, mv)
    ow = EnzymeRules.overwritten(config)
    tape = (_taped(ow[2], u.val), _taped(ow[3], w.val), _taped(ow[4], v.val))
    return AugmentedReturn(EnzymeRules.needs_primal(config) ? val : nothing, nothing, tape)
end

function Bramble._reverse_dot(run!::R, config, dret, tape, u, w, v, mask) where {R}
    W = EnzymeRules.width(config)
    zs = _seeds(dret, Val(W))
    zs === nothing && return nothing
    uval = tape[1] === nothing ? u.val : tape[1]
    wval = tape[2] === nothing ? w.val : tape[2]
    vval = tape[3] === nothing ? v.val : tape[3]
    T = promote_type(eltype(uval), eltype(wval), eltype(vval))
    dus = _lanes(u, Val(W))
    dvs = _lanes(v, Val(W))
    dws = _weight_shadows(w, Val(W), T)
    any(!isnothing, dus) || any(!isnothing, dvs) || any(!isnothing, dws) || return nothing
    Bramble._dot_adjoints!(run!, uval, wval, vval, _mask_value(mask), dus, dws, dvs, zs, T)
    return nothing
end

# --- Compressed rows ---------------------------------------------------------------------- #

@inline function Bramble._forward_csr(run!::R, config, hook::Symbol, func, du, rowptr, colval, perm,
        nzval, u) where {R}
    _entered!(hook)
    func.val(du.val, rowptr.val, colval.val, perm.val, nzval.val, u.val)
    W = Val(EnzymeRules.width(config))
    d_dus = _lanes(du, W)
    all(isnothing, d_dus) && return nothing
    Bramble._csr_forward!(run!, d_dus, _lanes(u, W), _lanes(nzval, W), rowptr.val, colval.val,
        perm.val, nzval.val, u.val)
    return nothing
end

@inline function Bramble._augmented_csr(::R, config, hook::Symbol, func, du, rowptr, colval, perm,
        nzval, u) where {R}
    _entered!(hook)
    W = Val(EnzymeRules.width(config))
    live = !all(isnothing, _lanes(du, W))
    u_live = live && !all(isnothing, _lanes(u, W))
    nz_live = live && !all(isnothing, _lanes(nzval, W))
    # `overwritten` counts `func` first: `nzval` is entry 6, `u` entry 7.
    ow = EnzymeRules.overwritten(config)
    cols = u_live ? Bramble._csr_columns(rowptr.val, colval.val, perm.val, length(u.val)) :
           nothing
    nz_tape = u_live && ow[6] ? copy(nzval.val) : nothing
    u_tape = nz_live && ow[7] ? copy(u.val) : nothing
    func.val(du.val, rowptr.val, colval.val, perm.val, nzval.val, u.val)
    return AugmentedReturn(nothing, nothing, (cols, nz_tape, u_tape))
end

@inline function Bramble._reverse_csr(run!::R, config, tape, du, rowptr, colval, perm, nzval,
        u) where {R}
    W = Val(EnzymeRules.width(config))
    d_dus = _lanes(du, W)
    if !all(isnothing, d_dus)
        cols, nz_tape, u_tape = tape
        Bramble._csr_reverse!(run!, d_dus, _lanes(u, W), _lanes(nzval, W), rowptr.val,
            colval.val, perm.val, something(nz_tape, nzval.val), something(u_tape, u.val), cols)
    end
    return nothing
end

# --- Kronecker lines ---------------------------------------------------------------------- #

# The derivative lane `w` of a scalar or a tuple of scalars: `nothing` for a `Const`, the
# tangent of a `Duplicated` (forward) otherwise. Never compared with the primal, as
# `_shadow` compares arrays: a tangent may equal its value.
@inline _scalar_lane(::Const, ::Int) = nothing
@inline _scalar_lane(::Active, ::Int) = nothing
@inline _scalar_lane(x::Union{Duplicated, DuplicatedNoNeed}, ::Int) = x.dval
@inline _scalar_lane(x::Union{BatchDuplicated, BatchDuplicatedNoNeed}, w::Int) = x.dval[w]

# One lane's `Active` derivatives returned from a reverse rule: the value at width 1, a
# tuple of lanes otherwise.
@inline _active_return(d::Tuple, ::Val{1}) = only(d)
@inline _active_return(d::Tuple, ::Val) = d

function Bramble._forward_kron(run!::R, kron!::P, config, hook::Symbol, y, terms, cs, x, β,
        ss, lines, m) where {R, P}
    _entered!(hook)
    W = Val(EnzymeRules.width(config))
    t = Bramble._kron_unref_terms(terms.val[])
    d_ts = Bramble._kron_shadow_terms(_lanes(terms, W))
    d_ys = _lanes(y, W)
    d_βs = ntuple(w -> _scalar_lane(β, w), W)
    y0 = all(isnothing, d_ys) || all(isnothing, d_βs) ? nothing : copy(y.val)
    kron!(y.val, t, cs.val, x.val, β.val, ss, lines, m)
    for w in 1:EnzymeRules.width(config)
        dy = d_ys[w]
        dy === nothing && continue
        dx = _shadow(x, w)
        if dx === nothing
            kron!(dy, (), (), x.val, β.val, ss, lines, m)
        else
            kron!(dy, t, cs.val, dx, β.val, ss, lines, m)
        end
        dc = _scalar_lane(cs, w)
        dc === nothing || kron!(dy, t, dc, x.val, true, ss, lines, m)
        dβ = d_βs[w]
        dβ === nothing || Bramble._kron_axpy!(run!, dy, dβ, y0)
        dt = d_ts[w]
        dt === nothing ||
            Bramble._kron_factor_tangents!(kron!, dy, t, dt, cs.val, x.val, ss, lines, m)
    end
    return nothing
end

function Bramble._augmented_kron(::R, kron!::P, config, hook::Symbol, y, terms, cs, x, β, ss,
        lines, m, xi::Int) where {R, P}
    _entered!(hook)
    W = Val(EnzymeRules.width(config))
    t = Bramble._kron_unref_terms(terms.val[])
    live = !all(isnothing, _lanes(y, W))
    x_read = cs isa Active || Bramble._kron_lanes_shadowed(t,
        Bramble._kron_shadow_terms(_lanes(terms, W)))
    x_tape = live && x_read && EnzymeRules.overwritten(config)[xi] ? copy(x.val) : nothing
    y_old = live && β isa Active ? copy(y.val) : nothing
    adj = live && !all(isnothing, _lanes(x, W)) ? Bramble._kron_adjoint_terms(t) : nothing
    kron!(y.val, t, cs.val, x.val, β.val, ss, lines, m)
    return (adj, x_tape, y_old)
end

function Bramble._reverse_kron(run!::R, kron!::P, config, tape, y, terms, cs, x, β, ss, lines,
        m) where {R, P}
    V = Val(EnzymeRules.width(config))
    adj, x_tape, y_old = tape
    t = Bramble._kron_unref_terms(terms.val[])
    xv = something(x_tape, x.val)
    c̄ = map(c -> zero(c), cs.val)
    β̄ = zero(β.val)
    lanes = ntuple(V) do w
        dy = _shadow(y, w)
        dy === nothing && return (c̄, β̄)
        dx = _shadow(x, w)
        dx === nothing || kron!(dx, adj, map(conj, cs.val), dy, true, ss, lines, m)
        dc = cs isa Active ?
             Bramble._kron_coefficient_adjoints(run!, kron!, t, dy, xv, ss, lines, m) : c̄
        db = β isa Active ? Bramble._kron_dot(run!, y_old, dy) : β̄
        dt = _shadow(terms, w)
        dt === nothing || Bramble._kron_factor_adjoints!(run!, kron!, t,
            Bramble._kron_unref_terms(dt[]), cs.val, dy, xv, ss, lines, m)
        kron!(dy, (), (), dy, conj(β.val), ss, lines, m)
        return (convert(typeof(c̄), dc), db)
    end
    d_cs = cs isa Active ? _active_return(map(first, lanes), V) : nothing
    d_β = β isa Active ? _active_return(map(last, lanes), V) : nothing
    return (d_cs, d_β)
end

# --- Fill and scatter sweeps -------------------------------------------------------------- #
#
# `_batch_for!`, `_batch_axis_for!`, `_batch_scatter_for!` and `_batch_broadcast!` write
# `v[i] = f(i)` over `idxs` (`mats[k][i] = g(i)[k]` for the scatter), and so do the team's
# `_team_for!` and `_team_bands!` over a `_FillBlock`. One set of drivers serves them all. The
# kernels are Bramble's (`_FOR_OPS`, `_SCATTER_OPS`, src/utils/adjoint_kernels.jl, with the
# mathematics). A driver cuts `idxs` into `Threads.nthreads()` slabs, one per runner task, and
# each task runs one Enzyme derivative. The forward thunk is built on the host first.
#
# The runner is called `run!(task, n, p)`: `task(p, b)` for each slab `b` in `1:n`. `p` is one
# struct holding the arrays, the shadows and any thunk the task reads, since the task's
# arguments are not isbits and `Polyester.@batch` would turn their arrays into `PtrArray`s
# that Enzyme's signature rejects (BrambleEnzymePolyesterExt passes them whole). A task
# catches its exception into `p.errs`, and the driver rethrows the first after the join.
#
# Forward: each task runs Enzyme's forward derivative of the store loop on its slab, which
# writes the slab's `v` and its tangent. No two tasks write one entry.
#
# Reverse: each task runs Enzyme's reverse derivative of the scalar dot on its slab, with the
# destination's cotangent constant, then clears its own slab of that cotangent, since `v` was
# overwritten. One call runs the dot and its adjoint together: a split augmented forward
# and reverse taped the slab (gpena/Bramble.jl#1660). The closure's shadow (the shadow of
# every array it captures) is written by every slab, so each task accumulates into its own
# zeroed copy (`_graph_copy`, built on the host), and the host adds the copies into the
# closure's shadow after the join (`_accumulate!`). The copies cost one zeroed shadow per
# task and call, the reduction one pass over them; atomics would need Enzyme to emit them
# inside the user's closure, and a lock would serialise the slabs.
#
# A closure that mixes an array with a plain number reaches the rule behind a `Ref`, and the
# reverse call takes it by value instead, as a `MixedDuplicated` whose shadow is that `Ref`
# (`_sweep_primal`): behind the `Ref`, Enzyme drops a captured `Float32`'s derivative from a
# kernel that also holds arrays and `Int`s (`Rₕ!`'s `_RₕKernel`, with its `CartesianIndices`).
#
# Under runtime activity, a captured array that is not differentiated arrives with the primal
# itself as its shadow. Its per-task copy is a fresh zero array, so the reduction skips any
# shadow array that is its own primal (`_accumulate!`), and the user's data is never written.
#
# The closure route assumes two things of its callers, both true of every `_sweep_for!` call
# (`project!`, `backend_profile.jl`):
#
# - `idxs` holds each index once. A repeated index writes `v` twice in the primal, but its
#   cotangent is pulled back once per occurrence in reverse.
# - Differentiation sets `Enzyme.set_runtime_activity`, as `Rₕ` under `CpuSerial` needs: a
#   closure capturing a constant array otherwise throws `EnzymeRuntimeActivityError`.
#
# The reverse pass evaluates the closure again, so it must see the closure's captured data as
# it was before this call. Two things can change it. Later code can, and `overwritten` does
# not say so, since the closure arrives behind a fresh `Ref` whose entry stays false when the
# data it captures is written after the call. So can this very call, when the closure reads `v`
# (`i -> v[i]^2`) by any route: a capture, a view, a `Dict`, a `Memory` or a global. No walk
# of the closure finds every route, so whenever `v` carries a shadow its values are kept from
# before the primal (one copy of `v` per call), and put back in `v` for the reverse. In that
# case a closure that is not `Const` is copied whole before the primal too.
#
# A closure that reaches `v` through a global is not differentiated correctly (`@test_broken`
# in test/ext/enzyme_polyester_ext.jl). The fault is upstream: a non-inlined function that
# reads an array through a global `Ref` gets no derivative, with or without Bramble
# (EnzymeAD/Enzyme.jl#635; reproduced in docs/notes/internals/ad_reductions/1418_global_shadow.jl).
#
# Batch width: `v` and `f` arrive as `Duplicated` or `BatchDuplicated`. Forward builds one
# batched thunk, so each task runs every lane in one call. Reverse runs, in each task of one
# launch, a width-1 call per lane, since each lane seeds the slab with its own `d_v`; each
# task keeps a zeroed shadow copy per lane, and the host reduces each lane after the join.

# The lanes of a scatter's destinations, one per `W`: `nothing` in a lane where every
# destination is inactive.
@inline Bramble._mats_lanes(x, ::Val{W}) where {W} = ntuple(w -> _mats_lane(x, w), Val(W))
@inline _mats_lane(x::Const, w::Int) = nothing
@inline _mats_lane(x::Union{Duplicated, DuplicatedNoNeed}, w::Int) = _live_mats(x.dval, x.val)
@inline function _mats_lane(x::Union{BatchDuplicated, BatchDuplicatedNoNeed}, w::Int)
    return _live_mats(x.dval[w], x.val)
end
@inline function _live_mats(ds::Tuple, ms::Tuple)
    all(map(===, ds, ms)) && return nothing
    return map((d, m) -> d === m ? _empty_like(m) : d, ds, ms)
end
_empty_like(m::AbstractArray) = reshape(similar(m, 0), ntuple(_ -> 0, ndims(m)))

# One lane's `d_v` cleared over the slab `r`.
@inline function _clear_lane!(d_v, r)
    d_v === nothing && return nothing
    for i in r
        @inbounds d_v[i] = zero(eltype(d_v))
    end
    return nothing
end
# A scatter lane is a tuple of destination shadows; an empty one is an inactive destination.
@inline function _clear_lane!(d::Tuple, r)
    foreach(c -> isempty(c) || _clear_lane!(c, r), d)
    return nothing
end

struct _ClearSlabs{D, I}
    d_vs::D
    idxs::I
    n::Int
end

@inline function _clear_task(p::_ClearSlabs, b::Int)
    r = _slab(p.idxs, p.n, b)
    map(d -> _clear_lane!(d, r), p.d_vs)
    return nothing
end

# Clears every lane's `d_v` over `idxs`, one launch for all lanes.
function _clear_slabs!(run!::R, d_vs::Tuple, idxs) where {R}
    n = Threads.nthreads()
    run!(_clear_task, n, _ClearSlabs(d_vs, idxs, n))
    return nothing
end

# What a task's exception leaves behind: the first one is rethrown on the host after the
# join, whatever task raised it.
@noinline function _throw_first(errs::Vector{Any})
    for e in errs
        e === nothing || throw(e)
    end
    return nothing
end

# --- Forward ------------------------------------------------------------------------------ #

struct _ForwardSlabs{TH, BD, V, F, I}
    thunk::TH
    body::BD
    v::V
    f::F
    idxs::I
    errs::Vector{Any}
end

@noinline function _forward_slab_task(p::_ForwardSlabs, b::Int)
    try
        p.thunk(Const(p.body), p.v, p.f, Const(_slab(p.idxs, length(p.errs), b)))
    catch e
        p.errs[b] = e
    end
    return nothing
end

function _sweep_forward!(run!::RN, mode::M, body::BD, v::VA, idxs, f::FA) where {RN, M, BD, VA, FA}
    n = Threads.nthreads()
    R = typeof(_slab(idxs, n, 1))
    thunk = Enzyme.autodiff_thunk(mode, Const{BD}, Const, VA, FA, Const{R})
    p = _ForwardSlabs(thunk, body, v, f, idxs, Vector{Any}(nothing, n))
    run!(_forward_slab_task, n, p)
    return _throw_first(p.errs)
end

# The forward rule of a hook. `prim()` runs its primal, `ops` its kernels (`_FOR_OPS`,
# `_SCATTER_OPS`), `v` the destination annotation (a `mats` tuple for a scatter), `idxs` the
# index collection and `f` the closure, or the `Ref` the hook's call site passes for it.
function Bramble._forward_sweep(run!::R, config::FwdConfig, hook::Symbol, ops, prim::P, v, idxs,
        f) where {R, P}
    _entered!(hook)
    if v isa Const || f isa Const
        prim()
        d_vs = ops.lanes(v, Val(EnzymeRules.width(config)))
        all(isnothing, d_vs) || _clear_slabs!(run!, d_vs, idxs.val)
        return nothing
    end
    # A `BatchDuplicated` `v` and `f` make a batched thunk: each task runs every lane.
    mode = Enzyme.set_runtime_activity(Enzyme.Forward, EnzymeRules.runtime_activity(config))
    _sweep_forward!(run!, mode, ops.body, v, idxs.val, f)
    return nothing
end

# --- Reverse ------------------------------------------------------------------------------ #

# `dfs[b]` holds task `b`'s zeroed copy of each lane's closure shadow (`nothing` in a lane
# where the closure is inactive), `d_vs` each lane's `d_v`.
struct _ReverseSlabs{M, D, F, DFS, DVS, I}
    mode::M
    dot::D
    f::F
    dfs::Vector{DFS}
    d_vs::DVS
    idxs::I
    errs::Vector{Any}
end

@inline _slab_annotation(f, df) = Duplicated(f, df)
@inline _slab_annotation(f::F, df::Base.RefValue{F}) where {F} = MixedDuplicated(f, df)

# The float a lane's slab differentiates, as Enzyme's combined mode takes no other active
# return. A complex destination's dot is complex, and its real part has the pullback. Any
# other element (a `ForwardDiff.Dual`) goes through its fields (`_field_dot`): its own product
# mixes them.
@inline function _real_dot(dot::D, f::F, d_v, r) where {D, F}
    real(Bramble._lane_eltype(d_v)) <: AbstractFloat && return real(dot(f, d_v, r))
    k = Bramble._sweep_kernel(f)
    s = 0.0
    for i in r
        s += _field_dot_at(d_v, Bramble._sweep_at(k, i), i)
    end
    return s
end

# One index's part of that sum: a destination's, or those of a scatter's live destinations.
@inline function _field_dot_at(d::AbstractArray, val, i)
    return _field_dot(convert(eltype(d), val), @inbounds(d[i]))
end
@inline _field_dot_at(::Tuple{}, ::Tuple, i) = 0.0
@inline function _field_dot_at(ds::Tuple, vals::Tuple, i)
    head = isempty(ds[1]) ? 0.0 : _field_dot_at(ds[1], vals[1], i)
    return head + _field_dot_at(Base.tail(ds), Base.tail(vals), i)
end

# The sum of the products of the floats `a` and `b` hold, field by field. Generated, since
# inference gives up on a recursion through a `Dual`'s fields and returns `Any`: Enzyme then
# allocates per entry and throws on an empty slab.
@generated function _field_dot(a::T, b::T) where {T}
    s = foldl((x, y) -> :($x + $y), _field_products(T, :a, :b); init = 0.0)
    return Expr(:block, Expr(:meta, :inline), s)
end

# The terms of that sum for a field of type `S` read by `x` and `y`. An integer or an empty
# field has no derivative and adds none; a reference may lead to floats, so it throws.
function _field_products(::Type{S}, x, y) where {S}
    isprimitivetype(S) && S <: AbstractFloat && return Any[:(Float64($x * $y))]
    if !isbitstype(S) || S <: Ptr
        msg = "the reverse of a sweep takes no destination element that holds a $S"
        return Any[:(throw(ArgumentError($msg)))]
    end
    return mapreduce(vcat, 1:fieldcount(S); init = Any[]) do j
        _field_products(fieldtype(S, j), :(getfield($x, $j)), :(getfield($y, $j)))
    end
end

@inline function _slab_reverse_lane!(p::_ReverseSlabs, d_v, df, r)
    d_v === nothing && return nothing
    if df !== nothing
        fa = _slab_annotation(p.f, df)
        Enzyme.autodiff(p.mode, Const(_real_dot), Active, Const(p.dot), fa, Const(d_v), Const(r))
    end
    return _clear_lane!(d_v, r)
end

@noinline function _reverse_slab_task(p::_ReverseSlabs, b::Int)
    try
        r = _slab(p.idxs, length(p.errs), b)
        map((d_v, df) -> _slab_reverse_lane!(p, d_v, df, r), p.d_vs, p.dfs[b])
    catch e
        p.errs[b] = e
    end
    return nothing
end

# Every lane runs in each task of one launch, through a width-1 call per lane: a lane's
# seed is its own `d_v`, so the lanes share no batched call. `clear()` runs after the tasks
# and before their closure shadows reach `dfl`, which may hold a lane's own array.
function _sweep_reverse!(run!::RN, mode::M, dot::D, d_vs, idxs, fp::F, f0::F0, dfl,
        clear::C = nothing) where {RN, M, D, F, F0, C}
    n = Threads.nthreads()
    dfs = [map(df -> df === nothing ? nothing : _graph_copy(df, true), dfl) for _ in 1:n]
    p = _ReverseSlabs(mode, dot, fp, dfs, d_vs, idxs, Vector{Any}(nothing, n))
    run!(_reverse_slab_task, n, p)
    _throw_first(p.errs)
    clear === nothing || clear()
    for task in dfs
        map((df, d) -> df === nothing ? nothing : Bramble._accumulate!(df, d, f0), dfl, task)
    end
    return nothing
end

# The reverse pass when the cotangents the dot reads cannot be the lanes themselves (`ops.aliased`):
# two destinations overwrite one entry, so only the last writer is to get its cotangent, or two
# lanes share an array, which the first lane's clearing would empty before the second reads
# it. The pass runs on copies (`ops.seeds`, masked where destinations overlap), and the lanes
# are cleared after it, before the closure's shadow is added: a closure that reads a
# destination holds that lane's array, and its cotangent must survive the clearing.
function _reverse_aliased!(run!::RN, mode::M, ops, v, d_vs, idxs, fp::F, f0::F0, dfl,
        v_tape) where {RN, M, F, F0}
    seeds = ops.seeds(v.val, d_vs, idxs)
    clear() = _clear_slabs!(run!, d_vs, idxs)
    go() = _sweep_reverse!(run!, mode, ops.dot, seeds, idxs, fp, f0, dfl, clear)
    v_tape === nothing ? go() : _with_values(go, v.val, v_tape)
    return nothing
end

# The augmented primal of a hook: `prim()` runs it.
function Bramble._augmented_sweep(::R, config::RevConfig, hook::Symbol, ops, prim::P, v, idxs,
        f) where {R, P}
    _entered!(hook)
    shadowed = !all(isnothing, ops.lanes(v, Val(EnzymeRules.width(config))))
    f_tape = !(f isa Const) && shadowed ? _graph_copy(f.val, false) : nothing
    v_tape = shadowed ? _snapshot(v.val) : nothing
    prim()
    return AugmentedReturn(nothing, nothing, (f_tape, v_tape))
end

# A destination's values as the primal began: an array's copy, or a tuple of them.
_snapshot(v::AbstractArray) = copy(v)
_snapshot(v::Tuple) = map(copy, v)

# Exchanges `v` and its snapshot `w`, entry by entry. `_unswap!` undoes it, last exchange
# first: a view may repeat an index, and a tuple's arrays may share memory.
_swap!(v::AbstractArray, w::AbstractArray) = _swap_at!(v, w, eachindex(v, w))
_swap!(v::Tuple, w::Tuple) = foreach(_swap!, v, w)
function _unswap!(v::AbstractArray, w::AbstractArray)
    return _swap_at!(v, w, Iterators.reverse(eachindex(v, w)))
end
_unswap!(v::Tuple, w::Tuple) = foreach(_unswap!, reverse(v), reverse(w))
function _swap_at!(v, w, idxs)
    @inbounds for i in idxs
        v[i], w[i] = w[i], v[i]
    end
    return nothing
end

# Runs `body()` with `v` holding `before`, its values when the primal began, and puts the
# primal's values back after, whatever `body` does. `before` holds the primal's values
# meanwhile, which saves a second snapshot, and its own again on return.
function _with_values(body::B, v, before) where {B}
    _swap!(v, before)
    try
        body()
    finally
        _unswap!(v, before)
    end
    return nothing
end

# The closure as the slab's reverse call takes it: the kernel itself where the call site's
# `Ref` holds one that mixes arrays with active numbers (its annotation `MixedDuplicated`,
# the `Ref` shadow its shadow), else as it came.
@inline _sweep_primal(f) = f
@inline function _sweep_primal(r::Base.RefValue{K}) where {K}
    return Enzyme.guess_activity(K, Enzyme.Reverse) <: MixedDuplicated ? r[] : r
end

# The reverse rule of a hook: the lanes of `v`, the closure's shadow per lane (`f` as the
# `Ref` the call site passes, for a hook that takes one) and the augmented primal's tape.
function Bramble._reverse_sweep(run!::R, config::RevConfig, ops, tape, v, idxs, f) where {R}
    W = Val(EnzymeRules.width(config))
    d_vs = ops.lanes(v, W)
    all(isnothing, d_vs) && return nothing
    dfl = ntuple(w -> _shadow(f, w), W)
    if all(isnothing, dfl)
        _clear_slabs!(run!, d_vs, idxs.val)
    else
        f_tape, v_tape = tape
        fp = _sweep_primal(f_tape === nothing ? f.val : f_tape)
        mode = Enzyme.set_runtime_activity(Enzyme.Reverse, EnzymeRules.runtime_activity(config))
        if ops.aliased(v.val, d_vs)
            _reverse_aliased!(run!, mode, ops, v, d_vs, idxs.val, fp, f.val, dfl, v_tape)
        else
            go() = _sweep_reverse!(run!, mode, ops.dot, d_vs, idxs.val, fp, f.val, dfl)
            v_tape === nothing ? go() : _with_values(go, v.val, v_tape)
        end
    end
    return nothing
end

# --- Assembly sweeps ---------------------------------------------------------------------- #
#
# The drivers of the assembly hooks' rules: `CpuPolyester`'s bilinear replays and linear
# sweeps (ext/BrambleEnzymePolyesterExt/assembly.jl, with the hooks) and the team's linear
# band sweep (`_team_band_colour!` over a `_LinearPoint`, threaded_rules.jl). The form term's
# functor is a closure over its coefficient elements, so each runner task runs one Enzyme
# derivative of a serial slab of the hook's loop, forward through a thunk built on the host.
# The runner is called `run!(task, n, p)`, as the sweep drivers' above: `task(p, b)` for each
# task `b` in `1:n`, `p` one struct, the task's exception left in `p.errs`.
#
# Forward: each task runs Enzyme's forward derivative of its slab on the caller's arguments,
# which adds the slab's values and their tangents into the output and its shadow.
#
# Reverse: the output only accumulates (`+=`), so its cotangent passes through unchanged and
# the reverse adds into the parts' shadow alone. Each task makes one call, primal and adjoint
# together, to Enzyme's reverse derivative of its slab, with the output's shadow seeded by the
# caller's cotangent. The tasks share that shadow: the colour keeps their entries apart. One
# call takes 2 times serial's bytes on a 161 x 161 load. A split augmented forward and
# reverse, which taped every point, took 10 (gpena/Bramble.jl#1612).
#
# That call adds the slab once more, so it writes a scratch output (`_asm_scratch`, one per
# hook call). The user's output never moves. Every task writes the parts' shadow (the
# coefficient elements a term captures, and the space's data), so each accumulates into its
# own zeroed copy (`_graph_copy`), and after the join the host adds the copies into the
# caller's shadow (`_accumulate!`). The same holds for a replay target's own `α`: each task
# gets a zeroed copy of the target's shadow around the shared cotangent, added back on the
# host.
#
# Batch width: forward passes `BatchDuplicated` arguments through, so each task runs every
# lane in one call. Reverse runs a width-1 call per lane in each task of one launch.

# The items of task `b` of `n` over `len` items: one band each for a band hook (`n == len`),
# a balanced slab of the colour's points for a colour hook.
@inline _asm_items(len::Int, n::Int, b::Int) = _band_range(1:len, n, b)

struct _AsmForward{TH, F, A}
    thunk::TH
    slab::F
    args::A
    len::Int
    errs::Vector{Any}
end

@noinline function _asm_forward_task(p::_AsmForward, b::Int)
    try
        p.thunk(Const(p.slab), p.args..., Const(_asm_items(p.len, length(p.errs), b)))
    catch e
        p.errs[b] = e
    end
    return nothing
end

function Bramble._asm_forward(run!::R, config, slab::F, n::Int, len::Int, args...) where {R, F}
    mode = Enzyme.set_runtime_activity(Enzyme.Forward, EnzymeRules.runtime_activity(config))
    thunk = Enzyme.autodiff_thunk(mode, Const{F}, Const, map(typeof, args)...,
        Const{UnitRange{Int}})
    p = _AsmForward(thunk, slab, args, len, Vector{Any}(nothing, n))
    run!(_asm_forward_task, n, p)
    return _throw_first(p.errs)
end

# `args[j, b]` holds the slab's arguments for the `j`-th active lane in task `b`.
struct _AsmReverse{M, F, A}
    mode::M
    slab::F
    args::Matrix{A}
    len::Int
    errs::Vector{Any}
end

@noinline function _asm_reverse_task(p::_AsmReverse, b::Int)
    try
        r = Const(_asm_items(p.len, length(p.errs), b))
        for j in axes(p.args, 1)
            Enzyme.autodiff(p.mode, Const(p.slab), Const, p.args[j, b]..., r)
        end
    catch e
        p.errs[b] = e
    end
    return nothing
end

# The one reverse driver of the assembly and the action hooks. The caller has set up the
# live lanes `live`: `task(w)` is lane `w`'s arguments for one task, and `add!(j, w, args)`
# adds the tasks' results (`args[j, b]` for each task `b`) into the caller's shadows of the
# `j`-th live lane `w`, once the join is done. Those two are all that an assembly target
# (`_asm_reverse`) and an action target (`_act_reverse!`, BrambleEnzymePolyesterExt) do
# differently.
function Bramble._asm_reverse_tasks(run!::R, config, slab::F, n::Int, len::Int, live,
        task::TK, add!::AD) where {R, F, TK, AD}
    args = [task(w) for w in live, _ in 1:n]
    mode = Enzyme.set_runtime_activity(Enzyme.Reverse, EnzymeRules.runtime_activity(config))
    p = _AsmReverse(mode, slab, args, len, Vector{Any}(nothing, n))
    run!(_asm_reverse_task, n, p)
    _throw_first(p.errs)
    for (j, w) in enumerate(live)
        add!(j, w, args)
    end
    return nothing
end

# A vector output: its storage is itself, its task argument the scratch seeded by the
# cotangent, and it holds no other field. A target's methods are in
# ext/BrambleEnzymePolyesterExt/assembly.jl.
@inline Bramble._asm_storage(b::AbstractArray) = b
@inline Bramble._asm_output(out::AbstractArray, d, _) = Duplicated(out, d)
@inline Bramble._asm_add_output!(_, _) = nothing
@inline Bramble._asm_cold_float(::AbstractArray) = false

# A scratch the tasks' replayed primals write in place of the user's output, of the
# output's type, since `Duplicated` pairs it with the output's shadow. `similar` keeps the
# type of an `Array` only. A view of an `Array` gets the same indices into a new parent, one
# wide along each `Integer` index; any other array gets a zeroed copy.
@inline Bramble._asm_scratch(b::Array) = similar(b)
function Bramble._asm_scratch(b::SubArray{<:Any, <:Any, <:Array})
    a, I = parent(b), parentindices(b)
    length(I) == ndims(a) || return view(similar(a), I...)
    dims = ntuple(d -> I[d] isa Integer ? 1 : size(a, d), Val(ndims(a)))
    return view(similar(a, dims), map(i -> i isa Integer ? one(i) : i, I)...)
end
Bramble._asm_scratch(b::AbstractArray) = Enzyme.make_zero(b)

# The output's cotangent in lane `w`, `nothing` where it is inactive.
@inline function _asm_cotangent(x, w::Int)
    d = _shadow(x, w)
    d === nothing && return nothing
    s = Bramble._asm_storage(d)
    return s === Bramble._asm_storage(x.val) ? nothing : s
end

# The lanes whose reverse reads the parts: the output carries a cotangent there (`d_outs`),
# and the parts (`d_parts`) or the output's other fields (a target's `α`) a shadow.
function _asm_live(config, out, parts,
        d_outs = ntuple(w -> _asm_cotangent(out, w), Val(EnzymeRules.width(config))),
        d_parts = _lanes(parts, Val(EnzymeRules.width(config))))
    cold = Bramble._asm_cold_float(out.val)
    return [w for w in 1:EnzymeRules.width(config)
            if d_outs[w] !== nothing && (cold || d_parts[w] !== nothing)]
end

# The reverse of an assembly hook whose output is `out` and whose parts are `parts`, the
# rest of its arguments `rest` (indices and offsets, constant). `parts_tape` holds the parts
# from before the primal for a live call (`_asm_tape`).
function Bramble._asm_reverse(run!::R, config, slab::F, n::Int, len::Int, out, parts,
        parts_tape, rest::Tuple) where {R, F}
    W = Val(EnzymeRules.width(config))
    d_outs = ntuple(w -> _asm_cotangent(out, w), W)
    d_parts = _lanes(parts, W)
    live = _asm_live(config, out, parts, d_outs, d_parts)
    isempty(live) && return nothing
    scratch = Bramble._asm_scratch(out.val)
    pp = parts_tape === nothing ? parts.val : parts_tape
    cs = map(Const, rest)
    # Inactive parts in a live lane (only a target's `α` is shadowed) get a zeroed copy of
    # their own, which keeps every lane one type and is dropped after the join.
    task(w) = (Bramble._asm_output(scratch, d_outs[w], _shadow(out, w)),
        Duplicated(pp, _graph_copy(something(d_parts[w], pp), true)), cs...)
    function add!(j, w, args)
        for b in 1:n
            a = args[j, b]
            Bramble._asm_add_output!(_shadow(out, w), a[1])
            d_parts[w] === nothing || Bramble._accumulate!(d_parts[w], a[2].dval, parts.val)
        end
        return nothing
    end
    return Bramble._asm_reverse_tasks(run!, config, slab, n, len, live, task, add!)
end

# The parts from before the primal whenever some lane is live, else `nothing`. Later code
# may overwrite the data they hold, and `overwritten` does not say so: the parts arrive
# behind a fresh `Ref`, whose entry stays false when a coefficient is written after the call.
@inline function Bramble._asm_tape(config, out, parts)
    parts isa Const && return nothing
    return isempty(_asm_live(config, out, parts)) ? nothing : _graph_copy(parts.val, false)
end
