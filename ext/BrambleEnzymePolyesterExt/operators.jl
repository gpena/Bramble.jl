# operators.jl: Enzyme rules for the `CpuPolyester` operator products: the fused
# matrix-free sweep (`_batch_mf_bands!`, src/assembly/matrix_free_threaded.jl) and the per-unit
# bilinear replays it reaches with an action target, the Kronecker lines
# (`_batch_kron_lines!`, src/assembly/kronecker_kernels.jl) and the compressed-row product
# (`_batch_csr_spmv!`, src/problems/semidiscrete_rhs.jl). Each computes a product linear in
# its input `x` and in the operator's values.
#
# Compressed rows, `du -= A u`: a fixed kernel. The rules are the drivers
# `Bramble._forward_csr`, `Bramble._augmented_csr` and `Bramble._reverse_csr`
# (ext/BrambleEnzymeExt/fixed_adjoints.jl) over the kernels of src/utils/adjoint_kernels.jl,
# which holds the mathematics. Their loops run under `@batch` through `_batch_run!`
# (reductions.jl).
#
# Kronecker lines, `y = β y + Σₜ cₜ Kₜ x`: a fixed kernel, the factors' shadows included
# (gpena/Bramble.jl#1583). The rules are the drivers `Bramble._forward_kron`,
# `Bramble._augmented_kron` and `Bramble._reverse_kron` (fixed_adjoints.jl) over the kernels
# of src/utils/adjoint_kernels.jl, whose section header holds the mathematics. The products
# they take are the hook itself, `_batch_kron_lines!`, and their other loops run under
# `@batch` through `_batch_run!`.
#
# Matrix-free, `y += α A x` with `A` the form's and its coefficients captured in the form.
# The rules take the closure route of the replay hooks (assembly.jl), one Enzyme derivative
# of a serial band walk per `@batch` task through a thunk built on the host. The sink, and
# the plan with its form and walk, arrive behind `Ref`s (`_mf_run_bands!`), as do an action
# target and its parts at the per-unit replays. Forward runs Enzyme's forward derivative of
# each task's bands. In reverse `y` only accumulates, so `ȳ` is shared and read; each task
# replays its bands into a scratch `y` and pulls `ȳ` back into its own zeroed copy of `x̄`
# and of the parts' shadow (the coefficient elements), which the host adds into the
# caller's after the join, `x̄` under `@batch`. `x̄` needs the copies because a band's rows
# read `x` across the band edge. The form's spaces and AST cross in a `Ref` of their own, so
# a float the form holds by value (a scalar in its AST) adds into the caller's shadow too.
# `x` and the parts are kept on the tape for every live call, since `overwritten` misses
# writes to them after the call (`_act_tape`).
#
# Batch width: every rule takes `Duplicated` or `BatchDuplicated` arguments. The
# compressed-row rules run every lane in each `@batch` iteration, the Kronecker rules one
# hook launch per lane; the matrix-free rules run a batched forward thunk, and one width-1
# reverse thunk per lane in each task of one launch.

const _CsrSpmv = typeof(Bramble._batch_csr_spmv!)
const _KronLines = typeof(Bramble._batch_kron_lines!)
const _MFBands = typeof(Bramble._batch_mf_bands!)

# --- Compressed rows: _batch_csr_spmv! ---------------------------------------------- #

# The transpose pattern `_augmented_csr` memoises lives in src/utils/adjoint_kernels.jl; the
# alias keeps it readable as `ext._csr_columns`, where the pattern tests look for it.
const _csr_columns = Bramble._csr_columns

function EnzymeRules.forward(config::FwdConfig, func::Const{_CsrSpmv}, ::Type{RT},
        du::Annotation{<:AbstractVector}, rowptr::Annotation, colval::Annotation,
        perm::Annotation, nzval::Annotation, u::Annotation) where {RT}
    return Bramble._forward_csr(_batch_run!, config, :_batch_csr_spmv!, func, du, rowptr,
        colval, perm, nzval, u)
end

function EnzymeRules.augmented_primal(config::RevConfig, func::Const{_CsrSpmv},
        ::Type{RT}, du::Annotation{<:AbstractVector}, rowptr::Annotation,
        colval::Annotation, perm::Annotation, nzval::Annotation,
        u::Annotation) where {RT}
    return Bramble._augmented_csr(_batch_run!, config, :_batch_csr_spmv!, func, du, rowptr,
        colval, perm, nzval, u)
end

function EnzymeRules.reverse(config::RevConfig, func::Const{_CsrSpmv}, ::Type{RT}, tape,
        du::Annotation{<:AbstractVector}, rowptr::Annotation, colval::Annotation,
        perm::Annotation, nzval::Annotation, u::Annotation) where {RT}
    Bramble._reverse_csr(_batch_run!, config, tape, du, rowptr, colval, perm, nzval, u)
    return ntuple(_ -> nothing, Val(6))
end

# --- Kronecker lines: _batch_kron_lines! -------------------------------------------- #

function EnzymeRules.forward(config::FwdConfig, func::Const{_KronLines}, ::Type{RT},
        y::Annotation{<:AbstractVector}, terms::Annotation{<:Base.RefValue{<:Tuple}},
        cs::Annotation, x::Annotation, β::Annotation, ss::Annotation, lines::Annotation,
        m::Annotation) where {RT}
    return Bramble._forward_kron(_batch_run!, Bramble._batch_kron_lines!, config,
        :_batch_kron_lines!, y, terms, cs, x, β, ss.val, lines.val, m.val)
end

function EnzymeRules.augmented_primal(config::RevConfig, func::Const{_KronLines},
        ::Type{RT}, y::Annotation{<:AbstractVector},
        terms::Annotation{<:Base.RefValue{<:Tuple}}, cs::Annotation, x::Annotation,
        β::Annotation, ss::Annotation, lines::Annotation, m::Annotation) where {RT}
    # `overwritten` counts `func` first: `x` is entry 5.
    tape = Bramble._augmented_kron(_batch_run!, Bramble._batch_kron_lines!, config,
        :_batch_kron_lines!, y, terms, cs, x, β, ss.val, lines.val, m.val, 5)
    return AugmentedReturn(nothing, nothing, tape)
end

function EnzymeRules.reverse(config::RevConfig, func::Const{_KronLines}, ::Type{RT}, tape,
        y::Annotation{<:AbstractVector}, terms::Annotation{<:Base.RefValue{<:Tuple}},
        cs::Annotation, x::Annotation, β::Annotation, ss::Annotation, lines::Annotation,
        m::Annotation) where {RT}
    d_cs, d_β = Bramble._reverse_kron(_batch_run!, Bramble._batch_kron_lines!, config, tape,
        y, terms, cs, x, β, ss.val, lines.val, m.val)
    return (nothing, nothing, d_cs, nothing, d_β, nothing, nothing, nothing)
end

# --- Matrix-free: _batch_mf_bands! and the per-unit action replays ------------------ #

const _MFSink = Annotation{<:Base.RefValue{<:Bramble.ActionSink}}
const _MFParts = Annotation{<:Base.RefValue{<:Tuple{Bramble._MFFusedPlan, Any}}}
const _MFForm = Annotation{<:Base.RefValue{<:Tuple}}

# A `CpuPolyester` operator's plan is structure: its grid, row reach and policy, fixed when
# the operator is built, with the form it was built for. Its build walks the form with
# untyped collectors that Enzyme's type analysis cannot bound, so the build is inactive. The
# bands read the form through the hook's own `(Wu, Wv, ast)` argument, whose shadow the
# form's carries, and the plan only through its primal (`_mf_bands_info`).
EnzymeRules.inactive(::typeof(Bramble._mf_plan), ::Bramble.CpuPolyester, args...) = nothing

# What a band walk reads of the plan and the walk: the walk, the plan's geometry and row
# reach, and the banded axis's length. Constant, behind a `Ref` for the thunk.
@inline function _mf_bands_info(parts::Base.RefValue)
    plan, walk = parts[]
    return Ref((walk, plan.geom, plan.omin, plan.omax, last(plan.dims)))
end

# Bands `r` of the fused sweep, walked serially as `_mf_band_task!` walks them.
function _mf_bands_slab!(s::Base.RefValue, form::Base.RefValue, info::Base.RefValue,
        nbands::Int, r)
    Wu, Wv, ast = form[]
    walk, geom, omin, omax, len = info[]
    sk = Bramble._mf_with_geom(s[], geom)
    for b in r
        own = _band_range(1:len, nbands, b)
        Bramble._mf_apply_parts!(
            Bramble._MFPass(Bramble._MF_BAND, own, omin, omax, Bramble._MF_NO_COLLECT),
            sk, Wu, Wv, ast, walk)
    end
    return nothing
end

# Whether some lane of an action target carries a cotangent for `y`.
function _act_live(target, W::Val)
    pe = _polyester_ext()
    y = first(pe._replay_parts(target.val[]))
    return any(d -> d !== nothing && first(pe._replay_parts(d[])) !== y, _lanes(target, W))
end

# The tape of an action target's call: the parts the slab reads and `x`, whenever a lane is
# live. `overwritten` does not see writes made through the target's or the parts' `Ref`, so
# neither is trusted.
function _act_tape(config, target, parts)
    live = _act_live(target, Val(EnzymeRules.width(config)))
    parts_tape = live && !(parts isa Const) ? _graph_copy(parts.val, false) : nothing
    x_tape = live ? copy(_polyester_ext()._replay_parts(target.val[])[2]) : nothing
    return (parts_tape, x_tape)
end

# The reverse of an action target's hook: `slab` the serial walk of items `r`, `n` tasks
# over `len` items, `parts` the shadowed parts it reads, `rest` its constant arguments.
# Each task's parts shadow adds into the caller's `Ref` itself, so a float the parts hold
# by value (a scalar in the AST) reaches the caller's shadow too.
function _act_reverse!(config, slab::F, n::Int, len::Int, target, parts, tape,
        rest::Tuple) where {F}
    pe = _polyester_ext()
    W = EnzymeRules.width(config)
    y, x, cold = pe._replay_parts(target.val[])
    live = [w for w in 1:W
            if (dt = _shadow(target, w)) !== nothing && first(pe._replay_parts(dt[])) !== y]
    isempty(live) && return nothing
    parts_tape, x_tape = tape
    xp = x_tape
    p0 = parts.val
    pp = something(parts_tape, p0)
    scratch = Ref(pe._replay_join(_asm_scratch(y), xp, cold))
    d_parts = _lanes(parts, Val(W))
    cs = map(Const, rest)
    function task(w)
        dy, _, dcold = pe._replay_parts(_shadow(target, w)[])
        dt = Ref(pe._replay_join(dy, zero(xp), _graph_copy(dcold, true)))
        return (Duplicated(scratch, dt),
            Duplicated(pp, _graph_copy(something(d_parts[w], pp), true)), cs...)
    end
    function add!(j, w, args)
        dt = _shadow(target, w)
        dy, dx, dcold = pe._replay_parts(dt[])
        sinks = [args[j, b][1].dval[] for b in 1:n]
        dx === x || _act_add_input!(pe, dx, [pe._replay_parts(s)[2] for s in sinks])
        for s in sinks
            c = pe._replay_parts(s)[3]
            _accumulate!(dcold, c, cold)
            dcold = _add(dcold, c)
        end
        dt[] = pe._replay_join(dy, dx, dcold)
        d_parts[w] === nothing ||
            foreach(b -> _accumulate!(d_parts[w], args[j, b][2].dval, p0), 1:n)
        return nothing
    end
    return _reverse_tasks!(config, slab, n, len, live, task, add!)
end

# Adds the tasks' `x̄` copies into `dx`: under `@batch` for an array (`_bands_reduce!`), one
# by one otherwise.
function _act_add_input!(pe, dx::Array, copies)
    return _bands_reduce!(_handed, pe._take, dx, copies, nothing)
end
function _act_add_input!(pe, dx, copies)
    foreach(c -> dx .+= c, copies)
    return nothing
end

function EnzymeRules.forward(config::FwdConfig, func::Const{_MFBands}, ::Type{RT},
        s::_MFSink, parts::_MFParts, form::_MFForm, nbands::Annotation{Int}) where {RT}
    _entered!(:_batch_mf_bands!)
    n = nbands.val
    _asm_forward!(config, _mf_bands_slab!, n, n, s, form,
        Const(_mf_bands_info(parts.val)), nbands)
    return nothing
end

function EnzymeRules.augmented_primal(config::RevConfig, func::Const{_MFBands},
        ::Type{RT}, s::_MFSink, parts::_MFParts, form::_MFForm,
        nbands::Annotation{Int}) where {RT}
    _entered!(:_batch_mf_bands!)
    tape = _act_tape(config, s, form)
    func.val(s.val, parts.val, form.val, nbands.val)
    return AugmentedReturn(nothing, nothing, tape)
end

function EnzymeRules.reverse(config::RevConfig, func::Const{_MFBands}, ::Type{RT}, tape,
        s::_MFSink, parts::_MFParts, form::_MFForm, nbands::Annotation{Int}) where {RT}
    n = nbands.val
    _act_reverse!(config, _mf_bands_slab!, n, n, s, form, tape,
        (_mf_bands_info(parts.val), nbands.val))
    return (nothing, nothing, nothing, nothing)
end
