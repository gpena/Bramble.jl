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
# writes to them after the call (`_asm_tape`, ext/BrambleEnzymeExt/threaded_rules.jl).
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

# What a band walk reads of the plan and the walk: the walk, the plan's geometry and row
# reach, and the banded axis's length. Constant, behind a `Ref` for the thunk: the plan is
# read through its primal alone (`_mf_plan`, inactive).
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

# An action target's tape and reverse, the ones the `CpuThreadTeams` band rule takes too
# (`_asm_tape` and `_asm_reverse` on a sink, ext/BrambleEnzymeExt/threaded_rules.jl), here
# with the `@batch` launcher. assembly.jl's per-unit replays call both.
@inline _act_tape(config, target, parts) = Bramble._asm_tape(config, target, parts)
@inline function _act_reverse!(config, slab::F, n::Int, len::Int, target, parts, tape,
        rest::Tuple) where {F}
    return Bramble._asm_reverse(_reverse_tasks!, config, slab, n, len, target, parts, tape,
        rest, _act_add_batched!)
end

# Adds the tasks' `x̄` copies into `dx`: under `@batch` for an array (`_bands_reduce!`), one
# by one otherwise.
function _act_add_batched!(dx::Array, copies)
    return _bands_reduce!(_handed, _polyester_ext()._take, dx, copies, nothing)
end
function _act_add_batched!(dx, copies)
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
