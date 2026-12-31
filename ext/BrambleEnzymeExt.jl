module BrambleEnzymeExt

using Base.ScopedValues: ScopedValue, @with
using Bramble: Bramble, pde_solve, CpuThreaded, CpuThreadTeams, KroneckerLinearOperator,
               _band_range
import Bramble: _forward_result, _shadow, _lanes
using Bramble: _graph_copy, _add, _has_float, _zero_bits, _slab,
               _zero_lane!, _spacing_target, _entered!, _rule_entries,
               _difference_tangent!, _difference_adjoint!, _average_tangent!,
               _difference_tape
using Enzyme: Enzyme, Const, Annotation, Active, Duplicated, DuplicatedNoNeed,
              BatchDuplicated, BatchDuplicatedNoNeed, MixedDuplicated, BatchMixedDuplicated
using Enzyme.EnzymeRules: EnzymeRules, RevConfig, FwdConfig, AugmentedReturn
using SparseArrays: SparseMatrixCSC, rowvals, nonzeros, nzrange
using LinearAlgebra: Factorization, dot, ldiv!, lu, mul!, norm
using PrecompileTools: @setup_workload, @compile_workload

# A native Enzyme reverse rule for `pde_solve`, used instead of `Enzyme.@import_rrule`.
#
# The maths is the adjoint `BrambleChainRulesExt`'s `ChainRulesCore.rrule` states: solve
# `Aᴴ λ = ∂J/∂u` once against the forward solve's own factorisation, then `∂J/∂A = -λuᴴ` on
# `A`'s stored pattern and `∂J/∂F = λ`. Without keywords this rule keeps the forward solve's
# factorisation on the tape and reuses it in the reverse pass, so the reverse pass costs one
# solve against it and no new factorisation.
#
# The cotangent `-λuᴴ` has explicit zeros whenever some `u[j]` is exactly zero, which a
# homogeneous Dirichlet problem produces: a constrained row's solution entry is its boundary
# value, so a whole column of `-λuᴴ` vanishes. This rule accumulates into `A.dval`'s own
# `nzval`, entry by entry, on the pattern Enzyme already allocated. A caller on Enzyme must
# not also call `@import_rrule`: that defines a second rule for the same signature. The rrule
# covers every other `ChainRulesCore` consumer.

# The one refusal of a batched (vector-mode) call, by the name of the function the user
# called: `mode` is "forward" or "reverse".
@noinline function _throw_batched(name, mode, width)
    throw(
        ArgumentError(
        "Bramble's Enzyme rule for `$(name)` does not support batched (vector-mode) " *
        "$(mode) differentiation: got width $(width). Differentiate one direction at a " *
        "time, or open an issue if batching is needed.",
    ),
    )
end

# The forward solve and the adjoint solve, dispatched on the keywords' type so each call
# site has one concrete tape type. Without keywords the forward solve's own factorisation
# serves the adjoint. With them the primal is `pde_solve(A, F; kwargs...)`, no factorisation
# is kept (`fact` is `nothing`), and the adjoint is `pde_solve(Aᴴ, ū; kwargs...)` with the
# border conjugated (`Bramble._pde_solve_adjoint`), as `BrambleChainRulesExt`'s rrule does.
# `fact \ F` can be wider than `pde_solve`'s result (`Float64` for `Float32` data), so the
# primal is converted to the type of `a \ f` for one entry of `A` and `F`, which is what
# `pde_solve` returns; the rrule's `_lu_rrule` converts the same way.
function _forward_solve(A, F, ::@NamedTuple{})
    _entered!(:pde_solve_factor)
    fact = lu(A)
    return fact, _solve_as(eltype(A), eltype(F), fact, F)
end
_forward_solve(A, F, kwargs::NamedTuple) = nothing, pde_solve(A, F; kwargs...)

function _solve_as(::Type{TA}, ::Type{TF}, fact, b) where {TA, TF}
    return convert(AbstractVector{typeof(oneunit(TA) \ oneunit(TF))}, fact \ b)
end

_adjoint_solve(fact, _, ū, ::@NamedTuple{}) = fact' \ ū
_adjoint_solve(::Nothing, A, ū, kwargs::NamedTuple) = Bramble._pde_solve_adjoint(A, ū; kwargs...)

function EnzymeRules.augmented_primal(
        config::RevConfig,
        ::Const{typeof(pde_solve)},
        ::Type{RT},
        A::Annotation{<:SparseMatrixCSC},
        F::Annotation{<:AbstractVector};
        kwargs...
) where {RT}
    EnzymeRules.width(config) == 1 || _throw_batched("pde_solve", "reverse", EnzymeRules.width(config))
    Bramble._check_square_for_adjoint(A.val)

    fact, u = _forward_solve(A.val, F.val, values(kwargs))
    # Without a factorisation the adjoint reads `A`'s values, so the forward matrix goes on the
    # tape: a caller may overwrite `A` after the solve, and `EnzymeRules.overwritten` does not
    # flag a matrix scaled in place after the call.
    Aₜ = fact === nothing ? copy(A.val) : nothing
    # The primal is `u` itself, which the caller may change in place after the solve, and
    # `reverse` reads the solution for `Ā -= λ uᴴ`: the tape keeps its own copy. With no
    # shadow of `A` (a `Const`, or a shadow that is `A` itself) the reverse pass never reads
    # it (`F̄ = λ`), so there the tape holds `u` itself and nothing is copied.
    uₜ = _has_shadow(A) ? copy(u) : u
    # The return's own cotangent accumulates here, and `reverse` reads it back off the tape:
    # allocated once, in the pass that knows `u`'s size, rather than reconstructed later.
    ū = zero(u)

    primal = EnzymeRules.needs_primal(config) ? u : nothing
    shadow = EnzymeRules.needs_shadow(config) ? ū : nothing
    return AugmentedReturn(primal, shadow, (fact, Aₜ, uₜ, ū))
end

# One entry of `-λ uᴴ` for a shadow of element type `T`. A real `A` (with a complex `F`, say)
# has a real shadow, which Enzyme allocated and the rule cannot widen; the derivative of a real
# entry is the real part of the complex one.
_entry_cotangent(::Type{<:Real}, x) = real(x)
_entry_cotangent(::Type, x) = x

function EnzymeRules.reverse(
        config::RevConfig,
        ::Const{typeof(pde_solve)},
        ::Type{RT},
        tape,
        A::Annotation{<:SparseMatrixCSC},
        F::Annotation{<:AbstractVector};
        kwargs...
) where {RT}
    fact, Aₜ, uₜ, ū = tape
    A₀ = Aₜ === nothing ? A.val : Aₜ

    # `fact'` reuses the forward solve's own LU factors, exact whether or not `A` is
    # symmetric -- `dirichlet_bc!`'s `eₖ` row replacement makes even a symmetric form
    # structurally asymmetric, so this is not an optimisation for a special case.
    λ = _adjoint_solve(fact, A₀, ū, values(kwargs))

    # Under runtime activity a constant argument can arrive as `Duplicated` with the primal
    # as its shadow (`_has_shadow`). Accumulating there would overwrite the caller's data.
    if _has_shadow(A)
        Āv = nonzeros(A.dval)
        rows = rowvals(A₀)
        @inbounds for j in axes(A₀, 2), k in nzrange(A₀, j)

            Āv[k] -= _entry_cotangent(eltype(Āv), λ[rows[k]] * conj(uₜ[j]))
        end
    end

    if _has_shadow(F)
        _accumulate_shadow!(F.val, F.dval, λ)
    end

    # Enzyme's contract: a custom rule consumes the return cotangent it was handed. Leaving
    # it in place would count it again if this rule runs more than once against the same tape.
    fill!(ū, zero(eltype(ū)))

    return (nothing, nothing)
end

# The forward rule: the primal solve is the reverse rule's (`_forward_solve`), and the tangent
# of `A u = F` is `A u̇ = Ḟ − Ȧ u`. Without keywords every tangent solves against the primal's
# own factorisation, so a call factors `A` once whatever the width. With keywords no
# factorisation is kept and each tangent is `pde_solve(A, Ḟ − Ȧ u; kwargs...)`: the bordered
# system `[A C; Cᵀ 0]` has a constant border, so its tangent is the bordered solve of a
# right-hand side with a zero border, and the keywords carry over unchanged. The rule is native,
# not `Enzyme.@import_frule` (the reverse rule avoids the import route too). Without it Enzyme
# differentiates UMFPACK's `lu` and stops on `umfpack_dl_defaults`.

# Lane `i` of the shadow of `x`: `nothing` for a `Const`.
_lane(::Const, ::Int) = nothing
_lane(x::Annotation, i::Int) = x.dval
_lane(x::Union{BatchDuplicated, BatchDuplicatedNoNeed}, i::Int) = x.dval[i]

# What a forward rule returns, from the primal and the shadow it computed.
# `RT`, the annotation Enzyme expects back, builds the pair: a value of a `Union` type must
# come back as that `Union`'s annotation.
function _forward_result(config::FwdConfig, ::Type{RT}, primal, shadow) where {RT}
    needs_primal = EnzymeRules.needs_primal(config)
    EnzymeRules.needs_shadow(config) || return needs_primal ? primal : nothing
    needs_primal || return shadow
    return RT(primal, shadow)
end

# A constant result has no shadow, but Enzyme may still ask for one: a `mul!` into a constant
# `y` returns `y`. Runtime activity marks an inactive value by a shadow that is the value
# itself. Without that mode the call is refused, as Enzyme refuses it for a dense matrix: a
# zero shadow would drop, without a word, what `y` now holds of the active arguments.
function _forward_result(config::FwdConfig, ::Type{RT}, primal, ::Nothing) where {RT}
    RT <: Const && return EnzymeRules.needs_primal(config) ? primal : nothing
    EnzymeRules.needs_shadow(config) || return EnzymeRules.needs_primal(config) ? primal : nothing
    return _forward_result(config, RT, primal, _constant_shadow(config, primal))
end

# The shadow of a result whose only storage is the constant `primal`, in either mode.
function _constant_shadow(config, primal)
    EnzymeRules.runtime_activity(config) || _throw_constant_result()
    W = EnzymeRules.width(config)
    return W == 1 ? primal : ntuple(_ -> primal, Val(W))
end

# The shadow a rule returns when the call returns its destination `y`. A constant `y` can
# also arrive as `Duplicated` with the primal as its shadow (`_shadow`), in the plain modes
# too, when the call is not inferred. Handed back there, that shadow would be read as the
# derivative, so the call is refused like a `Const` one.
function _destination_shadow(config, y::Annotation)
    EnzymeRules.needs_shadow(config) || return nothing
    y isa Const && return _constant_shadow(config, y.val)
    EnzymeRules.runtime_activity(config) ||
        any(isnothing, _lanes(y, Val(EnzymeRules.width(config)))) && _throw_constant_result()
    return y.dval
end

# `_forward_result` for a call that returns its destination `y`.
function _forward_destination(config::FwdConfig, ::Type{RT}, y::Annotation) where {RT}
    return _forward_result(
        config, RT, y.val, RT <: Const ? nothing : _destination_shadow(config, y))
end

@noinline _throw_constant_result() = throw(ArgumentError(
    "the result of this call is written into a constant argument, so it has no shadow to " *
    "return; annotate the destination as `Duplicated`, or use `Enzyme.set_runtime_activity`"))

# `Ḟ − Ȧ u` for one lane; a lane with neither a shadow of `A` nor of `F` has a zero tangent.
_tangent_rhs(::Nothing, ::Nothing, u) = zero(u)
_tangent_rhs(Ȧ, ::Nothing, u) = -(Ȧ * u)
_tangent_rhs(::Nothing, Ḟ, u) = Ḟ
_tangent_rhs(Ȧ, Ḟ, u) = Ḟ - Ȧ * u

_tangent_solve(fact, A, F, rhs, ::@NamedTuple{}) = _solve_as(eltype(A), eltype(F), fact, rhs)
_tangent_solve(::Nothing, A, _, rhs, kwargs::NamedTuple) = pde_solve(A, rhs; kwargs...)

function EnzymeRules.forward(
        config::FwdConfig,
        ::Const{typeof(pde_solve)},
        ::Type{RT},
        A::Annotation{<:SparseMatrixCSC},
        F::Annotation{<:AbstractVector};
        kwargs...
) where {RT}
    Bramble._check_square_for_adjoint(A.val)
    fact, u = _forward_solve(A.val, F.val, values(kwargs))
    RT <: Const && return EnzymeRules.needs_primal(config) ? u : nothing
    W = EnzymeRules.width(config)
    shadows = ntuple(Val(W)) do i
        # A lane whose shadow is the primal itself has no tangent (`_shadow`).
        Ȧ = _shadow(A, i)
        Ḟ = _shadow(F, i)
        rhs = _tangent_rhs(Ȧ, Ḟ, u)
        return _tangent_solve(fact, A.val, F.val, rhs, values(kwargs))
    end
    return _forward_result(config, RT, u, W == 1 ? only(shadows) : shadows)
end

# The drivers of the fixed rules for the inner products and the compressed-row product, which
# `BrambleEnzymePolyesterExt` and the team rules below give a runner.
include("BrambleEnzymeExt/fixed_adjoints.jl")

# The rules for the `y = β y` step of the five-argument products, which at `β = 0` drop
# `y_old` from the derivative in `β` (#1622).
include("BrambleEnzymeExt/scale_rules.jl")

# The rules of the `CpuThreaded` entries that need one and of `CpuThreadTeams`'s runners.
include("BrambleEnzymeExt/threaded.jl")
include("BrambleEnzymeExt/threaded_tasks.jl")
include("BrambleEnzymeExt/threaded_driver.jl")
include("BrambleEnzymeExt/threaded_rules.jl")

# The rules for `constrained`'s relations: their forms, the ghost blocks' dense solves and
# the corner entries.
include("BrambleEnzymeExt/relations.jl")

# The rules for building `kronecker_operator` in reverse mode.
include("BrambleEnzymeExt/kronecker.jl")

# The rules for the solves beside `pde_solve(::SparseMatrixCSC, F)`.
include("BrambleEnzymeExt/solvers.jl")

# The rules that refuse a level-set mesh whose `φ` or box depends on the parameter.
include("BrambleEnzymeExt/geometry.jl")

# The reverse rule for the ghost matrix-free product.
include("BrambleEnzymeExt/ghost_matrix_free.jl")

# The gradients a session meets first: a loss through the grid operators (serial and
# threaded), `pde_solve` and `gmg_solve`, on a mesh small enough to cost only compilation.
# A user's loss is a type of its own and still compiles. What this image spares it is the
# rules' own code and the parts of Enzyme's compiler they reach. Below Enzyme 0.13.238 a
# derivative kept in a package image crashes the session that calls it
# (EnzymeAD/Enzyme.jl#4439), hence the floor in Project.toml.
function _pc_operator_loss(p, W)
    u = Bramble.Rₕ(W, x -> p[1] * x[1] + p[2] * x[2])
    return Bramble.normₕ(u)^2 + sum(abs2, parent(Bramble.D₋ₓ(u)))
end
_pc_solve_loss(F, A) = sum(abs2, pde_solve(A, F))
function _pc_form(V)
    return Bramble.form(V, V,
        (u, v) -> Bramble.innerₕ(u, v) + 0.7 * Bramble.inner₊(Bramble.∇ₕ(u), Bramble.∇ₕ(v)))
end
_pc_gmg_loss(b, Ωₕ) = sum(abs2, parent(Bramble.gmg_solve(_pc_form, Ωₕ, b; tol = 1e-8)))

if Bramble.PRECOMPILE_WORKLOAD
    @setup_workload begin
        mode = Enzyme.set_runtime_activity(Enzyme.Reverse)
        Ω = Bramble.domain(Bramble.box((0.0, 0.0), (1.0, 1.0)))
        # On Julia 1.14 a threaded reverse gradient crashes (gpena/Bramble.jl#1379), which
        # here would stop the extension from precompiling.
        policies = VERSION < v"1.14-" ? (Bramble.CpuSerial(), CpuThreaded()) :
                   (Bramble.CpuSerial(),)
        @compile_workload begin
            for policy in policies
                W = Bramble.gridspace(Bramble.mesh(Ω, (5, 5), (true, true);
                    backend = Bramble.backend(policy = policy)))
                Enzyme.gradient(mode, Const(_pc_operator_loss), [1.0, 2.0], Const(W))
            end
            W = Bramble.gridspace(Bramble.mesh(Ω, (5, 5), (true, true)))
            b = ones(Bramble.ndofs(W))
            A = Bramble.assemble(_pc_form(W))
            Enzyme.gradient(mode, Const(_pc_solve_loss), b, Const(A))
            Enzyme.gradient(mode, Const(_pc_gmg_loss), b, Const(Bramble.mesh(W)))
        end
    end
end

end
