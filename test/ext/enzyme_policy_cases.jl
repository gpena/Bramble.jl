# test/ext/enzyme_policy_cases.jl: the Enzyme cases for the `_batch_*` hooks that
# `CpuPolyester` fills (ext/BramblePolyesterExt.jl), and for the `CpuThreaded` engine entries,
# which `CpuThreadTeams` shares (`team_rule`). Enzyme is not in test/Project.toml,
# so load it through a temporary environment first; benchmark/enzyme_policy_census.jl does
# that. Standalone:
#
#   julia --project=test -t 2 -e 'using Bramble; include("test/TestUtils.jl");
#     include("test/ext/enzyme_policy_cases.jl")'   (after the temporary environment)
#
# A case is a builder `policy -> (f, x)`: `f` a scalar function of the parameters `x`, built
# so that one public call reaches one hook. `kind` says what the hook runs: `fixed` for a
# Bramble kernel, `closure` for a closure the caller passes. Which hooks a builder reaches is
# measured by benchmark/enzyme_policy_census.jl, not asserted here.
#
# `check(hook; policy, modes)` throws unless every mode's gradient matches
# `ForwardDiff.gradient` to 1e-10 relative. The modes are `:reverse` (`Enzyme.gradient` in
# reverse mode, called directly), `:di_reverse` (the same through DifferentiationInterface)
# and `:forward` (DifferentiationInterface in forward mode). The ForwardDiff oracle goes
# through DifferentiationInterface; the Enzyme reverse call stays direct, because this file
# tests the Enzyme rules themselves.
#
# Two more modes, `BATCH_MODES`, run Enzyme directly at width `BATCH_WIDTH`, as DI's sparse
# Jacobians do when they seed several colours per pass: `:batch_forward` pushes distinct
# tangents of the parameters through one `BatchDuplicated` call, and `:batch_reverse` pulls
# distinct cotangents of the value through one. Each lane must match the ForwardDiff oracle
# to 1e-10, and under a threaded policy the hook's own rule must have been entered
# (`_rule_entries` of a Bramble Enzyme extension, status `"bypassed"` otherwise). `check`
# takes the hook and the policy as names too: `check(:_batch_for!; policy = :CpuPolyester)`.
#
# Two more, `NESTED_MODES`, take the reverse or forward gradient inside a user's
# `Threads.@threads` loop, where the `CpuThreaded` entries cannot start a `:static` loop.
#
# Each builder keeps the parameters small (`NPARAM`) and expands them into the field with a
# seeded basis, so a builder's own work is not a stack of other hooks.

module EnzymePolicyCases

using Bramble
using Bramble: CpuPolyester, CpuSerial, D₋ₓ, D₋ᵧ, Mₓ, Mᵧ, Mcₓ, Mcᵧ, S₊, semidiscretize_rhs
using Bramble: Backward, Centered, Star, _difference_engine!, _sweep_for!, matrix_free_operator,
               polygon, polygon_spaces
using Bramble: Mₓ!, Mᵧ!, jacobian!, jacobian_form, jacobian_prototype
using Enzyme
using ForwardDiff
using Kronecker
using LinearAlgebra
using Polyester
using Random
using SparseArrays
using ThreadTeams
import DifferentiationInterface as DI
using DifferentiationInterface: AutoEnzyme, AutoForwardDiff

Threads.nthreads() >= 2 ||
    error("enzyme_policy_cases.jl needs at least 2 threads, got $(Threads.nthreads())")

const MODES = (:reverse, :di_reverse, :forward)
const BATCH_MODES = (:batch_forward, :batch_reverse)
# Modes known to fail for a case, each with its issue. The threaded test files mark them
# broken, so a release that fixes one turns the run red.
const BROKEN_MODES = Dict{Tuple{String, Symbol}, String}()
const NESTED_MODES = (:nested_reverse, :nested_forward)
# `:di_gap` compares DifferentiationInterface's reverse gradient with direct Enzyme's, to
# `DI_TOL`, rather than either with ForwardDiff.
const DI_GAP = (:di_gap,)
const DI_TOL = 1e-13
const BATCH_WIDTH = 3
const BATCH_COTANGENTS = (1.0, -0.5, 2.0)
const TOL = 1e-10
const N = 41
const NPARAM = 4
const SEED = 1234
const ERROR_CHARS = 400

# A non-uniform mesh of `ns` nodes on the unit square, on `policy`. Its interior nodes come
# from the package-local RNG, seeded, so a failing relerr reproduces across processes.
function _seeded_mesh(ns::NTuple{2, Int}, policy)
    Bramble._seed_mesh1d_rng!(SEED)
    try
        return mesh(domain(interval(0.0, 1.0) × interval(0.0, 1.0)), ns, (false, false);
            backend = backend(policy = policy))
    finally
        Bramble._unseed_mesh1d_rng!()
    end
end

# A non-uniform N x N mesh on the unit square, on `policy`.
_mesh(policy) = _seeded_mesh((N, N), policy)

# The field of a space is `B * p`, with `B` seeded, so every policy differentiates the same
# nodal values.
_basis(W) = randn(MersenneTwister(SEED), ndofs(W), NPARAM)
_start() = [0.5 + 0.3 * sin(k) for k in 1:NPARAM]

function _load(W, B, p::AbstractVector{T}) where {T}
    u = element(W, T)
    parent(u) .= B * p
    return u
end

function _fixed(W)
    w = element(W)
    parent(w) .= cos.(1:ndofs(W))
    return w
end

# `_batch_dot`, through `innerₕ` on two elements.
function _build_dot(policy)
    W = gridspace(_mesh(policy))
    B = _basis(W)
    w = _fixed(W)
    f(p) = innerₕ(_load(W, B, p), w)
    return f, _start()
end

# The separable reduction's 1D line bands, `u` and `v` both from the parameters; `_build_dot`
# reaches its 2D block bands.
function _build_dot_line(policy)
    Bramble._seed_mesh1d_rng!(SEED)
    Ω = try
        mesh(domain(interval(0.0, 1.0)), N, false; backend = backend(policy = policy))
    finally
        Bramble._unseed_mesh1d_rng!()
    end
    W = gridspace(Ω)
    B, C = _basis(W), randn(MersenneTwister(SEED + 1), ndofs(W), NPARAM)
    f(p) = innerₕ(_load(W, B, p), _load(W, C, p))
    return f, _start()
end

# `_batch_dot_masked`, through the positional `_dot_masked` that `innerₕ(…; markers)` lowers
# to. The keyword call aborts Enzyme's compiler even under `CpuSerial`
# (`needsCacheWholeAllocation`, the kwcall of `inner` with `__markers__`), so the mask and the
# weights are built outside `f`, where they do not depend on the parameters.
function _build_dot_masked(policy)
    W = gridspace(_mesh(policy))
    B = _basis(W)
    w = _fixed(W)
    mask = Bramble._combined_marked_indices(mesh(W), (:boundary,))
    wts = Bramble.weights(W, Val(()))
    f(p) = Bramble._dot_masked(policy, _load(W, B, p).data, wts, w.data, mask)
    return f, _start()
end

# `_batch_for!`, through `Rₕ` with a closure over the parameters.
function _build_for(policy)
    W = gridspace(_mesh(policy))
    f(p) = sum(abs2, parent(Rₕ(W, x -> p[1] * sin(x[1]) + p[2] * x[2]^2 + p[3] * x[1] * x[2])))
    return f, _start()
end

# `_batch_axis_for!`: no public caller, so `_sweep_for!` on a `CartesianIndices`.
function _build_axis_for(policy)
    idxs = CartesianIndices((1:N, 1:N))
    function f(p)
        v = zeros(eltype(p), N, N)
        _sweep_for!(policy, v, idxs, x -> p[1] * x[1] + p[2] * x[2] + p[3] * sin(x[1] * x[2]))
        return sum(abs2, v)
    end
    return f, _start()
end

# `_batch_scatter_for!`, through `Rₕ` on a composite space.
function _build_scatter_for(policy)
    W = gridspace(_mesh(policy), Val(2))
    function f(p)
        u = Rₕ(W, x -> (p[1] * sin(x[1]) + p[2] * x[2], p[3] * x[1] * x[2] + p[4] * cos(x[2])))
        return sum(c -> sum(abs2, parent(c)), Bramble.components(u))
    end
    return f, _start()
end

policy_α(u) = 3 + 1 / (1 + u^2)

# A thin last axis, so `_band_count` is 0 and the bilinear and linear sweeps take their
# point-coloured path. The band cases keep the N x N mesh.
_thin_mesh(policy) = _seeded_mesh((N, 3), policy)

# A diffusion form whose coefficient is averaged from the parameters, the residual the
# sparse Enzyme cells of test/space/autodiff_policies.jl use.
function _diffusion(M)
    W = gridspace(M)
    B = _basis(W)
    function f(p)
        uₕ = _load(W, B, p)
        a = form(W, W, (U, V) -> inner₊(map(c -> policy_α.(c), Mₕ(uₕ)) * ∇ₕ(U), ∇ₕ(V)))
        return sum(abs2, nonzeros(assemble(a)))
    end
    return f, _start()
end

# `_batch_bilinear_band_replay!`, on the N x N mesh.
_build_diffusion(policy) = _diffusion(_mesh(policy))

# `_batch_bilinear_colour_replay!`, on the thin mesh.
_build_colour(policy) = _diffusion(_thin_mesh(policy))

# A linear form whose load is the parameters' field.
function _linear(M)
    W = gridspace(M)
    B = _basis(W)
    function f(p)
        uₕ = _load(W, B, p)
        return sum(abs2, assemble(form(W, v -> innerₕ(uₕ, v))))
    end
    return f, _start()
end

# `_batch_linear_band_sweep!`, on the N x N mesh.
_build_linear(policy) = _linear(_mesh(policy))

# `_batch_linear_colour_sweep!`: the test function's y-difference gives the term a colouring
# stride of 2 along the thin last axis, so `_band_count` is 0 there (a plain load's stride of
# 1 always bands, at 41 points or 3).
function _build_linear_colour(policy)
    W = gridspace(_thin_mesh(policy))
    B = _basis(W)
    function f(p)
        uₕ = _load(W, B, p)
        return sum(abs2, assemble(form(W, v -> innerₕ(uₕ, D₋ᵧ(v)))))
    end
    return f, _start()
end

# The difference engine (a fixed-kernel method of the `_batch_run_bands!` rule, counted
# under `_batch_run_bands_difference`), through `D₋ₓ`.
function _build_difference(policy)
    W = gridspace(_mesh(policy))
    B = _basis(W)
    f(p) = sum(abs2, parent(D₋ₓ(_load(W, B, p))))
    return f, _start()
end

# The average engine (counted under `_batch_run_bands_average`), through `Mₓ` and `Mᵧ`: the
# averaged axis across the bands and along them (the last axis, which the bands cut), whose
# adjoints differ.
function _build_average(policy)
    W = gridspace(_mesh(policy))
    B = _basis(W)
    function f(p)
        u = _load(W, B, p)
        return sum(abs2, parent(Mₓ(u))) + sum(abs2, parent(Mᵧ(u)))
    end
    return f, _start()
end

# The centered average engine (counted under `_batch_run_bands_centered`), through
# `Mcₓ` and `Mcᵧ`, both axes as above.
function _build_centered(policy)
    W = gridspace(_mesh(policy))
    B = _basis(W)
    function f(p)
        u = _load(W, B, p)
        return sum(abs2, parent(Mcₓ(u))) + sum(abs2, parent(Mcᵧ(u)))
    end
    return f, _start()
end

# `_batch_run_bands!`, through the forward shift in direction 1 (`_shift_engine!`): the
# average band under the shift weights, which the fixed `CpuPolyester` average rule does
# not take, but the `CpuThreadTeams` fixed route does.
function _build_run_bands(policy)
    W = gridspace(_mesh(policy))
    B = _basis(W)
    f(p) = sum(abs2, parent(S₊(_load(W, B, p), 1)))
    return f, _start()
end

# A form whose matrix is not symmetric, so a reverse that applied `A` for `Aᵀ` is caught.
_nonsymmetric(W) = form(W, W, (U, V) -> inner₊(∇ₕ(U), ∇ₕ(V)) + innerₕ(U, D₋ᵧ(V)))

# `_batch_mf_bands!`: `mul!` with a matrix-free operator.
function _build_mf(policy)
    W = gridspace(_mesh(policy))
    B = _basis(W)
    op = matrix_free_operator(_nonsymmetric(W))
    function f(p)
        y = zeros(eltype(p), size(op, 1))
        mul!(y, op, parent(_load(W, B, p)))
        return sum(abs2, y)
    end
    return f, _start()
end

# `_batch_broadcast!`: a broadcast assignment between two elements.
function _build_broadcast(policy)
    W = gridspace(_mesh(policy))
    B = _basis(W)
    function f(p)
        v = _load(W, B, p)
        u = element(W, eltype(p))
        u .= v .+ 1.0
        return sum(abs2, parent(u))
    end
    return f, _start()
end

# `_batch_kron_lines!`: `mul!` with a Kronecker operator.
function _build_kron(policy)
    W = gridspace(_mesh(policy))
    B = _basis(W)
    K = kronecker_operator(_nonsymmetric(W))
    function f(p)
        y = zeros(eltype(p), size(K, 1))
        mul!(y, K, parent(_load(W, B, p)))
        return sum(abs2, y)
    end
    return f, _start()
end

# `_batch_csr_spmv!`: the right-hand side of a semidiscretisation.
function _build_csr(policy)
    W = gridspace(_mesh(policy))
    B = _basis(W)
    w = _fixed(W)
    sd = semidiscretize(_nonsymmetric(W), form(W, v -> innerₕ(w, v)))
    rhs = semidiscretize_rhs(sd)
    function f(p)
        du = zeros(eltype(p), ndofs(W))
        rhs(du, B * p, nothing, 0.0)
        return sum(abs2, du)
    end
    return f, _start()
end

# The `_batch_*` hooks, each with the builder that reaches it under `CpuPolyester`. The
# engine entries keep their old hook names and name the counter key of their rule in `rule`.
const CASES = (
    (hook = "_batch_dot", kind = "fixed", build = _build_dot),
    (hook = "_batch_dot_masked", kind = "fixed", build = _build_dot_masked),
    (hook = "_batch_for!", kind = "closure", build = _build_for, team = "_team_for_slabs"),
    (hook = "_batch_axis_for!", kind = "closure", build = _build_axis_for,
        team = "_team_fill_blocks"),
    (hook = "_batch_scatter_for!", kind = "closure", build = _build_scatter_for,
        team = "_team_for_slabs"),
    (hook = "_batch_bilinear_band_replay!", kind = "closure", build = _build_diffusion),
    (hook = "_batch_bilinear_colour_replay!", kind = "closure", build = _build_colour),
    (hook = "_batch_linear_colour_sweep!", kind = "closure", build = _build_linear_colour),
    (hook = "_batch_linear_band_sweep!", kind = "closure", build = _build_linear,
        team = "_team_linear_bands"),
    (hook = "_batch_difference_engine!", kind = "fixed", build = _build_difference,
        rule = "_batch_run_bands_difference"),
    (hook = "_batch_average_engine!", kind = "fixed", build = _build_average,
        rule = "_batch_run_bands_average"),
    (hook = "_batch_centered_average_engine!", kind = "fixed", build = _build_centered,
        rule = "_batch_run_bands_centered"),
    (hook = "_batch_run_bands!", kind = "closure", build = _build_run_bands),
    (hook = "_batch_mf_bands!", kind = "fixed", build = _build_mf),
    (hook = "_batch_broadcast!", kind = "fixed", build = _build_broadcast),
    (hook = "_batch_kron_lines!", kind = "fixed", build = _build_kron),
    (hook = "_batch_csr_spmv!", kind = "fixed", build = _build_csr)
)

# The `CpuThreaded` engine entries checked here, each run under `CpuThreaded` with the builder
# whose call reaches it. `rule = nothing` marks an entry Enzyme differentiates itself under
# `CpuThreaded`, so the case is judged on its gradient alone. `team` names the rule the same
# case enters under `CpuThreadTeams`, where the entry differs from `rule` or `hook`
# (`team_rule`).
const THREADED = (
    (hook = "_run_bands!", kind = "fixed", build = _build_difference, rule = nothing,
        team = "_run_bands_fixed"),
    (hook = "_static_for!", kind = "closure", build = _build_for, team = "_team_for_slabs"),
    (hook = "_static_scatter_for!", kind = "closure", build = _build_scatter_for,
        rule = "_static_for!", team = "_team_for_slabs"),
    (hook = "_static_partials!", kind = "fixed", build = _build_dot, rule = nothing,
        team = "_team_dot"),
    (hook = "_static_band_colour!", kind = "closure", build = _build_diffusion,
        rule = "_threaded_bands_ref!", team = "_team_band_colour!"),
    (hook = "_static_colour!", kind = "closure", build = _build_colour,
        team = "_team_colour!"),
    (hook = "_static_cut_band_colour!", kind = "closure", build = _build_diffusion,
        team = "_team_cut_band_colour!"),
    (hook = "_kron_fused!", kind = "fixed", build = _build_kron, team = "_team_kron_lines"),
    (hook = "_mf_run_bands!", kind = "fixed", build = _build_mf)
)

# `_batch_for!` under a user closure that captures an array and a `Float64`, the shape whose
# by-value call fails Enzyme's calling convention unless `_sweep_for!` passes the kernel
# behind a `Ref`. `rule` names the hook whose rule must be entered.
function _capture(policy, a::A) where {A}
    function f(p)
        v = zeros(eltype(p), N)
        c = a(p)
        _sweep_for!(policy, v, 1:N, i -> c * p[mod1(i, NPARAM)] * sin(i))
        return sum(abs2, v)
    end
    return f, _start()
end

# A constant `Float64`, and one computed from the parameters (a `MixedDuplicated` closure).
_build_const_capture(policy) = _capture(policy, p -> 2.0)
_build_mixed_capture(policy) = _capture(policy, p -> p[1]^2)

# `_capture`'s shape for the scatter sweep: a tuple-valued kernel over an array and a
# `Float64` computed from the parameters.
function _build_scatter_capture(policy)
    function f(p)
        a, b = zeros(eltype(p), N), zeros(eltype(p), N)
        c = p[1]^2
        Bramble._sweep_scatter_for!(policy, (a, b), 1:N,
            i -> (c * p[mod1(i, NPARAM)] * sin(i), c * cos(i)))
        return sum(abs2, a) + sum(abs2, b)
    end
    return f, _start()
end

# A closure that reads the vector `_batch_for!` writes, nonlinearly and times a parameter: the
# reverse pass must see `v` as it was before the call.
function _build_reads_v(policy)
    function f(p)
        v = [p[mod1(i, NPARAM)] * i / N for i in 1:N]
        _sweep_for!(policy, v, 1:N, i -> sin(v[i]) * v[i] * p[1])
        return sum(abs2, v)
    end
    return f, _start()
end

# `_batch_mf_bands!` with the form's coefficient computed from the parameters: the reverse
# reaches the coefficient through the plan's form.
function _build_mf_coef(policy)
    W = gridspace(_mesh(policy))
    B = _basis(W)
    x = parent(_fixed(W))
    function f(p)
        κ = _load(W, B, p)
        op = matrix_free_operator(form(W, W, (U, V) -> inner₊(Mₕ(κ) * ∇ₕ(U), ∇ₕ(V))))
        y = zeros(eltype(p), size(op, 1))
        mul!(y, op, x)
        return sum(abs2, y)
    end
    return f, _start()
end

# A fused matrix-free product whose coefficient is held by reference in `κ * U`, not copied
# as `Mₕ(κ)` copies. `κ` is scaled by `_KAPPA` so the term it enters dominates `y`, and it is
# overwritten after `mul!`: a reverse that replays the parts after that (no parts tape) then
# misses the coefficient's derivative by far more than `TOL`.
const _KAPPA = 1e4
function _build_mf_overwrite_coef(policy)
    W = gridspace(_mesh(policy))
    B = _basis(W)
    B2 = reverse(B; dims = 1)
    function f(p)
        κ = _load(W, _KAPPA .* B, p)
        x = B2 * p
        op = matrix_free_operator(form(W, W,
            (U, V) -> innerₕ(κ * U, V) + inner₊(∇ₕ(U), ∇ₕ(V)) + innerₕ(U, D₋ᵧ(V))))
        y = zeros(eltype(p), size(op, 1))
        mul!(y, op, x)
        parent(κ) .= 0
        return sum(abs2, y)
    end
    return f, _start()
end

# The per-unit matrix-free walk, which an operator without a fused plan takes: an action
# sink through the bilinear replay hooks, banded on the N x N mesh and coloured on the thin
# one. No public operator lacks a plan on one mesh, so the walk is called directly.
function _unit_action(M)
    W = gridspace(M)
    B = _basis(W)
    a = _nonsymmetric(W)
    policy = Bramble.execution_policy(W)
    function f(p)
        y = zeros(eltype(p), ndofs(W))
        x = parent(_load(W, B, p))
        Bramble._mf_apply_parts!(policy, Bramble.ActionSink(y, x, one(eltype(p)), nothing), W,
            W, a.ast)
        return sum(abs2, y)
    end
    return f, _start()
end
_build_unit_band(policy) = _unit_action(_mesh(policy))
_build_unit_colour(policy) = _unit_action(_thin_mesh(policy))

# The per-unit band walk with `x` overwritten after it, the sink's `α` a parameter: the
# derivative in `α` reads `x`, which the reverse must take from the rule's own copy.
function _build_unit_overwrite_x(policy)
    W = gridspace(_mesh(policy))
    B = _basis(W)
    a = form(W, W, (U, V) -> inner₊(∇ₕ(U), ∇ₕ(V)) + innerₕ(U, D₋ᵧ(V)))
    function f(p)
        y = zeros(eltype(p), ndofs(W))
        x = B * p
        s = Bramble.ActionSink(y, x, p[1], nothing)
        Bramble._mf_apply_parts!(policy, s, W, W, a.ast)
        x .= 0
        return sum(abs2, y)
    end
    return f, _start()
end

# `_batch_mf_bands!` with a scalar parameter in the form, the operator built in `f`: its
# derivative sits in the AST itself, not in an array. With `overwrite`, `x` (a function of
# the parameters too) is overwritten after the product.
function _mf_scalar(policy, overwrite::Bool)
    W = gridspace(_mesh(policy))
    B = _basis(W)
    function f(p)
        op = matrix_free_operator(
            form(W, W, (U, V) -> p[1] * inner₊(∇ₕ(U), ∇ₕ(V)) + innerₕ(U, D₋ᵧ(V))))
        x = B * p
        y = zeros(eltype(p), size(op, 1))
        mul!(y, op, x)
        overwrite && (x .= 0)
        return sum(abs2, y)
    end
    return f, _start()
end
_build_mf_scalar_param(policy) = _mf_scalar(policy, false)
_build_mf_overwrite_x(policy) = _mf_scalar(policy, true)

# `_batch_kron_lines!` with the coefficients and `β` computed from the parameters: the
# five-argument `mul!`, `α K x + β y`.
function _build_kron_scaled(policy)
    W = gridspace(_mesh(policy))
    B = _basis(W)
    K = kronecker_operator(_nonsymmetric(W))
    w = parent(_fixed(W))
    function f(p)
        y = w .* p[4]
        mul!(y, K, parent(_load(W, B, p)), p[1]^2, p[2])
        return sum(abs2, y)
    end
    return f, _start()
end

# `_batch_csr_spmv!` with the matrix values computed from the parameters, through the
# right-hand side's product on the pattern `semidiscretize_rhs` builds.
function _build_csr_values(policy)
    W = gridspace(_mesh(policy))
    B = _basis(W)
    A0 = assemble(_nonsymmetric(W))
    csr = Bramble._rhs_csr(policy, Val(false), A0)
    C = randn(MersenneTwister(SEED + 1), nnz(A0), NPARAM)
    function f(p)
        A = SparseMatrixCSC(size(A0)..., A0.colptr, A0.rowval, nonzeros(A0) .* (C * p))
        du = zeros(eltype(p), ndofs(W))
        Bramble._rhs_spmv!(du, A, csr, parent(_load(W, B, p)))
        return sum(abs2, du)
    end
    return f, _start()
end

# `_batch_kron_lines!` and `_kron_fused!` on an operator built inside `f` (gpena/Bramble.jl#1583):
# a banded `D₋ₓ` line on axis 1 beside an identity line, so the factors carry shadows. `g`
# varies along axis 1 only and comes from the parameters, so the factors' own values depend on
# them, not only the scalar coefficients.
function _build_kron_inside(policy)
    ns = (9, 7)
    W = gridspace(_seeded_mesh(ns, policy))
    B = randn(MersenneTwister(SEED), ns[1], NPARAM)
    x = sin.(1:ndofs(W))
    function f(p::AbstractVector{T}) where {T}
        g = element(W, T)
        parent(g) .= vec(repeat(1 .+ 0.1 .* (B * p), 1, ns[2]))
        a = form(W, W, (U, V) -> p[1] * innerₕ(g * D₋ₓ(U), V) + p[2]^2 * innerₕ(U, V))
        K = kronecker_operator(a)
        y = zeros(T, size(K, 1))
        mul!(y, K, x)
        return sum(abs2, y)
    end
    return f, _start()
end

# `_build_kron_inside` with a term that has no coefficient, written first (gpena/Bramble.jl#1593):
# its leaf has no scale beside two that hold one, so the build's loop over the leaves must still
# see a single scale type.
function _build_kron_bare(policy)
    ns = (9, 7)
    W = gridspace(_seeded_mesh(ns, policy))
    B = randn(MersenneTwister(SEED), ns[1], NPARAM)
    x = sin.(1:ndofs(W))
    function f(p::AbstractVector{T}) where {T}
        g = element(W, T)
        parent(g) .= vec(repeat(1 .+ 0.1 .* (B * p), 1, ns[2]))
        a = form(W, W,
            (U, V) -> innerₕ(D₋ᵧ(U), V) + p[1] * innerₕ(g * D₋ₓ(U), V) + p[2]^2 * innerₕ(U, V))
        K = kronecker_operator(a)
        y = zeros(T, size(K, 1))
        mul!(y, K, x)
        return sum(abs2, y)
    end
    return f, _start()
end

# Scatter destinations that share memory. The primal writes `A[i] = g₁` and then `A[i] = g₂`, so
# only the last component reaches the result and the first gets no cotangent. The third pair
# is two objects over one buffer.
function _build_scatter_alias(policy)
    function f(p)
        A = zeros(eltype(p), 6)
        Bramble._sweep_scatter_for!(policy, (A, A), 1:6, i -> (p[1] * i, p[2] * i))
        return sum(abs2, A)
    end
    return f, _start()
end

function _build_scatter_alias_cart(policy)
    function f(p)
        A = zeros(eltype(p), 2, 3)
        Bramble._sweep_scatter_for!(policy, (A, A), CartesianIndices(A),
            I -> (p[1] * I[1], p[2] * I[2]))
        return sum(abs2, A)
    end
    return f, _start()
end

# Scatter destinations over one buffer, the closure reading that buffer: the reverse adds the
# read's cotangent to the buffer's shadow, which only the written entries' clearing may precede.
function _build_scatter_alias_reads(policy)
    function f(p)
        A = zeros(eltype(p), 6)
        A .= p[3] .* (1:6) .+ p[4]
        Bramble._sweep_scatter_for!(policy, (A, A), 1:6, i -> (p[1] * A[i], p[2] * A[i]))
        return sum(abs2, A)
    end
    return f, _start()
end

function _build_scatter_alias_view(policy)
    function f(p)
        A = zeros(eltype(p), 6)
        Bramble._sweep_scatter_for!(policy, (A, vec(reshape(A, 2, 3))), 1:6,
            i -> (p[1] * i, p[2] * i))
        return sum(abs2, A)
    end
    return f, _start()
end

# Scatter destinations the masked reverse cannot judge: a view by an index vector and a wrapper
# that is no strided array, over one buffer, and a complex array beside its `reinterpret` as
# reals, whose elements differ in size. Reverse throws an `ArgumentError` under the fixed rules
# (`throws`), where it would give a wrong gradient; `CpuSerial` and `CpuThreaded` differentiate
# the store loop itself and need no check.
struct _Wrapped{T} <: AbstractVector{T}
    data::Vector{T}
end
Base.size(w::_Wrapped) = size(w.data)
Base.getindex(w::_Wrapped, i::Int) = w.data[i]
Base.setindex!(w::_Wrapped, v, i::Int) = (w.data[i] = v)
Base.dataids(w::_Wrapped) = Base.dataids(w.data)

function _build_scatter_alias_index(policy)
    function f(p)
        A = zeros(eltype(p), 6)
        Bramble._sweep_scatter_for!(policy, (A, view(A, collect(1:6))), 1:6,
            i -> (p[1] * i, p[2] * i))
        return sum(abs2, A)
    end
    return f, _start()
end

function _build_scatter_alias_wrapped(policy)
    function f(p)
        A = zeros(eltype(p), 6)
        Bramble._sweep_scatter_for!(policy, (A, _Wrapped(A)), 1:6, i -> (p[1] * i, p[2] * i))
        return sum(abs2, A)
    end
    return f, _start()
end

function _build_scatter_alias_sizes(policy)
    function f(p)
        A = zeros(Complex{eltype(p)}, 3)
        # Every other real: point `i` writes the real part of `A[i]` alone, never an entry of
        # another point's, so no two threads store to one address.
        R = view(reinterpret(eltype(p), A), 1:2:5)
        Bramble._sweep_scatter_for!(policy, (A, R), 1:3,
            i -> (complex(p[1] * i, p[2] * i), p[3] * i))
        return sum(abs2, A)
    end
    return f, _start()
end

const CAPTURES = (
    (hook = "_batch_for_const_capture", kind = "closure", build = _build_const_capture,
        rule = "_batch_for!", team = "_team_for_slabs"),
    (hook = "_batch_for_mixed_capture", kind = "closure", build = _build_mixed_capture,
        rule = "_batch_for!", team = "_team_for_slabs"),
    (hook = "_batch_for_reads_v", kind = "closure", build = _build_reads_v,
        rule = "_batch_for!", team = "_team_for_slabs"),
    (hook = "_batch_mf_bands_coef", kind = "closure", build = _build_mf_coef,
        rule = "_batch_mf_bands!"),
    (hook = "_batch_mf_unit_band", kind = "closure", build = _build_unit_band,
        rule = "_batch_bilinear_band_replay!"),
    (hook = "_batch_mf_unit_colour", kind = "closure", build = _build_unit_colour,
        rule = "_batch_bilinear_colour_replay!"),
    (hook = "_batch_mf_scalar_param", kind = "closure", build = _build_mf_scalar_param,
        rule = "_batch_mf_bands!"),
    (hook = "_batch_mf_overwrite_x", kind = "closure", build = _build_mf_overwrite_x,
        rule = "_batch_mf_bands!"),
    (hook = "_batch_mf_unit_overwrite_x", kind = "closure", build = _build_unit_overwrite_x,
        rule = "_batch_bilinear_band_replay!"),
    (hook = "_batch_kron_scaled", kind = "fixed", build = _build_kron_scaled,
        rule = "_batch_kron_lines!"),
    (hook = "_batch_csr_values", kind = "fixed", build = _build_csr_values,
        rule = "_batch_csr_spmv!"),
    (hook = "_batch_kron_inside", kind = "fixed", build = _build_kron_inside,
        rule = "_batch_kron_lines!"),
    (hook = "_batch_kron_bare", kind = "fixed", build = _build_kron_bare,
        rule = "_batch_kron_lines!"),
    (hook = "_batch_mf_overwrite_coef", kind = "closure", build = _build_mf_overwrite_coef,
        rule = "_batch_mf_bands!"),
    (hook = "_batch_scatter_alias", kind = "closure", build = _build_scatter_alias,
        rule = "_batch_scatter_for!", team = "_team_for_slabs"),
    (hook = "_batch_scatter_alias_cart", kind = "closure", build = _build_scatter_alias_cart,
        rule = "_batch_scatter_for!", team = "_team_fill_blocks"),
    (hook = "_batch_scatter_alias_reads", kind = "closure", build = _build_scatter_alias_reads,
        rule = "_batch_scatter_for!", team = "_team_for_slabs"),
    (hook = "_batch_scatter_alias_view", kind = "closure", build = _build_scatter_alias_view,
        rule = "_batch_scatter_for!", team = "_team_for_slabs"),
    (hook = "_batch_scatter_alias_index", kind = "closure", build = _build_scatter_alias_index,
        rule = "_batch_scatter_for!", team = "_team_for_slabs", throws = ArgumentError),
    (hook = "_batch_scatter_alias_wrapped", kind = "closure",
        build = _build_scatter_alias_wrapped, rule = "_batch_scatter_for!",
        team = "_team_for_slabs", throws = ArgumentError),
    (hook = "_batch_scatter_alias_sizes", kind = "closure", build = _build_scatter_alias_sizes,
        rule = "_batch_scatter_for!", team = "_team_for_slabs", throws = ArgumentError)
)

# An element broadcast whose operand is overwritten after it: the reverse must read `κ` as
# the broadcast did, though `κ` reaches the rule inside a `Broadcasted`.
function _build_broadcast_overwrite(policy)
    W = gridspace(_mesh(policy))
    B = _basis(W)
    B2 = reverse(B; dims = 1)
    function f(p)
        κ = _load(W, B, p)
        w = _load(W, B2, p)
        u = element(W, eltype(p))
        u .= κ .* w
        parent(κ) .= 0
        return sum(abs2, parent(u))
    end
    return f, _start()
end

# A ghost-space difference after `update_ghosts!`, with conormal relations: the band engines
# take the relations' `_FacetFix` pairs as `Active` tuples (`_run_bands!` under `CpuThreaded`).
const _CONORMAL_K = [2.0 1.0; 1.0 2.0]
function _conormal(u)
    return (:xmin => ∂ₙ(u; K = _CONORMAL_K) => 1.0,
        :xmax => u + ∂ₙ(u; K = _CONORMAL_K) => x -> x[2],
        :ymin => ∂ₙ(u; K = _CONORMAL_K) => 0.0,
        :ymax => 2.0 * u + ∂ₙ(u; K = _CONORMAL_K) => 1.0)
end
function _ghost(policy, op!::F) where {F}
    Random.seed!(11)
    Ω = mesh(domain(interval(0.0, 1.0) × interval(0.0, 2.0)), (9, 11), (false, false);
        backend = backend(policy = policy))
    C = constrained(gridspace(Ω; ghosts = :boundary), _conormal)
    n = 99
    B, w = randn(MersenneTwister(2), n, NPARAM), randn(MersenneTwister(3), n)
    function f(p)
        v = update_ghosts!(GhostVector(C, B * p), C)
        o = zeros(eltype(p), n)
        op!(o, v, Val(1))
        return sum(w .* o .^ 2)
    end
    return f, [0.4, -0.3, 0.8, 1.2]
end
_build_ghost_backward(policy) = _ghost(policy, Bramble.backward_finite_difference!)
_build_ghost_star(policy) = _ghost(policy, Bramble.forward_star_difference!)

# The matrix-free product of a polygon-space ghost form on a real `x` taken from the
# parameters. The octagon's walk is cut (`!whole`), so a threaded policy runs it in bands:
# `CpuThreaded` in one region (`_ghost_mf_walk_band!` under `_spawn_bands!`), `CpuPolyester`
# and the team in three (`_ghost_mf_cut!`), the walk's under `_mf_run_bands!`. The operator
# is built inside `f`: a product writes its padded buffers, which Enzyme tracks only when
# `f` allocates them.
const _OCTAGON = [(1.0, 0.0), (3.0, 0.0), (4.0, 1.0), (4.0, 3.0), (3.0, 4.0), (1.0, 4.0),
    (0.0, 3.0), (0.0, 1.0)]
function _build_ghost_mf(policy)
    Bramble._seed_mesh1d_rng!(SEED)
    Ω = try
        mesh(domain(interval(-1.0, 5.0) × interval(-1.0, 5.0), :P => polygon(_OCTAGON)),
            (19, 19), (false, false); backend = backend(policy = policy))
    finally
        Bramble._unseed_mesh1d_rng!()
    end
    U, W = polygon_spaces(Ω, :P, x -> 1 + x[1] - 2x[2])
    a = form(U, W, (u, v) -> innerₕ(-Δₕ(u), v))
    a.walk.whole && error("the ghost walk is whole: the case would not cut it in bands")
    B = randn(MersenneTwister(SEED), ndofs(U), NPARAM)
    function f(p)
        op = matrix_free_operator(a)
        y = zeros(eltype(p), size(op, 1))
        mul!(y, op, B * p)
        return sum(abs2, y)
    end
    return f, _start()
end

# The cases test/ext/enzyme_threaded_ext.jl runs under `CpuThreaded` besides `THREADED`, each
# naming the `CpuThreaded` rule it must enter, or `nothing` where Enzyme differentiates the
# runner itself: operands overwritten after the call, `Active` scalars, the ghost operators'
# tuples, a scalar in a matrix-free form, and the reductions of `_threaded_dot_line` and
# `_threaded_dot_masked`, which the team enters as `_team_dot` and `_team_dot_masked`.
const THREADED_CASES = (
    (hook = "_threaded_broadcast_overwrite", kind = "fixed",
        build = _build_broadcast_overwrite, rule = "_static_bands!", team = "_team_bands!"),
    (hook = "_threaded_unit_overwrite_x", kind = "closure", build = _build_unit_overwrite_x,
        rule = "_threaded_bands_ref!", team = "_team_band_colour!"),
    (hook = "_threaded_kron_scaled", kind = "fixed", build = _build_kron_scaled,
        rule = "_kron_fused!", team = "_team_kron_lines"),
    (hook = "_threaded_ghost_backward", kind = "fixed", build = _build_ghost_backward,
        rule = nothing, team = "_run_bands!"),
    (hook = "_threaded_ghost_star", kind = "fixed", build = _build_ghost_star,
        rule = nothing, team = "_run_bands!"),
    (hook = "_threaded_mf_scalar_param", kind = "closure", build = _build_mf_scalar_param,
        rule = "_mf_run_bands!"),
    (hook = "_threaded_nested_shift", kind = "fixed", build = _build_run_bands,
        rule = nothing, team = "_run_bands_fixed"),
    (hook = "_threaded_nested_kron", kind = "fixed", build = _build_kron_scaled,
        rule = "_kron_fused!", team = "_team_kron_lines"),
    (hook = "_threaded_kron_inside", kind = "fixed", build = _build_kron_inside,
        rule = "_kron_fused!", team = "_team_kron_lines"),
    (hook = "_threaded_kron_bare", kind = "fixed", build = _build_kron_bare,
        rule = "_kron_fused!", team = "_team_kron_lines"),
    (hook = "_threaded_ghost_mf", kind = "fixed", build = _build_ghost_mf,
        rule = "_spawn_bands!", team = "_mf_run_bands!"),
    (hook = "_threaded_dot_line", kind = "fixed", build = _build_dot_line,
        rule = nothing, team = "_team_dot"),
    (hook = "_threaded_dot_masked", kind = "fixed", build = _build_dot_masked,
        rule = nothing, team = "_team_dot_masked"),
    # A `Float64` beside an array in the `Broadcasted`: by value, the team's call fails
    # Enzyme's calling convention, so it crosses behind a `Ref` as `CpuThreaded`'s does.
    (hook = "_team_broadcast_scalar", kind = "fixed", build = _build_broadcast,
        rule = "_static_bands!", team = "_team_bands!"),
    # Sweep kernels capturing an array and a `Float64`, constant or from the parameters: the
    # team's runners take them behind a `Ref`, as `CpuThreaded`'s do.
    (hook = "_team_for_const_capture", kind = "closure", build = _build_const_capture,
        rule = "_static_for!", team = "_team_for_slabs"),
    (hook = "_team_for_mixed_capture", kind = "closure", build = _build_mixed_capture,
        rule = "_static_for!", team = "_team_for_slabs"),
    (hook = "_team_scatter_capture", kind = "closure", build = _build_scatter_capture,
        rule = "_static_for!", team = "_team_for_slabs"),
    # The rows of `semidiscretize_rhs`'s CSR product, called directly: the nested modes
    # would share one `SemidiscretizeRHS`'s buffers between threads. Team only:
    # `CpuThreaded` keeps that product serial (`_rhs_csr`).
    (hook = "_team_csr_spmv", kind = "fixed", build = _build_csr_values,
        rule = "_team_csr_spmv!", team = "_team_csr_spmv!"),
    # Scatter destinations over one buffer: only the last writer of an entry gets its cotangent.
    (hook = "_threaded_scatter_alias", kind = "closure", build = _build_scatter_alias,
        rule = "_static_for!", team = "_team_for_slabs"),
    (hook = "_threaded_scatter_alias_cart", kind = "closure",
        build = _build_scatter_alias_cart, rule = "_static_bands!",
        team = "_team_fill_blocks"),
    (hook = "_threaded_scatter_alias_reads", kind = "closure",
        build = _build_scatter_alias_reads, rule = "_static_for!", team = "_team_for_slabs"),
    (hook = "_threaded_scatter_alias_view", kind = "closure",
        build = _build_scatter_alias_view, rule = "_static_for!", team = "_team_for_slabs"),
    (hook = "_threaded_scatter_alias_index", kind = "closure",
        build = _build_scatter_alias_index, rule = "_static_for!", team = "_team_for_slabs",
        throws = ArgumentError),
    (hook = "_threaded_scatter_alias_wrapped", kind = "closure",
        build = _build_scatter_alias_wrapped, rule = "_static_for!", team = "_team_for_slabs",
        throws = ArgumentError),
    (hook = "_threaded_scatter_alias_sizes", kind = "closure",
        build = _build_scatter_alias_sizes, rule = "_static_for!", team = "_team_for_slabs",
        throws = ArgumentError)
)

# Three summands assembled into one matrix on a 9 x 9 non-uniform mesh, the coefficient from
# the parameters. Off `CpuSerial`, Enzyme reverse fails here ("Illegal replace ficticious
# phi" in `_allocate_walked`) unless that function tests the policy before it compares
# `ast === form.ast`.
function _build_three_summands(policy)
    W = gridspace(_seeded_mesh((9, 9), policy))
    B = randn(MersenneTwister(SEED), ndofs(W), 3)
    function f(p::AbstractVector{T}) where {T}
        κ = element(W, T)
        parent(κ) .= 2.0 .+ B * p
        a = form(W, W,
            (U, V) -> inner₊(κ * ∇ₕ(U), ∇ₕ(V)) + innerₕ(κ * U, V) + innerₕ(κ * U, 0.5 * D₋ᵧ(V)))
        return sum(abs2, nonzeros(assemble(a)))
    end
    return f, [0.5 + 0.3 * sin(k) for k in 1:3]
end

# The biharmonic form `innerₕ(Δₕ(Δₕ(u)), Δₕ(Δₕ(v)))`, whose stencils run past 32 entries, with
# the parameters in its coefficient (gpena/Bramble.jl#1575). Reverse mode only, as the
# three-summand case.
function _build_biharmonic(policy)
    W = gridspace(_seeded_mesh((9, 8), policy))
    function f(p::AbstractVector{T}) where {T}
        a = form(W, W, (U, V) -> p[1] * innerₕ(Δₕ(Δₕ(U)), Δₕ(Δₕ(V))) + p[2]^2 * innerₕ(U, V))
        return sum(abs2, nonzeros(assemble(a)))
    end
    return f, [0.7, 1.3]
end

# The three-summand and biharmonic assemblies under each threaded policy, reverse modes only (its forward
# mode is wrong under every policy, gpena/Bramble.jl#1124), with the bilinear rule each
# policy must enter. test/ext/enzyme_threaded_ext.jl runs them.
const ASSEMBLY_REVERSE_CASES = (
    (hook = "_threaded_three_summands", kind = "closure", build = _build_three_summands,
        rule = "_threaded_bands_ref!", policy = :CpuThreaded),
    (hook = "_batch_three_summands", kind = "closure", build = _build_three_summands,
        rule = "_batch_bilinear_band_replay!", policy = :CpuPolyester),
    (hook = "_team_three_summands", kind = "closure", build = _build_three_summands,
        rule = "_team_band_colour!", policy = :CpuThreadTeams),
    (hook = "_threaded_biharmonic", kind = "closure", build = _build_biharmonic,
        rule = "_threaded_bands_ref!", policy = :CpuThreaded),
    (hook = "_batch_biharmonic", kind = "closure", build = _build_biharmonic,
        rule = "_batch_bilinear_band_replay!", policy = :CpuPolyester),
    (hook = "_team_biharmonic", kind = "closure", build = _build_biharmonic,
        rule = "_team_band_colour!", policy = :CpuThreadTeams)
)

# `jacobian!` of a `JacobianForm` whose two coefficients are refilled from `Mₕ(U)`, on a
# seeded non-uniform 13 x 17 mesh (gpena/Bramble.jl#1405). The value band writes two
# arrays, `β` and the coefficient's values, and the reverse must carry both cotangents.
# ForwardDiff cannot run `jacobian!` itself, whose `β` holds the backend's `Float64`, so a
# dual parameter takes the Jacobian of the residual `A(u) u` instead, as
# test/form/assembled_jacobian.jl's oracle does, on a serial space over the same nodes.
const _JF_DIMS = (13, 17)
_jf_α(s) = 3 + 1 / (1 + s^2)
_jf_flux(W, ax, ay) = form(W, W, (U, V) -> inner₊((ax * ∇ₕ(U)[1], ay * ∇ₕ(U)[2]), ∇ₕ(V)))

function _jf_residual(W, x)
    T = eltype(x)
    u = element(W, T)
    parent(u) .= x
    Mx, My, ax, ay = element(W, T), element(W, T), element(W, T), element(W, T)
    Mₓ!(Mx, u)
    Mᵧ!(My, u)
    ax .= _jf_α.(My)
    ay .= _jf_α.(Mx)
    return assemble(_jf_flux(W, ax, ay)) * x
end

function _build_jacobian_form(policy)
    W = gridspace(_seeded_mesh(_JF_DIMS, policy))
    Wᵣ = gridspace(_seeded_mesh(_JF_DIMS, CpuSerial()))
    B = _basis(W)
    function f(p::AbstractVector{Float64})
        ax, ay = element(W, 0.0), element(W, 0.0)
        jf = jacobian_form(_jf_flux(W, ax, ay), ax => (U -> Mₕ(U)[2], _jf_α),
            ay => (U -> Mₕ(U)[1], _jf_α))
        J = jacobian_prototype(jf)
        jacobian!(J, jf, B * p)
        return sum(abs2, nonzeros(J))
    end
    f(p::AbstractVector) = sum(abs2, ForwardDiff.jacobian(x -> _jf_residual(Wᵣ, x), B * p))
    return f, _start()
end

# A band writing two arrays, `out` and `z`, and reading `x` across its band edge. The
# shadows of `z` and `x` already hold a cotangent when the band's reverse runs: a task copy
# that drops it, or a merge that counts it once per task, gives a wrong gradient.
function _two_array_band!(out, z, x, n::Int, b::Int)
    for i in Bramble._band_range(Base.OneTo(length(out)), n, b)
        xl = x[max(i - 1, 1)]
        z[i] = x[i]^2 + xl
        out[i] = sin(x[i]) * xl
    end
    return nothing
end

function _build_two_array_band(policy)
    C = randn(MersenneTwister(SEED + 2), 37, NPARAM)
    function f(p)
        x = C * p
        z, out = zeros(eltype(p), 37), zeros(eltype(p), 37)
        Bramble._run_bands!(policy, _two_array_band!, out, z, x)
        return sum(abs2, out) + sum(abs2, z) + sum(x .^ 3)
    end
    return f, _start()
end

# `_sweep_scatter_for!` over a `CartesianIndices` (gpena/Bramble.jl#1584): the threaded
# policies send it to the band runners with the `_ScatterTo` destination, which the rules must
# unwrap to its two arrays. `b` also reads `p` through the index, so the cotangents of both
# arrays reach `p`.
function _build_scatter_axis(policy)
    idxs = CartesianIndices((17, 11))
    function f(p)
        a, b = zeros(eltype(p), 17, 11), zeros(eltype(p), 17, 11)
        Bramble._sweep_scatter_for!(policy, (a, b), idxs,
            I -> (p[1] * sin(I[1] * I[2]) + p[2] * I[1],
                p[3] * cos(I[2]) * I[1] + p[mod1(I[1], NPARAM)] * I[2]^2))
        return sum(abs2, a) + sum(abs2, b)
    end
    return f, _start()
end

# Bands writing two arrays (gpena/Bramble.jl#1405), each through `_run_bands!`'s rules under
# `CpuThreaded` (`_static_bands!`) and the team (`_run_bands!`), and a scatter over a
# `CartesianIndices` (`_static_bands!`, `_team_fill_blocks`). test/ext/enzyme_threaded_ext.jl
# and test/ext/enzyme_threadteams_ext.jl run them.
const TWO_ARRAY_CASES = (
    (hook = "jacobian! form", kind = "closure", build = _build_jacobian_form,
        rule = "_static_bands!", team = "_run_bands!"),
    (hook = "two-array band", kind = "closure", build = _build_two_array_band,
        rule = "_static_bands!", team = "_run_bands!"),
    (hook = "scatter over CartesianIndices", kind = "closure", build = _build_scatter_axis,
        rule = "_static_bands!", team = "_team_fill_blocks")
)

# The rule `c` must enter under `CpuThreadTeams`: its `team` field, else its `rule`, else
# its `hook`, as `run_child` defaults it.
team_rule(c) = get(c, :team, get(c, :rule, c.hook))

function case(hook::AbstractString)
    for c in (CASES..., THREADED..., CAPTURES..., THREADED_CASES..., ASSEMBLY_REVERSE_CASES...,
        TWO_ARRAY_CASES...)
        c.hook == hook && return c
    end
    throw(ArgumentError("no Enzyme case for hook \"$hook\""))
end

_clean(text) = first(filter(isprint, text), ERROR_CHARS)

# The first line of an Enzyme error, then where it failed: the method named after "Failure
# within method:", the custom-rule complaint, and the first frame of its stack. A long
# message is cut at `ERROR_CHARS` characters otherwise inside boilerplate.
function _summary(err)
    lines = filter(!isempty, strip.(split(sprint(showerror, err), '\n')))
    parts = [first(lines)]
    i = findfirst(==("Failure within method:"), lines)
    i === nothing || push!(parts, "in " * first(split(lines[i + 1], "(")))
    i = findfirst(startswith("Custom rule"), lines)
    i === nothing || push!(parts, lines[i])
    i = findfirst(==("Stacktrace:"), lines)
    i === nothing || i + 2 > length(lines) ||
        push!(parts, "at " * join(lines[(i + 1):(i + 2)], " "))
    return _clean(join(parts, " | "))
end

_relerr(g, ref) = maximum(abs, g .- ref) / max(maximum(abs, ref), floatmin(Float64))

function _di(mode::Symbol)
    AutoEnzyme(;
        mode = Enzyme.set_runtime_activity(mode === :forward ? Enzyme.Forward : Enzyme.Reverse),
        function_annotation = Enzyme.Const)
end

# Each mode sits behind a `Val` (`_gradient`, `_batch`, `_mode_run`): Enzyme compiles a
# derivative when the call to it is inferred, so with `mode` a runtime `Symbol` one mode of
# `evaluate` compiled every mode's derivative of `f`.
_gradient(f, x, mode::Symbol) = _gradient(f, x, Val(mode))
function _gradient(f, x, ::Val{:reverse})
    return Enzyme.gradient(Enzyme.set_runtime_activity(Enzyme.Reverse), Enzyme.Const(f), x)[1]
end
_gradient(f, x, ::Val{M}) where {M} = DI.gradient(f, _di(M), x)

# Distinct tangents of the parameters, one per lane of `:batch_forward`.
_batch_tangents(x) = ntuple(k -> randn(MersenneTwister(SEED + k), length(x)), BATCH_WIDTH)

# Each lane's derivative and the oracle's value for it: a directional derivative of `f` for
# `:batch_forward`, a cotangent times the gradient for `:batch_reverse`.
_batch(f, x, ref, mode::Symbol) = _batch(f, x, ref, Val(mode))
function _batch(f, x, ref, ::Val{:batch_forward})
    seeds = _batch_tangents(x)
    r = Enzyme.autodiff(Enzyme.set_runtime_activity(Enzyme.Forward), Enzyme.Const(f),
        Enzyme.BatchDuplicated(copy(x), seeds))
    return [[d] for d in values(first(r))], [[dot(ref, s)] for s in seeds]
end
function _batch(f, x, ref, ::Val{:batch_reverse})
    g!(y, p) = (y[1] = f(p); nothing)
    dys = ntuple(k -> [BATCH_COTANGENTS[k]], BATCH_WIDTH)
    dxs = ntuple(_ -> zero(x), BATCH_WIDTH)
    Enzyme.autodiff(Enzyme.set_runtime_activity(Enzyme.Reverse), Enzyme.Const(g!),
        Enzyme.Const, Enzyme.BatchDuplicated(zeros(1), dys),
        Enzyme.BatchDuplicated(copy(x), dxs))
    return collect(dxs), [c .* ref for c in BATCH_COTANGENTS]
end

# `:nested_reverse` and `:nested_forward`: the reverse or forward gradient taken inside a
# user's `Threads.@threads` loop, once per iteration, where a `:static` loop cannot start and
# the threaded entries run their bands in order (`_static_or_serial`).
function _nested(f, x, ref, mode::Symbol)
    base = mode === :nested_reverse ? :reverse : :forward
    got = Vector{Any}(undef, 2)
    Threads.@threads for k in 1:2
        got[k] = _gradient(f, x, base)
    end
    return got, [ref, ref]
end

# How many times a rule for `hook` has been entered: one table in Bramble, filled by both
# Enzyme extensions.
_rule_entries(hook::AbstractString) = Bramble._rule_entries(Symbol(hook))

# The cases test/ext/enzyme_threaded_ext.jl and test/ext/enzyme_polyester_ext.jl share, each
# a function of the parameters `p` and a `policy` that the two files differentiate under
# `CpuThreaded` and `CpuPolyester` against ForwardDiff under `CpuSerial` (`gradients`).

const DIMS = (11, 9)

# The worst relative error of Enzyme under `policy` against ForwardDiff under `CpuSerial`,
# per mode: reverse, forward, and the batch modes `batch_modes` (two width-3 ones by default).
function gradients(f, p, policy; batch_modes = BATCH_MODES)
    ref = ForwardDiff.gradient(q -> f(q, CpuSerial()), p)
    fp = q -> f(q, policy)
    rev = Enzyme.gradient(set_runtime_activity(Enzyme.Reverse), Const(fp), p)[1]
    fwd = Enzyme.gradient(set_runtime_activity(Enzyme.Forward), Const(fp), p)[1]
    batch = map(batch_modes) do mode
        got, want = _batch(fp, p, ref, mode)
        return maximum(_relerr(g, w) for (g, w) in zip(got, want))
    end
    return (_relerr(rev, ref), _relerr(fwd, ref), batch...)
end

# Bands that reach one array through two arguments (gpena/Bramble.jl#1598). Each task writes
# the array through one argument and reads it back through the other, so its cotangent is
# right only if the task's shadow copies keep the two one array.
#
# `z` twice; `z` beside a tuple holding it; `out` as an input too; `g`, plain data in a
# vector, which is `z`'s own cotangent array; `g` as `out`'s cotangent array, whole in every
# band; and `g` and `z` in two vectors that one vector shadows.
@noinline function _alias_twice_band!(out, z, zr, x, n, b)
    for i in Bramble._band_range(Base.OneTo(length(out)), n, b)
        @inbounds z[i] = x[i]^2
        @inbounds out[i] = zr[i] * x[i]
    end
    return nothing
end
@noinline function _alias_nested_band!(out, z, zs, x, n, b)
    zr, zq = zs
    for i in Bramble._band_range(Base.OneTo(length(out)), n, b)
        @inbounds z[i] = x[i]^2
        @inbounds out[i] = (zr[i] + zq[i]) * x[i]
    end
    return nothing
end
@noinline function _alias_out_band!(out, o, x, n, b)
    for i in Bramble._band_range(Base.OneTo(length(out)), n, b)
        @inbounds out[i] = x[i]^2
        @inbounds out[i] = o[i] * x[i]
    end
    return nothing
end
@noinline function _alias_data_band!(out, z, gs, x, n, b)
    g = gs[1]
    for i in Bramble._band_range(Base.OneTo(length(out)), n, b)
        @inbounds z[i] = x[i]^2 + g[i]
        @inbounds out[i] = z[i] * x[i]
    end
    return nothing
end
@noinline function _alias_out_data_band!(out, gs, x, n, b)
    g = gs[1]
    for i in Bramble._band_range(Base.OneTo(length(out)), n, b)
        t = zero(eltype(out))
        for j in eachindex(g)
            @inbounds t += g[j] * x[j]
        end
        @inbounds out[i] = i * t
    end
    return nothing
end
@noinline function _alias_container_band!(out, gss, zs, x, n, b)
    g, z = gss[1][1], zs[1]
    for i in Bramble._band_range(Base.OneTo(length(out)), n, b)
        @inbounds out[i] = g[i] * z[i] * x[i]
    end
    return nothing
end
# `zs = [z]` and `gss = [[g]]`, made by the caller so that it chooses their shadows.
_alias_twice!(p, o, zs, gss, x) = (z = zs[1]; Bramble._run_bands!(p, _alias_twice_band!, o, z, z, x); nothing)
_alias_nested!(p, o, zs, gss, x) = (z = zs[1]; Bramble._run_bands!(p, _alias_nested_band!, o, z, (z, z), x); nothing)
_alias_out!(p, o, zs, gss, x) = (Bramble._run_bands!(p, _alias_out_band!, o, o, x); nothing)
_alias_data!(p, o, zs, gss, x) = (Bramble._run_bands!(p, _alias_data_band!, o, zs[1], gss[1], x); nothing)
_alias_out_data!(p, o, zs, gss, x) = (Bramble._run_bands!(p, _alias_out_data_band!, o, gss[1], x); nothing)
_alias_container!(p, o, zs, gss, x) = (Bramble._run_bands!(p, _alias_container_band!, o, gss, zs, x); nothing)

# Each band with the array whose cotangent `g` is: 1 for `out`, 2 for `z`.
const ALIASED_BANDS = ((_alias_twice!, 2), (_alias_nested!, 2), (_alias_out!, 2),
    (_alias_data!, 2), (_alias_out_data!, 1), (_alias_container!, 2))

# The aliased bands whose derivative under `policy` is further than `TOL` from ForwardDiff's
# under `CpuSerial`, as `(band, mode, relerr)`; empty when every one is right. The parameters
# are the values of `out`, `z` and `x` before the call, stacked, and the results those of
# `out` and `z` after it. Reverse runs at widths 1 and 2, forward at width 1. In reverse `g`
# is the first lane's cotangent array of `out` or `z` itself, which runtime activity marks as
# constant data where it is its own shadow.
function aliased_band_failures(policy)
    n = 13
    rng = MersenneTwister(SEED)
    vals = ntuple(_ -> randn(rng, n), 3)
    v = reduce(vcat, vals)
    seeds, tangent = ntuple(_ -> randn(rng, 2n), 2), randn(rng, 3n)
    parts(w) = ntuple(k -> w[((k - 1) * n + 1):(k * n)], length(w) ÷ n)
    failures = Tuple{Symbol, Symbol, Float64}[]
    for (band!, owner) in ALIASED_BANDS
        # The values `g` holds.
        data = parts(seeds[1])[owner]
        function serial(w)
            o, z, x = parts(w)
            band!(CpuSerial(), o, [z], [[data]], x)
            return vcat(o, z)
        end
        refs = map(s -> ForwardDiff.gradient(w -> dot(s, serial(w)), v), seeds)
        function reversed(lanes, dup)
            o, z, x = map(copy, vals)
            ds = map(s -> (parts(s)..., zeros(n)), lanes)
            g = ds[1][owner]
            d_zs = map(d -> [d[2]], ds)
            # `g` is its own shadow in every lane. Where it is `z`'s cotangent too, the first
            # lane's `[g]` and `[z]` share one shadow vector.
            d_gss = ntuple(w -> w == 1 && owner == 2 ? [d_zs[1]] : [[g]], length(ds))
            Enzyme.autodiff(set_runtime_activity(Enzyme.Reverse), Const(band!), Const,
                Const(policy), dup(o, map(d -> d[1], ds)), dup([z], d_zs), dup([[g]], d_gss),
                dup(x, map(d -> d[3], ds)))
            return map(d -> reduce(vcat, d), ds)
        end
        one = reversed(seeds[1:1], (a, d) -> Duplicated(a, only(d)))
        two = reversed(seeds, BatchDuplicated)
        o, z, x = map(copy, vals)
        d_o, d_z, d_x = parts(tangent)
        Enzyme.autodiff(set_runtime_activity(Enzyme.Forward), Const(band!), Const,
            Const(policy), Duplicated(o, d_o), Duplicated([z], [d_z]), Const([[data]]),
            Duplicated(x, d_x))
        fwd = ForwardDiff.derivative(h -> serial(v .+ h .* tangent), 0.0)
        errs = (reverse = _relerr(only(one), refs[1]), batch_reverse = maximum(map(_relerr, two, refs)),
            forward = _relerr(vcat(d_o, d_z), fwd))
        for (mode, err) in pairs(errs)
            err <= TOL || push!(failures, (nameof(band!), mode, err))
        end
    end
    return failures
end

# The spacing a family passes the engine, built from the spacings `s` of one axis.
_spacing(::Val{:none}, s) = nothing
_spacing(::Val{:vector}, s) = s
_spacing(::Val{:view}, s) = view(s, 2:length(s))

# Seeded data for `_engine_case` on axis `D`: base spacings, two spacing directions, base
# field, a field direction and the weights of the second sum.
function _engine_data(D::Int)
    rng = MersenneTwister(1)
    n, len = DIMS[D], prod(DIMS)
    return (0.1 .+ rand(rng, n), randn(rng, n), randn(rng, n), randn(rng, len),
        randn(rng, len), randn(rng, len))
end

# Two differences into one reused buffer, the field and the spacings both from `p`: `p[1]`
# and `p[2]` move the spacings of axis `D`, `p[3]` and `p[4]` the field. A rule that leaves
# the overwritten output's cotangent in place gives a wrong gradient.
function _engine_case(p, policy, dir, kind, ::Val{D}, data) where {D}
    s0, s1, s2, x0, x1, c = data
    s = s0 .* (1 .+ 0.1 .* (p[1] .* s1 .+ p[2] .* s2))
    h = _spacing(kind, s)
    x = x0 .+ p[3] .* x1 .+ p[4]^2 .* c
    out = zeros(eltype(p), length(x0))
    _difference_engine!(policy, out, x, h, DIMS, dir, Val(D))
    first_sum = sum(abs2, out)
    _difference_engine!(policy, out, x .* x, h, DIMS, dir, Val(D))
    return first_sum + sum(out .* c)
end

# A spacing and a field built from `p`, each a plain vector or a view into a longer one,
# and two differences into one buffer with the vector or the view's parent changed in place
# between them. `EnzymeRules.overwritten` misses a write to a view's parent, so a rule that
# trusted it alone would read the changed values in the reverse pass.
_view_part(::Val{:view}, full) = view(full, 2:length(full))
_view_part(::Val{:vector}, full) = full[2:end]
_view_owner(::Val{:view}, full, v) = full
_view_owner(::Val{:vector}, full, v) = v

function _view_data()
    rng = MersenneTwister(1)
    n, len = DIMS[1], prod(DIMS)
    return (0.1 .+ rand(rng, n + 1), randn(rng, len + 1), randn(rng, len + 1),
        randn(rng, len))
end

function _view_case(p, policy, hk::Val, xk::Val, data)
    s0, x0, x1, c = data
    sfull = s0 .* (1 .+ 0.1 .* p[2])
    h = _view_part(hk, sfull)
    xfull = x0 .+ p[3] .* x1
    x = _view_part(xk, xfull)
    out = zeros(eltype(p), length(c))
    _difference_engine!(policy, out, x, h, DIMS, Backward(), Val(1))
    r = sum(abs2, out)
    xp = _view_owner(xk, xfull, x)
    xp .= xp .^ 2 .* p[3]
    _view_owner(hk, sfull, h) .*= (1 + p[1]^2)
    _difference_engine!(policy, out, x, h, DIMS, Backward(), Val(1))
    return r + sum(out .* c)
end

# Spacing and field kinds: both vectors, a view spacing, a view field.
const _VIEW_KINDS = ((Val(:vector), Val(:vector)), (Val(:view), Val(:vector)),
    (Val(:vector), Val(:view)))

# `D̃` and `Dc` as functions of the mesh points `x` of axis `D` (gpena/Bramble.jl#1062): the
# engines take the raw spacings, `h₁ = x₂ - x₁` as the mesh caches it, and average them
# per point. Both routes of `_run_bands!`'s rule: the difference engine (the fixed route)
# and the accumulating engine the vector operators run (the closure route).
const STAR_FAMILIES = (Star(), Centered())

function _points_case(x, policy, dir, ::Val{D}, data) where {D}
    u, c = data
    h = [x[2] - x[1]; diff(x)]
    out = zeros(eltype(x), length(u))
    _difference_engine!(policy, out, u, h, DIMS, dir, Val(D))
    first_sum = sum(out .* c)
    fill!(out, 0)
    Bramble._run_bands!(policy, Bramble._difference_band!, out, u, h, DIMS, dir, Val(D),
        Bramble._AddScaled(-1))
    return first_sum + sum(abs2, out)
end

# `divₕ!` and `divcₕ!` on a non-uniform 2D mesh, the two components `B₁ p` and `B₂ p`. Both
# directions add into one output, so a reverse that cleared the output's cotangent after
# the first direction's adjoint, or lost the sign, would give a wrong gradient; 1D, with
# one direction, would not tell.
function _divergence_space(policy)
    return gridspace(_seeded_mesh((11, 9), policy))
end
const _DIV_B = (randn(MersenneTwister(8), 99, 4), randn(MersenneTwister(9), 99, 4))
const _DIV_C = randn(MersenneTwister(10), 99)
function _divergence_case(p, W, op)
    T = eltype(p)
    u₁, u₂, v = element(W, T), element(W, T), element(W, T)
    parent(u₁) .= _DIV_B[1] * p
    parent(u₂) .= _DIV_B[2] * p .^ 2
    op(v, (u₁, u₂))
    return sum(abs2, parent(v)) + sum(parent(v) .* _DIV_C)
end

# `v[i] = f(i)` into one reused vector, over a stepped range, an index vector and the whole
# vector. The last two closures read `v` itself, nonlinearly and times a parameter, so the
# reverse pass must see `v` as it was before each call.
function _for_case(p, policy)
    v = zeros(eltype(p), 23)
    _sweep_for!(policy, v, 1:2:23, i -> p[1] * sin(i) + p[2]^2 * i)
    first_sum = sum(abs2, v)
    _sweep_for!(policy, v, [5, 1, 9, 2, 17, 4], i -> p[3] * cos(i) * p[1])
    _sweep_for!(policy, v, 1:2:23, i -> p[1] * v[i]^2)
    _sweep_for!(policy, v, 1:23, i -> sin(v[i]) * v[i] + p[4] * i)
    return first_sum + sum(abs2, v)
end

# A user closure capturing an array and a `Float64`: one taken from the parameters, one
# constant, and the constant behind a `Ref`.
function _closure_case(p, policy, ::Val{:active})
    a = p[1]^2
    v = zeros(eltype(p), 17)
    _sweep_for!(policy, v, 1:17, i -> a * p[mod1(i, 4)] * i)
    return sum(abs2, v)
end

function _closure_case(p, policy, ::Val{:constant})
    a = 2.0
    v = zeros(eltype(p), 17)
    _sweep_for!(policy, v, 1:17, i -> a * p[mod1(i, 4)] * i)
    return sum(abs2, v)
end

function _closure_case(p, policy, ::Val{:ref})
    r = Ref(2.0)
    v = zeros(eltype(p), 17)
    _sweep_for!(policy, v, 1:17, i -> r[] * p[mod1(i, 4)] * i)
    return sum(abs2, v)
end

"""
    evaluate(c; policy, mode, rule) -> NamedTuple

Run one mode of the case `c` under `policy` and compare its derivative with the ForwardDiff
oracle, lane by lane for a batch mode (`:di_gap`: with direct Enzyme's, to `DI_TOL`). Returns
`status` (`"ok"` within `TOL`, `"wrong"` otherwise, `"throws"` when the mode raises,
`"bypassed"` when a batch mode under a threaded policy never entered the hook's rule),
`relerr` (the worst lane's), the first `error` text, and `entered`, whether `rule` (the
case's own by default) ran during this mode. A `nothing` rule names no rule to enter, a
runner Enzyme differentiates itself: the mode is judged on `status` alone and `entered` is
true.
"""
function evaluate(c; policy, mode::Symbol,
        rule::Union{Nothing, AbstractString} = get(c, :rule, c.hook))
    modes = (MODES..., BATCH_MODES..., NESTED_MODES..., DI_GAP...)
    mode in modes || throw(ArgumentError("mode must be one of $modes, got :$mode"))
    f, x = c.build(policy)
    haskey(c, :throws) && return _evaluate_throws(c, f, x, policy, mode)
    ref = DI.gradient(f, AutoForwardDiff(), x)
    entries = rule === nothing ? 0 : _rule_entries(rule)
    got, want = try
        _mode_run(f, x, ref, Val(mode))
    catch err
        err isa InterruptException && rethrow()
        return (status = "throws", relerr = NaN, error = _summary(err), entered = false)
    end
    r = maximum(_relerr(g, w) for (g, w) in zip(got, want))
    ran = rule === nothing || _rule_entries(rule) > entries
    entered = !(mode in (BATCH_MODES..., NESTED_MODES...)) || policy isa CpuSerial || ran
    tol = mode in DI_GAP ? DI_TOL : TOL
    status = !(isfinite(r) && r <= tol) ? "wrong" : entered ? "ok" : "bypassed"
    return (status = status, relerr = r, error = "", entered = ran)
end

# A case with a `throws` field: every reverse mode under a fixed rule (`CpuPolyester`,
# `CpuThreadTeams`) must throw that exception type, and no wrong gradient may come back.
# Forward needs no check, and the other policies run the store loop, as `CpuSerial` does.
function _evaluate_throws(c, f, x, policy, mode::Symbol)
    reverse_mode = mode in (:reverse, :di_reverse, :batch_reverse, :di_gap)
    reverse_mode && !(policy isa CpuSerial || policy isa Bramble.CpuThreaded) ||
        return (status = "ok", relerr = 0.0, error = "", entered = true)
    got = try
        _mode_run(f, x, x, Val(mode))
        nothing
    catch err
        err isa InterruptException && rethrow()
        err
    end
    got isa c.throws && return (status = "ok", relerr = 0.0, error = "", entered = true)
    return (status = "wrong", relerr = NaN, entered = false,
        error = got === nothing ? "no $(c.throws) thrown" : _summary(got))
end

_mode_run(f, x, ref, ::Val{M}) where {M} = ([_gradient(f, x, Val(M))], [ref])
_mode_run(f, x, ref, ::Val{:di_gap}) = (
    [_gradient(f, x, Val(:di_reverse))], [_gradient(f, x, Val(:reverse))])
_mode_run(f, x, ref, m::Val{:batch_forward}) = _batch(f, x, ref, m)
_mode_run(f, x, ref, m::Val{:batch_reverse}) = _batch(f, x, ref, m)
_mode_run(f, x, ref, ::Val{:nested_reverse}) = _nested(f, x, ref, :nested_reverse)
_mode_run(f, x, ref, ::Val{:nested_forward}) = _nested(f, x, ref, :nested_forward)

_policy(p::Symbol) = getfield(Bramble, p)()
_policy(p) = p

"""
    check(hook; policy = CpuPolyester(), modes = MODES) -> Nothing

Throw unless every mode of the case for `hook` returns `"ok"` under `policy`. `hook` is a
string or a `Symbol`; `policy` an execution policy or the `Symbol` naming one.
"""
function check(hook::AbstractString; policy = CpuPolyester(), modes = MODES)
    c = case(hook)
    p = _policy(policy)
    for mode in modes
        r = evaluate(c; policy = p, mode)
        r.status == "ok" || error("$hook under $(nameof(typeof(p))), mode :$mode: " *
              "$(r.status), relerr $(r.relerr). $(r.error)")
    end
    return nothing
end
check(hook::Symbol; kwargs...) = check(String(hook); kwargs...)
# An entry of `CASES`, `THREADED` or `CAPTURES` itself.
check(c::NamedTuple; kwargs...) = check(c.hook; kwargs...)

# --- Cases in child processes ------------------------------------------------------- #
#
# One case's Enzyme compile can peak near 7 GB, and compiled code stays resident, so a test
# file that runs many cases runs each in a child Julia process of its own, under julia_slot's
# 10 GB cap. The child takes the parent's project, thread count and optimisation level, loads
# Enzyme through a temporary environment and this file, and prints one `CASE_RESULT` line per
# mode: the hook, the mode, the status, the relative error and whether the rule ran.

const HARNESS_PATH = @__FILE__
const ENZYME_TOML = "[deps]\nEnzyme = \"7da242da-08ed-463a-9acd-ee780be4f1d9\"\n"

# The source of one child: its Enzyme environment, this file, then one line per mode.
function _child_source(hook::AbstractString, modes, policy::Symbol,
        rule::Union{Nothing, AbstractString})
    return """
        _e = mktempdir()
        write(joinpath(_e, "Project.toml"), $(repr(ENZYME_TOML)))
        push!(LOAD_PATH, _e)
        using Bramble, Polyester, ThreadTeams, Enzyme, ForwardDiff
        Base.include(Main, $(repr(HARNESS_PATH)))
        for m in $(repr(Tuple(modes)))
            r = EnzymePolicyCases.evaluate(EnzymePolicyCases.case($(repr(hook)));
                policy = getfield(Bramble, $(repr(policy)))(), mode = m, rule = $(repr(rule)))
            println("CASE_RESULT ", $(repr(hook)), " ", m, " ", r.status, " ", r.relerr, " ",
                r.entered)
            isempty(r.error) || println("CASE_ERROR ", m, ": ", r.error)
            flush(stdout)
        end
        """
end

"""
    run_child(hook, modes; policy, rule) -> (exitcode, results)

Run the case for `hook` in a child Julia process, every mode of `modes` in turn, under the
policy named `policy`, with the parent's project, thread count and `--optimize`. `results`
maps each mode the child reported to `(status, relerr, entered)`. A mode the child did not
reach is missing. When the child exits non-zero, dies on a signal or leaves a mode out, it
warns with its exit code, its signal and the last 2000 characters of its output, and each
mode that raised prints its error, so a CI log names the failure. The exit code returned is
the child's own: a killed child can return 0 with modes missing. Bounds checking follows the
parent unless `check_bounds` (`"yes"`, `"no"`) overrides it.
"""
function run_child(hook::AbstractString, modes; policy::Symbol,
        rule::Union{Nothing, AbstractString} = get(case(hook), :rule, hook),
        check_bounds = nothing)
    opt = max(Base.JLOptions().opt_level, 0)
    julia = Base.julia_cmd()
    src = _child_source(hook, modes, policy, rule)
    cb = check_bounds === nothing ? `` : `--check-bounds=$check_bounds`
    cmd = `$julia $cb --startup-file=no --project=$(Base.active_project()) --threads=$(Threads.nthreads()) --optimize=$opt -e $src`
    out = IOBuffer()
    p = run(pipeline(ignorestatus(cmd); stdout = out, stderr = out))
    text = String(take!(out))
    results = Dict{Symbol, @NamedTuple{status::Symbol, relerr::Float64, entered::Bool}}()
    for line in split(text, '\n')
        startswith(line, "CASE_RESULT ") || continue
        # Read from the end: a hook's name may hold spaces ("jacobian! form").
        mode, status, relerr, entered = last(split(line), 4)
        results[Symbol(mode)] = (status = Symbol(status), relerr = parse(Float64, relerr),
            entered = parse(Bool, entered))
    end
    if p.exitcode != 0 || p.termsignal != 0 || any(m -> !haskey(results, Symbol(m)), modes)
        tail = last(text, 2000)
        @warn "child for $hook $(Tuple(modes)): exit code $(p.exitcode), signal $(p.termsignal)" tail
    end
    for line in split(text, '\n')
        startswith(line, "CASE_ERROR ") && @warn "child for $hook under $policy, $(line[12:end])"
    end
    return p.exitcode, results
end

"""
    run_isolated(hook, modes; policy, separate = (), rule) -> (exitcodes, results)

`run_child` for `hook`, all `modes` in one child, or one child per mode when `hook` is in
`separate` (a case whose modes together peak above 7 GB). Returns every child's exit code
and the results of all of them.
"""
function run_isolated(hook::AbstractString, modes; policy::Symbol, separate = (),
        rule::Union{Nothing, AbstractString} = get(case(hook), :rule, hook),
        check_bounds = nothing)
    groups = hook in separate ? [(m,) for m in modes] : [Tuple(modes)]
    codes = Int[]
    results = Dict{Symbol, @NamedTuple{status::Symbol, relerr::Float64, entered::Bool}}()
    for g in groups
        # A child that passed in an earlier run on the same tree is read back from
        # BRAMBLE_CASE_CACHE, a folder the caller names per commit; CI leaves it unset.
        file = _cache_file(policy, hook, g, check_bounds)
        cached = file === nothing ? nothing : _read_cached(file, g)
        if cached !== nothing
            println(stderr, "    – $policy $hook  $(join(g, ", "))  (passed earlier)")
            push!(codes, 0)
            merge!(results, cached)
            continue
        end
        # A line when each child starts and one when it ends, on stderr, so a long run's log
        # shows how far it has got: `⋯` started, `✓` passed, `✗` failed with each mode's status.
        println(stderr, "    ⋯ $policy $hook  $(join(g, ", "))")
        flush(stderr)
        t = time()
        code, got = run_child(hook, g; policy, rule, check_bounds)
        push!(codes, code)
        merge!(results, got)
        secs = round(Int, time() - t)
        ok = code == 0 && all(m -> haskey(got, m) && got[m].status == :ok && got[m].entered, g)
        if ok
            println(stderr, "    ✓ $policy $hook  $(join(g, ", "))  $secs s")
        else
            status = join(("$m=$(haskey(got, m) ? got[m].status : :missing)" for m in g), ", ")
            println(stderr, "    ✗ $policy $hook  $status  exit $code  $secs s")
        end
        flush(stderr)
        ok && file !== nothing && write(file,
            join(("$m $(got[m].relerr) $(got[m].entered)" for m in g), '\n'))
    end
    return codes, results
end

function _cache_file(policy, hook, modes, check_bounds)
    dir = get(ENV, "BRAMBLE_CASE_CACHE", "")
    isempty(dir) && return nothing
    mkpath(dir)
    return joinpath(dir, "$policy-$(strip(hook, '!'))-$(join(modes, '+'))-cb$(something(check_bounds, "default"))")
end

# Only passed children are written, so a file holds an `:ok` result for every mode.
function _read_cached(file, modes)
    isfile(file) || return nothing
    got = Dict{Symbol, @NamedTuple{status::Symbol, relerr::Float64, entered::Bool}}()
    for line in eachline(file)
        mode, relerr, entered = split(line)
        got[Symbol(mode)] = (status = :ok, relerr = parse(Float64, relerr),
            entered = parse(Bool, entered))
    end
    return all(m -> haskey(got, m), modes) ? got : nothing
end

end # module
