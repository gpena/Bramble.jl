module ExtEnzymeThreadedExtTests

# BrambleEnzymeExt's rules for the `CpuThreaded` engine entries (gpena/Bramble.jl#369).
# Enzyme is not in test/Project.toml: load it first, through a temporary environment
# (test/ext/enzyme_policy_cases.jl says how), with at least 2 threads. Without it the file
# runs nothing.
#
# Every derivative is checked against ForwardDiff, on seeded non-uniform spacings, and the
# entry's rule must have run: Enzyme cannot differentiate the entries' `Threads.@threads`
# loops itself (with the rules deleted, Enzyme 0.13.220 aborts in LLVM verification), so a
# route around the rule would abort. The small cases run here, against
# ForwardDiff through the `CpuSerial` path; the cases of test/ext/enzyme_policy_cases.jl run
# in child processes (`run_isolated`), against ForwardDiff under `CpuThreaded`.

using Test
using Bramble
using Bramble: CpuSerial, CpuThreaded, Star, Forward, Backward, Centered,
               CrossWeighted, _difference_engine!, _sweep_for!, _sweep_scatter_for!, D₋ₓ,
               restrict_to
using ForwardDiff
using SparseArrays: nonzeros
using Random
using ThreadTeams
using Base.ScopedValues: @with
using ..TestUtils: _have

const RUN_ENZYME = _have(:Enzyme) && Threads.nthreads() >= 2
RUN_ENZYME && @eval using Enzyme
RUN_ENZYME && include(joinpath(@__DIR__, "enzyme_policy_cases.jl"))

const TOL = 1e-10
const DIMS = (11, 9)

_relerr(g, ref) = maximum(abs, g .- ref) / max(maximum(abs, ref), floatmin(Float64))

# How many times the rule for `hook` has run.
_entries(hook::Symbol) = Base.get_extension(Bramble, :BrambleEnzymeExt)._rule_entries(hook)

# The worst relative error of Enzyme under `CpuThreaded` against ForwardDiff under
# `CpuSerial`, per mode: reverse, forward, and the two width-3 batch modes of
# enzyme_policy_cases.jl. `Enzyme.Forward`, since `Forward` is Bramble's stencil direction.
function _gradients(f, p)
    ref = ForwardDiff.gradient(q -> f(q, CpuSerial()), p)
    fp = q -> f(q, CpuThreaded())
    rev = Enzyme.gradient(set_runtime_activity(Enzyme.Reverse), Const(fp), p)[1]
    fwd = Enzyme.gradient(set_runtime_activity(Enzyme.Forward), Const(fp), p)[1]
    batch = map(EnzymePolicyCases.BATCH_MODES) do mode
        got, want = EnzymePolicyCases._batch(fp, p, ref, mode)
        return maximum(_relerr(g, w) for (g, w) in zip(got, want))
    end
    return (_relerr(rev, ref), _relerr(fwd, ref), batch...)
end

const STENCILS = ((Backward(), Val(:none)), (Backward(), Val(:vector)),
    (Star(), Val(:vector)), (Centered(), Val(:vector)), (CrossWeighted(), Val(:vector)))

_spacing(::Val{:none}, s) = nothing
_spacing(::Val{:vector}, s) = s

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
    return gridspace(EnzymePolicyCases._seeded_mesh((11, 9), policy))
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

# The same three captures in a tuple-valued kernel scattered into two vectors.
_capture(p, ::Val{:active}) = (a = p[1]^2; i -> a * p[mod1(i, 4)] * i)
_capture(p, ::Val{:constant}) = (a = 2.0; i -> a * p[mod1(i, 4)] * i)
_capture(p, ::Val{:ref}) = (r = Ref(2.0); i -> r[] * p[mod1(i, 4)] * i)
function _scatter_case(p, policy, kind)
    k = _capture(p, kind)
    v, w = zeros(eltype(p), 17), zeros(eltype(p), 17)
    _sweep_scatter_for!(policy, (v, w), 1:17, i -> (k(i), sin(i) * k(i)^2))
    return sum(abs2, v) + sum(w)
end

# A banded broadcast whose tree mixes an array with a `Float64` (`2.0 .* u`), into a
# `VectorElement` and through `2.0 * Mₕ(u)`, the shape `inner₊(2.0 * Mₕ(κ) * ∇ₕ(U), ∇ₕ(V))`
# builds. By value, such a `Broadcasted` fails Enzyme's calling convention at the
# `_static_bands!` rule, so the call site passes it behind a `Ref`. `spaces` holds a
# non-uniform grid space per policy, `B` a fixed basis.
function _broadcast_case(p, policy, spaces, B)
    W = policy isa CpuThreaded ? spaces[2] : spaces[1]
    u = element(W, eltype(p))
    parent(u) .= 1.0 .+ B * p
    v = element(W, eltype(p))
    v .= 2.0 .* u .+ u .^ 2
    m = 2.0 * Mₕ(u)
    return sum(abs2, parent(v)) + sum(c -> sum(abs2, parent(c)), m)
end

# One mesh per policy, each from the same seed, so both have the same nodes.
function _broadcast_spaces()
    Ω = domain(interval(0.0, 1.0) × interval(0.0, 1.0))
    return map((Serial(), Parallel())) do policy
        Bramble._seed_mesh1d_rng!(1)
        try
            gridspace(mesh(Ω, DIMS, (false, false); backend = backend(; policy)))
        finally
            Bramble._unseed_mesh1d_rng!()
        end
    end
end

# Complex data on the seeded non-uniform grid space of `_broadcast_spaces`: a complex element
# filled through a broadcast, then a complex vector swept by a closure reading the element,
# reduced to a real number. Enzyme differentiates the real parameters `p` through complex
# intermediates.
const NCOMPLEX = prod(DIMS)
const COMPLEX_C = randn(MersenneTwister(5), ComplexF64, NCOMPLEX)
const COMPLEX_W = randn(MersenneTwister(6), ComplexF64, NCOMPLEX)

function _complex_case(p, policy, spaces)
    W = policy isa CpuThreaded ? spaces[2] : spaces[1]
    u = element(W, Complex{eltype(p)})
    parent(u) .= p[1] .* COMPLEX_C .+ p[2]^2 .* COMPLEX_C .^ 2
    v = zeros(Complex{eltype(p)}, NCOMPLEX)
    _sweep_for!(policy, v, 1:NCOMPLEX, i -> parent(u)[i] * COMPLEX_C[i] + p[1] * im * i)
    return real(sum(COMPLEX_W .* v)) + sum(abs2, parent(u))
end

# A coefficient from `p` inside the interior and infinite on the boundary, under a backward
# difference of its restriction to the interior, on a seeded 7 x 6 non-uniform mesh per
# policy. The tap off the region is zeroed: scaled by zero, `Inf * 0` made the matrix, and
# the gradient, NaN (gpena/Bramble.jl#1307).
const RESTRICT_DIMS = (7, 6)
const RESTRICT_B = randn(MersenneTwister(7), prod(RESTRICT_DIMS), 2)

function _restrict_spaces()
    Ω = domain(interval(0.0, 1.0) × interval(0.0, 1.0))
    return map((Serial(), Parallel())) do policy
        Bramble._seed_mesh1d_rng!(1)
        try
            gridspace(mesh(Ω, RESTRICT_DIMS, (false, false); backend = backend(; policy)))
        finally
            Bramble._unseed_mesh1d_rng!()
        end
    end
end

function _restrict_case(p, policy, spaces)
    W = policy isa CpuThreaded ? spaces[2] : spaces[1]
    nx, ny = RESTRICT_DIMS
    inside = vec([1 < i < nx && 1 < j < ny for i in 1:nx, j in 1:ny])
    κ = element(W, eltype(p))
    parent(κ) .= ifelse.(inside, 2.0 .+ RESTRICT_B * p, Inf)
    a = form(W, W, (u, v) -> innerₕ(D₋ₓ(restrict_to(:interior, κ * u)), v))
    return sum(abs2, nonzeros(assemble(a)))
end

# Runs `hook`'s case of enzyme_policy_cases.jl under `policy` in child processes
# (`run_isolated`) and checks every mode: the child exited cleanly, reported the mode,
# matched ForwardDiff and entered the rule the case names.
function _check_children(hook, modes; separate = (), policy = :CpuThreaded,
        check_bounds = nothing, rule = get(EnzymePolicyCases.case(hook), :rule, hook))
    codes, results = EnzymePolicyCases.run_isolated(hook, modes; policy, separate, rule,
        check_bounds)
    @test all(==(0), codes)
    for m in modes
        @test haskey(results, m)
        haskey(results, m) || continue
        @test results[m].status == :ok
        @test results[m].entered
    end
    return nothing
end

# One difference with the field and the spacing both built from `p`, then both overwritten
# after the call. The reverse pass must read them as they were: a tape that trusted
# `EnzymeRules.overwritten` for these arrays would differentiate zeros and ones.
function _overwritten_case(p, policy, data)
    s0, s1, _, x0, x1, _ = data
    s = s0 .* (1 .+ 0.1 .* p[1] .* s1)
    x = x0 .+ p[2] .* x1
    out = zeros(eltype(p), length(x0))
    _difference_engine!(policy, out, x, s, DIMS, Backward(), Val(1))
    r = sum(abs2, out)
    fill!(x, 0)
    fill!(s, 1)
    return r
end

@testset "Enzyme rules under CpuThreaded" begin
    if RUN_ENZYME
        @testset "Difference engine, reused output" begin
            p = [0.3, -0.2, 0.5, 0.7]
            for D in 1:2
                data = _engine_data(D)
                for (dir, kind) in STENCILS
                    n, m = _entries(:_run_bands_fixed), _entries(:_run_bands!)
                    case = (q, pol) -> _engine_case(q, pol, dir, kind, Val(D), data)
                    @test all(<=(TOL), _gradients(case, p))
                    @test _entries(:_run_bands_fixed) > n
                    @test _entries(:_run_bands!) == m
                end
            end
        end

        @testset "D̃ and Dc in the mesh points, reverse" begin
            for D in 1:2, dir in STAR_FAMILIES

                rng = MersenneTwister(3)
                x = cumsum(0.1 .+ rand(rng, DIMS[D]))
                data = (randn(rng, prod(DIMS)), randn(rng, prod(DIMS)))
                f = (y, pol) -> _points_case(y, pol, dir, Val(D), data)
                grad(pol) = Enzyme.gradient(set_runtime_activity(Enzyme.Reverse),
                    Const(y -> f(y, pol)), x)[1]
                n, m = _entries(:_run_bands_fixed), _entries(:_run_bands!)
                got = grad(CpuThreaded())
                @test _entries(:_run_bands_fixed) > n
                @test _entries(:_run_bands!) > m
                ref = grad(CpuSerial())
                @test _relerr(got, ref) <= TOL
                @test _relerr(ref, ForwardDiff.gradient(y -> f(y, CpuSerial()), x)) <= TOL
            end
        end

        @testset "Divergences, reverse" begin
            p = [0.3, -0.2, 0.5, 0.7]
            for op in (Bramble.divₕ!, Bramble.divcₕ!)
                grad(W) = Enzyme.gradient(set_runtime_activity(Enzyme.Reverse),
                    Const(q -> _divergence_case(q, W, op)), p)[1]
                Ws = _divergence_space(CpuSerial())
                n, m = _entries(:_run_bands_fixed), _entries(:_run_bands!)
                got = grad(_divergence_space(CpuThreaded()))
                @test _entries(:_run_bands_fixed) == n
                @test _entries(:_run_bands!) > m
                ref = grad(Ws)
                @test _relerr(got, ref) <= TOL
                fd = ForwardDiff.gradient(q -> _divergence_case(q, Ws, op), p)
                @test _relerr(ref, fd) <= TOL
            end
        end

        @testset "Band: input overwritten after the call" begin
            data = _engine_data(1)
            n = _entries(:_run_bands_fixed)
            case = (q, pol) -> _overwritten_case(q, pol, data)
            @test all(<=(TOL), _gradients(case, [0.3, -0.6]))
            @test _entries(:_run_bands_fixed) > n
        end

        @testset "Views changed between calls" begin
            data = _view_data()
            for (hk, xk) in _VIEW_KINDS
                n = _entries(:_run_bands_fixed)
                case = (q, pol) -> _view_case(q, pol, hk, xk, data)
                @test all(<=(TOL), _gradients(case, [0.3, -0.2, 0.7]))
                @test _entries(:_run_bands_fixed) > n
            end
        end

        @testset "Closure sweep reading its output" begin
            p = [0.3, -0.2, 0.5, 0.7]
            n = _entries(:_static_for!)
            @test all(<=(TOL), _gradients(_for_case, p))
            @test _entries(:_static_for!) > n
        end

        @testset "Broadcast mixing an array and a scalar" begin
            p = [0.3, -0.2, 0.5, 0.7]
            spaces = _broadcast_spaces()
            B = randn(MersenneTwister(2), prod(DIMS), length(p))
            n = _entries(:_static_bands!)
            @test all(<=(TOL), _gradients((q, pol) -> _broadcast_case(q, pol, spaces, B), p))
            @test _entries(:_static_bands!) > n
        end

        @testset "Complex data on a non-uniform grid space" begin
            p = [0.6, -0.9]
            spaces = _broadcast_spaces()
            case = (q, pol) -> _complex_case(q, pol, spaces)
            ref = ForwardDiff.gradient(q -> case(q, CpuSerial()), p)
            @test all(>(1e-3), abs.(ref))
            n = _entries(:_static_for!)
            @test all(<=(TOL), _gradients(case, p))
            @test _entries(:_static_for!) > n
        end

        @testset "Inf coefficient, shifted restriction" begin
            p = [0.6, -0.9]
            spaces = _restrict_spaces()
            case = (q, pol) -> _restrict_case(q, pol, spaces)
            ref = ForwardDiff.gradient(q -> case(q, CpuSerial()), p)
            @test all(isfinite, ref) && all(>(1e-3), abs.(ref))
            @test all(<=(TOL), _gradients(case, p))
        end

        @testset "Closure capture shapes" begin
            p = [0.3, -0.2, 0.5, 0.7]
            for kind in (Val(:active), Val(:constant), Val(:ref))
                n = _entries(:_static_for!)
                @test all(<=(TOL), _gradients((q, pol) -> _closure_case(q, pol, kind), p))
                @test _entries(:_static_for!) > n
                n = _entries(:_static_scatter_for!)
                @test all(<=(TOL), _gradients((q, pol) -> _scatter_case(q, pol, kind), p))
                @test _entries(:_static_scatter_for!) > n
            end
        end

        # The reproducers from the rules' review, and the `THREADED` engine entries, each in
        # a child process of its own: one case's Enzyme compile can peak near 7 GB, and
        # compiled code stays resident, so they cannot share this process under julia_slot's
        # 10 GB cap.
        @testset "Reproducers in child processes" begin
            for c in EnzymePolicyCases.THREADED_CASES
                # Enzyme aborts on its spawn region: gpena/Bramble.jl#1345.
                c.hook == "_threaded_ghost_mf" && continue
                # `CpuThreaded` runs this product serially; the team loop below covers it.
                c.hook == "_team_csr_spmv" && continue
                # The two nested cases differentiate inside a user's `Threads.@threads` loop,
                # where the rules above `_static_or_serial` run their tasks in order.
                modes = startswith(c.hook, "_threaded_nested_") ?
                        EnzymePolicyCases.NESTED_MODES :
                        (:reverse, :forward, EnzymePolicyCases.BATCH_MODES...)
                @testset "$(c.hook)" begin
                    _check_children(c.hook, modes)
                end
            end
        end

        @testset "Policy cases" begin
            for c in EnzymePolicyCases.THREADED
                # Its case's rectangle never takes the cut walk (`_RowRestricted`), so the
                # batch modes would report `bypassed`; the PROBE skips it as well.
                c.hook == "_static_cut_band_colour!" && continue
                # Reverse and forward for every entry, the batch modes on two of them. The
                # diffusion entries peak at 7 GB with every mode in one child, so each of their
                # modes runs in a child of its own.
                modes = c.hook in ("_run_bands!", "_static_for!") ?
                        (:reverse, :forward, EnzymePolicyCases.BATCH_MODES...) :
                        (:reverse, :forward)
                @testset "$(c.hook)" begin
                    _check_children(c.hook, modes;
                        separate = ("_static_band_colour!", "_static_colour!"))
                end
            end
        end
    end
end

# The derivative loop `_each_task` runs its tasks on the team only where the primal did: a
# task there finds the team's region held (`runs_serially`), one of a `Threads.@threads` loop
# does not.
@testset "Derivative loop on the team" begin
    if RUN_ENZYME
        ext = Base.get_extension(Bramble, :BrambleEnzymeExt)
        sched = ThreadTeams.StaticSchedule(; busy = :serial)
        function held(team::Bool)
            seen = zeros(Bool, 4)
            @with ext._ON_TEAM => team ext._each_task(4) do b
                seen[b] = ThreadTeams.runs_serially(sched)
            end
            return seen
        end
        @test all(held(true))
        @test !any(held(false))
    end
end

# `CpuThreadTeams` shares those rules (gpena/Bramble.jl#1293): each `THREADED` and
# `THREADED_CASES` entry again under the team, in every mode, each in a child process of its
# own and entering the team's rule (`team_rule`). A mode must match ForwardDiff under the
# same policy to 1e-10, and `:di_gap` DifferentiationInterface's reverse gradient must equal
# direct Enzyme's to 1e-13. The cut-walk entry is left out as under `CpuThreaded`: its
# case's rectangle never takes the cut walk, so the batch modes would report `bypassed`.
@testset "Enzyme rules under CpuThreadTeams" begin
    if RUN_ENZYME
        modes = (EnzymePolicyCases.MODES..., EnzymePolicyCases.BATCH_MODES...,
            EnzymePolicyCases.NESTED_MODES..., EnzymePolicyCases.DI_GAP...)
        for c in (EnzymePolicyCases.THREADED..., EnzymePolicyCases.THREADED_CASES...)
            c.hook == "_static_cut_band_colour!" && continue
            @testset "$(c.hook)" begin
                _check_children(c.hook, modes; policy = :CpuThreadTeams,
                    rule = EnzymePolicyCases.team_rule(c),
                    separate = ("_static_band_colour!", "_static_colour!",
                        "_threaded_ghost_mf"))
            end
        end
    end
end

# Reverse through an assembly of three summands under each threaded policy, in child
# processes: each must match ForwardDiff and enter its policy's bilinear rule. The team's
# also runs the batch, nested and DI-equals-Enzyme modes.
@testset "Three-summand assembly reverse" begin
    if RUN_ENZYME
        for c in EnzymePolicyCases.ASSEMBLY_REVERSE_CASES
            modes = c.policy === :CpuThreadTeams ?
                    (:reverse, :di_reverse, :di_gap, :batch_reverse, :nested_reverse) :
                    (:reverse, :di_reverse)
            @testset "$(c.hook)" begin
                _check_children(c.hook, modes; policy = c.policy, separate = (c.hook,))
            end
        end
    end
end

# The CpuThreaded case again with bounds checks forced on in the child. Inlined into its
# task, the band-colour slab loop then copied the point to the stack with a memset Enzyme's
# type analysis cannot type (gpena/Bramble.jl#1134). The ad shards run at `auto`, so only
# this testset fails if `_band_slab!`'s barrier goes.
@testset "Three-summand reverse, bounds forced" begin
    if RUN_ENZYME
        _check_children("_threaded_three_summands", (:reverse, :di_reverse);
            separate = ("_threaded_three_summands",), check_bounds = "yes")
    end
end

# The ghost load in the closure layout of gpena/Bramble.jl#1159: a closure over top-level
# loop locals, forward mode, as a user's script writes it. `form(Vₕ::GhostGridSpace, f)` only
# passes `f` on; unspecialised on it, Enzyme reached it through `runtime_generic_fwd`, which
# handed it a space shadow of NULL fields, and the child crashed (signal 11). In a child
# process, since that crash takes its process with it.
_ghost_load_closure() = """
    _e = mktempdir()
    write(joinpath(_e, "Project.toml"), $(repr(EnzymePolicyCases.ENZYME_TOML)))
    push!(LOAD_PATH, _e)
    using Bramble, DifferentiationInterface, Enzyme, ForwardDiff, SparseArrays
    for pol in (Serial(), Parallel())
        Bramble._seed_mesh1d_rng!(11)
        Ω = mesh(domain(interval(0.0, 1.0) × interval(0.0, 2.0)), (7, 6), (false, false);
            backend = backend(vector_type = Vector{Float64},
                matrix_type = SparseMatrixCSC{Float64, Int}, policy = pol))
        Bramble._unseed_mesh1d_rng!()
        C = constrained(gridspace(Ω; ghosts = (:xmin, :xmax, :ymax)),
            u -> (:xmin => ∂ₙ(u) => 0.0, :xmax => 2.0 * u + ∂ₙ(u) => 1.0,
                :ymin => u => 0.0, :ymax => ∂ₙ(u) => 1.0))
        A = form(C, C, (U, V) -> innerₕ(U, V))
        f = p -> (l = form(C, v -> innerₕ(x -> p[1] * (1.0 + x[1]) + p[2], v));
        (_, F) = assemble(A, l);
        p[3] * sum(F) + sum(abs2, F))
        p0 = [0.5 + 0.3 * sin(k) for k in 1:3]
        ref = DifferentiationInterface.gradient(f, AutoForwardDiff(), p0)
        ad = AutoEnzyme(; mode = Enzyme.set_runtime_activity(Enzyme.Forward),
            function_annotation = Enzyme.Const)
        g = DifferentiationInterface.gradient(f, ad, p0)
        println("GHOST_LOAD ", nameof(typeof(pol)), " ",
            maximum(abs, g .- ref) / maximum(abs, ref), " ", minimum(abs, ref))
        flush(stdout)
    end
    """

@testset "Ghost load, closure layout, forward" begin
    if RUN_ENZYME
        opt = max(Base.JLOptions().opt_level, 0)
        cmd = `$(Base.julia_cmd()) --startup-file=no --project=$(Base.active_project()) --threads=$(Threads.nthreads()) --optimize=$opt -e $(_ghost_load_closure())`
        out = IOBuffer()
        proc = run(pipeline(ignorestatus(cmd); stdout = out, stderr = out))
        text = String(take!(out))
        # A crash leaves `exitcode` at 0 and sets `termsignal`: `success` reads both.
        success(proc) ||
            @warn "ghost load child failed: exit $(proc.exitcode), signal $(proc.termsignal)" tail = last(
                text, 2000)
        @test success(proc)
        rows = [split(l) for l in split(text, '\n') if startswith(l, "GHOST_LOAD ")]
        @test [r[2] for r in rows] == ["CpuSerial", "CpuThreaded"]
        for r in rows
            @test parse(Float64, r[3]) <= TOL
            @test parse(Float64, r[4]) > 0
        end
    end
end

end # module
