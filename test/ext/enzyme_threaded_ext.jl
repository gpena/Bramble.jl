module ExtEnzymeThreadedExtTests

# Enzyme on the `CpuThreaded` engine entries (gpena/Bramble.jl#369).
# Enzyme is not in test/Project.toml: load it first, through a temporary environment
# (test/ext/enzyme_policy_cases.jl says how), with at least 2 threads. Without it the file
# runs nothing.
#
# Every derivative is checked against ForwardDiff, on seeded non-uniform spacings. Enzyme
# 0.13.221 differentiates the `Threads.@threads :static` loops of `_run_bands!` and
# `_static_partials!` itself (docs/notes/internals/ad_reductions/1281_threaded_rules.md),
# so those cases are judged on the gradient alone. The other entries keep a `CpuThreaded`
# rule (`_static_bands!`, `_mf_run_bands!`, `_static_for!`, the colour runners,
# `_kron_fused!`): without one a batch reverse or a closure capture aborts
# Enzyme's LLVM verification, and the cases that reach them must have entered it. The small
# cases run here, against ForwardDiff through the `CpuSerial` path; the cases of
# test/ext/enzyme_policy_cases.jl run in child processes (`run_isolated`), against
# ForwardDiff under `CpuThreaded`.

using Test
using Bramble
using Bramble: CpuSerial, CpuThreaded, Star, Forward, Backward, Centered,
               CrossWeighted, _difference_engine!, _sweep_for!, _sweep_scatter_for!, D₋ₓ,
               restrict_to
using ForwardDiff
using SparseArrays: nonzeros
using Random
using ..TestUtils: _have

const RUN_ENZYME = _have(:Enzyme) && Threads.nthreads() >= 2
RUN_ENZYME && @eval using Enzyme
RUN_ENZYME && include(joinpath(@__DIR__, "enzyme_policy_cases.jl"))
RUN_ENZYME && include(joinpath(@__DIR__, "enzyme_lane_cases.jl"))
RUN_ENZYME && @eval using .EnzymePolicyCases: STAR_FAMILIES, _VIEW_KINDS, _closure_case, _relerr
RUN_ENZYME && @eval using .EnzymePolicyCases: _divergence_case, _divergence_space, _engine_case, _engine_data
RUN_ENZYME && @eval using .EnzymePolicyCases: _for_case, _points_case, _view_case, _view_data

const TOL = 1e-10
const DIMS = (11, 9)

# How many times the rule for `hook` has run.
_entries(hook::Symbol) = Bramble._rule_entries(hook)

_gradients(f, p) = EnzymePolicyCases.gradients(f, p, CpuThreaded())

const STENCILS = ((Backward(), Val(:none)), (Backward(), Val(:vector)),
    (Star(), Val(:vector)), (Centered(), Val(:vector)), (CrossWeighted(), Val(:vector)))

# The three captures of `_closure_case` in a tuple-valued kernel scattered into two vectors.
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
        if haskey(EnzymePolicyCases.BROKEN_MODES, (hook, m))
            @test_broken results[m].status == :ok
            continue
        end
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
                    case = (q, pol) -> _engine_case(q, pol, dir, kind, Val(D), data)
                    @test all(<=(TOL), _gradients(case, p))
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
                got = grad(CpuThreaded())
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
                got = grad(_divergence_space(CpuThreaded()))
                ref = grad(Ws)
                @test _relerr(got, ref) <= TOL
                fd = ForwardDiff.gradient(q -> _divergence_case(q, Ws, op), p)
                @test _relerr(ref, fd) <= TOL
            end
        end

        @testset "Band: input overwritten after the call" begin
            data = _engine_data(1)
            case = (q, pol) -> _overwritten_case(q, pol, data)
            @test all(<=(TOL), _gradients(case, [0.3, -0.6]))
        end

        @testset "Views changed between calls" begin
            data = _view_data()
            for (hk, xk) in _VIEW_KINDS
                case = (q, pol) -> _view_case(q, pol, hk, xk, data)
                @test all(<=(TOL), _gradients(case, [0.3, -0.2, 0.7]))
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
                n = _entries(:_static_for!)
                @test all(<=(TOL), _gradients((q, pol) -> _scatter_case(q, pol, kind), p))
                @test _entries(:_static_for!) > n
            end
        end

        # Inputs that broke the abandoned single-walk tape (S6.3's review): a captured index
        # buffer the caller zeroes after the call, a reshape over the array being written, and
        # two batch lanes sharing one shadow.
        @testset "Closure sweep aliasing" begin
            R = set_runtime_activity(Enzyme.Reverse)
            f1 = (x, m) -> (y = zeros(length(x));
                Bramble._static_for!(y, 1:length(x), Ref(i -> m[i] * x[i]^2));
                fill!(m, 0); sum(y))
            x = [1.0, 2.0, 3.0, 4.0]
            dx = zero(x)
            Enzyme.autodiff(R, f1, Enzyme.Active, Enzyme.Duplicated(x, dx),
                Enzyme.Const([1, 2, 3, 4]))
            @test dx ≈ 2 .* [1, 2, 3, 4] .* x
            f2 = u -> (U = reshape(u, 2, 2);
                Bramble._static_for!(u, 1:length(u), Ref(i -> 2 * U[i])); sum(u))
            u = [1.0, 2.0, 3.0, 4.0]
            du = zero(u)
            Enzyme.autodiff(R, f2, Enzyme.Active, Enzyme.Duplicated(u, du))
            @test du ≈ fill(2.0, 4)
            fa = x -> (y = zeros(length(x));
                Bramble._static_for!(y, 1:length(x), Ref(i -> x[i]^2)); sum(y))
            dx = zero(x)
            Enzyme.autodiff(R, fa, Enzyme.Active, Enzyme.BatchDuplicated(x, (dx, dx)))
            @test dx ≈ 4 .* x
        end

        # The reproducers from the rules' review, and the `THREADED` engine entries, each in
        # a child process of its own: one case's Enzyme compile can peak near 7 GB, and
        # compiled code stays resident, so they cannot share this process under julia_slot's
        # 10 GB cap.
        @testset "Reproducers in child processes" begin
            for c in EnzymePolicyCases.THREADED_CASES
                # `CpuThreaded` runs this product serially; the team loop below covers it.
                c.hook == "_team_csr_spmv" && continue
                # The two nested cases differentiate inside a user's `Threads.@threads` loop,
                # where the rules above `_static_or_serial` run their tasks in order.
                modes = startswith(c.hook, "_threaded_nested_") ?
                        EnzymePolicyCases.NESTED_MODES :
                        (:reverse, :forward, EnzymePolicyCases.BATCH_MODES...)
                # The ghost product's modes peak above 7 GB in one child.
                @testset "$(c.hook)" begin
                    _check_children(c.hook, modes; separate = ("_threaded_ghost_mf",))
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

# Bands writing two arrays (gpena/Bramble.jl#1405), in child processes, reverse and forward
# against ForwardDiff: `jacobian!`'s value band and a minimal band. The team's run in
# test/ext/enzyme_threadteams_ext.jl.
@testset "Bands writing two arrays (#1405)" begin
    if RUN_ENZYME
        for c in EnzymePolicyCases.TWO_ARRAY_CASES
            @testset "$(c.hook)" begin
                _check_children(c.hook, (:reverse, :forward))
            end
        end
    end
end

# An array a band reaches through two arguments (gpena/Bramble.jl#1598) stays one array in
# each task's shadow copies. The team's run is in test/ext/enzyme_threadteams_ext.jl.
@testset "Bands reaching one array twice (#1598)" begin
    if RUN_ENZYME
        @test isempty(EnzymePolicyCases.aliased_band_failures(CpuThreaded()))
    end
end

# Bands whose `out` and an input are views of one vector (gpena/Bramble.jl#1645). The team's
# run is in test/ext/enzyme_threadteams_ext.jl.
@testset "Views of one vector (#1645)" begin
    if RUN_ENZYME
        @test isempty(EnzymeLaneCases.view_failures(CpuThreaded()))
    end
end

# A band whose `out` has no shadow while a second array it writes has one
# (gpena/Bramble.jl#1640). The team's run is in test/ext/enzyme_threadteams_ext.jl.
@testset "Bands whose output has no shadow (#1640)" begin
    if RUN_ENZYME
        @test isempty(EnzymeLaneCases.no_shadow_out_failures(CpuThreaded()))
    end
end

# More bands than threads, several of them on one copy of the shadows (gpena/Bramble.jl#1612).
@testset "Bands sharing a shadow copy (#1612)" begin
    if RUN_ENZYME
        @test isempty(EnzymeLaneCases.shared_copy_failures(CpuThreaded()))
    end
end

# The fused bands of the vector operators, whose tasks share the shadows of every array they
# write, and which arrays the driver names as written. The team's run is in
# test/ext/enzyme_threadteams_ext.jl.
@testset "Fused bands writing several arrays" begin
    if RUN_ENZYME
        @test isempty(EnzymeLaneCases.fused_band_failures(CpuThreaded()))
        @test isempty(EnzymeLaneCases.fused_keep_failures())
    end
end

# What a load's reverse allocates against serial's (gpena/Bramble.jl#1612). The team's
# run is in test/ext/enzyme_threadteams_ext.jl.
@testset "Load reverse, bytes (#1612)" begin
    if RUN_ENZYME
        @test isempty(EnzymeLaneCases.load_reverse_failures(CpuThreaded()))
    end
end

# Reverse through an assembly of three summands under each threaded policy, in child
# processes: each must match ForwardDiff and enter its policy's bilinear rule. The team's
# cases run in test/ext/enzyme_threadteams_ext.jl.
@testset "Three-summand assembly reverse" begin
    if RUN_ENZYME
        for c in EnzymePolicyCases.ASSEMBLY_REVERSE_CASES
            c.policy === :CpuThreadTeams && continue  # enzyme_threadteams_ext.jl
            modes = (:reverse, :di_reverse)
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

struct _AddPair
    a::Float64
    n::Int
end
mutable struct _AddCell
    a::Float64
end
struct _AddEmpty end

# The copy walkers both extensions share (src/utils/graph_copy.jl) use no Enzyme. `_add` adds
# the floats of an immutable value and keeps `x` for anything else; the CpuThreaded side's
# guard `(isbitstype(T) || !ismutabletype(T)) && fieldcount(T) > 0` and the CpuPolyester
# side's `!(ismutabletype(T) || fieldcount(T) == 0)` agree on every type, since a bits type
# is never mutable. One case per branch pins the guard; the slab, lane and spacing helpers
# each get a case of their own.
@testset "Shadow copy walkers" begin
    @testset "Add: immutable struct" begin
        @test Bramble._add(_AddPair(1.0, 2), _AddPair(0.5, 7)) == _AddPair(1.5, 2)
    end
    @testset "Add: mutable struct kept" begin
        x = _AddCell(1.0)
        @test Bramble._add(x, _AddCell(2.0)) === x
        @test x.a == 1.0
    end
    @testset "Add: no fields kept" begin
        @test Bramble._add(_AddEmpty(), _AddEmpty()) === _AddEmpty()
    end
    @testset "Add: tuple and non-float" begin
        @test Bramble._add((1.0, 2, (3.0, 4)), (0.5, 9, (1.0, 8))) == (1.5, 2, (4.0, 4))
        @test Bramble._add(3, 4) == 3
        @test Bramble._add(1.0 + 2im, 0.5 - 1im) == 1.5 + 1im
    end
    @testset "Graph copy: zero and keep" begin
        shared = [1.0, 2.0]
        cell = _AddCell(5.0)
        x = (shared, shared, cell, _AddPair(3.0, 1))
        y = Bramble._graph_copy(x, true)
        @test y[1] == [0.0, 0.0] && y[1] === y[2] && y[1] !== shared
        @test y[3].a == 0.0 && y[3] !== cell
        @test y[4] == _AddPair(0.0, 1)
        z = Bramble._graph_copy(x, false, (shared,))
        @test z[1] === shared && z[2] === shared
        @test z[3].a == 5.0 && z[3] !== cell
    end
    @testset "Accumulate: keep skipped" begin
        a, b = [1.0, 2.0], [10.0, 20.0]
        dst = (a, b, _AddCell(1.0))
        src = ([1.0, 1.0], [1.0, 1.0], _AddCell(2.0))
        primal = ([0.0, 0.0], [0.0, 0.0], _AddCell(0.0))
        Bramble._accumulate!(dst, src, primal, (b,))
        @test a == [2.0, 3.0]
        @test b == [10.0, 20.0]
        @test dst[3].a == 3.0
    end
    @testset "Accumulate: primal as shadow skipped" begin
        a = [1.0, 2.0]
        Bramble._accumulate!((a,), ([5.0, 5.0],), (a,))
        @test a == [1.0, 2.0]
    end
    @testset "Slabs cover their indices in order" begin
        @test reduce(vcat, [collect(Bramble._slab(1:10, 3, b)) for b in 1:3]) == collect(1:10)
        ci = CartesianIndices((3, 6))
        slabs = [Bramble._slab(ci, 3, b) for b in 1:3]
        @test all(s -> s.indices[1] == 1:3, slabs)
        @test reduce(vcat, [vec(collect(s)) for s in slabs]) == vec(collect(ci))
        v = collect(5:14)
        @test reduce(vcat, [collect(Bramble._slab(v, 3, b)) for b in 1:3]) == v
        @test_throws ArgumentError Bramble._slab(:a, 2, 1)
        blocks = [Bramble._slab_block((3, 4), 2, b) for b in 1:2]
        @test reduce(vcat, [collect(r) for r in blocks]) == collect(1:12)
    end
    @testset "Zero lane: only the band" begin
        d = ones(8)
        @test Bramble._zero_lane!(d, 2, 1) === nothing
        @test count(iszero, d) == length(Bramble._band_range(Base.OneTo(8), 2, 1))
        @test d[(8 - count(isone, d) + 1):end] == ones(count(isone, d))
        @test Bramble._zero_lane!(nothing, 2, 1) === nothing
    end
    @testset "Spacing target and copy" begin
        h = [1.0, 2.0]
        @test Bramble._spacing_target(nothing) === nothing
        @test Bramble._spacing_target(h) === h
        @test_throws ArgumentError Bramble._spacing_target(x -> x)
        c = Bramble._copy_spacing(h)
        @test c == h && c !== h
        f = x -> x
        @test Bramble._copy_spacing(f) === f
    end
    @testset "Rule entries count" begin
        n = Bramble._rule_entries(:_graph_copy_test)
        Bramble._entered!(:_graph_copy_test)
        @test Bramble._rule_entries(:_graph_copy_test) == n + 1
    end
end

# The runner contract of src/utils/adjoint_kernels.jl, in order on the calling task.
_in_order!(f, n, args...) = foreach(b -> f(args..., b), 1:n)

# Two tasks' copies of `shadows`, changed by `change!(copies)` and merged back, as
# `_tasks_reverse!` does, on the runner `run!`. Returns the copies.
function _seed_and_merge!(change!, shadows, primals, keep = (); run! = _in_order!)
    logs, snap = [Any[], Any[]], Any[]
    cs = [Bramble._seed_shadows(shadows, primals, keep, log) for log in logs]
    Bramble._seed_shadows(shadows, primals, keep, snap)
    change!(cs)
    Bramble._merge_shadows!(run!, snap, logs)
    return cs
end

# An immutable value whose second field may stay undefined.
struct _PartPair
    a::Vector{Float64}
    b::Vector{Float64}
    _PartPair(a) = new(a)
    _PartPair(a, b) = new(a, b)
end

# The task copies of a reverse's shadows and their merge (gpena/Bramble.jl#1405,
# gpena/Bramble.jl#1616), src/utils/graph_copy.jl. The shadows hold a written array in
# `keep`, an array the tasks read and write, an array that is its own primal, and a mutable
# cell.
@testset "Seeded copies and merge (#1405)" begin
    w, r, own = [1.0, 2.0], [3.0, 4.0], [5.0, 6.0]
    s = (w, r, own, _AddCell(1.0))
    primal = ([0.0, 0.0], [0.0, 0.0], own, _AddCell(0.0))
    # The same shadows as inputs of their own, and all in one input beside an input with no
    # shadow.
    for (shadows, primals, at) in ((s, primal, identity), ((s, nothing), (primal, 2.0), first))
        copyto!(r, [3.0, 4.0])
        s[4].a = 1.0
        _seed_and_merge!(shadows, primals, (w,)) do cs
            @test all(c -> at(c)[1] === w && at(c)[2] == r && at(c)[2] !== r, cs)
            @test all(c -> at(c)[3] == [0.0, 0.0] && at(c)[3] !== own, cs)
            @test all(c -> at(c)[4].a == 1.0 && at(c)[4] !== s[4], cs)
            @test at === identity || all(c -> c[2] === nothing, cs)
            at(cs[1])[2][1] = 0.0
            at(cs[1])[2][2] += 0.5
            at(cs[2])[2][2] += 1.0
            at(cs[1])[3][1] = 9.0
            at(cs[1])[4].a = 4.0
        end
        @test r == [0.0, 5.5]
        @test w == [1.0, 2.0] && own == [5.0, 6.0]
        @test s[4].a == 4.0
    end
end

# Where a merge writes: a float a mutable object or an untyped buffer stores directly, and
# one inside an immutable value it stores. An integer and an undefined field stay.
@testset "Merge: immutable values stored mutably" begin
    r = Ref((1.0, 2, [3.0]))
    v = Any[1.0, 7, (2.0, [4.0])]
    kept = Ref(_PartPair([1.0]))
    inner = (r[][3], v[3][2])
    primals = (Ref((0.0, 2, [0.0])), Any[0.0, 7, (0.0, [0.0])], Ref(_PartPair([0.0])))
    _seed_and_merge!((r, v, kept), primals) do cs
        for (b, c) in enumerate(cs)
            c[1][] = (c[1][][1] + b, 5, c[1][][3])
            c[1][][3][1] += 10b
            c[2][1] += b
            c[2][3] = (c[2][3][1] + b, c[2][3][2])
            c[2][3][2][1] += 10b
        end
    end
    @test r[][1:2] == (4.0, 2) && r[][3] === inner[1] == [33.0]
    @test v[1:2] == [4.0, 7] && v[3][1] == 5.0 && v[3][2] === inner[2] == [34.0]
    @test kept[].a == [1.0] && !isdefined(kept[], :b)
end

# Starting a threaded loop costs far more than merging a short array, so only a long one goes
# through the runner, here one that counts its calls. The values do not depend on the route.
@testset "Merge: short arrays stay on the task" begin
    calls = Ref(0)
    function counting!(f, n, args...)
        calls[] += 1
        foreach(b -> f(args..., b), 1:n)
    end
    for (len, want) in ((100, 0), (100_000, 3))
        calls[] = 0
        shadows = (ones(len), [ones(len), ones(len)])
        primals = (zeros(len), [zeros(len), zeros(len)])
        _seed_and_merge!(shadows, primals; run! = counting!) do cs
            foreach((b, c) -> foreach(v -> v .+= b, (c[1], c[2]...)), 1:2, cs)
            cs[1][1][end] = 0.0
        end
        @test calls[] == want
        @test all(==(4.0), shadows[1][1:(end - 1)]) && shadows[1][end] == 2.0
        @test all(v -> all(==(4.0), v), shadows[2])
    end
end

# An array two inputs reach has one copy per task and merges once; one that is a shadow in
# one place and plain data in another has a copy for each role (gpena/Bramble.jl#1598).
@testset "Shared shadows, one copy per role" begin
    d, z = [1.0, 2.0, 3.0], zeros(3)
    cs = _seed_and_merge!((d, (d, d), Ref(d)), (z, (z, z), Ref(z))) do cs
        cs[1][1][1] = 0.0
        cs[1][1][3] += 1.0
        cs[2][1][3] += 2.0
    end
    @test all(c -> c[1] === c[2][1] === c[2][2] === c[3][] && c[1] !== d, cs)
    @test cs[1][1] !== cs[2][1]
    @test d == [0.0, 2.0, 6.0]

    # `dz` is `z`'s shadow and its own primal, in either order.
    z, dz = [1.0, 2.0], [3.0, 4.0]
    for flip in (identity, reverse)
        _seed_and_merge!(flip((dz, dz)), flip((z, dz))) do cs
            for c in cs
                active, idle = flip(c)
                @test active == [3.0, 4.0] && idle == [0.0, 0.0]
                @test active !== dz && idle !== dz && idle !== active
            end
            flip(cs[1])[1][1] = 0.0
            flip(cs[2])[2][2] = 50.0
        end
        @test dz == [0.0, 4.0]
        copyto!(dz, [3.0, 4.0])
    end

    # A written array's shadow is shared where it is that array's shadow, and is plain data
    # beside itself, directly or in a container that is its own primal.
    kept, out = [7.0], [0.0]
    box = Ref((kept, dz))
    _seed_and_merge!((kept, [kept], box), (out, [kept], box), (kept,)) do cs
        @test all(c -> c[1] === kept && c[2][1] == [0.0], cs)
        @test all(c -> c[3][][1] === c[2][1] && c[3][][2] == [0.0, 0.0], cs)
        cs[1][2][1][1] = 5.0
    end
    @test kept == [7.0]
end

# A vector that wraps its values beside other data, as a grid function's space is.
struct _Tagged{V} <: AbstractVector{Float64}
    data::V
    tag::Vector{Float64}
end
Base.parent(v::_Tagged) = v.data
Base.size(v::_Tagged) = size(v.data)
Base.getindex(v::_Tagged, i::Int) = v.data[i]
Base.setindex!(v::_Tagged, a, i::Int) = (v.data[i] = a)
mutable struct _MutableTagged <: AbstractVector{Float64}
    data::Vector{Float64}
    tag::Vector{Float64}
end
Base.parent(v::_MutableTagged) = v.data
Base.size(v::_MutableTagged) = size(v.data)
Base.getindex(v::_MutableTagged, i::Int) = v.data[i]

# The storage under a written array is shared while no other array over it reaches the tasks,
# and copied for each task, once for all the arrays over it, as soon as one does
# (gpena/Bramble.jl#1645).
@testset "Written views, shared or copied (#1645)" begin
    d, z = [1.0, 2.0, 3.0, 4.0], zeros(4)
    out, d_out = view(z, 1:2), view(d, 1:2)
    # The written view alone, reached twice, and beside another written view of `d`.
    d_two, two = view(d, 3:4), view(z, 3:4)
    for (shadows, primals, keep) in (((d_out,), (out,), (d_out,)),
        ((d_out, [d_out]), (out, [out]), (d_out,)),
        ((d_out, (d_two,)), (out, (two,)), (d_out, d_two)))
        _seed_and_merge!(shadows, primals, keep) do cs
            @test all(c -> c[1] === d_out && first(last(c)) === first(last(shadows)), cs)
        end
    end
    @test d == 1:4

    # A second view overlapping it, in either order: each task sees one array through both,
    # and the merge takes the cleared entry and both tasks' additions.
    for flip in (identity, reverse)
        copyto!(d, 1:4)
        shadows, primals = flip((d_out, view(d, 2:4))), flip((out, view(z, 2:4)))
        cs = _seed_and_merge!(shadows, primals, (d_out,)) do cs
            for (b, c) in enumerate(cs)
                a, x = flip(c)
                @test parent(a) === parent(x) !== d && a == [1.0, 2.0] && x == [2.0, 3.0, 4.0]
                a[b] = 0.0
                x[3] += b
            end
        end
        @test parent(cs[1][1]) !== parent(cs[2][1])
        @test d == [0.0, 0.0, 3.0, 7.0]
    end

    # Two written views, an input over the storage of one: the other's stays shared.
    copyto!(d, 1:4)
    e, d_e = zeros(2), [5.0, 6.0]
    d_ev, ev = view(d_e, 1:2), view(e, 1:2)
    _seed_and_merge!((d_out, d_ev, d), (out, ev, z), (d_out, d_ev)) do cs
        @test all(c -> parent(c[1]) === c[3] !== d && c[2] === d_ev, cs)
        cs[2][3][4] += 1.0
    end
    @test d == [1.0, 2.0, 3.0, 5.0]

    # The written array is the storage itself: reached again it still shares, and any other
    # array over it, wherever it is held, gives each task one copy that both see.
    for (again, array) in ((d, identity), ((1, d), last), ([d], only), (Ref((1, d)), x -> x[][2]))
        _seed_and_merge!((d, again), (z, nothing), (d,)) do cs
            @test all(c -> c[1] === array(c[2]) === d, cs)
        end
    end
    # Each case is a function of the storage and the way back to the array over it.
    over = ((v -> view(v, 3:4), identity), (v -> _Tagged(v, [0.0]), identity),
        (v -> Base.ReshapedArray(v, (2, 2), ()), identity),
        (v -> _Tagged(view(v, 1:4), [0.0]), x -> parent(x)),
        (v -> (1, (view(v, 3:4),)), x -> x[2][1]), (v -> Ref(view(v, 3:4)), x -> x[]),
        (v -> [view(v, 3:4)], only))
    for (wrap, array) in over, flip in (identity, reverse)

        copyto!(d, 1:4)
        _seed_and_merge!(flip((d, wrap(d))), flip((z, wrap(z))), (d,)) do cs
            for (b, c) in enumerate(cs)
                a, x = flip(c)
                @test a !== d && parent(array(x)) === a && a == 1:4
                b == 1 && (a[1] = 0.0)
                array(x)[end] += b
            end
        end
        @test d == [0.0, 2.0, 3.0, 7.0]
    end
    copyto!(d, [1.0, 2.0, 3.0, 5.0])

    # An array that is its own primal is constant data and leaves the storage shared, also
    # where it lies over that same storage.
    for data in (view(d, 3:4), _Tagged(d, [0.0]))
        _seed_and_merge!((d, data), (z, data), (d,)) do cs
            @test all(c -> c[1] === d && parent(c[2]) !== d && all(iszero, c[2]), cs)
        end
    end
    _seed_and_merge!((d_out, view(z, 3:4), z), (out, view(z, 3:4), z), (d_out,)) do cs
        @test all(c -> c[1] === d_out && parent(c[2]) === c[3] !== z, cs)
    end

    # A written wrapper shares its values, through a view too, and nothing else it holds.
    tag = [7.0]
    for data in (d, d_out)
        w = _Tagged(data, tag)
        tag[1] = 7.0
        _seed_and_merge!((w, tag), (_Tagged(zeros(length(data)), [0.0]), [0.0]), (w,)) do cs
            @test all(c -> c[1].data === data && c[1].tag === c[2] !== tag, cs)
            foreach(c -> c[1].tag[1] += 1.0, cs)
        end
        @test tag == [9.0]
    end
    # A mutable one gets a copy per task, its values included.
    tag[1] = 7.0
    w = _MutableTagged(copy(d), tag)
    _seed_and_merge!((w,), (_MutableTagged(zeros(4), [0.0]),), (w,)) do cs
        @test all(c -> c[1].tag !== tag && c[1].data !== w.data && c[1].data == d, cs)
        @test cs[1][1].tag !== cs[2][1].tag
        foreach(c -> c[1].tag[1] += 1.0, cs)
        cs[1][1].data[1] = 0.0
    end
    @test tag == [9.0] && w.data == [0.0; d[2:4]]
end

# The first task clears every entry and the second leaves it, as for the entries of `out`:
# nothing of the snapshot stays, `NaN` and `Inf` included. An entry no task changes keeps its
# value, and changes to a finite one still add.
@testset "Merge: entries that are not finite" begin
    values = [NaN, Inf, -Inf, -0.0, 0.0, 2.0]
    for shadow in (copy(values), complex.(values, NaN), map(v -> (v, 1), values))
        kept = copy(shadow)
        _seed_and_merge!(cs -> nothing, (shadow,), (nothing,))
        @test isequal(shadow, kept)
        cleared = map(Bramble._zero_bits, shadow)
        _seed_and_merge!(cs -> copyto!(cs[1][1], cleared), (shadow,), (nothing,))
        @test shadow == cleared
    end
    d = [2.0, 2.0, 0.0, -0.0]
    _seed_and_merge!((d,), (nothing,)) do cs
        cs[1][1] .= [0.0, NaN, -0.0, 1.0]
        cs[2][1] .= [2.5, 3.0, 1.0, 2.0]
    end
    @test isequal(d, [0.5, NaN, 1.0, 3.0])
end

# One container that shadows two: `k` is data beside itself in one and the shadow of `w` in
# the other, so each gets a copy of its own and only the second reaches `k`. In either order
# of the inputs, and inside a mutable or an immutable value.
@testset "One shadow container, two primals" begin
    for flip in (identity, reverse), wrap in (C -> [C], C -> (C,), Ref)

        k, w = [3.0], [0.0]
        C = [k]
        cs = _seed_and_merge!(flip((wrap(C), C)), flip((wrap([k]), [w]))) do cs
            for (b, c) in enumerate(cs)
                deep, shadow = flip(c)
                @test first(deep)[1] == [0.0] && shadow[1] == [3.0]
                first(deep)[1][1] = 100.0
                shadow[1][1] += b
            end
        end
        @test k == [6.0] && C[1] === k
    end
    # Both beside a shadow of their own: the array still has one copy, merged once.
    k = [3.0]
    C = [k]
    cs = _seed_and_merge!(cs -> foreach(c -> c[1][1][1] += 1.0, cs), (C, C), ([[0.0]], [[1.0]]))
    @test all(c -> c[1] !== c[2] && c[1][1] === c[2][1], cs)
    @test k == [5.0]
end

# A field the shadow defines and its primal does not, and a cycle.
@testset "Seed: undefined primal field and cycle" begin
    a, b = [1.0], [2.0]
    _seed_and_merge!((_PartPair(a, b),), (_PartPair([0.0]),)) do cs
        cs[1][1].b[1] += 1.0
        cs[2][1].a[1] += 1.0
    end
    @test a == [2.0] && b == [3.0]
    x, p = Any[[1.0]], Any[[0.0]]
    push!(x, x)
    push!(p, p)
    cs = _seed_and_merge!(cs -> foreach(c -> c[1][1][1] += 1.0, cs), (x,), (p,))
    @test all(c -> c[1][2] === c[1] && c[1] !== x, cs)
    @test x[1] == [3.0]
end

end # module
