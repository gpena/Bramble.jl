# test/ext/threadteams_ext.jl: the ThreadTeams extension (ext/BrambleThreadTeamsExt.jl) and
# the `CpuThreadTeams` policy (gpena/Bramble.jl#1293).
#
# Every operation `CpuThreaded` or `CpuPolyester` threads has a row here. A row asserts four
# things.
#   1. Its result is `isequal` to `CpuThreaded`'s on a graded mesh, or to `CpuPolyester`'s
#      where that is the oracle (the CSR product, which `CpuThreaded` leaves to the generic
#      `mul!`).
#   2. A warm call allocates 0 B.
#   3. The same call from a user's `Threads.@threads` loop and from several
#      `Threads.@spawn`ed tasks, each on its own destination, returns the top-level result
#      and never throws.
#   4. The call reaches the team, and its chunks run on two threads or more.
# The fourth check is last in the file. It wraps `_team_chunks!` with a method that counts
# regions and marks the thread of every chunk (`TestUtils._SEEN`, read by `_threads_seen`),
# and that would break the 0 B check if it ran earlier.
#
# The rows, by dispatch site of `src/` (`grep -rn '::CpuThreaded\b\|::CpuPolyester\b' src`):
#   `_sweep_for!`, `_sweep_scatter_for!`        Rₕ!, avgₕ!, project! rows
#   `_dot`, `_dot_masked`, `_surface_sum`       innerₕ, inner₊ₓ rows. The `_surface_sum`
#                                               method for `CpuPolicy` never threads under
#                                               any policy (it only unifies the dispatch),
#                                               so it gets no row of its own.
#   `_average_engine!`, `_centered_average_engine!`, `_difference_engine!`
#                                               Mₓ!, Mcₓ!, D₋ₓ!, S₊ₓ! rows
#   `_run_bands!`                               divₕ!, curlₕ!, εₕ! rows
#   `_broadcast_copyto!`                        broadcast rows, 2D and 3D
#   linear and bilinear assembly (band, colour) assemble! rows, restricted, Ref, linear
#   `_jf_values!`, `_jf_betas!`                 jacobian! rows
#   `_rhs_csr`, `_csr_spmv!`                    csr rows
#   `_mf_run_bands!`, `_mf_target`, ghost walk  mf rows, ghost rows, the colour product
#   Kronecker `mul!`                            Kronecker rows
#
# Gated like every other ext/*.jl file (test/runtests.jl reaches this group under
# BRAMBLE_TEST_GROUP=ext or full). Standalone:
#
#   julia --project=test -t 2 -e 'using Bramble, Test; include("test/TestUtils.jl");
#     include("test/ext/threadteams_ext.jl")'
module TestThreadTeamsExt

using Test
using Bramble
using Bramble: Bramble, CpuSerial, CpuThreaded, CpuPolyester, CpuThreadTeams, VectorElement,
               matrix_free_operator, polygon, polygon_spaces, Dcₓ, Dcᵧ, D₋ₓ, D₋ᵧ,
               semidiscretize_rhs
using ForwardDiff: ForwardDiff
using LinearAlgebra: mul!
using Polyester: Polyester
using Random: Random, Xoshiro, randn
using SparseArrays: SparseMatrixCSC
using ThreadTeams: ThreadTeams
using ..TestUtils: FIG1, OCTAGON, WITH_3D_TESTS, _SEEN, _reset_seen!, _threads_seen, alloc_test, thrown

isdefined(Main, :ZeroAllocationCases) ||
    Base.include(Main, joinpath(@__DIR__, "..", "zero_allocation_cases.jl"))
using Main.ZeroAllocationCases: CASES, THREADED_CASES, Case, f_of_x, graded_mesh, mass_stiffness,
                                space as case_space

# The table of test/ext/polyester_ext.jl, read from the file between its marker lines (the
# child process of that file does the same): `_pa_paths()` rows are a name, two flags and
# `setup(n, policy)`, which returns the `call` to measure and the `result` it leaves.
include_string(@__MODULE__,
    let src = read(joinpath(@__DIR__, "polyester_ext.jl"), String)
        src[(last(findfirst("# BEGIN _pa paths\n", src)) + 1):(first(findfirst(
            "# END _pa paths", src)) - 1)]
    end)

# ---------------------------------------------------------------------------------------
# Rows: a name and `make(policy)`, which builds the inputs and returns `(; call, result)`.

# The call of a case behind a function barrier, so that `call()` is a concrete type and
# measures the call alone.
struct _Bound{A}
    args::A
end
(b::_Bound)() = first(b.args)(Base.tail(b.args)...)

# What a call left behind: every array among its arguments (a grid function by its values).
_state(x::VectorElement) = copy(parent(x))
_state(x::Union{DenseArray{<:Number}, SparseMatrixCSC}) = copy(x)
_state(x::Tuple) = map(_state, x)
_state(_) = nothing

# `setup(policy)` of a `Case` returns `(f, args...)`.
_row(setup) = p -> (a = setup(p); (; call = _Bound(a), result = () -> map(_state, Base.tail(a))))

const _N = 17
const _TABLE = [(name, p -> setup(_N, p)) for (name, _, _, setup) in _pa_paths()]
const _CASES = [(c.name, _row(c.setup))
                for c in vcat(CASES, THREADED_CASES) if c.dim < 3 || WITH_3D_TESTS]

# What `CpuThreaded` leaves to the generic `mul!` is not the oracle for the CSR product: the
# extension's rows are `CpuPolyester`'s, bit for bit.
const _POLYESTER_ORACLE = ("csr spmv", "explicit RHS", "csr rhs")
_oracle(name) = name in _POLYESTER_ORACLE ? CpuPolyester() : CpuThreaded()

# Extra rows for what the two tables above do not reach.
_bcast!(v, u, w) = (v .= 2.0 .* u .+ w; nothing)
_bpow!(v, u, w) = (v .= u .^ 2 .+ w .^ 3; nothing)
_mfx(n) = [sin(0.7i) + 0.3 for i in 1:n]
_zeros(op, x) = zeros(promote_type(eltype(op), eltype(x)), size(op, 1))

# The operator's own policy `Op` over leaves built under `Lp`: the fused and unfused products.
function _fused_op(Lp, Op, D)
    W = case_space(Lp, D)
    κ = Rₕ(W, f_of_x)
    return matrix_free_operator(
        form(W, W, (u, v) -> innerₕ(u, v) + inner₊(κ * ∇ₕ(u), ∇ₕ(v)));
        dirichlet = :boundary, policy = Op)
end
function _unfused_op(Lp, Op)
    Wc = gridspace(graded_mesh(Lp, (7, 6)))
    Wf = gridspace(graded_mesh(Lp, (11, 9)))
    V = Wc × Wf
    a = form(V, V, (u, v) -> inner₊(∇ₕ(u(1)), ∇ₕ(v(1))) + innerₕ(D₋ₓ(u(2)), v(2)) +
                             2.0 * innerₕ(u(2), D₋ₓ(v(2))) + innerₕ(u(2), v(2)))
    return matrix_free_operator(a; dirichlet = :boundary, policy = Op)
end
_mul_args(op, x) = (mul!, _zeros(op, x), op, x)

# The ghost product on a polygon: the cut walk, with real and complex `x`. Under
# `CpuThreaded` a complex `x` takes the closure branch.
_box(x0, x1, y0, y1) = interval(1.0 * x0, 1.0 * x1) × interval(1.0 * y0, 1.0 * y1)
_mixed(w) = Dcₓ(Dcᵧ(w)) + Dcᵧ(Dcₓ(w))
_lapmix(u, v) = innerₕ(-1.0 * Δₕ(u) - 0.4 * _mixed(u), v)
_ghost_data(x) = 1 + x[1] - 2x[2] + x[1] * x[2]
# Seeded: building the ghost space draws from the global generator.
function _ghost_op(p, shape, box, n)
    Random.seed!(2)
    be = backend(vector_type = Vector{Float64}, matrix_type = SparseMatrixCSC{Float64, Int},
        policy = p)
    Ω = mesh(domain(box, :P => shape), n, (false, false); backend = be)
    U, W = polygon_spaces(Ω, :P, _ghost_data)
    return matrix_free_operator(form(U, W, _lapmix); policy = p)
end

# The CSR right-hand side of a semidiscretisation with `reassemble = false`.
function _csr_rhs(p)
    W = case_space(p, 2)
    f = Rₕ(W, f_of_x)
    sd = semidiscretize(form(W, W, mass_stiffness), form(W, v -> innerₕ(f, v));
        reassemble = false)
    r = Bramble.semidiscretize_rhs(sd)
    u = [0.3 + 0.7 * sin(0.37i) for i in 1:ndofs(W)]
    return (_csr_call, r, zeros(ndofs(W)), u)
end
_csr_call(r, du, u) = r(du, u, nothing, 0.4)

const _EXTRA = Tuple{String, Any}[
    ("csr rhs", _row(_csr_rhs)),
]
for D in (2, 3)
    (D < 3 || WITH_3D_TESTS) || continue
    for (nm, f) in (("broadcast", _bcast!), ("broadcast power", _bpow!))
        push!(_EXTRA, ("$nm $(D)D", _row(p -> begin
            W = case_space(p, D)
            (f, element(W), Rₕ(W, f_of_x), Rₕ(W, x -> x[1]))
        end)))
    end
    push!(_EXTRA,
        ("mf, team op, serial leaves $(D)D",
            _row(p -> (
                op = _fused_op(CpuSerial(), p, D); _mul_args(op, _mfx(size(op, 2)))))),
        ("mf, Polyester op, leaves $(D)D",
            _row(p -> (
                op = _fused_op(p, CpuPolyester(), D); _mul_args(op, _mfx(size(op, 2)))))))
end
push!(_EXTRA,
    ("mf unfused, team op, serial leaves",
        _row(p -> (
            op = _unfused_op(CpuSerial(), p); _mul_args(op, _mfx(size(op, 2)))))),
    ("mf unfused, Polyester op, leaves",
        _row(p -> (
            op = _unfused_op(p, CpuPolyester()); _mul_args(op, _mfx(size(op, 2)))))))
for (nm, shape, box, n) in (("fig1", polygon(FIG1), _box(0, 6, 0, 5), (10, 9)),
        ("octagon", polygon(OCTAGON), _box(-1, 5, -1, 5), (19, 19))),
    T in (Float64, ComplexF64)

    push!(_EXTRA, ("ghost $nm, $T",
        _row(p -> (
            op = _ghost_op(p, shape, box, n);
            x = randn(Xoshiro(3), T, size(op, 2));
            _mul_args(op, x)))))
end

# The operations that must thread under the team: the table's rows, the extras, and the
# engines of the zero-allocation table in 2D and 3D (a case that threads under none of the
# policies, such as a factorisation, is left out).
const _ENGINES = ("D₋ₓ!", "Mₓ!", "Mcₓ!", "S₊ₓ!", "divₕ!", "curlₕ!", "εₕ!", "Rₕ!", "avgₕ!",
    "assemble!", "assemble! linear", "assemble_parallel!", "mul! matrix-free",
    "_mf_colour_mul! matrix-free", "mul! Kronecker", "v_cycle!")
const _THREADING = vcat(_TABLE, _EXTRA,
    [(c.name, _row(c.setup))
     for c in vcat(CASES, THREADED_CASES)
     if any(e -> c.name == "$e $(c.dim)D", _ENGINES) && (c.dim < 3 || WITH_3D_TESTS)])

const _K = 2 * Threads.nthreads()

@testset "ThreadTeams is live" begin
    # With one thread the team has no worker and every region runs inline, so the rows
    # below would prove nothing. Run with `--threads 2` or more.
    @test Threads.nthreads() > 1
    @test Base.get_extension(Bramble, :BrambleThreadTeamsExt) !== nothing
    @test ThreadTeams.nworkers() >= 1
end

@testset "Without the extension the hook throws" begin
    # What a session without `using ThreadTeams` gets: the `src/` method, reached here by
    # `invoke` past the extension's.
    err = try
        invoke(Bramble._team_chunks!, Tuple{Any, Any}, identity, 1)
        nothing
    catch e
        e
    end
    @test err isa ArgumentError
    @test occursin("ThreadTeams", err.msg)
    @test_throws ArgumentError invoke(Bramble._team_chunks!, Tuple{Any, Any}, identity, 1)
end

@testset "Equal to the oracle, 0 B" begin
    @testset "$name" for (name, make) in vcat(_TABLE, _EXTRA, _CASES)
        ref = make(_oracle(name))
        ref.call()
        team = make(CpuThreadTeams())
        team.call()
        @test isequal(team.result(), ref.result())
        @test alloc_test(team.call) == 0
    end
end

# The red-black sweep under the team, bitwise the CpuSerial one (#875). On the plain form
# (cached geometry) each band updates its own rows inside the product; with `κ` (live
# weights) the colour product runs, then the update in bands.
_rb_plain(W) = form(W, W, (u, v) -> innerₕ(u, v) + inner₊(∇ₕ(u), ∇ₕ(v)))
_rb_live(W) = (κ = Rₕ(W, f_of_x); form(W, W, (u, v) -> innerₕ(u, v) + inner₊(κ * ∇ₕ(u), ∇ₕ(v))))

@testset "Red-black sweep equals CpuSerial" begin
    for (name, f) in (("plain", _rb_plain), ("live", _rb_live))
        ops = matrix_free_operator(f(gridspace(graded_mesh(CpuSerial(), (33, 29)))))
        opt = matrix_free_operator(f(gridspace(graded_mesh(CpuThreadTeams(), (33, 29)))))
        ss = red_black_gauss_seidel(ops; sweeps = 2)
        st = red_black_gauss_seidel(opt; sweeps = 2)
        @test opt.plan !== nothing
        @test (st.sink > 0) == (name == "plain")
        n = size(ops, 1)
        x0, b = sin.(1:n), cos.(1:n)
        for reverse in (false, true)
            x = smooth!(st, copy(x0), b; reverse)
            @test x == smooth!(ss, copy(x0), b; reverse)
            @test x != x0
        end
    end
end

@testset "From a user's loop and from tasks" begin
    @testset "$name" for (name, make) in _THREADING
        ref = make(_oracle(name))
        ref.call()
        want = ref.result()
        loop = [make(CpuThreadTeams()) for _ in 1:_K]
        Threads.@threads for i in 1:_K
            loop[i].call()
        end
        @test all(c -> isequal(c.result(), want), loop)
        spawned = [make(CpuThreadTeams()) for _ in 1:_K]
        @test begin
            @sync for c in spawned
                Threads.@spawn c.call()
            end
            true
        end
        @test all(c -> isequal(c.result(), want), spawned)
    end
end

# A semidiscretisation serves one task at a time: two tasks, each with its own, get the
# serial values bit for bit.
@testset "One semidiscretisation per task" begin
    W = gridspace(
        mesh(domain(interval(0.0, 1.0) × interval(0.0, 1.0)), (41, 41), (false, false);
        backend = backend(policy = CpuThreadTeams()))
    )
    w = element(W)
    parent(w) .= cos.(1:ndofs(W))
    a = form(W, W, (U, V) -> inner₊(∇ₕ(U), ∇ₕ(V)) + innerₕ(U, D₋ᵧ(V)))
    l = form(W, v -> innerₕ(w, v))
    u = [0.3 + 0.7 * sin(0.37 * i) for i in 1:ndofs(W)]
    for build in (
        semidiscretize,
        (a, l) -> semidiscretize_rhs(semidiscretize(a, l))
    )
        # One semidiscretisation per task, built from the same two forms.
        fs = (build(a, l), build(a, l))
        refs = map(f -> (du = zeros(length(u)); f(du, u, nothing, 0.0); du), fs)
        bad = Threads.Atomic{Int}(0)
        Threads.@threads for k in 1:2
            du = zeros(length(u))
            for _ in 1:300
                fs[k](du, u, nothing, 0.0)
                du == refs[k] || Threads.atomic_add!(bad, 1)
            end
        end
        @test bad[] == 0
    end
end

@testset "CSR right-hand side under the team" begin
    # `CpuThreaded` leaves this product to the generic `mul!`, so `CpuPolyester` is the
    # oracle, bit for bit; `CpuSerial` agrees to rounding, and so do the Jacobians.
    _, rT, duT, u = _csr_rhs(CpuThreadTeams())
    _, rP, duP, _ = _csr_rhs(CpuPolyester())
    _, rS, duS, _ = _csr_rhs(CpuSerial())
    @test rT.csr isa Bramble._CSRPattern{CpuThreadTeams}
    _csr_call(rT, duT, u)
    _csr_call(rP, duP, u)
    _csr_call(rS, duS, u)
    @test duT == duP
    @test duT ≈ duS
    @test alloc_test(_csr_call, rT, duT, u) == 0
    jac(rhs) = x -> (d = similar(x); _csr_call(rhs, d, x); d)
    @test ForwardDiff.jacobian(jac(rT), u) ≈ ForwardDiff.jacobian(jac(rS), u)
end

# ---------------------------------------------------------------------------------------
# Last: wrap the hook. A method on `Function` is more specific than the extension's, so it
# runs first for every closure `team.jl` hands over and `invoke`s the extension's, which
# stays in place; deleting it afterwards leaves the extension as it was.
# ThreadTeams lets the caller run a chunk whose worker has not taken it yet, so a short
# region can stay on one thread. The wrapper holds chunk 1 (the caller's) until another
# thread has marked a chunk, or for 1 s at most; on a busy CI runner a fixed 2 ms let the
# caller take every chunk. A team that never threads still fails once the second runs out.
const _REGIONS = Ref(0)
@eval Bramble function _team_chunks!(g::Function, n::Int)
    $(_REGIONS)[] += 1
    h = c -> begin
        Threads.atomic_or!($(_SEEN), UInt64(1) << ((Threads.threadid() - 1) % 64))
        if c == 1 && n > 1
            t = time_ns()
            while count_ones($(_SEEN)[]) < 2 && time_ns() - t < 1_000_000_000
            end
        end
        return g(c)
    end
    return invoke(_team_chunks!, Tuple{Any, Int}, h, n)
end

# A `CpuPolyester` operator runs its leaves on the Polyester hooks (S2.5), so the team never
# sees them: these rows go through the equality and loop checks above and stop here.
_polyester_op(name) = startswith(name, "mf, Polyester") || startswith(name, "mf unfused, Poly")

@testset "Reaches the team on two threads" begin
    @testset "$name" for (name, make) in _THREADING
        team = make(CpuThreadTeams())
        regions = _REGIONS[]
        if _polyester_op(name)
            team.call()
            @test _REGIONS[] == regions
        else
            _reset_seen!()
            team.call()
            @test _REGIONS[] > regions
            @test _threads_seen() >= 2
        end
    end
end

# A red-black half-sweep is one team region with the cached-geometry sink, the update inside
# the product's bands, and two on live weights: the colour product, then the banded update.
@testset "Red-black regions per half-sweep" begin
    for (f, per) in ((_rb_plain, 1), (_rb_live, 2))
        op = matrix_free_operator(f(gridspace(graded_mesh(CpuThreadTeams(), (33, 29)))))
        s = red_black_gauss_seidel(op; sweeps = 2)
        n = size(op, 1)
        x, b = ones(n), fill(0.5, n)
        smooth!(s, x, b)
        regions = _REGIONS[]
        smooth!(s, x, b)
        @test _REGIONS[] - regions == 2 * 2 * per
    end
end

# A divergence, a curl or a gradient variant is one team region per call, every direction
# inside its bands (gpena/Bramble.jl#1549); one region per direction counts 2 to 6 here.
const _ONE_REGION = ("divₕ!", "div₊ₕ!", "divcₕ!", "diṽₕ!", "div̽ₕ!", "curlₕ!", "curl₊ₕ!",
    "curlcₕ!", "curl̃ₕ!", "curl̽ₕ!", "∇cₕ!", "∇̃ₕ!", "∇̽ₕ!")

@testset "Vector calculus is one region per call" begin
    rows = [c
            for c in CASES
            if any(op -> startswith(c.name, op * " "), _ONE_REGION) && c.dim >= 2 &&
                   (c.dim < 3 || WITH_3D_TESTS)]
    @test length(rows) >= length(_ONE_REGION)
    @testset "$(c.name)" for c in rows
        team = _row(c.setup)(CpuThreadTeams())
        team.call()
        regions = _REGIONS[]
        team.call()
        @test _REGIONS[] - regions == 1
    end
end

# An exception from a team chunk reaches the caller as itself: `ThreadTeams` rethrows the
# chunk's own exception, not a `CompositeException`. The kernel throws only past
# `x[1] > 0.5`, so the caller's type probe at the first grid point cannot fake it. Every
# recovery check runs under the hold above, so `_threads_seen() >= 2` is real.
_boom(x) = (x[1] > 0.5 && error("boom"); 0.0)
_is_boom(err) = err isa ErrorException && err.msg == "boom"

# The restriction kernel and a semidiscrete coefficient refill (`update_coefficients!`, a
# team region with a user function), each followed by a healthy call on two threads.
function _sweep_rows(p)
    W = case_space(p, 2)
    κ = Rₕ(W, f_of_x)
    a = form(W, W, (u, v) -> innerₕ(u, v) + inner₊(κ * ∇ₕ(u), ∇ₕ(v)))
    sd = semidiscretize(a, form(W, v -> innerₕ(κ, v)); update_coefficients! = t -> Rₕ!(κ, _boom))
    r = Bramble.semidiscretize_rhs(sd)
    u = [0.3 + 0.7 * sin(0.37i) for i in 1:ndofs(W)]
    du = zeros(ndofs(W))
    return (
        restriction = (() -> Rₕ!(κ, _boom), () -> Rₕ!(κ, f_of_x)),
        coefficient = (() -> r(du, u, nothing, 0.4), () -> Rₕ!(κ, f_of_x))
    )
end

@testset "A team sweep's error reaches the caller" begin
    rows = _sweep_rows(CpuThreadTeams())
    for name in (:restriction, :coefficient)
        bad, good = getproperty(rows, name)
        @test _is_boom(thrown(bad))
        _reset_seen!()
        good()
        @test _threads_seen() >= 2
    end
end

# A composite filled by one function that returns a vector. The error must not hold the
# destinations: the team passes them as pointers, which nothing roots after the throw.
@testset "One function that returns no tuple" begin
    for policy in (CpuSerial(), CpuThreaded(), CpuPolyester(), CpuThreadTeams())
        W = case_space(policy, 2)
        u = element(W × W)
        for fill! in (Rₕ!, avgₕ!)
            err = thrown(() -> fill!(u, x -> [x[1], x[2]]))
            # `CpuThreaded` wraps its tasks' errors.
            @test err isa (policy isa CpuThreaded ? CompositeException : ArgumentError)
            @test occursin("ArgumentError: a function for every component must return a tuple",
                sprint(showerror, err))
        end
    end
end

@testset "A team sweep's error in a threaded loop" begin
    rows = _sweep_rows(CpuThreadTeams())
    errs = Vector{Any}(nothing, _K)
    Threads.@threads for i in 1:_K
        errs[i] = thrown(rows.restriction[1])
    end
    @test all(_is_boom, errs)
    _reset_seen!()
    rows.restriction[2]()
    @test _threads_seen() >= 2
end

# A plain-function source `innerₕ(_boom, v)` is sampled eagerly at build (`form`), and that
# sampling runs in a team chunk, so the throw is at build, not at `assemble`.
@testset "A plain-function source throws at build" begin
    W = case_space(CpuThreadTeams(), 2)
    @test _is_boom(thrown(() -> form(W, v -> innerₕ(_boom, v))))
    _reset_seen!()
    Bramble.assemble(form(W, v -> innerₕ(f_of_x, v)))
    @test _threads_seen() >= 2
end

Base.delete_method(which(Bramble._team_chunks!, Tuple{Function, Int}))

end # module
