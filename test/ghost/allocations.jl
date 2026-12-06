module AllocationsTests

# Every warm in-place call on the ghost path allocates nothing on `CpuSerial`
# (gpena/Bramble.jl#785): the matrix refill `assemble!(A, a)`, the pair refill
# `assemble!(A, F, a, l)` whose load reads `A_pad d ≠ 0`, `Bramble.lift!`, the load refill
# `assemble!(b, l)` with and without `dirichlet`, and `dirichlet_bc!` and `symmetrize!` on a
# ghost space. `CpuThreaded` spawns its tasks on every banded pass, so there each call is
# bounded by its padded or plain counterpart plus one task spawn per band pass of the ghost
# layer, and gives the same figure at two grid sizes. The later testsets refill a form
# whose coefficient changed on a ghost space, padded forms under the corner rule, an
# elasticity form under the facet rule (#813) and the polygon forms, the padded one alone
# included (#876); the last refuses a refill whose scale now reads an absent point (#876).
# The plain-and-ghost warm refill with `dirichlet` is in test/form/two_spaces.jl, and
# `CpuPolyester` is in test/ext/ghost_polyester.jl, where Polyester is loaded.

using Test
using Bramble
import Bramble
using Bramble: CpuSerial, CpuThreaded, D₋ₓ, D₋ᵧ, D̃ₓ, D̃ᵧ, D̽ₓ, D̽ᵧ, Dcₓ, Dcᵧ, Mₓ
using LinearAlgebra: norm
using SparseArrays: nonzeros

using ..TestUtils: WITH_3D_TESTS, WITH_SLOW_TESTS, ghost_mesh, padded

const K = [2.0 1.0; 1.0 2.0]

# The bytes of the third call of `f`, the first two compiling and warming it.
alloc(f::F) where {F} = (f(); f(); @allocated f())

laplacian(u, v) = innerₕ(-Δₕ(u), v)
complex_laplacian(u, v) = (1.0 + 0.5im) * innerₕ(-Δₕ(u), v)
source(v) = innerₕ(x -> 1 + x[1], v)          # of the mesh's element type
# Forms and loads whose element types widen each other on a Float32 mesh.
complex32_laplacian(u, v) = (1.0f0 + 0.5f0im) * innerₕ(-Δₕ(u), v)
wide_laplacian(u, v) = innerₕ(-2.0 * Δₕ(u), v)
source64(v) = innerₕ(x -> 1.0 + x[1], v)
complex32_source(v) = innerₕ(x -> ComplexF32(1 + x[1], 1), v)

function robin2(u)
    (:xmin => ∂ₙ(u) => 1.0, :xmax => u + ∂ₙ(u) => x -> x[2],
        :ymin => ∂ₙ(u) => 0.0, :ymax => 2.0 * u + ∂ₙ(u) => 1.0)
end
function conormal2(u)
    (:xmin => ∂ₙ(u; K) => 1.0, :xmax => u + ∂ₙ(u; K) => x -> x[2],
        :ymin => ∂ₙ(u; K) => 0.0, :ymax => 2.0 * u + ∂ₙ(u; K) => 1.0)
end
dirichlet2(u) = (:xmin => ∂ₙ(u) => 1.0, :xmax => ∂ₙₙ(u) => x -> x[1],
    :ymin => u => x -> x[1], :ymax => ∂ₙ(u) => 1.0)
robin1(u) = (:xmin => u + ∂ₙ(u) => 2.0, :xmax => ∂ₙ(u) => x -> x[1])
neumann0(u) = map(F -> F => ∂ₙ(u) => 0.0, (:xmin, :xmax, :ymin, :ymax))
function robin3(u)
    (:xmin => ∂ₙ(u) => 1.0, :xmax => u + ∂ₙ(u) => x -> x[3],
        :ymin => ∂ₙ(u) => 0.0, :ymax => ∂ₙ(u) => 0.0, :zmin => u => x -> x[1],
        :zmax => ∂ₙ(u) => 1.0)
end

# The pair refill, `lift!` and the matrix refill on `constrained(gridspace(Ω; ghosts),
# rel)`, warm, with the values each leaves behind and the references they must equal.
function warm_pair(pol, ns, ghosts, rel; f = laplacian, g = source, T = Float64)
    C = constrained(gridspace(ghost_mesh(pol, ns; T); ghosts), rel)
    a, l = form(C, C, f), form(C, g)
    A0, F0 = assemble(a, l)
    A, F = copy(A0), copy(F0)
    fill!(nonzeros(A), 0)
    fill!(F, 0)
    pair = alloc(() -> assemble!(A, F, a, l))
    u = A0 \ F0
    U0 = Bramble.lift(C, u)
    U = Bramble.lift(C, zero(u))
    lift = alloc(() -> Bramble.lift!(U, C, u))
    A2 = copy(A0)
    fill!(nonzeros(A2), 0)
    matrix = alloc(() -> assemble!(A2, a))
    return (; C, a, l, A0, F0, A, F, A2, u, U0, U, pair, lift, matrix)
end

# `F = E_vᵀ (F_pad − A_pad d)` and `U = E u + d` from the padded forms assembled on their
# own and the closure, sharing nothing with the banded passes.
function closure_reference(r, f, g)
    E, d = Bramble.closure(r.C)
    P = Bramble.padded_space(r.C)
    Ap = assemble(form(P, P, f))
    Fp = assemble(form(P, g))
    return transpose(E) * (Fp - Ap * d), E * r.u + d
end

relerr(X, Y) = norm(X - Y, Inf) / norm(Y, Inf)

# The serial pair refill equals `assemble(a, l)` bit for bit after three refills (a stale
# `F_pad − A_pad d` in the padded load would subtract the lift twice), the load and the lift
# equal the closure's own algebra, and every warm call allocates nothing.
function check_serial(ns, ghosts, rel; f = laplacian, g = source, T = Float64,
        tol = 1e-12)
    r = warm_pair(CpuSerial(), ns, ghosts, rel; f, g, T)
    @test any(!iszero, last(Bramble.closure(r.C)))     # the load reads `A_pad d`
    @test r.A == r.A0
    @test r.F == r.F0
    @test r.A2 == r.A0
    @test parent(r.U) == parent(r.U0)
    Fref, Uref = closure_reference(r, f, g)
    @test relerr(r.F, Fref) <= tol
    @test relerr(parent(r.U), Uref) <= tol
    @test r.pair == 0
    @test r.lift == 0
    @test r.matrix == 0
    return r
end

# A homogeneous Neumann space, so `d = 0` and its rows are the physical nodes: the load
# refills alone, and `dirichlet` replaces rows.
function warm_rows(pol, ns)
    C = constrained(gridspace(ghost_mesh(pol, ns); ghosts = :boundary), neumann0)
    a, l = form(C, C, laplacian), form(C, source)
    A, F = assemble(a, l)
    g = x -> x[2]
    A2, F2 = copy(A), copy(F)
    out = (
        matrix = alloc(() -> assemble!(A, a; dirichlet = :xmin)),
        matrix_two_labels = alloc(() -> assemble!(A, a; dirichlet = (:xmin, :xmax))),
        load = alloc(() -> assemble!(F, l)),
        load_dirichlet = alloc(() -> assemble!(F, l; dirichlet = :xmin => g)),
        pair_symmetrize = alloc(() -> assemble!(A2, F2, a, l; dirichlet = :xmin => g,
            symmetrize = true)),
        dirichlet_bc = alloc(() -> dirichlet_bc!(A, C, :xmin)),
        symmetrize = alloc(() -> symmetrize!(A, F, C, :xmin)),
        marker_bc = alloc(() -> dirichlet_bc!(A, C, :boundary)),
        matrix_marker = alloc(() -> assemble!(A, a; dirichlet = :boundary)),
        load_marker = alloc(() -> assemble!(F, l; dirichlet = :boundary => g)))
    A3, F3 = assemble(a, l; dirichlet = :xmin => g, symmetrize = true)
    return out, (A2, F2), (A3, F3)
end

# A band function that does nothing, with as many arguments as the widest ghost band
# (`_lifted_load_band!`): its warm `_run_bands!` is one task spawn of the policy.
noop_band!(args...) = nothing

function threaded_figures(ns)
    pol = CpuThreaded()
    r = warm_pair(pol, ns, :boundary, robin2)
    x = zeros(3)
    spawn = alloc(() -> Bramble._run_bands!(pol, noop_band!, x, x, x, x, x, x, x, x, x, x,
        x))
    a, l = r.a, r.l
    padded_matrix = alloc(() -> assemble!(a.A_pad, a.padded))
    padded_load = alloc(() -> assemble!(l.F_pad, l.padded))
    rows, _, _ = warm_rows(pol, ns)
    Ω = ghost_mesh(pol, ns)
    W = gridspace(Ω)
    Ap, Fp = assemble(form(W, W, laplacian), form(W, source))
    plain_bc = alloc(() -> dirichlet_bc!(Ap, W, :boundary))
    plain_symmetrize = alloc(() -> symmetrize!(Ap, Fp, W, :boundary))
    return (; spawn, padded_matrix, padded_load, plain_bc, plain_symmetrize, r.pair, r.lift,
        r.matrix, rows.load, rows.dirichlet_bc, rows.symmetrize, rows.marker_bc,
        rows_matrix = rows.matrix)
end

@testset "Warm ghost calls allocate (#785)" begin
    @testset "2D Robin pair and lift!" begin
        check_serial((9, 11), :boundary, robin2)
        check_serial((30, 33), :boundary, robin2)
    end

    @testset "2D conormal corners" begin
        check_serial((9, 11), :boundary, conormal2)
    end

    @testset "2D named facets, Dirichlet u => g" begin
        check_serial((9, 11), (:xmin, :xmax, :ymax), dirichlet2)
    end

    @testset "1D Robin pair and lift!" begin
        check_serial((17,), :boundary, robin1)
    end

    @testset "Float32 pair and lift!" begin
        r = check_serial((9, 11), :boundary, robin2; T = Float32, tol = 1e-4)
        @test eltype(r.F) == Float32
        @test eltype(r.U) == Float32
    end

    # A complex form with a real load: `F_pad − A_pad d` is complex, and the load forms it
    # inside its single banded pass, with no buffer to allocate.
    @testset "Complex form, real load" begin
        r = check_serial((9, 11), :boundary, robin2; f = complex_laplacian)
        @test eltype(r.F) == ComplexF64
        @test eltype(r.l.F_pad) == Float64
        @test norm(imag(r.F)) > 1e-6 * norm(r.F)          # the complex lift reaches F
        @test eltype(r.U) == ComplexF64
    end

    # On a Float32 mesh, form and load types that widen each other: a ComplexF32 form
    # with a Float64 load, and a Float64-coefficient form with a ComplexF32 load, both
    # giving ComplexF64.
    @testset "Form and load widen each other" begin
        for (f, g) in ((complex32_laplacian, source64), (wide_laplacian, complex32_source))
            r = check_serial((9, 11), :boundary, robin2; f, g, T = Float32, tol = 1e-5)
            @test eltype(r.F) == ComplexF64
            @test eltype(r.F) != eltype(r.l.F_pad)
            @test eltype(r.F) != eltype(r.a.A_pad)
        end
    end

    WITH_3D_TESTS && @testset "3D Robin and Dirichlet relations" begin
        check_serial((5, 6, 4), (:xmin, :xmax, :ymin, :ymax, :zmax), robin3)
    end

    @testset "Rows, load, dirichlet_bc!, symmetrize!" begin
        for ns in ((9, 11), (30, 33))
            out, (A2, F2), (A3, F3) = warm_rows(CpuSerial(), ns)
            for (k, n) in pairs(out)
                @test n == 0
            end
            @test A2 == A3                  # the warm pair with rows replaced, symmetrized
            @test F2 == F3
        end
    end

    # `CpuThreaded` allocates its tasks: each ghost call is bounded by its padded or plain
    # counterpart plus one spawn per band pass it adds (the reduction 1, the load 1,
    # `lift!` 1), and nothing grows with the grid.
    #
    # A pass can also settle, for the rest of the process, into re-boxing its `@threads`
    # body closures in every task (`Threads._ThreadsFun` reaches the body through a dynamic
    # call): `nthreads × 2 × closure` bytes more, the same at every size, as in
    # test/form/ghost_semidiscrete.jl. Which passes do so varies from run to run, and only
    # the ubuntu nightly has shown it: `lift!` at 2224 B and the load at 3984 B, each
    # 4 × 2 × 80 B over the idle figure. So each bound allows that for the closures of the
    # passes on its left, which come to 288 B (the padded matrix), 256 B (the padded
    # load), 128 B (the lifted load) and 80 B (the reduction, the load's ghost band and
    # `lift!`).
    reboxed(bytes...) = 2 * Threads.nthreads() * sum(bytes)
    @testset "CpuThreaded bound" begin
        f1 = threaded_figures((9, 11))
        f2 = threaded_figures((30, 33))
        @test f1 == f2
        s = f1.spawn
        @test f1.matrix <= f1.padded_matrix + s + reboxed(288, 80)
        @test f1.rows_matrix <= f1.padded_matrix + s + reboxed(288, 80)
        @test f1.load <= f1.padded_load + s + reboxed(256, 80)
        @test f1.pair <= f1.padded_matrix + f1.padded_load + 2s + reboxed(288, 80, 256, 128)
        @test f1.lift <= s + reboxed(80)
        @test f1.dirichlet_bc <= f1.plain_bc
        @test f1.marker_bc <= f1.plain_bc
        @test f1.symmetrize <= f1.plain_symmetrize
    end

    @testset "Refusals of the in-place calls" begin
        r = warm_pair(CpuSerial(), (9, 11), :boundary, robin2)
        C, a, l, A, F, u = r.C, r.a, r.l, r.A, r.F, r.u
        # another space, the same padded size: `U` must live on the padded space of `C`
        C2 = constrained(gridspace(ghost_mesh(CpuSerial(), (9, 11)); ghosts = :boundary),
            robin2)
        @test_throws ArgumentError Bramble.lift!(Bramble.lift(C2, u), C, u)
        @test_throws ArgumentError Bramble.lift!(r.U, C, u[1:(end - 1)])
        msg = try
            Bramble.lift!(r.U, C, u[1:(end - 1)])
        catch e
            sprint(showerror, e)
        end
        @test occursin("lift!(uₕ, Wₕ, u)", msg)
        @test_throws ArgumentError Bramble.lift!(r.U, C, complex.(u))
        @test_throws ArgumentError assemble!(A, zeros(Float32, length(F)), a, l)
        @test_throws DimensionMismatch assemble!(A, zeros(length(F) + 1), a, l)
        @test_throws ArgumentError assemble!(A[:, 1:(end - 1)], F, a, l)
        @test_throws ArgumentError assemble!(A, F, a, l; symmetrize = true)
        @test_throws ArgumentError assemble!(F, l)              # `d ≠ 0` needs the pair
        # the refusals left the system as it was
        @test A == r.A0
        @test F == r.F0
    end
end

@testset "Warm refill follows a coefficient" begin
    for ns in ((11,), (9, 10))
        Wg = gridspace(ghost_mesh(CpuSerial(), ns); ghosts = :boundary)
        β = Ref(1.0)
        a = form(Wg, Wg, (u, v) -> inner₊(β * ∇ₕ(u), ∇ₕ(v)) + innerₕ(Dcₓ(u), v))
        A = assemble(a)
        A0 = copy(A)
        β[] = 3.0
        assemble!(A, a)
        assemble!(A, a)
        @test (@allocated assemble!(A, a)) == 0
        @test A ≈ 3 * A0 - 2 * assemble(form(Wg, Wg, (u, v) -> innerₕ(Dcₓ(u), v)))
        # a repeated assemble gives an equal, separate matrix
        B = assemble(a)
        @test B == A && B !== A
        l = form(Wg, v -> innerₕ(x -> 1.0 + x[1], v))
        b = assemble(l)
        assemble!(b, l)
        @test (@allocated assemble!(b, l)) == 0
    end
end

@testset "Warm refill, padded corner rule" begin
    P = padded(ghost_mesh(CpuSerial(), (9, 9)))
    Kc = [1.0 0.5; 0.5 2.0]
    L(u) = Kc[1, 1] * D̃ₓ(D₋ₓ(u)) + 2 * Kc[1, 2] * Dcₓ(Dcᵧ(u)) + Kc[2, 2] * D̃ᵧ(D₋ᵧ(u))
    a = form(P, P, (u, v) -> innerₕ(L(u), v))
    A = assemble(a)
    @test alloc(() -> assemble!(A, a)) == 0
    b = form(P, P, (u, v) -> innerₕ(D̽ₓ(D̽ᵧ(u)), D̽ᵧ(D̽ₓ(v))))
    B = assemble(b)
    @test alloc(() -> assemble!(B, b)) == 0
    c = 1.0 .+ 0.5 .* sin.(1:Bramble.npoints(Bramble.mesh(P)))
    for X in (u -> Dcₓ(c * Dcᵧ(u)), u -> Dcₓ(Dcᵧ(u) + 2.0 * D₋ᵧ(u)))
        s = form(P, P, (u, v) -> innerₕ(X(u), v))
        S = assemble(s)
        @test alloc(() -> assemble!(S, s)) == 0
    end
end

# Elasticity, `−μ Δₕ uᵢ − (λ + μ) Σⱼ ∂ᵢ∂ⱼ uⱼ`, with a traction on `:xmin` and `:ymin`: the
# relations there read both components, so the padded form carries the facet rule
# (stencil_eval.jl, #813) and its refill must stay free too.
const λe, μe = 2.0, 0.5
Ke(i, j) = [λe * (i == d) * (j == e) + μe * ((i == j) * (d == e) + (i == e) * (j == d))
            for d in 1:2, e in 1:2]
mixed2(u, i, j) = i == 1 ? Dcₓ(Dcᵧ(u(j))) : Dcᵧ(Dcₓ(u(j)))
function elasticity2(u, v)
    row(i) = innerₕ(-μe * Δₕ(u(i)), v(i)) +
             innerₕ(-(λe + μe) * (i == 1 ? D̃ₓ(D₋ₓ(u(1))) : D̃ᵧ(D₋ᵧ(u(2)))), v(i))
    return row(1) + row(2) + innerₕ(-(λe + μe) * mixed2(u, 1, 2), v(1)) +
           innerₕ(-(λe + μe) * mixed2(u, 2, 1), v(2))
end
traction_tr(u, i) = ∂ₙ(u(1); K = Ke(i, 1)) + ∂ₙ(u(2); K = Ke(i, 2))
function traction2(u)
    return (map(i -> :xmin => traction_tr(u, i) => 1.0, (1, 2))...,
        map(i -> :ymin => traction_tr(u, i) => 0.0, (1, 2))...,
        map(i -> :xmax => u(i) => x -> 2 - x[2], (1, 2))...,
        map(i -> :ymax => u(i) => 0.0, (1, 2))...,
        map(i -> :xmax => ∂ₙₙ(u(i)) => 0.0, (1, 2))...,
        map(i -> :ymax => ∂ₙₙ(u(i)) => 0.0, (1, 2))...)
end

@testset "Warm refill, facet rule (#813)" begin
    S = gridspace(ghost_mesh(CpuSerial(), (12, 11)); ghosts = :boundary)
    V = S^Val(2)
    C = constrained(V, traction2)
    a = form(C, C, elasticity2)
    A0 = assemble(a)
    A = copy(A0)
    fill!(nonzeros(A), 0)
    @test alloc(() -> assemble!(A, a)) == 0
    @test A == A0
    @test alloc(() -> assemble!(a.A_pad, a.padded)) == 0
    # the padded form is the marked one: the plain elasticity form differs from it
    P = Bramble.padded_space(V)
    @test !(assemble(form(P, P, elasticity2)) ≈ a.A_pad)
    # the threaded refill replays the same recording, the term split per point as the
    # recording split it (`_SplitTerm`)
    WITH_SLOW_TESTS && @testset "Threaded refill matches serial (#813)" begin
        St = gridspace(ghost_mesh(CpuThreaded(), (12, 11)); ghosts = :boundary)
        Ct = constrained(St^Val(2), traction2)
        at = form(Ct, Ct, elasticity2)
        At = assemble(at)
        fill!(nonzeros(At), 0)
        assemble!(At, at)
        @test relerr(At, A0) <= 1e-12
    end
end

@testset "Warm refill on polygon spaces" begin
    V = [(0.0, 2.0), (2.0, 0.0), (4.0, 0.0), (6.0, 2.0), (6.0, 3.0), (4.0, 3.0),
        (4.0, 5.0), (2.0, 5.0), (0.0, 3.0)]
    Ω = domain(interval(0.0, 6.0) × interval(0.0, 5.0), :P => Bramble.polygon(V))
    U, W = Bramble.polygon_spaces(mesh(Ω, (10, 9), (false, false)), :P, x -> 1.0)
    mixed(w) = Dcₓ(Dcᵧ(w)) + Dcᵧ(Dcₓ(w))
    a = form(U, W, (w, v) -> innerₕ(-1.0 * Δₕ(w) - 0.3 * mixed(w), v))
    l = form(W, v -> innerₕ(x -> 1.0, v))
    A, F = assemble(a, l)
    A0, F0 = copy(A), copy(F)
    fill!(nonzeros(A), 0)
    fill!(F, 0)
    @test alloc(() -> assemble!(A, F, a, l)) == 0
    @test A == A0
    @test F == F0
    # the padded refill alone, walked factor by factor on the ghost space (#876), over the
    # rows the test closure reads (#884)
    Ap0 = copy(a.A_pad)
    fill!(nonzeros(a.A_pad), 0)
    @test alloc(() -> Bramble._assemble_padded!(a)) == 0
    @test a.A_pad == Ap0
    # and over the whole padded grid, into a matrix of its own (#876)
    Bp = assemble(a.padded)
    Bp0 = copy(Bp)
    fill!(nonzeros(Bp), 0)
    @test alloc(() -> assemble!(Bp, a.padded)) == 0
    @test Bp == Bp0
end

# A scale that is isbits and yet not constant: its value is a global's (#876).
const SCALE = Ref(0.0)
struct GlobalScale <: Real end
Base.Float64(::GlobalScale) = SCALE[]
Base.convert(::Type{Float64}, s::GlobalScale) = Float64(s)
Base.promote_rule(::Type{GlobalScale}, ::Type{Float64}) = Float64
Base.promote_rule(::Type{GlobalScale}, ::Type{Int}) = Float64
Base.:*(a::GlobalScale, b::GlobalScale) = Float64(a) * Float64(b)
Base.:+(a::GlobalScale, b::GlobalScale) = Float64(a) + Float64(b)
Base.iszero(s::GlobalScale) = iszero(Float64(s))
Base.isinteger(::GlobalScale) = false
Base.show(io::IO, s::GlobalScale) = print(io, "GlobalScale(", Float64(s), ")")
Base.zero(::Type{GlobalScale}) = 0.0
Base.one(::Type{GlobalScale}) = 1.0
Base.:(==)(s::GlobalScale, b::Real) = Float64(s) == b
# So is an `Irrational` of a new symbol: the type is open to any.
const KNOB = Ref(0.0)
Base.Float64(::Irrational{:knob876}) = KNOB[]
Base.iszero(::Irrational{:knob876}) = iszero(KNOB[])

# A refill skips the absent-read check only for a term whose scales are Base numbers, fixed
# since the recording (#876): with a grid-function, `Ref`, `GlobalScale` or new `Irrational`
# scale zero where the operand reads past a corner, the recording passes and the refill
# after the scale changes refuses.
@testset "Refill re-checks absent reads (#876)" begin
    P = padded(ghost_mesh(CpuSerial(), (9, 9)))
    c = zeros(Bramble.npoints(Bramble.mesh(P)))
    β = Ref(0.0)
    for (X, set!) in ((u -> c * Dcᵧ(u), () -> fill!(c, 1.0)),
        (u -> β * Dcᵧ(u), () -> β[] = 1.0),
        (u -> GlobalScale() * Dcᵧ(u), () -> SCALE[] = 1.0),
        (u -> Irrational{:knob876}() * Dcᵧ(u), () -> KNOB[] = 1.0))
        a = form(P, P, (u, v) -> innerₕ(Dcₓ(Mₓ(X(u))), v))
        A = assemble(a)
        assemble!(A, a)
        set!()
        @test_throws ArgumentError assemble!(A, a)
        msg = try
            assemble!(A, a)
            "no refusal"
        catch e
            sprint(showerror, e)
        end
        @test occursin("a padded point that does not exist", msg)
    end
end

end
