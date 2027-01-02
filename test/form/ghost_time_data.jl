module GhostTimeDataTests

# Relation data that depend on time, `(x, t) -> …` (gpena/Bramble.jl#776): the closure
# keeps its `E` and its affine part becomes `d(t) = L g(t)`, which `_lift_affine!` evaluates
# with no block solve and no allocation, and `lift(Cₕ, u, t)` lifts with. Every reference
# is a space rebuilt with the data frozen at `t`, `x -> g(x, t)`, which takes the static
# path's block solves and shares no code with the map. Seeded random meshes only; 3D runs
# nightly (`WITH_3D_TESTS`). `CpuPolyester` is in test/ext/ghost_polyester.jl.

using Test
using Bramble
import Bramble
using Bramble: CpuSerial, CpuThreaded
using LinearAlgebra: norm
using SparseArrays: nonzeros
using ForwardDiff: ForwardDiff
using DifferentiationInterface: AutoForwardDiff
import DifferentiationInterface as DI

using ..TestUtils: GHOST_K, WITH_3D_TESTS, alloc, datum_at, ghost_mesh, refuses, relerr,
                   thrown

const TIMES = (0.0, 0.3, 1.7)

# `rels(t)` builds the relations with the data as given (`nothing`) or frozen at `t`: the
# space with time data and its frozen references, on the ghost space `W`.
spaces(W, rels) = (constrained(W, rels(nothing)), t -> constrained(W, rels(t)))

# Against the frozen spaces at each time: `E`, `d(t)` from `_lift_affine!`, `lift(C, u, t)`
# and `lift!(uₕ, C, u, t)`.
function matches_frozen(C, Cfix; tol = 1e-13, times = TIMES)
    n = Bramble.ndofs(C)
    u = collect(range(-1, 2; length = n)) .^ 2
    u = convert(Vector{eltype(Bramble.closure(C)[2])}, u)
    d = similar(Bramble.closure(C)[2])
    uₕ = Bramble.lift(C, u, first(times))
    for t in times
        Ct = Cfix(t)
        Et, dt = Bramble.closure(Ct)
        @test Bramble.ndofs(Ct) == n
        @test Bramble.closure(C)[1] == Et
        @test relerr(Bramble._lift_affine!(d, C, t), dt; p = Inf, floor = eps()) <= tol
        Ut = parent(Bramble.lift(Ct, u))
        U = parent(Bramble.lift(C, u, t))
        @test relerr(U, Ut; p = Inf, floor = eps()) <= tol
        @test parent(Bramble.lift!(uₕ, C, u, t)) == U
    end
    @test any(t -> norm(Bramble.closure(Cfix(t))[2] - Bramble.closure(Cfix(0.0))[2]) > 0.1,
        times)   # the data do change `d`
    return nothing
end

function rels2d(t)
    u -> (:xmin => ∂ₙ(u) => datum_at((x, s) -> sin(s) + x[2] * cos(s), t),
        :xmax => u + 0.5 * ∂ₙ(u) => datum_at((x, s) -> s * x[2], t),
        :ymin => u => datum_at((x, s) -> exp(-s) * x[1], t),
        :ymax => ∂ₙₙ(u) => 1.0)
end

@testset "2D Neumann, Robin, ∂ₙₙ, Dirichlet" begin
    W = gridspace(ghost_mesh(CpuSerial(), (6, 7)); ghosts = (:xmin, :xmax, :ymax))
    C, Cfix = spaces(W, rels2d)
    @test C.td isa Bramble._TimeData
    @test relerr(Bramble.closure(C)[2], Bramble.closure(Cfix(0.0))[2]; p = Inf, floor = eps()) <= 1e-13
    matches_frozen(C, Cfix)
end

@testset "1D Neumann and Robin in time" begin
    W = gridspace(ghost_mesh(CpuSerial(), (9,)); ghosts = :boundary)
    rels(t) = u -> (:xmin => ∂ₙ(u) => datum_at((x, s) -> cos(3s) + x[1], t),
        :xmax => 2.0 * u + ∂ₙ(u) => datum_at((x, s) -> s^2 - x[1], t))
    matches_frozen(spaces(W, rels)...)
    # One datum in time, the other static, and a Dirichlet relation in time.
    W1 = gridspace(ghost_mesh(CpuSerial(), (9,)); ghosts = (:xmax,))
    rels1(t) = u -> (:xmin => u => datum_at((x, s) -> 1 + s, t), :xmax => ∂ₙ(u) => x -> x[1])
    matches_frozen(spaces(W1, rels1)...)
end

@testset "Conormal corner blocks in time" begin
    W = gridspace(ghost_mesh(CpuSerial(), (7, 6)); ghosts = :boundary)
    rels(t) = u -> (:xmin => ∂ₙ(u; K = GHOST_K) => datum_at((x, s) -> sin(s) * x[2], t),
        :xmax => u + ∂ₙ(u; K = GHOST_K) => datum_at((x, s) -> cos(s) + x[2], t),
        :ymin => ∂ₙ(u; K = GHOST_K) => 0.5,
        :ymax => 2.0 * u + ∂ₙ(u; K = GHOST_K) => datum_at((x, s) -> s * x[1]^2, t))
    C, Cfix = spaces(W, rels)
    matches_frozen(C, Cfix; tol = 1e-12)
end

@testset "Dirichlet in time at a shared corner" begin
    # Two Dirichlet facets meet at (0, 0), where both data are `s`. The ghost relations on
    # xmax and ymax read the fixed nodes of xmin and ymin, and xmin carries ghosts that
    # its own ghost relation solves for, reading the fixed nodes it is beside.
    W = gridspace(ghost_mesh(CpuSerial(), (6, 7)); ghosts = (:xmin, :xmax, :ymax))
    rels(t) = u -> (:xmin => u => datum_at((x, s) -> s + x[2]^2, t),
        :ymin => u => datum_at((x, s) -> s + x[1], t),
        :xmin => ∂ₙ(u) => datum_at((x, s) -> s * x[2], t),
        :xmax => ∂ₙ(u) => datum_at((x, s) -> exp(s) * x[2], t),
        :ymax => u + ∂ₙ(u) => 1.0)
    matches_frozen(spaces(W, rels)...)
end

@testset "Static data keep the static path" begin
    W = gridspace(ghost_mesh(CpuSerial(), (6, 7)); ghosts = (:xmin, :xmax, :ymax))
    C = constrained(W, rels2d(0.4))
    @test C.td === nothing
    u = collect(1.0:Bramble.ndofs(C))
    U = parent(Bramble.lift(C, u))
    @test parent(Bramble.lift(C, u, 0.0)) == U
    @test parent(Bramble.lift(C, u, 2.5)) == U
    d = similar(Bramble.closure(C)[2])
    @test Bramble._lift_affine!(d, C, 7.0) == Bramble.closure(C)[2]
    @test parent(Bramble.lift!(Bramble.lift(C, u), C, u, 1.0)) == U
end

@testset "Without a time, the load refuses" begin
    W = gridspace(ghost_mesh(CpuSerial(), (6, 7)); ghosts = (:xmin, :xmax, :ymax))
    C, Cfix = spaces(W, rels2d)
    u = ones(Bramble.ndofs(C))
    # The message names the call made, `lift(Cₕ, u, t)` and `semidiscretize`.
    refused(f, call) = refuses(f, "ArgumentError: $call has no", "lift(Cₕ, u, t)", "semidiscretize")
    @test refused(() -> Bramble.lift(C), "lift(Wₕ)")
    @test refused(() -> Bramble.lift(C, u), "lift(Wₕ, u)")
    @test refused(() -> Bramble.lift!(Bramble.lift(C, u, 0.0), C, u), "lift!(uₕ, Wₕ, u)")
    a = form(C, C, (w, v) -> inner₊(∇ₕ(w), ∇ₕ(v)))
    l = form(C, v -> innerₕ(x -> 1.0, v))
    @test refused(() -> assemble(a, l), "assemble(a, l)")
    A0 = assemble(a)
    F0 = zeros(Bramble.ndofs(C))
    @test refused(() -> assemble!(A0, F0, a, l), "assemble!(A, F, a, l)")
    @test refused(() -> assemble(l), "assemble(l)")
    @test refused(() -> assemble!(zeros(Bramble.ndofs(C)), l), "assemble!(b, l)")
    @test_throws ArgumentError constrained(C, rels2d(nothing))
    # `form` and `assemble(a)` read `E` only: the frozen space's matrix, bit for bit.
    Ct = Cfix(0.8)
    @test A0 == assemble(form(Ct, Ct, (w, v) -> inner₊(∇ₕ(w), ∇ₕ(v))))
    @test assemble!(copy(A0), a) == A0
end

@testset "The load's lift reads every d(t) column" begin
    # Data that vanish at t = 0 leave `d(0) = 0` on their facets; the form's `A_pad d` map
    # must still cover every column `d(t)` can touch, or the load at a later `t` drops it.
    W = gridspace(ghost_mesh(CpuSerial(), (6, 7)); ghosts = (:xmin, :xmax, :ymax))
    rels(t) = u -> (:xmin => ∂ₙ(u) => datum_at((x, s) -> s * (1 + x[2]), t),
        :xmax => u + ∂ₙ(u) => datum_at((x, s) -> sin(s), t),
        :ymin => u => datum_at((x, s) -> s * x[1], t),
        :ymax => ∂ₙ(u) => 0.0)
    C, Cfix = spaces(W, rels)
    @test iszero(Bramble.closure(C)[2])
    f(w, v) = innerₕ(-Δₕ(w), v)
    g(v) = innerₕ(x -> 1.0 + x[1], v)
    a, l = form(C, C, f), form(C, g)
    A = assemble(a)
    for t in (0.5, 1.3)
        Ct = Cfix(t)
        At, Ft = assemble(form(Ct, Ct, f), form(Ct, g))
        @test A == At
        Bramble._lift_affine!(C.d, C, t)          # what a load at `t` lifts with
        F = zeros(Bramble.ndofs(C))
        Bramble._assemble_ghost_load!(F, a, l)
        @test relerr(F, Ft; p = Inf, floor = eps()) <= 1e-12
    end
end

# A datum closing over a number, as a frequency read from a parameter.
wave(ω) = (x, s) -> cos(ω * s) + x[2]

@testset "Threaded d(t) equals serial" begin
    rels(t) = u -> (:xmin => ∂ₙ(u; K = GHOST_K) => datum_at((x, s) -> sin(s) * x[2], t),
        :xmax => u + ∂ₙ(u; K = GHOST_K) => datum_at(wave(2.0), t),
        :ymin => ∂ₙ(u; K = GHOST_K) => 0.5,
        :ymax => u => datum_at((x, s) -> s * x[1], t),
        :ymax => ∂ₙ(u; K = GHOST_K) => datum_at((x, s) -> s - x[1], t))
    C0 = constrained(gridspace(ghost_mesh(CpuSerial(), (9, 11)); ghosts = :boundary),
        rels(nothing))
    C1 = constrained(gridspace(ghost_mesh(CpuThreaded(), (9, 11)); ghosts = :boundary),
        rels(nothing))
    @test Bramble.execution_policy(Bramble.padded_space(C1)) == CpuThreaded()
    u = collect(range(0.0, 1.0; length = Bramble.ndofs(C0)))
    d0, d1 = similar(C0.d), similar(C1.d)
    for t in TIMES
        @test Bramble._lift_affine!(d1, C1, t) == Bramble._lift_affine!(d0, C0, t)
        @test parent(Bramble.lift(C1, u, t)) == parent(Bramble.lift(C0, u, t))
    end
end

@testset "Float32 space with time data" begin
    rels(t) = u -> (:xmin => ∂ₙ(u) => datum_at((x, s) -> sin(s) + x[2] * cos(s), t),
        :xmax => u + 0.5f0 * ∂ₙ(u) => datum_at((x, s) -> s * x[2], t),
        :ymin => u => datum_at((x, s) -> exp(-s) * x[1], t),
        :ymax => ∂ₙₙ(u) => 1.0f0)
    W = gridspace(ghost_mesh(CpuSerial(), (6, 7); T = Float32);
        ghosts = (:xmin, :xmax, :ymax))
    C, Cfix = spaces(W, rels)
    @test eltype(C.d) == Float32 && eltype(C.td.g) == Float32
    matches_frozen(C, t -> Cfix(Float32(t)); tol = 1.0f-5, times = Float32.(TIMES))
    d = similar(C.d)
    let d = d, C = C
        @test alloc(() -> Bramble._lift_affine!(d, C, 0.4f0)) == 0
    end
end

@testset "_lift_affine! infers and allocates 0 B" begin
    W = gridspace(ghost_mesh(CpuSerial(), (6, 7)); ghosts = (:xmin, :xmax, :ymax))
    C = constrained(W, rels2d(nothing))
    d = similar(C.d)
    @test (@inferred Bramble._lift_affine!(d, C, 0.4)) === d
    u = ones(Bramble.ndofs(C))
    @test (@inferred Bramble.lift(C, u, 0.4)) isa Bramble.VectorElement
    U = Bramble.lift(C, u, 0.0)
    let d = d, C = C, U = U, u = u
        @test alloc(() -> Bramble._lift_affine!(d, C, 0.4)) == 0
        @test alloc(() -> Bramble.lift!(U, C, u, 0.4)) == 0
    end
    @test_throws DimensionMismatch Bramble._lift_affine!(zeros(3), C, 0.4)
end

@testset "A Dual time gives ∂d/∂t" begin
    # `d` is linear in the data, so `∂d/∂t` is the `d` of the space whose data are `∂ₜg`
    # and whose static data are 0: the frozen reference of the derivative.
    W = gridspace(ghost_mesh(CpuSerial(), (6, 7)); ghosts = (:xmin, :xmax, :ymax))
    rels(g, h, k) = u -> (:xmin => ∂ₙ(u) => g, :xmax => u + ∂ₙ(u) => h,
        :ymin => u => k, :ymax => ∂ₙ(u) => 0.0)
    C = constrained(W, rels((x, t) -> sin(t) * (1 + x[2]), (x, t) -> t^2 * x[2],
        (x, t) -> exp(-t) * x[1]))
    t0 = 0.7
    ref = Bramble.closure(constrained(W, rels(x -> cos(t0) * (1 + x[2]),
        x -> 2t0 * x[2], x -> -exp(-t0) * x[1])))[2]
    u = collect(range(-1.0, 1.0; length = Bramble.ndofs(C)))
    dlift = DI.derivative(t -> parent(Bramble.lift(C, u, t)), AutoForwardDiff(), t0)
    @test relerr(dlift, ref; p = Inf, floor = eps()) <= 1e-12
    daff = DI.derivative(t -> Bramble._lift_affine!(similar(C.d, typeof(t)), C, t),
        AutoForwardDiff(), t0)
    @test relerr(daff, ref; p = Inf, floor = eps()) <= 1e-12
    # The stored buffer still serves a plain time afterwards.
    @test relerr(Bramble._lift_affine!(similar(C.d), C, t0),
        parent(Bramble.lift(C, zeros(Bramble.ndofs(C)), t0)); p = Inf, floor = eps()) == 0
end

# Data in time carrying a `Dual` or a complex number widen the stored `d` and data buffer
# (#1111). Every datum is `θ` times a fixed one, so `∂d(t)/∂θ` is `d(t)` at `θ = 1`,
# exactly; a complex datum `p + im q` gives `d_p(t) + im d_q(t)`.
@testset "Dual and complex data in time" begin
    W = gridspace(ghost_mesh(CpuSerial(), (6, 7); seed = 4); ghosts = (:xmin, :xmax, :ymax))
    rels(θ) = u -> (:xmin => ∂ₙ(u) => (x, s) -> θ * (sin(s) + x[2]),
        :xmax => u + 0.5 * ∂ₙ(u) => (x, s) -> θ * s * x[2],
        :ymin => u => (x, s) -> θ * exp(-s) * x[1], :ymax => ∂ₙₙ(u) => 0.0)
    t = 0.9
    function d(θ)
        C = constrained(W, rels(θ))
        return Bramble._lift_affine!(similar(C.d), C, t)
    end
    ref = d(1.0)
    @test norm(ref) > 0.1
    @test relerr(DI.derivative(d, AutoForwardDiff(), 3.0), ref; p = Inf, floor = eps()) <= 1e-13
    Cz = constrained(W, rels(1.0 + 0.5im))
    @test eltype(Cz.d) === ComplexF64 && eltype(Cz.td.g) === ComplexF64
    @test relerr(Bramble._lift_affine!(similar(Cz.d), Cz, t), (1.0 + 0.5im) * ref; p = Inf, floor = eps()) <= 1e-13
    u = collect(range(-1.0, 1.0; length = Bramble.ndofs(Cz)))
    @test relerr(parent(Bramble.lift(Cz, u, t)),
        parent(Bramble.lift(constrained(W, rels(1.0)), u, t)) + 0.5im * ref; p = Inf, floor = eps()) <= 1e-13
    # A datum `0.0` at the first point or at t = 0 and a `Dual` or complex number elsewhere:
    # its inferred type, not its value there, widens the buffer. Linear in θ, as above.
    ramps = (θ -> (x, s) -> s < 0.5 ? 0.0 : θ * (s - 0.5),
        θ -> (x, s) -> x[2] < 1.0 ? 0.0 : θ * s)
    for ramp in ramps
        rr(θ) = u -> (:xmin => ∂ₙ(u) => 0.0, :xmax => u + ∂ₙ(u) => ramp(θ),
            :ymin => u => 0.0, :ymax => ∂ₙ(u) => 0.0)
        function dr(θ)
            C = constrained(W, rr(θ))
            return Bramble._lift_affine!(similar(C.d), C, t)
        end
        rref = dr(1.0)
        @test norm(rref) > 0.1
        @test relerr(DI.derivative(dr, AutoForwardDiff(), 3.0), rref; p = Inf, floor = eps()) <= 1e-13
        @test relerr(dr(0.5im), 0.5im * rref; p = Inf, floor = eps()) <= 1e-13
    end
    # Float32 data in time on a Float32 space keep its type
    W32 = gridspace(ghost_mesh(CpuSerial(), (6, 7); seed = 4, T = Float32);
        ghosts = (:xmin, :xmax, :ymax))
    C64 = constrained(W32, rels(1.0))   # Float64 data
    @test eltype(C64.d) === Float32 && eltype(C64.td.g) === Float32
    @test eltype(constrained(W32, rels(1.0f0 + 0.5f0im)).td.g) === ComplexF32
end

@testset "Concurrent lifts at two times" begin
    W = gridspace(ghost_mesh(CpuSerial(), (30, 33)); ghosts = (:xmin, :xmax, :ymax))
    C = constrained(W, u -> (:xmin => ∂ₙ(u) => (x, t) -> t * (1 + x[2]),
        :xmax => ∂ₙ(u) => 0.0, :ymax => ∂ₙ(u) => (x, t) -> t * x[1]))
    u = zeros(Bramble.ndofs(C))
    refs = map(t -> parent(Bramble.lift(C, u, t)), (1.0, 2.0))
    @test refs[1] != refs[2]
    bad = Threads.Atomic{Int}(0)
    @sync for k in 1:2
        Threads.@spawn begin
            t = Float64(k)
            U = Bramble.lift(C, u, t)
            g = Bramble._affine_buffer(C)
            for _ in 1:300
                parent(Bramble.lift(C, u, t)) == refs[k] || Threads.atomic_add!(bad, 1)
                Bramble.lift!(U, C, u, t, g)
                parent(U) == refs[k] || Threads.atomic_add!(bad, 1)
            end
        end
    end
    @test bad[] == 0
    # A caller's buffer of the wrong length is refused.
    @test_throws DimensionMismatch Bramble._lift_affine!(similar(C.d), C, 1.0, zeros(2))
end

# With a time, `lift!` checks the length of `uₕ`, on a space of either kind of data, then that
# of the buffer, before it writes either: the bands read and write unchecked.
@testset "Timed lift! checks its lengths" begin
    W = gridspace(ghost_mesh(CpuSerial(), (9,)); ghosts = :boundary)
    rels(t) = u -> (:xmin => ∂ₙ(u) => datum_at((x, s) -> sin(s), t), :xmax => ∂ₙ(u) => 0.0)
    timed = constrained(W, rels(nothing))
    for (kind, C) in (("timed", timed), ("static", constrained(W, rels(0.4))))
        @testset "$kind data" begin
            u, g = ones(Bramble.ndofs(C)), fill(-1.0, length(timed.td.g0))
            for n in length(C.d) .+ (-3, 2)
                uₕ = Bramble.lift(C, u, 0.5)
                U = fill!(resize!(parent(uₕ), n), 3.0)
                err = thrown(() -> Bramble.lift!(uₕ, C, u, 0.5, g))
                @test err isa DimensionMismatch
                # Unchecked, the longer `uₕ` would read past the closure's arrays.
                err isa DimensionMismatch || break
                @test occursin("got a vector of length $n", err.msg)
                @test U == fill(3.0, n)
                @test all(==(-1.0), g)
            end
        end
    end
    u, uₕ = ones(Bramble.ndofs(timed)), Bramble.lift(timed, ones(Bramble.ndofs(timed)), 0.5)
    U = fill!(parent(uₕ), 3.0)
    @test_throws DimensionMismatch Bramble.lift!(uₕ, timed, u, 0.5, zeros(length(timed.td.g0) + 1))
    # A buffer is a vector, on every policy.
    @test_throws MethodError Bramble.lift!(uₕ, timed, u, 0.5, zeros(length(timed.td.g0), 1))
    @test all(==(3.0), U)
end

@testset "Data not finite at t = 0" begin
    W = gridspace(ghost_mesh(CpuSerial(), (6, 7)); ghosts = (:xmin, :xmax, :ymax))
    # The same datum on two facets meeting at a corner agrees there, `Inf` at `t = 0` too.
    rels(t) = u -> (:xmin => u => datum_at((x, s) -> 1 / s, t),
        :ymin => u => datum_at((x, s) -> 1 / s, t),
        :xmin => ∂ₙ(u) => 0.0, :xmax => ∂ₙ(u) => 0.0, :ymax => ∂ₙ(u) => 0.0)
    C, Cfix = spaces(W, rels)
    u = ones(Bramble.ndofs(C))
    U, Ut = parent(Bramble.lift(C, u, 1.5)), parent(Bramble.lift(Cfix(1.5), u))
    @test relerr(U, Ut; p = Inf, floor = eps()) <= 1e-13
    # A datum not finite where it meets a finite one is named, not called a disagreement.
    @test refuses(
        () -> constrained(W,
            u -> (:xmin => u => (x, s) -> 1 / s, :ymin => u => (x, s) -> s,
                :xmin => ∂ₙ(u) => 0.0, :xmax => ∂ₙ(u) => 0.0, :ymax => ∂ₙ(u) => 0.0)),
        "on :xmin is not finite at t = 0")
    # A datum of the wrong kind names the forms data take, `(x, t)` among them.
    @test refuses(() -> constrained(W, u -> (:xmin => ∂ₙ(u) => "g",)), "(x, t) ->")
end

# 3D, nightly.
WITH_3D_TESTS && @testset "3D Neumann, Robin, Dirichlet" begin
    W = gridspace(ghost_mesh(CpuSerial(), (4, 5, 4)); ghosts = (:xmin, :xmax, :ymax, :zmax))
    rels(t) = u -> (:xmin => ∂ₙ(u) => datum_at((x, s) -> sin(s) + x[2] * x[3], t),
        :xmax => u + ∂ₙ(u) => datum_at((x, s) -> s * x[3], t),
        :ymin => u => datum_at((x, s) -> s + x[1], t),
        :zmin => u => datum_at((x, s) -> s + x[1], t),
        :ymax => ∂ₙ(u) => 0.25,
        :zmax => ∂ₙₙ(u) => datum_at((x, s) -> cos(s) * x[2], t))
    matches_frozen(spaces(W, rels)...; tol = 1e-12)
end

end
