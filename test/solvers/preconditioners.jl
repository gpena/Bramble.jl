module SolversPreconditionersTests

using Test
using Bramble
using Bramble: AbstractMatrixFreePreconditioner, JacobiPreconditioner, ChebyshevPreconditioner, max_eigenvalue_estimate,
               restrict_to, jumpₓ, M₊ₓ, D₋ₓ, Dcₓ, CpuSerial, CpuThreaded, ChebyshevSmoother, change_points!
using LinearAlgebra: LinearAlgebra, ldiv!, diag, norm, cond, Symmetric, eigmax, isposdef
using LinearSolve: LinearProblem, KrylovJL_CG, solve
using AlgebraicMultigrid: AlgebraicMultigrid
using Random
using ForwardDiff: ForwardDiff
using ..TestUtils: TEST_DIMS, WITH_3D_TESTS, ZeroBasedVector

# Matrix-free preconditioners. Jacobi reads diag(A) off one stencil
# walk, so every check compares it with `diag(assemble(a; dirichlet))`. Meshes are
# non-uniform throughout, and the coefficient varies in space: a uniform constant-coefficient
# Laplacian has a constant diagonal, which Jacobi only rescales.

const PC_SEED = 3271

_pc_agree(a, b) = isapprox(a, b; rtol = 1e-12, atol = 1e-12 * max(1.0, norm(b, Inf)))

# Inside functions so `@allocated` measures the call alone.
_pc_alloc3(y, P, x) = (ldiv!(y, P, x); @allocated ldiv!(y, P, x))
_pc_alloc2(P, x) = (ldiv!(P, x); @allocated ldiv!(P, x))
_pc_alloc_build(a, kw) = (jacobi_preconditioner(a; kw...); @allocated jacobi_preconditioner(a; kw...))

# The 3D space is built from `slow` on; callers index only the 1D and 2D ones.
function _pc_spaces()
    Random.seed!(PC_SEED)
    return (
        gridspace(mesh(domain(interval(0.0, 1.0)), 17, false)),
        gridspace(mesh(domain(interval(0.0, 1.0) × interval(0.0, 2.0)), (9, 11), (false, true))),
        (WITH_3D_TESTS ?
         (gridspace(mesh(
            domain(interval(0.0, 1.0) × interval(0.0, 1.0) × interval(0.0, 1.0)), (6, 7, 5), false)),) : ())...
    )
end

# One space's three cases, in a function of its own so each call is compiled for one concrete
# space type: looping over the 1D/2D/3D tuple inline makes inference pair a trial function of
# one dimension with a test function of another, which never happens.
function _pc_push_dim_cases!(out, W)
    D = dim(W)
    κ = Rₕ(W, x -> 1 + sum(abs2, x))
    push!(out, ("$(D)D diffusion", form(W, W, (u, v) -> innerₕ(u, v) + inner₊(κ * ∇ₕ(u), ∇ₕ(v))), :boundary))
    push!(out, (
        "$(D)D pair", form(W, W, (u, v) -> innerₕ(u, v) + innerₕ(D₋ₓ(u), v) + 2.0 * innerₕ(u, D₋ₓ(v))), nothing))
    push!(out, (
        "$(D)D restricted", form(W, W, (u, v) -> innerₕ(u, v) + innerₕ(κ * u, restrict_to(:boundary, v))), nothing))
    return out
end

# (name, form, dirichlet): variable diffusion, a transposed difference pair, a region
# restriction per dimension, then a composite form with a crossed block.
function _pc_cases()
    out = Tuple{String, Bramble.BilinearForm, Union{Nothing, Symbol, Tuple{Vararg{Symbol}}}}[]
    for W in _pc_spaces()
        _pc_push_dim_cases!(out, W)
    end
    W = _pc_spaces()[2]
    V = W × W
    push!(out, ("composite",
        form(V, V, (u, v) -> innerₕ(u(1), v(1)) + inner₊(∇ₕ(u(2)), ∇ₕ(v(2))) + innerₕ(u(1), v(2))), :boundary))
    return out
end

_pc_kw(dl) = dl === nothing ? (;) : (; dirichlet = dl)

function _pc_cg(A, b; kw...)
    sol = solve(LinearProblem(A, b), KrylovJL_CG(); reltol = 1e-8, abstol = 0.0, maxiters = 20_000, kw...)
    return sol.iters, norm(A * sol.u - b) / norm(b)
end

# Uniform points, each jittered by up to ±0.3h.
function _pc_hpd_mesh(D, n)
    rng = Xoshiro(5)
    Ω = mesh(domain(reduce(×, ntuple(_ -> interval(0.0, 1.0), D))), ntuple(_ -> n, D), ntuple(_ -> true, D))
    h = 1 / (n - 1)
    function pts()
        x = collect(range(0.0, 1.0; length = n)) .+ 0.3h .* (2 .* rand(rng, n) .- 1)
        x[1], x[end] = 0.0, 1.0
        return sort!(x)
    end
    change_points!(Ω, D == 1 ? pts() : ntuple(_ -> pts(), D))
    return Ω
end

# The identity, counting its applications.
mutable struct _PCCounting
    n::Int
end
LinearAlgebra.ldiv!(y::AbstractVector, c::_PCCounting, x::AbstractVector) = (c.n += 1; copyto!(y, x))

function _pc_spd_form(n)
    Random.seed!(PC_SEED)
    W = gridspace(mesh(domain(interval(0.0, 1.0) × interval(0.0, 1.0)), (n, n), (false, false)))
    κ = Rₕ(W, x -> 1 + 10 * sum(abs2, x))
    return form(W, W, (u, v) -> innerₕ(u, v) + inner₊(κ * ∇ₕ(u), ∇ₕ(v)))
end

# Chebyshev: mass plus variable diffusion on a non-uniform mesh in 1D-3D, SPD with no
# Dirichlet rows, the problem the preconditioner is built for.
function _pc_cheb_form(D, n)
    Random.seed!(PC_SEED)
    I = interval(0.0, 1.0)
    Ω = D == 1 ? I : D == 2 ? I × I : I × I × I
    W = gridspace(mesh(domain(Ω), ntuple(_ -> n, D), ntuple(_ -> false, D)))
    κ = Rₕ(W, x -> 1 + sum(abs2, x))
    return form(W, W, (u, v) -> innerₕ(u, v) + inner₊(κ * ∇ₕ(u), ∇ₕ(v)))
end

# P⁻¹ as a dense matrix from the definition, valid with Dirichlet rows (A unsymmetric): with
# B = D⁻¹A and t = (θ - B)/δ, B q(B) = 1 - T_k(t) / T_k(θ/δ), so P⁻¹ = q(B) D⁻¹ = A⁻¹ D (1 - T_k(t) / T_k(θ/δ)) D⁻¹.
function _pc_cheb_dense(A, λmin, λmax, k)
    d = diag(A)
    θ, δ = (λmax + λmin) / 2, (λmax - λmin) / 2
    Id = Matrix{Float64}(LinearAlgebra.I, size(A))
    t = (θ * Id - A ./ d) / δ
    T0, T1 = Id, t
    for _ in 2:k
        T0, T1 = T1, 2 * t * T1 - T0
    end
    σ = θ / δ
    Tσ = cosh(k * acosh(σ))
    return A \ (d .* (Id - T1 / Tσ) ./ d')
end

function _pc_cheb_matrix(P, n)
    M = Matrix{Float64}(undef, n, n)
    for j in 1:n
        M[:, j] = P \ [Float64(i == j) for i in 1:n]
    end
    return M
end

@testset "matrix-free preconditioners (#327)" begin
    @testset "jacobi: matrix-free diagonal" begin
        for (name, a, dl) in _pc_cases()
            @testset "$name" begin
                kw = _pc_kw(dl)
                A = assemble(a; kw...)
                n = size(A, 1)
                P = jacobi_preconditioner(a; kw...)
                @test P isa JacobiPreconditioner{Float64}
                @test P isa AbstractMatrixFreePreconditioner{Float64}
                @test size(P) == (n, n)
                x = randn(n)
                y = similar(x)
                ldiv!(y, P, x)
                @test _pc_agree(y, x ./ diag(A))
                @test P \ x == y
                z = copy(x)
                ldiv!(P, z)
                @test z == y
                ldiv!(z, jacobi_preconditioner(matrix_free_operator(a; kw...)), x)
                @test z == y
                # O(ndofs): the diagonal, its mask and a fixed setup, never a matrix.
                @test _pc_alloc_build(a, kw) < 4 * 8 * n + 4096
                @test _pc_alloc3(y, P, x) == 0
                @test _pc_alloc2(P, z) == 0
            end
        end
    end

    # The threaded walk cuts the grid into bands that each own their rows, and every row
    # takes its entries in the serial order: the diagonal is bitwise the serial one (#886).
    # The 41×37 box gives several bands at any thread count, and `Dcₓ` an unsymmetric row.
    @testset "jacobi: bitwise under every policy" begin
        Random.seed!(PC_SEED)
        W = gridspace(mesh(domain(interval(0.0, 1.0) × interval(0.0, 1.0)), (41, 37), (false, false)))
        box = form(W, W, (u, v) -> innerₕ(-1.0 * Δₕ(u), v) + innerₕ(0.5 * Dcₓ(u), v))
        for (name, a, dl) in ((("box", box, nothing),)..., _pc_cases()...)
            @testset "$name" begin
                kw = _pc_kw(dl)
                ds = jacobi_preconditioner(a; policy = CpuSerial(), kw...).inv_diagonal
                dt = jacobi_preconditioner(a; policy = CpuThreaded(), kw...).inv_diagonal
                @test isequal(dt, ds)
                @test _pc_agree(ds, inv.(diag(assemble(a; kw...))))
            end
        end
        # The threaded walk above is the banded one, not the serial fallback.
        op = matrix_free_operator(box; policy = CpuThreaded())
        @test Bramble._diagonal_banded(op.plan, op.form)
    end

    @testset "jacobi: dirichlet_components" begin
        W = _pc_spaces()[1]
        V = W × W
        a = form(V, V, (u, v) -> inner₊(∇ₕ(u(1)), ∇ₕ(v(1))) + 3.0 * innerₕ(u(2), v(2)) + innerₕ(u(1), v(2)))
        x = randn(ndofs(V))
        for comps in (1, 2, (1, 2), nothing)
            A = assemble(a; dirichlet = :boundary, dirichlet_components = comps)
            P = jacobi_preconditioner(a; dirichlet = :boundary, dirichlet_components = comps)
            @test _pc_agree(P \ x, x ./ diag(A))
        end
        @test_throws ArgumentError jacobi_preconditioner(a; dirichlet = :boundary, dirichlet_components = 3)
    end

    @testset "jacobi: errors" begin
        W = _pc_spaces()[1]
        a = form(W, W, (u, v) -> innerₕ(u, v))
        err = try
            jacobi_preconditioner(a; policy = Bramble.GpuKernel())
            nothing
        catch e
            e
        end
        @test err isa ArgumentError
        @test occursin("milestone/38", sprint(showerror, err))
        Wf = gridspace(mesh(domain(interval(0.0, 1.0)), 9, false))
        @test_throws DimensionMismatch jacobi_preconditioner(form(Wf, W, (u, v) -> innerₕ(πₕ(u), v)))
        P = jacobi_preconditioner(a)
        @test_throws DimensionMismatch ldiv!(zeros(3), P, zeros(ndofs(W)))
    end

    # Jacobi equilibrates a variable coefficient on a non-uniform mesh, so it lowers both the
    # condition number and the CG iteration count, on the assembled matrix and the operator.
    @testset "jacobi: LinearSolve Pl" begin
        a = _pc_spd_form(17)
        A = Matrix(assemble(a))
        s = 1 ./ sqrt.(diag(A))
        @test cond(Symmetric(s .* A .* s')) < cond(Symmetric(A)) / 2
        a = _pc_spd_form(49)
        op = matrix_free_operator(a)
        b = randn(size(op, 1))
        P = jacobi_preconditioner(a)
        for M in (op, assemble(a))
            i0, r0 = _pc_cg(M, b)
            i1, r1 = _pc_cg(M, b; Pl = P)
            @test r0 < 1e-7
            @test r1 < 1e-7
            @test i1 < i0
        end
    end
    # The polynomial is the one its docstring states, SPD, and applied without allocating;
    # the form route with Dirichlet rows agrees with the operator route.
    @testset "chebyshev: the polynomial" begin
        for D in TEST_DIMS
            a = _pc_cheb_form(D, (17, 9, 5)[D])
            A = Matrix(assemble(a; dirichlet = :boundary))
            n = size(A, 1)
            for k in (1, 2, 4)
                P = chebyshev_preconditioner(a; dirichlet = :boundary, degree = k, λmax = 2.5, ratio = 20)
                @test P isa ChebyshevPreconditioner{Float64}
                @test P isa AbstractMatrixFreePreconditioner{Float64}
                @test size(P) == (n, n)
                @test isapprox(_pc_cheb_matrix(P, n), _pc_cheb_dense(A, 2.5 / 20, 2.5, k); rtol = 1e-9)
                # Without Dirichlet rows A is SPD, and so is P⁻¹.
                M = _pc_cheb_matrix(chebyshev_preconditioner(a; degree = k, λmax = 2.5, ratio = 20), n)
                @test norm(M - M') <= 1e-12 * norm(M)
                @test isposdef(Symmetric(M))
            end
            op = matrix_free_operator(a; dirichlet = :boundary)
            P = chebyshev_preconditioner(op)
            @test P.λmax == max_eigenvalue_estimate(op; preconditioner = jacobi_preconditioner(op))
            @test P.λmin == P.λmax / 30
            x = randn(n)
            y = similar(x)
            ldiv!(y, P, x)
            @test y == chebyshev_preconditioner(a; dirichlet = :boundary) \ x
            z = copy(x)
            ldiv!(P, z)
            @test z == y
            @test _pc_alloc3(y, P, x) == 0
            @test _pc_alloc2(P, z) == 0
        end
    end

    @testset "chebyshev: complex vectors (#1216)" begin
        # A real P acts on the real and imaginary parts of a complex x apart: the dense P⁻¹
        # is the oracle, `P⁻¹ re(x) + i P⁻¹ im(x)` the bitwise one, in place too.
        a = _pc_cheb_form(2, 9)
        P = chebyshev_preconditioner(a; dirichlet = :boundary)
        n = first(size(P))
        M = _pc_cheb_matrix(P, n)
        x = complex.(randn(n), randn(n))
        ref = complex.(P \ real.(x), P \ imag.(x))
        @test P \ x isa Vector{ComplexF64}
        @test P \ x == ref
        @test isapprox(ref, M * x; rtol = 1e-12)
        z = zeros(ComplexF64, n)
        @test ldiv!(z, P, x) === z && z == ref
        w = copy(x)
        @test ldiv!(P, w) === w && w == ref
        # A real x into a complex y has a zero imaginary part.
        xr = real.(x)
        @test ldiv!(z, P, xr) == complex.(P \ xr, 0.0)
        # Integer and Float32 parts are solved in P's Float64, as the real path solves them.
        xci = [complex(i % 3, (2i) % 5) for i in 1:n]
        @test P \ xci == complex.(P \ real.(xci), P \ imag.(xci))
        xint = collect(1:n)
        @test ldiv!(z, P, xint) == complex.(P \ xint, 0.0)
        x32 = ComplexF32.(x)
        @test P \ x32 isa Vector{ComplexF64} && P \ x32 == complex.(P \ real.(x32), P \ imag.(x32))
        f32 = Float32.(xr)
        @test ldiv!(z, P, f32) == complex.(P \ f32, 0.0) && eltype(P \ f32) == Float64
        # A Dual y takes the Float64 result on write, as the real path does with a Dual y.
        Dl = ForwardDiff.Dual{Nothing, Float64, 1}
        zD = zeros(Complex{Dl}, n)
        @test ldiv!(zD, P, x) === zD &&
              map(c -> complex(ForwardDiff.value(real(c)), ForwardDiff.value(imag(c))), zD) == ref
        # The real path still allocates nothing after a complex application.
        yr = zeros(n)
        @test _pc_alloc3(yr, P, xr) == 0 && yr == P \ xr
    end

    @testset "chebyshev: Dual vectors (#1413)" begin
        # A Dual vector on a real P: the value and each partial are applied apart, so each
        # equals the real application to that part, bit for bit, and the dense P⁻¹ is the oracle.
        for policy in (CpuSerial(), CpuThreaded())
            a = _pc_cheb_form(2, 9)
            P = chebyshev_preconditioner(a; policy)
            n = first(size(P))
            M = _pc_cheb_matrix(P, n)
            v, p1, p2 = randn(n), randn(n), randn(n)
            xD = [ForwardDiff.Dual{Nothing}(v[i], (p1[i], p2[i])) for i in 1:n]
            ref = (P \ v, P \ p1, P \ p2)
            parts(y) = (ForwardDiff.value.(y), ForwardDiff.partials.(y, 1), ForwardDiff.partials.(y, 2))
            y = P \ xD
            @test y isa Vector{ForwardDiff.Dual{Nothing, Float64, 2}}
            @test parts(y) == ref
            @test isapprox(parts(y)[2], M * p1; rtol = 1e-12)
            z = similar(xD)
            @test ldiv!(z, P, xD) === z && parts(z) == ref
            w = copy(xD)
            @test ldiv!(P, w) === w && parts(w) == ref
            # The Jacobian of x -> P⁻¹ x is P⁻¹ itself.
            @test isapprox(ForwardDiff.jacobian(x -> P \ x, v), M; rtol = 1e-11)
            # Nested tags recurse: ∂ₛ ∂ₜ wᵀ P⁻¹ (s t v) = wᵀ P⁻¹ v.
            dot2(s, t) = sum(P \ ((s * t) .* v) .* p1)
            @test isapprox(ForwardDiff.derivative(s -> ForwardDiff.derivative(t -> dot2(s, t), 0.5), 0.7),
                sum((M * v) .* p1); rtol = 1e-11)
            # A real y cannot hold a Dual result.
            @test_throws ArgumentError ldiv!(zeros(n), P, xD)
            # The real path still allocates nothing after a Dual application.
            policy isa CpuSerial && (yr = zeros(n); @test _pc_alloc3(yr, P, v) == 0 && yr == ref[1])
        end
    end

    @testset "chebyshev: dirichlet_components" begin
        W = _pc_spaces()[1]
        V = W × W
        a = form(V, V, (u, v) -> inner₊(∇ₕ(u(1)), ∇ₕ(v(1))) + 3.0 * innerₕ(u(2), v(2)) + innerₕ(u(1), v(1)))
        x = randn(ndofs(V))
        for comps in (1, 2, nothing)
            A = Matrix(assemble(a; dirichlet = :boundary, dirichlet_components = comps))
            P = chebyshev_preconditioner(a; dirichlet = :boundary, dirichlet_components = comps, degree = 3,
                λmax = 2.0, ratio = 10)
            @test isapprox(P \ x, _pc_cheb_dense(A, 0.2, 2.0, 3) * x; rtol = 1e-9)
        end
        @test_throws ArgumentError chebyshev_preconditioner(a; dirichlet = :boundary, dirichlet_components = 3)
    end

    @testset "chebyshev: errors" begin
        W = _pc_spaces()[1]
        a = form(W, W, (u, v) -> innerₕ(u, v))
        op = matrix_free_operator(a)
        @test_throws ArgumentError chebyshev_preconditioner(op; degree = 0)
        @test_throws ArgumentError chebyshev_preconditioner(op; ratio = 1)
        @test_throws ArgumentError chebyshev_preconditioner(op; λmax = -1.0)
        @test_throws ArgumentError chebyshev_preconditioner(op; λmax = Inf)
        # An estimate that fails names the estimate; an explicit λmax names the keyword.
        z = form(W, W, (u, v) -> 0.0 * innerₕ(u, v))
        argmsg(f) =
            try
                f()
                ""
            catch err
                err isa ArgumentError ? sprint(showerror, err) : ""
            end
        estimate = r"λmax estimate NaN is not finite and positive"
        @test occursin(estimate, argmsg(() -> chebyshev_preconditioner(z)))
        @test occursin(estimate, argmsg(() -> Bramble.chebyshev_smoother(z)))
        given = "needs a finite λmax > 0, got -1.0"
        @test occursin(given, argmsg(() -> chebyshev_preconditioner(op; λmax = -1.0)))
        @test occursin(given, argmsg(() -> Bramble.chebyshev_smoother(op; λmax = -1.0)))
        @test_throws ArgumentError chebyshev_preconditioner(a; policy = Bramble.GpuKernel())
        @test_throws ArgumentError max_eigenvalue_estimate(op; iterations = 0)
        Wf = gridspace(mesh(domain(interval(0.0, 1.0)), 9, false))
        rect = matrix_free_operator(form(Wf, W, (u, v) -> innerₕ(πₕ(u), v)))
        @test_throws DimensionMismatch chebyshev_preconditioner(rect)
        @test_throws DimensionMismatch max_eigenvalue_estimate(rect)
        P = chebyshev_preconditioner(op)
        n = ndofs(W)
        @test_throws DimensionMismatch ldiv!(zeros(3), P, zeros(n))
        @test_throws ArgumentError ldiv!(zeros(n), P, ZeroBasedVector(zeros(n)))
        @test_throws ArgumentError ldiv!(ZeroBasedVector(zeros(n)), P, zeros(n))
    end

    # Lanczos from below, then a guard: `1.1θ` on `A`, which must land in `[λ, 1.1λ]` up to
    # rounding, and `θ` plus 1.5 Ritz residuals on `D⁻¹A`, at or above `λ`. These random
    # meshes are not the sweep's; one lands at 1.0506λ, so the 1.05 bound is the sweep's.
    @testset "chebyshev: λmax estimate" begin
        for D in TEST_DIMS
            a = _pc_cheb_form(D, (65, 17, 9)[D])
            op = matrix_free_operator(a)
            A = Matrix(assemble(a))
            s = 1 ./ sqrt.(diag(A))
            λ = eigmax(Symmetric(A))
            λs = eigmax(Symmetric(s .* A .* s'))
            est = max_eigenvalue_estimate(op)
            @test λ <= est <= 1.1λ * (1 + 1e-12)
            @test est == max_eigenvalue_estimate(op)
            @test λ <= max_eigenvalue_estimate(op; iterations = 40) <= 1.1λ * (1 + 1e-12)
            est = max_eigenvalue_estimate(op; preconditioner = jacobi_preconditioner(op))
            @test λs <= est <= 1.1λs
        end
    end

    # The sweep of #395 cut to what `unit` builds: mass plus constant or variable diffusion
    # on random and jittered 1D and 2D meshes, against the dense top eigenvalue.
    @testset "chebyshev: λmax sweep (#395)" begin
        cform(W) = form(W, W, (u, v) -> innerₕ(u, v) + inner₊(∇ₕ(u), ∇ₕ(v)))
        vform(W) = (
            κ = Rₕ(W, x -> 1 + 10 * sum(abs2, x)); form(W, W, (u, v) -> innerₕ(u, v) + inner₊(κ * ∇ₕ(u), ∇ₕ(v))))
        for D in (1, 2), n in ((65, 257, 1025), (17, 33, 49))[D], jitter in (false, true), f in (cform, vform)
            Random.seed!(1000 + n)
            Ω = jitter ? _pc_hpd_mesh(D, n) :
                mesh(domain(reduce(×, ntuple(_ -> interval(0.0, 1.0), D))), ntuple(_ -> n, D), ntuple(_ -> false, D))
            a = f(gridspace(Ω))
            op = matrix_free_operator(a)
            A = Matrix(assemble(a))
            s = 1 ./ sqrt.(diag(A))
            λ = eigmax(Symmetric(A))
            λs = eigmax(Symmetric(s .* A .* s'))
            @test λ <= max_eigenvalue_estimate(op) <= 1.1λ * (1 + 1e-12)
            @test λs <= max_eigenvalue_estimate(op; preconditioner = jacobi_preconditioner(op)) <= 1.05λs
        end
    end

    # An operator with Dirichlet rows is not symmetric, and a short Lanczos run there could
    # land below λmax and make the Chebyshev preconditioner indefinite, so it keeps the power
    # iteration of origin/main (20 products, times 1.1): the pins are main's values. On a 2D
    # 9² mesh graded as x³, Lanczos gave 0.966 λmax and CG broke down at step 3; with the
    # power estimate CG converges. With every row Dirichlet the estimate is that of `I`.
    @testset "chebyshev: λmax with Dirichlet rows" begin
        for (D, n, bare, scaled) in ((1, 33, 1052.7812477458594, 2.164322598762073),
            (2, 17, 3533.476940580989, 2.176836250446098))
            op = matrix_free_operator(_pc_cheb_form(D, n); dirichlet = :boundary)
            @test isapprox(max_eigenvalue_estimate(op), bare; rtol = 1e-14)
            @test isapprox(max_eigenvalue_estimate(op; preconditioner = jacobi_preconditioner(op)), scaled; rtol = 1e-14)
        end
        Ω = mesh(domain(interval(0.0, 1.0) × interval(0.0, 1.0)), (9, 9), (true, true))
        x = collect(range(0.0, 1.0; length = 9)) .^ 3
        change_points!(Ω, (x, x))
        W = gridspace(Ω)
        a = form(W, W, (u, v) -> innerₕ(u, v) + inner₊(∇ₕ(u), ∇ₕ(v)))
        op = matrix_free_operator(a; dirichlet = :boundary)
        P = chebyshev_preconditioner(a; dirichlet = :boundary)
        b = randn(Xoshiro(3), size(op, 1))
        b[op.mask] .= 0
        u, r = zero(b), copy(b)
        z = P \ r
        p, ρ, w = copy(z), LinearAlgebra.dot(r, z), similar(b)
        k, ok = 0, true
        while norm(r) > 1e-8 * norm(b) && k < 200 && ok
            LinearAlgebra.mul!(w, op, p)
            α = ρ / LinearAlgebra.dot(p, w)
            u .+= α .* p
            r .-= α .* w
            z = P \ r
            ρ₊ = LinearAlgebra.dot(r, z)
            ok = ρ₊ > 0
            p .= z .+ (ρ₊ / ρ) .* p
            ρ, k = ρ₊, k + 1
        end
        @test ok && norm(r) <= 1e-8 * norm(b) && k <= 20
        W2 = gridspace(mesh(domain(interval(0.0, 1.0)), 2, true))
        a2 = form(W2, W2, (u, v) -> innerₕ(u, v) + inner₊(∇ₕ(u), ∇ₕ(v)))
        op2 = matrix_free_operator(a2; dirichlet = :boundary)
        @test all(op2.mask) && max_eigenvalue_estimate(op2) ≈ 1.1
        @test chebyshev_preconditioner(a2; dirichlet = :boundary).λmax ≈ 1.1
    end

    # The estimate applies `P` once per product and once for the start: a counting identity
    # sees `iterations + 1`, and leaves the unscaled Ritz value. With as many steps as
    # unknowns the Krylov space is the whole space and the residual vanishes, so the
    # estimate is the top eigenvalue itself.
    @testset "chebyshev: λmax products and exactness" begin
        lap(W) = form(W, W, (u, v) -> innerₕ(u, v) + inner₊(∇ₕ(u), ∇ₕ(v)))
        a = lap(gridspace(_pc_hpd_mesh(2, 17)))
        op = matrix_free_operator(a)
        λ = eigmax(Symmetric(Matrix(assemble(a))))
        for k in (1, 5, 10)
            c = _PCCounting(0)
            est = max_eigenvalue_estimate(op; iterations = k, preconditioner = c)
            @test c.n == k + 1
            k == 10 && @test 0.9λ <= est <= 1.15λ
        end
        a = lap(gridspace(_pc_hpd_mesh(1, 9)))
        op = matrix_free_operator(a)
        λ = eigmax(Symmetric(Matrix(assemble(a))))
        @test abs(max_eigenvalue_estimate(op; iterations = 9, preconditioner = _PCCounting(0)) / λ - 1) <= 1e-7
        @test abs(max_eigenvalue_estimate(op; iterations = 9) / 1.1λ - 1) <= 1e-7
    end

    # Float32 and Float64 keep their own start-vector draw: the first value of the seed
    # `max_eigenvalue_estimate` uses is pinned bitwise per type, and the estimates are pinned
    # to a tolerance (the products round by Julia version and thread count) that the other
    # type's draw misses by 3e-3. The pins moved when the estimate became ten Lanczos steps
    # with a guard (#395). A type `Random` cannot
    # sample (a `ForwardDiff.Dual`, #1169) draws in Float64, so the preconditioner
    # differentiates through its λmax estimate and matches a central difference.
    @testset "chebyshev: λmax under Float32, Dual" begin
        function est(T)
            W = gridspace(mesh(domain(interval(zero(T), one(T)) × interval(zero(T), one(T))), (17, 17), (true, true)))
            a = form(W, W, (u, v) -> innerₕ(u, v) + inner₊(∇ₕ(u), ∇ₕ(v)))
            return max_eigenvalue_estimate(matrix_free_operator(a))
        end
        @test rand(Random.Xoshiro(327), Float64) === 0.014907217101196135
        @test rand(Random.Xoshiro(327), Float32) === 0.014907181f0
        @test isapprox(est(Float64), 8.569441503468529; rtol = 1e-14)
        @test isapprox(est(Float32), 8.597061f0; rtol = 4 * eps(Float32))
        for (dims, unif) in (((17, 17), true), ((9, 9), false))
            Random.seed!(1234)
            W = gridspace(mesh(domain(interval(0.0, 1.0) × interval(0.0, 1.0)), dims, (unif, unif)))
            x = [sin(i) for i in 1:ndofs(W)]
            ac(c) = form(W, W, (u, v) -> innerₕ(u, v) + c * inner₊(∇ₕ(u), ∇ₕ(v)))
            g(c) = sum(abs2, chebyshev_preconditioner(ac(c)) \ x)
            d = ForwardDiff.derivative(g, 0.7)
            r = (g(0.7 + 1e-5) - g(0.7 - 1e-5)) / 2e-5
            @test abs(d - r) <= 1e-6 * abs(r)
        end
    end

    # Degree 4 costs three products per application; it must at least halve the iterations
    # of plain CG, on the operator and on the assembled matrix.
    @testset "chebyshev: CG iterations halve" begin
        for D in TEST_DIMS
            a = _pc_cheb_form(D, (129, 33, 11)[D])
            op = matrix_free_operator(a)
            b = randn(size(op, 1))
            P = chebyshev_preconditioner(a)
            for M in (op, assemble(a))
                i0, r0 = _pc_cg(M, b)
                i1, r1 = _pc_cg(M, b; Pl = P)
                @test r0 < 1e-7
                @test r1 < 1e-7
                @test 2 * i1 <= i0
            end
        end
    end
end

# A complex Hermitian positive definite operator (#1189): mass with a complex coefficient
# plus diffusion, and a form whose first-order pair puts ±0.3i off the diagonal. The meshes
# are jittered by up to ±0.3h. The eigenvalue estimate, the Chebyshev interval and the
# Jacobi weight must come out real, and the cycles built on them must still converge.
function _pc_hpd_mass(V)
    k = element(V, ComplexF64)
    parent(k) .= 2.0
    return form(V, V, (u, v) -> innerₕ(k * u, v) + inner₊(∇ₕ(u), ∇ₕ(v)))
end

function _pc_hpd_pair(V)
    return form(V, V,
        (u, v) -> innerₕ(u, v) + inner₊(∇ₕ(u), ∇ₕ(v)) + 0.3im * innerₕ(D₋ₓ(u), v) - 0.3im * innerₕ(u, D₋ₓ(v)))
end

# P⁻¹ of the Jacobi-scaled Chebyshev polynomial of degree k, densely, for a complex A.
function _pc_hpd_cheb_dense(A, λmin, λmax, k)
    D = LinearAlgebra.Diagonal(real.(diag(A)))
    θ, δ = (λmax + λmin) / 2, (λmax - λmin) / 2
    t = (θ * LinearAlgebra.I - D \ A) / δ
    T0, T1 = Matrix{eltype(A)}(LinearAlgebra.I, size(A)), t
    c0, c1 = 1.0, θ / δ
    for _ in 2:k
        T0, T1 = T1, 2 * t * T1 - T0
        c0, c1 = c1, 2 * (θ / δ) * c1 - c0
    end
    return A \ (D * (LinearAlgebra.I - T1 / c1) / D)
end

# Plain (P === nothing) or preconditioned CG on a dense Hermitian A: the solution and the
# iteration count.
function _pc_hpd_cg(A, b, P; tol = 1e-10, maxit = 400)
    x, r = zero(b), copy(b)
    z = P === nothing ? copy(r) : P \ r
    p, ρ, k = copy(z), LinearAlgebra.dot(r, z), 0
    while norm(r) > tol * norm(b) && k < maxit
        q = A * p
        α = ρ / LinearAlgebra.dot(p, q)
        x .+= α .* p
        r .-= α .* q
        z = P === nothing ? copy(r) : P \ r
        ρ₊ = LinearAlgebra.dot(r, z)
        p .= z .+ (ρ₊ / ρ) .* p
        ρ, k = ρ₊, k + 1
    end
    return x, k
end

@testset "Hermitian positive definite (#1189)" begin
    for (fname, build) in (("complex mass", _pc_hpd_mass), ("imaginary pair", _pc_hpd_pair)), D in (1, 2)

        @testset "$fname, $(D)D" begin
            Ω = _pc_hpd_mesh(D, (33, 17)[D])
            op = matrix_free_operator(build(gridspace(Ω)))
            A = Matrix(assemble(build(gridspace(Ω))))
            @test eltype(op) === ComplexF64
            @test LinearAlgebra.ishermitian(A) && isposdef(LinearAlgebra.Hermitian(A))
            build === _pc_hpd_pair && @test maximum(abs ∘ imag, A) > 1e-3
            λ = eigmax(LinearAlgebra.Hermitian(A))
            est = max_eigenvalue_estimate(op)
            @test est isa Float64
            @test 0.9λ <= est <= 1.1λ * (1 + 1e-12)

            P = chebyshev_preconditioner(op)
            @test P.λmax isa Float64 && P.λmin isa Float64 && P.λmin == P.λmax / 30
            @test chebyshev_preconditioner(op; λmax = 2.0).λmax === 2.0
            x = randn(Xoshiro(2), ComplexF64, size(A, 1))
            @test isapprox(P \ x, _pc_hpd_cheb_dense(A, P.λmin, P.λmax, 4) * x; rtol = 1e-10)
            b = A * x
            (_, k0), (u1, k1) = _pc_hpd_cg(A, b, nothing), _pc_hpd_cg(A, b, P)
            @test norm(u1 - x) <= 1e-8 * norm(x)
            @test k1 < k0

            s = chebyshev_smoother(op)
            @test s.λmax isa Float64 && s.λmin == s.λmax / 4
            @test chebyshev_smoother(op; λmax = 2.0).λmax === 2.0
            @test jacobi_smoother(op).ω === 2D / (2D + 1)
            @test jacobi_smoother(op; ω = 1 // 2).ω === 0.5

            G = gmg_preconditioner(build, Ω)
            @test all(t -> t isa ChebyshevSmoother && t.λmax isa Float64 && t.λmax > 0, G.smoothers)
            u = parent(gmg_solve(build, Ω, b; tol = 1e-10))
            @test eltype(u) === ComplexF64 && norm(u - x) <= 1e-7 * norm(x)
            uj = parent(gmg_solve(build, Ω, b; smoother = jacobi_smoother, tol = 1e-10))
            @test norm(uj - x) <= 1e-7 * norm(x)
            ug, kg = _pc_hpd_cg(A, b, G)
            @test norm(ug - x) <= 1e-8 * norm(x) && kg <= 15
        end
    end

    # ForwardDiff through the λmax estimate of a complex form: a complex `Dual` must start
    # the Lanczos recurrence from the `ComplexF64` draws, or it evaluates (and differentiates)
    # a different estimate, which put the derivative 3% off.
    @testset "complex Dual λmax" begin
        V = gridspace(_pc_hpd_mesh(1, 17))
        xs = [cis(i) for i in 1:ndofs(V)]
        function g(p)
            k = element(V, Complex{typeof(p)})
            parent(k) .= p
            a = form(V, V, (u, v) -> innerₕ(k * u, v) + inner₊(∇ₕ(u), ∇ₕ(v)))
            return sum(abs2, chebyshev_preconditioner(a) \ (xs .* one(p)))
        end
        @test isapprox(ForwardDiff.value(g(ForwardDiff.Dual(2.0, 1.0))), g(2.0); rtol = 1e-12)
        d = ForwardDiff.derivative(g, 2.0)
        r = (g(2.0 + 1e-5) - g(2.0 - 1e-5)) / 2e-5
        @test abs(d - r) <= 1e-6 * abs(r)
    end
end

# `size(P, d)` comes from one method per abstract type (#1192), so every subtype has it.
@testset "size(P, d) (#1192)" begin
    Random.seed!(PC_SEED)
    Ω = mesh(domain(interval(0.0, 1.0) × interval(0.0, 2.0)), (9, 11), (false, false))
    build = W -> form(W, W, (u, v) -> innerₕ(u, v) + inner₊(∇ₕ(u), ∇ₕ(v)))
    a = build(gridspace(Ω))
    op = matrix_free_operator(a)
    n = npoints(Ω)
    objs = (op, jacobi_preconditioner(a), chebyshev_preconditioner(a), gmg_preconditioner(build, Ω),
        jacobi_smoother(op), chebyshev_smoother(op), red_black_gauss_seidel(op))
    for P in objs
        @test size(P) == (n, n)
        @test size(P, 1) == n
        @test size(P, 2) == n
        @test size(P, 3) == 1
    end
end

# With the extension loaded, an argument it does not take (not an `AbstractMatrix`) must get
# the unsupported-type error, as ILU's stubs give, not "requires AlgebraicMultigrid.jl".
@testset "AMG stubs with the extension loaded" begin
    @test Base.get_extension(Bramble, :BrambleAlgebraicMultigridExt) !== nothing
    for f in (Bramble._amg_preconditioner, Bramble._amg_operator)
        e = try
            f(nothing)
            nothing
        catch err
            err
        end
        @test e isa ArgumentError
        msg = e isa ArgumentError ? e.msg : ""
        @test occursin("takes an AbstractMatrix; got a Nothing", msg)
        @test !occursin("requires", msg)
    end
end

end # module
