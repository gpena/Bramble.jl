module SolversMultigridTests

using Test
using Bramble
using Bramble: GeometricMeshHierarchy, set_markers!, spacings, interpolation_matrix
using Bramble: AbstractSmoother, JacobiSmoother, ChebyshevSmoother, RedBlackGaussSeidel, max_eigenvalue_estimate,
               trial_space, D₋ₓ, D₋ᵧ, M₊ᵧ
using Bramble: GMGPreconditioner, AbstractMatrixFreePreconditioner, VectorElement, v_cycle!, w_cycle!, fmg!
using LinearAlgebra: LinearAlgebra, dot, norm, diag, LowerTriangular, UpperTriangular, ldiv!, Symmetric, eigmin
using LinearSolve: LinearProblem, KrylovJL_CG, solve
using ForwardDiff: ForwardDiff # loads DifferentiationInterface's ForwardDiff backend
using DifferentiationInterface: AutoForwardDiff
import DifferentiationInterface as DI
using Random
using ..TestUtils: MG_SEED, TEST_DIMS, WITH_3D_TESTS, ZeroBasedVector, _mg_jitter_mesh, _mg_spd,
                   _mg_transfer_meshes, alloc_ok, alloc_test, thrown, OPTIMIZED

# Geometric multigrid. Meshes are non-uniform throughout: on a uniform
# mesh rebuilding each level from the domain would nest too, and hide a hierarchy that does
# not take every other point.

# The markers a mesh gets from `Ω` at its own points, for comparison with the carried ones.
function _mg_reevaluated_markers(Ωₕ, Ω)
    Ωr = copy(Ωₕ)
    set_markers!(Ωr, markers(Ω); warn_marker_mismatch = false)
    return markers(Ωr)
end

_mg_axes(p::AbstractVector{<:Number}) = (p,)
_mg_axes(p::Tuple) = p

# The oracle `P`.
_mg_oracle(Ωf, Ωc) = interpolation_matrix(gridspace(Ωf), gridspace(Ωc))

_mg_agree(a, b) = isapprox(a, b; rtol = 1e-13, atol = 1e-13)

# The one-level coarse solve against a dense `LinearAlgebra.lu` reference: bit for bit,
# except with AppleAccelerate loaded, where two dense `lu(B) \ r` differ in the last bits
# (relative 5e-16 at most over 200 factorizations of the 9×9 meshes), so `100 eps` there.
function _mg_coarse_matches(x, ref)
    Base.get_extension(Bramble, :BrambleAppleAccelerateExt) === nothing && return x == ref
    return isapprox(x, ref; rtol = 100 * eps(real(eltype(ref))))
end

@testset "gmg: nested hierarchy" begin
    Random.seed!(MG_SEED)
    cases = (
        (domain(interval(0.0, 1.0), :inlet => :left, :near => x -> x[1] < 0.3), 33, 4),
        (
            domain(interval(0.0, 1.0) × interval(0.0, 2.0), :walls => (:top, :bottom),
                :blob => x -> (x[1] - 0.5)^2 + (x[2] - 1.0)^2 < 0.2),
            (17, 33),
            3),
        (WITH_3D_TESTS ?
         ((
            domain(interval(0.0, 1.0) × interval(-1.0, 1.0) × interval(0.0, 2.0),
                :inlet => :left, :half => x -> x[3] < 1.0),
            (9, 5, 17),
            3),) : ())...
    )
    for (Ω, n, L) in cases
        Ωf = mesh(Ω, n, false)
        H = GeometricMeshHierarchy(Ωf, L)
        @test length(H) == L && lastindex(H) == L && firstindex(H) == 1
        @test H[end] === Ωf
        @test all(Ωₗ -> Ωₗ isa typeof(Ωf), H)
        @test collect(H) == [H[l] for l in 1:L]
        for l in 1:(L - 1)
            pc, pf = _mg_axes(points(H[l])), _mg_axes(points(H[l + 1]))
            # Exact equality: the coarse points are copies of the fine ones, not recomputed.
            @test all(d -> pc[d] == pf[d][1:2:end], eachindex(pc))
            @test npoints(H[l], Tuple) == map(k -> (k - 1) ÷ 2 + 1, npoints(H[l + 1], Tuple))
            # Cached metrics follow the new points, not the uniform ones built first.
            @test all(d -> _mg_axes(spacings(H[l]))[d] ≈ [pc[d][2] - pc[d][1]; diff(pc[d])], eachindex(pc))
        end
        @test npoints(H[1], Tuple) == map(k -> (k - 1) ÷ 2^(L - 1) + 1, npoints(Ωf, Tuple))
        # Custom markers carry over, and agree with re-evaluating the domain at each level.
        for l in 1:L
            @test markers(H[l]) == _mg_reevaluated_markers(H[l], Ω)
        end
        @test keys(markers(H[1])) == keys(markers(Ωf))
        # A space on the coarsest level sees its own points.
        @test ndofs(gridspace(H[1])) == npoints(H[1])
    end

    # The element type and backend of the finest mesh are kept on every level.
    Ω32 = mesh(domain(interval(0.0f0, 1.0f0) × interval(0.0f0, 1.0f0)), (9, 17), false)
    H32 = GeometricMeshHierarchy(Ω32, 4)
    @test all(Ωₗ -> eltype(Ωₗ) == Float32 && backend(Ωₗ) == backend(Ω32), H32)
    @test npoints(H32[1], Tuple) == (2, 3)

    # One level is the mesh alone.
    Ω1 = mesh(domain(interval(0.0, 1.0)), 10, false)
    @test only(collect(GeometricMeshHierarchy(Ω1, 1))) === Ω1

    # A collapsed axis stays one point.
    Ωc = mesh(domain(interval(0.0, 1.0) × interval(0.5, 0.5)), (9, 4), false)
    @test npoints(GeometricMeshHierarchy(Ωc, 3)[1], Tuple) == (3, 1)

    # (n - 1) not divisible by 2^(levels - 1) on some axis, and levels < 1.
    @test_throws ArgumentError GeometricMeshHierarchy(mesh(domain(interval(0.0, 1.0)), 18, false), 2)
    @test_throws ArgumentError GeometricMeshHierarchy(
        mesh(domain(interval(0.0, 1.0) × interval(0.0, 1.0)), (17, 11), false), 3)
    WITH_3D_TESTS && @test_throws ArgumentError GeometricMeshHierarchy(
        mesh(domain(interval(0.0, 1.0) × interval(0.0, 1.0) × interval(0.0, 1.0)), (9, 9, 7), false), 3)
    @test_throws ArgumentError GeometricMeshHierarchy(Ω1, 0)
    Ω33 = mesh(domain(interval(0.0, 1.0)), 33, false)
    @test_throws ArgumentError GeometricMeshHierarchy(Ω33, 65)
    @test eachindex(GeometricMeshHierarchy(Ω33, 2)) == 1:2

    @test sprint(show, GeometricMeshHierarchy(Ω32, 3)) ==
          "GeometricMeshHierarchy{2D, 3 levels, (3, 5) to (9, 17) pts}"
end

@testset "gmg: coarse levels and moved points" begin
    # A coarse level keeps the predicate labels of the fine mesh, so the two-argument
    # `change_points!` refuses it rather than leave the sets the old points gave.
    Ω = domain(interval(0.0, 1.0), :c => x -> x[1] < 0.5)
    H = GeometricMeshHierarchy(mesh(Ω, 9, true), 2)
    Ωc = H[1]
    pts = collect(range(0.0, 1.0; length = 5)) .^ 2
    @test markers(Ωc)[:c] == Bool[1, 1, 0, 0, 0]
    @test_throws ["change_points!(Ωₕ, pts)", "(:c,)",
        "change_points!(Ωₕ, markers(Ω), pts)"] Bramble.change_points!(Ωc, pts)
    @test points(Ωc) == range(0.0, 1.0; length = 5)
    Bramble.change_points!(Ωc, markers(Ω), pts)
    @test markers(Ωc)[:c] == Bool[1, 1, 1, 0, 0]
    # A hierarchy over face labels is moved by the two-argument form as before.
    Hf = GeometricMeshHierarchy(mesh(domain(interval(0.0, 1.0), :l => :left), 9, true), 2)
    Bramble.change_points!(Hf[1], pts)
    @test points(Hf[1]) == pts && markers(Hf[1])[:l] == Bool[1, 0, 0, 0, 0]
end

# `P` is `interpolation_matrix` of the fine space from the coarse one, never built by the
# transfers; `coarsen!` is `Pᵀ` without scaling.
@testset "gmg: prolongation and transpose" begin
    for (Ωf, L) in _mg_transfer_meshes()
        H = GeometricMeshHierarchy(Ωf, L)
        for l in 2:L
            Wf, Wc = gridspace(H[l]), gridspace(H[l - 1])
            P = _mg_oracle(H[l], H[l - 1])
            xc, yf = randn(ndofs(Wc)), randn(ndofs(Wf))
            xf, yc = fill(NaN, ndofs(Wf)), fill(NaN, ndofs(Wc))
            @test prolongate!(xf, H, l, xc) === xf
            @test _mg_agree(xf, P * xc)
            y0 = copy(yf)
            @test coarsen!(yc, H, l, yf) === yc
            @test _mg_agree(yc, P' * yf)
            # ⟨P xc, yf⟩ = ⟨xc, Pᵀ yf⟩, and the fine input is left as it was.
            @test isapprox(dot(xf, yf), dot(xc, yc); rtol = 1e-13)
            @test yf == y0
            @test alloc_test(prolongate!, xf, H, l, xc) == 0
            @test alloc_test(coarsen!, yc, H, l, yf) == 0
            # Grid functions give the same as their raw storage.
            uc, uf = element(Wc), element(Wf)
            parent(uc) .= xc
            @test prolongate!(uf, H, l, uc) === uf && parent(uf) == xf
            parent(uf) .= yf
            @test parent(coarsen!(uc, H, l, uf)) == yc
            # A view as the destination, as a column of a matrix.
            M = zeros(ndofs(Wf), 2)
            prolongate!(view(M, :, 2), H, l, xc)
            @test M[:, 2] == xf && iszero(M[:, 1])
        end
        # Two levels composed are the product of the two matrices.
        if L >= 3
            P32, P21 = _mg_oracle(H[3], H[2]), _mg_oracle(H[2], H[1])
            x1 = randn(npoints(H[1]))
            x2, x3 = zeros(npoints(H[2])), zeros(npoints(H[3]))
            prolongate!(x3, H, 3, prolongate!(x2, H, 2, x1))
            @test _mg_agree(x3, P32 * (P21 * x1))
        end
    end

    # Interpolation reproduces the multilinear function x₁ + 2 x₂ x₃ - x₂ exactly. It needs the
    # 3D mesh, the third entry of `_mg_transfer_meshes()` when `WITH_3D_TESTS` (it runs in
    # `slow`); without it the third entry is a 2D mesh with a collapsed axis.
    if WITH_3D_TESTS
        Ωf, L = _mg_transfer_meshes()[3]
        H = GeometricMeshHierarchy(Ωf, L)
        f(p) = p[1] + 2 * p[2] * p[3] - p[2]
        grid(Ω) = vec([f((a, b, c)) for a in points(Ω(1)), b in points(Ω(2)), c in points(Ω(3))])
        xf = zeros(npoints(H[3]))
        @test _mg_agree(prolongate!(xf, H, 3, grid(H[2])), grid(H[3]))
    end

    # The unscaled transpose is Galerkin for the 1D stiffness on a non-uniform mesh: the
    # forms carry the discrete measure, so Pᵀ A_f P is the coarse form's matrix.
    Ω1, _ = _mg_transfer_meshes()[1]
    H = GeometricMeshHierarchy(Ω1, 3)
    stiff(Ω) = (W = gridspace(Ω); assemble(form(W, W, (u, v) -> inner₊(∇ₕ(u), ∇ₕ(v)))))
    for l in 2:3
        n = npoints(H[l - 1])
        PA = zeros(npoints(H[l]), n)
        for j in 1:n
            e = zeros(n)
            e[j] = 1
            prolongate!(view(PA, :, j), H, l, e)
        end
        Ac = stiff(H[l - 1])
        @test norm(PA' * stiff(H[l]) * PA - Ac, Inf) < 1e-12 * norm(Ac, Inf)
    end

    # Dual numbers flow through both transfers: the Jacobians are P and Pᵀ.
    Ωf, L = _mg_transfer_meshes()[2]
    H = GeometricMeshHierarchy(Ωf, L)
    P = _mg_oracle(H[3], H[2])
    Jp = DI.jacobian(x -> prolongate!(similar(x, npoints(H[3])), H, 3, x), AutoForwardDiff(),
        randn(npoints(H[2])))
    Jc = DI.jacobian(y -> coarsen!(similar(y, npoints(H[2])), H, 3, y), AutoForwardDiff(),
        randn(npoints(H[3])))
    @test _mg_agree(Jp, Matrix(P)) && _mg_agree(Jc, Matrix(P'))

    # Float32 levels transfer in Float32.
    Ω32 = mesh(domain(interval(0.0f0, 1.0f0) × interval(0.0f0, 1.0f0)), (9, 5), false)
    H32 = GeometricMeshHierarchy(Ω32, 2)
    P32 = interpolation_matrix(gridspace(H32[2]), gridspace(H32[1]))
    x32 = rand(Float32, npoints(H32[1]))
    @test isapprox(prolongate!(zeros(Float32, npoints(H32[2])), H32, 2, x32), P32 * x32; rtol = 1.0f-5)

    # Wrong lengths, a level with no coarser one or none at all, and offset axes.
    Ωf, L = _mg_transfer_meshes()[2]
    H = GeometricMeshHierarchy(Ωf, L)
    nf, nc = npoints(H[2]), npoints(H[1])
    for (a, b) in ((zeros(nf + 1), zeros(nc)), (zeros(nf), zeros(nc - 1)), (zeros(nc), zeros(nf)))
        @test_throws DimensionMismatch prolongate!(a, H, 2, b)
        @test_throws DimensionMismatch coarsen!(b, H, 2, a)
    end
    for l in (0, 1, L + 1)
        @test_throws ArgumentError prolongate!(zeros(nf), H, l, zeros(nc))
        @test_throws ArgumentError coarsen!(zeros(nc), H, l, zeros(nf))
    end
    @test_throws ArgumentError prolongate!(ZeroBasedVector(zeros(nf)), H, 2, zeros(nc))
    @test_throws ArgumentError prolongate!(zeros(nf), H, 2, ZeroBasedVector(zeros(nc)))
    @test_throws ArgumentError coarsen!(ZeroBasedVector(zeros(nc)), H, 2, zeros(nf))
    @test_throws ArgumentError coarsen!(zeros(nc), H, 2, ZeroBasedVector(zeros(nf)))
    buf = zeros(nf + nc)
    @test_throws ArgumentError prolongate!(view(buf, 1:nf), H, 2, view(buf, 4:(3 + nc)))
    @test_throws ArgumentError coarsen!(view(buf, 4:(3 + nc)), H, 2, view(buf, 1:nf))
    @test_throws ArgumentError prolongate!(zeros(1), GeometricMeshHierarchy(Ω1, 1), 1, zeros(1))
end

# The threaded and Polyester sweeps write every point once, so they equal the serial ones
# bitwise, on every repeat. Run at `--threads=4` for a race to have a chance. `CpuPolyester`
# is owned by test/ext/polyester_ext.jl's "Multigrid under CpuPolyester".
@testset "gmg: threaded transfers agree" begin
    policies = (Parallel(),)
    for policy in policies
        for ((Ωs, L), (Ωt, _)) in zip(_mg_transfer_meshes(), _mg_transfer_meshes(backend(; policy)))
            @test Bramble.execution_policy(Ωt) == policy
            @test _mg_axes(points(Ωt)) == _mg_axes(points(Ωs))
            Hs, Ht = GeometricMeshHierarchy(Ωs, L), GeometricMeshHierarchy(Ωt, L)
            for l in 2:L
                xc, yf = randn(npoints(Hs[l - 1])), randn(npoints(Hs[l]))
                xf, yc = prolongate!(zeros(length(yf)), Hs, l, xc), coarsen!(zeros(length(xc)), Hs, l, yf)
                xt, yt = similar(xf), similar(yc)
                @test all(1:20) do _
                    prolongate!(xt, Ht, l, xc)
                    coarsen!(yt, Ht, l, yf)
                    return xt == xf && yt == yc
                end
            end
        end
    end
    # What a threaded transfer allocates is its task spawns, whatever the grid size.
    bytes = map((17, 257)) do n
        Random.seed!(MG_SEED)
        Ω = mesh(domain(interval(0.0, 1.0) × interval(0.0, 1.0)), (n, n), false;
            backend = backend(policy = Parallel()))
        H = GeometricMeshHierarchy(Ω, 2)
        xc, xf = randn(npoints(H[1])), zeros(npoints(H[2]))
        return (alloc_test(prolongate!, xf, H, 2, xc), alloc_test(coarsen!, xc, H, 2, xf))
    end
    @test bytes[1] == bytes[2]
end

# Smoothers: mass plus variable diffusion on non-uniform meshes, with and without
# Dirichlet rows, against dense references built from `assemble`.
function _mg_smoother_form(D, n; T = Float64)
    Random.seed!(MG_SEED)
    I = interval(T(0), T(1))
    Ω = D == 1 ? I : D == 2 ? I × interval(T(0), T(2)) : I × I × interval(T(-1), T(1))
    W = gridspace(mesh(domain(Ω), n, ntuple(_ -> false, D)))
    κ = Rₕ(W, x -> 1 + sum(abs2, x))
    return form(W, W, (u, v) -> innerₕ(u, v) + inner₊(κ * ∇ₕ(u), ∇ₕ(v)))
end

const _MG_SMOOTHER_SHAPES = filter(c -> c[1] in TEST_DIMS, ((1, 33), (2, (17, 13)), (3, (9, 7, 9))))

# The colour of each unknown: the parity of its zero-based index sum.
_mg_colours(dims) = [mod(sum(Tuple(I)) - length(dims), 2) for I in CartesianIndices(dims)][:]

# `sweeps` of Gauss-Seidel in the red-then-black ordering, solved densely with a triangle of
# the permuted matrix: `LowerTriangular` is forward, `UpperTriangular` backward.
function _mg_rbgs_dense(A, x, b, dims, sweeps, tri = LowerTriangular)
    c = _mg_colours(dims)
    p = [findall(==(0), c); findall(==(1), c)]
    Ap = A[p, p]
    xp, bp = x[p], b[p]
    for _ in 1:sweeps
        xp += tri(Ap) \ (bp - Ap * xp)
    end
    y = similar(x)
    y[p] = xp
    return y
end

# The Chebyshev smoother from its error polynomial: x - x⋆ ↦ T_k((θ - D⁻¹A)/δ) / T_k(θ/δ) (x - x⋆).
function _mg_cheb_dense(A, x, b, λmin, λmax, k)
    θ, δ = (λmax + λmin) / 2, (λmax - λmin) / 2
    Id = Matrix{Float64}(LinearAlgebra.I, size(A))
    t = (θ * Id - A ./ diag(A)) / δ
    T0, T1 = Id, t
    for _ in 2:k
        T0, T1 = T1, 2 * t * T1 - T0
    end
    xs = A \ b
    return xs + (T1 / cosh(k * acosh(θ / δ))) * (x - xs)
end

# The highest-frequency grid function, (-1)^(sum of indices).
_mg_checkerboard(dims) = [(-1.0)^sum(Tuple(I)) for I in CartesianIndices(dims)][:]

@testset "gmg: smoothers damp high frequencies" begin
    for (D, n) in _MG_SMOOTHER_SHAPES, dl in (nothing, :boundary)

        a = _mg_smoother_form(D, n)
        W = trial_space(a)
        dims = npoints(mesh(W), Tuple)
        kw = dl === nothing ? (;) : (; dirichlet = dl)
        op = matrix_free_operator(a; kw...)
        A = Matrix(assemble(a; kw...))
        Random.seed!(MG_SEED + D)
        x0, b = randn(ndofs(W)), randn(ndofs(W))

        x = copy(x0)
        @test smooth!(jacobi_smoother(op; ω = 0.7, sweeps = 2), x, b) === x
        y = x0 + 0.7 * (b - A * x0) ./ diag(A)
        @test _mg_agree(x, y + 0.7 * (b - A * y) ./ diag(A))
        @test _mg_agree(smooth!(jacobi_smoother(a; kw..., ω = 0.7, sweeps = 2), copy(x0), b), x)

        s = chebyshev_smoother(op; degree = 3)
        @test s.λmax ≈ max_eigenvalue_estimate(op; preconditioner = jacobi_preconditioner(op))
        @test s.λmin ≈ s.λmax / 4
        @test _mg_agree(smooth!(s, copy(x0), b), _mg_cheb_dense(A, x0, b, s.λmin, s.λmax, 3))

        for sweeps in (1, 2)
            x = smooth!(red_black_gauss_seidel(a; kw..., sweeps), copy(x0), b)
            @test _mg_agree(x, _mg_rbgs_dense(A, x0, b, dims, sweeps))
            # A Dirichlet row is the identity row, so Gauss-Seidel solves it exactly.
            if dl !== nothing
                bnd = findall(i -> A[i, i] == 1 && count(!iszero, A[i, :]) == 1, 1:ndofs(W))
                @test !isempty(bnd) && _mg_agree(x[bnd], b[bnd])
            end
        end
        # A black half-sweep solves the black equations: their residual vanishes.
        x = smooth!(red_black_gauss_seidel(op), copy(x0), b)
        @test norm((b - A * x)[_mg_colours(dims) .== 1], Inf) < 1e-10 * norm(b, Inf)

        # The checkerboard is near the top of the spectrum of D⁻¹A, λ ≈ 2: a Jacobi sweep
        # multiplies it by about |1 - 2ω|, 1/3 at ω = 2/3 and (2D - 1)/(2D + 1) at the
        # default; Chebyshev and red-black remove more than half of its residual.
        hf = _mg_checkerboard(dims)
        ratio(sm) = norm(A * smooth!(sm, copy(hf), zeros(ndofs(W)))) / norm(A * hf)
        @test ratio(jacobi_smoother(op; ω = 2 / 3)) < 0.4
        @test ratio(jacobi_smoother(op)) < (2D - 1) / (2D + 1) + 0.05
        @test ratio(chebyshev_smoother(op)) < 0.5
        @test ratio(red_black_gauss_seidel(op)) < 0.5
        for sm in (jacobi_smoother(op), chebyshev_smoother(op), red_black_gauss_seidel(op))
            @test alloc_test(smooth!, sm, copy(x0), b) == 0
            # A `VectorElement` iterate and right-hand side act on their storage.
            uₕ, bₕ = element(W, copy(x0)), element(W, b)
            @test smooth!(sm, uₕ, bₕ) === uₕ
            @test parent(uₕ) == smooth!(sm, copy(x0), b)
        end
    end

    # Transposed difference pairs and region restrictions couple neighbours of opposite
    # colour only, so red-black takes them.
    W = trial_space(_mg_smoother_form(2, (9, 7)))
    for a in (form(W, W, (u, v) -> innerₕ(u, v) + innerₕ(D₋ₓ(u), v) + 2.0 * innerₕ(u, D₋ₓ(v))),
        form(W, W, (u, v) -> innerₕ(u, v) + inner₊(∇ₕ(u), ∇ₕ(v)) + innerₕ(u, Bramble.restrict_to(:boundary, v))))
        x0, b = randn(ndofs(W)), randn(ndofs(W))
        @test _mg_agree(smooth!(red_black_gauss_seidel(a), copy(x0), b),
            _mg_rbgs_dense(Matrix(assemble(a)), x0, b, npoints(mesh(W), Tuple), 1))
    end

    # Float32 stays Float32 and allocation-free.
    a32 = _mg_smoother_form(2, (17, 13); T = Float32)
    n32 = ndofs(trial_space(a32))
    x32, b32 = randn(Float32, n32), zeros(Float32, n32)
    hf32 = Float32.(_mg_checkerboard((17, 13)))
    A32 = assemble(a32)
    for sm in (jacobi_smoother(a32; ω = 2 / 3), chebyshev_smoother(a32), red_black_gauss_seidel(a32))
        @test eltype(sm) === Float32
        @test sm.inv_diagonal isa Vector{Float32}
        @test eltype(smooth!(sm, copy(hf32), b32)) === Float32
        @test norm(A32 * smooth!(sm, copy(hf32), b32)) < 0.5f0 * norm(A32 * hf32)
        @test alloc_test(smooth!, sm, x32, b32) == 0
    end

    # A mixed difference couples diagonal neighbours, which share a colour.
    W = trial_space(_mg_smoother_form(2, (9, 7)))
    box = form(W, W, (u, v) -> inner₊(∇ₕ(u), ∇ₕ(v)) + innerₕ(D₋ᵧ(D₋ₓ(u)), D₋ᵧ(D₋ₓ(v))))
    @test_throws ArgumentError red_black_gauss_seidel(box)
    @test_throws ArgumentError red_black_gauss_seidel(matrix_free_operator(box))
    @test_throws ArgumentError red_black_gauss_seidel(form(W, W, (u, v) -> innerₕ(D₋ₓ(D₋ₓ(u)), v)))
    # An average across y of a difference along x couples diagonal neighbours too, but on a
    # collapsed y axis they do not exist, so the same form is taken there. (A difference
    # along a collapsed axis divides by its zero spacing, hence the average.)
    avg(W) = form(W, W, (u, v) -> innerₕ(u, v) + innerₕ(D₋ₓ(u), D₋ₓ(v)) + innerₕ(M₊ᵧ(D₋ₓ(u)), M₊ᵧ(D₋ₓ(v))))
    @test_throws ArgumentError red_black_gauss_seidel(avg(W))
    Random.seed!(MG_SEED)
    Wc = gridspace(mesh(domain(interval(0.0, 1.0) × interval(0.5, 0.5)), (17, 4), false))
    @test npoints(mesh(Wc), Tuple) == (17, 1)
    boxc = avg(Wc)
    x0, b = randn(17), randn(17)
    @test _mg_agree(smooth!(red_black_gauss_seidel(boxc), copy(x0), b),
        _mg_rbgs_dense(Matrix(assemble(boxc)), x0, b, (17, 1), 1))
    # A composite space is refused; Jacobi and Chebyshev take it.
    V = W × W
    c = form(V, V, (u, v) -> innerₕ(u(1), v(1)) + inner₊(∇ₕ(u(2)), ∇ₕ(v(2))) + innerₕ(u(2), v(2)))
    @test_throws ArgumentError red_black_gauss_seidel(c)
    Ac = Matrix(assemble(c))
    x0, b = randn(ndofs(V)), randn(ndofs(V))
    @test _mg_agree(smooth!(jacobi_smoother(c), copy(x0), b), x0 + 0.8 * (b - Ac * x0) ./ diag(Ac))

    a = _mg_smoother_form(2, (9, 7))
    n = ndofs(trial_space(a))
    for sm in (jacobi_smoother(a), chebyshev_smoother(a; λmax = 2.5), red_black_gauss_seidel(a))
        @test sm isa AbstractSmoother{Float64}
        @test size(sm) == (n, n)
        @test_throws DimensionMismatch smooth!(sm, zeros(n + 1), zeros(n))
        @test_throws DimensionMismatch smooth!(sm, zeros(n), zeros(n - 1))
        x = zeros(n)
        @test_throws ArgumentError smooth!(sm, x, x)
        buf = zeros(2n)
        @test_throws ArgumentError smooth!(sm, view(buf, 1:n), view(buf, 2:(n + 1)))
        @test_throws ArgumentError smooth!(sm, ZeroBasedVector(zeros(n)), zeros(n))
    end
    @test jacobi_smoother(a) isa JacobiSmoother
    @test chebyshev_smoother(a) isa ChebyshevSmoother
    @test red_black_gauss_seidel(a) isa RedBlackGaussSeidel
    @test_throws ArgumentError jacobi_smoother(a; sweeps = 0)
    @test_throws ArgumentError jacobi_smoother(a; ω = 0)
    @test_throws ArgumentError jacobi_smoother(a; ω = Inf)
    @test_throws ArgumentError chebyshev_smoother(a; degree = 0)
    @test_throws ArgumentError chebyshev_smoother(a; λmax = -1.0)
    @test_throws ArgumentError red_black_gauss_seidel(a; sweeps = 0)
    Wr = gridspace(mesh(domain(interval(0.0, 1.0)), 9, false))
    rect = form(Wr, trial_space(_mg_smoother_form(1, 5)), (u, v) -> innerₕ(u, v))
    @test_throws DimensionMismatch jacobi_smoother(rect)
end

# Red-black Gauss-Seidel from the full residual `b - A x` through `mul!`, the reference for
# the colour-restricted products of `RedBlackGaussSeidel` (#875). A cycle post-smooths it
# reversed, as it does red-black.
struct _MGRefRBGS{T, Op, V <: AbstractVector{T}} <: AbstractSmoother{T}
    op::Op
    inv_diagonal::V
    colours::Vector{Int}
    sweeps::Int
    r::V
end

function _MGRefRBGS(op; sweeps = 1)
    d = jacobi_preconditioner(op).inv_diagonal
    colours = _mg_colours(npoints(mesh(trial_space(op.form)), Tuple))
    return _MGRefRBGS{eltype(d), typeof(op), typeof(d)}(op, d, colours, sweeps, similar(d))
end

function Bramble.smooth!(s::_MGRefRBGS, x::AbstractVector, b::AbstractVector; reverse::Bool = false)
    for _ in 1:(s.sweeps), c in (reverse ? (1, 0) : (0, 1))

        copyto!(s.r, b)
        LinearAlgebra.mul!(s.r, s.op, x, -1, 1)
        for q in eachindex(x)
            s.colours[q] == c && (x[q] += s.inv_diagonal[q] * s.r[q])
        end
    end
    return x
end

Bramble._gmg_post_smooth!(s::_MGRefRBGS, x, b) = smooth!(s, x, b; reverse = true)

# A mesh graded along each axis, `x_d = t^(1 + d/4)` on uniform `t`.
function _mg_graded_mesh(n, policy)
    D = length(n)
    Ω = mesh(domain(reduce(×, ntuple(_ -> interval(0.0, 1.0), D))), n, ntuple(_ -> false, D);
        backend = backend(; policy))
    Bramble.change_points!(Ω, ntuple(d -> collect(range(0.0, 1.0; length = n[d])) .^ (1 + 0.25d), D))
    return Ω
end

@testset "gmg: red-black colour products (#875)" begin
    shapes = filter(n -> length(n) in TEST_DIMS, ((33, 29), (17, 13, 15)))
    for n in shapes, policy in (Bramble.CpuSerial(), Bramble.CpuThreaded()), dl in (nothing, :boundary)
        W = gridspace(_mg_graded_mesh(n, policy))
        op = matrix_free_operator(_mg_spd(W); dirichlet = dl)
        @test op.policy == policy
        N = size(op, 1)
        x0, b = sin.(1:N), cos.(1:N)
        for sweeps in (1, 2), reverse in (false, true)

            x = smooth!(red_black_gauss_seidel(op; sweeps), copy(x0), b; reverse)
            xr = smooth!(_MGRefRBGS(op; sweeps), copy(x0), b; reverse)
            @test isapprox(x, xr; rtol = 1e-13)
            @test norm(x - x0) > 1e-3 * norm(x0)
        end
    end

    # A V-cycle smoothed by red-black matches one smoothed by the reference.
    for n in filter(n -> length(n) in TEST_DIMS, ((33, 33), (17, 17, 17))),
        policy in (Bramble.CpuSerial(), Bramble.CpuThreaded())

        Ω = _mg_graded_mesh(n, policy)
        b = cos.(1:npoints(Ω))
        P = gmg_preconditioner(_mg_spd, Ω; smoother = op -> red_black_gauss_seidel(op))
        Pr = gmg_preconditioner(_mg_spd, Ω; smoother = op -> _MGRefRBGS(op))
        @test length(P.hierarchy) >= 3
        @test isapprox(P \ b, Pr \ b; rtol = 1e-13)
    end
end

# The sweep main shipped at 02170d2b: each colour's product, then `_rb_update!`.
function _mg_colour_product_sweep!(s::RedBlackGaussSeidel, x, b, reverse::Bool)
    for _ in 1:(s.sweeps), c in (reverse ? (1, 0) : (0, 1))

        Bramble._mf_colour_mul!(s.r, s.op, x, c)
        Bramble._rb_update!(x, s.inv_diagonal, b, s.r, s.dims, c)
    end
    return x
end

@testset "gmg: red-black update sink (#875)" begin
    shapes = filter(n -> length(n) in TEST_DIMS, ((33, 29), (17, 13, 15)))
    # `lap`'s last unit reads the cached geometry, so the gather updates every row; so do
    # `kmass`'s, after a unit on live weights, and `twice`'s, whose last term's type is also
    # an earlier unit's. The others keep the colour product: `_mg_spd`'s last unit is
    # κ-scaled, its weights live, and `nested`'s, a tap over a tap, does not gather.
    lap(W) = form(W, W, (u, v) -> innerₕ(u, v) + inner₊(∇ₕ(u), ∇ₕ(v)))
    kmass(W) = (κ = Rₕ(W, x -> 1 + sum(abs2, x));
        form(W, W, (u, v) -> innerₕ(κ * u, v) + inner₊(∇ₕ(u), ∇ₕ(v))))
    twice(W) = form(W, W, (u, v) -> inner₊(∇ₕ(u), ∇ₕ(v)) + innerₕ(u, v) + inner₊(∇ₕ(u), ∇ₕ(v)))
    nested(W) = form(W, W, (u, v) -> inner₊(∇ₕ(u), ∇ₕ(v)) + innerₕ(D₋ₓ(Bramble.D₊ₓ(u)), v))
    forms = (("lap", lap), ("kmass", kmass), ("twice", twice), ("spd", _mg_spd),
        ("nested", nested))
    for n in shapes, (name, f) in forms, dl in (nothing, :boundary)
        W = gridspace(_mg_graded_mesh(n, Bramble.CpuSerial()))
        op = matrix_free_operator(f(W); dirichlet = dl)
        N = size(op, 1)
        x0, b = sin.(1:N), cos.(1:N)
        for sweeps in (1, 2), reverse in (false, true)

            s = red_black_gauss_seidel(op; sweeps)
            @test (s.sink > 0) == (name in ("lap", "kmass", "twice"))
            x = smooth!(s, copy(x0), b; reverse)
            @test x == _mg_colour_product_sweep!(s, copy(x0), b, reverse)
            @test norm(x - x0) > 1e-3 * norm(x0)
            @test alloc_test(smooth!, s, copy(x0), b) == 0
        end
    end
    # Meshes whose every row lies next to a face.
    for n in ((5, 4), (3, 3)), dl in (nothing, :boundary)

        W = gridspace(_mg_graded_mesh(n, Bramble.CpuSerial()))
        s = red_black_gauss_seidel(matrix_free_operator(lap(W); dirichlet = dl))
        x0, b = sin.(1:ndofs(W)), cos.(1:ndofs(W))
        @test s.sink > 0
        @test smooth!(s, copy(x0), b) == _mg_colour_product_sweep!(s, copy(x0), b, false)
    end
    # Points moved after the smoother was built: the space's weights are stale, so the sweep
    # throws, as the colour product does, before the updating unit reads stale geometry.
    for n in shapes
        Ω = _mg_graded_mesh(n, Bramble.CpuSerial())
        s = red_black_gauss_seidel(matrix_free_operator(lap(gridspace(Ω))))
        Bramble.change_points!(Ω, ntuple(d -> collect(range(0.0, 1.0; length = n[d])) .^ 2,
            length(n)))
        x0, b = sin.(1:size(s.op, 1)), cos.(1:size(s.op, 1))
        @test s.sink > 0
        @test_throws ArgumentError smooth!(s, copy(x0), b)
        @test_throws ArgumentError _mg_colour_product_sweep!(s, copy(x0), b, false)
    end
end

# The threaded policies whose extension is loaded: `CpuPolyester` and `CpuThreadTeams` only
# in a process that loaded Polyester or ThreadTeams.
function _mg_threaded_policies()
    ps = Any[Bramble.CpuThreaded()]
    Base.get_extension(Bramble, :BramblePolyesterExt) === nothing ||
        push!(ps, Bramble.CpuPolyester())
    Base.get_extension(Bramble, :BrambleThreadTeamsExt) === nothing ||
        push!(ps, Bramble.CpuThreadTeams())
    return ps
end

# A threaded half-sweep's sweeps with `nb` bands walked in turn on this task: the fused
# sweep's band task (`_mf_band_task!`) with the update walk, or the colour product then the
# banded update (`_rb_update_band!`). At any thread count it splits the grid as `nb` threads
# would, which `smooth!` does only up to `Threads.nthreads()` bands.
function _mg_banded_sweep!(s::RedBlackGaussSeidel, x, b, reverse::Bool, nb::Int)
    op, r, dinv = s.op, s.r, s.inv_diagonal
    mask = Bramble._mf_mask(op)
    for _ in 1:(s.sweeps), c in (reverse ? (1, 0) : (0, 1))

        if s.sink > 0
            fill!(r, 0)
            a = Bramble.ActionSink(r, x, Bramble._mf_alpha(eltype(op), true), mask, nothing)
            Bramble._mf_band_task!(r, a, Bramble._RBWalk(c, s.sink, b, dinv),
                Bramble._mf_form_parts(op.form), op.plan, nb, 1, 1)
            Bramble._rb_identity_update!(x, dinv, b, r, mask, s.dims, c)
        else
            Bramble._mf_colour_mul!(r, op, x, c)
            foreach(k -> Bramble._rb_update_band!(x, dinv, b, r, s.dims, c, nb, k), 1:nb)
        end
    end
    return x
end

@testset "gmg: threaded red-black update (#875)" begin
    # `lap` updates inside the fused sweep's bands; `_mg_spd`, on live weights, takes the
    # colour product, then `_rb_update!` in bands. Each iterate is bitwise the serial
    # sweep's and main's (`_mg_colour_product_sweep!`), Dirichlet rows included.
    shapes = filter(n -> length(n) in TEST_DIMS, ((33, 29), (17, 13, 15)))
    lap(W) = form(W, W, (u, v) -> innerₕ(u, v) + inner₊(∇ₕ(u), ∇ₕ(v)))
    for policy in _mg_threaded_policies(), n in shapes, (name, f) in (("lap", lap), ("spd", _mg_spd)),
        dl in (nothing, :boundary)
        Wt = gridspace(_mg_graded_mesh(n, policy))
        Ws = gridspace(_mg_graded_mesh(n, Bramble.CpuSerial()))
        opt = matrix_free_operator(f(Wt); dirichlet = dl)
        ops = matrix_free_operator(f(Ws); dirichlet = dl)
        @test opt.plan !== nothing
        N = size(opt, 1)
        x0, b = sin.(1:N), cos.(1:N)
        for sweeps in (1, 2), reverse in (false, true)

            st = red_black_gauss_seidel(opt; sweeps)
            ss = red_black_gauss_seidel(ops; sweeps)
            @test (st.sink > 0) == (name == "lap")
            @test st.sink == ss.sink
            x = smooth!(st, copy(x0), b; reverse)
            @test x == smooth!(ss, copy(x0), b; reverse)
            @test x == _mg_colour_product_sweep!(st, copy(x0), b, reverse)
            @test norm(x - x0) > 1e-3 * norm(x0)
            @test all(nb -> _mg_banded_sweep!(st, copy(x0), b, reverse, nb) == x, (2, 3, 7))
        end
    end
    # The bands take the sink only for the plan's own form, with no unit walked serially
    # after them (`interp`): the same operator with an `interp` plan keeps the colour
    # product.
    W = gridspace(_mg_graded_mesh((17, 15), Bramble.CpuThreaded()))
    op = matrix_free_operator(lap(W))
    p = op.plan
    @test Bramble._rb_plan_takes_sink(p, op.form)
    @test !Bramble._rb_plan_takes_sink(p, lap(W))
    pin = Bramble._MFFusedPlan(p.dims, p.omin, p.omax, p.policy, true, p.built_for, p.geom)
    T = typeof(op)
    opi = T((f === :plan ? pin : getfield(op, f) for f in fieldnames(T))...)
    @test red_black_gauss_seidel(op).sink > 0
    @test red_black_gauss_seidel(opi).sink == 0
end

@testset "gmg: red-black update without geometry" begin
    # `_rb_sink_unit` picks the updating unit only when the cached geometry answers it, so on
    # these meshes no smoother reaches the walk that updates that unit's rows without it (a
    # grid with a one-point axis does). Dropping the
    # geometry by hand (the operator's and the plan's) sends the update through it: the
    # colour product's walk of the unit, then `_mf_rb_band_rows!`. Each colour's iterate is
    # the gather's up to rounding (the walk sums the stencil terms in another order),
    # serially and in the bands.
    shapes = filter(n -> length(n) in TEST_DIMS, ((33, 29), (17, 13, 15)))
    lap(W) = form(W, W, (u, v) -> innerₕ(u, v) + inner₊(∇ₕ(u), ∇ₕ(v)))
    function nogeom(op)
        p = op.plan
        plan = p === nothing ? nothing :
               Bramble._MFFusedPlan(p.dims, p.omin, p.omax, p.policy, p.interp, p.built_for,
            nothing)
        T = Bramble.MatrixFreeOperator{eltype(op), typeof(op.form), typeof(op.labels),
            typeof(op.policy), typeof(plan), Nothing}
        return T(op.form, op.labels, op.mask, op.policy, plan, op.nrows, op.ncols, nothing)
    end
    for policy in (Bramble.CpuSerial(), _mg_threaded_policies()...), n in shapes,
        dl in (nothing, :boundary)
        op = matrix_free_operator(lap(gridspace(_mg_graded_mesh(n, policy))); dirichlet = dl)
        s = red_black_gauss_seidel(op)
        @test s.sink > 0
        opn = nogeom(op)
        N = size(op, 1)
        x0, b, r = sin.(1:N), cos.(1:N), zeros(N)
        for colour in (0, 1)
            x, xn = copy(x0), copy(x0)
            Bramble._mf_colour_update!(r, op, x, b, s.inv_diagonal, colour, s.sink)
            Bramble._mf_colour_update!(r, opn, xn, b, s.inv_diagonal, colour, s.sink)
            @test x != x0
            @test xn ≈ x rtol = 1e-12
        end
    end
end

# Cycles: mass plus variable diffusion with natural boundary conditions, SPD, on
# non-uniform meshes, against dense references built from `assemble` and
# `interpolation_matrix`.
function _mg_box(D)
    D == 2 ? interval(0.0, 1.0) × interval(0.0, 1.0) :
    interval(0.0, 1.0) × interval(0.0, 1.0) × interval(0.0, 1.0)
end

function _mg_cg(op, b, P)
    sol = solve(LinearProblem(op, b), KrylovJL_CG(); Pl = P, reltol = 1e-8, abstol = 0.0, maxiters = 2000)
    return sol.iters, norm(op * sol.u - b) / norm(b)
end

# One cycle with damped Jacobi (`ν₁`, `ν₂` sweeps of weight `ω`) and `γ` coarse cycles per
# level, from the iterate `x`, on dense level matrices `As` and prolongations `Ps`.
function _mg_dense_cycle(As, Ps, ω, ν₁, ν₂, γ, l, x, b)
    l == 1 && return As[1] \ b
    A = As[l]
    d = diag(A)
    for _ in 1:ν₁
        x = x + ω * (b - A * x) ./ d
    end
    bc = Ps[l]' * (b - A * x)
    xc = zeros(length(bc))
    for _ in 1:γ
        xc = _mg_dense_cycle(As, Ps, ω, ν₁, ν₂, γ, l - 1, xc, bc)
    end
    x = x + Ps[l] * xc
    for _ in 1:ν₂
        x = x + ω * (b - A * x) ./ d
    end
    return x
end

function _mg_dense_fmg(As, Ps, ω, ν₁, ν₂, b)
    L = length(As)
    bs = Vector{Vector{Float64}}(undef, L)
    bs[L] = b
    for l in L:-1:2
        bs[l - 1] = Ps[l]' * bs[l]
    end
    x = As[1] \ bs[1]
    for l in 2:L
        x = _mg_dense_cycle(As, Ps, ω, ν₁, ν₂, 1, l, Ps[l] * x, bs[l])
    end
    return x
end

# The cycles compose many products on random meshes (level matrices of condition ~300 and
# more), so they agree with the dense references to about 1e-13 relative, not to the last bit.
_mg_close(a, b) = isapprox(a, b; rtol = 1e-11)

# The matrix of `x ↦ P \ x`.
_mg_dense_inverse(P) = (n = first(size(P)); reduce(hcat, [P \ [Float64(i == j) for i in 1:n] for j in 1:n]))

@testset "gmg: mesh-independent CG" begin
    # The cycles against dense references, on a random non-uniform mesh.
    Random.seed!(MG_SEED)
    Ω = mesh(domain(_mg_box(2)), (17, 9), (false, false))
    As = Matrix{Float64}[]
    Ps = Union{Nothing, AbstractMatrix{Float64}}[nothing]
    H = GeometricMeshHierarchy(Ω, 3)
    for l in 1:3
        push!(As, Matrix(assemble(_mg_spd(gridspace(H[l])))))
        l > 1 && push!(Ps, interpolation_matrix(gridspace(H[l]), gridspace(H[l - 1])))
    end
    n = npoints(Ω)
    x0, b = randn(n), randn(n)
    for (ν₁, ν₂) in ((1, 1), (2, 1), (0, 2))
        P = gmg_preconditioner(_mg_spd, Ω; ν₁, ν₂, smoother = op -> jacobi_smoother(op; ω = 0.7))
        @test length(P.hierarchy) == 3 && npoints(P.hierarchy[1], Tuple) == (5, 3)
        @test _mg_close(v_cycle!(copy(x0), P, b), _mg_dense_cycle(As, Ps, 0.7, ν₁, ν₂, 1, 3, x0, b))
        @test _mg_close(w_cycle!(copy(x0), P, b), _mg_dense_cycle(As, Ps, 0.7, ν₁, ν₂, 2, 3, x0, b))
        @test _mg_close(fmg!(copy(x0), P, b), _mg_dense_fmg(As, Ps, 0.7, ν₁, ν₂, b))
        @test _mg_close(P \ b, v_cycle!(zeros(n), P, b))
    end
    for (cyc, γ) in ((:V, 1), (:W, 2))
        P = gmg_preconditioner(_mg_spd, Ω; cycle = cyc, smoother = op -> jacobi_smoother(op; ω = 0.7))
        @test _mg_close(P \ b, _mg_dense_cycle(As, Ps, 0.7, 2, 2, γ, 3, zeros(n), b))
    end
    P = gmg_preconditioner(_mg_spd, Ω; cycle = :FMG, smoother = op -> jacobi_smoother(op; ω = 0.7))
    @test _mg_close(P \ b, _mg_dense_fmg(As, Ps, 0.7, 2, 2, b))

    # Reversed red-black is backward Gauss-Seidel; the default order is unchanged.
    rb = red_black_gauss_seidel(_mg_spd(gridspace(Ω)); sweeps = 2)
    @test _mg_agree(smooth!(rb, copy(x0), b; reverse = true), _mg_rbgs_dense(As[3], x0, b, (17, 9), 2, UpperTriangular))
    @test _mg_agree(smooth!(rb, copy(x0), b; reverse = false), _mg_rbgs_dense(As[3], x0, b, (17, 9), 2))
    @test alloc_test(smooth!, rb, copy(x0), b) == 0

    # Post-smoothing is the adjoint of pre-smoothing, so the V- and W-cycles are SPD for
    # every smoother, red-black included.
    for sm in (op -> chebyshev_smoother(op), op -> jacobi_smoother(op), op -> red_black_gauss_seidel(op)),
        cyc in (:V, :W)

        B = _mg_dense_inverse(gmg_preconditioner(_mg_spd, Ω; cycle = cyc, smoother = sm))
        @test norm(B - B') <= 1e-12 * norm(B)
        @test eigmin(Symmetric(B)) > 0
    end

    # CG iterations do not grow with the mesh on meshes of bounded cell aspect ratio.
    for (D, ns) in filter(c -> c[1] in TEST_DIMS, ((2, (17, 33, 65)), (3, (9, 17))))
        its = map(ns) do n
            Ωf = _mg_jitter_mesh(D, n)
            P = gmg_preconditioner(_mg_spd, Ωf)
            @test P isa GMGPreconditioner{Float64} && P isa AbstractMatrixFreePreconditioner{Float64}
            @test eltype(P.smoothers) <: ChebyshevSmoother
            op = matrix_free_operator(_mg_spd(gridspace(Ωf)))
            i, r = _mg_cg(op, randn(size(op, 1)), P)
            @test r < 1e-7
            return i
        end
        @test maximum(its) <= 12 && maximum(its) - minimum(its) <= 3
    end
    for cyc in (:W, :FMG)
        Ωf = _mg_jitter_mesh(2, 33)
        op = matrix_free_operator(_mg_spd(gridspace(Ωf)))
        i, r = _mg_cg(op, randn(size(op, 1)), gmg_preconditioner(_mg_spd, Ωf; cycle = cyc))
        @test r < 1e-7 && i <= 12
    end
    # A random base mesh refined by `iterative_refinement!` keeps its stretched cells, where
    # point smoothers are slower; CG still converges.
    for (D, n₀, k) in filter(c -> c[1] in TEST_DIMS, ((2, 5, 3), (3, 5, 2)))
        Random.seed!(MG_SEED + D)
        Ωf = mesh(domain(_mg_box(D)), ntuple(_ -> n₀, D), ntuple(_ -> false, D))
        foreach(_ -> iterative_refinement!(Ωf), 1:k)
        @test npoints(Ωf, Tuple) == ntuple(_ -> (n₀ - 1) * 2^k + 1, D)
        op = matrix_free_operator(_mg_spd(gridspace(Ωf)))
        for sm in (op -> chebyshev_smoother(op), op -> red_black_gauss_seidel(op))
            P = gmg_preconditioner(_mg_spd, Ωf; levels = k + 1, smoother = sm)
            _, r = _mg_cg(op, randn(size(op, 1)), P)
            @test r < 1e-7
        end
    end

    # Cycles allocate nothing on a serial policy; `VectorElement`s act on their storage.
    Ωf = _mg_jitter_mesh(2, 33)
    W = gridspace(Ωf)
    n = ndofs(W)
    x0, b = randn(n), randn(n)
    for cyc in (:V, :W, :FMG), sm in (op -> chebyshev_smoother(op), op -> red_black_gauss_seidel(op))

        P = gmg_preconditioner(_mg_spd, Ωf; cycle = cyc, smoother = sm)
        @test alloc_test(ldiv!, zeros(n), P, b) == 0
        y = P \ b
        @test ldiv!(P, copy(b)) == y
        xₕ, bₕ = element(W, 0.0), element(W, b)
        @test ldiv!(xₕ, P, bₕ) === xₕ && parent(xₕ) == y
        for f in (v_cycle!, w_cycle!, fmg!)
            @test alloc_test(f, copy(x0), P, b) == 0
            uₕ = element(W, copy(x0))
            @test f(uₕ, P, bₕ) === uₕ && parent(uₕ) == f(copy(x0), P, b)
        end
        # FMG on a caller's view runs the finest level on the view itself: same result as the
        # `Vector` call, and nothing allocated.
        xv = view(copy(x0), 1:n)
        @test fmg!(xv, P, b) == fmg!(copy(x0), P, b)
        @test alloc_test(fmg!, view(copy(x0), 1:n), P, b) == 0
    end
    P = gmg_preconditioner(_mg_spd, Ωf)
    @test sprint(show, P) == "GMGPreconditioner{V(2,2), 5 levels, (3, 3) to (33, 33) pts}"
    @test size(P) == (n, n) && eltype(P) === Float64
    @test_throws DimensionMismatch ldiv!(zeros(n + 1), P, zeros(n))
    @test_throws DimensionMismatch ldiv!(zeros(n), P, zeros(n - 1))
    @test_throws ArgumentError ldiv!(ZeroBasedVector(zeros(n)), P, zeros(n))
    for f in (v_cycle!, w_cycle!, fmg!)
        @test_throws DimensionMismatch f(zeros(n + 1), P, zeros(n))
        x = zeros(n)
        @test_throws ArgumentError f(x, P, x)
        @test_throws ArgumentError f(ZeroBasedVector(zeros(n)), P, zeros(n))
    end

    # Default levels coarsen until an axis would drop below three points, and infer as `Int`.
    Ω1 = mesh(domain(interval(0.0, 1.0)), 33, true)
    Bramble.change_points!(Ω1, sort!([0.0; rand(31); 1.0]))
    @test @inferred(Bramble._gmg_default_levels(Ω1)) == 5
    @test @inferred(Bramble._gmg_default_levels(_mg_jitter_mesh(2, 9))) == 3
    WITH_3D_TESTS && @test @inferred(Bramble._gmg_default_levels(_mg_jitter_mesh(3, 9))) == 3
    for (np, L, nc) in (((33, 33), 5, (3, 3)), ((97, 17), 4, (13, 3)), ((17, 5), 2, (9, 3)))
        Ωd = mesh(domain(_mg_box(2)), np, (true, true))
        Pd = gmg_preconditioner(_mg_spd, Ωd)
        @test length(Pd.hierarchy) == L && npoints(Pd.hierarchy[1], Tuple) == nc
    end
    Pd = gmg_preconditioner(_mg_spd, mesh(domain(_mg_box(2)), (97, 97), (true, true)))
    @test length(Pd.hierarchy) == 6 && npoints(Pd.hierarchy[1], Tuple) == (4, 4)

    # The coarse solve is `ldiv!` on a dense `lu`, which allocates nothing at --optimize=1, on
    # matrices whose pivoting swaps rows, in both precisions.
    for T in (Float64, Float32)
        A = T[0 1 2 3; 4 5 6 7; 1 0 3 1; 2 7 1 8] + T(0.5) * LinearAlgebra.I
        F, c = LinearAlgebra.lu(A), T[1, 2, 3, 4]
        @test F.p != 1:4
        y = copy(c)
        @test ldiv!(F, y) === y && isapprox(A * y, c; rtol = 100eps(T))
        @test alloc_ok(@allocated ldiv!(F, y))
    end

    # Float32 stays Float32 and allocation-free.
    Ω32 = mesh(domain(interval(0.0f0, 1.0f0) × interval(0.0f0, 1.0f0)), (17, 17), (false, false))
    P32 = gmg_preconditioner(_mg_spd, Ω32)
    b32 = randn(Float32, npoints(Ω32))
    @test eltype(P32) === Float32 && eltype(P32 \ b32) === Float32
    @test alloc_ok(alloc_test(ldiv!, zeros(Float32, npoints(Ω32)), P32, b32))
    # The default tolerance √eps(Float32) sits above Float32's rounding floor; one below it
    # is refused with a message naming the tolerance and the element type.
    u32 = gmg_solve(_mg_spd, Ω32, b32)
    @test eltype(parent(u32)) === Float32
    A32 = assemble(_mg_spd(gridspace(Ω32)))
    @test norm(A32 * parent(u32) - b32) <= sqrt(eps(Float32)) * norm(b32)
    err = thrown(() -> gmg_solve(_mg_spd, Ω32, b32; tol = 1e-9, maxiters = 30))
    @test err isa ErrorException && occursin("Float32", err.msg) && occursin("tol = 1.0e-9", err.msg)

    # `gmg_solve` reaches its tolerance and agrees with a direct solve.
    A = assemble(_mg_spd(W))
    xs = Matrix(A) \ b
    for cyc in (:V, :W, :FMG)
        uₕ = gmg_solve(_mg_spd, Ωf, b; cycle = cyc, tol = 1e-10)
        @test uₕ isa VectorElement && length(parent(uₕ)) == n
        @test norm(A * parent(uₕ) - b) <= 1e-10 * norm(b)
        @test isapprox(parent(uₕ), xs; rtol = 1e-8)
    end
    @test parent(gmg_solve(_mg_spd, Ωf, element(W, b); tol = 1e-10)) ≈ parent(gmg_solve(_mg_spd, Ωf, b; tol = 1e-10))
    # A Float32 right-hand side on a Float64 operator: FMG's finest level takes the caller's b.
    b32 = Float32.(b)
    u32 = gmg_solve(_mg_spd, Ωf, b32; cycle = :FMG, tol = 1e-10)
    @test eltype(parent(u32)) === Float64
    @test norm(A * parent(u32) - b32) <= 1e-10 * norm(b32)
    @test parent(u32) == parent(gmg_solve(_mg_spd, Ωf, Float64.(b32); cycle = :FMG, tol = 1e-10))
    @test iszero(parent(gmg_solve(_mg_spd, Ωf, zeros(n))))
    @test_throws ErrorException gmg_solve(_mg_spd, Ωf, b; tol = 1e-15, maxiters = 1)
    @test_throws ArgumentError gmg_solve(_mg_spd, Ωf, b; tol = 0)
    @test_throws ArgumentError gmg_solve(_mg_spd, Ωf, b; maxiters = 0)
    @test_throws DimensionMismatch gmg_solve(_mg_spd, Ωf, zeros(n + 1))

    # Construction refuses what the cycles cannot run.
    @test_throws ArgumentError gmg_preconditioner(_mg_spd, Ωf; cycle = :F)
    @test_throws ArgumentError gmg_preconditioner(_mg_spd, Ωf; ν₁ = -1)
    @test_throws ArgumentError gmg_preconditioner(_mg_spd, Ωf; ν₁ = 0, ν₂ = 0)
    @test_throws ArgumentError gmg_preconditioner(_mg_spd, Ωf; levels = 2.5)
    @test_throws ArgumentError gmg_preconditioner(_mg_spd, Ωf; smoother = op -> jacobi_preconditioner(op))
    @test_throws ArgumentError gmg_preconditioner(_mg_spd, Ωf; levels = 7)
    @test_throws ArgumentError gmg_preconditioner(W -> 1.0, Ωf)
    @test_throws ArgumentError gmg_preconditioner(_ -> _mg_spd(W), Ωf)
    @test_throws ArgumentError gmg_preconditioner(
        V -> (
            C = V × V; form(C, C, (u, v) -> innerₕ(u(1), v(1)) + innerₕ(u(2), v(2)))), Ωf)
    @test_throws ArgumentError gmg_preconditioner(_mg_spd, mesh(domain(_mg_box(2)), (65, 66), (true, true)))
    # A 3-point axis allows no coarser level, so the message does not suggest more levels.
    err = thrown(() -> gmg_preconditioner(_mg_spd, mesh(domain(_mg_box(2)), (2049, 3), (true, true))))
    @test err isa ArgumentError && occursin("if the hierarchy allows them", sprint(showerror, err))
end

# A coarsest factorisation that counts its solves.
mutable struct _MGCountedCoarse{F}
    f::F
    n::Int
end
LinearAlgebra.ldiv!(c::_MGCountedCoarse, x::AbstractVector) = (c.n += 1; ldiv!(c.f, x))

# `P` with its coarsest solves counted in `coarse.n`.
function _mg_counted(P)
    return GMGPreconditioner(P.hierarchy, P.ops, P.smoothers, _MGCountedCoarse(P.coarse, 0), P.x, P.b, P.r,
        P.cycle, P.ν₁, P.ν₂, P.transfer, P.parts)
end

# The cycle as it was before #1190: `γ` cycles on every coarser level, the coarsest included.
function _mg_cycle_before!(P, l, x, b, γ)
    l == 1 && return Bramble._gmg_coarse_solve!(P, x, b)
    s, op, r = P.smoothers[l], P.ops[l], P.r[l]
    xc, bc = P.x[l - 1], P.b[l - 1]
    foreach(_ -> smooth!(s, x, b), 1:(P.ν₁))
    Bramble._residual!(r, op, x, b)
    Bramble._gmg_restrict!(P.transfer, bc, P.hierarchy, l, r)
    fill!(xc, 0.0)
    foreach(_ -> _mg_cycle_before!(P, l - 1, xc, bc, γ), 1:γ)
    Bramble._gmg_prolongate!(P.transfer, r, P.hierarchy, l, xc)
    x .+= r
    foreach(_ -> Bramble._gmg_post_smooth!(s, x, b), 1:(P.ν₂))
    return x
end

@testset "gmg: W-cycle, one coarse solve (#1190)" begin
    # Level 2 visits the coarsest once, and every finer level twice.
    Ω = _mg_jitter_mesh(2, 33)
    n = npoints(Ω)
    for L in 3:5
        Q = _mg_counted(gmg_preconditioner(_mg_spd, Ω; levels = L))
        w_cycle!(zeros(n), Q, fill(0.5, n))
        @test Q.coarse.n == 2^(L - 2)
    end
    # The coarsest solve ignores its iterate, so the second visit changed no bit.
    for policy in (Serial(), Parallel()), uniform in (true, false),
        sm in (op -> chebyshev_smoother(op), op -> red_black_gauss_seidel(op))
        bk = backend(; policy)
        Ωp = uniform ? mesh(domain(_mg_box(2)), (33, 33), (true, true); backend = bk) : _mg_jitter_mesh(2, 33; bk)
        x0, b = randn(n), randn(n)
        P = gmg_preconditioner(_mg_spd, Ωp; cycle = :W, smoother = sm)
        L = length(P.hierarchy)
        @test L == 5
        @test isequal(w_cycle!(copy(x0), P, b), _mg_cycle_before!(P, L, copy(x0), b, 2))
        @test isequal(ldiv!(zeros(n), P, b), _mg_cycle_before!(P, L, zeros(n), copy(b), 2))
    end
end

@testset "gmg: preconditioner infers (#708)" begin
    # The κ-weighted form infers, and with it the preconditioner and the solve.
    Ω = _mg_jitter_mesh(2, 9)
    W = gridspace(Ω)
    @test isconcretetype(typeof(@inferred _mg_spd(W)))
    @test isconcretetype(typeof(@inferred gmg_preconditioner(_mg_spd, Ω)))
    @inferred gmg_solve(_mg_spd, Ω, ones(npoints(Ω)))
    WITH_3D_TESTS && @test isconcretetype(typeof(@inferred gmg_preconditioner(_mg_spd, _mg_jitter_mesh(3, 5))))

    # Without the coefficient, whether the operator keeps a geometry is decided at run time,
    # so `matrix_free_operator` returns a Union of two operators differing only in it (the
    # comment above `_mf_operator`). That Union is all that is left non-concrete in
    # `gmg_preconditioner`: every other parameter is fixed, the operator type comes from
    # it, and the smoother built on that operator is left free.
    lap = V -> form(V, V, (u, v) -> inner₊(∇ₕ(u), ∇ₕ(v)))
    a = @inferred lap(W)
    ops = Base.uniontypes(only(Base.return_types(matrix_free_operator, (typeof(a),))))
    @test length(ops) == 2 && all(isconcretetype, ops)
    @test allequal(op.parameters[1:5] for op in ops) && count(op -> op.parameters[6] === Nothing, ops) == 1
    @test typeof(matrix_free_operator(a)) in ops
    rt = only(Base.return_types(gmg_preconditioner, (typeof(lap), typeof(Ω))))
    Ps = map(Base.unwrap_unionall, Base.uniontypes(rt))
    fixed = [P.parameters[[1, 2, 5, 6]] for P in Ps]
    @test allequal(fixed) && all(isconcretetype, first(fixed))
    # the vector of levels holds one member of the Union, or their join over the geometry
    @test all(P -> P.parameters[3] in (ops..., typejoin(ops...)), Ps)
    @test typeof(gmg_preconditioner(lap, Ω)) <: rt
end

@testset "gmg_solve infers, CpuThreaded (#1232)" begin
    # Under a threaded policy the operator's plan and geometry are not inferred, nor then
    # `gmg_preconditioner`; `gmg_solve` takes its result type from the level forms instead.
    bk = backend(; policy = Bramble.CpuThreaded())
    I2 = interval(0.0, 1.0) × interval(0.0, 1.0)
    Random.seed!(1234) # `(false, false)` draws the points, and a few draws stall the V-cycle
    lap = V -> form(V, V, (u, v) -> innerₕ(u, v) + 0.7 * inner₊(∇ₕ(u), ∇ₕ(v)))
    kw = (; tol = 1e-10)
    meshes = (_mg_jitter_mesh(2, 9; bk), mesh(domain(I2), (9, 9), (false, false); backend = bk))
    for Ω in meshes, build in (lap, _mg_spd), b in (ones(npoints(Ω)), complex.(ones(npoints(Ω)), 0.5))
        rt = only(Base.return_types(gmg_solve, (typeof(build), typeof(Ω), typeof(b))))
        rtk = only(Base.return_types(Core.kwcall, (typeof(kw), typeof(gmg_solve), typeof(build), typeof(Ω), typeof(b))))
        @test isconcretetype(rt) && isconcretetype(rtk)
        u = gmg_solve(build, Ω, b; kw...)
        @test typeof(u) === rt === rtk
        @test norm(assemble(build(gridspace(Ω))) * parent(u) - b) <= 1e-9 * norm(b)
    end
    # an abstract element type is not asserted: `Vector{Integer}` solves as `Vector{Int}`
    Ω = first(meshes)
    @test gmg_solve(lap, Ω, Integer[1:npoints(Ω);]; kw...) == gmg_solve(lap, Ω, [1:npoints(Ω);]; kw...)
    @test gmg_solve(lap, Ω, Complex{Integer}[complex(i, 1) for i in 1:npoints(Ω)]; kw...) ==
          gmg_solve(lap, Ω, [complex(i, 1) for i in 1:npoints(Ω)]; kw...)
end

@testset "gmg: pure Neumann on plain spaces (#960)" begin
    # `inner₊(∇ₕ u, ∇ₕ v)` alone has the constant in its kernel on every level. The coarsest
    # matrix is bordered by the constant, so a compatible load `b = A x` converges to `x`
    # plus a constant. Before, its dense LU threw a `SingularException` on the 1D meshes,
    # or kept a pivot near `1e-16` and the cycle stalled.
    lap = V -> form(V, V, (u, v) -> inner₊(∇ₕ(u), ∇ₕ(v)))
    I2 = interval(0.0, 1.0) × interval(0.0, 1.0)
    for Ω in (mesh(domain(interval(0.0, 1.0)), 17, true), mesh(domain(I2), (17, 17), (true, true)),
        _mg_jitter_mesh(1, 33), _mg_jitter_mesh(2, 17))
        A = assemble(lap(gridspace(Ω)))
        x = randn(Xoshiro(3), size(A, 1))
        b = A * x
        u = parent(gmg_solve(lap, Ω, b; tol = 1e-11))
        @test norm(A * u - b) <= 1e-11 * norm(b)
        d = u - x
        @test maximum(d) - minimum(d) <= 1e-8 * norm(x)
    end
    # On one level `P \ b` is the coarse solve alone: the dense bordered LU, bit for bit
    # without AppleAccelerate, and the plain LU for a nonsingular form.
    for Ω in (_mg_jitter_mesh(2, 9), mesh(domain(I2), (9, 9), (true, true)))
        for (build, bordered) in ((lap, true), (_mg_spd, false))
            P = gmg_preconditioner(build, Ω; levels = 1)
            A = Matrix(assemble(build(gridspace(Ω))))
            n = size(A, 1)
            b = [sin(i) for i in 1:n]
            ref = bordered ? (LinearAlgebra.lu([A ones(n); ones(n)' 0.0]) \ [b; 0.0])[1:n] :
                  LinearAlgebra.lu(A) \ b
            @test P.coarse.bordered == bordered
            @test _mg_coarse_matches(P \ b, ref)
        end
    end
    # Float32 on a 3×3 mesh: a reaction `c = 1e-4` leaves row sums of `26 eps` and cond
    # 4.8e5, a nonsingular matrix that is not bordered and is solved by its plain LU;
    # `1e-4` was bordered under the old `64 eps` row tolerance and `P \ b` lost every
    # digit. Pure Neumann in Float32 is still bordered.
    B32 = domain(interval(0.0f0, 1.0f0) × interval(0.0f0, 1.0f0))
    Ω32 = mesh(B32, (3, 3), (true, true))
    for c in (1.0f-3, 1.0f-4, 0.0f0)
        build = V -> form(V, V, (u, v) -> c * innerₕ(u, v) + inner₊(∇ₕ(u), ∇ₕ(v)))
        P = gmg_preconditioner(build, Ω32; levels = 1)
        A = Matrix(assemble(build(gridspace(Ω32))))
        @test eltype(A) == Float32
        b = A * ones(Float32, 9)
        @test P.coarse.bordered == iszero(c)
        if iszero(c)
            @test _mg_coarse_matches(P \ b,
                (LinearAlgebra.lu([A ones(Float32, 9); ones(Float32, 9)' 0.0f0]) \ [b; 0.0f0])[1:9])
        else
            @test _mg_coarse_matches(P \ b, LinearAlgebra.lu(A) \ b)
            @test norm(P \ b - ones(Float32, 9)) <= 3.0f-2
        end
    end
end

@testset "gmg: complex vectors (#1216)" begin
    # A real P acts on the real and imaginary parts of a complex x apart, through every
    # cycle, out of place and in place; the real path still allocates nothing afterwards.
    Ω = _mg_jitter_mesh(2, 17)
    n = npoints(Ω)
    x = [complex(sin(i), cos(2i)) for i in 1:n]
    xr = real.(x)
    for cycle in (:V, :W, :FMG)
        P = gmg_preconditioner(_mg_spd, Ω; cycle = cycle)
        ref = complex.(P \ real.(x), P \ imag.(x))
        @test norm(imag.(ref)) > 0
        @test P \ x isa Vector{ComplexF64}
        @test P \ x == ref
        z = zeros(ComplexF64, n)
        @test ldiv!(z, P, x) === z && z == ref
        w = copy(x)
        @test ldiv!(P, w) === w && w == ref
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
        yr = zeros(n)
        @test alloc_test(ldiv!, yr, P, xr) == 0
        @test yr == P \ xr
    end
end

@testset "gmg: cycles and smoothers, complex" begin
    # A real cycle or smoother runs on the real and imaginary parts of both x and b apart:
    # from zero and from a complex start whose imaginary part is far from the real one's.
    Ω = _mg_jitter_mesh(2, 17)
    n = npoints(Ω)
    b = [complex(sin(i), cos(2i)) for i in 1:n]
    x0 = [complex(cos(3i), sin(i) / 2) for i in 1:n]
    by_parts(f!, x, b) = complex.(f!(real.(x), real.(b)), f!(imag.(x), imag.(b)))
    function check(f!, start, b)
        ref = by_parts(f!, start, b)
        x = copy(start)
        @test f!(x, b) === x
        @test ref != start
        # fmg! ignores the start, so a real b gives it a real result.
        eltype(b) <: Complex && @test norm(imag.(ref)) > 0
        @test x == ref
    end
    P = gmg_preconditioner(_mg_spd, Ω)
    a = _mg_spd(gridspace(Ω))
    runs = Any[(x, c) -> v_cycle!(x, P, c), (x, c) -> w_cycle!(x, P, c), (x, c) -> fmg!(x, P, c)]
    for s in (jacobi_smoother(a), chebyshev_smoother(a), red_black_gauss_seidel(a))
        push!(runs, (x, c) -> smooth!(s, x, c))
    end
    rb = red_black_gauss_seidel(a)
    push!(runs, (x, c) -> smooth!(rb, x, c; reverse = true))
    for f! in runs
        check(f!, zeros(ComplexF64, n), b)
        check(f!, x0, b)
        check(f!, x0, real.(b))   # a complex x and a real b
        check(f!, x0, ComplexF32.(b))
        @test_throws ArgumentError f!(zeros(n), b)
        # The real path still allocates nothing afterwards.
        xr, br = real.(x0), real.(b)
        @test alloc_ok(alloc_test(f!, xr, br))
    end
    # reverse is passed to both parts: a forward sweep differs from a reverse one.
    @test smooth!(rb, copy(x0), b) != smooth!(rb, copy(x0), b; reverse = true)
end

# The tag of the Dual hierarchy built in the testset below.
struct _MGTag end

@testset "gmg_solve: ForwardDiff (#1168)" begin
    # The oracle is ForwardDiff of the direct solve, exact; a difference quotient of the
    # iterative solve would carry its residual. Seed 1 gives a 9×9 mesh whose primal stalls.
    bld(c) = V -> form(V, V, (u, v) -> innerₕ(u, v) + c * inner₊(∇ₕ(u), ∇ₕ(v)))
    function bldk(c)
        return V -> begin
            κ = element(V, typeof(c))
            fill!(parent(κ), c)
            return form(V, V, (u, v) -> innerₕ(u, v) + inner₊(κ * ∇ₕ(u), ∇ₕ(v)))
        end
    end
    sq(u) = sum(abs2, parent(u))
    for (dims, unif) in (((17, 17), true), ((9, 9), false))
        Random.seed!(1234)
        Ω = mesh(domain(_mg_box(2)), dims, (unif, unif))
        W = gridspace(Ω)
        b0 = [1.0 + sin(i) for i in 1:npoints(Ω)]
        # An active load on a Float64 hierarchy: the solve is linear in b, so d/dq of
        # ‖u((1 + q) b)‖² at q = 0.4 is 2(1.4)‖u(b)‖².
        S = sum(abs2, pde_solve(assemble(bld(0.7)(W)), b0))
        d = ForwardDiff.derivative(q -> sq(gmg_solve(bld(0.7), Ω, (1 + q) .* b0; tol = 1e-10)), 0.4)
        @test isapprox(d, 2.8 * S; rtol = 1e-6)
        # An active coefficient, scalar or grid function: a Dual hierarchy, a Float64 load.
        for B in (bld, bldk)
            r = ForwardDiff.derivative(q -> sum(abs2, pde_solve(assemble(B(q)(W)), b0)), 0.7)
            dc = ForwardDiff.derivative(q -> sq(gmg_solve(B(q), Ω, b0; tol = 1e-10)), 0.7)
            @test isapprox(dc, r; rtol = 1e-6)
        end
        # Both active under one tag: the cycles run in Dual, the load is not split.
        r = ForwardDiff.derivative(q -> sum(abs2, pde_solve(assemble(bld(q)(W)), (1 + q) .* b0)), 0.7)
        dm = ForwardDiff.derivative(q -> sq(gmg_solve(bld(q), Ω, (1 + q) .* b0; tol = 1e-10)), 0.7)
        @test isapprox(dm, r; rtol = 1e-6)
    end

    # A Dual hierarchy and a Dual load of another tag, both nestings, a load of width 2
    # (#1227). The load's partials are solved apart on the hierarchy and recombined; taken
    # whole, the load did not fit the hierarchy's buffers (a MethodError in the smoother).
    Random.seed!(1234)
    let
        Ω = mesh(domain(_mg_box(2)), (9, 9), (false, false))
        W = gridspace(Ω)
        n = npoints(Ω)
        b0 = [1.0 + sin(i) for i in 1:n]
        Bp = [cos(i * j) for i in 1:n, j in 1:2]
        gm(c, p) = sq(gmg_solve(bld(c), Ω, b0 .+ Bp * p; tol = 1e-11))
        dr(c, p) = sum(abs2, pde_solve(assemble(bld(c)(W)), b0 .+ Bp * p))
        p0 = [0.1, 0.2]
        h1(g) = ForwardDiff.derivative(c -> sum(ForwardDiff.gradient(p -> g(c, p), p0)), 0.7)
        h2(g) = ForwardDiff.gradient(p -> ForwardDiff.derivative(c -> g(c, p), 0.7), p0)
        @test isapprox(h1(gm), h1(dr); rtol = 1e-6)
        @test isapprox(h2(gm), h2(dr); rtol = 1e-6)
        # The load depends on the coefficient too. When the coefficient is the inner
        # derivative, the load's outer tag is the hierarchy's, and its value still carries
        # the other tag, so it is split rather than taken whole.
        gc(c, p) = sq(gmg_solve(bld(c), Ω, c .* b0 .+ p .* Bp[:, 1]; tol = 1e-11))
        dc(c, p) = sum(abs2, pde_solve(assemble(bld(c)(W)), c .* b0 .+ p .* Bp[:, 1]))
        d(f, x) = ForwardDiff.derivative(f, x)
        k1(g) = d(c -> d(p -> g(c, p), 0.3), 0.7)
        k2(g) = d(p -> d(c -> g(c, p), 0.7), 0.3)
        @test isapprox(k1(gc), k1(dc); rtol = 1e-6)
        @test isapprox(k2(gc), k2(dc); rtol = 1e-6)
    end

    # A load nested against ForwardDiff's tag order is refused, on a hierarchy of either
    # tag and on a Float64 one (#1248). Which of two tags comes first depends on what the
    # process created earlier, so the order is read at run time.
    let
        Ta, Tb = ForwardDiff.Tag(sin, Float64), ForwardDiff.Tag(cos, Float64)
        Ta, Tb = typeof(Ta), typeof(Tb)
        ForwardDiff.:≺(Ta, Tb) || ((Ta, Tb) = (Tb, Ta))
        Random.seed!(1234)
        Ω = mesh(domain(_mg_box(2)), (9, 9), (false, false))
        n = npoints(Ω)
        D(O, N, k) = ForwardDiff.Dual{O}(ForwardDiff.Dual{N}(1.0 + sin(k), 1.0), ForwardDiff.Dual{N}(cos(k), 2.0))
        inverted = [D(Ta, Tb, k) for k in 1:n]
        for B in (bld(ForwardDiff.Dual{Ta}(0.7, 1.0)), bld(ForwardDiff.Dual{Tb}(0.7, 1.0)), bld(0.7))
            @test_throws ArgumentError gmg_solve(B, Ω, inverted; tol = 1e-11)
            err = thrown(() -> gmg_solve(B, Ω, inverted; tol = 1e-11))
            msg = err isa ArgumentError ? err.msg : ""
            @test occursin(string(Ta), msg) && occursin(string(Tb), msg)
        end
        # The same tags in ForwardDiff's order still solve.
        u = gmg_solve(bld(0.7), Ω, [D(Tb, Ta, k) for k in 1:n]; tol = 1e-11)
        @test all(isfinite, ForwardDiff.value.(ForwardDiff.value.(parent(u))))
    end

    # The Float64 loop allocates per solve, not per cycle: a tighter tol runs more cycles
    # for the same bytes. Both comparisons here hold from `-O1` up; at `-O0` a cycle can box
    # a few hundred bytes (288 B once, 2026-11-27), as `alloc_ok` allows.
    Ω = _mg_jitter_mesh(2, 17)
    P = gmg_preconditioner(_mg_spd, Ω)
    b = ones(npoints(Ω))
    loop(t) = alloc_test(Bramble._gmg_solve_loop, P, b, :V, t, 100)
    @test !OPTIMIZED || loop(1e-3) == loop(1e-11)
    # A Dual load on a hierarchy of its own Dual type runs one cycle loop, not the split's
    # value solve first: the solve allocates what that one loop does.
    Ωu = mesh(domain(_mg_box(2)), (17, 17), (true, true))
    PD = gmg_preconditioner(bld(ForwardDiff.Dual{_MGTag}(0.7, 1.0)), Ωu)
    # the coarsest level of a Dual hierarchy is factorised in Dual, unbordered
    @test PD.coarse isa Bramble._GMGCoarseLU{eltype(PD)} && !PD.coarse.bordered
    bD = ForwardDiff.Dual{_MGTag}.(b, b)
    whole() = @allocated Bramble._gmg_solve_loop(PD, bD, :V, 1e-10, 100)
    once() = @allocated Bramble._gmg_cycles_to_tol(PD, bD, :V, 1e-10, 100)
    whole(), once()
    @test !OPTIMIZED || whole() == once()
end

@testset "gmg_solve: complex load (#1217)" begin
    # The real and imaginary parts are iterated apart, each to tol against its own norm.
    # The oracle is the direct solve; an imaginary part 1e-6 of the real one, iterated to
    # one joint norm, would be off by about 1e-4 of its own.
    Ω = mesh(domain(_mg_box(2)), (17, 17), (true, true))
    g = range(0.0, 1.0; length = 17)
    Bramble.change_points!(Ω, (g .^ 1.25, g .^ 1.5))
    W = gridspace(Ω)
    bld(V) = form(V, V, (u, v) -> innerₕ(u, v) + inner₊(∇ₕ(u), ∇ₕ(v)))
    A = Matrix(assemble(bld(W)))
    n = ndofs(W)
    x = [complex(sin(i), cos(i)) for i in 1:n]
    xr = real.(x)
    loads = (x, complex.(xr, 1e-6 .* imag.(x)), complex.(xr), im .* xr, element(W, x))
    for cycle in (:V, :W, :FMG), c in loads

        u = gmg_solve(bld, Ω, c; tol = 1e-10, cycle)
        cd = c isa VectorElement ? parent(c) : c
        ref = A \ cd
        @test u isa VectorElement && eltype(u) == ComplexF64
        for f in (real, imag)
            @test norm(f.(parent(u)) - f.(ref)) <= 1e-8 * norm(f.(ref))
        end
    end
    # A Dual complex load: each part splits again into value and partial. The solve is
    # linear in the load, so d/dq of ‖u((1 + q) x)‖² at q = 0.4 is 2(1.4)‖u(x)‖².
    S = sum(abs2, A \ x)
    d = ForwardDiff.derivative(q -> sum(abs2, parent(gmg_solve(bld, Ω, (1 + q) .* x; tol = 1e-10))), 0.4)
    @test isapprox(d, 2.8 * S; rtol = 1e-6)
end

@testset "gmg: Dual vectors (#1413)" begin
    # A Dual vector on a real hierarchy, through `ldiv!` and `\`, every cycle and every
    # smoother: the value and each partial are run apart, so each equals the real run on that
    # part, and a cycle or a sweep acts on the pair (iterate, right-hand side) part by part.
    dual(v, p1, p2) = [ForwardDiff.Dual{_MGTag}(v[i], (p1[i], p2[i])) for i in eachindex(v)]
    parts(y) = (ForwardDiff.value.(y), ForwardDiff.partials.(y, 1), ForwardDiff.partials.(y, 2))
    DT = ForwardDiff.Dual{_MGTag, Float64, 2}
    for policy in (Bramble.CpuSerial(), Bramble.CpuThreaded())
        Ω = _mg_jitter_mesh(2, 17; bk = backend(; policy))
        n = npoints(Ω)
        Random.seed!(MG_SEED)
        v, p1, p2, b0, q1, q2 = (randn(n) for _ in 1:6)
        xD, bD = dual(v, p1, p2), dual(b0, q1, q2)
        for cycle in (:V, :W, :FMG)
            P = gmg_preconditioner(_mg_spd, Ω; cycle = cycle)
            ref = (P \ v, P \ p1, P \ p2)
            y = P \ xD
            @test y isa Vector{DT} && parts(y) == ref
            z = similar(xD)
            @test ldiv!(z, P, xD) === z && parts(z) == ref
            w = copy(xD)
            @test ldiv!(P, w) === w && parts(w) == ref
            @test_throws ArgumentError ldiv!(zeros(n), P, xD)
            # A Dual y takes the result of a real x: the real work vectors never hold y.
            zD = zeros(DT, n)
            @test ldiv!(zD, P, v) === zD && parts(zD) == (ref[1], zeros(n), zeros(n))
            policy isa Bramble.CpuSerial && (yr = zeros(n); @test alloc_test(ldiv!, yr, P, v) == 0 && yr == ref[1])
        end
        P = gmg_preconditioner(_mg_spd, Ω)
        @test isapprox(ForwardDiff.jacobian(x -> P \ x, v), _mg_dense_inverse(P); rtol = 1e-11)
        # fmg! ignores the iterate; v_cycle! and w_cycle! are affine in (x, b).
        zD = zeros(DT, n)
        @test parts(fmg!(zD, P, bD)) == (fmg!(zeros(n), P, b0), fmg!(zeros(n), P, q1), fmg!(zeros(n), P, q2))
        for cyc in (v_cycle!, w_cycle!)
            # right-hand side only
            @test parts(cyc(zeros(DT, n), P, bD)) ==
                  (cyc(zeros(n), P, b0), cyc(zeros(n), P, q1), cyc(zeros(n), P, q2))
            # iterate only
            @test parts(cyc(copy(xD), P, b0)) ==
                  (cyc(copy(v), P, b0), cyc(copy(p1), P, zeros(n)), cyc(copy(p2), P, zeros(n)))
            # both
            @test parts(cyc(copy(xD), P, bD)) ==
                  (cyc(copy(v), P, b0), cyc(copy(p1), P, q1), cyc(copy(p2), P, q2))
            xs = copy(xD)
            @test cyc(xs, P, bD) === xs
        end
        # A real iterate cannot hold the result of a Dual right-hand side.
        for f in (v_cycle!, w_cycle!, fmg!)
            @test_throws ArgumentError f(zeros(n), P, bD)
        end
        # A complex Dual is split into real and imaginary parts, then each part into value
        # and partials: the result is the real-Dual run on each part.
        xC, bC = complex.(xD, dual(p2, b0, v)), complex.(bD, dual(q1, v, q2))
        for f in (v_cycle!, w_cycle!, fmg!)
            ref = complex.(f(real.(xC), P, real.(bC)), f(imag.(xC), P, imag.(bC)))
            @test any(!iszero, ForwardDiff.partials.(imag.(ref), 1))
            @test f(copy(xC), P, bC) == ref
            @test_throws ArgumentError f(zeros(DT, n), P, bC)
        end
        @test P \ xC == complex.(P \ real.(xC), P \ imag.(xC))
        # Smoothers, on a non-uniform form with variable diffusion.
        a = _mg_smoother_form(2, (17, 13))
        m = ndofs(trial_space(a))
        v, p1, p2, b0, q1, q2 = (randn(m) for _ in 1:6)
        xD, bD = dual(v, p1, p2), dual(b0, q1, q2)
        op = matrix_free_operator(a; policy)
        for s in (jacobi_smoother(op; sweeps = 2), chebyshev_smoother(op; degree = 3), red_black_gauss_seidel(op))
            ref = (smooth!(s, copy(v), b0), smooth!(s, copy(p1), q1), smooth!(s, copy(p2), q2))
            @test parts(smooth!(s, copy(xD), bD)) == ref
            @test parts(smooth!(s, copy(xD), b0)) ==
                  (ref[1], smooth!(s, copy(p1), zeros(m)), smooth!(s, copy(p2), zeros(m)))
            @test parts(smooth!(s, zeros(DT, m), bD)) ==
                  (smooth!(s, zeros(m), b0), smooth!(s, zeros(m), q1), smooth!(s, zeros(m), q2))
            xs = copy(xD)
            @test smooth!(s, xs, bD) === xs
            @test_throws ArgumentError smooth!(s, zeros(m), bD)
            policy isa Bramble.CpuSerial && @test alloc_test(smooth!, s, copy(v), b0) == 0
        end
        s = red_black_gauss_seidel(op)
        @test parts(smooth!(s, copy(xD), bD; reverse = true)) ==
              (smooth!(s, copy(v), b0; reverse = true), smooth!(s, copy(p1), q1; reverse = true),
            smooth!(s, copy(p2), q2; reverse = true))
        # A complex Dual pair, swept forward and reversed, as the cycles above.
        xC, bC = complex.(xD, dual(p2, b0, v)), complex.(bD, dual(q1, v, q2))
        for rev in (false, true)
            ref = complex.(smooth!(s, real.(xC), real.(bC); reverse = rev),
                smooth!(s, imag.(xC), imag.(bC); reverse = rev))
            @test any(!iszero, ForwardDiff.partials.(imag.(ref), 1))
            @test smooth!(s, copy(xC), bC; reverse = rev) == ref
        end
    end
end

@testset "gmg: scratch of a run by parts (#1651)" begin
    # Each number of a Dual is run on its own, whatever its tags and nesting. `leaves` are
    # those numbers, one row each, and are compared themselves: `==` on Duals reads the value.
    D(tag, N, T = Float64) = ForwardDiff.Dual{tag, T, N}
    leaves(x) = (N = sizeof(eltype(x)) ÷ 8; reshape(collect(reinterpret(Float64, Vector(x))), N, :))
    fromleaves(::Type{X}, M) where {X} = collect(vec(reinterpret(X, vec(M))))
    Ω = _mg_jitter_mesh(2, 17)
    n = npoints(Ω)
    P = gmg_preconditioner(_mg_spd, Ω)
    s = red_black_gauss_seidel(_mg_spd(gridspace(Ω)))
    Random.seed!(MG_SEED)
    # 4 numbers are read an entry at a time, 12 and 16 in blocks. The first two share scratch.
    types = (D(:a, 3), D(:b, 1, D(:a, 1)), D(:a, 11), D(:b, 3, D(:a, 3)), Complex{D(:a, 5)})
    for _ in 1:2, X in types

        N = sizeof(X) ÷ 8
        Mx, Mb = randn(N, n), randn(N, n)
        x, b = fromleaves(X, Mx), fromleaves(X, Mb)
        rows(f, M...) = reduce(vcat, permutedims(f((m[k, :] for m in M)...)) for k in 1:N)
        solved = rows(v -> P \ v, Mb)
        @test leaves(ldiv!(similar(b), P, b)) == solved
        @test leaves(ldiv!(P, copy(b))) == solved
        @test leaves(ldiv!(view(similar(b, n + 2), 2:(n + 1)), P, view([b; b], (n + 1):2n))) == solved
        for f! in ((x, b) -> v_cycle!(x, P, b), (x, b) -> smooth!(s, x, b))
            @test leaves(f!(copy(x), b)) == rows(f!, Mx, Mb)
            # A real right-hand side is the value of the pair's.
            M0 = zeros(N, n)
            M0[1, :] = Mb[1, :]
            @test leaves(f!(copy(x), Mb[1, :])) == rows(f!, Mx, M0)
        end
    end
    # Scratch is kept by the numbers of a type and not by its tag.
    for X in (tag -> D(tag, 11), tag -> D(tag, 3, D(:a, 3)), tag -> Complex{D(tag, 5)})
        run!(tag) = (x = fill(one(X(tag)), n); smooth!(s, x, copy(x)); ldiv!(P, v_cycle!(x, P, copy(x))))
        run!(:t0)
        kept = (length(P.parts), length(s.parts), Base.summarysize((P.parts, s.parts)))
        foreach(i -> run!(Symbol(:t, i)), 1:3)
        @test (length(P.parts), length(s.parts), Base.summarysize((P.parts, s.parts))) == kept
    end
end

@testset "gmg: threaded cycles agree" begin
    policies = (Parallel(),)
    for policy in policies, (D, n) in filter(c -> c[1] in TEST_DIMS, ((2, 33), (3, 9)))

        Ωs = _mg_jitter_mesh(D, n)
        Ωt = _mg_jitter_mesh(D, n; bk = backend(; policy))
        @test points(Ωt) == points(Ωs)
        b = randn(npoints(Ωs))
        for cyc in (:V, :W, :FMG)
            Ps = gmg_preconditioner(_mg_spd, Ωs; cycle = cyc)
            Pt = gmg_preconditioner(_mg_spd, Ωt; cycle = cyc)
            @test all(op -> op.policy == policy, Pt.ops)
            ys = Ps \ b
            yt = similar(ys)
            @test all(1:20) do _
                ldiv!(yt, Pt, b)
                return isapprox(yt, ys; rtol = 1e-12, atol = 1e-14)
            end
        end
        @test isapprox(parent(gmg_solve(_mg_spd, Ωt, b)), parent(gmg_solve(_mg_spd, Ωs, b)); rtol = 1e-10)
    end
end

end # module SolversMultigridTests
