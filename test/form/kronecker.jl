module TestFormKronecker

using Test
using Bramble
using Bramble: is_separable, kronecker_operator, KroneckerLinearOperator
using Bramble: D₊ₓ, D₋ₓ, D₋ᵧ, Mₓ, jumpₓ, restrict_to
using LinearAlgebra: I, Diagonal, issymmetric, kron, mul!
using SparseArrays: SparseMatrixCSC, sparse, spdiagm, nnz, findnz, dropzeros
using Random
using LinearSolve: LinearProblem, solve, KrylovJL_CG
using DifferentiationInterface: AutoForwardDiff
import DifferentiationInterface as DI
using ForwardDiff
using Polyester
using ..TestUtils: WITH_3D_TESTS, _graded_mesh, kron_stale

# `is_separable`/`kronecker_operator`: a bilinear form whose
# resolved AST is a sum of `innerₕ(u, v)`/`inner₊(∇ₕ(u), ∇ₕ(v))`-shaped terms over a
# `ScalarGridSpace` on a `MeshnD` factors as a sum of Kronecker products of 1D matrices,
# `H_D ⊗ ... ⊗ A_d ⊗ ... ⊗ H_1`. `KroneckerLinearOperator` applies that sum by sum
# factorisation instead of assembling the full matrix; every check here compares it against
# the explicit `assemble(a)` it is meant to agree with.

const KRON_SEED = 20260919

# Inside a function so `@allocated` measures `mul!` alone, not global-scope boxing.
_kron_alloc_with_scratch(y, K, x, s) = @allocated mul!(y, K, x; scratch = s)
_kron_alloc5_with_scratch(y, K, x, α, β, s) = @allocated mul!(y, K, x, α, β; scratch = s)
_kron_alloc_no_scratch(y, K, x) = @allocated mul!(y, K, x)

_kron_alloc5_no_scratch(y, K, x, α, β) = @allocated mul!(y, K, x, α, β)

# A user's call site, for `code_typed`: it must invoke `kronecker_operator`, not inline it.
_kron_call!(y, a, x) = (mul!(y, kronecker_operator(a), x); nothing)

# The method instances `ci` invokes, as strings.
_kron_invokes(ci) = [string(s.args[1]) for s in ci.code if s isa Expr && s.head === :invoke]

@testset "Kronecker" begin
    @testset "is_separable" begin
        for (npts2, npts3) in ((true, true), (false, false))
            Random.seed!(KRON_SEED)
            Ω2 = mesh(domain(interval(0.0, 1.0) × interval(0.0, 1.0)), (9, 7), npts2)
            W2 = gridspace(Ω2)

            spaces = Any[(W2, "2D")]  # Any: each space is its own type
            if WITH_3D_TESTS
                Random.seed!(KRON_SEED)
                Ω3 = mesh(
                    domain(interval(0.0, 1.0) × interval(0.0, 1.0) × interval(0.0, 1.0)),
                    (6, 5, 4), npts3
                )
                push!(spaces, (gridspace(Ω3), "3D"))
            end

            for (Wₕ, tag) in spaces
                unif_tag = npts2 === true ? "uniform" : "non-uniform"
                @testset "$tag, $unif_tag" begin
                    @test is_separable(form(Wₕ, Wₕ, (u, v) -> innerₕ(u, v)))
                    @test is_separable(form(Wₕ, Wₕ, (u, v) -> inner₊(∇ₕ(u), ∇ₕ(v))))
                    @test is_separable(
                        form(
                        Wₕ, Wₕ,
                        (u, v) -> innerₕ(u, v) + 2.5 * inner₊(∇ₕ(u), ∇ₕ(v))
                    )
                    )
                end
            end
        end

        # A grid-function coefficient varying along both axes has no tensor structure: not
        # separable. One varying along a single axis is (see "Kronecker: projected forms").
        Random.seed!(KRON_SEED)
        Ω2 = mesh(domain(interval(0.0, 1.0) × interval(0.0, 1.0)), (9, 7), false)
        W2 = gridspace(Ω2)
        fₕ = Rₕ(W2, x -> 1.0 + x[1] * x[2])
        @test !is_separable(form(W2, W2, (u, v) -> innerₕ(fₕ * u, v)))
        # Two meshes with the same shape are still two meshes: the factors are built on one.
        W2b = gridspace(mesh(domain(interval(0.0, 1.0) × interval(0.0, 1.0)), (9, 7), false))
        @test !is_separable(form(W2, W2b, (u, v) -> innerₕ(u, v)))

        # A 1D mesh has nothing to factor.
        Ω1 = mesh(domain(interval(0.0, 1.0)), 9, false)
        W1 = gridspace(Ω1)
        @test !is_separable(form(W1, W1, (u, v) -> innerₕ(u, v) + inner₊(∇ₕ(u), ∇ₕ(v))))
    end

    # mul! agrees with assemble, 2D (31x17) and 3D (9x8x7).
    @testset "mul!: matches assemble, 2D and 3D" begin
        Random.seed!(KRON_SEED)
        Ω2 = mesh(domain(interval(0.0, 1.0) × interval(0.0, 1.0)), (31, 17), (false, false))
        W2 = gridspace(Ω2)

        spaces = Any[W2]  # Any: each space is its own type
        if WITH_3D_TESTS
            Random.seed!(KRON_SEED + 1)
            Ω3 = mesh(
                domain(interval(0.0, 1.0) × interval(0.0, 1.0) × interval(0.0, 1.0)),
                (9, 8, 7), (false, false, false)
            )
            push!(spaces, gridspace(Ω3))
        end

        for Wₕ in spaces
            a = form(Wₕ, Wₕ, (u, v) -> innerₕ(u, v) + 2.5 * inner₊(∇ₕ(u), ∇ₕ(v)))
            A = assemble(a)
            K = kronecker_operator(a)

            n = ndofs(Wₕ)
            @test size(K) == (n, n)
            @test eltype(K) == eltype(A)

            x = rand(n)
            y = similar(x)
            mul!(y, K, x)
            yref = A * x
            @test isapprox(y, yref; rtol = 1e-12, atol = 1e-12)

            # `Base.:*` and `LinearAlgebra.issymmetric` follow the same contract.
            @test isapprox(K * x, yref; rtol = 1e-12, atol = 1e-12)
            @test issymmetric(K)
            @test issymmetric(Matrix(A))

            # `SparseMatrixCSC(K)`: an explicit `kron` of the factors.
            @test SparseMatrixCSC(K) ≈ A

            # Caller-owned scratch (`K` holds no buffers); the warm bytes are measured
            # per policy further down.
            s = (zeros(n), zeros(n))
            mul!(y, K, x; scratch = s)
            @test isapprox(y, yref; rtol = 1e-12, atol = 1e-12)

            # One shared `K`, many threads: no shared state, so no race.
            xs = [rand(n) for _ in 1:32]
            ys = [zeros(n) for _ in 1:32]
            Threads.@threads for i in 1:32
                for _ in 1:10
                    mul!(ys[i], K, xs[i])
                end
            end
            @test all(isapprox(ys[i], A * xs[i]; rtol = 1e-12, atol = 1e-12) for i in 1:32)

            # ForwardDiff Duals flow through the promoted scratch.
            x0, v = rand(n), rand(n)
            dK = DI.derivative(t -> K * (x0 .+ t .* v), AutoForwardDiff(), 0.0)
            @test isapprox(dK, A * v; rtol = 1e-12, atol = 1e-12)

            # Five-argument `mul!`: `y = α * K * x + β * y`, Int/Bool/Float α and β.
            M = Matrix(A)
            for (α, β) in ((1, 0), (2.0, 0.0), (-1, 1), (0.5, -3.0), (0, 2.0), (true, false))
                y0 = rand(n)
                y5 = copy(y0)
                mul!(y5, K, x, α, β)
                @test isapprox(y5, α * M * x + β * y0; rtol = 1e-12, atol = 1e-12)
            end

            # `β = 0` overwrites `y`: a NaN already there must not survive.
            ynan = fill(NaN, n)
            mul!(ynan, K, x, 1.0, 0.0)
            @test isapprox(ynan, yref; rtol = 1e-12, atol = 1e-12)
            ynan = fill(NaN, n)
            mul!(ynan, K, x, 2, false)
            @test isapprox(ynan, 2 * yref; rtol = 1e-12, atol = 1e-12)

            # `semidiscretize_rhs`'s pattern: `copyto!(du, F); mul!(du, K, u, -1, 1)`.
            F = rand(n)
            du = similar(F)
            copyto!(du, F)
            mul!(du, K, x, -1, 1)
            @test isapprox(du, F - A * x; rtol = 1e-12, atol = 1e-12)

            # Zero allocations for the five-argument form with caller-owned scratch.
            _kron_alloc5_with_scratch(du, K, x, -1, 1, s)
            @test _kron_alloc5_with_scratch(du, K, x, -1, 1, s) == 0
            _kron_alloc5_with_scratch(du, K, x, 0.5, 0.0, s)
            @test _kron_alloc5_with_scratch(du, K, x, 0.5, 0.0, s) == 0

            # A `Ref` coefficient stays live through `mul!`.
            c = Ref(2.5)
            aref = form(Wₕ, Wₕ, (u, v) -> innerₕ(u, v) + c * inner₊(∇ₕ(u), ∇ₕ(v)))
            Kref = kronecker_operator(aref)
            c[] = -0.75
            @test isapprox(Kref * x, assemble(aref) * x; rtol = 1e-12, atol = 1e-12)
        end
    end

    # Fused mul! with an axis-1 factor that is not tridiagonal.
    @testset "fused mul!: non-tridiagonal axis 1" begin
        # `kronecker_operator` stores the axis-1 difference factor in tridiagonal form
        # (`_KronTridiag`). A hand-built CSC line takes the row-gather path on the line
        # itself: put one in place of each sweep, on the same factors, and compare.
        Random.seed!(KRON_SEED + 4)
        Ωₕ = mesh(domain(interval(0.0, 1.0) × interval(0.0, 1.0)), (13, 9), (false, false))
        Wₕ = gridspace(Ωₕ)
        a = form(Wₕ, Wₕ, (u, v) -> innerₕ(u, v) + inner₊(∇ₕ(u), ∇ₕ(v)))
        K = kronecker_operator(a)
        @test any(t -> t.line isa Bramble._KronTridiag, K.terms)
        terms = map(K.terms) do t
            line = t.line isa Bramble._KronTridiag ? t.factors[1] : t.line
            Bramble.KroneckerTerm{
                typeof(t.scales), typeof(t.factors), typeof(line), typeof(t.rows)
            }(t.scales, t.factors, line, t.rows, t.symmetric)
        end
        Kcsc = KroneckerLinearOperator{eltype(K), 2, typeof(terms)}(terms, K.dims, K.n)
        x = rand(size(K, 1))
        @test isapprox(Kcsc * x, K * x; rtol = 1e-12, atol = 1e-12)
        @test isapprox(Kcsc * x, assemble(a) * x; rtol = 1e-12, atol = 1e-12)
    end

    # `getindex` reads the Kronecker structure entry by entry, without `mul!` or `kron`.
    @testset "getindex and complex α match assemble" begin
        Random.seed!(KRON_SEED + 5)
        Ωₕ = mesh(domain(interval(0.0, 1.0) × interval(0.0, 1.0)), (7, 5), (false, false))
        Wₕ = gridspace(Ωₕ)
        a = form(Wₕ, Wₕ, (u, v) -> innerₕ(u, v) + 2.5 * inner₊(∇ₕ(u), ∇ₕ(v)))
        A = assemble(a)
        K = kronecker_operator(a)
        n = ndofs(Wₕ)
        @test all(
            isapprox(K[i, j], A[i, j]; rtol = 1e-12, atol = 1e-12) for i in 1:n, j in 1:n
        )
        @test count(i -> !iszero(K[i, i + 1]), 1:(n - 1)) > 0  # off-diagonals reached
        @test_throws BoundsError K[n + 1, 1]

        # A complex `α` keeps `α * c_t` complex (`_kron_scalar`'s generic method) rather
        # than converting it to the operator's `Float64`.
        x = rand(n)
        α = 0.5 + 2.0im
        y0 = rand(ComplexF64, n)
        y = copy(y0)
        mul!(y, K, x, α, 1)
        @test isapprox(y, α * (A * x) + y0; rtol = 1e-12, atol = 1e-12)

        @test_throws "cannot multiply a vector of length $(n + 1)" mul!(
            zeros(n), K, rand(n + 1)
        )
        @test_throws DimensionMismatch mul!(zeros(n + 1), K, rand(n), 1.0, 0.0)
    end

    @testset "kronecker_operator refuses non-factors" begin
        Random.seed!(KRON_SEED + 6)
        Ω2 = mesh(domain(interval(0.0, 1.0) × interval(0.0, 1.0)), (7, 5), (false, false))
        W2 = gridspace(Ω2)
        Ω2b = mesh(domain(interval(0.0, 1.0) × interval(0.0, 1.0)), (7, 5), (false, false))
        W2b = gridspace(Ω2b)
        Ω1 = mesh(domain(interval(0.0, 1.0)), 9, false)
        W1 = gridspace(Ω1)
        fₕ = Rₕ(W2, x -> 1.0 + x[1] * x[2])

        @test_throws "got a 1D form" kronecker_operator(
            form(W1, W1, (u, v) -> innerₕ(u, v) + inner₊(∇ₕ(u), ∇ₕ(v)))
        )
        # Two meshes with the same shape are still two meshes.
        @test_throws "sharing one mesh" kronecker_operator(form(W2, W2b, (u, v) -> innerₕ(u, v)))
        # The error names the node with no projection.
        @test_throws ArgumentError kronecker_operator(form(W2, W2, (u, v) -> innerₕ(fₕ * u, v)))
        @test_throws "the node GridFunctionScale" kronecker_operator(
            form(W2, W2, (u, v) -> innerₕ(fₕ * u, v))
        )
        @test_throws "the node RegionRestriction(:boundary)" kronecker_operator(
            form(W2, W2, (u, v) -> innerₕ(D₋ₓ(restrict_to(:boundary, u)), v) + innerₕ(u, v))
        )
    end

    # Hand-built terms reach what `kronecker_operator` never builds from a valid form: a
    # one-point axis 1 with a finite difference factor (a collapsed axis has zero spacing,
    # so the factor it assembles is `NaN`), a plain-vector mass diagonal, and a term with
    # two non-diagonal factors on one-point-wide axes.
    @testset "fused mul!: hand-built factors" begin
        Random.seed!(KRON_SEED + 7)
        Ωc = mesh(domain(interval(0.5, 0.5) × interval(0.0, 1.0)), (1, 9), (true, false))
        Wc = gridspace(Ωc)
        am = form(Wc, Wc, (u, v) -> innerₕ(u, v))
        Km = kronecker_operator(am)
        @test Km.dims == (1, 9)
        x = rand(9)
        @test isapprox(Km * x, assemble(am) * x; rtol = 1e-12, atol = 1e-12)

        # Axis 1 holds one point: the tridiagonal line has no neighbours.
        hy = collect(Km.terms[1].factors[2].diag)
        S1 = sparse([3.0;;])
        Dy = Diagonal(hy)
        term = Bramble._kron_term((), (S1, Dy))
        @test term.line isa Bramble._KronTridiag
        K1 = KroneckerLinearOperator{Float64, 2, Tuple{typeof(term)}}((term,), (1, 9), 9)
        @test isapprox(K1 * x, 3.0 .* hy .* x; rtol = 1e-12, atol = 1e-12)

        # Two sparse factors on axes 2 and 3 over a two-point axis 1, and a one-point axis 1
        # under two sparse factors with a tridiagonal axis-1 sweep.
        S2 = sparse([2.0 -1.0; -1.0 2.0])
        f3 = (Diagonal([1.0, 2.0]), S2, S2)
        t3 = Bramble._kron_term((), f3)
        K3 = KroneckerLinearOperator{Float64, 3, Tuple{typeof(t3)}}((t3,), (2, 2, 2), 8)
        x8 = rand(8)
        @test isapprox(K3 * x8, kron(S2, S2, sparse(f3[1])) * x8; rtol = 1e-12, atol = 1e-12)
        f1 = (S1, S2, S2)
        t1 = Bramble._kron_term((Ref(-2.0),), f1)
        @test t1.line isa Bramble._KronTridiag
        K1b = KroneckerLinearOperator{Float64, 3, Tuple{typeof(t1)}}((t1,), (1, 2, 2), 4)
        x4 = rand(4)
        @test isapprox(K1b * x4, -2.0 * (kron(S2, S2, S1) * x4); rtol = 1e-12, atol = 1e-12)
    end

    # The line kernels index under `@inbounds`, so sizes are checked at construction: a
    # non-square factor is refused by `_kron_term`, a factor that does not match the grid
    # (or `n != prod(dims)`) by the operator constructor, with or without a policy.
    @testset "Kronecker: size checks" begin
        I3 = sparse([2.0 -1 0; -1 2 -1; 0 -1 2])
        rect = sparse([1.0 0 0 0; 0 1 0 0; 0 0 0 1])
        @test_throws ArgumentError Bramble._kron_term((), (I3, rect))
        @test_throws "axis-2 factor is 3 × 4" Bramble._kron_term((), (I3, rect))
        t = Bramble._kron_term((), (I3, Diagonal([1.0, 2.0, 3.0])))
        T = Tuple{typeof(t)}
        @test_throws DimensionMismatch KroneckerLinearOperator{Float64, 2, T}((t,), (3, 4), 12)
        @test_throws "axis-1 factor is 3 × 3" KroneckerLinearOperator{Float64, 2, T}(
            (t,), (4, 3), 12)
        @test_throws DimensionMismatch KroneckerLinearOperator{Float64, 2, T}((t,), (3, 3), 10)
        @test_throws DimensionMismatch KroneckerLinearOperator{
            Float64, 2, T, Bramble.CpuThreaded}((t,), (3, 4), 12, Bramble.CpuThreaded())
        @test_throws DimensionMismatch KroneckerLinearOperator{Float64, 3, T}(
            (t,), (3, 3, 1), 9)
        @test KroneckerLinearOperator{Float64, 2, T}((t,), (3, 3), 9) * ones(9) ≈
              kron(Diagonal([1.0, 2.0, 3.0]), I3) * ones(9)
    end

    # An empty axis 1 under a symmetric (so tridiagonal-stored) 0 × 0 factor: every line has
    # `m = 0` points and must write nothing. `x` and `y` are empty views into padded
    # buffers, so a kernel writing or reading past them (under `@inbounds`) changes the
    # padding instead of going unnoticed.
    @testset "Kronecker: empty axis 1" begin
        for f2 in (Diagonal([1.0, 2.0]), sparse([1.0 2; 3 4]))
            t = Bramble._kron_term((), (sparse(zeros(0, 0)), f2))
            @test t.line isa Bramble._KronTridiag
            K = KroneckerLinearOperator{Float64, 2, Tuple{typeof(t)}}((t,), (0, 2), 0)
            xb = fill(NaN, 3)
            yb = fill(7.0, 3)
            y = view(yb, 2:1)
            @test isempty(mul!(y, K, view(xb, 2:1)))
            @test isempty(mul!(y, K, view(xb, 2:1), 2.0, 1.0))
            @test yb == fill(7.0, 3)
            @test size(K * Float64[]) == (0,)
        end
    end

    # `_kron_term` stores a non-symmetric factor's rows as the CSC of its transpose, so the
    # line kernels gather rows without assuming symmetry, and a term may carry any number of
    # non-diagonal factors. Oracle: an explicit `kron` of the same factors, last axis
    # leftmost. Every axis-1 kernel (diagonal, tridiagonal sweep, band pass, row gather)
    # meets one and two neighbour axes; serial and threaded agree bit for bit, and serial
    # allocates 0 B.
    @testset "Kronecker: general factors" begin
        rng = Random.MersenneTwister(KRON_SEED + 9)
        band(m, lo, hi) = spdiagm((k => randn(rng, m - abs(k)) for k in (-lo):hi)...)
        symtri(m) = (B = band(m, 1, 0); B + B')
        dg(m) = Diagonal(rand(rng, m) .+ 0.5)
        coeff(s) = prod(c -> c isa Ref ? c[] : c, s; init = 1.0)
        oracle(specs) = sum(coeff(s) * kron(map(sparse, reverse(f))...) for (s, f) in specs)
        cases = Any[  # Any: each case's factor tuple is its own type
            (6, 5) => ((((), (band(6, 1, 1), band(5, 2, 1))), ((), (dg(6), band(5, 0, 2))),
                ((), (band(6, 0, 1), dg(5))))),
            (6, 5) => ((((2.0,), (symtri(6), band(5, 1, 0))),)),
            (5, 4, 6) => ((((), (dg(5), band(4, 1, 1), band(6, 1, 2))),)),
            (5, 4, 6) => ((((), (symtri(5), band(4, 1, 0), band(6, 0, 1))),)),
            (5, 4, 6) => ((((Ref(0.5),), (band(5, 2, 0), band(4, 1, 1), Matrix(band(6, 1, 1)))),
                ((), (dg(5), dg(4), dg(6))))),
            (5, 4, 6) => ((((), (symtri(5), symtri(4), dg(6))),)),
            (6, 5) => ((((), (band(6, 3, 1), band(5, 1, 1))),)),
            (5, 4, 6) => ((((), (band(5, 3, 0), band(4, 1, 1), band(6, 0, 1))),))
        ]
        for (dims, specs) in cases
            terms = map(sp -> Bramble._kron_term(sp[1], sp[2]), specs)
            A = oracle(specs)
            N = prod(dims)
            D = length(dims)
            Ks, Kt = (KroneckerLinearOperator{Float64, D, typeof(terms), typeof(P)}(
                          terms, dims, N, P) for P in (Bramble.CpuSerial(), Bramble.CpuThreaded()))
            x = randn(rng, N)
            y0 = randn(rng, N)
            y = mul!(fill(NaN, N), Ks, x)
            @test isapprox(y, A * x; rtol = 1e-12, atol = 1e-12)
            y5 = mul!(copy(y0), Ks, x, 0.5, -3.0)
            @test isapprox(y5, 0.5 * (A * x) - 3.0 * y0; rtol = 1e-12, atol = 1e-12)
            @test mul!(fill(NaN, N), Kt, x) == y
            @test mul!(copy(y0), Kt, x, 0.5, -3.0) == y5
            @test issymmetric(Ks) == issymmetric(Matrix(A))
            _kron_alloc_no_scratch(y, Ks, x)
            _kron_alloc5_no_scratch(y5, Ks, x, 0.5, -3.0)
            @test _kron_alloc_no_scratch(y, Ks, x) == 0
            @test _kron_alloc5_no_scratch(y5, Ks, x, 0.5, -3.0) == 0
            for (t, (_, f)) in zip(terms, specs), d in 1:D

                f[d] isa Diagonal && continue
                R = sparse(f[d])
                @test sparse(t.rows[d]) == (issymmetric(R) ? R : sparse(transpose(R)))
                @test !(issymmetric(R) && f[d] isa SparseMatrixCSC) || t.rows[d] === f[d]
            end
        end
    end

    # `is_separable` and `kronecker_operator` go through `_kron_project` (#427): every
    # family below factors on graded meshes, and `SparseMatrixCSC(K)` is `assemble(a)`,
    # stored pattern included. A coefficient varying along one axis is a factor too.
    @testset "Kronecker: projected forms" begin
        for n in ((9, 7), (WITH_3D_TESTS ? ((6, 5, 7),) : ())...)
            Wₕ = gridspace(_graded_mesh(n))
            fx = Rₕ(Wₕ, x -> 1 + x[1])
            fy = Rₕ(Wₕ, x -> 2 + x[2]^2)
            fams = [
                (u, v) -> innerₕ(D₊ₓ(u), D₊ₓ(v)),
                (u, v) -> innerₕ(Mₓ(u), Mₓ(v)),
                (u, v) -> innerₕ(jumpₓ(u), jumpₓ(v)),
                (u, v) -> innerₕ(D₋ₓ(Mₓ(u)), D₋ₓ(Mₓ(v))),
                (u, v) -> innerₕ(D₋ₓ(D₋ᵧ(u)), v),
                (u, v) -> innerₕ(D₋ₓ(u), D₋ᵧ(v)),
                (u, v) -> innerₕ(D₋ₓ(u), v) + innerₕ(u, v),
                (u, v) -> innerₕ(fx * (fy * u), v) + 0.5 * inner₊(∇ₕ(u), ∇ₕ(v)),
                (u, v) -> innerₕ(restrict_to(:interior, u), v),
                (u, v) -> inner_Γ(u, v; markers = (:xmin,)) + innerₕ(u, v)
            ]
            x = rand(MersenneTwister(KRON_SEED), ndofs(Wₕ))
            for (i, f) in enumerate(fams)
                a = form(Wₕ, Wₕ, f)
                A = assemble(a)
                @test is_separable(a)
                K = @test_logs min_level = Base.CoreLogging.Error kronecker_operator(a)
                B = SparseMatrixCSC(K)
                @test findnz(B)[1:2] == findnz(A)[1:2]
                @test maximum(abs, B - A) <= 1e-13 * maximum(abs, A)
                @test isapprox(K * x, A * x; rtol = 1e-12)
            end
        end
    end

    # Today's forms build the operator they always did: the mass factor is the axis's lazy
    # weights in a `Diagonal`, shared by every term; the stiffness factor is its own rows;
    # axis 1's line is the tridiagonal sweep. Diagonal factors that are not the mass (an
    # `:interior` restriction, a coefficient) become a `Diagonal` too.
    @testset "Kronecker: today's factor types" begin
        Wₕ = gridspace(_graded_mesh((9, 7)))
        K = kronecker_operator(form(Wₕ, Wₕ, (u, v) -> innerₕ(u, v) + inner₊(∇ₕ(u), ∇ₕ(v))))
        @test length(K.terms) == 3
        mass(t, d) = t.factors[d] isa Diagonal{Float64, <:Bramble.SeparableWeights{1}}
        @test all(d -> mass(K.terms[1], d), 1:2)
        @test K.terms[2].factors[1] isa SparseMatrixCSC && mass(K.terms[2], 2)
        @test mass(K.terms[3], 1) && K.terms[3].factors[2] isa SparseMatrixCSC
        @test all(t -> t.rows === t.factors, K.terms)
        @test K.terms[2].line isa Bramble._KronTridiag
        @test K.terms[1].factors[2] === K.terms[2].factors[2]
        @test K.terms[1].factors[1] === K.terms[3].factors[1]

        Ki = kronecker_operator(form(Wₕ, Wₕ, (u, v) -> innerₕ(restrict_to(:interior, u), v)))
        @test all(F -> F isa Diagonal{Float64, Vector{Float64}}, only(Ki.terms).factors)
    end

    # An axis-1 factor whose stored entries lie within two places of the diagonal, symmetric
    # or not, gets a `_KronTridiag` line holding five bands, and the kernel runs it as a band
    # pass (#871); a wider one keeps empty bands, and the kernel gathers the factor's rows.
    # The line's type never depends on its values. Oracle: the same terms with the axis-1
    # rows in place of the line, which the gather applies: the band pass sums each row's
    # stored entries the gather's way and skips the others, so the two agree bit for bit,
    # an `Inf` or `NaN` in `x` included.
    @testset "Kronecker: banded axis-1 line (#871)" begin
        gathered(K) = map(K.terms) do t
            t.line isa Bramble._KronTridiag ? Bramble._kron_with_line(t, t.rows[1]) : t
        end
        function gather_op(K)
            terms = gathered(K)
            return KroneckerLinearOperator{eltype(K), 2, typeof(terms)}(terms, K.dims, K.n)
        end
        # `x` with an `Inf`, a `-Inf` and a `NaN`: the band pass must leave every row that
        # does not store their columns finite, as the gather and the assembled matrix do.
        function nonfinite(x)
            xi = copy(x)
            xi[3], xi[end ÷ 2], xi[end - 4] = Inf, -Inf, NaN
            return xi
        end
        forms = ((u, v) -> innerₕ(D₋ₓ(u), v),
            (u, v) -> innerₕ(D₋ₓ(u), D₊ₓ(v)),
            (u, v) -> innerₕ(D₋ₓ(Mₓ(u)), D₋ₓ(Mₓ(v))),
            (u, v) -> inner₊(∇ₕ(u), ∇ₕ(v)) + innerₕ(D₋ₓ(u), v))
        for P in (Bramble.CpuSerial(), Bramble.CpuThreaded(), Bramble.CpuPolyester())
            Wₕ = gridspace(_graded_mesh((9, 7); backend = backend(; policy = P)))
            x = rand(MersenneTwister(KRON_SEED + 11), ndofs(Wₕ))
            for f in forms
                a = form(Wₕ, Wₕ, f)
                K = kronecker_operator(a)
                @test Bramble._kron_count_gathers(K.terms) == 0
                @test Bramble._kron_count_bands(K.terms) == 1
                t = only(filter(t -> t.line isa Bramble._KronTridiag && !isempty(t.line.band[3]),
                    K.terms))
                @test isempty(t.line.dg) && isempty(t.line.sub)
                F = t.factors[1]
                @test all(
                    k -> t.line.band[k] == [checkbounds(Bool, F, i, i + k - 3) ?
                          F[i, i + k - 3] : 0.0 for i in 1:size(F, 1)], 1:5)
                stored = Set(zip(findnz(sparse(F))[1:2]...))
                @test all(Bramble._kron_stores(t.line.mask[i], k) == ((i, i + k - 3) in stored)
                for i in 1:size(F, 1), k in 1:5)
                y = mul!(fill(NaN, ndofs(Wₕ)), K, x)
                A = assemble(a)
                @test isapprox(y, A * x; rtol = 1e-12, atol = 1e-12)
                Kg = gather_op(K)
                @test y == Kg * x
                xi = nonfinite(x)
                yi = mul!(fill(NaN, ndofs(Wₕ)), K, xi)
                @test isequal(yi, Kg * xi)
                @test isfinite.(yi) == isfinite.(A * xi)
                # Polyester's tasks rebuild the band line around plain arrays: 0 B warm.
                _kron_alloc_no_scratch(y, K, x)
                P isa Bramble.CpuThreaded || @test _kron_alloc_no_scratch(y, K, x) == 0
            end
            # D₋ₓ three times reads three points back: no bands, the row gather.
            a = form(Wₕ, Wₕ, (u, v) -> innerₕ(D₋ₓ(D₋ₓ(D₋ₓ(u))), v))
            K = kronecker_operator(a)
            t = only(K.terms)
            @test t.line isa Bramble._KronTridiag
            @test isempty(t.line.dg) && isempty(t.line.band[3])
            @test Bramble._kron_count_gathers(K.terms) == 1
            y = mul!(fill(NaN, ndofs(Wₕ)), K, x)
            @test isapprox(y, assemble(a) * x; rtol = 1e-12, atol = 1e-12)
        end
        # A uniform 5 × 4 mesh whose axis-1 `D₋ₓ` line runs banded: an `Inf` in `x`
        # reaches only the rows that store its column.
        Wp = gridspace(mesh(domain(interval(0.0, 1.0) × interval(0.0, 1.0)), (5, 4), (true, true)))
        a = form(Wp, Wp, (u, v) -> innerₕ(D₋ₓ(u), v))
        K = kronecker_operator(a)
        @test Bramble._kron_count_bands(K.terms) == 1
        xi = rand(MersenneTwister(KRON_SEED + 12), ndofs(Wp))
        xi[3] = Inf
        yi = K * xi
        @test isequal(yi, gather_op(K) * xi)
        @test isnan.(yi) == isnan.(assemble(a) * xi)
        @test isfinite.(yi) == isfinite.(assemble(a) * xi)
        # A swept, a banded and a gathered factor give lines of one type.
        S = sparse([2.0 -1 0 0; -1 2 -1 0; 0 -1 2 -1; 0 0 -1 2])
        B = sparse([1.0 0 0 0; 2 1 0 0; 3 2 1 0; 0 3 2 1])
        G = sparse([1.0 0 0 0; 0 1 0 0; 0 0 1 0; 4 0 0 1])
        ls = map(F -> Bramble._kron_term((), (F, Diagonal([1.0, 2.0]))).line, (S, B, G))
        @test allequal(map(typeof, ls))
        @test map(Bramble._kron_has_sweep, ls) == (true, false, false)
        @test map(Bramble._kron_has_band, ls) == (false, true, false)
    end

    # The host `mul!` reads an operator's only `_KronTridiag` line once per product
    # (`_kron_line_kinds`): with tridiagonal bands it runs as `_KronSweep`, with five as
    # `_KronBand`, empty as the axis-1 rows. With two or more such lines each stays a
    # `_KronTridiag`, which checks its bands per grid line.
    @testset "Kronecker: line kind per product" begin
        kinds(K) = map(t -> typeof(t.line), Bramble._kron_line_kinds(identity, K.terms))
        for P in (Bramble.CpuSerial(), Bramble.CpuThreaded(), Bramble.CpuPolyester())
            Wₕ = gridspace(_graded_mesh((9, 7); backend = backend(; policy = P)))
            forms = ((u, v) -> innerₕ(u, v) + inner₊(∇ₕ(u), ∇ₕ(v)),
                (u, v) -> innerₕ(D₋ₓ(u), v),
                (u, v) -> innerₕ(D₋ₓ(D₋ₓ(D₋ₓ(u))), v),
                (u, v) -> innerₕ(D₋ₓ(u), v) + innerₕ(D₋ₓ(u), D₋ᵧ(v)),
                (u, v) -> inner₊(D₋ₓ(u), D₋ₓ(v)) + innerₕ(D₋ₓ(u), v),
                (u, v) -> inner₊(D₋ₓ(u), D₋ₓ(v)) + innerₕ(D₋ₓ(D₋ₓ(D₋ₓ(u))), v))
            lines = (Bramble._KronSweep, Bramble._KronBand, SparseMatrixCSC,
                Bramble._KronTridiag, Bramble._KronTridiag, Bramble._KronTridiag)
            for (f, L) in zip(forms, lines)
                a = form(Wₕ, Wₕ, f)
                K = kronecker_operator(a)
                n = count(t -> t.line isa Bramble._KronTridiag, K.terms)
                @test n == (L <: Bramble._KronTridiag ? 2 : 1)
                @test count(T -> T <: L, kinds(K)) == n
                x = rand(MersenneTwister(KRON_SEED + 13), ndofs(Wₕ))
                y = mul!(fill(NaN, ndofs(Wₕ)), K, x)
                @test isapprox(y, assemble(a) * x; rtol = 1e-12, atol = 1e-12)
            end
        end
    end

    # A band and a gather line with operands of another eltype than `y` (#1624). A `Float32`
    # operator and `x` into a `Float64` `y` sum each row in `Float64`. The reference forms
    # each product `A[i, k] * x[k]` and the line weight `c * w` in `Float32`, as the kernel
    # does, and sums in `Float64`, so only the summation order separates them (about 1e-16),
    # where a `Float32` row sum is off by about 1e-7. An `x` of eltype `Any` runs as a
    # `Float64` one does.
    @testset "Kronecker: mixed eltypes (#1624)" begin
        forms = (band = (u, v) -> innerₕ(D₋ₓ(u), v),
            gather = (u, v) -> innerₕ(D₋ₓ(D₋ₓ(D₋ₓ(u))), v))
        for P in (Bramble.CpuSerial(), Bramble.CpuThreaded(), Bramble.CpuPolyester())
            Ω = mesh(domain(interval(0.0f0, 1.0f0) × interval(0.0f0, 1.0f0)), (9, 7), (true, true);
                backend = backend(Float32; policy = P))
            Bramble.change_points!(Ω, (Float32.(range(0.0, 1.0; length = 9) .^ 1.3),
                Float32.(range(0.0, 1.0; length = 7) .^ 1.5)))
            W = gridspace(Ω)
            for (name, f) in pairs(forms)
                K = kronecker_operator(form(W, W, f))
                @test eltype(K) == Float32
                @test (name === :band ? Bramble._kron_count_bands : Bramble._kron_count_gathers)(K.terms) == 1
                x = Float32.(range(0.1, 1.3; length = ndofs(W))) .^ 1.7f0
                ref = zeros(ndofs(W))
                m = K.dims[1]
                for t in K.terms
                    c = Bramble._kron_scalar(Float32, Bramble._kron_coeff(Float32, t.scales))
                    A, d = t.factors[1], Bramble._kron_diag(t.factors[2])
                    for j in eachindex(d), i in 1:m

                        s = sum(Float64(A[i, k] * x[(j - 1) * m + k]) for k in 1:m)
                        ref[(j - 1) * m + i] += Float64(c * d[j]) * s
                    end
                end
                y = mul!(fill(NaN, ndofs(W)), K, x)
                @test isapprox(y, ref; rtol = 1e-13)
                @test !isapprox(Float64.(Float32.(y)), ref; rtol = 1e-13)
            end
        end
        W = gridspace(_graded_mesh((9, 7)))
        x = rand(MersenneTwister(KRON_SEED + 14), ndofs(W))
        for f in forms
            K = kronecker_operator(form(W, W, f))
            @test mul!(zeros(ndofs(W)), K, Vector{Any}(x)) == mul!(zeros(ndofs(W)), K, x)
        end
    end

    # 33 terms, one per distinct `Ref` (`simplify_ast` keeps them apart), past the 32 entries
    # inference splats: the build gathers every term, and terms with the same factor on an
    # axis share one object there.
    @testset "Kronecker: 33 Ref-scaled terms" begin
        Wₕ = gridspace(_graded_mesh((9, 7)))
        refs = [Ref(0.5 + k / 40) for k in 1:33]
        ops = (u -> u, D₋ₓ, D₋ᵧ)
        a = form(Wₕ, Wₕ, (u, v) -> sum(refs[k] * innerₕ(ops[mod1(k, 3)](u), v) for k in 1:33))
        K = kronecker_operator(a)
        @test length(K.terms) == 33
        @test all(d -> length(unique(objectid, [t.factors[d] for t in K.terms])) == 2, 1:2)
        A = assemble(a)
        @test maximum(abs, SparseMatrixCSC(K) - A) <= 1e-13 * maximum(abs, A)
        x = rand(MersenneTwister(KRON_SEED + 12), ndofs(Wₕ))
        @test isapprox(K * x, A * x; rtol = 1e-12, atol = 1e-12)
    end

    # The helpers a product inlines, called out of line: Julia counts no hit on the
    # definition line of an inlined method, and each answer is checked here on its own.
    @testset "Kronecker: product helpers called out of line" begin
        t = ntuple(k -> k / 2, 33)
        for n in (32, 33)
            @test invokelatest(Bramble._kron_map_long, x -> 2x, t[1:n]) === ntuple(Float64, n)
            @test invokelatest(Bramble._kron_tail_long, t[1:n]) === t[2:n]
        end
        for P in (Bramble.CpuSerial(), Bramble.CpuThreaded(), Bramble.CpuPolyester())
            Wₕ = gridspace(_graded_mesh((9, 7); backend = backend(; policy = P)))
            a = form(Wₕ, Wₕ, (u, v) -> 3 * innerₕ(u, v) + inner₊(∇ₕ(u), ∇ₕ(v)))
            K = kronecker_operator(a)
            x = rand(MersenneTwister(KRON_SEED + 14), ndofs(Wₕ))
            ref = assemble(a) * x
            @test invokelatest(Bramble._kron_small, K) === (P isa Bramble.CpuThreaded)
            y = fill(NaN, ndofs(Wₕ))
            @test invokelatest(Bramble._kron_mul3!, y, K, x) === y
            @test isapprox(y, ref; rtol = 1e-12)
            cs = invokelatest(Bramble._kron_coefs, Float64, K.terms, 0.5)
            @test cs == map(t -> 0.5 * Bramble._kron_coeff(Float64, t.scales), K.terms)
            y .= 1
            invokelatest(Bramble._kron_fused!, Bramble.HostLocality(), y, K, x, cs, 2.0)
            @test isapprox(y, 0.5 .* ref .+ 2; rtol = 1e-12)
        end
        # A block operator is never small, whatever its policy.
        V = gridspace(_graded_mesh((9, 7)), Val(2))
        KB = kronecker_operator(form(V, V, (u, v) -> innerₕ(u(1), v(1)) + innerₕ(u(2), v(2))))
        @test invokelatest(Bramble._kron_small, KB) === false
    end

    # A grid-function coefficient is read once, at construction, and `kronecker_operator`
    # warns so; a scalar or `Ref` coefficient stays live and warns nothing.
    @testset "Kronecker: coefficient snapshot" begin
        Wₕ = gridspace(_graded_mesh((9, 7)))
        fx = Rₕ(Wₕ, x -> 1 + x[1])
        a = form(Wₕ, Wₕ, (u, v) -> innerₕ(fx * u, v))
        K = @test_logs (:warn, r"read once") kronecker_operator(a)
        x = rand(MersenneTwister(KRON_SEED), ndofs(Wₕ))
        y0 = K * x
        @test isapprox(y0, assemble(a) * x; rtol = 1e-12)
        Rₕ!(fx, x -> 5 + x[1])
        @test K * x == y0
        @test !isapprox(K * x, assemble(a) * x; rtol = 1e-3)

        c = Ref(2.0)
        ac = form(Wₕ, Wₕ, (u, v) -> innerₕ(u, v) + c * inner₊(∇ₕ(u), ∇ₕ(v)))
        Kc = @test_logs min_level = Base.CoreLogging.Warn kronecker_operator(ac)
        c[] = 7.0
        @test isapprox(Kc * x, assemble(ac) * x; rtol = 1e-12)
    end

    # #1529: the build gives every term's scales one type, since Enzyme's reverse cannot
    # loop over leaves holding a `Float64` where another holds a `Ref` or an `Int`. A
    # number beside a `Ref` becomes a `Ref{Float64}` and the user's `Ref` stays live; mixed
    # number types become plain `Float64`s; scales of one type are kept as written.
    @testset "Kronecker: uniform scale types" begin
        Wₕ = gridspace(_graded_mesh((9, 7)))
        x = rand(MersenneTwister(KRON_SEED + 13), ndofs(Wₕ))
        scale_types(K) = unique([typeof(t.scales) for t in K.terms])
        c = Ref(1.5)
        a = form(Wₕ, Wₕ, (u, v) -> c * innerₕ(u, v) + 0.5 * innerₕ(D₋ₓ(u), v) + 2 * innerₕ(D₋ᵧ(u), v))
        K = kronecker_operator(a)
        @test length(K.terms) == 3
        @test scale_types(K) == [Tuple{Base.RefValue{Float64}}]
        @test count(t -> t.scales[1] === c, K.terms) == 1
        @test isapprox(K * x, assemble(a) * x; rtol = 1e-12)
        c[] = 2c[]
        @test isapprox(K * x, assemble(a) * x; rtol = 1e-12)

        # #1530: a `Ref` inside a side counts too, so the number scale of the other term
        # becomes a `Ref`. Above 8 pieces a term's fold splits in halves: the face form
        # projects to 16 terms.
        c = Ref(1.5)
        ain = form(Wₕ, Wₕ, (u, v) -> innerₕ(u + c * D₋ₓ(u), v) + 0.5 * innerₕ(u, D₋ᵧ(v)))
        Kin = kronecker_operator(ain)
        @test all(t -> all(s -> s isa Base.RefValue{Float64}, t.scales), Kin.terms)
        @test isapprox(Kin * x, assemble(ain) * x; rtol = 1e-12)
        c[] = 2c[]
        @test isapprox(Kin * x, assemble(ain) * x; rtol = 1e-12)
        aΓ = form(Wₕ, Wₕ, (u, v) -> inner_Γ(u + c * D₋ₓ(u), v + D₋ᵧ(v); markers = (:boundary,)))
        KΓ = kronecker_operator(aΓ)
        @test length(KΓ.terms) == 16
        @test isapprox(KΓ * x, assemble(aΓ) * x; rtol = 1e-12)
        c[] = 3c[]
        @test isapprox(KΓ * x, assemble(aΓ) * x; rtol = 1e-12)

        p = (1.5,)
        an = form(Wₕ, Wₕ, (u, v) -> p[1] * innerₕ(D₋ₓ(u), v) + 2 * innerₕ(D₋ᵧ(u), v))
        Kn = kronecker_operator(an)
        @test scale_types(Kn) == [Tuple{Float64}]
        @test isapprox(Kn * x, assemble(an) * x; rtol = 1e-12)

        af = form(Wₕ, Wₕ, (u, v) -> 0.5 * innerₕ(D₋ₓ(u), v) + 1.5 * innerₕ(D₋ᵧ(u), v))
        @test scale_types(kronecker_operator(af)) == [Tuple{Float64}]
        ai = form(Wₕ, Wₕ, (u, v) -> 3 * innerₕ(D₋ₓ(u), v) + 2 * innerₕ(D₋ᵧ(u), v))
        @test scale_types(kronecker_operator(ai)) == [Tuple{Int}]

        # The promotion sees ForwardDiff's rules, loaded after Bramble: a `Dual` scale
        # promotes to a concrete `Dual`, never `Real`, and `mul!` stays 0 B.
        d = ForwardDiff.Dual{:kron}(0.8, 1.0)
        Dd = typeof(d)
        ad = form(Wₕ, Wₕ, (u, v) -> Ref(d) * innerₕ(u, v) + 2.5 * innerₕ(D₋ₓ(u), v))
        Kd = kronecker_operator(ad)
        @test scale_types(Kd) == [Tuple{Base.RefValue{Dd}}]
        xd, yd = Dd.(x), zeros(Dd, ndofs(Wₕ))
        mul!(yd, Kd, xd)
        @test _kron_alloc_no_scratch(yd, Kd, xd) == 0
        @test ForwardDiff.partials.(yd, 1) ≈ ForwardDiff.partials.(assemble(ad) * xd, 1)
        add = form(Wₕ, Wₕ, (u, v) -> d * innerₕ(u, v) + 2 * innerₕ(D₋ₓ(u), v))
        @test scale_types(kronecker_operator(add)) == [Tuple{Dd}]

        # `V` takes in the mesh's element type, so it loses nothing the build kept: an
        # `Int` beside a `Ref{Float32}` is not rounded to Float32, and a negative `Int`
        # beside a `UInt` is not converted to an unsigned type.
        a32 = form(Wₕ, Wₕ, (u, v) -> Ref(1.5f0) * innerₕ(u, v) + 16777217 * innerₕ(D₋ₓ(u), v))
        @test isapprox(kronecker_operator(a32) * x, assemble(a32) * x; rtol = 1e-14)
        au = form(Wₕ, Wₕ, (u, v) -> UInt(2) * innerₕ(u, v) + (-3) * innerₕ(D₋ₓ(u), v))
        Ku = kronecker_operator(au)
        @test scale_types(Ku) == [Tuple{Float64}]
        @test isapprox(Ku * x, assemble(au) * x; rtol = 1e-12)
    end

    # Ruling (S2.5): for a pure `inner_Γ` form, `assemble(a)` stores explicit zeros on the
    # interior points of the face rows' diagonal, and `SparseMatrixCSC(K)` stores the
    # pattern of `dropzeros(assemble(a))`: the values agree, and the factors are not padded
    # to repeat the zeros.
    @testset "Kronecker: pure inner_Γ" begin
        Wₕ = gridspace(_graded_mesh((9, 7)))
        a = form(Wₕ, Wₕ, (u, v) -> inner_Γ(u, v; markers = (:boundary,)))
        A = assemble(a)
        B = SparseMatrixCSC(kronecker_operator(a))
        @test B == A
        @test findnz(B)[1:2] == findnz(dropzeros(A))[1:2]
        @test nnz(B) < nnz(A)
    end

    # The device kernel applies at most one non-diagonal factor per term, read as symmetric:
    # `_kron_check_device` refuses any other term on a device backend, naming the shape.
    @testset "Kronecker: device term check" begin
        T3 = sparse([2.0 -1 0; -1 2 -1; 0 -1 2])
        H4 = Diagonal(ones(4))
        @test Bramble._kron_check_device(Bramble._kron_term((), (T3, H4))) === nothing
        @test Bramble._kron_check_device(Bramble._kron_term((), (H4, T3))) === nothing
        two = Bramble._kron_term((), (T3, sparse(ones(4, 4) + 4I)))
        @test_throws ArgumentError Bramble._kron_check_device(two)
        @test_throws "non-diagonal factors on axes (1, 2)" Bramble._kron_check_device(two)
        up = Bramble._kron_term((), (H4, sparse([1.0 0 0; -1 1 0; 0 -1 1])))
        @test_throws ArgumentError Bramble._kron_check_device(up)
        @test_throws "axis-2 factor is not symmetric" Bramble._kron_check_device(up)
    end

    # A mass term added to each family is a term of its own (the simplifier keeps a sum as
    # written). A constant scalar written inside a side, `innerₕ(D₋ₓ(u) + c * u, v)`, the
    # projection carries on axis 1; a `Ref` there is carried beside the factors and read at
    # every product.
    @testset "Kronecker: mass term beside a family" begin
        for n in ((9, 7), (WITH_3D_TESTS ? ((6, 5, 7),) : ())...)
            Wₕ = gridspace(_graded_mesh(n))
            fx = Rₕ(Wₕ, x -> 1 + x[1])
            fams = [
                (u, v) -> innerₕ(D₋ₓ(D₋ᵧ(u)), v),
                (u, v) -> innerₕ(D₋ₓ(u), v),
                (u, v) -> innerₕ(fx * u, v) + inner₊(∇ₕ(u), ∇ₕ(v)),
                (u, v) -> innerₕ(restrict_to(:interior, u), v)
            ]
            x = rand(MersenneTwister(KRON_SEED), ndofs(Wₕ))
            for f in fams
                a = form(Wₕ, Wₕ, (u, v) -> f(u, v) + 0.3 * innerₕ(u, v))
                A = assemble(a)
                @test is_separable(a)
                K = @test_logs min_level = Base.CoreLogging.Error kronecker_operator(a)
                @test maximum(abs, SparseMatrixCSC(K) - A) <= 1e-13 * maximum(abs, A)
                @test isapprox(K * x, A * x; rtol = 1e-12)
            end
        end
        # A `Ref` advection coefficient beside the mass and stiffness terms, as a term of
        # its own or inside the trial side of `innerₕ`.
        c = Ref(0.3)
        advection = [
            (u, v) -> innerₕ(u, v) + inner₊(∇ₕ(u), ∇ₕ(v)) + c * innerₕ(D₋ₓ(u), v),
            (u, v) -> innerₕ(u, v) + inner₊(∇ₕ(u), ∇ₕ(v)) + c * Bramble.inner₊ₓ(D₋ₓ(u), v),
            (u, v) -> innerₕ(D₋ₓ(u), v) + c * innerₕ(u, v),
            (u, v) -> innerₕ(D₋ₓ(u) + c * u, v)
        ]
        for n in ((17, 13), (WITH_3D_TESTS ? ((6, 5, 7),) : ())...), f in advection

            Wₕ = gridspace(_graded_mesh(n))
            a = form(Wₕ, Wₕ, f)
            @test is_separable(a)
            K = @test_logs min_level = Base.CoreLogging.Error kronecker_operator(a)
            x = rand(MersenneTwister(KRON_SEED), ndofs(Wₕ))
            for value in (0.3, -1.7, 0.0)
                c[] = value
                A = assemble(a)
                @test maximum(abs, SparseMatrixCSC(K) - A) <= 1e-13 * maximum(abs, A)
                @test isapprox(K * x, A * x; rtol = 1e-12)
            end
            c[] = 0.3
        end
    end

    # The 1D factors are assembled on a serial host backend whatever the mesh's policy, so
    # the operator holds the same factors, and the threaded product equals the serial one
    # bit for bit, on a form whose 1D assembly would otherwise round differently.
    @testset "Kronecker: factors across policies" begin
        f = (u, v) -> innerₕ(D₋ₓ(Mₓ(u)), D₋ₓ(Mₓ(v))) + 0.3 * innerₕ(u, v)
        for n in ((5, 4), (WITH_3D_TESTS ? ((12, 9, 11),) : ())...)
            Ks = [kronecker_operator(form(W, W, f))
                  for W in (gridspace(_graded_mesh(n; backend = backend(; policy = P)))
            for P in (Bramble.CpuSerial(), Bramble.CpuThreaded(), Bramble.CpuPolyester()))]
            for K in Ks[2:3], (t, ts) in zip(K.terms, Ks[1].terms)

                @test all(map((F, G) -> F == G && typeof(F) === typeof(G), t.factors, ts.factors))
            end
            x = rand(MersenneTwister(KRON_SEED), size(Ks[1], 1))
            @test Ks[2] * x == Ks[1] * x
            @test Ks[3] * x == Ks[1] * x
        end
    end

    # LinearSolve agreement (SPD, no Dirichlet).
    @testset "LinearSolve: SPD, no Dirichlet" begin
        Random.seed!(KRON_SEED + 2)
        Ωₕ = mesh(domain(interval(0.0, 1.0) × interval(0.0, 1.0)), (17, 13), (false, false))
        Wₕ = gridspace(Ωₕ)
        a = form(Wₕ, Wₕ, (u, v) -> innerₕ(u, v) + inner₊(∇ₕ(u), ∇ₕ(v)))
        A = assemble(a)
        K = kronecker_operator(a)
        @test issymmetric(Matrix(A))

        n = ndofs(Wₕ)
        Random.seed!(KRON_SEED + 3)
        b = rand(n)

        # Explicit, tight tolerances: `KrylovJL_CG`'s defaults stop CG early enough on this
        # system (relative residual, not solution accuracy) that the two solves can agree
        # with each other while both sitting a few permille off the true solution -- a
        # weaker, still faithful, "reach the same solution" check than intended.
        cg_kwargs = (; reltol = 1e-10, abstol = 1e-10, maxiters = 2000)
        sol_A = solve(LinearProblem(A, b), KrylovJL_CG(); cg_kwargs...)
        sol_K = solve(LinearProblem(K, b), KrylovJL_CG(); cg_kwargs...)

        @test isapprox(sol_A.u, sol_K.u; rtol = 1e-6, atol = 1e-8)
        # Both actually solve the system, not merely agree with each other.
        @test isapprox(A * sol_K.u, b; rtol = 1e-6, atol = 1e-8)
    end

    # The 0 B above is measured under the default (serial) policy only. `CpuSerial()` must
    # stay at 0 B; `CpuThreaded()` runs the lines in one `:static` threaded loop, whose task
    # launches cost a constant number of bytes, the same on every grid (and 0 B would mean
    # the lines did not thread); `CpuPolyester`'s are tested in test/ext/polyester_ext.jl.
    # Graded meshes, small and large, 2D and 3D, 3- and 5-argument `mul!`, each measured
    # after a warm call; the threaded product must equal the serial one bit for bit, also
    # when called from inside a user's `Threads.@threads` loop.
    @testset "Kronecker: warm bytes per policy" begin
        kform(W) = form(W, W, (u, v) -> innerₕ(u, v) + 2.5 * inner₊(∇ₕ(u), ∇ₕ(v)))
        for P in (Bramble.CpuSerial(), Bramble.CpuThreaded())
            bytes = Dict{Tuple, Int}()
            for n in ((9, 7), (257, 257), (WITH_3D_TESTS ? ((6, 5, 4), (33, 33, 33)) : ())...)
                @testset "$P $(join(n, '×'))" begin
                    W = gridspace(_graded_mesh(n; backend = backend(; policy = P)))
                    a = kform(W)
                    K = kronecker_operator(a)
                    @test K.policy === P
                    Ks = kronecker_operator(kform(gridspace(_graded_mesh(n))))
                    @test Ks.policy === Bramble.CpuSerial()
                    A = assemble(a)
                    N = ndofs(W)
                    x = rand(N)
                    y = similar(x)
                    y0 = rand(N)
                    s = (zeros(N), zeros(N))
                    mul!(y, K, x)
                    @test isapprox(y, A * x; rtol = 1e-12, atol = 1e-12)
                    @test y == mul!(similar(x), Ks, x)
                    y5 = copy(y0)
                    mul!(y5, K, x, 0.5, -3.0)
                    @test isapprox(y5, 0.5 * (A * x) - 3.0 * y0; rtol = 1e-12, atol = 1e-12)
                    @test y5 == mul!(copy(y0), Ks, x, 0.5, -3.0)
                    yn = [fill(NaN, N) for _ in 1:4]
                    Threads.@threads :static for k in 1:4
                        mul!(yn[k], K, x)
                    end
                    @test all(==(y), yn)
                    _kron_alloc_no_scratch(y, K, x)
                    b3 = _kron_alloc_no_scratch(y, K, x)
                    _kron_alloc_with_scratch(y, K, x, s)
                    b3s = _kron_alloc_with_scratch(y, K, x, s)
                    _kron_alloc5_no_scratch(y5, K, x, 0.5, -3.0)
                    b5 = _kron_alloc5_no_scratch(y5, K, x, 0.5, -3.0)
                    _kron_alloc5_with_scratch(y5, K, x, 0.5, -3.0, s)
                    b5s = _kron_alloc5_with_scratch(y5, K, x, 0.5, -3.0, s)
                    bytes[n] = b3
                    if P isa Bramble.CpuSerial
                        @test b3 == b3s == b5 == b5s == 0
                    elseif Threads.nthreads() > 1
                        @test b3 > 0 && b3s > 0 && b5 > 0 && b5s > 0
                    end
                end
            end
            # Constant in grid size: a large grid allocates no more than a small one.
            @test bytes[(257, 257)] <= bytes[(9, 7)]
            WITH_3D_TESTS && @test bytes[(33, 33, 33)] <= bytes[(6, 5, 4)]
        end
    end

    # gpena/Bramble.jl#442: an operator built before `change_points!` refuses every entry
    # point with the stale-weights `ArgumentError`, and a stale `mul!` leaves `y` as it was.
    # The same operator works before the mutation; one rebuilt after it matches `assemble`.
    # Hand-made terms have no mesh, so nothing makes them stale.
    @testset "Kronecker: stale after a mesh move" begin
        Ωₕ = mesh(domain(interval(0.0, 1.0) × interval(0.0, 1.0)), (9, 7), (false, false))
        Wₕ = gridspace(Ωₕ)
        a = form(Wₕ, Wₕ, (u, v) -> innerₕ(u, v) + inner₊(∇ₕ(u), ∇ₕ(v)))
        K = kronecker_operator(a)
        V = gridspace(Ωₕ, Val(2))
        b = form(V, V, (u, v) -> innerₕ(u(1), v(1)) + innerₕ(D₋ₓ(u(1)), v(2)))
        KB = kronecker_operator(b)
        x = rand(MersenneTwister(KRON_SEED), size(K, 2))
        xb = rand(MersenneTwister(KRON_SEED + 1), size(KB, 2))
        @test !kron_stale(() -> K * x) && !kron_stale(() -> K[1, 1]) && !kron_stale(() -> SparseMatrixCSC(K))
        @test !kron_stale(() -> KB * xb) && !kron_stale(() -> KB[1, 1])

        Bramble.change_points!(Ωₕ,
            (range(0.0, 1.0; length = 9) .^ 2, range(0.0, 1.0; length = 7) .^ 2))
        y0 = rand(MersenneTwister(KRON_SEED + 2), size(K, 1))
        y = copy(y0)
        @test kron_stale(() -> mul!(y, K, x))
        @test kron_stale(() -> mul!(y, K, x, 0.5, 1.0))
        @test y == y0
        @test kron_stale(() -> K[1, 1])
        @test kron_stale(() -> SparseMatrixCSC(K))
        yb0 = rand(MersenneTwister(KRON_SEED + 3), size(KB, 1))
        yb = copy(yb0)
        @test kron_stale(() -> mul!(yb, KB, xb, 0.5, 1.0))
        @test yb == yb0
        @test kron_stale(() -> KB[1, 1])
        @test kron_stale(() -> SparseMatrixCSC(KB))

        W2 = gridspace(Ωₕ)
        a2 = form(W2, W2, (u, v) -> innerₕ(u, v) + inner₊(∇ₕ(u), ∇ₕ(v)))
        @test isapprox(kronecker_operator(a2) * x, assemble(a2) * x; rtol = 1e-12)
        V2 = gridspace(Ωₕ, Val(2))
        b2 = form(V2, V2, (u, v) -> innerₕ(u(1), v(1)) + innerₕ(D₋ₓ(u(1)), v(2)))
        @test isapprox(kronecker_operator(b2) * xb, assemble(b2) * xb; rtol = 1e-12)

        t = K.terms[1]
        Kh = KroneckerLinearOperator{Float64, 2, Tuple{typeof(t)}}((t,), K.dims, K.n)
        @test Kh.mesh === nothing
        @test !kron_stale(() -> Kh * x) && !kron_stale(() -> Kh[1, 1])
    end

    # A refinement changes the sizes too: vectors and indices sized for the refined mesh
    # still get the stale error from `mul!` and `getindex`, not one that hides the cause. Displaying
    # a stale operator prints its summary and says it is stale instead of throwing.
    @testset "Kronecker: stale after refinement" begin
        Ωₕ = mesh(domain(interval(0.0, 1.0) × interval(0.0, 1.0)), (7, 6), (false, false))
        Wₕ = gridspace(Ωₕ)
        K = kronecker_operator(form(Wₕ, Wₕ, (u, v) -> innerₕ(u, v) + inner₊(∇ₕ(u), ∇ₕ(v))))
        V = gridspace(Ωₕ, Val(2))
        KB = kronecker_operator(form(V, V,
            (u, v) -> innerₕ(u(1), v(1)) + inner₊(∇ₕ(u(2)), ∇ₕ(v(2)))))
        txt(A) = sprint(show, MIME"text/plain"(), A)
        # Fresh: the default matrix display, a summary line then rows of entries.
        for A in (K, KB)
            @test startswith(txt(A), summary(A)) && !occursin("stale", txt(A))
            @test countlines(IOBuffer(txt(A))) > 3
        end

        Bramble.iterative_refinement!(Ωₕ)
        n, nb = ndofs(gridspace(Ωₕ)), ndofs(gridspace(Ωₕ, Val(2)))
        @test n > size(K, 1) && nb > size(KB, 1)
        x, y = rand(MersenneTwister(KRON_SEED), n), fill(NaN, n)
        xb, yb = rand(MersenneTwister(KRON_SEED + 1), nb), fill(NaN, nb)
        for (A, u, v, m) in ((K, x, y, n), (KB, xb, yb, nb))
            @test kron_stale(() -> mul!(v, A, u))
            @test kron_stale(() -> mul!(v, A, u, 0.5, 1.0))
            @test all(isnan, v)
            # `*` checks sizes before `mul!` looks for a stale operator, as `LinearAlgebra`'s
            # does: it throws, but names the size mismatch (`kronecker_block.jl`).
            @test_throws DimensionMismatch A * u
            @test kron_stale(() -> A[m, m])
            @test !kron_stale(() -> txt(A))
            @test startswith(txt(A), summary(A)) && occursin("stale", txt(A))
        end
    end

    # A form whose spaces predate a mesh mutation is refused as `assemble` refuses it: the
    # space's own stale-weights error, from `kronecker_operator` and `is_separable` alike.
    @testset "Kronecker: stale spaces refused" begin
        space_error = "gridspace(mesh(Wₕ)) again"
        for mutate! in (Ω -> Bramble.change_points!(Ω,
            (range(0.0, 1.0; length = 7) .^ 2, range(0.0, 1.0; length = 6) .^ 2)),
            Bramble.iterative_refinement!)
            Ωₕ = mesh(domain(interval(0.0, 1.0) × interval(0.0, 1.0)), (7, 6), (false, false))
            Wₕ = gridspace(Ωₕ)
            V = gridspace(Ωₕ, Val(2))
            a = form(Wₕ, Wₕ, (u, v) -> innerₕ(u, v) + inner₊(∇ₕ(u), ∇ₕ(v)))
            b = form(V, V, (u, v) -> innerₕ(u(1), v(1)) + innerₕ(D₋ₓ(u(1)), v(2)))
            @test is_separable(a) && is_separable(b)
            mutate!(Ωₕ)
            for f in (a, b)
                @test kron_stale(() -> assemble(f), space_error)
                @test kron_stale(() -> kronecker_operator(f), space_error)
                @test kron_stale(() -> is_separable(f), space_error)
            end
        end
    end

    # `kronecker_operator` is `@noinline`, so a caller compiles one call to it (cached once by
    # the precompile workload) instead of the whole build; the product is unchanged.
    @testset "kronecker_operator stays a call" begin
        for n in ((9, 8), (WITH_3D_TESTS ? ((6, 5, 7),) : ())...)
            Wₕ = gridspace(_graded_mesh(n))
            a = form(Wₕ, Wₕ, (u, v) -> innerₕ(u, v) + inner₊(∇ₕ(u), ∇ₕ(v)))
            x = rand(MersenneTwister(KRON_SEED), ndofs(Wₕ))
            y = similar(x)
            ci = first(only(code_typed(_kron_call!, (typeof(y), typeof(a), typeof(x)))))
            @test any(c -> occursin("kronecker_operator(", c), _kron_invokes(ci))
            _kron_call!(y, a, x)
            @test isapprox(y, assemble(a) * x; rtol = 1e-12)
        end
    end

    # summarysize(K) << summarysize(assemble(a)). It needs the 60^3 mesh, so it runs nightly.
    WITH_3D_TESTS && @testset "memory: K smaller than assembled" begin
        Ωₕ = mesh(
            domain(interval(0.0, 1.0) × interval(0.0, 1.0) × interval(0.0, 1.0)),
            (60, 60, 60), true
        )
        Wₕ = gridspace(Ωₕ)
        a = form(Wₕ, Wₕ, (u, v) -> innerₕ(u, v) + inner₊(∇ₕ(u), ∇ₕ(v)))
        A = assemble(a)
        K = kronecker_operator(a)

        size_A = Base.summarysize(A)
        size_K = Base.summarysize(K)
        @test size_K < 0.01 * size_A
    end
end

end # module
