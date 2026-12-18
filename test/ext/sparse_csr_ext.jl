# test/ext/sparse_csr_ext.jl: the `SparseMatrixCSR` backend extension (ext/BrambleSparseMatricesCSRExt.jl).
#
# Gated like every other ext/*.jl file (test/runtests.jl only reaches this group under
# `BRAMBLE_TEST_GROUP=ext` or `full`). Standalone:
#
#   julia --project=test -e 'using Bramble, Test; include("test/TestUtils.jl");
#     include("test/ext/sparse_csr_ext.jl")'
# test/runtests.jl includes test/ext/SolverContracts.jl before this file; included here
# too, guarded, so the file also loads standalone (as in appleaccelerate_ext.jl).
if !isdefined(Main, :ExtSolverContracts)
    include(joinpath(@__DIR__, "SolverContracts.jl"))
end

module TestSparseMatricesCSRExt

using Test
using Bramble
using Bramble: vector_type, matrix_type, execution_policy
using Bramble: matrix, backend_eye, backend_zeros, allocate_system_matrix,
               assemble_parallel!, refactor!, sparse_factorize, sparse_refactor!,
               DefaultFactorization
# Internal since v3.0: defined and documented, not exported.
using Bramble: D₊ₓ, D₊ᵧ, mass_matrix
using SparseArrays
using SparseMatricesCSR
using LinearAlgebra: issymmetric, I, Diagonal
using Random
using MUMPS
using SciMLBase: SciMLBase, ODEFunction, solve
using OrdinaryDiffEqBDF: FBDF
using OrdinaryDiffEqRosenbrock: Rodas5P
using Bramble: mumps_solve, accelerate_solve, mumps_factorize, accelerate_factorize

using ..TestUtils: WITH_ACCELERATE
if WITH_ACCELERATE
    using AppleAccelerate
end

# `docs/src/internals/csr_solvers.md`: the `sparse_factorize`/
# `pde_solve`/`refactor!` CSC-conversion fallback for `SparseMatrixCSR`. `refactor_contract`
# is the one shared contract that takes its Poisson system `p` as an argument rather than
# building it internally (`poisson_system` always uses the default CSC backend), so it is
# directly reusable against a CSR-built `p` below; `poisson_solve_contract` is not (its
# `solve`/`solve_form` closures would still only ever see the CSC systems `poisson_system`
# builds), so the 1D/2D/3D unified-dispatcher checks it would otherwise cover are written out
# by hand against CSR-built systems instead.
using ..ExtSolverContracts: poisson_forms, refactor_contract
using ..TestUtils: _grid, _sine_source, _unit_cube

const ZERO_BC = :dir => (x -> 0.0)

# The `:default` counterpart of `mumps_solve(a, l; dirichlet)`: assemble, factor, wrap in an
# element. `sparse(A)` hands the factorization the CSC matrix whatever the backend stored.
function _default_solve(a, l; dirichlet)
    A, F = assemble(a, l; dirichlet = dirichlet)
    return element(Bramble.trial_space(a), sparse_factorize(sparse(A)) \ F)
end

# One matched CSC/CSR pair -- same domain, same mesh sizes, same discretisation -- for the
# Poisson problem every backend file in test/ext/ shares (`SolverContracts.poisson_system`),
# just built twice: once with the default backend, once with `csr_backend()`.
function _poisson_pair(dim::Val{D}, n::Integer; source = _sine_source(dim)) where {D}
    Iᴰ = _unit_cube(dim)
    Ωd = domain(Iᴰ, :dir => boundary_symbols(Iᴰ))
    Ωc = _grid(dim, Ωd, n; backend = Bramble.backend())
    Ωr = _grid(dim, Ωd, n; backend = csr_backend())
    Wc, Wr = gridspace(Ωc), gridspace(Ωr)

    ac, lc = poisson_forms(Wc, source)
    ar, lr = poisson_forms(Wr, source)
    return (; Wc = Wc, Wr = Wr, ac = ac, lc = lc, ar = ar, lr = lr)
end

# The CSR half of `_poisson_pair`, assembled with Dirichlet data and symmetrized, in the
# `(; Wₕ, a, l, A, F, u_ref)` shape `SolverContracts.poisson_system` returns -- what
# `refactor_contract` expects as its `p` argument.
function _csr_poisson_system(dim::Val{D}, n::Integer; source = _sine_source(dim)) where {D}
    pair = _poisson_pair(dim, n; source = source)
    A, F = assemble(pair.ar, pair.lr; dirichlet = ZERO_BC, symmetrize = true)
    return (; Wₕ = pair.Wr, a = pair.ar, l = pair.lr, A = A, F = F, u_ref = A \ F)
end

# `assemble` infers a union that includes a dense `Matrix`, which has no `nnz`; the matrices
# counted here are always CSC or CSR, so the assertion narrows the type for JET.
function _nnz(A)
    @assert A isa Union{SparseMatrixCSC, SparseMatrixCSR}
    return nnz(A)
end

# --- the ODE handoff (#677) ---------------------------------------------------------- #

# The heat problem of the `ode_problem` docs on either backend: `-Δₕ` with a homogeneous
# Dirichlet condition and a unit source, so the operator is constant and `jacobian!` is exact.
function _heat_problem(be, N)
    Random.seed!(677)
    S = interval(0.0, 1.0)
    Ωₕ = mesh(domain(S, :boundary => boundary_symbols(S)), N, false; backend = be)
    W = gridspace(Ωₕ)
    Iv = interval(0.0, 0.5)
    a = form(W, W, (u, v) -> inner₊(∇ₕ(u), ∇ₕ(v)))
    l = form(W, v -> innerₕ(Bramble.element(W, 1.0), v))
    sd = semidiscretize(
        a, l; dirichlet = dirichlet_constraints(Ωₕ, Iv, :boundary => (x, t) -> 0.0)
    )
    return ode_problem(sd, [sinpi(x[1]) for x in points(Ωₕ)], Iv), sd
end

# The Jacobian and iteration matrix the integrator allocates, the mass matrix and `jac` it
# was handed. A Rosenbrock cache holds them directly, an implicit BDF one in its nonlinear
# solver.
function _solver_matrices(prob, alg; kw...)
    it = SciMLBase.init(prob, alg; kw...)
    c = it.cache
    c = hasproperty(c, :nlsolver) ? c.nlsolver.cache : c
    return (; J = c.J, W = c.W, M = it.f.mass_matrix, jac = it.f.jac, u = it.u, p = it.p)
end

# Bytes `jac` allocates filling `J` once it has run (compiled).
function _jac_bytes(jac, J, u, p)
    jac(J, u, p, 0.0)
    return @allocated jac(J, u, p, 0.0)
end

_solve_bytes(prob, alg; kw...) = @allocated SciMLBase.solve(prob, alg; kw...)

# Bytes `Bramble._negate_into!` allocates once compiled.
function _negate_bytes(J, A)
    Bramble._negate_into!(J, A)
    return @allocated Bramble._negate_into!(J, A)
end

# A CSR copy of the CSC matrix `S` with the given index base and index type.
function _csr_of(S::SparseMatrixCSC, ::Val{Bi}, ::Type{Ti}) where {Bi, Ti}
    Is, Js, Vs = findnz(S)
    A = sparsecsr(Val(1), Is, Js, Vs, size(S)...)
    o = 1 - Bi
    return SparseMatrixCSR{Bi}(
        size(A)..., Ti.(A.rowptr .- o), Ti.(A.colval .- o), copy(A.nzval)
    )
end

@testset "SparseMatricesCSR extension" begin
    @testset "csr_backend() types" begin
        be = csr_backend()
        @test matrix_type(be) === SparseMatrixCSR{1, Float64, Int}
        @test vector_type(be) === Vector{Float64}
        @test execution_policy(be) === Serial()

        be32 = csr_backend(Float32)
        @test matrix_type(be32) === SparseMatrixCSR{1, Float32, Int}
        @test vector_type(be32) === Vector{Float32}

        bep = csr_backend(; policy = Parallel())
        @test execution_policy(bep) === Parallel()

        # test/utils/backends.jl (S1.4) checks that calling `csr_backend()` *without*
        # `using SparseMatricesCSR` errors, naming the package. This file's own `using
        # SparseMatricesCSR` above loads this extension, so the same call now succeeds
        # instead of hitting `_csr_backend`'s stub in backend.jl.
        A = matrix(be, 4, 4)
        @test A isa SparseMatrixCSR{1, Float64, Int}
        @test size(A) == (4, 4)
        @test _nnz(A) == 0

        I4 = backend_eye(be, 4)
        @test I4 isa SparseMatrixCSR{1, Float64, Int}
        @test Matrix(I4) == Matrix(1.0I, 4, 4)

        Z4 = backend_zeros(be, 4)
        @test Z4 isa SparseMatrixCSR{1, Float64, Int}
        @test _nnz(Z4) == 0
    end

    @testset "Poisson 1D/2D/3D: agrees with CSC" begin
        for (D, n) in ((1, 21), (2, 9), (3, 5))
            p = _poisson_pair(Val(D), n)

            Ac, Ar = assemble(p.ac), assemble(p.ar)
            @test Ar isa SparseMatrixCSR
            @test isapprox(Matrix(Ac), Matrix(Ar); atol = 1.0e-12)
            @test _nnz(Ac) == _nnz(Ar)

            Acd, Fc = assemble(p.ac, p.lc; dirichlet = ZERO_BC, symmetrize = true)
            Ard, Fr = assemble(p.ar, p.lr; dirichlet = ZERO_BC, symmetrize = true)
            @test isapprox(Matrix(Acd), Matrix(Ard); atol = 1.0e-12)
            @test isapprox(Fc, Fr; atol = 1.0e-12)

            @test isapprox(Acd \ Fc, Ard \ Fr; atol = 1.0e-10)
        end
    end

    # Unsymmetric convection-diffusion assembly agrees with CSC.
    @testset "convection-diffusion: agrees with CSC" begin
        n = 10
        I2 = interval(0.0, 1.0) × interval(0.0, 1.0)
        Ωd = domain(I2, :dir => boundary_symbols(I2))
        Ωc = mesh(Ωd, (n, n), (true, true))
        Ωr = mesh(Ωd, (n, n), (true, true); backend = csr_backend())
        Wc, Wr = gridspace(Ωc), gridspace(Ωr)

        build = (W) -> begin
            a = form(
                W, W,
                (u, v) -> inner₊(∇ₕ(u), ∇ₕ(v)) + 2.0 * innerₕ(D₊ₓ(u), v) +
                          1.0 * innerₕ(D₊ᵧ(u), v)
            )
            l = form(W, v -> innerₕ(Rₕ(W, x -> 1.0), v))
            return a, l
        end
        ac, lc = build(Wc)
        ar, lr = build(Wr)

        Ac, Fc = assemble(ac, lc; dirichlet = ZERO_BC, symmetrize = false)
        Ar, Fr = assemble(ar, lr; dirichlet = ZERO_BC, symmetrize = false)
        @test !issymmetric(Matrix(Ac))
        @test isapprox(Matrix(Ac), Matrix(Ar); atol = 1.0e-12)
        @test isapprox(Fc, Fr; atol = 1.0e-12)
        @test isapprox(Ac \ Fc, Ar \ Fr; atol = 1.0e-10)
    end

    # Assembly, Dirichlet and symmetrize of a composite two-field form agree with CSC.
    @testset "two-field form: agrees with CSC" begin
        n1, n2 = 9, 7
        I2 = interval(0.0, 1.0) × interval(0.0, 1.0)
        Ωd = domain(I2, :dir => boundary_symbols(I2))
        Ωc = mesh(Ωd, (n1, n2), (true, true))
        Ωr = mesh(Ωd, (n1, n2), (true, true); backend = csr_backend())
        Vc, Vr = gridspace(Ωc, Val(2)), gridspace(Ωr, Val(2))

        g = (V) -> form(
            V, V,
            (u, v) -> inner₊(∇ₕ(u(1)), ∇ₕ(v(1))) + innerₕ(u(2), v(2)) +
                      innerₕ(u(1), v(2))
        )

        Ac, Ar = assemble(g(Vc)), assemble(g(Vr))
        @test Ar isa SparseMatrixCSR
        @test isapprox(Matrix(Ac), Matrix(Ar); atol = 1.0e-12)

        Acd = assemble(g(Vc); dirichlet = (:dir,))
        Ard = assemble(g(Vr); dirichlet = (:dir,))
        @test isapprox(Matrix(Acd), Matrix(Ard); atol = 1.0e-12)

        Fc, Fr = ones(ndofs(Vc)), ones(ndofs(Vr))
        Bc, Br = copy(Acd), copy(Ard)
        symmetrize!(Bc, Fc, Vc, :dir)
        symmetrize!(Br, Fr, Vr, :dir)
        @test isapprox(Matrix(Bc), Matrix(Br); atol = 1.0e-12)
        @test isapprox(Fc, Fr)
    end

    # An `Int32` CSR target scatters into the same entries as an `Int` one
    # (gpena/Bramble.jl#469): the row search answers an `Int` position for any index type.
    @testset "Int32 CSR agrees with Int CSR" begin
        Random.seed!(469)
        Ω = mesh(
            domain(interval(0.0, 1.0) × interval(0.0, 1.0)), (9, 11), (false, false);
            backend = csr_backend()
        )
        W = gridspace(Ω)
        a = form(W, W, (u, v) -> innerₕ(u, v) + inner₊(∇ₕ(u), ∇ₕ(v)))
        A64 = allocate_system_matrix(a)
        @assert A64 isa SparseMatrixCSR{1, Float64, Int}
        A32 = SparseMatrixCSR{1}(size(A64)..., Int32.(A64.rowptr), Int32.(A64.colval),
            copy(A64.nzval))
        @test @inferred(Bramble._scatter_position(A32, 1, 1)) === 1

        entries = ((1, 1), (2, 1), (5, 6), (99, 99))
        for A in (A64, A32)
            fill!(A.nzval, 0.0)
            for (k, (i, j)) in enumerate(entries)
                pos = Bramble._scatter_position(A, i, j)
                pos == 0 || Bramble._scatter_add!(A, pos, Float64(k))
            end
        end
        @test A32.nzval == A64.nzval && count(!iszero, A32.nzval) == 4
        @test all(A32[i, j] == k for (k, (i, j)) in enumerate(entries))

        assemble!(A64, a)
        assemble!(A32, a)
        @test A32.rowptr == A64.rowptr && A32.colval == A64.colval
        @test isequal(A32.nzval, A64.nzval)
    end

    # assemble! is allocation-free after warm-up.
    @testset "assemble!: allocation-free (Serial)" begin
        # Function barrier (bramble-verification §1): `@allocated` at top level over a
        # loop/testset-local binding can misreport, so the warm-up call and the measured
        # call both happen inside one function.
        function _assemble_allocs(A, a)
            assemble!(A, a)
            return @allocated assemble!(A, a)
        end

        p = _poisson_pair(Val(2), 9)
        Ar = allocate_system_matrix(p.ar)
        @test _assemble_allocs(Ar, p.ar) == 0
    end

    @testset "assemble_parallel! matches serial" begin
        # `bilinear_execution.jl`'s band-coloured threaded sweep is typed
        # `A::SparseMatrixCSC` throughout (S1.1 leaves it that way -- see the module
        # docstring of `ext/BrambleSparseMatricesCSRExt.jl`), so `SparseMatrixCSR` falls
        # back to the ordinary serial record pass regardless of thread count.
        p = _poisson_pair(Val(2), 9)
        A_serial = assemble(p.ar)

        A_par = allocate_system_matrix(p.ar)
        assemble_parallel!(A_par, p.ar)
        @test isapprox(Matrix(A_serial), Matrix(A_par); atol = 1.0e-12)
    end

    # sparse_factorize and pde_solve accept SparseMatrixCSR through a CSC-conversion fallback.
    @testset "factorize/pde_solve accept CSR" begin
        # The unified-dispatcher half of `poisson_solve_contract` (1D/3D `pde_solve`, 2D
        # `sparse_factorize`), against CSR-built systems -- see the module-level comment on
        # why the shared contract itself isn't reusable here.
        for (D, n) in ((1, 21), (2, 12), (3, 6))
            p = _csr_poisson_system(Val(D), n)
            @test p.A isa SparseMatrixCSR

            u = pde_solve(p.A, p.F)
            @test isapprox(u, p.u_ref; atol = 1.0e-10)

            fact = sparse_factorize(p.A)
            @test fact isa DefaultFactorization
            @test isapprox(fact \ p.F, p.u_ref; atol = 1.0e-10)
        end
    end

    # Factorization reuse and refactoring go through the CSC-conversion fallback.
    @testset "factorization reuse, refactor" begin
        p = _csr_poisson_system(Val(2), 9)
        refactor_contract(
            p;
            atol = 1.0e-10,
            solver = :default,
            facttype = DefaultFactorization,
            factorize = sparse_factorize,
            backend_refactor! = sparse_refactor!
        )
    end

    # `sparsecsr(Val(0), ...)` stores `rowptr`/`colval` from 0 (gpena/Bramble.jl#540). The
    # matrix is unsymmetric, so a transposed conversion would also fail these checks.
    @testset "zero-based CSR: solve and factorize" begin
        rows, cols, vals = [1, 2, 2, 3], [1, 1, 2, 3], [4.0, -1.0, 4.0, 4.0]
        A0 = sparsecsr(Val(0), rows, cols, vals, 3, 3)
        @test A0.rowptr[1] == 0
        F = [1.0, 2.0, 3.0]
        ref = Matrix(sparse(rows, cols, vals, 3, 3)) \ F

        @test pde_solve(A0, F) ≈ ref
        fact = sparse_factorize(A0)
        @test fact \ F ≈ ref

        # new values, same pattern: `refactor!` must solve with the zero-based matrix's values
        vals2 = [2.0, 3.0, 5.0, 7.0]
        ref2 = Matrix(sparse(rows, cols, vals2, 3, 3)) \ F
        @test refactor!(fact, sparsecsr(Val(0), rows, cols, vals2, 3, 3)) \ F ≈ ref2

        # the one-based path is unchanged
        @test pde_solve(sparsecsr(rows, cols, vals, 3, 3), F) ≈ ref
    end

    # A one-based matrix whose row 1 starts at slot 2: slot 1 belongs to no row and holds a
    # stray 99, which must not reach the CSC copy (gpena/Bramble.jl#1564). The matrix is
    # unsymmetric, so a transposed or shifted conversion fails these checks.
    @testset "one-based CSR, rowptr past 1" begin
        ext = Base.get_extension(Bramble, :BrambleSparseMatricesCSRExt)
        M = sparse([4.0 -1 0; -2 5 -1; 0 -3 6])
        offset(v, Ti) = SparseMatrixCSR{1}(3, 3, Ti[2, 4, 7, 9], Ti[1, 1, 2, 1, 2, 3, 2, 3], [99.0; v])
        F = [1.0, 2.0, 3.0]
        for Ti in (Int, Int32)
            A = offset(M.nzval[[1, 3, 2, 4, 6, 5, 7]], Ti)
            C = ext._csr_to_csc(A)
            @test C == M && nnz(C) == 7 && C.nzval == M.nzval
            @test pde_solve(A, F) ≈ M \ F
            fact = sparse_factorize(A)
            @test fact \ F ≈ M \ F
            M2 = sparse([2.0 -1 0; -1 3 -1; 0 -1 2])
            @test refactor!(fact, offset([2.0, -1, -1, 3, -1, -1, 2], Ti)) \ F ≈ M2 \ F
            # IC(0) converts through `_as_csc`; tridiagonal, so it is the exact Cholesky
            @test ic_preconditioner(offset(M2.nzval[[1, 3, 2, 4, 6, 5, 7]], Ti)) \ F ≈ M2 \ F
            # a CSC-built ILU(0) P reads the offset matrix as its own pattern: storage error
            e = try
                Bramble.ilu0!(ilu_preconditioner(M), A)
                nothing
            catch err
                err
            end
            @test e isa ArgumentError && occursin("SparseMatrixCSR", e.msg)
        end
    end

    # The Dirichlet and symmetrize methods shift a zero-based matrix's `rowptr`/`colval` by
    # one (gpena/Bramble.jl#666): read unshifted, they miss every diagonal and throw, or
    # write the neighbouring entry. The oracle is the CSC result on a non-uniform mesh.
    @testset "zero-based CSR: Dirichlet, symmetrize" begin
        Random.seed!(666)
        S = interval(0.0, 1.0) × interval(0.0, 1.0)
        Ωₕ = mesh(domain(S, :dir => x -> x[1] == 0), (6, 5), (false, false))
        W = gridspace(Ωₕ)
        a = form(W, W, (u, v) -> inner₊(∇ₕ(u), ∇ₕ(v)))
        Ac = assemble(a)
        n = size(Ac, 1)
        r = findnz(Ac)
        A0, A1 = sparsecsr(Val(0), r..., n, n), sparsecsr(Val(1), r..., n, n)
        @test A0.rowptr[1] == 0 && A1.rowptr[1] == 1

        # scalar space: the indices path
        Rc = dirichlet_bc!(copy(Ac), Ωₕ, :dir)
        @test Rc != Ac
        dirichlet_bc!(A1, Ωₕ, :dir)
        dirichlet_bc!(A0, Ωₕ, :dir)
        @test Matrix(A0) == Matrix(Rc)
        @test Matrix(A1) == Matrix(Rc)

        Fc, F1, F0 = collect(1.0:n), collect(1.0:n), collect(1.0:n)
        symmetrize!(Rc, Fc, Ωₕ, :dir)
        symmetrize!(A1, F1, Ωₕ, :dir)
        symmetrize!(A0, F0, Ωₕ, :dir)
        @test Fc != collect(1.0:n)
        @test Matrix(A0) == Matrix(Rc) && F0 == Fc
        @test Matrix(A1) == Matrix(Rc) && F1 == Fc

        B0 = sparsecsr(Val(0), r..., n, n)
        assemble!(B0, a; dirichlet = :dir)
        @test Matrix(B0) == Matrix(assemble(a; dirichlet = :dir))

        # W -> W × W, taller than wide: the rows path, and rows past the last column
        g = form(W, W × W, (u, V) -> innerₕ(u, V(1)) + innerₕ(u, V(2)))
        Gc = assemble(g)
        q = findnz(Gc)
        G0 = sparsecsr(Val(0), q..., size(Gc)...)
        Gr = dirichlet_bc!(copy(Gc), Bramble.test_space(g), :dir)
        @test Gr != Gc
        dirichlet_bc!(G0, Bramble.test_space(g), :dir)
        @test Matrix(G0) == Matrix(Gr)

        # a zero-based row with no stored diagonal still throws, on every method
        D0 = sparsecsr(Val(0), [1, 2], [2, 1], [1.0, 1.0], 2, 2)
        m = BitVector([true, false])
        @test_throws ArgumentError Bramble._dirichlet_bc_indices!(copy(D0), m)
        @test_throws ArgumentError Bramble._dirichlet_bc_rows!(
            copy(D0), ((m, 0, nothing, true),)
        )
        @test_throws ArgumentError symmetrize!(copy(D0), ones(2), m, 0)

        # zero-based, wide: refused before the sweep reads `F` past its end
        Z0 = sparsecsr(Val(0), [1, 1, 2, 2], [1, 3, 2, 3], [2.0, 1.0, 2.0, 1.0], 2, 3)
        Z00 = copy(Z0)
        big = [1.0, 1.0, 1.0e6]
        @test_throws ArgumentError symmetrize!(
            Z0, view(big, 1:2), BitVector([false, false, true]), 0
        )
        @test Z0 == Z00
        @test big == [1.0, 1.0, 1.0e6]
    end

    # The backend solvers' `BilinearForm` methods pass the assembled matrix through
    # `_as_csc`: without it a CSR-backed form reaches the extension's `::SparseMatrixCSC`
    # method as a `MethodError`, and `qr` silently densifies it to `QRCompactWY`. The
    # oracle is a dense solve of the CSC-backed system with nonzero Dirichlet data.
    @testset "backend solvers: BilinearForm on CSR" begin
        S = interval(0.0, 1.0) × interval(0.0, 1.0)
        function mk(be)
            W = gridspace(mesh(domain(S, :boundary => boundary_symbols(S)), (9, 7), (true, true); backend = be))
            a = form(W, W, (u, v) -> inner₊(∇ₕ(u), ∇ₕ(v)) + innerₕ(u, v))
            l = form(W, v -> innerₕ(Rₕ(W, x -> 1.0 + x[1] * x[2]), v))
            return a, l
        end
        ac, lc = mk(Bramble.backend())
        ar, lr = mk(csr_backend())
        bc = :boundary => x -> x[1]
        A, F = assemble(ac, lc; dirichlet = bc)
        @test assemble(ar; dirichlet = bc) isa SparseMatrixCSR
        ref = Matrix(A) \ F
        @test !(ref ≈ zero(ref))

        pairs = Any[
            ("default", _default_solve, sparse_factorize),
            ("mumps", mumps_solve, mumps_factorize)
        ]
        WITH_ACCELERATE && push!(pairs, ("accelerate", accelerate_solve, accelerate_factorize))
        for (name, solve, factorize) in pairs
            @testset "$name" begin
                @test parent(solve(ar, lr; dirichlet = bc)) ≈ ref
                @test factorize(ar; dirichlet = bc) \ F ≈ ref
            end
        end
    end

    # A dense-backed form assembles into a `Matrix`: `_as_csc` makes every backend solve it.
    # With the extension loaded, the `_X_*` fallbacks reached by any other matrix type say so
    # and name the type, instead of "requires X.jl". The oracle is the dense solve.
    @testset "backend solvers: dense form (#658)" begin
        S = interval(0.0, 1.0) × interval(0.0, 1.0)
        Wd = gridspace(
            mesh(
            domain(S, :boundary => boundary_symbols(S)), (6, 7), (false, false);
            backend = Bramble.backend(matrix_type = Matrix{Float64})
        ),
        )
        a = form(Wd, Wd, (u, v) -> inner₊(∇ₕ(u), ∇ₕ(v)) + innerₕ(u, v))
        l = form(Wd, v -> innerₕ(Rₕ(Wd, x -> 1.0 + x[1] * x[2]), v))
        bc = :boundary => x -> x[1]
        A, F = assemble(a, l; dirichlet = bc)
        @test A isa Matrix{Float64}
        ref = A \ F
        @test !(ref ≈ zero(ref))

        pairs = Any[
            ("default", _default_solve, sparse_factorize),
            ("mumps", mumps_solve, mumps_factorize)
        ]
        WITH_ACCELERATE && push!(pairs, ("accelerate", accelerate_solve, accelerate_factorize))
        for (name, solve, factorize) in pairs
            @testset "$name" begin
                @test parent(solve(a, l; dirichlet = bc)) ≈ ref
                @test factorize(a; dirichlet = bc) \ F ≈ ref
            end
        end

        # a matrix type no backend takes: the message names it, whichever backend is asked
        D = Diagonal(ones(3))
        calls = Function[
            () -> Bramble._default_factorize(D), () -> Bramble._default_solve(D, ones(3)),
            () -> Bramble._mumps_factorize(D), () -> Bramble._mumps_solve(D, ones(3)),
            () -> ilu_preconditioner(D)
        ]
        # AppleAccelerate, and with it the extension, loads only under WITH_ACCELERATE
        if WITH_ACCELERATE
            push!(calls, () -> Bramble._accelerate_factorize(D))
            push!(calls, () -> Bramble._accelerate_solve(D, ones(3)))
        end
        for f in calls
            e = try
                f()
                nothing
            catch err
                err
            end
            @test e isa ArgumentError
            msg = e isa ArgumentError ? e.msg : ""
            @test occursin("takes a SparseMatrixCSC; got a $(typeof(D))", msg)
            @test !occursin("requires", msg)
        end
    end

    # A taller-than-wide CSR matrix zeroes the constrained rows past its last column, as
    # CSC does, instead of throwing for their missing diagonal; an in-range row with no
    # stored diagonal still throws.
    @testset "rectangular Dirichlet: agrees with CSC" begin
        mk(be, n) = gridspace(mesh(domain(interval(0.0, 1.0)), n, true; backend = be))
        csc, csr = Bramble.backend(), csr_backend()

        # rows path: W -> W × W (20 × 10)
        g = (W) -> form(W, W × W, (u, V) -> innerₕ(u, V(1)) + innerₕ(u, V(2)))
        Ac = assemble(g(mk(csc, 10)); dirichlet = :boundary)
        Ar = assemble(g(mk(csr, 10)); dirichlet = :boundary)
        @test size(Ac, 1) > size(Ac, 2)
        @test Ar isa SparseMatrixCSR
        @test Matrix(Ar) ≈ Matrix(Ac)

        # indices path: scalar πₕ, 10 -> 14 points
        h = (W1, W2) -> form(W1, W2, (u, v) -> innerₕ(πₕ(u), v))
        Bc = assemble(h(mk(csc, 10), mk(csc, 14)); dirichlet = :boundary)
        Br = assemble(h(mk(csr, 10), mk(csr, 14)); dirichlet = :boundary)
        @test size(Bc, 1) > size(Bc, 2)
        @test Br isa SparseMatrixCSR
        @test Matrix(Br) ≈ Matrix(Bc)

        # positive control: row 1 is in range and stores no diagonal
        Ad = sparsecsr([1, 2], [2, 1], [1.0, 1.0], 2, 2)
        m = BitVector([true, false])
        @test_throws ArgumentError Bramble._dirichlet_bc_indices!(copy(Ad), m)
        @test_throws ArgumentError Bramble._dirichlet_bc_rows!(
            copy(Ad), ((m, 0, nothing, true),)
        )
    end

    # `symmetrize!` refuses a non-square matrix with the same `ArgumentError` on CSR as on
    # CSC, before touching it. At mask level the CSR sweep read `F[col]` past the end of a
    # vector as long as the rows, under `@inbounds` (gpena/Bramble.jl#663).
    @testset "non-square symmetrize!: refused like CSC" begin
        mk(be) = gridspace(mesh(domain(interval(0.0, 1.0)), 7, false; backend = be))
        errs = map((Bramble.backend(), csr_backend())) do be
            W = mk(be)
            a = form(W, W × W, (u, V) -> innerₕ(u, V(1)) + innerₕ(u, V(2)))
            A = assemble(a; dirichlet = :boundary)
            F = collect(1.0:size(A, 1))
            A0, F0 = copy(A), copy(F)
            e = try
                symmetrize!(A, F, Bramble.test_space(a), :boundary)
                nothing
            catch err
                err
            end
            @test A == A0
            @test F == F0
            e
        end
        @test errs[1] isa ArgumentError
        @test errs[2] isa ArgumentError
        @test errs[1].msg == errs[2].msg

        # mask level, wide: `F` has two entries and the marked column is the third
        Ar = sparsecsr([1, 1, 2, 2], [1, 3, 2, 3], [2.0, 1.0, 2.0, 1.0], 2, 3)
        Ar0 = copy(Ar)
        big = [1.0, 1.0, 1.0e6]
        Fr = view(big, 1:2)
        @test_throws ArgumentError symmetrize!(Ar, Fr, BitVector([false, false, true]), 0)
        @test Ar == Ar0
        @test big == [1.0, 1.0, 1.0e6]
    end

    # OrdinaryDiffEq's `similar`, the broadcasts of `jacobian2W!` and LinearSolve's
    # factorizations all reject a `SparseMatrixCSR`, so a solve on `csr_backend()` fell to a
    # dense `Matrix` Jacobian (O(n²) per step) or threw. `_ode_function` now hands the
    # solver CSC copies of the prototype and the mass matrix (gpena/Bramble.jl#677).
    @testset "implicit ODE solve: sparse J, W (#677)" begin
        kw = (; reltol = 1.0e-8, abstol = 1.0e-10)
        for alg in (FBDF(), Rodas5P())
            name = nameof(typeof(alg))
            bytes_csr = Int[]
            bytes_csc = Int[]
            for N in (201, 801)
                pr, _ = _heat_problem(csr_backend(), N)
                pc, _ = _heat_problem(Bramble.backend(), N)
                m = _solver_matrices(pr, alg; kw...)
                @test m.J isa SparseMatrixCSC
                @test m.W isa SparseMatrixCSC
                @test typeof(m.M) == typeof(m.J)
                @test _jac_bytes(m.jac, m.J, m.u, m.p) == 0

                sr = SciMLBase.solve(pr, alg; kw...)
                sc = SciMLBase.solve(pc, alg; kw...)
                @test SciMLBase.successful_retcode(sr)
                @test maximum(abs, sr.u[end] - sc.u[end]) < 1.0e-9

                push!(bytes_csr, _solve_bytes(pr, alg; kw...))
                push!(bytes_csc, _solve_bytes(pc, alg; kw...))
            end
            # linear in the dofs (4x here, bound 6x), and no dearer than the CSC backend
            @test bytes_csr[2] / bytes_csr[1] < 6
            @test bytes_csr[2] / bytes_csc[2] < 1.5
        end
    end

    @testset "ODE handoff: CSC copies (#677)" begin
        pr, sd = _heat_problem(csr_backend(), 41)
        pc, _ = _heat_problem(Bramble.backend(), 41)
        @test mass_matrix(sd) isa SparseMatrixCSR
        @test Bramble.jacobian_prototype(sd) isa SparseMatrixCSR
        @test pr.f.mass_matrix isa SparseMatrixCSC
        @test pr.f.jac_prototype isa SparseMatrixCSC
        @test pr.f.mass_matrix == pc.f.mass_matrix
        @test pr.f.jac_prototype == pc.f.jac_prototype
        @test rowvals(pr.f.jac_prototype) == rowvals(pc.f.jac_prototype)

        # a caller's own CSR prototype is converted too, a CSC one passed through as is
        proto = Bramble.jacobian_prototype(sd)
        f = Bramble._ode_function(sd; jac_prototype = proto)
        @test f.jac_prototype isa SparseMatrixCSC
        @test f.jac_prototype == proto
        cproto = sparse(proto)
        @test Bramble._ode_function(sd; jac_prototype = cproto).jac_prototype === cproto

        # `jacobian = nothing`: the solver builds a sparse Jacobian from the CSC pattern
        pn = ode_problem(sd, zeros(size(proto, 1)), (0.0, 0.1); jacobian = nothing)
        @test pn.f.jac === nothing
        sn = SciMLBase.solve(pn, FBDF(); reltol = 1.0e-8, abstol = 1.0e-10)
        @test SciMLBase.successful_retcode(sn)
        @test issparse(_solver_matrices(pn, FBDF()).J)
    end

    # The backend only builds `SparseMatrixCSR{1,T,Int}`, so no solve reaches a zero-based or
    # `Int32` CSR: the method is checked on them directly. Its values come out right through
    # the generic path too (6 kB at n = 101), so only the 0-byte check tells them apart.
    @testset "_negate_into!: CSC from CSR (#677)" begin
        Random.seed!(677)
        n = 101
        S = spdiagm(-1 => rand(n - 1), 0 => rand(n), 2 => rand(n - 2))
        for (Bi, Ti) in ((1, Int), (1, Int32), (0, Int), (0, Int32))
            A = _csr_of(S, Val(Bi), Ti)
            @test typeof(A) === SparseMatrixCSR{Bi, Float64, Ti}
            @test Matrix(A) == Matrix(S)
            J = copy(S)
            nonzeros(J) .= 0.0
            @test Bramble._negate_into!(J, A) === J
            @test J == -S
            @test _negate_bytes(J, A) == 0
        end

        # a pattern the CSC cache does not store (same nnz): the generic copy answers
        A = _csr_of(sparse([1, 2, 2], [1, 1, 2], [1.0, 2.0, 3.0], 2, 2), Val(1), Int)
        J = sparse([1, 1, 2], [1, 2, 2], [9.0, 9.0, 9.0], 2, 2)
        @test nnz(J) == nnz(A)
        @test Bramble._negate_into!(J, A) === J
        @test Matrix(J) == [-1.0 0.0; -2.0 -3.0]
    end

    # `jacobian!` on `jacobian_prototype(sd)` itself, a CSR copy of the operator, used to
    # throw from `SparseMatrixCSR`'s `setindex!` through the generic copy (#682).
    @testset "_negate_into!: CSR from CSR (#682)" begin
        _, sr = _heat_problem(csr_backend(), 41)
        _, sc = _heat_problem(Bramble.backend(), 41)
        u = rand(size(mass_matrix(sr), 1))
        Jr = Bramble.jacobian_prototype(sr)
        @test Bramble.jacobian!(Jr, sr, u, nothing, 0.0) === Jr
        @test Jr isa SparseMatrixCSR
        Jc = Bramble.jacobian!(Bramble.jacobian_prototype(sc), sc, u, nothing, 0.0)
        @test nnz(Jr) == nnz(Jc)
        @test Matrix(Jr) == Matrix(Jc)

        Random.seed!(682)
        n = 101
        S = spdiagm(-1 => rand(n - 1), 0 => rand(n), 2 => rand(n - 2))
        for (Bi, Ti) in ((1, Int), (1, Int32), (0, Int), (0, Int32))
            A = _csr_of(S, Val(Bi), Ti)
            J = copy(A)
            J.nzval .= 0.0
            @test Bramble._negate_into!(J, A) === J
            @test Matrix(J) == -Matrix(S)
            @test _negate_bytes(J, A) == 0

            # a wider pattern storing every entry of `A`: its extra entries come out zero
            W = _csr_of(S + spdiagm(1 => ones(n - 1)), Val(Bi), Ti)
            W.nzval .= 9.0
            @test Bramble._negate_into!(W, A) === W
            @test Matrix(W) == -Matrix(S)

            # a pattern missing an entry of `A` is refused by name, not by `setindex!`
            N = _csr_of(spdiagm(-1 => ones(n - 1), 0 => ones(n)), Val(Bi), Ti)
            err = try
                Bramble._negate_into!(N, A)
                nothing
            catch e
                e
            end
            @test err isa ArgumentError
            @test occursin("entry (1, 3)", sprint(showerror, err))

            # `A`'s `rowptr` and nnz but row 1 stores columns 1, 2 where `A` has 1, 3: only
            # `colval` tells the patterns apart, and (1, 3) is refused by name
            cv = copy(A.colval)
            cv[2] = Ti(2 - (1 - Bi))
            R = SparseMatrixCSR{Bi}(n, n, copy(A.rowptr), cv, fill(9.0, length(cv)))
            @test R.rowptr == A.rowptr && R.colval != A.colval
            err = try
                Bramble._negate_into!(R, A)
                nothing
            catch e
                e
            end
            @test err isa ArgumentError
            @test occursin("entry (1, 3)", sprint(showerror, err))
        end
    end

    # `semidiscretize_rhs` checks the mass matrix is diagonal. A CSR mass matrix took the
    # generic n² method; the extension's walks the stored entries (gpena/Bramble.jl#1008).
    @testset "CSR mass diagonal check (#1008)" begin
        function rhs_sd(be, n; mass = nothing)
            Ω = mesh(domain(interval(0.0, 1.0) × interval(0.0, 1.0)), (n, n), (true, true); backend = be)
            W = gridspace(Ω)
            a = form(W, W, (u, v) -> inner₊(∇ₕ(u), ∇ₕ(v)))
            l = form(W, v -> innerₕ(Bramble.Rₕ(W, x -> 1 + x[1] * x[2]), v))
            return mass === nothing ? semidiscretize(a, l) : semidiscretize(a, l; mass = mass(W))
        end
        csc, csr = Bramble.backend(), csr_backend()
        sd_csr = rhs_sd(csr, 9)
        @test mass_matrix(sd_csr) isa SparseMatrixCSR
        @test parentmodule(which(Bramble._diagonal_or_throw, Tuple{typeof(mass_matrix(sd_csr))})) !== Bramble

        # same right-hand side as the CSC backend
        u = sin.(1.0:81.0)
        du = map((csc, csr)) do be
            f = Bramble.semidiscretize_rhs(rhs_sd(be, 9))
            out = zeros(81)
            f(out, u, nothing, 0.3)
            out
        end
        @test du[1] ≈ du[2] rtol = 1.0e-13

        # the diagonal read off both index bases, and the inverse is built from it
        M = sparse(Diagonal([2.0, 3.0, 5.0]))
        for Bi in (0, 1), Ti in (Int32, Int)

            @test Bramble._diagonal_or_throw(_csr_of(M, Val(Bi), Ti)) == [2.0, 3.0, 5.0]
        end

        # a coupled mass matrix: same error and message as the CSC backend, naming the first
        # column holding an off-diagonal entry
        coupled(W) = form(W, W, (u, v) -> innerₕ(Bramble.D₋ₓ(u), Bramble.Mₓ(v)))
        errs = map(be -> try
                Bramble.semidiscretize_rhs(rhs_sd(be, 9; mass = coupled))
                nothing
            catch e
                e
            end, (csc, csr))
        @test errs[1] isa ArgumentError
        @test errs[2] isa ArgumentError
        @test errs[1].msg == errs[2].msg

        S = sparse([1, 3, 2, 3, 3], [1, 1, 2, 2, 3], [1.0, 4.0, 2.0, 5.0, 3.0], 3, 3)
        for Bi in (0, 1)
            err = try
                Bramble._diagonal_or_throw(_csr_of(S, Val(Bi), Int))
            catch e
                e
            end
            @test err isa ArgumentError
            @test err.msg ==
                  "semidiscretize_rhs requires a diagonal mass matrix; column 1 of " *
                  "the assembled `mass` form has an off-diagonal entry."
            @test err.msg == try
                Bramble._diagonal_or_throw(S)
            catch e
                e.msg
            end
        end
    end

    # sparse_factorize still rejects non-CSR, non-CSC types.
    @testset "other matrix types rejected" begin
        # A dense `Matrix` has no `sparse_factorize` or `pde_solve` method, with this
        # extension loaded as without it: it only adds methods for a `SparseMatrixCSR`.
        @test_throws MethodError sparse_factorize(rand(4, 4))
        @test_throws MethodError pde_solve(rand(4, 4), rand(4))
    end

    # A raw CSR matrix used to land on the dense `AbstractMatrix` method, which factors it
    # with dense `cholesky`/`lu` (gpena/Bramble.jl#1047). The extension's method converts
    # to CSC, so it reaches `libSparse` on macOS and the macOS guard elsewhere.
    @testset "accelerate_factorize on a raw CSR matrix" begin
        A = sparsecsr([1, 2, 2], [1, 1, 2], [2.0, 1.0, 3.0], 2, 2)
        @test parentmodule(which(accelerate_factorize, Tuple{typeof(A)})) !== Bramble
        if WITH_ACCELERATE
            fact = accelerate_factorize(A)
            @test fact isa Bramble.AccelerateFactorization
            @test fact \ [1.0, 2.0] ≈ Matrix(A) \ [1.0, 2.0]
        elseif !Sys.isapple()
            @test_throws ArgumentError accelerate_factorize(A)
        end
    end
end

end # module
