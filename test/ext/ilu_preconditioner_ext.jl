module ExtILUPreconditionerTests

using Test
using Bramble
using Bramble: ILU0Preconditioner
using SciMLBase: LinearProblem, solve
using LinearSolve: KrylovJL_GMRES
using LinearAlgebra: ldiv!, norm, issymmetric
using SparseMatricesCSR: SparseMatrixCSR

# The factors of `ilu_preconditioner` are tested against dense references in
# test/solvers/ilu_preconditioner.jl. This file covers what needs LinearSolve and SciMLBase,
# where `BrambleSciMLExt`'s `preconditioner = :ilu0` reaches the same object through `solve`:
# the matrix and `BilinearForm` methods agree, `ldiv!` works, `preconditioner = :ilu0` reaches
# the right answer, and GMRES needs far fewer iterations on a convection-dominated system with
# ILU(0) than without (#244, #255). AMG does not converge there at all.
#
# `Bramble.domain`/`Bramble.mesh`/`Bramble.element` are qualified throughout for the reason
# meshes_ext.jl gives: every ext file is included into the same `Main`, and other ext test
# files already bind unqualified `domain`/`mesh`/`element` to Meshes.jl's versions.

# Diffusion `1e-2` against unit advection in both directions -- the convection-dominated
# regime gpena/Bramble.jl#244 measured (90x90 grid, diffusion 1e-2, unit advection): far from
# an M-matrix, exactly where classical AMG stops converging and ILU(0) does not. The
# convective term is `inner₊(Mₕ(u), ∇ₕ(v))`, the same SBP-staggered discretization
# `docs/src/examples/convection_diffusion_linear.jl` uses, not a bare forward difference: an
# unstable (downwind) discretization of the advection term leaves the assembled matrix so far
# from diagonally dominant that ILU(0) itself breaks down (a one-shot application inflated a
# unit-norm residual by 3e5x, measured while building this test), which is a discretization
# bug, not a fact about ILU(0) -- `#244`'s own measurement used a stable discretization.
function _convection_diffusion_2d(n; eps = 1.0e-2, kwargs...)
    Ωd = Bramble.domain(Bramble.interval(0.0, 1.0) × Bramble.interval(0.0, 1.0))
    Ωₕ = Bramble.mesh(Ωd, (n, n), (true, true); kwargs...)
    Wₕ = gridspace(Ωₕ)
    a = form(Wₕ, Wₕ, (u, v) -> eps * inner₊(∇ₕ(u), ∇ₕ(v)) + inner₊(Mₕ(u), ∇ₕ(v)))
    fₕ = Bramble.element(Wₕ)
    # `exp(x + y)` as the source density: broadband spectral content, the same reasoning
    # test/ext/algebraicmultigrid_ext.jl gives for its own right-hand side -- not a
    # manufactured solution (nothing here is compared against one), only smooth data.
    avgₕ!(fₕ, x -> exp(x[1] + x[2]))
    l = form(Wₕ, v -> innerₕ(fₕ, v))
    bcs = dirichlet_constraints(Ωd, :boundary => (x -> exp(x[1] + x[2])))
    return a, l, bcs
end

# GMRES iteration count for one convection-dominated system, with and without ILU(0), solved
# with the low-level LinearProblem/Pl path so `sol.iters` is visible (the high-level `solve(a,
# l; ...)` convenience unwraps straight to a VectorElement, further down).
function _gmres_iters(a, l, bcs; preconditioned::Bool)
    A, F = assemble(a, l; dirichlet = bcs, symmetrize = false)
    prob = LinearProblem(A, F)
    sol = if preconditioned
        P = ilu_preconditioner(A)
        solve(prob, KrylovJL_GMRES(); Pl = P, reltol = 1e-10, abstol = 1e-10)
    else
        solve(prob, KrylovJL_GMRES(); reltol = 1e-10, abstol = 1e-10)
    end
    return sol.iters
end

@testset "ILU(0) preconditioner" begin
    a, l, bcs = _convection_diffusion_2d(40)
    A, F = assemble(a, l; dirichlet = bcs, symmetrize = false)
    @test !issymmetric(A)

    @testset "ilu: matrix and form methods agree" begin
        P_matrix = ilu_preconditioner(A)
        @test P_matrix isa ILU0Preconditioner

        # `assemble(a; dirichlet = ...)` alone does not symmetrize (solvers/amg_preconditioner.jl
        # documents why `BilinearForm` methods here match that default) -- for an already
        # unsymmetric convection-dominated form the two matrices coincide exactly.
        P_form = ilu_preconditioner(a; dirichlet = :boundary)
        A_unsym = assemble(a; dirichlet = :boundary)
        @test P_form.nzval == ilu_preconditioner(A_unsym).nzval
    end

    @testset "ilu: preconditioner supports ldiv!" begin
        P = ilu_preconditioner(A)
        n = size(A, 1)

        x = fill(1.0, n)
        y = similar(x)
        ldiv!(y, P, x)
        @test all(isfinite, y)
        @test length(y) == n
        @test norm(y) > 0

        # In-place single-argument ldiv! form.
        b = copy(x)
        ldiv!(P, b)
        @test b ≈ y

        # A `VectorElement` destination is an `AbstractVector`, so it takes the same method.
        uₕ_pc = element(Bramble.trial_space(a))
        @test ldiv!(uₕ_pc, P, x) === uₕ_pc
        @test parent(uₕ_pc) ≈ y
    end

    # Passing preconditioner = :ilu0 to solve must reach the direct-solver answer.
    @testset "ilu: solve matches direct solve" begin
        expected = A \ F

        uₕ = solve(a, l; dirichlet = bcs, solver = KrylovJL_GMRES(), preconditioner = :ilu0)
        @test uₕ isa Bramble.VectorElement
        @test parent(uₕ)≈expected atol=1e-6 rtol=1e-6

        # An already-built operator is accepted as-is, not only the `:ilu0` symbol.
        P = ilu_preconditioner(A)
        uₕ_P = solve(a, l; dirichlet = bcs, solver = KrylovJL_GMRES(), preconditioner = P)
        @test parent(uₕ_P)≈expected atol=1e-6 rtol=1e-6

        # `nothing` (default) leaves the solve unpreconditioned, still correct.
        uₕ_none = solve(a, l; dirichlet = bcs, solver = KrylovJL_GMRES())
        @test parent(uₕ_none)≈expected atol=1e-6 rtol=1e-6
    end

    # A `csr_backend()` form assembles a `SparseMatrixCSR`, which the row engine factors as it
    # is. Both entry points match the CSC run on the same uniform mesh (uniform so the two
    # meshes are point-identical).
    @testset "ilu: CSR backend form" begin
        a_csr, l_csr, bcs_csr = _convection_diffusion_2d(17; backend = csr_backend())
        a_csc, l_csc, bcs_csc = _convection_diffusion_2d(17)
        A_csr = assemble(a_csr; dirichlet = :boundary)
        @test A_csr isa SparseMatrixCSR

        P_csc = ilu_preconditioner(a_csc; dirichlet = :boundary)
        P_matrix = ilu_preconditioner(A_csr)
        @test P_matrix isa Bramble.ILU0RowPreconditioner
        @test Bramble._ilu_matrix(P_matrix) == Bramble._ilu_matrix(P_csc)
        # the form method reaches the CSR matrix method too: no CSC copy under `CpuSerial`
        P_csr = ilu_preconditioner(a_csr; dirichlet = :boundary)
        @test P_csr isa Bramble.ILU0RowPreconditioner
        @test !(P_csr isa ILU0Preconditioner)
        @test Bramble._ilu_matrix(P_csr) == Bramble._ilu_matrix(P_csc)

        u_csr = solve(a_csr, l_csr; dirichlet = bcs_csr, solver = KrylovJL_GMRES(),
            preconditioner = :ilu0, reltol = 1e-12, abstol = 1e-14)
        u_csc = solve(a_csc, l_csc; dirichlet = bcs_csc)
        @test parent(u_csr)≈parent(u_csc) rtol=1e-8
    end

    # On a convection-dominated system GMRES needs far fewer iterations with ILU(0).
    @testset "ilu: fewer GMRES iterations" begin
        # #255's acceptance criterion: fewer iterations than unpreconditioned GMRES -- an
        # iteration-count assertion, not a timing claim, per bramble-verification.
        a2, l2, bcs2 = _convection_diffusion_2d(60)
        ilu_iters = _gmres_iters(a2, l2, bcs2; preconditioned = true)
        plain_iters = _gmres_iters(a2, l2, bcs2; preconditioned = false)

        @test ilu_iters < plain_iters
        # #244 measured an ~11x reduction (179 -> 18 iterations) on a similar system; measured
        # here (60x60 grid): 14 vs 131, a ~9.4x reduction -- require a substantial margin, not
        # just "fewer by one", set safely below the measured ratio rather than at it.
        @test plain_iters > 5 * ilu_iters
    end
end

end # module
