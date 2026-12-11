# ic_preconditioner_ext.jl
#
# `ic_preconditioner` through LinearSolve and SciMLBase; the core checks are in
# test/solvers/ic_preconditioner.jl.
module ExtICPreconditionerTests

using Test
using Bramble
using Bramble: IC0Preconditioner
using ..TestUtils: WITH_3D_TESTS, random_mesh
using SciMLBase: LinearProblem, solve
using LinearSolve: KrylovJL_CG
using LinearAlgebra: ldiv!, norm

# What needs LinearSolve and SciMLBase: `KrylovJL_CG` accepts `ic_preconditioner` as `Pl`, the
# solution matches a direct solve, and CG takes far fewer iterations with IC(0) than with
# nothing or with Jacobi, as `ilu_preconditioner_ext.jl` shows for GMRES. IC(0) and ILU(0) are
# the same operator on a symmetric matrix, so their counts agree.
#
# Iteration counts are deterministic for a seeded mesh, so the bounds need no timing spread.
# They were measured with `KrylovJL_CG` at reltol 1e-8 on the systems below, and each bound
# sits at half the measured ratio or less (measured: Jacobi over IC(0) 6.0 at 65 x 65 and 4.0
# at 17^3, none over IC(0) 22.0 and 12.4, IC(0) over ILU(0) 1.0 in both).

# Variable-coefficient Poisson, `-∇⋅(κ ∇u) = f` with `κ = 1 + 10 x y`, on a non-uniform mesh
# with homogeneous Dirichlet conditions, symmetrized so that IC(0) accepts it.
function _poisson_system(ns)
    Wₕ = gridspace(random_mesh(ns))
    κ = Rₕ(Wₕ, x -> 1.0 + 10.0 * x[1] * x[2])
    a = form(Wₕ, Wₕ, (u, v) -> inner₊(κ * ∇ₕ(u), ∇ₕ(v)))
    l = form(Wₕ, v -> innerₕ(x -> 1.0 + x[1], v))
    A, F = assemble(a, l; dirichlet = :boundary => (x -> 0.0), symmetrize = true)
    return a, A, F
end

# `sol.iters` is only visible through the low-level `LinearProblem`/`Pl` path.
function _cg(A, F, P = nothing)
    kwargs = (; reltol = 1.0e-8, abstol = 1.0e-14, maxiters = 10_000)
    prob = LinearProblem(A, F)
    return P === nothing ? solve(prob, KrylovJL_CG(); kwargs...) : solve(prob, KrylovJL_CG(); Pl = P, kwargs...)
end

function _check_iterations(ns)
    a, A, F = _poisson_system(ns)
    P_ic = ic_preconditioner(A)
    @test P_ic isa IC0Preconditioner

    sol_ic = _cg(A, F, P_ic)
    sol_none = _cg(A, F)
    sol_jacobi = _cg(A, F, jacobi_preconditioner(a; dirichlet = :boundary))
    sol_ilu = _cg(A, F, ilu_preconditioner(A))

    # every solve reaches the same answer, so the counts compare like with like
    expected = A \ F
    for sol in (sol_ic, sol_none, sol_jacobi, sol_ilu)
        @test norm(sol.u - expected) <= 1.0e-6 * norm(expected)
    end

    @test 2 * sol_ic.iters <= sol_jacobi.iters
    @test 6 * sol_ic.iters <= sol_none.iters
    @test sol_ic.iters <= 1.1 * sol_ilu.iters

    # the form method factors the same symmetrized matrix
    P_form = ic_preconditioner(a; dirichlet = :boundary)
    @test _cg(A, F, P_form).iters == sol_ic.iters
    return nothing
end

@testset "IC(0) preconditioner" begin
    # `L` is the lower factor, so `L Lᵀ y = F` says `y` is the solve, not only finite or equal
    # across the three entry points.
    @testset "ic: ldiv! solves L Lᵀ y = F" begin
        _, A, F = _poisson_system((17, 17))
        P = ic_preconditioner(A)
        L = Bramble._ic_matrix(P)
        y = similar(F)
        @test ldiv!(y, P, F) === y
        @test L * (L' * y)≈F rtol=1.0e-10
        z = copy(F)
        @test ldiv!(P, z) === z
        @test L * (L' * z)≈F rtol=1.0e-10
        @test z ≈ y
        w = P \ F
        @test L * (L' * w)≈F rtol=1.0e-10
        @test w ≈ y
    end

    @testset "ic: CG iterations, 65 x 65" begin
        _check_iterations((65, 65))
    end

    # The 3D case runs nightly (`slow`), as `unit` builds no 3D meshes.
    WITH_3D_TESTS && @testset "ic: CG iterations, 17^3" begin
        _check_iterations((17, 17, 17))
    end
end

end # module
