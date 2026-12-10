module ExtSciMlExtTests

using Test
using Bramble
using Bramble: ode_function
using Bramble: jacobian_prototype, mass_matrix, operator_matrix, semidiscretize_rhs
using SparseArrays
using LinearAlgebra: mul!, I as Identity
using SciMLBase: SciMLBase, ODEProblem, LinearProblem, NonlinearProblem, solve
using OrdinaryDiffEqBDF: FBDF, QNDF
using OrdinaryDiffEqRosenbrock: Rodas5P
using OrdinaryDiffEqTsit5: Tsit5
using ..TestUtils: _heat_uex, _sciml_setup
using NonlinearSolve: NewtonRaphson
using ADTypes: AutoFiniteDiff, AutoForwardDiff
using ForwardDiff: ForwardDiff
using DifferentiationInterface: DifferentiationInterface
using WriteVTK: WriteVTK
using LightXML: parse_file, root, find_element, child_elements, attribute, free

# Every `NewtonRaphson` below names its Jacobian backend. Left to choose, NonlinearSolve
# picks the Polyester-threaded ForwardDiff backend whenever that package is loaded (the
# `full` group once did), and Polyester's closure path fails on the macOS CI runners with
# "closures are not supported on this platform" -- two errors in every Weekly macOS leg
# since v3.4.0, from a choice that depends on which packages happen to be loaded.
const _NEWTON = NewtonRaphson(; autodiff = AutoForwardDiff())
using LinearSolve: KrylovJL_GMRES, LUFactorization
using SparseMatricesCSR: SparseMatrixCSR
using AlgebraicMultigrid: AlgebraicMultigrid
using ThreadTeams: ThreadTeams
using ..TestUtils: _graded_mesh

# A user struct as `p`, for the widening test: it has no element type to widen from.
struct _ParamsG
    g::Float64
end

# A preconditioner that records what `solve` hands `_preconditioner_operator`: the stored
# matrix and the policy, which no solution value can show (every engine gives the same bits).
struct _OperatorProbe
    seen::Base.RefValue{Any}
end
const _SciMLExt = Base.get_extension(Bramble, :BrambleSciMLExt)
function _SciMLExt._preconditioner_operator(
        p::_OperatorProbe, A::AbstractMatrix, policy::Bramble.ExecutionPolicy)
    p.seen[] = (A, policy)
    return nothing
end

# BrambleSciMLExt: the `ODEFunction`/`ODEProblem`/`LinearProblem` wrapping of a
# `Semidiscretization`. The semidiscretisation itself is covered without any solver package
# in test/form/semidiscrete.jl, and its orders through these wrappers in
# test/convergence/heat_1d.jl -- what is left to check here is that the pieces reach
# SciMLBase intact and that a stiff solver actually steps the differential-algebraic system
# to the right answer.
#
# Lives in the "ext" group, so `OrdinaryDiffEq*` is precompiled only when that group runs
# and never on the default push CI.
#
# `Bramble.domain`/`Bramble.interval`/`Bramble.mesh`/`Bramble.element` are qualified
# throughout for the reason meshes_ext.jl gives: every ext file is included into the same
# `Main`, where `Meshes.jl` has its own `domain`/`mesh`/`element`.

@testset "BrambleSciMLExt" begin
    Ωₕ, Wₕ, I, a, l, sd = _sciml_setup(21)
    n = ndofs(Wₕ)

    # ode_function carries the mass matrix, Jacobian and sparsity pattern.
    @testset "ode_function: mass, Jacobian, pattern" begin
        f = ode_function(sd)
        @test f isa SciMLBase.ODEFunction
        @test f.mass_matrix == mass_matrix(sd)
        @test f.jac_prototype == operator_matrix(sd)

        # The Jacobian closure fills its argument with -A.
        J = jacobian_prototype(sd)
        f.jac(J, zeros(n), nothing, 0.0)
        @test J == -operator_matrix(sd)

        # `jacobian = nothing` leaves `jac` unset, for a solver to build one by AD instead.
        @test ode_function(sd; jacobian = nothing).jac === nothing

        # A caller-supplied prototype is passed through untouched.
        proto = spdiagm(0 => ones(n))
        @test ode_function(sd; jac_prototype = proto).jac_prototype === proto

        # `tgrad = nothing` leaves the field unset, for SciML to build ∂f/∂t by AD instead.
        @test ode_function(sd).tgrad === nothing

        # The plain SciML signature `(dT, u, p, t)` is passed straight through.
        plain_tgrad(dT, u, p, t) = fill!(dT, t)
        f_plain = ode_function(sd; tgrad = plain_tgrad)
        dT = zeros(n)
        f_plain.tgrad(dT, zeros(n), nothing, 2.0)
        @test all(==(2.0), dT)

        # The Bramble-aware signature `(dT, sd, u, p, t)` closes over `sd`.
        aware_tgrad(dT, sd, u, p, t) = fill!(dT, ndofs(space(sd)))
        f_aware = ode_function(sd; tgrad = aware_tgrad)
        fill!(dT, 0.0)
        f_aware.tgrad(dT, zeros(n), nothing, 2.0)
        @test all(==(n), dT)

        # Arguments typed on the Bramble-aware form still read as five-argument, and typed
        # plain arguments as four-argument.
        typed_aware(dT::AbstractVector, sd::Bramble.Semidiscretization, u, p, t::Real) = fill!(dT, 2.0)
        fill!(dT, 0.0)
        ode_function(sd; tgrad = typed_aware).tgrad(dT, zeros(n), nothing, 2.0)
        @test all(==(2.0), dT)
        typed_plain(dT::AbstractVector, u, p, t::Real) = fill!(dT, 3.0)
        fill!(dT, 0.0)
        ode_function(sd; tgrad = typed_plain).tgrad(dT, zeros(n), nothing, 2.0)
        @test all(==(3.0), dT)

        # A `tgrad` taking neither arity is refused, with both signatures named.
        wrong_arity(dT) = dT
        err = try
            ode_function(sd; tgrad = wrong_arity)
        catch e
            e
        end
        @test err isa ArgumentError
        msg = sprint(showerror, err)
        @test occursin("tgrad", msg)
        @test occursin("(dT, u, p, t)", msg)
        @test occursin("(dT, sd, u, p, t)", msg)

        # The two-form method builds the semidiscretisation on the way.
        @test ode_function(a, l; dirichlet = :boundary) isa SciMLBase.ODEFunction

        # A literal `reassemble` must reach `semidiscretize` as a constant through the
        # forwarded keywords, or the `Val` it becomes leaves the type a `UnionAll` (#981).
        g(a, l) = ode_function(a, l; dirichlet = :boundary, reassemble = true)
        R = only(Base.return_types(g, (typeof(a), typeof(l))))
        @test isconcretetype(R)
        @test R === typeof(g(a, l))
    end

    # ode_problem keeps the time domain and a copied, consistent u₀.
    @testset "ode_problem: tspan and copied u₀" begin
        bcs = dirichlet_constraints(Ωₕ, I, :boundary => (x, t) -> 5 + t)
        sd_bc = semidiscretize(a, l; dirichlet = bcs)

        u₀ = Rₕ(Wₕ, x -> 3.0)
        before = copy(parent(u₀))
        prob = ode_problem(sd_bc, u₀, I)

        @test prob isa ODEProblem
        @test prob.tspan == (0.0, 1.0)
        # A `CartesianProduct{1}` and a plain tuple name the same time domain.
        @test ode_problem(sd_bc, u₀, (0.0, 1.0)).tspan == prob.tspan

        @test parent(u₀) == before                      # u₀ is never mutated
        @test prob.u0 !== parent(u₀)
        @test prob.u0[1] ≈ 5.0 && prob.u0[n] ≈ 5.0      # made consistent at t₀
        @test prob.u0[5] ≈ 3.0                          # interior untouched

        # A plain vector works as the initial condition too.
        @test ode_problem(sd_bc, fill(3.0, n), I).u0[1] ≈ 5.0
        @test ode_problem(a, l, u₀, I; dirichlet = bcs).u0[1] ≈ 5.0
    end

    # The problem type is concrete at the call site, on the default path and with a Type
    # `specialize`: `ODEFunction{true}` fixes `iip` at compile time, and constprop carries a
    # literal `specialize` through the keyword NamedTuple. Every value enters the closure as
    # an argument, so inference sees types and not constants.
    @testset "ode_problem: concrete inferred type" begin
        u₀ = Rₕ(Wₕ, x -> sinpi(x[1]))
        default_closure(sd, u₀, I) = ode_problem(sd, u₀, I)
        full_closure(sd, u₀, I) = ode_problem(
            sd, u₀, I; p = [0.7], specialize = SciMLBase.FullSpecialize
        )
        argtypes = (typeof(sd), typeof(u₀), typeof(I))

        R_default = only(Base.return_types(default_closure, argtypes))
        @test isconcretetype(R_default)
        @test R_default === typeof(default_closure(sd, u₀, I))

        R_full = only(Base.return_types(full_closure, argtypes))
        @test isconcretetype(R_full)
        prob = full_closure(sd, u₀, I)
        @test R_full === typeof(prob)
        @test SciMLBase.specialization(prob.f) === SciMLBase.FullSpecialize
        @test prob.f.f isa Bramble.Semidiscretization

        # The two-form call leaves `reassemble` at its default: the literal must fold
        # into `Val(false)` for the problem type to be concrete.
        forms_closure(a, l, u₀, I) = ode_problem(a, l, u₀, I; dirichlet = :boundary)
        forms_args = (typeof(a), typeof(l), typeof(u₀), typeof(I))
        R_forms = only(Base.return_types(forms_closure, forms_args))
        @test isconcretetype(R_forms)
        @test R_forms === typeof(forms_closure(a, l, u₀, I))
    end

    @testset "ode_problem: p reaches residual" begin
        # `θ` scales the boundary value and its rate, `(x, t, θ) -> θ[1] + θ[2] * t`, threaded
        # through the residual's own `p`, so a Dirichlet
        # condition sees the ODEProblem's parameter.
        bcs = dirichlet_constraints(Ωₕ, I, :boundary => (x, t, θ) -> θ[1] + θ[2] * t)
        sd_p = semidiscretize(a, l; dirichlet = bcs)
        u₀ = Rₕ(Wₕ, x -> 0.0)
        θ = (1.0, 2.0)

        prob = ode_problem(sd_p, u₀, I; p = θ)
        @test prob.p === θ
        @test prob.u0[1] ≈ 1.0 && prob.u0[n] ≈ 1.0   # dirichlet_bc!'s own consistency step used θ too

        sol = solve(prob, FBDF())
        @test SciMLBase.successful_retcode(sol)
        @test sol.u[end][1] ≈ θ[1] + θ[2] * sol.t[end]
        @test sol.u[end][n] ≈ θ[1] + θ[2] * sol.t[end]

        # A different θ at the same problem reaches a different trajectory -- confirms θ is
        # read fresh from `p` on every residual call, not captured once at `ode_problem` time.
        sol2 = solve(ode_problem(sd_p, u₀, I; p = (0.0, 1.0)), FBDF())
        @test sol2.u[end][1] ≈ sol2.t[end]

        # Omitting `p` on a non-parametric problem is unchanged: `NullParameters`, not an
        # error, exactly as before `p` reached anything.
        bcs_t = dirichlet_constraints(Ωₕ, I, :boundary => (x, t) -> 1 + t)
        sd_t = semidiscretize(a, l; dirichlet = bcs_t)
        @test ode_problem(sd_t, u₀, I).p isa SciMLBase.NullParameters

        # A `p` of `ForwardDiff.Dual`s reaches the copied u₀: it is widened to hold the
        # `p`-dependent boundary values, so the derivative through `ode_problem` is exact.
        sd_d = semidiscretize(a, l; dirichlet = bcs)
        z = zeros(n)
        @test DifferentiationInterface.gradient(
            θ -> ode_problem(sd_d, z, I; p = θ).u0[1], AutoForwardDiff(), [1.0, 2.0]
        ) == [1.0, 0.0]
        @test DifferentiationInterface.gradient(
            θ -> ode_problem(sd_d, z, I; p = θ).u0[n], AutoForwardDiff(), [1.0, 2.0]
        ) == [1.0, 0.0]

        # The widening is for a non-float `p` only: a `Float32` u₀ with a `Float64` `p`
        # stays `Float32`, and a `Float64` u₀ with a `Float32` `p` stays `Float64`.
        @test eltype(ode_problem(sd_d, zeros(Float32, n), I; p = [1.0, 2.0]).u0) ===
              Float32
        @test eltype(ode_problem(sd_d, z, I; p = Float32[1, 2]).u0) === Float64
    end

    # The widening follows the element type of any `p`, not only an array's: a tuple, a
    # named tuple, a scalar and a nested tuple carrying `Dual`s reach `u0` on a non-uniform
    # mesh, and a `p` with no element type (a struct, `NullParameters`) leaves it as it was.
    @testset "ode_problem: u0 widens to p eltype" begin
        Bramble._seed_mesh1d_rng!(1234)
        Ωₙ = try
            Bramble.mesh(Bramble.domain(Bramble.interval(0.0, 1.0)), 11, false)
        finally
            Bramble._unseed_mesh1d_rng!()
        end
        Wₙ = gridspace(Ωₙ)
        aₙ = form(Wₙ, Wₙ, (u, v) -> inner₊(∇ₕ(u), ∇ₕ(v)))
        lₙ = form(Wₙ, v -> innerₕ(x -> 1.0, v))
        sdₙ(g) = semidiscretize(
            aₙ, lₙ; dirichlet = dirichlet_constraints(Ωₙ, I, :boundary => g)
        )
        sd_v = sdₙ((x, t, θ) -> θ[1] + θ[2] * t)
        sd_s = sdₙ((x, t, θ) -> θ + t)
        z = zeros(ndofs(Wₙ))
        d(sd, mk) = ForwardDiff.derivative(
            s -> ode_problem(sd, z, I; p = mk(s)).u0[1], 1.0
        )
        @test d(sd_v, s -> [s, 2.0]) == 1.0
        @test d(sd_v, s -> (s, 2.0)) == 1.0
        @test d(sd_v, s -> (g0 = s, r = 2.0)) == 1.0
        @test d(sd_s, s -> s) == 1.0
        @test d(sd_v, s -> ((s, 2.0), 3.0)[1]) == 1.0

        # The last boundary point is widened too, and the value is the primal one.
        u0 = ode_problem(sd_v, z, I; p = (3.0, 2.0)).u0
        @test u0[1] == 3.0 && u0[end] == 3.0
        @test eltype(ode_problem(sd_v, z, I; p = (1.0, 2.0)).u0) === Float64
        @test eltype(ode_problem(sd_v, Float32.(z), I; p = (1.0, 2.0)).u0) === Float32
        @test eltype(ode_problem(sd_s, z, I; p = 1.0).u0) === Float64

        sd_g = sdₙ((x, t, θ) -> θ.g + t)
        @test eltype(ode_problem(sd_g, z, I; p = _ParamsG(1.0)).u0) === Float64
        @test eltype(ode_problem(sdₙ((x, t) -> 5 + t), z, I).u0) === Float64
    end

    # `semidiscretize_rhs`: the point of folding `M⁻¹` in ahead of
    # time is reaching solvers that cannot touch a mass matrix at all -- `Tsit5` is one, and
    # is checked to actually reject `sd`'s own `ODEProblem` below, not just to work on
    # `rhs`'s. Agreement against a mass-matrix-aware `Rodas5P` solve of the same system is
    # to solver tolerance, not literal bit-exactness: the two formulations reach the answer
    # through different floating-point operations (`M \ (F - Au)` inside the stepper vs.
    # `M⁻¹` pre-multiplied), so they need not land on the identical last bit.
    # The matrix-free explicit right-hand side reaches solvers ode_problem(sd, ...) cannot.
    @testset "semidiscretize_rhs: matrix-free" begin
        sd_free = semidiscretize(a, l)
        @test sd_free.constraints isa Bramble.NoConstraints
        rhs = semidiscretize_rhs(sd_free)

        u₀ = Rₕ(Wₕ, x -> sinpi(x[1]))
        before = copy(parent(u₀))
        prob_rhs = ode_problem(rhs, u₀, I)
        @test prob_rhs isa ODEProblem
        @test prob_rhs.tspan == (0.0, 1.0)
        @test parent(u₀) == before                  # u₀ is never mutated
        @test prob_rhs.u0 !== parent(u₀)

        # `Tsit5` cannot step a system with a mass matrix at all -- confirmed directly
        # against `sd_free`'s own `ODEProblem`, not assumed.
        prob_sd = ode_problem(sd_free, u₀, I)
        @test_throws ErrorException solve(prob_sd, Tsit5())

        sol_rhs = solve(prob_rhs, Tsit5(); reltol = 1e-12, abstol = 1e-14)
        sol_sd = solve(prob_sd, Rodas5P(); reltol = 1e-12, abstol = 1e-14)
        @test SciMLBase.successful_retcode(sol_rhs)
        @test SciMLBase.successful_retcode(sol_sd)
        @test sol_rhs.u[end]≈sol_sd.u[end] atol=1e-10 rtol=1e-10
    end

    # linear_problem is the assembled steady system.
    @testset "linear_problem: steady system" begin
        A, F = assemble(a, l; dirichlet = :boundary => x -> 0.0)
        prob = linear_problem(a, l; dirichlet = :boundary => x -> 0.0)
        @test prob isa LinearProblem
        @test prob.A == A
        @test prob.b == F

        # `symmetrize` is forwarded to `assemble`.
        As, Fs = assemble(a, l; dirichlet = :boundary => x -> 1.0, symmetrize = true)
        prob_s = linear_problem(a, l; dirichlet = :boundary => x -> 1.0, symmetrize = true)
        @test prob_s.A == As
        @test prob_s.b == Fs
    end

    # `element(Wₕ, sol)`/`VectorElement(sol, Wₕ)` unwrap a `LinearSolve` solution into a
    # `VectorElement`, and `solve(a, l; ...)` does assembly, solve and unwrapping in one call
    # -- the three pieces, all reached through the steady system `prob`/`A`/`F`
    # already agree on above.
    @testset "solve: VectorElement from solution" begin
        A, F = assemble(a, l; dirichlet = :boundary => x -> 0.0)
        expected = A \ F

        prob = linear_problem(a, l; dirichlet = :boundary => x -> 0.0)
        sol = solve(prob)
        @test sol isa SciMLBase.LinearSolution

        uₕ = Bramble.element(Wₕ, sol)
        @test uₕ isa Bramble.VectorElement
        @test space(uₕ) === Wₕ
        @test parent(uₕ) ≈ expected

        vₕ = Bramble.VectorElement(sol, Wₕ)
        @test vₕ isa Bramble.VectorElement
        @test parent(vₕ) ≈ expected

        # The high-level convenience: assemble, solve and unwrap in one call.
        wₕ = solve(a, l; dirichlet = :boundary => x -> 0.0)
        @test wₕ isa Bramble.VectorElement
        @test space(wₕ) === Wₕ
        @test parent(wₕ) ≈ expected

        # `symmetrize` and an explicit `solver` are both forwarded.
        ws = solve(
            a, l; dirichlet = :boundary => x -> 1.0, symmetrize = true,
            solver = KrylovJL_GMRES()
        )
        As, Fs = assemble(a, l; dirichlet = :boundary => x -> 1.0, symmetrize = true)
        @test parent(ws) ≈ As \ Fs
    end

    # A preconditioner is only read by a Krylov method: a direct method, or the default
    # `solver = nothing`, would drop it silently, so `solve` refuses before assembling.
    @testset "solve: preconditioner needs Krylov" begin
        bc = :boundary => x -> 0.0
        expected = parent(solve(a, l; dirichlet = bc))

        # The refusal comes before the builder: AlgebraicMultigrid is loaded, so the `:amg`
        # hierarchy could be built, and the direct solver would then ignore it without a word.
        e = try
            solve(a, l; dirichlet = bc, preconditioner = :amg)
            nothing
        catch err
            err
        end
        @test e isa ArgumentError
        @test occursin("preconditioner :amg", sprint(showerror, e))
        @test occursin("Krylov", sprint(showerror, e))
        @test occursin("default direct solver", sprint(showerror, e))

        e = try
            solve(a, l; dirichlet = bc, solver = LUFactorization(), preconditioner = :ilu0)
            nothing
        catch err
            err
        end
        @test e isa ArgumentError
        @test occursin("preconditioner :ilu0", sprint(showerror, e))
        @test occursin("LUFactorization", sprint(showerror, e))

        # An already-built object is refused the same way.
        @test_throws ArgumentError solve(a, l; dirichlet = bc, preconditioner = Identity)

        # `nothing` stays valid with either kind of solver, and a Krylov method takes one.
        @test parent(solve(a, l; dirichlet = bc, preconditioner = nothing)) ≈ expected
        @test parent(
            solve(a, l; dirichlet = bc, solver = LUFactorization(), preconditioner = nothing)
        ) ≈ expected
        @test parent(
            solve(a, l; dirichlet = bc, solver = KrylovJL_GMRES(), preconditioner = Identity)
        )≈expected rtol=1e-6
    end

    # `preconditioner = :ilu0` factors `prob.A` as stored under the trial space's policy;
    # `:amg` keeps its CSC copy and an object passes through. The mesh is graded and the form
    # unsymmetric, the case ILU(0) is for.
    @testset "solve: :ilu0 storage and policy" begin
        op = _SciMLExt._preconditioner_operator
        bc = :boundary => x -> 0.0
        # Fresh names inside: `a`, `l` and `Wₕ` of the enclosing testset must stay untouched.
        function cd_form(be)
            Zₕ = gridspace(_graded_mesh((17, 17); backend = be))
            fz = Bramble.element(Zₕ)
            avgₕ!(fz, x -> exp(x[1] + x[2]))
            az = form(Zₕ, Zₕ, (u, v) -> 0.1 * inner₊(∇ₕ(u), ∇ₕ(v)) + inner₊(Mₕ(u), ∇ₕ(v)))
            return az, form(Zₕ, v -> innerₕ(fz, v))
        end
        a_s, l_s = cd_form(backend())
        A = assemble(a_s; dirichlet = bc)
        ref = ilu_preconditioner(A)
        @test ref isa Bramble.ILU0Preconditioner

        # CSC, serial: the factors and the solve are the ones a built object gives.
        P = op(:ilu0, A, Bramble.CpuSerial())
        @test P isa Bramble.ILU0Preconditioner
        @test Bramble._ilu_matrix(P) == Bramble._ilu_matrix(ref)
        kw = (; dirichlet = bc, solver = KrylovJL_GMRES(), reltol = 1e-12, abstol = 1e-14)
        @test parent(solve(a_s, l_s; preconditioner = :ilu0, kw...)) ==
              parent(solve(a_s, l_s; preconditioner = ref, kw...))

        # CSC, the space's policy picks the engine.
        @test op(:ilu0, A, Bramble.CpuThreaded()) isa Bramble.ILU0Preconditioner
        P_t = op(:ilu0, A, Bramble.CpuThreadTeams())
        @test P_t isa Bramble.ILU0RowPreconditioner{Float64, Bramble.CpuThreadTeams}
        @test Bramble._ilu_matrix(P_t) == Bramble._ilu_matrix(ref)
        a_t, l_t = cd_form(backend(; policy = Bramble.CpuThreadTeams()))
        @test Bramble.execution_policy(Bramble.trial_space(a_t)) isa Bramble.CpuThreadTeams
        @test parent(solve(a_t, l_t; preconditioner = :ilu0, kw...)) ≈
              parent(solve(a_s, l_s; dirichlet = bc)) rtol = 1e-8

        # CSR: factored as stored, with no CSC copy, under the serial policy too.
        a_r, l_r = cd_form(csr_backend())
        A_r = assemble(a_r; dirichlet = bc)
        @test A_r isa SparseMatrixCSR
        P_r = op(:ilu0, A_r, Bramble.CpuSerial())
        @test P_r isa Bramble.ILU0RowPreconditioner{Float64, Bramble.CpuSerial}
        @test Bramble._ilu_matrix(P_r) == Bramble._ilu_matrix(ref)
        @test parent(solve(a_r, l_r; preconditioner = :ilu0, kw...)) ≈
              parent(solve(a_s, l_s; dirichlet = bc)) rtol = 1e-8

        # `:amg` builds from the CSC copy, whatever the storage and policy.
        b = collect(range(1.0, 2.0; length = size(A, 1)))
        amg_ref = Bramble._amg_operator(A) \ b
        @test op(:amg, A_r, Bramble.CpuThreadTeams()) \ b == amg_ref
        @test op(:amg, A, Bramble.CpuSerial()) \ b == amg_ref

        # `solve` passes `prob.A` as stored and the trial space's policy.
        probe = _OperatorProbe(Ref{Any}(nothing))
        solve(a_t, l_t; preconditioner = probe, kw...)
        @test probe.seen[][1] isa SparseMatrixCSC
        @test probe.seen[][2] isa Bramble.CpuThreadTeams
        solve(a_r, l_r; preconditioner = probe, kw...)
        @test probe.seen[][1] isa SparseMatrixCSR
        @test probe.seen[][2] isa Bramble.CpuSerial
        # A ghost form reads its policy off the ghost trial space too. The probe does not
        # factor: with no Dirichlet rows this matrix has zero pivots.
        Ω_g = _graded_mesh((9, 9); backend = backend(; policy = Bramble.CpuThreadTeams()))
        W_g = gridspace(Ω_g; ghosts = :boundary)
        a_g = form(W_g, W_g, (u, v) -> inner₊(∇ₕ(u), ∇ₕ(v)))
        @test a_g isa Bramble.GhostBilinearForm
        probe.seen[] = nothing
        solve(a_g, form(W_g, v -> innerₕ(Bramble.element(Bramble.padded_space(W_g), 1.0), v)); preconditioner = probe,
            solver = KrylovJL_GMRES(), maxiters = 2)
        @test probe.seen[][2] isa Bramble.CpuThreadTeams

        # An object is used as is, `nothing` stays `nothing`, an unknown symbol throws.
        @test op(ref, A_r, Bramble.CpuThreadTeams()) === ref
        @test op(nothing, A, Bramble.CpuSerial()) === nothing
        @test_throws ArgumentError op(:jacobi, A, Bramble.CpuSerial())
    end

    # nonlinear_problem carries the residual and jac_prototype, and copies u0.
    @testset "nonlinear_problem: fields, copied u0" begin
        A, F = assemble(a, l; dirichlet = :boundary => x -> 0.0)

        residual(u, p) = A * u .- F
        function residual!(res, u, p)
            mul!(res, A, u)
            return res .-= F
        end

        u0 = Rₕ(Wₕ, x -> 3.0)
        before = copy(parent(u0))

        prob = nonlinear_problem(residual, u0)
        @test prob isa NonlinearProblem
        @test parent(u0) == before          # u0 is never mutated
        @test prob.u0 !== parent(u0)

        # A plain vector works as the initial condition too.
        @test nonlinear_problem(residual, fill(3.0, n)) isa NonlinearProblem

        # Out-of-place and in-place residuals reach the same answer, both agreeing with the
        # direct linear solve (a linear residual, so Newton converges in one step exactly).
        sol_oop = solve(nonlinear_problem(residual, zeros(n)), _NEWTON)
        sol_iip = solve(nonlinear_problem(residual!, zeros(n)), _NEWTON)
        @test SciMLBase.successful_retcode(sol_oop)
        @test SciMLBase.successful_retcode(sol_iip)
        @test sol_oop.u ≈ A \ F
        @test sol_iip.u ≈ A \ F

        # `jac_prototype` and `jacobian` are passed straight through to `NonlinearFunction`.
        proto = spdiagm(0 => ones(n))
        @test nonlinear_problem(residual, zeros(n); jac_prototype = proto).f.jac_prototype === proto
        @test nonlinear_problem(residual, zeros(n)).f.jac === nothing
        # Out-of-place, matching `residual`'s own convention: `NonlinearFunction` requires
        # `jac`'s in-place/out-of-place convention to match `f`'s, never mixed.
        manual_jac(u, p) = A
        @test nonlinear_problem(residual, zeros(n); jacobian = manual_jac).f.jac === manual_jac
    end

    # `jacobian = jf` takes the exact Jacobian of a state-dependent form from `jacobian_form`,
    # in the convention `residual` uses. The oracle is `jacobian!` on the same form, which
    # test/form/assembled_jacobian.jl already pins against finite differences, so this
    # testset checks the wiring: which `jac` the problem holds, and that it follows `u`.
    @testset "nonlinear_problem: jacobian_form" begin
        Ω2 = domain(interval(0.0, 1.0) × interval(0.0, 1.0))
        W2 = gridspace(mesh(Ω2, (9, 12), (false, false)))
        α(s) = 3 + 1 / (1 + s^2)
        ax = element(W2)
        ay = element(W2)
        a2 = form(W2, W2, (U, V) -> inner₊((ax * ∇ₕ(U)[1], ay * ∇ₕ(U)[2]), ∇ₕ(V)))
        jf = Bramble.jacobian_form(
            a2, ax => (U -> Mₕ(U)[1], α), ay => (U -> Mₕ(U)[2], α); dirichlet = :boundary
        )
        n2 = ndofs(W2)
        u = [0.3 + 0.7 * sin(0.37 * i) for i in 1:n2]
        u_other = [0.5 + 0.2 * cos(0.11 * i) for i in 1:n2]
        expected = Bramble.jacobian_prototype(jf)
        Bramble.jacobian!(expected, jf, u)
        @test maximum(abs, expected) > 0

        # The residual's own values do not enter the Jacobian the problem carries.
        function res!(r, u, p)
            r .= u
            return r
        end
        res(u, p) = u

        # In-place: `jac(J, u, p)` fills `J` with the exact Jacobian at `u`, whatever `u`
        # the previous call saw, because the coefficients are written from `u` on each call.
        prob = nonlinear_problem(res!, zeros(n2); jacobian = jf)
        @test prob isa NonlinearProblem
        J = copy(prob.f.jac_prototype)
        prob.f.jac(J, u, nothing)
        @test J == expected
        prob.f.jac(J, u_other, nothing)
        J_other = Bramble.jacobian_prototype(jf)
        Bramble.jacobian!(J_other, jf, u_other)
        @test J == J_other
        @test J != expected

        # The prototype defaults to the form's own pattern, and a caller's one is kept.
        @test prob.f.jac_prototype isa SparseMatrixCSC
        @test size(prob.f.jac_prototype) == size(expected)
        @test nnz(prob.f.jac_prototype) == nnz(expected)
        proto = spdiagm(0 => ones(n2))
        kept = nonlinear_problem(res!, zeros(n2); jacobian = jf, jac_prototype = proto)
        @test kept.f.jac_prototype === proto

        # Out-of-place: `J = jac(u, p)` returns the same Jacobian at `u`.
        prob_oop = nonlinear_problem(res, zeros(n2); jacobian = jf)
        @test prob_oop.f.jac(u, nothing) == expected

        # Default unchanged: no `jacobian` leaves `jac` and the prototype unset.
        prob_default = nonlinear_problem(res!, zeros(n2))
        @test prob_default.f.jac === nothing
        @test prob_default.f.jac_prototype === nothing
    end

    # `semidiscretize(build, l; ...)` (src/problems/semidiscrete.jl) is the other half of the above:
    # an operator that genuinely depends on `t` -- not just the source -- built fresh per
    # element type instead of one fixed `Float64`-typed matrix. This is what lets `Rodas5P`'s
    # *default* `autodiff` differentiate through `t` at all: the classic `BilinearForm` path
    # closes over a `Float64` coefficient buffer and throws `InexactError` under that same
    # sweep (the `AutoFiniteDiff`/BDF workarounds above exist because of exactly this).
    # The type-cached operator supports default autodiff through a t-dependent A(t).
    @testset "cached operator: autodiff of A(t)" begin
        Ωₕ, Wₕ, I, _, _, _ = _sciml_setup(21)
        α(t) = 1.0 + t   # x-independent: only the value matters for this cross-check

        function build_diffusion(t)
            αₕ = Bramble.element(Wₕ, typeof(t))
            aα = form(Wₕ, Wₕ, (u, v) -> inner₊(αₕ * ∇ₕ(u), ∇ₕ(v)))
            refill!(t) = (fill!(parent(αₕ), α(t)); nothing)
            return aα, refill!
        end

        # The source is time-independent here on purpose: a `t`-dependent source reached
        # through `update_coefficients!` has the same `Float64`-buffer limitation the note on
        # `ode_function` already documents, and is a separate concern from the operator this
        # testset isolates -- `tgrad`, above, is the fix for that half.
        fₕ = Rₕ(Wₕ, x -> sinpi(x[1]))
        l = form(Wₕ, v -> innerₕ(fₕ, v))
        bcs = dirichlet_constraints(Ωₕ, I, :boundary => (x, t) -> 0.0)

        αₕ_ref = Bramble.element(Wₕ, 0.0)
        a_ref = form(Wₕ, Wₕ, (u, v) -> inner₊(αₕ_ref * ∇ₕ(u), ∇ₕ(v)))
        sd_ref = semidiscretize(
            a_ref, l; dirichlet = bcs, reassemble = true,
            (update_coefficients!) = t -> (fill!(parent(αₕ_ref), α(t)); nothing)
        )
        u0 = Rₕ(Wₕ, x -> _heat_uex(x, 0.0))
        sol_ref = solve(
            ode_problem(sd_ref, u0, I), FBDF(); reltol = 1e-11, abstol = 1e-13
        )

        sd = semidiscretize(build_diffusion, l; dirichlet = bcs)
        prob = ode_problem(sd, u0, I)

        # Default `autodiff`: no `AutoFiniteDiff`, no BDF fallback.
        sol = solve(prob, Rodas5P(); reltol = 1e-11, abstol = 1e-13)
        @test SciMLBase.successful_retcode(sol)
        @test sol.u[end] ≈ sol_ref.u[end] rtol = 1e-6

        # A stiff BDF method on the same `build`-based operator agrees too -- the type
        # caching is transparent to a stepper that never asks for `t` as a `Dual`.
        sol_fbdf = solve(prob, FBDF(); reltol = 1e-11, abstol = 1e-13)
        @test sol_fbdf.u[end] ≈ sol_ref.u[end] rtol = 1e-8
    end

    # A constant Dirichlet value is the steady state the parabolic problem relaxes onto, so
    # stepping far enough must reproduce the solution of `A u = F` -- the same system
    # `linear_problem` hands to LinearSolve. This ties the two entry points together.
    @testset "long-time limit is the steady solve" begin
        Ωₕ, Wₕ, _, _, _, _ = _sciml_setup(21)
        gₕ = Rₕ(Wₕ, x -> 1.0)
        a_s = form(Wₕ, Wₕ, (u, v) -> inner₊(∇ₕ(u), ∇ₕ(v)))
        l_s = form(Wₕ, v -> innerₕ(gₕ, v))
        bc = :boundary => x -> 0.0

        sd_s = semidiscretize(a_s, l_s; dirichlet = bc)
        prob = ode_problem(sd_s, Bramble.element(Wₕ, 0.0), (0.0, 20.0))
        sol = solve(prob, FBDF(); reltol = 1e-10, abstol = 1e-12)

        A, F = assemble(a_s, l_s; dirichlet = bc)
        @test sol.u[end] ≈ A \ F rtol = 1e-6
    end

    # v2.13.0's verification gate asks for zero-allocation evaluations *during time
    # stepping*, which is a stronger claim than the one `test/form/semidiscrete.jl` already
    # pins: that file calls `sd(du, u, p, t)` at a state it picked itself, while this samples
    # the states an integrator actually reaches, after it has adapted its step size and, for
    # the BDF and Rosenbrock methods, refactorised at least once. Both measurements sit
    # behind a function barrier, since `@allocated` over globals reports the caller's own
    # boxing rather than the routine's work (`bramble-verification` §1).
    # Measured through these two argument-passing helpers rather than `@allocated` written
    # inline in the loop below: with the state read straight out of `integrator.u` at the
    # measurement site, both readings sat at a constant 16 B and 112 B regardless of mesh
    # size or stepper, the fixed-cost signature of the call boxing its arguments rather than
    # of the routine allocating (`bramble-verification` §1). Passed as arguments, both go to
    # zero, matching what `test/form/semidiscrete.jl` measures the same way.
    _traj_rhs_allocs(sd, du, u, t) = @allocated sd(du, u, nothing, t)
    _traj_jac_allocs(J, sd, u, t) = @allocated Bramble.jacobian!(J, sd, u, nothing, t)

    # The integrator allocates nothing along its trajectory.
    @testset "integrator: zero allocations" begin
        function _trajectory_allocs(n, alg)
            _, Wₕ, I, _, _, sd = _sciml_setup(n)
            u0 = Rₕ(Wₕ, x -> _heat_uex(x, 0.0))
            integrator = SciMLBase.init(
                ode_problem(sd, u0, I), alg; reltol = 1e-8, abstol = 1e-10
            )
            du = similar(parent(u0))
            J = jacobian_prototype(sd)

            # Warm both paths at the integrator's own starting state, so what the loop below
            # measures is steady-state work rather than first-call compilation.
            _traj_rhs_allocs(sd, du, integrator.u, integrator.t)
            _traj_jac_allocs(J, sd, integrator.u, integrator.t)

            worst_rhs = 0
            worst_jac = 0
            for _ in 1:8
                SciMLBase.step!(integrator)
                worst_rhs = max(
                    worst_rhs, _traj_rhs_allocs(sd, du, integrator.u, integrator.t)
                )
                worst_jac = max(
                    worst_jac, _traj_jac_allocs(J, sd, integrator.u, integrator.t)
                )
            end
            return worst_rhs, worst_jac
        end

        for alg in (FBDF(), QNDF(), Rodas5P(; autodiff = AutoFiniteDiff()))
            rhs_allocs, jac_allocs = _trajectory_allocs(21, alg)
            @test rhs_allocs == 0
            @test jac_allocs == 0
        end
    end
end

# The `.pvd` collection's `<DataSet>` entries, read with LightXML as
# test/exporters/vtk_collection.jl does.
function _dataset_entries(pvd_path::AbstractString)
    xdoc = parse_file(pvd_path)
    collection = something(find_element(root(xdoc), "Collection"))
    entries = [(
                   timestep = parse(Float64, attribute(c, "timestep")),
                   file = attribute(c, "file")
               ) for c in child_elements(collection)]
    free(xdoc)
    return entries
end

# The solution export itself is tested against a duck-typed solution in
# test/exporters/vtk_collection.jl; this pins it against the real `AbstractODESolution`,
# built without integrating anything, since no solver package is needed to make one.
@testset "SciMLBase solution through export_vtk" begin
    Ωₕ = mesh(domain(interval(0.0, 1.0) × interval(0.0, 1.0)), (4, 4), (true, true))
    Wₕ = gridspace(Ωₕ)

    u0 = collect(parent(Rₕ(Wₕ, x -> x[1])))
    u1 = collect(parent(Rₕ(Wₕ, x -> x[1] + x[2])))
    u2 = collect(parent(Rₕ(Wₕ, x -> 2 * (x[1] + x[2]))))
    ts = [0.0, 0.4, 1.0]  # non-uniform, on purpose

    prob = ODEProblem((du, u, p, t) -> nothing, u0, (0.0, 1.0))
    sol = SciMLBase.build_solution(prob, nothing, ts, [u0, u1, u2])

    mktempdir() do dir
        pvd_path = joinpath(dir, "sol")
        files = export_vtk(pvd_path, Wₕ, sol)
        @test length(files) == length(ts) + 1
        entries = _dataset_entries(pvd_path * ".pvd")
        @test [e.timestep for e in entries] == ts
        @test all(e -> isfile(joinpath(dir, e.file)), entries)
        @test occursin("Name=\"u\" NumberOfComponents=\"1\"", read(joinpath(dir, entries[1].file), String))

        # `build_solution` interpolates linearly: t = 0.25 is 0.625 of the way across [0, 0.4].
        interp_path = joinpath(dir, "interp")
        export_vtk(interp_path, Wₕ, sol, "k" => Rₕ(Wₕ, x -> x[2]); name = "temperature", times = (0.0, 0.25, 1.0))
        entries = _dataset_entries(interp_path * ".pvd")
        @test [e.timestep for e in entries] == [0.0, 0.25, 1.0]
        xml = read(joinpath(dir, entries[2].file), String)
        @test occursin("Name=\"temperature\" NumberOfComponents=\"1\"", xml)
        @test occursin("Name=\"k\"", xml)
        export_vtk(joinpath(dir, "direct"), Ωₕ, "temperature" => Bramble.element(Wₕ, u0 .+ 0.625 .* (u1 .- u0)), "k" =>
            Rₕ(Wₕ, x -> x[2]))
        @test read(joinpath(dir, entries[2].file)) == read(joinpath(dir, "direct.vtr"))
    end
end

end # module ExtSciMlExtTests
