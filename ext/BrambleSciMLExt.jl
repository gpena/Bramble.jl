module BrambleSciMLExt

using Bramble:
               Bramble,
               BilinearForm,
               LinearForm,
               Semidiscretization,
               SemidiscretizeRHS,
               assemble,
               jacobian!,
               jacobian_prototype,
               mass_matrix,
               domain,
               interval,
               mesh,
               gridspace,
               Rₕ,
               form,
               inner₊,
               ∇ₕ,
               innerₕ,
               dirichlet_constraints,
               semidiscretize,
               semidiscretize_rhs,
               ode_problem,
               ode_function,
               linear_problem,
               nonlinear_problem,
               trial_space,
               boundary_symbols
using SciMLBase:
                 SciMLBase,
                 LinearProblem,
                 LinearSolution,
                 ODEFunction,
                 ODEProblem,
                 NonlinearFunction,
                 NonlinearProblem,
                 solve
using PrecompileTools: @setup_workload, @compile_workload

# Gated on SciMLBase alone -- the package `ODEFunction`, `ODEProblem`, `LinearProblem`,
# `NonlinearFunction` and `NonlinearProblem` are all defined in. `OrdinaryDiffEq`,
# `LinearSolve` and `NonlinearSolve` each depend on it, so loading any one of them loads this
# extension, and none needs to be a weak dependency of its own.
#
# Everything with substance lives in `src/problems/semidiscrete.jl`: a `Semidiscretization` is
# already a callable with the `(du, u, p, t)` signature, already carries its mass matrix, and
# already knows its own Jacobian. This file names those pieces the way SciMLBase does, and
# hands the prototype and the mass matrix over through `_ode_storage`: a `SparseMatrixCSR`
# reaches the solver as a `SparseMatrixCSC` copy (see the CSR extension).

# `jacobian = nothing` leaves `jac` unset, which is what a solution-dependent operator wants:
# `jacobian!` is only a Picard linearisation there, and the solver should build the real one
# by (sparse) automatic differentiation from `jac_prototype` instead.
@inline _jac_closure(::Nothing, ::Semidiscretization) = nothing
@inline _jac_closure(jacobian::F, sd::Semidiscretization) where {F} = (J, u, p, t) -> jacobian(J, sd, u, p, t)

# `tgrad` accepts either SciMLBase's own `(dT, u, p, t)` signature or a Bramble-aware
# `(dT, sd, u, p, t)` one, told apart by arity through `Bramble._accepts`, the rule
# `dirichlet_constraints` reads its conditions with. That rule also sees a method typed on
# its arguments, which `hasmethod(tgrad, NTuple{5, Any})` misses. A function taking
# neither arity is refused here, not when SciML first calls it.
@inline _tgrad_closure(::Nothing, ::Semidiscretization) = nothing
@inline function _tgrad_closure(tgrad::F, sd::Semidiscretization) where {F}
    Bramble._accepts(tgrad, Val(5)) && return (dT, u, p, t) -> tgrad(dT, sd, u, p, t)
    Bramble._accepts(tgrad, Val(4)) && return tgrad
    throw(ArgumentError(
        "`tgrad` must take `(dT, u, p, t)` or `(dT, sd, u, p, t)`, " *
        "and `$(tgrad)` takes neither"
    ))
end

function Bramble._ode_function(
        sd::Semidiscretization; jacobian = jacobian!, jac_prototype = nothing, tgrad = nothing
)
    prototype = jac_prototype === nothing ? jacobian_prototype(sd) : jac_prototype
    return ODEFunction{true}(
        sd;
        mass_matrix = Bramble._ode_storage(mass_matrix(sd)),
        jac_prototype = Bramble._ode_storage(prototype),
        jac = _jac_closure(jacobian, sd),
        tgrad = _tgrad_closure(tgrad, sd)
    )
end

# A `CartesianProduct{1}` is how a time domain is spelled everywhere else here --
# `dirichlet_constraints(Ωₕ, I, ...)` takes the same object -- so it is accepted alongside
# the `(t₀, t₁)` tuple SciMLBase expects.
@inline _tspan(I::Bramble.CartesianProduct{1}) = extrema(I)
@inline _tspan(tspan::Tuple{Number, Number}) = tspan

# The initial condition is copied before the algebraic rows are written into it: silently
# mutating a caller's `u₀` -- which is usually the `Rₕ` of the exact initial datum, and often
# reused to measure the error afterwards -- would be a poor trade for one allocation.
@inline _initial_vector(u₀::AbstractVector) = collect(u₀)
@inline _initial_vector(u₀) = collect(parent(u₀))

# A `p` whose elements are not `AbstractFloat` (typically `ForwardDiff.Dual`s) makes
# `dirichlet_bc!` write `p`-dependent values into the copy, which a `Float64` vector cannot
# hold. `_param_eltype` reads that element type off `p`: an array's `eltype`, a number's
# own type, the promotion over the entries of a tuple or named tuple (nested ones too),
# `Union{}` for anything else, a user struct included. The copy is widened only when it is
# not an `AbstractFloat`: a `Float32` `u₀` with a `Float64` `p` stays `Float32`, and
# `NullParameters` or a struct `p` leaves the copy as it is.
@inline _param_eltype(p::AbstractArray) = eltype(p)
@inline _param_eltype(p::Number) = typeof(p)
@inline _param_eltype(p::Union{Tuple, NamedTuple}) = foldl(
    (T, x) -> promote_type(T, _param_eltype(x)), values(p); init = Union{}
)
@inline _param_eltype(_) = Union{}

@inline function _initial_vector(u₀, p)
    v = _initial_vector(u₀)
    T = _param_eltype(p)
    return T <: AbstractFloat ? v : convert(Vector{promote_type(eltype(v), T)}, v)
end

# `p` defaults to `SciMLBase.NullParameters()`, `ODEProblem`'s own default -- passed
# positionally rather than as a `kwargs...` entry, since `ODEProblem(f, u0, tspan; kwargs...)`
# (the method a plain callable `f`/`rhs` reaches, as opposed to the `@add_kwonly`-generated
# one an `AbstractODEFunction` reaches) does not bind a `p` keyword to that positional
# argument at all; it would silently land in `kwargs` instead and never reach the residual.
#
# `specialize` defaults to `nothing`, leaving `ODEProblem`'s own specialization choice
# untouched -- existing callers get exactly the problem they always did.
# The type-parameterized `ODEProblem{iip, specialize}` constructor is the only one that
# accepts a choice of specialization at all -- there is no keyword for it on the plain one.
Base.@constprop :aggressive function Bramble._ode_problem(
        sd::Semidiscretization, u₀, I;
        jacobian = jacobian!, jac_prototype = nothing, tgrad = nothing,
        p = SciMLBase.NullParameters(), specialize = nothing
)
    tspan = _tspan(I)
    u0 = _initial_vector(u₀, p)
    Bramble.dirichlet_bc!(u0, sd, first(tspan), p)
    f = Bramble._ode_function(
        sd; jacobian = jacobian, jac_prototype = jac_prototype, tgrad = tgrad
    )
    return specialize === nothing ? ODEProblem(f, u0, tspan, p) :
           ODEProblem{true, specialize}(f, u0, tspan, p)
end

# No `dirichlet_bc!` consistency step, unlike the `Semidiscretization` method above:
# `SemidiscretizeRHS` only ever wraps a `Semidiscretization` built with `dirichlet =
# nothing` (`Bramble.semidiscretize_rhs` checks), so there are no boundary rows to make
# consistent. `ODEProblem(rhs, u0, tspan, p)` carries no `mass_matrix` either -- `rhs`
# already folded `M⁻¹` in, which is the whole point.
function Bramble._ode_problem(
        rhs::SemidiscretizeRHS, u₀, I; p = SciMLBase.NullParameters(), kwargs...
)
    tspan = _tspan(I)
    u0 = _initial_vector(u₀)
    return ODEProblem(rhs, u0, tspan, p; kwargs...)
end

# A form on ghost spaces assembles to its reduced system, of the same keywords.
function Bramble._linear_problem(
        a::Union{BilinearForm, Bramble.GhostBilinearForm},
        l::Union{LinearForm, Bramble.GhostLinearForm};
        dirichlet = nothing,
        dirichlet_components = nothing,
        symmetrize::Bool = false
)
    A, F = assemble(
        a,
        l;
        dirichlet = dirichlet,
        dirichlet_components = dirichlet_components,
        symmetrize = symmetrize
    )
    return LinearProblem(A, F)
end

# `sol.u` is exactly the plain vector `element(Wₕ, ::AbstractVector)` already knows how to
# wrap, so both unwrapping spellings just reroute to it. A `LinearSolution` is itself an
# `AbstractVector`, so `element(Wₕ, sol)` already reaches that method: the hook only hands
# it `sol.u` to copy from. An `element` method of its own here invalidated every caller
# compiled against `element(::AbstractSpaceType, ::Any)` (gpena/Bramble.jl#755).
Bramble._element_coefficients(sol::LinearSolution) = sol.u
Bramble.VectorElement(sol::LinearSolution, Wₕ::Bramble.AbstractSpaceType) = Bramble.element(Wₕ, sol.u)

"""
    solve(a::BilinearForm, l::LinearForm; dirichlet = nothing, dirichlet_components = nothing,
          symmetrize = false, solver = nothing, preconditioner = nothing, kwargs...) -> VectorElement
    solve(a::GhostBilinearForm, l::GhostLinearForm; kwargs...) -> VectorElement

Assemble `a` and `l`, solve the resulting linear system, and hand back the solution as a
`VectorElement` over `a`'s trial space -- the convenience path around [`linear_problem`](@ref)
for a caller who wants the solved grid function directly, not the raw `LinearProblem` and a
bare coefficient vector to wrap by hand.

On ghost spaces (a [`constrained`](@ref) space, or the pair `polygon_spaces` returns), the
system solved is the reduced one, `A, F = assemble(a, l)`, and the solution is the
`VectorElement` over the trial space that `element(trial_space(a), A \\ F)` gives: its
entries are the space's [`ndofs`](@ref), not the mesh's points. The keywords are the same.

# Keywords
- `dirichlet`, `dirichlet_components`, `symmetrize`: forwarded to [`assemble`](@ref), exactly
  as [`linear_problem`](@ref) takes them.
- `solver`: the `LinearSolve` algorithm, e.g. `KrylovJL_GMRES()`. Default `nothing`: `solve`
  picks its own default, a direct factorisation.
- `preconditioner`: `:amg` to precondition an iterative `solver` with
  [`amg_preconditioner`](@ref) (requires
  [AlgebraicMultigrid.jl](https://github.com/JuliaLinearAlgebra/AlgebraicMultigrid.jl)),
  `:ilu0` for [`ilu_preconditioner`](@ref) (a better fit than `:amg` for
  unsymmetric, convection-dominated forms, see [`ilu_preconditioner`](@ref)), an
  already-built object with `ldiv!` to use as-is, or `nothing` (default) for none. `:ilu0`
  factors the assembled matrix as stored (CSR on a [`csr_backend`](@ref) mesh) under the
  execution policy of `a`'s trial space; for another engine, pass the object that
  `ilu_preconditioner(A; policy)` builds. Passed as
  `LinearSolve`'s `Pl` -- a `LinearProblem`'s own `Pl`/`Pr` keywords are not honoured by its
  Krylov algorithms, only ones given to `solve` itself, so this keyword lives here rather
  than on [`linear_problem`](@ref). A direct `solver`, and the default `solver = nothing`,
  would ignore it: any `preconditioner` other than `nothing` without an iterative `solver`
  (a `LinearSolve` Krylov method such as `KrylovJL_CG()`) throws an `ArgumentError` before
  anything is assembled.
- Every other keyword forwards to `LinearSolve.solve`.

# Examples

```julia
uₕ = solve(a, l; dirichlet = bcs)

using AlgebraicMultigrid
uₕ = solve(a, l; dirichlet = bcs, symmetrize = true, solver = KrylovJL_CG(), preconditioner = :amg)
```

`KrylovJL_CG` needs `symmetrize = true` so that `A` stays symmetric after the Dirichlet rows.

See also [`linear_problem`](@ref), [`amg_preconditioner`](@ref), [`ilu_preconditioner`](@ref),
[`element`](@ref).
"""
function SciMLBase.solve(
        a::Union{BilinearForm, Bramble.GhostBilinearForm},
        l::Union{LinearForm, Bramble.GhostLinearForm};
        dirichlet = nothing, dirichlet_components = nothing, symmetrize::Bool = false,
        solver = nothing, preconditioner = nothing, kwargs...
)
    _check_preconditioner_solver(preconditioner, solver)
    prob = linear_problem(
        a, l; dirichlet = dirichlet, dirichlet_components = dirichlet_components,
        symmetrize = symmetrize
    )
    Pl = _preconditioner_operator(preconditioner, prob.A, Bramble.execution_policy(trial_space(a)))
    solve_kwargs = Pl === nothing ? kwargs : (; Pl = Pl, kwargs...)
    sol = solver === nothing ? solve(prob; solve_kwargs...) : solve(prob, solver; solve_kwargs...)
    return Bramble.element(trial_space(a), sol)
end

# A direct method (and `solve`'s default, `solver = nothing`) never reads `Pl`, so a
# `preconditioner` handed to one would be built and then dropped silently: refuse it. "Krylov"
# is `LinearSolve`'s own `AbstractKrylovSubspaceMethod` (`KrylovJL`, `KrylovKitJL`,
# `IterativeSolversJL`), read off the loaded `LinearSolve` module: this extension is gated on
# `SciMLBase` alone and does not depend on `LinearSolve`, but a `solver` of that type means it
# is loaded.
const _LINEARSOLVE_ID = Base.PkgId(Base.UUID("7ed4a6bd-45f5-4d41-b270-4a48e9bafcae"), "LinearSolve")

function _is_krylov_solver(solver)
    LS = get(Base.loaded_modules, _LINEARSOLVE_ID, nothing)
    return LS !== nothing && solver isa LS.AbstractKrylovSubspaceMethod
end

function _check_preconditioner_solver(preconditioner, solver)
    (preconditioner === nothing || _is_krylov_solver(solver)) && return nothing
    name = preconditioner isa Symbol ? repr(preconditioner) : "of type $(typeof(preconditioner))"
    given = solver === nothing ? "the default direct solver" : "the solver $(typeof(solver))"
    throw(
        ArgumentError(
        "preconditioner $name needs an iterative (Krylov) `solver`, such as " *
        "`KrylovJL_CG()` or `KrylovJL_GMRES()`; $given would ignore it."
    ),
    )
end

# `preconditioner` is resolved here rather than inside `_linear_problem` -- a `LinearProblem`
# built with `Pl`/`Pr` in its own keywords does not actually reach a Krylov algorithm's
# solve; only a `Pl` given to `solve` itself does, verified against `LinearSolve` directly.
# `:amg` reaches AMG through `Bramble._amg_operator` (`BrambleAlgebraicMultigridExt`'s
# fallback-idiom counterpart to `_amg_preconditioner`, solvers/amg_preconditioner.jl) without
# this extension depending on `AlgebraicMultigrid`, from a `SparseMatrixCSC` copy of `prob.A`
# (CSR on a `csr_backend()` mesh, which AMG does not take). `:ilu0` calls
# `Bramble.ilu_preconditioner` on `prob.A` as stored, under the trial space's policy: CSR goes
# to the row engine without a copy, and the policy picks serial or threaded factors.
_preconditioner_operator(::Nothing, ::AbstractMatrix, ::Bramble.ExecutionPolicy) = nothing
function _preconditioner_operator(preconditioner::Symbol, A::AbstractMatrix, policy::Bramble.ExecutionPolicy)
    if preconditioner === :amg
        return Bramble._amg_operator(Bramble._as_csc(A))
    elseif preconditioner === :ilu0
        return Bramble.ilu_preconditioner(A; policy = policy)
    else
        throw(
            ArgumentError("Unknown preconditioner: $preconditioner. Expected :amg, :ilu0, or nothing."),
        )
    end
end
_preconditioner_operator(preconditioner, ::AbstractMatrix, ::Bramble.ExecutionPolicy) = preconditioner

# A `JacobianForm` from `jacobian_form` is Bramble's own exact Jacobian, so it becomes `jac`
# here, in the convention `residual` uses: `isinplace(residual, 3)` is the test
# `NonlinearFunction` applies to pick its own. The prototype defaults to the form's pattern.
# Any other `jacobian` is the user's own `jac(J, u, p)`/`J = jac(u, p)`, exactly
# `NonlinearFunction`'s signature, and passes straight through.
_nonlinear_jacobian(jacobian, residual, jac_prototype) = (jacobian, jac_prototype)
function _nonlinear_jacobian(jf::Bramble.JacobianForm, residual, jac_prototype)
    jac = SciMLBase.isinplace(residual, 3) ?
          (J, u, p) -> jacobian!(J, jf, u) :
          (u, p) -> jacobian!(jacobian_prototype(jf), jf, u)
    proto = jac_prototype === nothing ? jacobian_prototype(jf) : jac_prototype
    return jac, proto
end

# `u0` narrows to `AbstractVector` (a `VectorElement` already is one) rather than `residual`
# to `::Any` there -- an arbitrary user function has no Bramble type to narrow to, unlike
# `BilinearForm`/`Semidiscretization` above. Narrowing on either argument is a strict
# specialisation of `Bramble.jl`'s `_nonlinear_problem(residual, ::Any; kwargs...)` fallback,
# which is all the method-overwrite check needs (problems/nonlinear_problem.jl explains).
function Bramble._nonlinear_problem(
        residual, u0::AbstractVector;
        jacobian = nothing, jac_prototype = nothing, kwargs...
)
    jac, proto = _nonlinear_jacobian(jacobian, residual, jac_prototype)
    f = NonlinearFunction(residual; jac = jac, jac_prototype = proto)
    return NonlinearProblem(f, _initial_vector(u0); kwargs...)
end

# Warms `ode_problem`/`ode_function`/`linear_problem`/`nonlinear_problem` -- the four entry
# points this extension defines -- which only exist once `SciMLBase` is loaded, so only this
# extension's own precompile pass (not the core package's, in `src/precompile.jl`) ever
# reaches them. The mesh/space/form/`semidiscretize` setup above `@compile_workload` is
# already covered by the core workload; kept here only to build the `Semidiscretization`
# and `BilinearForm`/`LinearForm` pair these calls need.
# The residual and Jacobian go through `prob.f` and `prob.p` as a solver calls them, so they
# are warmed for `SciMLBase.NullParameters`, the `p` of a problem built without one. The core
# workload (`src/precompile/semidiscretize_sessions.jl`) keeps its `nothing` calls for direct
# callers.
function _warm_problem(prob)
    u = copy(prob.u0)
    du = similar(u)
    prob.f(du, u, prob.p, 0.0)
    prob.f.jac === nothing || prob.f.jac(copy(prob.f.jac_prototype), u, prob.p, 0.0)
    return nothing
end

if Bramble.PRECOMPILE_WORKLOAD
    @setup_workload begin
        I0 = interval(0.0, 1.0)
        Ωₕ = mesh(domain(I0, :boundary => boundary_symbols(I0)), 5, true)
        Wₕ = gridspace(Ωₕ)
        I_time = interval(0.0, 1.0)
        fₕ = Rₕ(Wₕ, x -> 1.0)
        a = form(Wₕ, Wₕ, (u, v) -> inner₊(∇ₕ(u), ∇ₕ(v)))
        l = form(Wₕ, v -> innerₕ(fₕ, v))
        bcs = dirichlet_constraints(Ωₕ, I_time, :boundary => (x, t) -> 0.0)
        sd = semidiscretize(a, l; dirichlet = bcs)
        u0 = Rₕ(Wₕ, x -> 0.0)

        @compile_workload begin
            # Bare labels (`LabelsOnly`), the Semidiscretization type a user's own call
            # reaches; a TimeDependentConstraints one carries this file's closure in its type.
            # With an element and a plain Vector u0, the `p`/`specialize` keywords, and in 2D.
            _warm_problem(ode_problem(semidiscretize(a, l), u0, I_time))
            sdL = semidiscretize(a, l; dirichlet = :boundary)
            _warm_problem(ode_problem(sdL, u0, I_time))
            _warm_problem(ode_problem(sdL, parent(u0), I_time))
            ode_problem(sdL, parent(u0), I_time; p = [0.3], specialize = SciMLBase.FullSpecialize)
            W2 = gridspace(mesh(domain(Bramble.box((0.0, 0.0), (1.0, 1.0))), (4, 4), (false, false)))
            a2 = form(W2, W2, (u, v) -> inner₊(∇ₕ(u), ∇ₕ(v)))
            l2 = form(W2, v -> innerₕ(Bramble.element(W2, 1.0), v))
            u02 = Bramble.element(W2, 0.0)
            _warm_problem(ode_problem(semidiscretize(a2, l2; dirichlet = :boundary), u02, I_time))
            _warm_problem(ode_problem(semidiscretize(a2, l2), u02, I_time))
            for (sdr, ur) in ((semidiscretize(a, l), parent(u0)), (semidiscretize(a2, l2), parent(u02)))
                semidiscretize_rhs(sdr)(similar(ur), ur, SciMLBase.NullParameters(), 0.0)
            end
            ode_function(sd)
            linear_problem(a, l)
            nonlinear_problem((u, p) -> u, u0)
        end
    end
end

end
