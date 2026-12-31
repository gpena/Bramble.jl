#=
# semidiscrete.jl

Method-of-lines semidiscretisation: turns a spatial bilinear form and a source linear form
into the ODE/DAE system a time stepper consumes.

## Mathematical background

Given the spatial form `a` and the source `l`, the method of lines keeps time continuous and
discretises only space, leaving one ordinary differential equation per degree of freedom:

```math
M \\frac{\\mathrm{d} u_h}{\\mathrm{d} t} = F(t) - A u_h,
```

where `A` is `a` assembled, `F(t)` is `l` assembled at time `t`, and `M` is the mass matrix
of the discrete inner product. Writing `a` the way the steady problem is written -- positive
definite, as in `inner₊(∇ₕ(u), ∇ₕ(v))` -- makes the steady state of this system the
solution of `A u = F`, which is the sign convention every example here already uses.

## Dirichlet conditions are algebraic constraints, not eliminated rows

A constrained row `i` carries `A[i, :] = eₖ` and `F[i] = g(x_i, t)` -- exactly what
[`assemble`](@ref) already produces. Zeroing row `i` of `M` therefore turns that row into

```math
0 = g(x_i, t) - u_h[i],
```

the constraint itself. The system becomes a differential-algebraic equation of index 1 with
a constant, singular mass matrix, which is what the stiff solvers in the SciML stack expect.

The alternative -- keeping `M[i, i]` and prescribing `u_h'[i] = ∂ₜg` -- needs the time
derivative of the boundary data, which nothing here has. This route needs only `g`.

## Why the residual lives here and not in the extension

Nothing on this page needs SciMLBase: a [`Semidiscretization`](@ref) is a callable with the
`(du, u, p, t)` signature and a pair of matrices. `BrambleSciMLExt` only wraps it in an
`ODEFunction`/`ODEProblem`. Keeping the logic here means the main test suite covers it
without the weak dependency loaded, and only the wrapper is gated.

The Dirichlet constraint carriers (`NoConstraints`/`LabelsOnly`/`StaticConstraints`/...)
and their application to a vector live in `semidiscrete_constraints.jl`, included just
before this file. The matrix-free explicit right-hand side (`SemidiscretizeRHS`) and the
`ODEFunction`/`ODEProblem`/`LinearProblem` construction glue live in `semidiscrete_rhs.jl`
and `semidiscrete_problems.jl`, included just after.

See also: [`semidiscretize`](@ref), [`ode_function`](@ref), [`ode_problem`](@ref)
=#

# --- The semidiscretisation --------------------------------------------------------- #

"""
    Semidiscretization{...}

Method-of-lines semidiscretisation of `M u_h' = F(t) - A u_h`, callable with the
`(du, u, p, t)` signature a time stepper expects.

Built by [`semidiscretize`](@ref); read back with [`mass_matrix`](@ref) and
[`operator_matrix`](@ref).

# Fields
- `operator`: spatial [`BilinearForm`](@ref) (or a ghost-space form), assembled into `A`; for a time-dependent operator, a `TypeCachedOperator` wrapping the form builder.
- `source`: source [`LinearForm`](@ref), assembled into `F(t)` at each step.
- `space`: the test space both forms share.
- `operator_matrix`: `A`, with `eₖ` rows on the constrained degrees of freedom (none on a ghost space, whose relations eliminate them).
- `mass_matrix`: `M`, with zero rows on the constrained degrees of freedom (none on a ghost space, whose relations eliminate them).
- `source_vector`: the reusable `F` buffer, refilled in place.
- `constraints`: how the source's boundary values are reached -- one of `NoConstraints`, `LabelsOnly`, `StaticConstraints`, `TimeDependentConstraints`, `TimeParamDependentConstraints` or, on a ghost space, `GhostConstraints`.
- `labels`: constrained boundary labels.
- `components`: leaf components the labels bind to, or `nothing` for all.
- `state`: [`VectorElement`](@ref) receiving `u` before assembly, or `nothing`.
- `update_coefficients`: callable invoked with `t` (or, wrapped in `ParametricUpdate`, with `t` and the residual's own `p`) before assembly, or `nothing`. Wrapped in `Bramble._StateFreeUpdate` when the user declared `hook_reads_state = false`.
- `reassemble`: `Val(true)` to refill `A` at every step.
- `twins`: by element type of `u`, the semidiscretisations a `u` the state cannot hold (a `ForwardDiff.Dual`) is evaluated by: a state buffer of that type, the forms rebound to it and their own operator matrix, built at the first call there.
- `jacobian_form`: the form `a + ∂a` of [`jacobian_form`](@ref) built from the `coefficients` keyword, whose refills set each declared coefficient from `u` before every assembly, or `nothing`.
"""
struct Semidiscretization{A, L, S, MT, MM, VT, BC, LB, CP, ST, TR, R, JF}
    operator::A
    source::L
    space::S
    operator_matrix::MT
    mass_matrix::MM
    source_vector::VT
    constraints::BC
    labels::LB
    components::CP
    state::ST
    update_coefficients::TR
    reassemble::Val{R}
    twins::Dict{DataType, Any}
    jacobian_form::JF
end

"""
    space(sd::Semidiscretization)

Return the test space the semidiscretisation was built on.
"""
@inline space(sd::Semidiscretization) = sd.space

"""
    dirichlet_bc!(u::AbstractVector, sd::Semidiscretization, t::Number, p = nothing) -> u

Write `sd`'s Dirichlet values at time `t` (and, for a parameter-dependent condition,
parameter `p`) into `u` and return it.

An index-1 differential-algebraic system needs its initial condition to satisfy the
algebraic rows already: a `u` disagreeing with `g(x, 0)` on the boundary is inconsistent,
and a stiff solver either rejects it or absorbs it into the first step.
[`ode_problem`](@ref) applies this to a copy of the initial condition it is handed,
forwarding whatever `p` the caller gave the `ODEProblem`.
"""
function dirichlet_bc!(u::AbstractVector, sd::Semidiscretization, t::Number, p = nothing)
    return _apply_initial_constraints!(u, sd, sd.constraints, p, t)
end

"""
    mass_matrix(sd::Semidiscretization) -> AbstractMatrix

Return the constant mass matrix `M`, whose constrained rows are zero.
"""
@inline mass_matrix(sd::Semidiscretization) = sd.mass_matrix

"""
    operator_matrix(sd::Semidiscretization) -> AbstractMatrix

Return the assembled spatial operator `A`, whose constrained rows are `eₖ`.
"""
@inline operator_matrix(sd::Semidiscretization) = sd.operator_matrix

"""
    semidiscretize(a::BilinearForm, l::LinearForm; kwargs...) -> Semidiscretization

Semidiscretise `M u_h' = F(t) - A u_h` from the spatial form `a` and the source `l`, both
posed on the same test space.

Write `a` as the steady problem is written: `assemble(a)` is `A`, so the steady state of the
returned system solves `A u_h = F`.

The residual writes buffers the semidiscretisation owns (the source vector, the operator
matrix when it is reassembled, the state), so it serves one task at a time: call
`semidiscretize` once per task. Tasks may share the forms and the space of a
[`BilinearForm`](@ref) and [`LinearForm`](@ref) pair, unless a call writes data the forms
read (`state`, `coefficients`, `update_coefficients!`), and then each task gets forms and
data of its own. Ghost pairs are shared the same way. For them the semidiscretisation keeps
copies of the two forms with a padded matrix, a padded load and an assembly cache of their
own, and reads the padded operator as `semidiscretize` assembled it: an `assemble(a)`
called afterwards, after refilling a coefficient, does not reach it unless `reassemble` is
`true`.

# Keywords
- `mass`: [`BilinearForm`](@ref) defining `M` (default `innerₕ(u, v)`, the discrete `L²` inner product, which is diagonal).
- `dirichlet`: constrained labels and, where they carry values, the values -- every form [`assemble`](@ref) accepts, including time-dependent constraints from [`dirichlet_constraints`](@ref)`(Ωₕ, I, :label => (x, t) -> ...)`, or parameter-dependent ones from `(x, t, p) -> ...` for a value reached by the residual's own `p` (default `nothing`).
- `dirichlet_components`: leaf components of a composite space the labels bind to (default `nothing`, all leaves).
- `state`: [`VectorElement`](@ref) the current `u` is copied into before each assembly, for forms whose coefficients read it (default `nothing`). A `u` of an element type the state cannot hold (a `ForwardDiff.Dual`, from automatic differentiation of the residual) goes into a buffer of its own type instead, read by the forms rebound to it, so the user's state never receives it and `-(∂A/∂u) u` enters the Jacobian. Only the state written in the forms' expressions is rebound. One read inside a Julia function (`x -> uₕ(x)`), through a component view (`uₕ(1)`) or by a `build`-based operator is not, and such a `u` is refused with an `ArgumentError` where nothing is rebound; so is any such `u` beside an `update_coefficients!` hook, which may read the user's state. A plain number type (a real or complex float or integer) is always copied into the state, converted to its element type.
- `update_coefficients!`: called with the current `t` before each assembly, for coefficients that vary in time -- `t -> Rₕ!(fₕ, x -> f(x, t))` for a time-dependent source, or `t -> (α[] = t)` for a scalar `Ref` (default `nothing`). A two-argument `(t, p) -> ...` also reaches the residual's own `p`, the same way a three-argument Dirichlet condition does.
- `hook_reads_state`: whether `update_coefficients!` may read the `state` (default `true`). With `state`, a `ForwardDiff.Dual` `u` reaches the forms through a buffer of its own type and never the user's state, so a hook reading the state would lose its dependence on `u` from the derivative, and the pair is refused with an `ArgumentError`. Give `false` to assert that the hook reads no state (a source depending on `t` alone) and the `Dual` Jacobian is exact; the assertion is not checked, and a hook that does read the state then gets a Jacobian missing that part.
- `reassemble`: refill `A` at every step, for an operator whose coefficients change with `t` or `u` (default `false`).
- `coefficients`: the coefficients of `a` that depend on `u`, declared as [`jacobian_form`](@ref) takes them, `(cᵢ => (U -> Lᵢ(U), fᵢ), ...)` with `cᵢ` the grid function `a` reads (default `nothing`). Before each assembly of the residual every `cᵢ` is set to `fᵢ.(Lᵢ(u))` from `u` itself, after `update_coefficients!` and the `state`, and `A` is reassembled (`reassemble` is then `true` whatever it was given). [`jacobian!`](@ref) then writes the exact Jacobian `-(A + ∂A)` at `u` and [`jacobian_prototype`](@ref) carries its pattern, wider than `A`'s where a coefficient reads neighbouring points (`using ForwardDiff` differentiates each `fᵢ`). A source `l` or a `mass` reading a declared coefficient is refused with an `ArgumentError`, since `jacobian!` would miss its derivative. A `u` of a non-plain element type (a `ForwardDiff.Dual`) is refused by the residual, [`semidiscretize_rhs`](@ref) and [`jacobian!`](@ref) alike, with or without `state`: automatic differentiation through the coefficients is not supported, and the exact Jacobian is `jacobian!`'s. Scalar grid spaces only: `a` on a composite space is refused with an `ArgumentError`, and the `build` method and ghost spaces do not take it.

Time and parameter dependence of the Dirichlet values is detected by arity, exactly as
[`dirichlet_constraints`](@ref) validates it: conditions accepting `(x, t, p)` are evaluated
at each step against the residual's own `p`, conditions accepting `(x, t)` are evaluated at
each step without it, and conditions accepting `(x)` are not evaluated per step at all.
`update_coefficients!` is detected between its one- and two-argument forms, but prefers the
one-argument form: `(t, p = default) -> ...` is called as `f(t)` and ignores `p`. A
`Base.Fix` or composition is classified by the function it wraps.

!!! note "`p` reaches only the source, never the operator"
    `A` (and therefore [`jacobian!`](@ref)) stays fixed for a given `t`, regardless of `p`:
    an operator coefficient that itself depends on `p` is not read by anything here. Use the
    `build`-based method below for an operator that depends on `t`; a `p`-dependent operator
    is not yet supported by either method.

# Examples

```julia
Ωₕ = mesh(domain(interval(0.0, 1.0)), 101)
Wₕ = gridspace(Ωₕ)
I = interval(0.0, 1.0)

fₕ = Rₕ(Wₕ, x -> 1.0)
a = form(Wₕ, Wₕ, (u, v) -> inner₊(∇ₕ(u), ∇ₕ(v)))
l = form(Wₕ, v -> innerₕ(fₕ, v))
bcs = dirichlet_constraints(Ωₕ, I, :boundary => (x, t) -> 0.0)

sd = semidiscretize(a, l; dirichlet = bcs)
```

Forms posed on a constrained ghost space, whose relation data may depend on time
(`(x, t) -> ...`, see [`constrained`](@ref)), are taken too, by the method
`semidiscretize(a::GhostBilinearForm, l::GhostLinearForm; mass, state,
update_coefficients!, hook_reads_state, reassemble)`: the relations eliminate the ghosts and the Dirichlet
nodes, so the mass has no zero rows, and the source at `t` carries the lift of the data at
`t`. The residual writes only the semidiscretisation's own copies of the padded matrix,
the padded load and the affine data of the constraints, so tasks share the ghost forms and
space as they share plain ones (see above). That method refuses the `dirichlet` keyword (give `:F => u => g(x, t)` in
`constrained`), a space keeping ghosts as unknowns, a mass coupling a degree of freedom to a
point whose data depend on time, `semidiscretize(build, l)` with a ghost load, and
[`semidiscretize_rhs`](@ref), each with an `ArgumentError` naming the alternative.

See also [`ode_function`](@ref), [`ode_problem`](@ref), [`jacobian!`](@ref).
"""
Base.@constprop :aggressive function semidiscretize(
        a::BilinearForm,
        l::LinearForm;
        mass = nothing,
        dirichlet = nothing,
        dirichlet_components = nothing,
        state = nothing,
        (update_coefficients!) = nothing,
        hook_reads_state::Bool = true,
        reassemble::Bool = false,
        coefficients = nothing
)
    sp = test_space(l)
    _validate_semidiscrete_spaces(a, l; mass = mass)

    labels, constraint_values = _normalize_dirichlet(dirichlet)
    constraints = _source_constraints(labels, constraint_values)

    jf = _sd_jacobian_form(a, coefficients, labels, l, mass)
    A = assemble(a; dirichlet = labels, dirichlet_components = dirichlet_components)

    return _semidiscretization(
        a, l, sp, A, mass, labels, constraints, dirichlet_components, state,
        _wrap_update(update_coefficients!, hook_reads_state),
        Val(reassemble || jf !== nothing), jf
    )
end

# What the two `semidiscretize` methods share once the operator matrix `A` is assembled:
# the mass matrix, the source buffer sized from `A`, and the struct. `reassemble` arrives as
# a `Val` that each caller builds under its own `@constprop :aggressive` (#981).
function _semidiscretization(
        operator, l, sp, A, mass, labels, constraints, dirichlet_components, state, update,
        reassemble::Val, jf
)
    M = _assemble_mass_matrix(
        mass === nothing ? _default_mass_form(sp) : mass, labels, dirichlet_components
    )
    F = parent(element(sp, eltype(A)))
    return Semidiscretization(
        operator, l, sp, A, M, F, constraints, labels === nothing ? () : labels,
        dirichlet_components, state, update, reassemble, Dict{DataType, Any}(), jf
    )
end

# The `coefficients` keyword as a `jacobian_form`, with the labels `A` is assembled with.
# A source or mass reading a declared coefficient is refused: the refill would make it
# depend on `u`, and `jacobian!` assembles only `a + ∂a`.
_sd_jacobian_form(a, ::Nothing, labels, l, mass) = nothing
function _sd_jacobian_form(a, c::Pair, labels, l, mass)
    return _sd_jacobian_form(a, (c,), labels, l, mass)
end
function _sd_jacobian_form(a, c::Tuple, labels, l, mass)
    # The refill reads `u` with the first leaf's indices: on a composite space it would set
    # every coefficient from component 1, whatever its dependency names.
    trial_space(a) isa ScalarGridSpace || throw(
        ArgumentError(
        "semidiscretize: `coefficients` is taken on scalar grid spaces only, and `a` is " *
        "defined on a $(nameof(typeof(trial_space(a)))).",
    ),
    )
    jf = jacobian_form(a, c...; dirichlet = labels === nothing ? () : labels)
    for k in eachindex(c)
        declared = ((; values = c[k].first),)
        for (name, x) in (("the source `l`", l), ("`mass`", mass))
            _holds_coefficient(x, declared) && throw(
                ArgumentError(
                "semidiscretize: $name reads declared coefficient $k, so jacobian! would " *
                "miss its derivative; only `a` may read the declared coefficients.",
            ),
            )
        end
    end
    return jf
end

"""
    semidiscretize(build, l::LinearForm; kwargs...) -> Semidiscretization

Semidiscretise `M u_h' = F(t) - A(t) u_h` from a spatial operator that genuinely depends on
`t` -- built fresh, once per element type `t` is ever reached at, instead of the single
`BilinearForm` the other method assembles into one fixed matrix.

`build(t)` is called once for each element type `t` is ever seen at (the space's element
type on a normal step, a `ForwardDiff.Dual` while a Rosenbrock stepper's `tgrad`
differentiates the residual through `t`), and must return `(a, refill!)`: the
[`BilinearForm`](@ref) to assemble, built around whatever live coefficient buffer(s) it
needs, and a *one*-argument `refill!(t)` updating those buffers from the current `t` --
called on every step, cache hit or miss, so a later step at an already-seen type still sees
the new `t` rather than the one `build` first saw. Same build/refill!/cache discipline as
[`type_cached_assemble!`](@ref), keyed on `t` instead of a `VectorElement` iterate.

The probe at construction calls `build` at `zero(eltype(Wₕ))`, `Wₕ` the space of `l`, so the
time span of the solve should use that same element type: a `Float32` space solved over a
`Float64` time span reaches a second element type and builds once more for it. A step at
any element type other than the probe's goes through an untyped cache and dispatches at run
time. The first call at a type builds and allocates; the later ones allocate nothing beyond
what `refill!` does, given a `Vector` `du` or a `J` of the operator matrix's type.

`build` should be a named function, not a closure literal written inline -- the same reason
[`type_cached_assemble!`](@ref)'s own docstring gives: a `do ... end` block re-literalised on
every call allocates a new closure each time.

This is what lets a Rosenbrock method (`Rodas5P`, `Rosenbrock23`) capture `-Ȧ(t) u_h` by
differentiating through `t` directly: the other method's fixed `BilinearForm` closes over a
coefficient buffer of the space's element type, which cannot hold a `Dual` and throws
`InexactError` under exactly that AD sweep.

# Keywords
Same as the `BilinearForm` method, except `reassemble` defaults to `true` -- a `build`-based
operator exists specifically to be rebuilt at every step -- and neither `coefficients` nor
`hook_reads_state` is taken.

# Examples

```julia
function build_diffusion_operator(t)
    αₕ = element(Wₕ, typeof(t))
    a = form(Wₕ, Wₕ, (u, v) -> inner₊(αₕ * ∇ₕ(u), ∇ₕ(v)))
    refill!(t) = (Rₕ!(αₕ, x -> α(x, t)); nothing)
    return a, refill!
end

sd = semidiscretize(build_diffusion_operator, l; dirichlet = bcs)
```

See also [`ode_function`](@ref), [`ode_problem`](@ref).
"""
Base.@constprop :aggressive function semidiscretize(
        build::B,
        l::LinearForm;
        mass = nothing,
        dirichlet = nothing,
        dirichlet_components = nothing,
        state = nothing,
        (update_coefficients!) = nothing,
        reassemble::Bool = true
) where {B <: Function}
    sp = test_space(l)

    labels, constraint_values = _normalize_dirichlet(dirichlet)
    constraints = _source_constraints(labels, constraint_values)

    t0 = zero(eltype(sp))
    a0, refill0! = build(t0)
    _validate_semidiscrete_spaces(a0, l; mass = mass)
    refill0!(t0)
    A0 = allocate_system_matrix(a0)
    assemble!(A0, a0; dirichlet = labels, dirichlet_components = dirichlet_components)

    # The probe's entry is the operator's typed `primary`, and its `A0` is the very matrix
    # `operator_matrix(sd)` returns: a step at `typeof(t0)` refills it in place.
    operator = TypeCachedOperator(build, typeof(t0), (a0, refill0!, A0))

    return _semidiscretization(
        operator, l, sp, A0, mass, labels, constraints, dirichlet_components, state,
        _wrap_update(update_coefficients!), Val(reassemble), nothing
    )
end

"""
    TypeCachedOperator{F, K, P}

A time-dependent spatial operator for [`semidiscretize`](@ref), built by `build(t)` once per
element type `t` is ever reached at, exactly the discipline [`type_cached_assemble!`](@ref)
uses for a coefficient that depends on the current iterate: the *pattern* of a time-dependent
operator is as fixed across element types as it is across time steps, only the coefficient's
own values differ, and only because they were evaluated at a different `t`.

The entry built at construction, for `t` of type `K`, is stored concretely as `primary`
(`P`, the type of `(a, refill!, A)`), so a step at `K` -- every step of a real solve --
infers and allocates nothing. Any other element type (a `ForwardDiff.Dual`) lives in
`cache`.

Not constructed directly: [`semidiscretize`](@ref)`(build, l; ...)` builds one.
"""
struct TypeCachedOperator{F, K, P}
    build::F
    primary::P
    cache::Dict{DataType, Any}
end

function TypeCachedOperator(build::F, ::Type{K}, primary::P) where {F, K, P}
    return TypeCachedOperator{F, K, P}(build, primary, Dict{DataType, Any}())
end

# Mirrors `type_cached_assemble!`'s own cache-dict discipline, with `t` -- rather than a
# `VectorElement` iterate -- as the thing a fresh element type is ever reached through: the
# only way a `Semidiscretization`'s operator becomes `T`-typed is a Rosenbrock stepper
# differentiating its right-hand side through `t` (see `TypeCachedOperator`'s docstring).
# The entry is the same `_TypeCachedEntry`, so the fill crosses the same barrier. A hit costs
# the lookup alone: the build is behind `inferencebarrier`, because inferring it here, below
# the residual, left this call dynamic, and it boxed `op` and `t` on every hit (#1651).
@inline function _fetch_or_build!(op::TypeCachedOperator, ::Type{T}, t) where {T}
    found = get(op.cache, T, nothing)
    found === nothing || return found::_TypeCachedEntry
    return Base.inferencebarrier(_build_cached_entry)(op, T, t)::_TypeCachedEntry
end

@noinline function _build_cached_entry(op::TypeCachedOperator, ::Type{T}, t) where {T}
    # Built at the key's own type, so the buffers hold every `t` that reaches this entry.
    a, refill! = op.build(convert(T, t))
    # Populated before the pattern walk, not after -- same reason `type_cached_assemble!`
    # does: a coefficient buffer built `undef` and read before `refill!` ever ran throws
    # inside `allocate_system_matrix` for a non-`isbits` `T`.
    refill!(t)
    entry = _TypeCachedEntry(a, refill!, allocate_system_matrix(a), nothing)
    op.cache[T] = entry
    return entry
end

@inline _default_mass_form(sp) = form(sp, sp, (u, v) -> innerₕ(u, v))

# `a` and `mass` must be posed on `l`'s space: the same `ndofs` on both sides, and
# leaf by leaf the same mesh (`_same_mesh`: the same object, or one with the same points), so
# two `gridspace` calls over one mesh pass but same-sized meshes with other points do not.
function _validate_semidiscrete_spaces(
        a::BilinearForm, l::LinearForm; mass = nothing
)
    sp = test_space(l)
    _validate_form_space(a, "a", sp)
    mass === nothing || _validate_form_space(mass, "mass", sp)
    return nothing
end

function _validate_form_space(a::BilinearForm, name, sp)
    n = ndofs(sp)
    if ndofs(test_space(a)) != n || ndofs(trial_space(a)) != n
        throw(
            ArgumentError(
            "semidiscretize: `$name` and `l` must be posed on the same space; got " *
            "$(ndofs(trial_space(a)))×$(ndofs(test_space(a))) for `$name` and $n for `l`.",
        ),
        )
    end
    if !(_same_leaf_meshes(test_space(a), sp) && _same_leaf_meshes(trial_space(a), sp))
        throw(
            ArgumentError(
            "semidiscretize: `$name` and `l` must be posed on the same mesh; `$name` " *
            "has the same number of dofs as `l` but its mesh has other points or " *
            "another layout of components.",
        ),
        )
    end
    return nothing
end

function _same_leaf_meshes(Wa, Wb)
    la, lb = leaf_spaces_offsets(Wa), leaf_spaces_offsets(Wb)
    return length(la) == length(lb) &&
           all(map((a, b) -> _same_mesh(mesh(first(a)), mesh(first(b))), la, lb))
end

# `dirichlet_bc!` writes `eₖ` into the constrained rows; the diagonal is then cleared, which
# leaves the stored entry in place rather than dropping it. Keeping it structurally present
# matters: the mass matrix is handed over once as a constant, and a solver that refactorises
# `M/γ - J` reads its pattern, not just its values.
function _assemble_mass_matrix(mass::BilinearForm, labels, components)
    sp = test_space(mass)
    M = assemble(mass)
    (labels === nothing || isempty(labels)) && return M

    dirichlet_bc!(M, sp, labels...; components = components)
    _each_dirichlet_row(sp, labels, components) do i
        return M[i, i] = zero(eltype(M))
    end
    return M
end

# --- The residual ------------------------------------------------------------------- #

"""
    (sd::Semidiscretization)(du, u, p, t) -> du

Evaluate `du = F(t) - A u`, the right-hand side of `M u_h' = F(t) - A u_h`.

Allocates nothing (**0 bytes**) whenever `eltype(du)` and `typeof(t)` match the assembled
element type (the space's element type, for a `build`-based operator) -- the path every step
of a real solve takes. A wider element type (a `ForwardDiff.Dual` `t`, from the time
gradient a Rosenbrock method needs) assembles the source in `du` itself when `du` is a
`Vector` of that type, and in a new buffer otherwise. On a `build`-based operator, a step at
any element type other than the probe's also goes through an untyped operator cache, which
allocates at the first call there (as does [`jacobian!`](@ref)).

A `u` of a non-plain element type `state` cannot hold (a `ForwardDiff.Dual` `u`, from
automatic differentiation of the residual) is evaluated by a twin of `sd` at that type, built once and
cached: a state buffer of that type, the operator and the source rebound to it, and the
operator's own matrix (`A` itself without `reassemble`). The user's state keeps its values.
The call reaches the twin through an untyped cache, so it allocates.

`p` reaches [`update_coefficients!`](@ref semidiscretize) and a time-dependent Dirichlet
condition written as `(x, t, p) -> ...`, if either was given one of those shapes; otherwise
it is unused, exactly as before this was possible. See the "`p` reaches only the source"
note on [`semidiscretize`](@ref).

With `coefficients`, each declared coefficient is set from `u` before `A` is reassembled,
after `update_coefficients!`, so the residual and [`jacobian!`](@ref) read the same values.
"""
function (sd::Semidiscretization)(du::AbstractVector, u::AbstractVector, p, t)
    # Folded at compile time: a `u` the state holds takes the path below, unchanged.
    if !_step_prelude!(sd, u, p, t, t)
        _state_twin(sd, eltype(u))(du, u, p, t)
        return du
    end
    _sd_refill_coefficients!(sd.jacobian_form, u)

    # The operator before the source: on a ghost space the source reads the padded matrix
    # the operator's assembly fills (`ghost_semidiscrete.jl`), and a `build` whose
    # `refill!` also sets data the source reads would otherwise leave `F` at the previous
    # call's `t`. The order changes values, so `SemidiscretizeRHS` keeps the same one.
    A = _refresh_operator!(sd, sd.reassemble, t)

    F = _source_buffer(sd, du, t)
    _assemble_source!(F, sd, sd.constraints, p, t)

    # `du = F - A u` via the 5-argument `mul!(C, A, B, α, β) = α A B + β C`: fuses the
    # subtraction into the matrix-vector product itself (`du = -1 * A * u + 1 * du`),
    # saving the extra read-and-write pass over `du`/`F` that a separate combine step
    # would cost on every stage of a time integrator. `copyto!` first so that fused
    # pass reads `F`'s values back out of `du`, not `F` itself.
    copyto!(du, F)
    mul!(du, A, u, -1, 1)
    return du
end

# Whether `u` copies into the state as it is: a plain number (a real or complex float or
# integer) always does, converted as `copyto!` converts it, and any other `u` (a `Dual`) a
# state of its element type holds.
@inline _state_holds(::Nothing, u) = true
@inline function _state_holds(state, u)
    return _plain_number(eltype(u)) || _holds(eltype(_state_element(state)), eltype(u))
end
@inline _holds(::Type{S}, ::Type{U}) where {S, U} = promote_type(S, U) === S
@inline _plain_number(::Type) = false
@inline _plain_number(::Type{<:Union{AbstractFloat, Integer}}) = true
@inline _plain_number(::Type{Complex{T}}) where {T} = _plain_number(T)

# The user's element inside the state (a ghost space wraps it with its space), and the
# same state around another element.
@inline _state_element(state::VectorElement) = state
@inline _twin_state(::VectorElement, v::VectorElement) = v

# The twin of `sd` at element type `T`, built at the first call there. Untyped, so the
# barrier keeps it out of the residual's typed path.
@noinline function _state_twin(sd::Semidiscretization, ::Type{T}) where {T}
    return get!(() -> _build_state_twin(sd, T), sd.twins, T)
end

# A state buffer of type `T` holding the state's values (the pattern walk of a new matrix
# must read no uninitialised `Dual`), the source rebound to it and, under `reassemble`, the
# operator and its own matrix; without it the operator and `A` stay, as they never followed
# the state (a ghost load reads the operator's `A_pad`, filled at construction). A twin
# reading no rebound form would give `-A` as the Jacobian while the forms read the state
# some other way, so it is refused.
function _build_state_twin(sd::Semidiscretization, ::Type{T}) where {T}
    sd.update_coefficients isa Union{Nothing, _StateFreeUpdate} ||
        _throw_state_hook(sd.operator, T)
    old = _state_element(sd.state)
    new = element(old.space, T)
    copyto!(parent(new), parent(old))
    a = _twin_operator(sd.reassemble, sd.operator, old => new)
    l = _replace_grid_function(sd.source, old => new)
    a === sd.operator && l === sd.source && _throw_state_unread(T)
    A = _twin_matrix(sd, sd.reassemble, a)
    F = similar(sd.source_vector, T)
    return Semidiscretization(a, l, sd.space, A, sd.mass_matrix, F, sd.constraints,
        sd.labels, sd.components, _twin_state(sd.state, new), sd.update_coefficients,
        sd.reassemble, Dict{DataType, Any}(), nothing)
end

@inline _twin_operator(::Val{false}, a, p::Pair) = a
@inline _twin_operator(::Val{true}, a, p::Pair) = _replace_grid_function(a, p)
@noinline function _twin_operator(::Val{true}, ::TypeCachedOperator, p::Pair)
    throw(
        ArgumentError(
        "semidiscretize(build, l; state): the operator `build` returns reads the state " *
        "in a form this cannot rebind, so a u of element type " *
        "$(nameof(eltype(p.second))) cannot reach it. Pass the jacobian to the solver, " *
        "or semidiscretize a form reading the state.",
    ),
    )
end

_twin_matrix(sd, ::Val{false}, a) = sd.operator_matrix
function _twin_matrix(sd, ::Val{true}, a)
    return assemble(a; dirichlet = sd.labels, dirichlet_components = sd.components)
end

# The hook may read the user's state, which a `u` of type `T` never reaches: its
# derivative would be lost without a trace, so the pair is refused, unless the user
# declared the hook state-free (`hook_reads_state = false`, `_StateFreeUpdate`).
# The build method takes no `hook_reads_state`, so it is not advised there.
@noinline function _throw_state_hook(op, T::Type)
    advice = op isa TypeCachedOperator ? "Use a" :
             "Give hook_reads_state = false if it reads no state, or use a"
    throw(
        ArgumentError(
        "semidiscretize: u has element type $(nameof(T)), which the state cannot hold, " *
        "and update_coefficients! may read the state, which only receives u at the " *
        "state's own element type: the hook's dependence on u would be lost from the " *
        "derivative. " * advice * " finite-difference Jacobian, or the Picard " *
        "jacobian! with u at the state's type.",
    ),
    )
end

@noinline function _throw_state_unread(T::Type)
    throw(
        ArgumentError(
        "semidiscretize: u has element type $(nameof(T)), which the state cannot hold, " *
        "and no form rebuilt around a state buffer of that type reads it: the state is " *
        "read inside a Julia function, a component view, update_coefficients! or a form " *
        "not reassembled. Write the state itself in the form's expression " *
        "(uₕ * ∇ₕ(u)) with reassemble = true, or pass the jacobian to the solver.",
    ),
    )
end

# The declared coefficients `cᵢ = fᵢ.(Lᵢ u)` from `u`, before the operator is reassembled.
# Values only, unlike `jacobian!(J, ::JacobianForm, u)`: `nothing` for the derivatives'
# storage picks `_jf_value_band!`'s values-only method. A coefficient read twice has one
# refill writing it (`writes_values`); the others are skipped.
@inline _sd_refill_coefficients!(::Nothing, u) = nothing
@inline function _sd_refill_coefficients!(jf::JacobianForm, u)
    _jf_values!(jf.refills, execution_policy(mesh(jf.form.trial_space)), u, nothing)
    return nothing
end

# With `coefficients`, a `u` of a non-plain element type (a `Dual`) is refused, `state` or
# not: the twin's coefficients are neither refilled nor differentiated, so automatic
# differentiation through them would be wrong without a trace. Folded at compile time.
@inline _sd_check_plain(::Nothing, u) = nothing
@inline function _sd_check_plain(::JacobianForm, u)
    _plain_number(eltype(u)) || _throw_coefficients_dual(eltype(u))
    return nothing
end

@noinline function _throw_coefficients_dual(T::Type)
    throw(
        ArgumentError(
        "semidiscretize(...; coefficients): u has element type $(nameof(T)); automatic " *
        "differentiation through the declared coefficients is not supported. The exact " *
        "Jacobian comes from jacobian!(J, sd, u, p, t).",
    ),
    )
end

# The state at `t`: a plain state ignores it, a ghost space's lifts `u` at `t`.
@inline _sync_state!(::Nothing, u, t...) = nothing
@inline function _sync_state!(state, u, t...)
    copyto!(parent(state), u)
    return nothing
end

# What the residual, `jacobian!` and the right-hand side open with: the `coefficients`
# check, then, if the state holds `u`, `_sync_state!` and the coefficient update. `false`
# when the state cannot hold `u` (a `Dual`), with nothing done, so the caller picks its
# twin. `sync_t` is the time the state syncs at: the residual and `jacobian!` pass `t`
# (a ghost space lifts `u` at it), the right-hand side passes none.
@inline function _step_prelude!(sd, u, p, t, sync_t...)
    _sd_check_plain(sd.jacobian_form, u)
    _state_holds(sd.state, u) || return false
    _sync_state!(sd.state, u, sync_t...)
    _update_coefficients!(sd.update_coefficients, p, t)
    return true
end

# `jacobian!` has no twin: a `u` the state cannot hold is refused.
@noinline function _throw_jacobian_state(u)
    throw(
        ArgumentError(
        "jacobian!: the state cannot hold a u of element type $(nameof(eltype(u))); " *
        "pass u at the state's type, or differentiate the residual instead.",
    ),
    )
end

"""
    ParametricUpdate{F}

Wraps an `update_coefficients!` callable that reads the residual's own `p`, i.e. one given to
[`semidiscretize`](@ref) as `(t, p) -> ...` rather than `t -> ...`. Built once by
[`_wrap_update`](@ref), never directly -- the same "decided once, at construction" discipline
[`_source_constraints`](@ref) uses for the Dirichlet carriers above, so `_update_coefficients!`
below dispatches on it rather than re-checking arity on every residual call.
"""
struct ParametricUpdate{F}
    f::F
end

# Both arities of `nothing` resolve by dispatch, so `semidiscretize` stays inferable (#981).
@inline _wrap_update(::Nothing, ::Bool = true) = nothing
# `hook_reads_state = false`: the user asserts the hook reads no state, so a `Dual` `u`
# may reach the forms through a twin beside it, and the hook is wrapped in
# `_StateFreeUpdate`, once at construction; `_update_coefficients!` calls through it, so
# the call path is unchanged. A hook prefers its one-argument form, unlike the Dirichlet
# conditions: `(t, p = 1.0) -> ...` is called as `f(t)` and ignores `p`, and only a function
# with no one-argument method but a two-argument one is parametric.
struct _StateFreeUpdate{F}
    f::F
end

@inline function _wrap_update(f, hook_reads_state::Bool = true)
    g = (!_accepts(f, Val(1)) && _accepts(f, Val(2))) ? ParametricUpdate(f) : f
    return hook_reads_state ? g : _StateFreeUpdate(g)
end

@inline _update_coefficients!(::Nothing, p, t) = nothing
# The existing one-argument path, untouched: a concrete `ParametricUpdate` method is more
# specific than this `where {F}` fallback, so wrapping only the new case above does not
# change how a plain `t -> ...` closure -- stored raw, exactly as before -- dispatches here.
@inline function _update_coefficients!(update!::F, p, t) where {F}
    update!(t)
    return nothing
end
@inline function _update_coefficients!(update!::ParametricUpdate, p, t)
    update!.f(t, p)
    return nothing
end
@inline function _update_coefficients!(update!::_StateFreeUpdate, p, t)
    return _update_coefficients!(update!.f, p, t)
end

# `eltype(F)` and `T` are both fixed by the argument types, so the comparison folds away and
# only one branch is ever compiled into a given specialisation. A `Vector` `du` of the wider
# type is its own buffer, since the callers copy `F` into `du` next: a warm call at a `Dual`
# time allocates nothing (#1651).
@inline function _source_buffer(sd::Semidiscretization, du::AbstractVector, t)
    T = promote_type(eltype(du), typeof(t))
    F = sd.source_vector
    eltype(F) === T && return F
    return du isa Vector{T} ? du : similar(du, T)
end

@inline _assemble_source!(F::AbstractVector, sd, ::NoConstraints, p, t) = assemble!(F, sd.source)

# The conditions are applied through `apply_dirichlet_conditions!` with the labels
# `semidiscretize` normalised once, rather than through `assemble!`'s `dirichlet` keyword,
# which would normalise them again on every step.
@inline function _assemble_source!(
        F::AbstractVector, sd, c::_ValueConstraints, p, t
)
    assemble!(F, sd.source)
    return apply_dirichlet_conditions!(
        F, sd.source, _constraints_at(c, t, p), sd.labels, sd.components
    )
end

# Labels without values constrain `u_h` to zero, which `assemble!` cannot express: handed a
# bare label it has nothing to write and raises. The rows are cleared here instead.
function _assemble_source!(F::AbstractVector, sd, ::LabelsOnly, p, t)
    assemble!(F, sd.source)
    _each_dirichlet_row(sd.space, sd.labels, sd.components) do i
        return @inbounds F[i] = zero(eltype(F))
    end
    return F
end

@inline _refresh_operator!(sd::Semidiscretization, ::Val{false}, t) = sd.operator_matrix
@inline function _refresh_operator!(sd::Semidiscretization, ::Val{true}, t)
    return _reassemble_operator!(sd.operator, sd, t)
end

# The `BilinearForm` path: one fixed matrix, of its assembled element type, refilled in
# place every step -- unaffected by, and exactly as before, `TypeCachedOperator` existing.
@inline function _reassemble_operator!(op::BilinearForm, sd::Semidiscretization, t)
    A = sd.operator_matrix
    assemble!(A, op; dirichlet = sd.labels, dirichlet_components = sd.components)
    return A
end

# The `build`-based path. At the key the probe was built under (`K`, folded at compile time
# against `T`) it refills and reassembles the typed `primary`, whose matrix is
# `sd.operator_matrix`; any other element type goes through the barrier below. The key is the
# type of `t` alone: a `Dual` `du` at a plain `t` needs no `Dual` operator (#1673).
function _reassemble_operator!(
        op::TypeCachedOperator{F, K}, sd::Semidiscretization, t
) where {F, K}
    T = promote_type(K, typeof(t))
    T === K || return _reassemble_cached!(op, T, sd, t)
    a, refill!, A = op.primary
    refill!(t)
    assemble!(A, a; dirichlet = sd.labels, dirichlet_components = sd.components)
    return A
end

# A fresh matrix, of whichever element type `t` is running at, fetched from (or
# added to) `op`'s cache. Its entries are untyped, so this path dispatches at run time; the
# barrier keeps that out of the typed path above. As in `type_cached_assemble!`, the
# arguments cross in a typed `Ref` kept on the entry, so the one dynamic call boxes nothing.
@noinline function _reassemble_cached!(
        op::TypeCachedOperator, ::Type{T}, sd::Semidiscretization, t
) where {T}
    entry = _fetch_or_build!(op, T, t)
    args = (t, sd.labels, sd.components)
    slot = entry.args
    if slot isa Base.RefValue{typeof(args)}
        slot[] = args
    else
        slot = Ref(args)
        entry.args = slot
    end
    Base.inferencebarrier(_type_cached_fill!)(entry.a, entry.refill!, entry.A, slot)
    return entry.A
end

# --- The Jacobian ------------------------------------------------------------------- #

"""
    jacobian!(J, sd::Semidiscretization, u, p, t) -> J

Fill `J` with `∂/∂u (F(t) - A(u) u)` and return it.

Without `coefficients` this is `-A`, exact whenever the operator's coefficients do not read
`u` -- that is, whenever `sd` was built without `state`. With a `state` the operator also
varies with `u`, the term `-(∂A/∂u) u` is missing, and this is a Picard linearisation
rather than a Jacobian: declare the coefficients that read `u` with the `coefficients`
keyword of [`semidiscretize`](@ref), or pass `jacobian = nothing` to
[`ode_function`](@ref) and let the solver build it by sparse automatic differentiation
instead, seeded from [`jacobian_pattern`](@ref). That one is exact: a `ForwardDiff.Dual`
`u` goes into a state buffer of its own type, read by the forms rebound to it (see the
`state` keyword of [`semidiscretize`](@ref)).

With `coefficients` it is the exact Jacobian `-(A + ∂A)` at `u`, assembled from the form
`a + ∂a` of [`jacobian_form`](@ref) after every declared coefficient is set from `u`, so
`J` must carry [`jacobian_prototype`](@ref)`(sd)`'s pattern. `using ForwardDiff` is needed.

See also [`jacobian_prototype`](@ref).
"""
function jacobian!(J, sd::Semidiscretization, u, p, t)
    _step_prelude!(sd, u, p, t, t) || _throw_jacobian_state(u)
    return _sd_jacobian!(J, sd.jacobian_form, sd, u, t)
end

@inline function _sd_jacobian!(J, ::Nothing, sd, u, t)
    A = _refresh_operator!(sd, sd.reassemble, t)
    # A matrix from the untyped cache is most often of `J`'s own type. Asking first makes
    # that call static, and returning `J` itself drops the untyped result: neither boxes.
    A isa typeof(J) ? _negate_into!(J, A) : _negate_into!(J, A)
    return J
end

# `jacobian!` of the form sets the coefficients from `u` and assembles `A + ∂A` into `J`
# with `A`'s Dirichlet rows; negated in place, where the pattern check always matches.
@inline function _sd_jacobian!(J, jf::JacobianForm, sd, u, t)
    jacobian!(J, jf, u)
    return _negate_into!(J, J)
end

# Same pattern by construction (`jacobian_prototype` hands the solver a copy of `A`, a CSC
# copy on a `SparseMatrixCSR` backend), so the stored values line up one for one and no
# structural search is needed. The check needs `colptr` as well as `rowvals`: equal row
# sequences with different column breaks would put `-nzA` in the wrong slots (#703).
@inline function _negate_into!(J::SparseMatrixCSC, A::SparseMatrixCSC)
    nzJ = nonzeros(J)
    nzA = nonzeros(A)
    if size(J) == size(A) && SparseArrays.getcolptr(J) == SparseArrays.getcolptr(A) &&
       length(nzJ) == length(nzA) && rowvals(J) == rowvals(A)
        @. nzJ = -nzA
        return J
    end
    return _negate_into_generic!(J, A)
end

@inline _negate_into!(J, A) = _negate_into_generic!(J, A)

function _negate_into_generic!(J, A)
    copyto!(J, A)
    @. J = -J
    return J
end

# The same values and pattern without the copy of `J` that a sparse broadcast onto itself
# makes on every call (#1651). That broadcast stores no zeros, hence `dropzeros!`.
function _negate_into_generic!(J::SparseMatrixCSC, A)
    copyto!(J, A)
    nzJ = nonzeros(J)
    @. nzJ = -nzJ
    return SparseArrays.dropzeros!(J)
end

"""
    jacobian_prototype(sd::Semidiscretization) -> AbstractMatrix

Return a matrix carrying the sparsity of `∂/∂u (F(t) - A u)`, for a solver to use as its
Jacobian cache.

This is the pattern of the assembled operator, Dirichlet rows included, which is what the
system's Jacobian has when the operator does not read `u`. With `coefficients` it is the
pattern of `a + ∂a` ([`jacobian_form`](@ref)), wider than `A`'s where a coefficient reads
neighbouring points. [`jacobian_pattern`](@ref) answers the different question of what a
*Newton residual*'s Jacobian looks like when the form's coefficients depend on the solution.

See also [`jacobian!`](@ref).
"""
@inline jacobian_prototype(sd::Semidiscretization) = _sd_prototype(sd.jacobian_form, sd)
@inline _sd_prototype(::Nothing, sd) = copy(sd.operator_matrix)
@inline _sd_prototype(jf::JacobianForm, sd) = jacobian_prototype(jf)

# The storage `_ode_function` hands OrdinaryDiffEq for the Jacobian prototype and the mass
# matrix. Identity here; the `SparseMatricesCSR` extension converts a `SparseMatrixCSR` to
# `SparseMatrixCSC`, the only sparse layout the solver's `similar`, broadcasts and
# factorizations accept.
@inline _ode_storage(A) = A

# --- Display ------------------------------------------------------------------------ #
#
# Without these a `Semidiscretization` falls through to Julia's default and prints every
# nested type parameter of both forms and the space -- over 1500 characters, the same defect
# `ScalarGridSpace` carries its own pair of methods for (gpena/Bramble.jl#17). Two-argument
# `show` is the embeddable one-liner; `MIME"text/plain"` is the detailed block
# (gpena/Bramble.jl#45).

function Base.show(io::IO, sd::Semidiscretization)
    n = ndofs(sd.space)
    print(io, "Semidiscretization{", n, " dofs, ", length(sd.labels), " constrained label")
    print(io, length(sd.labels) == 1 ? "" : "s", "}")
    return nothing
end

function Base.show(
        io::IO, ::MIME"text/plain",
        sd::Semidiscretization{A, L, S, MT, MM, VT, BC, LB, CP, ST, TR, R}
) where {A, L, S, MT, MM, VT, BC, LB, CP, ST, TR, R}
    return show_block(io) do io
        pp = PrettyPrinter(io)
        printstyled(io, "Semidiscretization"; bold = true, color = :cyan)
        print(io, " {")
        printstyled(io, "M uₕ' = F(t) - A uₕ"; color = :yellow)
        println(io, "}:")

        pp_indented = with_indent(pp, 1)
        print_key_value(pp_indented, "Space", sprint(show, sd.space); separator = ": ")
        print_key_value(
            pp_indented,
            "Operator",
            _operator_description(sd.operator_matrix);
            separator = ": "
        )
        print_key_value(
            pp_indented, "Constraints", _constraints_description(sd); separator = ": "
        )
        return print_key_value(
            pp_indented, "Reassembled", R ? "every step" : "once"; separator = ": "
        )
    end
end

# `nonzeros` only exists for a `SparseMatrixCSC`; a dense-backend matrix (the matrix-type
# seam, gpena/Bramble.jl#12) has no separate notion of "stored" entries, so every entry
# counts.
@inline _stored_count(A::SparseMatrixCSC) = length(nonzeros(A))
@inline _stored_count(A::AbstractMatrix) = length(A)

@inline _operator_description(A) = string(size(A, 1), "×", size(A, 2), ", ", _stored_count(A), " stored")

Base.summary(sd::Semidiscretization) = sprint(show, sd)
