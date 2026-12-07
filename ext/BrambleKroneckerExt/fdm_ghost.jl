# ext/BrambleKroneckerExt/fdm_ghost.jl: `fdm_*` on forms over ghost spaces, through the
# reduced Kronecker operator, and the preconditioner's `ldiv!`. `ext/BrambleKroneckerExt.jl`
# includes `fdm_ghost.jl` last, after `fdm_refill.jl`.

# --- 5. Forms on ghost spaces ------------------------------------------------------ #
#
# A form on ghost spaces (#781) is solved through its reduced Kronecker operator, which
# `kronecker_operator` builds from 1D closures when every ghost is eliminated by one
# relation per facet along its normal, and refuses otherwise with an `ArgumentError` naming
# `assemble(a)`. The operator's degrees of freedom are the physical points no Dirichlet
# relation fixes, so `dirichlet = :boundary`, which drops the first and last point of every
# axis, would drop the wrong ones: Dirichlet facets are relations `u => g` of the space
# instead, and any `dirichlet` is refused by name. A 1D form has no Kronecker factors and
# is refused as on a plain space. A form over polygon spaces is refused first, naming
# polygon spaces: their closure is never a product of 1D closures (ghost_kronecker.jl).

_fdm_ast_form(a::BilinearForm) = a
_fdm_ast_form(a::Bramble.GhostBilinearForm) = a.padded

function _fdm_operator(a::Bramble.GhostBilinearForm{D}, dirichlet;
        precond::Bool = false,
        caller::String = precond ? "fdm_preconditioner" : "fdm_solve") where {D}
    Bramble._ghost_kron_polygon(a) && Bramble._throw_ghost_kron_polygon(caller)
    dirichlet === nothing || _throw_fdm_ghost_dirichlet(dirichlet; precond = precond)
    D == 1 && _throw_fdm_not_separable(a; precond = precond)
    return first(Bramble._kron_operator(a)), nothing   # quiet, as the method above
end

@noinline function _throw_fdm_ghost_dirichlet(dirichlet; precond::Bool = false)
    caller = precond ? "fdm_preconditioner" : "fdm_solve"
    throw(
        ArgumentError(
        "$caller on a form over ghost spaces takes no dirichlet (got $(repr(dirichlet))): " *
        "its unknowns are the points the space's relations leave free, so pose each " *
        "Dirichlet facet as a relation `u => g` of the space (see `constrained`), or " *
        "solve assemble(a; dirichlet) with a sparse direct solve instead.",
    ),
    )
end

"""
    fdm_solve(a::Bramble.GhostBilinearForm, F::AbstractVector; dirichlet = nothing) -> Vector

Solve `assemble(a) \\ F` for a form on ghost spaces ([`GhostGridSpace`](@ref)) from
one-dimensional factorisations of its reduced [`kronecker_operator`](@ref)`(a)`, as the
`BilinearForm` method does from the plain one. That operator exists when every ghost is
eliminated by one relation per facet along its normal (`u => g`, `∂ₙ(u)`, or
`α * u + β * ∂ₙ(u)` with constant `α` and `β`); the form must then be Laplacian-like on it.
`fdm_factorize(a)`, `fdm_factorize!(f, a)` and `fdm_preconditioner(a)` take ghost-space
forms the same way.

A Dirichlet facet is a relation `u => g` of the space, which removes its points from the
unknowns; the `dirichlet` keyword is refused. The data `g` of the relations enter the
right-hand side `assemble(l)`, not the operator.

# Throws

  - `ArgumentError` naming `assemble(a)`: the closure is not separable (a conormal
    `∂ₙ(u; K)` with off-diagonal `K`, a coefficient varying along a facet, a ghost kept as
    an unknown), a term is not separable, or the form is 1D; or, as for the `BilinearForm`
    method, the form is not Laplacian-like or is singular.
  - `ArgumentError` naming polygon spaces: a space is one of `polygon_spaces`, whose
    closure is never a product of 1D closures; solve `assemble(a, l)` with `pde_solve`.
  - `ArgumentError`: `dirichlet` is given.
  - `DimensionMismatch`: `F`'s length is not `ndofs` of the space.
"""
function Bramble.fdm_solve(a::Bramble.GhostBilinearForm, F::AbstractVector;
        dirichlet = nothing)
    K, dirichlet = _fdm_operator(a, dirichlet)
    return _fdm_solve_core(K, F, dirichlet)
end

function Bramble.fdm_factorize!(f::_AnyFactorization,
        a::Bramble.GhostBilinearForm)
    f.form[] === a && _fdm_cached!(f, f.op[]) && return f
    K, _ = _fdm_operator(a, nothing; caller = "fdm_factorize!")
    Bramble.fdm_factorize!(f, K)
    return _fdm_record!(f, a, K)
end

function LinearAlgebra.ldiv!(y::AbstractVector, P::Bramble.FDMPreconditioner,
        x::AbstractVector)
    return _fdm_ldiv!(y, P.factorization, x, true)
end

LinearAlgebra.ldiv!(P::Bramble.FDMPreconditioner, x::AbstractVector) = ldiv!(x, P, x)

