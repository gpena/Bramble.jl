# ext/BrambleKroneckerExt.jl: `Kronecker.jl` interop and fast diagonalisation for a
# separable `BilinearForm`, layered on top of the dependency-free `KroneckerLinearOperator` in
# `src/assembly/kronecker.jl`.
#
# This file holds the `using` block, `Kronecker.kronecker` (piece 1) and the precompile
# workload. Piece 2, fast diagonalisation, is in `BrambleKroneckerExt/`, included in this
# order right before the workload: `fdm_classify.jl` (classification and the derivation),
# `fdm_factorizations.jl` (the symmetric `sygvd` and the Schur `gges3` factorisations, with
# their `@eval` loops and `__init__`), `fdm_solve.jl` (solve and the `fdm_*` API),
# `fdm_refill.jl` (`fdm_factorize!` and the `potrf` loop) and `fdm_ghost.jl` (forms on ghost
# spaces).
#
# Two independent pieces, both read `KroneckerLinearOperator`'s own `terms` (each a
# `KroneckerTerm` of `scales` and `factors`, `src/assembly/kronecker.jl`) rather than
# re-walking the form's AST:
#
#   1. `Kronecker.kronecker(K)`: the same object as `SparseMatrixCSC(K)`
#      (`src/assembly/kronecker_apply.jl`), built from `Kronecker.jl`'s own `⊗` instead of
#      `kron` -- for a single term this stays the lazy `KroneckerProduct` `Kronecker.jl` itself
#      returns from `⊗`; summing more than one term falls back to `Kronecker.jl`'s own
#      `AbstractMatrix` `+`, which materialises (verified directly: `A ⊗ B` agrees with
#      `kron(A, B)`, not `kron(B, A)`, so no axis-order flip is needed against
#      `SparseMatrixCSC(K)`'s own `foldl(kron, reverse(factors))` convention).
#   2. `fdm_solve`: a direct solve for a Laplacian-like system `assemble(a) \ F`
#      (optionally with homogeneous Dirichlet on the whole mesh boundary) by fast
#      diagonalisation, or by a generalised Schur factorisation when an axis operator is
#      not symmetric, refusing every other form -- see the derivation comments in
#      `BrambleKroneckerExt/fdm_classify.jl`.
#
# `Kronecker.kronecker` is `Kronecker.jl`'s own generic function, extended here like any
# other package extension method. `fdm_solve` is Bramble's: `src/Bramble.jl` declares
# `function fdm_solve end` and exports it, the same shape `_mumps_factorize` has for the
# MUMPS extension, and the methods in `BrambleKroneckerExt/` attach to that binding. They
# must therefore be written `function Bramble.fdm_solve(...)`, dot-qualified: an unqualified
# `function fdm_solve(...)` alongside `using Bramble: Bramble` defines a *different*
# function local to this module, which then answers nobody's call to `Bramble.fdm_solve`.
# That is what happened here first, and it is silent -- the extension loads, the tests that
# reach it through `Base.get_extension` pass, and only the exported spelling stays empty.
module BrambleKroneckerExt

using Bramble:
               Bramble,
               BilinearForm,
               is_separable,
               kronecker_operator,
               KroneckerLinearOperator,
               domain,
               interval,
               ×,
               mesh,
               gridspace,
               boundary_symbols,
               form,
               assemble,
               Rₕ,
               inner₊,
               ∇ₕ,
               innerₕ
using Kronecker: Kronecker, ⊗
using LinearAlgebra: LinearAlgebra, BlasInt, Diagonal, Symmetric, isposdef, issymmetric,
                     ldiv!, mul!
using LinearAlgebra.BLAS: @blasfunc, libblastrampoline
using SparseArrays: SparseMatrixCSC, nonzeros, nzrange, rowvals, sparse
using PrecompileTools: @setup_workload, @compile_workload

# --- 1. Conversion to a Kronecker.jl object ------------------------------------------ #

# One term's coefficient times its Kronecker product, last axis leftmost -- the same
# convention `SparseMatrixCSC(K)` uses (`src/assembly/kronecker_apply.jl`), with `⊗` standing
# in for `kron` (they agree, module docstring above). The coefficient goes through `_kron_scalar`
# as in `SparseMatrixCSC(K)`, so a Float32 `K` stays Float32 (gpena/Bramble.jl#600) while a
# Dual or Complex `Ref` coefficient keeps its own type, which `T(c)` would not.
@inline function _kron_jl_term(term, ::Type{T}) where {T}
    c = Bramble._kron_coeff(T, term.scales)
    return c * foldl(⊗, reverse(term.factors))
end

"""
    Kronecker.kronecker(K::KroneckerLinearOperator) -> AbstractMatrix

Convert `K` (see [`kronecker_operator`](@ref)) into the equivalent `Kronecker.jl` object: the
sum, over `K`'s terms, of `coefficient * (F_D ⊗ ... ⊗ F_1)` built with `Kronecker.jl`'s own
`⊗`. A single-term `K` (for instance a bare `innerₕ(u, v)`) stays the lazy
`Kronecker.KroneckerProduct` `⊗` itself returns; summing two or more terms falls back to
`Kronecker.jl`'s own `AbstractMatrix` addition, which materialises a plain `Matrix` -- the
same thing calling `+` on two `Kronecker.jl` objects of unrelated shape does anywhere else,
not a limitation specific to this method.

`collect(Kronecker.kronecker(K))` and `Matrix(Kronecker.kronecker(K))` agree with
`SparseMatrixCSC(K)` (`src/assembly/kronecker_apply.jl`) -- both are the same sum of Kronecker
products, read off the same `K.terms`.

# Examples

```julia
Ωₕ = mesh(domain(interval(0.0, 1.0) × interval(0.0, 1.0)), (9, 7), (false, false))
Wₕ = gridspace(Ωₕ)
K = kronecker_operator(form(Wₕ, Wₕ, (u, v) -> innerₕ(u, v) + inner₊(∇ₕ(u), ∇ₕ(v))))
collect(Kronecker.kronecker(K)) ≈ SparseMatrixCSC(K)
```

See also: [`kronecker_operator`](@ref), [`KroneckerLinearOperator`](@ref).
"""
function Kronecker.kronecker(K::KroneckerLinearOperator{T}) where {T}
    Bramble._kron_check_fresh(K)
    terms = K.terms
    result = _kron_jl_term(terms[1], T)
    for term in Base.tail(terms)
        result = result + _kron_jl_term(term, T)
    end
    return result
end

include("BrambleKroneckerExt/fdm_classify.jl")
include("BrambleKroneckerExt/fdm_factorizations.jl")
include("BrambleKroneckerExt/fdm_solve.jl")
include("BrambleKroneckerExt/fdm_refill.jl")
include("BrambleKroneckerExt/fdm_ghost.jl")

# Warms this extension's entry points -- `Kronecker.kronecker` and both `fdm_solve` calls
# (unconstrained and `dirichlet = :boundary`) -- on a 2D separable, constant-coefficient
# form, and the Schur route on that form plus an advection term. They are only reachable
# once `Kronecker` is loaded, so only this extension's own precompile pass reaches them.
if Bramble.PRECOMPILE_WORKLOAD
    @setup_workload begin
        Ω = domain(interval(0.0, 1.0) × interval(0.0, 1.0), :boundary =>
            boundary_symbols(interval(0.0, 1.0) × interval(0.0, 1.0)))
        Ωₕ = mesh(Ω, (8, 8), (false, false))
        Wₕ = gridspace(Ωₕ)
        a = form(Wₕ, Wₕ, (u, v) -> innerₕ(u, v) + inner₊(∇ₕ(u), ∇ₕ(v)))
        b = form(Wₕ, Wₕ, (u, v) -> innerₕ(u, v) + inner₊(∇ₕ(u), ∇ₕ(v)) +
                                   innerₕ(Bramble.D₋ₓ(u), v))
        fₕ = Rₕ(Wₕ, x -> 1.0)
        l = form(Wₕ, v -> innerₕ(fₕ, v))
        F = assemble(l)

        @compile_workload begin
            K = kronecker_operator(a)
            Kronecker.kronecker(K)
            Bramble.fdm_solve(a, F)
            Bramble.fdm_solve(a, F; dirichlet = :boundary)
            Bramble.fdm_solve(b, F)
            Bramble.fdm_preconditioner(a; dirichlet = :boundary)
            Bramble.fdm_solve!(similar(F), Bramble.fdm_factorize(b), F)
            # The operator's own `*`, in 2D here and in 3D below.
            kronecker_operator(a) * F

            # 3D, non-uniform: a KroneckerLinearOperator{Float64, 3} is otherwise never built.
            Ω3 = domain(Bramble.box((0.0, 0.0, 0.0), (1.0, 1.0, 1.0)))
            W3 = gridspace(mesh(Ω3, (4, 3, 3), (false, false, false)))
            a3 = form(W3, W3, (u, v) -> innerₕ(u, v) + inner₊(∇ₕ(u), ∇ₕ(v)))
            b3 = form(W3, W3, (u, v) -> innerₕ(u, v) + inner₊(∇ₕ(u), ∇ₕ(v)) +
                                        innerₕ(Bramble.D₋ₓ(u), v))
            a3d = form(W3, W3, (u, v) -> inner₊(∇ₕ(u), ∇ₕ(v)))
            F3 = assemble(form(W3, v -> innerₕ(Bramble.element(W3, 1.0), v)))
            K3 = kronecker_operator(a3)
            K3 * F3
            Kronecker.kronecker(K3)
            Bramble.fdm_solve(a3, F3)
            Bramble.fdm_solve(a3, F3; dirichlet = :boundary)
            Bramble.fdm_solve(b3, F3)
            Bramble.fdm_solve(a3d, F3; dirichlet = :boundary)
            Bramble.fdm_preconditioner(a3; dirichlet = :boundary)
        end
    end
end

end
