# gmg_cycles.jl: the cycles of geometric multigrid and the
# preconditioner and solver built on them.
#
# Every level is rediscretised: `build(gridspace(H[l]))` gives the level's form, applied
# matrix-free, because a form embeds its spaces and cannot move between levels, and the
# Galerkin product `Pᵀ A P` would need the matrices matrix-free application avoids. The
# coarsest level alone is assembled, densely, and factorised once; the default hierarchy
# coarsens until an axis would drop below three points, so it is small by construction.
#
# `build` may return a form on ghost spaces built on `mesh(W)` instead, on every level: its
# levels then hold degrees of freedom, not points, and gmg_ghost.jl holds the transfers
# through their physical nodes, the reduced diagonal the smoothers read, and the coarsest
# factorisation, bordered by the constant when that lies in the kernel (pure Neumann).
#
# A cycle recurses on the level index and works on vectors stored per level in the
# preconditioner: `x[l]` the correction, `b[l]` the restricted residual, `r[l]` the residual
# (and then the prolongated correction). The finest level's iterate and right-hand side are
# the caller's, so `x[L]` is empty unless the hierarchy has one level. A cycle allocates
# nothing on a serial policy. On complex or `Dual` vectors the four entry points
# (`v_cycle!`, `w_cycle!`, `fmg!`, `smooth!`) run on the real and imaginary parts, or on
# the value and each partial, apart (`_run_by_parts!`), so the cycles below only ever see
# the hierarchy's real work vectors.
#
# Post-smoothing is the adjoint of pre-smoothing (`_gmg_post_smooth!`: red-black runs
# reversed), and restriction is `Pᵀ` (`coarsen!`), so with `ν₁ == ν₂` the V- and W-cycles
# from a zero guess are symmetric operators, which conjugate gradients needs.

"""
    GMGPreconditioner{T, H, Op, S, F, V <: AbstractVector{T}, G} <: AbstractMatrixFreePreconditioner{T}

A geometric multigrid cycle as a preconditioner: `ldiv!(y, P, x)` sets `y` to one cycle for
`A y = x` from `y = 0`, where `A` is the finest level's form. It holds the
[`GeometricMeshHierarchy`](@ref), one [`MatrixFreeOperator`](@ref) and one smoother per
level, the dense factorisation of the coarsest level's matrix, and the per-level work
vectors (of each level's [`ndofs`](@ref)), so an application allocates nothing on a
[`CpuSerial`](@ref) policy and one `P` must not be applied from two tasks at once. Build one
with [`gmg_preconditioner`](@ref); the cycles themselves are [`v_cycle!`](@ref),
[`w_cycle!`](@ref) and [`fmg!`](@ref).

A real `P` applied to a complex `x` acts on its real and imaginary parts separately,
`P⁻¹ x = P⁻¹ re(x) + i P⁻¹ im(x)`, and that application allocates its real scratch vectors.
A [`ForwardDiff.Dual`](https://juliadiff.org/ForwardDiff.jl/stable/) `x` is applied to its
value and to each partial apart, in the same way (see [`gmg_preconditioner`](@ref)).

# Type parameters
- `T`: The element type of `A`.
- `H`: The hierarchy type.
- `Op`: The operator type of the levels.
- `S`: The smoother type of the levels.
- `F`: The type of the coarsest level's factorisation.
- `V`: The vector type of the work vectors.
- `G`: `Nothing` on plain spaces; on ghost spaces, the type of the map from each level's
  degrees of freedom to its physical nodes, which the transfers go through.

See also: [`gmg_preconditioner`](@ref), [`gmg_solve`](@ref),
[`AbstractMatrixFreePreconditioner`](@ref).
"""
struct GMGPreconditioner{T, H <: GeometricMeshHierarchy, Op, S, F, V <: AbstractVector{T}, G} <:
       AbstractMatrixFreePreconditioner{T}
    hierarchy::H
    ops::Vector{Op}
    smoothers::Vector{S}
    coarse::F
    x::Vector{V}
    b::Vector{V}
    r::Vector{V}
    cycle::Symbol
    ν₁::Int
    ν₂::Int
    "`nothing`, or on ghost spaces the physical nodes of each level's degrees of freedom."
    transfer::G
end

Base.size(P::GMGPreconditioner) = size(last(P.ops))

function Base.show(io::IO, P::GMGPreconditioner)
    H = P.hierarchy
    L = length(H)
    print(
        io, "GMGPreconditioner{", P.cycle, "(", P.ν₁, ",", P.ν₂, "), ", L, " level",
        L == 1 ? "" : "s", ", ", npoints(H[1], Tuple), " to ", npoints(H[end], Tuple),
        " pts}"
    )
    return nothing
end

# The largest dense coarsest level `gmg_preconditioner` factorises.
const _GMG_MAX_COARSE_DOFS = 4096

# Whether every axis of `n` points with more than one coarsens `L` times by 2 and keeps at least
# three points. `L` is an argument, not captured, so the loop below never boxes it.
_gmg_coarsens(n, L::Int) = all(k -> k == 1 || (trailing_zeros(k - 1) >= L && (k - 1) >> L >= 2), n)

# The most levels coarsening by 2 allows with at least three points left on every axis that
# has more than one.
function _gmg_default_levels(Ωₕ::AbstractMeshType)
    n = npoints(Ωₕ, Tuple)
    any(>(1), n) || return 1
    L = 1
    while _gmg_coarsens(n, L)
        L += 1
    end
    return L
end

"""
    gmg_preconditioner(build, Ωₕ::AbstractMeshType; levels = nothing, cycle = :V, ν₁ = 2, ν₂ = 2, smoother = chebyshev_smoother) -> GMGPreconditioner

The geometric multigrid preconditioner of the form `build(gridspace(Ωₕ))`. `ldiv!(y, P, x)`
runs one cycle for `A y = x` from `y = 0` over the hierarchy
[`GeometricMeshHierarchy`](@ref)`(Ωₕ, levels)`. Each level `l` is rediscretised, so its
form is `build(gridspace(H[l]))`, applied through [`matrix_free_operator`](@ref) under the
backend's execution policy, and smoothed by `smoother(op)`. Levels are joined by
[`prolongate!`](@ref) and [`coarsen!`](@ref) (`Pᵀ`, unscaled, since Bramble's forms carry
the discrete measure). The coarsest level's matrix is assembled, stored dense and
LU-factorised once, and solved exactly. When the constant lies in its kernel (pure Neumann,
on plain or ghost spaces), it is bordered by the constant and its solve returns the
mean-zero solution, so a compatible right-hand side (`b = A x`) converges to some solution
of `A u = b`.

A V-cycle on level `l` smooths `ν₁` times, restricts the residual, runs one cycle on level
`l - 1` from zero (two for a W-cycle), adds the prolongated correction and smooths `ν₂`
times with the adjoint smoother (a [`RedBlackGaussSeidel`](@ref) runs black then red). With
`ν₁ == ν₂` and an SPD `A`, the V- and W-cycles are symmetric positive definite, and
conjugate gradients may use them (`Pl = P` in `LinearSolve`'s `KrylovJL_CG`). The full
multigrid cycle `:FMG` ([`fmg!`](@ref)) is a linear operator but not symmetric.

`build(W)` must return a square [`BilinearForm`](@ref) on the scalar grid space `W` it is
given, with no Dirichlet rows (a form carries none; `A` is `assemble(build(W))`), or a
square form on ghost spaces built on `mesh(W)`, such as `form(Cₕ, Cₕ, f)` with `Cₕ =
constrained(gridspace(mesh(W); ghosts = ...), relations)`. On ghost spaces, every level has
ghosts on the same facets and every ghost is eliminated by a relation; Dirichlet relations
`u => g` are allowed, and the unknowns of each level are its [`ndofs`](@ref). Neumann,
Robin, mixed and pure Neumann relations all work. The smoothers read the reduced diagonal,
and red-black Gauss-Seidel is refused. Conjugate gradients needs `A` SPD, such as mass plus
diffusion with natural boundary conditions. A Dirichlet problem needs its constrained rows
eliminated or lifted into the right-hand side before a form without them is passed here.
Every grid function in the form (a coefficient `Rₕ(W, κ)`, say) must be built from `W`
inside `build`: one built on the finest space and captured is accepted on every level and
gives a wrong coarse operator.

On meshes whose cells have bounded aspect ratio, CG iteration counts do not grow with the
mesh: with the defaults, mass plus variable diffusion took 6 iterations (relative residual
`1e-8`) at every size from 2D 33² to 513², and 7 from 3D 17³ to 129³, on uniform points each
jittered by up to `±0.3h`; the W-cycle took 5 and full multigrid 4 at 65². The smoothers
are point smoothers, and they stall where cells are stretched (see
[`AbstractSmoother`](@ref)). On the random meshes of `mesh(…, false)`, whose largest cell
aspect ratio grows with `n` (96 at 33², 52600 at 513²), CG took 14–25, 26–37 and 32–116
iterations at 2D 33², 65² and 129² over four draws, and 87 at 513² in one. A random base
mesh refined with [`iterative_refinement!`](@ref) keeps its aspect ratio, but each stretched
base cell becomes a block of stretched cells, and iterations still grow per level: 11, 16, 21, 26, 26 from
17² to 257² from a 2D base of 9² (aspect ratio 10.9); 23 to 56 over 33² to 257² from a
base of 17² (aspect ratio 43); 14 to 29 over 9³ to 65³ from a 3D base of 5³ (aspect ratio
15); 21 to 41 over 17³ to 65³ from a base of 9³ (aspect ratio 36). Red-black Gauss-Seidel
gave the same counts.

Construction builds one form, operator and smoother per level (the default smoother runs
[`max_eigenvalue_estimate`](@ref)'s 10 products per level), assembles the coarsest matrix,
and allocates three work vectors per level. The work vectors live in `P`, so one
preconditioner must not be applied from two tasks at once. On a threaded policy an
application allocates only the task launches of its products with `A` and its transfers:
that grows with the number of products (a W-cycle doubles the cycles per level) but not with
the grid size.

A `ForwardDiff.Dual` vector on a real `P` is not copied into the work vectors, which are
real. `P \\ x`, `ldiv!`, [`v_cycle!`](@ref), [`w_cycle!`](@ref) and [`fmg!`](@ref) apply `P`
to the value of the vector and to each of its partials, and combine the results: the
cycle is linear in its vector, so this is the `Dual` result. That path allocates the real
parts and the combined vector on every call; a real vector still allocates nothing. A
hierarchy built with `Dual` coefficients applies a `Dual` vector of the same tag
directly. A real iterate cannot hold the result of a `Dual` right-hand side. A complex
`Dual` vector is split into its real and imaginary parts first, and each part goes as
above.

# Arguments
- `build`: A function of a [`ScalarGridSpace`](@ref) `W` returning a square
  [`BilinearForm`](@ref) on `W`, or a square form on ghost spaces built on `mesh(W)`.
- `Ωₕ`: The finest mesh.

# Keywords
- `levels`: The number of levels, `Ωₕ` included, an integer (`nothing` by default, for as many as
  coarsening by 2 allows while every axis with more than one point keeps at least three, so
  33² gives 5 levels down to 3², and 97 points, with `96 = 3 ⋅ 2⁵`, give 6 down to 4).
- `cycle`: `:V`, `:W` or `:FMG`, the cycle `ldiv!` runs (`:V` by default).
- `ν₁`, `ν₂`: The number of [`smooth!`](@ref) calls before and after the coarse
  correction (`2` each by default).
- `smoother`: A function of a level's [`MatrixFreeOperator`](@ref) returning its
  [`AbstractSmoother`](@ref) (default: `chebyshev_smoother`, degree 2, which damped
  most per product with `A` in the two-grid measurements of [`chebyshev_smoother`](@ref)). A
  smoother other than the three Bramble provides is post-smoothed with `smooth!` as well,
  so it must be self-adjoint in the `A` inner product for the cycle to be symmetric.

# Returns
- [`GMGPreconditioner`](@ref).

# Throws
- `ArgumentError`: `cycle` is not `:V`, `:W` or `:FMG`, `ν₁` or `ν₂` is negative, or
  `ν₁ + ν₂ == 0` (no smoothing leaves the cycle singular).
- `ArgumentError`: `levels` is not an integer, or is invalid for `Ωₕ` (see
  [`GeometricMeshHierarchy`](@ref)).
- `ArgumentError`: `build(W)` does not return a square form on `W` or on ghost spaces on
  `mesh(W)`, returns a form on ghost spaces on some levels only, or with ghosts on other
  facets than on the finest level.
- `ArgumentError`: on ghost spaces, a ghost is kept as an unknown (a ghosted facet without a
  relation), or the trial and test spaces have different degrees of freedom.
- `ArgumentError`: `build(W)` returns a form over polygon spaces (`polygon_spaces`), and so
  does `gmg_preconditioner(a)` on one: multigrid on them is gpena/Bramble.jl#846.
- `ArgumentError`: `smoother(op)` does not return an [`AbstractSmoother`](@ref).
- `ArgumentError`: the coarsest level has more than 4096 points: `Ωₕ`'s point counts minus
  one need a larger power of two as a factor.
- `ArgumentError`: the backend's policy is a [`GpuPolicy`](@ref); device execution is
  tracked on [milestone 38](https://github.com/gpena/Bramble.jl/milestone/38).

# Examples
The V-cycle is symmetric.
```jldoctest
using Bramble, LinearAlgebra
Ωₕ = mesh(domain(interval(0.0, 1.0) × interval(0.0, 1.0)), (33, 33), (true, true))
P = gmg_preconditioner(W -> form(W, W, (u, v) -> innerₕ(u, v) + inner₊(∇ₕ(u), ∇ₕ(v))), Ωₕ)
x, y = rand(33^2), rand(33^2)
(length(P.hierarchy), dot(P \\ x, y) ≈ dot(x, P \\ y))

# output
(5, true)
```

See also: [`GMGPreconditioner`](@ref), [`gmg_solve`](@ref), [`v_cycle!`](@ref),
[`GeometricMeshHierarchy`](@ref).
"""
function gmg_preconditioner(
        build, Ωₕ::AbstractMeshType; levels = nothing, cycle::Symbol = :V,
        ν₁::Integer = 2, ν₂::Integer = 2, smoother = chebyshev_smoother
)
    H, forms = _gmg_level_forms(build, Ωₕ, levels, cycle, ν₁, ν₂)
    return _gmg_preconditioner(H, forms, cycle, ν₁, ν₂, smoother)
end

# The hierarchy and the form `build` returns on each of its levels, coarsest first, after
# the checks on the keywords of `gmg_preconditioner`.
function _gmg_level_forms(build, Ωₕ::AbstractMeshType, levels, cycle::Symbol,
        ν₁::Integer, ν₂::Integer)
    cycle in (:V, :W, :FMG) ||
        throw(ArgumentError("gmg_preconditioner needs cycle :V, :W or :FMG, got :$cycle"))
    (ν₁ >= 0 && ν₂ >= 0 && ν₁ + ν₂ >= 1) || throw(
        ArgumentError("gmg_preconditioner needs ν₁, ν₂ >= 0 and ν₁ + ν₂ >= 1, got $ν₁ and $ν₂"),
    )
    levels === nothing || levels isa Integer ||
        throw(
            ArgumentError("gmg_preconditioner needs an integer number of levels, got $levels"),
        )
    L = levels === nothing ? _gmg_default_levels(Ωₕ) : Int(levels)
    H = GeometricMeshHierarchy(Ωₕ, L)
    nc = npoints(H[1])
    nc <= _GMG_MAX_COARSE_DOFS || _throw_gmg_coarse(H)
    # Finest first: a form `build` can make on `Ωₕ` alone (a polygon's) is refused by name
    # before a coarser level fails to build it.
    forms = reverse!([_gmg_level_form(build, H[l], l) for l in L:-1:1])
    return H, forms
end

# The preconditioner on the hierarchy `H` from its level forms, coarsest first.
function _gmg_preconditioner(H, forms, cycle::Symbol, ν₁::Integer, ν₂::Integer, smoother)
    L = length(H)
    _gmg_check_level_kinds(forms)
    ops = [matrix_free_operator(a) for a in forms]
    smoothers = [_gmg_level_smoother(smoother, op, l) for (l, op) in enumerate(ops)]
    T = eltype(first(ops))
    coarse = _gmg_coarse_factor(T, first(forms))
    transfer = _gmg_transfer(forms, H, T)
    vec_of(n) = zeros(T, n)
    n = [size(op, 1) for op in ops]
    x = [vec_of(l < L || L == 1 ? n[l] : 0) for l in 1:L]
    b = [vec_of(n[l]) for l in 1:L]
    r = [vec_of(l > 1 ? n[l] : 0) for l in 1:L]
    return GMGPreconditioner{
        T, typeof(H), eltype(ops), eltype(smoothers), typeof(coarse), eltype(x),
        typeof(transfer)}(
        H, ops, smoothers, coarse, x, b, r, cycle, Int(ν₁), Int(ν₂), transfer
    )
end

# A form passed alone, where `build` and a mesh are needed: a form over polygon spaces is
# refused by name (#846), as `build` returning one is; any other has no method.
function gmg_preconditioner(a::GhostBilinearForm; kwargs...)
    (trial_space(a).rows.polygon || test_space(a).rows.polygon) && _throw_gmg_polygon()
    throw(MethodError(gmg_preconditioner, (a,)))
end

# The form `build` returns on level `l`, checked to be square on that level's mesh; a form
# on ghost spaces is checked in gmg_ghost.jl.
function _gmg_level_form(build, Ωl, l)
    a = build(gridspace(Ωl))
    a isa GhostBilinearForm && return _gmg_ghost_level_form(a, Ωl, l)
    a isa BilinearForm || throw(
        ArgumentError(
        "gmg_preconditioner: build(W) must return a BilinearForm, or one on ghost spaces " *
        "built on mesh(W), got a $(nameof(typeof(a))) on level $l",
    ),
    )
    Wu, Wv = trial_space(a), test_space(a)
    ok = Wu isa ScalarGridSpace && Wv isa ScalarGridSpace && mesh(Wu) === Ωl &&
         mesh(Wv) === Ωl
    ok || throw(
        ArgumentError(
        "gmg_preconditioner: build(W) must return a form whose trial and test spaces are " *
        "scalar grid spaces on the mesh of W (level $l)",
    ),
    )
    return a
end

# The coarsest level's dense LU on plain and ghost spaces alike. When `bordered`, `lu`
# factorises `[A e; eᵀ 0]`, `A` bordered by the constant `e`, and `w` holds the `n + 1`
# entries its solve works in; otherwise `lu` factorises `A` and `w` is empty.
struct _GMGCoarseLU{T, F <: Factorization{T}}
    lu::F
    w::Vector{T}
    bordered::Bool
end

function ldiv!(C::_GMGCoarseLU, x::AbstractVector)
    C.bordered || return ldiv!(C.lu, x)
    w = C.w
    n = length(x)
    copyto!(w, 1, x, 1, n)
    w[n + 1] = zero(eltype(w))
    ldiv!(C.lu, w)
    copyto!(x, 1, w, 1, n)
    return x
end

# The coarsest level's matrix, assembled dense and factorised, and bordered by the constant
# when the constant lies in its kernel (pure Neumann), so that its solve returns the
# mean-zero solution.
function _gmg_coarse_factor(::Type{T}, a) where {T}
    A = Matrix{T}(assemble(a))
    n = size(A, 1)
    _gmg_constant_in_kernel(A) || return _GMGCoarseLU(lu(A), T[], false)
    e = ones(T, n)
    B = [A e; transpose(e) zero(T)]
    return _GMGCoarseLU(lu(B), zeros(T, n + 1), true)
end

# Whether every row of `A` sums to zero up to the rounding of its own entries: then
# the constant is in the kernel (pure Neumann, no reaction). A row sum is a handful
# of entries whose exact sum is 0, so its rounding is a few `eps` times the row's
# absolute sum: at most `0.99 eps` on pure Neumann forms, plain and ghost, in 1D to
# 3D, Float32 and Float64, on uniform and jittered meshes of 3 to 17 points per axis.
# The per-row tolerance `4 eps` keeps a weak Robin `α` or reaction `c` out down to
# `α, c ~ 1e-15` relative to the row in `Float64`, and `c = 1e-4` on a 3×3 Float32
# mesh (`26 eps`, cond 4.8e5) unbordered; `64 eps` bordered it and the cycle stalled.
# A test on the whole of `A e` against `‖A‖` would border such a nonsingular matrix.
function _gmg_constant_in_kernel(A::AbstractMatrix{T}) where {T}
    tol = 4 * eps(real(T))
    for i in axes(A, 1)
        s, m = zero(T), zero(real(T))
        for j in axes(A, 2)
            s += A[i, j]
            m += abs(A[i, j])
        end
        abs(s) <= tol * m || return false
    end
    return true
end

@inline _gmg_trial_space(op::MatrixFreeOperator) = trial_space(op.form)

function _gmg_level_smoother(smoother, op, l)
    s = smoother(op)
    s isa AbstractSmoother || throw(
        ArgumentError(
        "gmg_preconditioner: smoother(op) must return an AbstractSmoother, got a " *
        "$(nameof(typeof(s))) on level $l",
    ),
    )
    return s
end

@noinline function _throw_gmg_coarse(H)
    throw(
        ArgumentError(
        "gmg_preconditioner: the coarsest of $(length(H)) levels has " *
        "$(npoints(H[1], Tuple)) points, more than the $_GMG_MAX_COARSE_DOFS it " *
        "factorises densely. Choose point counts n with n - 1 divisible by a larger " *
        "power of two on every axis with more than one point, so that more levels are " *
        "possible, or ask for more levels if the hierarchy allows them.",
    ),
    )
end

# --- Cycles ------------------------------------------------------------------------ #

"""
    v_cycle!(x, P::GMGPreconditioner, b) -> x

One V-cycle for `A x = b` from the iterate `x`, in place, with `A` the finest level's form
of `P`: `ν₁` smoothing steps, the coarse correction by one V-cycle on the next level from
zero (an exact solve on the coarsest), then `ν₂` adjoint smoothing steps. Allocates nothing
on a [`CpuSerial`](@ref) policy. The work vectors live in `P`, so it must not run on one `P`
from two tasks at once.

A real `P` applied to a complex `x` or `b` runs the cycle on the real and imaginary parts of
both separately and writes the two results back into `x`, which must be complex. That call
allocates real copies of both parts of `x` and `b`.

A `ForwardDiff.Dual` `x`, `b` or both on a real `P` are cycled by parts: the cycle is affine
in the pair `(x, b)`, so the value and each partial of the pair are cycled apart and
combined. A complex `Dual` is split into real and imaginary parts first. Either path
allocates, and the work vectors of `P` stay real.

# Arguments
- `x`: The iterate, overwritten: a vector of length `ndofs`, or a [`VectorElement`](@ref).
- `P`: The multigrid preconditioner.
- `b`: The right-hand side, not modified: a vector of length `ndofs`, or a
  [`VectorElement`](@ref). It must not alias `x`.

# Returns
- `x`, the iterate after the cycle.

# Throws
- `DimensionMismatch`: `x` or `b` has the wrong length.
- `ArgumentError`: `x` or `b` is not 1-based, or the two may alias.
- `ArgumentError`: `b` is complex or a `ForwardDiff.Dual` vector, `P` is real, and the
  element type of `x` cannot hold the result, a `Float64` one say.

# Examples
Each V-cycle divides the residual by more than five.
```jldoctest
using Bramble, LinearAlgebra
using Bramble: v_cycle!
Ωₕ = mesh(domain(interval(0.0, 1.0) × interval(0.0, 1.0)), (33, 33), (true, true))
build(W) = form(W, W, (u, v) -> innerₕ(u, v) + inner₊(∇ₕ(u), ∇ₕ(v)))
P = gmg_preconditioner(build, Ωₕ)
A = assemble(build(gridspace(Ωₕ)))
b, x = rand(33^2), zeros(33^2)
r₀ = norm(b)
v_cycle!(x, P, b)
r₁ = norm(b - A * x)
v_cycle!(x, P, b)
(r₁ < r₀ / 5, norm(b - A * x) < r₁ / 5)

# output
(true, true)
```

See also: [`w_cycle!`](@ref), [`fmg!`](@ref), [`gmg_preconditioner`](@ref).
"""
function v_cycle!(x::AbstractVector, P::GMGPreconditioner, b::AbstractVector)
    xd, bd = _gmg_cycle_data(:v_cycle!, P, x, b)
    _gmg_run!("v_cycle!", P, xd, bd, 1)
    return x
end

"""
    w_cycle!(x, P::GMGPreconditioner, b) -> x

One W-cycle for `A x = b` from the iterate `x`, in place: as [`v_cycle!`](@ref), but the
coarse correction on every level below the finest, except the coarsest, runs two cycles in
succession (the second from the first's result) instead of one. The coarsest level is solved
once per visit. Allocates nothing on a [`CpuSerial`](@ref) policy.

A real `P` applied to a complex `x` or `b` runs the cycle on the real and imaginary parts of
both separately and writes the two results back into `x`, which must be complex. That call
allocates real copies of both parts of `x` and `b`. A `ForwardDiff.Dual` `x` or `b`, complex
or not, is cycled by parts and allocates, as for [`v_cycle!`](@ref).

# Arguments
- `x`: The iterate, overwritten: a vector of length `ndofs`, or a [`VectorElement`](@ref).
- `P`: The multigrid preconditioner.
- `b`: The right-hand side, not modified: a vector of length `ndofs`, or a
  [`VectorElement`](@ref). It must not alias `x`.

# Returns
- `x`, the iterate after the cycle.

# Throws
- `DimensionMismatch`: `x` or `b` has the wrong length.
- `ArgumentError`: `x` or `b` is not 1-based, or the two may alias.
- `ArgumentError`: `b` is complex or a `ForwardDiff.Dual` vector, `P` is real, and the
  element type of `x` cannot hold the result, a `Float64` one say.

# Examples
On two levels the coarse solve is exact, so the W- and V-cycles agree.
```jldoctest
using Bramble
using Bramble: v_cycle!, w_cycle!
Ωₕ = mesh(domain(interval(0.0, 1.0)), 17, true)
P = gmg_preconditioner(W -> form(W, W, (u, v) -> innerₕ(u, v) + inner₊(∇ₕ(u), ∇ₕ(v))), Ωₕ; levels = 2)
b = rand(17)
w_cycle!(zeros(17), P, b) ≈ v_cycle!(zeros(17), P, b)

# output
true
```

See also: [`v_cycle!`](@ref), [`fmg!`](@ref), [`gmg_preconditioner`](@ref).
"""
function w_cycle!(x::AbstractVector, P::GMGPreconditioner, b::AbstractVector)
    xd, bd = _gmg_cycle_data(:w_cycle!, P, x, b)
    _gmg_run!("w_cycle!", P, xd, bd, 2)
    return x
end

"""
    fmg!(x, P::GMGPreconditioner, b) -> x

Full multigrid for `A x = b`, overwriting `x` (its input is not used): `b` is restricted by
[`coarsen!`](@ref) to every level, the coarsest is solved exactly, and on each finer level
the prolongated solution of the level below starts one V-cycle. The result is linear in `b`
but not symmetric. Allocates nothing on a [`CpuSerial`](@ref) policy.

A real `P` applied to a complex `x` or `b` runs full multigrid on the real and imaginary
parts of both separately and writes the two results back into `x`, which must be complex.
That call allocates real copies of both parts of `x` and `b`. A `ForwardDiff.Dual` `b`,
complex or not, is solved by parts, its value and each partial apart; that path allocates
too, and `x` must then hold a `Dual`.

# Arguments
- `x`: The solution, overwritten: a vector of length `ndofs`, or a [`VectorElement`](@ref).
- `P`: The multigrid preconditioner.
- `b`: The right-hand side, not modified: a vector of length `ndofs`, or a
  [`VectorElement`](@ref). It must not alias `x`.

# Returns
- `x`, the full multigrid approximation of `A⁻¹ b`.

# Throws
- `DimensionMismatch`: `x` or `b` has the wrong length.
- `ArgumentError`: `x` or `b` is not 1-based, or the two may alias.
- `ArgumentError`: `b` is complex or a `ForwardDiff.Dual` vector, `P` is real, and the
  element type of `x` cannot hold the result, a `Float64` one say.

# Examples
On a smooth right-hand side, one full multigrid cycle leaves a residual more than ten times
smaller than one V-cycle from zero does.
```jldoctest
using Bramble, LinearAlgebra
using Bramble: v_cycle!, fmg!
Ωₕ = mesh(domain(interval(0.0, 1.0) × interval(0.0, 1.0)), (33, 33), (true, true))
build(W) = form(W, W, (u, v) -> innerₕ(u, v) + inner₊(∇ₕ(u), ∇ₕ(v)))
P = gmg_preconditioner(build, Ωₕ)
A = assemble(build(gridspace(Ωₕ)))
b = A * vec([sin(3x) * cos(2y) for x in range(0, 1, 33), y in range(0, 1, 33)])
r_fmg = norm(b - A * fmg!(zeros(33^2), P, b))
r_v = norm(b - A * v_cycle!(zeros(33^2), P, b))
r_fmg < r_v / 10

# output
true
```

See also: [`v_cycle!`](@ref), [`w_cycle!`](@ref), [`gmg_preconditioner`](@ref).
"""
function fmg!(x::AbstractVector, P::GMGPreconditioner, b::AbstractVector)
    xd, bd = _gmg_cycle_data(:fmg!, P, x, b)
    _run_by_parts!((xr, br) -> _gmg_fmg!(P, xr, br), eltype(P), "fmg!", xd, bd)
    return x
end

function ldiv!(y::AbstractVector, P::GMGPreconditioner, x::AbstractVector)
    n = first(size(P))
    (length(x) == n && length(y) == n) ||
        _throw_dimmismatch(P, y, x, "got vectors of length", "and", "ldiv!: ")
    _ldiv_by_parts(P, y, x) && return _ldiv_by_parts!(y, P, x)
    yd, xd = _mf_data(y), _mf_data(x)
    Base.require_one_based_indexing(yd, xd)
    if _dual_by_parts(eltype(P), eltype(xd)) || _dual_by_parts(eltype(P), eltype(yd))
        return _apply_by_parts!((yr, w) -> _gmg_ldiv!(yr, P, w), eltype(P), "ldiv!",
            ("`y`", "`x`"), y, x)
    end
    _gmg_ldiv!(yd, P, xd)
    return y
end

function _gmg_ldiv!(yd, P::GMGPreconditioner, xd)
    L = length(P.hierarchy)
    bL = P.b[L]
    copyto!(bL, xd)
    if P.cycle === :FMG
        _gmg_fmg!(P, yd, bL)
    else
        fill!(yd, zero(eltype(yd)))
        _gmg_cycle!(P, L, yd, bL, P.cycle === :W ? 2 : 1)
    end
    return yd
end

ldiv!(P::GMGPreconditioner, x::AbstractVector) = ldiv!(x, P, x)

# The raw storage of the finest iterate and right-hand side, once their lengths, indexing
# and aliasing are checked.
@inline function _gmg_cycle_data(fname, P, x, b)
    n = first(size(P))
    (length(x) == n && length(b) == n) ||
        _throw_dimmismatch(P, x, b, "got vectors of length", "and", "$fname: ")
    xd, bd = _mf_data(x), _mf_data(b)
    Base.require_one_based_indexing(xd, bd)
    Base.mightalias(xd, bd) && throw(ArgumentError("$fname: x and b must not alias"))
    return xd, bd
end

# `γ` coarse cycles per level on the finest level's iterate and right-hand side. A complex
# or `Dual` pair on a real hierarchy goes by parts (`_run_by_parts!`), as the cycle is
# affine in the pair.
@inline function _gmg_run!(fname, P::GMGPreconditioner, xd, bd, γ::Int)
    L = length(P.hierarchy)
    return _run_by_parts!((xr, br) -> _gmg_cycle!(P, L, xr, br, γ), eltype(P), fname, xd, bd)
end

# One cycle on level `l` for `A_l x = b` from the iterate `x`, with `γ` coarse cycles per
# level (`1` a V-cycle, `2` a W-cycle). The coarsest level is solved exactly, once: its
# solve ignores the iterate, so a second pass would rewrite the same bits.
function _gmg_cycle!(P::GMGPreconditioner, l::Int, x, b, γ::Int)
    if l == 1
        _gmg_coarse_solve!(P, x, b)
        return x
    end
    s, op, r = P.smoothers[l], P.ops[l], P.r[l]
    xc, bc = P.x[l - 1], P.b[l - 1]
    for _ in 1:(P.ν₁)
        smooth!(s, x, b)
    end
    _residual!(r, op, x, b)
    _gmg_restrict!(P.transfer, bc, P.hierarchy, l, r)
    fill!(xc, zero(eltype(xc)))
    for _ in 1:(l - 1 == 1 ? 1 : γ)
        _gmg_cycle!(P, l - 1, xc, bc, γ)
    end
    _gmg_prolongate!(P.transfer, r, P.hierarchy, l, xc)
    x .+= r
    for _ in 1:(P.ν₂)
        _gmg_post_smooth!(s, x, b)
    end
    return x
end

# The adjoint of `smooth!` in the `A` inner product: Jacobi and Chebyshev are self-adjoint,
# red-black reverses its colour order.
@inline _gmg_post_smooth!(s::AbstractSmoother, x, b) = smooth!(s, x, b)
@inline _gmg_post_smooth!(s::RedBlackGaussSeidel, x, b) = smooth!(s, x, b; reverse = true)

# `x = A₁⁻¹ b` on the coarsest level, through the dense factorisation, solved in `P.x[1]`.
# `ldiv!` on a dense `lu` allocates nothing on Julia 1.13 at `--optimize=1`.
@inline function _gmg_coarse_solve!(P::GMGPreconditioner, x, b)
    x₁ = P.x[1]
    copyto!(x₁, b)
    ldiv!(P.coarse, x₁)
    x === x₁ || copyto!(x, x₁)
    return x
end

function _gmg_fmg!(P::GMGPreconditioner, x, b)
    H = P.hierarchy
    L = length(H)
    L == 1 && return _gmg_coarse_solve!(P, x, b)
    t = P.transfer
    _gmg_restrict!(t, P.b[L - 1], H, L, b)
    for l in (L - 1):-1:2
        _gmg_restrict!(t, P.b[l - 1], H, l, P.b[l])
    end
    _gmg_coarse_solve!(P, P.x[1], P.b[1])
    # The finest level is peeled out of the loop so that the caller's `x` and `b`, whose types
    # may differ from the hierarchy's, never share a variable with `P.x[l]` and `P.b[l]`.
    for l in 2:(L - 1)
        _gmg_prolongate!(t, P.x[l], H, l, P.x[l - 1])
        _gmg_cycle!(P, l, P.x[l], P.b[l], 1)
    end
    _gmg_prolongate!(t, x, H, L, P.x[L - 1])
    _gmg_cycle!(P, L, x, b, 1)
    return x
end

# --- Solver ------------------------------------------------------------------------- #

"""
    gmg_solve(build, Ωₕ::AbstractMeshType, b; levels = nothing, cycle = :V, ν₁ = 2, ν₂ = 2, smoother = chebyshev_smoother, tol = nothing, maxiters = 100) -> VectorElement

The solution of `A u = b` by multigrid iteration, with `A` the matrix of
`build(gridspace(Ωₕ))`: from `u = 0`, cycles of [`gmg_preconditioner`](@ref)`(build, Ωₕ;
levels, cycle, ν₁, ν₂, smoother)` repeat until the residual satisfies
`‖b - A u‖ ≤ tol ‖b‖` (2-norm). A `:V` or `:W` cycle is repeated as itself; `:FMG` runs
[`fmg!`](@ref) once and V-cycles after it. Each cycle costs one more product with `A` for
the residual.

This is a stationary iteration: its contraction per cycle is the cycle's, so where point
smoothers stall (stretched cells, see [`gmg_preconditioner`](@ref)), conjugate gradients
preconditioned by the V-cycle converges in fewer cycles. `A` needs no symmetry here, but the
cycle must contract. As in [`gmg_preconditioner`](@ref), every grid function in the form
must be built from `W` inside `build`.

The residual floors at a multiple of the rounding error of the element type `T` of `A`: in
`Float32` it stalled near `1e-5` relative at 65², so `tol` must stay above that. The default
`√eps(T)` (`1.5e-8` in `Float64`, `3.5e-4` in `Float32`) does.

# Arguments
- `build`: A function of a [`ScalarGridSpace`](@ref) `W` returning a square
  [`BilinearForm`](@ref) on `W`, or one on ghost spaces built on `mesh(W)`, as in
  [`gmg_preconditioner`](@ref).
- `Ωₕ`: The finest mesh.
- `b`: The right-hand side: a vector of length `ndofs` of the finest form's spaces
  (`npoints(Ωₕ)` on a plain space) or a [`VectorElement`](@ref), such as `assemble(l)` for
  a linear form `l`.
  A complex `b` on a real `A` is solved by parts: its real and imaginary parts are
  iterated apart, each to `tol` against its own norm, so a small imaginary part is solved
  as accurately as the real one.

# Keywords
- `levels`, `cycle`, `ν₁`, `ν₂`, `smoother`: As in [`gmg_preconditioner`](@ref).
- `tol`: The relative residual reached (default: `nothing`, for `√eps(T)` with `T` the
  element type of `A`).
- `maxiters`: The largest number of cycles (default: `100`).

# Returns
- [`VectorElement`](@ref): The solution, an element of the trial space of the finest form.
  Its element type is complex when `b` is, with real and imaginary parts the solutions for
  those of `b`.

# Throws
- As [`gmg_preconditioner`](@ref).
- `DimensionMismatch`: `b` has the wrong length.
- `ArgumentError`: `b` is not 1-based, `tol` is not positive, or `maxiters < 1`.
- `ErrorException`: the residual is above `tol ‖b‖` after `maxiters` cycles; the message
  names `tol` and `T`, since a `tol` near the rounding floor of `T` is never reached. For
  a complex `b` on a real `A`, each part is checked against its own norm, and the error
  comes from the first part to fail, real before imaginary.

# Examples
```jldoctest
using Bramble, LinearAlgebra
Ωₕ = mesh(domain(interval(0.0, 1.0) × interval(0.0, 1.0)), (33, 33), (true, true))
build(W) = form(W, W, (u, v) -> innerₕ(u, v) + inner₊(∇ₕ(u), ∇ₕ(v)))
b = rand(33^2)
uₕ = gmg_solve(build, Ωₕ, b; tol = 1e-10)
norm(assemble(build(gridspace(Ωₕ))) * parent(uₕ) - b) <= 1e-10 * norm(b)

# output
true
```

See also: [`gmg_preconditioner`](@ref), [`v_cycle!`](@ref), [`fmg!`](@ref).
"""
function gmg_solve(build, Ωₕ::AbstractMeshType, b::AbstractVector; kwargs...)
    P, loop, forms = _gmg_setup(build, Ωₕ; kwargs...)
    # The forms infer where `P` may not: under a threaded policy the type of a
    # matrix-free operator is not inferred, nor then that of `P` (#1232).
    return _gmg_solve_loop(P, b, loop...)::_gmg_solution_type(forms, b)
end

# `gmg_solve`'s keywords, defaults and checks, shared with Bramble's Enzyme rules for it: the
# preconditioner, the loop's arguments after `P` (`cycle`, `tol`, `maxiters`) and the level
# forms. `tol` and `maxiters` are checked before the hierarchy, then `_gmg_level_forms`
# checks `cycle`, `ν₁`, `ν₂` and `levels`.
function _gmg_setup(build, Ωₕ::AbstractMeshType; levels = nothing, cycle::Symbol = :V,
        ν₁::Integer = 2, ν₂::Integer = 2, smoother = chebyshev_smoother, tol = nothing,
        maxiters::Integer = 100)
    (tol === nothing || (tol isa Real && tol > 0)) ||
        throw(ArgumentError("gmg_solve needs tol > 0, got $tol"))
    maxiters >= 1 || throw(ArgumentError("gmg_solve needs maxiters >= 1, got $maxiters"))
    H, forms = _gmg_level_forms(build, Ωₕ, levels, cycle, ν₁, ν₂)
    P = _gmg_preconditioner(H, forms, cycle, ν₁, ν₂, smoother)
    return P, (cycle, tol, maxiters), forms
end

# The type of `gmg_solve`'s result for the level forms `forms` and the load `b`, an element
# of the finest trial space whose element type promotes the backend's, the hierarchy's
# (the coarsest operator's) and the load's. Other loads get `Any`. Only a load of plain
# numbers (`_plain_number`) is typed, and only when its element type, that type's real
# part and the promoted type are all concrete: a `Dual` load solved by parts can come back
# with its tags in another order than `promote_type` gives, and an abstract part solves to
# concrete elements while its promotion keeps it (`Complex{Integer}` is concrete, yet
# promotes to `Complex{Real}`). Ghost forms get `Any` as well; their solve keeps the
# inference it had, concrete under `CpuSerial` and `Any` under the threaded ones.
function _gmg_solution_type(forms::AbstractVector{<:BilinearForm}, b::AbstractVector)
    S = eltype(b)
    (_plain_number(S) && isconcretetype(S) && isconcretetype(real(S))) || return Any
    a = first(forms)
    Wu = trial_space(last(forms))
    T = promote_type(eltype(backend(Wu)), _matrix_eltype(a, a.ast), S)
    (isconcretetype(T) && isconcretetype(real(T))) || return Any
    VT = typeof(similar(vector(backend(Wu), 0), T, 0))
    return VectorElement{typeof(Wu), T, VT}
end
_gmg_solution_type(forms::AbstractVector, b::AbstractVector) = Any

# A function barrier: under a threaded policy `P` is not inferred concretely (#1232), and
# the loop is compiled for the concrete `P`. A load whose type the hierarchy holds runs
# the cycles whole. Otherwise the converged solve is linear in the load, so a load in
# parts (a `ForwardDiff.Dual` one on a real hierarchy, `_solve_by_parts`) has each part
# solved by the same cycles, to `tol` against its own norm, and the parts come back as a
# plain vector to wrap. A complex load on a real hierarchy is split first: its real and
# imaginary parts each take the path of a real load, to `tol` against their own norms, so
# a small imaginary part is not lost under the real one.
function _gmg_solve_loop(P::GMGPreconditioner, b::AbstractVector, cycle::Symbol, tol,
        maxiters::Integer)
    op = last(P.ops)
    T = eltype(op)
    τ = tol === nothing ? sqrt(eps(real(T))) : tol
    n = size(op, 1)
    length(b) == n || throw(
        DimensionMismatch("gmg_solve: a right-hand side of length $(length(b)) for $n unknowns"),
    )
    bd = _mf_data(b)
    Base.require_one_based_indexing(bd)
    if eltype(bd) <: Complex && !(eltype(P) <: Complex)
        yr = _gmg_solve_real_load(P, real.(bd), cycle, τ, maxiters)
        yi = _gmg_solve_real_load(P, imag.(bd), cycle, τ, maxiters)
        return element(_gmg_trial_space(op), complex.(_mf_data(yr), _mf_data(yi)))
    end
    y = _gmg_solve_real_load(P, bd, cycle, τ, maxiters)
    return y isa VectorElement ? y : element(_gmg_trial_space(op), y)
end

# The solve of a load that is not split into real and imaginary parts: whole if the
# hierarchy holds its type, else by `_solve_by_parts`. Returns a `VectorElement` or, from
# the split of a `Dual` load, a plain vector.
function _gmg_solve_real_load(P::GMGPreconditioner, bd::AbstractVector, cycle::Symbol, τ,
        maxiters::Integer)
    promote_type(eltype(P), eltype(bd)) === eltype(P) &&
        return _gmg_cycles_to_tol(P, bd, cycle, τ, maxiters)
    return _solve_by_parts(c -> _gmg_cycles_to_tol(P, c, cycle, τ, maxiters), bd)
end

# The cycles of `gmg_solve` on the load `bd`, from a zero start, until the residual is at
# most `τ ‖bd‖`.
function _gmg_cycles_to_tol(P::GMGPreconditioner, bd::AbstractVector, cycle::Symbol, τ,
        maxiters::Integer)
    op = last(P.ops)
    T = eltype(op)
    uₕ = element(_gmg_trial_space(op), zero(promote_type(eltype(P), eltype(bd))))
    x = parent(uₕ)
    r = similar(x)
    target = τ * norm(bd)
    iszero(target) && return uₕ
    for k in 1:maxiters
        if cycle === :FMG && k == 1
            _gmg_fmg!(P, x, bd)
        else
            _gmg_cycle!(P, length(P.hierarchy), x, bd, cycle === :W ? 2 : 1)
        end
        _residual!(r, op, x, bd)
        norm(r) <= target && return uₕ
    end
    return error(
        "gmg_solve: relative residual $(norm(r) / norm(bd)) after $maxiters cycles, above " *
        "tol = $τ for element type $T. A tol near the rounding floor of $T is never " *
        "reached; otherwise the cycle contracts slowly on this mesh, and conjugate " *
        "gradients preconditioned by gmg_preconditioner converges in fewer cycles.",
    )
end
