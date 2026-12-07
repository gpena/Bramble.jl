# ext/BrambleKroneckerExt/fdm_classify.jl: classification for `fdm_solve`: the derivation of
# fast diagonalisation, then `_fdm_classify` sorting a `KroneckerLinearOperator`'s terms into
# masses, operators and the mass coefficient, or refusing the form. Included from
# `ext/BrambleKroneckerExt.jl`; the factorisations that consume it are in
# `fdm_factorizations.jl`.

# --- 2. Fast diagonalisation ---------------------------------------------------------- #
#
# Derivation.
#
# Fast diagonalisation solves a Laplacian-like system: one whose matrix is
#
#     Σ_d M_D ⊗ ... ⊗ A_d ⊗ ... ⊗ M_1   +   c_m * (M_D ⊗ ... ⊗ M_1)
#
# with one symmetric positive definite mass `M_d` and one symmetric `A_d` per axis. How
# `A_d` was built does not matter, so the solve classifies `K`'s terms (each `c * (F_D ⊗ ...
# ⊗ F_1)`, coefficient read now so a `Ref` stays live) by factor equality, not by type
# (`_fdm_axis_data`), and failing that by equality up to a scalar multiple: a factor
# `r * R` is then read as `R` with `r` moved into the term's coefficient
# (`kronecker_operator` puts the literal of `0.5 * innerₕ(D₋ᵧ(u), v)` into that term's
# axis-1 mass factor). It picks a mass per axis
# among the factors the terms carry on that axis such that every term equals the masses on
# all axes but at most one. A term equal to
# them everywhere adds its coefficient to `c_m`; a term differing on axis `d` adds
# `c * F_d` to `A_d` -- a directional stiffness, an averaged or jump term, an `inner_Γ` face
# (a Robin term), or a mass term whose coefficient varies along `d` alone. A non-diagonal
# mass is fine (an averaged `innerₕ(Mₓ(u), Mₓ(v))` can be the mass). For each axis, solve
# the generalised eigenproblem
#
#     A_d Q_d = M_d Q_d Λ_d,     Q_d' M_d Q_d = I     (Λ_d diagonal)
#
# `LinearAlgebra.eigen(Symmetric(A_d), Symmetric(M_d))` normalises exactly this way (LAPACK's
# symmetric-definite driver, `sygvd`), which is what makes the next step work without an
# extra `M_d` anywhere. Substitute `x = (Q_D ⊗ ... ⊗ Q_1) y` into the axis-`d` addend and
# left-multiply by `(Q_D ⊗ ... ⊗ Q_1)'`:
#
#     (Q_D ⊗ ... ⊗ Q_1)' (M_D ⊗ ... ⊗ A_d ⊗ ... ⊗ M_1) (Q_D ⊗ ... ⊗ Q_1)
#         = (Q_D' M_D Q_D) ⊗ ... ⊗ (Q_d' A_d Q_d) ⊗ ... ⊗ (Q_1' M_1 Q_1)
#         = I ⊗ ... ⊗ Λ_d ⊗ ... ⊗ I
#
# using `Q_c' M_c Q_c = I` on every axis `c ≠ d`, and the mass addend becomes `I ⊗ ... ⊗ I`
# outright by the same identity on every axis. So in the `y`-basis the whole operator is
# diagonal, entry `j = (j_1, ..., j_D)` reading `Λ_total[j] = c_m + Σ_d Λ_d[j_d]`, and
#
#     y = ((Q_D ⊗ ... ⊗ Q_1)' F) ./ Λ_total,     x = (Q_D ⊗ ... ⊗ Q_1) y
#
# applied axis by axis (sum factorisation) rather than by ever forming `Q_D ⊗ ... ⊗ Q_1`.
# A non-symmetric `A_d` (advection) takes the generalised Schur route (`fdm_factorizations.jl`)
# instead: its eigenvectors grow ill-conditioned as advection dominates (gpena/Bramble.jl#443).
# Every other form is refused, never solved: a term differing from every choice of masses
# on two axes (a mixed derivative, a coefficient varying along two axes), a mass that is not
# symmetric positive definite, an axis no term differs on, a composite space, or a
# singular system (an entry of `Λ_total` that is zero to rounding, as for a pure-Neumann
# operator with no mass term).
#
# Homogeneous Dirichlet (`dirichlet = :boundary`). `:boundary` marks every point with at
# least one coordinate on an axis's first or last index, so its complement -- the interior --
# is exactly the tensor product, over every axis, of that axis's own interior points
# (`2:end-1`): a point is interior in the domain iff it is interior along *every* axis. For a
# zero boundary value, the interior rows/columns of the unconstrained system are exactly the
# reduced operator (a boundary column's contribution is its entry times the -- zero --
# boundary unknown, which drops out), and the interior block of a Kronecker product is the
# product of the factors' interior blocks. So every factor is restricted to `2:end-1` before
# the classification above, and the full solution is the reduced one embedded back with zero
# at every boundary dof. A factor that vanishes there drops its term (an `inner_Γ` face does),
# and a mass with a zero boundary weight (an `:interior` restriction) can become definite.
# A 2-point axis leaves no interior at all; the solution is then zero everywhere.

const _FDM_KRYLOV = "`kronecker_operator(a)` and a Krylov solver (for instance " *
                    "`KrylovJL_GMRES` through LinearSolve.jl), or with "

# Every refusal says `fdm_solve` does not support the form, names `reason`, and points to the
# Krylov route that solves any separable form (`krylov = false` for a form that is not).
# With `precond`, it is `fdm_preconditioner` that refuses, and it points to the other
# preconditioners instead.
@noinline function _throw_fdm_unsupported(reason::AbstractString; krylov::Bool = true,
        precond::Bool = false)
    precond && throw(
        ArgumentError(
        "fdm_preconditioner does not support this form: $reason. It needs a form with a " *
        "Laplacian-like part (see its docstring); precondition this one with " *
        "`jacobi_preconditioner(a)` or `ilu_preconditioner(assemble(a))` instead.",
    ),
    )
    throw(
        ArgumentError(
        "fdm_solve does not support this form: $reason. It solves only Laplacian-like " *
        "forms (see its docstring); solve this one with $(krylov ? _FDM_KRYLOV : "")" *
        "`assemble(a)` and a sparse direct solve.",
    ),
    )
end

function _throw_fdm_not_separable(a; precond::Bool = false)
    _throw_fdm_unsupported(
        "it is not separable (see `is_separable`): a grid-function coefficient varying along " *
        "two or more axes (spell a product of one-axis coefficients `fx * (fy * u)`), a " *
        "region restriction, an interpolation, or a 1D mesh has no Kronecker factors";
        krylov = false, precond = precond)
end

function _throw_fdm_composite(; precond::Bool = false)
    _throw_fdm_unsupported(
        "it is posed on a composite space, whose `kronecker_operator` is a block operator " *
        "(`KroneckerBlockOperator`); fast diagonalisation needs one scalar Kronecker sum";
        precond = precond)
end

@noinline function _throw_fdm_bad_dirichlet(dirichlet; precond::Bool = false)
    throw(
        ArgumentError(
        "$(precond ? "fdm_preconditioner" : "fdm_solve") only supports dirichlet = nothing (unconstrained) or " *
        "dirichlet = :boundary (homogeneous Dirichlet on the whole mesh boundary); got " *
        "$(repr(dirichlet)).",
    ),
    )
end

# `name` is the argument whose length is wrong, as the caller spells it.
@noinline function _throw_fdm_length_mismatch(n::Int, m::Int, name::String = "F";
        caller::String = "fdm_solve")
    throw(DimensionMismatch("$caller: $name has length $m, the operator needs $n"))
end

# A complex right-hand side is refused on both routes: the symmetric route cannot store it
# in its real workspace, and the Schur route would drop its imaginary part. An abstract
# eltype (`Vector{Any}` of reals) is decided by its values; a concrete one never scans `F`,
# so a device `F` is not indexed and a real one keeps its 0-byte solve.
_fdm_real_rhs(F) = eltype(F) <: Real || (!isconcretetype(eltype(F)) && all(x -> x isa Real, F))

@noinline function _throw_fdm_complex(caller::String, ::Type{S}) where {S}
    throw(ArgumentError("$caller: the right-hand side has element type $S, it must be " *
                        "real; solve its real and imaginary parts separately"))
end

# A complex scale or coefficient that makes `K`'s eltype complex (a `Ref(2.0 + 0.0im)` or a
# literal `2.0 + 1.0im` scale) is refused, a zero imaginary part included: the generalised
# eigensolvers here are real only, and narrowing to real would hide the scale's type. A
# factor equal to the mass (a constant coefficient of 1, complex or not) leaves `K` real.
@noinline function _throw_fdm_complex_form(::Type{T}; precond::Bool = false) where {T}
    _throw_fdm_unsupported(
        "a complex coefficient makes its Kronecker operator's element type $T, and fast " *
        "diagonalisation needs a real one (a complex scale is refused even with a zero " *
        "imaginary part)"; precond = precond)
end

# A refill that `fdm_factorize!` refused after it started writing left `f` holding no system.
@noinline function _throw_fdm_invalid()
    throw(ArgumentError("fdm_solve: the last `fdm_factorize!` of this factorisation was " *
                        "refused (a singular system, or a mass that is not symmetric " *
                        "positive definite), so it holds no system to solve; refill it " *
                        "with `fdm_factorize!` first"))
end

# The reason the furthest-reaching choice of masses failed at, by stage (see
# `_fdm_axis_data`): 1 no choice fits, 2 a mass is not SPD, 3 an axis has no term; 5 (from
# `_fdm_factorize`) the system is singular; 6 the same, judged in an eltype narrower than
# Float64, where an ill-conditioned system can look singular. With `precond` (stage 1 cannot
# occur: the preconditioner leaves two-axis terms out), the system is the Laplacian-like part.
function _throw_fdm_stage(stage::Int, d::Int; precond::Bool = false)
    stage == 1 && _throw_fdm_unsupported(
        "a term has non-mass factors on two axes (a mixed derivative, or a coefficient " *
        "varying along two axes), so no choice of one mass per axis leaves every term " *
        "differing from the masses on at most one axis"; precond = precond)
    stage == 2 && _throw_fdm_unsupported(
        "the axis-$d mass is not symmetric positive definite (a zero or negative weight, " *
        "for instance from an :interior restriction without dirichlet = :boundary)";
        precond = precond)
    stage == 3 && precond &&
        _throw_fdm_unsupported(
            "axis $d has no term of its own (every term equals the mass along it, or differs " *
            "from the masses on two or more axes and is left out), so the form has no " *
            "Laplacian-like part"; precond = true)
    stage == 3 && _throw_fdm_unsupported(
        "axis $d has no term of its own (every term equals the mass along it), so it has no " *
        "1D operator to diagonalise")
    system = precond ? "the Laplacian-like part" : "the system"
    stage == 6 && _throw_fdm_unsupported(
        "$system is singular to the rounding of an eltype narrower than Float64, so an " *
        "ill-conditioned system may only look singular: assemble in Float64, where it may " *
        "be solvable, or add a mass term"; precond = precond)
    _throw_fdm_unsupported(
        "$system is singular: its generalised eigenvalues sum to zero somewhere, for " *
        "instance a pure-Neumann operator with no mass term; add a mass term or use " *
        "dirichlet = :boundary"; precond = precond)
end

# The global singularity test on `Λ_total` (or its Schur analogue), in `T`'s arithmetic.
function _fdm_check_global(Λ, ::Type{T}, D::Int; precond::Bool = false) where {T}
    minimum(abs, Λ) <= D * eps(T) * maximum(abs, Λ) || return nothing
    return _throw_fdm_stage(eps(T) > eps(Float64) ? 6 : 5, 0; precond = precond)
end

# The structural singularity test, in Float64 on the factors (gpena/Bramble.jl#443). The
# global test alone misses the zero eigenvalue of a non-normal pencil (Neumann plus strong
# advection), which Float32 arithmetic returns far from zero. Difference operators annihilate
# constants, so axis `d` has a constant kernel (in its right or left null space) when
# `‖A_d 1‖∞ <= n_d ϵ ‖A_d‖∞` or `‖A_d' 1‖∞ <= n_d ϵ ‖A_d‖∞`, `ϵ` the rounding of the data;
# a Dirichlet restriction leaves boundary-adjacent rows whose sums are of order `‖A_d‖∞`.
# With no mass term (`c_m == 0`) and a constant kernel on every axis, the constant (or its
# left analogue) is in the kernel of the whole Kronecker sum: the system is singular.
# `ϵ` is the eps of the least precise factor: a Float64 literal coefficient makes `K` Float64,
# yet the stiffness of a Float32 mesh keeps its Float32 rounding. Mapped over the tuples of
# terms and factors, so a refill computes it without allocating.
function _fdm_data_eps(K::KroneckerLinearOperator{T}) where {T}
    e(F) = eps(real(eltype(F)))
    return foldl(max, map(t -> foldl(max, map(e, t.factors)), K.terms); init = eps(real(T)))
end

# On the dense restricted `A_d` a factorisation keeps, in Float64 loops, so a build and a
# refill run the same test and a refill allocates nothing.
function _fdm_constant_kernel(A::Matrix, ϵ::Real)
    n = size(A, 1)
    rows, cols, norm∞ = 0.0, 0.0, 0.0
    for i in 1:n
        s, sa = 0.0, 0.0
        for j in 1:n
            a = Float64(A[i, j])
            s += a
            sa += abs(a)
        end
        rows, norm∞ = max(rows, abs(s)), max(norm∞, sa)
    end
    for j in 1:n
        s = 0.0
        for i in 1:n
            s += Float64(A[i, j])
        end
        cols = max(cols, abs(s))
    end
    bound = n * ϵ * norm∞
    return rows <= bound || cols <= bound
end

# The structural refusal above: no mass term and a constant kernel on every axis.
function _fdm_check_kernel(A::NTuple{D, Matrix}, c_m, ϵ::Real, precond::Bool) where {D}
    iszero(c_m) && all(d -> _fdm_constant_kernel(A[d], ϵ), 1:D) &&
        _throw_fdm_stage(ϵ > eps(Float64) ? 6 : 5, 0; precond = precond)
    return nothing
end

# One factor as the classification compares it: on the host (a device-backed `K`'s factors
# come back through `Bramble._kron_host_factor`), sparse, restricted to `r`
# (`2:end-1` under `dirichlet = :boundary`). Stored zeros stay stored: every comparison
# below walks entries through `_fdm_next`, which treats a stored zero as absent.
_fdm_factor(F, r) = sparse(Bramble._kron_host_factor(F))[r, r]

# Factor equality up to rounding: the same factor is usually the same cached object.
function _fdm_same(A::SparseMatrixCSC, B::SparseMatrixCSC)
    A === B && return true
    return _fdm_same_entries(A, false, B, 1:size(A, 2), Float64)
end

# The `r` with `A == r * R` up to rounding (`one(T)` when `A` equals `R`), or `nothing`.
function _fdm_ratio(R::SparseMatrixCSC{T}, A::SparseMatrixCSC{T}) where {T}
    found, r = _fdm_ratio_entries(R, false, A, 1:size(A, 2), T)
    return found ? r : nothing
end

_fdm_spd(M::SparseMatrixCSC) = issymmetric(M) && isposdef(Symmetric(Matrix(M)))

# Classifies `K`'s terms on the factors restricted to `rng` (see the derivation): returns the
# per-axis masses `M`, the per-axis operators `A` (coefficients folded in), the summed
# coefficient `c_m` of the terms equal to the masses everywhere and whether every `A_d` is
# symmetric, or throws the reason no choice works. A first pass matches factors exactly;
# only when no choice fits there does a second pass match them up to a scalar multiple, so
# a form the exact pass solves keeps its results bit for bit.
#
# With `precond`, when both fail, the same two passes run again splitting `K = K_L + K_R`.
# A term differing from the masses on two or more axes goes to `K_R` and is left out, so
# `M`, `A`, `c_m` describe `K_L` alone. Both split passes run, and the one leaving out fewer
# terms wins (the exact one on a tie), since the exact pass reads a one-axis term with a
# literal folded into its mass factor, `50 * innerₕ(D₋ᵧ(u), v)`, as a two-axis term. So `K_L`
# is the form without its two-axis terms, factorised as `fdm_solve` factorises that form.
# The fifth value is the recipe `fdm_factorize!` replays (`_FDMRecipe`), empty with `precond`.
function _fdm_axis_data(K::KroneckerLinearOperator{T, D}, rng::NTuple{D};
        precond::Bool = false) where {T, D}
    cs = T[]
    fs = NTuple{D, SparseMatrixCSC{T, Int}}[]
    kept = Int[]  # the index in `K.terms` of each term kept
    for (k, term) in enumerate(K.terms)
        c = T(Bramble._kron_coeff(term.scales))  # `T`: a Float32 device keeps Float32
        f = ntuple(d -> SparseMatrixCSC{T, Int}(_fdm_factor(term.factors[d], rng[d])), Val(D))
        # A zero term (a zero `Ref`, or a factor that vanishes on the interior) adds nothing.
        (iszero(c) || any(F -> !_fdm_has_entry(F, 1:size(F, 2)), f)) && continue
        push!(cs, c)
        push!(fs, f)
        push!(kept, k)
    end
    nterms = length(K.terms)
    exact = _fdm_classify(cs, fs, Val(D), false, false)
    exact isa Tuple{Int, Int} || return _fdm_recorded(exact, fs, kept, nterms, false)
    scaled = _fdm_classify(cs, fs, Val(D), true, false)
    scaled isa Tuple{Int, Int} || return _fdm_recorded(scaled, fs, kept, nterms, true)
    precond || return _throw_fdm_stage(max(exact, scaled)...)
    es = _fdm_classify(cs, fs, Val(D), false, true)
    ss = _fdm_classify(cs, fs, Val(D), true, true)
    es isa Tuple{Int, Int} && ss isa Tuple{Int, Int} &&
        return _throw_fdm_stage(max(es, ss)...; precond = true)
    pick = es isa Tuple{Int, Int} ? ss : ss isa Tuple{Int, Int} ? es : es[5] <= ss[5] ? es : ss
    return (pick[1:4]..., _fdm_no_recipe(T, Val(D)))
end

# One classification pass: `(M, A, c_m, symmetric, on)` (with `split`, the number of terms
# left out in place of `on`), or the furthest `(stage, axis)` reached. `on[i]` is the one
# axis term `i` differs on, 0 for a term equal to the masses everywhere.
# The candidate masses on axis `d` are the distinct axis-`d` factors, tried most frequent
# first. With `proportional`, factors are distinct only up to a scalar multiple: a class is
# represented with a nonnegative trace, so a negative multiple of a mass seen first does not
# make the mass candidate indefinite, and the ratio of a term's factor to the chosen mass
# moves into its coefficient (`kronecker_operator` puts the literal of
# `0.5 * innerₕ(D₋ᵧ(u), v)` into that term's axis-1 mass factor). On a 1-point axis every
# factor is a multiple of the mass, so there, and only in this pass, the axis may carry no
# term of its own (`A_d = 0`). Every choice that fits is exact; the first that passes the
# SPD, every-axis and symmetry checks is used, else the first that passes the first two
# (the Schur route). With `split`, every choice fits, since a term differing from the
# masses on a second axis is marked `-1` and left out of `A` and `c_m` (it belongs to
# `K_R`). The choice leaving out the fewest terms is used, a symmetric one first among
# those. Preferring symmetry alone would take a Neumann stiffness (positive definite to
# rounding) for the mass of an advection form, leaving out the advection and the true mass.
function _fdm_classify(cs::Vector{T}, fs::Vector{NTuple{D, SparseMatrixCSC{T, Int}}},
        ::Val{D}, proportional::Bool, split::Bool) where {T, D}
    same(R, F) = proportional ? _fdm_ratio(R, F) !== nothing : _fdm_same(R, F)
    reps = ntuple(_ -> SparseMatrixCSC{T, Int}[], Val(D))
    cls = [ntuple(Val(D)) do d
               k = findfirst(R -> same(R, f[d]), reps[d])
               k === nothing || return k
               neg = proportional && sum(f[d][j, j] for j in axes(f[d], 1)) < 0
               push!(reps[d], neg ? -f[d] : f[d])
               return length(reps[d])
           end
           for f in fs]
    order = ntuple(d -> sort(eachindex(reps[d]); by = k -> -count(c -> c[d] == k, cls)), Val(D))
    stage, axis = 1, 0
    fallback = nothing
    best, bestkey = nothing, (typemax(Int), true)
    for choice in Iterators.product(order...)
        M = ntuple(d -> reps[d][choice[d]], Val(D))
        on = zeros(Int, length(fs))  # the one axis term `i` differs on, 0 if none, -1 if more
        coef = copy(cs)  # `cs[i]` times the ratios of term `i`'s mass factors to `M`
        fits = true
        for i in eachindex(fs)
            for d in 1:D
                r = proportional ? _fdm_ratio(M[d], fs[i][d]) :
                    (cls[i][d] == choice[d] ? one(T) : nothing)
                if r === nothing
                    on[i] == 0 || (split ? (on[i] = -1) : (fits = false); break)
                    on[i] = d
                else
                    coef[i] *= r
                end
            end
            fits || break
        end
        fits || continue
        bad = findfirst(d -> !_fdm_spd(M[d]), 1:D)
        bad === nothing || ((stage, axis) = max((stage, axis), (2, bad)); continue)
        bad = findfirst(d -> !any(==(d), on) && !(proportional && size(M[d], 1) == 1), 1:D)
        bad === nothing || ((stage, axis) = max((stage, axis), (3, bad)); continue)
        A = ntuple(d -> sum((coef[i] * fs[i][d] for i in eachindex(fs) if on[i] == d);
                init = zero(M[d])), Val(D))
        c_m = sum((coef[i] for i in eachindex(fs) if on[i] == 0); init = zero(T))
        symmetric = all(issymmetric, A)
        if split
            key = (count(==(-1), on), !symmetric)
            key < bestkey && ((best, bestkey) = ((M, A, c_m, symmetric, key[1]), key))
            continue
        end
        symmetric && return M, A, c_m, true, on
        fallback === nothing && (fallback = (M, A, c_m, false, on))
    end
    best === nothing || return best
    fallback === nothing || return fallback
    return (stage, axis)
end

# What the classification found at build, which `fdm_factorize!(f, K)` replays instead of
# searching again. Per term of `K`, `on[i]` is -1 (dropped: a zero coefficient, or a factor
# vanishing on the interior), 0 (equal to the masses everywhere, a `c_m` term) or the one
# axis it differs on. `proportional`: the factors matched the masses up to a scalar
# multiple, not exactly. `mass[d]` is the term whose axis-`d` factor is the mass, negated
# when `neg[d]` (the proportional pass represents a class with a nonnegative trace).
# `coef` is the refill's scratch for each term's coefficient. Empty (`on == Int[]`) for an
# empty interior or a preconditioner, which are never refilled from `K`.
struct _FDMRecipe{T, D}
    on::Vector{Int}
    proportional::Bool
    mass::NTuple{D, Int}
    neg::NTuple{D, Bool}
    coef::Vector{T}
end

function _fdm_no_recipe(::Type{T}, ::Val{D}) where {T, D}
    return _FDMRecipe{T, D}(Int[], false, ntuple(_ -> 0, Val(D)), ntuple(_ -> false, Val(D)),
        T[])
end

# A pass's `(M, A, c_m, symmetric, on)` over the kept terms `fs` (`kept[i]` the index of
# `fs[i]` in `K.terms`, of which there are `nterms`), with its recipe in place of `on`. The
# mass of axis `d` is the factor of the term that opened its class, the very object, or
# that factor negated: then it is the first term not differing on `d`.
function _fdm_recorded(res, fs::Vector{NTuple{D, SparseMatrixCSC{T, Int}}},
        kept::Vector{Int}, nterms::Int, proportional::Bool) where {T, D}
    M, A, c_m, symmetric, on = res
    on_all = fill(-1, nterms)
    on_all[kept] = on
    rep(d) = something(findfirst(i -> fs[i][d] === M[d], eachindex(fs)),
        findfirst(!=(d), on))
    mass = ntuple(d -> kept[rep(d)], Val(D))
    neg = ntuple(d -> fs[rep(d)][d] !== M[d], Val(D))
    return M, A, c_m, symmetric,
    _FDMRecipe{T, D}(on_all, proportional, mass, neg, zeros(T, nterms))
end

