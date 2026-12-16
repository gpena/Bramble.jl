# matrix_free_preconditioners.jl: preconditioners built from a `BilinearForm` without its
# matrix (gpena/Bramble.jl#327). Jacobi reads the form's diagonal off one walk of
# `visit_bilinear_stencil` with a `DiagonalSink`, through the unit walk
# `matrix_free_operator`'s `mul!` takes (`_mf_apply!`, matrix_free.jl), so it costs one vector
# and never assembles `A`. Under a threaded policy the walk is cut into the bands of the
# fused product's plan, each owning its rows (see "The diagonal walk" below, #886).
#
# On a ghost-space form (#781) the matrix is the reduced `E_vᵀ A_pad E_u`, whose diagonal
# differs from the padded one's wherever a closure row reaches a ghost: entry `j` sums
# `E_v[r, j] a_rc E_u[c, j]` over every padded entry `a_rc`, off-diagonal ones included.
# One walk of the padded form with `ReducedDiagonalSink` adds those, reading each padded
# row and column's closure row off the stored `Eᵀ`, so `A_pad` is not stored either.

"""
    AbstractMatrixFreePreconditioner{T}

A preconditioner `P ≈ A` for the matrix `A` of a [`BilinearForm`](@ref), applied as `P⁻¹`
without storing `A`. A subtype supplies `ldiv!(y, P, x)` (`y = P⁻¹ x`) and `ldiv!(P, x)` (in
place); `P \\ x` returns `P⁻¹ x` in a new vector. That is the interface `LinearSolve`'s `Pl`
and `Pr` keywords take, so any subtype preconditions a Krylov solve of
[`assemble`](@ref)`(a)` or of [`matrix_free_operator`](@ref)`(a)`.

# Type parameters
- `T`: The element type of `P⁻¹ x` for a vector `x` of element type `T`.

See also: [`JacobiPreconditioner`](@ref), [`jacobi_preconditioner`](@ref).
"""
abstract type AbstractMatrixFreePreconditioner{T} end

Base.eltype(::Type{<:AbstractMatrixFreePreconditioner{T}}) where {T} = T
Base.size(P::AbstractMatrixFreePreconditioner, d::Integer) = d <= 2 ? size(P)[d] : 1

function Base.:\(P::AbstractMatrixFreePreconditioner{T}, x::AbstractVector) where {T}
    y = similar(x, promote_type(T, eltype(x)))
    return ldiv!(y, P, x)
end

# A real `P` applied to a complex vector (#1216): `P⁻¹` is real-linear, so `P⁻¹ x` is
# `P⁻¹ re(x) + i P⁻¹ im(x)`. `_ldiv_by_parts` reads types only, so the real path folds it
# away. `_ldiv_by_parts!` copies both parts of `x` to real scratch before it writes `y`,
# so `ldiv!(P, x)` (`y === x`) is right. The scratch takes the real type of `P` and `x`
# promoted, so an `Int` or `Float32` part is solved in `P`'s precision; the write converts
# to `y`'s type, as the real path does. Only this path allocates.
_ldiv_by_parts(P, y, x) = eltype(P) <: Real && (eltype(x) <: Complex || eltype(y) <: Complex)

function _ldiv_by_parts!(y::AbstractVector, P::AbstractMatrixFreePreconditioner, x::AbstractVector)
    S = real(promote_type(eltype(P), eltype(x)))
    xd = _mf_data(x)
    xr, xi = S.(real.(xd)), S.(imag.(xd))
    yr, yi = similar(xr), similar(xi)
    ldiv!(yr, P, xr)
    ldiv!(yi, P, xi)
    _mf_data(y) .= complex.(yr, yi)
    return y
end

# A vector the hierarchy's real work vectors cannot hold (#1413): a `ForwardDiff.Dual` one
# on a real `P` or smoother. `T` is the element type of that preconditioner or smoother,
# `X` that of the vector. A plain number always copies in as it is (`copyto!` converts), so
# only a non-plain one is asked, and only against `promote_type`. Types only, so the real
# path folds it away.
@inline _dual_by_parts(::Type{T}, ::Type{X}) where {T, X} = !_plain_number(X) && !_holds(T, X)

# `kernel!(yr, w)` is the real application, writing its result into `yr` and linear in `w`
# (`ldiv!`). `_solve_by_parts` runs it on the value and on each partial of the
# `Dual` vector `x`, and `y` takes the recombined result: the `Dual` vector is never in the
# real work vectors. `x` is read in full before `y` is written, so `y === x` is right. The
# scratch `yr` takes the type of `T` and the part promoted, as the complex split does. `T`
# is the preconditioner's element type; `what` and `roles` (the names of `y` and `x`) go in
# the error a `y` that cannot hold `x` gets. Allocates.
@noinline function _apply_by_parts!(kernel!::K, T::Type, what, roles, y, x) where {K}
    yd, xd = _mf_data(y), _mf_data(x)
    _holds(eltype(yd), eltype(xd)) || _throw_cannot_hold(what, roles, eltype(yd), eltype(xd))
    sol = _solve_by_parts(xd) do w
        yr = similar(w, promote_type(T, eltype(w)))
        kernel!(yr, w)
        return yr
    end
    copyto!(yd, sol)
    return y
end

# The one dispatch point of a cycle or a sweep: `run!(xr, br)` is the real update of the
# iterate `xr` for the right-hand side `br`, in place and affine in the pair with no
# constant. A real `T` (the element type of the preconditioner or smoother) on complex
# vectors runs on the real and imaginary parts apart (`_complex_pair_by_parts!`), and a
# part that is a `Dual` comes back here and goes by parts again, so a complex `Dual`
# composes. A `Dual` pair goes by parts (`_pair_by_parts!`). The tests read types only, so
# the real path folds them away and allocates nothing.
@inline function _run_by_parts!(run!::K, T::Type, what, xd, bd) where {K}
    if T <: Real && (eltype(xd) <: Complex || eltype(bd) <: Complex)
        _complex_pair_by_parts!(run!, T, what, xd, bd)
    elseif _dual_by_parts(T, eltype(xd)) || _dual_by_parts(T, eltype(bd))
        _pair_by_parts!(run!, T, what, xd, bd)
    else
        run!(xd, bd)
    end
    return xd
end

# The real and imaginary parts of the pair, each copied to scratch of its real type
# promoted with `T`, so a part is run in `T`'s precision, as `_ldiv_by_parts!` does. A
# real `x` cannot hold the result of a complex `b`. Allocates.
@noinline function _complex_pair_by_parts!(run!::K, T::Type, what, xd, bd) where {K}
    eltype(xd) <: Complex ||
        _throw_cannot_hold(what, ("the iterate `x`", "the right-hand side `b`"), eltype(xd), eltype(bd))
    Sx, Sb = real(promote_type(T, eltype(xd))), real(promote_type(T, eltype(bd)))
    xr, xi = Sx.(real.(xd)), Sx.(imag.(xd))
    _run_by_parts!(run!, T, what, xr, Sb.(real.(bd)))
    _run_by_parts!(run!, T, what, xi, Sb.(imag.(bd)))
    xd .= complex.(xr, xi)
    return xd
end

# A `Dual` pair, `run!` as above. The pair is stacked in one vector, so `_solve_by_parts`
# splits the iterate and the right-hand side together: the result is the value's run plus,
# in each partial, the run on the partials of both. A real iterate cannot hold a `Dual`
# right-hand side's result. Allocates.
@noinline function _pair_by_parts!(run!::K, T::Type, what, x, b) where {K}
    _holds(eltype(x), eltype(b)) ||
        _throw_cannot_hold(what, ("the iterate `x`", "the right-hand side `b`"), eltype(x), eltype(b))
    n = length(x)
    sol = _solve_by_parts(vcat(x, b)) do w
        xr = similar(w, promote_type(T, eltype(w)), n)
        copyto!(xr, 1, w, 1, n)
        run!(xr, w[(n + 1):end])
        return xr
    end
    copyto!(x, sol)
    return x
end

@noinline function _throw_cannot_hold(what, roles, Y, X)
    throw(ArgumentError(
        "$what: $(roles[2]) has element type $X, which $(roles[1]), of element type $Y, " *
        "cannot hold. Pass one whose element type holds $X.",
    ))
end

"""
    JacobiPreconditioner{T, V <: AbstractVector{T}} <: AbstractMatrixFreePreconditioner{T}

The Jacobi preconditioner `P = diag(A)`: `ldiv!(y, P, x)` sets `y[i] = x[i] / A[i, i]`.
Stores the reciprocal diagonal, so an application is one multiply per entry and allocates
nothing. A Dirichlet row of `A` is the identity row, so its entry is `1`. Build one with
[`jacobi_preconditioner`](@ref).

A zero diagonal entry gives an infinite reciprocal, as `x ./ diag(A)` does.

# Type parameters
- `T`: The element type of `A`.
- `V`: The vector type of the stored reciprocal diagonal.

See also: [`jacobi_preconditioner`](@ref), [`AbstractMatrixFreePreconditioner`](@ref).
"""
struct JacobiPreconditioner{T, V <: AbstractVector{T}} <: AbstractMatrixFreePreconditioner{T}
    inv_diagonal::V
end

Base.size(P::JacobiPreconditioner) = (n = length(P.inv_diagonal); (n, n))

# The policy a form-level preconditioner or smoother runs under by default: the trial
# space's, or the padded space's for a form on ghost spaces.
@inline _default_policy(a::BilinearForm) = execution_policy(trial_space(a))
@inline _default_policy(a::GhostBilinearForm) = _ghost_policy(a.trial_space)

"""
    jacobi_preconditioner(a::BilinearForm; dirichlet = nothing, dirichlet_components = nothing, policy = execution_policy(trial_space(a))) -> JacobiPreconditioner
    jacobi_preconditioner(a::Bramble.GhostBilinearForm; dirichlet = nothing, dirichlet_components = nothing, policy = execution_policy(Bramble.padded_space(a.trial_space))) -> JacobiPreconditioner
    jacobi_preconditioner(op::MatrixFreeOperator) -> JacobiPreconditioner
    jacobi_preconditioner(op::Bramble.GhostMatrixFreeOperator) -> JacobiPreconditioner

The Jacobi preconditioner of `A = assemble(a; dirichlet, dirichlet_components)`, or of the
matrix `op` stands for, from its diagonal alone: one walk of the form's stencil keeps the
entries with `row == col`, and `A` is never built. Construction allocates the diagonal and
the Dirichlet row mask, both of length `ndofs`. The walk runs under the operator's
policy: under [`CpuThreaded`](@ref) or [`CpuPolyester`](@ref) its bands each own their
rows, so the diagonal is the same, bit for bit, under every CPU policy at one thread count.

On a form over ghost spaces ([`GhostGridSpace`](@ref)), `A` is the reduced matrix
`E_vᵀ A_pad E_u` that `assemble(a)` returns, and `op` the operator
[`matrix_free_operator`](@ref)`(a)` returns for it: one walk of the padded form sums, for
each degree of freedom, the padded entries whose row and column closures both reach it,
so neither `A_pad` nor `A` is built. `policy` defaults to the padded space's. Under every
policy, [`CpuSerial`](@ref) included, the walk keeps one vector of length `ndofs` per band
of the threaded cut, which is why the diagonal is the same bits under each.

# Arguments
- `a`: A square bilinear form ([`ndofs`](@ref) of trial and test space equal), on scalar,
  composite or ghost spaces.
- `op`: A square [`MatrixFreeOperator`](@ref), or the operator `matrix_free_operator`
  returns for a ghost-space form; its Dirichlet rows are kept.

# Keywords
- `dirichlet`, `dirichlet_components`, `policy`: As in [`matrix_free_operator`](@ref).

# Returns
- [`JacobiPreconditioner`](@ref): `ldiv!(y, P, x)` gives `x ./ diag(A)`.

# Throws
- `ArgumentError`: `policy` is a [`GpuPolicy`](@ref); device execution is tracked on
  [milestone 38](https://github.com/gpena/Bramble.jl/milestone/38).
- `ArgumentError`: `dirichlet_components` names a leaf the test space does not have.
- `DimensionMismatch`: `A` is not square.

# Examples
```jldoctest
using Bramble, LinearAlgebra
Wₕ = gridspace(mesh(domain(interval(0.0, 1.0)), 11, false))
a = form(Wₕ, Wₕ, (u, v) -> innerₕ(u, v) + inner₊(∇ₕ(u), ∇ₕ(v)))
P = jacobi_preconditioner(a; dirichlet = :boundary)
x = rand(ndofs(Wₕ))
P \\ x ≈ x ./ diag(assemble(a; dirichlet = :boundary))

# output
true
```

See also: [`JacobiPreconditioner`](@ref), [`matrix_free_operator`](@ref).
"""
function jacobi_preconditioner(
        a::_AnyBilinearForm; dirichlet = nothing,
        dirichlet_components = nothing, policy = _default_policy(a)
)
    op = matrix_free_operator(
        a; dirichlet = dirichlet, dirichlet_components = dirichlet_components, policy = policy
    )
    return jacobi_preconditioner(op)
end

function jacobi_preconditioner(op::MatrixFreeOperator{T}) where {T <: Number}
    n = op.nrows
    n == op.ncols || _throw_nonsquare("jacobi_preconditioner needs a square form", op)
    d = zeros(T, n)
    _diagonal_walk!(op.policy, op.plan, DiagonalSink(d), op.form)
    mask = _mf_mask(op)
    if mask !== nothing
        @inbounds for i in eachindex(mask)
            mask[i] && (d[i] = one(T))
        end
    end
    d .= inv.(d)
    return JacobiPreconditioner{T, typeof(d)}(d)
end

function jacobi_preconditioner(op::GhostMatrixFreeOperator{T}) where {T <: Number}
    n = size(op, 1)
    n == size(op, 2) || _throw_nonsquare("jacobi_preconditioner needs a square form", op)
    d = zeros(T, n)
    Eu, Ev = op.trial_space.Et, op.test_space.Et
    _reduced_diagonal_walk!(op.policy, d, Ev, Eu, op.padded.form)
    @inbounds for i in eachindex(op.mask)
        op.mask[i] && (d[i] = one(T))
    end
    d .= inv.(d)
    return JacobiPreconditioner{T, typeof(d)}(d)
end

# The size throwers of the preconditioners and smoothers. `needs` states the requirement;
# `lead` and `link` frame the two lengths, and `prefix` names the caller when it matters.
@noinline function _throw_nonsquare(needs::String, op)
    throw(DimensionMismatch("$needs, got $(size(op))"))
end

@noinline function _throw_dimmismatch(P, x, y, lead::String, link::String, prefix::String = "")
    throw(
        DimensionMismatch(
        "$prefix$(nameof(typeof(P))) of size $(size(P)) $lead $(length(x)) $link $(length(y))",
    ),
    )
end

# The raw storage of `y` and `x` for a `P` (or smoother) of square size, once their lengths
# and indexing are checked, and their aliasing when `noalias`. `fname` names the caller in
# the messages; `_throw_checked_mismatch` words the length one for each kind of `P`.
@inline function _checked_data(fname, P, y, x, noalias::Bool = false)
    n = first(size(P))
    (length(y) == n && length(x) == n) || _throw_checked_mismatch(fname, P, y, x)
    yd, xd = _mf_data(y), _mf_data(x)
    Base.require_one_based_indexing(yd, xd)
    noalias && Base.mightalias(yd, xd) && throw(ArgumentError("$fname: x and b must not alias"))
    return yd, xd
end

@noinline function _throw_checked_mismatch(_, P::AbstractMatrixFreePreconditioner, y, x)
    return _throw_dimmismatch(P, x, y, "cannot divide a vector of length", "into one of length")
end

function ldiv!(y::AbstractVector, P::JacobiPreconditioner, x::AbstractVector)
    d = P.inv_diagonal
    yd, xd = _checked_data(:ldiv!, P, y, x)
    @inbounds for i in eachindex(d)
        yd[i] = d[i] * xd[i]
    end
    return y
end

ldiv!(P::AbstractMatrixFreePreconditioner, x::AbstractVector) = ldiv!(x, P, x)

"""
    FDMPreconditioner{T, F} <: AbstractMatrixFreePreconditioner{T}

The fast-diagonalisation preconditioner of a separable [`BilinearForm`](@ref): `ldiv!(y, P,
x)` applies the exact inverse of the form's Laplacian-like part (every term that differs
from one mass per axis on at most one axis), factorised once, and allocates nothing on host
vectors. Under `dirichlet = :boundary` it is the identity on the boundary rows. Build one
with [`fdm_preconditioner`](@ref), which needs `using Kronecker`; on a form over ghost
spaces it inverts the Laplacian-like part of the reduced Kronecker operator.

# Type parameters
- `T`: The element type of the form's Kronecker operator.
- `F`: The type of the stored factorisation, the one `BrambleKroneckerExt` builds.

See also: [`fdm_preconditioner`](@ref), [`AbstractMatrixFreePreconditioner`](@ref).
"""
struct FDMPreconditioner{T, F} <: AbstractMatrixFreePreconditioner{T}
    factorization::F
end

# The factorisation's `size` and both `ldiv!` methods come from `BrambleKroneckerExt`, the
# only place a three-argument `ldiv!` exists for `ldiv!(P, x)` to forward to.
Base.size(P::FDMPreconditioner) = size(P.factorization)

# --- The diagonal walk ------------------------------------------------------------------ #

"""
    DiagonalSink(d::AbstractVector)

A sink that adds the weight of every stencil entry with `row == col` into `d[row]`, so one
walk of [`visit_bilinear_stencil`](@ref) accumulates `diag(A)` without storing `A`. Off-
diagonal entries are dropped. Dirichlet rows are not skipped: the caller overwrites them.
"""
struct DiagonalSink{V <: AbstractVector}
    d::V
end

# `row` lands inside the matrix (the walk's guard) and `d` has its row count.
@inline function _sink_entry!(s::DiagonalSink, row::Int, col::Int, weight, ::Int)
    row == col && @inbounds(s.d[row] += weight)
    return nothing
end

"""
    ReducedDiagonalSink(d, vptr, vidx, vnz, uptr, uidx, unz)

A sink that accumulates the diagonal of a ghost-space form's reduced matrix
`E_vᵀ A_pad E_u` from one walk of its padded form: for a padded entry `(row, col, weight)`
it adds `E_v[row, j] * weight * E_u[col, j]` into `d[j]` for every degree of freedom `j`
that both closure rows reach. `vptr`, `vidx`, `vnz` are the column pointers, row indices
and values of `E_vᵀ` (one column per padded point), and `uptr`, `uidx`, `unz` those of
`E_uᵀ`. Dirichlet rows are not skipped: the caller overwrites them.
"""
struct ReducedDiagonalSink{V <: AbstractVector, IV <: AbstractVector{Int},
    NV <: AbstractVector, IU <: AbstractVector{Int}, NU <: AbstractVector}
    d::V
    vptr::IV
    vidx::IV
    vnz::NV
    uptr::IU
    uidx::IU
    unz::NU
end

# A closure row holds a few entries (one for a physical point, the relation's terms for a
# ghost), so the two rows are matched pairwise.
@inline function _sink_entry!(s::ReducedDiagonalSink, row::Int, col::Int, weight, ::Int)
    @inbounds for p in s.vptr[row]:(s.vptr[row + 1] - 1)
        j = s.vidx[p]
        for q in s.uptr[col]:(s.uptr[col + 1] - 1)
            s.uidx[q] == j && (s.d[j] += s.vnz[p] * weight * s.unz[q])
        end
    end
    return nothing
end

# --- The banded walk (#886) ------------------------------------------------------------- #
#
# Under a threaded policy the diagonal walk takes the fused product's band cut (`_mf_plan`,
# matrix_free_threaded.jl): band `b` owns the rows of the last-axis slices `_band_range(1:len,
# nbands, b)` and walks every point that writes one of them, the core through the sink and
# the rim through `_OwnedDiagonal`, which drops the rows other bands own (`_mf_visit_slab!`).
# The slab walk visits the points in the whole-grid walk's order, so every row receives its
# entries in the serial order and the plain diagonal is bitwise the serial one under any
# policy. A form without a plan, or with a unit walked serially after the bands (`interp`, a
# test-side interpolation, which would reorder a row's entries), walks serially.
#
# A ghost form's sink scatters padded row `r` into every reduced row its closure reaches, so
# bands owning padded rows still meet in `d`. Each band adds into a vector of its own, and
# bands of reduced rows then sum those vectors in band order. The cut is
# `_mf_plan(CpuThreaded(), a)`'s whatever the policy, `CpuSerial` included, so every policy
# keeps those vectors, and at one thread count the reduced diagonal is bitwise one under
# each. An atomic add is not.

"""
    _OwnedDiagonal(s, lo, hi)

A diagonal sink (`DiagonalSink` or `ReducedDiagonalSink`) that keeps only the entries whose
row lies in `lo:hi`, the rows the calling band owns.
"""
struct _OwnedDiagonal{S}
    s::S
    lo::Int
    hi::Int
end

@inline function _sink_entry!(o::_OwnedDiagonal, row::Int, col::Int, weight, slot::Int)
    o.lo <= row <= o.hi && _sink_entry!(o.s, row, col, weight, slot)
    return nothing
end

# The unit walk's `policy` for one band of the diagonal walk: the owned last-axis slices
# `own` and the plan's row reach `omin:omax`. Only `_mf_visit!` needs a method: a diagonal
# sink walks a transposed pair's two terms one after the other (`_fold_pair`).
struct _DiagonalBand
    own::UnitRange{Int}
    omin::Int
    omax::Int
end

# One unit over one band, cut as `_mf_visit_band!` cuts it (matrix_free_threaded.jl), but always by
# the slab walk: a diagonal sink has no gathered interior.
@inline function _mf_visit!(p::_DiagonalBand, s, term::TERM, sp, ro::Int, co::Int) where {TERM}
    dims = size(indices(mesh(sp)))
    len = last(dims)
    stride = prod(Base.front(dims))
    a, b = first(p.own), last(p.own)
    vlo, vhi = max(1, a - p.omax), min(len, b - p.omin)
    clo, chi = max(vlo, a - p.omin), min(vhi, b - p.omax)
    owned = _OwnedDiagonal(s, (a - 1) * stride + 1 + ro, b * stride + ro)
    lo, core, hi = clo > chi ? (vlo:vhi, 1:0, 1:0) : (vlo:(clo - 1), clo:chi, (chi + 1):vhi)
    _mf_visit_slab!(s, owned, term, sp, ro, co, lo, core, hi)
    return nothing
end

# Whether `plan` cuts `a`'s diagonal walk into bands (see the section comment).
@inline _diagonal_banded(::Nothing, _) = false
@inline _diagonal_banded(plan::_MFFusedPlan, a) = _mf_plan_for(plan, a) && !plan.interp

@inline _diagonal_bands(plan::_MFFusedPlan) = min(Threads.nthreads(), last(plan.dims))

# The diagonal of a plain form into `s.d`, under `policy`.
function _diagonal_walk!(policy, plan, s::DiagonalSink, a::BilinearForm)
    if _diagonal_banded(plan, a)
        _run_bands!(policy, _diagonal_band_task!, s.d, a, plan, _diagonal_bands(plan))
    else
        _mf_apply!(CpuSerial(), s, a)
    end
    return nothing
end

# Task `k` of `ntasks`: bands `k`, `k + ntasks`, ... of `nbands`, into `d`.
@noinline function _diagonal_band_task!(
        d, a, plan::_MFFusedPlan, nbands::Int, ntasks::Int, k::Int)
    s = DiagonalSink(d)
    for b in k:ntasks:nbands
        own = _band_range(1:last(plan.dims), nbands, b)
        _mf_apply!(_DiagonalBand(own, plan.omin, plan.omax), s, a)
    end
    return nothing
end

@inline _reduced_diagonal_sink(d, Ev, Eu) = ReducedDiagonalSink(
    d, SparseArrays.getcolptr(Ev), rowvals(Ev), nonzeros(Ev), SparseArrays.getcolptr(Eu),
    rowvals(Eu), nonzeros(Eu))

# The reduced diagonal of a ghost form's padded form `a` into `d`, under `policy`. `Ev` and
# `Eu` are the stored `E_vᵀ` and `E_uᵀ`.
function _reduced_diagonal_walk!(policy, d, Ev, Eu, a::BilinearForm)
    plan = _mf_plan(CpuThreaded(), a, nothing)
    if _diagonal_banded(plan, a)
        nbands = _diagonal_bands(plan)
        parts = [zero(d) for _ in 1:nbands]
        _run_bands!(policy, _reduced_band_task!, parts, Ev, Eu, a, plan, nbands)
        _run_bands!(policy, _sum_parts_band!, d, parts)
    else
        _mf_apply!(CpuSerial(), _reduced_diagonal_sink(d, Ev, Eu), a)
    end
    return nothing
end

# Task `k` of `ntasks`: band `b` of `nbands` adds into `parts[b]`.
@noinline function _reduced_band_task!(
        parts, Ev, Eu, a, plan::_MFFusedPlan, nbands::Int, ntasks::Int, k::Int)
    for b in k:ntasks:nbands
        own = _band_range(1:last(plan.dims), nbands, b)
        s = _reduced_diagonal_sink(parts[b], Ev, Eu)
        _mf_apply!(_DiagonalBand(own, plan.omin, plan.omax), s, a)
    end
    return nothing
end

# The entries of band `b` of `nbands` of `d`: each sums the parts in band order.
@noinline function _sum_parts_band!(d, parts, nbands::Int, b::Int)
    T = eltype(d)
    @inbounds for j in _band_range(1:length(d), nbands, b)
        s = zero(T)
        for p in parts
            s += p[j]
        end
        d[j] = s
    end
    return nothing
end
