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
without storing `A`. A subtype supplies `ldiv!(y, P, x)` (`y = P⁻¹ x`); `ldiv!(P, x)` (in place)
follows from it, and `P \\ x` returns `P⁻¹ x` in a new vector. That is the interface `LinearSolve`'s `Pl`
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

# --- Vectors a real `P` or smoother runs by parts ------------------------------------- #
#
# The scratch of a run by parts is kept by the preconditioner or smoother that runs it, in a
# `Dict{Type, Any}`, and is built at the first such call, as
# `GhostMatrixFreeOperator.promoted` holds its padded pairs. So a warm call allocates
# nothing, a real one never builds any, and one object must not run on two tasks at once,
# which its work vectors already forbid. `parts` is that `Dict`, or `nothing` for a caller
# that keeps none, whose every call then allocates its scratch.
#
# Every kept vector holds plain numbers (or the type of a `Dual` `P`), under a key made of
# their type and their count, so the `Dict` does not grow with the tags of the `Dual`s that
# pass through. Types that share a key take turns: a split runs only real plain vectors,
# which no kernel splits again, so no call is ever inside another's scratch.

# The scratch a preconditioner keeps for `_ldiv_by_parts!`.
_kept_parts(::AbstractMatrixFreePreconditioner) = nothing

# The entry `key` of `parts`, built by `build()` when it is not there. Untyped, as the `Dict`
# holds it: each caller asserts the type.
@noinline function _kept!(build::B, parts::Dict{Type, Any}, key::Type) where {B}
    kept = get(parts, key, nothing)
    kept === nothing || return kept
    kept = build()
    parts[key] = kept
    return kept
end
_kept!(build::B, ::Nothing, ::Type) where {B} = build()

# `count` vectors of length `n` and element type `S`.
@noinline function _part_vectors(parts, ::Type{S}, ::Val{count}, n::Int) where {S, count}
    kept = _kept!(parts, Tuple{S, count}) do
        ntuple(_ -> Vector{S}(undef, n), Val(count))
    end
    return kept::NTuple{count, Vector{S}}
end

# Three vectors of length `n`, two of element type `X` and one of `B`, for a complex split
# on a `T`. They are kept for plain numbers and for `T` itself. Any other type is a `Dual`
# that `_flat_dual` refuses, whose tag would be part of the key: it gets new ones.
@noinline function _complex_parts(
        parts, ::Type{T}, ::Type{X}, ::Type{B}, n::Int) where {T, X, B}
    keep = (_plain_number(X) || X === T) && (_plain_number(B) || B === T)
    kept = _kept!(keep ? parts : nothing, Tuple{:complex, X, B}) do
        (Vector{X}(undef, n), Vector{X}(undef, n), Vector{B}(undef, n))
    end
    return kept::Tuple{Vector{X}, Vector{X}, Vector{B}}
end

# A real `P` applied to a complex vector (#1216): `P⁻¹` is real-linear, so `P⁻¹ x` is
# `P⁻¹ re(x) + i P⁻¹ im(x)`. `_ldiv_by_parts` reads types only, so the real path folds it
# away. `_ldiv_by_parts!` solves each part of `x` into real scratch before it writes `y`,
# so `ldiv!(P, x)` (`y === x`) is right. The scratch takes the real type of `P` and `x`
# promoted, so an `Int` or `Float32` part is solved in `P`'s precision; the write converts
# to `y`'s type, as the real path does. A `P` that keeps scratch splits a complex `Dual`
# into all its plain numbers at once (`_apply_by_parts!`), when `y` has the type of `x` or
# of the result. Other types of `y` are not promoted with that of `x`: for `Dual`s of one
# tag and different numbers of partials, `promote_type` does not end.
_ldiv_by_parts(P, y, x) = eltype(P) <: Real && (eltype(x) <: Complex || eltype(y) <: Complex)

function _ldiv_by_parts!(y::AbstractVector, P::AbstractMatrixFreePreconditioner, x::AbstractVector)
    T, parts, xd = eltype(P), _kept_parts(P), _mf_data(x)
    X = promote_type(eltype(xd), Complex{Bool})
    if parts !== nothing && _flat_dual(T, X) &&
       (eltype(y) === X || eltype(y) === promote_type(T, X))
        return _apply_by_parts!(
            (yr, w) -> ldiv!(yr, P, w), T, "ldiv!", ("`y`", "`x`"), y, x, parts, X)
    end
    S = real(promote_type(T, eltype(x)))
    yr, yi, w = _complex_parts(parts, T, S, S, length(xd))
    w .= real.(xd)
    ldiv!(yr, P, w)
    w .= imag.(xd)
    ldiv!(yi, P, w)
    _mf_data(y) .= complex.(yr, yi)
    return y
end

# A vector the hierarchy's real work vectors cannot hold (#1413): a `ForwardDiff.Dual` one
# on a real `P` or smoother. `T` is the element type of that preconditioner or smoother,
# `X` that of the vector. A plain number always copies in as it is (`copyto!` converts), so
# only a non-plain one is asked, and only against `promote_type`. Types only, so the real
# path folds it away.
@inline _dual_by_parts(::Type{T}, ::Type{X}) where {T, X} = !_plain_number(X) && !_holds(T, X)

# The plain real number a (nested) `Dual` type is made of: the type of its first field, and
# of that one's, down to a type with no fields. Generated, so that it is a constant where the
# parts are read: the recursion itself is not inferred.
@generated function _dual_leaf(::Type{X}) where {X}
    L = X
    while isconcretetype(L) && fieldcount(L) > 0
        L = fieldtype(L, 1)
    end
    return L
end

# The types a (nested) `Dual` type is made of along the same first fields, each with its size
# and without its parameters, so without its tags.
@generated function _dual_shape(::Type{X}) where {X}
    L, shape = X, Any[]
    while isconcretetype(L) && fieldcount(L) > 0
        push!(shape, Base.typename(L).wrapper, sizeof(L))
        L = fieldtype(L, 1)
    end
    return Tuple{shape..., L}
end

# Whether `X`, or its real type for a complex `X`, may be split for a real `T` as plain
# numbers laid out one after the other, as a `Dual` type of any nesting is, and so may its
# result. Types only. `_splits` then checks the split against `_solve_by_parts`, which alone
# knows a `Dual`.
@inline function _flat_dual(::Type{T}, ::Type{X}) where {T, X}
    (T <: Real && _plain_number(T) && isbitstype(X) && X <: Number) || return false
    L, R = _dual_leaf(X), promote_type(T, X)
    (L !== real(X) && _plain_number(L) && sizeof(X) % sizeof(L) == 0) || return false
    S = promote_type(T, L)
    return isbitstype(R) && _dual_leaf(R) === S && sizeof(R) ÷ sizeof(S) == _nparts(X)
end
@inline _nparts(::Type{X}) where {X} = sizeof(X) ÷ sizeof(_dual_leaf(X))

# `_solve_by_parts`, called at run time, as `_splits` calls `_check_tag_order`.
# BrambleForwardDiffExt adds a method to each, which would otherwise invalidate the code
# compiled here before it loads.
_solve_split(solve::S, F) where {S} = Base.inferencebarrier(_solve_by_parts)(solve, F)

# Whether `_solve_by_parts` splits the real type `D` of `X` into its plain numbers; if it
# does not, `D` is no `Dual`. The answer depends on the types `D` nests and not on their
# tags, so it is kept without them. Tags nested against ForwardDiff's order are refused on
# every call.
@noinline function _splits(parts, ::Type{X}) where {X}
    D = real(X)
    Base.inferencebarrier(_check_tag_order)(D)
    kept = _kept!(parts, Tuple{:splits, _dual_shape(D)}) do
        plain = Ref(0)
        _solve_split(zeros(D, 1)) do w
            eltype(w) === _dual_leaf(D) && (plain[] += 1)
            return w
        end
        plain[] == _nparts(D)
    end
    return kept::Bool
end

# The parts of the numbers `v`, and the number of type `R` with the parts `ps`.
@inline _parts_of(v::X) where {X} = reinterpret(NTuple{_nparts(X), _dual_leaf(X)}, v)
@inline _from_parts(::Type{R}, ps::NTuple) where {R} = reinterpret(R, ps)

# The numbers `x`, converted to `X`, into one vector per part, and `y` from such vectors, as
# numbers of type `R`. Up to `_FEW_PARTS` parts an entry is read or written whole. With more,
# writing to all the vectors at each entry misses the cache, so `_BLOCK` entries go at a
# time, one part after the other. Reading a whole entry for each of its parts would cost the
# square of their number. A block goes through `_block` when the vector is not a `Vector` of
# that very type.
const _FEW_PARTS = 8
const _BLOCK = 64

# Room for `_BLOCK` numbers of `N` parts of type `L`.
@noinline function _block(parts, ::Type{L}, ::Val{N}) where {L, N}
    return _kept!(() -> Matrix{L}(undef, N, _BLOCK), parts, Tuple{:block, L, N})::Matrix{L}
end

@noinline function _split_parts!(
        vs::NTuple{N, Vector}, x, ::Type{X}, parts) where {N, X}
    n = length(x)
    if N <= _FEW_PARTS
        @inbounds for i in 1:n
            ps = _parts_of(convert(X, x[i]))
            ntuple(k -> (@inbounds vs[k][i] = ps[k]; nothing), Val(N))
        end
    elseif x isa Vector{X}
        M = reinterpret(reshape, _dual_leaf(X), x)
        for i0 in 0:_BLOCK:(n - 1)
            _read_block!(vs, i0, M, i0, min(_BLOCK, n - i0))
        end
    else
        M = _block(parts, _dual_leaf(X), Val(N))
        block = reinterpret(reshape, X, M)
        for i0 in 0:_BLOCK:(n - 1)
            m = min(_BLOCK, n - i0)
            @inbounds for i in 1:m
                block[i] = x[i0 + i]
            end
            _read_block!(vs, i0, M, 0, m)
        end
    end
    return vs
end

@noinline function _join_parts!(y, vs::NTuple{N, Vector{S}}, ::Type{R}, parts) where {N, S, R}
    n = length(y)
    if N <= _FEW_PARTS
        @inbounds for i in 1:n
            y[i] = _from_parts(R, ntuple(k -> @inbounds(vs[k][i]), Val(N)))
        end
    elseif y isa Vector{R}
        M = reinterpret(reshape, S, y)
        for i0 in 0:_BLOCK:(n - 1)
            _write_block!(M, i0, vs, i0, min(_BLOCK, n - i0))
        end
    else
        M = _block(parts, S, Val(N))
        block = reinterpret(reshape, R, M)
        for i0 in 0:_BLOCK:(n - 1)
            m = min(_BLOCK, n - i0)
            _write_block!(M, 0, vs, i0, m)
            @inbounds for i in 1:m
                y[i0 + i] = block[i]
            end
        end
    end
    return y
end

# `m` entries between the columns of `M` after `j0` and the vectors `vs` after `i0`.
@inline function _read_block!(vs, i0::Int, M, j0::Int, m::Int)
    @inbounds for k in eachindex(vs)
        v = vs[k]
        for i in 1:m
            v[i0 + i] = M[k, j0 + i]
        end
    end
    return nothing
end
@inline function _write_block!(M, j0::Int, vs, i0::Int, m::Int)
    @inbounds for k in eachindex(vs)
        v = vs[k]
        for i in 1:m
            M[k, j0 + i] = v[i0 + i]
        end
    end
    return nothing
end

# `kernel!(yr, w)` is the real application, writing its result into `yr` and linear in `w`
# (`ldiv!`). It runs on the value and on each partial of the `Dual` vector `x`, and `y` takes
# the recombined result: the `Dual` vector is never in the real work vectors. `x` is read in
# full before `y` is written, so `y === x` is right. A plain `x` into a `Dual` `y` is one
# part. The scratch `yr` takes the type of `T` and the part promoted, as the complex split
# does. `T` is the preconditioner's element type; `what` and `roles` (the names of `y` and
# `x`) go in the error a `y` that cannot hold `x` gets. `x` is split as numbers of type `X`,
# which is complex when `y` is. A vector that is not a plain split
# (`_flat_dual`: a `T` that is complex or itself a `Dual`, an abstract element type) goes
# through `_solve_by_parts`, which allocates.
@noinline function _apply_by_parts!(
        kernel!::K, ::Type{T}, what, roles, y, x, parts = nothing,
        ::Type{X} = eltype(x)) where {K, T, X}
    yd, xd = _mf_data(y), _mf_data(x)
    _holds(eltype(yd), X) || _throw_cannot_hold(what, roles, eltype(yd), X)
    if _plain_number(X)
        yr, = _part_vectors(parts, promote_type(T, X), Val(1), length(xd))
        kernel!(yr, xd)
        copyto!(yd, yr)
        return y
    elseif _flat_dual(T, X) && _splits(parts, X)
        # Part `k` is read from vector `k + 1`, and its result goes to vector `k`, which the
        # part before it has left.
        N = _nparts(X)
        vs = _part_vectors(parts, promote_type(T, _dual_leaf(X)), Val(N + 1), length(xd))
        ins, outs = ntuple(k -> vs[k + 1], Val(N)), ntuple(k -> vs[k], Val(N))
        _split_parts!(ins, xd, X, parts)
        for k in 1:N
            kernel!(outs[k], ins[k])
        end
        _join_parts!(yd, outs, promote_type(T, X), parts)
        return y
    end
    whole = _solve_split(xd) do part
        out = similar(part, promote_type(T, eltype(part)))
        kernel!(out, part)
        return out
    end
    copyto!(yd, whole)
    return y
end

# The one dispatch point of a cycle or a sweep: `run!(xr, br)` is the real update of the
# iterate `xr` for the right-hand side `br`, in place and affine in the pair with no
# constant. A real `T` (the element type of the preconditioner or smoother) on complex
# vectors runs on the real and imaginary parts apart (`_complex_pair_by_parts!`), and a
# part that is a `Dual` comes back here and goes by parts again, so a complex `Dual`
# composes; a flat one (`_flat_dual`) is split once. A `Dual` pair goes by parts
# (`_pair_by_parts!`). The tests read types only, so the real path folds them away.
@inline function _run_by_parts!(
        run!::K, ::Type{T}, what, xd, bd, parts = nothing) where {K, T}
    if T <: Real && (eltype(xd) <: Complex || eltype(bd) <: Complex)
        _complex_pair_by_parts!(run!, T, what, xd, bd, parts)
    elseif _dual_by_parts(T, eltype(xd)) || _dual_by_parts(T, eltype(bd))
        _pair_by_parts!(run!, T, what, xd, bd, parts)
    else
        run!(xd, bd)
    end
    return xd
end

# The real and imaginary parts of the pair, each copied to scratch of its real type
# promoted with `T`, so a part is run in `T`'s precision, as `_ldiv_by_parts!` does. A
# real `x` cannot hold the result of a complex `b`.
@noinline function _complex_pair_by_parts!(
        run!::K, ::Type{T}, what, xd, bd, parts) where {K, T}
    eltype(xd) <: Complex ||
        _throw_cannot_hold(what, ("the iterate `x`", "the right-hand side `b`"), eltype(xd), eltype(bd))
    X = promote_type(eltype(xd), eltype(bd))
    if _flat_dual(T, X) && _holds(eltype(xd), X)
        return _pair_by_parts!(run!, T, what, xd, bd, parts)
    end
    Sx, Sb = real(promote_type(T, eltype(xd))), real(promote_type(T, eltype(bd)))
    xr, xi, br = _complex_parts(parts, T, Sx, Sb, length(xd))
    xr .= real.(xd)
    xi .= imag.(xd)
    br .= real.(bd)
    _run_by_parts!(run!, T, what, xr, br, parts)
    br .= imag.(bd)
    _run_by_parts!(run!, T, what, xi, br, parts)
    xd .= complex.(xr, xi)
    return xd
end

# A `Dual` pair, `run!` as above: the result is the value's run plus, in each partial, the
# run on the partials of both. A real iterate cannot hold a `Dual` right-hand side's result.
# The iterate and the right-hand side are split together, as numbers of their promoted type,
# and what is not a plain split is stacked in one vector for `_solve_by_parts`, which
# allocates, as in `_apply_by_parts!`.
@noinline function _pair_by_parts!(run!::K, ::Type{T}, what, x, b, parts) where {K, T}
    _holds(eltype(x), eltype(b)) ||
        _throw_cannot_hold(what, ("the iterate `x`", "the right-hand side `b`"), eltype(x), eltype(b))
    X = promote_type(eltype(x), eltype(b))
    n = length(x)
    if _flat_dual(T, X) && _splits(parts, X)
        N, S = _nparts(X), promote_type(T, _dual_leaf(X))
        vs = _part_vectors(parts, S, Val(2N), n)
        xs, bs = ntuple(k -> vs[k], Val(N)), ntuple(k -> vs[N + k], Val(N))
        _split_parts!(xs, x, X, parts)
        _split_parts!(bs, b, X, parts)
        for k in 1:N
            run!(xs[k], bs[k])
        end
        return _join_parts!(x, xs, promote_type(T, X), parts)
    end
    whole = _solve_split(vcat(x, b)) do part
        out = Vector{promote_type(T, eltype(part))}(undef, n)
        copyto!(out, 1, part, 1, n)
        run!(out, part[(n + 1):end])
        return out
    end
    copyto!(x, whole)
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

# The three-argument `ldiv!` comes from `BrambleKroneckerExt`; `ldiv!(P, x)` is the generic
# method above, which forwards to it.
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
