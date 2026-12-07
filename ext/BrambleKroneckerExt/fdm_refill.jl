# ext/BrambleKroneckerExt/fdm_refill.jl: `fdm_factorize!`, which refills a built
# factorisation from a new operator by replaying its recorded classification, with the
# `potrf` loop it checks definiteness with, then `fdm_solve!` and `fdm_preconditioner`.
# `ext/BrambleKroneckerExt.jl` includes `fdm_refill.jl` after `fdm_solve.jl`.

# --- 4. Refill ---------------------------------------------------------------------- #
#
# `fdm_factorize!(f, K)` replays the classification `f` was built with (`f.recipe`) on `K`'s
# factors instead of searching again: it reads each term's coefficient now, re-checks every
# kept term's factors against the recorded masses (within `_fdm_same`'s rounding, or up to
# the ratio `_fdm_ratio` returns), and writes `M_d`, `A_d` and `c_m` into `f`'s buffers in
# the order and arithmetic of `_fdm_classify`, so they are bitwise those of a fresh build.
# Every loop runs over a factor's stored entries, restricted to `2:end-1` under
# `:boundary`. `K.terms` is a tuple of differently typed terms, and a term's factors a
# tuple too, so terms are visited by recursion on the tuple and axes as `Val`s: every
# factor is concretely typed and nothing is allocated.

@noinline function _throw_fdm_refill(reason::AbstractString)
    throw(ArgumentError("fdm_factorize! cannot refill this factorisation: $reason; build a " *
                        "new one with `fdm_factorize`"))
end

@noinline _throw_fdm_refill_mass(d::Int) = _throw_fdm_refill(
    "a term's axis-$d factor no longer matches the mass it matched when `f` was built")

_fdm_d(::Val{d}) where {d} = d
_fdm_f(t, ::Val{d}) where {d} = t.factors[d]

# The rows of axis `d` the factorisation solves for: `2:end-1` under `:boundary`.
_fdm_rng(f, d::Int) = (o = Int(f.boundary); (1 + o):(size(f.M[d], 1) + o))

# `fn(Val(d))` for `d = 1, ..., D` in order.
@inline _fdm_foreach_axis(::F, ::Val{0}) where {F} = nothing
@inline function _fdm_foreach_axis(fn::F, ::Val{D}) where {F, D}
    _fdm_foreach_axis(fn, Val(D - 1))
    fn(Val(D))
    return nothing
end

# `fn(t, i)` for the terms `t` of a tuple, `i` counting from `i`.
@inline _fdm_foreach_term(::F, ::Tuple{}, ::Int) where {F} = nothing
@inline function _fdm_foreach_term(fn::F, terms::Tuple, i::Int) where {F}
    fn(first(terms), i)
    return _fdm_foreach_term(fn, Base.tail(terms), i + 1)
end

# `fn(t)` for the `k`-th term `t` of a tuple.
@inline function _fdm_at(fn::F, terms::Tuple, k::Int) where {F}
    k == 1 && return fn(first(terms))
    return _fdm_at(fn, Base.tail(terms), k - 1)
end
_fdm_at(::F, ::Tuple{}, k::Int) where {F} = throw(BoundsError((), k))

# Column `j` of a factor: the positions of its stored entries, and each one's row and value.
_fdm_nzr(F::SparseMatrixCSC, j::Int) = nzrange(F, j)
_fdm_nzr(::Diagonal, j::Int) = j:j
_fdm_nzr(F::AbstractMatrix, ::Int) = axes(F, 1)
_fdm_row(F::SparseMatrixCSC, ::Int, p::Int) = rowvals(F)[p]
_fdm_row(::AbstractMatrix, ::Int, p::Int) = p
_fdm_val(F::SparseMatrixCSC, ::Int, p::Int) = nonzeros(F)[p]
_fdm_val(F::Diagonal, ::Int, p::Int) = F.diag[p]
_fdm_val(F::AbstractMatrix, j::Int, p::Int) = F[p, j]

# The first position from `p` on, up to `stop`, holding a nonzero in a row of `rng`: the
# entries of `_fdm_factor(F, rng)`, a stored zero treated as absent.
@inline function _fdm_next(F, j::Int, p::Int, stop::Int, rng::UnitRange{Int})
    while p <= stop
        (_fdm_row(F, j, p) in rng && !iszero(_fdm_val(F, j, p))) && return p
        p += 1
    end
    return p
end

# `fn(i, j, v)` for every entry `v` of `_fdm_factor(F, rng)`, at local `(i, j)`.
@inline function _fdm_foreach_entry(fn::Fn, F, rng::UnitRange{Int}) where {Fn}
    o = first(rng) - 1
    for j in rng
        r = _fdm_nzr(F, j)
        p = _fdm_next(F, j, first(r), last(r), rng)
        while p <= last(r)
            fn(_fdm_row(F, j, p) - o, j - o, _fdm_val(F, j, p))
            p = _fdm_next(F, j, p + 1, last(r), rng)
        end
    end
    return nothing
end

# `acc = op(acc, x, y, shared)` over the union of the entries of `_fdm_factor(R, rng)` (`x`,
# negated when `neg`) and `_fdm_factor(F, rng)` (`y`), as `T`, in column-major order: a
# missing entry is zero, and `shared` says both are stored.
function _fdm_merge(op::O, acc, R, neg::Bool, F, rng::UnitRange{Int}, ::Type{T}) where {O, T}
    for j in rng
        pr, qr = _fdm_nzr(R, j), _fdm_nzr(F, j)
        p = _fdm_next(R, j, first(pr), last(pr), rng)
        q = _fdm_next(F, j, first(qr), last(qr), rng)
        while p <= last(pr) || q <= last(qr)
            i = p <= last(pr) ? _fdm_row(R, j, p) : typemax(Int)
            k = q <= last(qr) ? _fdm_row(F, j, q) : typemax(Int)
            x = i <= k ? T(_fdm_val(R, j, p)) : zero(T)
            y = k <= i ? T(_fdm_val(F, j, q)) : zero(T)
            acc = op(acc, neg ? -x : x, y, i == k)
            i <= k && (p = _fdm_next(R, j, p + 1, last(pr), rng))
            k <= i && (q = _fdm_next(F, j, q + 1, last(qr), rng))
        end
    end
    return acc
end

# `_fdm_same(R, F)` on the restricted factors (`R` negated when `neg`).
function _fdm_same_entries(R, neg::Bool, F, rng::UnitRange{Int}, ::Type{T}) where {T}
    diff, rmax, fmax = _fdm_merge((0.0, 0.0, 0.0), R, neg, F, rng, T) do acc, x, y, _
        return (max(acc[1], abs(x - y)), max(acc[2], abs(x)), max(acc[3], abs(y)))
    end
    return diff <= 8 * eps(Float64) * max(rmax, fmax)
end

# `_fdm_ratio(R, F)` on the restricted factors, as `(found, r)`: the same entries, the
# ratio at the first largest `|R|`, the same tolerance.
function _fdm_ratio_entries(R, neg::Bool, F, rng::UnitRange{Int}, ::Type{T}) where {T}
    _fdm_same_entries(R, neg, F, rng, T) && return true, one(T)
    init = (true, -one(T), zero(T), zero(T), zero(T))
    same, _, rk, fk, fmax = _fdm_merge(init, R, neg, F, rng, T) do acc, x, y, shared
        s, big, b, a, m = acc
        abs(x) > big && ((big, b, a) = (abs(x), x, y))
        return (s & shared, big, b, a, max(m, abs(y)))
    end
    same || return false, zero(T)
    r = fk / rk
    err = _fdm_merge((e, x, y, _) -> max(e, abs(y - r * x)), zero(T), R, neg, F, rng, T)
    return err <= 8 * eps(T) * fmax, r
end

# The trace of `_fdm_factor(R, rng)`, whose sign `_fdm_classify` represents a class by.
function _fdm_trace(R, rng::UnitRange{Int}, ::Type{T}) where {T}
    s = zero(T)
    for j in rng, p in _fdm_nzr(R, j)

        _fdm_row(R, j, p) == j && (s += T(_fdm_val(R, j, p)))
    end
    return s
end

# Axis `d` of step one: each kept term not differing on `d` matches the mass there, and its
# coefficient takes the ratio, as `_fdm_classify` multiplies them in, axis by axis.
function _fdm_refill_ratios!(f, rc::_FDMRecipe{T}, terms::Tuple, v::Val) where {T}
    d = _fdm_d(v)
    rng = _fdm_rng(f, d)
    neg = rc.neg[d]
    _fdm_at(terms, rc.mass[d]) do tm
        R = _fdm_f(tm, v)
        rc.proportional && (_fdm_trace(R, rng, T) < 0) != neg && _throw_fdm_refill_mass(d)
        _fdm_foreach_term(terms, 1) do t, i
            (rc.on[i] < 0 || rc.on[i] == d) && return nothing
            if rc.proportional
                found, r = _fdm_ratio_entries(R, neg, _fdm_f(t, v), rng, T)
                found || _throw_fdm_refill_mass(d)
                rc.coef[i] *= r
            else
                _fdm_same_entries(R, false, _fdm_f(t, v), rng, T) || _throw_fdm_refill_mass(d)
            end
            return nothing
        end
    end
    return nothing
end

# Axis `d` of step two: `M_d` is the mass factor (negated when recorded so) and
# `A_d = Σ coef_i F_i[d]` over the terms differing on `d`, summed in term order from zero.
function _fdm_refill_axis!(f, rc::_FDMRecipe{T}, terms::Tuple, v::Val) where {T}
    d = _fdm_d(v)
    rng = _fdm_rng(f, d)
    Md, Ad = fill!(f.M[d], zero(T)), fill!(f.A[d], zero(T))
    neg = rc.neg[d]
    _fdm_at(terms, rc.mass[d]) do tm
        _fdm_foreach_entry(_fdm_f(tm, v), rng) do i, j, x
            Md[i, j] = neg ? -T(x) : T(x)
        end
    end
    _fdm_foreach_term(terms, 1) do t, k
        rc.on[k] == d || return nothing
        c = rc.coef[k]
        _fdm_foreach_entry(_fdm_f(t, v), rng) do i, j, x
            Ad[i, j] += c * T(x)
        end
    end
    return nothing
end

# The structural checks, none of which writes to `f`: `K` must have `f`'s dimension, sizes,
# eltype and number of terms, and host factors.
function _fdm_check_shape(f::Union{_FDMFactorization{T, D}, _SchurFactorization{T, D}},
        K::KroneckerLinearOperator{S, E}) where {T, D, S, E}
    E == D || _throw_fdm_refill("`K` has dimension $E, `f` was built for dimension $D")
    sizes = ntuple(d -> length(_fdm_rng(f, d)), Val(D))
    (K.n == f.n && map(n -> max(n - 2 * f.boundary, 0), K.dims) == sizes) ||
        _throw_fdm_refill("`K` has size $(K.dims), `f` was built for size " *
                          "$(f.boundary ? map(n -> n + 2, sizes) : sizes)")
    S === T || _throw_fdm_refill("`K` has eltype $S, `f` was built for eltype $T")
    return nothing
end

_fdm_on_host(F) = true
_fdm_on_host(::Union{Bramble._KronDeviceDiagonal, Bramble._KronDeviceSparse}) = false
_fdm_all_on_host(::Tuple{}) = true
_fdm_all_on_host(terms::Tuple) = all(_fdm_on_host, first(terms).factors) &&
                                 _fdm_all_on_host(Base.tail(terms))

# Whether `_fdm_factor(F, rng)` has an entry, as `_fdm_axis_data` asks of every factor.
function _fdm_has_entry(F, rng::UnitRange{Int})
    for j in rng
        r = _fdm_nzr(F, j)
        _fdm_next(F, j, first(r), last(r), rng) <= last(r) && return true
    end
    return false
end

# A term dropped at build (`on == -1`) must still be dropped: its coefficient zero, or a
# factor vanishing on the rows solved for. Otherwise the replay would leave it out.
function _fdm_check_dropped(f::Union{_FDMFactorization{T, D}, _SchurFactorization{T, D}},
        terms::Tuple) where {T, D}
    rc = f.recipe
    _fdm_foreach_term(terms, 1) do t, i
        rc.on[i] < 0 || return nothing
        iszero(T(Bramble._kron_coeff(t.scales))) && return nothing
        _fdm_all_axes(v -> _fdm_has_entry(_fdm_f(t, v), _fdm_rng(f, _fdm_d(v))), Val(D)) ||
            return nothing
        return _throw_fdm_refill_dropped(i, f isa _FDMFactorization)
    end
    return nothing
end

@noinline _throw_fdm_refill_dropped(i::Int, symmetric::Bool) = _throw_fdm_refill(
    "term $i of `K` was dropped when `f` was built (a zero coefficient, or a factor " *
    "vanishing on the interior) and is present now" *
    (symmetric ? ", so it may need the generalised Schur route, which a symmetric " *
                 "factorisation cannot take" : ""))

# Entry `(i, j)` of `A_d = Σ coef_k F_k[d]` (`v = Val(d)`), the terms `k` differing on `d`
# summed in term order from `acc` as `_fdm_refill_axis!` sums them, a zero entry skipped.
@inline _fdm_sum_entry(acc, ::Tuple{}, rc, ::Val, i::Int, j::Int, k::Int) = acc
@inline function _fdm_sum_entry(acc::T, terms::Tuple{Any, Vararg}, rc::_FDMRecipe{T},
        v::Val, i::Int, j::Int, k::Int) where {T}
    if rc.on[k] == _fdm_d(v)
        x = _fdm_f(first(terms), v)[i, j]
        iszero(x) || (acc += rc.coef[k] * T(x))
    end
    return _fdm_sum_entry(acc, Base.tail(terms), rc, v, i, j, k + 1)
end

# Whether the `A_d` the refill would write is exactly symmetric, as `issymmetric` judges it
# at build, read from the factors so that `f.A` is not written before the route is known.
function _fdm_axis_symmetric(f, rc::_FDMRecipe{T}, terms::Tuple, v::Val) where {T}
    rng = _fdm_rng(f, _fdm_d(v))
    for j in rng, i in first(rng):(j - 1)

        _fdm_sum_entry(zero(T), terms, rc, v, i, j, 1) ==
        _fdm_sum_entry(zero(T), terms, rc, v, j, i, 1) || return false
    end
    return true
end

# `fn(Val(1)) && ... && fn(Val(D))`.
@inline _fdm_all_axes(::F, ::Val{0}) where {F} = true
@inline _fdm_all_axes(fn::F, ::Val{D}) where {F, D} = _fdm_all_axes(fn, Val(D - 1)) &&
                                                      fn(Val(D))

@noinline function _throw_fdm_refill_route(symmetric::Bool)
    _throw_fdm_refill(symmetric ?
                      "an axis operator of `K` is not symmetric, which needs the " *
                      "generalised Schur route, and `f` is a symmetric factorisation" :
                      "every axis operator of `K` is symmetric, which a new factorisation " *
                      "solves by fast diagonalisation, and `f` is a generalised Schur one")
end

# A refill checks each mass as the build does (`_fdm_spd`): symmetric, and definite. On the
# symmetric route `sygvd` reports an indefinite mass but reads only the upper triangle, so
# symmetry is checked here; on the Schur route `_fdm_decompose!` needs neither, so a
# Cholesky factorisation in `Tr[d]`, which the decomposition overwrites next, checks both.
function _fdm_check_mass(f::_FDMFactorization{T, D}) where {T, D}
    for d in 1:D
        issymmetric(f.M[d]) || _throw_fdm_stage(2, d; precond = f.precond)
    end
    return nothing
end
function _fdm_check_mass(f::_SchurFactorization{T, D}) where {T, D}
    for d in 1:D
        B = copyto!(f.Tr[d], f.M[d])
        (issymmetric(f.M[d]) && _fdm_potrf!(B) == 0) ||
            _throw_fdm_stage(2, d; precond = f.precond)
    end
    return nothing
end

# LAPACK's `xpotrf` on `B`'s upper triangle, in place; returns `info` (0: definite).
for (potrf, C) in ((:zpotrf_, :ComplexF64), (:cpotrf_, :ComplexF32))
    @eval function _fdm_potrf!(B::Matrix{$C})
        n = size(B, 1)
        info = Ref{BlasInt}(0)
        ccall((@blasfunc($potrf), libblastrampoline), Cvoid,
            (Ref{UInt8}, Ref{BlasInt}, Ptr{$C}, Ref{BlasInt}, Ptr{BlasInt}, Clong),
            'U', n, B, max(1, n), info, 1)
        return info[]
    end
end

function _fdm_refill!(f::Union{_FDMFactorization{T, D}, _SchurFactorization{T, D}},
        K::KroneckerLinearOperator) where {T, D}
    rc, terms = f.recipe, K.terms
    length(terms) == length(rc.on) ||
        _throw_fdm_refill("`K` has $(length(terms)) terms, `f` was built from " *
                          "$(length(rc.on))")
    _fdm_all_on_host(terms) ||
        _throw_fdm_refill("`K` is backed by a device, and a refill runs on the host")
    _fdm_check_dropped(f, terms)
    _fdm_foreach_term(terms, 1) do t, i
        rc.on[i] < 0 || (rc.coef[i] = T(Bramble._kron_coeff(t.scales)))
        return nothing
    end
    _fdm_foreach_axis(v -> _fdm_refill_ratios!(f, rc, terms, v), Val(D))
    symmetric = _fdm_all_axes(v -> _fdm_axis_symmetric(f, rc, terms, v), Val(D))
    symmetric == (f isa _FDMFactorization) || _throw_fdm_refill_route(!symmetric)
    # Every structural check passed: from here on `f`'s buffers are overwritten, and a
    # numerical refusal leaves it invalid until a later refill succeeds.
    f.valid[] = false
    _fdm_foreach_axis(v -> _fdm_refill_axis!(f, rc, terms, v), Val(D))
    c_m = zero(T)
    for i in eachindex(rc.on)
        rc.on[i] == 0 && (c_m += rc.coef[i])
    end
    f.c_m[] = c_m
    _fdm_check_mass(f)
    _fdm_check_kernel(f.A, c_m, _fdm_data_eps(K), f.precond)
    _fdm_decompose!(f)
    f.valid[] = true
    return f
end

# `K` of any dimension and eltype, so that a mismatch is refused by name, not by dispatch.
function Bramble.fdm_factorize!(f::_AnyFactorization,
        K::KroneckerLinearOperator)
    Bramble._kron_check_fresh(K)
    _fdm_check_shape(f, K)
    # An empty interior has nothing to refill.
    isempty(f.Λ) || _fdm_refill!(f, K)
    return f
end

# Records `a`, the form `f` was built or last refilled from, in `f.form` and its operator
# `K`, whose scales hold `a`'s live `Ref`s, in `f.op`; `nothing` there when a term of `a`
# reads a grid-function coefficient, which `K`'s factors hold a copy of.
function _fdm_record!(f, a, K::KroneckerLinearOperator)
    leaves = Bramble._kron_leaves(Bramble.resolve_form_ast(_fdm_ast_form(a)), ())
    f.form[] = a
    f.op[] = any(l -> Bramble._kron_reads_coef(l[2]), leaves) ? nothing : K
    return f
end

# The function barrier behind `f.op`'s untyped slot: refills `f` from the recorded operator
# and returns `true` when there is one and it is not stale; `false`, touching nothing,
# otherwise.
_fdm_cached!(f, ::Nothing) = false
function _fdm_cached!(f, K::KroneckerLinearOperator)
    Bramble._kron_is_fresh(K) || return false
    Bramble.fdm_factorize!(f, K)
    return true
end

# The form `f` was built or last refilled from, with only scalar or `Ref` coefficients
# changed, refills from its recorded operator, allocating nothing; any other form is
# checked as `fdm_factorize(a)` checks it, projected again, and recorded.
function Bramble.fdm_factorize!(f::_AnyFactorization, a::BilinearForm)
    f.form[] === a && _fdm_cached!(f, f.op[]) && return f
    Bramble._kron_check_spaces(a)
    K, _ = _fdm_operator(a, nothing; caller = "fdm_factorize!")
    Bramble.fdm_factorize!(f, K)
    return _fdm_record!(f, a, K)
end

function Bramble.fdm_solve!(x::AbstractVector, f::_AnyFactorization,
        F::AbstractVector)
    _fdm_ldiv!(x, f, F, false)
    return x
end

# The preconditioner (`Bramble.FDMPreconditioner`, src/solvers/matrix_free_preconditioners.jl)
# holds the factorisation `_fdm_factorize` returns for `K_L`, applied with `keep`: the
# identity on the boundary rows `assemble(a; dirichlet = :boundary)` makes identity rows.
function Bramble.fdm_preconditioner(a::Union{BilinearForm, Bramble.GhostBilinearForm};
        dirichlet = nothing)
    K, dirichlet = _fdm_operator(a, dirichlet; precond = true)
    f = _fdm_factorize(K, dirichlet; precond = true)
    return Bramble.FDMPreconditioner{eltype(K), typeof(f)}(f)
end

