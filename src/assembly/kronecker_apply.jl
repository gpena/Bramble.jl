# kronecker_apply.jl

# Apply, `mul!`, `getindex`, `show` and sparse conversion for the Kronecker operator.
# The device factors and fused kernels these call are in `kronecker_kernels.jl`; the type
# and its build are in `kronecker.jl`.

# A term's coefficient `α * c_t` in the operator's own float type when both are plain
# floats: `_kron_coeff` is a `Float64`, which would put `Float32` host loops in `Float64`
# and would not compile in a kernel on a device with no double precision. Anything else (a
# `Dual` `Ref` coefficient, say) is kept as it is.
@inline _kron_scalar(::Type{T}, c::AbstractFloat) where {T <: AbstractFloat} = convert(T, c)
@inline _kron_scalar(::Type, c) = c

# Shared by the Kronecker and matrix-free operators; `what` names the operator in the message.
@noinline function _throw_mul_dimmismatch(what::AbstractString, op, x, y)
    throw(
        DimensionMismatch(
        "$what of size $(size(op)) cannot multiply a vector of length " *
        "$(length(x)) into one of length $(length(y))",
    ),
    )
end

# The three-argument method below is the primitive; callers may pass any `AbstractVector`.
#
# `scratch` is accepted and ignored: the fused pass in kronecker_kernels.jl needs no work
# vectors, so a serial host `mul!` allocates nothing with or without it, and callers that
# pass one keep working.
# Under `CpuPolyester` a warm product allocates nothing either: only plain arrays and isbits
# values cross `@batch` (`_kron_host_raw`), so Polyester keeps its argument box on the stack.
#
# Five-argument form, `y = α * K * x + β * y`, with `LinearAlgebra`'s semantics: `β == 0`
# (including `false`) overwrites `y`, so a `NaN` already in `y` does not survive; otherwise
# each line of `y` is scaled by `β` before the terms (each scaled by `α`) accumulate into it.
# Without this method `mul!(y, K, x, α, β)` falls to `LinearAlgebra`'s generic `O(n^2)`
# `getindex` loop. `α`/`β` may be `Int` (`semidiscretize_rhs` passes `-1, 1`).
#
# Inlined, as `_kron_apply!` and `CpuPolyester`'s `_kron_fused!` are, for Enzyme's reverse. When
# `y`, `K` and `x` are all constant, Enzyme copies the outermost out-of-line call that has no
# rule, and fails if that call starts tasks (gpena/Bramble.jl#1634). So every call between the
# user's function and the one with the rule is inlined, for this method and the three-argument
# one, on both Kronecker operators. The annotations matter: a sum of 15 terms is too large for
# the compiler to inline on its own. `K * x` (`kronecker_block.jl`) needs the opposite: its `y`
# is new, so Enzyme does not copy a product it calls out of line, but would copy `*` itself, or
# a function of the user's around it, if the product made that too large to inline.
@inline function mul!(
        y::AbstractVector, K::KroneckerLinearOperator, x::AbstractVector, α::Number,
        β::Number; scratch = nothing
)
    # The line kernels index `y` and `x` from 1 under `@inbounds`.
    # Before the size check (a refined mesh changes the sizes, and staleness is the cause),
    # and before any kernel launches or any `@batch` task starts.
    _kron_check_fresh(K)
    Base.require_one_based_indexing(y, x)
    n = K.n
    (length(x) == n && length(y) == n) || _throw_mul_dimmismatch("KroneckerLinearOperator", K, x, y)
    _kron_apply!(locality(typeof(y)), _mf_data(y), K, x, α, β)
    return _kron_returned(y)
end

# The product with the locality given rather than read off `y`: a composite operator
# (`kronecker_block.jl`) hands each block a view, whose type says host even on a device. It
# returns nothing: each `mul!` returns `y` once, through `_kron_returned`.
@inline function _kron_apply!(loc, y, K::KroneckerLinearOperator{T}, x, α, β) where {T}
    # Out of line for the `x` of `LinearAlgebra`'s `*`, which 15 terms otherwise make too large
    # to inline (`_kron_mul3!`).
    cs = x isa _KronVector || !_kron_small(K) ? _kron_coefs(T, K.terms, α) :
         _kron_coefs_call(T, K.terms, α)
    _kron_fused!(loc, y, _kron_ruled(K), x, cs, β)
    return nothing
end

# The coefficient of each term.
@inline function _kron_coefs(::Type{T}, terms::Tuple, α) where {T}
    return _kron_map_terms(t -> _kron_scalar(T, α * _kron_coeff(T, t.scales)), terms)
end
# `@noinline` here and not where it is called, which LLVM would not honour: it inlines the call,
# and Enzyme then asks for runtime activity.
@noinline _kron_coefs_call(::Type{T}, terms::Tuple, α) where {T} = _kron_coefs(T, terms, α)

# `y`, as a Kronecker `mul!` returns it. Returned directly, a `y` annotated `Const` is a
# constant to Enzyme and its derivative a silent zero, where the plain modes must refuse the
# call (gpena/Bramble.jl#1630). Out of a call that is not inlined, they do refuse it.
#
# Only a mutable object, such as an `Array`, may cross that call. A constant struct passed by
# value comes back as a constant again (a `view` gave the same silent zero) or, with two or
# more boxed pointers, with its own primal as shadow, so that forward mode returned a wrong
# nonzero number. A grid function and a view therefore send their data and are rebuilt around
# it, `===` to `y`; any other wrapper goes through in a `Ref`, which can cost one small
# allocation. The cost is that the plain modes also refuse such a constant `y` when `x` is
# constant too, where the derivative is well defined; runtime activity gives it, except for
# the reverse of a product into a reshaped view of a matrix with `x` captured by a closure,
# whose types Enzyme cannot tell once `mul!` is inlined (`EnzymeNoTypeError`).
@inline _kron_returned(y) = ismutabletype(typeof(y)) ? _kron_result(y) : _kron_result(Ref(y))[]
@inline _kron_returned(y::VectorElement) = VectorElement(_kron_returned(parent(y)), y.space)
@inline _kron_returned(y::SubArray) = @inbounds view(_kron_returned(parent(y)), parentindices(y)...)
@noinline _kron_result(y) = y

# Under `CpuThreaded` and `CpuThreadTeams` the operator reaches `_kron_fused!` behind a
# `Ref`, where the Enzyme rules take it (BrambleEnzymeExt). By value it holds arrays and
# float scales, a mixed argument, and Enzyme 0.13 fails a rule's batch reverse on such an
# argument (`AssertionError: n_shadow_roots == n_primal_roots + 1`). The `Ref` method
# inlines, so a plain call allocates nothing; Enzyme keeps a ruled call out of line, as
# `CpuPolyester`'s `_batch_kron_lines!` relies on.
@inline function _kron_ruled(K::KroneckerLinearOperator{T, D, X, P}) where {T, D, X, P}
    return P <: Union{CpuThreaded, CpuThreadTeams} ? Ref(K) : K
end
@inline function _kron_fused!(
        loc, y, K::Base.RefValue{<:KroneckerLinearOperator}, x, cs::Tuple, β)
    return _kron_fused!(loc, y, K[], x, cs, β)
end

# The types of `x` whose `K * x` is Bramble's own method (`kronecker_block.jl`).
const _KronVector = Union{
    StridedVector, SubArray{<:Any, 1}, Base.ReshapedArray{<:Any, 1}, VectorElement, AbstractRange}

# The three-argument form is the `α = true, β = false` case: one code path.
@inline function mul!(
        y::AbstractVector, K::KroneckerLinearOperator, x::AbstractVector; scratch = nothing
)
    return _kron_mul3!(y, K, x)
end

# `LinearAlgebra`'s `*`, which any other `x` takes, calls the three-argument `mul!`, so there a
# large product stays out of line, as in Bramble's `*`. The price is that the three-argument
# `mul!` itself, given such an `x`, still fails in reverse. A product of one operator is small
# under the threaded policies and is inlined for both.
@inline function _kron_mul3!(y, K, x)
    x isa _KronVector || _kron_small(K) || return @noinline mul!(y, K, x, true, false)
    return mul!(y, K, x, true, false)
end
@inline _kron_small(K) = false
@inline function _kron_small(::KroneckerLinearOperator{T, D, X, P}) where {T, D, X, P}
    return P <: Union{CpuThreaded, CpuThreadTeams}
end

# Only the one-argument method. `AbstractArray` derives `size(A, i)` from it, and defining
# that second method here invalidates every existing caller of the generic one, which the
# invalidation gate (gpena/Bramble.jl#198) rejects.
Base.size(K::KroneckerLinearOperator) = (K.n, K.n)

"""
    getindex(K::KroneckerLinearOperator, i::Int, j::Int) -> Number

The `(i, j)` entry of the assembled matrix `K` stands for, read off the Kronecker
structure directly (`sum` over terms of the coefficient times the product of each factor's
own `(i_d, j_d)` entry) rather than through `mul!` -- `AbstractMatrix`'s minimal interface,
so `K` prints and indexes like the matrix it factors.
"""
function Base.getindex(K::KroneckerLinearOperator{T, D}, i::Int, j::Int) where {T, D}
    _kron_check_fresh(K)
    @boundscheck checkbounds(K, i, j)
    Ic = CartesianIndices(K.dims)[i]
    Jc = CartesianIndices(K.dims)[j]
    total = zero(T)
    for term in K.terms
        c = _kron_coeff(T, term.scales)
        p = one(T)
        for d in 1:D
            p *= _kron_entry(term.factors[d], Ic[d], Jc[d])
        end
        total += c * p
    end
    return total
end

# A stale operator has no entries to show (`getindex` throws): its summary and why.
function Base.show(io::IO, m::MIME"text/plain", K::KroneckerLinearOperator)
    _kron_is_fresh(K) && return invoke(show, Tuple{IO, MIME"text/plain", AbstractMatrix}, io, m, K)
    return _kron_show_stale(io, K)
end

function _kron_show_stale(io::IO, K)
    summary(io, K)
    print(io,
        ":\n  stale: its mesh was mutated in place (set_points!, change_points!, or " *
        "iterative_refinement!) after it was built; no entries to show.")
    return nothing
end

"""
    issymmetric(K::KroneckerLinearOperator) -> Bool

`true` when every factor of every term is exactly symmetric (checked once, when
`_kron_term` built the term), so every term and their sum are symmetric. `false` otherwise,
even in the rare case where non-symmetric terms happen to sum to a symmetric matrix: the
check reads the factors, never the materialised matrix.
"""
issymmetric(K::KroneckerLinearOperator) = all(t -> t.symmetric, K.terms)

_kron_as_sparse(F::SparseMatrixCSC) = F
_kron_as_sparse(F::Diagonal) = sparse(F)
_kron_as_sparse(F::AbstractMatrix) = sparse(F)
_kron_as_sparse(::Union{_KronDeviceDiagonal, _KronDeviceSparse}) = _throw_kron_device_entry()

"""
    SparseMatrixCSC(K::KroneckerLinearOperator) -> SparseMatrixCSC

Materialise `K` as an explicit sparse matrix: the sum, over its terms, of the coefficient
times the Kronecker product of its `D` one-dimensional factors, last axis leftmost
(`A_2D = H_y ⊗ A_x + A_y ⊗ H_x`, matching gpena/Bramble.jl#162's own formula). For testing
and inspection only -- this is exactly the `D`-dimensional matrix [`kronecker_operator`](@ref)
is built to avoid forming.

The matrix keeps the explicit zeros its factors store. It lacks only those `assemble(a)`'s
stencil holds outside the factors (a pure `inner_Γ` form, on the interior points of the
face rows' diagonal), so the two agree entry for entry but their `nnz` can differ there.

Built as a single `sparse(I, J, V, n, n)` call over every term's `findnz` triplets (`V`
pre-scaled by that term's coefficient) rather than summing each term's Kronecker product
into an accumulator one term at a time, which reallocates the whole `n x n` matrix per term.
"""
function SparseArrays.SparseMatrixCSC(K::KroneckerLinearOperator{T}) where {T}
    _kron_check_fresh(K)
    I = Int[]
    J = Int[]
    V = T[]
    _kron_append!(I, J, V, K.terms) do term
        c = _kron_coeff(T, term.scales)
        Aterm = foldl(kron, reverse(map(_kron_as_sparse, term.factors)))
        i, j, v = SparseArrays.findnz(Aterm::SparseMatrixCSC)
        (i, j, c .* v)
    end
    return sparse(I, J, V, K.n, K.n)
end

# Appends `f(x)`'s `(i, j, v)` triplet to `I`, `J`, `V` for each `x` in the tuple `xs`, one
# call per entry with a literal index. A `for` over a heterogeneous tuple has a `Union`
# element, a tuple `map` turns untyped from 32 entries and a recursion on the tail widens
# its argument there; each stops Enzyme's reverse pass (#1509). Above 8 entries the tuple
# splits in two halves, each appended by an out-of-line call, so no body holds more than 8
# calls: with 33 terms in one body Enzyme's reverse pass compiled for about 12 minutes and
# then failed (#1529). The triplets keep their order, so `sparse` sums them as before.
@generated function _kron_append!(f::F, I, J, V, xs::Tuple) where {F}
    n = fieldcount(xs)
    if n <= 8
        calls = [:(_kron_append_one!(f, I, J, V, xs[$k])) for k in 1:n]
        return quote
            $(calls...)
            return nothing
        end
    end
    h = n ÷ 2
    a = Expr(:tuple, [:(xs[$k]) for k in 1:h]...)
    b = Expr(:tuple, [:(xs[$k]) for k in (h + 1):n]...)
    return quote
        _kron_append_half!(f, I, J, V, $a)
        _kron_append_half!(f, I, J, V, $b)
        return nothing
    end
end

@noinline _kron_append_half!(f::F, I, J, V, xs) where {F} = _kron_append!(f, I, J, V, xs)

# Out of line: each term's body compiles as a function of its own.
@noinline function _kron_append_one!(f::F, I, J, V, x) where {F}
    i, j, v = f(x)
    append!(I, i)
    append!(J, j)
    append!(V, v)
    return nothing
end
