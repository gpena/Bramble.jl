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
function mul!(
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
    return _kron_apply!(locality(typeof(y)), y, K, x, α, β)
end

# The product with the locality given rather than read off `y`: a composite operator
# (`kronecker_block.jl`) hands each block a view, whose type says host even on a device.
# It returns what `_kron_fused!` returns, which is `y`, and not its own argument: Enzyme knows
# an argument annotated `Const` is constant, so returning it gave a zero derivative in the
# plain modes, where the call must be refused (gpena/Bramble.jl#1630).
function _kron_apply!(loc, y, K::KroneckerLinearOperator{T}, x, α, β) where {T}
    cs = map(t -> _kron_scalar(T, α * _kron_coeff(T, t.scales)), K.terms)
    return _kron_fused!(loc, y, _kron_ruled(K), x, cs, β)
end

# Where no Enzyme rule takes `_kron_fused!`, a `VectorElement` goes in as its data vector and
# is rebuilt around the result, `===` to `y`. A struct with two or more boxed pointers that
# comes back from a call gets, when it is constant, its own primal as shadow and no error, so
# forward mode returned a wrong nonzero number. Out of line, so that Enzyme sees a product
# with only constant arguments as one constant call: inlined, it refused that product too.
@noinline function _kron_apply!(
        loc, y::VectorElement,
        K::KroneckerLinearOperator{T, <:Any, <:Tuple, <:Union{CpuSerial, CpuPolyester}}, x, α, β
) where {T}
    return VectorElement(_kron_apply!(loc, parent(y), K, x, α, β), y.space)
end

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

# The three-argument form is the `α = true, β = false` case: one code path.
function mul!(
        y::AbstractVector, K::KroneckerLinearOperator, x::AbstractVector; scratch = nothing
)
    return mul!(y, K, x, true, false; scratch = scratch)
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

# No `*` method of its own. `KroneckerLinearOperator <: AbstractMatrix`, so `LinearAlgebra`
# already derives `K * x` from the `mul!` above, and defining the two-argument form here was
# ambiguous against any package that dispatches `*` on its own vector type -- `NamedDims`'
# `*(::AbstractMatrix, ::NamedDimsArray{_, _, 1})` among them, which the extension ambiguity
# gate reports whenever such a package is loaded alongside Bramble.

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
