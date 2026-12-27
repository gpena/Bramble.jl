# kronecker_block.jl
#
# `KroneckerBlockOperator`: the Kronecker operator of a bilinear form over a composite space
# whose leaves all share one mesh (gpena/Bramble.jl#427). The form splits into its
# (test leaf, trial leaf) blocks exactly as assembly splits it (`block_of`,
# `block_extract.jl`); each nonzero block is a scalar form on the shared mesh, so it gets
# its own `KroneckerLinearOperator`, and the block operator applies each one to the slices
# of `x` and `y` its leaves own.
#
# One operator with the leaf index as one more tensor axis was rejected: leaves may differ
# in their number of points per axis (staggered spaces), so the leaf index is not a tensor
# axis. Leaves on different meshes are refused, as a scalar form's two spaces on different
# meshes are: the factors are built on one mesh's axes.

const _KronBlockSpace = Union{ScalarGridSpace, CompositeGridSpace}

# --- Splitting the form into blocks -------------------------------------------------- #

"""
    _kron_unindex(op::LazyOp) -> LazyOp

`op` with every `IndexedTrialFunction`/`IndexedTestFunction` replaced by the plain
`TrialFunction`/`TestFunction`: within its block a term is a scalar form on the block's
leaves, which `_kron_project` reads. A node `_kron_project` has no projection for is kept as
it is (its indexed leaves too), so the walk still refuses it.
"""
_kron_unindex(::IndexedTrialFunction{D}) where {D} = TrialFunction{D}()
_kron_unindex(::IndexedTestFunction{D}) where {D} = TestFunction{D}()
function _kron_unindex(op::Union{OperatorAdd{D}, BilinearProduct{D}}) where {D}
    l = _kron_unindex(op.left_op)
    r = _kron_unindex(op.right_op)
    return _kron_rebuild(op, l, r)
end
# A one-operand node the walk projects is rebuilt with `_kron_rewrap`
# (`kronecker_projection.jl`); any other node is kept as it is.
_kron_unindex(op::LazyOp) = op
function _kron_unindex(op::Union{RegionRestriction, _KronWrapped})
    x = _kron_unindex(op.inner_op)
    x === op.inner_op && return op
    return _kron_rewrap(op, x)
end

_kron_rebuild(::OperatorAdd{D}, l, r) where {D} = OperatorAdd{D, typeof(l), typeof(r)}(l, r)
function _kron_rebuild(op::BilinearProduct{D, I}, l, r) where {D, I}
    return BilinearProduct{D, I}(op.inner, l, r)
end

"""
    _kron_block_leaves(a, trial_leaves, test_leaves) -> (ids, leaves)

One `(scales, term)` leaf in `leaves` per addend of `a`'s resolved AST and block it belongs
to (`block_of`), and that block's `(test, trial)` in `ids`, at the same index: a term naming
neither component once per diagonal block. `term` is unindexed (`_kron_unindex`) and `scales`
its constant coefficients (`_kron_leaves`).

The indices have a vector of their own, `Vector{Tuple{Int, Int}}`: read from a leaf of a type
known only at run time, they made Enzyme's reverse compile `getindex` on a mixed tuple at a
run-time index (#1599).

The leaves are walked by literal index (`_kron_fold`; no type is widened, so it passes
`Nothing` on). A `for` over leaves of unlike types holds a `Union`, which Enzyme's reverse can
refuse: a `Ref` scale beside a number (#1653), or a scaled term beside an unscaled one when
both read a grid function of the parameters (#1654).
"""
function _kron_block_leaves(a::BilinearForm, trial_leaves::Tuple, test_leaves::Tuple)
    nt, ns = length(trial_leaves), length(test_leaves)
    ids = Tuple{Int, Int}[]
    leaves = Any[]
    _kron_fold(Nothing, _kron_leaves(resolve_form_ast(a), ())) do S, leaf
        _kron_block_leaf!(ids, leaves, leaf, nt, ns)
        S
    end
    return ids, leaves
end

# One addend of `_kron_block_leaves`, a function of its own so that `leaf` is concrete here.
function _kron_block_leaf!(ids::Vector{Tuple{Int, Int}}, leaves::Vector{Any}, leaf, nt::Int, ns::Int)
    scales, term = leaf
    u = (scales, _kron_unindex(term))
    bc = block_of(term, nt, ns)
    if bc === nothing
        for c in 1:min(nt, ns)
            push!(ids, (c, c))
            push!(leaves, u)
        end
    else
        tc, sc = bc
        push!(ids, (sc, tc))
        push!(leaves, u)
    end
    return nothing
end

# The mesh every leaf of both spaces lives on, or `nothing` when two differ.
function _kron_shared_mesh(trial_leaves::Tuple, test_leaves::Tuple)
    Ω = mesh(first(first(trial_leaves)))
    return all(l -> mesh(first(l)) === Ω, (trial_leaves..., test_leaves...)) ? Ω : nothing
end

function _kron_separable(Wu::_KronBlockSpace, Wv::_KronBlockSpace, a::BilinearForm)
    tl, sl = leaf_spaces_offsets(Wu), leaf_spaces_offsets(Wv)
    Ω = _kron_shared_mesh(tl, sl)
    Ω === nothing && return false
    _kron_check_spaces(a)
    Ωₕ = _host_mirror_mesh(Ω)
    _, leaves = _kron_block_leaves(a, tl, sl)
    return all(l -> _kron_project(l[2], Ωₕ) !== nothing, leaves)
end

# --- The operator -------------------------------------------------------------------- #

# One nonzero block: its operator, the rows (test leaf) and columns (trial leaf) it owns,
# and whether it is the first block on its rows, the one that applies `β` to them.
struct _KronBlock{K <: KroneckerLinearOperator}
    op::K
    rows::UnitRange{Int}
    cols::UnitRange{Int}
    first::Bool
end

"""
    KroneckerBlockOperator{T, B <: Tuple, R <: Tuple} <: AbstractMatrix{T}

The [`kronecker_operator`](@ref) of a bilinear form over a composite space whose leaves
share one mesh, not exported: one [`KroneckerLinearOperator`](@ref) per nonzero
(test leaf, trial leaf) block, each applied to the slice of `x` its trial leaf owns and
accumulated into the slice of `y` its test leaf owns. Rows of a test leaf no block reaches
(`idle`) are zero.

Supports `size`, `eltype`, `getindex`, three- and five-argument `mul!`, `Base.:*`,
`LinearAlgebra.issymmetric` and `SparseMatrixCSC(K)`, like `KroneckerLinearOperator`. Each
block applies under the execution policy of the form's backend, and the blocks run in a
fixed order, so the product is the same bit for bit under every host policy and a warm one
allocates nothing. `issymmetric` is `true` when every diagonal block is symmetric and every
other block is, term by term and factor by factor, the transpose of its mirror block.
Every block checks its mesh, so after an in-place mesh mutation the operator throws as a
stale `KroneckerLinearOperator` does.
"""
struct KroneckerBlockOperator{T, B <: Tuple, R <: Tuple} <: AbstractMatrix{T}
    blocks::B
    idle::R
    nrows::Int
    ncols::Int
end

@noinline function _throw_kron_block_meshes(trial_leaves::Tuple, test_leaves::Tuple)
    Ω = mesh(first(first(trial_leaves)))
    k = findfirst(l -> mesh(first(l)) !== Ω, trial_leaves)
    side, c = k === nothing ? ("test", findfirst(l -> mesh(first(l)) !== Ω, test_leaves)) :
              ("trial", k)
    throw(
        ArgumentError(
        "kronecker_operator: $side component $c lives on another mesh than trial " *
        "component 1; the Kronecker factors of a composite form are built on the one mesh " *
        "every leaf shares.",
    ),
    )
end

# One block of `_kron_operator`, pushed to `blocks`. Out of line, so that `K` is concrete where
# the struct is built: under `--code-coverage` the constructor was otherwise compiled for a
# `K` typed only at run time, which Enzyme's batch reverse cannot build (#1599).
@noinline function _kron_push_block!(blocks::Vector{Any}, K::KroneckerLinearOperator,
        rows::UnitRange{Int}, cols::UnitRange{Int}, first_on_rows::Bool)
    push!(blocks, _KronBlock(K, rows, cols, first_on_rows))
    return nothing
end

# Enzyme's batch reverse cannot build a struct whose type is known only at run time (#1599).
# So `keys` comes from typed indices (`_kron_block_leaves`), which types the closure over it,
# and the blocks gather in an `Any[]`, as `_kron_build`'s terms do: `push!` into a
# `_KronBlock[]` converts, and the batch shadow of a block with float scales is a `RefValue`.
function _kron_operator(Wu::_KronBlockSpace, Wv::_KronBlockSpace, a::BilinearForm)
    tl, sl = leaf_spaces_offsets(Wu), leaf_spaces_offsets(Wv)
    Ω = _kron_shared_mesh(tl, sl)
    Ω === nothing && _throw_kron_block_meshes(tl, sl)
    _kron_check_spaces(a)
    cache = _kron_cache(Ω)
    be = backend(Wu)
    ids, leaves = _kron_block_leaves(a, tl, sl)
    # Row by row (test leaf), then column by column (trial leaf).
    keys = sort!(unique(ids))
    reads_coef = false
    blocks = Any[]
    rowsets = UnitRange{Int}[]
    T = eltype(cache.mass[1])
    for (sc, tc) in keys
        group = leaves[findall(==((sc, tc)), ids)]
        Wt, co = tl[tc]
        Ws, ro = sl[sc]
        # Always scalar: a form over composite ghost spaces is refused before this method.
        K, r = _kron_build(cache, be, ndofs(Ws::ScalarGridSpace, Tuple), group,
            " (block trial component $tc, test component $sc)")
        reads_coef |= r
        rows = (ro .+ (1:ndofs(Ws)))::UnitRange{Int}
        first_on_rows = !(rows in rowsets)
        _kron_push_block!(blocks, K, rows, (co .+ (1:ndofs(Wt)))::UnitRange{Int}, first_on_rows)
        push!(rowsets, rows)
        T = promote_type(T, eltype(K))
    end
    idle = Tuple(o .+ (1:ndofs(W)) for (c, (W, o)) in enumerate(sl) if all(k -> k[1] != c, keys))
    bs = Tuple(blocks)
    K = KroneckerBlockOperator{T, typeof(bs), typeof(idle)}(bs, idle, ndofs(Wv), ndofs(Wu))
    return K, reads_coef
end

Base.size(K::KroneckerBlockOperator) = (K.nrows, K.ncols)

# --- The product --------------------------------------------------------------------- #

@inline _kron_blocks_apply!(loc, y, ::Tuple{}, x, α, β) = nothing
@inline function _kron_blocks_apply!(loc, y, bs::Tuple, x, α, β)
    b = bs[1]
    _kron_apply!(loc, view(y, b.rows), b.op, _kron_block_x(x, b.cols), α, b.first ? β : one(β))
    return _kron_blocks_apply!(loc, y, Base.tail(bs), x, α, β)
end
# A `view` of a range is a new range. Of a floating-point one, Enzyme's plain modes then refused
# a product with every argument constant.
@inline _kron_block_x(x, r) = view(x, r)
@inline _kron_block_x(x::AbstractRange, r) = SubArray(x, (r,))

# `y = α * K * x + β * y` with `LinearAlgebra`'s semantics. Rows no block reaches are scaled
# by `β` here; the first block on a test leaf's rows applies `β` to them and every later one
# accumulates. The locality is `y`'s, passed down because each block sees a view
# (`_kron_apply!`). Inlined, and returning through `_kron_returned`, for Enzyme, as the
# single operator's `mul!` is (`kronecker_apply.jl`).
@inline function mul!(
        y::AbstractVector, K::KroneckerBlockOperator, x::AbstractVector, α::Number, β::Number
)
    # Every block, before the size check (a refined mesh changes the sizes) and before any
    # block writes: a stale one must leave `y` untouched.
    _kron_check_fresh(K)
    # Each block views `y` and `x` from 1.
    Base.require_one_based_indexing(y, x)
    (length(x) == K.ncols && length(y) == K.nrows) || _throw_mul_dimmismatch("KroneckerBlockOperator", K, x, y)
    # A view of a grid function is no strided array, so `Polyester.@batch` would box it.
    yd = _mf_data(y)
    for r in K.idle
        _scale_only!(view(yd, r), β)
    end
    _kron_blocks_apply!(locality(typeof(y)), yd, K.blocks, x, α, β)
    return _kron_returned(y)
end

# `LinearAlgebra`'s own three-argument method is not inlined.
@inline function mul!(y::AbstractVector, K::KroneckerBlockOperator, x::AbstractVector)
    return _kron_mul3!(y, K, x)
end

# `K * x` for both Kronecker operators, as `LinearAlgebra` writes it, but with the product out of
# line, for Enzyme (the five-argument `mul!`, `kronecker_apply.jl`). Not for every
# `AbstractVector`: that would be ambiguous with a package that defines `*` on its own vector
# type, such as `NamedDims`' `*(::AbstractMatrix, ::NamedDimsArray{_, _, 1})`, which the
# extension ambiguity gate reports.
@inline function Base.:*(
        K::Union{KroneckerLinearOperator{T}, KroneckerBlockOperator{T}}, x::_KronVector) where {T}
    y = similar(x, Base.promote_op(*, T, eltype(x)), axes(K, 1))
    # Before `mul!` looks for a stale operator, as `LinearAlgebra` does.
    length(x) == size(K, 2) || _throw_mul_dimmismatch("A Kronecker operator", K, x, y)
    return @noinline mul!(y, K, x, true, false)
end

# Whether every block's factors still describe the mesh (`kronecker.jl`).
@inline _kron_is_fresh(K::KroneckerBlockOperator) = all(b -> _kron_is_fresh(b.op), K.blocks)

function Base.show(io::IO, m::MIME"text/plain", K::KroneckerBlockOperator)
    _kron_is_fresh(K) && return invoke(show, Tuple{IO, MIME"text/plain", AbstractMatrix}, io, m, K)
    return _kron_show_stale(io, K)
end

# --- Inspection ---------------------------------------------------------------------- #

function Base.getindex(K::KroneckerBlockOperator{T}, i::Int, j::Int) where {T}
    _kron_check_fresh(K)
    @boundscheck checkbounds(K, i, j)
    total = zero(T)
    for b in K.blocks
        (i in b.rows && j in b.cols) || continue
        total += b.op[i - first(b.rows) + 1, j - first(b.cols) + 1]
    end
    return total
end

function SparseArrays.SparseMatrixCSC(K::KroneckerBlockOperator{T}) where {T}
    _kron_check_fresh(K)
    I = Int[]
    J = Int[]
    V = T[]
    _kron_append!(I, J, V, K.blocks) do b
        i, j, v = SparseArrays.findnz(SparseMatrixCSC(b.op)::SparseMatrixCSC)
        (i .+ (first(b.rows) - 1), j .+ (first(b.cols) - 1), v)
    end
    return sparse(I, J, V, K.nrows, K.ncols)
end

# Whether `F` is `transpose(G)`, for two host factors; a device factor answers `false`.
_kron_is_transpose(F::AbstractMatrix, G::AbstractMatrix) = F == transpose(G)
_kron_is_transpose(::Any, ::Any) = false

# Whether two terms' coefficients are equal now and stay so: the same scales (a `Ref` the
# same object), or constant numbers with the same product (`1.0 * a` against `a`).
function _kron_same_scales(s::Tuple, t::Tuple)
    s == t && return true
    return all(c -> c isa Number, (s..., t...)) && _kron_coeff(s) == _kron_coeff(t)
end

# Whether `K` is `transpose(L)` term by term: the same coefficients, factor by factor
# transposed. A sum of terms that happens to match in another order answers `false`.
function _kron_transposes(K::KroneckerLinearOperator, L::KroneckerLinearOperator)
    length(K.terms) == length(L.terms) || return false
    return all(map(K.terms, L.terms) do s, t
        _kron_same_scales(s.scales, t.scales) && all(map(_kron_is_transpose, s.factors, t.factors))
    end)
end

function issymmetric(K::KroneckerBlockOperator)
    K.nrows == K.ncols || return false
    # `all(map(...))`, not `all(f, ...)`: over a tuple of unlike blocks `all(f, ...)` infers
    # `Union{Missing, Bool}` (three-valued logic), a `map` of `Bool`s infers `Bool`.
    return all(map(K.blocks) do b
        b.rows == b.cols && return issymmetric(b.op)
        return any(map(c -> c.rows == b.cols && c.cols == b.rows && _kron_transposes(b.op, c.op),
            K.blocks))
    end)
end
