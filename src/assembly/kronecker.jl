# kronecker.jl
#
# `is_separable` and `KroneckerLinearOperator`: a matrix-free operator for a `BilinearForm`
# whose assembled matrix is an exact sum of Kronecker products of one-dimensional factors
# (gpena/Bramble.jl#162), so a 200^3 problem stores `3 * 200` numbers per factor instead of
# an `8_000_000^2`-entry sparse matrix.
#
# What factors: a term is separable when the walk in `kronecker_projection.jl`
# (`_kron_project`) projects every node of it onto each axis of the mesh. That covers the
# difference, average, jump and shift nodes along any axis and chains of them, so mixed
# derivatives and advection; an `:interior` restriction; `innerₕ`, `inner₊` and `inner_Γ`
# weights (one Kronecker term per face for the last); grid-function coefficients varying
# along one axis; and plain numbers and `Ref`s inside a side. Each factor is the 1D form
# assembled on that axis's own submesh, so a factor need be neither symmetric nor diagonal,
# and a term may have several non-diagonal factors. A scalar coefficient (literal or `Ref`)
# wrapping a term factors out of the whole Kronecker product, so it is stripped and carried
# separately (`_kron_leaves`) and a `Ref` stays live; a `Ref` inside a side is carried the
# same way (`_kron_live`). `kronecker_block.jl` extends this to composite spaces whose
# leaves share one mesh.
#
# What does not factor is a grid-function coefficient varying along several axes or living
# on another mesh, a region other than `:interior` (Dirichlet rows included; `fdm_solve`'s
# `dirichlet` keyword handles those, not this operator), an `InterpolationNode`, a 1D mesh
# (nothing to factor), a trial and test space on different meshes, and the star and
# cross-weighted differences. Anything the walk has no method for is refused rather than
# approximated. A false negative only forgoes the fast path, while a false positive would
# build an operator that silently computes the wrong matrix-vector product.
#
# Dirichlet rows are out of scope for this operator: it has no boundary constraint of its
# own. The `Kronecker.jl` extension adds homogeneous Dirichlet conditions on the whole
# boundary to `fdm_solve`, through its `dirichlet = :boundary` keyword.
#
# A form on ghost spaces factors through its spaces' closures (`ghost_kronecker.jl`): each
# axis's padded factor reduced by the 1D closures of that axis.
#
# This file holds the operator's build and inspection: the type, the term walk and the
# factor construction. The device factors and the fused kernels are in
# `kronecker_kernels.jl`; `mul!`, `getindex`, `show` and the sparse conversion are in
# `kronecker_apply.jl`.

# --- Flattening a sum into (coefficient, term) pairs -------------------------------- #

"""
    _kron_leaves(op, scales::Tuple) -> Tuple

Flatten `op`'s top-level `OperatorAdd` sum into `(scales, term)` pairs, one per addend,
pushing every scalar factor found along the way -- a literal number or a `Ref` -- into
`scales` instead of leaving it wrapped around the sum. `simplify_ast` (`simplifier.jl`)
already lifts a term's own scalar all the way out (`⟨c * u, v⟩ -> c * ⟨u, v⟩`) and factors a
shared one out of a sum (`c*A + c*B -> c*(A+B)`), so a coefficient can sit above several
addends at once; this walk is what puts it back beside each one without rebuilding the AST.

`_kron_project` factors `term` alone; [`kronecker_operator`](@ref) multiplies by `scales`
(via `_kron_coeff`) at `mul!` time, the same way a live `Ref` coefficient stays live
through `assemble!`. The scalar and ghost builds pass the pairs through
`_kron_unify_scales` first, so a term may store a number scale as a `Ref`, or as a number
of a wider type, rather than as the user wrote it.
"""
@inline _kron_leaves(op::OperatorAdd, scales::Tuple) = (
    _kron_leaves(op.left_op, scales)..., _kron_leaves(op.right_op, scales)...
)
@inline _kron_leaves(op::OperatorScale, scales::Tuple) = _kron_leaves(op.inner_op, (scales..., op.scalar))
@inline _kron_leaves(op::LazyOp, scales::Tuple) = ((scales, op),)

# --- Uniform scale types across the leaves ------------------------------------------ #

# One scale `c` as `_kron_unify_scales` stores it: a user `Ref` as the same object, so a
# later `r[] = x` still reaches `mul!`, and a number as a `Ref{V}` or a plain `V`.
_kron_live_scale(::Type, c::Base.RefValue) = c
_kron_live_scale(::Type{V}, c) where {V} = Ref{V}(c)
_kron_live_scales(::Type{V}, s::Tuple) where {V} = map(c -> _kron_live_scale(V, c), s)
_kron_number_scales(::Type{V}, s::Tuple) where {V} = map(c -> convert(V, c), s)

# Pushes to `out` the `Ref` type of every `OperatorScale{D, <:Base.RefValue}` inside the
# type `T`, a term's: the scales `_kron_live` takes out of the sides. Runs in a generator.
function _kron_type_refs!(out::Vector{Any}, @nospecialize(T))
    T isa DataType || return out
    if T <: OperatorScale && T.parameters[2] isa Type && T.parameters[2] <: Base.RefValue
        push!(out, T.parameters[2])
    end
    for P in T.parameters
        P isa Type && _kron_type_refs!(out, P)
    end
    return out
end

"""
    _kron_unify_scales(T, leaves::Tuple) -> Tuple

`leaves`, the `(scales, term)` pairs from `_kron_leaves`, with one scale type across all of
them, so the build's loop over the tuple never finds a `Float64` scale at the offset where
another leaf holds a `Ref` or an `Int`. Enzyme's reverse throws
`IllegalTypeAnalysisException` on such a loop (#1529). `T` is the mesh's element type, the
build's starting `T`.

The scales tuples get one length too: a leaf with fewer scales than the longest is padded
with `one(V)`, so a term with no coefficient, `()`, beside `(p[1],)` becomes `(1.0,)`. The
reverse broke on that pair as well (#1593). A padded `1` changes no value: `_kron_coeff`
multiplies it in.

A `Ref` inside a side of a term, `innerₕ(u + Ref(a) * D₋ₓ(u), v)`, is a scale too: the
build takes it out of the term (`_kron_live`) and puts it beside the leaf's own scales, so
the generator collects such `Ref`s from each term's type (`_kron_type_refs!`) and counts
them with the leaf scales.

`V` is the `promote_type` of `T`, every number scale type and every `Ref` element type, a
plain float number counting as `T`: the build narrows such a scale to `T` anyway
(`_kron_in`), so a `Float64` beside a `Dual{Float32}` on a Float32 mesh keeps the operator
`Dual{Float32}`. `T` itself takes part so that `V` loses nothing the build kept: an `Int`
beside a `Ref{Float32}` on a Float64 mesh is not rounded to Float32, and a negative `Int`
beside a `UInt` is not converted to an unsigned type.

  - With a `Ref` among the scales or inside a term, each number becomes a `Ref{V}` and
    each user `Ref` stays the same object, so it is still read at every `mul!`. A padded
    scale is a `Ref{V}` too.
  - With no `Ref` and number scales of more than one type, or leaves of different scale
    counts, each scale becomes a plain `V`, a padded one included.
  - Otherwise, when no leaf has a scale, or when `V` is not concrete, `leaves` comes back
    as it is.

The generator only picks the shape. `promote_type` runs in the emitted body, in the
caller's world, so promotion rules from packages loaded after Bramble (ForwardDiff's
`Dual`) apply; inference folds it to a constant.
"""
@generated function _kron_unify_scales(::Type{T}, leaves::Tuple) where {T}
    Ss = Any[S for L in fieldtypes(leaves) for S in fieldtypes(fieldtype(L, 1))]
    isempty(Ss) && return :leaves
    inner = Any[]
    foreach(L -> _kron_type_refs!(inner, fieldtype(L, 2)), fieldtypes(leaves))
    anyref = any(S -> S <: Base.RefValue, Ss) || !isempty(inner)
    ns = Int[fieldcount(fieldtype(L, 1)) for L in fieldtypes(leaves)]
    m = maximum(ns)
    !anyref && all(==(Ss[1]), Ss) && all(==(m), ns) && return :leaves
    # `T` for a plain float, a `Ref`'s element type (its parameter), any other type as is.
    Vs = Any[S <: Base.RefValue ? S.parameters[1] : S <: AbstractFloat ? :T : S for S in Ss]
    append!(Vs, Any[S.parameters[1] for S in inner])
    f = anyref ? :_kron_live_scales : :_kron_number_scales
    pad = anyref ? :(Ref{V}(one(V))) : :(one(V))
    ex = [:(((($f(V, leaves[$k][1]))..., $(fill(pad, m - ns[k])...)), leaves[$k][2]))
          for k in 1:fieldcount(leaves)]
    return quote
        V = promote_type(T, $(Vs...))
        isconcretetype(V) || return leaves
        return tuple($(ex...))
    end
end

@inline _kron_coeff_factor(c::Number) = c
@inline _kron_coeff_factor(c::Base.RefValue{<:Number}) = c[]

# The product of a term's scale factors, as given: `true` for an empty `scales` tuple, and
# no `1.0` start, so a `Dual{Float32}` or `ComplexF32` scale keeps its Float32 base. Block
# operators compare it, and the Kronecker.jl extension converts it with `T(...)` where it
# needs a plain `T`; a coefficient read in `T` comes from `_kron_coeff(T, scales)` below.
@inline _kron_coeff(::Tuple{}) = true
@inline _kron_coeff(scales::Tuple) = prod(_kron_coeff_factor, scales)

# A term's coefficient in the operator's element type `T`'s base: each plain float factor
# is converted to `T` first, so a Float64 scale neither widens a Float32 `T` nor a
# `Dual{Float32}` one, while a Dual or complex factor keeps its own type (and widens `T`
# when `_kron_build` promotes with it). The build, `mul!`, `getindex` and
# `SparseMatrixCSC` all read a coefficient through this.
@inline _kron_in(::Type{T}, c::AbstractFloat) where {T} = convert(T, c)
@inline _kron_in(::Type, c) = c
@inline function _kron_coeff(::Type{T}, scales::Tuple) where {T}
    return _kron_scalar(T, prod(c -> _kron_in(T, _kron_coeff_factor(c)), scales; init = one(T)))
end

# --- Term classification ------------------------------------------------------------- #

# Whether a projected term reads a grid function's values, which `_kron_project` copies into
# the factors once: a later edit to that grid function is not seen. A constant (`Number`)
# coefficient is not one.
_kron_reads_coef(::LazyOp) = false
_kron_reads_coef(op::UnaryWrapper) = _kron_reads_coef(op.inner_op)
_kron_reads_coef(op::BilinearProduct) = _kron_reads_coef(op.left_op) || _kron_reads_coef(op.right_op)
_kron_reads_coef(op::OperatorAdd) = _kron_reads_coef(op.left_op) || _kron_reads_coef(op.right_op)
function _kron_reads_coef(op::GridFunctionScale)
    return !(op.grid_function isa Number) || _kron_reads_coef(op.inner_op)
end

# The node of one side of a product that `_kron_split` has no projection for, by name: the
# innermost node whose own operand still splits.
function _kron_refused_split(op::OperatorAdd)
    _kron_split(op.left_op) === nothing && return _kron_refused_split(op.left_op)
    return _kron_refused_split(op.right_op)
end
function _kron_refused_split(op::UnaryWrapper)
    _kron_split(op.inner_op) === nothing && return _kron_refused_split(op.inner_op)
    op isa RegionRestriction && return "RegionRestriction($(repr(op.region)))"
    return string(nameof(typeof(op)))
end
_kron_refused_split(op::LazyOp) = string(nameof(typeof(op)))

"""
    _kron_refused_node(term, Ωₕ) -> String

What in `term`, a leaf `_kron_project(term, Ωₕ)` answers `nothing` for, has no per-axis
projection, for the error `kronecker_operator` throws.
"""
_kron_refused_node(term::LazyOp, ::Any) = "the node $(nameof(typeof(term)))"
function _kron_refused_node(term::BilinearProduct{D, I}, Ωₕ) where {D, I}
    _kron_inners(term.inner, Ωₕ) === nothing &&
        return "the inner-product weight $(nameof(I))"
    for side in (term.left_op, term.right_op)
        chains = _kron_split(side)
        chains === nothing && return "the node $(_kron_refused_split(side))"
        _kron_coefs(chains, Ωₕ) === nothing &&
            return "the node GridFunctionScale (a coefficient varying along more than one " *
                   "axis, or on another mesh)"
    end
    return "the node RegionRestriction(:interior) (the mesh's :interior marker is not the " *
           "product of its axes' own)"
end

"""
    is_separable(a::BilinearForm) -> Bool

Whether `a`'s resolved AST is a sum of terms each expressible as a sum of Kronecker products
of one-dimensional factors over a `MeshnD`: every addend, its constant (literal or `Ref`)
scalar coefficients stripped, has a projection onto the mesh's axes (`_kron_project`).

`a`'s trial and test space must both be a [`ScalarGridSpace`](@ref) sharing one mesh, at
least two-dimensional (a 1D mesh has nothing to factor), or composite spaces whose leaves
all live on one such mesh; every (test leaf, trial leaf) block of `a` must then be
separable in this sense.

What factors:

  - the difference, average, jump and shift families along any axis, and chains of them
    (`D₋ₓ(D₋ᵧ(u))`), so mixed derivatives and advection terms, whose factors need not be
    symmetric;
  - `innerₕ`, `inner₊` and `inner_Γ` weights, the last as one term per face;
  - a restriction to `:interior`, provided the mesh's `:interior` marker is the geometric
    one (the product of its axes' own interiors);
  - a grid-function coefficient that varies along one axis only;
  - a scalar or `Ref` coefficient around a term or inside a side, so the simplifier merging
    `innerₕ(u, v) + a * innerₕ(D₋ₓ(u), v)` into `innerₕ(u + a * D₋ₓ(u), v)` changes nothing,
    and a `Ref` is read at every product.

What does not, and answers `false`:

  - a grid-function coefficient varying along several axes, or living on another mesh;
  - a region restriction other than `:interior`, including Dirichlet rows;
  - an interpolation, a 1D mesh, trial and test spaces on different meshes, composite
    leaves on different meshes;
  - the star and cross-weighted differences, and any node without a projection.

A false negative only forgoes the Kronecker fast path, so this never claims separability it
cannot back up with factors.

Stale spaces throw. If `a`'s spaces were built before an in-place mutation of their mesh,
`is_separable`, [`kronecker_operator`](@ref) and `fdm_solve(a, F)` throw the space's
stale-weights `ArgumentError`, exactly as `assemble(a)` does, rather than answer.

# Examples

```julia
Ωₕ = mesh(domain(interval(0.0, 1.0) × interval(0.0, 1.0)), (9, 7), (false, false))
Wₕ = gridspace(Ωₕ)
is_separable(form(Wₕ, Wₕ, (u, v) -> innerₕ(u, v) + inner₊(∇ₕ(u), ∇ₕ(v))))  # true

gₕ = Rₕ(Wₕ, x -> 1 + x[1])
is_separable(form(Wₕ, Wₕ, (u, v) -> innerₕ(gₕ * u, v)))  # true: varies along one axis

fₕ = Rₕ(Wₕ, x -> 1 + x[1] * x[2])
is_separable(form(Wₕ, Wₕ, (u, v) -> innerₕ(fₕ * u, v)))  # false: varies along both axes
```

See also: [`kronecker_operator`](@ref), [`KroneckerLinearOperator`](@ref).
"""
function is_separable(a::BilinearForm{D}) where {D}
    D == 1 && return false
    return _kron_separable(trial_space(a), test_space(a), a)
end

# By the trial and test space: two scalar spaces here, composite ones (one block per leaf
# pair) in `kronecker_block.jl`, anything else is not separable.
_kron_separable(::Any, ::Any, ::BilinearForm) = false
function _kron_separable(Wu::ScalarGridSpace, Wv::ScalarGridSpace, a::BilinearForm)
    mesh(Wu) === mesh(Wv) || return false
    _kron_check_spaces(a)
    Ωₕ = _host_mirror_mesh(mesh(Wu))
    return all(l -> _kron_project(l[2], Ωₕ) !== nothing, _kron_leaves(resolve_form_ast(a), ()))
end

# --- KroneckerTerm: one addend's per-axis factors ------------------------------------ #

"""
    KroneckerTerm{S <: Tuple, F <: Tuple, L, R}

One separable addend's one-dimensional factor matrices, one per axis, and the scalar
coefficients multiplying it (a user `Ref` kept as is, a number possibly made a `Ref` or
widened by `_kron_unify_scales`): [`KroneckerLinearOperator`](@ref)'s
building block, not exported. Build one with `_kron_term`, never directly. `factors[d]` is
the axis-`d` factor (a `Diagonal`, or any other matrix), in the order the caller gave them;
its dimension is `length(factors)`. `scales` is read at
`mul!` time through `_kron_coeff` so a `Ref` coefficient stays live, matching a
`BilinearForm`'s own contract. The host `mul!` reads only `rows` and `line`: `rows[d]` is
`factors[d]` itself when it is a `Diagonal` or a symmetric `SparseMatrixCSC`, and otherwise
a CSC of its transpose (column `i` of `rows[d]` is row `i` of the factor); `line` is the
axis-1 factor as the line kernels apply it (see `_kron_line_operator`). `symmetric` records
whether every factor is exactly symmetric. On a device-backed operator `line` and `rows`
are `nothing`.
"""
struct KroneckerTerm{S <: Tuple, F <: Tuple, L, R}
    scales::S
    factors::F
    line::L
    rows::R
    symmetric::Bool
end

# A factor's rows as the host kernels gather them: a `Diagonal` as it is, a symmetric CSC
# factor as itself (column `i` is row `i`), any other factor as a CSC of its transpose.
_kron_rows(F::Diagonal, ::Bool) = F
# `@noinline`: inlined into `_kron_term`, the choice between `F` and its copy is a pointer Enzyme
# cannot keep rooted, and its reverse mode throws, or segfaults before 0.13.247 (#1694).
@noinline _kron_rows(F::SparseMatrixCSC, sym::Bool) = sym ? F : copy(transpose(F))
_kron_rows(F::AbstractMatrix, sym::Bool) = _kron_rows(sparse(F), sym)

"""
    _kron_term(scales::Tuple, factors::NTuple{D, AbstractMatrix}) -> KroneckerTerm

The one way to build a host [`KroneckerTerm`](@ref): `scales` times the Kronecker product
of `factors` (axis 1 first). Each factor is checked for exact symmetry once; a non-diagonal
factor that is not symmetric gets its rows stored as the CSC of its transpose, so the host
kernel gathers row `i` without assuming symmetry. A non-diagonal axis-1 factor always gets a
`_KronTridiag` line: its tridiagonal bands when the factor is symmetric and tridiagonal,
its five bands when every stored entry lies within two places of the diagonal, and empty
bands (the row gather) otherwise. Any number of factors may be non-diagonal.
"""
function _kron_term(scales::Tuple, factors::NTuple{D, AbstractMatrix}) where {D}
    # A `map`, each factor at a literal index: a loop reading `factors[d]` at a runtime `d`
    # aborts Enzyme's reverse when every factor is a CSC (a mixed derivative, #1524).
    map(factors, ntuple(identity, Val(D))) do F, d
        size(F, 1) == size(F, 2) || _throw_kron_nonsquare(d, size(F))
    end
    sym = map(F -> F isa Diagonal || issymmetric(F), factors)
    rows = map(_kron_rows, factors, sym)
    line = _kron_line_operator(rows[1], sym[1])
    return KroneckerTerm{typeof(scales), typeof(factors), typeof(line), typeof(rows)}(
        scales, factors, line, rows, all(sym)
    )
end

"""
    KroneckerLinearOperator{T, D, TermsT <: Tuple, P <: ExecutionPolicy, M}

A matrix-free linear operator for a separable [`BilinearForm`](@ref) (see
[`is_separable`](@ref)): the sum, over its terms, of a Kronecker product of `D`
one-dimensional factor matrices, applied in one fused pass over the grid
(`LinearAlgebra.mul!(y, K, x)`, or the five-argument `mul!(y, K, x, α, β)` computing
`α * K * x + β * y`) rather than ever materialising the `D`-dimensional matrix: each entry
of `y` is its own term-weighted combination of `x` at that grid point and its neighbours
along the axes where a term's factor is not diagonal, written once.
For a `200^3` mesh the factors together hold `O(200)` numbers per axis instead of the
assembled matrix's `O(200^3)` stored entries.

A term's factors need be neither diagonal nor symmetric, and a term may have non-diagonal
factors on several axes. A mixed derivative `D₋ₓ(D₋ᵧ(u))` has non-diagonal factors on two
axes, and an advection term has a non-symmetric one. A factor that is not symmetric is
applied through the CSC of its transpose, so the product is exact for it. Which forms have
such factors is [`is_separable`](@ref)'s list.

Build one with [`kronecker_operator`](@ref). Subtypes `AbstractMatrix{T}` so it plugs into
`LinearProblem`/`KrylovJL_CG` (`LinearSolve.jl`) the same way an assembled matrix does, and
supports `size`, `eltype`, `getindex`, `Base.:*`, three- and five-argument `mul!`,
`LinearAlgebra.issymmetric`, and `SparseMatrixCSC(K)` (an explicit `kron` of the factors,
for testing and inspection: the very matrix this operator avoids forming). `issymmetric(K)`
is computed from the factors, not assumed: it is `false` as soon as one factor of one term
is not symmetric, even for a form whose matrix happens to be symmetric. `mul!` refuses
vectors that are not 1-based (an `OffsetArray`, say), which would otherwise give a wrong
product silently.

`K` holds no work buffers: it stores its `D` one-dimensional factors per term, its execution
policy, and the mesh and mesh version it checks for staleness, so it is immutable after
construction and safe to share across threads (concurrent `mul!` calls on one `K` never race).
The fused pass needs no scratch either. A serial host `mul!` allocates nothing, and so does a
[`CpuPolyester`](@ref) product: each task rebuilds the light structs around plain arrays, so
Polyester's argument box stays on the stack. `mul!` is generic over the element type, so
ForwardDiff `Dual`s pass through. The
`scratch = (b1, b2)` keyword that `mul!(y, K, x; scratch)` and
`mul!(y, K, x, α, β; scratch)` accept is kept so existing callers still work, and is
ignored.

`P` is the execution policy of the space the operator was built on
(`execution_policy(backend(trial_space(a)))`), kept as the `policy` field. On the host, a
[`CpuThreaded`](@ref) operator runs the grid lines along axis 1 in one contiguous chunk per
thread under `Threads.@threads :static` (serially when nested in a threaded loop), a
[`CpuPolyester`](@ref) one as `Polyester.@batch` tasks (`using Polyester` required), a
[`CpuThreadTeams`](@ref) one in the same chunks on its team (`using ThreadTeams` required);
every other policy runs them serially. Each line writes its own slice of `y`, so all give
the same result bit for bit. An operator built directly from
its terms, `KroneckerLinearOperator{T, D, TermsT}(terms, dims, n)`, is [`CpuSerial`](@ref).

On a device-backed form (gpena/Bramble.jl#323) the factors are built on the host and then
moved to the space backend's device storage, so `mul!` with device `x`/`y` runs entirely on
the device, as one `KernelAbstractions` kernel with one work item per entry of `y`
(`using KernelAbstractions` required). The kernel reads at most one non-diagonal factor
per term and that factor's columns as its rows, so `kronecker_operator` refuses, on such a
form, a term with non-diagonal factors on several axes and a term with a non-symmetric
factor: build those on a host backend. `getindex` and `SparseMatrixCSC(K)` stay host-only
and throw an `ArgumentError` on such an operator.

The factors are read from the mesh once, when the operator is built (gpena/Bramble.jl#442):
`K` keeps that mesh (`M` is its type) and its version then. After an in-place mutation of
the mesh (`set_points!`, `change_points!`, `iterative_refinement!`), `mul!`, `getindex`,
`SparseMatrixCSC(K)`, `fdm_solve(K, F)` and `Kronecker.kronecker(K)` throw an
`ArgumentError`, as a space's stale weights do; build the operator again on the mutated
mesh. An operator built directly from
its terms has no mesh (`M` is `Nothing`) and never goes stale.

Dirichlet rows are out of scope: this operator carries no boundary constraint of its own.
The `Kronecker.jl` extension's fast-diagonalisation solve, `fdm_solve`, imposes homogeneous
Dirichlet conditions on the whole boundary through its `dirichlet = :boundary` keyword.

See also: [`is_separable`](@ref), [`kronecker_operator`](@ref).
"""
struct KroneckerLinearOperator{T, D, TermsT <: Tuple, P <: ExecutionPolicy, M} <:
       AbstractMatrix{T}
    terms::TermsT
    dims::NTuple{D, Int}
    n::Int
    policy::P
    # The mesh the factors were built from and its `_mesh_version` then, compared on every
    # call (`_kron_check_fresh`); `nothing` for an operator built from hand-made terms.
    mesh::M
    version::Int
    # The line kernels index under `@inbounds`, trusting that every axis-`d` factor is
    # `dims[d] × dims[d]` and that `n == prod(dims)`: checked here, once, not in `mul!`.
    function KroneckerLinearOperator{T, D, TermsT, P, M}(
            terms, dims, n, policy, mesh, version
    ) where {T, D, TermsT <: Tuple, P <: ExecutionPolicy, M}
        n == prod(dims) || _throw_kron_size(n, dims)
        _kron_check_terms(terms, dims)
        return new{T, D, TermsT, P, M}(terms, dims, n, policy, mesh, version)
    end
end

# Without a mesh: hand-made terms, which no mesh mutation can make stale.
function KroneckerLinearOperator{T, D, TermsT, P}(
        terms, dims, n, policy
) where {T, D, TermsT <: Tuple, P <: ExecutionPolicy}
    return KroneckerLinearOperator{T, D, TermsT, P, Nothing}(terms, dims, n, policy, nothing, 0)
end

# Whether `K`'s factors still describe its mesh: one integer comparison against the version
# of the mesh's current state (`_walk_mesh`), the one a space's `weights` makes
# (`scalar_gridspace.jl`).
@inline _kron_is_fresh(K::KroneckerLinearOperator) = _kron_is_fresh(K.mesh, K.version)
@inline _kron_is_fresh(::Nothing, ::Int) = true
@inline _kron_is_fresh(Ω::AbstractMeshType, version::Int) = version == _mesh_version(_walk_mesh(Ω))
@inline function _kron_check_fresh(K)
    _kron_is_fresh(K) || _throw_kron_stale()
    return nothing
end

# The form's own spaces must not be stale either: each leaf's `weights` throws the
# stale-weights error `assemble(a)` throws for them, before any factor is built.
function _kron_check_spaces(a::BilinearForm)
    for W in (trial_space(a), test_space(a))
        foreach(l -> weights(first(l)), _form_leaves(W))
    end
    return nothing
end

# The stale-weights error of `_throw_stale_weights` (`scalar_gridspace.jl`), with this
# operator's remedy: its factors are the weights it would otherwise read stale.
@noinline function _throw_kron_stale()
    throw(
        ArgumentError(
        "KroneckerLinearOperator's factors were computed from its mesh before an in-place " *
        "mutation (set_points!, change_points!, or iterative_refinement!) changed it -- " *
        "every product, entry and solve through this operator would silently use factors " *
        "for a mesh that no longer exists. Build the operator again: gridspace on the " *
        "mutated mesh, then form and kronecker_operator.",
    ),
    )
end

@noinline function _throw_kron_nonsquare(d::Int, sz)
    throw(ArgumentError("_kron_term: the axis-$d factor is $(sz[1]) × $(sz[2]); every " *
                        "Kronecker factor must be square."))
end

@noinline function _throw_kron_size(n, dims)
    throw(DimensionMismatch("KroneckerLinearOperator: n = $n does not equal prod(dims) = " *
                            "$(prod(dims)) for dims = $dims."))
end

@noinline function _throw_kron_factor_size(d::Int, sz, m)
    throw(DimensionMismatch("KroneckerLinearOperator: a term's axis-$d factor is " *
                            "$(sz[1]) × $(sz[2]), but the grid has $m points along axis $d."))
end

# Every factor of every term matches the grid. Out of line and only throwing, so that it
# can be inactive to Enzyme, whose reverse fails its type analysis on the loop over a tuple
# of terms of different types in the ghost build (`IllegalTypeAnalysisException`, #1524).
@noinline function _kron_check_terms(terms::Tuple, dims::Tuple)
    for t in terms
        _kron_check_factors(t.factors, dims)
    end
    return nothing
end
EnzymeRules.inactive(::typeof(_kron_check_terms), args...) = nothing

# Every factor `d` of one term is `dims[d] × dims[d]`.
function _kron_check_factors(factors::Tuple, dims::Tuple)
    length(factors) == length(dims) ||
        throw(DimensionMismatch("KroneckerLinearOperator: a term has $(length(factors)) " *
                                "factors for a $(length(dims))-dimensional grid."))
    for d in eachindex(dims)
        sz = _kron_factor_size(factors[d])
        sz == (dims[d], dims[d]) || _throw_kron_factor_size(d, sz, dims[d])
    end
    return nothing
end

# Without a policy the operator runs serially.
function KroneckerLinearOperator{T, D, TermsT}(terms, dims, n) where {T, D, TermsT <: Tuple}
    return KroneckerLinearOperator{T, D, TermsT, CpuSerial}(terms, dims, n, CpuSerial())
end

@noinline function _throw_not_separable_dim(D::Int)
    throw(
        ArgumentError(
        "kronecker_operator needs at least two dimensions to factor a Kronecker product " *
        "from; got a $(D)D form, which has nothing to factor.",
    ),
    )
end

@noinline function _throw_not_separable_space(Wu, Wv)
    throw(
        ArgumentError(
        "kronecker_operator only supports a scalar (non-composite) trial and test space " *
        "sharing one mesh; got $(typeof(Wu)) and $(typeof(Wv)).",
    ),
    )
end

# `block` names the composite form's block the term is in (`kronecker_block.jl`), or is
# empty for a scalar form.
@noinline function _throw_not_separable_term(term, Ωₕ, block::String = "")
    throw(
        ArgumentError(
        "kronecker_operator: the term $(nameof(typeof(term)))$block has no Kronecker factors: " *
        "$(_kron_refused_node(term, Ωₕ)) has no projection onto the mesh's axes. See " *
        "`is_separable` for what factors.",
    ),
    )
end

"""
    _kron_check_device(term::KroneckerTerm) -> Nothing

Throw an `ArgumentError` naming the shape when the device kernel (`_launch_kron_fused!`)
cannot apply the host-built `term`: it reads at most one non-diagonal factor per term, and
reads that factor's rows from its columns, so the factor must be symmetric. `nothing`
otherwise.
"""
function _kron_check_device(t::KroneckerTerm)
    axes = Tuple(d for d in eachindex(t.factors) if !(t.factors[d] isa Diagonal))
    length(axes) > 1 && throw(
        ArgumentError(
        "kronecker_operator: a term has non-diagonal factors on axes $axes; the device " *
        "kernel applies at most one per term. Build the operator on a host backend.",
    ),
    )
    for d in axes
        issymmetric(t.factors[d]) || throw(
            ArgumentError(
            "kronecker_operator: a term's axis-$d factor is not symmetric; the device " *
            "kernel reads a factor's rows from its columns. Build the operator on a host " *
            "backend.",
        ),
        )
    end
    return nothing
end

# One projected factor as `kronecker_operator` stores it: a diagonal one as a `Diagonal`,
# the axis's own mass factor `H` itself when it equals it (so a mass axis keeps the lazy
# weights it always had), and any other factor as it is. `seen` is the axis's cache, a
# vector of sparse factors and one of diagonals (`_kron_cache`): each branch looks up the
# factor it makes, so every lookup is on one concrete type, which Enzyme's reverse needs.
function _kron_factor(seen::Tuple, F::SparseMatrixCSC, H::Diagonal)
    h = zeros(eltype(F), size(F, 1))
    rows, vals = rowvals(F), nonzeros(F)
    for j in axes(F, 2), k in nzrange(F, j)

        rows[k] == j || return _kron_cached!(seen[1], F)
        h[j] = vals[k]
    end
    return isequal(h, _kron_diag(H)) ? H : Diagonal(_kron_cached!(seen[2], h))
end

# The first entry of `seen` equal to `F`, or `F` itself, pushed: terms that project to the
# same 1D matrix on an axis share one object. A factor of another element type than the
# cache's (a `Dual` one from a grid-function coefficient under ForwardDiff) is not shared.
function _kron_cached!(seen::Vector{M}, F::M) where {M}
    for G in seen
        (G == F)::Bool && return G
    end
    push!(seen, F)
    return F
end
_kron_cached!(::Vector, F) = F

@noinline function _warn_kron_coefficient()
    @warn "kronecker_operator: a grid-function coefficient was read once, now, into the " *
          "Kronecker factors; a later `Rₕ!` (or any other edit) to it is not seen by this " *
          "operator. Use a `Ref` scalar for a coefficient that changes, or rebuild the " *
          "operator."
    return nothing
end

"""
    kronecker_operator(a::BilinearForm) -> Union{KroneckerLinearOperator, KroneckerBlockOperator}
    kronecker_operator(a::GhostBilinearForm) -> KroneckerLinearOperator

Build a matrix-free [`KroneckerLinearOperator`](@ref) for the separable bilinear form `a`
(see [`is_separable`](@ref)), without ever assembling the `D`-dimensional matrix.

Each term's factor on axis `d` is the 1D form it projects to there, assembled on
`gridspace(Ωₕ(d))` (`_kron_project`): a diagonal factor is stored as a `Diagonal` (the
axis's cell measures `weights(gridspace(Ωₕ(d)), Innerh())` themselves for a mass factor),
and terms sharing a factor on an axis share one matrix. Factors are always built on the host
(a device mesh through its host mirror) and then converted to the storage
`backend(trial_space(a))` uses, so a device-backed form yields device-resident factors. A
scalar or `Ref` coefficient around a term stays live, read at every `mul!`.

!!! warning

    A grid-function coefficient (an `Rₕ` multiplying a side, varying along one axis) is
    read once, when the operator is built, and copied into the factors; a warning says so.
    A later edit to it is not seen. Use a `Ref` for a coefficient that changes, or
    [`matrix_free_operator`](@ref), which reads the coefficient live at every product. On a
    device-backed form a coefficient stored on the device is refused, since the factors are
    built on the host.

The factors also describe the mesh as it is now: if the mesh is mutated in place after this
call, the operator throws instead of applying (see [`KroneckerLinearOperator`](@ref)).

On a composite trial or test space whose leaves all share one mesh, the result is a
`Bramble.KroneckerBlockOperator` (not exported): one `KroneckerLinearOperator` per nonzero
(test leaf, trial leaf) block, placed at that block's rows and columns, with the same
`size`, `getindex`, `mul!`, `SparseMatrixCSC` and `issymmetric` interface.

On a form over ghost spaces, `form(Cₕ, Cₕ, f)` with `Cₕ` built by [`constrained`](@ref),
the result is a `KroneckerLinearOperator` of the reduced matrix `E_vᵀ A_pad E_u` that
`assemble(a)` returns, on the degrees of freedom of `Cₕ`. Its closure must be separable:
every ghost eliminated by one relation per facet along its normal (`u => g`, `∂ₙ(u)`,
`α * u + β * ∂ₙ(u)` with constant `α` and `β`, or `∂ₙ(u; K)` with diagonal `K`). The
closures `E_u` and `E_v` are then Kronecker products of 1D closures, and each term's
factor on axis `d` is `E_{v,d}ᵀ F_d E_{u,d}`, `F_d` its factor on the padded axis, so
`dims` counts the points of each axis that no `u => g` fixes. The relation data enter the
load only, not the operator.

# Throws

  - `ArgumentError`: on ghost spaces, a closure that is not separable (a conormal `K` with
    off-diagonal entries, ghosts left as unknowns), a term that reads the padded points
    beyond two ghosted facets (a mixed derivative), or a region restriction or
    grid-function coefficient, each naming `assemble(a)` as the fix.
  - `ArgumentError`: a form over composite ghost spaces.
  - `ArgumentError`: `a` is not separable, naming the offending node and, on a composite
    space, its block (or the dimension, or the spaces) -- the same check
    [`is_separable`](@ref) runs, made specific; or `a` is device-backed and a term has more
    than one non-diagonal factor or a non-symmetric one, which the device kernel cannot
    apply (`_kron_check_device`).

# Examples

```julia
Ωₕ = mesh(domain(interval(0.0, 1.0) × interval(0.0, 1.0)), (9, 7), (false, false))
Wₕ = gridspace(Ωₕ)
a = form(Wₕ, Wₕ, (u, v) -> innerₕ(u, v) + inner₊(∇ₕ(u), ∇ₕ(v)))
K = kronecker_operator(a)
x = rand(ndofs(Wₕ))
K * x ≈ assemble(a) * x
```

See also: [`is_separable`](@ref), [`KroneckerLinearOperator`](@ref).
"""
@noinline function kronecker_operator(a::BilinearForm)
    K, reads_coef = _kron_operator(a)
    reads_coef && _warn_kron_coefficient()
    return K
end

# The operator and whether a grid-function coefficient was read into it. Only the public
# `kronecker_operator` warns about such a coefficient: `fdm_solve` and the other solvers that
# build the operator for themselves either use it at once or return a factorization, which,
# as any factorization, holds the matrix as it was.
# `@noinline`: a caller compiles one call instead of the whole build inlined.
@noinline function _kron_operator(a::BilinearForm{D}) where {D}
    D == 1 && _throw_not_separable_dim(D)
    return _kron_operator(trial_space(a), test_space(a), a)
end

# By the trial and test space, as `_kron_separable`: two scalar spaces here, composite ones
# in `kronecker_block.jl`, anything else refused.
_kron_operator(Wu, Wv, ::BilinearForm) = _throw_not_separable_space(Wu, Wv)

function _kron_operator(Wu::ScalarGridSpace, Wv::ScalarGridSpace, a::BilinearForm)
    mesh(Wu) === mesh(Wv) || _throw_not_separable_space(Wu, Wv)
    _kron_check_spaces(a)
    cache = _kron_cache(mesh(Wu))
    return _kron_build(cache, backend(Wu), ndofs(Wu, Tuple),
        _kron_unify_scales(eltype(cache.mass[1]), _kron_leaves(resolve_form_ast(a), ())), "")
end

# What every operator of one `kronecker_operator` call shares: the mesh and its version
# (recorded in each operator, `_kron_check_fresh`), the host mesh the factors are built on,
# each axis's mass factor, and each axis's factors built so far (`_kron_cached!`): a
# vector of sparse factors and one of diagonals, both of the mass factor's element type.
# Factors are always built on the host -- a device-backed mesh's per-axis spaces would
# otherwise be scalar-indexed by `weights`/`assemble` -- and only then moved to the storage
# the backend chooses (`_kron_to_storage`). On a host mesh `_host_mirror_mesh` returns the
# mesh itself and `_kron_to_storage` is the identity.
function _kron_cache(Ω::AbstractMeshType{D}) where {D}
    Ωₕ = _host_mirror_mesh(Ω)
    version = _mesh_version(_walk_mesh(Ω))
    mass = ntuple(d -> Diagonal(weights(_kron_axis_space(Ωₕ, d), Innerh())), Val(D))
    T = eltype(mass[1])
    seen = ntuple(_ -> (SparseMatrixCSC{T, Int}[], Vector{T}[]), Val(D))
    return (; Ω, version, Ωₕ, mass, seen)
end

# `S = f(S, xs[k])` for each entry of the tuple `xs`, `k` a literal, starting at `T`; returns
# the last `S`. Above 8 entries the tuple splits in two halves, each folded out of line, as
# `_kron_append!` does and for the same reason (#1529).
@generated function _kron_fold(f::F, ::Type{T}, xs::Tuple) where {F, T}
    n = fieldcount(xs)
    if n <= 8
        body = Expr(:block, :(S0 = T))
        for k in 1:n
            push!(body.args, :($(Symbol(:S, k)) = f($(Symbol(:S, k - 1)), xs[$k])))
        end
        push!(body.args, :(return $(Symbol(:S, n))))
        return body
    end
    h = n ÷ 2
    a = Expr(:tuple, [:(xs[$k]) for k in 1:h]...)
    b = Expr(:tuple, [:(xs[$k]) for k in (h + 1):n]...)
    return :(_kron_fold_half(f, _kron_fold_half(f, T, $a), $b))
end

@noinline _kron_fold_half(f::F, ::Type{T}, xs) where {F, T} = _kron_fold(f, T, xs)

# One `(live, projected)` piece of a term with leaf scales `scales`: its factors (shared
# through `seen`) pushed to `acc` as a term, and `T` widened by them and by the scales.
@noinline function _kron_piece!(acc::Vector{Any}, ::Type{T}, seen, mass::Tuple{Vararg{Any, D}},
        loc, be, scales::Tuple, piece) where {T, D}
    live, projected = piece
    factors = ntuple(d -> _kron_factor(seen[d], projected[d], mass[d]), Val(D))
    S1 = promote_type(T, map(eltype, factors)...)
    # A Dual or complex scale widens `S1`; a Float64 one on a Float32 mesh does not.
    S2 = promote_type(S1, typeof(_kron_coeff(S1, (scales..., live...))))
    t = _kron_term((scales..., live...), factors)
    loc isa DeviceLocality && _kron_check_device(t)
    push!(acc, _kron_to_storage(loc, be, t))
    return S2
end

# One `(scales, term)` leaf of `_kron_build`: its pieces pushed to `acc`, and `T` widened by
# them. Returns the new `T` and whether the term read a grid-function coefficient. A function
# of its own so that `scales` and `term` are concrete here: over a block's untyped leaves the
# `do` closure in the loop had a type known only at run time, which Enzyme's batch reverse
# refuses to build (#1599).
function _kron_leaf!(acc::Vector{Any}, ::Type{T}, cache, loc, be, block::String, leaf) where {T}
    scales, term = leaf
    (; Ωₕ, mass, seen) = cache
    P = _kron_project(term, Ωₕ)
    P === nothing && _throw_not_separable_term(term, Ωₕ, block)
    S1 = _kron_fold(T, P) do S, piece
        _kron_piece!(acc, S, seen, mass, loc, be, scales, piece)
    end
    return S1, _kron_reads_coef(term)
end

"""
    _kron_build(cache, be, dims, leaves, block::String) -> (KroneckerLinearOperator, Bool)

The operator on backend `be` and a grid of `dims` points summing `leaves`, `(scales, term)`
pairs from `_kron_leaves`, each term projected on `cache.Ωₕ`, and whether a term read a
grid-function coefficient (the caller warns once). Throws naming `block` (see
`_throw_not_separable_term`) when a term does not project.

The terms gather in a `Vector{Any}`, made a tuple once after the loop. Splatting a tuple
that grows inside the loop gives `terms` a `Union` type, which Enzyme's reverse cannot
analyse (#1524). Nested pairs, `(((), t1), t2)`, compile one flattening method per term:
70 terms took 14.5 s on the first call, against 1.7 s with the vector.

A term's pieces (`_kron_project`'s `(live, projected)` pairs) are folded with a literal
index (`_kron_fold`), each pushed by an out-of-line `_kron_piece!`, not walked by a `for`.
A term with a `Ref` inside a side, `innerₕ(u + Ref(a) * D₋ₓ(u), v)`, gives pieces of two
types, `((), factors)` and `((a,), factors)`: a `for` holds a pointer to the `Ref` at one
offset in one iteration and a factor's integers there in the other, and Enzyme's reverse
refuses it (#1530). The loop over the leaves stays a `for`, with one `_kron_leaf!` call per
leaf: a scalar form's scales share one type (`_kron_unify_scales`), and folding the loop too
compiled the reverse two to three times slower.
"""
function _kron_build(cache, be, dims::NTuple{D, Int}, leaves, block::String) where {D}
    loc = locality(be)
    T = eltype(cache.mass[1])
    reads_coef = false
    acc = Any[]
    for leaf in leaves
        T, r = _kron_leaf!(acc, T, cache, loc, be, block, leaf)
        reads_coef |= r
    end
    terms = Tuple(acc)
    policy = execution_policy(be)
    K = KroneckerLinearOperator{T, D, typeof(terms), typeof(policy), typeof(cache.Ω)}(
        terms, dims, prod(dims), policy, cache.Ω, cache.version)
    return K, reads_coef
end
