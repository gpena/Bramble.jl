# ghost_assembly.jl: the assembly of forms posed on a `GhostGridSpace`, which eliminates
# the ghost values through the space's closure so that the assembled matrix acts on the
# space's degrees of freedom.
#
# A form on ghost spaces is the form on their padded spaces (the same placeholders, the
# same AST) wrapped with the closures `(E, d)` of both sides. `assemble` fills the padded
# matrix `A_pad` and reduces it to `E_vᵀ A_pad E_u` in DOF order. The load of a linear form
# is `E_vᵀ (F_pad − A_pad d_u)`, so it needs the bilinear form: `assemble(a, l)` builds it,
# `assemble!(A, F, a, l)` refills it, and `assemble(l)` alone refuses a test space with
# `d ≠ 0`, which is exact when both sides are one space (it cannot see the trial space's
# `d_u`). A map from `A_pad`'s stored values to the reduced matrix's, built once with the
# form, does the reduction, so a warm `assemble!` allocates nothing at all. Substituting `E`
# at each stencil tap instead would rewrite the guarded walk, the pattern recorder and the
# replay.
#
# `A_pad` holds the padded rows the test closure reads, and the walk that fills it visits
# the points writing them only (`_ghost_walk`, #884): on `polygon_spaces`, the interior
# nodes. The matrix-free product walks the same points (`walk`), under every policy: a
# threaded band walks the walk's points in its slab.
#
# The reduction, the load and `lift` run in the bands of the mesh's policy (`_run_bands!`):
# each band owns a range of output entries and sums every contribution to them itself, so
# no two bands write one entry, and every policy adds an entry's terms in the same order and
# gives the serial result bitwise. The reduction's contributions are grouped by reduced
# entry, `A_pad d` is stored by padded row over the columns where `d` can be nonzero (at
# any time, for data depending on time), `E_vᵀ w` reads the columns of `E_v` and `E u`
# those of the stored `Eᵀ`. The band functions take arrays and isbits scalars only, so that
# a `CpuPolyester` task boxes nothing.
#
# `dirichlet` and `symmetrize` replace rows of the reduced system, through the masks of the
# physical mesh, when its unknowns are the physical nodes in mesh order: every ghost
# eliminated by a relation and no node fixed by a Dirichlet relation `u => g`. Any other
# ghost space refuses them, naming `u => g` as the route that works there. A label is a
# marker of the physical mesh or, as in `constrained`, a facet name or its alias.
#
# On a space whose relation data depend on time, `assemble(a, l)`, `assemble!(A, F, a, l)`
# and the load alone refuse, naming `lift(Cₕ, u, t)` and `semidiscretize`, as there is no
# single `d` to lift with. `form` and `assemble(a)` read `E` only and work as on a static
# space.
#
# `semidiscretize` and `ode_problem` take ghost forms in `ghost_semidiscrete.jl`, whose load
# is the one built here with `d(t)` in place of `d`.
#
# A rank-one term `σ * innerₕ(g, u) * innerₕ(h, v)` gives a `RankOneForm` whose parts are
# ghost forms, reduced in `rank_one.jl`: the other terms as here, and each functional's
# padded vector through its own side's closure, `wₛ = E_vᵀ wₛ_pad` and `wₜ = E_uᵀ wₜ_pad`.
#
# A form on composites of ghost spaces, `C₁ × C₂`, is a `GhostCompositeBilinearForm` or
# `GhostCompositeLinearForm`, whose sides are `_CompositeClosure`s: the padded composite
# `padded(C₁) × padded(C₂)` with the closure `(blockdiag(E₁, E₂), vcat(d₁, d₂))`, or, on a
# `ConstrainedCompositeSpace`, the closure `constrained` stored. The reduction and the load
# (ghost_assembly_bilinear.jl, ghost_assembly_linear.jl) run on it unchanged
# (`_AnyGhostBilinearForm`); `ghost_composite.jl` builds it and holds its `dirichlet` rows
# and refusals. A type of its own keeps it out of the methods
# other files define on `GhostBilinearForm`.
#
# Still refused with an `ArgumentError`: device backends, matrix types other than
# `SparseMatrixCSC`, element types that are not a `Number`, composite spaces beyond what
# `ghost_composite.jl` supports and `semidiscretize` on composites. A composite may hold polygon spaces
# (`polygon_spaces`), each trial component read through its own reach guard and conflict
# moves (`_exterior_moves`). The matrix-free and Kronecker operators and
# the contractions of a form live in `ghost_matrix_free.jl`, `ghost_kronecker.jl` and
# `ghost_contract.jl`. The table `Support on ghost spaces` in `docs/src/internals/space.md`
# lists every operation.
#
# This file keeps the ghost form types (`ConstrainedCompositeSpace`, `_CompositeClosure`, the
# bilinear and linear forms and their `show`). `ghost_form_construction.jl` holds `form`, the
# walk, the moves and the reduction and lift maps, `ghost_assembly_bilinear.jl` the bilinear
# assembly with `dirichlet` and `symmetrize`, and `ghost_assembly_linear.jl` the linear and
# pair assembly with the refused paths.
#
# See also: `GhostGridSpace`, `BilinearForm`, `LinearForm`

"""
    ConstrainedCompositeSpace{N} <: AbstractSpaceType{N}

A composite of `N` ghost spaces constrained as a whole, built by
`constrained(C₁ × C₂, relations)` (ghost_composite.jl): the unconstrained composite, its
padded space and the closure `(E, d)` the relations give, stored once. `E` is general, not
block diagonal: the degrees of freedom are each component's, one component after the
other, and its padded values are `E * u + d`. It also stores the facets with a relation
reading several components, whose ghosts a form's mixed differences read by extrapolation
from the nodes inward (the facet rule, stencil_eval.jl). `form` applies the rule when
there is one. That is a value, not a type parameter, so `constrained` infers.
"""
struct ConstrainedCompositeSpace{N, S <: CompositeGridSpace{N}, P <: CompositeGridSpace{N},
    ET <: SparseMatrixCSC, DT <: AbstractVector, FT <: Tuple} <: AbstractSpaceType{N}
    "the unconstrained composite of ghost spaces the relations were given on."
    space::S
    "the composite of the components' padded spaces."
    padded::P
    "the closure matrix, padded values by degrees of freedom."
    E::ET
    "the affine part of the closure, one entry per padded value."
    d::DT
    "the transpose of `E`, whose columns give `lift` its padded rows."
    Et::ET
    "`facets[d][s]`: facet `(d, s)`, `s` 1 the minimum, has a relation reading several."
    facets::FT
end

function ConstrainedCompositeSpace(space::CompositeGridSpace{N},
        padded::CompositeGridSpace{N}, E::SparseMatrixCSC, d::AbstractVector,
        Et::SparseMatrixCSC, facets::Tuple) where {N}
    S, P = typeof(space), typeof(padded)
    return ConstrainedCompositeSpace{N, S, P, typeof(E), typeof(d), typeof(facets)}(
        space, padded, E, d, Et, facets)
end

@inline mesh(Vₕ::ConstrainedCompositeSpace) = mesh(Vₕ.padded)
@inline mesh_type(::Type{<:ConstrainedCompositeSpace{N, S, P}}) where {N, S, P} = mesh_type(P)
# Its elements are stored as its padded composite's, whose backend it reports.
@inline _storage_eltype(Vₕ::ConstrainedCompositeSpace) = _storage_eltype(Vₕ.padded)

"""
    _CompositeClosure

One side of a form on a composite of ghost spaces (`C₁ × C₂`, built in
`ghost_composite.jl`): the composite, its padded space `padded(C₁) × padded(C₂)` and the
closure of the whole: `E = blockdiag(E₁, E₂)` and `d = vcat(d₁, d₂)` when each component
is constrained by its own relations, the stored closure of a `ConstrainedCompositeSpace`.
It has the fields of a [`GhostGridSpace`](@ref) that the reduction reads, so a
`GhostCompositeBilinearForm` or `GhostCompositeLinearForm` holds it as a side.
"""
struct _CompositeClosure{
    S <: Union{CompositeGridSpace{<:Any, <:Tuple{Vararg{GhostGridSpace}}},
        ConstrainedCompositeSpace},
    P <: CompositeGridSpace{<:Any, <:Tuple{Vararg{ScalarGridSpace}}}, ET <: SparseMatrixCSC,
    DT <: AbstractVector}
    "the composite of ghost spaces, or one constrained as a whole."
    space::S
    "the composite of the components' padded spaces."
    padded::P
    "the closure matrix."
    E::ET
    "the affine part, the components' in order."
    d::DT
    "the transpose of `E`."
    Et::ET
end

# A side of a form on ghost spaces: a scalar ghost space or a composite of them.
const _GhostSide = Union{GhostGridSpace, _CompositeClosure}

# Row replacement on a form's spaces: the rows of each space are its physical nodes, and the
# facet masks are those of the test space's physical mesh (`_RowsDirichlet`, in
# ghost_gridspace.jl). A form on a polygon space is a polygon form, and it keeps whether a
# tested row reads a conflict node of its trial space (`reads_conflict`), which the
# matrix-free operator and the contraction refuse.
function _RowsDirichlet(spaces::Tuple{Vararg{GhostGridSpace}}, reads_conflict::Bool)
    return _RowsDirichlet(all(W -> W.rows.physical, spaces), first(spaces).rows.facets,
        any(W -> W.rows.polygon, spaces), false, BitVector(), BitVector(), BitVector(),
        reads_conflict)
end

"""
    GhostBilinearForm

A bilinear form on two [`GhostGridSpace`](@ref)s, built by `form(Wₕ, Vₕ, f)`: the form on
their padded spaces, the padded matrix it fills, and the map that reduces that matrix to
`E_vᵀ A_pad E_u`, the matrix on the degrees of freedom.
"""
struct GhostBilinearForm{D, F <: BilinearForm{D}, WT <: GhostGridSpace,
    VT <: GhostGridSpace, MT <: AbstractMatrix, IV <: AbstractArray{Int, 1},
    CV <: AbstractVector, RW <: _WalkRows}
    "the form on the padded spaces."
    padded::F
    trial_space::WT
    test_space::VT
    "the padded matrix, filled by every assembly."
    A_pad::MT
    "the stored position in `A_pad` of each contribution, grouped by reduced entry."
    src::IV
    "the contributions `dst[e]:(dst[e + 1] - 1)` that sum into stored reduced entry `e`."
    dst::IV
    "the closure weight `E_v[i, r] E_u[j, c]` of each contribution."
    coef::CV
    "the reduced pattern."
    colptr::IV
    rowval::IV
    "the terms `liftptr[i]:(liftptr[i + 1] - 1)` of row `i` of `A_pad d_u`."
    liftptr::IV
    "the stored position in `A_pad` and the column of each term of `A_pad d_u`."
    liftsrc::IV
    liftcol::IV
    "row replacement on the spaces, for `dirichlet`."
    rows::_RowsDirichlet
    "the padded points and rows `assemble!` and the matrix-free product walk."
    walk::RW
end

# Either bilinear form; the solver and problem methods that take both name it here, as
# `_AnyMatrixFreeOperator` (solvers/chebyshev.jl) names the two matrix-free operators.
const _AnyBilinearForm = Union{BilinearForm, GhostBilinearForm}

"""
    GhostLinearForm

A linear form on a [`GhostGridSpace`](@ref), built by `form(Vₕ, f)`: the form on the padded
space and the padded load vector it fills.
"""
struct GhostLinearForm{D, F <: LinearForm{D}, VT <: GhostGridSpace, BT <: AbstractVector}
    "the form on the padded space."
    padded::F
    test_space::VT
    "the padded load vector, filled by every assembly."
    F_pad::BT
    "row replacement on the space, for `dirichlet`."
    rows::_RowsDirichlet
end

"""
    GhostCompositeBilinearForm

A bilinear form on two composites of ghost spaces (`C₁ × C₂`), built by `form(Wₕ, Vₕ, f)`:
the fields of a [`GhostBilinearForm`](@ref) without its `rows` and `walk`, the sides
`_CompositeClosure`s, and `reads_conflict` as on its `rows`.
`dirichlet` replaces the rows of each selected component (ghost_composite.jl).
"""
struct GhostCompositeBilinearForm{D, F <: BilinearForm{D}, WT <: _CompositeClosure,
    VT <: _CompositeClosure, MT <: AbstractMatrix, IV <: AbstractArray{Int, 1},
    CV <: AbstractVector}
    padded::F
    trial_space::WT
    test_space::VT
    A_pad::MT
    src::IV
    dst::IV
    coef::CV
    colptr::IV
    rowval::IV
    liftptr::IV
    liftsrc::IV
    liftcol::IV
    "whether a tested row reads a conflict node of a polygon trial component."
    reads_conflict::Bool
end

"""
    GhostCompositeLinearForm

A linear form on a composite of ghost spaces (`C₁ × C₂`), built by `form(Vₕ, f)`: the form
on the padded composite and the padded load vector it fills.
"""
struct GhostCompositeLinearForm{D, F <: LinearForm{D}, VT <: _CompositeClosure,
    BT <: AbstractVector}
    padded::F
    test_space::VT
    F_pad::BT
end

# The forms the assembly of ghost_assembly_bilinear.jl and ghost_assembly_linear.jl takes:
# on scalar ghost spaces or on composites of them.
const _AnyGhostBilinearForm = Union{GhostBilinearForm, GhostCompositeBilinearForm}
const _AnyGhostLinearForm = Union{GhostLinearForm, GhostCompositeLinearForm}

trial_space(a::GhostBilinearForm) = a.trial_space
test_space(a::GhostBilinearForm) = a.test_space
test_space(l::GhostLinearForm) = l.test_space

function Base.show(io::IO, a::GhostBilinearForm{D}) where {D}
    print(io, "GhostBilinearForm{$(D)D}(", a.trial_space, " → ", a.test_space, ")")
    return nothing
end

function Base.show(io::IO, l::GhostLinearForm{D}) where {D}
    print(io, "GhostLinearForm{$(D)D}(", l.test_space, ")")
    return nothing
end

