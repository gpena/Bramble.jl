# ghost_assembly_linear.jl: `assemble` of a linear ghost form alone and of the pair
# `(a, l)`, with the load `E_vᵀ (F_pad − A_pad d_u)`, and the paths it refuses. The
# form types are in `ghost_assembly.jl`, the construction and lift maps in
# `ghost_form_construction.jl`.

# --- Linear assembly ----------------------------------------------------------------- #

function assemble(l::_AnyGhostLinearForm; dirichlet = nothing,
        dirichlet_components = nothing)
    _is_time_dependent(l.test_space) && _throw_ghost_time("assemble(l)")
    labels, bcs = _normalize_dirichlet(dirichlet)
    _check_rows(l, labels, dirichlet_components)
    T = _ghost_dirichlet_eltype(bcs, l, dirichlet_components, _load_eltype(l))
    _check_ghost_eltype(T)
    b = similar(l.F_pad, T, ndofs(l.test_space))
    return assemble!(b, l; dirichlet = dirichlet, dirichlet_components = dirichlet_components)
end

# The element type of the load `E_vᵀ F_pad`, as `l(v)` takes it (ghost_contract.jl): a
# complex or `Dual` Robin coefficient gives the closure `E_v` its type, which the padded
# load does not have. On a composite `E_v` is the closure of every leaf.
@inline _load_eltype(l::_AnyGhostLinearForm) = promote_type(eltype(l.F_pad),
    eltype(l.test_space.E))

# A `dirichlet` value can be richer than the load: a `ForwardDiff.Dual` or a complex number
# against a `Float64` form. As `_dirichlet_probed_eltype` (form_eltype.jl) does, each condition
# is probed on its label on the physical mesh of each leaf it binds (the mask
# `_rows_conditions!` writes): its value at the first node and its inferred type, or its
# value at every node where inference gives no concrete type (`_datum_eltype`). The load's
# type is promoted against it.
@inline _ghost_dirichlet_eltype(::Nothing, l, components, T) = T
@inline function _ghost_dirichlet_eltype(bcs::DomainMarkers, l::GhostLinearForm,
        components, T)
    return _conditions_probed_eltype(conditions(bcs), l.test_space, T)
end
@inline function _ghost_dirichlet_eltype(bcs::DomainMarkers,
        l::GhostCompositeLinearForm, components, T)
    leaves = _row_leaves(test_space(l))
    return _leaves_probed_eltype(conditions(bcs), leaves, components, T, 1)
end

# The probe of `_conditions_probed_eltype` (form_eltype.jl) on a ghost leaf: the physical mesh and
# the nodes `_rows_conditions!` writes.
@inline _probe_mesh(leaf::GhostGridSpace) = physical_mesh(mesh(leaf))
@inline function _probe_mask(leaf::GhostGridSpace, label)
    return _label_mask(_probe_mesh(leaf), leaf.rows, label)
end

function assemble!(b::AbstractVector, l::_AnyGhostLinearForm; dirichlet = nothing,
        dirichlet_components = nothing)
    labels, bcs = _normalize_dirichlet(dirichlet)
    _check_rows(l, labels, dirichlet_components)
    _is_time_dependent(l.test_space) && _throw_ghost_time("assemble!(b, l)")
    any(!iszero, l.test_space.d) && _throw_ghost_lift()
    _check_linear_length(b, l.test_space)
    assemble!(l.F_pad, l.padded)
    _closure_transpose_mul!(b, l, l.F_pad)
    return _form_rows!(b, l, labels, bcs, dirichlet_components)
end

@noinline function _throw_ghost_lift()
    throw(
        ArgumentError(
        "the closure of this ghost space has an affine part d ≠ 0, so its load is " *
        "Eᵀ(F − A d) and needs the bilinear form: assemble both with assemble(a, l).",
    ),
    )
end

function assemble(a::_AnyGhostBilinearForm, l::_AnyGhostLinearForm; dirichlet = nothing,
        dirichlet_components = nothing, symmetrize::Bool = false)
    labels, bcs = _normalize_dirichlet(dirichlet)
    _check_pair(a, l, labels, symmetrize, "assemble(a, l)", dirichlet_components)
    A = _reduced_matrix(a.A_pad, a)
    T = _ghost_dirichlet_eltype(bcs, l, dirichlet_components, _pair_load_eltype(a, l, A))
    _check_ghost_eltype(T)
    # `T` infers as `Type` when the closure data do, and `similar` then infers a `Matrix`.
    F = similar(l.F_pad, T, ndofs(l.test_space))::AbstractVector
    return _assemble_pair!(A, F, a, l, labels, bcs, dirichlet_components, symmetrize)
end

"""
    assemble!(A, F, a::GhostBilinearForm, l::GhostLinearForm;
        dirichlet = nothing, dirichlet_components = nothing, symmetrize = false)

Refill `A` and `F` with the matrix and the load that `A, F = assemble(a, l)` returns, and
return `A, F`. `A` keeps the pattern and `F` the element type that `assemble(a, l)` gave,
so call that once and refill its two outputs. The call allocates nothing warm.

Both forms are assembled together because, when the closure of the trial space has an
affine part `d ≠ 0`, the load is `E_vᵀ(F − A d)` and reads the matrix. `assemble!(b, l)`
alone refuses a test space with `d ≠ 0`, which is exact when both sides are one space: on a
pair whose trial space has data and whose test space has none, it gives `E_vᵀ F` without
the lift. `dirichlet`, `dirichlet_components` and `symmetrize` act as in `assemble(a, l)`.

It throws an `ArgumentError` when the trial space of `a` or the test space of `l` is
time-dependent (pose the problem with `semidiscretize`), for `symmetrize = true` without
`dirichlet`, for `A` that is not a `SparseMatrixCSC` with the reduced pattern of `a`, for a
`dirichlet` the rows of the space do not allow, and for an `F` whose element type cannot
hold the load's. A `DimensionMismatch` follows an `F` of the wrong length and forms whose
test spaces differ: not the same space, and meshes with other points or closures `(E, d)`
that are not equal.
"""
function assemble!(A::AbstractMatrix, F::AbstractVector, a::_AnyGhostBilinearForm,
        l::_AnyGhostLinearForm; dirichlet = nothing, dirichlet_components = nothing,
        symmetrize::Bool = false)
    labels, bcs = _normalize_dirichlet(dirichlet)
    _check_pair(a, l, labels, symmetrize, "assemble!(A, F, a, l)", dirichlet_components)
    _check_reduced_pattern(A, a)
    _check_linear_length(F, l.test_space)
    T = _pair_load_eltype(a, l, A)
    promote_type(eltype(F), T) === eltype(F) || _throw_pair_eltype(F, T)
    return _assemble_pair!(A, F, a, l, labels, bcs, dirichlet_components, symmetrize)
end

# The element type of the load `E_vᵀ(F_pad − A_pad d_u)`: the relations' boundary values
# reach it through `d_u` alone, evaluated on their own points when the space was built, so
# a `Dual` or complex value there widens the load and real data keep the form's type.
@inline function _pair_load_eltype(a::_AnyGhostBilinearForm, l::_AnyGhostLinearForm,
        A::AbstractMatrix)
    return promote_type(eltype(l.F_pad), eltype(A), eltype(a.trial_space.d))::Type
end

# The refusal of a load whose lift depends on time (there is no single `d`).
@noinline function _throw_ghost_time(call::AbstractString)
    throw(
        ArgumentError(
        "$call has no time, and the relation data of the space depend on time, so the " *
        "load's lift Eᵀ A d(t) does too. Pose the problem in time with semidiscretize, " *
        "or lift a solution at a time with lift(Cₕ, u, t); form and assemble(a) work as " *
        "they are.",
    ),
    )
end

function _check_pair(a::_AnyGhostBilinearForm, l::_AnyGhostLinearForm, labels,
        symmetrize::Bool, call::String = "assemble(a, l)", components = nothing)
    _is_time_dependent(a.trial_space) && _throw_ghost_time(call)
    _is_time_dependent(l.test_space) && _throw_ghost_time(call)
    symmetrize && (labels === nothing || labels isa Tuple{}) &&
        _throw_symmetrize_without_dirichlet()
    _check_rows(a, labels, components)
    _same_closure(a.test_space, l.test_space) || _throw_pair_spaces(a, l)
    return nothing
end

# Whether two test sides reduce alike: one space (a pointer compare, so a warm `assemble!`
# stays 0 B), or spaces on one mesh with closures `(E, d)` equal entry by entry, as two
# spaces built alike give. Equal sizes are not enough. Dirichlet relations on different
# facets keep as many nodes, different ones, and equal closures on meshes with other points
# put the load's entries at the wrong places (gpena/Bramble.jl#818). A composite side
# compares the space its `_CompositeClosure` was built from, since `form` builds a closure
# per call, and the mesh of every padded leaf, since `mesh` of a composite reads its first
# leaf and its components may sit on different meshes.
@inline function _same_closure(W::GhostGridSpace, V::GhostGridSpace)
    return W === V || (_same_mesh(mesh(W), mesh(V)) && _equal_closure(W, V))
end
@inline function _same_closure(W::_CompositeClosure, V::_CompositeClosure)
    return W.space === V.space ||
           (_same_leaf_meshes(W.padded, V.padded) && _equal_closure(W, V))
end
_same_closure(::_GhostSide, ::_GhostSide) = false   # a scalar side and a composite one
# Static closures only: a space with data in time stores `d(0)`, which a static space with
# zero data matches.
@noinline function _equal_closure(W, V)
    return !_is_time_dependent(W) && !_is_time_dependent(V) && (W.E == V.E)::Bool && (W.d == V.d)::Bool
end

@noinline function _throw_pair_spaces(a::_AnyGhostBilinearForm, l::_AnyGhostLinearForm)
    throw(
        DimensionMismatch(
        "the forms' test spaces differ: $(a.test_space) and $(l.test_space), whose " *
        "meshes or closures (E, d) are not equal. Build the linear form on the bilinear " *
        "form's test space, form(test_space(a), f).",
    ),
    )
end

@noinline function _throw_pair_eltype(F::AbstractVector, T::Type)
    throw(
        ArgumentError(
        "assemble!(A, F, a, l) fills a load of element type $T, and F holds " *
        "$(eltype(F)); call A, F = assemble(a, l) once and refill those.",
    ),
    )
end

function _assemble_pair!(A::SparseMatrixCSC, F::AbstractVector, a::_AnyGhostBilinearForm,
        l::_AnyGhostLinearForm, labels, bcs, components, symmetrize::Bool)
    _assemble_ghost!(A, a)
    _assemble_ghost_load!(F, a, l)
    # The load fills all of `F`, so it comes before `_form_rows!` writes the boundary rows;
    # its lift reads `A_pad`, which they leave alone.
    _form_rows!(A, a, labels, components)
    _form_rows!(F, l, labels, bcs, components)
    # `_check_pair` refused `symmetrize` without labels.
    symmetrize && labels isa Tuple && _form_symmetrize!(A, F, a, labels, components)
    return A, F
end

# `symmetrize` on the rows `_form_rows!` replaced (a composite's in ghost_composite.jl).
function _form_symmetrize!(A, F, a::GhostBilinearForm, labels::Tuple, components)
    return _rows_symmetrize!(A, F, physical_mesh(mesh(a.test_space)), a.rows, labels)
end

# `E_vᵀ (F_pad − A_pad d_u)`, `A_pad` as the last assembly of `a` left it, in one banded
# pass that forms each `w_i = F_pad[i] − (A_pad d_u)[i]` where a column of `E_v` reads it:
# no padded intermediate, so no buffer whose type would have to hold both forms' types,
# and `F_pad` stays the load. `d` is the trial space's `d`, or `d(t)` for `semidiscretize`.
function _assemble_ghost_load!(F::AbstractVector, a::_AnyGhostBilinearForm,
        l::_AnyGhostLinearForm, d::AbstractVector = a.trial_space.d)
    assemble!(l.F_pad, l.padded)
    isempty(a.liftsrc) && return _closure_transpose_mul!(F, l, l.F_pad)
    E = l.test_space.E
    z = zero(promote_type(eltype(l.F_pad), eltype(a.A_pad), eltype(d)))
    _run_bands!(_ghost_policy(l), _lifted_load_band!, F,
        SparseArrays.getcolptr(E), rowvals(E), nonzeros(E), l.F_pad, nonzeros(a.A_pad),
        a.liftptr, a.liftsrc, a.liftcol, d, z)
    return F
end

# Entries `r` of band `b`: `y[r] = Σ E[i, r] w_i` over column `r` of `E`, with
# `w_i = F[i] − Σ A_pad[i, j] d[j]` summed over the stored terms of row `i` in the type of
# `z`. A row read by several columns is summed again for each, in the same order.
@noinline function _lifted_load_band!(y, colptr, rowval, nz, F, pv, ptr, src, col, d, z,
        nbands::Int, b::Int)
    T = eltype(y)
    S = typeof(z)
    @inbounds for r in _band_range(1:length(y), nbands, b)
        acc = zero(T)
        for k in colptr[r]:(colptr[r + 1] - 1)
            i = rowval[k]
            w = convert(S, F[i])
            for t in ptr[i]:(ptr[i + 1] - 1)
                w = convert(S, w - pv[src[t]] * d[col[t]])
            end
            acc = convert(T, acc + nz[k] * w)
        end
        y[r] = acc
    end
    return nothing
end

# `y = Eᵀ x` for the closure `E` of the test space of `l`, entry `r` from column `r` of `E`.
function _closure_transpose_mul!(y::AbstractVector, l::_AnyGhostLinearForm,
        x::AbstractVector)
    E = l.test_space.E
    _run_bands!(_ghost_policy(l), _csc_columns_band!, y, SparseArrays.getcolptr(E),
        rowvals(E), nonzeros(E), x)
    return y
end

# --- Refused paths ------------------------------------------------------------------- #

function assemble_parallel!(::AbstractVecOrMat,
        ::Union{_AnyGhostBilinearForm, _AnyGhostLinearForm})
    _throw_ghost_assemble_parallel()
end

@noinline function _throw_ghost_assemble_parallel()
    throw(
        ArgumentError(
        "assemble_parallel! does not take a ghost-space form: call assemble! instead, " *
        "which runs in parallel under the policy of the mesh's backend.",
    ),
    )
end

# The AST of the form on the padded spaces.
resolve_form_ast(a::Union{_AnyGhostBilinearForm, _AnyGhostLinearForm}) = resolve_form_ast(
    a.padded)
