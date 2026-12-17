# ghost_assembly_bilinear.jl: `assemble`, `assemble!`, `dirichlet_bc!` and `symmetrize!`
# of a bilinear ghost form; the last two replace rows of the reduced system.
# The form types are in `ghost_assembly.jl`, the construction and reduction maps in
# `ghost_form_construction.jl`.

# --- Bilinear assembly --------------------------------------------------------------- #

function assemble(a::_AnyGhostBilinearForm; dirichlet = nothing,
        dirichlet_components = nothing)
    labels, _ = _normalize_dirichlet(dirichlet)
    _check_rows(a, labels, dirichlet_components)
    A = _assemble_ghost!(_reduced_matrix(a.A_pad, a), a)
    return _form_rows!(A, a, labels, dirichlet_components)
end

# A matrix of the reduced pattern, of the type of `A_pad`'s entries times the closure
# weights; `_assemble_ghost!` zeroes it.
function _reduced_matrix(A_pad::SparseMatrixCSC, a::_AnyGhostBilinearForm)
    T = promote_type(eltype(A_pad), eltype(a.coef))
    return SparseMatrixCSC(ndofs(a.test_space), ndofs(a.trial_space), copy(a.colptr),
        copy(a.rowval), similar(a.coef, T, length(a.rowval)))
end

function assemble!(A::AbstractMatrix, a::_AnyGhostBilinearForm; dirichlet = nothing,
        dirichlet_components = nothing)
    labels, _ = _normalize_dirichlet(dirichlet)
    _check_rows(a, labels, dirichlet_components)
    _check_reduced_pattern(A, a)
    _assemble_ghost!(A, a)
    return _form_rows!(A, a, labels, dirichlet_components)
end

@inline function _check_reduced_pattern(A::AbstractMatrix, a::_AnyGhostBilinearForm)
    A isa SparseMatrixCSC && size(A) == (ndofs(a.test_space), ndofs(a.trial_space)) &&
    SparseArrays.getcolptr(A) == a.colptr && rowvals(A) == a.rowval ||
        _throw_ghost_pattern(A, a)
    return nothing
end

function _assemble_ghost!(A::SparseMatrixCSC, a::_AnyGhostBilinearForm)
    _assemble_padded!(a)
    _run_bands!(_ghost_policy(a), _reduce_band!, nonzeros(A), nonzeros(a.A_pad),
        a.dst, a.src, a.coef)
    return A
end

# A copy of `a` that fills buffers of its own: the same padded expression, spaces, index
# maps and walk, all read-only once the form is built, and an `A_pad` and an assembly cache
# of its own. The cache is keyed on the matrix it recorded (`_AssemblyCache.A_id`), so a
# second `A_pad` beside the original's cache would re-record on every call. The stored
# values start at zero: they are never read before an assembly, and the original's may be
# mid-refill in another task. Only `semidiscretize` copies a form.
function _private_copy(a::GhostBilinearForm)
    A_pad = similar(a.A_pad)
    _zero_stored!(A_pad)
    return GhostBilinearForm(_private_padded(a.padded), a.trial_space, a.test_space, A_pad,
        a.src, a.dst, a.coef, a.colptr, a.rowval, a.liftptr, a.liftsrc, a.liftcol, a.rows,
        a.walk)
end

# As `_private_copy(::GhostBilinearForm)`, for the load: a padded vector of its own.
function _private_copy(l::GhostLinearForm)
    return GhostLinearForm(l.padded, l.test_space, similar(l.F_pad), l.rows)
end

function _private_padded(p::BilinearForm{D}) where {D}
    return BilinearForm{D, typeof(p.trial_space), typeof(p.test_space), typeof(p.ast)}(
        p.trial_space, p.test_space, p.ast, _AssemblyCache{D}(p.ast))
end

# The walk a cut grid takes (`_WalkRows`), or `nothing` for the whole grid.
@inline _cut_walk(::Nothing) = nothing
@inline _cut_walk(w::_WalkRows) = w.whole ? nothing : w

# `A_pad` refilled. On a cut walk, by the replay of its points alone, serial or in the
# threaded bands of the form's policy, recording first when the cache holds no recording of
# that walk for `A_pad`. Its stored entries are zeroed first, as `assemble!` does.
_assemble_padded!(a::GhostCompositeBilinearForm) = assemble!(a.A_pad, a.padded)
function _assemble_padded!(a::GhostBilinearForm)
    a.walk.whole && return assemble!(a.A_pad, a.padded)
    p = a.padded
    _zero_stored!(a.A_pad)
    _assemble_bilinear_cached!(_replay_mode(execution_policy(p.trial_space)), a.A_pad,
        p.trial_space, p.test_space, p.ast, p.cache, true, a.walk)
    return a.A_pad
end

# The policy of a ghost space, and of a ghost form read from its padded form, which the
# form's banded passes use: that form's type is concrete wherever the form's is, while a
# caller that infers the ghost space only partly (the workload's `constrained` spaces)
# leaves `test_space` abstract. Its policy then infers as `Any`, inference visits all three
# `_run_bands!` methods with the band's concrete arrays, and the `CpuPolyester` one records
# an edge into the `_batch_run_bands!` stub that `BramblePolyesterExt` invalidates
# (gpena/Bramble.jl#414).
@inline _ghost_policy(Wₕ::GhostGridSpace) = execution_policy(padded_space(Wₕ))
@inline _ghost_policy(a::Union{_AnyGhostBilinearForm, _AnyGhostLinearForm}) = execution_policy(
    test_space(a.padded))

# The reduced entries of band `b` of `nbands`: entry `e` sums its contributions in order.
# With as many contributions as entries, each entry has one, its `e`-th (every group is
# nonempty), so the entries are a plain gather: on `polygon_spaces` without a conflict node,
# `E_v` selects rows and `E_u` holds a 1 at each interior node, 1.15 against 0.45 ns per
# entry (#884). The same sum either way, from zero.
@noinline function _reduce_band!(nz, pv, ptr, src, coef, nbands::Int, b::Int)
    T = eltype(nz)
    if length(src) == length(nz)
        @inbounds for e in _band_range(1:length(nz), nbands, b)
            nz[e] = convert(T, zero(T) + coef[e] * pv[src[e]])
        end
        return nothing
    end
    @inbounds for e in _band_range(1:length(nz), nbands, b)
        s = zero(T)
        for t in ptr[e]:(ptr[e + 1] - 1)
            s = convert(T, s + coef[t] * pv[src[t]])
        end
        nz[e] = s
    end
    return nothing
end

@noinline function _throw_ghost_pattern(A::AbstractMatrix, a::_AnyGhostBilinearForm)
    throw(
        ArgumentError(
        "assemble! on a ghost-space form fills a SparseMatrixCSC with the pattern of the " *
        "matrix assemble(a) returns, its size " *
        "$((ndofs(a.test_space), ndofs(a.trial_space))) and its stored entries; got a " *
        "$(typeof(A)) of size $(size(A)). Call A = assemble(a) once and refill that.",
    ),
    )
end

# --- Dirichlet by row replacement ---------------------------------------------------- #

# Route (a): the reduced unknowns are the physical nodes in mesh order exactly when there
# are as many as physical nodes and column `k` of `E` holds the 1 of physical node `k`; then
# the physical mesh's label masks index the reduced rows and columns unchanged.
function _rows_are_physical(G::GhostMesh, E::AbstractMatrix)
    phys = physical_indices(G)
    size(E, 2) == length(phys) || return false
    plin = LinearIndices(npoints(G, Tuple))
    for (k, J) in enumerate(phys)
        E[plin[J], k] == 1 || return false
    end
    return true
end

# The physical nodes of each facet, as masks over the physical mesh's linear order.
function _facet_masks(Ωₕ::AbstractMeshType, ::Val{D}) where {D}
    n = npoints(Ωₕ, Tuple)::NTuple{D, Int}
    lin = LinearIndices(n)
    masks = BitVector[]
    for d in 1:D, s in 1:2

        mask = falses(length(lin))
        k = s == 1 ? 1 : n[d]
        for I in CartesianIndices(ntuple(e -> e == d ? (k:k) : (1:n[e]), Val(D)))
            mask[lin[I]] = true
        end
        push!(masks, mask)
    end
    return masks
end

# The nodes of a label on the physical mesh: its marker, or else the nodes of the facet it
# names (canonical or alias), which `constrained` and `inner_Γ` accept as labels too.
@inline function _label_mask(Ωₕ::AbstractMeshType, rows::_RowsDirichlet, label::Symbol)
    haskey(markers(Ωₕ), label) && return index_in_marker(Ωₕ, label)
    face = _find_face(Val(dim(Ωₕ)), label)
    face === nothing && return index_in_marker(Ωₕ, label)   # its error lists the labels
    d, s = face
    return rows.facets[2(d - 1) + s]
end

# Whether `a` reads, in a tested row, a conflict node of its polygon trial space, as `form`
# found it; the matrix-free operator and the contraction `a(u, v)` (ghost_contract.jl)
# refuse such a form.
_reads_conflict(a::GhostCompositeBilinearForm) = a.reads_conflict
_reads_conflict(a::GhostBilinearForm) = a.rows.reads_conflict
# With the `dirichlet_components` of the call: a scalar space validates them with its rows
# (`_form_rows!`), a composite one reads them here (ghost_composite.jl).
_check_rows(a::GhostBilinearForm, labels, components) = _check_rows(
    a.rows, (a.test_space, a.trial_space), labels)
_check_rows(l::GhostLinearForm, labels, components) = _check_rows(
    l.rows, (l.test_space,), labels)

@noinline function _throw_polygon_conflict(what::String)
    throw(
        ArgumentError(
        "$what applies E_vᵀ A_pad E_u, and this form reads a conflict node of its " *
        "polygon trial space (an exterior node two interior nodes extend by different " *
        "(3.2) rows), which only the assembled reduction substitutes per equation. " *
        "Assemble the matrix with assemble(a).",
    ),
    )
end
@inline _check_rows(::_RowsDirichlet, ::Tuple, ::Nothing) = nothing
@inline function _check_rows(rows::_RowsDirichlet, spaces::Tuple, labels::Tuple)
    isempty(labels) || rows.physical || _throw_rows_dirichlet(spaces, labels)
    return nothing
end

# Why the rows are not the physical nodes: a label's node fixed by `u => g` (the label
# given both ways), another node fixed by `u => g`, or ghosts left unknown.
@noinline function _throw_rows_dirichlet(spaces::Tuple, labels::Tuple)
    any(W -> W.rows.polygon, spaces) && throw(
        ArgumentError(
        "`dirichlet` replaces rows of the physical nodes, and the rows of a polygon space " *
        "are its interior nodes: polygon_spaces(Ωₕ, :L, g) already fixes the polygon's " *
        "boundary nodes to g. Drop `dirichlet`.",
    ),
    )
    Wₕ = first(spaces)
    for W in spaces                 # the first whose rows are not its physical nodes
        W.rows.physical || (Wₕ = W; break)
    end
    G = mesh(Wₕ)
    Ωₕ = physical_mesh(G)
    plin = LinearIndices(npoints(G, Tuple))
    held = falses(length(plin))
    held[rowvals(Wₕ.E)] .= true
    fixed = vec([!held[plin[J]] for J in physical_indices(G)])
    rows = _RowsDirichlet(false, _facet_masks(Ωₕ, Val(dim(Ωₕ))))
    for label in labels
        any(fixed .& _label_mask(Ωₕ, rows, label)) || continue
        throw(
            ArgumentError(
            "the Dirichlet condition on :$label is given both ways: `dirichlet` replaces " *
            "rows of nodes that a relation `u => g` in constrained already fixed. Give it " *
            "once, either as `u => g` or as `dirichlet`.",
        ),
        )
    end
    any(fixed) && throw(
        ArgumentError(
        "`dirichlet` replaces rows of the physical nodes, and this space has fixed some " *
        "nodes by a Dirichlet relation `u => g`, so its unknowns are not the physical " *
        "nodes. Give every Dirichlet condition as `u => g` in constrained, or every one " *
        "as `dirichlet`.",
    ),
    )
    throw(
        ArgumentError(
        "`dirichlet` replaces rows of the physical nodes, and $(Wₕ) keeps ghosts as " *
        "unknowns. Eliminate every ghost by a relation in constrained first, or give the " *
        "Dirichlet condition as `:F => u => g` in constrained.",
    ),
    )
end

# The row replacements of `gridspace(Ωₕ)` through the masks of the physical mesh, on
# reduced rows that are the physical nodes (checked by the caller).
function _rows_dirichlet!(A::AbstractMatrix, Ωₕ, rows::_RowsDirichlet, labels::Tuple)
    for lbl in labels
        _dirichlet_bc_indices!(A, _label_mask(Ωₕ, rows, lbl))
    end
    return A
end

# The values of `bcs` at the nodes of `labels`, written from entry `offset + 1` of `v` on (a
# component of a composite); unrolled over the conditions, as `_apply_conditions!` is, so a
# warm call allocates nothing.
@inline _rows_conditions!(::Tuple{}, v, Ωₕ, rows, labels, offset::Int = 0) = v
@inline function _rows_conditions!(ms::Tuple, v, Ωₕ, rows, labels, offset::Int = 0)
    m = first(ms)
    label(m) in labels &&
        _dirichlet_bc_indices!(v, Ωₕ, _label_mask(Ωₕ, rows, label(m)), identifier(m),
            offset)
    return _rows_conditions!(Base.tail(ms), v, Ωₕ, rows, labels, offset)
end

function _rows_symmetrize!(A::AbstractMatrix, F::AbstractVector, Ωₕ, rows::_RowsDirichlet,
        labels::Tuple)
    _check_symmetrize_square(A)
    for lbl in labels
        symmetrize!(A, F, _label_mask(Ωₕ, rows, lbl), 0)
    end
    return nothing
end

@inline _form_rows!(A, a, ::Nothing, components) = A
function _form_rows!(A::AbstractMatrix, a::GhostBilinearForm, labels::Tuple, components)
    _validate_scalar_components(components)
    return _rows_dirichlet!(A, physical_mesh(mesh(a.test_space)), a.rows, labels)
end

@inline _form_rows!(b, l, ::Nothing, bcs, components) = b
function _form_rows!(b::AbstractVector, l::GhostLinearForm, labels::Tuple, bcs, components)
    isempty(labels) && return b
    bcs === nothing && _throw_labels_without_conditions(labels)
    _validate_scalar_components(components)
    _check_labels_have_conditions(conditions(bcs), labels)
    return _rows_conditions!(conditions(bcs), b, physical_mesh(mesh(l.test_space)), l.rows,
        labels)
end

# `dirichlet_bc!` and `symmetrize!` by hand on a ghost space whose reduced rows are its
# physical nodes, as on `gridspace(Ωₕ)`.
function dirichlet_bc!(A::AbstractMatrix, Wₕ::GhostGridSpace, labels::Symbol...;
        components = nothing)
    _validate_scalar_components(components)
    _check_rows(Wₕ.rows, (Wₕ,), labels)
    return _rows_dirichlet!(A, physical_mesh(mesh(Wₕ)), Wₕ.rows, labels)
end

function dirichlet_bc!(v::AbstractVector, Wₕ::GhostGridSpace,
        bcs::DomainMarkers, labels::Symbol...;
        components = nothing)
    _validate_scalar_components(components)
    _check_rows(Wₕ.rows, (Wₕ,), labels)
    _check_labels_have_conditions(conditions(bcs), labels)
    return _rows_conditions!(conditions(bcs), v, physical_mesh(mesh(Wₕ)), Wₕ.rows, labels)
end

function symmetrize!(A::AbstractMatrix, F::AbstractVector, Wₕ::GhostGridSpace,
        labels::Symbol...; components = nothing)
    _validate_scalar_components(components)
    _check_rows(Wₕ.rows, (Wₕ,), labels)
    return _rows_symmetrize!(A, F, physical_mesh(mesh(Wₕ)), Wₕ.rows, labels)
end
