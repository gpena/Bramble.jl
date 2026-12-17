# bilinear_pattern.jl: matrix allocation and sparsity pattern discovery for a
# `BilinearForm`. Each (term, block) unit is walked once for the `(row, col)` its entries
# write at each point (`_form_coordinates`); the coordinates build the pattern (`sparse!`)
# and, searched in the new matrix, the replay cache's positions (`bilinear_execution.jl`).

# Dispatches on `::Type{T}` to ensure concrete vector return type.
@inline _zeros_of(::Type{T}, n::Int) where {T} = zeros(T, n)

# The element type is the one the form's own weights have, promoted against the trial
# leaf each term is routed to, or every diagonal block's leaf for a term naming no component
# (supporting automatic differentiation dual numbers). One place for this rule:
# reading it from the space alone instead of promoting against the data broke ForwardDiff in
# four separate places, each with the same symptom (`MethodError: no method matching
# Float64(::Dual)`), each time only on the AD path (bramble-verification §4).
#
# Folded over every leaf of every term (`_folded_eltype`, `form_eltype.jl`, gpena/Bramble.jl#370),
# never read from a stencil: no term's stencil is compiled for it, and a term that writes
# nothing at one point still decides the type. An interpolation node carries no coefficient,
# so its leaves need no binding first.
#
# Folded summand by summand (`_summands`), not by recursing through the sum: each prefix of
# a left-deep `a + b + c + ...` was a method instance of its own on either side.
function _matrix_eltype(form::BilinearForm, ast)
    ts = _summands(ast)
    return promote_type(
        _test_side_eltype(ts, form.test_space, form.trial_space),
        _trial_side_eltype(ts, form.trial_space, form.test_space))
end

# The test side's element type: each summand's folded on its leaf, a term naming no
# component on the diagonal leaves only.
_test_side_eltype(ts, space, partner) = _folded_summands_eltype(ts, space, eltype(space))
function _test_side_eltype(ts, space::CompositeGridSpace, partner)
    leaves = leaf_spaces_offsets(space)
    return _routed_summands_eltype(
        _routed_eltype, ts, leaves, _paired(leaves, _leaves_of(partner)), eltype(space))
end

# The trial side's element type, the same way over the leaf each term's trial function is
# routed to.
_trial_side_eltype(ts, space, partner) = eltype(space)
function _trial_side_eltype(ts, space::CompositeGridSpace, partner)
    leaves = leaf_spaces_offsets(space)
    return _routed_summands_eltype(
        _trial_routed_eltype, ts, leaves, _paired(leaves, _leaves_of(partner)),
        eltype(space))
end

# `T` threaded through `_folded_eltype` over every summand, left to right, as
# `_leaf_eltype` threads it through an `OperatorAdd`; the accumulator is taken as
# `::Type{A}` so the fold over types infers a constant.
@inline function _folded_summands_eltype(ts::Tuple, sp, ::Type{T}) where {T}
    step(t, ::Type{A}) where {A} = _folded_eltype(t, sp, A)
    return _foldl_summands(step, ts, T)
end

"""
    _allocate_from_pattern(::Type{MT}, nrows::Int, ncols::Int, I::Vector{Int}, J::Vector{Int}, V::AbstractVector) -> MT

Build the `nrows × ncols` matrix a form's sparsity pattern describes, from the coordinate
triplet `(I, J, V)` the coordinate walk (`_form_coordinates`) collected -- summing `V[k]` into
any `(row, col)` that `I`/`J` name more than once, matching `sparse!`'s own combiner.

The one place a fresh system matrix is born (gpena/Bramble.jl#12): every backend's
matrix type implements exactly this to be usable with [`allocate_system_matrix`](@ref).
`SparseMatrixCSC`'s method is `sparse!` itself, consuming `I`/`J` in place. The generic
`AbstractMatrix` fallback -- the dense `Matrix{Float64}` positive control among them --
allocates zeros and scatters into it, since a dense matrix has no sparsity pattern to build.
"""
@inline function _allocate_from_pattern(
        ::Type{MT}, nrows::Int, ncols::Int, I_vec::Vector{Int}, J_vec::Vector{Int},
        V_vec::AbstractVector
) where {MT <: SparseMatrixCSC}
    return sparse!(I_vec, J_vec, V_vec, nrows, ncols, +)
end

function _allocate_from_pattern(
        ::Type{MT}, nrows::Int, ncols::Int, I_vec::Vector{Int}, J_vec::Vector{Int},
        V_vec::AbstractVector{T}
) where {MT <: AbstractMatrix, T}
    # Built via `Array{T}(undef, ...)` + `fill!`, not `zeros(T, nrows, ncols)`: `zeros`
    # dispatches on its first argument as an ordinary value, and analysed abstractly (a
    # `V_vec` too generic to pin `T` down at inference time, as `report_package` does) that
    # argument's own inferred type is `Any`, which inference can't rule out being another
    # `Integer` dimension rather than a type -- so it also considers `zeros(dims::Integer...)`,
    # producing a phantom `Array{Float64, 3}` no backend ever actually returns
    # (gpena/Bramble.jl#12, JET gate). `Array{T}` is `Core.apply_type`, not a value-dispatched
    # call, so it carries no such ambiguity.
    A = Array{T}(undef, nrows, ncols)
    fill!(A, zero(T))
    @inbounds for k in eachindex(I_vec, J_vec, V_vec)
        A[I_vec[k], J_vec[k]] += V_vec[k]
    end
    return A
end

# A hint for `sizehint!`, not a real bound, used by the Jacobian pattern
# (`jacobian_pattern.jl`): `local_stencil` can return a longer stencil at a boundary
# point than at this representative interior one, so this can undercount. Cheap to get
# wrong, since the only cost is a reallocation of the coordinate vectors.
#
# `host_weights` (gpena/Bramble.jl#94): `local_stencil` reads `sp`'s weights and its
# mesh's spacings one grid point at a time, which a device-backed `sp` refuses outright --
# a no-op on a host-backed `sp`, so the CPU path pays one locality check and nothing else.
#
# `sp` is typed `::ScalarGridSpace` (every call site passes a walked leaf, which bottoms
# out at one) rather than left generic: `host_weights` also has a method for
# `SeparableWeights`, and an untyped `sp` makes JET consider that branch reachable here too,
# reporting `mesh(::SeparableWeights)` as unresolved below even though nothing ever calls
# this with one -- a static inference artefact, not a live path.
function _pattern_size_hint(
        ast::AST_TYPE, sp::ScalarGridSpace, mesh_markers, lin_indices
) where {AST_TYPE}
    hp = host_weights(sp)
    grid_inds = indices(mesh(hp))
    npts = length(grid_inds)
    I = grid_inds[length(grid_inds) ÷ 2 + 1]
    return npts * length(local_stencil(ast, hp, I, mesh_markers, lin_indices[I]))
end

# --- One setup walk per term: coordinates for the pattern and the replay cache ----- #
#
# Every (term, block) unit is walked by `_coord_walk!` twice: a counting pass sizes the
# coordinate vectors and fills the unit's `point_ptr`, a filling pass writes the coordinates.
# The same coordinates build the sparsity pattern (`sparse!`) and, searched in the new
# matrix, the replay cache's positions, so a term's stencil is compiled for this one walk and
# for the replay walk, and the first values come from the replay.
#
# A point's entries name each `(row, col)` once in `I`/`J` (`_CoordSink`): a long product
# names a pair many times over, and `I`, `J`, `V` and `sparse!`'s two work vectors per
# coordinate were 40 B per entry, 1296 entries per point for Δₕ² on both sides
# (gpena/Bramble.jl#1542). A recording pass (`record`) keeps, per entry and in walk order,
# the index of its coordinate (`positions`), which `_coordinates_to_positions!` turns into the
# entry's position in the matrix; a pass building the pattern alone keeps none.
#
# A transposed pair's unit (`_foreach_unit`, `half >= 0`) also writes, after its own
# coordinates, the transposed coordinate `(col + dr, row + dc)` of every entry: the entry the
# pair's second term writes (`_PairReplaySink`), indexed in `positions_t`. `half` is `0` for
# both halves, `1` for the first term's only and `2` for the transposed only, as on a pair
# whose blocks sit on two leaf objects; a half that is skipped is neither in the pattern nor
# searched.

# Unit `u`'s share of the positions: `n` direct entries unless only the transposed half is
# written, and `n` transposed entries for a pair writing that half.
@inline _direct_count(n::Int, half::Int) = half == 2 ? 0 : n
@inline _transposed_count(n::Int, half::Int) = (half == 0 || half == 2) ? n : 0

# Per-unit state for the two coordinate passes. `walk` is the walk each unit is cut to
# (`_WalkRows`), or `nothing` for the whole grid. `counts` holds each unit's entries and
# `dcounts` its coordinates in `I`/`J`.
mutable struct _CoordPass{W}
    const I::Vector{Int}
    const J::Vector{Int}
    const ptrs::Vector{Vector{Int}}
    const counts::Vector{Int}
    const dcounts::Vector{Int}
    const positions::Vector{Vector{Int}}
    const positions_t::Vector{Vector{Int}}
    const margins::Vector{NTuple{2, Int}}
    const halves::Vector{Int}
    const table::_PairTable
    const context::String
    const walk::W
    const record::Bool
    fill::Bool
    unit::Int
    base::Int
end
function _CoordPass(context::String, walk = nothing, record::Bool = true)
    return _CoordPass(Int[], Int[], Vector{Int}[], Int[], Int[], Vector{Int}[],
        Vector{Int}[], NTuple{2, Int}[], Int[], _PairTable(64), context, walk, record, false,
        0, 0)
end

# One unit, in whichever pass `p` is in. `half` is `-1` for a term walked alone.
function (p::_CoordPass)(
        term::TERM, sp, row_offset::Int, col_offset::Int, dr::Int, dc::Int, half::Int
) where {TERM}
    hp = _restrict_walk(host_weights(sp::ScalarGridSpace), p.walk)
    if p.fill
        p.unit += 1
        u = p.unit
        n = p.counts[u]
        pos = p.record ? Vector{Int}(undef, _direct_count(n, half)) : Int[]
        tpos = p.record ? Vector{Int}(undef, _transposed_count(n, half)) : Int[]
        push!(p.positions, pos)
        push!(p.positions_t, tpos)
        sink = _CoordSink(p.ptrs[u], p.I, p.J, pos, tpos, p.table, p.base, dr, dc, half,
            true, p.record, 0, 0, 0)
        _coord_walk!(sink, term, hp, row_offset, col_offset)
        p.base += p.dcounts[u]
    else
        # Guarded here, not only inside: a term restricting nothing compiles no instance.
        _may_restrict(typeof(term)) &&
            _validate_term_markers(term, markers(mesh(sp)), p.context)
        npts = length(indices(mesh(sp)))
        # Zero at a point the walk skips, which no diagonal segment then takes.
        ptr = zeros(Int, npts + 1)
        sink = _CoordSink(ptr, p.I, p.J, Int[], Int[], p.table, 0, dr, dc, half, false,
            false, 0, 0, 0)
        _coord_walk!(sink, term, hp, row_offset, col_offset)
        # A point overflowed the table: walked again in one that holds every point.
        if p.table.overflow
            _grow!(p.table)
            sink = _CoordSink(ptr, p.I, p.J, Int[], Int[], p.table, 0, dr, dc, half, false,
                false, 0, 0, 0)
            _coord_walk!(sink, term, hp, row_offset, col_offset)
        end
        @inbounds ptr[npts + 1] = sink.n + 1
        push!(p.ptrs, ptr)
        push!(p.counts, sink.n)
        push!(p.dcounts, sink.d)
        # The first axis's face margins: only a 1D unit reads them (`_unit_segment`). An
        # unmarked term skips the facet walk, decided by type (`_has_marks`, #763).
        m = _stencil_margin(term)
        push!(p.margins,
            _has_marks(TERM) ? first(_face_margins(term, axes(indices(mesh(sp))))) : (m, m))
        push!(p.halves, half)
    end
    return nothing
end

# Interior box first, then the boundary slabs, all through the one guarded region walk: the
# visit order `visit_bilinear_stencil` gives, so a unit's coordinates line up with its replay
# entry for entry, and one compiled copy of the term's stencil instead of an unguarded one
# beside it. It is the replay's walk (`_visit_stencil!`), a cut leaf (`_RowRestricted`)
# walked in its pieces as there; only the interior's visit and the space read differ.
@noinline function _coord_walk!(
        sink::_CoordSink, term::TERM, sp, row_offset::Int, col_offset::Int
) where {TERM}
    _visit_stencil!(sink, sink, term, sp, row_offset, col_offset)
    return nothing
end
@inline _interior_visit(::_CoordSink) = _visit_guarded_region!
# The leaf as it is, not its walk state.
Base.@nospecializeinfer @inline _read_space(::_CoordSink, sp, @nospecialize(T::Type)) = sp

# Count, size, fill: every unit's coordinates in one pair of vectors, in the order
# `_replay_bilinear_core!` consumes segments. A walk `walk` cuts a scalar form's units only,
# as the replay cuts them. `record = false` keeps no positions: the pattern alone.
function _form_coordinates(trial_space, test_space, ast, walk = nothing, record::Bool = true)
    block = _is_block_pair(trial_space, test_space)
    p = _CoordPass(
        block ? "one of the composite space's leaves" : "the form's space",
        block ? nothing : walk,
        record
    )
    _foreach_unit(p, trial_space, test_space, ast)
    total = sum(p.dcounts; init = 0)
    resize!(p.I, total)
    resize!(p.J, total)
    p.fill = true
    _foreach_unit(p, trial_space, test_space, ast)
    return p
end

# Coordinates become positions in `A`, in place in `p.I`, and each entry's coordinate index
# becomes its coordinate's position. `ast` only names the form in the error.
function _coordinates_to_positions!(A::AbstractMatrix, p::_CoordPass, ast)
    I = p.I
    J = p.J
    @inbounds for k in eachindex(I, J)
        pos = _scatter_position(A, I[k], J[k])
        pos == 0 && _throw_missing_pattern_entry(ast)
        I[k] = pos
    end
    for v in Iterators.flatten((p.positions, p.positions_t))
        @inbounds for e in eachindex(v)
            v[e] = I[v[e]]
        end
    end
    return nothing
end

# One `Segment{D}` per unit, on its positions.
function _segments_from_positions(::Val{D}, p::_CoordPass) where {D}
    segments = Segment{D}[]
    for u in eachindex(p.counts)
        if p.halves[u] < 0
            push!(segments,
                _unit_segment(Val(D), p.margins[u], p.ptrs[u], p.positions[u]))
        else
            push!(
                segments,
                Segment{D}(
                    false, p.ptrs[u], p.positions[u], Int[], Int[], 0,
                    _empty_interior(Val(D)), p.positions_t[u]
                )
            )
        end
    end
    return segments
end

# Only 1D segments can be diagonal (`_diagonal_replay`), and a 1D unit's grid is exactly its
# own points, so each unit (a cross-mesh leaf included) is checked against its own grid.
_unit_segment(::Val{D}, _, ptr, positions) where {D} = _flat_segment(Val(D), ptr, positions)
function _unit_segment(
        ::Val{1}, margins::NTuple{2, Int}, ptr::Vector{Int}, positions::Vector{Int})
    grid = CartesianIndices((Base.OneTo(length(ptr) - 1),))
    return _try_diagonal_segment((margins,), grid, ptr, positions)
end

# The pattern from coordinates, leaving `I`/`J` intact for the positions search.
function _allocate_keeping(
        ::Type{MT}, nrows::Int, ncols::Int, I::Vector{Int}, J::Vector{Int}, V::Vector{Tv}
) where {MT <: SparseMatrixCSC, Tv}
    m = length(I)
    return sparse!(
        I, J, V, nrows, ncols, +, Vector{Int}(undef, ncols), Vector{Int}(undef, nrows + 1),
        Vector{Int}(undef, m), Vector{Tv}(undef, m), Vector{Int}(undef, ncols + 1), Int[], Tv[]
    )
end

"""
    allocate_system_matrix(form::BilinearForm, ast = resolve_form_ast(form)) -> AbstractMatrix

Build the matrix a `BilinearForm` assembles into: the appropriate size, correct sparsity
pattern, and stored zeros throughout, in `matrix_type(backend(test_space(form)))` --
`SparseMatrixCSC{Float64,Int}` by default, or whatever [`backend`](@ref) the space's mesh was
built with (see [`_allocate_from_pattern`](@ref)). On a [`metal_backend`](@ref) space this
returns a device-resident `BrambleMetalExt.MetalSparseMatrixCSR{Float32,Int64}`, not a host
`SparseMatrixCSC` -- verified against real triplets (gpena/Bramble.jl#94).

The pattern follows from the stencil rather than coefficient values, remaining invariant while the mesh
and expression structure are unchanged. Preallocating the matrix once outside loops allows zero-allocation
in-place assembly:

```julia
using Bramble: allocate_system_matrix
A = allocate_system_matrix(a)
for step in 1:nsteps
    assemble!(A, a)          # refills values in-place with zero allocations
end
```

Only the structure is preallocated here; all stored entries are zero until `assemble!` fills them.

See also [`assemble`](@ref) and [`assemble!`](@ref).
"""
allocate_system_matrix(form::BilinearForm, ast = form.ast) = _allocate_walked(
    form, ast, nothing)

# The matrix of `form` over the points of `walk` (`_WalkRows`, a form on ghost spaces), or
# of the whole grid (`nothing`). A cut walk's form keeps its recording on any policy: it is
# refilled by the replay of the walk's points alone, serial or banded
# (`_assemble_padded!`, ghost_assembly_bilinear.jl).
function _allocate_walked(form::BilinearForm{D}, ast, walk) where {D}
    MT = matrix_type(backend(form.test_space))
    # The walk's coordinates are the replay cache's positions too, once searched in the new
    # matrix, so a serial sparse form records them: its first fill is then a replay. Any
    # other walk builds the pattern alone. The policy test comes before `ast === form.ast`:
    # off `CpuSerial`, Enzyme reverse of a form with three summands fails ("Illegal replace
    # ficticious phi") when the identity test runs first.
    keep = MT <: SparseMatrixCSC &&
           (walk !== nothing || execution_policy(form.trial_space) isa CpuSerial) &&
           ast === form.ast
    p = _form_coordinates(form.trial_space, form.test_space, ast, walk, keep)
    V = _zeros_of(_matrix_eltype(form, ast), length(p.I))
    nrows = ndofs(form.test_space)
    ncols = ndofs(form.trial_space)
    keep || return _allocate_from_pattern(MT, nrows, ncols, p.I, p.J, V)
    A = _allocate_keeping(MT, nrows, ncols, p.I, p.J, V)
    _coordinates_to_positions!(A, p, ast)
    _store_recording!(form.cache, ast, _segments_from_positions(Val(D), p), A,
        _walk_stamp(_pattern_stamp(form.trial_space, form.test_space), walk))
    return A
end

# --- A repeated `assemble`: the recorded pattern, copied ----------------------------- #
#
# `assemble` returns a new matrix every call, so it cannot allocate less than that matrix,
# but re-recording for it allocated many times the matrix, growing with the stencil's reach.
# Once a fill has recorded into a `SparseMatrixCSC` `assemble` made, the form keeps a copy of
# that matrix's pattern (`_keep_pattern!`); a later `assemble` builds its matrix from a copy
# of it and moves the recording over to the new matrix (`cache.A_id`), whose fill then
# replays. The recording's positions index the pattern alone, so they hold in any matrix with
# the same `colptr` and `rowval`.

# The matrix `assemble` fills: the kept pattern while it is valid, else a fresh one.
_allocate_assembled(form::BilinearForm) = _allocate_assembled(
    matrix_type(backend(form.test_space)), form)

_allocate_assembled(::Type, form::BilinearForm) = allocate_system_matrix(form, form.ast)

function _allocate_assembled(::Type{MT}, form::BilinearForm) where {MT <: SparseMatrixCSC}
    cache = form.cache
    reusable = cache.has_pattern && cache.valid && cache.ast === form.ast &&
               cache.stamp === _pattern_stamp(form.trial_space, form.test_space)
    reusable || return allocate_system_matrix(form, form.ast)
    Tv = _matrix_eltype(form, form.ast)
    nnz = length(cache.rowval)
    A = SparseMatrixCSC{Tv, Int}(cache.m, length(cache.colptr) - 1, copy(cache.colptr),
        copy(cache.rowval), Vector{Tv}(undef, nnz))
    cache.A_id = objectid(A)
    return A
end

# After `assemble`'s fill: keeps `A`'s pattern if the form's recording is against `A` as it
# now is (a Dirichlet row that inserted a diagonal moved its stored count, so it is not).
# Kept once per recording: `_store_recording!` clears `has_pattern`.
_keep_pattern!(::_AssemblyCache, ::AbstractMatrix) = nothing

function _keep_pattern!(cache::_AssemblyCache, A::SparseMatrixCSC{<:Any, Int})
    cache.has_pattern && return nothing
    (cache.valid && cache.A_id === objectid(A) && cache.stored == _pattern_length(A)) || return nothing
    cache.m = size(A, 1)
    cache.colptr = copy(SparseArrays.getcolptr(A))
    cache.rowval = copy(rowvals(A))
    cache.has_pattern = true
    return nothing
end
