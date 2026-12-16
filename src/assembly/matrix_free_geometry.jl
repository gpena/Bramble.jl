# matrix_free_geometry.jl

# The cached per-axis geometry (`_MFGeometry`), the separable terms and the line weights.
# The gather in matrix_free_gather.jl reads them.
# Split out of `matrix_free.jl`.

# --- The cached geometry ----------------------------------------------------------- #
#
# A row's weights are evaluated live, so a coefficient changed in place is seen by the next
# product. For `inner₊(D₋ᵢu, D₋ᵢv)` (what `∇ₕ` expands to, `_separable_axis`) that evaluation
# is all mesh geometry: the weight at `P` is `±a[Pᵢ] / h[Pᵢ]² * ∏_{d ≠ i} c_d[P_d]`, with `a`
# the space's aligned factor along `i`, `h` the spacing and `c_d` its cell factors. Live, it
# reads the spacing and divides by it per point. So the operator caches `a / h²` per axis
# when it is built (`_MFGeometry`, O(Σ n_d) numbers), and the gather reads it and the cell
# factors, multiplying the factors past axis 1 once per line. Nothing else is cached: the
# cache answers only its own mesh at the version it was built for, and a product on a mesh
# moved since (`change_points!`) evaluates live, where the space's stale weights throw as
# they did before.
#
# The cached weights are defined at every point, zero where `D₋` has no stencil, so such a
# unit gathers its shell as well instead of scattering it (`_mf_whole_box`): the shell is a
# small share of the points, but its separate scatter pass cost a large share of the unit's
# time.

"""
    _MFGeometry{D, S}

The per-axis geometry of a scalar form's mesh, cached when a [`MatrixFreeOperator`](@ref) is
built: `scaled[d][i]` is the space's aligned weight factor along `d` over the squared spacing
`h_d(i)²` (zero at `i = 1`, where `D₋` has no stencil). It names its mesh by the walk
state's `uid` (`_walk_mesh`) and is valid while that mesh's version is `version`. Both are
plain integers, so a space rebuilt around a copy of the same state (as a `Polyester.@batch`
task does) still matches, where `===` on the rebuilt mesh would not.
"""
struct _MFGeometry{D, S <: NTuple{D, AbstractVector}}
    uid::UInt64
    version::Int
    scaled::S
end

# The geometry of `a`'s mesh, or `nothing`: only a scalar form with a term the cache answers,
# whose two spaces share one mesh with weights built for its current version, is cached.
# Any other form's sinks stay as they were, so a boxed stencil's bytes do not grow.
_mf_geometry(a::BilinearForm) = _mf_geometry(a, trial_space(a), test_space(a))
_mf_geometry(::BilinearForm, _, _) = nothing
function _mf_geometry(a::BilinearForm, Wu::ScalarGridSpace, Wv::ScalarGridSpace)
    _mf_reads_geometry(a.ast) || return nothing
    sp = host_weights(Wu)
    m = mesh(sp)
    (m === mesh(host_weights(Wv)) && sp.weights.built_version == _mesh_version(m)) ||
        return nothing
    scaled = _mf_scaled(m, sp.weights.aligned)
    return _MFGeometry(_walk_mesh(m).uid, _mesh_version(m), scaled)
end

# --- The interpolation cell tables (#999) ----------------------------------------------- #
#
# A `πₕ` stencil searches the source mesh for the cell holding the walked point
# (`_interp_cell_frac`), and a matrix-free product repeats that search at every point on
# every `mul!`. A scalar form's operator caches the result per side instead (`_MFInterpCache`
# in place of its geometry), and stamps the tables into the AST each product walks
# (`_mf_stamped_ast`); the stencil reads them (`_interp_lookup`, interpolation_node.jl).

"""
    _MFInterpTable{E}

The cell table of one interpolation side of a [`MatrixFreeOperator`](@ref): `cells[k]` is
`_interp_cell_frac(Ωsrc, x, outside)` at the point `x` of linear index `k` of the walked
mesh `Ωₕ`, or cell `0` where `x` lies outside the source's domain (searched live, under the
node's `outside`). It names both meshes by their walk state's `uid` and holds their versions
when built, so a moved or copied mesh rebuilds it before the next product
(`_mf_stamped_ast`).
"""
struct _MFInterpTable{E <: AbstractVector}
    cells::E
    src_uid::UInt64
    src_version::Int
    uid::UInt64
    version::Int
end

"""
    _MFInterpCache{G, TR, TE}

What a [`MatrixFreeOperator`](@ref) of a scalar form with an interpolation caches: its
geometry `geom` (`_MFGeometry` or `nothing`, what the operator holds without an
interpolation) and the cell tables `trial` and `test` of its trial-side and test-side
interpolations (`_MFInterpTable`, or `nothing` for a side with none, or whose source is the
walked mesh). Only the operator holds it: a sink or a plan takes `geom` alone.
"""
struct _MFInterpCache{G, TR, TE}
    geom::G
    trial::TR
    test::TE
end

# `geom`, or the cache of `a`'s cell tables around it when it has some.
_mf_interp_cache(a::BilinearForm, geom) = _mf_interp_cache(
    geom, trial_space(a), test_space(a), a.ast)
_mf_interp_cache(geom, _, _, _) = geom
function _mf_interp_cache(geom, Wu::ScalarGridSpace, Wv::ScalarGridSpace, ast)
    Ωu, Ωv = mesh(host_weights(Wu)), mesh(host_weights(Wv))
    tr = _has_trial_interp(ast) ? _mf_interp_table(Ωu, Ωv) : nothing
    te = _has_test_interp(ast) ? _mf_interp_table(Ωv, Ωu) : nothing
    (tr === nothing && te === nothing) && return geom
    return _MFInterpCache(geom, tr, te)
end

# The table of `πₕ` from `Ωsrc` read on `Ωₕ`; `nothing` where the stencil takes the
# `same_mesh` rule instead.
function _mf_interp_table(Ωsrc, Ωₕ)
    _same_mesh_rule(Ωsrc, Ωₕ) && return nothing
    inds = indices(Ωₕ)
    pts = _mf_domain_points(Ωsrc)
    out = _mf_cell_outside(_interp_cell_frac(Ωsrc, point(Ωₕ, first(inds)), :clamp))
    cells = Vector{typeof(out)}(undef, length(inds))
    for (k, I) in enumerate(inds)
        x = point(Ωₕ, I)
        # Inside the domain every `outside` resolves `x` alike (`_interp_resolve_coord`).
        cells[k] = _interp_in_domain(pts, x) ? _interp_cell_frac(Ωsrc, x, :clamp) : out
    end
    return _MFInterpTable(cells, _mf_uid(Ωsrc), _mesh_version(Ωsrc), _mf_uid(Ωₕ),
        _mesh_version(Ωₕ))
end

# The per-axis points the domain test reads: the physical mesh's, for a ghost mesh, as
# `_interp_cell_frac` resolves against it.
_mf_domain_points(Ω) = _mf_axis_points(_mf_physical(Ω))
_mf_physical(Ω) = Ω
_mf_physical(G::_GhostMeshLike) = physical_mesh(G)
_mf_axis_points(Ω::AbstractMeshType{1}) = (points(Ω),)
_mf_axis_points(Ω::AbstractMeshType{D}) where {D} = ntuple(d -> points(Ω(d)), Val(D))

# The entry of a point outside the domain: cell `0`, which no search returns.
_mf_cell_outside(frac::Tuple{Int, Any}) = (0, zero(frac[2]))
function _mf_cell_outside(frac::Tuple{CartesianIndex{D}, Any}) where {D}
    return (CartesianIndex(ntuple(_ -> 0, Val(D))), map(zero, frac[2]))
end

@inline _mf_uid(Ω) = _walk_mesh(Ω).uid

# Whether `t` was built for `Ωsrc` read on `Ωₕ` at their current versions.
@inline _mf_table_fresh(::Nothing, _, _) = true
@inline function _mf_table_fresh(t::_MFInterpTable, Ωsrc, Ωₕ)
    return t.src_uid == _mf_uid(Ωsrc) && t.src_version == _mesh_version(Ωsrc) &&
           t.uid == _mf_uid(Ωₕ) && t.version == _mesh_version(Ωₕ)
end

# Whether every table of `c` is fresh, `Ωu`, `Ωv` the trial and test meshes; otherwise `c`
# with its tables rebuilt, of the same type.
@inline _mf_cache_fresh(c::_MFInterpCache, Ωu, Ωv) = _mf_table_fresh(c.trial, Ωu, Ωv) &&
                                                     _mf_table_fresh(c.test, Ωv, Ωu)
@noinline function _mf_rebuild_cache(c::C, Ωu, Ωv) where {C <: _MFInterpCache}
    tr = c.trial === nothing ? nothing : _mf_interp_table(Ωu, Ωv)
    te = c.test === nothing ? nothing : _mf_interp_table(Ωv, Ωu)
    return _MFInterpCache(c.geom, tr, te)::C
end

@inline _mf_cells(::Nothing) = nothing
@inline _mf_cells(t::_MFInterpTable) = t.cells

# The cached geometry inside an interpolation cache answers as it does alone, and is all a
# product's sink carries of it (`_mf_sink_geom`).
@inline _mf_evaluator(c::_MFInterpCache, term, sp) = _mf_evaluator(c.geom, term, sp)
@inline _mf_sink_geom(p, c::_MFInterpCache) = _mf_sink_geom(p, c.geom)
@inline _mf_sink_geom(::CpuSerial, c::_MFInterpCache) = c.geom

# `op`'s AST with its cell tables stamped into its interpolations (`_MFStamp`,
# interpolation_node.jl). The leaves' weights are read first, for their staleness check
# alone: once a mesh has moved, the product throws there, as `assemble!` does, before any
# table is rebuilt. A table naming a mesh that moved without failing that check, or the
# original's meshes after a `deepcopy`, is rebuilt into `op` first.
@inline _mf_stamped_ast(op::MatrixFreeOperator, c::_MFInterpCache) = _mf_stamped_ast(
    op, c, trial_space(op.form), test_space(op.form))
function _mf_stamped_ast(op::MatrixFreeOperator, c::_MFInterpCache, Wu::ScalarGridSpace,
        Wv::ScalarGridSpace)
    weights(Wu)
    weights(Wv)
    Ωu, Ωv = mesh(host_weights(Wu)), mesh(host_weights(Wv))
    if !_mf_cache_fresh(c, Ωu, Ωv)
        c = _mf_rebuild_cache(c, Ωu, Ωv)
        op.geom = c
    end
    return _bind_interp_spaces(
        op.form.ast, _MFStamp(_mf_cells(c.trial)), _MFStamp(_mf_cells(c.test)))
end

# `aligned[d][i] / h_d(i)²` per axis `d`, zero at `i = 1`; `h_d(i)` is read at the point
# whose other indices are 1, since the spacing along `d` depends on `i` alone.
function _mf_scaled(m::AbstractMeshType{D}, aligned::NTuple{D}) where {D}
    n = npoints(m, Tuple)
    return ntuple(Val(D)) do d
        al = aligned[d]
        [i == 1 ? zero(eltype(al)) :
         al[i] / spacing(m, CartesianIndex(ntuple(k -> k == d ? i : 1, Val(D))), d)^2
         for i in 1:n[d]]
    end
end

# The weights of `inner₊(D₋ᵢu, D₋ᵢv)` along `Dim` from the cached `g = a / h²` and the cell
# factors `cf`.
struct _MFSeparable{Dim, D, G <: AbstractVector, C <: NTuple{D, AbstractVector}}
    g::G
    cf::C
end

const _MFSeparableTerm{D, Dim} = BilinearProduct{
    D, InnerPlus{Dim}, <:BackwardDifference{D, Dim, <:TrialFunction{D}},
    <:BackwardDifference{D, Dim, <:TestFunction{D}}}

# Whether some summand of `op` is a `_MFSeparableTerm`, bare or scaled (a pair walks its
# terms' bare products).
_mf_reads_geometry(op::OperatorAdd) = _mf_reads_geometry(op.left_op) ||
                                      _mf_reads_geometry(op.right_op)
_mf_reads_geometry(op::OperatorScale) = _mf_reads_geometry(op.inner_op)
_mf_reads_geometry(::_MFSeparableTerm) = true
_mf_reads_geometry(_) = false

# How the gather evaluates `term`'s weights: `nothing` live, or from the cached geometry
# when `geom` is the walked mesh's (same uid) at its current version.
@inline _mf_evaluator(_, _, _) = nothing
@inline function _mf_evaluator(
        geom::_MFGeometry{D}, ::_MFSeparableTerm{D, Dim}, sp
) where {D, Dim}
    w = _walk_mesh(mesh(sp))
    (w.uid == geom.uid && geom.version == _mesh_version(w) &&
     sp.weights.built_version == geom.version) || return nothing
    cf = sp.weights.cellfactor
    return _MFSeparable{Dim, D, typeof(geom.scaled[Dim]), typeof(cf)}(geom.scaled[Dim], cf)
end

# Whether the gather takes all of `term`'s points (the cached geometry answers it), so that
# no shell is scattered.
@inline _mf_whole(geom, term, sp) = _mf_evaluator(geom, term, sp) !== nothing

# The points whose `inner₊(D₋ᵢu, D₋ᵢv)` stencil is not zero: all but the first along `Dim`,
# where `D₋` has none. Each of their entries lands in the grid.
@inline _mf_whole_box(::_MFSeparable{Dim}, ax) where {Dim} = CartesianIndices(
    ntuple(d -> d == Dim ? ((first(ax[d]) + 1):last(ax[d])) : ax[d], Val(length(ax))))

# The weights of `term`'s stencil at `P`, in entry order. From the cached geometry, an entry
# whose trial and test taps lie on the same side of `P` along `Dim` is `+b`, otherwise `-b`.
# `P` lies in the interior box, so every read is in bounds.
@inline _mf_point_weights(::Nothing, term, sp, P, mesh_markers, lin, offs) = @inbounds entry_weights(
    local_stencil(term, sp, P, mesh_markers, lin[P]))
@inline function _mf_point_weights(
        ev::_MFSeparable{Dim, D}, _, _, P, _, _, offs
) where {Dim, D}
    b = prod(ntuple(d -> @inbounds(_mf_factor(ev, d)[P[d]]), Val(D)))
    return _mf_signed(b, offs, Val(Dim))
end

# The factor `ev` reads along axis `d`: the cached `a / h²` along `Dim`, a cell factor
# elsewhere.
@inline _mf_factor(ev::_MFSeparable{Dim}, d::Int) where {Dim} = d == Dim ? ev.g : ev.cf[d]

# `b` signed for each entry: `+b` when its trial and test taps lie on the same side of the
# point along `Dim`, `-b` otherwise.
@inline _mf_signed(b, offs, ::Val{Dim}) where {Dim} = ntuple(Val(length(offs))) do k
    @inline
    (offs[k][1][Dim] == 0) == (offs[k][2][Dim] == 0) ? b : -b
end

# Along a line `J` (the indices past the first) every factor but axis 1's is a constant of
# the entry's row offset, so `_mf_gather_line!` multiplies them once per line: `lc[k]` for
# the point of entry `k`, and each row reads one factor and multiplies once.
struct _MFSeparableLine{Dim, V, L}
    a1::V
    lc::L
end

# `ev` along the line `J`: a live evaluator stays live.
@inline _mf_line_evaluator(ev, _, _, _) = ev
@inline function _mf_line_evaluator(
        ev::_MFSeparable{Dim, D}, offs, tr::Val, J::CartesianIndex
) where {Dim, D}
    lc = ntuple(Val(length(offs))) do k
        @inline
        o = _mf_row_offset(offs[k], tr)
        prod(ntuple(i -> @inbounds(_mf_factor(ev, i + 1)[J[i] - o[i + 1]]), Val(D - 1)))
    end
    a1 = _mf_factor(ev, 1)
    return _MFSeparableLine{Dim, typeof(a1), typeof(lc)}(a1, lc)
end

# The first entry whose row offset is `o`: entries at one point read one line constant, so
# their weights share one evaluation. Foldable, as `_mf_behind` is.
Base.@assume_effects :foldable function _mf_first_at(offs, o, tr::Val)
    for j in 1:length(offs)
        _mf_row_offset(offs[j], tr) == o && return j
    end
    return 0
end

# The weights of the stencil at `R - o`, the point of an entry with row offset `o` on row
# `R` of a line.
@inline _mf_line_weights(ev, term, sp, R, o, mesh_markers, lin, offs, ::Val) = _mf_point_weights(
    ev, term, sp, R - CartesianIndex(o), mesh_markers, lin, offs)
@inline function _mf_line_weights(
        ev::_MFSeparableLine{Dim}, _, _, R, o, _, _, offs, tr::Val
) where {Dim}
    b = @inbounds ev.a1[R[1] - o[1]] * ev.lc[_mf_first_at(offs, o, tr)]
    return _mf_signed(b, offs, Val(Dim))
end
