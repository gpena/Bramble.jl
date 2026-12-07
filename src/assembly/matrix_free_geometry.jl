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

