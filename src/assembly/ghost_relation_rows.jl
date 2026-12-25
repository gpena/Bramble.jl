# ghost_relation_rows.jl

# The rows of the boundary relations on the padded grid, one per eliminated ghost
# (`_relation_rows`), the one-sided corner rows and `_assemble_relation`. The closure that
# solves these rows is in ghost_closure_solve.jl. The parsing of the relations stays in
# ghost_relations.jl.

# --- The relation rows --------------------------------------------------------------- #

# The facet operator equal to `v` on every facet: the test side of the data's row.
@inline function _facet_identity(v::LazyOp{D}) where {D}
    return _facet_operator(Val(ntuple(_ -> ntuple(_ -> false, Val(D)), Val(D))),
        ntuple(_ -> (v, v), Val(D)))
end

# The rows of the relations of `rels` on the padded grid, one per ghost they eliminate,
# in ghost order: `R[k, :]` is the facet weight times the relation of ghost `ghosts[k]`'s
# facet at its node, and `b[k]` the weight times the data there (the weight alone, for data
# depending on time); `rel[k]` is the index in `rels` of that relation.
function _relation_rows(P::ScalarGridSpace, rels)
    R, b, ghosts, rel = _relation_rows(P, ((mesh(P), 0),), rels)
    return R, b, Int[g for (_, g) in ghosts], rel
end

# The same on a padded composite, `comps` holding each component's `GhostMesh` and the
# offset of its padded values: a relation of component `c` eliminates the ghosts of its
# facet in that component, and `ghosts[k]` is the pair `(c, g)`, ghost `g` of component `c`,
# component by component. The columns of `R` run over the whole padded composite. The rows
# on a facet of `onesided`, at a node it shares with another, read the other's ghosts
# through the one-sided difference along the facet (`_one_sided_corner!`).
function _relation_rows(P, comps::Tuple, rels::Tuple; onesided = ())
    T = eltype(P)
    isempty(rels) && return spzeros(T, 0, ndofs(P)), T[], Tuple{Int, Int}[], Int[]
    ghosts, rel = Tuple{Int, Int}[], Int[]
    keys = map(r -> (r.c, r.d, r.s), rels)
    _relation_ghosts!(ghosts, rel, comps, keys)
    blocks = map(r -> _assemble_relation(P, r), rels)
    rows, cols, vals = Int[], Int[], promote_type(map(x -> eltype(first(x)), blocks)...)[]
    # Room for every entry, reserved before the first push: Enzyme's reverse mode loses the
    # entry of a `push!` that grows `vals` (#1180, 1180_push_growth.md). The bound is the
    # row entries plus three per (row, one-sided facet, component).
    n = 0
    for (k, (c, g)) in enumerate(ghosts)
        _, i = _ghost_column(comps, c, g)
        _, d, s = keys[rel[k]]
        n += length(nzrange(first(blocks[rel[k]]), i))
        _facet_name(d, s) in onesided && (n += 3 * length(onesided) * length(comps))
    end
    sizehint!(rows, n), sizehint!(cols, n), sizehint!(vals, n)
    Tb = promote_type(eltype(vals), map(x -> eltype(last(x)), blocks)...)
    b = fill!(Vector{Tb}(undef, length(ghosts)), zero(Tb))
    for (k, (c, g)) in enumerate(ghosts)
        Rt, bF = blocks[rel[k]]
        I, i = _ghost_column(comps, c, g)
        start = length(rows) + 1
        for q in nzrange(Rt, i)
            push!(rows, k)
            push!(cols, rowvals(Rt)[q])
            push!(vals, nonzeros(Rt)[q])
        end
        _, d, s = keys[rel[k]]
        _facet_name(d, s) in onesided &&
            _one_sided_corner!(rows, cols, vals, start, k, comps, I, d, onesided)
        b[k] = bF[i]
    end
    return sparse(rows, cols, vals, length(ghosts), ndofs(P)), b, ghosts, rel
end

# The node `I` of ghost `g` of component `c` of `comps` and its column on the padded
# composite.
@inline function _ghost_column(comps::Tuple, c::Int, g::Int)
    G, offset = comps[c]
    I = first(boundary_node(G, g))
    return I, offset + LinearIndices(npoints(G, Tuple))[padded_index(G, I)]
end

# Pushes to `ghosts` and `rel` the ghosts of each component of `comps` that a relation of
# `keys` eliminates. Inactive to Enzyme: it reads only meshes and relation keys and writes
# integer vectors, and with a datum or a Robin coefficient that depends on the parameter
# Enzyme's reverse stopped on its loop over two components, as on `_composite_structure`'s
# (#1515). The values (`blocks`, `R`, `b`) stay active in `_relation_rows`.
function _relation_ghosts!(ghosts, rel, comps::Tuple, keys::Tuple)
    for (c, (G, _)) in enumerate(comps), g in 1:nghosts(G)

        _, d, side = boundary_node(G, g)
        i = findfirst(k -> k[1] == c && k[2] == d && _GHOST_SIDES[k[3]] === side, keys)
        i === nothing || (push!(ghosts, (c, g)); push!(rel, i))
    end
    return nothing
end
EnzymeRules.inactive(::typeof(_relation_ghosts!), args...) = nothing

# The row `k`, its entries `start:end` of `(rows, cols, vals)`, of a relation on a facet of
# axis `d` at its node `I`: on each other facet of `facets` that `I` lies on, the row's
# entries at that facet's ghosts beyond `I`, one per component, move to the three physical
# nodes along the facet, by the quadratic through them extrapolated to the ghost
# (`_one_sided_weights`). The centred difference along the facet, `(u_g − u₁) / (x_g − x₁)`
# with the ghost `g` mirroring the first neighbour `1` about the node, then reads the
# derivative of that quadratic at the node: the one-sided difference into the domain,
# second order on the non-uniform spacing.
function _one_sided_corner!(rows, cols, vals, start::Int, k::Int, comps::Tuple,
        I::CartesianIndex{D}, d::Int, facets) where {D}
    n = npoints(physical_mesh(first(first(comps))), Tuple)
    for e in 1:D, t in 1:2

        e != d && I[e] == (t == 1 ? 1 : n[e]) && _facet_name(e, t) in facets || continue
        n[e] >= 3 || _throw_corner_axis_too_short(_facet_name(e, t), e, n[e])
        step = CartesianIndex(ntuple(a -> a == e ? (t == 1 ? -1 : 1) : 0, Val(D)))
        _one_sided_corners!(rows, cols, vals, start, k, comps, I, e, t, step)
    end
    return nothing
end

# `_one_sided_corner!` on the facet `(e, t)` for each component of `comps`: a component
# with ghosts there moves the row's entry at its ghost `step` beyond `I` onto its three
# nodes along axis `e`.
function _one_sided_corners!(rows, cols, vals, start, k, comps::Tuple, I, e, t, step)
    for (G, offset) in comps
        has_ghosts(G, e, _GHOST_SIDES[t]) || continue
        plin = LinearIndices(npoints(G, Tuple))
        J = padded_index(G, I)
        ghost = offset + plin[J + step]
        v = zero(eltype(vals))
        for q in start:lastindex(cols)
            cols[q] == ghost && (v += vals[q]; vals[q] = zero(v))
        end
        if !iszero(v)
            x = host_points(_padded(G)(e))
            at(m) = J[e] + m * step[e]
            w = _one_sided_weights(x[at(1)], x[at(0)], x[at(-1)], x[at(-2)])
            for m in 0:2
                push!(rows, k), push!(cols, offset + plin[J - m * step])
                push!(vals, v * w[m + 1])
            end
        end
    end
    return nothing
end

# The weights at the nodes `x₀`, `x₁`, `x₂` of the quadratic through them, evaluated at `x`:
# the one-sided second-order difference of a corner, as `_one_sided_corner!` applies them,
# and the facet rule's extrapolation to a ghost (`_extrapolated`, ghost_stencil_rules.jl).
@inline function _one_sided_weights(x, x₀, x₁, x₂)
    return ((x - x₁) * (x - x₂) / ((x₀ - x₁) * (x₀ - x₂)),
        (x - x₀) * (x - x₂) / ((x₁ - x₀) * (x₁ - x₂)),
        (x - x₀) * (x - x₁) / ((x₂ - x₀) * (x₂ - x₁)))
end

@noinline function _throw_corner_axis_too_short(name::Symbol, e::Int, n::Int)
    throw(
        ArgumentError(
        "the relations on :$name and on a facet it meets each read several components " *
        "(tractions), so at their corner each reads the other's ghosts through a " *
        "one-sided difference over three nodes along axis $e, which has $n. Use a mesh " *
        "with at least three nodes along axis $e.",
    ),
    )
end

# The relation's rows and data on the nodes of its facet, assembled by forms on the padded
# space and transposed, so each node's row is a column. Data depending on time give the
# facet weights instead; `L` multiplies the data at each time by them.
# The forms are `inner_Γ(op, v; markers = (name,))` and `inner_Γ(data, …)`. The facet's
# mask is a constant (`_at_facet`, `_relation_mask`), so each form infers. Because a
# resolved mask skips the label check of `form` (`_resolved_inner`), this function checks
# the facet's reach itself, on the padded mesh.
function _assemble_relation(P::ScalarGridSpace{D}, r::_FacetRelation) where {D}
    op = r.op
    data = _is_time_relation(r) ? one(eltype(P)) : r.data
    return _at_facet(Val(D), r.d, r.s) do name, d, s
        _check_facet_reach(mesh(P), _reads_ghosts(op)[_val(d)], _val(d), _val(s),
            (_facet_component(op, d, s),))
        mask = _relation_mask(d, s, Val(D))
        R = assemble(form(P, P, (u, v) -> _facet_inner(mask, op, v)))
        b = assemble(form(P, v -> _facet_inner(mask, data, _facet_identity(v))))
        return sparse(transpose(R)), b
    end
end

# The mask of `markers = (name,)` for the facet `(d, s)` it names, resolved without
# reading the mesh: a relation's facet is the whole coordinate face (`_find_face`), so its
# mask is the face's, `_face_mask(Val(D), (name,))`, built from the constants `d` and `s`
# so that it folds.
@inline function _relation_mask(::Val{d}, ::Val{s}, ::Val{D}) where {d, s, D}
    return Val(ntuple(e -> (e == d && s == 1, e == d && s == 2), Val(D)))
end

# On a padded composite, tested against the component `r.c` whose ghosts the relation is
# attached to: the sum of one `inner_Γ` per component the relation reads.
function _assemble_relation(P::CompositeGridSpace{N},
        r::_FacetRelation{<:FacetOperator{D}}) where {N, D}
    op, data = r.op, r.data
    return _at_facet(Val(D), r.d, r.s) do name, a, b
        return _at_index(ntuple(Val, Val(N)), r.c) do c
            R = _relation_matrix(P, op, a, b, name, c)
            mask = _relation_mask(a, b, Val(D))
            F = assemble(form(P,
                v -> _facet_inner(mask, data, _facet_identity(v(_val(c))))))
            return sparse(transpose(R)), F
        end
    end
end
