# ghost_closure_solve.jl

# The closure of `constrained`: the constrained space, time data, Dirichlet values and the
# block solve that eliminates the ghosts. The parsing of the relations stays in
# ghost_relations.jl; the rows it solves come from ghost_relation_rows.jl.

# --- The closure --------------------------------------------------------------------- #

# Whether the relations have data depending on time is read off their types
# (`_any_time`), so each call builds one type of space: a static one, or one storing
# `_TimeData`.
function _constrained_space(Wₕ::GhostGridSpace, rels::Tuple, drels::Tuple)
    P = padded_space(Wₕ)
    G = mesh(P)
    key(r) = (r.d, r.s)
    ghosted(r) = has_ghosts(G, r.d, _GHOST_SIDES[r.s])
    _check_dirichlet_orphans(ghosted, key, map(key, rels), drels)
    R, b, ghosts, rel = _relation_rows(P, rels)
    fixed, g, order, owner = _dirichlet_values(G, drels, eltype(P))
    keep = _kept_points(G, ghosts, fixed)
    T = eltype(P)
    be = backend(P)
    # `d` keeps the type of the relations' data: a `Dual` or complex value widens it, and
    # `E` the type of their operators' coefficients (a `Dual` Robin `β * u + ∂ₙ(u)`).
    S = _closure_data_eltype(T, promote_type(eltype(b), eltype(g)))
    if !_any_time(rels) && !_any_time(drels)
        E, d, _ = _relation_closure(G, R, b, ghosts, keep, fixed, g)
        return GhostGridSpace(P, _closure_matrix(be, _closure_data_eltype(T, eltype(E)), E),
            _closure_data(be, _closure_data_eltype(S, eltype(d)), d), nothing, Wₕ.physical)
    end
    timed = map(_is_time_relation, rels)
    w = map(k -> timed[rel[k]] ? b[k] : one(eltype(b)), eachindex(b))
    E, _, L = _relation_closure(G, R, b, ghosts, keep, fixed, g, (w, order))
    td = _time_data(be, T, S, G, L, rels, drels, b, ghosts, rel, g, order, owner)
    d = _backend_vector(be, eltype(td.g), size(E, 1))
    W = GhostGridSpace(P, _closure_matrix(be, _closure_data_eltype(T, eltype(E)), E), d, td, Wₕ.physical)
    _lift_affine!(d, W, zero(real(T)))      # the stored `d` is `d(0)`
    return W
end

# The closure of the padded composite `P` under the ghost relations `rels` and the
# Dirichlet ones `drels`, `comps` each component's `GhostMesh` and padded offset: the rows,
# kept points and fixed points of every component, at its offset, solved together by the
# core below, so `E` couples two components wherever a relation does. The degrees of
# freedom are each component's, in the order `constrained` gives it alone, one after the
# other.
function _composite_closure(P::CompositeGridSpace, comps::Tuple{Vararg{Any, N}},
        rels::Tuple, drels::Tuple) where {N}
    key(r) = (r.c, r.d, r.s)
    ghosted(r) = has_ghosts(first(comps[r.c]), r.d, _GHOST_SIDES[r.s])
    _check_dirichlet_orphans(ghosted, key, map(key, rels), drels)
    several = map(r -> _relation_component(r.op, r.d, r.s, r.name) == 0, rels)
    rnames = map(r -> r.name, rels)
    multi = unique!(Symbol[rnames[i] for i in eachindex(rnames) if several[i]])
    R, b, ghosts, _ = _relation_rows(P, comps, rels; onesided = multi)
    parts = map(c -> _dirichlet_values(first(comps[c]), drels, eltype(P), c),
        ntuple(identity, Val(N)))
    keep, fixed, gpts, names, owner = _composite_structure(ndofs(P), comps, ghosts,
        map(first, parts))
    gs = map(x -> x[2], parts)
    E, d, _ = _relation_closure(gpts, names, R, b, keep, fixed, vcat(gs...);
        comps = owner)
    return E, d
end

# The index sets of the composite closure, from each component's fixed points `fixeds`:
# the kept points, the fixed mask over the `n` padded values, and the eliminated ghosts'
# padded points, relation names and components. Integers, booleans and symbols only, so it
# is inactive to Enzyme, whose reverse, left to differentiate its loop, stops with an
# `EnzymeInternalError` at three components (#1508); the Dirichlet values and the rows stay
# active in `_composite_closure`.
# #1508 upstream: EnzymeAD/Enzyme.jl#3701
function _composite_structure(n::Int, comps::Tuple, ghosts::Vector{Tuple{Int, Int}},
        fixeds::Tuple)
    fixed, keep = falses(n), Int[]
    for (c, (G, offset)) in enumerate(comps)
        f = fixeds[c]
        own = Int[k for (j, k) in ghosts if j == c]
        append!(keep, offset .+ _kept_points(G, own, f))
        fixed[offset .+ eachindex(f)] .= f
    end
    gpts = Int[comps[c][2] + LinearIndices(npoints(first(comps[c]), Tuple))[
                   _ghost_point(first(comps[c]), k)] for (c, k) in ghosts]
    names = Symbol[_relation_name(first(comps[c]), k) for (c, k) in ghosts]
    owner = Int[c for (c, _) in ghosts]
    return keep, fixed, gpts, names, owner
end
EnzymeRules.inactive(::typeof(_composite_structure), args...) = nothing

# Each Dirichlet relation `r` of `drels` on a ghosted facet (`ghosted(r)`) needs a ghost
# relation there: `keys` holds `key(q)` of each ghost relation `q`, its facet (and its
# component, on a composite).
function _check_dirichlet_orphans(ghosted::F, key::K, keys::Tuple,
        drels::Tuple) where {F, K}
    map(drels) do r
        ghosted(r) && !(key(r) in keys) && _throw_dirichlet_orphan_ghosts(r.name)
        return nothing
    end
    return nothing
end

# The record of `d(t) = L g(t)`: the sources are the eliminated ghosts (`1:m`, in the order
# of `ghosts`), then the fixed points in `order`. `g` starts with the static values, the
# facet-weighted data `b[k]` of a static relation and the value of a static Dirichlet datum;
# each relation with data depending on time gets a group of its sources, which are
# contiguous: a facet's ghosts follow one another, and so do the points a Dirichlet
# relation fixes first. The buffers take `S`, the static data's type, widened by each
# group's value at `t = 0` (`_group_eltype`), so a `Dual` or complex datum in time fits.
function _time_data(be, ::Type{T}, ::Type{S}, G::GhostMesh, L::SparseMatrixCSC, rels,
        drels, b, ghosts, rel, gfix, order, owner) where {T, S}
    Ωₕ = physical_mesh(G)
    m = length(ghosts)
    timed, dtimed = map(_is_time_relation, rels), map(_is_time_relation, drels)
    ghost_groups = _time_groups(rels, 1) do r, i
        ks = findall(==(i), rel)
        pts = [point(Ωₕ, first(boundary_node(G, ghosts[k]))) for k in ks]
        return _time_group(be, r.data, pts, isempty(ks) ? 1 : first(ks))
    end
    pin = CartesianIndices(npoints(G, Tuple))
    phys = first(physical_indices(G)) - oneunit(first(pin))
    fixed_groups = _time_groups(drels, 1) do r, i
        qs = findall(==(i), owner)
        pts = [point(Ωₕ, pin[order[q]] - phys) for q in qs]
        return _time_group(be, r.data, pts, m + (isempty(qs) ? 1 : first(qs)))
    end
    groups = (ghost_groups..., fixed_groups...)
    Sg = _closure_data_eltype(S, _group_eltype(S, groups, zero(real(T))))
    g = zeros(Sg, m + length(order))   # the static data, 0 at the sources in time
    for k in 1:m
        timed[rel[k]] || (g[k] = b[k])
    end
    for (q, p) in enumerate(order)
        dtimed[owner[q]] || (g[m + q] = gfix[p])
    end
    # `L` reads the facet weights `w`, whose vector a `Dual` or complex static datum widens.
    TL = _closure_data_eltype(T, eltype(L))
    Lt = sparse(transpose(SparseMatrixCSC{TL, Int}(L)::SparseMatrixCSC{TL, Int}))
    stored(x) = copyto!(_backend_vector(be, eltype(x), length(x)), x)
    return _TimeData(groups, stored(SparseArrays.getcolptr(Lt)), stored(rowvals(Lt)),
        stored(nonzeros(Lt)), stored(g), stored(g))
end

# `S` promoted with the type of each group's values: the type inferred for the datum, its
# `Union` members promoted, so a datum that is `0.0` at some points or times and a `Dual`
# at others widens it, and the type of its value at `t` at its first point (read on the
# host, whatever the backend), which alone counts where inference gives an abstract type.
# A group without points adds nothing.
@inline _group_eltype(::Type{S}, ::Tuple{}, t) where {S} = S
@inline function _group_eltype(::Type{S}, groups::Tuple, t) where {S}
    grp = first(groups)
    rest = _group_eltype(S, Base.tail(groups), t)
    isempty(grp.points) && return rest
    x = first(Array(grp.points))
    V = typeof(grp.f(x, t))
    R = _union_promoted(Base.promote_op(grp.f, typeof(x), typeof(t)))
    return promote_type(isconcretetype(R) ? R : V, V, rest)
end

_union_promoted(R::Union) = promote_type(_union_promoted(R.a), _union_promoted(R.b))
_union_promoted(R::Type) = R

# `f(r, i)` for each relation `r` of `rels` with data depending on time, `i` its index in
# `rels`, as a tuple: unrolled, so each group keeps its datum's type. A relation that fixes
# no point gets a group without points, which writes nothing.
@inline _time_groups(f::F, ::Tuple{}, i::Int) where {F} = ()
@inline function _time_groups(f::F, rels::Tuple, i::Int) where {F}
    rest = _time_groups(f, Base.tail(rels), i + 1)
    r = first(rels)
    return _is_time_relation(r) ? (f(r, i), rest...) : rest
end

function _time_group(be, f, pts::Vector, first::Int)
    return _TimeGroup(f, copyto!(_backend_vector(be, eltype(pts), length(pts)), pts), first)
end

# The padded points the Dirichlet relations fix, as a mask over the padded grid, and their
# values: the data at each physical node of the facet, `data(point(Ωₕ, I))` as `dirichlet`
# evaluates it (at `t = 0` for data depending on time). A node of two such facets (a
# corner) takes the first value, and the second must agree with it to a relative `√eps` of
# the larger of the two, plus `10 eps` of the largest datum of all, so that a rounding zero
# (`sin(π x)` at `x = 1`) meets an exact one. `order` lists the fixed points as first
# fixed, and `owner` the index in `drels` of the relation that fixed each. On a composite,
# `comp ≠ 0` keeps the relations of that component alone.
function _dirichlet_values(G::GhostMesh{D}, drels::Tuple, ::Type{T},
        comp::Int = 0) where {D, T}
    Ωₕ = physical_mesh(G)
    plin = LinearIndices(npoints(G, Tuple))
    n = npoints(Ωₕ, Tuple)
    t0 = zero(real(T))
    raw = map(drels) do r
        k = r.s == 1 ? 1 : n[r.d]
        on = comp == 0 || r.c == comp
        nodes = CartesianIndices(ntuple(e -> !on ? (1:0) : e == r.d ? (k:k) : (1:n[e]),
            Val(D)))
        return vec(Int[plin[padded_index(G, I)] for I in nodes]),
        vec([_datum(r.data, point(Ωₕ, I), t0) for I in nodes])
    end
    # Promote over the values' own types: a datum mixing `0` and `1.0` gives a
    # `Vector{Real}`, whose `eltype` would leave `S = Real` (gpena/Bramble.jl#890).
    S = mapreduce(x -> mapreduce(typeof, promote_type, last(x); init = T), promote_type,
        raw; init = T)
    chunks = map(x -> (first(x), convert(Vector{S}, last(x))), raw)
    names, timed = map(r -> r.name, drels), map(_is_time_relation, drels)
    fixed = falses(length(plin))
    g = fill!(Vector{S}(undef, length(plin)), zero(S))
    first_name = Vector{Symbol}(undef, length(plin))
    zr = zero(real(S))
    floor = 10 * eps(real(S)) *
            maximum(map(x -> maximum(abs, Iterators.filter(isfinite, last(x)); init = zr),
                    chunks); init = zr)
    order, owner, first_rel = Int[], Int[], zeros(Int, length(plin))
    for i in eachindex(chunks)
        pts, vals = chunks[i]
        name = names[i]
        for (p, v) in zip(pts, vals)
            if fixed[p]
                isequal(g[p], v) && continue
                j = first_rel[p]
                isfinite(g[p]) || _throw_dirichlet_not_finite(names[j], timed[j], g[p])
                isfinite(v) || _throw_dirichlet_not_finite(name, timed[i], v)
                abs(g[p] - v) <= sqrt(eps(real(S))) * max(abs(g[p]), abs(v)) + floor ||
                    _throw_dirichlet_disagree(first_name[p], name, g[p], v)
            else
                fixed[p], g[p], first_name[p], first_rel[p] = true, v, name, i
                push!(order, p), push!(owner, i)
            end
        end
    end
    return fixed, g, order, owner
end

# Two equal values agree, `Inf` included; a value that is not finite and differs from the
# other cannot be compared, so the datum itself is named.
@noinline function _throw_dirichlet_not_finite(name::Symbol, timed::Bool, v)
    when = timed ? " at t = 0, where constrained evaluates it" : ""
    throw(
        ArgumentError(
        "the Dirichlet datum on :$name is not finite$when ($v) at a node it shares " *
        "with another Dirichlet facet, so the two cannot be checked to agree there. Give " *
        "data that are finite at the corners of their facets.",
    ),
    )
end

# The ghosts of a ghosted facet whose nodes `u => g` fixes would be unknowns that no
# equation reads: the fixed nodes' rows are gone and no relation solves for them.
@noinline function _throw_dirichlet_orphan_ghosts(name::Symbol)
    throw(
        ArgumentError(
        "the facet :$name carries ghosts and only the Dirichlet relation `u => g`, so its " *
        "ghosts would be unknowns that no equation reads (a singular system). Drop :$name " *
        "from `gridspace(Ωₕ; ghosts = ...)`, or give it a ghost relation as well, such as " *
        "`:$name => ∂ₙ(u) => h` or `:$name => ∂ₙₙ(u) => h`.",
    ),
    )
end

@noinline function _throw_dirichlet_disagree(a::Symbol, b::Symbol, ga, gb)
    throw(
        ArgumentError(
        "the Dirichlet relations on :$a and :$b give a node they share (a corner) the " *
        "values $ga and $gb. Give data that agree where the facets meet.",
    ),
    )
end

# The padded points of the degrees of freedom that remain: the physical nodes no Dirichlet
# relation fixes, then the ghosts no relation eliminates, in the order of the ghost space.
function _kept_points(G::GhostMesh{D}, ghosts::Vector{Int}, fixed::BitVector) where {D}
    plin = LinearIndices(npoints(G, Tuple))
    keep = Int[plin[J] for J in physical_indices(G) if !fixed[plin[J]]]
    eliminated = falses(nghosts(G))
    eliminated[ghosts] .= true
    for g in 1:nghosts(G)
        eliminated[g] || push!(keep, plin[_ghost_point(G, g)])
    end
    return keep
end

@inline function _ghost_point(G::GhostMesh{D}, g::Int) where {D}
    I, d, side = boundary_node(G, g)
    step = side === :min ? -1 : 1
    return padded_index(G, I) + CartesianIndex(ntuple(e -> e == d ? step : 0, Val(D)))
end

# `u_pad = E u + d`: a kept point copies its degree of freedom, a fixed point holds its
# Dirichlet value `g`, and the eliminated ghosts solve `C u_g = b − B u − R_fixed g`, `C`
# their columns of the rows and `B` the kept ones. `C` couples only the ghosts of one node,
# so it is solved block by block, each block's rows of `B` with its own LU.
# With `sources = (w, order)` it also returns `L`, `d = L g` for the sources `g` of
# `_time_data`: column `k` of `L` is the solve for `b = w[k] e_k`, column `m + q` the solve
# for `b = −R[:, p]` plus the 1 at `p = order[q]`; otherwise `L` is `nothing`.
function _relation_closure(G::GhostMesh, R::SparseMatrixCSC, b::AbstractVector, ghosts::AbstractVector, keep,
        fixed::BitVector, g::AbstractVector, sources = nothing)
    plin = LinearIndices(npoints(G, Tuple))
    gpts = Int[plin[_ghost_point(G, k)] for k in ghosts]
    names = Symbol[_relation_name(G, k) for k in ghosts]
    return _relation_closure(gpts, names, R, b, keep, fixed, g, sources)
end

# The closure on index sets alone, as a padded composite gives them: the eliminated ghosts'
# padded points `gpts`, the names of their relations, for the refusals, and the kept points.
# On a composite, `comps` holds the component of each eliminated ghost: a row may read
# other components' ghosts and none of its own (a traction attached to a component whose
# normal derivative it does not read), so only each block as a whole must be nonsingular.
# A scalar space's row must read its own ghost.
function _relation_closure(gpts::Vector{Int}, names::Vector{Symbol}, R::SparseMatrixCSC,
        b::AbstractVector, keep, fixed::BitVector, g::AbstractVector, sources = nothing;
        comps::Union{Nothing, Vector{Int}} = nothing)
    Npad = size(R, 2)
    m, n = length(gpts), length(keep)
    gpos = zeros(Int, Npad)
    kpos = zeros(Int, Npad)
    gpos[gpts] .= 1:m
    kpos[keep] .= 1:n
    bg = Vector{promote_type(eltype(b), eltype(R), eltype(g))}(b)
    Ci, Cj, Cv = Int[], Int[], eltype(R)[]
    Bi, Bj, Bv = Int[], Int[], eltype(R)[]
    Fi, Fj, Fv = Int[], Int[], eltype(R)[]   # `−R_fixed`, by fixed point
    for p in 1:Npad, q in nzrange(R, p)

        v = nonzeros(R)[q]
        iszero(v) && continue
        k = rowvals(R)[q]
        if gpos[p] != 0
            push!(Ci, k), push!(Cj, gpos[p]), push!(Cv, v)
        elseif kpos[p] != 0
            push!(Bi, k), push!(Bj, kpos[p]), push!(Bv, -v)
        elseif fixed[p]
            bg[k] -= v * g[p]
            push!(Fi, k), push!(Fj, p), push!(Fv, -v)
        else
            _throw_relation_reads_absent(names[k])
        end
    end
    C = sparse(Ci, Cj, Cv, m, m)
    if comps === nothing
        for k in 1:m
            iszero(C[k, k]) && _throw_relation_misses_ghost(names[k])
        end
    end
    Bt = sparse(Bj, Bi, Bv, n, m)            # the rows of `B` as columns
    Ei, Ej, Ev, dg = _block_solve(names, C, Bt, bg, comps)
    rows = vcat(keep, gpts[Ei])
    cols = vcat(1:n, Ej)
    vals = vcat(ones(eltype(Ev), n), Ev)
    Td = promote_type(eltype(dg), eltype(g))
    d = fill!(Vector{Td}(undef, Npad), zero(Td))
    d[gpts] .= dg
    d[fixed] .= g[fixed]
    L = _affine_map(names, C, gpts, Fi, Fj, Fv, Npad, sources)
    return sparse(rows, cols, vals, Npad, n), d, L
end

_affine_map(names, C, gpts, Fi, Fj, Fv, Npad, ::Nothing) = nothing
function _affine_map(names::Vector{Symbol}, C::SparseMatrixCSC, gpts, Fi, Fj, Fv, Npad::Int,
        (w, order)::Tuple)
    m, nf = size(C, 1), length(order)
    src = zeros(Int, Npad)
    src[order] .= m .+ (1:nf)
    St = sparse(vcat(1:m, src[Fj]), vcat(1:m, Fi), vcat(w, Fv), m + nf, m)
    Li, Lj, Lv, _ = _block_solve(names, C, St, zeros(eltype(St), m))
    return sparse(vcat(gpts[Li], order), vcat(Lj, m .+ (1:nf)),
        vcat(Lv, ones(eltype(Lv), nf)), Npad, m + nf)
end

@inline function _relation_name(G::GhostMesh, g::Int)
    _, d, side = boundary_node(G, g)
    return _facet_name(d, _ghost_side(side))
end

# `C \ B` and `C \ b`, block by block: the blocks are the connected sets of ghosts the rows
# couple, at most one per node of the mesh, so each is a small dense LU solve on the
# columns its rows of `B` touch. The result is the triplets `(k, j, v)` of the ghosts' rows
# of `E` and the ghosts' `d`. A solve, not a multiplication by an inverse: on a block near
# singularity (a nearly singular `K`) the inverse leaves the relations unsatisfied.
# `names[k]` is the relation of ghost `k`, which a singular block names, with, on a
# composite, the components of its ghosts.
function _block_solve(names::Vector{Symbol}, C::SparseMatrixCSC, Bt::SparseMatrixCSC, b,
        comps::Union{Nothing, Vector{Int}} = nothing)
    m = size(C, 1)
    root = collect(1:m)
    find(k) = (while root[k] != k
            root[k] = root[root[k]]
            k = root[k]
        end; k)
    for j in 1:m, q in nzrange(C, j)

        a, c = find(rowvals(C)[q]), find(j)
        a == c || (root[max(a, c)] = min(a, c))
    end
    members = Dict{Int, Vector{Int}}()
    for k in 1:m
        push!(get!(members, find(k), Int[]), k)
    end
    T = promote_type(eltype(C), eltype(Bt))
    rows, cols, vals = Int[], Int[], T[]
    Tg = promote_type(eltype(C), eltype(b))
    dg = fill!(Vector{Tg}(undef, m), zero(Tg))
    for idx in values(members)
        if length(idx) == 1
            k = only(idx)
            c = C[k, k]
            iszero(c) && _throw_singular_block(names, comps, idx)
            for q in nzrange(Bt, k)
                push!(rows, k), push!(cols, rowvals(Bt)[q]), push!(vals, nonzeros(Bt)[q] / c)
            end
            dg[k] = b[k] / c
            continue
        end
        Cb = Matrix(C[idx, idx])
        js = sort!(unique!(reduce(vcat, (rowvals(Bt)[nzrange(Bt, k)] for k in idx))))
        Bb = zeros(T, length(idx), length(js))
        for (a, k) in enumerate(idx), q in nzrange(Bt, k)

            Bb[a, searchsortedfirst(js, rowvals(Bt)[q])] = nonzeros(Bt)[q]
        end
        X, x, ok = _dense_block_solve(Cb, Bb, b[idx])
        ok || _throw_singular_block(names, comps, idx)
        for (c, j) in enumerate(js), (a, k) in enumerate(idx)

            push!(rows, k), push!(cols, j), push!(vals, X[a, c])
        end
        dg[idx] .= x
    end
    return rows, cols, vals, dg
end

# `Cb \ Bb`, `Cb \ bb` and whether `_nonsingular` passes the block, on one LU of the dense
# block `Cb`. A singular block solves nothing and returns empty arrays of the solutions'
# types with `false`. A function of its own so that Enzyme, which has no derivative for
# LAPACK's `getrf`, reaches the block through the rules of
# ext/BrambleEnzymeExt/relations.jl.
function _dense_block_solve(Cb, Bb, bb)
    F = lu(Cb; check = false)
    if !_nonsingular(F, Cb)
        T = typeof(oneunit(eltype(Bb)) / oneunit(eltype(F)))
        Tb = typeof(oneunit(eltype(bb)) / oneunit(eltype(F)))
        return similar(Bb, T, 0, 0), similar(bb, Tb, 0), false
    end
    return F \ Bb, F \ bb, true
end

# A block whose smallest pivot is at the level of rounding is singular: a singular `K`
# leaves one of that size rather than an exact zero. The pivots are judged on the block
# with each row, then each column, scaled to a largest entry of one, since the facet
# weights and spacings scale rows and columns by the mesh's aspect alone.
function _nonsingular(F, Cb::AbstractMatrix)
    F.info == 0 || return false
    S = Cb ./ maximum(abs, Cb; dims = 2)
    S = S ./ maximum(abs, S; dims = 1)
    Fs = lu(S; check = false)
    Fs.info == 0 || return false
    tol = 1000 * size(S, 1) * eps(real(eltype(S)))
    return all(i -> abs(Fs.U[i, i]) > tol, axes(S, 1))
end

@noinline function _throw_relation_misses_ghost(name::Symbol)
    throw(
        ArgumentError(
        "the relation on :$name does not read the ghost of :$name (a zero coefficient on " *
        "the normal derivative, or an operator such as jumpₙ that stays inside), so it " *
        "cannot be solved for it. Give the relation a nonzero normal-derivative term, " *
        "such as α * u + β * ∂ₙ(u) with β ≠ 0.",
    ),
    )
end

_throw_singular_block(names, ::Nothing, idx) = _throw_singular_corner(names[idx])
function _throw_singular_block(names, owner::Vector{Int}, idx)
    order = (:xmin, :xmax, :ymin, :ymax, :zmin, :zmax)
    facets = sort!(unique(names[idx]); by = f -> findfirst(==(f), order))
    return _throw_composite_singular(facets, sort!(unique(owner[idx])))
end

function _component_list(cs::Vector{Int})
    length(cs) == 1 && return "component $(only(cs))"
    return "components $(join(cs, ", ", " and "))"
end

@noinline function _throw_composite_singular(facets, cs)
    names = join((":$s" for s in facets), " and ")
    throw(
        ArgumentError(
        "the relations on $names cannot be solved for the ghosts of " *
        "$(_component_list(cs)) at a node: their block is singular, the relations " *
        "reading those ghosts in fewer independent combinations than there are ghosts " *
        "(two relations of a facet that agree there, or none reading a component's " *
        "ghost). Give each component a relation whose rows read its ghost independently " *
        "of the others, such as `∂ₙ(u(i))`, or a traction Σⱼ ∂ₙ(u(j); K = Kᵢⱼ) with " *
        "Kᵢᵢ[d, d] ≠ 0 on the facet of axis d.",
    ),
    )
end

@noinline function _throw_singular_corner(names)
    facets = join((":$s" for s in unique(names)), " and ")
    throw(
        ArgumentError(
        "the relations on $facets cannot be solved together for the ghosts of a corner " *
        "node: their block is singular, as it is for a singular conormal tensor K in " *
        "∂ₙ(u; K). Use a nonsingular K, or drop the tangential terms of one relation.",
    ),
    )
end

@noinline function _throw_relation_reads_absent(name::Symbol)
    throw(
        ArgumentError(
        "the relation on :$name reads a padded corner point, which is no node and no " *
        "ghost. Write the relation with operators that read only the facet's own ghosts " *
        "and the physical nodes.",
    ),
    )
end
