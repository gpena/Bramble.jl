# ghost_relations.jl: `constrained`, the ghost space whose ghosts are tied to boundary
# relations written `operator => data`, one per facet. This file holds `constrained` and the
# parsing of the relations; their rows are in ghost_relation_rows.jl, and the closure and the
# block solve in ghost_closure_solve.jl.
#
# `constrained(Wₕ, u -> (:xmin => α * u + β * ∂ₙ(u) => g, …))` calls the lambda once with
# the trial placeholder of the padded space. Each relation's operator is a facet operator
# (`∂ₙ`, `∂ₙₙ`, their sums with `u`), and its rows on the nodes of its facet are assembled
# by forms on the padded space, `inner_Γ(rel, v; markers = (F,))` and
# `inner_Γ(g, v; markers = (F,))`, so each row carries that facet's weight on both sides
# and the weight cancels when the row is solved for the ghost. A ghost's row reads its own
# ghost, physical nodes and, at a corner of the conormal `∂ₙ(u; K)`, the ghost of the other
# facet there: the eliminated ghosts couple in blocks (one entry per ghost, a 2×2 block at a
# 2D corner), each solved on its own, so the whole closure stays sparse.
#
# Data that depend on time, `(x, t) -> …`, leave `E` as it is and make `d` depend on time.
# `d` is linear in the data values at the related facet nodes and the Dirichlet nodes, so
# the same block solves give, once, the sparse `L` with `d(t) = L g(t)`, which the space
# stores with the points where `g` is read (`_TimeData`, in ghost_gridspace.jl).
#
# On a composite of ghost spaces, `constrained(C₁ × C₂, relations)` (ghost_composite.jl),
# a relation may read several components, as a traction `Σⱼ ∂ₙ(u(j); K = Kᵢⱼ)` does. One
# `inner_Γ` holds one trial component, so its rows are the sum of one form per component it
# reads (`_relation_pieces`). A facet's ghost relations are not keyed by component: each
# is attached to one component's ghosts (a facet with a relation reading several has one
# per component), and the rows of a node are solved together in its block, which must be
# nonsingular as a whole. At a node shared by two facets that each have a relation reading
# several components (a corner of two tractions), the rows of each facet read the other
# facet's ghosts through the one-sided difference along the facet (`_one_sided_corner!`),
# so each facet's corner rows read its own ghosts alone and the corner block splits in two:
# a joint block would be singular for isotropic tractions, whose shear relations are one
# equation there. A form on the result reads the ghosts of such a facet through its mixed
# differences by extrapolation from the nodes inward instead (the facet rule of
# stencil_eval.jl, `_multi_component_facets` in ghost_composite.jl), since read through the
# relation's tangential difference they made the reduced matrix unstable on cells stretched
# across the facet. The closure itself is the same.
#
# See also: `GhostGridSpace`, `FacetOperator`, `GhostBilinearForm`

"""
    constrained(Wₕ, relations) -> GhostGridSpace

The space `Wₕ`, built by `gridspace(Ωₕ; ghosts = ...)`, with the ghosts of some facets
eliminated through boundary relations. `relations` is a function of the unknown `u` that
returns one pair `facet => (operator => data)` per related facet, or a tuple of them:

```julia
Cₕ = constrained(Wₕ, u -> (:xmin => ∂ₙ(u) => 0.0,
    :xmax => 2.0 * u + 0.5 * ∂ₙ(u) => x -> exp(x[1])))
```

The operator is either `u` itself, a Dirichlet relation, or a facet operator that reads the
facet's ghost: [`∂ₙ`](@ref) (conormal `∂ₙ(u; K)` included), [`∂ₙₙ`](@ref), and their linear
combinations with `u`. The data is a number, a function of the point `x -> …`, or a
function of the point and the time `(x, t) -> …` (told apart by the methods it has). At
each node of the facet, a ghost relation is solved for the node's ghost; at a 2D corner
where two conormal relations read each other's ghost, the two are solved together. A
Dirichlet relation `:F => u => g` removes the nodes of `F` from the unknowns and fixes them
to `g`; its facet needs no ghosts, and if it has them it needs one ghost relation besides,
which solves for them. A ghosted facet without any relation keeps its ghosts as unknowns.

The degrees of freedom of the result are the physical nodes no Dirichlet relation fixes, in
the mesh's linear order, then the ghosts that remain unknowns, in the order of `Wₕ`. Its
closure `(E, d)` maps them to the padded values `E u + d`, where `d` carries the data. The
load of a pair whose trial space has `d ≠ 0` reads the bilinear form, so `assemble(a, l)`
builds the two together, its matrix `Eᵀ A E` symmetric when `A` is; `assemble(l)` alone
refuses a test space with `d ≠ 0`, which is exact when both sides are one space. Dirichlet
conditions can instead replace rows, `assemble(a, l; dirichlet, symmetrize)`, on a space
whose ghosts are all eliminated and none of whose nodes are fixed by `u => g`: its
unknowns are then the physical nodes, as on `gridspace(Ωₕ)`.

When some data depend on time, `E` stays the same and only `d` depends on time, `d(t)`.
[`lift`](@ref)`(Cₕ, u, t)` gives `E u + d(t)`; `lift(Cₕ, u)`, `lift(Cₕ)` and
`assemble(a, l)` refuse with an `ArgumentError`, as there is no single `d`, while `form`
and `assemble(a)`, which read `E` only, work as on a static space. A time-dependent problem
on such a space is posed through `semidiscretize`. `constrained` evaluates the data at
`t = 0`, so they must be defined there, and `closure(Cₕ)` gives `d(0)` as its `d`.
On a composite of ghost spaces, `constrained(C₁ × C₂, relations)` relates the components
together, a relation reading several of them (a traction) included: see
`constrained(::CompositeGridSpace, relations)`.

Dirichlet data in time that meet at a corner are checked to agree at `t = 0` only; the
corner then takes the first facet's datum at every `t`. Under `CpuPolyester` a datum that
closes over an array crosses each task whole and allocates on every evaluation; one that
closes over numbers only, or over nothing, allocates nothing.

Refused with an `ArgumentError`: a space without ghosts, an already constrained space, a
facet with two Dirichlet or two ghost relations, a ghost relation on a facet that carries
no ghosts, a ghosted facet with `u => g` and no ghost relation, a relation that does not
read its facet's ghost (`β = 0`, or a `jumpₙ` alone), two Dirichlet relations disagreeing
at a shared node, and a singular block at a corner (a singular `K`).

# Examples

```julia
Ωₕ = mesh(domain(interval(0.0, 1.0)), 11, false)
Wₕ = gridspace(Ωₕ; ghosts = :boundary)
Cₕ = constrained(Wₕ, u -> (:xmin => ∂ₙ(u) => 1.0, :xmax => u + ∂ₙ(u) => 2.0))
a = form(Cₕ, Cₕ, (u, v) -> inner₊(∇ₕ(u), ∇ₕ(v)))
l = form(Cₕ, v -> innerₕ(x -> 1.0, v))
A, F = assemble(a, l)

Dₕ = constrained(gridspace(Ωₕ; ghosts = (:xmax,)), u -> (:xmin => u => 0.0,
    :xmax => ∂ₙ(u) => x -> x[1]))  # 10 unknowns: the node at xmin is fixed

Tₕ = constrained(Wₕ, u -> (:xmin => ∂ₙ(u) => (x, t) -> sin(t), :xmax => u + ∂ₙ(u) => 2.0))
Bramble.lift(Tₕ, zeros(Bramble.ndofs(Tₕ)), 0.5)   # E u + d(0.5)
```

See also: [`gridspace`](@ref), [`∂ₙ`](@ref), [`∂ₙₙ`](@ref)
"""
function constrained(Wₕ::GhostGridSpace, relations)
    _check_unconstrained(Wₕ)
    P = padded_space(Wₕ)
    rels = _facet_relations(mesh(P), relations(trial_function(P)))
    return _constrained_space(Wₕ, _ghost_relations(rels), _dirichlet_relations(rels))
end

@noinline function constrained(Wₕ, relations)
    throw(
        ArgumentError(
        "constrained takes a space with ghosts, built by gridspace(Ωₕ; ghosts = ...); " *
        "got $(summary(Wₕ)). Build the space with the facets the relations need ghosted.",
    ),
    )
end

# The relations close the ghosts of the selection closure of `gridspace(Ωₕ; ghosts)`, which
# has one degree of freedom per physical node and per ghost and no affine part.
function _check_unconstrained(Wₕ::GhostGridSpace)
    G = mesh(padded_space(Wₕ))
    ndofs(Wₕ) == npoints(physical_mesh(G)) + nghosts(G) && iszero(Wₕ.d) &&
        !_is_time_dependent(Wₕ) && return nothing
    throw(
        ArgumentError(
        "constrained takes the space of gridspace(Ωₕ; ghosts = ...), and " *
        "$(sprint(show, Wₕ)) is already " *
        "constrained. Give every relation in one call on the unconstrained space.",
    ),
    )
end

# --- Parsing the relations ----------------------------------------------------------- #

# One parsed relation: the facet `(d, s)` (`s` 1 the minimum, 2 the maximum), its
# canonical name, the facet operator (the trial function itself for `u => g`), the data and
# the component it constrains (1 on a scalar space).
struct _FacetRelation{O, T}
    d::Int
    s::Int
    name::Symbol
    op::O
    data::T
    c::Int
end

_relation_pairs(p::Pair) = (p,)
_relation_pairs(t::Tuple) = t
_relation_pairs(x) = _throw_relation_shape(x)

# The relations as a tuple of `_FacetRelation`s, one per pair, each of its own concrete
# type, so that what `constrained` builds from them infers. Each is checked against those
# before it as it is parsed, on a tuple of their facets, which has one type throughout.
function _facet_relations(G::GhostMesh{D}, out) where {D}
    pairs = _relation_pairs(out)
    isempty(pairs) && _throw_relation_shape(out)
    keys = map(p -> _pair_key(Val(D), p, false), pairs)
    return _parse_in_order(p -> _facet_relation(G, p), pairs) do r, i
        any(j -> keys[j] == keys[i], 1:(i - 1)) &&
            _throw_facet_twice(r.name, _is_dirichlet(r))
        return nothing
    end
end

# Each pair parsed in order, `map` going from the first, and checked (`check(r, i)`) against
# the pairs before it, so the first error in the order of the pairs is the one reported.
@inline function _parse_in_order(check::C, parse::F, pairs::Tuple{Vararg{Any, N}}) where {C,
        F, N}
    return map(pairs, ntuple(identity, Val(N))) do p, i
        r = parse(p)
        check(r, i)
        return r
    end
end

# What two relations on one facet must not share, read off a pair without parsing it:
# `(d, s, dirichlet)`, with the component `c` first on a composite (`composite`), where only
# Dirichlet relations are keyed; `_NO_PAIR_KEY` for a pair that parses to no relation, a key
# of the same type, so the tuple of keys the parsing checks capture is concrete.
const _NO_PAIR_KEY = (-1, 0, 0, false)
@inline function _pair_key(::Val{D}, p::Pair{Symbol, <:Pair}, composite::Bool) where {D}
    face = _find_face(Val(D), first(p))
    face === nothing && return _NO_PAIR_KEY
    op = first(last(p))
    dirichlet = op isa Union{TrialFunction, IndexedTrialFunction}
    composite || return (0, face[1], face[2], dirichlet)
    op isa IndexedTrialFunction || return _NO_PAIR_KEY
    return (_component_index(op), face[1], face[2], true)
end
@inline _pair_key(::Val, p, ::Bool) = _NO_PAIR_KEY

@inline _is_dirichlet(r::_FacetRelation) = r.op isa Union{TrialFunction,
    IndexedTrialFunction}

# The ghost and the Dirichlet relations of a tuple of them: `_is_dirichlet` is decided by
# the type, so each filter infers.
@inline _ghost_relations(rels::Tuple) = filter(!_is_dirichlet, rels)
@inline _dirichlet_relations(rels::Tuple) = filter(_is_dirichlet, rels)

# Data depending on time take the time as a second argument, read off their methods as
# `dirichlet_constraints` reads its conditions (`_accepts`, geometry/marker.jl).
@inline _is_time_datum(data) = data isa Function && _accepts(data, Val(2))
@inline _is_time_relation(r::_FacetRelation) = _is_time_datum(r.data)

# Whether some relation of the tuple has data depending on time; decided by the types, as
# `_is_time_datum` folds on the datum's type.
@inline _any_time(::Tuple{}) = false
@inline function _any_time(rels::Tuple)
    return _is_time_relation(first(rels)) || _any_time(Base.tail(rels))
end

# `f(Val(name), Val(d), Val(s))` on the facet `(d, s)` of a `D`-dimensional mesh, unrolled
# over the facets of `_boundary_faces(Val(D))`: each call sees its facet as constants, so
# the forms it builds on `markers = (name,)` infer whichever facet `(d, s)` names.
@inline function _at_facet(f::F, ::Val{D}, d::Int, s::Int) where {F, D}
    return _at_facet(f, _boundary_faces(Val(D)), d, s)
end
@inline function _at_facet(f::F, faces::Tuple, d::Int, s::Int) where {F}
    name, _, a, side = first(faces)
    a == d && side == s && return f(Val(name), Val(a), Val(side))
    return _at_facet(f, Base.tail(faces), d, s)
end
@noinline function _at_facet(f, ::Tuple{}, d::Int, s::Int)
    throw(ArgumentError("no facet ($d, $s)"))
end

# The datum at the point `x` at time `t`.
@inline _datum(data::Number, x, t) = data
@inline _datum(data, x, t) = _is_time_datum(data) ? data(x, t) : data(x)

function _facet_relation(G::GhostMesh{D}, p::Pair{Symbol, <:Pair}) where {D}
    face = _find_face(Val(D), first(p))
    face === nothing && _throw_not_a_relation_facet(first(p), Val(D))
    d, s = face
    name = _facet_name(d, s)
    op, data = last(p)
    _check_relation_operator(op, name)
    op isa TrialFunction || has_ghosts(G, d, _GHOST_SIDES[s]) || _throw_relation_unghosted(name)
    _check_relation_data(data, name)
    return _FacetRelation(d, s, name, op, data, 1)
end
_facet_relation(G::GhostMesh, p) = _throw_relation_shape(p)

_check_relation_operator(::FacetOperator, name::Symbol) = nothing
_check_relation_operator(::TrialFunction, name::Symbol) = nothing   # Dirichlet, `u => g`
@noinline function _check_relation_operator(op, name::Symbol)
    throw(
        ArgumentError(
        "the relation on :$name has the operator $(summary(op)), which reads no ghost, so " *
        "it cannot be solved for the ghosts of :$name. Write a facet operator that reads " *
        "the facet's ghost, such as ∂ₙ(u), α * u + β * ∂ₙ(u) with β ≠ 0, or ∂ₙₙ(u); or " *
        "`u` alone, as in `:$name => u => g`, for a Dirichlet condition.",
    ),
    )
end

_check_relation_data(::Union{Number, Function}, ::Symbol) = nothing
@noinline function _check_relation_data(data, name::Symbol)
    throw(
        ArgumentError(
        "the data of the relation on :$name is $(summary(data)); give a number or a " *
        "function of the point, as in `:$name => ∂ₙ(u) => x -> x[1]`, or of the point " *
        "and the time, as in `:$name => ∂ₙ(u) => (x, t) -> t * x[1]`.",
    ),
    )
end

@noinline function _throw_relation_shape(x)
    throw(
        ArgumentError(
        "constrained(Wₕ, relations) expects `relations(u)` to return pairs " *
        "`facet => operator => data`, or a nonempty tuple of them (at least one " *
        "relation), such as " *
        "`u -> (:xmin => ∂ₙ(u) => 0.0, :xmax => ∂ₙ(u) => 1.0)`; got $(summary(x)).",
    ),
    )
end

@noinline function _throw_not_a_relation_facet(s, ::Val{D}) where {D}
    faces = join(map(f -> ":$(first(f))", _boundary_faces(Val(D))), ", ")
    throw(
        ArgumentError(
        "a relation is keyed by a facet name, and $(repr(s)) does not name a facet in " *
        "$(D)D. Use one of $faces (or an alias).",
    ),
    )
end

@noinline function _throw_facet_twice(name::Symbol, dirichlet::Bool, c::Int = 0)
    what = dirichlet ? "two Dirichlet relations `u => g`" : "two relations reading its ghost"
    whose = c == 0 ? "" : " of component $c"
    throw(
        ArgumentError(
        "the facet :$name$whose has $what; give at most one of each kind per facet, " *
        "summing the operators into one relation if both hold.",
    ),
    )
end

@noinline function _throw_relation_unghosted(name::Symbol)
    throw(
        ArgumentError(
        "the facet :$name carries no ghosts on this space, so a relation there has no " *
        "ghost to solve for. Name :$name in `gridspace(Ωₕ; ghosts = ...)` (or use " *
        "`ghosts = :boundary`).",
    ),
    )
end

# --- Relations on a composite of ghost spaces ---------------------------------------- #

# The relations of `constrained(C₁ × C₂, relations)`, `Gs` the components' ghost meshes. A
# Dirichlet relation `u(i) => g` names its component, which has at most one per facet. The
# ghost relations of a facet are not keyed by component. A relation reading one component
# alone (`∂ₙ(u(2))`) is attached to that component's ghosts, at most one per component, and
# a component without one keeps its ghosts there as unknowns. A facet with a relation
# reading several components (a traction) has one ghost relation per component, the others
# attached one by one to the components left. The rows of a node, or of a corner, are solved
# together, so which ghost a row is attached to changes no value. Data depending on time
# are refused (they would need a `d(t)` of the whole).
#
# Inlined into `constrained`. Kept a call, it returns the relations' tuple, and Enzyme's
# forward mode gives the datum of the third and fourth of four tractions a tangent equal to
# its value: a wrong gradient, no error (gpena/Bramble.jl#1226). Rebuilding the relations
# from their fields in `constrained` leaves it wrong.
@inline function _composite_relations(Gs::Tuple, out)
    pairs = _relation_pairs(out)
    isempty(pairs) && _throw_relation_shape(out)
    keys = map(p -> _pair_key(Val(dim(first(Gs))), p, true), pairs)
    rels = _parse_in_order(p -> _composite_relation(Gs, p), pairs) do r, i
        _is_dirichlet(r) && any(j -> keys[j] == keys[i], 1:(i - 1)) &&
            _throw_facet_twice(r.name, true, r.c)
        return nothing
    end
    key(r) = (r.c, r.d, r.s, _is_dirichlet(r))
    return _with_components(rels, _attach_relations(collect(map(key, rels)), length(Gs)))
end

# The relations with the components `cs` they are attached to.
function _with_components(rels::Tuple{Vararg{Any, N}}, cs::Vector{Int}) where {N}
    return map((r, c) -> _FacetRelation(r.d, r.s, r.name, r.op, r.data, c), rels,
        ntuple(i -> cs[i], Val(N)))
end

# Each facet's ghost relations attached to distinct components: first each that reads one
# component alone to that one, then the rest to the components left, in order. `rels` holds
# each relation's `(c, d, s, dirichlet)`: `c` of a ghost relation is the component it reads
# alone, `0` for several. A facet of one-component relations takes at most one per
# component; one with a relation reading several takes one per component. The result is
# the component of each relation.
function _attach_relations(rels::Vector{Tuple{Int, Int, Int, Bool}}, N::Int)
    out = Int[c for (c, _, _, _) in rels]
    ghost_at(q, d, s) = !q[4] && q[2] == d && q[3] == s
    for (i, (_, d, s, dirichlet)) in enumerate(rels)
        dirichlet && continue
        name = _facet_name(d, s)
        any(q -> ghost_at(q, d, s), view(rels, 1:(i - 1))) && continue
        idx = findall(q -> ghost_at(q, d, s), rels)
        if any(k -> rels[k][1] == 0, idx)
            length(idx) == N || _throw_facet_relation_count(name, length(idx), N)
        else
            for (a, k) in enumerate(idx)
                c = rels[k][1]
                any(j -> rels[j][1] == c, view(idx, 1:(a - 1))) &&
                    _throw_facet_twice(name, false, c)
            end
            continue                        # each already attached to its own component
        end
        taken = falses(N)
        attached = zeros(Int, N)
        for (a, k) in enumerate(idx)
            c = rels[k][1]
            c != 0 && !taken[c] && (attached[a] = c; taken[c] = true)
        end
        for a in 1:N
            attached[a] == 0 || continue
            c = findfirst(!, taken)::Int
            attached[a], taken[c] = c, true
        end
        for (a, k) in enumerate(idx)
            out[k] = attached[a]
        end
    end
    return out
end

# Kept a call. Inlined into `_composite_relations`, the facet found by `_find_face`'s loop
# reaches the stores of the relations' tuple as bare integers, whose type Enzyme cannot
# prove (`EnzymeNoTypeError` under forward mode); as a call, the relation comes back in
# typed memory.
@noinline function _composite_relation(Gs::Tuple{Vararg{GhostMesh{D}}},
        p::Pair{Symbol, <:Pair}) where {D}
    face = _find_face(Val(D), first(p))
    face === nothing && _throw_not_a_relation_facet(first(p), Val(D))
    d, s = face
    name = _facet_name(d, s)
    op, data = last(p)
    c = _relation_component(op, d, s, name)
    c == 0 || _check_component_range(c, length(Gs))
    op isa IndexedTrialFunction || has_ghosts(first(Gs), d, _GHOST_SIDES[s]) ||
        _throw_relation_unghosted(name)
    _check_relation_data(data, name)
    _is_time_datum(data) && _throw_composite_time(name)
    return _FacetRelation(d, s, name, op, data, c)
end
_composite_relation(::Tuple, p) = _throw_relation_shape(p)

# The component a relation reads on its own facet: its trial leaf's, or `0` for a facet
# operator reading several, such as a traction `∂ₙ(u(1); K = K₁₁) + ∂ₙ(u(2); K = K₁₂)`.
_relation_component(op::IndexedTrialFunction, ::Int, ::Int, ::Symbol) = _component_index(op)
function _relation_component(op::FacetOperator{D}, d::Int, s::Int, name::Symbol) where {D}
    c = _at_facet(
        (_, a, b) -> _class_index(_trial_component_class(_facet_component(op, a, b))),
        Val(D), d, s)
    c isa Int && return c
    c isa _MixedComponents && return 0
    return _throw_relation_components(name)
end
function _relation_component(::TrialFunction, ::Int, ::Int, name::Symbol)
    return _throw_relation_components(name)
end
_relation_component(op, ::Int, ::Int, name::Symbol) = _check_relation_operator(op, name)

@noinline function _throw_relation_components(name::Symbol)
    throw(
        ArgumentError(
        "the relation on :$name names no component of the composite. Write it of the " *
        "components u(i), such as `:$name => ∂ₙ(u(1)) => g`, " *
        "`:$name => ∂ₙ(u(1); K = K₁₁) + ∂ₙ(u(2); K = K₁₂) => g` (a traction), or " *
        "`:$name => u(2) => g` for a Dirichlet condition.",
    ),
    )
end

@noinline function _throw_facet_relation_count(name::Symbol, n::Int, N::Int)
    throw(
        ArgumentError(
        "the facet :$name has $n relation$(n == 1 ? "" : "s") reading its ghosts, and " *
        "each of its nodes has a ghost in each of the $N components. Give :$name one " *
        "ghost relation per component, solved together at each node, as a relation " *
        "there reads several components (a traction gives one per component, " *
        "`:$name => ∂ₙ(u(1); K = K₁₁) + ∂ₙ(u(2); K = K₁₂) => g₁`, …); or relations of " *
        "one component each, at most one per component. A component fixed on :$name " *
        "by `u(i) => g` takes `:$name => ∂ₙₙ(u(i)) => h` as its ghost relation.",
    ),
    )
end

# The rows of the ghost relation `op`, named `name`, on the facet `(a, b)` of the padded
# composite `P`, tested against component `c`: the sum of one block per term of `op`, its
# terms reading one component each (`_relation_terms`), as `_strain_pieces` keeps the terms
# of `εₕ` apart (operators/vector_calculus_forms.jl). The facet is `(Val(d), Val(s))`, the axis and the
# side. A term reading component `j` gives the block `(c, j)`, which is the term's matrix on one
# component's padded space, as every component of a padded composite has the same ghosts
# and mesh (`_throw_composite_ghost_sets`).
# The blocks' entries gather in `acc` and sum in one `sparse`, which drops the zeros; their
# values' type widens to each block's, as a sum of the blocks' matrices would.
function _relation_matrix(P::CompositeGridSpace{N}, op::FacetOperator{D, G}, a::Val, b::Val,
        name::Val, c::Val) where {N, D, G}
    Ωₕ = mesh(first(leaf_spaces_offsets(P)[_val(c)]))
    _check_facet_reach(Ωₕ, G[_val(a)], _val(a), _val(b), (_facet_component(op, a, b),))
    acc = _add_terms((Int[], Int[], eltype(P)[]), P,
        _relation_terms(_facet_component(op, a, b)), Val(G),
        (a, b, name, c, map(last, leaf_spaces_offsets(P))))
    return SparseArrays.dropzeros!(sparse(acc..., ndofs(P), ndofs(P)))
end

# The nodes a term's split passes through, applying each to every term of its operand.
const _SplitWrapper{D} = Union{StencilNode{D}, OperatorScale{D}, GridFunctionScale{D}}

# The terms of `op`, by type: its sums split, but for conormal blocks
# (`_conormal_coefficients`), and a difference, average, shift or scale of a sum applied to
# each of its terms. A sum of one component is split too, though one form would do: whether
# it is one reads the leaves' components, values.
_relation_terms(op::OperatorAdd) = _sum_terms(op, _conormal_coefficients(op))
_sum_terms(op::OperatorAdd, ::Nothing) = (_relation_terms(op.left_op)...,
    _relation_terms(op.right_op)...)
_sum_terms(op::OperatorAdd, ::Tuple) = (op,)
function _relation_terms(op::_SplitWrapper)
    return map(t -> _rewrap_value(op, t), _relation_terms(op.inner_op))
end
_relation_terms(op) = (op,)

# Whether `op` holds a sum, under its differences and scales, by type.
_holds_sum(::OperatorAdd) = true
_holds_sum(op::_SplitWrapper) = _holds_sum(op.inner_op)
_holds_sum(::Any) = false

# `acc` with the block of each term of `terms` added, unrolled. A term reads one component,
# a value that only places its block (`_add_term`). A term reading several that holds a
# sum, a sum of the type of a conormal block whose leaves read different components, such
# as `2.0 * ∂ₙ(u(1)) + 0.5 * Dcᵧ(u(2))` on :xmax, is split per leaf (`_add_block_leaves`),
# or, where a leaf holds a sum itself, `0.5 * Dcᵧ(u(2) - u(1))`, into terms without sums
# (`_add_split_terms`), which of the two read off the term's type: both paths have types
# fixed by the term's, so its components only choose between them.
# Any other term reading several, or none, is refused, naming the first node below its
# differences, scales and sums that reads no one component (`_unsplit_term`, `nothing`
# where every node reads one).
@inline _add_terms(acc, P, ::Tuple{}, g::Val, facet::Tuple) = acc
@inline function _add_terms(acc, P, terms::Tuple, g::Val, facet::Tuple)
    t = first(terms)
    k = _class_index(_trial_component_class(t))
    if k isa Int
        acc′ = _add_term(acc, P, t, k, g, facet)
    else
        _holds_sum(t) || _throw_relation_unsplit(_val(facet[3]), t)
        leaves = _block_leaves(t)
        acc′ = if _leaves_hold_sums(leaves)
            _add_split_terms(acc, P, _split_terms(t), g, facet)
        else
            _add_block_leaves(acc, P, t, leaves, 1, g, facet)
        end
    end
    return _add_terms(acc′, P, Base.tail(terms), g, facet)
end

# `acc` with the term `t`, holding a conormal block, added leaf by leaf: for the leaf `e` of
# `leaves`, `t` with the block's other coefficients zero (`_block_part`), placed at the
# leaf's component. Each part has `t`'s type, so it reuses `t`'s form, and a zero
# coefficient replaces a value rather than scaling it, so an `Inf` leaves no NaN behind.
@inline _add_block_leaves(acc, P, t, ::Tuple{}, e::Int, g::Val, facet::Tuple) = acc
@inline function _add_block_leaves(acc, P, t, leaves::Tuple, e::Int, g::Val, facet::Tuple)
    k = _class_index(_trial_component_class(first(leaves)))
    k isa Int || _throw_relation_unsplit(_val(facet[3]), t)
    acc′ = _add_term(acc, P, first(_block_part(t, e, 1)), k, g, facet)
    return _add_block_leaves(acc′, P, t, Base.tail(leaves), e + 1, g, facet)
end

# `acc` with each of `terms`, which hold no sum, added: a function of its own, so that
# inference never meets `_add_terms` inside itself on another tuple of terms.
@inline _add_split_terms(acc, P, ::Tuple{}, g::Val, facet::Tuple) = acc
@inline function _add_split_terms(acc, P, terms::Tuple, g::Val, facet::Tuple)
    t = first(terms)
    k = _class_index(_trial_component_class(t))
    k isa Int || _throw_relation_unsplit(_val(facet[3]), t)
    acc′ = _add_term(acc, P, t, k, g, facet)
    return _add_split_terms(acc′, P, Base.tail(terms), g, facet)
end

# The terms of `op` with every sum split, conormal blocks too.
_split_terms(op::OperatorAdd) = (_split_terms(op.left_op)..., _split_terms(op.right_op)...)
function _split_terms(op::_SplitWrapper)
    return map(t -> _rewrap_value(op, t), _split_terms(op.inner_op))
end
_split_terms(op) = (op,)

# Whether a leaf of `leaves` holds a sum below its coefficient, by type.
_leaves_hold_sums(::Tuple{}) = false
function _leaves_hold_sums(leaves::Tuple)
    return _holds_sum(first(leaves).inner_op) || _leaves_hold_sums(Base.tail(leaves))
end

# The leaves of the conormal block `op` holds, under its differences and scales, in order.
_block_leaves(op::_ConormalTerm) = (op,)
function _block_leaves(op::OperatorAdd)
    return (_block_leaves(op.left_op)..., _block_leaves(op.right_op)...)
end
_block_leaves(op::_SplitWrapper) = _block_leaves(op.inner_op)

# `op` with the coefficient of each block leaf zero but the `e`-th, counting from `i`, and
# the count after its leaves; of `op`'s type.
function _block_part(op::_ConormalTerm, e::Int, i::Int)
    s = i == e ? op.scalar : zero(op.scalar)
    return typeof(op)(s, op.inner_op), i + 1
end
function _block_part(op::OperatorAdd, e::Int, i::Int)
    l, j = _block_part(op.left_op, e, i)
    r, k = _block_part(op.right_op, e, j)
    return typeof(op)(l, r), k
end
function _block_part(op::_SplitWrapper, e::Int, i::Int)
    inner, j = _block_part(op.inner_op, e, i)
    return _rewrap_value(op, inner), j
end
_unsplit_term(op::_SplitWrapper) = _unsplit_term(op.inner_op)
function _unsplit_term(op::OperatorAdd)
    l = _unsplit_term(op.left_op)
    return l === nothing ? _unsplit_term(op.right_op) : l
end
_unsplit_term(op) = _trial_component_class(op) isa _ComponentClass ? nothing : summary(op)

# `acc` with the block `(c, j)` of the term `t` added, `t` reading component `j`: its
# matrix on component `c`'s padded space, its rows at `c`'s offset and its columns at
# `j`'s, of `facet`'s `offsets`; a component outside them adds none.
function _add_term(acc, P, t::LazyOp, j::Int, g::Val, facet::Tuple)
    a, b, _, c, offsets = facet
    1 <= j <= length(offsets) || return acc
    S, oc = leaf_spaces_offsets(P)[_val(c)]
    M = _term_matrix(S, t, g, a, b)
    Is, Js, Us = acc
    Vs = _widened_values(Us, eltype(M))
    for col in axes(M, 2), q in nzrange(M, col)

        v = nonzeros(M)[q]
        iszero(v) && continue                # the form stores its whole pattern
        push!(Is, rowvals(M)[q] + oc), push!(Js, col + offsets[j]), push!(Vs, v)
    end
    return Is, Js, Vs
end
function _widened_values(v::Vector{T}, ::Type{S}) where {T, S}
    return promote_type(T, S) === T ? v : Vector{promote_type(T, S)}(v)
end

# The matrix of the term `p` on the facet `(a, b)` of the padded space `S`, its leaves
# rebuilt as `S`'s trial function (`_retarget`).
function _term_matrix(S, p::LazyOp{D}, g::Val, a::Val, b::Val) where {D}
    mask = _relation_mask(a, b, Val(D))
    return assemble(form(S, S, (u, v) -> _facet_inner(mask, _piece_operator(g, p, u), v)))
end

# The term `p` as a facet operator on every facet, its leaves `leaf`.
@inline function _piece_operator(g::Val, p::LazyOp{D}, leaf) where {D}
    q = _retarget(p, leaf)
    return _facet_operator(g, ntuple(_ -> (q, q), Val(D)))
end

# `op` with each trial leaf replaced by `leaf`, so the result is built from `leaf` even
# where its type is the operand's own (`_rewrap_inner` would return that operand).
@inline _retarget(::IndexedTrialFunction, leaf) = leaf
@inline function _retarget(op::UnaryWrapper, leaf)
    return _rewrap_value(op, _retarget(op.inner_op, leaf))
end
@inline function _retarget(op::OperatorAdd, leaf)
    return OperatorAdd(_retarget(op.left_op, leaf), _retarget(op.right_op, leaf))
end
@inline _retarget(op, leaf) = op

# `f(Val(i))` for the index `i` of `vals`, a tuple of `Val`s, unrolled as `_at_facet` is.
@inline _at_index(f::F, ::Tuple{}, i::Int) where {F} = throw(ArgumentError("no index $i"))
@inline function _at_index(f::F, vals::Tuple, i::Int) where {F}
    _val(first(vals)) == i && return f(first(vals))
    return _at_index(f, Base.tail(vals), i)
end

@noinline function _throw_relation_unsplit(name::Symbol, op)
    term = something(_unsplit_term(op), summary(op))
    throw(
        ArgumentError(
        "the relation on :$name holds the term $term, which cannot be split into " *
        "one term per component it reads. Write the relation as a sum of facet operators " *
        "of one component each, such as `∂ₙ(u(1); K = K₁₁) + ∂ₙ(u(2); K = K₁₂)`.",
    ),
    )
end

@noinline function _throw_composite_time(name::Symbol)
    throw(
        ArgumentError(
        "the data of the relation on :$name depend on time, which constrained does not " *
        "take on a composite of ghost spaces. Give data of the point alone, x -> …, or " *
        "constrain each component on its own and take the product, " *
        "constrained(W₁, r₁) × constrained(W₂, r₂), whose components take data in time.",
    ),
    )
end

