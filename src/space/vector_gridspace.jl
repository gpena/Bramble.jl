#=
# vector_gridspace.jl

This file defines composite and vector grid spaces (`CompositeGridSpace`, alias `VectorGridSpace`),
allowing multi-component fields (such as vector-valued velocities or coupled solution blocks)
to be constructed and queried with zero overhead.
=#

"""
    CompositeGridSpace(spaces::Tuple)
    CompositeGridSpace{N}(spaces::Spaces) where {N, Spaces <: Tuple}
    CompositeGridSpace{N, Spaces}(spaces::Spaces) where {N, Spaces <: Tuple}

A `CompositeGridSpace` represents a grid space formed by composing `N` individual sub-spaces.
It is immutable and stack-allocatable, wrapping a tuple of spaces.

The sub-spaces may differ in element type, say a Float32 leaf beside a Float64 one.
`eltype` reports the first leaf's type, while [`element`](@ref), [`Rₕ`](@ref) and
[`avgₕ`](@ref) store coefficients in the promoted type, so no leaf is rounded.

# Fields

  - `spaces::Spaces`: the tuple of constituent sub-spaces.
"""
struct CompositeGridSpace{N, Spaces <: Tuple} <: AbstractSpaceType{N}
    "the tuple of constituent sub-spaces."
    spaces::Spaces
end

function CompositeGridSpace(spaces::Tuple)
    return CompositeGridSpace{length(spaces), typeof(spaces)}(spaces)
end
function CompositeGridSpace{N}(spaces::Spaces) where {N, Spaces <: Tuple}
    return CompositeGridSpace{N, Spaces}(spaces)
end
CompositeGridSpace(spaces::AbstractSpaceType...) = CompositeGridSpace(spaces)

"""
    VectorGridSpace{N}

Type alias for a `CompositeGridSpace{N}`, representing a vector-valued function space.
"""
const VectorGridSpace{N} = CompositeGridSpace{N}

# ==============================================================================
# Constructors
# ==============================================================================

"""
    gridspace(Ωₕ::AbstractMeshType, ::Val{N}) where N -> CompositeGridSpace{N}
    gridspace(Ωₕ::AbstractMeshType, N::Int) -> CompositeGridSpace{N}

Constructs a vector function space with `N` components on mesh `Ωₕ`.
The underlying scalar space and its weights are computed once and shared across components.

`N == 1` yields the [`ScalarGridSpace`](@ref) itself rather than a one-component
composite, for both spellings. The element interface is uniform either way:
`uₕ(1)` and `components(uₕ)` work on a scalar element.

The `Val` form is always type stable. The `Int` form is stable wherever `N` is a
literal or otherwise constant-foldable, and has a non-concrete return type when `N` is
only known at run time; prefer `Val`, or `Wₕ^N` for `N ≤ 3`, on hot paths.
"""
function gridspace(Ωₕ::AbstractMeshType, ::Val{N}) where {N}
    W = gridspace(Ωₕ)
    return CompositeGridSpace(ntuple(_ -> W, Val(N)))
end

@inline gridspace(Ωₕ::AbstractMeshType, ::Val{1}) = gridspace(Ωₕ)

# Forwarding to the Val method keeps a single implementation and makes the two
# spellings agree by construction; :aggressive recovers type stability whenever
# the caller's N is a constant.
Base.@constprop :aggressive function gridspace(Ωₕ::AbstractMeshType, N::Int)
    N >= 1 || throw(ArgumentError("Number of components N must be >= 1, got $N"))
    return gridspace(Ωₕ, Val(N))
end

"""
    vector_gridspace(Ωₕ::AbstractMeshType, [N = dim(Ωₕ)]) -> CompositeGridSpace

Convenience constructor for a vector grid space on mesh `Ωₕ`. If `N` is omitted,
it defaults to the spatial dimension of the mesh (`dim(Ωₕ)`).
"""
@inline vector_gridspace(Ωₕ::AbstractMeshType) = gridspace(Ωₕ, Val(dim(Ωₕ)))
@inline vector_gridspace(Ωₕ::AbstractMeshType, ::Val{N}) where {N} = gridspace(Ωₕ, Val(N))
@inline vector_gridspace(Ωₕ::AbstractMeshType, N::Int) = gridspace(Ωₕ, N)

"""
    ^(Wₕ::ScalarGridSpace, ::Val{N}) where N -> CompositeGridSpace{N}
    ^(Wₕ::ScalarGridSpace, N::Int) -> CompositeGridSpace{N}

Constructs an `N`-component vector grid space from a scalar grid space `Wₕ` using mathematical exponentiation syntax:
`Vₕ = Wₕ^2` or `Vₕ = Wₕ^dim(mesh)`.

`Wₕ^1` is `Wₕ`, for both the `Int` and `Val` spellings.

The `Int` spelling only accepts `1 <= N <= 3`, each branch-unswitched to a literal
`Wₕ^Val(N)` call: Julia's return-type inference only union-splits up to 3 concrete
types, so this is the largest range that stays inferrable even when `N` is a runtime
value the compiler cannot constant-fold (e.g. threaded through a generic function
argument). It also covers every mesh dimension this package supports
(`Wₕ^dim(mesh)`). For `N > 3`, call `Wₕ^Val(N)` directly, which has no upper bound.

A ghost space `Cₕ` (a `GhostGridSpace`) takes `Cₕ^N` the same way, giving a composite of
ghost spaces; its methods live with the ghost composites (assembly/ghost_composite.jl).
"""
@inline Base.:^(Wₕ::ScalarGridSpace, ::Val{N}) where {N} = CompositeGridSpace(ntuple(_ -> Wₕ, Val(N)))
@inline Base.:^(Wₕ::ScalarGridSpace, ::Val{1}) = Wₕ

Base.@constprop :aggressive function Base.:^(Wₕ::ScalarGridSpace, N::Int)
    N == 1 && return Wₕ
    N == 2 && return Wₕ^Val(2)
    N == 3 && return Wₕ^Val(3)
    throw(
        ArgumentError(
        "Power N must satisfy 1 <= N <= 3 for Wₕ^N; got $N. Use Wₕ^Val(N) for N > 3."
    ),
    )
end

# ==============================================================================
# Interface Implementations
# ==============================================================================

@inline first_space(Wₕ::ScalarGridSpace) = Wₕ
# Recursive: always return the first leaf ScalarGridSpace. A flat composite of ghost spaces
# returns its first GhostGridSpace; a GhostGridSpace reached through this recursion (one
# beside plain spaces, as the first leaf) refuses (assembly/ghost_composite.jl).
@inline first_space(Wₕ::CompositeGridSpace) = first_space(Wₕ.spaces[1])

@inline mesh(Wₕ::CompositeGridSpace) = mesh(first_space(Wₕ))
@inline mesh_type(Wₕ::CompositeGridSpace) = typeof(mesh(Wₕ))
@inline mesh_type(::Type{<:CompositeGridSpace{<:Any, Spaces}}) where {Spaces} = mesh_type(fieldtype(Spaces, 1))
@inline dim(Wₕ::CompositeGridSpace) = dim(first_space(Wₕ))
@inline dim(::Type{<:CompositeGridSpace{<:Any, Spaces}}) where {Spaces} = dim(fieldtype(Spaces, 1))
@inline eltype(Wₕ::CompositeGridSpace) = eltype(first_space(Wₕ))
@inline eltype(::Type{<:CompositeGridSpace{<:Any, Spaces}}) where {Spaces} = eltype(fieldtype(Spaces, 1))
@inline backend(Wₕ::CompositeGridSpace) = backend(first_space(Wₕ))
@inline execution_policy(Wₕ::CompositeGridSpace) = execution_policy(backend(Wₕ))
@inline ndofs(Wₕ::CompositeGridSpace) = sum(ndofs, Wₕ.spaces)
# One entry per *top-level sub-space*, not per spatial dimension: see the warning on the
# `ndofs` stub (space/gridspace.jl) for why this is not interchangeable with the
# scalar method's `Tuple` form of the same name.
@inline ndofs(Wₕ::CompositeGridSpace, ::Type{Tuple}) = map(ndofs, Wₕ.spaces)

# No `weights(::CompositeGridSpace, ...)` method: leaves can have different meshes and
# therefore different weights, so there is no single vector that could correctly answer
# for the whole composite (gpena/Bramble.jl#67); the same reason `normₕ`/`norm₊`
# (space/inner_product.jl) are typed for a `ScalarGridSpace` only. A composite raises the
# `MethodError` those already document as the contract; call `weights` on a `components`
# leaf instead.

@inline spaces(Wₕ::CompositeGridSpace) = Wₕ.spaces

# The type an element of `Wₕ` stores its coefficients in: the backend's on a scalar space,
# the promoted type of the leaves on a composite (nested ones included). `eltype` stays the
# first leaf's, since assembly reads it and a form that reaches only the Float32 leaf of
# `W32 × W64` assembles in Float32 (gpena/Bramble.jl#370). The fold peels one leaf per call
# with `Base.tail`, so it infers at any length and depth: a `map` splatted into
# `promote_type` stops inferring at 32 leaves and through some nested composites.
@inline _storage_eltype(Wₕ::AbstractSpaceType) = eltype(backend(Wₕ))
@inline _storage_eltype(Wₕ::CompositeGridSpace) = _storage_eltype(spaces(Wₕ))
@inline _storage_eltype(s::Tuple{Any}) = _storage_eltype(first(s))
@inline function _storage_eltype(s::Tuple)
    return promote_type(_storage_eltype(first(s)), _storage_eltype(Base.tail(s)))
end

"""
    _shares_one_mesh(comps::Tuple) -> Bool

Whether every leaf element in `comps` (a composite's `components(uₕ)`) sits on the exact
same mesh object.

A composite's leaves need not share a mesh: heterogeneous composites, whose leaves are
built over differently-sized meshes, are a supported pattern (see the interpolation
tutorial). When they do share one, a single evaluation of a vector-valued function at one
leaf's grid points is valid for every leaf, which is what the scatter paths of
[`Rₕ!`](@ref)/[`avgₕ!`](@ref) use this to decide; when they do not, each leaf needs its own
evaluation, since there is no shared "grid point i" across differently-sized meshes.
"""
@inline function _shares_one_mesh(comps::Tuple)
    Ωₕ = mesh(space(comps[1]))
    return all(c -> mesh(space(c)) === Ωₕ, comps)
end

# ==============================================================================
# Collection Interface
# ==============================================================================

"""
    getindex(Wₕ::CompositeGridSpace, i::Int) -> AbstractSpaceType

Returns the `i`-th top-level sub-space of `Wₕ`. It is itself a composite when `Wₕ` is
nested. `leaf_count` counts the scalar leaves across all levels.
"""
@inline Base.getindex(Wₕ::CompositeGridSpace, i::Int) = Wₕ.spaces[i]

"""
    length(Wₕ::CompositeGridSpace) -> Int

Returns the number of top-level sub-spaces of `Wₕ`. A nested composite counts its direct
children; `leaf_count` counts the scalar leaves.
"""
@inline Base.length(::CompositeGridSpace{N}) where {N} = N
@inline Base.firstindex(::CompositeGridSpace) = 1
@inline Base.lastindex(::CompositeGridSpace{N}) where {N} = N
@inline Base.iterate(Wₕ::CompositeGridSpace, state...) = iterate(Wₕ.spaces, state...)
@inline Base.eachindex(::CompositeGridSpace{N}) where {N} = 1:N
@inline Base.keys(::CompositeGridSpace{N}) where {N} = 1:N

# ==============================================================================
# Cartesian Product (×)
# ==============================================================================

"""
    ×(W₁::AbstractSpaceType, W₂::AbstractSpaceType) -> CompositeGridSpace

Construct the Cartesian product space of `W₁` and `W₂`.

Chaining products associatively flattens them into a flat `CompositeGridSpace{N}`,
matching mathematical product space conventions (e.g. `W₁ × W₂ × W₃ -> CompositeGridSpace{3}`).
To explicitly construct hierarchical (nested) composite spaces, call [`CompositeGridSpace`](@ref)
directly (e.g. `CompositeGridSpace(Vh, Qh)`).

`W₁` and `W₂` may differ in element type. The product's `eltype` is the first leaf's, and
[`element`](@ref), [`Rₕ`](@ref) and [`avgₕ`](@ref) store coefficients in the promoted type.

Ghost spaces (`GhostGridSpace`) combine with ghost spaces only, `C₁ × C₂`, into a flat
composite whose closure is block diagonal over the components; a product with a plain space
refuses with an `ArgumentError`, and a nested composite with a ghost component is refused
where it is used (assembly/ghost_composite.jl).
"""
@inline ×(X::ScalarGridSpace, Y::ScalarGridSpace) = CompositeGridSpace((X, Y))
@inline ×(X::CompositeGridSpace, Y::ScalarGridSpace) = CompositeGridSpace((X.spaces..., Y))
@inline ×(X::ScalarGridSpace, Y::CompositeGridSpace) = CompositeGridSpace((X, Y.spaces...))
@inline ×(X::CompositeGridSpace, Y::CompositeGridSpace) = CompositeGridSpace((X.spaces..., Y.spaces...))

# Walking a composite space's leaves
#
# A `CompositeGridSpace` may nest, so the scalar spaces underneath it form a tree. Several
# operations need that tree flattened together with each leaf's offset into the global vector
# of degrees of freedom: imposing Dirichlet conditions, and extracting the blocks of a
# coupled form.
#
# The result is a tuple, not a vector. Leaves may have different concrete types, so a
# `Vector` of them would become `Vector{Tuple{Any, Int}}`, forcing dynamic typing on every
# read through a leaf (mesh, dof count, marker mask). A tuple preserves each leaf's concrete
# type, unrolling the iteration and compiling to zero allocations.

"""
    leaf_spaces_offsets(Wₕ) -> Tuple

The scalar spaces underneath `Wₕ` paired with their offsets into the global degree of
freedom vector, depth first and left to right, as a tuple of `(space, offset)`.

A scalar space is its own only leaf, at offset zero.
"""
@inline leaf_spaces_offsets(Wₕ) = first(_leaf_spaces_offsets(Wₕ, 0))

"""
    leaf_count(Wₕ::AbstractSpaceType) -> Int

Returns the number of leaf scalar spaces in `Wₕ`. For a scalar space, returns 1.
For a composite space, returns the total flattened number of scalar leaves.
"""
@inline leaf_count(Wₕ::ScalarGridSpace) = 1
@inline leaf_count(Wₕ::AbstractSpaceType) = length(leaf_spaces_offsets(Wₕ))

@inline _leaf_spaces_offsets(Wₕ::ScalarGridSpace, offset::Int) = (((Wₕ, offset),), offset + ndofs(Wₕ))
@inline _leaf_spaces_offsets(Wₕ::CompositeGridSpace, offset::Int) = _leaves_of(Wₕ.spaces, offset)

@inline _leaves_of(::Tuple{}, offset::Int) = ((), offset)
@inline function _leaves_of(spaces::Tuple, offset::Int)
    head, next = _leaf_spaces_offsets(first(spaces), offset)
    tail, final = _leaves_of(Base.tail(spaces), next)
    return ((head..., tail...), final)
end

# --- Display ---------------------------------------------------------------------- #

function Base.show(io::IO, Wₕ::CompositeGridSpace{N}) where {N}
    print(
        io,
        "CompositeGridSpace{",
        N,
        " component",
        N == 1 ? "" : "s",
        ", ",
        ndofs(Wₕ),
        " dofs}"
    )
    return nothing
end

function Base.show(io::IO, ::MIME"text/plain", Wₕ::CompositeGridSpace{N}) where {N}
    return show_block(io) do io
        pp = PrettyPrinter(io)
        printstyled(io, "CompositeGridSpace"; bold = true, color = :cyan)
        print(io, " {")
        printstyled(io, "$N component$(N == 1 ? "" : "s")"; color = :yellow)
        print(io, ", ")
        printstyled(io, "$(dim(Wₕ))D"; color = :yellow)
        print(io, ", ")
        printstyled(io, "$(eltype(Wₕ))"; color = :yellow)
        println(io, "}:")

        pp_indented = with_indent(pp, 1)
        leaves = map(s -> sprint(show, s), Wₕ.spaces)

        # Identical leaves collapse to one line: a stack of copies of one space is the
        # common case, and repeating the same line N times carries no information. Only a
        # genuinely heterogeneous composite (leaves over different meshes) is enumerated.
        if allequal(leaves)
            per = ndofs(first(Wₕ.spaces))
            print_key_value(
                pp_indented, "Dofs", "$(ndofs(Wₕ)) ($per per component)"; separator = ": "
            )
            print_key_value(
                pp_indented, "Components", "$N × $(first(leaves))"; separator = ": "
            )
        else
            print_key_value(pp_indented, "Dofs", string(ndofs(Wₕ)); separator = ": ")
            pp_double = with_indent(pp, 2)
            for (i, leaf) in enumerate(leaves)
                print_key_value(pp_double, string(i), leaf; separator = ": ")
            end
        end
    end
end

Base.summary(Wₕ::CompositeGridSpace) = sprint(show, Wₕ)
