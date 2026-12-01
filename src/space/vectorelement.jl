#===========================================================================#
# The VectorElement interface.
#
# Accessors, the component views of a composite element, the constructors, and the
# array interface: indexing, `similar`, broadcasting and the tuple arithmetic. The two
# operators that produce a VectorElement from a function live beside this file, in
# restriction.jl and cell_average.jl.
#===========================================================================#

"""
    parent(uₕ::VectorElement) -> AbstractVector

Returns the coefficient vector containing the degrees of freedom of [`VectorElement`](@ref) `uₕ`.
"""
@inline Base.parent(uₕ::VectorElement) = uₕ.data

"""
    reshape(uₕ::VectorElement)

Reshapes the flat coefficient vector of `uₕ` into a multidimensional array that matches the logical layout of the grid points.

  - For a scalar space, this returns a D-dimensional array.
  - For an N-component vector space, it returns an N-tuple of arrays, one for each component.

This zero-argument form is specific to `VectorElement` and does not conflict with
`reshape(A, dims)`; it does shadow `Base.reshape(A) = reshape(A, ())`'s 0-dimensional
result for this type specifically, in favor of the shape a grid function actually has.
"""
@inline function Base.reshape(uₕ::VectorElement{<:ScalarGridSpace})
    dims = npoints(mesh(space(uₕ)), Tuple)
    # The constructor accepts a coefficient vector of any length (the `_dot` kernels rely on
    # it to report `DimensionMismatch`), so the grid shape is checked here, not there.
    length(parent(uₕ)) == prod(dims) || _throw_reshape_length(uₕ, dims)
    return Base.ReshapedArray(parent(uₕ), dims, ())
end
@inline function Base.reshape(uₕ::VectorElement{<:CompositeGridSpace})
    # A composite on leaves of different sizes has no single grid shape to report.
    length(parent(uₕ)) == ndofs(space(uₕ)) || _throw_reshape_composite_length(uₕ)
    return _map_entries(reshape, components(uₕ))
end

@noinline function _throw_reshape_length(uₕ::VectorElement, dims::Tuple)
    n = length(parent(uₕ))
    throw(DimensionMismatch(lazy"cannot reshape a VectorElement of length $n to the grid shape $dims"))
end

@noinline function _throw_reshape_composite_length(uₕ::VectorElement)
    n = length(parent(uₕ))
    throw(DimensionMismatch(lazy"cannot reshape a composite VectorElement of length $n: its space has $(ndofs(space(uₕ))) degrees of freedom"))
end

"""
    space(uₕ::VectorElement) -> AbstractSpaceType

Returns the grid space associated with [`VectorElement`](@ref) `uₕ`.
"""
@inline space(uₕ::VectorElement) = uₕ.space

# Forward array-like methods to the `data` field. This allows a VectorElement
# to behave like a standard Julia vector (e.g., support `size`, `length`, `eltype`).
#
# `size` is defined with one argument, not as `size(x::VectorElement, args...; kwargs...)`:
# that signature is as broad as `Base`'s own `size(t::AbstractArray, dim)` fallback
# (abstractarray.jl), so inserting it invalidated that fallback's cached `MethodInstance`s
# package-wide the moment Bramble loaded (#198).
# The zero-argument method below is all `size` ever needs from `VectorElement`: `Base`'s
# fallback already answers `size(uₕ, dim)` as `size(uₕ)[dim]` without a second definition.
@inline Base.size(uₕ::VectorElement) = size(uₕ.data)

# A VectorElement wraps a vector, so indexing is linear; without this the
# AbstractArray default of IndexCartesian() is used.
@inline Base.IndexStyle(::Type{<:VectorElement}) = IndexLinear()
@inline mesh(x::VectorElement, args...; kwargs...) = mesh(x.space, args...; kwargs...)

# Delegates straight to the storage's own `fill!` (gpena/Bramble.jl#336) rather than
# falling back to `AbstractArray`'s `setindex!`-per-element loop, which is scalar indexing
# on a device array and `GPUArraysCore` rejects it outright.
"""
    fill!(uₕ::VectorElement, α) -> VectorElement

Fills [`VectorElement`](@ref) `uₕ` with the value `α` and returns `uₕ`.
"""
@inline Base.fill!(uₕ::VectorElement, α) = (fill!(parent(uₕ), α); uₕ)

# ==============================================================================
# Component Indexing
# ==============================================================================

# The degree-of-freedom range of the leaf space `sp` that starts after `offset` dofs.
@inline _component_range(sp, offset) = (offset + 1):(offset + ndofs(sp))

"""
    component_range(Wₕ::CompositeGridSpace, i::Int) -> UnitRange{Int}

Returns the degree-of-freedom index range for the `i`-th **leaf** of composite space `Wₕ`,
numbered depth-first (see [`leaf_spaces_offsets`](@ref)), the same numbering `uₕ(i)` and
[`dirichlet_components`](@ref dirichlet_bc!) use, so it agrees with them regardless of how
deeply `Wₕ` nests.
"""
@inline function component_range(Wₕ::CompositeGridSpace, i::Int)
    leaves = leaf_spaces_offsets(Wₕ)
    @boundscheck (1 <= i <= length(leaves)) || throw(BoundsError(Wₕ, i))
    sp, offset = @inbounds leaves[i]
    return _component_range(sp, offset)
end

"""
    component_ranges(Wₕ::CompositeGridSpace) -> NTuple{N, UnitRange{Int}}

`N` is the number of scalar leaves underneath `Wₕ`, counting through any nesting.

Returns the degree-of-freedom ranges for every **leaf** of `Wₕ`, depth-first; see
[`component_range`](@ref).
"""
@inline function component_ranges(Wₕ::CompositeGridSpace)
    # `map` over the compile-time tuple `leaf_spaces_offsets` returns unrolls, so the
    # result is an `NTuple` of known length.
    return map(leaf -> _component_range(leaf[1], leaf[2]), leaf_spaces_offsets(Wₕ))
end

"""
    (uₕ::VectorElement)(i::Int) -> VectorElement

Extracts a [`VectorElement`](@ref) view of the `i`-th field component of `uₕ`.

For a [`CompositeGridSpace`](@ref), this creates a lightweight, zero-copy view of the
`i`-th component's degrees of freedom. Mutating the returned component modifies `uₕ` in-place.

For a scalar [`ScalarGridSpace`](@ref), `uₕ(1)` returns `uₕ`.

# Examples

```julia
Vₕ = Wₕ^2
uₕ = element(Vₕ)
u_x = uₕ(1)
u_y = uₕ(2)

# In-place component assignment
u_x .= 1.0
```
"""
@inline function (uₕ::VectorElement{<:CompositeGridSpace})(i::Int)
    leaves = leaf_spaces_offsets(space(uₕ))
    @boundscheck (1 <= i <= length(leaves)) || throw(BoundsError(uₕ, i))
    sp, offset = @inbounds leaves[i]
    v_data = @views parent(uₕ)[_component_range(sp, offset)]
    return VectorElement(v_data, sp)
end

@inline function (uₕ::VectorElement{<:ScalarGridSpace})(i::Int)
    @boundscheck i == 1 || throw(BoundsError(uₕ, i))
    return uₕ
end

"""
    components(uₕ::VectorElement) -> Tuple

Returns an `NTuple` of [`VectorElement`](@ref) views, one per **leaf** of `uₕ`'s space,
depth-first, the same leaf a matching-index `uₕ(i)` returns, regardless of nesting.
"""
@inline function components(uₕ::VectorElement{<:CompositeGridSpace})
    raw = parent(uₕ)
    return _map_entries(leaf_spaces_offsets(space(uₕ))) do (sp, offset)
        VectorElement(@views(raw[_component_range(sp, offset)]), sp)
    end
end

@inline components(uₕ::VectorElement{<:ScalarGridSpace}) = (uₕ,)

"""
    element(Wₕ::AbstractSpaceType) -> VectorElement
    element(Wₕ::AbstractSpaceType, α::Number) -> VectorElement

Returns a [`VectorElement`](@ref) for grid space `Wₕ` with uninitialized components.
If `α` is provided, the components are initialized to `α`.
"""
@inline element(Wₕ::AbstractSpaceType) = element(Wₕ, _storage_eltype(Wₕ))

# A call whose second argument infers no narrower than `Any` (`Rₕ`, `avgₕ` or `assemble` on
# an abstract `f`, whose element type is then unknown) matches every two-argument method
# below. With one allowed match, inference gives up on such a call instead of inferring
# each method on an abstract argument, and records no backedge on `element`: a method an
# extension adds later invalidates none of them (gpena/Bramble.jl#755).
Base.Experimental.@max_methods 1 function element end

"""
    element(Wₕ::AbstractSpaceType, ::Type{T}) -> VectorElement

Returns a [`VectorElement`](@ref) for grid space `Wₕ` holding coefficients of type `T`,
with uninitialized components.

The coefficients of a grid function and the coordinates of the mesh under it are two
different things, and this is where they part company. `element(Wₕ)` takes its type from
the backend, which is the mesh's own (on a composite, the promoted type of its leaves);
this takes whatever is asked for, and the container follows through `similar`, so a
`Vector` backend gives a `Vector{T}` and a device array gives a device array of `T`.

The case this exists for is automatic differentiation: a `ForwardDiff.Dual` grid function
over an ordinary `Float64` mesh, so that the geometry is not differentiated along with the
field. See [`Rₕ`](@ref), which uses it to give back an element of whatever type the
restricted function returns.
"""
@inline function element(Wₕ::AbstractSpaceType, ::Type{T}) where {T}
    b = backend(Wₕ)
    # `similar` on an empty prototype rather than a `Vector{T}` literal, so the container
    # type stays the backend's and only the element type changes.
    v = similar(vector(b, 0), T, ndofs(Wₕ))
    return VectorElement{typeof(Wₕ), T, typeof(v)}(v, Wₕ)
end

function element(Wₕ::AbstractSpaceType, α::Number)
    return fill!(element(Wₕ, promote_type(_storage_eltype(Wₕ), typeof(α))), α)
end

"""
    element(Wₕ::AbstractSpaceType, v::AbstractVector) -> VectorElement

Returns a [`VectorElement`](@ref) for a grid space `Wₕ` with the same coefficients as `v`.
"""
@inline function element(Wₕ::AbstractSpaceType, v::AbstractVector)
    length(v) == ndofs(Wₕ) || throw(
        DimensionMismatch(
        "input vector has length $(length(v)), but the space has $(ndofs(Wₕ)) degrees of freedom.",
    ),
    )
    elem = element(Wₕ, promote_type(_storage_eltype(Wₕ), eltype(v)))
    # Into the storage, not the wrapper, for the same reason as the fill above: the
    # wrapper's only `copyto!` is the broadcast one, so a plain vector source reaches
    # Base's element-by-element `AbstractArray` copy and scalar-indexes a device array.
    copyto!(parent(elem), _element_coefficients(v))
    return elem
end

# The vector `element(Wₕ, v)` copies from: `v` itself, or the one a wrapper holds.
# BrambleSciMLExt adds a SciML `LinearSolution`, which is an `AbstractVector` around its
# `u`. A hook rather than an `element` method, so that loading the extension changes no
# method a caller of `element` was compiled against (gpena/Bramble.jl#755).
@inline _element_coefficients(v::AbstractVector) = v

"""
    ldiv!(uₕ::VectorElement, A::Factorization, F) -> VectorElement

Solve `A \\ F` and write the result into `uₕ` in place, mutating `parent(uₕ)` rather than
allocating a new vector.

`A` is a `factorize(A)` (or `lu`/`cholesky`/...) reused across several solves, and `F` a
plain vector or another `VectorElement` of matching length. With `ForwardDiff` loaded, a
`Dual` load against a real `A` is solved part by part against `A`, as `pde_solve(fact, F)`
does. Restricted to `Factorization` rather than any `A`: `LinearAlgebra` itself already
overloads `ldiv!` for a matrix `A` on an unrestricted `AbstractVector` destination, and
matching that breadth here would make every such call ambiguous between the two -- Julia
unable to tell whether the `VectorElement` destination or the `Factorization` source should
win.

# Examples

```julia
using LinearAlgebra: ldiv!
A, F = assemble(a, l; dirichlet = bcs)
uₕ = element(Wₕ)
ldiv!(uₕ, factorize(A), F)
```

See also [`element`](@ref), [`assemble`](@ref).
"""
@inline function ldiv!(uₕ::VectorElement, A::Factorization, F::AbstractVector)
    x = parent(uₕ)
    # The whole load is solved in place. A load split into parts (`_solve_by_parts`, a
    # `Dual` one) is solved part by part out of place and copied in: `b === F` is then
    # false by type, so that branch is all that is compiled for the parts.
    y = _solve_by_parts(b -> b === F ? ldiv!(x, A, b) : A \ b, F)
    y === x || copyto!(x, y)
    return uₕ
end

# ==============================================================================
# Indexing Interface
# ==============================================================================

@inline Base.@propagate_inbounds Base.getindex(uₕ::VectorElement, i) = getindex(uₕ.data, i)
@inline Base.@propagate_inbounds function Base.setindex!(uₕ::VectorElement, val, i)
    setindex!(uₕ.data, val, i)
    return uₕ
end

# Cartesian bounds checks
@inline function Base.checkbounds(
        ::Type{Bool}, uₕ::VectorElement{<:ScalarGridSpace}, I::CartesianIndex
)
    # A grid coordinate in range still has to land inside the coefficient vector, which
    # the constructor does not size against the mesh.
    li = LinearIndices(indices(mesh(uₕ)))
    return checkbounds(Bool, li, I) && checkbounds(Bool, uₕ.data, li[I])
end

"""
    getindex(uₕ::VectorElement{<:ScalarGridSpace}, I::CartesianIndex)

Access field degrees of freedom by grid coordinates through a `CartesianIndex`.

Translates spatial grid coordinates directly into flat linear coefficient offsets using the
mesh's `LinearIndices` with zero heap allocations and full `@inbounds` transparency.

`VectorElement` is an `AbstractVector`, so an `Integer` multi-index does **not** address grid
coordinates: it follows Base's own trailing-index rule for an `AbstractArray` with fewer
dimensions than indices given (`uₕ[k, 1] == parent(uₕ)[k]`, and any trailing index other than
`1` throws a `BoundsError`). Grid-coordinate access always goes through `CartesianIndex`
instead, which is what generic `AbstractVector` code (e.g. `SparseArrays`, which reads
`u[k, 1]` while building a sparse column) needs `uₕ[i, j]` to *not* mean.

# Examples

```julia
Ωₕ = mesh(domain(interval(0.0, 1.0) × interval(0.0, 1.0)), (10, 10))
Wₕ = gridspace(Ωₕ)
uₕ = element(Wₕ, 0.0)

# Set and get via CartesianIndex grid coordinates
I = CartesianIndex(2, 3)
uₕ[I] = 42.0
uₕ[I] == 42.0

# A bare Integer multi-index is linear (trailing-index) indexing, not grid coordinates
uₕ[5, 1] == parent(uₕ)[5]
```

See also: [`VectorElement`](@ref), [`ScalarGridSpace`](@ref), [`reshape`](@ref)
"""
@inline Base.@propagate_inbounds function Base.getindex(
        uₕ::VectorElement{<:ScalarGridSpace}, I::CartesianIndex
)
    @boundscheck checkbounds(uₕ, I)
    li = LinearIndices(indices(mesh(uₕ)))
    return @inbounds uₕ.data[li[I]]
end

"""
    setindex!(uₕ::VectorElement{<:ScalarGridSpace}, val, I::CartesianIndex) -> VectorElement

Mutate field degrees of freedom by grid coordinates through a `CartesianIndex`, in-place.

Translates spatial grid coordinates directly into flat linear coefficient offsets using the
mesh's `LinearIndices` with zero heap allocations and full `@inbounds` transparency.

`VectorElement` is an `AbstractVector`, so an `Integer` multi-index does **not** address grid
coordinates: it follows Base's own trailing-index rule for an `AbstractArray` with fewer
dimensions than indices given (`uₕ[k, 1] = v` writes `parent(uₕ)[k]`, and any trailing index
other than `1` throws a `BoundsError`). Grid-coordinate access always goes through
`CartesianIndex` instead, which is what generic `AbstractVector` code (e.g. `SparseArrays`,
which reads and writes `u[k, 1]` while building a sparse column) needs `uₕ[i, j] = val` to
*not* mean.

Returns `uₕ` matching Base collection conventions.
"""
@inline Base.@propagate_inbounds function Base.setindex!(
        uₕ::VectorElement{<:ScalarGridSpace}, val, I::CartesianIndex
)
    @boundscheck checkbounds(uₕ, I)
    li = LinearIndices(indices(mesh(uₕ)))
    @inbounds uₕ.data[li[I]] = val
    return uₕ
end

# Create a new, uninitialized VectorElement with the same space as the input.
#
# The result keeps `uₕ`'s own coefficient type, not the space's. Every operator allocates
# its output with this, so going back to the backend's type here would mean a Dual-valued
# grid function differenced into a Float64 one, which fails on the first store. For an
# element built the ordinary way the two coincide, so nothing changes for a Float64 run.
@inline function Base.similar(uₕ::VectorElement)
    v = similar(parent(uₕ))
    return VectorElement{typeof(space(uₕ)), eltype(v), typeof(v)}(v, space(uₕ))
end

# Broadcasting

# Enable broadcasting capabilities (e.g., uₕ .= vₕ .+ 1) for VectorElement.
Base.BroadcastStyle(::Type{<:VectorElement}) = Broadcast.ArrayStyle{VectorElement}()

# Define how to create a `similar` container for the broadcast result, preserving the space.
function Base.similar(
        bc::Broadcast.Broadcasted{Broadcast.ArrayStyle{VectorElement}}, ::Type{ElType}
) where {ElType}
    vec_elem = _find_vec_in_broadcast(bc)
    vec_elem === nothing &&
        throw(ArgumentError("No VectorElement found in broadcast expression"))
    return VectorElement(similar(parent(vec_elem), ElType), space(vec_elem))
end

"""
    _find_vec_in_broadcast(bc)

Internal helper to extract a [`VectorElement`](@ref) from a broadcast expression.

Recursively searches through the arguments of a broadcast expression tree to find
a `VectorElement` instance. This is used by the broadcasting machinery to determine
which function space should be used for the result.

# Arguments

  - `bc`: A broadcast expression, tuple of arguments, or individual value

# Returns

  - The first `VectorElement` found in the expression tree
  - `nothing` if no `VectorElement` is found

# Implementation notes

Uses multiple dispatch to handle:

  - `Broadcasted` objects: Extract and search arguments
  - `Tuple`s: Recursively search each element
  - `VectorElement`: Return immediately (found!)
  - Other types: Return `nothing` and continue searching

This enables broadcasts like `uₕ .+ vₕ .* 2` to automatically preserve the space information.
"""
_find_vec_in_broadcast(bc::Broadcast.Broadcasted) = _find_vec_in_broadcast(bc.args)
function _find_vec_in_broadcast(args::Tuple)
    return _find_vec_in_broadcast(_find_vec_in_broadcast(args[1]), Base.tail(args))
end
_find_vec_in_broadcast(x::VectorElement) = x
_find_vec_in_broadcast(::Any) = nothing
_find_vec_in_broadcast(::Tuple{}) = nothing
_find_vec_in_broadcast(a::VectorElement, rest) = a
_find_vec_in_broadcast(::Any, rest) = _find_vec_in_broadcast(rest)

# `dest .= expr` lowers to `copyto!(dest, bc)` and, absent a specialised method, runs
# Base's generic `AbstractArray` fallback: it indexes `bc[i]` on every iteration, and each
# `VectorElement` leaf re-enters `getindex`/`checkbounds` there, hiding the contiguous loop
# over `dest.data` from the compiler. Unwrapping every `VectorElement` leaf down to its own
# `parent` before delegating lets `copyto!` run directly against the backend's own storage
# instead -- the plain `Vector` broadcast loop for the default backend, whatever loop a
# GPU backend's own array type provides otherwise (gpena/Bramble.jl#181). Under
# `CpuThreaded` a host destination instead runs that same loop in static bands, one per
# thread, under `CpuThreadTeams` in those bands on the team, and under `CpuPolyester` in
# bands run under `Polyester.@batch` (gpena/Bramble.jl#357).
@inline function Base.copyto!(
        dest::VectorElement, bc::Broadcast.Broadcasted{Broadcast.ArrayStyle{VectorElement}}
)
    _check_broadcast_space(space(dest), bc)
    v = parent(dest)
    _broadcast_copyto!(locality(typeof(v)), execution_policy(space(dest)), v, _unwrap_broadcast(bc))
    return dest
end

# Routed through the broadcast `copyto!` above so a device or threaded destination never
# takes Base's element-by-element `AbstractArray` copy.
"""
    copyto!(dest::VectorElement, src::VectorElement) -> VectorElement

Copies the coefficients of `src` into `dest` in place, and returns `dest`.

`dest` and `src` must share one grid space (`===`); the size check alone is not enough.
"""
@inline function Base.copyto!(dest::VectorElement, src::VectorElement)
    size(dest) == size(src) || throw(
        DimensionMismatch(
        "dest has size $(size(dest)), but src has size $(size(src))."
    ),
    )
    return copyto!(dest, Broadcast.broadcasted(identity, src))
end

# A host destination is banded under `CpuThreaded`, `CpuPolyester` and `CpuThreadTeams`;
# every other pairing (`CpuSerial`, a device array) keeps the backend's own `copyto!`.
@inline _broadcast_copyto!(::HostLocality, ::CpuThreaded, v, bc) = _threaded_broadcast!(v, bc)
@inline function _broadcast_copyto!(::HostLocality, ::CpuPolyester, v, bc)
    return _polyester_broadcast!(v, _lift_refs(bc))
end
# `CpuThreadTeams` runs `CpuThreaded`'s `_broadcast_band!` on the team. The `Broadcasted`
# crosses `_team_bands!` behind a `Ref`, for the reason `_static_broadcast_ref!` gives (pinned
# by the `_team_broadcast_scalar` Enzyme case), and its `literal_pow` `Ref`s are lifted as
# `CpuPolyester`'s are.
@inline function _broadcast_copyto!(::HostLocality, ::CpuThreadTeams, v, bc)
    bc′ = _prepared_broadcast(v, _lift_refs(bc))
    _team_bands!(_broadcast_band!, Threads.nthreads(), v, Ref(bc′), axes(v, 1))
    return nothing
end
@inline function _broadcast_copyto!(::Locality, ::ExecutionPolicy, v, bc)
    copyto!(v, bc)
    return nothing
end

# What Base does before its own `copyto!(dest, bc)` loop: an operand that might alias `dest`
# without being `dest` itself is copied first, while `dest` on the right-hand side
# (`uₕ .= uₕ .+ vₕ`) is read in place, each point written only after it is read. Shared by
# the `CpuThreaded`, `CpuPolyester` and `CpuThreadTeams` arms so none repeats it.
@inline function _prepared_broadcast(v, bc)
    bc′ = Broadcast.preprocess(v, Broadcast.instantiate(bc))
    axes(v) == axes(bc′) || Broadcast.throwdm(axes(v), axes(bc′))
    return bc′
end

# Split over `Threads.nthreads()` static bands of the destination's indices through
# `_static_or_serial`, so a call from inside a user's own threaded region runs the bands in
# turn. Every point runs the same body as Base's loop, so the result equals the serial one
# bitwise.
@noinline function _threaded_broadcast!(v::AbstractVector, bc::Broadcast.Broadcasted)
    bc′ = _prepared_broadcast(v, bc)
    return _static_or_serial(_static_broadcast_ref!, _serial_bands!, _broadcast_band!,
        Threads.nthreads(), v, bc′, axes(v, 1))
end

# The threaded branch passes the `Broadcasted` behind a `Ref`, as `_polyester_broadcast!`
# does: by value, a tree that mixes an array with a plain value (`2.0 .* κ`) fails Enzyme's
# calling convention at the `_static_bands!` rule. Built here, past `_static_or_serial`'s
# check, the serial branch (a user's threaded region) keeps the `Broadcasted` unboxed.
@inline _static_broadcast_ref!(f::F, nbands::Int, v, bc, ax) where {F} = _static_bands!(
    f, nbands, v, Ref(bc), ax)

@inline _broadcast_band!(v, r::Base.RefValue, ax, nbands::Int, b::Int) = _broadcast_band!(
    v, r[], ax, nbands, b)

@noinline function _broadcast_band!(v, bc, ax, nbands::Int, b::Int)
    @inbounds @simd for i in _band_range(ax, nbands, b)
        v[i] = bc[i]
    end
    return nothing
end

# Unwraps the `Ref` before the region, as `_team_for!` does, so it never reaches the
# closure `_team_bands!` hands the hook (where it would escape and allocate).
@inline function _team_bands!(
        f::typeof(_broadcast_band!), nbands::Int, v, r::Base.RefValue, ax)
    return _team_bands!(f, nbands, v, r[], ax)
end

# `CpuPolyester`'s counterpart of `_threaded_broadcast!`: the same `_broadcast_band!` per
# band, run under `Polyester.@batch` by `_batch_broadcast!` instead of `_static_or_serial`.
@noinline function _polyester_broadcast!(v::AbstractVector, bc::Broadcast.Broadcasted)
    bc′ = _prepared_broadcast(v, bc)
    return _late(_batch_broadcast!, v, Ref(bc′), axes(v, 1))
end

"""
    _batch_broadcast!(v, bc, ax) -> Nothing

[`CpuPolyester`](@ref)'s `_polyester_broadcast!`, filled by `BramblePolyesterExt` (one
`_broadcast_band!` per band under `Polyester.@batch`). Its `src/` method only throws,
naming Polyester; `BramblePolyesterExt` defines the one that runs.
"""
@noinline function _batch_broadcast!(v, bc, ax)
    return _throw_cpubatch_without_polyester(:_batch_broadcast!)
end

# The `Broadcasted` behind a `Ref` (see `_polyester_broadcast!`): an Enzyme rule takes it as a
# mutable box, not by value (its arrays and plain values fail Enzyme's calling convention), and
# this method unwraps it for `BramblePolyesterExt`'s method, so the primal is the same call.
@inline _batch_broadcast!(v::AbstractVector, r::Base.RefValue, ax) = _late(
    _batch_broadcast!, v, r[], ax)

# What `_batch_broadcast!` hands `Polyester.@batch` in place of the `Broadcasted` tree:
# nested tuples holding only its styles, functions, leaf arrays and scalars, each node
# tagged so the tasks can tell it from a tuple leaf. `@batch` turns every leaf array into a
# `PtrArray` under its own `GC.@preserve`, so its argument box holds no GC reference and
# stays on the stack, and each task puts the tree back together with `_bc_host_rebuild`.
# The rebuild passes the style rather than recomputing it, since an `Extruded` leaf has no
# `BroadcastStyle` to combine, and the tag keeps the function's type, so a type used as the
# function (`Float64.(u)`) is still inferred after crossing as a `DataType`.
struct _BcHostNode{F} end
struct _BcHostExtruded end

function _bc_host_raw(bc::Broadcast.Broadcasted{S, A, F}) where {S, A, F}
    (
        _BcHostNode{F}(), bc.style, bc.f, map(_bc_host_raw, bc.args), bc.axes)
end
_bc_host_raw(e::Broadcast.Extruded) = (_BcHostExtruded(), e.x, e.keeps, e.defaults)
# A 0-dimensional `Array` of an isbits element type crosses as its one value, read once
# here: broadcasting a 0-dimensional array is broadcasting that value, and `preprocess`
# has already unaliased the leaf from the destination, so no task can see it change. Each
# task reads it back through `_BcHostZeroDim`, an isbits 0-dimensional array holding the
# value. Any other 0-dimensional array stays inside its `Extruded`, which puts Polyester's
# box on the heap: bytes, never the result.
struct _BcHostZeroDimTag end
function _bc_host_raw(e::Broadcast.Extruded{<:AbstractArray{T, 0}}) where {T}
    e.x isa Array && isbitstype(T) || return e
    return (_BcHostZeroDimTag(), e.x[], e.keeps, e.defaults)
end
_bc_host_raw(x) = x

struct _BcHostZeroDim{T} <: AbstractArray{T, 0}
    x::T
end
Base.size(::_BcHostZeroDim) = ()
Base.getindex(z::_BcHostZeroDim) = z.x

# `x .^ 2` lowers to `literal_pow` with `Ref(^)` and `Ref(Val(2))` leaves. Under
# `CpuPolyester` each would put Polyester's box on the heap, being mutable, and each is made
# by the caller's `broadcasted`, so it escapes into the `@noinline` `_polyester_broadcast!`.
# A `Ref` holding an isbits value is read once and crosses in a `_RefLeaf` instead, an
# isbits 0-dimensional array that `Broadcasted` indexes as it indexes a `Ref` (`x[]`). The
# lift runs in the inlined `_broadcast_copyto!` arm, so the caller's `Ref`s are never
# allocated. Any other `Ref` crosses as it is: bytes, never the result.
struct _RefLeaf{T} <: AbstractArray{T, 0}
    x::T
end
Base.size(::_RefLeaf) = ()
Base.getindex(r::_RefLeaf) = r.x

@inline function _lift_refs(bc::Broadcast.Broadcasted)
    return Broadcast.Broadcasted(bc.style, bc.f, map(_lift_refs, bc.args), bc.axes)
end
@inline _lift_refs(r::Base.RefValue{T}) where {T} = isbitstype(T) ? _RefLeaf{T}(r[]) : r
@inline _lift_refs(x) = x

@inline function _bc_host_rebuild(r::Tuple{_BcHostNode{F}, Any, Any, Tuple, Any}) where {F}
    return Broadcast.Broadcasted(r[2], r[3]::F, map(_bc_host_rebuild, r[4]), r[5])
end
@inline _bc_host_rebuild(r::Tuple{_BcHostExtruded, Any, Any, Any}) = Broadcast.Extruded(r[2], r[3], r[4])
@inline function _bc_host_rebuild(r::Tuple{_BcHostZeroDimTag, T, Any, Any}) where {T}
    return Broadcast.Extruded(_BcHostZeroDim{T}(r[2]), r[3], r[4])
end
@inline _bc_host_rebuild(x) = x

# Rebuild the same expression tree over each `VectorElement` leaf's own storage. The
# reconstructed `Broadcasted` carries no `VectorElement` among its args, so its own style
# is computed fresh from plain arrays/scalars -- ordinary array broadcasting, not this
# package's.
@inline _unwrap_broadcast(bc::Broadcast.Broadcasted) = Broadcast.Broadcasted(bc.f, map(_unwrap_broadcast, bc.args), bc.axes)
@inline _unwrap_broadcast(x::VectorElement) = parent(x)
@inline _unwrap_broadcast(x) = x

# Every `VectorElement` operand must share `dest`'s grid space: mixing spaces would
# silently index one operand's coefficients against another mesh's layout. One check
# before the loop, not per element -- mirrors `_find_vec_in_broadcast`'s tuple recursion.
@inline _check_broadcast_space(Wₕ, bc::Broadcast.Broadcasted) = _check_broadcast_space(Wₕ, bc.args)
@inline function _check_broadcast_space(Wₕ, args::Tuple)
    _check_broadcast_space(Wₕ, args[1])
    return _check_broadcast_space(Wₕ, Base.tail(args))
end
@inline _check_broadcast_space(Wₕ, ::Tuple{}) = nothing
@inline function _check_broadcast_space(Wₕ, x::VectorElement)
    space(x) === Wₕ || _throw_broadcast_space_mismatch()
    return nothing
end
@inline _check_broadcast_space(Wₕ, ::Any) = nothing

@noinline _throw_broadcast_space_mismatch() = throw(
    ArgumentError("VectorElement operands in a broadcast must share the same grid space"),
)

# Broadcast rather than `similar(vₕ[i])`, so the result type promotes with the scalar (a
# `Dual` times a `Float64` element gives a `Dual` element). The scalar case `a * uₕ` is
# Base's `a .* A`. `Val(D)` unrolls the tuple.
@inline Base.:*(uₕ::VectorElement, vₕ::NTuple{D, VectorElement}) where {D} = ntuple(i -> vₕ[i] .* uₕ, Val(D))

@inline Base.:*(a::Number, vₕ::NTuple{D, VectorElement}) where {D} = ntuple(i -> a .* vₕ[i], Val(D))

@inline Base.:*(Vₕ::NTuple{D, VectorElement}, a::Number) where {D} = a * Vₕ
@inline Base.:*(Vₕ::NTuple{D, VectorElement}, uₕ::VectorElement) where {D} = uₕ * Vₕ

"""
    f::Function * uₕ::VectorElement{<:ScalarGridSpace} -> VectorElement
    uₕ::VectorElement{<:ScalarGridSpace} * f::Function -> VectorElement

Project the continuous function `f` onto `uₕ`'s own space and scale `uₕ` pointwise by it
(gpena/Bramble.jl#197): equivalent to `Rₕ(space(uₕ), f) .* uₕ`, computed as a single
`VectorElement` allocation (`Rₕ!` projects `f` directly into it, then it is scaled by `uₕ`
in place) rather than one allocation for the projection and a second for the broadcast.

`f` is restricted to `space(uₕ)` first, so `(x -> x[1] < 1) * uₕ` is an ordinary
`VectorElement`. Only scalar spaces have a method: on a composite element the product
is a `MethodError` (gpena/Bramble.jl#702); scale a leaf `uₕ(i)` instead.
"""
@inline function Base.:*(f::F, uₕ::VectorElement{<:ScalarGridSpace}) where {F <: Function}
    Wₕ = space(uₕ)
    # Same destination type `Rₕ(Wₕ, f) .* uₕ` would have promoted to, allocated once and
    # filled in place (`Rₕ!`) instead of allocating a projected element and then a second
    # array for the broadcast.
    dest = element(Wₕ, promote_type(_restriction_eltype(Wₕ, f), eltype(uₕ)))
    Rₕ!(dest, f)
    dest .*= uₕ
    return dest
end
@inline Base.:*(uₕ::VectorElement{<:ScalarGridSpace}, f::F) where {F <: Function} = f * uₕ

# --- Display ---------------------------------------------------------------------- #
#
# `VectorElement` is an `AbstractVector`, so without a `summary` of its own it inherited
# the default one: 615 characters of nested type parameters in the header above its values
# (gpena/Bramble.jl#17).

function Base.show(io::IO, uₕ::VectorElement)
    print(
        io,
        "VectorElement{$(dim(space(uₕ)))D, $(eltype(uₕ)), ",
        length(parent(uₕ)),
        " dofs}"
    )
    return nothing
end

function Base.show(io::IO, ::MIME"text/plain", uₕ::VectorElement)
    return show_block(io) do io
        pp = PrettyPrinter(io)
        print_type_header(io, "VectorElement", dim(space(uₕ)), eltype(uₕ))
        println(io, ":")

        pp_indented = with_indent(pp, 1)
        print_key_value(pp_indented, "Space", sprint(show, space(uₕ)); separator = ": ")
        # The values themselves, through the backing array's own display, which already
        # abbreviates a long vector rather than printing every entry.
        print_indent(pp_indented)
        printstyled(io, "Values"; color = :green)
        print(io, ": ")
        return print(IOContext(io, :compact => true, :limit => true), parent(uₕ))
    end
end

Base.summary(uₕ::VectorElement) = sprint(show, uₕ)
