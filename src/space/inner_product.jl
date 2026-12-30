################################################################################
#                         Discrete L² Inner Products                           #
################################################################################

# The inner products `innerₕ`, `inner₊` and their directional forms.
# The rest moved out: the norms to `norms.jl`, `inner_Γ` to `inner_gamma.jl`, the `_dot`
# kernels to `dot_kernels.jl`, and the per-marker masks to `mesh/marker_masks.jl`.

#=
Which argument each product accepts, and why they differ.

  innerₕ, normₕ, norm₁ₕ, snorm₁ₕ   a grid function on a scalar or a composite space
  inner₊, norm₊                    a tuple of grid functions, one per direction

The cell-measure product weights one value per grid point, so it is defined for a
scalar grid function. A component of a composite grid function is itself a scalar
grid function -- `components(uₕ)[i]` has a ScalarGridSpace -- so those are accepted
and are the way to take the product of one component.

The staggered product weights a different direction per entry, so its argument is a
tuple with one grid function per direction: the gradient ∇ₕ(uₕ) is exactly that
shape. In one dimension a one-tuple and the grid function coincide, so the scalar
form is accepted there.

`inner₊` and `innerₕ` are each spelled twice in this package, and the two meanings do not
live in the same layer. Here they take grid functions and return a **number**. In
`src/operators/inner.jl` they take operators and return an **AST node** for a form to
be assembled from. CONTEXT.md draws that line at the domain level. A form is symbolic. A
grid function is data.

The two families are kept from colliding by the `NTuple{N,<:Tuple}` restriction on the
symbolic tuple overload. A tuple of grid functions is not a tuple of tuples, so it cannot
reach the symbolic method, and the `@generated` methods below stay reachable. Widening
either side makes the two collide. The constraint is asserted in
`test/form/inner_products.jl`, testset "Symbolic and numeric families stay apart", so a
change to either signature fails a test rather than silently returning the wrong kind of
thing.

A composite grid function is deliberately not accepted by the tuple products: it is a
stack of scalar functions with no single directional weighting of its own. The
cell-measure products take it as the product space does, summing over its components.
The operators are the other way round: Rₕ, avgₕ and every difference, jump and
average apply componentwise and take any grid function.
=#

#=
`markers`, on `innerₕ` and the directional products, follows the `Rₕ!`/`avgₕ!`
`markers::NTuple{N,Symbol} = NTuple{0,Symbol}()` precedent exactly: the default empty tuple
is a zero-cost, compile-time-known branch to the original unmasked sum, and a non-empty tuple
restricts the sum to the union of the labelled regions' points.

This is a *masked sum of the existing cell measures*, not a surface integral; the two are
not interchangeable and differ by a factor of `h`. Measured on a 5×5 uniform mesh of the unit
square, restricted to `:bottom`: the masked sum here gives 0.125, which scales like `h` and
vanishes under refinement, where the true boundary integral `∫_Γ u v ds` gives 1.0 and is
mesh-independent. See `inner_Γ` below (gpena/Bramble.jl#157).
=#

"""
    innerₕ(uₕ::VectorElement, vₕ::VectorElement; markers = ()) -> Number

Returns the discrete ``L^2`` inner product of the grid functions `uₕ` and `vₕ`, weighting each point by its cell measure.

  - 1D case

```math
(\\textrm{u}_h, \\textrm{v}_h)_h \\vcentcolon = \\sum_{i=1}^N |\\square_{i}| \\textrm{u}_h(x_i) \\textrm{v}_h(x_i)
```

  - 2D case

```math
(\\textrm{u}_h, \\textrm{v}_h)_h \\vcentcolon = \\sum_{i=1}^{N_x} \\sum_{j=1}^{N_y} |\\square_{i,j}| \\textrm{u}_h(x_i,y_j) \\textrm{v}_h(x_i,y_j)
```

  - 3D case

```math
(\\textrm{u}_h, \\textrm{v}_h)_h \\vcentcolon = \\sum_{i=1}^{N_x} \\sum_{j=1}^{N_y}  \\sum_{l=1}^{N_z}  |\\square_{i,j,l}| \\textrm{u}_h(x_i,y_j,z_l) \\textrm{v}_h(x_i,y_j,z_l)
```

On a [`CompositeGridSpace`](@ref) it is the inner product of the product space, the sum of
the component-wise products:

```math
(\\textrm{u}_h, \\textrm{v}_h)_h = \\sum_{c=1}^{N_c} (\\textrm{u}_h^{(c)}, \\textrm{v}_h^{(c)})_h
```

which is the only meaning it can have, so there is nothing ambiguous about accepting one.
The two grid functions must have the same number of components.

`uₕ` and `vₕ` must live on the same mesh, the same object or one with the same points (two
`gridspace` calls over one mesh qualify); otherwise an `ArgumentError` is thrown, since the
weights are read from `space(uₕ)`. The same holds for every inner product in this file.

`markers` restricts the sum to the union of the labelled regions' points (a masked sum of
the same cell measures, not a surface integral; see the note on `_combined_mask` in `mesh/marker_masks.jl`).

A complex `uₕ` is conjugated, as in every inner product in this file
(gpena/Bramble.jl#644): each term is
``\\overline{\\textrm{u}_h(x_i)} \\textrm{v}_h(x_i)``, so `innerₕ(uₕ, uₕ)` is real and
non-negative. The result has the element type of the data promoted with the mesh's: complex
for complex data, a `Dual` for `ForwardDiff.Dual` data.

# Examples

```jldoctest
using Bramble
Wₕ = gridspace(mesh(domain(interval(0.0, 1.0)), 101))
uₕ = Rₕ(Wₕ, x -> 1.0)
isapprox(innerₕ(uₕ, uₕ), 1.0; atol = 1.0e-12) && isapprox(normₕ(uₕ), 1.0; atol = 1.0e-12)

# output
true
```
"""
@inline function innerₕ(
        uₕ::VectorElement{<:ScalarGridSpace},
        vₕ::VectorElement{<:ScalarGridSpace};
        markers::NTuple{N, Symbol} = NTuple{0, Symbol}()
) where {N}
    return inner₊(uₕ, vₕ, Val(()); markers = markers)
end

# Summed over the leaves (`components` flattens any nesting), so the leaf counts are
# compared at run time: a nested composite's type parameter `N` counts top-level
# sub-spaces, not leaves. `markers` restricts each leaf to the same regions. The terms are
# added by `+`, left to right as `sum` adds them: inside another reduction `sum` was left
# uninferred and boxed them.
@inline function innerₕ(
        uₕ::VectorElement{<:CompositeGridSpace},
        vₕ::VectorElement{<:CompositeGridSpace};
        markers::NTuple{N, Symbol} = NTuple{0, Symbol}()
) where {N}
    uc = components(_checked_length(:innerₕ, uₕ))
    vc = components(_checked_length(:innerₕ, vₕ))
    length(uc) == length(vc) || _throw_innerh_leaf_mismatch(length(uc), length(vc))
    return +(map((u, v) -> innerₕ(u, v; markers = markers), uc, vc)...)
end

@noinline function _throw_innerh_leaf_mismatch(n::Int, m::Int)
    throw(
        DimensionMismatch(
        "innerₕ needs the same number of leaf components on both sides; got $n and $m"
    ),
    )
end

################################################################################
#                    Discrete Modified L² Inner Product                        #
################################################################################

"""
    inner₊(uₕ::VectorElement, vₕ::VectorElement, ::Val{S}; markers = ()) -> Number

Returns the discrete inner product of the grid functions `uₕ` and `vₕ` weighted by the
staggered set `S ⊆ 1:D`, [`weights`](@ref)`(space(uₕ), Val(S))`: entry `I` weighs
``\\prod_{d \\in S} h_d(I_d) \\cdot \\prod_{d \\notin S} h_d(I_d + 1/2)`` (gpena/Bramble.jl#115,
#234).

`Val(())` is [`innerₕ`](@ref), and `Val((1,))`/`Val((2,))`/`Val((3,))` are
[`inner₊ₓ`](@ref)/[`inner₊ᵧ`](@ref)/[`inner₊₂`](@ref) respectively -- those four functions
are aliases of this one, sharing its implementation, and return the identical number to it
because [`weights`](@ref)`(Wₕ, Val(S))` returns the very same stored `SeparableWeights` for
those four `S`, not a recomputed one. Every other `S` -- a pair, or the full `1:D` combination --
reduces against a lazily-computed [`SeparableWeights`](@ref) instead, through the
`_dot`/`_dot_masked` specializations (`dot_kernels.jl`), so no `O(n^D)` vector is ever materialised for
it.

An `S` that is not a repeat-free subset of `1:D` throws an `ArgumentError`, as the symbolic
`inner₊(p, q, Val(S))` does.

`markers` restricts the sum to the union of the labelled regions' points, as it does for
[`innerₕ`](@ref) (a masked sum of the weight above, not a surface integral).

A complex `uₕ` is conjugated and the result has the data's element type, as for
[`innerₕ`](@ref).

Defined for grid functions of a [`ScalarGridSpace`](@ref) only, the same restriction every
other `inner₊*` in this file has: a composite grid function has no single weighting of its
own; take a scalar component of it with [`components`](@ref) first, which is itself a
scalar grid function and is accepted.

# Examples

```jldoctest
using Bramble
Ωₕ = mesh(domain(interval(0.0, 1.0) × interval(0.0, 1.0)), (6, 5), (true, true))
Wₕ = gridspace(Ωₕ)
uₕ = Rₕ(Wₕ, x -> 1.0)
inner₊(uₕ, uₕ, Val(())) == innerₕ(uₕ, uₕ)

# output
true
```

See also: [`inner₊`](@ref), [`weights`](@ref), [`SeparableWeights`](@ref).
"""
@inline function inner₊(
        uₕ::VectorElement{<:ScalarGridSpace},
        vₕ::VectorElement{<:ScalarGridSpace},
        ::Val{S};
        markers::NTuple{N, Symbol} = NTuple{0, Symbol}()
) where {S, N}
    _check_inner_meshes(uₕ, vₕ)
    w = weights(space(uₕ), Val(S))
    policy = execution_policy(space(uₕ))
    N == 0 && return _dot(policy, uₕ.data, w, vₕ.data)
    mask = _combined_marked_indices(mesh(space(uₕ)), markers)
    return _dot_masked(policy, uₕ.data, w, vₕ.data, mask)
end

# Every numeric inner product of two scalar grid functions reaches the one above, so the
# mesh is checked there: once per call, once per leaf of a composite and once per entry of
# a tuple. The weights are those of `space(uₕ)`, so a `vₕ` on another mesh of the same
# size would be read at the wrong points (gpena/Bramble.jl#701). The rule is `form`'s
# (`_same_mesh`): two `gridspace` calls over one mesh pass, unlike a broadcast (#181).
@inline function _check_inner_meshes(uₕ::VectorElement, vₕ::VectorElement)
    Ωu, Ωv = mesh(space(uₕ)), mesh(space(vₕ))
    _same_mesh(Ωu, Ωv) || _throw_inner_mesh_mismatch(Ωu, Ωv)
    return nothing
end

@noinline function _throw_inner_mesh_mismatch(Ωu, Ωv)
    nu, nv = npoints(Ωu, Tuple), npoints(Ωv, Tuple)
    # Equal counts would print two equal tuples, which show no reason for the refusal.
    which = nu == nv ? "another mesh of the same shape, $(nu) points" :
            "meshes of $(nu) and $(nv) points"
    throw(
        ArgumentError(
        "an inner product needs both grid functions on the same mesh; they live on " *
        "$(which).",
    ),
    )
end

"""
    inner₊ₓ(uₕ::VectorElement, vₕ::VectorElement; markers = ()) -> Number

Returns the discrete modified ``L^2`` inner product of the grid functions `uₕ` and `vₕ` associated with the first variable.

For [`VectorElement`](@ref)s, it is defined as

  - 1D case

```math
(\\textrm{u}_h, \\textrm{v}_h)_+ \\vcentcolon = \\sum_{i=1}^{N_x} h_{i} \\textrm{u}_h(x_i) \\textrm{v}_h(x_i)
```

  - 2D case

```math
(\\textrm{u}_h, \\textrm{v}_h)_{+x} \\vcentcolon = \\sum_{i=1}^{N_x}\\sum_{j=1}^{N_y}  h_{x,i} h_{y,j+1/2}  \\textrm{u}_h(x_i,y_j) \\textrm{v}_h(x_i,y_j)
```

  - 3D case

```math
(\\textrm{u}_h, \\textrm{v}_h)_{+x} \\vcentcolon = \\sum_{i=1}^{N_x}\\sum_{j=1}^{N_y}\\sum_{l=1}^{N_z}   h_{x,i} h_{y,j+1/2} h_{z,l+1/2}  \\textrm{u}_h(x_i,y_j,z_l) \\textrm{v}_h(x_i,y_j,z_l).
```

Defined for grid functions of a [`ScalarGridSpace`](@ref) only. A grid function of a
composite grid space is rejected at dispatch; take a scalar component of it with
[`components`](@ref) first, which is itself a scalar grid function and is accepted.

`markers` restricts the sum as it does for [`innerₕ`](@ref) (a masked sum, not a surface
integral).
"""
@inline inner₊ₓ(
    uₕ::VectorElement{<:ScalarGridSpace},
    vₕ::VectorElement{<:ScalarGridSpace};
    markers::NTuple{N, Symbol} = NTuple{0, Symbol}()
) where {N} = inner₊(uₕ, vₕ, Val((1,)); markers = markers)

"""
    inner₊ᵧ(uₕ::VectorElement, vₕ::VectorElement; markers = ()) -> Number

Returns the discrete modified ``L^2`` inner product of the grid functions `uₕ` and `vₕ`
associated with the second variable, the ``y`` direction.

For [`VectorElement`](@ref)s, it is defined as

  - 2D case

```math
(\\textrm{u}_h, \\textrm{v}_h)_{+y} \\vcentcolon = \\sum_{i=1}^{N_x}\\sum_{j=1}^{N_y}   h_{x,i+1/2} h_{y,j}   \\textrm{u}_h(x_i,y_j) \\textrm{v}_h(x_i,y_j)
```

  - 3D case

```math
(\\textrm{u}_h, \\textrm{v}_h)_{+y} \\vcentcolon = \\sum_{i=1}^{N_x}\\sum_{j=1}^{N_y}\\sum_{l=1}^{N_z}   h_{x,i+1/2} h_{y,j} h_{z,l+1/2} \\textrm{u}_h(x_i,y_j,z_l) \\textrm{v}_h(x_i,y_j,z_l).
```

Defined for grid functions of a [`ScalarGridSpace`](@ref) only. A grid function of a
composite grid space is rejected at dispatch; take a scalar component of it with
[`components`](@ref) first, which is itself a scalar grid function and is accepted.

`markers` restricts the sum as it does for [`innerₕ`](@ref) (a masked sum, not a surface
integral).
"""
@inline inner₊ᵧ(
    uₕ::VectorElement{<:ScalarGridSpace},
    vₕ::VectorElement{<:ScalarGridSpace};
    markers::NTuple{N, Symbol} = NTuple{0, Symbol}()
) where {N} = inner₊(uₕ, vₕ, Val((2,)); markers = markers)

"""
    inner₊₂(uₕ::VectorElement, vₕ::VectorElement; markers = ()) -> Number

Returns the discrete modified ``L^2`` inner product of the grid functions `uₕ` and `vₕ` associated with the `z` variable

```math
(\\textrm{u}_h, \\textrm{v}_h)_{+z} \\vcentcolon = \\sum_{i=1}^{N_x}\\sum_{j=1}^{N_y}\\sum_{l=1}^{N_z}  h_{x,i+1/2} h_{y,j+1/2} h_{z,l} \\textrm{u}_h(x_i,y_j,z_l) \\textrm{v}_h(x_i,y_j,z_l).
```

Defined for grid functions of a [`ScalarGridSpace`](@ref) only. A grid function of a
composite grid space is rejected at dispatch; take a scalar component of it with
[`components`](@ref) first, which is itself a scalar grid function and is accepted.

`markers` restricts the sum as it does for [`innerₕ`](@ref) (a masked sum, not a surface
integral).
"""
@inline inner₊₂(
    uₕ::VectorElement{<:ScalarGridSpace},
    vₕ::VectorElement{<:ScalarGridSpace};
    markers::NTuple{N, Symbol} = NTuple{0, Symbol}()
) where {N} = inner₊(uₕ, vₕ, Val((3,)); markers = markers)

@noinline _throw_inner_plus_bounds(d) = throw(BoundsError(inner₊, d))

# Selects between literal `Val`s, one arm per direction -- the same shape as
# `_dispatch_dim` (stencil.jl): a runtime `Integer` never reaches `Val` directly, since
# `Val(d)` built from a non-constant `d` boxes it and nothing downstream can constant-fold
# (gpena/Bramble.jl#146). Always three arms regardless of the mesh a caller eventually
# applies the result to, exactly as the vectorial operator aliases' `getindex` is -- an out-of-range
# direction is caught downstream, by the operator the index yields.
@inline function _inner_plus_val(d::Integer)
    d == 1 && return Val(1)
    d == 2 && return Val(2)
    d == 3 && return Val(3)
    _throw_inner_plus_bounds(d)
end

"""
    inner₊(uₕ::VectorElement, vₕ::VectorElement, d; markers = ()) -> Number

Returns [`inner₊ₓ`](@ref)/[`inner₊ᵧ`](@ref)/[`inner₊₂`](@ref)`(uₕ, vₕ; markers)`, selected by
`d`: an `Integer` (`1`, `2` or `3`) or a `Symbol` (`:x`, `:y` or `:z`) (gpena/Bramble.jl#341).

This is the preferred spelling: `inner₊(uₕ, vₕ, :x)` over `inner₊ₓ(uₕ, vₕ)`, which stays
reachable as a plain alias.

An `Integer` outside `1:3` throws a `BoundsError`; a `Symbol` that is not `:x`/`:y`/`:z`
throws an `ArgumentError`.

`inner₊` also destructures and indexes like the vectorial operator aliases
(gpena/Bramble.jl#340): `ix, iy, iz = inner₊` binds `inner₊ₓ`, `inner₊ᵧ`, `inner₊₂` (the
very same function objects, not copies), and `inner₊[1]`/`inner₊[:x]` (through
`length`/`firstindex`/`lastindex`/`getindex`/iteration) index into that same triple.

# Examples

```jldoctest
using Bramble
Ωₕ = mesh(domain(interval(0.0, 1.0) × interval(0.0, 1.0)), (6, 5), (true, true))
Wₕ = gridspace(Ωₕ)
uₕ = Rₕ(Wₕ, x -> 1.0)
inner₊(uₕ, uₕ, :x) == inner₊(uₕ, uₕ, 1)

# output
true
```

See also: [`inner₊ₓ`](@ref), [`inner₊ᵧ`](@ref), [`inner₊₂`](@ref).
"""
@inline function inner₊(
        uₕ::VectorElement{<:ScalarGridSpace},
        vₕ::VectorElement{<:ScalarGridSpace},
        d::Integer;
        markers::NTuple{N, Symbol} = NTuple{0, Symbol}()
) where {N}
    return inner₊(uₕ, vₕ, _inner_plus_val(d); markers = markers)
end

@inline function inner₊(
        uₕ::VectorElement{<:ScalarGridSpace},
        vₕ::VectorElement{<:ScalarGridSpace},
        s::Symbol;
        markers::NTuple{N, Symbol} = NTuple{0, Symbol}()
) where {N}
    return inner₊(uₕ, vₕ, _dim_index(s); markers = markers)
end

# --- Iteration and indexing protocol ------------------------------------------------- #
# `inner₊ₓ`/`inner₊ᵧ`/`inner₊₂` are spliced in as literals, so `inner₊[2]` is a call to a
# `@inline` function of a literal `Int` against literal comparisons -- the compiler
# constant-folds it to the concrete function. Written by hand, following the vectorial
# operator aliases `@operator_family` builds, `Tuple` and `collect` included. No
# `Base.eltype` method, as there: it would be an invalidation root (#1416).
@inline Base.iterate(::typeof(inner₊)) = (inner₊ₓ, 2)
@inline Base.iterate(::typeof(inner₊), state::Int) = state == 2 ? (inner₊ᵧ, 3) :
                                                     state == 3 ? (inner₊₂, 4) : nothing
@inline Base.length(::typeof(inner₊)) = 3
@inline Base.firstindex(::typeof(inner₊)) = 1
@inline Base.lastindex(::typeof(inner₊)) = 3
@inline Base.Tuple(::typeof(inner₊)) = (inner₊ₓ, inner₊ᵧ, inner₊₂)
@inline Base.collect(::typeof(inner₊)) = Union{
    typeof(inner₊ₓ), typeof(inner₊ᵧ), typeof(inner₊₂)}[inner₊ₓ, inner₊ᵧ, inner₊₂]
@inline function Base.getindex(::typeof(inner₊), i::Integer)
    i == 1 && return inner₊ₓ
    i == 2 && return inner₊ᵧ
    i == 3 && return inner₊₂
    throw(BoundsError(inner₊, i))
end
@inline function Base.getindex(::typeof(inner₊), s::Symbol)
    s === :x && return inner₊ₓ
    s === :y && return inner₊ᵧ
    s === :z && return inner₊₂
    throw(ArgumentError("the coordinate direction must be :x, :y or :z, got :$s"))
end

get_dimension_from_type(::Type{<:NTuple{D, Any}}) where {D} = D
get_dimension_from_type(::Type{<:VectorElement{S}}) where {S} = dim(mesh_type(S))
get_dimension_from_type(::Type) = nothing

# The spatial dimension of a tuple's *elements*, which is not the tuple's arity: a mixed
# term such as (Dx*u, Mx*u) on a one-dimensional mesh is a 2-tuple whose elements are 1D.
#
# Read through `fieldtypes`, which a 1-tuple also supports.
function _tuple_element_dim(::Type{T}) where {T <: Tuple}
    ft = fieldtypes(T)
    return isempty(ft) ? nothing : get_dimension_from_type(first(ft))
end

# `@generated` is load-bearing here, not just this file's house style (bramble-verification
# §1). An ordinary function computing `D`/`mesh_dim` this same way and passing them on as
# `Val(D)`/`Val(mesh_dim)` inferred to `Any` and allocated (112–592 B across 1D/2D/3D,
# scalar and tuple inputs), where the `@generated` version below infers concretely and
# allocates 0. The difference is constant propagation, not type stability. `D`/`mesh_dim`
# come out of a several-branch `if`/`something` chain, and while that chain's return type is
# already concrete (`Tuple{Int,Int}`), Julia's inliner does not reliably fold it down to the
# *specific* compile-time value `Val(D)` needs from inside a caller. A plain `map` or `sum`
# over an already concretely-sized `Tuple` is unrolled and specialized by Julia on its own
# (the stencil primitives, which do not need `@generated`).
function _generate_inner_plus_body(u_type, v_type, result_kind::Symbol)
    dim_u = get_dimension_from_type(u_type)
    dim_v = get_dimension_from_type(v_type)

    # Every `Tuple`, not only an `NTuple`: a tuple whose entries differ in type, such as
    # ∇ₕ(u) in 2D or a composite component beside a plain grid function, is no `NTuple`.
    u_is_tuple = u_type <: Tuple
    v_is_tuple = v_type <: Tuple

    # Two tuples must have the same arity; otherwise the extra entries would be dropped
    # silently. The message is spliced in as a String, as in the scalar branch below.
    if u_is_tuple && v_is_tuple && fieldcount(u_type) != fieldcount(v_type)
        len_u, len_v = fieldcount(u_type), fieldcount(v_type)
        return :(throw(DimensionMismatch($("Tuple lengths $len_u and $len_v do not match"))))
    end

    # The entries of one tuple must live on meshes of one dimension: the direction count
    # below is read off the first entry only, so a mix would be summed along the wrong
    # directions, or fail deep inside, depending on the order of the entries.
    for (is_tuple, T) in ((u_is_tuple, u_type), (v_is_tuple, v_type))
        is_tuple || continue
        dims = unique(filter(!isnothing, map(get_dimension_from_type, fieldtypes(T))))
        if length(dims) > 1
            msg = "Tuple entries live on meshes of dimensions $(join(dims, ", "))"
            return :(throw(DimensionMismatch($msg)))
        end
    end

    # Prefer tuple arity when tuples are provided (e.g., inner₊((a,b), (c,d)) even in 1D).
    D = if u_is_tuple
        dim_u
    elseif v_is_tuple
        dim_v
    elseif !isnothing(dim_u) && !isnothing(dim_v)
        if dim_u == dim_v
            dim_u
        else
            # The message is built here and spliced in as a String. Writing the
            # interpolation inside the quoted string would defer it to run time,
            # where dim_u and dim_v do not exist, and the call would raise
            # UndefVarError instead of the intended error.
            return :(throw(DimensionMismatch($("Dimensions $dim_u and $dim_v do not match"))))
        end
    elseif !isnothing(dim_u)
        dim_u
    elseif !isnothing(dim_v)
        dim_v
    else
        return :(throw(
            ArgumentError(
            $("Could not determine dimension from input types $u_type and $v_type")
        ),
        ))
    end

    # Direction count for the underlying space (fallback to 1 if unknown).
    # For tuple inputs we want the *spatial* dimension of the element type, not
    # the tuple arity (which can exceed the mesh dimension in mixed terms such as
    # `(Dx*u, Mx*u)` on 1D meshes).
    u_elem_dim = u_is_tuple ? _tuple_element_dim(u_type) : nothing
    v_elem_dim = v_is_tuple ? _tuple_element_dim(v_type) : nothing
    mesh_dim = something(
        u_elem_dim,
        v_elem_dim,
        (!u_is_tuple && !isnothing(dim_u)) ? dim_u : nothing,
        (!v_is_tuple && !isnothing(dim_v)) ? dim_v : nothing,
        1
    )

    terms = map(1:D) do i
        u_component = u_is_tuple ? :(uₕ[$i]) : :uₕ
        v_component = v_is_tuple ? :(vₕ[$i]) : :vₕ
        dir = min(i, mesh_dim) # avoid out-of-bounds when tuples are longer than spatial dim
        return :(inner₊($u_component, $v_component, Val(($dir,))))
    end

    if result_kind === :sum
        return :(+($(terms...)))
    else
        return :($(Expr(:tuple, terms...)))
    end
end

"""
    inner₊(uₕ::VectorElement, vₕ::VectorElement) -> Number
    inner₊(uₕ::VectorElement, vₕ::VectorElement, ::Type{Tuple}) -> Tuple
    inner₊(uₕ::NTuple{D, VectorElement}, vₕ::NTuple{D, VectorElement}) -> Number

Returns the discrete modified ``L^2`` inner product of the grid functions `uₕ` and `vₕ`.

If the `Tuple` argument is given, it returns a `D`-tuple of all ``\\textrm{inner}_{x_i,+}`` applied to its input arguments, where `D` is the topological dimension of the mesh associated with the elements.

If `NTuple`s of [`VectorElement`](@ref) are passed as input arguments, it returns the sum of all inner products ``(\\textrm{u}_h[i],\\textrm{v}_h[i])_{+x_i}``.

For [`VectorElement`](@ref)s, the definition is given by

  - 1D case

```math
(\\textrm{u}_h, \\textrm{v}_h)_+ \\vcentcolon = \\sum_{i=1}^{N_x} h_{i} \\textrm{u}_h(x_i) \\textrm{v}_h(x_i)
```

  - 2D case

```math
(\\textrm{u}_h, \\textrm{v}_h)_+ \\vcentcolon = (\\textrm{u}_h, \\textrm{v}_h)_{+x} + (\\textrm{u}_h, \\textrm{v}_h)_{+y}
```

  - 3D case

```math
(\\textrm{u}_h, \\textrm{v}_h)_+ \\vcentcolon = (\\textrm{u}_h, \\textrm{v}_h)_{+x} + (\\textrm{u}_h, \\textrm{v}_h)_{+y} + (\\textrm{u}_h, \\textrm{v}_h)_{+z}.
```

See the definitions of [`inner₊ₓ`](@ref), [`inner₊ᵧ`](@ref), and [`inner₊₂`](@ref) for more details.

Defined for grid functions of a [`ScalarGridSpace`](@ref) only, and for tuples whose
entries are such grid functions. A grid function of a composite grid space raises a
`MethodError`; take a scalar component of it with [`components`](@ref) first, which is
itself a scalar grid function and is accepted.
"""
@generated inner₊(uₕ, vₕ) = :($(_generate_inner_plus_body(uₕ, vₕ, :sum)))
@generated inner₊(uₕ, vₕ, ::Type{Tuple}) = :($(_generate_inner_plus_body(uₕ, vₕ, :tuple)))
