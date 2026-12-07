##############################################################################
#                                                                            #
#                  Shared stencil traversal and alias framework              #
#                                                                            #
##############################################################################

#=
# stencil.jl

The direction traits, argument checks, one-sided traversal and alias/docstring generators
shared by the difference, average, jump and shift families and the inner products. The
centered traversal and its three-point precondition stay in `difference_engine.jl`.
=#

# --- Direction traits -------------------------------------------------------------- #
abstract type GridDirection end
struct Forward <: GridDirection end
struct Backward <: GridDirection end
# `D̃`: the forward traversal over the averaged spacing ``(h_i + h_{i+1})/2``. Its stencil
# is `Forward()`'s; only `_compute_difference` reads the spacing differently, averaging the
# two raw spacings itself, so the engines take the mesh's own spacings array (difference_engine.jl).
struct Star <: GridDirection end

# --- Argument validation shared by every operator ----------------------------------- #
# Thrown rather than asserted: these check caller arguments, and an @assert reports a
# size mismatch as an AssertionError, which is not what a caller should have to catch.
@noinline _throw_stencil_dim_error(
    dim::Integer, D::Integer) = throw(ArgumentError("the stencil direction must be between 1 and $D, got $dim"))

# The one direction check every operator calls. The type comes first: `true == 1`, so
# `Val(true)` would pass the range alone and stand for the first axis (gpena/Bramble.jl#689).
# Any other integer (`Int32`, `UInt`) is a direction. `Dim` is a type parameter at every
# call, so both branches fold away at compile time.
@inline _check_direction_type(d) = (d isa Integer && !(d isa Bool)) ||
                                   _throw_shift_dim_type_error(d)

@inline function _check_stencil_dim(Dim, D::Integer)
    _check_direction_type(Dim)
    1 <= Dim <= D || _throw_stencil_dim_error(Dim, D)
    return nothing
end

@noinline _throw_stencil_symbol_error(d::Symbol) = throw(ArgumentError("the stencil direction must be :x, :y or :z, got :$d"))

# Every stencil reads a neighbour of the coordinate it writes, and the traversal is a
# single contiguous pass: aliased destination and source would overwrite an entry before
# the interior point that still needs it as a neighbour has been computed, corrupting every
# value downstream of the first write (see `D₋ₓ!` in the docs). Checked with `mightalias`
# rather than `===` so that two distinct `VectorElement`s sharing the same backing array (a
# view, or one built directly on the other's data) are caught too.
@noinline _throw_alias_error() = throw(ArgumentError("destination and source must not alias"))

@inline _check_no_alias(vₕ::VectorElement, uₕ::VectorElement) = Base.mightalias(parent(vₕ), parent(uₕ)) &&
                                                                _throw_alias_error()

# The engines index destination and source under `@inbounds` with the source's grid shape,
# so a destination of another length was written past its end (on a 4x5 source, `D₋ₓ!`
# wrote 11 entries beyond a 9-entry view), and one of the same length on a differently
# shaped grid received every value at the wrong point. `VectorElement` does not tie its
# data's length to its space, so both vectors' lengths are checked against the grid as well
# as the two grids' point counts against each other. A handful of integer comparisons,
# with no allocation.
@noinline function _throw_grid_mismatch_error(lv::Int, dv, lu::Int, du)
    throw(
        ArgumentError(
        "destination and source must be grid functions of the same space: the destination " *
        "has $lv entries on a grid of $dv points, the source $lu entries on $du",
    ),
    )
end

@inline function _check_same_grid(
        vₕ::VectorElement{<:ScalarGridSpace}, uₕ::VectorElement{<:ScalarGridSpace}
)
    dv, du = _grid_dims(vₕ), _grid_dims(uₕ)
    lv, lu = length(parent(vₕ)), length(parent(uₕ))
    (dv == du && lv == lu == prod(du)) || _throw_grid_mismatch_error(lv, dv, lu, du)
    return nothing
end

# A composite's leaves may sit on different meshes, so each leaf pair is put through the
# scalar method's checks before any leaf is written (`_apply_componentwise!`). What has to
# be checked here, before `components` slices the parents, is that each parent holds
# exactly its own space's dofs and that the two agree:
# slicing a short parent into leaves would throw a `BoundsError` rather than say what is
# wrong. Equal totals then leave no way for the leaf counts to differ unnoticed, as the
# leaves are checked pairwise and every leaf holds at least one point.
@inline function _check_same_grid(
        vₕ::VectorElement{<:CompositeGridSpace}, uₕ::VectorElement{<:CompositeGridSpace}
)
    lv, lu = length(parent(vₕ)), length(parent(uₕ))
    (lv == lu == ndofs(space(uₕ)) == ndofs(space(vₕ))) ||
        _throw_grid_mismatch_error(lv, _grid_dims(vₕ), lu, _grid_dims(uₕ))
    return nothing
end

# --- Argument handling shared by every operator ------------------------------------- #
# The operators accept a mesh, a grid space or a grid function, and the vectorial aliases
# need the spatial dimension of whichever was passed. Going through `space` alone would
# reject a mesh, which the scalar aliases do accept.
@inline _op_mesh(Ωₕ::AbstractMeshType) = Ωₕ
@inline _op_mesh(Wₕ::AbstractSpaceType) = mesh(Wₕ)
@inline _op_mesh(uₕ::VectorElement) = mesh(space(uₕ))

# The dimension the tuple-valued aliases unroll over. A symbolic operand carries it in its
# type, so `node_family.jl` adds `_op_dim(::LazyOp{D})`; that file comes after `LazyOp`.
@inline _op_dim(arg) = dim(_op_mesh(arg))

"""
    OperatorArgument

The three things a discrete operator accepts: a mesh, a grid space or a
[`VectorElement`](@ref). `_op_mesh` has a method for each, and a fourth for a
`GhostVector`, which reaches the per-coordinate and tuple aliases, through their untyped
`arg`.

Named so that the dimensional entry points can say it. The per-coordinate aliases take an
untyped `arg`, which is harmless at one argument, but `D₋(arg, d)` with an `Int` or a
`Symbol` `d` must not take a `LazyOp`: an untyped two-argument method would hand it to the
grid engines, and an `Int` direction on a symbolic node cannot be type-stable anyway
(`BackwardDifference{D, 1, …}` and `{D, 2, …}` are different types). Spelling the union
keeps that a `MethodError` (gpena/Bramble.jl#74). Only the `Val` form of a family with a
node also takes a `LazyOp`, and forwards it to the base function that builds the node.
"""
const OperatorArgument = Union{AbstractMeshType, AbstractSpaceType, VectorElement}

# --- Runtime direction selection ----------------------------------------------------- #
#
# `Val(d)` built from a non-constant `d` boxes it, and nothing downstream of the boxed
# `Val` can constant-fold: that is the regression gpena/Bramble.jl#146 measured through
# `ntuple(i -> …, Val(D))` closures, and the reason the vectorial aliases are unrolled
# rather than looped. A runtime `Int` therefore never reaches `Val` directly. It selects
# between literal `Val`s instead, one arm per direction the mesh actually has, so every
# call the compiler sees carries a `Val` it can read.
#
# Branching on the mesh dimension first is what keeps the arms exhaustive *and* correct:
# a 1D mesh gets one arm and an honest "must be between 1 and 1" for anything else, rather
# than a `Val(3)` specialisation of the engines that no 1D grid can serve.

@inline function _dim_index(d::Symbol)
    d === :x && return 1
    d === :y && return 2
    d === :z && return 3
    return _throw_stencil_symbol_error(d)
end

@inline _dispatch_dim(f::F, arg, d::Int) where {F} = _dispatch_dim(
    f, arg, d, Val(dim(_op_mesh(arg)))
)

@inline _dispatch_dim(f::F, arg, d::Int, ::Val{1}) where {F} = d == 1 ? f(arg, Val(1)) :
                                                               _throw_stencil_dim_error(
    d, 1
)

@inline function _dispatch_dim(f::F, arg, d::Int, ::Val{2}) where {F}
    d == 1 && return f(arg, Val(1))
    d == 2 && return f(arg, Val(2))
    return _throw_stencil_dim_error(d, 2)
end

@inline function _dispatch_dim(f::F, arg, d::Int, ::Val{3}) where {F}
    d == 1 && return f(arg, Val(1))
    d == 2 && return f(arg, Val(2))
    d == 3 && return f(arg, Val(3))
    return _throw_stencil_dim_error(d, 3)
end

# The tuple-valued aliases' unrolling, shared by every family. It is not an `alias(arg, ::Val{D})`
# method, because that two-argument signature carries the *direction* (`D̽ₕ(u, Val(2))` is
# the `y` difference, gpena/Bramble.jl#74).
@inline _vectorial_apply(f::F, arg, ::Val{1}) where {F} = f(arg, Val(1))
@inline _vectorial_apply(f::F, arg, ::Val{2}) where {F} = (f(arg, Val(1)), f(arg, Val(2)))
@inline _vectorial_apply(f::F, arg, ::Val{3}) where {F} = (
    f(arg, Val(1)), f(arg, Val(2)), f(arg, Val(3))
)

# A composite grid function is a stack of scalar ones, so an operator applies to each
# component in turn. Their `components` are views onto the parent, so writing into the
# components of `similar(uₕ)` fills it.
#
# The grid shape has to come from the mesh. `ndofs(space, Tuple)` gives it for a scalar
# space but gives the per-component dof counts for a composite one, so using it here
# addressed prod(ndofs) slots into a vector holding ndofs of them: a 3-component 4x6
# space addressed 13824 slots into 72, which segfaulted under the engines' @inbounds.
@inline _grid_dims(uₕ::VectorElement) = npoints(_op_mesh(uₕ), Tuple)

# `check` runs the checks of the single-component applicator and `f!` its unchecked write;
# both are called once per *leaf* (`components` flattens any nesting), so `map` over the two
# tuples `components` returns stays correct however deeply either space nests. Every leaf
# pair passes `check` before `f!` writes the first leaf, so a call that throws leaves the
# whole destination as it was (gpena/Bramble.jl#1430).
@inline function _apply_componentwise!(
        check::C, f!::F, vₕ::VectorElement{<:CompositeGridSpace},
        uₕ::VectorElement{<:CompositeGridSpace}
) where {C, F}
    _check_same_grid(vₕ, uₕ)
    vs, us = components(vₕ), components(uₕ)
    length(vs) == length(us) || _throw_grid_mismatch_error(
        length(parent(vₕ)), _grid_dims(vₕ), length(parent(uₕ)), _grid_dims(uₕ)
    )
    map(check, vs, us)
    map(f!, vs, us)
    return nothing
end

# --- Shared one-sided stencil traversal ---------------------------------------------- #
# The difference and the average walk the grid identically: one pass over the interior,
# where every point has a neighbour along the stencil direction, and one over the single
# boundary slice, where it does not. Only the per-point kernel differs, so the traversal
# is written once here and both engines using it (difference_engine.jl, average.jl) share it.

@inline _stencil_step(::Val{DIM}, ::Val{D}) where {DIM, D} = CartesianIndex(ntuple(i -> i == DIM ? 1 : 0, Val(D)))

@inline _neighbour(::Forward, I, step) = I + step
@inline _neighbour(::Backward, I, step) = I - step
@inline _neighbour(::Star, I, step) = _neighbour(Forward(), I, step)

# The interior and boundary index ranges, as tuples of ranges to build
# `CartesianIndices` from. A forward stencil reaches past the last slice along `DIM`, a
# backward one past the first.
@inline function _stencil_ranges(
        full_axes::NTuple{D, Any}, ::Val{DIM}, ::Forward
) where {D, DIM}
    interior = ntuple(
        d -> d == DIM ? (first(full_axes[d]):(last(full_axes[d]) - 1)) : full_axes[d],
        Val(D)
    )
    boundary = ntuple(
        d -> d == DIM ? (last(full_axes[d]):last(full_axes[d])) : full_axes[d], Val(D)
    )
    return interior, boundary
end

@inline function _stencil_ranges(
        full_axes::NTuple{D, Any}, ::Val{DIM}, ::Backward
) where {D, DIM}
    interior = ntuple(
        d -> d == DIM ? ((first(full_axes[d]) + 1):last(full_axes[d])) : full_axes[d],
        Val(D)
    )
    boundary = ntuple(
        d -> d == DIM ? (first(full_axes[d]):first(full_axes[d])) : full_axes[d], Val(D)
    )
    return interior, boundary
end

@inline _stencil_ranges(full_axes::NTuple{D, Any}, dim_val::Val, ::Star) where {D} = _stencil_ranges(
    full_axes, dim_val, Forward())

"""
    StencilOp{Dim}

One operator family along axis `Dim`, as [`stencil_matrix`](@ref) takes it. Each concrete
subtype answers [`_stencil_taps`](@ref) (its fixed neighbour offsets along `Dim`) and
[`_stencil_weights`](@ref) (the coefficients matching those offsets at a grid point).
"""
abstract type StencilOp{Dim} end

struct BackwardFiniteDiffOp{Dim} <: StencilOp{Dim} end
struct ForwardFiniteDiffOp{Dim} <: StencilOp{Dim} end
struct UnscaledBackwardDiffOp{Dim} <: StencilOp{Dim} end
struct UnscaledForwardDiffOp{Dim} <: StencilOp{Dim} end
struct StarDiffOp{Dim} <: StencilOp{Dim} end
struct CenteredDiffOp{Dim} <: StencilOp{Dim} end
struct CrossWeightedDiffOp{Dim} <: StencilOp{Dim} end
struct BackwardAvgOp{Dim} <: StencilOp{Dim} end
struct ForwardAvgOp{Dim} <: StencilOp{Dim} end
struct CenteredAvgOp{Dim} <: StencilOp{Dim} end
struct ForwardShiftOp{Dim} <: StencilOp{Dim} end
struct BackwardShiftOp{Dim} <: StencilOp{Dim} end

# --- Alias and docstring generators -------------------------------------------------- #
#
# Every generator below *returns* the expression that defines its methods; nothing is
# evaluated here (gpena/Bramble.jl#258). The `@operator_family` macro at the end of the
# file splices those expressions into its own expansion, so each operator method reaches
# the compiler as an ordinary declaration the parser already saw, rather than as something
# `Core.eval`ed into the module while it loads.
#
# The prose a family needs per alias used to arrive as a closure over `direction`/`suffix`.
# A macro cannot call a closure -- it only ever sees the expression that would build one --
# so the notes are string literals carrying `{direction}` and `{suffix}` placeholders
# instead, substituted here at expansion time.

"""
    _relocate!(ex, source)

Rewrites every `LineNumberNode` in `ex` to `source`, and returns `ex`.

A generated method otherwise reports the `:(...)` quote it was built from -- one shared line
in this file for every family -- because that is the line info the quote carries. Rewriting
it to the `__source__` the macro was expanded at makes `methods(D₋ₓ)`, a stacktrace and an
editor's "go to definition" all land on the family's own `@operator_family` call.

`source` given as `nothing` leaves `ex` untouched, which is what a direct call outside the
macro gets.
"""
_relocate!(ex, ::Nothing) = ex
_relocate!(ex, ::LineNumberNode) = ex

function _relocate!(ex::Expr, source::LineNumberNode)
    for (i, arg) in enumerate(ex.args)
        if arg isa LineNumberNode
            ex.args[i] = source
        elseif arg isa Expr
            _relocate!(arg, source)
        end
    end
    return ex
end

"""
    _subst(template, direction, suffix)

Substitutes the `{direction}` and `{suffix}` placeholders in a family's prose template.

Both placeholders are replaced in a single pass, so neither can be rewritten by the other's
replacement text. An empty template stays empty, which is how a family says it needs no note
at that insertion point.
"""
@inline function _subst(template::AbstractString, direction, suffix)
    isempty(template) && return ""
    return replace(String(template), "{direction}" => direction, "{suffix}" => suffix)
end

"""
    _alias_bang_expr(base_op_name, alias_name, dir_string, suffix, direction_index, what,
                     formula; opening_sentence = "", source = nothing)

Returns the expression defining `alias_name(vₕ, uₕ)` as
`base_op_name(vₕ, uₕ, Val(direction_index))`, with its docstring attached.

The in-place sibling of `_alias_expr`. Two generators rather than one because the shapes
differ: the allocating alias takes a single argument that may be a mesh, a space or a grid
function, while this one takes a destination and a source and is only ever about grid
functions.

`opening_sentence`, given non-empty, replaces the generic "The `\$dir_string` `\$what` of
`uₕ` along the `\$suffix` direction, ``\$formula``, written into `vₕ`." the same way it does
for `_alias_expr` -- `Dc!`/`D̽!` have no backward/forward adjective to put in `dir_string`
either.

`source` is the `LineNumberNode` the generated method is attributed to; the macro passes its
own `__source__`, so a generated method reports the family's call site rather than the quoted
line in this file.
"""
function _alias_bang_expr(
        base_op_name,
        alias_name,
        dir_string,
        suffix,
        direction_index,
        what,
        formula;
        opening_sentence::String = "",
        source = nothing
)
    opening = if isempty(opening_sentence)
        "The `$dir_string` $what of `uₕ` along the `$suffix` direction, " *
        "``$formula``, written into `vₕ`."
    else
        opening_sentence
    end
    doc_string = """
        $alias_name(vₕ, uₕ)

    $opening

    The in-place form of [`$(replace(String(alias_name), "!" => ""))`](@ref): it allocates
    nothing, where the allocating form allocates its result. Returns `vₕ`, so it composes:
    `normₕ($alias_name(vₕ, uₕ))`.

    `vₕ` and `uₕ` must be grid functions of the same space, and must not be the same
    object, as every stencil reads neighbours of the target coordinate; aliasing them
    would read values that have already been overwritten. Either violation throws an
    `ArgumentError`.

    Alias for `$base_op_name(vₕ, uₕ, Val($direction_index))`. Accepts a grid function of a
    scalar or of a composite grid space, componentwise on the latter.
    """

    func_def_expr = _relocate!(
        :(@inline $(alias_name)(vₕ, uₕ) = $(base_op_name)(vₕ, uₕ, Val($(direction_index)))), source
    )
    return Expr(
        :macrocall, GlobalRef(Core, Symbol("@doc")), source, doc_string, func_def_expr
    )
end

"""
    _alias_expr(base_op_name, alias_name, dir_string, suffix, direction_index, what,
                formula; opening_sentence = "", formula_note = "", alias_note = "",
                trailing_note = "", source = nothing)

Returns the expression defining `alias_name(arg)` as `base_op_name(arg, Val(direction_index))`,
with its docstring attached.

`what` names the quantity, such as `"finite difference"`, and `formula` is the LaTeX for
it. Both are needed because the four operator families share this generator: describing
every alias as a "difference" would be wrong for the averages, and would
not separate the unscaled difference from the finite difference.

`opening_sentence`, given non-empty, replaces the generic "The `\$dir_string` `\$what`
along the `\$suffix` direction, ``\$formula``." with the caller's own wording: `Dc` and
`D̽` have no backward/forward adjective to put in `dir_string` at all.

The three remaining keyword notes are each a sentence the docstring includes only when
given (non-empty), one per insertion point a family may need: `formula_note` follows the
opening sentence (the diff/finite-difference families use this to contrast the two, which
does not apply to an average); `alias_note` follows the `Alias for ...` sentence, before
`arg` is described (`D̽` uses this to compare itself with `Dc`); `trailing_note` follows
the description of `arg`, before the closing "Accepts a grid function..." paragraph
(`D̃`, `Dc` and `D̽` use this for their boundary-behaviour and precondition caveats,
which differ both in what happens at the ends -- `D̃`/`Dc` truncate, `D̽` falls back
to a one-sided difference (gpena/Bramble.jl#183) -- and in whether a mesh needs at least
three points along the direction).

`node`, given non-empty, names the AST node the alias builds from a symbolic operand of a
form, and the docstring says so after describing `arg`.

`source` attributes the generated method to the family's own call site, as in
[`_alias_bang_expr`](@ref).
"""
function _alias_expr(
        base_op_name,
        alias_name,
        dir_string,
        suffix,
        direction_index,
        what,
        formula;
        opening_sentence::String = "",
        formula_note::String = "",
        alias_note::String = "",
        trailing_note::String = "",
        node::String = "",
        source = nothing
)
    fn = isempty(formula_note) ? "" : " " * formula_note
    an = isempty(alias_note) ? "" : " " * alias_note
    tn = isempty(trailing_note) ? "" : " " * trailing_note
    nn = isempty(node) ? "" :
         " A symbolic operand of a form, a `LazyOp`, gives the `$node` node that applies " *
         "it during assembly."
    opening = if isempty(opening_sentence)
        "The `$dir_string` $what along the `$suffix` direction, ``$formula``.$fn"
    else
        opening_sentence
    end

    doc_string = """
        $alias_name(arg)

    $opening

    Alias for `$base_op_name(arg, Val($direction_index))`.$an `arg` is a mesh, a grid space
    or a [`VectorElement`](@ref): the first two give the operator as a sparse matrix, the
    third applies it and returns a `VectorElement`.$nn$tn

    Accepts a grid function of a scalar or of a composite grid space. On a composite one
    the operator is applied to each component in turn, and the result is the composite
    grid function whose components are those results.
    """

    func_def_expr = _relocate!(
        :(@inline $(alias_name)(arg) = $(base_op_name)(arg, Val($(direction_index)))), source
    )

    return Expr(
        :macrocall, GlobalRef(Core, Symbol("@doc")), source, doc_string, func_def_expr
    )
end

"""
    _vectorial_expr(base_op_name, alias_name, dir_string, what; note = "", source = nothing)

Returns the expression defining the `ₕ` alias that applies `base_op_name` along every
coordinate and returns a tuple, one entry per spatial dimension, as a `Vector{Expr}`. On a
one-dimensional mesh the alias returns that single entry rather than a one-tuple.

The counterpart of `_alias_expr` for the tuple-valued aliases (`∇ₕ`, `diff₋ₕ`, `Mₕ`). The
operator families generated the same three methods independently before this existed.

`note`, given non-empty, is an extra sentence appended after the worked 2D example --
`D̽ₕ` uses this to place itself relative to `∇ₕ`/`∇₊ₕ`, a comparison none of the other
vectorial aliases need. `node`, given non-empty, names the AST node each entry is when
`arg` is a symbolic operand of a form.
"""
function _vectorial_expr(
        base_op_name, alias_name, dir_string, what;
        note::String = "", node::String = "", source = nothing
)
    n = isempty(note) ? "" : " " * note
    nn = isempty(node) ? "" :
         " On a symbolic operand of a form, a `LazyOp`, each entry is a `$node` node."
    # A family with no direction word to give -- the jump belongs to an interface, not to a
    # direction of travel -- passes `dir_string` empty, and the qualifier collapses to
    # `what` alone rather than leaving a double space in the sentence.
    qualifier = isempty(dir_string) ? what : "$dir_string $what"
    doc_string = """
        $alias_name(arg)

    The $qualifier of `arg` along every coordinate, as a tuple with one entry per
    spatial dimension. On a one-dimensional mesh it returns that single entry rather than
    a one-tuple.

    For a 2D space, `$alias_name(uₕ)` is
    `($base_op_name(uₕ, Val(1)), $base_op_name(uₕ, Val(2)))`. `arg` is a mesh, a grid
    space or a [`VectorElement`](@ref), as for `$base_op_name`.$nn$n

    Accepts a grid function of a scalar or of a composite grid space, componentwise on
    the latter: each entry of the tuple is then itself a composite grid function.
    """

    # One method, not four. The per-dimension unrolling is `_vectorial_apply` above,
    # shared by every family: it used to be generated here as three `alias(arg, ::Val{D})`
    # methods, and that two-argument signature is the one the dimensional entry point needs
    # for the *direction* (gpena/Bramble.jl#74).
    #
    # `Val(_op_dim(arg))` is read off the mesh *type*, or off `D` in a `LazyOp{D}`, so it is
    # a literal by the time `_vectorial_apply` dispatches on it; no `Val` here is ever built
    # from a runtime value (gpena/Bramble.jl#146).
    entry = :(@inline $(alias_name)(arg) = $(_vectorial_apply)(
        $(base_op_name), arg, Val($(_op_dim)(arg))
    ))

    documented_entry = Expr(
        :macrocall, GlobalRef(Core, Symbol("@doc")), source, doc_string, entry
    )
    return Expr[_relocate!(documented_entry, source)]
end

"""
    _vectorial_index_expr(alias_name, alias_stem, source)

Returns the expressions giving one family's vectorial alias (`∇ₕ`, `Mₕ`, `jumpₕ`, ...)
Julia's iteration and indexing protocol, as a `Vector{Expr}` (gpena/Bramble.jl#340):
`Base.iterate` (one- and two-argument), `Base.length`, `Base.firstindex`, `Base.lastindex`
and `Base.getindex` on an `Integer` or a `Symbol` (`:x`/`:y`/`:z`), plus the two ways out
that keep the operator types: `Tuple(alias_name)`, a concrete tuple, and
`collect(alias_name)`, a vector whose element type is the union of the three operator types.

There is no `Base.eltype` method, so `eltype(∇ₕ)` is `Any`. A method on `Type{typeof(alias)}`
is a Base method on a function type, and each such method is an invalidation root when a
package loaded after Bramble (SciMLBase, AlgebraicMultigrid) adds a method `eltype` callers
were compiled against. The two methods above are defined in their place: without
`collect`, `collect(∇ₕ)` would be a `Vector{Any}`. The vector's element type is the union,
so it holds only these three operators: `push!` of another operator throws a `MethodError`.
`collect(Function, ∇ₕ)` gives the `Vector{Function}` that accepts any.

Every method reads off the same three per-coordinate aliases (`D₋ₓ`, `D₋ᵧ`, `D₋₂`, from
`alias_stem`) that `alias_name(arg)` itself calls through `_vectorial_apply`, so
`dx, dy = ∇ₕ` and `D₋ₓ === ∇ₕ[1] === ∇ₕ[:x]` are the same function object, not a copy. The
three names are spliced in as literals, so `∇ₕ[2]` is a call to a `@inline` function of a
literal `Int` against literal comparisons -- the compiler constant-folds it to the concrete
coordinate operator, same as any other three-armed literal dispatch in this file.

Always three coordinates regardless of the mesh a caller eventually applies the result to:
the alias itself is dimension-agnostic (`typeof(∇ₕ)`, not tied to any mesh), so indexing it
out of range along a direction the mesh does not have is caught downstream, by the operator
the index yields, the same way `∇ₕ(u)` itself is.
"""
function _vectorial_index_expr(alias_name, alias_stem, source)
    stem_x = Symbol(alias_stem, _BRAMBLE_var2symbol[1])
    stem_y = Symbol(alias_stem, _BRAMBLE_var2symbol[2])
    stem_z = Symbol(alias_stem, _BRAMBLE_var2symbol[3])

    exprs = Expr[
        :(@inline Base.iterate(::typeof($alias_name)) = ($stem_x, 2)),
        :(@inline Base.iterate(::typeof($alias_name), state::Int) = state == 2 ? ($stem_y, 3) :
                                                                    state == 3 ? ($stem_z, 4) : nothing),
        :(@inline Base.length(::typeof($alias_name)) = 3),
        :(@inline Base.firstindex(::typeof($alias_name)) = 1),
        :(@inline Base.lastindex(::typeof($alias_name)) = 3),
        :(@inline Base.Tuple(::typeof($alias_name)) = ($stem_x, $stem_y, $stem_z)),
        :(@inline Base.collect(::typeof($alias_name)) = Union{
            typeof($stem_x), typeof($stem_y), typeof($stem_z)}[$stem_x, $stem_y, $stem_z]),
        :(@inline function Base.getindex(::typeof($alias_name), i::Integer)
            $(_check_direction_type)(i)
            i == 1 && return $stem_x
            i == 2 && return $stem_y
            i == 3 && return $stem_z
            throw(BoundsError($alias_name, i))
        end),
        :(@inline Base.getindex(a::typeof($alias_name), s::Symbol) = a[$(_dim_index)(s)])
    ]
    return Expr[_relocate!(e, source) for e in exprs]
end

"""
    _dimensional_expr(base_op_name, alias_name, alias_stem, dir_string, what, formula;
                      opening_sentence = "", source = nothing)

Returns the expressions defining one family's dimensional entry point, as a `Vector{Expr}`:
`alias_name(arg, d)` for `d` a `Val`, an `Int` or a `Symbol`.

Every family bottoms out in a `Val`-parameterised base function; this adds the entry point
with the direction as a value, so `sum(D₋(uₕ, d) for d in 1:D)` is dimension-agnostic
(gpena/Bramble.jl#74).

The `Val` method is omitted when `alias_name` is `base_op_name` itself, as it is for
`jump`: the family's own file already wrote that method, and generating it again would
define `jump(arg, ::Val) = jump(arg, ::Val)`.

`alias_stem` is the family's subscript stem, which the docstring cross-references: it is
`alias_name` for most families, but the averages put their entry point on the tuple-valued
`Mₕ`/`M₊ₕ` while the per-coordinate aliases are still `Mₓ`/`M₊ₓ`, and `Mₕₓ` is not a name.

`opening_sentence` is the family's own prose template, substituted with `d` as the
direction; the families that do not override it get the generic
"The `\$dir_string` `\$what` along the `d` direction, ``\$formula``." instead.

`has_node = true` widens the `Val` method to a `LazyOp` too, which it forwards to the base
function, where `@node_family` put the node constructor. `LazyOp` is spelled as a
`GlobalRef` because this file is included before `ast/ast.jl` defines it; the method is
evaluated at the family's call site, after it. The `Int` and `Symbol` methods stay
`OperatorArgument`-only, as [`OperatorArgument`](@ref) explains.
"""
function _dimensional_expr(
        base_op_name,
        alias_name,
        alias_stem,
        dir_string,
        what,
        formula;
        opening_sentence::String = "",
        has_node::Bool = false,
        source = nothing
)
    opening = if isempty(opening_sentence)
        "The `$dir_string` $what along the `d` direction, ``$formula``."
    else
        _subst(opening_sentence, "d", "")
    end

    doc_string = """
        $alias_name(arg, d)

    $opening

    `d` names the direction three ways: a `Val` (`Val(1)`), an `Int` (`1`, `2`, `3`) or a
    `Symbol` (`:x`, `:y`, `:z`). The `Val` form calls `$base_op_name(arg, Val(d))`, as
    [`$(alias_stem)ₓ`](@ref) and its siblings do; the other two select between
    literal `Val`s, one arm per direction the mesh has, so the direction still reaches the
    stencil engine as a compile-time constant and a loop over `d` allocates nothing beyond
    its results. An `Int` outside `1:dim(mesh)`, or a `Symbol` that is not `:x`/`:y`/`:z`,
    throws an `ArgumentError`.

    Alias for `$base_op_name(arg, Val(d))`. `arg` is a mesh, a grid space or a
    [`VectorElement`](@ref): the first two give the operator as a sparse matrix, the third
    applies it and returns a `VectorElement`.

    Accepts a grid function of a scalar or of a composite grid space. On a composite one
    the operator is applied to each component in turn, and the result is the composite
    grid function whose components are those results.
    """

    int_method = :(@inline $(alias_name)(arg::$(OperatorArgument), d::Int) = $(_dispatch_dim)(
        $(base_op_name), arg, d
    ))
    sym_method = :(@inline $(alias_name)(arg::$(OperatorArgument), d::Symbol) = $(_dispatch_dim)(
        $(base_op_name), arg, $(_dim_index)(d)
    ))

    documented_int = Expr(
        :macrocall, GlobalRef(Core, Symbol("@doc")), source, doc_string, int_method
    )

    exprs = Expr[documented_int, sym_method]
    if alias_name !== base_op_name
        val_arg = has_node ? :(Union{$(OperatorArgument), $(GlobalRef(@__MODULE__, :LazyOp))}) :
                  OperatorArgument
        pushfirst!(
            exprs,
            :(@inline $(alias_name)(arg::$(val_arg), dim_val::Val) = $(base_op_name)(
                arg, dim_val
            ))
        )
    end
    return Expr[_relocate!(e, source) for e in exprs]
end

"""
    _grid_function_forms_expr(base_name, apply_fn, dir_instance;
                              docstring = "", source = nothing)

Returns the expressions defining the three methods every directional operator family
applies a grid function through, as a `Vector{Expr}`: `base_name!` on a scalar grid
function, `base_name!` on a composite one, and the allocating `base_name` built on top of
them.

The three are byte-identical across the families apart from which applicator they call and
which direction they pass it (gpena/Bramble.jl#101):

| Family | `apply_fn` |
|:--|:--|
| unscaled difference | `_apply_unscaled!` |
| finite difference, `D̃`/`Dc`/`D̽ₕ` | `_apply_spaced!` |
| average | `_apply_averaged!` |

Whatever else the applicator needs, such as a spacing or a precondition, it reads off the
direction by dispatch (gpena/Bramble.jl#1062), so each call site still specialises to its
own zero-allocation method, as the hand-written versions did.

The composite method recurses into the scalar one through `apply_fn`'s own composite
method rather than repeating the walk, so a leaf's own submesh is what each leaf is
measured against (gpena/Bramble.jl#79).

`docstring`, given non-empty, is attached to the scalar `base_name!` method; the families
whose prose lives here rather than on a separately hand-written matrix form use it.
"""
function _grid_function_forms_expr(
        base_name, apply_fn, dir_instance;
        docstring::String = "", source = nothing
)
    bang_name = Symbol(base_name, :!)

    scalar = :(@inline $(bang_name)(
        vₕ::$(VectorElement){<:$(ScalarGridSpace)},
        uₕ::$(VectorElement){<:$(ScalarGridSpace)},
        dim_val::Val
    ) = $(apply_fn)(vₕ, uₕ, $(dir_instance), dim_val))

    composite = :(@inline $(bang_name)(
        vₕ::$(VectorElement){<:$(CompositeGridSpace)},
        uₕ::$(VectorElement){<:$(CompositeGridSpace)},
        dim_val::Val
    ) = $(apply_fn)(vₕ, uₕ, $(dir_instance), dim_val))

    allocating = :(@inline $(base_name)(uₕ::$(VectorElement), dim_val::Val) = $(bang_name)(similar(uₕ), uₕ, dim_val))

    documented_scalar = if isempty(docstring)
        scalar
    else
        Expr(:macrocall, GlobalRef(Core, Symbol("@doc")), source, docstring, scalar)
    end
    return Expr[_relocate!(e, source) for e in (documented_scalar, composite, allocating)]
end

"""
    _operator_aliases_expr(base_name, alias_stem, dir_string, what, formula;
                           dispatch_alias = alias_stem, vectorial_alias = nothing,
                           vectorial_dir_string = dir_string, vectorial_what = what,
                           vectorial_note = "", opening_sentence = "", formula_note = "",
                           alias_note = "", trailing_note = "", bang_opening_sentence = "",
                           node = "", source = nothing)

Returns the expressions defining one family's whole alias surface, as a `Vector{Expr}`: the
per-coordinate `alias_stem` pair for every direction (`Dcₓ`/`Dcₓ!`, `Mᵧ`/`Mᵧ!`, …), the
dimensional entry point `dispatch_alias(arg, d)`, and, when `vectorial_alias` is given, the
`ₕ` alias over every coordinate at once.

`dispatch_alias` defaults to `alias_stem`, which is what every difference family wants:
`D₋ₓ`, `D₋ᵧ`, `D₋₂` and `D₋(uₕ, d)`. The averages pass their tuple-valued alias instead, so
that the family gains a direction argument without minting a bare `M` -- the single most
common local name in finite-element code, and one `using Bramble` would then reserve.

The five note keywords are prose templates rather than finished sentences: each may carry
`{direction}` and `{suffix}`, substituted per alias by [`_subst`](@ref). They were closures
taking `(direction, suffix)` until gpena/Bramble.jl#258 -- a macro sees the expression that
would build a closure, never the closure itself, so the notes a family needs
("over the averaged spacing", "second order on a non-uniform grid, where `Dc{suffix}` is
first") travel as string literals instead.

`vectorial_dir_string`/`vectorial_what` default to `dir_string`/`what` and exist for the
families that describe the tuple-valued alias differently from the per-coordinate ones:
`D̃`/`Dc`/`D̽` override every directional `opening_sentence` and so pass `dir_string`
and `what` empty, while `D̃ₕ`/`Dcₕ`/`D̽ₕ` still want "the centered difference of `arg`
along every coordinate".

`node` names the AST node a symbolic operand builds; see `@operator_family`.
"""
function _operator_aliases_expr(
        base_name,
        alias_stem,
        dir_string,
        what,
        formula;
        dispatch_alias = alias_stem,
        vectorial_alias = nothing,
        vectorial_dir_string = dir_string,
        vectorial_what = what,
        vectorial_note::String = "",
        opening_sentence::String = "",
        formula_note::String = "",
        alias_note::String = "",
        trailing_note::String = "",
        bang_opening_sentence::String = "",
        node::String = "",
        source = nothing
)
    bang_name = Symbol(base_name, :!)
    exprs = Expr[]

    for (i, suffix) in enumerate(_BRAMBLE_var2symbol)
        # The human-readable label ("x"), not the subscript ("ₓ"): this lands in the
        # generic "along the `x` direction" sentence, which a family overriding
        # `opening_sentence` never reaches but the templated ones do.
        direction = _BRAMBLE_var2label[i]
        push!(
            exprs,
            _alias_expr(
                base_name,
                Symbol(alias_stem, suffix),
                dir_string,
                direction,
                i,
                what,
                formula;
                opening_sentence = _subst(opening_sentence, direction, suffix),
                formula_note = _subst(formula_note, direction, suffix),
                alias_note = _subst(alias_note, direction, suffix),
                trailing_note = _subst(trailing_note, direction, suffix),
                node,
                source
            )
        )
        push!(
            exprs,
            _alias_bang_expr(
                bang_name,
                Symbol(alias_stem, suffix, :!),
                dir_string,
                direction,
                i,
                what,
                formula;
                opening_sentence = _subst(bang_opening_sentence, direction, suffix),
                source
            )
        )
    end

    append!(
        exprs,
        _dimensional_expr(
            base_name,
            dispatch_alias,
            alias_stem,
            dir_string,
            what,
            formula;
            opening_sentence,
            has_node = !isempty(node),
            source
        )
    )

    vectorial_alias === nothing && return exprs
    append!(
        exprs,
        _vectorial_expr(
            base_name,
            vectorial_alias,
            vectorial_dir_string,
            vectorial_what;
            note = vectorial_note,
            node,
            source
        )
    )
    append!(exprs, _vectorial_index_expr(vectorial_alias, alias_stem, source))
    return exprs
end

# --- The family macro ---------------------------------------------------------------- #

"""
    @operator_family(kwargs...)

Defines one operator family's grid-function forms and its whole alias surface, declaratively.

The methods arrive by macro expansion, so the parser sees each definition where it is
written; nothing is `Core.eval`ed at load time (gpena/Bramble.jl#258).

Keywords, all optional except `base` and `stem`:

| Keyword | Meaning |
|:--|:--|
| `base` | the base operator name the aliases forward to, e.g. `backward_finite_difference` |
| `stem` | the alias stem, e.g. `D₋`, giving `D₋ₓ`, `D₋ᵧ`, `D₋₂` and their `!` forms |
| `apply_fn`, `direction` | passed to [`_grid_function_forms_expr`](@ref); omitting `apply_fn` skips the grid-function forms, for a family that writes them itself |
| `docstring` | attached to the scalar `base!` method |
| `dir_string`, `what`, `formula` | fill the generic docstring template |
| `dispatch_alias` | the name carrying the dimensional entry point `f(arg, d)`; defaults to `stem` (gpena/Bramble.jl#74) |
| `vectorial_alias`, `vectorial_dir_string`, `vectorial_what`, `vectorial_note` | the `ₕ` alias over every coordinate |
| `opening_sentence`, `formula_note`, `alias_note`, `trailing_note`, `bang_opening_sentence` | prose templates; see [`_operator_aliases_expr`](@ref) for where each lands and for the `{direction}`/`{suffix}` placeholders |
| `node` | the AST node a symbolic operand builds, which `@node_family` declares with the same `base`; given, the prose names it and the dimensional `Val` method also takes a `LazyOp` |

Every value is a literal: a symbol for a name, a string for prose, a call such as
`Backward()` for the direction tag. Nothing is evaluated at expansion time beyond assembling
the docstrings, which is ordinary string building over those literals.
"""
macro operator_family(kwargs...)
    opts = Dict{Symbol, Any}()
    for kw in kwargs
        (kw isa Expr && kw.head === :(=)) ||
            error("@operator_family takes `key = value` arguments, got $(kw)")
        opts[kw.args[1]] = kw.args[2]
    end

    get_str(key) = _macro_string(get(opts, key, ""))
    exprs = Expr[]

    if haskey(opts, :apply_fn)
        append!(
            exprs,
            _grid_function_forms_expr(
                opts[:base],
                opts[:apply_fn],
                opts[:direction];
                docstring = get_str(:docstring),
                source = __source__
            )
        )
    end

    append!(
        exprs,
        _operator_aliases_expr(
            opts[:base],
            opts[:stem],
            get_str(:dir_string),
            get_str(:what),
            get_str(:formula);
            dispatch_alias = get(opts, :dispatch_alias, opts[:stem]),
            vectorial_alias = get(opts, :vectorial_alias, nothing),
            vectorial_dir_string = _get_str_or(opts, :vectorial_dir_string, get_str(:dir_string)),
            vectorial_what = _get_str_or(opts, :vectorial_what, get_str(:what)),
            vectorial_note = get_str(:vectorial_note),
            opening_sentence = get_str(:opening_sentence),
            formula_note = get_str(:formula_note),
            alias_note = get_str(:alias_note),
            trailing_note = get_str(:trailing_note),
            bang_opening_sentence = get_str(:bang_opening_sentence),
            node = haskey(opts, :node) ? String(opts[:node]::Symbol) : "",
            source = __source__
        )
    )

    return esc(Expr(:block, exprs...))
end

# A keyword that defaults to another keyword's value rather than to the empty string.
_get_str_or(opts, key, fallback) = haskey(opts, key) ? _macro_string(opts[key]) : fallback

# Prose long enough to wrap is written as `"..." * "..."` in the family's call, so what
# reaches the macro is the concatenation expression rather than one literal. Folding it here
# keeps the source readable without making the macro evaluate anything: only `*` chains of
# string literals are accepted, and anything else is a mistake worth reporting as one.
_macro_string(s::AbstractString) = String(s)

function _macro_string(ex::Expr)
    (ex.head === :call && ex.args[1] === :*) ||
        error("expected a string literal or a `*` concatenation of string literals, got $(ex)")
    return join(_macro_string(a) for a in ex.args[2:end])
end
