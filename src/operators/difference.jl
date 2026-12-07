# difference.jl
#
# The difference families over grid functions: the undivided difference (`diff₋`/`diff₊`),
# the divided one that approximates a derivative (`D₋`/`D₊`), the summation-by-parts pairing
# `D̃`, the centered `Dc`, and the second-order non-uniform `D̽ₕ`. Each is generated per
# coordinate from the templates below.
#
# A stencil that runs off the grid is truncated rather than extrapolated: a backward operator
# at the first point and a forward one at the last read the missing neighbour as zero, which
# keeps the operator square and matches a homogeneous Dirichlet condition. The docs tutorial
# on operators shows what that does to each family's boundary slice.
#
# The file holds the difference matrices and the `@operator_family` aliases, which act on
# grid functions and build matrices. The stencil engine they run is in `difference_engine.jl`
# (included before this file); the AST nodes (`@node_family`) that the same aliases build
# when handed a `LazyOp` are in `difference_nodes.jl`, and the vector calculus forms over
# several leaves in `vector_calculus_forms.jl`. All are included after the AST core
# (`ast/ast.jl`, `common.jl`, `expression.jl`, `operators/node_family.jl`) and before every
# numerical file that consumes a difference.

const _DIFFERENCE_OP_CONFIGS = (
    (
        diff_name = :forward_difference,
        finite_diff_name = :forward_finite_difference,
        dir_string_lowercase = "forward",
        math_op = "u_{i+1} - u_i",
        math_finite_op = "\\frac{u_{i+1} - u_i}{h_i}",
        unscaled_stencil_op = :UnscaledForwardDiffOp,
        finite_stencil_op = :ForwardFiniteDiffOp
    ),
    (
        diff_name = :backward_difference,
        finite_diff_name = :backward_finite_difference,
        dir_string_lowercase = "backward",
        math_op = "u_{i} - u_{i-1}",
        math_finite_op = "\\frac{u_{i} - u_{i-1}}{h_i}",
        unscaled_stencil_op = :UnscaledBackwardDiffOp,
        finite_stencil_op = :BackwardFiniteDiffOp
    )
)

for config in _DIFFERENCE_OP_CONFIGS
    diff_name = config.diff_name
    finite_diff_name = config.finite_diff_name
    dir_string_lowercase = config.dir_string_lowercase
    math_op = config.math_op
    math_finite_op = config.math_finite_op
    unscaled_stencil_op = config.unscaled_stencil_op
    finite_stencil_op = config.finite_stencil_op

    @eval begin
        # --- Matrix operator functions (single-pass, gpena/Bramble.jl#185) ---
        @doc """
            $($(QuoteNode(diff_name)))(arg, dim_val::Val)

        Constructs the **unscaled** $($dir_string_lowercase) difference operator, representing the operation ``$($math_op)``.
        """
        @inline $diff_name(Ωₕ::AbstractMeshType, dim_val::Val{DIM}) where {DIM} = stencil_matrix(Ωₕ, $(unscaled_stencil_op){DIM}())

        @doc """
            $($(QuoteNode(finite_diff_name)))(arg, dim_val::Val)

        Constructs the $($dir_string_lowercase) **finite difference** operator, which approximates the first derivative using the formula ``$($math_finite_op)``.
        """
        @inline $finite_diff_name(Ωₕ::AbstractMeshType, dim_val::Val{DIM}) where {DIM} = stencil_matrix(Ωₕ, $(finite_stencil_op){DIM}())

        # --- Generic applicators ---
        #
        # Only the mesh-forwarding overloads are generated here; the grid-function trio
        # (scalar `!`, composite `!`, allocating) comes from
        # `@operator_family` below, which `average.jl` and the centred families
        # share (gpena/Bramble.jl#101).
        @inline $diff_name(Wₕ::AbstractSpaceType, dim_val::Val) = $diff_name(mesh(Wₕ), dim_val)

        @inline $finite_diff_name(Wₕ::AbstractSpaceType, dim_val::Val) = $finite_diff_name(mesh(Wₕ), dim_val)
    end
end

# The grid-function forms and the alias surface of the four one-sided families, one
# `@operator_family` call each. They sit outside the loop above because a macro is expanded
# where it is written: the family's configuration has to be literal at that point, not a
# `config.field` read at load time (gpena/Bramble.jl#258).
#
# The unscaled difference divides by nothing, so it applies through `_apply_unscaled!`. The
# finite one hands the engine the mesh's *cached* spacings vector rather than a callable:
# indexing it is 3.6x faster than one call per grid point, and it allocates nothing.
@operator_family(base=forward_difference,
    stem=diff₊,
    apply_fn=_apply_unscaled!,
    direction=Forward(),
    dir_string="forward",
    what="unscaled difference",
    formula="u_{i+1} - u_i",
    formula_note="The unscaled difference is not divided by the grid spacing; the finite difference is.",
    vectorial_alias=diff₊ₕ)

@operator_family(base=forward_finite_difference,
    stem=D₊,
    node=ForwardDifference,
    apply_fn=_apply_spaced!,
    direction=Forward(),
    dir_string="forward",
    what="finite difference",
    formula="\\frac{u_{i+1} - u_i}{h_i}",
    formula_note="The unscaled difference is not divided by the grid spacing; the finite difference is.",
    vectorial_alias=∇₊ₕ)

@operator_family(base=backward_difference,
    stem=diff₋,
    apply_fn=_apply_unscaled!,
    direction=Backward(),
    dir_string="backward",
    what="unscaled difference",
    formula="u_{i} - u_{i-1}",
    formula_note="The unscaled difference is not divided by the grid spacing; the finite difference is.",
    vectorial_alias=diff₋ₕ)

@operator_family(base=backward_finite_difference,
    stem=D₋,
    node=BackwardDifference,
    apply_fn=_apply_spaced!,
    direction=Backward(),
    dir_string="backward",
    what="finite difference",
    formula="\\frac{u_{i} - u_{i-1}}{h_i}",
    formula_note="The unscaled difference is not divided by the grid spacing; the finite difference is.",
    vectorial_alias=∇ₕ)

# --- The three centred families: D̃, Dc, D̽ₕ ------------------------------------ #
#
# The three centred families, one `@operator_family` call each: the same grid-function trio
# as the one-sided families, with their own spacing, precondition and direction tag, and
# bespoke prose passed as `{direction}`/`{suffix}` templates. The composite `!` method's
# rationale (a leaf's mesh is not necessarily the whole composite's, so whatever
# `spacing_func` derives is rebuilt per leaf, gpena/Bramble.jl#79) lives once, on
# `_apply_spaced!`'s composite method above.

@operator_family(base=forward_star_difference,
    stem=D̃,
    node=StarDifference,
    apply_fn=_apply_spaced!,
    direction=Star(),
    docstring="""
          forward_star_difference!(vₕ::VectorElement, uₕ::VectorElement, dim_val::Val)

      The forward difference of `uₕ` along `dim_val`, divided by the averaged spacing and
      written into `vₕ`:

      ```math
      \\tilde{\\textrm{D}}_{+}(\\textrm{u}_h)(i) =
          \\frac{\\textrm{u}_h(x_{i+1}) - \\textrm{u}_h(x_i)}{(h_i + h_{i+1})/2}
      ```

      Reached through [`D̃ₓ`](@ref) and its siblings, and takes a mesh, a grid space or a
      grid function as the other difference families do.

      The last point has no forward neighbour, so it is truncated to zero, as in
      [`D₊ₓ`](@ref).

      See also: [`star_spacings`](@ref), [`D₊ₓ`](@ref).
      """,
    opening_sentence="The forward difference of `uₕ` along the `{direction}` "*
                     "direction over the averaged spacing, "*
                     "``\\frac{u_{i+1} - u_i}{(h_i + h_{i+1})/2}``.",
    trailing_note="The last point along `{direction}` is truncated to zero.",
    bang_opening_sentence="The forward difference of `uₕ` along the `{direction}` "*
                          "direction over the averaged spacing, "*
                          "``\\frac{u_{i+1} - u_i}{(h_i + h_{i+1})/2}``, written "*
                          "into `vₕ`.",
    vectorial_alias=D̃ₕ,
    vectorial_dir_string="averaged-spacing forward",
    vectorial_what="difference")

@operator_family(base=centered_difference,
    stem=Dc,
    node=CenteredDifference,
    apply_fn=_apply_spaced!,
    direction=Centered(),
    docstring="""
          centered_difference!(vₕ::VectorElement, uₕ::VectorElement, dim_val::Val)

      The centered difference of `uₕ` along `dim_val`, written into `vₕ`:

      ```math
      \\textrm{Dc}(\\textrm{u}_h)(i) =
          \\frac{\\textrm{u}_h(x_{i+1}) - \\textrm{u}_h(x_{i-1})}{h_i + h_{i+1}}
      ```

      Reached through [`Dcₓ`](@ref) and its siblings, and takes a mesh, a grid space or a grid
      function as the other difference families do.

      The denominator is ``x_{i+1} - x_{i-1}``, so the operator reproduces the derivative of an
      affine function exactly on any grid, uniform or not. Both the first and the last point
      lack a neighbour on one side, so both are truncated to zero.

      See also: [`star_spacings`](@ref), [`D₋ₓ`](@ref), [`D₊ₓ`](@ref).
      """,
    opening_sentence="The centered difference of `uₕ` along the `{direction}` "*
    "direction, ``\\frac{u_{i+1} - u_{i-1}}{h_i + h_{i+1}}``.",
    trailing_note="The first and last points along `{direction}` are truncated "*
                  "to zero, so the mesh needs at least three points along "*
                  "`{direction}` and an `ArgumentError` is thrown when it has "*
                  "fewer.",
    bang_opening_sentence="The centered difference of `uₕ` along the `{direction}` "*
                          "direction, ``\\frac{u_{i+1} - u_{i-1}}{h_i + h_{i+1}}``, "*
                          "written into `vₕ`.",
    vectorial_alias=Dcₕ,
    vectorial_dir_string="centered",
    vectorial_what="difference")

@operator_family(base=cross_weighted_difference,
    stem=D̽,
    node=CrossWeightedDifference,
    apply_fn=_apply_spaced!,
    direction=CrossWeighted(),
    docstring="""
          cross_weighted_difference!(vₕ::VectorElement, uₕ::VectorElement, dim_val::Val)

      The cross-weighted centered difference of `uₕ` along `dim_val`, written into `vₕ`:

      ```math
      \\overset{\\times}{\\textrm{D}}_{h}(\\textrm{u}_h)(i) =
          \\frac{h_i}{h_i + h_{i+1}}\\, \\textrm{D}_{-}\\textrm{u}_h(x_{i+1}) +
          \\frac{h_{i+1}}{h_i + h_{i+1}}\\, \\textrm{D}_{-}\\textrm{u}_h(x_i)
      ```

      Reached through [`D̽ₓ`](@ref) and its siblings, and takes a mesh, a grid space or a grid
      function as the other difference families do.

      It is the same two one-sided differences [`Dcₓ`](@ref) combines, weighted by the opposite
      spacings. That is the combination which cancels the leading truncation term on a
      non-uniform grid, so this is second order where `Dcₓ` is first, and the two coincide when
      the spacing is constant.

      The first and the last point each lack a neighbour on one side, but unlike `Dcₓ` neither
      is truncated: each collapses to the one-sided difference its near side still defines,
      [`D₊ₓ`](@ref)`(uₕ)` at the first point and [`D₋ₓ`](@ref)`(uₕ)` at the last.

      See also: [`Dcₓ`](@ref), [`D₋ₓ`](@ref), [`D₊ₓ`](@ref).
      """,
    opening_sentence="The cross-weighted centered difference of `uₕ` along "*
                     "the `{direction}` direction, the backward differences "*
                     "at ``x_{i+1}`` and ``x_i`` weighted by ``h_i`` and "*
                     "``h_{i+1}``.",
    alias_note="Second order on a non-uniform grid, where [`Dc{suffix}`](@ref) "*
    "is first.",
    trailing_note="Unlike [`Dc{suffix}`](@ref), the first and last points along "*
                  "`{direction}` are not truncated: with no neighbour on the "*
                  "far side, each collapses to the one-sided difference the "*
                  "near side still gives, [`D₊{suffix}`](@ref) at the first "*
                  "point and [`D₋{suffix}`](@ref) at the last. The mesh still "*
                  "needs at least three points along `{direction}`, and an "*
                  "`ArgumentError` is thrown when it has fewer.",
    bang_opening_sentence="The cross-weighted centered difference of `uₕ` along "*
                          "the `{direction}` direction, the backward differences "*
                          "at ``x_{i+1}`` and ``x_i`` weighted by ``h_i`` and "*
                          "``h_{i+1}``, written into `vₕ`.",
    vectorial_alias=D̽ₕ,
    vectorial_dir_string="cross-weighted centered",
    vectorial_what="difference",
    vectorial_note="The second-order, non-uniform-grid counterpart of [`∇ₕ`](@ref) and "*
                   "[`∇₊ₕ`](@ref), built from [`D̽ₓ`](@ref) rather than from the one-sided "*
                   "differences. `D̽ₕ(arg, d)` is [`D̽`](@ref)`(arg, d)`.")

# `D̽ₕ(arg, d)` is the spelling callers use for `D̽(arg, d)`. One method forwards a `Val`,
# `Int` or `Symbol` to `D̽`, and any other direction is a `MethodError` on `D̽ₕ`. The
# arity-one tuple method above is untouched.
@inline D̽ₕ(arg, d::Union{Val, Int, Symbol}) = D̽(arg, d)

# ==============================================================================
# Matrix forms for the three centred families
# ==============================================================================
#
# `D̃`, `Dc` and `D̽ₕ` had grid-function forms only, so of the eight operator families
# five could be had as a matrix and three could not. That asymmetry had to be explained in
# every one of their docstrings, and it left the form layer's nodes for them with nothing
# to be checked against.
#
# Each is one `stencil_matrix` pass. The Kronecker construction they are checked
# against, a diagonal scaling of unscaled difference matrices, is in
# `test/space/kronecker_oracle.jl`.

"""
    forward_star_difference(Ωₕ::AbstractMeshType, dim_val::Val)

The forward difference over the averaged spacing along `dim_val`, as a sparse matrix.

The forward difference scaled by the averaged spacing instead of the forward one. The last
point along the direction has no forward neighbour, so its row is zero.
"""
function forward_star_difference(Ωₕ::AbstractMeshType, dim_val::Val{DIM}) where {DIM}
    return stencil_matrix(Ωₕ, StarDiffOp{DIM}())
end

"""
    centered_difference(Ωₕ::AbstractMeshType, dim_val::Val)

The centered difference along `dim_val`, as a sparse matrix.

Reaches one point either side, so both end rows are zero and the mesh needs at least three
points along the direction.
"""
function centered_difference(Ωₕ::AbstractMeshType, dim_val::Val{DIM}) where {DIM}
    _check_stencil_dim(DIM, dim(Ωₕ))
    _precheck(Centered(), Ωₕ(DIM), DIM)

    return stencil_matrix(Ωₕ, CenteredDiffOp{DIM}())
end

"""
    cross_weighted_difference(Ωₕ::AbstractMeshType, dim_val::Val)

The cross-weighted centered difference along `dim_val`, as a sparse matrix.

A three-point stencil in the interior, but neither end row is empty: with no neighbour on the
far side, row 1 agrees with [`D₊ₓ`](@ref)`(Ωₕ, dim_val)` and row `n` with
[`D₋ₓ`](@ref)`(Ωₕ, dim_val)`, each under its own diagonal weight alongside the interior
cross-weighting. The mesh still needs at least three points along the direction.
"""
function cross_weighted_difference(Ωₕ::AbstractMeshType, dim_val::Val{DIM}) where {DIM}
    _check_stencil_dim(DIM, dim(Ωₕ))
    _precheck(CrossWeighted(), Ωₕ(DIM), DIM)

    return stencil_matrix(Ωₕ, CrossWeightedDiffOp{DIM}())
end

# A grid space carries its mesh, as for every other family here.
@inline forward_star_difference(Wₕ::AbstractSpaceType, dim_val::Val) = forward_star_difference(mesh(Wₕ), dim_val)
@inline centered_difference(Wₕ::AbstractSpaceType, dim_val::Val) = centered_difference(mesh(Wₕ), dim_val)
@inline cross_weighted_difference(Wₕ::AbstractSpaceType, dim_val::Val) = cross_weighted_difference(mesh(Wₕ), dim_val)

