```@meta
CollapsedDocStrings = false
CurrentModule = Bramble
```

# Forms

## The extension contract

```@autodocs
Modules = [Bramble]
Public = false
Filter = x -> x in (
    Bramble._allocate_from_pattern, Bramble._scatter_position, Bramble._scatter_add!,
    Bramble._zero_stored!, Bramble._batch_bilinear_colour_replay!,
    Bramble._batch_bilinear_band_replay!, Bramble._batch_linear_colour_sweep!,
    Bramble._batch_linear_band_sweep!
)
Pages = [
    "assembly/linear.jl",
    "assembly/linear_sweeps.jl",
    "assembly/bilinear.jl",
    "assembly/scatter_seam.jl",
    "assembly/bilinear_traversal.jl",
    "assembly/bilinear_pattern.jl",
    "assembly/bilinear_execution.jl",
    "assembly/bilinear_sweep.jl"
]
```

```@autodocs
Modules = [Bramble]
Public = false
Filter = x -> x ∉ (
    Bramble.DiracSource, Bramble.issymmetric, Bramble.isposdef,
    Bramble._allocate_from_pattern, Bramble._scatter_position, Bramble._scatter_add!,
    Bramble._zero_stored!, Bramble._batch_bilinear_colour_replay!,
    Bramble._batch_bilinear_band_replay!, Bramble._batch_linear_colour_sweep!,
    Bramble._batch_linear_band_sweep!
)
Pages = [
    "ast/ast.jl",
    "ast/common.jl",
    "assembly/stencil_eval.jl",
    "assembly/ghost_stencil_rules.jl",
    "ast/structure.jl",
    "ast/traits.jl",
    "ast/simplifier.jl",
    "ast/component.jl",
    "assembly/block_extract.jl",
    "ast/stencil_pattern.jl",
    "assembly/symmetry.jl",
    "operators/inner_weights.jl",
    "operators/inner_builders.jl",
    "operators/inner_labels.jl",
    "operators/inner_plus_builders.jl",
    "operators/inner.jl",
    "operators/region_restriction.jl",
    "operators/node_family.jl",
    "assembly/dirichlet_constraints.jl",
    "assembly/linear.jl",
    "assembly/colouring.jl",
    "assembly/linear_sweeps.jl",
    "assembly/bilinear.jl",
    "assembly/scatter_seam.jl",
    "assembly/bilinear_traversal.jl",
    "assembly/walk_rows.jl",
    "assembly/bilinear_sinks.jl",
    "assembly/bilinear_pattern.jl",
    "assembly/bilinear_execution.jl",
    "assembly/bilinear_replay_targets.jl",
    "assembly/bilinear_sweep.jl"
]
```

### Point sources and structural properties

```@docs
DiracSource
issymmetric(::BilinearForm)
isposdef(::BilinearForm)
```
