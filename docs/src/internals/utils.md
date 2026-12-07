```@meta
CollapsedDocStrings = false
CurrentModule = Bramble
```

# Utilities

## Backend

```@autodocs
Modules = [Bramble]
Public = false
Pages = ["utils/backend.jl", ]
```

## Linear algebra

```@autodocs
Modules = [Bramble]
Public = false
Filter = x -> x ∉ (
    Bramble._batch_for!, Bramble._batch_axis_for!, Bramble._batch_scatter_for!,
    Bramble._batch_dot, Bramble._batch_dot_masked, Bramble._batch_run_bands!,
    Bramble._gpu_for!, Bramble._gpu_scatter_for!
)
Pages = ["utils/threading.jl", "utils/marked_indices.jl", "space/dot_kernels.jl", ]
```

## The `CpuPolyester` sweep hooks

```@autodocs
Modules = [Bramble]
Public = false
Filter = x -> x in (
    Bramble._batch_for!, Bramble._batch_axis_for!, Bramble._batch_scatter_for!,
    Bramble._batch_dot, Bramble._batch_dot_masked, Bramble._batch_run_bands!
)
Pages = ["utils/threading.jl", "space/dot_kernels.jl", ]
```

## The `GpuPolicy` sweep hooks

```@autodocs
Modules = [Bramble]
Public = false
Filter = x -> x in (Bramble._gpu_for!, Bramble._gpu_scatter_for!)
Pages = ["utils/threading.jl", ]
```

## The `@batch` split

```@autodocs
Modules = [Bramble]
Public = false
Pages = ["utils/batch_split.jl", ]
```

## Backend profiling

```@autodocs
Modules = [Bramble]
Public = false
Pages = ["utils/backend_profile.jl", ]
```

## Device kernels

```@autodocs
Modules = [Bramble]
Public = false
Pages = ["utils/device_kernels.jl", ]
```

## Pretty printing

```@autodocs
Modules = [Bramble]
Public = false
Pages = ["utils/pretty_print.jl", ]
```
