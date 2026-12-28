# #1657: Enzyme reverse leaves the shadow uncleared after a `@simd` constant store in 3D

Reduction of gpena/Bramble.jl#1657, with no Bramble in it. The reproducer is `1657_simd_constant_store.jl`, next to this note, and the pin is "bare: @simd constant store" in `test/ext/enzyme_upstream_pins.jl`. The fault is reported as [EnzymeAD/Enzyme.jl#4422](https://github.com/EnzymeAD/Enzyme.jl/issues/4422), with the same script.

## The fault

A loop that overwrites every entry of an array with a constant should leave that array's shadow at zero after a reverse pass. With `@simd` over `CartesianIndices` and three or more dimensions, most of the shadow keeps its old value:

```text
(4, 3): @simd 0, plain 0 of 12 shadow entries left
(4, 3, 5): @simd 56, plain 0 of 60 shadow entries left
(4, 3, 5, 2): @simd 112, plain 0 of 120 shadow entries left
```

The primal is right and Enzyme prints no error or warning. The cotangent left behind flows back into whatever computed the overwritten values, so the gradient is silently wrong.

On 4 by 3 by 5 and Enzyme 0.13.227, a slice of the last axis (12 entries) also left 56 shadow entries where 48 were expected, while a slice of the middle axis passed as an argument (20 entries) was right. The same slice built inside the function from `axes`, as the difference engine builds it, was wrong. A `@simd` loop storing a value read from another array was right in the same slices.

Some flags hide it. Under `--check-bounds=yes`, the flag of `Pkg.test`, `@inbounds` is ignored and all three `@simd` counts are 0, so the pin runs its children with `--check-bounds=auto`. `--code-coverage=all` gives 0 too. The counts above came out the same at `-O0`, `-O1` and `-O3`, with `--code-coverage=user`, and with coverage limited to the package directory, as CI collects it (Enzyme 0.13.234).

Seen with Enzyme 0.13.227 and 0.13.234 to 0.13.236, Julia 1.13.5, macOS arm64. Enzyme 0.13.237 fixed it: the 4 by 3 by 5 loop leaves 0 entries there and on 0.13.238.

## In Bramble

The boundary slices of the difference operators (`_difference_band!`) and of the averages are a constant zero, and `@simd` loops over `CartesianIndices` stored them. In 3D, a destination that already held active values kept part of its cotangent: the gradient in the issue's script had a relative error of 5.8e-3 against ForwardDiff under `CpuSerial`.

`_zero_slice!` (`src/operators/difference_engine.jl`) writes those slices now, walking linear index ranges with no `@simd` and no `CartesianIndices`. The difference and average bands call it, and so does `_centered_average_engine!` (`src/operators/average.jl`). The interior loops and the boundary loops that read the source keep their `@simd`.

## Removing the workaround

The pin expects the fault below Enzyme 0.13.237 and the right count from there on. `_zero_slice!` stays while `Project.toml` allows an older Enzyme. To remove it, in a scratch worktree, put the `@simd` loops back in place of the `_zero_slice!` calls and compare the gradients of the 3D in-place difference and average operators on active destinations with ForwardDiff, under `--check-bounds=auto`. The issue's script is one such case. If they agree, `_zero_slice!` can go, together with this pin, and `Project.toml` needs Enzyme 0.13.237 as its floor.

`average_z_3d` in `test/space/ad_coverage.jl` goes through `_zero_slice!` too, for #1155 (`1155_m2_memset.md`). Run it before removing the helper, because putting the loop back inline may bring that error back.
