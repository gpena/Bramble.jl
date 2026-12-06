# Part 3 of v4.4.0: the single-line Kronecker kernels through the product kernel (S4.3)

The host Kronecker `mul!` (`_kron_fused!`, `src/assembly/kronecker.jl`) applies each term's
axis-1 factor along one grid line. Four `_kron_line!` methods (the mass shape, a diagonal axis
1 with one sparse neighbour axis, a tridiagonal axis 1 and a CSC axis 1, both with no
neighbour axis) are `_kron_line_product!` with zero or one neighbour axis, and
`_kron_line_apply!` holds a second copy of three of their bodies (#1061). Read side by side,
the merged path does the same arithmetic in the same order, so only code generation can
move. The comment that kept the methods apart cited no measurement, so this note supplies one.

## Conditions

| | |
|---|---|
| Date | 2026-12-05 |
| Machine | imac, Apple M4, on AC power; OneDrive quit, no other Julia process; `julia_slot.sh` timing run (all four slots), "load 1.71, AC power, clean"; the load average at the end of the run read 2.76 2.46 2.02 |
| Julia | 1.13.4, default `-O` (2), `--startup-file=no`, `--threads=4` |
| Tip | `b29779cc`, the four single-line methods |
| Scratch | `b29779cc` plus the merge: no `_kron_line!` left, `_kron_nbs(::Nothing) = ()`, `_kron_nbs(t::Tuple) = (t,)`, `_kron_nbs(n::_KronNeighbours) = n.axes`, and `_kron_line_terms!` calling `_kron_line_product!(..., _kron_nbs(sp), ...)` |
| Mesh | the unit square 3000 x 3000 and the unit cube 200 x 200 x 200, `Float32`, every axis non-uniform (seeded random points, seed 1061) |
| Script | `benchmark/kronecker_lines_ab.jl` (run as git blob `93b16396`; the committed file differs from it by JuliaFormatter's line breaks only), `--launches 6 --samples 50` |

Method. One child process per tree per launch, tip and scratch alternating (the first arm
alternates launch by launch), six launches each. A child builds the mesh, forms and operators
once per policy, calls `mul!(y, K, x)` twice to warm it, records the bytes of a third call,
then takes 50 single-call timings (`time_ns`); its row is their median. A table entry is the
median of the six launch medians; the spread is the lowest and highest of those six. The
ratio is scratch over tip. Neutral means every scratch median lies inside the tip's spread
(#949).

The forms reach every kernel shape; the shape column gives the axis-1 kernel of each term and
its number of sparse neighbour axes. `mass`, `stiff_x`, `adv_x` and `stiff_y` are the four
shapes the merge reroutes; `mixed_xy` and `mixed_yz` already ran through
`_kron_line_product!` and serve as controls.

| form | bilinear form |
|---|---|
| `mass` | `innerₕ(u, v)` |
| `stiff_x` | `inner₊(D₋ₓ(u), D₋ₓ(v))` |
| `adv_x` | `innerₕ(D₋ₓ(u), v)` |
| `stiff_y` | `inner₊(D₋ᵧ(u), D₋ᵧ(v))` |
| `mixed_xy` | `innerₕ(D₋ₓ(u), D₋ᵧ(v))` |
| `mixed_yz` | `innerₕ(D₋ᵧ(u), D₋₂(v))` (3D only) |
| `poisson` | `innerₕ(u, v) + inner₊(∇ₕ(u), ∇ₕ(v))` |

## Bitwise results and allocations

In every launch, every row's product was bitwise the same on both trees and under all four
policies (CRC-32c of `mul!(y, K, x)` and of `mul!(y, K, x, 0.5f0, -2.0f0)`). The warm call
allocated 0 B under `CpuSerial`, `CpuPolyester` and `CpuThreadTeams` on both trees;
`CpuThreaded` allocated the same 1664 to 2240 B on both (task spawns).

## Timings

Times in milliseconds.

| dim | form | shape | policy | tip median | tip spread | scratch median | ratio |
|---|---|---|---|---:|---|---:|---:|
| 2D | `mass` | diag/0 | CpuSerial | 1.223 | 1.164..1.225 | 1.226 | 1.003 **out** |
| 2D | `stiff_x` | tridiag/0 | CpuSerial | 2.210 | 2.095..2.253 | 2.213 | 1.001 |
| 2D | `adv_x` | csc/0 | CpuSerial | 10.780 | 10.710..11.354 | 10.765 | 0.999 |
| 2D | `stiff_y` | diag/1 | CpuSerial | 2.498 | 2.387..2.522 | 2.507 | 1.004 |
| 2D | `mixed_xy` | csc/1 | CpuSerial | 21.629 | 21.301..23.516 | 21.879 | 1.012 |
| 2D | `poisson` | diag/0+tridiag/0+diag/1 | CpuSerial | 4.851 | 4.683..4.993 | 4.925 | 1.015 |
| 2D | `mass` | diag/0 | CpuThreaded | 1.087 | 1.077..1.110 | 1.087 | 1.000 |
| 2D | `stiff_x` | tridiag/0 | CpuThreaded | 1.030 | 1.024..1.214 | 1.029 | 0.999 |
| 2D | `adv_x` | csc/0 | CpuThreaded | 4.075 | 4.014..5.041 | 4.072 | 0.999 |
| 2D | `stiff_y` | diag/1 | CpuThreaded | 1.072 | 1.063..1.324 | 1.074 | 1.002 |
| 2D | `mixed_xy` | csc/1 | CpuThreaded | 8.092 | 7.875..9.680 | 7.957 | 0.983 |
| 2D | `poisson` | diag/0+tridiag/0+diag/1 | CpuThreaded | 1.729 | 1.686..2.275 | 1.709 | 0.989 |
| 2D | `mass` | diag/0 | CpuPolyester | 1.072 | 1.071..1.074 | 1.073 | 1.001 |
| 2D | `stiff_x` | tridiag/0 | CpuPolyester | 1.005 | 0.999..1.005 | 1.005 | 1.000 |
| 2D | `adv_x` | csc/0 | CpuPolyester | 3.435 | 3.330..4.708 | 3.441 | 1.002 |
| 2D | `stiff_y` | diag/1 | CpuPolyester | 1.024 | 1.023..1.065 | 1.026 | 1.001 |
| 2D | `mixed_xy` | csc/1 | CpuPolyester | 6.758 | 6.606..6.776 | 6.735 | 0.997 |
| 2D | `poisson` | diag/0+tridiag/0+diag/1 | CpuPolyester | 1.689 | 1.655..1.694 | 1.693 | 1.002 |
| 2D | `mass` | diag/0 | CpuThreadTeams | 1.072 | 1.070..1.073 | 1.072 | 1.000 |
| 2D | `stiff_x` | tridiag/0 | CpuThreadTeams | 1.008 | 1.005..1.013 | 1.006 | 0.998 |
| 2D | `adv_x` | csc/0 | CpuThreadTeams | 4.143 | 4.015..4.769 | 4.029 | 0.973 |
| 2D | `stiff_y` | diag/1 | CpuThreadTeams | 1.026 | 1.023..1.063 | 1.032 | 1.005 |
| 2D | `mixed_xy` | csc/1 | CpuThreadTeams | 8.012 | 7.869..9.788 | 7.991 | 0.997 |
| 2D | `poisson` | diag/0+tridiag/0+diag/1 | CpuThreadTeams | 1.678 | 1.651..1.683 | 1.681 | 1.002 |
| 3D | `mass` | diag/0 | CpuSerial | 1.009 | 0.987..1.021 | 0.988 | 0.979 |
| 3D | `stiff_x` | tridiag/0 | CpuSerial | 1.913 | 1.908..1.915 | 1.913 | 1.000 |
| 3D | `adv_x` | csc/0 | CpuSerial | 9.253 | 9.250..9.279 | 9.265 | 1.001 |
| 3D | `stiff_y` | diag/1 | CpuSerial | 2.113 | 2.106..2.116 | 2.116 | 1.002 **out** |
| 3D | `mixed_xy` | csc/1 | CpuSerial | 18.135 | 18.107..18.233 | 18.140 | 1.000 |
| 3D | `mixed_yz` | diag/2 | CpuSerial | 2.922 | 2.916..2.927 | 2.921 | 1.000 |
| 3D | `poisson` | diag/0+tridiag/0+diag/1+diag/1 | CpuSerial | 6.151 | 6.127..6.221 | 6.133 | 0.997 |
| 3D | `mass` | diag/0 | CpuThreaded | 0.965 | 0.962..1.000 | 0.964 | 0.999 |
| 3D | `stiff_x` | tridiag/0 | CpuThreaded | 0.902 | 0.897..0.909 | 0.905 | 1.004 |
| 3D | `adv_x` | csc/0 | CpuThreaded | 3.571 | 3.491..4.325 | 3.564 | 0.998 |
| 3D | `stiff_y` | diag/1 | CpuThreaded | 0.900 | 0.894..0.972 | 0.901 | 1.001 |
| 3D | `mixed_xy` | csc/1 | CpuThreaded | 6.953 | 6.820..7.015 | 6.980 | 1.004 |
| 3D | `mixed_yz` | diag/2 | CpuThreaded | 1.290 | 1.144..1.435 | 1.147 | 0.889 |
| 3D | `poisson` | diag/0+tridiag/0+diag/1+diag/1 | CpuThreaded | 2.412 | 2.380..2.421 | 2.413 | 1.000 |
| 3D | `mass` | diag/0 | CpuPolyester | 0.950 | 0.949..0.951 | 0.950 | 1.000 |
| 3D | `stiff_x` | tridiag/0 | CpuPolyester | 0.878 | 0.875..1.212 | 0.879 | 1.000 |
| 3D | `adv_x` | csc/0 | CpuPolyester | 3.023 | 2.970..4.041 | 3.029 | 1.002 |
| 3D | `stiff_y` | diag/1 | CpuPolyester | 0.868 | 0.864..0.871 | 0.866 | 0.997 |
| 3D | `mixed_xy` | csc/1 | CpuPolyester | 5.946 | 5.830..7.601 | 5.936 | 0.998 |
| 3D | `mixed_yz` | diag/2 | CpuPolyester | 1.099 | 1.085..1.100 | 1.099 | 1.000 |
| 3D | `poisson` | diag/0+tridiag/0+diag/1+diag/1 | CpuPolyester | 2.399 | 2.360..3.192 | 2.396 | 0.999 |
| 3D | `mass` | diag/0 | CpuThreadTeams | 0.950 | 0.941..0.952 | 0.950 | 1.000 |
| 3D | `stiff_x` | tridiag/0 | CpuThreadTeams | 0.881 | 0.880..1.223 | 0.882 | 1.002 |
| 3D | `adv_x` | csc/0 | CpuThreadTeams | 3.538 | 3.482..3.559 | 3.537 | 1.000 |
| 3D | `stiff_y` | diag/1 | CpuThreadTeams | 0.872 | 0.869..0.884 | 0.874 | 1.002 |
| 3D | `mixed_xy` | csc/1 | CpuThreadTeams | 7.125 | 6.986..7.184 | 7.130 | 1.001 |
| 3D | `mixed_yz` | diag/2 | CpuThreadTeams | 1.124 | 1.113..1.977 | 1.123 | 0.999 |
| 3D | `poisson` | diag/0+tridiag/0+diag/1+diag/1 | CpuThreadTeams | 2.394 | 2.363..2.839 | 2.401 | 1.003 |

Two of 52 rows fall outside the tip's spread, both under `CpuSerial`, both on the slow side:

- **2D `mass`** (diag/0), ratio 1.003. Every scratch launch was slower than every tip launch
  (scratch 1.2248..1.2490, tip 1.1641..1.2247), so the 0.3% looks like a real code-generation
  difference in the `@simd` mass loop, not noise.
- **3D `stiff_y`** (diag/1), ratio 1.002. The scratch median 2.1161 sits 0.0001 above the
  tip's highest launch (2.1160); the scratch launches (2.1074..2.1293) overlap the tip's
  (2.1063..2.1160), so this is an edge miss.

Every threaded row is inside, and so are both controls.

## Verdict

By the rule (#949), NOT NEUTRAL: two `CpuSerial` rows are outside the tip's spread. The 2D
mass product is about 0.3% slower after the merge (1.226 against 1.223 ms), consistent across
all six launches; the 3D `stiff_y` row is an edge miss. No row got faster beyond its spread,
so the merge buys no speed.

The user ruled to merge anyway (2026-12-05): the four single-line `_kron_line!` methods and
both forwarders are gone, every shape runs `_kron_line_product!`, and `_kron_line_apply!`
holds the only copy of the mass, tridiagonal and gather bodies, which #871 (v4.5.0) then
extends in one place. The 2D serial mass slowdown is the price, and the comment above the
kernels in `kronecker.jl` records it.

# Part 3 of v4.4.0: the bilinear region walk written once (S5.7)

The region walk of a bilinear form (bind the term's markers, read the leaf, split the grid
into an interior box and boundary slabs, or walk it whole when nothing peels) was written
four times (#1042): `_visit_stencil!` for the replay, plain and cut (`_RowRestricted`), and
`_coord_walk!` for the recording, plain and cut. The issue allowed a merge only after a
replay A/B, because the plain replay wraps its slab loop in `@inbounds` and the comment
there puts 8 to 17% of a replay on bounds checks.

## The merged walk

`_visit_stencil!` is the one body. It reads `sp = _unwalk(rsp)` and `pts = _walk_points(rsp)`
(`nothing` on a whole leaf, the walk's `_GridLines` on a cut one). At each of the three
region sites it calls the visit directly when `pts === nothing` and `_visit_pieces!`
otherwise; the test folds on the type. `_visit_pieces!` passes its arguments and captures
nothing, as the Enzyme traps of #1152 and #1177 require. The `@inbounds` slab loop stays.

`_coord_walk!` is a `@noinline` wrapper that calls `_visit_stencil!(sink, sink, …)`. Two
traits on the sink keep the recording as it was: `_interior_visit(::_CoordSink)` is the
guarded walk (every other sink gets `_visit_interior!`), and `_read_space(::_CoordSink, sp,
T)` is `sp` itself (every other sink gets `_walk_space(sp, T)`). The cut recording no longer
goes through `_each_piece` closures; it takes `_visit_pieces!`, the same pieces in the same
order. No closure captures anything, so the recording merged too.

**Departure from the plan.** The plan's shape was a separate `_walk_regions!` called by both
walks, with `_regions_of(f, region, ::Nothing) = f(region)` for a whole leaf (here,
`_visit_pieces!`'s `::Nothing` method). Built that way, the first `assemble` of 3D elasticity
counted 2858 method instances, over the 2800 bound of `test/form/compile_assembly.jl`: 42
more `_walk_regions!` and 63 more `_visit_pieces!` (21 units, two walks, three region
sites). The shape above costs 23: 21 `_visit_stencil!` instances for the recording's sink,
one `_interior_visit`, one `_read_space`.

## Conditions

| | |
|---|---|
| Date | 2026-12-05 |
| Machine | imac, Apple M4, on AC power; OneDrive quit; `julia_slot.sh` timing run (all four slots), "load 1.93, AC power, clean"; the load average at the end read 1.91 2.05 2.04 |
| Julia | 1.13.4, default `-O` (2), `--startup-file=no`, `--threads=4` |
| Tip | `780f85d1`, the four copies |
| Scratch | `780f85d1` plus the merge above |
| Meshes | seeded non-uniform (seed 1042): unit square 401 x 401, unit cube 33 x 33 x 33, Figure 1 polygon box (200, 180), unit square 301 x 301 |
| Script | `region_walk_ab.jl`, a scratch copy of `benchmark/kronecker_lines_ab.jl`'s structure kept outside the repository, `--launches 6 --samples 30 --records 7` |

| form | space | bilinear form |
|---|---|---|
| `veclap` | `gridspace(Ωₕ)^Val(2)`, 401² | `inner₊(∇ₕ(u), ∇ₕ(v))` |
| `elast` | `gridspace(Ωₕ)^Val(3)`, 33³ | `2μ inner₊(εₕ(u), εₕ(v)) + λ inner₊(divₘₕ(u), divₘₕ(v))`, μ = 1, λ = 2 |
| `polygon` | `polygon_spaces(Ωₕ, :P, x -> 0.0)` (the cut walk) | `inner₊(∇ₕ(u), ∇ₕ(v))` |
| `ghost` | `gridspace(Ωₕ; ghosts = :boundary)`, 301² | `innerₕ(-Δₕ(u), v) + innerₕ(u, v)` |

Method. One child process per tree per launch, the first arm alternating launch by launch,
six launches each. Per form and policy a child times three rows: `first`, the first
`assemble` in the process (compile included, one sample); `record`, `assemble` of a fresh
form once compiled (the recording, which `_coord_walk!` serves; median of 7); `replay`, warm
`assemble!` (median of 30). A table entry is the median of the six launch medians, and the
spread is the lowest and highest of the tip's six. The ratio is scratch over tip. Neutral
means every scratch median inside the tip's spread (#949).

## Bitwise results, allocations and counts

In every launch both trees gave the same first matrix (CRC-32c of `colptr`, `rowval` and
`nzval`) and the same replayed values after a NaN fill, under every policy. The warm
`assemble!` allocated the same on both trees: 0 B under `CpuSerial` and `CpuPolyester`,
4880 to 87584 B under `CpuThreaded` (task spawns).

Method instances, each counted in a fresh process at `--threads=1`:

| count | tip | scratch | bound |
|---|---:|---:|---:|
| first `assemble` of 3D elasticity (`compile_assembly.jl`) | 2753 | 2776 | 2800 |
| first `form` of 3D elasticity (`compile_scaling.jl`) | 2197 | 2197 | 3300 |
| restricted sum walks, n = 33 to 65 (`compile_scaling.jl`) | 3 | 3 | 16 |

The headroom under the first-`assemble` bound falls from 47 to 24.

An Enzyme smoke on the scratch tree, reverse through `assemble` of two forms on a cut
polygon space (octagon, 19 x 19), matched ForwardDiff to `rtol = 1e-10` under `CpuSerial`
and `CpuThreaded`.

## Timings

Times in milliseconds.

| form | policy | row | tip median | tip spread | scratch median | ratio |
|---|---|---|---:|---|---:|---:|
| `veclap` | CpuSerial | first | 474.3 | 457.0..485.4 | 474.4 | 1.000 |
| `veclap` | CpuSerial | record | 43.263 | 41.654..44.404 | 43.267 | 1.000 |
| `veclap` | CpuSerial | replay | 1.1953 | 1.1007..1.2126 | 1.2042 | 1.007 |
| `veclap` | CpuThreaded | first | 771.3 | 734.8..780.9 | 774.0 | 1.003 |
| `veclap` | CpuThreaded | record | 45.942 | 42.864..50.415 | 46.717 | 1.017 |
| `veclap` | CpuThreaded | replay | 0.7658 | 0.7492..1.2852 | 0.7572 | 0.989 |
| `veclap` | CpuPolyester | first | 1688.4 | 1599.6..1701.0 | 1690.0 | 1.001 |
| `veclap` | CpuPolyester | record | 52.335 | 48.654..55.811 | 55.035 | 1.052 |
| `veclap` | CpuPolyester | replay | 0.5522 | 0.5505..0.5536 | 0.5539 | 1.003 **out** |
| `elast` | CpuSerial | first | 4582.1 | 4332.6..4607.8 | 4566.9 | 0.997 |
| `elast` | CpuSerial | record | 415.674 | 411.848..434.524 | 422.499 | 1.016 |
| `elast` | CpuSerial | replay | 45.833 | 45.355..46.387 | 45.830 | 1.000 |
| `elast` | CpuThreaded | first | 6280.8 | 5927.2..6363.6 | 6237.5 | 0.993 |
| `elast` | CpuThreaded | record | 477.816 | 469.420..507.566 | 488.142 | 1.022 |
| `elast` | CpuThreaded | replay | 21.935 | 21.905..28.000 | 21.897 | 0.998 **out** |
| `elast` | CpuPolyester | first | 14306.6 | 13701.9..14385.8 | 14307.6 | 1.000 |
| `elast` | CpuPolyester | record | 502.791 | 492.255..512.250 | 499.531 | 0.994 |
| `elast` | CpuPolyester | replay | 18.930 | 18.843..24.488 | 18.911 | 0.999 |
| `polygon` | CpuSerial | first | 19.4 | 18.2..20.0 | 18.5 | 0.953 |
| `polygon` | CpuSerial | record | 33.137 | 31.153..41.150 | 36.602 | 1.105 |
| `polygon` | CpuSerial | replay | 1.1134 | 1.0993..1.1961 | 1.1148 | 1.001 |
| `polygon` | CpuThreaded | first | 566.1 | 552.9..574.9 | 563.7 | 0.996 |
| `polygon` | CpuThreaded | record | 30.566 | 30.024..47.496 | 29.969 | 0.980 **out** |
| `polygon` | CpuThreaded | replay | 0.8872 | 0.8794..1.0745 | 0.8872 | 1.000 |
| `polygon` | CpuPolyester | first | 1981.1 | 1907.5..1991.1 | 1983.8 | 1.001 |
| `polygon` | CpuPolyester | record | 32.263 | 29.365..41.770 | 32.936 | 1.021 |
| `polygon` | CpuPolyester | replay | 0.7409 | 0.7386..0.9287 | 0.7406 | 1.000 |
| `ghost` | CpuSerial | first | 178.7 | 168.9..183.5 | 179.3 | 1.003 |
| `ghost` | CpuSerial | record | 22.239 | 21.569..23.752 | 21.543 | 0.969 **out** |
| `ghost` | CpuSerial | replay | 0.5846 | 0.5754..0.5864 | 0.5837 | 0.998 |
| `ghost` | CpuThreaded | first | 515.1 | 508.3..517.6 | 522.6 | 1.015 **out** |
| `ghost` | CpuThreaded | record | 22.131 | 21.756..24.253 | 21.822 | 0.986 |
| `ghost` | CpuThreaded | replay | 0.5743 | 0.5600..0.6103 | 0.5763 | 1.004 |
| `ghost` | CpuPolyester | first | 1772.2 | 1729.1..1789.9 | 1773.3 | 1.001 |
| `ghost` | CpuPolyester | record | 29.396 | 28.988..33.954 | 29.450 | 1.002 |
| `ghost` | CpuPolyester | replay | 0.3060 | 0.3043..0.4876 | 0.3074 | 1.004 |

Five of 36 rows fall outside the tip's spread, three of them on the fast side:

- **`veclap` `CpuPolyester` replay**, ratio 1.003. The scratch median 0.5539 sits 0.0003
  above the tip's highest launch (0.5536). The tip's six launches span 0.56%, the
  narrowest spread in the table; three scratch launches lie above it, two inside and one
  below.
- **`ghost` `CpuThreaded` first `assemble`**, ratio 1.015, compile included. The scratch
  median 522.6 is 1.0% above the tip's highest launch (517.6); the scratch launches run
  513.4..532.7 and the tip's 508.3..517.6.
- **`elast` `CpuThreaded` replay** (0.998), **`polygon` `CpuThreaded` record** (0.980) and
  **`ghost` `CpuSerial` record** (0.969): faster, each just under the tip's lowest launch.

The other 31 rows are inside, among them every replay on the cut walk (`polygon`).

## Verdict

By the rule (#949), NOT NEUTRAL: five rows are outside the tip's spread. The two on the
slow side are an edge miss on the narrowest replay spread (0.3%) and a first `CpuThreaded`
`assemble` of the ghost form about 1% past the tip's spread (1.5% over its median), a
compile-inclusive row. The merge also adds 23 method instances at the first `assemble` of
3D elasticity, leaving 24 under the bound.

The user ruled to merge (2026-12-05). The four copies are one `_visit_stencil!`, and
`_coord_walk!` calls it. The comment above `_visit_stencil!` gives these figures. Before the
commit, `test/form/bilinear.jl`, `coordinate_walk.jl`, `threaded_replay.jl`,
`zero_allocations.jl`, `test/ghost/polygon_oracle.jl`,
`test/ext/zero_allocations_polyester.jl` and the Enzyme files `enzyme_relations.jl`,
`enzyme_relations_threaded.jl`, `enzyme_polyester_ext.jl` and `enzyme_threaded_ext.jl`
passed on the merged tree at 2 threads.
