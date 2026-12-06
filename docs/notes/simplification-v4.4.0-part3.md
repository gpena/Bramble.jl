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

# Part 3 of v4.4.0: the branch against d10b9f7d (S7.1)

The 31 commits of part 3 rewrote the dot family, the norms, the Dirichlet rows, the replay
and matrix-free walks and the Kronecker projection gate. S4.3 and S5.7 above measured
their own merges against the tip of the day. This section measures the whole branch against
`d10b9f7d`, the commit it was cut from, on four counts: bytes of results, method instances,
warm timings, and the Enzyme cells no extension test covers.

## Conditions

| | |
|---|---|
| Date | 2026-12-06 |
| Machine | imac, Apple M4, 10 cores, on AC power; OneDrive quit for every timing run; no other Julia process |
| Julia | 1.13.4, `--startup-file=no`; timings at default `-O` (2) and `--threads=4`, bitwise and Enzyme runs at 2 threads, counts at 1 |
| Base | `d10b9f7d`, a detached worktree |
| Tip | `1d665b1d` |
| Timing runs | `julia_slot.sh` with `BRAMBLE_JULIA_TIMING=1` (all four slots); the main run started at "load 1.98, AC power, clean". Apple's `suggestd` used one core at 50 to 100% during that run and the load average read 2.4 to 2.9 throughout, so the spreads below include that. |
| Meshes | every mesh seeded and non-uniform (the mesh builder's random points, seeds in the scripts) |
| Scripts | `.claude/plans/v4-4-0-part3-probes/s71/`, outside the repository: `bitwise.jl`, `counts.jl`, `ad_run.sh`, `timing_child.jl`, `timing_parent.jl`, `summarize.jl`, `timing_micro.jl`, `timing_parent_n.jl` |

## Bitwise results

One script, `bitwise.jl`, ran in both trees under `CpuSerial`, `CpuThreaded` and
`CpuPolyester` at 2 threads. Each item is written as raw bytes to a file, and the two files
were compared with `cmp`. The forms ran on a seeded graded mesh of 61 x 53 points and one of
13 x 11 x 12; dense and CSR matrices on 23 x 19 and 7 x 6 x 6 (a dense matrix is n² doubles);
reductions, reactions and Kronecker products on 301 x 257 and 41 x 37 x 39; ghost forms on
31 x 27 and 9 x 8 x 9; the polygon forms on the figure 1 polygon in a 31 x 27 box.

| family | items |
|---|---:|
| assembled matrices and loads: scalar and vector Laplacian, elasticity, a three-unit form, a transposed pair (plain and composite), restricted sums with one and two markers, a linear form; `assemble`, `assemble!`, `assemble_parallel!`, `assemble_add!`, matrix-free `mul!` with 3 and 5 arguments | 264 |
| one label, two labels and `:boundary` on CSC, dense and CSR (`assemble`, `assemble!`, `dirichlet_bc!`, and `symmetrize!` on CSC), scalar and vector; `assemble(a, l)` with data | 294 |
| ghost forms (plain ghost space, two labels, one label, constrained), 2D and 3D | 54 |
| polygon-space forms and `assemble(a, l)` | 39 |
| Kronecker and scalar matrix-free `mul!` | 18 |
| `innerₕ`, `inner₊` over `Val((1,))`, `Val((1, 2))` and all axes, `inner₊ₓ`, with no, one and two markers, composite `innerₕ`, `inner_Γ` | 126 |
| `reaction!`, `reaction` and `reaction_density!` with `:boundary`, one label and two labels | 54 |
| `normₕ`, `norminf`, `snorm₁ₕ`, `norm₁ₕ` on plain and composite elements | 48 |
| the same norms on ghost, composite ghost and polygon elements, except `normₕ` of a ghost | 36 |
| `dirichlet_bc!` at `dm(t)` and `dm(t, p)`, `dirichlet_bc!(u, sd, t[, p])` and the semidiscretisation's residual | 42 |

That is 975 items, 325 per policy. Both trees raised no error on any of them. The two
files are 367954704 bytes each and differ in three 8-byte words. They are the 2D
`norm₁ₕ` of a composite of ghost spaces, one per policy: 1874.2003118559244 on the base and
1874.2003118559242 on the tip, 1.2e-16 relative, one unit in the last place. The 3D value is
bitwise the same. The source comment above `norm₁ₕ` says the cause: a ghost composite now
adds every leaf's squared norm and then every leaf's squared seminorm, which is the order of
the plain composite, where the base added leaf by leaf. A separate check (301 x 257, random
data, `CpuSerial`) gave the tip's ghost composite `normₕ`, `snorm₁ₕ` and `norm₁ₕ` the
plain composite's bits; the base's ghost composite `normₕ` differed from the plain one by
1.7e-15. So the move follows the ghost `normₕ` change and belongs to S2.2. The plan's
exception names `normₕ` only. This is the one differing byte outside it, and it is the
owner's call whether the composite `norm₁ₕ` is meant to move too.

The ghost `normₕ` is compared with the plain space's instead. On the tip it is bitwise the
plain norm of the same values in all 6 plain-element cases (2 dimensions, 3 policies); on
the base it was not in any. The largest move against the base is 6.4e-15 relative.

| policy | dim | base | tip | relative move |
|---|---|---:|---:|---:|
| `CpuSerial` | 2D | 1.0071782493735617 | 1.0071782493735679 | 6.2e-15 |
| `CpuSerial` | 3D | 1.0013349696638454 | 1.0013349696638438 | 1.6e-15 |
| `CpuThreaded` | 2D | 1.0071782493735617 | 1.0071782493735681 | 6.4e-15 |
| `CpuThreaded` | 3D | 1.0013349696638454 | 1.0013349696638434 | 2.0e-15 |
| `CpuPolyester` | 2D | 1.0071782493735617 | 1.0071782493735681 | 6.4e-15 |
| `CpuPolyester` | 3D | 1.0013349696638454 | 1.0013349696638434 | 2.0e-15 |

The composite ghost `normₕ` moved by 5.9e-15 (2D) and 1.6e-16 to 6.3e-16 (3D).

## Method instances

Each count is a fresh process at `--threads=1`, from the tree's own `ELASTICITY_COUNT` and
`ELASTICITY_FORM_COUNT` (`test/form/compile_assembly.jl`, `compile_scaling.jl`) and the
`RESTRICTED_SUM_COUNT` beside them. The counts are identical at `-O1`, the gates' level, and
at the default `-O`. The nonzeros (19773), the matrix norm and the parallel residual
(8.96e-17) are also identical.

| count | base | tip | bound |
|---|---:|---:|---:|
| first `assemble` of 3D elasticity | 2706 | 2776 | 2800 |
| first `form` of 3D elasticity | 2197 | 2197 | 3300 |
| restricted sum walks, n = 33 to 65 | 3 | 3 | 16 |

The headroom under the first-`assemble` bound falls from 94 to 24. `benchmark/kernel_specializations.jl`
ran from each tree. The kernels were renamed (the `_foreach_*` and `_replay_*` walks of the
base are the `_fold_*` ones), so the totals compare; the instances a form and an assemble
add, over what loading the package already holds, do not change.

| row | base total (before the form) | added | tip total (before the form) | added |
|---|---:|---:|---:|---:|
| `elasticity` | 640 (533) | 107 | 689 (582) | 107 |
| `vector_laplacian` | 580 (533) | 47 | 629 (582) | 47 |

The package image holds 49 more of these instances on the tip. The tip's kernels:
`_fold_summands` 293 and `_fold_blocks` 54 (`elasticity`), `_fold_pair_blocks` 18,
`_replay_unit!` 94, `_replay_pair_unit!` 9, `_visit_guarded_region!` 221 (base 247); the
`vector_laplacian` row has `_fold_summands` 293, `_fold_blocks` 48, `_replay_unit!` 91 and
`_visit_guarded_region!` 197 (base 223).

## Enzyme cells

`ad_run.sh` runs each named cell group of `test/space/ad_coverage.jl` in a process of its
own, as `v4.3.2-bugs-probes/ad_cells.jl` does, under `CpuSerial` and `CpuPolyester` at 2
threads, and asserts each status against the status the file records. Every cell matched.
The largest footprint was 3.2 GB.

| cell | policy | mode | recorded | result | meshes | largest relative error |
|---|---|---|---|---|---|---:|
| `inner_norm` | CpuSerial | reverse | ok | ok | 2 (uniform, nonuniform) | 1.2e-16 |
| `inner_norm` | CpuSerial | forward | ok | ok | 2 (uniform, nonuniform) | 1.2e-16 |
| `inner_norm` | CpuPolyester | reverse | ok | ok | 2 (uniform, nonuniform) | 2.2e-16 |
| `inner_norm` | CpuPolyester | forward | ok | ok | 2 (uniform, nonuniform) | 5.5e-16 |
| `ghost_inner` | CpuSerial | reverse | ok | ok | 1 (nonuniform) | 1.7e-16 |
| `assemble_dirichlet` | CpuSerial | reverse | ok | ok | 2 (uniform, nonuniform) | 2.8e-16 |
| `assemble_dirichlet` | CpuSerial | forward | ok | ok | 2 (uniform, nonuniform) | 1.5e-16 |
| `assemble_dirichlet` | CpuPolyester | reverse | ok | ok | 2 (uniform, nonuniform) | 2.8e-16 |
| `assemble_dirichlet` | CpuPolyester | forward | ok | ok | 2 (uniform, nonuniform) | 1.5e-16 |
| `semidiscretize` | CpuSerial | reverse | ok | ok | 2 (uniform, nonuniform) | 3.0e-16 |
| `semidiscretize` | CpuSerial | forward | ok | ok | 2 (uniform, nonuniform) | 4.5e-16 |
| `semidiscretize` | CpuPolyester | reverse | ok | ok | 2 (uniform, nonuniform) | 3.0e-16 |
| `semidiscretize` | CpuPolyester | forward | ok | ok | 2 (uniform, nonuniform) | 4.5e-16 |
| `matrix_free` | CpuSerial | reverse | ok | ok | 2 (uniform, nonuniform) | 2.6e-16 |
| `matrix_free` | CpuSerial | forward | ok | ok | 2 (uniform, nonuniform) | 2.6e-16 |
| `matrix_free` | CpuPolyester | reverse | ok | ok | 2 (uniform, nonuniform) | 2.6e-16 |
| `matrix_free` | CpuPolyester | forward | ok | ok | 2 (uniform, nonuniform) | 2.6e-16 |
| `kronecker` | CpuSerial | reverse | ok | ok | 2 (uniform, nonuniform) | 3.4e-16 |
| `kronecker` | CpuSerial | forward | ok | ok | 2 (uniform, nonuniform) | 1.7e-16 |
| `kronecker` | CpuPolyester | reverse | ok | ok | 2 (uniform, nonuniform) | 1.7e-16 |
| `kronecker` | CpuPolyester | forward | ok | ok | 2 (uniform, nonuniform) | 1.7e-16 |

`ghost_inner` records reverse under `CpuSerial` only and `:skip` for the forward mode and
for `CpuThreaded` and `CpuPolyester`, so the `CpuPolyester` half of the run found no cell to
run, which the script reports as an error. It is the recorded status, not a failure. The
known pre-existing wrong gradient (matrix-free Enzyme under `CpuThreaded` on a polygon cut
walk with a scalar inside the form) is outside these cells and was not run.

## Timings

Six launches per tree, one fresh process each, the first tree alternating from launch to
launch. A child builds a mesh and form once per policy, calls the operation twice to warm it,
then times single calls (`time_ns`) until it has 30, or at least 7 and 1.5 s; the per-step
`dirichlet_bc!` and the norms take up to 100 or 200. A row is the median of those. A table
entry is the median of the six launch medians; the base spread is the lowest and highest of
its six. The ratio is tip over base. A row is outside when the tip median lies outside the
base spread, marked slower or faster. "short" marks a base median under 50 µs, which moves
with code placement. Bytes are the allocation of one warm call, the largest over the launches.
Meshes: the 2D vector Laplacian 401² (a vector space), 3D elasticity 33³ (`2 inner₊(εₕ, εₕ) + 2
inner₊(divₘₕ, divₘₕ)`), the ghost form `innerₕ(-Δₕ(u), v) + innerₕ(u, v)` on 301², the polygon
stiffness form on the figure 1 box (200 x 180), the per-step and label rows on 401², the
reductions on 1001², the ghost norms on 701², the polygon norms on 400 x 360. Times in
milliseconds.

**G1.** Assembly and matrix-free product: 2D vector Laplacian at 401², 3D elasticity at 33³ (#1040, #1059, #1042).

| case | policy | base ms | base spread | tip ms | ratio | B base | B tip |
|---|---|---:|---|---:|---:|---:|---:|
| veclap 2D 401² assemble! | CpuSerial | 1.199 | 1.195..1.273 | 1.196 | 0.997 | 0 | 0 |
| veclap 2D 401² assemble_parallel! | CpuSerial | 0.7655 | 0.7402..1.401 | 0.7619 | 0.995 | 13184 | 13184 |
| veclap 2D 401² mul! | CpuSerial | 0.5361 | 0.5195..0.5462 | 0.5272 | 0.983 | 0 | 0 |
| elasticity 3D 33³ assemble! | CpuSerial | 45.85 | 45.22..46.01 | 46.09 | 1.005 **slower** | 0 | 0 |
| elasticity 3D 33³ assemble_parallel! | CpuSerial | 21.88 | 21.83..22.01 | 21.96 | 1.003 | 88416 | 87584 |
| elasticity 3D 33³ mul! | CpuSerial | 105.4 | 101.9..106.4 | 110.0 | 1.044 **slower** | 0 | 0 |
| veclap 2D 401² assemble! | CpuThreaded | 0.7667 | 0.7486..1.342 | 0.7661 | 0.999 | 13184 | 13184 |
| veclap 2D 401² assemble_parallel! | CpuThreaded | 0.7704 | 0.7582..1.442 | 0.7578 | 0.984 **faster** | 13184 | 13184 |
| veclap 2D 401² mul! | CpuThreaded | 0.1740 | 0.1726..0.2567 | 0.1636 | 0.941 **faster** | 1584 | 1584 |
| elasticity 3D 33³ assemble! | CpuThreaded | 21.88 | 21.86..21.99 | 21.89 | 1.000 | 88416 | 87584 |
| elasticity 3D 33³ assemble_parallel! | CpuThreaded | 21.87 | 21.82..28.75 | 21.89 | 1.001 | 88416 | 87584 |
| elasticity 3D 33³ mul! | CpuThreaded | 32.92 | 32.77..33.03 | 32.98 | 1.002 | 2688 | 2688 |
| veclap 2D 401² assemble! | CpuPolyester | 0.5615 | 0.5527..0.9455 | 0.5807 | 1.034 | 0 | 0 |
| veclap 2D 401² assemble_parallel! | CpuPolyester | 0.5527 | 0.5497..0.5543 | 0.5554 | 1.005 **slower** | 0 | 0 |
| veclap 2D 401² mul! | CpuPolyester | 0.3065 | 0.3058..0.6253 | 0.2966 | 0.968 **faster** | 0 | 0 |
| elasticity 3D 33³ assemble! | CpuPolyester | 18.88 | 18.85..19.20 | 18.90 | 1.001 | 0 | 0 |
| elasticity 3D 33³ assemble_parallel! | CpuPolyester | 18.89 | 18.84..18.95 | 18.87 | 0.999 | 0 | 0 |
| elasticity 3D 33³ mul! | CpuPolyester | 32.56 | 32.55..32.59 | 32.92 | 1.011 **slower** | 0 | 0 |
| veclap 2D 401² assemble! | CpuThreadTeams | 0.5720 | 0.5696..0.5929 | 0.5703 | 0.997 | 0 | 0 |
| veclap 2D 401² assemble_parallel! | CpuThreadTeams | 0.5714 | 0.5684..1.180 | 0.5711 | 1.000 | 0 | 0 |
| veclap 2D 401² mul! | CpuThreadTeams | 0.1714 | 0.1700..0.1729 | 0.1616 | 0.943 **faster** | 0 | 0 |
| elasticity 3D 33³ assemble! | CpuThreadTeams | 21.24 | 21.22..21.27 | 21.36 | 1.006 **slower** | 0 | 0 |
| elasticity 3D 33³ assemble_parallel! | CpuThreadTeams | 21.25 | 21.19..22.27 | 21.28 | 1.001 | 0 | 0 |
| elasticity 3D 33³ mul! | CpuThreadTeams | 32.99 | 32.89..38.43 | 32.75 | 0.993 **faster** | 0 | 0 |

**G2.** A whole ghost form (301²) and a polygon-space form (200 x 180) (#1042).

| case | policy | base ms | base spread | tip ms | ratio | B base | B tip |
|---|---|---:|---|---:|---:|---:|---:|
| ghost 301² assemble! | CpuSerial | 0.5834 | 0.5661..0.6155 | 0.5834 | 1.000 | 0 | 0 |
| ghost 301² mul! | CpuSerial | 0.4994 | 0.4914..0.5815 | 0.4973 | 0.996 | 0 | 0 |
| polygon 200x180 assemble! | CpuSerial | 1.131 | 1.127..1.156 | 1.137 | 1.006 | 0 | 0 |
| polygon 200x180 mul! | CpuSerial | 0.3713 | 0.3671..0.3735 | 0.3793 | 1.021 **slower** | 0 | 0 |
| ghost 301² assemble! | CpuThreaded | 0.5761 | 0.5660..0.7720 | 0.5641 | 0.979 **faster** | 4896 | 4880 |
| ghost 301² mul! | CpuThreaded | 0.3269 | 0.3253..0.3381 | 0.2526 | 0.773 **faster** | 4752 | 4752 |
| polygon 200x180 assemble! | CpuThreaded | 0.8992 | 0.8901..1.064 | 0.8890 | 0.989 **faster** | 8176 | 8176 |
| polygon 200x180 mul! | CpuThreaded | 0.2507 | 0.2452..0.2520 | 0.2521 | 1.006 **slower** | 2256 | 2256 |
| ghost 301² assemble! | CpuPolyester | 0.3059 | 0.3053..0.3082 | 0.3070 | 1.004 | 0 | 0 |
| ghost 301² mul! | CpuPolyester | 0.1761 | 0.1754..0.3770 | 0.1741 | 0.989 **faster** | 0 | 0 |
| polygon 200x180 assemble! | CpuPolyester | 0.7583 | 0.7554..0.9441 | 0.7562 | 0.997 | 0 | 0 |
| polygon 200x180 mul! | CpuPolyester | 0.1562 | 0.1557..0.2740 | 0.1559 | 0.998 | 0 | 0 |
| ghost 301² assemble! | CpuThreadTeams | 0.4725 | 0.4718..0.6771 | 0.4731 | 1.001 | 0 | 0 |
| ghost 301² mul! | CpuThreadTeams | 0.2616 | 0.2609..0.2646 | 0.1875 | 0.717 **faster** | 0 | 0 |
| polygon 200x180 assemble! | CpuThreadTeams | 0.7806 | 0.7799..0.7840 | 0.7865 | 1.008 **slower** | 0 | 0 |
| polygon 200x180 mul! | CpuThreadTeams | 0.2269 | 0.2255..0.2274 | 0.2270 | 1.001 | 0 | 0 |

**G3.** Warm `assemble!` with no, one and two Dirichlet labels, and a ghost `assemble!` (#1041).

| case | policy | base ms | base spread | tip ms | ratio | B base | B tip |
|---|---|---:|---|---:|---:|---:|---:|
| 2D assemble! one label | CpuSerial | 1.164 | 1.133..1.188 | 1.247 | 1.071 **slower** | 0 | 0 |
| 2D assemble! two labels | CpuSerial | 1.164 | 1.149..1.170 | 1.230 | 1.057 **slower** | 48 | 48 |
| 2D assemble! no label | CpuSerial | 0.7186 | 0.7085..0.7555 | 0.7302 | 1.016 | 48 | 48 |
| 3D assemble! one label | CpuSerial | 0.4056 | 0.3890..0.4079 | 0.4220 | 1.040 **slower** | 48 | 48 |
| 3D assemble! two labels | CpuSerial | 0.4042 | 0.3929..0.4118 | 0.4232 | 1.047 **slower** | 96 | 96 |
| 3D assemble! no label | CpuSerial | 0.2658 | 0.2508..0.2686 | 0.2688 | 1.011 **slower** | 48 | 48 |
| ghost 301² assemble! two labels | CpuSerial | 1.292 | 1.278..1.319 | 1.364 | 1.056 **slower** | 96 | 96 |
| ghost 301² assemble! one label | CpuSerial | 1.049 | 1.046..1.095 | 1.082 | 1.032 | 48 | 48 |
| 2D assemble! one label | CpuThreaded | 0.8936 | 0.8688..1.050 | 0.9830 | 1.100 | 8240 | 8240 |
| 2D assemble! two labels | CpuThreaded | 0.8891 | 0.8787..0.9029 | 0.9536 | 1.073 **slower** | 8288 | 8288 |
| 2D assemble! no label | CpuThreaded | 0.4627 | 0.4512..0.4881 | 0.4673 | 1.010 | 8288 | 8288 |
| 3D assemble! one label | CpuThreaded | 0.5050 | 0.4974..0.5193 | 0.5187 | 1.027 | 11696 | 11696 |
| 3D assemble! two labels | CpuThreaded | 0.5086 | 0.4955..0.5354 | 0.5251 | 1.032 | 11744 | 11744 |
| 3D assemble! no label | CpuThreaded | 0.3562 | 0.3521..0.4108 | 0.3575 | 1.004 | 11696 | 11696 |
| ghost 301² assemble! two labels | CpuThreaded | 1.093 | 1.088..1.405 | 1.187 | 1.087 | 4992 | 4976 |
| ghost 301² assemble! one label | CpuThreaded | 0.8571 | 0.8486..1.105 | 0.8869 | 1.035 | 4944 | 4928 |
| 2D assemble! one label | CpuPolyester | 0.7998 | 0.7976..0.8824 | 0.9024 | 1.128 **slower** | 0 | 0 |
| 2D assemble! two labels | CpuPolyester | 0.8005 | 0.7983..0.8030 | 0.8682 | 1.085 **slower** | 48 | 48 |
| 2D assemble! no label | CpuPolyester | 0.3481 | 0.3470..0.3516 | 0.3502 | 1.006 | 48 | 48 |
| 3D assemble! one label | CpuPolyester | 0.2878 | 0.2870..0.3992 | 0.3040 | 1.056 | 48 | 48 |
| 3D assemble! two labels | CpuPolyester | 0.2898 | 0.2884..0.2909 | 0.3061 | 1.056 **slower** | 96 | 96 |
| 3D assemble! no label | CpuPolyester | 0.1513 | 0.1508..0.1525 | 0.1513 | 1.000 | 48 | 48 |
| ghost 301² assemble! two labels | CpuPolyester | 0.8697 | 0.8683..1.113 | 0.9554 | 1.099 | 96 | 96 |
| ghost 301² assemble! one label | CpuPolyester | 0.6151 | 0.6133..0.8492 | 0.6507 | 1.058 | 48 | 48 |
| 2D assemble! one label | CpuThreadTeams | 1.030 | 1.028..1.613 | 0.9554 | 0.927 **faster** | 0 | 0 |
| 2D assemble! two labels | CpuThreadTeams | 1.032 | 1.030..1.618 | 0.9691 | 0.939 **faster** | 48 | 48 |
| 2D assemble! no label | CpuThreadTeams | 0.5745 | 0.5726..0.5750 | 0.4376 | 0.762 **faster** | 48 | 48 |
| 3D assemble! one label | CpuThreadTeams | 0.2490 | 0.2472..0.5534 | 0.2657 | 1.067 | 48 | 48 |
| 3D assemble! two labels | CpuThreadTeams | 0.2512 | 0.2489..0.2575 | 0.2677 | 1.066 **slower** | 96 | 96 |
| 3D assemble! no label | CpuThreadTeams | 0.1117 | 0.1104..0.2563 | 0.1114 | 0.997 | 48 | 48 |
| ghost 301² assemble! two labels | CpuThreadTeams | 1.037 | 1.034..1.397 | 1.113 | 1.073 | 96 | 96 |
| ghost 301² assemble! one label | CpuThreadTeams | 0.7914 | 0.7857..1.218 | 0.8408 | 1.062 | 48 | 48 |

**G4.** `dirichlet_bc!` per step with data depending on time, and the semidiscretisation's step (#1051).

| case | policy | base ms | base spread | tip ms | ratio | B base | B tip |
|---|---|---:|---|---:|---:|---:|---:|
| dirichlet_bc!(v, Ωₕ, dm(t), :l, :b) | CpuSerial | 0.0042 (short) | 0.0041..0.0042 | 0.0042 | 1.005 **slower** | 0 | 0 |
| dirichlet_bc!(v, Ωₕ, dm(t, p), :l, :b) | CpuSerial | 0.0019 (short) | 0.0019..0.0021 | 0.0019 | 1.000 | 0 | 0 |
| dirichlet_bc!(u, sd, t) | CpuSerial | 0.0042 (short) | 0.0041..0.0046 | 0.0042 | 1.000 | 0 | 0 |
| sd(du, u, nothing, t) | CpuSerial | 0.5269 | 0.5208..0.5598 | 0.5298 | 1.005 | 0 | 0 |
| dirichlet_bc!(u, sd, t, p) | CpuSerial | 0.0019 (short) | 0.0019..0.0019 | 0.0019 | 1.000 | 0 | 0 |
| sd(du, u, p, t) | CpuSerial | 0.5210 | 0.5179..0.5532 | 0.5209 | 1.000 | 0 | 0 |
| dirichlet_bc!(v, Ωₕ, dm(t), :l, :b) | CpuThreaded | 0.0042 (short) | 0.0041..0.0046 | 0.0041 | 0.985 | 0 | 0 |
| dirichlet_bc!(v, Ωₕ, dm(t, p), :l, :b) | CpuThreaded | 0.0019 (short) | 0.0019..0.0019 | 0.0019 | 0.978 | 0 | 0 |
| dirichlet_bc!(u, sd, t) | CpuThreaded | 0.0042 (short) | 0.0042..0.0045 | 0.0042 | 1.000 | 0 | 0 |
| sd(du, u, nothing, t) | CpuThreaded | 0.5629 | 0.5594..0.5676 | 0.5660 | 1.006 | 1648 | 1648 |
| dirichlet_bc!(u, sd, t, p) | CpuThreaded | 0.0019 (short) | 0.0019..0.0019 | 0.0019 | 0.989 | 0 | 0 |
| sd(du, u, p, t) | CpuThreaded | 0.5620 | 0.5583..0.5675 | 0.5630 | 1.002 | 1648 | 1648 |
| dirichlet_bc!(v, Ωₕ, dm(t), :l, :b) | CpuPolyester | 0.0042 (short) | 0.0041..0.0046 | 0.0042 | 0.995 | 0 | 0 |
| dirichlet_bc!(v, Ωₕ, dm(t, p), :l, :b) | CpuPolyester | 0.0019 (short) | 0.0019..0.0019 | 0.0019 | 1.022 | 0 | 0 |
| dirichlet_bc!(u, sd, t) | CpuPolyester | 0.0042 (short) | 0.0042..0.0043 | 0.0042 | 1.000 | 0 | 0 |
| sd(du, u, nothing, t) | CpuPolyester | 0.4926 | 0.4902..0.5100 | 0.4929 | 1.001 | 0 | 0 |
| dirichlet_bc!(u, sd, t, p) | CpuPolyester | 0.0019 (short) | 0.0019..0.0021 | 0.0019 | 1.000 | 0 | 0 |
| sd(du, u, p, t) | CpuPolyester | 0.4900 | 0.4888..0.4904 | 0.5066 | 1.034 **slower** | 0 | 0 |
| dirichlet_bc!(v, Ωₕ, dm(t), :l, :b) | CpuThreadTeams | 0.0041 (short) | 0.0041..0.0042 | 0.0042 | 1.005 | 0 | 0 |
| dirichlet_bc!(v, Ωₕ, dm(t, p), :l, :b) | CpuThreadTeams | 0.0019 (short) | 0.0019..0.0021 | 0.0019 | 1.000 | 0 | 0 |
| dirichlet_bc!(u, sd, t) | CpuThreadTeams | 0.0042 (short) | 0.0042..0.0043 | 0.0042 | 1.000 | 0 | 0 |
| sd(du, u, nothing, t) | CpuThreadTeams | 0.4948 | 0.4939..1.187 | 0.4950 | 1.000 | 0 | 0 |
| dirichlet_bc!(u, sd, t, p) | CpuThreadTeams | 0.0019 (short) | 0.0019..0.0021 | 0.0019 | 0.989 | 0 | 0 |
| sd(du, u, p, t) | CpuThreadTeams | 0.4969 | 0.4920..0.6509 | 0.4946 | 0.995 | 0 | 0 |

**G5.** `innerₕ`, `inner₊`, `inner_Γ` with a union of markers, and `reaction!` (#1048, #1072).

| case | policy | base ms | base spread | tip ms | ratio | B base | B tip |
|---|---|---:|---|---:|---:|---:|---:|
| innerₕ 1001² | CpuSerial | 0.1777 | 0.1727..0.1797 | 0.1769 | 0.995 | 0 | 0 |
| innerₕ 1001² two markers | CpuSerial | 0.0089 (short) | 0.0088..0.0090 | 0.0058 | 0.656 **faster** | 0 | 0 |
| inner₊ₓ 1001² two markers | CpuSerial | 0.0089 (short) | 0.0088..0.0094 | 0.0058 | 0.659 **faster** | 0 | 0 |
| inner₊ 1001² (1,2) two markers | CpuSerial | 0.0088 (short) | 0.0088..0.0089 | 0.0063 | 0.712 **faster** | 0 | 0 |
| inner₊ 1001² (1,2) one marker | CpuSerial | 0.0047 (short) | 0.0047..0.0049 | 0.0048 | 1.013 | 0 | 0 |
| inner_Γ 1001² :l,:b | CpuSerial | 0.7585 | 0.7381..0.7756 | 0.7693 | 1.014 | 0 | 0 |
| reaction! 1001² two labels | CpuSerial | 4.797 | 4.716..4.831 | 4.772 | 0.995 | 0 | 0 |
| reaction! 1001² one label | CpuSerial | 3.051 | 3.030..3.093 | 3.041 | 0.997 | 0 | 0 |
| innerₕ 1001² | CpuThreaded | 0.1055 | 0.1030..0.1738 | 0.1059 | 1.004 | 1712 | 1712 |
| innerₕ 1001² two markers | CpuThreaded | 0.0370 (short) | 0.0369..0.0371 | 0.0371 | 1.002 | 1728 | 1744 |
| inner₊ₓ 1001² two markers | CpuThreaded | 0.0370 (short) | 0.0369..0.0371 | 0.0369 | 0.997 | 1728 | 1744 |
| inner₊ 1001² (1,2) two markers | CpuThreaded | 0.0369 (short) | 0.0369..0.0371 | 0.0371 | 1.003 | 1728 | 1744 |
| inner₊ 1001² (1,2) one marker | CpuThreaded | 0.0370 (short) | 0.0368..0.0372 | 0.0371 | 1.001 | 1712 | 1712 |
| inner_Γ 1001² :l,:b | CpuThreaded | 0.7601 | 0.7479..0.7781 | 0.7620 | 1.002 | 0 | 0 |
| reaction! 1001² two labels | CpuThreaded | 4.837 | 4.800..4.901 | 4.772 | 0.987 **faster** | 0 | 0 |
| reaction! 1001² one label | CpuThreaded | 2.882 | 2.808..3.029 | 3.041 | 1.055 **slower** | 0 | 0 |
| innerₕ 1001² | CpuPolyester | 0.0851 | 0.0851..0.0853 | 0.0849 | 0.997 **faster** | 0 | 0 |
| innerₕ 1001² two markers | CpuPolyester | 0.0031 (short) | 0.0030..0.0046 | 0.0031 | 0.987 | 0 | 0 |
| inner₊ₓ 1001² two markers | CpuPolyester | 0.0031 (short) | 0.0031..0.0046 | 0.0031 | 0.993 | 0 | 0 |
| inner₊ 1001² (1,2) two markers | CpuPolyester | 0.0031 (short) | 0.0030..0.0031 | 0.0031 | 1.000 | 0 | 0 |
| inner₊ 1001² (1,2) one marker | CpuPolyester | 0.0019 (short) | 0.0019..0.0036 | 0.0019 | 0.989 | 0 | 0 |
| inner_Γ 1001² :l,:b | CpuPolyester | 0.7563 | 0.7505..0.7741 | 0.7561 | 1.000 | 0 | 0 |
| reaction! 1001² two labels | CpuPolyester | 4.805 | 4.769..5.045 | 4.783 | 0.995 | 0 | 0 |
| reaction! 1001² one label | CpuPolyester | 3.027 | 2.824..3.044 | 3.034 | 1.002 | 0 | 0 |
| innerₕ 1001² | CpuThreadTeams | 0.0850 | 0.0848..0.1369 | 0.0851 | 1.001 | 0 | 0 |
| innerₕ 1001² two markers | CpuThreadTeams | 0.0031 (short) | 0.0030..0.0047 | 0.0031 | 1.007 | 0 | 0 |
| inner₊ₓ 1001² two markers | CpuThreadTeams | 0.0031 (short) | 0.0030..0.0031 | 0.0031 | 1.000 | 0 | 0 |
| inner₊ 1001² (1,2) two markers | CpuThreadTeams | 0.0031 (short) | 0.0030..0.0047 | 0.0031 | 1.007 | 0 | 0 |
| inner₊ 1001² (1,2) one marker | CpuThreadTeams | 0.0019 (short) | 0.0019..0.0038 | 0.0019 | 1.000 | 0 | 0 |
| inner_Γ 1001² :l,:b | CpuThreadTeams | 0.7541 | 0.7502..0.7572 | 0.7589 | 1.006 **slower** | 0 | 0 |
| reaction! 1001² two labels | CpuThreadTeams | 4.796 | 4.783..4.830 | 4.762 | 0.993 **faster** | 0 | 0 |
| reaction! 1001² one label | CpuThreadTeams | 2.832 | 2.814..3.072 | 2.933 | 1.036 | 0 | 0 |

**G6.** The four norms on a ghost and a polygon element, and the construction of both spaces (#1069).

| case | policy | base ms | base spread | tip ms | ratio | B base | B tip |
|---|---|---:|---|---:|---:|---:|---:|
| gridspace(Ωₕ; ghosts = :boundary) 701² | CpuSerial | 9.408 | 9.102..9.771 | 9.217 | 0.980 | 84568160 | 84568160 |
| normₕ ghost 701² | CpuSerial | 0.3097 | 0.3083..0.3182 | 0.0535 | 0.173 **faster** | 0 | 0 |
| norminf ghost 701² | CpuSerial | 0.0350 (short) | 0.0312..0.0370 | 0.0351 | 1.005 | 0 | 0 |
| snorm₁ₕ ghost 701² | CpuSerial | 0.1721 | 0.1683..0.1744 | 0.1705 | 0.991 | 12560 | 0 |
| norm₁ₕ ghost 701² | CpuSerial | 0.2257 | 0.2215..0.2295 | 0.2240 | 0.993 | 12560 | 0 |
| polygon_spaces 400x360 | CpuSerial | 49.65 | 44.11..54.94 | 44.56 | 0.897 | 431954128 | 431917184 |
| normₕ polygon 400x360 | CpuSerial | 0.6793 | 0.6652..0.6867 | 0.6766 | 0.996 | 11747392 | 11747392 |
| norminf polygon 400x360 | CpuSerial | 0.0494 (short) | 0.0445..0.0505 | 0.0489 | 0.988 | 0 | 0 |
| snorm₁ₕ polygon 400x360 | CpuSerial | 1.001 | 0.9812..1.079 | 0.9972 | 0.996 | 11747392 | 11747392 |
| norm₁ₕ polygon 400x360 | CpuSerial | 1.172 | 1.165..1.245 | 1.167 | 0.996 | 11747392 | 11747392 |
| gridspace(Ωₕ; ghosts = :boundary) 701² | CpuThreaded | 9.552 | 9.442..9.916 | 9.296 | 0.973 **faster** | 84568048 | 84568048 |
| normₕ ghost 701² | CpuThreaded | 0.3171 | 0.3083..0.3335 | 0.0549 | 0.173 **faster** | 0 | 1776 |
| norminf ghost 701² | CpuThreaded | 0.0345 (short) | 0.0339..0.0349 | 0.0349 | 1.012 **slower** | 0 | 0 |
| snorm₁ₕ ghost 701² | CpuThreaded | 0.1719 | 0.1714..0.1723 | 0.1708 | 0.994 **faster** | 12560 | 0 |
| norm₁ₕ ghost 701² | CpuThreaded | 0.2929 | 0.2917..0.3047 | 0.2924 | 0.998 | 14336 | 1776 |
| polygon_spaces 400x360 | CpuThreaded | 45.06 | 44.09..45.62 | 44.64 | 0.991 | 438147280 | 431998992 |
| normₕ polygon 400x360 | CpuThreaded | 0.6580 | 0.6535..0.6943 | 0.6600 | 1.003 | 11749104 | 11749168 |
| norminf polygon 400x360 | CpuThreaded | 0.0491 (short) | 0.0480..0.0524 | 0.0484 | 0.986 | 0 | 0 |
| snorm₁ₕ polygon 400x360 | CpuThreaded | 1.006 | 0.9996..1.024 | 1.009 | 1.004 | 11747392 | 11747392 |
| norm₁ₕ polygon 400x360 | CpuThreaded | 1.134 | 1.127..1.147 | 1.131 | 0.997 | 11749104 | 11749168 |
| gridspace(Ωₕ; ghosts = :boundary) 701² | CpuPolyester | 9.319 | 9.064..9.586 | 9.332 | 1.001 | 88991728 | 85452784 |
| normₕ ghost 701² | CpuPolyester | 0.3097 | 0.3085..0.3225 | 0.0376 | 0.121 **faster** | 0 | 0 |
| norminf ghost 701² | CpuPolyester | 0.0341 (short) | 0.0333..0.0349 | 0.0349 | 1.024 | 0 | 0 |
| snorm₁ₕ ghost 701² | CpuPolyester | 0.1719 | 0.1716..0.1744 | 0.1705 | 0.992 **faster** | 12560 | 0 |
| norm₁ₕ ghost 701² | CpuPolyester | 0.2137 | 0.2135..0.2144 | 0.2125 | 0.995 **faster** | 12560 | 0 |
| polygon_spaces 400x360 | CpuPolyester | 46.23 | 44.93..46.57 | 46.47 | 1.005 | 430774480 | 430688272 |
| normₕ polygon 400x360 | CpuPolyester | 0.6445 | 0.6409..0.6457 | 0.6433 | 0.998 | 11747392 | 11747392 |
| norminf polygon 400x360 | CpuPolyester | 0.0494 (short) | 0.0480..0.0512 | 0.0483 | 0.976 | 0 | 0 |
| snorm₁ₕ polygon 400x360 | CpuPolyester | 1.004 | 0.9984..1.032 | 1.008 | 1.005 | 11747392 | 11747392 |
| norm₁ₕ polygon 400x360 | CpuPolyester | 1.155 | 1.151..1.158 | 1.159 | 1.004 **slower** | 11747392 | 11747392 |
| gridspace(Ωₕ; ghosts = :boundary) 701² | CpuThreadTeams | 9.550 | 9.454..9.896 | 9.715 | 1.017 | 84568048 | 87418864 |
| normₕ ghost 701² | CpuThreadTeams | 0.3154 | 0.3083..0.3217 | 0.0381 | 0.121 **faster** | 0 | 0 |
| norminf ghost 701² | CpuThreadTeams | 0.0349 (short) | 0.0334..0.0359 | 0.0345 | 0.988 | 0 | 0 |
| snorm₁ₕ ghost 701² | CpuThreadTeams | 0.1719 | 0.1714..0.1740 | 0.1706 | 0.993 **faster** | 12560 | 0 |
| norm₁ₕ ghost 701² | CpuThreadTeams | 0.2148 | 0.2147..0.2154 | 0.2140 | 0.996 **faster** | 12560 | 0 |
| polygon_spaces 400x360 | CpuThreadTeams | 46.08 | 45.68..46.83 | 45.73 | 0.992 | 430725328 | 430688272 |
| normₕ polygon 400x360 | CpuThreadTeams | 0.6613 | 0.6570..0.6926 | 0.6917 | 1.046 | 11747392 | 11747392 |
| norminf polygon 400x360 | CpuThreadTeams | 0.0495 (short) | 0.0481..0.0502 | 0.0499 | 1.007 | 0 | 0 |
| snorm₁ₕ polygon 400x360 | CpuThreadTeams | 1.005 | 0.9979..1.030 | 1.010 | 1.005 | 11747392 | 11747392 |
| norm₁ₕ polygon 400x360 | CpuThreadTeams | 1.149 | 1.143..1.333 | 1.144 | 0.996 | 11747392 | 11747392 |

**G7.** `kronecker_operator` build time (#1060).

| case | policy | base ms | base spread | tip ms | ratio | B base | B tip |
|---|---|---:|---|---:|---:|---:|---:|
| kronecker_operator 2D build | CpuSerial | 0.0821 | 0.0782..0.0915 | 0.0798 | 0.971 | 575872 | 575872 |
| kronecker_operator vector 2D build | CpuSerial | 0.1244 | 0.1154..0.1270 | 0.1274 | 1.024 **slower** | 903920 | 903920 |
| kronecker_operator 3D build | CpuSerial | 0.0206 (short) | 0.0204..0.0221 | 0.0209 | 1.012 | 119472 | 119472 |
| kronecker_operator vector 3D build | CpuSerial | 0.0919 | 0.0898..0.0961 | 0.0948 | 1.032 | 307008 | 307008 |
| kronecker_operator 2D build | CpuThreaded | 0.0809 | 0.0778..0.0835 | 0.0800 | 0.989 | 577792 | 577792 |
| kronecker_operator vector 2D build | CpuThreaded | 0.1271 | 0.1235..0.1283 | 0.1261 | 0.992 | 906288 | 906288 |
| kronecker_operator 3D build | CpuThreaded | 0.0214 (short) | 0.0213..0.0225 | 0.0214 | 1.003 | 123024 | 123024 |
| kronecker_operator vector 3D build | CpuThreaded | 0.0961 | 0.0909..0.0989 | 0.1000 | 1.040 **slower** | 313920 | 313920 |
| kronecker_operator 2D build | CpuPolyester | 0.0693 | 0.0634..0.0865 | 0.0751 | 1.085 | 577792 | 577792 |
| kronecker_operator vector 2D build | CpuPolyester | 0.1237 | 0.1187..0.1295 | 0.1259 | 1.018 | 906288 | 906288 |
| kronecker_operator 3D build | CpuPolyester | 0.0212 (short) | 0.0208..0.0217 | 0.0212 | 1.001 | 123024 | 123024 |
| kronecker_operator vector 3D build | CpuPolyester | 0.0957 | 0.0941..0.0998 | 0.0979 | 1.023 | 313920 | 313920 |
| kronecker_operator 2D build | CpuThreadTeams | 0.0641 | 0.0627..0.0651 | 0.0652 | 1.017 **slower** | 577792 | 577792 |
| kronecker_operator vector 2D build | CpuThreadTeams | 0.1262 | 0.1222..0.1303 | 0.1270 | 1.006 | 906288 | 906288 |
| kronecker_operator 3D build | CpuThreadTeams | 0.0243 (short) | 0.0236..0.0259 | 0.0223 | 0.919 **faster** | 123024 | 123024 |
| kronecker_operator vector 3D build | CpuThreadTeams | 0.1010 | 0.0994..0.1072 | 0.0948 | 0.939 **faster** | 313920 | 313920 |

The table has 184 rows. 59 are outside the base spread: 31 faster and 28 slower, 6 of the
slower ones short.

**Faster.** The ghost `normₕ` takes 0.054 ms where it took 0.31 (`CpuSerial` and
`CpuThreaded`, ratio 0.17) and 0.038 under `CpuPolyester` and `CpuThreadTeams` (ratio 0.12),
because it is the plain dot now. Under `CpuThreaded` it allocates 1776 B per call, which
the plan expected for the partials buffer. Ghost `snorm₁ₕ` and `norm₁ₕ` went from 12560 B per
call to none under every policy, and `CpuThreaded` `norm₁ₕ` from 14336 to 1776. The
matrix-free product of the ghost form takes 0.77 of the base time under `CpuThreaded`.
Under `CpuThreadTeams` it takes 0.72. A masked `innerₕ` over a two-marker
union of two thin faces is 0.66 times the base under `CpuSerial`, a 3 to 5 µs row.

**Slower, Dirichlet rows.** Every warm `assemble!` with a label is slower: 11 of the 32 rows
in the G3 table are outside the spread, and nearly all the others are above 1. The cost sits in the
Dirichlet sweep. With no label the 2D `CpuSerial` row is 0.7186 against 0.7302 ms (1.016, inside
the spread), with one label 1.164 against 1.247 (1.071), so the sweep itself goes from 0.445 to
0.517 ms. It is a constant 0.06 to 0.10 ms in 2D and 0.013 to 0.017 ms in 3D under every policy, and
the one-label and two-label rows move alike. A second set of runs, of the commits between the
two trees, places the step (medians of three launches, milliseconds):

| row | policy | base | c19b8280 | f846b4c2 | ff681626 | 19e50499 | 665d2a84 | b29779cc | tip |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 2D assemble! no label | CpuSerial | 0.7263 | 0.7258 | 0.7216 | 0.7204 | 0.727 | 0.7249 | 0.7337 | 0.7279 |
| 2D assemble! one label | CpuSerial | 1.154 | 1.168 | 1.229 | 1.232 | 1.262 | 1.329 | 1.239 | 1.235 |
| 2D assemble! two labels | CpuSerial | 1.163 | 1.174 | 1.227 | 1.235 | 1.252 | 1.333 | 1.272 | 1.231 |
| 2D dirichlet_bc!(A, W, :l) | CpuSerial | 0.4373 | 0.4386 | 0.5007 | 0.4956 | 0.5283 | 0.6014 | 0.5057 | 0.4988 |
| ghost 301² assemble! two labels | CpuSerial | 1.288 | 1.291 | 1.378 | 1.387 | 1.368 | 1.477 | 1.36 | 1.364 |
| elasticity 3D 33³ mul! | CpuSerial | 105.3 | 105.5 | 104.9 | 104.9 | 105.1 | 105.5 | 105.5 | 105.2 |
| polygon 200x180 mul! | CpuSerial | 0.3725 | 0.3837 | 0.3793 | 0.3799 | 0.3849 | 0.3743 | 0.3784 | 0.3779 |
| 2D assemble! no label | CpuPolyester | 0.3467 | 0.3475 | 0.3074 | 0.35 | 0.3481 | 0.3101 | 0.3498 | 0.3508 |
| 2D assemble! one label | CpuPolyester | 0.7974 | 0.7989 | 0.8805 | 0.8657 | 0.8591 | 0.9262 | 0.8622 | 0.8636 |
| 2D assemble! two labels | CpuPolyester | 0.7981 | 0.7999 | 0.8212 | 0.9038 | 0.8609 | 0.9285 | 0.863 | 0.896 |
| 2D dirichlet_bc!(A, W, :l) | CpuPolyester | 0.4378 | 0.444 | 0.5347 | 0.5349 | 0.4962 | 0.6016 | 0.5324 | 0.5051 |
| ghost 301² assemble! two labels | CpuPolyester | 0.9627 | 0.8701 | 0.9446 | 0.9398 | 0.9414 | 1.06 | 0.9458 | 1.017 |
| elasticity 3D 33³ mul! | CpuPolyester | 32.56 | 32.53 | 32.6 | 32.55 | 32.62 | 32.92 | 34.3 | 32.89 |
| polygon 200x180 mul! | CpuPolyester | 0.1565 | 0.1563 | 0.1556 | 0.1558 | 0.1558 | 0.1563 | 0.1562 | 0.1558 |
| reaction! 1001² one label | CpuThreaded | 3.04 | 3.04 | 2.885 | 3.036 | 3.041 | 3.046 | 3.044 | 3.044 |
| reaction! 1001² two labels | CpuThreaded | 4.801 | 4.808 | 4.797 | 4.771 | 4.771 | 4.756 | 4.777 | 4.755 |

`c19b8280` is the commit before S3.2 and `f846b4c2` is S3.2. `dirichlet_bc!(A, W, :l)`
alone goes from 0.4386 to 0.5007 ms there (14%), the warm 2D one-label `assemble!` from 1.168
to 1.229, and the ghost two-label `assemble!` from 1.291 to 1.378; nothing later moves them
again, except that `665d2a84` reads higher and `b29779cc` returns to the level of `f846b4c2`. S3.2 makes
`_dirichlet_bc_indices!` forward to `_dirichlet_bc_rows!` with a one-entry tuple. The sweep
loop is unchanged; the tuple's offset, length and active flag were literals inside the old
method and are values passed to the new one. That is a reading, not a measurement. By the
plan's rule this slowdown reopens S3.2.

**Slower, matrix-free products.** The first run had the 3D elasticity `CpuSerial` product
at 1.044, but its six tip launches split into 105 and 112 ms and the base launches ran from
101.9 to 106.4. The second run gave 105.3 (base) and 105.2 (tip) at every commit, so that
row is noise. Under `CpuPolyester` the same product is 32.56 ms on the base and 32.92 on the
tip (1.011) in all six launches, with spreads under 0.1 ms. The second run puts the step at
`665d2a84`, the first commit of the fold (S6.2): 32.55 before it, 32.92 after it, and 32.89 on
the tip. `b29779cc` read 34.3 with a 32.95 to 36.99 spread, which I do not trust. S6.2 owns
this 1.1%. The 2D polygon product under `CpuSerial` is 0.3713 against 0.3793 ms (1.021, base
spread 0.0064); the second run read 0.3725 for the base and 0.374 to 0.385 for every later
commit with no step at any plan commit (`c19b8280`, which changes only the dot family, already
reads 0.3837), so I attribute no plan item to it.

**Slower, masked dots over the whole grid.** A union of `:boundary` and `:interior` covers
every node, which the thin faces of the G5 table do not. `CpuSerial` takes 0.903 ms for
`innerₕ` over it on the base and 0.914 on the tip (1.2%, outside a spread of 0.04 ms), and
`reaction!` over it 8.36 and 8.49 (inside). `CpuThreaded` and `CpuPolyester` are unchanged
(0.270 and 0.240 ms). Between commits (medians of three launches, `CpuSerial`):

| row | policy | base | f846b4c2 | 4d82de0b | 4951d9b5 | 5afa809f | ff681626 | tip |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| innerₕ 1001² (:boundary, :interior) | CpuSerial | 0.903 | 0.9044 | 0.9117 | 0.925 | 0.914 | 0.9204 | 0.9136 |
| inner₊ 1001² (1,2) (:boundary, :interior) | CpuSerial | 0.9034 | 0.901 | 0.9114 | 0.9147 | 0.9128 | 0.9184 | 0.913 |
| inner₊ 1001² (1,) (:l, :interior) | CpuSerial | 0.9007 | 0.9009 | 0.9082 | 0.9099 | 0.9141 | 0.9114 | 0.9116 |
| reaction! 1001² (:boundary, :interior) | CpuSerial | 8.359 | 8.325 | 8.463 | 8.268 | 8.438 | 8.374 | 8.49 |

`f846b4c2` is before S1.2, `4d82de0b` is S1.2, `4951d9b5` is S1.3 and `5afa809f` is S1.4. The
serial dot gains 0.8% at S1.2 and a further 1.5% at S1.3, and S1.4 gives 1.2% of that back.
The net 1.2% is within what these rows show between launches of one tree (0.87 to 0.91 on the
base), so I list it and leave it with S1.2 and S1.3.

**Other slower rows.** `sd(du, u, p, t)` under `CpuPolyester` reads 0.4900 on the base and
0.5056 to 0.5261 on five of six tip launches (1.034); the same call without `p`, and the call
under the other three policies, are level. The polygon `mul!` under `CpuThreaded` (0.2507 to
0.2521), the polygon `assemble!` under `CpuThreadTeams` (0.7806 to 0.7865) and `inner_Γ` under
`CpuThreadTeams` (0.7541 to 0.7589) miss the spread by under 1%, each beside a spread under
1%. The `kronecker_operator` build of a vector form (0.09 to 0.13 ms) reads 1.8 to 4.0%
slower in five of eight cases, two outside the spread (2D `CpuSerial` 1.024, 3D `CpuThreaded`
1.040); the scalar builds range from 0.97 to 1.09 with one outside (2D `CpuThreadTeams`,
1.017), and the 3D builds under `CpuThreadTeams` are faster. `reaction!` with one label
under `CpuThreaded` read 1.055 in the first run (base launches 2.81 to 3.03 ms), and 3.04 ms
on the base and on every commit in the second, so it is noise. The elasticity `assemble!`
rows under `CpuSerial` and `CpuThreadTeams` and the `assemble_parallel!` row under
`CpuPolyester` are 0.5 to 0.6% slower. The remaining slower rows are under 1% or short. I did
not bisect these.

**Bytes.** Warm calls allocate the same on both trees except where stated above. The other
differences are 16 to 832 B of `CpuThreaded` task cost (the 3D elasticity `assemble!` is
88416 B on the base and 87584 on the tip, a masked dot 1728 and 1744) and 64 B on the
polygon norms under `CpuThreaded`. `dirichlet_bc!` with `dm(t)` and `dm(t, p)` and the
semidiscretisation's `dirichlet_bc!(u, sd, t[, p])` allocate 0 B on both. Construction:
`gridspace(Ωₕ; ghosts = :boundary)` at 701² is 9.2 to 9.7 ms and 84.6 MB on both; `polygon_spaces` at 400 x 360 is 44.6 against 49.7 ms (inside a
spread of 44.1 to 54.9) and 431.9 MB against 431.9 MB. The polygon element's norms still
allocate 11747392 B per call at that size, on both trees.

## What was left as it is

- **The 1D diagonal segment (#1058).** S5.2 is abandoned on the user's ruling to keep it.
  `docs/notes/diagonal-segment-v4.4.0.md` has the figures: it cuts the recorded positions by 70
  to 80% and the whole cache by 44 to 50%, and `CpuSerial` is as fast as the flat segment.
- **`MarkedIndices{N}` (#1072 step 4).** Dismissed: the two mask types are named on 87 lines
  and sit in the Dirichlet, reaction and rank-one loops.
- **The linear and matrix-free forks (#1059).** Each is the one fork of its path. `α` stays in
  the linear sweeps, which read it, and `_coerce_serial_to_threaded` stays where it is until
  #1071 decides its layer.
- **The ghost Dirichlet loops (#1041).** They stay one sweep per label: they read stored masks and
  build none. Their warm two-label `assemble!` allocates 96 B on both trees and sits 6 to 10%
  above the base for the reason given above.
- **The serial `_kron_fused!` (#1061).** Not folded into `_kron_line_band!(…, 1, 1)`; the
  issue does not ask for it.
- **The polygon norm element (#1069).** S2.1 made `_physical_element` one concrete type, and
  the allocation per call did not change (11747392 B at 400 x 360 on both trees).
- **Construction of the ghost and polygon spaces (#1069).** Time and bytes as in the Bytes
  paragraph; the plan changed neither.
- **Method instances.** 24 under the first-`assemble` bound, after S5.7's 23 and the fold's.

## Verdict

972 of 975 bitwise items are identical. 12 ghost `normₕ` values moved by at most 6.4e-15 as
planned, and the three other items, the 2D composite ghost `norm₁ₕ` under each policy, moved
by one unit in the last place (S2.2). The count of the first `assemble` went from 2706 to
2776 and nothing else changed. Every Enzyme cell matches its recorded status. In the timings,
28 of 184 rows are slower by the rule. 11 are Dirichlet rows, 4 to 13% slower, caused by S3.2 (`f846b4c2`) and reopening
it. The CpuPolyester elasticity product is 1.1% slower from the first S6.2 commit, a masked
serial dot over the whole grid 1.2% slower from S1.2 and S1.3, and the rest are small
or unattributed as listed. The ghost norms are faster and now thread.
