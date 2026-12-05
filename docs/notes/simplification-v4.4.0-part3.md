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
