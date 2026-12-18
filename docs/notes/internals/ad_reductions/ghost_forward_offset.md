# Forward-mode segfault on a ghost space, Enzyme 0.13.222 and 0.13.223

Reduction of Weekly C2 (2026-12-15). The reproducer is `ghost_forward_offset.jl`, next to
this note. It needs Bramble and Enzyme and nothing else from the repository.

Reproduces: signal 11 on Julia 1.13.4, Enzyme 0.13.223, macOS arm64, 1 thread,
`--optimize=1`, `--check-bounds=auto`, `CpuSerial`, forward mode with runtime activity. The
same file gives a relative error of 3.5e-16 against ForwardDiff on Enzyme 0.13.221 and, on
0.13.223, with `MAXTO=4096`. Reverse mode passes on both.

Fixed in Enzyme 0.13.224: on Julia 1.13.5 the reproducer gives 3.5e-16 under `serial`
(1 thread) and `threaded` (2 threads), and the compat floor is 0.13.224.

## What crashes

`Enzyme.gradient` in forward mode through `assemble(A, l)` on a constrained ghost space, where
the loss `f` builds the load `l = form(C, v -> innerₕ(x -> p[1] * (1.0 + x[1]) + p[2], v))`
from a closure over the space `C` and the bilinear form `A`. The Julia trace runs from
`runtime_generic_fwd` through `assemble` into `_assemble_padded!`; in the Weekly job it ends
in `_padded` (`src/mesh/ghost_mesh.jl:234`) reading the ghost mesh. All three policies
crash. The `ghost_load` forward cell of `test/space/ad_coverage.jl`, the closure-layout test
of `test/ext/enzyme_threaded_ext.jl` and, under `CpuSerial`, the `ghost_composite` forward
cell (inside `_check_ghost_host` while the form is built) die the same way.

## The `maxtypeoffset` observation

`Enzyme.API.maxtypeoffset!(4096)` before the call gives the exact gradient on 0.13.223. That
puts the crash in the class of Enzyme.jl#4142 (type analysis stops at `maxtypeoffset`, 512
bytes by default, so a shadow built for a value past it holds NULL fields) and of the earlier
`1159_ghost_form_segfault.md`. This case differs from that one: the dynamic `form` call is
specialised on `f` since #1159, and the crash comes back on 0.13.223 only. The size of `f`
and the offset of `C` in it were not measured.

## What was tried

| Change | Result |
|---|---|
| Enzyme 0.13.221 | exact, 3.5e-16 |
| Enzyme 0.13.223 | signal 11 |
| Enzyme 0.13.223, `maxtypeoffset!(4096)` | exact, 3.5e-16 |
| Enzyme 0.13.224 | exact, 3.5e-16 |
| `Rₕ` specialised on `f` | crash moves into `_padded`, reached from `Rₕ!` and `project!` |

Specialising `Rₕ` removed the dynamic call the trace first showed and left the same read of
the ghost mesh in static code, so no source change in Bramble was kept.

## In the test suite

`test/space/ad_coverage.jl` marks `ghost_load` forward (three policies) and `ghost_composite`
forward (`CpuSerial`) as `:aborts` with "Segmentation fault" when the Enzyme in the
environment is newer than 0.13.221, and each runs in a child of its own so the cells after it
report. The closure-layout test in `test/ext/enzyme_threaded_ext.jl` is `broken` on the same
condition. Both go back to passing tests on a release that fixes it, and an Unexpected Pass
says so.
