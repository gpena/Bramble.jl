# #1434: forward-mode crash through a dynamically called ghost semidiscretisation

Reduction of gpena/Bramble.jl#1434. The standalone reproducer is
`1434_ghost_residual_forward.jl`, next to this note. It is pinned in
`test/ext/enzyme_upstream_pins.jl`, with a control that runs the same script after
`Enzyme.API.maxtypeoffset!(4096)`.

Reproduces: exit 139 (signal 11) on Julia 1.13.4, Enzyme 0.13.221, macOS arm64, 1 thread,
measured 2026-12-03 at 1654845e. Forward mode only was run on the crashing cases.

## Cause

This is EnzymeAD/Enzyme.jl#4142, the cause of #1159 and #1226 too, already reported
upstream. Enzyme's type analysis reads no further than `maxtypeoffset` into a value, 512
bytes by default. A `Semidiscretization` of a ghost space is 1640 bytes (`sizeof(sd)`), so
past byte 512, where the space and the constraints sit, the analysis has no type
information. When the call `sd(du, u, p, t)` is dynamic, Enzyme reaches it through
`runtime_generic_fwd`, and the shadow it builds for `sd` holds NULL there. The process dies
reading it.

The call is dynamic when a captured variable is boxed. In the guard that found the crash
(`.claude/plans/v4.3.2-bugs-probes/ad_guard.jl ghost`) the loop assigns `n` and `B` in two
branches, so the closure captures `Core.Box`es and `B * p` has no inferred type. In the
reproducer `n` is reassigned after the closure captures it. Built in a function that returns
the closure with no reassignment, the same call is inferred, Enzyme differentiates it
statically, and the gradient is exact.

With `Enzyme.API.maxtypeoffset!(4096)` the same dynamic call gives the exact gradient.

## The crash

The Bramble frames of the backtrace (from `ad_guard.jl ghost`, `CpuSerial`, forward):

```text
_lift_affine!            src/space/ghost_gridspace.jl:260   copyto!(g, td.g0)
_ghost_affine!           src/problems/ghost_semidiscrete.jl:200 [inlined]
_ghost_affine!           src/problems/ghost_semidiscrete.jl:193 [inlined]
_assemble_source!        src/problems/ghost_semidiscrete.jl:190 [inlined]
Semidiscretization       src/problems/semidiscrete.jl:514 [inlined]
runtime_generic_fwd      Enzyme/src/rules/jitrules.jl:377
```

The reproducer's backtrace has the same frames. The process dies in the residual's source
assembly, at the first read through the shadow of the space.

## What the cuts kept

Each cut ran in its own process, one change at a time, one thread. Relative errors are
against ForwardDiff.

| Cut | Result |
|---|---|
| the issue's snippet as a top-level script, `CpuSerial` and `CpuPolyester` (`fwd_1434.jl`) | exact, 1.7e-16 |
| closure built in a function, `sd`, `B` and `n` captured with concrete types, forward and reverse, both policies (`typed_1434.jl`) | exact, 1.7e-16 forward, 3.0e-16 reverse |
| the guard's loop with a branch that gives `n` and `B` two types, `CpuSerial` | **signal 11** |
| the same guard with `maxtypeoffset!(4096)`, both policies | exact, 1.8e-16 |
| a loop with no branch, `n` and `B` assigned once | exact, 1.7e-16 |
| the reproducer: a function that reassigns `n` and `B` after the capture | **signal 11** |
| the reproducer with `maxtypeoffset!(4096)` | exact, 1.8e-16 |
| only `n` reassigned after the capture | **signal 11** |
| only `B` reassigned after the capture | **signal 11** |

One boxed capture is enough, so the reproducer reassigns `n` only.

## What a user does today

Keep the call to the semidiscretisation inferred: build the closure in a function and do not
reassign what it captures. Or raise the limit before differentiating,
`Enzyme.API.maxtypeoffset!(4096)`, a process-wide setting.
Bramble does neither for the user: the fields of `Semidiscretization` cannot be reordered to
put the space inside 512 bytes (the forms it holds are larger than that, and #1159 measured
672 bytes for one), and calling `maxtypeoffset!` from the Enzyme extension would change a
process-wide Enzyme setting behind the user's back.
