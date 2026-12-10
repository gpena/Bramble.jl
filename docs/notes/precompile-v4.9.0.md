# Precompile and first calls of ILU(0) by rows and IC(0), v4.9.0 (S4.3, #1462, #1463)

Measures what S4.3 added to `_pc_solver_session` (`src/precompile/solver_sessions.jl`): the
core and CSR-extension precompile times, and the first calls of `ilu_preconditioner`,
`ic_preconditioner` and their `ldiv!`.

Two sides: main at `5e210020` ("before") and the branch `v4-9-0-ilu-ic` at `3016ba5d` plus the
S4.3 edit to `src/precompile/solver_sessions.jl` ("after"), the branch head when the run was
made. The edit was committed afterwards as `bc3b7f47`.

Summary:

- The session adds no measurable build time: the core precompile is 65.8 s before and 67.0 s
  after (+1.2 s, inside the 2.3 s spread of the runs), the CSR extension 76.1 s on both sides.
- The first call of `ilu_preconditioner` on a one-based CSR matrix drops from 40.0 ms to
  2.1 ms. The first calls on CSC are unchanged.
- The first `ic_preconditioner(A)` takes 11.6 ms after (8.7 to 12.4 ms).
- The first call under `CpuPolyester` still takes 209 ms and its `ldiv!` 163 ms: the
  threading extension's band sweep compiles there, and no workload was added to it.

## What changed

`_pc_solver_session` already factored and applied ILU(0) on its small 1D system. S4.3 adds one
call per new method on the same matrix: the row engine (`_ilu0_rows` under `CpuSerial`,
`ilu0!`, `\` and both `ldiv!`) and IC(0) (`ic_preconditioner` of the symmetrized matrix and
of its `Symmetric` wrapper, `ic0!` on the matrix and on a `Symmetric` wrapper, `\`, both `ldiv!`, and the form method of
`ic_preconditioner` with and without `dirichlet`).

Under `CpuPolyester` and `CpuThreadTeams` a wide level of the row engine runs through the
threading extensions' band sweep, so those specialisations compile on the first threaded
call. No workload was added to those extensions, which #1462 and #1463 do not ask for; the
first call under `CpuPolyester` is recorded below instead.

On main, `ic_preconditioner` and the `policy` keyword do not exist, so those rows have no
before figure.

## Method

```bash
BRAMBLE_JULIA_TIMING=1 BRAMBLE_SLOT_MINUTES=60 .claude/scripts/gate_run.sh cmd s43-firstcall \
  julia --startup-file=no /tmp/s43/firstcall.jl ~/bramble-scratch/v490-base \
  ~/worktrees/Bramble/v4-9-0-ilu-ic 3 4
```

Run on the macbook (Apple M2) in a terminal tab, 4 threads, 3 runs per tree, on AC power. The
1-minute load average at the start was 1.98 and `julia_slot.sh` reported the run clean. Every
launch used a fresh depot stacked over `~/.julia`.

## Precompile

| figure | before | after | difference |
|---|---|---|---|
| core precompile, s, median of 3 | 65.78 | 66.96 | +1.18 |
| `BrambleSparseMatricesCSRExt` precompile, s, median of 3 | 76.14 | 76.11 | -0.03 |

Spread of the runs (min to max): core 64.83 to 66.24 before and 64.75 to 67.01 after; CSR
extension 74.42 to 76.21 before and 75.41 to 76.32 after.

## First calls

| case | before median (ms) | after median (ms) | reduction (ms) | spread before / after (ms) |
|---|---|---|---|---|
| `ilu_preconditioner(A)` | 5.00 | 4.99 | 0.01 | 4.86 to 5.84 / 4.98 to 5.02 |
| `ilu_preconditioner(A_csr)`, one-based CSR | 39.98 | 2.10 | 37.88 | 39.47 to 41.21 / 2.04 to 2.16 |
| `ldiv!(y, P, x)`, ILU(0) | 1.13 | 1.05 | 0.08 | 1.02 to 1.15 / 1.04 to 1.18 |
| `ldiv!(y, P, x)`, ILU(0), one-based CSR | 1.12 | 1.00 | 0.12 | 1.07 to 1.17 / 0.96 to 1.04 |
| `ilu_preconditioner(A; policy = CpuPolyester())` | n/a | 209.19 | n/a | n/a / 207.01 to 229.19 |
| `ldiv!(y, P, x)`, ILU(0) under `CpuPolyester` | n/a | 163.22 | n/a | n/a / 161.35 to 179.61 |
| `ic_preconditioner(A)` | n/a | 11.63 | n/a | n/a / 8.67 to 12.44 |
| `ldiv!(y, C, x)`, IC(0) | n/a | 1.08 | n/a | n/a / 1.06 to 1.12 |

## Verdict

The session costs no build time beyond the spread of the runs and saves 38 ms on the first
one-based CSR `ilu_preconditioner` call, so there is no net increase to report. The IC(0) first
call is 11.6 ms with no before figure, because main has no `ic_preconditioner`. The 209 ms and
163 ms of the first `CpuPolyester` calls are left, as no workload was added to the threading
extensions.
