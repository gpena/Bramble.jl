# #1376: Enzyme reverse mode fails on `yield()` on Julia 1.14

Reduction of gpena/Bramble.jl#1376, the case the pin "Enzyme on Julia 1.14 (#1376)" in
`test/ext/enzyme_upstream_pins.jl` runs: the reverse gradient of a threaded matrix-free
`mul!` under `Parallel()`, at 2 threads. On 1.14 it stops with an LLVM verifier error, not
a signal. The Bramble-free reproducer is `1376_yield_dbg.jl`, next to this note.

Measured 2026-12-18 on Julia 1.14.0-beta2 and 1.13.5, Enzyme 0.13.225, macOS arm64, at
b858d9d5 (`main`).

## Error

```
LLVM error: inlinable function call in a function with debug info must have a !dbg location
  %45 = call i64 @julia_threadid_1()
inlinable function call in a function with debug info must have a !dbg location
  %9 = call i64 @julia_threadid_0(ptr addrspace(10) %"waiter::Task")
```

The `threadid` calls come from the task scheduler that `yield` and `wait` reach, not from
Bramble or user code. This is EnzymeAD/Enzyme.jl#3834: Julia's LLVM drops the `!dbg`
location on `threadid` and `nthreads` calls. JuliaLang/julia#65588 fixes it on
`release-1.14`, after beta2; EnzymeAD/Enzyme.jl#4308 tracks it. On 1.14.0-beta2.148
(`1.14-nightly`) the reproducer returns 2.0 for both `yield` and `wait`.

## Reduction

| Case | 1.13.5 | 1.14.0-beta2 |
|---|---|---|
| Bramble pin, threaded matrix-free reverse | passes | the error above |
| `Threads.@spawn` then `wait` | — | the error above |
| `schedule` a finished task, then `wait` | 2.0 | the error above |
| `yield()` alone | 2.0 | the error above |

The last two fail at 1 thread too. On 1.14 a bare `Threads.@threads` loop fails earlier with
`AssertionError: Could not determine the type of the Threads.@threads loop body`; not
reduced further.

## What it costs Bramble

On 1.14 with Enzyme 0.13.225, `ext/enzyme_forward_assembly.jl` passes all of its
`CpuSerial` cases and fails the `CpuThreaded` and `CpuPolyester` ones;
`ext/enzyme_threaded_ext.jl` gives 144 pass, 175 fail, 26 errors, with this error 130
times in its log. Separately, the level-set forward case stops with
`No create nofree of empty function (julia.object_write_barrier)` in `_growend!`, which does
not involve threads.
