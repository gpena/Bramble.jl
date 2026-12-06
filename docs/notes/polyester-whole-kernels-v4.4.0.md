# Whole kernels through the erased payload, and interrupts (#1066)

Subplan S1.1 of `.claude/plans/v4-4-0-part4.md`. The question: can a kernel that crosses
`@batch` whole (a user closure over an array) go through the erased payload that split
kernels already use, at 0 B, so the typed slot table can go? And which single interrupt
policy should every `@batch` loop in `ext/BramblePolyesterExt.jl` follow? This note
reports. The user rules.

Measured on the imac, Julia 1.13.4, on `c0e5d7c3` (the base) and on a prototype built on
it. The prototype is `.claude/plans/v4-4-0-part4-probes/s11-whole-kernels.patch`. The probe
scripts sit beside it in `s11/`. Line numbers below are the base's.

## Summary

- Every captured kind in the table reaches the tasks at 0 B and gives `CpuSerial`'s
  result through the erased payload, once the encoder works from declared field types and
  `@_task` specialises on its arguments. No kind needs a slot.
- The bytes of the two-line merge came from the encoder, not from the `Ref` copy at the
  top of each task (`:547`), and not from `_dec` rebuilding values as such.
- The 128 B and 160 B of a capture-free kernel handed straight to `_sweep_for!` and
  `_sweep_scatter_for!` do not come from Polyester's box. They come from a dynamic call
  inside the task, because Julia does not specialise `_whole_part!` on a `Function`
  argument it only passes on.
- Four new closures over an array, one each through `Rₕ!`, composite `Rₕ!`, masked `Rₕ!`
  and `avgₕ!`, infer 269 extension and 370 Polyester instances between them on the base,
  and 111 and 0 on the prototype.
- The Enzyme rules under `CpuPolyester` hand their task kernels through `_handed` at eight
  call sites, so deleting the slots alone breaks AD. Rerouted to a primal call that passes
  the kernel whole, they pass the S1 AD guard and both Enzyme test files.
- Warm timings do not move, prototype over base 0.95 to 1.007, bar one row: masked `Rₕ!`
  at 1025² runs 5% slower (112.5 against 107.2 µs). The benchmark's cold first call of a
  new closure costs 1.7 to 5.4 ms more (9.5 to 13.3 against 7.8 to 8.6 ms). Once one
  closure of each kind has compiled, a new one costs the same to within 0.5 ms.
- No interrupt crashed or hung a process: 0 of 360 trials across three paths and three
  policies. The policies differ in what is left behind. Today an interrupt leaves
  Polyester's worker reserved for the rest of the session in 106 of 150 trials. It leaks a
  slot without retiring it in 15 of 20 balanced slot trials. When the kernel polls a
  safepoint, the guard swallows the interrupt and the call ends in an `ErrorException`
  after a serial rerun (20 of 20 guarded trials). Deferring the signal across the join
  (candidate (a)) gave a clean `InterruptException` and left nothing behind in all 150 of
  its trials. It costs lag: when the work sits in the worker and the host's band is short,
  the exception waits for the sweep to end, a median 0.86 to 1.06 s after the signal
  against 0.01 s today.

## 1. The capture table

A kernel capturing each kind, swept by `Rₕ!`, `avgₕ!` and composite `Rₕ!` on a seeded
non-uniform 65×33 mesh (`(false, false)`, seed 436) at 2 threads. A first run passed `(true,
true)`, a uniform mesh; on the non-uniform mesh all three trees gave the same bytes and the
same "same" column, row for row. "Same" compares all three results with `CpuSerial`'s, bit
for bit. Bytes are the minimum over five warm calls. The prototype is the final patch; the
two-line merge is the planning prototype (the routing lines `:556` and `:860` deleted,
nothing else), run again with this table's kinds.

| captured | same | base: `Rₕ!` / `avgₕ!` / composite, B | two-line merge, B | prototype, B |
|---|---|---|---|---|
| a `Vector` | yes | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 |
| a `String` | yes | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 |
| a `Symbol` | yes | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 |
| a `DataType` | yes | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 |
| a `UnionAll` (`Vector`) | yes | 0 / 0 / 0 | throws `TypeError` in `_dec` | 0 / 0 / 0 |
| a `Union` | yes | 0 / 0 / 0 | 1584 / 2320 / 2720 | 0 / 0 / 0 |
| a `Module` | yes | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 |
| a `Dict` | yes | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 |
| a `BigFloat` | yes | 0 / 0 / 0 | 976 / 1712 / 1600 | 0 / 0 / 0 |
| an isbits union field (`Union{Nothing, Int}`) | yes | 0 / 0 / 0 | 640 / 1376 / 880 | 0 / 0 / 0 |
| a `Core.Box` | yes | 102960 / 9849840 / 102992 | 163424 / 9910304 / 163456 | 68640 / 9815520 / 68672 |
| an immutable struct holding arrays | yes | 0 / 0 / 0 | 1072 / 1808 / 1760 | 0 / 0 / 0 |
| a tuple of arrays | yes | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 |
| an `Any`-typed field | yes | 0 / 0 / 0 | 704 / 1440 / 1008 | 0 / 0 / 0 |
| an abstractly typed field (`AbstractVector{Float64}`) | yes | 137280 / 11085360 / 137328 | 198800 / 11147584 / 199440 | 102960 / 11051040 / 103008 |
| a mutable callable struct | yes | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 |
| nothing (isbits) | yes | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 |

The isbits union is a callable struct with a `Union{Nothing, Int}` field. A closure that
captures such a variable stores it under its concrete type, so the planning table's
closure row tested an `Int`. The `Core.Box` and abstract-field kernels allocate per point
inside the user's own code, on every tree: each point boxes the value read through the box
or the abstract field. The prototype allocates a third less there, because `_Raw`'s
`setindex!` now converts before the store (`convert(T, x)::T`); before, an `Any` value
reached `unsafe_store!` and dispatched on its arguments.

The same kernels handed straight to the sweeps, at 2 threads, for 200 and for 20000
indices (`1:n`):

| sweep | kernel | base, B | two-line merge, B | prototype, B |
|---|---|---|---|---|
| `_sweep_for!` | `i -> 2.0i` (capture-free) | 128 | 384 | 0 |
| `_sweep_for!` | `i -> c[1] * i + 1` (a `Vector`) | 0 | 448 | 0 |
| `_sweep_scatter_for!` | `i -> (2.0i, i + 1.0)` | 160 | 6880 at 200, 1264128 at 20000 | 0 |
| `_sweep_scatter_for!` | `i -> (c[1] * i, c[2] + i)` | 0 | 6944 at 200, 1264192 at 20000 | 0 |
| `_sweep_for!`, per index | a `Vector{Int}`, `2:3:50`, `50:-1:1` | 0 | 0 | 0 |

### Where the 128 B and 160 B come from

`Profile.Allocs` at sample rate 1 on a warm call finds 4 allocations of 32 B for
`_sweep_for!`, two per task: a boxed `PtrArray` and a boxed `UnitRange`, allocated at
`_whole_part!` (`:683`). For `_sweep_scatter_for!` it finds a boxed tuple of two
`PtrArray`s (48 B) and a `UnitRange` (32 B) per task, at `_scatter_whole_part!` (`:801`).
A capture-free closure is isbits, so `_claim` hands it on itself instead of a
`_SlotRef`, and `_whole_part!(v, h, kind, b)` receives a `Function`. `@_task` declares its
arguments untyped and `_whole_part!` only passes `h` on (to `_take`), so Julia compiles it
for `h::Function`. The call to `_fill_slab!` is then dynamic and boxes its arguments. The
header's claim (`:81`, `:317`) holds for Polyester's box, which stays on the stack. The
bytes come one call further in. A capturing closure arrives as a `_SlotRef`, which is no
`Function`, so it is specialised on and allocates nothing.

The fix is to type every `@_task` argument on its own parameter (`a::T_a where T_a`), as
the prototype does. That fix is independent of the merge: it would remove the 128 B and
160 B on the base as well. But nothing in `src/` reaches these bytes. `Rₕ!` and `avgₕ!`
wrap their closures in `_RₕKernel` or `_AvgKernel`, and `backend_profile.jl:79` passes a
`_ProfileKernel`. All three are plain structs, not `Function`s, and the profile sweep
allocates 0 B on the base. So the typed `@_task` only helps user or test code that calls
the private sweeps with a bare function.

### Where the two-line merge's bytes come from

The profile of the two-line merge's `BigFloat`, struct-with-arrays, `Any`-field, `Union`
and isbits-union rows shows 18 to 52 allocations per `Rₕ!` call. Every encoded value is
among them: each `_Fields` and `_Obj`, the payload tuple (80 to 96 B), its `Ref` (96 to
112 B), the `Ptr` of `pointer_from_objref` (16 B), the `_Raw` and the index ranges. Values
that are isbits only end up on the heap when the code handling them is not inferred, so
the encode ran dynamically. Three causes:

- Recursion. `_enc_fields` is one generated method that calls itself through
  `_enc_field` for each nested immutable. `_RₕKernel` → closure → `Nest` (or `BigFloat`, or
  `Union`) puts it three deep with growing argument types. Inference then widens the
  recursion, and the payload's type is only known at run time. Two levels (the `Vector`
  row) stayed inferred, which is why 9 kinds passed.
- Value types instead of declared types. `_Fields{T, typeof(e)}` takes its field
  types from the values. A field declared `Any` reads as `Any`, so `_enc_field` dispatches
  at run time. A field declared `Union{Nothing, Int}` gives a different `E` per value.
- Types rebuilt with `new`. `UnionAll` and `Union` are immutable, so the encoder took
  them field by field and `_dec` tried `new(UnionAll, ...)`, which throws. For `Union` it
  built a fresh `Union` object. Neither type is ever stored inline
  (`Base.allocatedinline(UnionAll) == false`), so a field holding one already holds a
  reference, and the reference can cross as an address.

The `Ref` copy at the top of each task is not a source: the prototype keeps it unchanged
and allocates 0 B. Nor is `_dec`'s rebuild once it is inferred: the prototype rebuilds
`Nest`, `BigFloat` and the closure in every task, also at 0 B.

## 2. The prototype

On top of the two deleted lines:

1. An encoder by declared types. At generation time, `_enc_type(T)` maps a declared
   type to how it crosses. Isbits crosses as itself. A value held by reference crosses as
   its address (`_Obj{T}`, taken with `jl_value_ptr`, so no box): mutable types, types
   (`UnionAll`, `Union`, `DataType`), `Symbol`, `String`, `Module`, anything with
   `Base.allocatedinline(T) == false`, and any field whose declared type is not concrete
   (`Any`, an abstract type), whose storage is a reference already. A union of isbits
   types crosses inline as `_U{T}`. Any other immutable crosses field by field
   (`_Fields{T, E}`), with `E` built from `fieldtype(T, i)`. One generated function per
   argument type emits the whole nested encode as one flat expression, and one emits the
   decode, so inference meets no recursion. `_Raw` for a top-level dense array is
   unchanged.
2. `@_task` types its arguments. Each argument gets its own type parameter, in the
   task and in its `_threw` guard, so a `Function` kernel is specialised on. This takes the
   direct sweeps from 384 B (merge) or 128 B (base) to 0 B.
3. `_Raw`'s `setindex!` converts first. This only matters for kernels whose result is
   not inferred, the `Core.Box` and abstract-field rows.
4. The per-index sweeps go through the payload too. `_batch_for_each!` and
   `_batch_scatter_each!` cut `nthreads()` bands of positions in `idxs`
   (`_band_range(1:length(idxs), n, b)`, indexing from `firstindex(idxs)`, the shape
   `_team_for!` uses) and run them through `_erased_batch`. So any collection and any order
   splits, with no `_ascending`. The destination and `idxs` cross wrapped in `_Keep`,
   which encodes field by field and never as `_Raw`. A first attempt let a 1-based `_Raw`
   stand in for an offset view, and it wrote the wrong cells (`polyester_ext.jl:1579`
   failed twice).
5. The slot table goes, with every whole-kernel runner (§5).

The result is the table's last column: 0 B for every kind, `CpuSerial`'s result
everywhere, and per-index sweeps over a `Vector{Int}`, a stepped and a descending range at
0 B.

Tests on the prototype, 2 threads, `-O1`: `polyester_parity.jl`,
`zero_allocations_polyester.jl` and `ghost_polyester.jl` pass. `polyester_ext.jl` passes
1665 and errors in one testset, "slot exhaustion falls back" (`:1606`), which calls
`_slots_id`, now gone. The plan's S1.3 deletes that testset. The Enzyme rules need a
change of their own to run without the slots, and pass with it (§5).

No kind is left that needs a slot or Polyester's box. One case is untested: a field
declared as a union with a non-isbits member, holding an isbits value
(`Union{Float64, Vector{Float64}}` holding `1.0`), could be re-boxed when read.

## 3. Timings

Default `-O`, `BRAMBLE_JULIA_TIMING=1`, 4 threads, the whole slot pool, after
`check_power_load.sh` and `gate_preflight.sh --timing` passed (1-min load 2.3 on 10 cores,
no other Julia). Six launches alternating base and prototype, the order swapped on even
launches. Each figure is the median over the six launches of the benchmark's own figure
(the median over five array placements of the per-placement minimum), with the range over
launches.

`benchmark/polyester_closures.jl polyester`, every case:

| case | n | base | prototype | prototype / base |
|---|---|---|---|---|
| `Rₕ!` closure | 65 | 5.17 µs (5.13-5.21) | 5.02 µs (4.96-5.13) | 0.97 |
| | 1025 | 1.21 ms (1.20-1.22) | 1.18 ms (1.17-1.19) | 0.98 |
| `Rₕ!` masked closure | 65 | 0.875 µs (all six) | 0.833 µs (all six) | 0.95 |
| | 1025 | 107.2 µs (106.7-107.3) | 112.5 µs (111.7-113.4) | 1.05 |
| `Rₕ!` composite closure | 65 | 5.48 µs (5.42-5.50) | 5.31 µs (5.21-5.38) | 0.97 |
| | 1025 | 1.27 ms (1.27-1.28) | 1.24 ms (1.23-1.25) | 0.98 |
| `avgₕ!` closure | 65 | 165.5 µs (163.8-166.5) | 166.0 µs (163.3-167.8) | 1.00 |
| | 1025 | 41.5 ms (41.1-42.1) | 41.4 ms (40.7-41.9) | 1.00 |
| `avgₕ!` masked closure | 65 | 14.96 µs (14.92-15.13) | 15.02 µs (14.92-15.08) | 1.00 |
| | 1025 | 788.8 µs (788.1-791.1) | 794.1 µs (790.6-796.0) | 1.01 |
| `avgₕ!` composite closure | 65 | 175.8 µs (172.7-178.3) | 174.7 µs (170.4-176.8) | 0.99 |
| | 1025 | 44.1 ms (44.0-44.8) | 44.2 ms (43.4-44.5) | 1.00 |
| contention, 80 calls | 65 | 13.7 ms (13.6-13.9) | 13.6 ms (13.4-13.7) | 1.00 |
| | 257 | 214.9 ms (214.5-217.8) | 214.7 ms (210.9-216.5) | 1.00 |

The clock ticks in steps of 41.7 ns, so the sub-microsecond row moves in whole ticks.

The ranges of masked `Rₕ!` at 1025² do not overlap, and the planning prototype gave 1.08 on
the same row, so this row is real. The unmasked `Rₕ!` rows take the same path and got
faster, so the difference is probably in how the task reads the `_MaskedKernel`'s word
vectors. This note did not find the cause.

The comment at `:650-652` gives 5% for a guard per index against a loop capturing the
whole kernel. The prototype has no guard per index: a whole kernel now runs one guarded
band per task, as a split kernel does, and the `avgₕ!` closure rows above are that
comparison (1.00 at both sizes).

`--first-call`, one child per case per launch (`FC_RUNS=1`; the child runs at `-O1`, as
the benchmark has it), six children per case and tree, ms:

| case | base | prototype |
|---|---|---|
| `Rₕ!` closure | 7.8 (7.5-8.2) | 9.5 (9.2-10.7) |
| `Rₕ!` masked closure | 8.3 (8.1-8.4) | 11.5 (10.7-12.8) |
| `Rₕ!` composite closure | 8.0 (7.9-8.1) | 10.4 (10.0-11.6) |
| `avgₕ!` closure | 8.5 (8.3-8.5) | 13.3 (11.5-14.2) |
| `avgₕ!` masked closure | 7.9 (7.6-8.0) | 13.3 (12.7-15.7) |
| `avgₕ!` composite closure | 8.6 (8.1-8.9) | 11.9 (11.6-13.5) |

The child times the first `Rₕ!` or `avgₕ!` call of the process. A second probe
(`firstcall2.jl`, same mesh, `-O1`, three fresh processes per tree) first warms `Rₕ!` with
one closure over a `Vector` and one isbits closure, then times a new closure of each kind:
24.5 ms on the base against 25.0 ms on the prototype for a closure over a `Vector`, and 21.1
against 21.1 ms for an isbits one. So most of the prototype's extra first-call time is paid
once per session, not once per closure type.

`test/quality/invalidations_polyester_reinfer.jl`, run alone at 2 threads: the same on both
trees, `REINFER_POLYESTER=0`, `REINFER_NEWF_EXT=83`, `REINFER_NEWF_POLYESTER=0`
(`REINFER_TOTAL` 287 on the base, 275 on the prototype). Its new functions are isbits, so
they take the split path on both. The whole-kernel version of its second snoop is the table
at the end of §5.

## 4. Interrupts

A child process at 2 threads runs one sweep of about 1.8 s on a 1025² mesh. A helper
shell sends it SIGINT at a random point between 20% and 80% of the sweep, with
`Base.exit_on_sigint(false)`. Twenty trials per path, in one process per group of trials,
with `Polyester.reset_threads!()` between trials. A watchdog `SIGKILL`s a trial stuck for
90 s, and the group restarts after a crash or a hang. The kernel has no safepoint: its work
is a chain of `fma`s. Each trial records where the `InterruptException` was thrown (the
innermost frames of `catch_backtrace()`), whether Polyester's worker is free afterwards
(`PolyesterWeave.WORKERS`), whether the slot table is quiescent, and whether the next
small sweep equals `CpuSerial`'s.

Two load shapes. In *balanced*, every point costs the same, so host and worker finish
together. In *host-light*, the band the host runs (Polyester gives the host the last one)
costs 1/50 of the other, so the host waits in the join while the worker runs. The paths
are *slot* (`Rₕ!` with a closure over a `Vector`), *erased* (`Rₕ!` with an isbits closure,
split), and *bands* (`_batch_run_bands!` with a slow band function).

### Today (c)

| path, shape | clean | crash | hang | thrown at | worker left reserved |
|---|---|---|---|---|---|
| slot, balanced | 20 | 0 | 0 | 15 in `_release`'s `empty!`, 5 in the join's `checktask` | 5 |
| slot, host-light | 20 | 0 | 0 | 20 in the join (`checktask` → `yield`) | 20 |
| erased, balanced | 20 | 0 | 0 | 20 at `_call_entry`, the `@batch` body on the host | 20 |
| erased, host-light | 20 | 0 | 0 | 20 in the join | 20 |
| bands, balanced | 11, and 9 after the sweep returned | 0 | 0 | 11 in the join | 11 |
| bands, host-light | 20 | 0 | 0 | 20 in the join | 20 |

Every result after an interrupt equalled `CpuSerial`'s (the bands host-light row comes from
a rerun with a corrected reference sweep).

What happens:

- The signal waits for a safepoint. The host's own band has none, so the exception comes
  either in the join, where `ThreadingUtilities.wait` calls `yield` every 65536 spins, or
  at the first safepoint after it. From the join it unwinds past Polyester's
  `free_threads!`, so the worker stays reserved and every later `@batch` in the session
  runs on the host alone, until `Polyester.reset_threads!()`.
- `_handed`'s retirement only covers the join. In 15 of 20 balanced slot trials the
  exception came after the join, inside `_release` (`empty!` → `_deleteend!`, `:393`). The
  slot was emptied, then neither freed nor retired. Every type loses one of its 64 slots
  per such interrupt, and `_slots_quiescent()` stays false for the rest of the session.
- On the erased path in the balanced shape, the exception is thrown when the host's call
  to the C entry returns (`_call_entry`, `:632`). That is inside the `@batch` body and
  outside the `@_task` guard, so the host leaves the loop without waiting.
- Nothing crashed: the arrays the workers write belong to the caller and stay alive. The
  header's crash (`:255-258`, a host chunk throwing in a sweep with missing patterns)
  needs the unwound frame to own memory the workers still read. These sweeps did not do
  that.

A kernel with no safepoint cannot be interrupted on the base either. With five SIGINTs
0.5 s apart, a 23 s sweep threw only when the host's band ended, on every path (7 runs; two
more lost their line to a second pending SIGINT that landed in the `@printf` after the
catch). Julia never forced the throw.

A kernel that polls a safepoint per point (`GC.safepoint()`, as any allocating kernel
does) lets the signal land inside the host's own band. Ten balanced trials per path:

| path | outcome | why |
|---|---|---|
| slot | 10 × `ErrorException`: "a CpuPolyester task threw, but its work did not throw again when rerun on the host", 5.5 s into a 1.8 s sweep | the `@_task` guard caught the `InterruptException`, the host reran the whole sweep serially, and the rerun did not throw |
| erased | the same, 10 of 10 | the same |
| bands | 10 clean, thrown inside the host's band; worker left reserved in 10 | no guard, so the exception unwinds out of `@batch` while the worker runs |

So on the guarded paths today an interrupt does not reach the caller as an interrupt. It
costs a serial rerun, then turns into an error that blames the kernel.

### Candidates

| policy | trials | clean | crash | hang | thrown at | worker reserved after | slot leaked |
|---|---|---|---|---|---|---|---|
| (a) defer across the join | 150: 3 paths × 2 shapes × 20, and 3 × 10 with a safepoint | 150 | 0 | 0 | `sigatomic_end`, right after the join | 0 | 0 |
| (b) no guard, slot path | 40: 2 shapes × 20 | 40 | 0 | 0 | 13 in `_release`, 27 in the join | 27 | every trial |
| (c) today | 150: as (a) | 121, 9 late, 20 turned into an `ErrorException` | 0 | 0 | see above | 106 | 15 of 20 balanced slot trials |

(a) wraps three loops in `Base.sigatomic_begin()` and `Base.sigatomic_end()`: the
`_handed` call, `_erased_batch` and `_batch_run_bands!`. The slot is given back before
`sigatomic_end`, so no retirement is needed. An interrupt then always surfaces as a
clean `InterruptException` from `sigatomic_end`, after the join and after
`free_threads!`, with the slot back in the table. It costs no bytes on any row of the
capture table, and the warm calls of the three paths at 4 threads move by 0.4% or less
(slot `Rₕ!` at 65², 5.19 against 5.17 µs, and erased `Rₕ!`, 4.69 against 4.71 µs), inside
the launch-to-launch range. `_batch_run_bands!` with a copying band varied 250 to 5208
ns across launches on every tree, too noisy to price anything. With a safepoint kernel,
(a) turns the 20 `ErrorException`s above into clean interrupts 0.7 to 0.8 s after the
signal (the rest of the sweep), with no serial rerun.

The price is lag when the work sits in the worker and the host's band is short. Today
SIGINT lands in the join, a median 0.01 s after the signal in the host-light runs (0.01 s
on the slot and erased paths, 0.02 s on bands, 0.01 s when bands was rerun). Under (a)
the clean exception comes only when the sweep ends: 0.99, 0.86 and 1.06 s. With a 6 s
worker band and one SIGINT at 1.5 s, the base throws at 1.55 s and (a) at 6.05 s. A
worker that never returns is never interrupted under (a). The base throws early in that
case, but the worker keeps running and Polyester keeps it reserved. When the host's own
band is the long one, the two wait alike: with five SIGINTs during a 23 s sweep of a
kernel without safepoints, (a) threw at `sigatomic_end` once the sweep ended, as the base
threw in the join (6 runs, 7 on the base).

For that lag, (a) buys a clean `InterruptException` on every path, no reserved worker, no
leaked or unretired slot, no `ErrorException` after a serial rerun, and no host unwinding
while the worker still runs. One condition: `sigatomic_end` must run on every exit,
or SIGINT stays deferred for the rest of the task. The guarded loops cannot throw. The
unguarded ones (`_batch_run_bands!`, `_batch_dot`, `_batch_dot_masked`, `_batch_broadcast!`,
`_batch_kron_lines!`, `_batch_csr_spmv!`) would need `Base.disable_sigint`, which wraps the
pair in `try`/`finally`. Around an empty body the pair costs 1.1 ns and `disable_sigint`
the same, to the measurement's resolution.

(b) is today's erased and bands paths with no change, and on the slot path `_handed`
without its `try`. The interrupt then skips `_release` whether it comes in the join or
after, so every interrupted slot call leaks its slot, unretired. In a merged extension
there is no slot path, and (b) is the erased path as it is today.

## 5. What a merge deletes

From `ext/BramblePolyesterExt.jl`, as the prototype's diff counts them (`git diff`, code
and comments). A block that is rewritten rather than removed counts only its changed lines,
so a row can delete fewer lines than its base range holds.

| what (base lines) | deleted | added |
|---|---|---|
| The slot table: its header comment, `_Slots`, `_SlotRef`, `_SlotTable`, `_SLOT_TYPES` (256), `_SLOT_LOCK`, `_SLOT_TABLE`, `_SLOTS`, `_slots_id`, `_register_slots`, `_claim` (64 slots per type), `_release`, `_retire`, `_take(::_SlotRef)`, `_handed`, `_slot_types`, `_slots_quiescent`, `_quiescent`, `__init__` (`:294-446`) | 153 | 0 |
| Whole-kernel fill runners: `_Lin`, `_Cart`, `_cover`, `_full`, `_Slabs`, `_whole_slab!`, `_whole_part!`, `_cover_run!`, `_batch_for_cover!`, `_slabs_run!`, `_batch_for_whole!` (`:650-719`) | 70 | 0 |
| Whole-kernel and per-index scatter: `_scatter_range!`, `_scatter_whole_slab!`, `_scatter_whole_part!`, `_scatter_cover_run!`, `_scatter_slabs_run!`, `_batch_scatter_whole!`, `_scatter_one!`, `_scatter_each_run!`, the old `_batch_scatter_each!` (`:787-855`) | 62 | 13 |
| The encoder: the `_U` struct, `_Raw`'s `setindex!`, and `_enc`/`_dec` rewritten as generated code (`_enc_type`, `_enc_expr`, `_dec_expr`, `_enc_value`, `_vptr`, `_Keep`) in place of `_enc_heap`, `_enc_field`, `_enc_field_heap` and `_enc_fields`; `_Obj`, `_Fields` and `_Raw` stay (`:583-625`) | 22 | 49 |
| Per-index fill: `_for_one!`, `_each_run!`, the old `_batch_for_each!` (`:739-759`) | 13 | 15 |
| `@_task` arguments typed one by one (`:274-277`) | 1 | 7 |
| The two routing lines (`:556`, `:860`) | 2 | 0 |
| `_take(k)` moved beside `_Opaque` (`:146`) | 1 | 2 |
| total | 324 | 86 |

The file goes from 1292 to 1054 lines, from 17 `@batch` loops to 11 and from 11
`@_task`s to 7. The six loops that go (`_cover_run!`, `_slabs_run!`, `_each_run!` and their
scatter twins) were typed on the kernel's handle, so each new whole kernel compiled
Polyester code. Outside the file, a merge deletes the "slot exhaustion falls back" testset
(`test/ext/polyester_ext.jl:1600-1680`), the slot wording in
`benchmark/polyester_closures.jl` (`:17`, `:29`, `:86`), the slot paragraphs of the
extension's header (`:70-83`) and the helper names at
`docs/notes/internals/enzyme_policies.md:70`.

The slot table has one more user, the Enzyme rules in `ext/BrambleEnzymePolyesterExt/`. Each
rule builds its task kernel on the host (the thunk, the arrays and shadows it reads, an
error vector) and hands it through `pe._handed` to a runner that holds the `@batch`; each
task reads it back with `pe._take`. Eight call sites do this (`sweeps.jl:239` and `:541`,
`engines.jl:244` and `:677`, `assembly.jl:146` and `:282`, `operators.jl:516` and `:537`).
Deleting `_handed` with the slots breaks every one of those rules under `CpuPolyester`, and
forward mode through `_sweep_for!` throws `UndefVarError: _handed not defined in
BramblePolyesterExt`. The sites need only a primal call with the kernel crossing `@batch`
whole, which is what `_handed` already did when no slot was free. So the prototype defines
`_handed(run!, k, args...) = run!(args..., k)` in `sweeps.jl`, beside `_polyester_ext`, and
the eight sites call it in place of `pe._handed`. `pe._take` stays the identity on a kernel.
The kernel crosses as one struct in Polyester's heap-allocated box, so the arrays the
thunk's signature names stay `Vector`s, as `sweeps.jl` requires. Three comments that named
the typed slot change with them (`sweeps.jl:11-16`, `engines.jl:20-21`, `assembly.jl:14`).
The four files gain 20 lines and lose 14 (`sweeps.jl` 12 and 6, `assembly.jl` and
`engines.jl` 3 and 3 each, `operators.jl` 2 and 2). The whole patch adds 106 lines and
deletes 338.

On the prototype with this change, at 2 threads, the S1 AD guard
(`.claude/plans/v4-4-0-part4-probes/s1_ad.jl`) ends `AD-DONE fails=0`. It checks Enzyme
against ForwardDiff on `_batch_for!`, `_batch_axis_for!` and `_batch_scatter_for!` in all
five modes, and on the three whole-kernel captures (`_batch_for_const_capture`,
`_batch_for_mixed_capture`, `_batch_for_reads_v`) in reverse and forward.
`test/ext/enzyme_polyester_ext.jl` passes 150, with the 3 `@test_broken` the file marks
(`:925`, `:937`, `:971`), and `test/ext/enzyme_polyester_hooks.jl` passes 70 of 70, every
capture in every mode it runs. So AD under `CpuPolyester` needs no slot.

What stays: `_erased_batch`, `_erased_run`, `_slab_entry` and its `@cfunction`,
`_kernel_parts`, `_splits_kernel`, `_for_host_raw`, `_Raw`, `_offset`, `_ascending` (the
range sweeps still use it), `@_task`, `_rerun_on_host` and the split kernels'
`_for_slab!` and `_scatter_slab!`, unchanged. Whole kernels now take those two tasks with
`skel = _Whole()`.

Instances inferred, warmed with one closure over a `Vector` per call shape and then called
with four new ones (`Rₕ!`, composite `Rₕ!`, masked `Rₕ!`, `avgₕ!`). Each count is the sum
over the four closures:

| | `BramblePolyesterExt` | Polyester family | all |
|---|---|---|---|
| base | 269 | 370 | 1612 |
| prototype | 111 | 0 | 607 |

## Recommendation

**Merge, and keep no slots.** Send whole kernels through the erased payload with the
prototype's encoder (declared types, addresses for references, `_U` for isbits unions) and
its per-index sweeps. Delete the slot table and every whole-kernel runner. In the same
change, point the Enzyme rules' eight `pe._handed` calls at a local `_handed` that passes
the kernel whole (§5): without it every Enzyme rule under `CpuPolyester` throws, and with it
AD passes. Every kind in the table runs at 0 B with `CpuSerial`'s result, so no kind needs a
slot or Polyester's box. Four new closures over an array (`Rₕ!`, composite `Rₕ!`, masked
`Rₕ!`, `avgₕ!`) infer 111 extension and Polyester instances between them instead of 639 and
compile no Polyester code, and the file loses 238 lines and six kernel-typed `@batch` loops.
Type `@_task`'s arguments in the same change. That alone removes the 128 B and 160 B of a
bare closure, with or without the merge. The merge has two costs. Masked `Rₕ!` at 1025² runs
5% slower, for a reason this note did not find, and S1.3 should look at it before landing.
And the first `CpuPolyester` call of a session with a closure over an array takes 1.7 to
5.4 ms longer.

**Interrupts: (a), defer the signal across the join, on every `@batch` loop in the file.**
Use the bare `sigatomic_begin`/`sigatomic_end` pair around the guarded loops and
`Base.disable_sigint` around the unguarded ones. `_handed`'s retirement goes with the slots.
Today the outcome depends on where the signal lands. In the join, Polyester's worker stays
reserved for the rest of the session. After the join, a slot leaks without being retired.
In a guarded band, the call reruns serially and ends in an `ErrorException` that blames the
kernel. In an unguarded band, the host unwinds while the worker still runs. Under (a), all
150 trials gave a clean `InterruptException` once the sweep ended, with no reserved worker
and no leaked slot, at 0 B and about 1 ns per call. Users do lose a prompt interrupt when
the work sits in the worker and the host's band is short. Today the exception arrives a
median 0.01 s after the signal. Under (a) it waits for the sweep to end, 0.86 to 1.06 s in
these runs, and never comes if the worker never returns. The base's early exception leaves
that worker running and reserved for the rest of the session. If the user keeps the slots,
(a) applies unchanged, with `_release` called before `sigatomic_end`.
