# Upstream drafts from the #1281 probes (S9.3)

Sections 1, 2, 4, 5, 6, 7, 9 and 11 were posted on 2026-12-11 (the URL is on each section's
closing `URL:` line). Section 3 was posted as a new Polyester.jl issue plus a comment. Sections 8 and 10 are not posted; section 12 was posted on 2026-12-12. Each draft ends with a `URL:` line. Five drafts are comments on issues already open
upstream (they re-test the bug on current versions and say what Bramble does about it); the
rest are new issues for the FAIL rows of
[1281_revert_probes.md](1281_revert_probes.md) (S9.1) and
[1281_threaded_rules.md](1281_threaded_rules.md) (S9.2).

Versions of every run quoted here: Julia 1.13.4, Enzyme 0.13.221, Polyester 0.7.19, macOS
arm64, one thread (`--threads=1`; section 12 also ran at two). Bramble runs use `main` at `f5afe98c` (the S9.1 and S9.2
scratch trees). Every Enzyme-only reproducer ran in a temporary environment holding Enzyme
(and Polyester where it is used), so the only package code in it is theirs.

| Section | Target | Kind | Reproducer run here |
|---|---|---|---|
| 1. `EnzymeAD/Enzyme.jl#392` | Enzyme.jl | comment | yes, 1 thread |
| 2. `EnzymeAD/Enzyme.jl#3875` | Enzyme.jl | comment | yes, 1 thread |
| 3. `JuliaSIMD/Polyester.jl#31` | Polyester.jl | comment and new issue | yes, 2 threads: worker throw does not freeze; host throw crashes 12 of 12 |
| 4. `EnzymeAD/Enzyme.jl#4109` | Enzyme.jl | comment | yes, 1 thread |
| 5. `JuliaSIMD/Polyester.jl#173` | Polyester.jl | comment | yes, 1 thread control and 2 threads |
| 6. Float32 closure, silent zero gradient | Enzyme.jl | new issue | yes, 1 thread |
| 7. `IllegalTypeAnalysisException`, index in a field | Enzyme.jl | new issue | yes, 1 thread |
| 8. `promote_op` in a `@generated` function (#1127) | none | no post | yes |
| 9. `_refresh!` strcmp (#1127) | Enzyme.jl | new issue, Bramble reproducer | yes, 1 thread, rule dropped and kept |
| 10. `Instruction does not dominate all uses!` (#1177) | Enzyme.jl | new issue, Bramble reproducer | no: did not reproduce in 3 reruns |
| 11. Forward abort at `ijl_new_task` (`_mf_run_bands!`, `_spawn_bands!`) | Enzyme.jl | new issue, Bramble reproducer | yes, 1 thread, rules dropped and kept |
| 12. Batch reverse abort, "Store operand must be a pointer" (#1179) | Enzyme.jl | new issue | yes, 1 and 2 threads, batch and width 1 |

`@batch` runs serially when Julia has one thread, so the Polyester#173 allocation and the
Polyester#31 failures only show at 2 threads. Both were run at 2 threads on 2026-12-11.

## 1. EnzymeAD/Enzyme.jl#392: `@batch` and Enzyme

Workaround in Bramble: the `CpuPolyester` hooks do not let Enzyme see the `@batch` loop. Each
`_batch_*` hook has an `EnzymeRules` rule whose derivative loops run under `@batch`
themselves (`ext/BrambleEnzymePolyesterExt/`, gpena/Bramble.jl#369).

Reproducer (also the bare pin in `test/ext/enzyme_upstream_pins.jl`):

```julia
using Enzyme, Polyester
println("Julia ", VERSION, ", Enzyme ", pkgversion(Enzyme), ", Polyester ", pkgversion(Polyester),
    ", threads ", Threads.nthreads())

# The issue's function, forward mode.
function f(x)
    y = similar(x)
    @batch for i in eachindex(x, y)
        y[i] = x[i]^2
    end
    return y
end

# The same loop written to its argument, reverse mode.
function sq!(y, x)
    @batch for i in eachindex(y)
        y[i] = x[i]^2
    end
    return nothing
end

function report(label, thunk)
    r = try
        "ok " * repr(thunk())
    catch e
        string(nameof(typeof(e)), ": ", first(sprint(showerror, e), 160))
    end
    println(label, " -> ", replace(r, '\n' => ' '))
end

report("jacobian(Forward, f, [2.0, 3.0])", () -> jacobian(Forward, f, [2.0, 3.0]))
report("jacobian(Reverse, f, [2.0, 3.0]; n_outs = Val(2))",
    () -> jacobian(Reverse, f, [2.0, 3.0]; n_outs = Val(2)))

x = collect(1.0:100.0)
function rev()
    dx, y, dy = zeros(100), zeros(100), ones(100)
    autodiff(Reverse, sq!, Const, Duplicated(y, dy), Duplicated(x, dx))
    return dx ≈ 2 .* x
end
report("autodiff(Reverse, sq!, ...) dx == 2x", rev)
function fwd()
    y, dy = zeros(100), zeros(100)
    autodiff(Forward, sq!, Const, Duplicated(y, dy), Duplicated(x, ones(100)))
    return dy ≈ 2 .* x
end
report("autodiff(Forward, sq!, ...) dy == 2x", fwd)
```

Output, Julia 1.13.4, Enzyme 0.13.221, Polyester 0.7.19, one thread:

```text
Julia 1.13.4, Enzyme 0.13.221, Polyester 0.7.19, threads 1
jacobian(Forward, f, [2.0, 3.0]) -> IllegalTypeAnalysisException: IllegalTypeAnalysisException: Enzyme compilation failed due to illegal type analysis.  This usually indicates the use of a Union type, which is not fully suppor
jacobian(Reverse, f, [2.0, 3.0]; n_outs = Val(2)) -> IllegalTypeAnalysisException: IllegalTypeAnalysisException: Enzyme compilation failed due to illegal type analysis.  This usually indicates the use of a Union type, which is not fully suppor
autodiff(Reverse, sq!, ...) dx == 2x -> IllegalTypeAnalysisException: IllegalTypeAnalysisException: Enzyme compilation failed due to illegal type analysis.  This usually indicates the use of a Union type, which is not fully suppor
autodiff(Forward, sq!, ...) dy == 2x -> IllegalTypeAnalysisException: IllegalTypeAnalysisException: Enzyme compilation failed due to illegal type analysis.  This usually indicates the use of a Union type, which is not fully suppor
```

With `Enzyme.API.strictAliasing!(false)` (the error message's suggestion) set before the
reverse call on `sq!`, the throw stays:

```julia
Enzyme.API.strictAliasing!(false)
x = collect(1.0:100.0); dx, y, dy = zeros(100), zeros(100), ones(100)
autodiff(Reverse, sq!, Const, Duplicated(y, dy), Duplicated(x, dx))
```

```text
strictAliasing false, reverse: IllegalTypeAnalysisException IllegalTypeAnalysisException: Enzyme compilation failed due to illegal type analysis.
 This usually indicates the use of
```

Draft comment:

> Still open on Enzyme 0.13.221, Polyester 0.7.19, Julia 1.13.4. I re-ran the example from the
> top of this issue and a reverse-mode variant that writes into its argument. All four calls
> (forward and reverse, `jacobian` and `autodiff`) throw `IllegalTypeAnalysisException`
> ("This usually indicates the use of a Union type"), and setting
> `Enzyme.API.strictAliasing!(false)` does not change that. The run had one Julia thread, so
> `@batch` was serial: the error comes from compiling the `@batch` machinery, not from
> running tasks.
>
> The earlier comments say the type-analysis failure was fixed by #557 and
> EnzymeAD/Enzyme#949. On current versions it is back, or never went away for this shape.
> The last comment adds that, once those landed, a 2-thread run still gave wrong values
> (`e-310`); I only ran one thread, so I cannot say whether that part is still there.
>
> We work around it by keeping `@batch` out of the differentiated code. Every parallel hook
> in our package has a hand-written `EnzymeRules` rule whose derivative loops run under
> `@batch` themselves. The reproducer above is a regression pin for us: the day it passes, we
> re-probe the rules.

URL: https://github.com/EnzymeAD/Enzyme.jl/issues/392#issuecomment-7631300929 (posted 2026-12-11)

## 2. EnzymeAD/Enzyme.jl#3875: `CallingConventionMismatchError`, duplicated roots and a constant `Float64`

Workaround in Bramble: a struct that holds an array beside a constant scalar does not reach a
rule as a bare argument. The kernels take it behind a `Ref` (the `_mf_run_bands!` method makes
`Ref(s)` and `Ref((plan, walk))` before the region, `src/assembly/matrix_free_threaded.jl`).

Reproducer, the issue's forward MWE plus a reverse variant and the `Ref` control:

```julia
using Enzyme
using Enzyme.EnzymeRules
println("Julia ", VERSION, ", Enzyme ", pkgversion(Enzyme))

function report(label, thunk)
    r = try
        "ok " * repr(thunk())
    catch e
        string(nameof(typeof(e)), ": ", first(sprint(showerror, e), 110))
    end
    println(label, " -> ", replace(r, '\n' => ' '))
end

# 1. The issue's forward-mode MWE, unchanged.
struct Job{F}
    f::F
    n::Int
end
(j::Job)(c) = j.f(c)

@noinline function run(f, n::Int)
    for c in 1:n
        f(c)
    end
    nothing
end

function EnzymeRules.forward(config, ::Const{typeof(run)}, ::Type{RT}, f::Annotation, n::Const{Int}) where {RT}
    for c in 1:n.val
        autodiff(Forward, Const((g, c) -> (g(c); nothing)), Const, f, Const(c))
    end
    return nothing
end

function sq(x, a)
    y = similar(x)
    run(Job(i -> (y[i] = a * x[i]^2), length(x)), length(x))
    return sum(y)
end

x = collect(1.0:4.0)
report("1. forward, closure over arrays + Const(2.0)",
    () -> autodiff(Forward, sq, Duplicated(x, ones(4)), Const(2.0))[1])

# 2. Reverse mode, a rule whose argument is a struct holding an array beside a constant Float64.
struct Mixed{A}
    a::A
    k::Float64
end
@noinline function hook(v, b::Mixed, n)
    for i in 1:n
        v[i] = b.a[i] * b.k
    end
    return nothing
end
function EnzymeRules.augmented_primal(::RevConfig, func::Const{typeof(hook)}, ::Type{<:Const}, args...)
    func.val(map(a -> a.val, args)...)
    return AugmentedReturn(nothing, nothing, nothing)
end
function EnzymeRules.reverse(::RevConfig, ::Const{typeof(hook)}, ::Type{<:Const}, tape, args...)
    return map(_ -> nothing, args)
end
function loss(p)
    x = p .* 2
    y = zeros(length(p))
    hook(y, Mixed(x, 3.0), length(p))
    return sum(abs2, y)
end
report("2. reverse, rule argument Mixed(array, 3.0)",
    () -> Enzyme.gradient(Reverse, Const(loss), [1.0, 2.0, 3.0]))

# 3. The same rule, the struct passed behind a Ref.
@noinline hook_ref(v, r::Base.RefValue, n) = hook(v, r[], n)
function EnzymeRules.augmented_primal(::RevConfig, func::Const{typeof(hook_ref)}, ::Type{<:Const}, args...)
    func.val(map(a -> a.val, args)...)
    return AugmentedReturn(nothing, nothing, nothing)
end
function EnzymeRules.reverse(::RevConfig, ::Const{typeof(hook_ref)}, ::Type{<:Const}, tape, args...)
    return map(_ -> nothing, args)
end
function loss_ref(p)
    x = p .* 2
    y = zeros(length(p))
    hook_ref(y, Ref(Mixed(x, 3.0)), length(p))
    return sum(abs2, y)
end
report("3. reverse, the same behind Ref(Mixed(array, 3.0))",
    () -> Enzyme.gradient(Reverse, Const(loss_ref), [1.0, 2.0, 3.0]))
```

Output, Julia 1.13.4, Enzyme 0.13.221 (messages cut at 110 characters by `report`):

```text
Julia 1.13.4, Enzyme 0.13.221
1. forward, closure over arrays + Const(2.0) -> CallingConventionMismatchError: CallingConventionMismatchError: Enzyme hit an internal error trying to parse the julia calling convention defi
2. reverse, rule argument Mixed(array, 3.0) -> CallingConventionMismatchError: CallingConventionMismatchError: Enzyme hit an internal error trying to parse the julia calling convention defi
3. reverse, the same behind Ref(Mixed(array, 3.0)) -> ok ([0.0, 0.0, 0.0],)
```

Draft comment:

> Reproduced on Enzyme 0.13.221, Julia 1.13.4: your forward MWE still throws
> `CallingConventionMismatchError`, and a reverse-mode rule whose argument is
> `Mixed(array, 3.0)` (a struct with an array and a constant `Float64`) throws the same
> error. Passing the same struct behind a `Ref` works (the rule runs and returns, third case
> below), so wrapping the argument is a workaround for us; the error is still there for a
> struct passed directly. I'll post the script below as one file with the three cases.
>
> (script)

URL: https://github.com/EnzymeAD/Enzyme.jl/issues/3875#issuecomment-7631301448 (posted 2026-12-11)

## 3. JuliaSIMD/Polyester.jl#31: an exception inside `@batch` freezes Julia

Workaround in Bramble: no exception leaves a `@batch` task. Every split hook's task body
catches it, records the failure in an isbits `|` reduction, and once `@batch` has joined all
tasks the host reruns the iterations in order on the original arguments, which raises the
first failing iteration's exception (`@_task`, `ext/BramblePolyesterExt/batch_for.jl`).

Reproducer: the issue's own. The freeze needs a worker thread that throws, and `@batch` is
serial on one thread, so it ran at 2 threads:

```sh
julia --startup-file=no --threads=2 -e '
using Polyester
function foo()
    println("Before")
    @batch for i in 1:100
        if Threads.threadid() == 2
            error()
        end
    end
    println("After")
end
foo()'
```

Run on 2026-12-11 (Julia 1.13.4, Polyester 0.7.19, 2 threads): it does not freeze. It prints
`Before`, then exits 1 in under 3 s with `TaskFailedException` from `batch.jl:257` (the
`ThreadingUtilities.wait` call), with the worker's `error()` as the nested task error. So
the worker-throw half of the issue is not reproduced on 0.7.19, and the draft below must not
say it still freezes.

The host-chunk half has its own small reproducer, run on 2026-12-11 (2 threads): the same
loop throws only when `Threads.threadid() == 1`, the caller catches the error, a second
`@batch` call runs, and the process then dies. 12 of 12 runs crashed (9 SIGSEGV after the
second call printed its sum, 3 SIGABRT before it); the same script without the throw exited
0 in 6 of 6 runs. The script is in the posted issue below.

What the source says (Polyester 0.7.19, `src/batch.jl`, `_batch_no_reserve`): the host runs
its own chunk (`rem_quote`) first, then waits on each worker with `ThreadingUtilities.wait(tid)`
(line 257), then `free_threads!` (line 261). A throw in the host chunk skips the wait loop and
the release; the `GC.@preserve` around the argument box ends while the workers still read
through it. We saw this as a segfault in 8 of 12 runs of a sweep that threw on the host, and
as threads never released. The source reading is not confirmed as the cause of the crash.

Draft comment:

> Our package hits both halves of this, on Polyester 0.7.19 and Julia 1.13.4. A throw in the
> host's own chunk skips the `ThreadingUtilities.wait` loop and `free_threads!` in
> `_batch_no_reserve`, and the `GC.@preserve` around the argument box ends while the workers
> still read the `PtrArray`s (a segfault in 8 of 12 runs of a sweep that threw; the threads
> it reserved are never freed either). The script in the issue no longer freezes for me at
> 2 threads: the worker's error comes back as a `TaskFailedException` from the `wait` at
> `batch.jl:257`.
>
> We catch inside every `@batch` body, record a failure flag with an isbits `|` reduction,
> and rerun the loop serially after the join to raise the first failing iteration's
> exception. It costs nothing on success, but it is a lot of code. Would a `try`/`finally`
> in the generated launcher that always waits and frees be acceptable? I can try a PR.

Posted instead of the draft above, as two items: a new issue with the host-throw reproducer,
and a short comment on #31 saying its script no longer freezes and linking the issue.

URL: https://github.com/JuliaSIMD/Polyester.jl/issues/174 (new issue, posted 2026-12-11);
https://github.com/JuliaSIMD/Polyester.jl/issues/31#issuecomment-7631355646 (comment)

## 4. EnzymeAD/Enzyme.jl#4109: splatting a `Set`

Workaround in Bramble: a comprehension instead of a splat, `Symbol[l for l in setdiff(...)]`
(`src/mesh/interface.jl`, `_check_only_geometric_labels`; gpena/Bramble.jl#1246).

Reproducer (the issue's, plus the comprehension control):

```julia
using Enzyme
println("Julia ", VERSION, ", Enzyme ", pkgversion(Enzyme))

const D = Dict(:a => 1, :b => 2, :c => 3, :d => 4)

function f(p)
    s = Symbol[setdiff(keys(D), (:a, :b))...]
    return length(s) * p[1]^2
end

# The comprehension the issue gives as the workaround.
function g(p)
    s = Symbol[k for k in setdiff(keys(D), (:a, :b))]
    return length(s) * p[1]^2
end

function report(label, thunk)
    r = try
        "ok " * repr(thunk())
    catch e
        io = IOBuffer()
        showerror(io, e, catch_backtrace())
        lines = split(String(take!(io)), '\n')
        string(nameof(typeof(e)), ": ", first(lines, 1)[1], "\n    ", join(first(filter(l -> occursin("jitrules", l) || occursin("runtime_iterate", l), lines), 3), "\n    "))
    end
    println(label, " -> ", r)
end

report("Reverse, splat", () -> Enzyme.gradient(Reverse, Const(f), [3.0]))
report("Forward, splat", () -> Enzyme.gradient(Forward, Const(f), [3.0]))
report("Reverse, comprehension", () -> Enzyme.gradient(Reverse, Const(g), [3.0]))
report("Forward, comprehension", () -> Enzyme.gradient(Forward, Const(g), [3.0]))
```

Output, Julia 1.13.4, Enzyme 0.13.221 (frame paths shortened here only by the `report` filter):

```text
Julia 1.13.4, Enzyme 0.13.221
Reverse, splat -> ErrorException: map is not defined on sets
        @ ~/.julia/packages/Enzyme/5cjcV/src/rules/jitrules.jl:212 [inlined]
      [4] runtime_iterate_augfwd(::Type{Val{(false, true, false)}}, ::Val{false}, ::Val{false}, ::Val{1}, ::Val{(false, false, false)}, ::Val{@NamedTuple{var"1", var"2", var"3"}}, ::typeof(getindex), ::Nothing, ::Core.SimpleVector, ::Core.SimpleVector, ::Set{Symbol}, ::Nothing)
        @ Enzyme.Compiler ~/.julia/packages/Enzyme/5cjcV/src/rules/jitrules.jl:1522
Forward, splat -> ErrorException: map is not defined on sets
        @ ~/.julia/packages/Enzyme/5cjcV/src/rules/jitrules.jl:157 [inlined]
      [4] runtime_iterate_fwd(::Type{Val{(false, true, false)}}, ::Val{false}, ::Val{false}, ::Val{1}, ::Val{@NamedTuple{var"1", var"2"}}, ::typeof(getindex), ::Nothing, ::Core.SimpleVector, ::Core.SimpleVector, ::Set{Symbol}, ::Nothing)
        @ Enzyme.Compiler ~/.julia/packages/Enzyme/5cjcV/src/rules/jitrules.jl:1224
Reverse, comprehension -> ok ([12.0],)
Forward, comprehension -> ok ([12.0],)
```

Draft comment:

> Checked on 0.13.221 (the issue says 0.13.219/0.13.220 and that 0.13.221 was not run). Same
> result in both modes: `map is not defined on sets`, thrown from `runtime_iterate_augfwd`
> (`src/rules/jitrules.jl:1522`, via the `map` at line 212) in reverse and from
> `runtime_iterate_fwd` (line 1224, via line 157) in forward. The comprehension form
> returns `([12.0],)` in both. The same `map` over the iterated value would fail for any
> container that is iterable but has no `map`.

URL: https://github.com/EnzymeAD/Enzyme.jl/issues/4109#issuecomment-7631301943 (posted 2026-12-11)

## 5. JuliaSIMD/Polyester.jl#173: 48 bytes per `@batch` call for a captured struct

Workaround in Bramble: `_batch_split(x)` turns a captured object into an isbits skeleton plus
a flat tuple of plain arrays, and each task calls `_batch_rebuild` on what it receives
(`src/utils/batch_split.jl`, gpena/Bramble.jl#437).

Reproducer: the issue's. The allocation needs worker tasks, so the 2-thread run is the one
to quote; the one-thread run is the control.

```julia
using Polyester
println("Julia ", VERSION, ", Polyester ", pkgversion(Polyester), ", threads ", Threads.nthreads())

struct Holder{A}
    a::A
    k::Float64
end

function direct!(y, h::Holder)
    @batch for i in eachindex(y)
        y[i] = h.a[i] * h.k
    end
    return nothing
end

function split!(y, h::Holder)
    a = h.a; k = h.k
    @batch for i in eachindex(y)
        y[i] = a[i] * k
    end
    return nothing
end

n = 100_000
y = zeros(n); h = Holder(rand(n), 2.0)
direct!(y, h); direct!(y, h); split!(y, h); split!(y, h)
println("direct!: ", @allocated(direct!(y, h)), " B")
println("split!:  ", @allocated(split!(y, h)), " B")
```

Output at one thread, Julia 1.13.4, Polyester 0.7.19 (first run: `Pkg` environment holding
Polyester; the same file):

```text
Julia 1.13.4, Polyester 0.7.19, threads 1
direct!: 0 B
split!:  0 B
```

The 48-byte figure is the issue's, from 2 threads; it did not reproduce at one thread. At 2
threads (`julia --threads=2`, same versions, run on 2026-12-11):

```text
Julia 1.13.4, Polyester 0.7.19, threads 2
direct!: 48 B
split!:  0 B
```

Source reading that answers the question the issue marks "not checked against the source"
(Polyester 0.7.19, `src/batch.jl:273`, `ManualMemory.jl`): the launcher builds
`argtup = Reference(arguments)`, and `Reference` is a `mutable struct`
(`ManualMemory.jl:68-71`). The tuple `arguments` holds, per captured variable, either a
`PtrArray`, an isbits value, or the object itself (`add_var!`). When every entry is one of
the first two, the compiler can keep the `Reference` on the stack. A struct that carries a
GC-tracked field is stored as the object, which gives the `Reference` a heap-referencing
field, so it is boxed. This agrees with the issue's reading and with the 0-byte `split!`.

Draft comment:

> I read the launcher for 0.7.19 to check the guess in the issue. `batch` ends up in
> `argtup = Reference(arguments)` (`src/batch.jl:273`), where `Reference` is the
> `mutable struct` in ManualMemory. Arrays and isbits values enter `arguments` as `PtrArray`s
> and plain values, so that box can stay on the stack. A captured struct with an array field
> enters whole, and the mutable box that points at it is then heap allocated. That would
> explain 48 bytes for `h.a`, the same for `s.h.a`, and 0 once `a` is a local.
>
> I reproduced it on 0.7.19 at 2 threads: `direct!` allocates 48 bytes per call and `split!`
> 0 (at one thread `@batch` is serial and both allocate 0). For `@batch` to avoid
> it, the launcher would have to apply `add_var!`'s array-to-`PtrArray` conversion to the
> arrays inside a struct as well, which looks like what our `_batch_split` does by hand.
> Is that something you want in `@batch`, or should callers keep splitting?

URL: https://github.com/JuliaSIMD/Polyester.jl/issues/173#issuecomment-7631302444 (posted 2026-12-11)

## 6. New issue, Enzyme.jl: silent zero gradient for a closure behind `Ref(f)` (Float32)

Workaround in Bramble: three `CpuPolyester` sweep methods (`_sweep_for!`, twice, and
`_sweep_scatter_for!`, `src/utils/threading.jl`) are `@inline`, not `@noinline`, so that
`Ref(f)` is built in the caller.

Found by reverting those three annotations (S9.1): the reverse gradient of the standalone
`Rₕ!` cases in Float32 became `0.0`, with no error. Reduced to Enzyme only, 25 lines.

Reproducer:

```julia
using Enzyme
println("Julia ", VERSION, ", Enzyme ", pkgversion(Enzyme))

@noinline function kernel(r::Base.RefValue, out)
    f = r[]
    for i in eachindex(out)
        out[i] = f(i)
    end
    return nothing
end
@noinline sweep(f::F, out) where {F} = kernel(Ref(f), out)         # Ref(f) behind a call
@inline sweep_inline(f::F, out) where {F} = kernel(Ref(f), out)    # control: inlined
@noinline sweep_value(f::F, out) where {F} = kernel_value(f, out)  # control: f by value
@noinline function kernel_value(f, out)
    for i in eachindex(out)
        out[i] = f(i)
    end
    return nothing
end

function loss(sweep, p, w)
    c = p[1]
    out = zeros(eltype(p), length(w))
    sweep(i -> c * w[i], out)        # the closure captures a scalar c and the array w
    return sum(abs2, out)
end

# d/dc sum((c * w_i)^2) = 2 c sum(w_i^2)
function expected(T)
    w = T[0.5, 1.5, 2.5, 3.5]
    return 2 * T(0.7) * sum(abs2, w)
end

for T in (Float32, Float64), (label, sw) in (("noinline Ref(f)", sweep), ("inline", sweep_inline), ("by value", sweep_value))
    w = T[0.5, 1.5, 2.5, 3.5]
    for (mode_name, mode) in (("reverse", set_runtime_activity(Reverse)), ("forward", set_runtime_activity(Forward)))
        got = Enzyme.gradient(mode, Const(p -> loss(sw, p, w)), T[0.7])[1]
        println(rpad(T, 8), rpad(label, 17), rpad(mode_name, 9), got, "   expected ", [expected(T)])
    end
end
```

Output, Julia 1.13.4, Enzyme 0.13.221:

```text
Julia 1.13.4, Enzyme 0.13.221
Float32 noinline Ref(f)  reverse  Float32[0.0]   expected Float32[29.4]
Float32 noinline Ref(f)  forward  Float32[29.4]   expected Float32[29.4]
Float32 inline           reverse  Float32[29.4]   expected Float32[29.4]
Float32 inline           forward  Float32[29.4]   expected Float32[29.4]
Float32 by value         reverse  Float32[29.4]   expected Float32[29.4]
Float32 by value         forward  Float32[29.4]   expected Float32[29.4]
Float64 noinline Ref(f)  reverse  [29.4]   expected [29.4]
Float64 noinline Ref(f)  forward  [29.4]   expected [29.4]
Float64 inline           reverse  [29.4]   expected [29.4]
Float64 inline           forward  [29.4]   expected [29.4]
Float64 by value         reverse  [29.4]   expected [29.4]
Float64 by value         forward  [29.4]   expected [29.4]
```

Plain `Reverse` (without `set_runtime_activity`) throws `EnzymeRuntimeActivityError` on this
closure, since `w` is captured as a constant; the runtime-activity mode is what returns the
wrong value.

Draft issue:

> **Title:** Silent zero reverse gradient for a Float32 closure passed as `Ref(f)` into a
> `@noinline` method
>
> A `@noinline` method that wraps a closure in `Ref(f)` and hands it to a kernel gives a
> reverse-mode gradient of `0.0` for a closure that captures a `Float32` scalar and a
> `Vector{Float32}`, with no error or warning. The expected value is 29.4.
>
> (script and output as above)
>
> Only reverse mode, only Float32, only the `Ref(f)` behind a non-inlined call is wrong. The
> same code in Float64, with the wrapper `@inline`, or with the closure passed by value,
> returns 29.4; forward mode returns 29.4 in every row. I used `set_runtime_activity`
> because plain `Reverse` raises `EnzymeRuntimeActivityError` for this closure.
>
> Versions: Julia 1.13.4, Enzyme 0.13.221, macOS arm64.

URL: https://github.com/EnzymeAD/Enzyme.jl/issues/4187 (posted 2026-12-11)

## 7. New issue, Enzyme.jl: `IllegalTypeAnalysisException` when an index sits in a field

Workaround in Bramble: `component_idx` is a type parameter of the leaf (`Leaf{I}`), not a
field (commit 69031b94, gpena/Bramble.jl#1229). Reverting it made reverse mode of the
`ghost_composite` cell throw `IllegalTypeAnalysisException` (S9.1; the forward run was cut
by the slot's time limit). Reduced to Enzyme only, 40 lines.

The shape: a method returns one of two struct types (`Sum(Scaled(c, a), Scaled(c, b))` or
`Scaled(c, s)`), chosen by comparing two index fields, and a method per return type reads the
result. The return is a `Union{Scaled, Sum}`, so the compiler passes it through an sret union
box. With the index in the type, `mixes` is decided at compile time and nothing is a union.

Reproducer:

```julia
using Enzyme
println("Julia ", VERSION, ", Enzyme ", pkgversion(Enzyme))

struct Leaf              # the index is a field
    i::Int
end
struct TLeaf{I} end      # control: the index is in the type
struct Scaled{T, X}
    c::T
    x::X
end
struct Sum{A, B}
    a::A
    b::B
end

@inline mixes(a::Leaf, b::Leaf) = a.i != b.i
@inline mixes(::TLeaf{I}, ::TLeaf{J}) where {I, J} = I != J
@inline idx(l::Leaf) = l.i
@inline idx(::TLeaf{I}) where {I} = I

# Either scale the two leaves one by one, or scale their sum as a whole.
@inline scale(c, s::Sum) = mixes(s.a, s.b) ? Sum(Scaled(c, s.a), Scaled(c, s.b)) : Scaled(c, s)
@noinline simplify(c, s::Sum) = scale(c, s)

@noinline eval_tree(t::Scaled{T, <:Sum}, v) where {T} = t.c * (v[idx(t.x.a)] + v[idx(t.x.b)])
@noinline eval_tree(t::Sum, v) = t.a.c * v[idx(t.a.x)] + t.b.c * v[idx(t.b.x)]

f(p, a, b) = eval_tree(simplify(p[1], Sum(a, b)), p)

for (label, a, b) in (("index in a field, mixing", Leaf(1), Leaf(2)),
                      ("index in a field, same  ", Leaf(2), Leaf(2)),
                      ("index in the type, mixing", TLeaf{1}(), TLeaf{2}()),
                      ("index in the type, same  ", TLeaf{2}(), TLeaf{2}()))
    for (mode_name, mode) in (("reverse", set_runtime_activity(Reverse)), ("forward", set_runtime_activity(Forward)))
        r = try
            "ok " * repr(Enzyme.gradient(mode, Const(p -> f(p, a, b)), [0.5, 0.6])[1])
        catch e
            string(nameof(typeof(e)), ": ", first(sprint(showerror, e), 70))
        end
        println(rpad(label, 27), rpad(mode_name, 9), replace(r, '\n' => ' '))
    end
end
```

Output, Julia 1.13.4, Enzyme 0.13.221:

```text
Julia 1.13.4, Enzyme 0.13.221
index in a field, mixing   reverse  IllegalTypeAnalysisException: IllegalTypeAnalysisException: Enzyme compilation failed due to illegal
index in a field, mixing   forward  IllegalTypeAnalysisException: IllegalTypeAnalysisException: Enzyme compilation failed due to illegal
index in a field, same     reverse  IllegalTypeAnalysisException: IllegalTypeAnalysisException: Enzyme compilation failed due to illegal
index in a field, same     forward  IllegalTypeAnalysisException: IllegalTypeAnalysisException: Enzyme compilation failed due to illegal
index in the type, mixing  reverse  ok [1.6, 0.5]
index in the type, mixing  forward  ok [1.6, 0.5]
index in the type, same    reverse  ok [1.2, 1.0]
index in the type, same    forward  ok [1.2, 1.0]
```

Verbose error (`Enzyme.Compiler.VERBOSE_ERRORS[] = true`) names the method and shows the
union return box: `Failure within method: (::var"#2#3")(::Vector{Float64})` and, in the IR,
`call fastcc { ptr addrspace(10), i8 } @julia_simplify_...(ptr noalias nocapture noundef
"enzymejl_sret_union_bytes"="32" %sret_box, double %2)`.

The same file with `Enzyme.API.strictAliasing!(false)` before the loop (the error's own
suggestion), mixing and same-index cases only:

```text
Julia 1.13.4, Enzyme 0.13.221
strictAliasing false, mixing reverse  ok [1.6, 0.5]
strictAliasing false, mixing forward  ok [1.6, 0.5]
strictAliasing false, same   reverse  ok [1.2, 1.0]
strictAliasing false, same   forward  ok [1.2, 1.0]
```

So the reduction has a documented way out, and the right gradient comes with it. Whether the
Bramble cell also passes with `strictAliasing!(false)` was not run; Bramble keeps the default
and the index in the type.

Draft issue:

> **Title:** `IllegalTypeAnalysisException` for a small `Union` of two struct types, decided
> by a field comparison
>
> `simplify` returns a `Sum` or a `Scaled`, depending on `a.i != b.i`. Reverse and forward
> both throw `IllegalTypeAnalysisException` ("This usually indicates the use of a Union
> type"), also when both leaves have the same index, so the failure does not depend on which
> branch runs. With the index as a type parameter, `mixes` is resolved at compile time, the
> return is concrete, and all four runs give the right gradient. With
> `Enzyme.API.strictAliasing!(false)` the field version gives the same right gradients.
>
> Both members of the union are plain structs of floats and a `Vector`, so the type analysis
> has little to choose between. The message with `VERBOSE_ERRORS` off also does not say which
> value is the union. We keep the index in the type. (script and output as above)
>
> Open issues with the same exception for other unions: #4031 (two `NamedTuple` types) and
> #4106 (a `Vector{Float64}` or a view). Neither covers a union of two structs chosen by
> a field comparison.
>
> Versions: Julia 1.13.4, Enzyme 0.13.221, macOS arm64.

URL: https://github.com/EnzymeAD/Enzyme.jl/issues/4188 (posted 2026-12-11)

## 8. #1127 `_joined_value_type`: `promote_op` in a `@generated` function

Not an Enzyme bug and not a Julia bug: the Julia manual says a `@generated` function must not
depend on mutable global state or on methods defined after it, and the generator runs in the
world of its definition. `Base.promote_op` called there sees only methods that existed then.
So a number type defined later (a `ForwardDiff.Dual`) gets `Union{}`, while `promote_op` in
the caller's world gives the right type. Bramble's `_joined_value_type` reads
`promote_type` at run time to avoid it. No upstream post is recommended. If one is wanted,
the repo is JuliaLang/julia, as a documentation note that `promote_op` inside a generator is
world-sensitive; I would not file it.

Reproducer (Julia only):

```julia
# A @generated function that asks `promote_op` for a type, called with a number type whose
# `*` is defined after the generated function.
module Gen
@generated vt(::T, ::Type{E}) where {T, E} = :($(Base.promote_op(*, T, E)))
const early = vt(1.0, Float64)
end

struct Late <: Real
    x::Float64
end
Base.:*(a::Late, b::Float64) = Late(a.x * b)
Base.:*(a::Float64, b::Late) = Late(a * b.x)
Base.promote_rule(::Type{Late}, ::Type{Float64}) = Late

println("Julia ", VERSION)
println("promote_op in this world:  ", Base.promote_op(*, Late, Float64))
println("generated function result: ", Gen.vt(Late(1.0), Float64))
```

Output, Julia 1.13.4:

```text
Julia 1.13.4
promote_op in this world:  Late
generated function result: Union{}
```

Draft issue: none. URL: not posted

## 9. New issue, Enzyme.jl: an inactive call reaches `strcmp` (`_refresh!`, #1127)

Workaround in Bramble: `EnzymeRules.inactive(::typeof(Bramble._refresh!), args...) = nothing`
(`ext/BrambleEnzymeExt.jl`). The refresh rebuilds a ghost mesh's padded geometry and markers
from the physical mesh and is not differentiated. Without the rule an assembly into a
constant buffer is an inactive call whose nofree copies reach the marker warning's `@warn`,
whose logger lookup calls `strcmp`, which Enzyme cannot copy.

No Bramble-free reduction found (S9.1): an inactive-call path with `@warn` in a branch, and a
stale check that rebuilds a `Dict` of markers through a non-inlined helper, both under
`Enzyme.gradient`, differentiate correctly in reverse and forward. The `strcmp` comes from a
call that Bramble reaches and the reductions do not. The smallest reproducer is Bramble
itself: the 2D ghost load below, with the rule deleted at run time. It needs Bramble at
`f5afe98c` (or any `main` with `ext/BrambleEnzymeExt.jl` as of that commit) and ForwardDiff
for the reference.

```julia
# gpena/Bramble.jl#1127, the `_refresh!` rule. usage: julia rI.jl keep|drop
# `keep` runs the case with Bramble's `inactive` rule for `_refresh!`; `drop` deletes the rule first.
_e = mktempdir()
write(joinpath(_e, "Project.toml"), "[deps]\nEnzyme = \"7da242da-08ed-463a-9acd-ee780be4f1d9\"\n")
push!(LOAD_PATH, _e)
using Bramble, Enzyme, ForwardDiff, SparseArrays
println("Julia ", VERSION, ", Enzyme ", pkgversion(Enzyme), ", threads ", Threads.nthreads(), ", rule: ", ARGS[1])

if ARGS[1] == "drop"
    sig = Tuple{typeof(Enzyme.EnzymeRules.inactive), typeof(Bramble._refresh!), Vararg{Any}}
    ms = filter(m -> m.sig == sig, collect(methods(Enzyme.EnzymeRules.inactive)))
    foreach(Base.delete_method, ms)
    println("deleted ", length(ms), " method(s)")
end

Bramble._seed_mesh1d_rng!(11)
Ω = mesh(domain(interval(0.0, 1.0) × interval(0.0, 2.0)), (7, 6), (false, false);
    backend = backend(vector_type = Vector{Float64}, matrix_type = SparseMatrixCSC{Float64, Int}, policy = Serial()))
Bramble._unseed_mesh1d_rng!()
C = constrained(gridspace(Ω; ghosts = (:xmin, :xmax, :ymax)),
    u -> (:xmin => ∂ₙ(u) => 0.0, :xmax => 2.0 * u + ∂ₙ(u) => 1.0, :ymin => u => 0.0, :ymax => ∂ₙ(u) => 1.0))
a = form(C, C, (U, V) -> innerₕ(U, V))          # constant
function f(p)                                    # the parameters enter the load only
    l = form(C, v -> innerₕ(x -> p[1] * (1.0 + x[1]) + p[2], v))
    _, F = assemble(a, l)
    return p[3] * sum(F) + sum(abs2, F)
end
p0 = [0.5 + 0.3 * sin(k) for k in 1:3]
ref = ForwardDiff.gradient(f, p0)
for (name, mode) in (("reverse", set_runtime_activity(Reverse)), ("forward", set_runtime_activity(Forward)))
    r = try
        g = Enzyme.gradient(mode, Const(f), p0)[1]
        "ok, relative error " * string(maximum(abs, g .- ref) / maximum(abs, ref))
    catch e
        string(nameof(typeof(e)), ": ", first(sprint(showerror, e), 160))
    end
    println(name, ": ", replace(r, '\n' => ' '))
end
```

Output (Julia 1.13.4, Enzyme 0.13.221, one thread, `--optimize=1 --check-bounds=yes`, Bramble
`f5afe98c`; the first line of each run is the version line; the error is cut at 300 characters):

```text
Julia 1.13.4, Enzyme 0.13.221, threads 1, rule: drop
deleted 1 method(s)
reverse: EnzymeNoDerivativeError: EnzymeNoDerivativeError:  No create nofree of empty function (ejlptr$strcmp$0) ejlptr$strcmp$0)  at context:   call fastcc void @julia__assemble_padded__16451(p
forward: ok, relative error 2.350825422953477e-16
```

and with the rule kept (`julia rI.jl keep`):

```text
Julia 1.13.4, Enzyme 0.13.221, threads 1, rule: keep
reverse: ok, relative error 2.350825422953477e-16
forward: ok, relative error 2.350825422953477e-16
```

Re-run on 2026-12-11 in a fresh environment (Bramble `f5afe98c` as a dev path). The error
text matches the earlier run; only the relative errors changed (previously 1.18e-16 reverse
and 3.53e-16 forward with the rule kept); I did not look into why.

Draft issue (whether to post a Bramble-only reproducer is the maintainer's call; the draft
asks a question that does not need Bramble):

> **Title:** `EnzymeNoDerivativeError: No create nofree of empty function (ejlptr$strcmp$0)`
> for an inactive call that reaches a `@warn` logger lookup
>
> A call whose result is unused by the derivative (an assembly into a constant buffer, so an
> inactive call) fails in reverse mode with `No create nofree of empty function
> (ejlptr$strcmp$0)` inside the caller. The function it names is `strcmp`, reached through
> the logger lookup of a `@warn` in a branch the call can take. Forward mode through the
> same code works. Marking the one function that holds the call with
> `EnzymeRules.inactive` removes the error and leaves the gradient correct (relative error
> 1e-16 against ForwardDiff).
>
> Two Enzyme-only reductions (an inactive call with `@warn` in a branch; a stale check that
> rebuilds a `Dict` through a non-inlined helper) do not fail, so I cannot give a small
> script yet. The failing code is `Bramble._refresh!` (a package I maintain), run as above.
> Is there a known case where the nofree-copy pass needs a body for `strcmp` that a
> `@warn` reaches, and what would a reduction need to include?
>
> Versions: Julia 1.13.4, Enzyme 0.13.221, macOS arm64.

URL: https://github.com/EnzymeAD/Enzyme.jl/issues/4189 (posted 2026-12-11)

## 10. New issue, Enzyme.jl: `Instruction does not dominate all uses!`

Workaround in Bramble: `_each_piece` and `_visit_pieces!` (`src/assembly/walk_rows.jl`) walk
the tail of a region as one flat loop over its linear index, `for k in 1:length(tail)` with
`J = @inbounds tail[k]`, instead of `for J in tail` over the `CartesianIndices`. The comment
above `_each_piece` says the nested form's inner trip count changes with each slab in 3D and
Enzyme's reverse of it fails LLVM verification (gpena/Bramble.jl#1177).

**Status: not reproducible on a rerun. Do not post this as a hard failure.** S9.1 reverted the
two loops and got a FAIL once; three reruns of the same patch gave a correct gradient. The
draft below is for the case where the maintainer sees the failure again.

S9.1 result (`1281_revert_probes.md`, cell `ghost_assemble_3d`, `CpuSerial`, nonuniform mesh,
reverse mode, `BRAMBLE_TEST_GROUP=ad`, `--optimize=1 --check-bounds=yes`, one thread), first
lines of the log, then exit 134:

```
Instruction does not dominate all uses!
  %2728 = load i64, ptr %2727, align 8, !invariant.group !77526, !enzyme_type !490
  %_unwrap1733 = sub i64 %2728, %2732
```

The verifier message names the function `diffejulia__replay_segment`. The load carries
`!invariant.group`, which is the family of Enzyme.jl #4153 and #4074 (both open, about
GVN and `invariant.group`). #3568 is closed and is a loop-unrolling segfault on
`invariant.group` cache loads, not a verifier failure. #3574 (open) prints the same
"Instruction does not dominate all uses!" message, in a forward-over-reverse Hessian. This may be a duplicate of one of those, and with no reproduction it is
probably not worth posting.

Reruns here (S9.3), the same patch on a copy of the S9.1 tree at `f5afe98c`, the same flags,
Julia 1.13.4, Enzyme 0.13.221. The patch (`patch1177.sh <tree>`):

```bash
#!/bin/bash
# Revert the flat tail loops of src/assembly/walk_rows.jl in the tree given as $1.
python3 - "$1/src/assembly/walk_rows.jl" <<'PY'
import sys
p = sys.argv[1]
s = open(p).read()
old = """    for k in 1:length(tail)
        J = @inbounds tail[k]
        l = @inbounds g.lines[J]"""
new = """    for J in tail
        l = @inbounds g.lines[J]"""
assert s.count(old) == 2
open(p, "w").write(s.replace(old, new))
PY
```

The runner (`rJ.jl`, from the root of the patched tree, with `--project=test`; it runs the
cell the way the child process of `test/space/ad_coverage.jl` does):

```julia
_e = mktempdir()
write(joinpath(_e, "Project.toml"), "[deps]\nEnzyme = \"7da242da-08ed-463a-9acd-ee780be4f1d9\"\n")
push!(LOAD_PATH, _e)
using Enzyme
println("ENZYME_VERSION ", pkgversion(Enzyme), " JULIA ", VERSION)
ENV["BRAMBLE_AD_COVERAGE_CHILD"] = "CpuSerial:threed:ghost_assemble_3d:nonuniform"
delete!(ENV, "BRAMBLE_TEST_FILE")
include(joinpath(pwd(), "test", "TestUtils.jl"))
Base.include(Main, joinpath(pwd(), "test", "space", "ad_coverage.jl"))
bm = Base.loaded_modules[Base.PkgId(Base.UUID("72287966-2ff3-4442-8755-61ed245be5f7"), "Bramble")]
println("BRAMBLE_PATH ", pathof(bm))
println("WALK_PATCHED ", !occursin("for k in 1:length(tail)", read(joinpath(dirname(pathof(bm)), "assembly", "walk_rows.jl"), String)))
```

Output, third run, with `BRAMBLE_TEST_GROUP=ad` set as S9.1 had it (the first two runs
printed the same cell lines and `FOOTPRINT` 4.72 and 4.76):

```
ENZYME_VERSION 0.13.221 JULIA 1.13.4
CELL|ghost_assemble_3d|CpuSerial|nonuniform|reverse|ok|1.4935259064911136e-16|
CELL|ghost_assemble_3d|CpuSerial|nonuniform|forward|ok|1.4935259064911136e-16|
GROUP|threed
FOOTPRINT|4.32
BRAMBLE_PATH /tmp/s93/b1177/src/Bramble.jl
WALK_PATCHED true
EXIT 0
```

`WALK_PATCHED true` confirms the nested loops were the ones compiled. Reverse and forward
agree with the reference to 1.5e-16 in all three runs.

What differs between the failing run and these: the S9.1 run was in a git worktree of the
repository (`~/worktrees/Bramble/v4-4-2-s91-scratch`), these in a plain copy under `/tmp`,
and the S9.1 log lost its version line, so its Enzyme version is not recorded. The
Bramble-free reduction tried in S9.1 (a nested `CartesianIndices` tail loop with piece
ranges per line, over `Enzyme.gradient` and over `autodiff` with a `Duplicated` output,
with and without runtime activity) gives the same gradient as the flat loop, so there is no
small script either.

Draft issue (post only if the failure shows again, with the run's full log):

> **Title:** `Instruction does not dominate all uses!` in `diffejulia__replay_segment` for a
> nested `CartesianIndices` loop whose inner trip count changes per slab (reverse mode)
>
> Reverse mode over a 3D assembly whose loop nest is `for J in CartesianIndices(tail)` with an
> inner `for s in ptr[l]:(ptr[l + 1] - 1)` fails LLVM verification, then the process aborts
> (exit 134):
>
> ```
> Instruction does not dominate all uses!
>   %2728 = load i64, ptr %2727, align 8, !invariant.group !77526, !enzyme_type !490
>   %_unwrap1733 = sub i64 %2728, %2732
> ```
>
> Rewriting the outer loop as `for k in 1:length(tail); J = tail[k]` removes it. I saw it
> once and it did not repeat in three reruns of the same code, so it may depend on the order
> in which passes ran, like the `invariant.group` reports in #4153 and #4074, and #3574 has
> the same verifier message. I cannot give a small script. Do you know whether those issues
> cover this one?
>
> Versions: Julia 1.13.4, Enzyme 0.13.221, macOS arm64.
URL: not posted

## 11. New issue, Enzyme.jl: forward-mode abort at `ijl_new_task` (`_mf_run_bands!`, `_spawn_bands!`)

Workaround in Bramble: custom `EnzymeRules` forward, augmented-primal and reverse rules for
`_mf_run_bands!` (the matrix-free product's `Threads.@spawn` runner, in
`ext/BrambleEnzymeExt/threaded_rules.jl`), and the same for `_spawn_bands!` (the ghost
matrix-free runner, in `ext/BrambleEnzymeExt/threaded.jl`). Deleting the rule leaves reverse mode correct (S9.2: relative error
5.9e-16) and aborts the process in forward mode. The rule stays.

Reproducer: a `CpuThreaded` matrix-free product, forward gradient, with the three rule methods
that mention `_mf_run_bands!` deleted at run time. It needs Bramble at `f5afe98c`, Polyester
and ThreadTeams loaded (they enable Bramble's Enzyme extensions), and runs at one thread: the
abort comes from compiling the `@spawn`, not from running it.

```julia
# gpena/Bramble.jl: forward mode through a CpuThreaded matrix-free product, with the rules for
# `_mf_run_bands!` deleted (as the pins file deletes a rule). usage: julia rK.jl keep|drop
_e = mktempdir()
write(joinpath(_e, "Project.toml"), "[deps]\nEnzyme = \"7da242da-08ed-463a-9acd-ee780be4f1d9\"\n")
push!(LOAD_PATH, _e)
using Bramble, Enzyme, Random, LinearAlgebra, Polyester, ThreadTeams
using Bramble: D₋ᵧ, inner₊
println("Julia ", VERSION, ", Enzyme ", pkgversion(Enzyme), ", threads ", Threads.nthreads(), ", rules: ", ARGS[1])
flush(stdout)

if ARGS[1] == "drop"
    global n = 0
    for f in (Enzyme.EnzymeRules.forward, Enzyme.EnzymeRules.augmented_primal, Enzyme.EnzymeRules.reverse,
            Enzyme.EnzymeRules.inactive), m in collect(methods(f))
        if occursin("_mf_run_bands!", string(m.sig))
            Base.delete_method(m)
            global n += 1
        end
    end
    println("deleted ", n, " method(s)")
    flush(stdout)
end

Bramble._seed_mesh1d_rng!(1234)
Ω = mesh(domain(interval(0.0, 1.0) × interval(0.0, 1.0)), (41, 41), (false, false);
    backend = backend(policy = Bramble.CpuThreaded()))
Bramble._unseed_mesh1d_rng!()
W = gridspace(Ω)
B = randn(MersenneTwister(1234), ndofs(W), 4)
op = Bramble.matrix_free_operator(form(W, W, (U, V) -> inner₊(∇ₕ(U), ∇ₕ(V)) + innerₕ(U, D₋ᵧ(V))))
function f(p)
    u = element(W, eltype(p))
    parent(u) .= B * p
    y = zeros(eltype(p), size(op, 1))
    mul!(y, op, parent(u))
    return sum(abs2, y)
end
p0 = [0.5 + 0.3 * sin(k) for k in 1:4]
g = Enzyme.gradient(set_runtime_activity(Forward), Const(f), p0)[1]
println("forward gradient ", g)
```

Output, `julia rK.jl drop` (Julia 1.13.4, Enzyme 0.13.221, one thread; the `ijl_new_task`
call and the two `phi` types are the ones S9.2 recorded):

```text
Julia 1.13.4, Enzyme 0.13.221, threads 1, rules: drop
deleted 3 method(s)
┌ Warning: Using fallback BLAS replacements for (["dgemv_64_"]), performance may be degraded
└ @ Enzyme.Compiler ~/.julia/packages/Enzyme/5cjcV/src/compiler.jl:6597
Assertion failed: (invertedReturn->getType() == gutils->getShadowType(call.getType())), function visitCallInst, file /workspace/srcdir/Enzyme/enzyme/Enzyme/AdjointGenerator.h, line 7136.
[3031] signal 6: Abort trap: 6
EXIT 134
```

The lines Enzyme prints before the assertion name the call:

```text
 p:   %"'dual_phi29" = phi [4 x ptr addrspace(10)] , !dbg !623
 PT: [4 x ptr addrspace(10)]
 newCall:   %379 = call nonnull "enzyme_type"="{[-1]:Pointer}" ptr addrspace(10) @ijl_new_task(ptr addrspace(10) nonnull %"box::#_mf_spawn_bands!##0#_mf_spawn_bands!##1", ptr addrspace(10) nonnull %"box::GenericCondition", i64 0) #255, !dbg !575
 newCallT: ptr addrspace(10)
```

and with the rules kept (`julia rK.jl keep`) it prints a gradient and exits 0:

```text
Julia 1.13.4, Enzyme 0.13.221, threads 1, rules: keep
forward gradient [1.3376915675025526e6, 1.5892582707616836e6, 1.061093124613955e6, 703122.2331330683]
EXIT 0
```

(That run did not compare with a reference; S9.2's harness case, same rule kept, reports
forward relative error 9.1e-16 against ForwardDiff.)

Reductions tried without Bramble, all forward mode at one thread, all correct (relative error
0.0 against the analytic derivative), so none shows the abort: one `@spawn` and `wait`; an
`@sync` loop of `@spawn`; the same through a `Ref` of the arguments shared by the tasks; a
`Ref((sink, plan))` of a mutable struct and a plain struct, with a `walk` argument beside it
(a struct of four integer vectors, and a one-field named tuple). The `[4 x ptr addrspace(10)]`
phi suggests the closure's shadow holds four pointers; none of the shapes above builds a
closure with that layout. The reductions are in S9.2's scratch (`reduce_spawn.jl`) and below.

```julia
# Bramble-free attempt: forward mode through `Threads.@spawn` of a closure that captures a
# `Ref` and a struct of several arrays. usage: julia rK_red.jl <variant>
_e = mktempdir()
write(joinpath(_e, "Project.toml"), "[deps]\nEnzyme = \"7da242da-08ed-463a-9acd-ee780be4f1d9\"\n")
push!(LOAD_PATH, _e)
using Enzyme
println("Julia ", VERSION, ", Enzyme ", pkgversion(Enzyme), ", threads ", Threads.nthreads())

mutable struct Sink; y::Vector{Float64}; x::Vector{Float64}; end
struct Plan; w::Vector{Float64}; k::Int; end
struct Lines                      # four arrays, like the matrix-free walk's line table
    lines::Vector{Int}
    ptr::Vector{Int}
    lo::Vector{Int}
    hi::Vector{Int}
end

@noinline function band!(s, plan, walk, b)
    for i in b:2:length(s.x)
        s.y[i] = plan.w[1] * s.x[i]^2 + sin(s.x[i]) + walk.lines[1] * 0
    end
    return nothing
end
@noinline function spawned!(shared::Base.RefValue, walk, b::Int)
    s, plan = shared[]
    band!(s, plan, walk, b)
    return nothing
end
@noinline function spawn_bands!(s, plan, walk, nbands::Int)
    shared = Ref((s, plan))
    @sync begin
        for b in 2:nbands
            Threads.@spawn spawned!(shared, walk, b)
        end
        band!(s, plan, walk, 1)
    end
    return nothing
end

lines4() = Lines([1], [1], [1], [1])
function lines_struct(x)
    y = similar(x)
    spawn_bands!(Sink(y, x), Plan([1.0], 2), lines4(), 2)
    return sum(y)
end
function lines_tuple(x)
    y = similar(x)
    spawn_bands!(Sink(y, x), Plan([1.0], 2), (lines4().lines, lines4().ptr, lines4().lo, lines4().hi), 2)
    return sum(y)
end
function lines_nothing(x)
    y = similar(x)
    spawn_bands!(Sink(y, x), Plan([1.0], 2), (lines = [1],), 2)
    return sum(y)
end

fn = getfield(Main, Symbol(ARGS[1]))
x = collect(range(0.1, 1.0; length = 16)); dx = ones(16)
ref = sum(2 .* x .+ cos.(x))
d = Enzyme.autodiff(Forward, fn, Duplicated(x, dx))[1]
println("RESULT ", ARGS[1], " forward d=", d, " ref=", ref, " relerr=", abs(d - ref) / abs(ref))
```

(Variants run: `lines_struct` and `lines_nothing`, both `RESULT ... forward d=30.724570961239742
ref=30.724570961239742 relerr=0.0`. The `lines_tuple` variant of the file is broken, not a
result: it indexes `.lines` on a tuple.)

Draft issue:

> **Title:** Forward mode aborts at `ijl_new_task` on `invertedReturn->getType() ==
> gutils->getShadowType(call.getType())` (`AdjointGenerator.h` line 7136)
>
> Forward-mode differentiation of a function that runs `@sync` and `Threads.@spawn` of a
> closure aborts the process with an assertion failure on that condition, at the
> `ijl_new_task` call. The shadow of the call is a `[4 x ptr addrspace(10)]` phi and the
> rewritten call (`ejl_enz_runtime_newtask_fwd`) returns a single `ptr addrspace(10)`. Reverse mode through
> the same code works. A hand-written forward rule for the function that holds the spawn
> makes the abort go away.
>
> A single `@spawn`, an `@sync` loop, a shared `Ref` of the arguments, and a `Ref` of a
> mutable struct beside a struct of four vectors all differentiate correctly in forward
> mode, so I could not get the abort from Enzyme alone. The failing code is the
> `CpuThreaded` matrix-free product of Bramble (a package I maintain), run as above. Can you
> say what shape of task closure gives a four-pointer shadow, so I can reduce further?
>
> The same assertion is open in #3529, there for a `deepcopy` call (line 6491 in that
> report); I do not know if the two share a cause.
>
> Versions: Julia 1.13.4, Enzyme 0.13.221, macOS arm64.

URL: https://github.com/EnzymeAD/Enzyme.jl/issues/4190 (posted 2026-12-11)

## 12. New issue, Enzyme.jl: batch reverse fails LLVM verification through `@threads :static` ("Store operand must be a pointer", #1179)

Workaround in Bramble: custom `EnzymeRules` for the `@threads :static` runners
(`_static_for!`, `_static_scatter_for!`, the band-colour family, `_kron_fused!`) and for
`_threaded_bands_ref!`, the `Ref` wrapper of #1179 around the bilinear sweep's band runner
(`src/assembly/bilinear_sweep.jl`, rules in `ext/BrambleEnzymeExt/threaded_rules.jl`).
Without them reverse and forward at width 1 differentiate correctly, and the batch modes
(`ReverseSplitWidth`, `BatchDuplicated` forward) abort the process in LLVM verification
(addendum of [1281_threaded_rules.md](1281_threaded_rules.md)). The rules stay.

Reproducer, Enzyme only: a `Threads.@threads :static` loop whose closure captures two arrays
and a scalar, differentiated in reverse mode at width 2 (`BatchDuplicated`). The abort comes
from compiling the derivative, so it shows at one thread as well as at two. With `single` the
same function at width 1 gives the right gradient.

```julia
# Batch reverse (width 2) through a `Threads.@threads :static` loop whose closure captures
# two arrays and a scalar. usage: julia r12.jl [batch|single]
using Enzyme, InteractiveUtils
mode = isempty(ARGS) ? "batch" : ARGS[1]
versioninfo()
println("Enzyme ", pkgversion(Enzyme), ", threads ", Threads.nthreads(), ", mode: ", mode)
flush(stdout)

@noinline function run!(y, x, c)
    Threads.@threads :static for i in eachindex(x)
        y[i] = c * x[i]^2 + sin(x[i])
    end
    return nothing
end
function g!(out, x, c)
    y = similar(x)
    run!(y, x, c)
    out[1] = sum(y)
    return nothing
end

x = collect(range(0.1, 1.0; length = 16))
c = 1.5
ref = 2c .* x .+ cos.(x)
if mode == "batch"
    dxs = (zero(x), zero(x))
    Enzyme.autodiff(set_runtime_activity(Reverse), Const(g!), Const,
        BatchDuplicated(zeros(1), ([1.0], [2.0])), BatchDuplicated(copy(x), dxs), Const(c))
    println("RESULT batch relerr ", maximum(abs, dxs[1] .- ref) / maximum(abs, ref), " ",
        maximum(abs, dxs[2] .- 2 .* ref) / maximum(abs, ref))
else
    dx = zero(x)
    Enzyme.autodiff(set_runtime_activity(Reverse), Const(g!), Const,
        Duplicated(zeros(1), [1.0]), Duplicated(copy(x), dx), Const(c))
    println("RESULT single relerr ", maximum(abs, dx .- ref) / maximum(abs, ref))
end
```

Output, `julia --threads=2 r12.jl` (Julia 1.13.4, Enzyme 0.13.221; `--threads=1` prints the
same two lines and aborts the same way). Enzyme dumps the function after the store; the
store is the closure's shadow, a width-2 array of the closure's fields, written to the
`[2 x ptr addrspace(10)]` of the two shadow boxes as though it were one pointer:

```text
Julia Version 1.13.4
Commit c1ac32ab733 (2026-11-13 17:30 UTC)
Build Info:
  Official https://julialang.org release
Platform Info:
  OS: macOS (arm64-apple-darwin27.2.0)
  CPU: 8 × Apple M2
  WORD_SIZE: 64
  LLVM: libLLVM-20.1.8 (ORCJIT, apple-m2)
  GC: Built with stock GC
Threads: 2 default, 1 interactive, 1 GC (on 8 virtual cores)
Environment:
  JULIA_NUM_PRECOMPILE_TASKS = 1
  JULIA_NUM_GC_THREADS = 1
Enzyme 0.13.221, threads 2, mode: batch
Store operand must be a pointer.
  store [2 x [1 x { ptr addrspace(10), ptr addrspace(10), double, [1 x i64] }]] %53, [2 x ptr addrspace(10)] %3, align 8, !dbg !4577
LLVM ERROR: function failed verification (4)
[45146] signal 6: Abort trap: 6
EXIT 134
```

and at width 1 (`julia --threads=2 r12.jl single`) it exits 0 with the analytic gradient:

```text
(same header)
Enzyme 0.13.221, threads 2, mode: single
RESULT single relerr 1.2543821727143855e-16
EXIT 0
```

Two variants of the same loop differentiate correctly at width 2 (relative error 1.3e-16
and 2.5e-16 for the two lanes): the captures behind one `Ref((y, x, c))` unpacked inside the
loop body, and behind a `Ref` of a struct holding the arrays, the scalar and a `Bool`. In
Bramble the `Ref` wrappers of #1179 do not help: batch reverse through them aborts with the
same message (1281_threaded_rules.md addendum). Batch forward (`BatchDuplicated`, width 2)
through the reproducer's loop is correct, both lanes equal to the analytic directional
derivatives, so the forward abort the addendum records is not reduced.

Related upstream, not a duplicate: EnzymeAD/Enzyme.jl#778 (closed) is the same LLVM message
for `BatchDuplicated`, with complex numbers and no threaded loop.

Draft issue:

> **Title:** Batch reverse mode fails LLVM verification ("Store operand must be a pointer")
> through `Threads.@threads :static`
>
> Reverse mode at width 2 (`BatchDuplicated`) of a function that runs a
> `Threads.@threads :static` loop aborts the process in LLVM verification with
> "Store operand must be a pointer", then `LLVM ERROR: function failed verification (4)`.
> The failing store writes `[2 x [1 x { ptr, ptr, double, [1 x i64] }]]`, the shadow of the
> loop's closure (two arrays, a scalar and the range), into the `[2 x ptr addrspace(10)]`
> of the two shadow boxes, as if that were a single pointer. The same call at width 1
> gives the right gradient, and so does width 2 once the captures sit behind a `Ref`
> unpacked in the loop body. The abort happens at compile time and shows at one thread.
>
> Reproducer above (Enzyme only). Forward mode at width 2 through the same loop gives the
> right derivatives. The same message appeared in #778 (`BatchDuplicated` with complex
> numbers, closed); I found no issue for the `@threads :static` case.
>
> Versions: Julia 1.13.4, Enzyme 0.13.221, macOS arm64.

URL: https://github.com/EnzymeAD/Enzyme.jl/issues/4192 (posted 2026-12-12)
