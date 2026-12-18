# Upstream draft for #1506

One new Enzyme.jl issue, posted 2026-12-12. It reduces the #1506 failure (a reverse gradient through
`deepcopy(op)` of a `MatrixFreeOperator`) to Enzyme alone, in the form of
[1281_upstream.md](1281_upstream.md).

Versions of the run quoted here: Julia 1.13.4, Enzyme 0.13.221, macOS arm64, one thread
(`--threads=1`). The reproducer ran in a temporary environment holding only Enzyme, with
Bramble's Manifest, so the only package code in it is Enzyme's.

## 1. New issue, Enzyme.jl: reverse `deepcopy` rule fails on a `MixedDuplicated` struct

Bramble works around it (gpena/Bramble.jl#1506): `MatrixFreeOperator` is a `mutable struct`,
so Enzyme annotates it `Duplicated`, the shadow is an operator, and Enzyme's own `deepcopy` rule
accumulates into it. Reverse gradients through `deepcopy(op)` then match ForwardDiff under all
four policies. As an immutable, its form holds the active scalar by value beside mutable
buffers, and Enzyme annotates it `MixedDuplicated`. A rule for `deepcopy` on
`Annotation{<:MatrixFreeOperator}` that unwraps `x.dval` runs without error but returns the
gradient 0.0: Enzyme calls a rule with a `Duplicated` return and a bare shadow, and the
downstream scalar adjoint is dropped. The fix that removes the need for this belongs in Enzyme's own rule.

Found in Bramble: `DI.gradient` with `AutoEnzyme(; mode = set_runtime_activity(Reverse))` of
`p -> sum(abs2, deepcopy(matrix_free_operator(form(...p[1]...))) * x)` throws `MethodError: no
method matching accumulate_into(::Base.RefValue{MatrixFreeOperator…})` under every policy.
Forward mode matches ForwardDiff. Reduced to Enzyme only: an immutable struct holding a
`Float64` and a `Vector{Float64}`, copied with `deepcopy` inside the differentiated function.

Reproducer:

```julia
using Enzyme, InteractiveUtils
versioninfo()
println("Enzyme ", pkgversion(Enzyme))

struct S                      # immutable: an active Float64 beside a mutable buffer
    a::Float64
    v::Vector{Float64}
end
mutable struct M              # control: the same fields, mutable
    a::Float64
    v::Vector{Float64}
end

println("guess_activity(S, Reverse) = ", Enzyme.guess_activity(S, Reverse))
println("guess_activity(M, Reverse) = ", Enzyme.guess_activity(M, Reverse))

use(t) = t.a * sum(t.v)
loss_copy(p) = use(deepcopy(S(p[1], [1.0, 3.0])))     # d/dp = 4
loss_plain(p) = use(S(p[1], [1.0, 3.0]))              # control: no deepcopy
loss_mutable(p) = use(deepcopy(M(p[1], [1.0, 3.0])))  # control: mutable struct

function report(label, thunk)
    r = try
        "ok " * repr(thunk())
    catch e
        fr = [f for f in stacktrace(catch_backtrace()) if occursin("internal_rules", string(f.file))]
        string(nameof(typeof(e)), ": ", first(sprint(showerror, e), 130),
            isempty(fr) ? "" : "  [at $(first(fr).func) $(basename(string(first(fr).file))):$(first(fr).line)]")
    end
    println(label, " -> ", replace(r, '\n' => ' '))
end

for (name, mode) in (("Reverse", Reverse), ("set_runtime_activity(Reverse)", set_runtime_activity(Reverse)))
    report("gradient($name, loss_plain, [2.0])", () -> Enzyme.gradient(mode, Const(loss_plain), [2.0]))
    report("gradient($name, loss_mutable, [2.0])", () -> Enzyme.gradient(mode, Const(loss_mutable), [2.0]))
    report("gradient($name, loss_copy, [2.0])", () -> Enzyme.gradient(mode, Const(loss_copy), [2.0]))
end

# The struct as the argument, annotated by hand: MixedDuplicated, its shadow a Ref.
s = S(2.0, [1.0, 3.0])
report("autodiff(Reverse, s -> use(deepcopy(s)), Active, MixedDuplicated(s, Ref(make_zero(s))))",
    () -> autodiff(Reverse, Const(s -> use(deepcopy(s))), Active, MixedDuplicated(s, Ref(make_zero(s)))))
```

Output, Julia 1.13.4, Enzyme 0.13.221, one thread (the error messages are cut at 130
characters by the script):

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
Threads: 1 default, 0 interactive, 1 GC (on 8 virtual cores)
Environment:
  JULIA_NUM_PRECOMPILE_TASKS = 1
  JULIA_NUM_GC_THREADS = 1
Enzyme 0.13.221
guess_activity(S, Reverse) = MixedDuplicated{S}
guess_activity(M, Reverse) = Duplicated{M}
gradient(Reverse, loss_plain, [2.0]) -> ok ([4.0],)
gradient(Reverse, loss_mutable, [2.0]) -> ok ([4.0],)
gradient(Reverse, loss_copy, [2.0]) -> MethodError: MethodError: no method matching accumulate_into(::Base.RefValue{S}, ::IdDict{Any, Any}, ::S, ::S, ::Val{false}) The function `accu  [at reverse core.jl:359]
gradient(set_runtime_activity(Reverse), loss_plain, [2.0]) -> ok ([4.0],)
gradient(set_runtime_activity(Reverse), loss_mutable, [2.0]) -> ok ([4.0],)
gradient(set_runtime_activity(Reverse), loss_copy, [2.0]) -> MethodError: MethodError: no method matching accumulate_into(::Base.RefValue{S}, ::IdDict{Any, Any}, ::S, ::S, ::Val{true}) The function `accum  [at reverse core.jl:359]
autodiff(Reverse, s -> use(deepcopy(s)), Active, MixedDuplicated(s, Ref(make_zero(s)))) -> MethodError: MethodError: no method matching accumulate_into(::Base.RefValue{S}, ::IdDict{Any, Any}, ::S, ::S, ::Val{false}) The function `accu  [at reverse core.jl:359]
```

The fix site is the `deepcopy` rule in `src/internal_rules/core.jl` (Enzyme 0.13.221,
`EnzymeRules.augmented_primal` and `EnzymeRules.reverse` for `Base.deepcopy`). For a
`MixedDuplicated` argument, `x.dval` is a `Base.RefValue{S}`, and `reverse` passes it to
`accumulate_into` as if it were an `S`.

Related upstream, neither a duplicate: EnzymeAD/Enzyme.jl#3638 (open) is the same
`MixedDuplicated` constructor mismatch, reached through `make_zero` on an `Any` field; its
text says the runtime rules want a `Base.RefValue{T}` shadow for such an immutable.
EnzymeAD/Enzyme.jl#3212 (closed) was the `deepcopy` rule's `accumulate_into` for a `Tuple`
field of a mutable struct. EnzymeAD/Enzyme.jl#3240 (closed) was the same rule's
`augmented_primal` returning an unstable type for a `Duplicated{Any}`.

Draft issue:

> **Title:** Reverse `deepcopy` rule throws `no method matching accumulate_into` on a
> `MixedDuplicated` immutable struct
>
> Reverse mode through `deepcopy` of an immutable struct that holds an active `Float64` beside
> a `Vector{Float64}` throws a `MethodError` from the `deepcopy` rule's `reverse`. Enzyme
> annotates such a struct `MixedDuplicated`, so its shadow is a `Base.RefValue{S}`, but the
> rule passes `x.dval` to `accumulate_into` as if it were an `S`. The same function without
> `deepcopy`, and the same fields in a mutable struct (`Duplicated`), both return the
> expected gradient 4.0. `set_runtime_activity` makes no difference.
>
> (script and output as above)
>
> The rule (`src/internal_rules/core.jl`, `augmented_primal` and `reverse` for
> `Base.deepcopy`) has no `MixedDuplicated` argument case: `reverse` does not unwrap `x.dval`.
> Possibly related are #3638 (the same constructor mismatch through
> `make_zero` in an `Any` field), #3212 (the rule's `accumulate_into` for a `Tuple` field) and
> #3240 (the rule's `augmented_primal` for a `Duplicated{Any}`).
>
> Versions: Julia 1.13.4, Enzyme 0.13.221, macOS arm64.

URL: https://github.com/EnzymeAD/Enzyme.jl/issues/4191 (posted 2026-12-12)
