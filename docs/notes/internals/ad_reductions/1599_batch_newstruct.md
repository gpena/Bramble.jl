# #1599: Enzyme batch reverse cannot build a struct whose type is not inferred

Reduction of gpena/Bramble.jl#1599, with no Bramble in it. The reproducer is `1599_batch_newstruct.jl`, next to this note, and the pin is "bare: batch reverse, untyped new" in `test/ext/enzyme_upstream_pins.jl`. Bramble's block Kronecker build hits the bug (#1599), and so does #1600 as filed, on a closure over untyped globals. A struct with an inferred type, or a batch width of 1, avoids it.

Enzyme 0.13.227, Julia 1.13.5, macOS arm64, one thread. 0.13.230 has the same line in its source; it was not run. On 2026-12-24 Enzyme.jl's `main` had it too, and no upstream issue matched.

The rest of this note is the draft for upstream.

## Title

Batch reverse mode fails for a struct whose type is not inferred: `runtime_newstruct_augfwd` skips `Width - 1` arguments

## Body

Reverse mode with `BatchDuplicated` throws when the differentiated function builds a struct whose type inference does not know, here a closure over an untyped value. Width 1 works.

```julia
using Enzyme

const UNTYPED = Any[2.0]

function f!(y, p)
    b = UNTYPED[1]             # type unknown to inference
    g = t -> p[1] * t + b      # so the closure's type is known only at run time
    y[1] = g(p[2])::Float64
    return nothing
end

p = [0.5, 0.25]
for W in (1, 2, 3)
    dys = ntuple(k -> [Float64(k)], W)
    dps = ntuple(_ -> zero(p), W)
    mode = Enzyme.set_runtime_activity(Enzyme.Reverse)
    try
        if W == 1
            Enzyme.autodiff(mode, Enzyme.Const(f!), Enzyme.Const,
                Enzyme.Duplicated(zeros(1), dys[1]), Enzyme.Duplicated(copy(p), dps[1]))
        else
            Enzyme.autodiff(mode, Enzyme.Const(f!), Enzyme.Const,
                Enzyme.BatchDuplicated(zeros(1), dys), Enzyme.BatchDuplicated(copy(p), dps))
        end
        println(W, ": ", dps)
    catch e
        println(W, ": ", first(split(sprint(showerror, e), '\n')))
    end
end
```

Width 1 returns the gradient, `[0.25, 0.5]`. Widths 2 and 3 both throw

```text
TypeError: in new, expected Float64, got a value of type Nothing
```

The message depends on the field types. A closure over two `Int`s computed in the function (`m = UNTYPED_INT[1] + 1` with `const UNTYPED_INT = Any[2]`) gives `BoundsError: attempt to access NTuple{6, Int64} at index [7]` at width 2, and `NTuple{8, Int64}` at index `[9]` at width 3.

### Cause

`runtime_newstruct_augfwd` (`src/rules/typeunstablerules.jl`) calls `setup_macro_wraps` with the default `func = true`. That takes the first `Width - 1` entries of `allargs` as the shadows of a function, and a `new` has no function. Every field is then read `Width - 1` slots late, and with two fields at width 3 the last read is index 9 of 8 arguments.

### Fix

Pass `func = false`, as `runtime_tuple_augfwd` does:

```diff
 @generated function runtime_newstruct_augfwd(
 ...
     N = div(length(allargs), Width + 1)
     primargs, _, primtypes, _, _, wrapped, batchshadowargs, _, active_refs, dfns =
-        setup_macro_wraps(false, N, Width, :allargs; mixed_or_active = true)
+        setup_macro_wraps(false, N, Width, :allargs; func = false, mixed_or_active = true)
```

With that method redefined in memory, widths 1, 2 and 3 of the script return the exact gradient, and so do the `Int` closure and one over two `Float64`s at widths 2 and 3.

`runtime_newstruct_rev` must keep the default. Its leading slots are real: `body_construct_rev` reads `dfns[2]` to `dfns[Width]` for the other lanes' tapes, and with `func = false` there it throws `BoundsError: attempt to access 1-element Vector{Union{Expr, Symbol}} at index [2]`.

URL:
