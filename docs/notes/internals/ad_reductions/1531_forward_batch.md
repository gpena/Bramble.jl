# #1531: Enzyme forward asserts in its ABI wrapper on a large by-value tuple at batch width 9

Reduction of gpena/Bramble.jl#1531 (forward mode through `kronecker_operator` of a form with
33 `Ref`-scaled terms, 17 parameters). The reproducer is `1531_forward_batch.jl`, next to
this note. It needs nothing from Bramble.

Reproduces: `julia --startup-file=no --project=test --threads=1
docs/notes/internals/ad_reductions/1531_forward_batch.jl` from the repository root prints one
line per batch width, `RED1531|<width>|<ok or the error's first line>|<seconds>`. Width 4 is
`ok` (470 s); width 9 is `AssertionError: isboxed == GPUCompiler.deserves_argbox(T)` (622 s).
Total 1094 s and 2.1 GB peak, default optimisation. The exit status is 0 whatever Enzyme does,
so a fixed Enzyme shows as `ok` on the width-9 line.

Fix site: Enzyme upstream, `create_abi_wrapper` (Enzyme `src/compiler.jl:3809`, the
`BatchDuplicated` argument branch), reported as EnzymeAD/Enzyme.jl#4222. No Bramble change
removes it (see "Moving the call").

Workaround: a batch of 4 or fewer, `Enzyme.gradient(set_runtime_activity(Forward), Const(f),
x; chunk = Val(4))`. DifferentiationInterface picks 9 for 17 parameters, so a caller going
through it gets the assertion and Bramble cannot change the width.

Enzyme: 0.13.221, the newest registered on 2026-12-13 (Julia 1.13.4, macOS arm64, 1 thread).

## What fails

Bramble's form is 16 `Ref`-scaled copies of `inner₊(∇ₕ(U), ∇ₕ(V))` (two terms each) and one
`Ref`-scaled `innerₕ(U, V)`: 33 terms, built inside the differentiated function on a
non-uniform 9 by 8 2D mesh under `CpuSerial`, with `sum(abs2,
nonzeros(SparseMatrixCSC(kronecker_operator(form))))` as the scalar. Every run is
`Enzyme.gradient(set_runtime_activity(Forward), Const(f), x; chunk = Val(width))` against
ForwardDiff:

| Form | Parameters | Batch width | Result |
|---|---|---|---|
| 33 terms | 2 | 2 | passes, 226 s (`-O1`) |
| 33 terms | 17 | 4 | passes, 441 s, 2.65 GB (`-O1`); 436 s (default `-O`) |
| 33 terms | 17 | 9 | `AssertionError: isboxed == GPUCompiler.deserves_argbox(T)` (`-O1`); the same after 560 s, 3.3 GB (default `-O`) |
| 33 terms | 17 | 17, Enzyme's default | `LLVM.LLVMException` (the comment on #1531; not rerun) |
| 9 terms | 17 | 17 | passes, 47 s, 2.2 GB (`-O1`) |

Width 1 also passes (the comment on #1531). So it takes many terms and a wide batch together,
not the width alone as the comment says: 9 terms go through at width 17, 33 stop at 9.

The assertion is raised while Enzyme compiles, before any derivative runs. The width-9 trace:

```text
AssertionError: isboxed == GPUCompiler.deserves_argbox(T)
 [1] create_abi_wrapper(enzymefn, TT, rettype, actualRetType, Mode, augmented, width = 9, ...)
     Enzyme/src/compiler.jl:3809
 ...
 [16] runtime_generic_fwd(::Type{Val{(false, true, false, ...)}}, ::Val{true}, ::Val{false},
      ::Val{9}, ::Val{@NamedTuple{...}}, ::Type{Bramble.KroneckerLinearOperator{...}}, ...)
     Enzyme/src/rules/jitrules.jl:377
 [17] _kron_build        src/assembly/kronecker.jl:730
```

## Where

Line 3809 is in the argument loop of `create_abi_wrapper`:

```julia
isboxed = GPUCompiler.deserves_argbox(source_typ)          # source_typ = eltype(T)
...
elseif T <: Duplicated || T <: DuplicatedNoNeed || T <: BatchDuplicated || ...
    if inline_roots_type(source_typ) != 0
        @assert isboxed == GPUCompiler.deserves_argbox(T)  # compiler.jl:3809
```

`T` is the annotation, `BatchDuplicated{X, 9}`, and `source_typ` is `X`, the type of the
argument. The assertion says the annotation and the value it wraps are boxed alike, and it
fails when they are not. The annotation holds ten copies of `X`. GPUCompiler's
`deserves_argbox` is `!deserves_stack`, which mirrors Julia's `jl_datatype_isinlinealloc`;
the comment there says it boxes immutables with GC pointers whose field descriptors need 32
bits. So the width would matter only once `X` is large, which fits 9 terms passing at width
17. That reading was not confirmed: the numbers under "Reduction" move the thresholds with the
size of `X`, but not by size alone.

The call that reaches it is `runtime_generic_fwd` on the `KroneckerLinearOperator`
constructor at `kronecker.jl:730`. The constructor is a dynamic call: `typeof(terms)` is a
tuple of 33 `KroneckerTerm`s made from a `Vector{Any}`, so its type is not inferred, and
Enzyme calls it through its runtime rule with the terms tuple, which holds pointers (`Ref`
scales, factor arrays), as an argument by value.

## Moving the call

Building the operator through a function that takes the `Vector{Any}` and the tuple type, so
that no dynamic call passes the terms by value (the plan's `vctor` prototype), gets past the
constructor. The same assertion fires one dynamic call later, on `SparseMatrixCSC(K)` in the
caller (`vctor_ref33_c9.log`). The operator holds its terms inline, so every dynamic call
taking it has the same argument. A Bramble fix would have to keep the operator out of every
dynamic call, and `SparseMatrixCSC`, `mul!` and user code all make one, so there is none.

## Reduction

The script is the end of this list.

1. `mwe1531.jl` (the plan's first attempt): a dynamic call of a constructor that takes a
   33-tuple of pointer-holding immutables by value, terms of six words each, all one type
   (about 1.6 KB in all). Passes at widths 2 and 9 (71 s and 88 s).
2. A second try with fields of the operator's kind (sparse and diagonal factors, a mesh, a
   policy) stopped on an `IllegalTypeAnalysisException` in its own `Vector{Any}` build,
   before reaching the wrapper. Not pursued.
3. The first attempt with 24 numbers of padding per term, 240 bytes, 33 terms, 7.9 KB
   (`-O1`, one run each): width 4 passes (468 s), width 9 asserts (618 s). Same at default
   `-O`: 470 s and 622 s. This is the script: one term type, no mesh and no Bramble, so the
   four term types of Bramble's operator are not needed.
4. Four terms of 2048 bytes (8.2 KB, `-O1`, one run each): width 4 already asserts (66 s) and
   width 9 ends in `LLVM error: ; ModuleID = 'start'` (71 s). So the argument's size is what
   moves the failure, and the assertion sits next to the LLVM error that 33 terms give at
   width 17, but the thresholds are not a function of the total size alone.

## Newer Enzyme

The General registry lists 0.13.221 as the newest Enzyme release (0.13.217 to 0.13.221 are
the last five, none yanked; checked on 2026-12-13 after a registry update). Nothing newer
exists to rerun on. When one appears, run the reproducer in a temporary environment with it
and update the width-9 line here.

## Commands run

The Bramble form ran through `kre_check.jl`'s `:ref33`, `:ref33w2` and `:ref9w17` cases of the
plan's probes (`.claude/scripts/julia_slot.sh 1`, `--optimize=1`, `--threads=1`, worktree at
e27f8bff, logs in `~/.cache/kre1530/`). The Bramble form at default optimisation, widths 4
and 9, took 436 s and 560 s. The reproducer ran as
`julia_slot.sh 1 julia --startup-file=no --project=test --threads=1
docs/notes/internals/ad_reductions/1531_forward_batch.jl`: 470 s and 622 s, 1094 s wall,
2.1 GB maximum resident set size.

## Upstream report

Filed as EnzymeAD/Enzyme.jl#4222 on 2026-12-13, with this text.

Title: `create_abi_wrapper` asserts `isboxed == GPUCompiler.deserves_argbox(T)` in forward
mode for a dynamic call with a large tuple of pointer-holding structs at batch width 9

Forward mode with a batch width of 9 fails to compile when a dynamic call takes, by value, a
struct that holds a tuple of 33 immutables with GC pointers (240 bytes each). Width 4 works.
The failure is an assertion in `create_abi_wrapper` (`src/compiler.jl:3809`, the
`BatchDuplicated` argument branch):

```text
AssertionError: isboxed == GPUCompiler.deserves_argbox(T)
```

The call comes from `runtime_generic_fwd`: `Op{typeof(terms)}(terms, n)` has a type that is
not inferred, so Enzyme uses its runtime rule, and the argument `terms` is 33 `Term`s. I
found it in a package (Bramble.jl, gpena/Bramble.jl#1531) where this is a struct built inside
the differentiated function, at width 9 because DifferentiationInterface picks that for 17
parameters. At width 17, Enzyme's default, the same form ends in an `LLVM.LLVMException`, which I
did not rerun for this report.

Reproducer, no dependencies beyond Enzyme (about 8 to 10 minutes of compile time per width,
under 3 GB):

```julia
using Enzyme

const NTERMS = 33
const NPARAMS = 17
const PAD = 24

struct Term{S, V}
    scales::S
    a::V
    b::V
    c::V
    d::V
    pad::NTuple{PAD, Float64}
    flag::Bool
end

struct Op{T <: Tuple}
    terms::T
    n::Int
    function Op{T}(terms, n) where {T <: Tuple}
        n == length(terms) || error("size")
        return new{T}(terms, n)
    end
end

@noinline function total(K::Op)
    s = 0.0
    for k in 1:K.n
        t = K.terms[k]
        s += t.scales[1][] * t.a[1]
    end
    return s
end

function build(p)
    acc = Any[]
    for k in 1:NTERMS
        r = Ref(p[mod1(k, length(p))])
        v = [1.0 + k]
        push!(acc, Term((r,), v, v, v, v, ntuple(i -> 1.0, PAD), isodd(k)))
    end
    terms = Tuple(acc)
    K = Op{typeof(terms)}(terms, NTERMS)  # a dynamic call: `typeof(terms)` is not inferred
    return total(K)
end

x = [0.1 * k for k in 1:NPARAMS]
for width in (4, 9)
    try
        g = Enzyme.gradient(Enzyme.set_runtime_activity(Enzyme.Forward), Enzyme.Const(build), x;
            chunk = Val(width))[1]
        println(width, ": ok")
    catch e
        println(width, ": ", first(split(sprint(showerror, e), '\n')))
    end
end
```

Output, Julia 1.13.4, Enzyme 0.13.221, macOS arm64, one thread (the default optimisation
level and `--optimize=1` agree):

```text
4: ok
9: AssertionError: isboxed == GPUCompiler.deserves_argbox(T)
```

What I saw while reducing it:

- Terms of six words (48 bytes, 1.6 KB in all) pass at widths 2 and 9, so the size of the
  argument matters. With 24 padding numbers (240 bytes) width 9 fails; with four terms of
  2048 bytes (8.2 KB in all) width 4 fails with the same assertion and width 9 with
  `LLVM error: ; ModuleID = 'start'`.
- In the package, building the struct through a function that avoids the dynamic constructor
  call only moves the same assertion to the next dynamic call that takes the struct.
- My guess, unchecked: `source_typ` is `Op{...}`, which is not boxed, but `T` is
  `BatchDuplicated{Op{...}, 9}`, ten copies of it, which `deserves_argbox` boxes (GPUCompiler's
  comment on `deserves_stack` says it boxes immutables with GC pointers whose field
  descriptors need 32 bits).
- In the package, reverse mode on the same form works. I did not run the reproducer in
  reverse.

Workaround: `chunk = Val(4)` or smaller.
