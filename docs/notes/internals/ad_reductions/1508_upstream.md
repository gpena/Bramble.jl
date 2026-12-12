# Upstream draft for #1508 (S3)

One comment on an Enzyme.jl issue already open, posted 2026-12-12. It reports the #1508 failure
(reverse mode through `constrained` on a three-component composite) under
EnzymeAD/Enzyme.jl#3701, whose assertion and mechanism it shares, in the form of
[1281_upstream.md](1281_upstream.md).

Versions of the runs quoted here: Julia 1.13.4, Enzyme 0.13.221, macOS arm64, one thread
(`--threads=1`), Bramble at the v4-4-2-enzyme-followups branch before the workaround.

## 1. EnzymeAD/Enzyme.jl#3701: `Illegal address space propagation` at a phi over a promoted tuple

Workaround in Bramble: the index sets of the composite closure (kept points, fixed mask,
ghost points, relation names, owning components) moved out of `_composite_closure` into
`_composite_structure` (`src/assembly/ghost_closure_solve.jl`), which
`ext/BrambleEnzymeExt/relations.jl` marks `EnzymeRules.inactive`. That function holds the
loop over the components that failed; it carries integers, booleans and symbols only, so
no derivative is lost. The Dirichlet values and the relation rows stay active.

Found in Bramble: `DI.gradient` with `AutoEnzyme(; mode = set_runtime_activity(Reverse),
function_annotation = Const)` of the loss below, on `W × W × W`, throws
`EnzymeInternalError` after 15 to 19 minutes of compilation (917 s, 1066 s and 1143 s in three runs,
3 GB). The same loss on `W × W` gives the ForwardDiff gradient exactly (relative error 0.0).
`code_warntype` of `_composite_closure` is concrete at two and at three components, so the
three-component code is not a type instability. Its body loops over the component tuple:

```julia
for (c, (G, offset)) in enumerate(comps)     # comps::NTuple{3, Tuple{GhostMesh, Int}}
    f = first(parts[c])                        # the reported frame: getindex, tuple.jl:33
    ...
end
```

`GhostMesh` is a mutable struct, so each element is `{ ptr addrspace(10), i64 }`. With
`Enzyme.Compiler.VERBOSE_ERRORS[] = true` the message is:

```text
Illegal address space propagation
 + rep:   %517 = getelementptr { ptr addrspace(10), i64 }, ptr addrspace(11) %516, i64 %515, !dbg !1775
 + prev:  %518 = getelementptr inbounds { ptr addrspace(10), i64 }, ptr %10, i64 %515, !dbg !1775
 + inst:  %root_phi.in = phi ptr [ %.roots.comps, %L418 ], [ %518, %L954 ]
```

and the relevant lines of the primal it printed:

```llvm
%10 = alloca [3 x { ptr addrspace(10), i64 }], align 8
%24 = call noalias nonnull dereferenceable(48) ptr addrspace(10) @julia.gc_alloc_obj(ptr %23, i64 48, ...), !enzyme_fromstack !120821
...
L954:
  %516 = addrspacecast ptr addrspace(10) %24 to ptr addrspace(11)
  %517 = getelementptr { ptr addrspace(10), i64 }, ptr addrspace(11) %516, i64 %515
  %518 = getelementptr inbounds { ptr addrspace(10), i64 }, ptr %10, i64 %515
...
  %root_phi.in = phi ptr [ %.roots.comps, %L418 ], [ %518, %L954 ]
```

The tuple's stack slot was promoted to a GC allocation (`enzyme_fromstack`). The loop's
first iteration reads the element's GC root from the constant slot `%.roots.comps` and the
later ones through a runtime index (`%518`), and one phi merges the two. Rewriting the
users of the promoted slot meets that phi with only one incoming value replaced, the case
the issue describes for its `.innerparm` slot. Two components are not safe
in general: a second `enumerate` loop over the components (`_relation_ghosts!`) fails the
same way at two components when a relation carries an active coefficient. A review of the
workaround found this; it is not reduced further, and the workaround does not cover it.

Reproducer (Bramble; an Enzyme-only reduction did not reproduce, see below):

```julia
using Bramble, Enzyme, ForwardDiff
import DifferentiationInterface as DI
using SparseArrays: SparseMatrixCSC, nonzeros

Bramble._seed_mesh1d_rng!(11)
be = backend(vector_type = Vector{Float64}, matrix_type = SparseMatrixCSC{Float64, Int},
    policy = Bramble.CpuSerial())
Ωₕ = mesh(domain(interval(0.0, 1.0) × interval(0.0, 2.0)), (7, 6), (false, false); backend = be)
Bramble._unseed_mesh1d_rng!()
W = gridspace(Ωₕ; ghosts = (:xmin, :xmax, :ymax))

f(p) = (C = constrained(W × W × W,
    u -> (:xmin => ∂ₙ(u(1)) => 0.0, :xmax => 2.0 * u(1) + ∂ₙ(u(1)) => p[1],
        :ymin => u(1) => 0.0, :ymax => ∂ₙ(u(1)) => 1.0,
        :xmin => ∂ₙ(u(2)) => 0.0, :xmax => ∂ₙ(u(2)) => 1.0,
        :ymin => u(2) => 0.0, :ymax => ∂ₙ(u(2)) => 0.5,
        :xmin => ∂ₙ(u(3)) => 0.0, :xmax => ∂ₙ(u(3)) => 1.0,
        :ymin => u(3) => 0.0, :ymax => ∂ₙ(u(3)) => 0.5));
    (E, d) = Bramble.closure(C); sum(abs2, nonzeros(E)) + sum(abs2, d))

ref = DI.gradient(f, DI.AutoForwardDiff(), [1.3])
Enzyme.Compiler.VERBOSE_ERRORS[] = true
DI.gradient(f, DI.AutoEnzyme(; mode = Enzyme.set_runtime_activity(Enzyme.Reverse),
    function_annotation = Enzyme.Const), [1.3])   # EnzymeInternalError
```

Enzyme-only attempts, all of which pass at N = 2, 3 and 4 under
`set_runtime_activity(Reverse)`: a tuple of `(BitVector, Vector{Float64})` pairs read by a
runtime index in a loop; the same with four-vector tuples built by a `@noinline` function;
and a loop `for (c, (G, off)) in enumerate(comps)` over `(mutable struct, Int)` pairs,
`comps` passed `Const`, `Duplicated`, or built inside the differentiated function. None
promoted the tuple's slot, so the phi above never formed.

Posted without the Bramble reproducer, the Bramble names and the workaround's location: the IR excerpt, the mechanism and the Enzyme-only attempts only.
URL: https://github.com/EnzymeAD/Enzyme.jl/issues/3701#issuecomment-7640384105 (posted 2026-12-12)
