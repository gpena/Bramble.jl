# #1625: dβ through a sparse `mul!` at β = 0 or 1

Bramble-free reduction of gpena/Bramble.jl#1625, filed upstream as EnzymeAD/Enzyme.jl#4347. The reproducer is `1625_sparse_beta.jl`, next to this note. It needs only Enzyme and the standard libraries.

Enzyme 0.13.227, Julia 1.13.5, macOS arm64, 1 thread, `--startup-file=no`.

`mul!(C, A, B, α, β)` with a sparse `A` gives `dβ = 0` when β is exactly 0 or 1. In forward mode this happens for every sparse `A`, because Enzyme has no forward rule for sparse `mul!` and SparseArrays' code drops β at those two values. In reverse mode it happens for `Adjoint` and `Transpose` of a sparse matrix, which the `SparseMatrixCSCUnion` rule does not cover. A plain `SparseMatrixCSC` is right in reverse mode. β = 0.4 is right everywhere, and so is a dense `A`.

```
SparseMatrixCSC  β=0.0  reverse dβ -0.569168  forward ẏ = y₀? false  (expected dβ -0.569168)
SparseMatrixCSC  β=1.0  reverse dβ -0.569168  forward ẏ = y₀? false  (expected dβ -0.569168)
SparseMatrixCSC  β=0.4  reverse dβ -0.569168  forward ẏ = y₀? true  (expected dβ -0.569168)
Adjoint          β=0.0  reverse dβ 0.0  forward ẏ = y₀? false  (expected dβ -0.569168)
Adjoint          β=1.0  reverse dβ 0.0  forward ẏ = y₀? false  (expected dβ -0.569168)
Adjoint          β=0.4  reverse dβ -0.569168  forward ẏ = y₀? true  (expected dβ -0.569168)
Transpose        β=0.0  reverse dβ 0.0  forward ẏ = y₀? false  (expected dβ -0.569168)
Transpose        β=1.0  reverse dβ 0.0  forward ẏ = y₀? false  (expected dβ -0.569168)
Transpose        β=0.4  reverse dβ -0.569168  forward ẏ = y₀? true  (expected dβ -0.569168)
```

No release from v0.12.36 to 0.13.227 has a forward rule for sparse `mul!` or a rule for the wrappers.

In Bramble this reaches `RankOneUpdate` at α ≠ 0 through `_rank_one_mul!` (src/assembly/rank_one.jl).

Command: `julia --startup-file=no --project=<env with Enzyme> 1625_sparse_beta.jl`
