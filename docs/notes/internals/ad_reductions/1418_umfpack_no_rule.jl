# Reproducer for Bramble issue #1418. Reverse-mode Enzyme through a sparse `A \ b` with a
# non-symmetric `A` throws `EnzymeNoDerivativeError` on UMFPACK's `umfpack_dl_defaults`
# ("No augmented forward pass found"). Bramble is not involved; the call is SparseArrays'.
# The test that pins this is `loss_no_rule` in test/ext/chainrules_enzyme_ext.jl. It cites
# Bramble issue #1135 and EnzymeAD/Enzyme.jl#3961, both closed. Those were about the
# CHOLMOD path (symmetric positive definite `A`), where Enzyme 0.13.218 aborted in LLVM's
# verifier. This file uses a non-symmetric `A`, so `\` takes the LU path.
#
# Run from the repository root:
#
#     julia --project=. --threads=1 --optimize=1 --check-bounds=auto \
#         docs/notes/internals/ad_reductions/1418_umfpack_no_rule.jl
#
# Enzyme is not a dependency of the root project, so it is loaded from a temporary
# environment, the way the test harness does.
#
# The last expression is `(error, issue)`: the text of the exception Enzyme throws, and
# the URL of an open upstream issue that covers it, or "none found".
#
# Upstream searches, run 2026-12-02 against EnzymeAD/Enzyme.jl:
#   `gh search issues umfpack`                          #3961 (closed, CHOLMOD abort) only
#   `gh search issues "sparse solve"`                   no hits
#   `gh search issues "No augmented forward pass"`      open hits only on GPU, FFTW, LAPACK
#                                                       `getrf!`, `inv`: none about sparse
#   `gh search issues "sparse lu"`, "umfpack_dl_defaults", "lu factorization"  no sparse hit
#   `gh search issues sparse --state open`              #2319 (complex sparse `\`, CHOLMOD
#                                                       `AssertionError`, not UMFPACK), #2565
#                                                       (IssmMatrix `\`, same CHOLMOD assertion)
#   `gh search prs umfpack`                             no hits
# Neither open hit names UMFPACK or `EnzymeNoDerivativeError`, so it is not a duplicate.
# Filed as EnzymeAD/Enzyme.jl#4160. The draft below is the record of what was posted.
#
# Draft report:
#
#   Title: Reverse mode through a sparse LU solve `A \ b` throws "No augmented forward
#   pass found" for UMFPACK's `umfpack_dl_defaults`
#
#   Enzyme 0.13.221, Julia 1.13.4. For a non-symmetric sparse `A`, `A \ b` goes through
#   UMFPACK, and reverse mode throws `EnzymeNoDerivativeError` on `umfpack_dl_defaults`
#   instead of differentiating the solve. Forward mode and the symmetric (CHOLMOD) case are
#   not part of this report.
#
#       using Enzyme, SparseArrays
#       A = sparse([3.0 1.0; 2.0 4.0])
#       f(θ) = sum(A \ [θ, 1.0])
#       Enzyme.gradient(Enzyme.set_runtime_activity(Enzyme.Reverse), Enzyme.Const(f), 0.7)
#
#   Error (the first line is the exception type):
#
#       EnzymeNoDerivativeError:
#       No augmented forward pass found for ejlstr$umfpack_dl_defaults$@rpath/libumfpack.6.dylib
#
#   Related: #3961 and #1135 (the CHOLMOD abort, closed). Reproducer:
#   docs/notes/internals/ad_reductions/1418_umfpack_no_rule.jl in the Bramble repository.
#
# The searches above were run by hand, one query at a time. They are not exhaustive.
_e = mktempdir()
write(joinpath(_e, "Project.toml"), "[deps]\nEnzyme = \"7da242da-08ed-463a-9acd-ee780be4f1d9\"\n")
push!(LOAD_PATH, _e)
using Enzyme, SparseArrays

# Non-symmetric, not triangular: `\` factorises with LU (UMFPACK).
const A = sparse([3.0 1.0; 2.0 4.0])
solve_lu(θ) = sum(A \ [θ, 1.0])

try
    g = Enzyme.gradient(Enzyme.set_runtime_activity(Enzyme.Reverse), Enzyme.Const(solve_lu), 0.7)[1]
    (error = "no error: Enzyme returned $g", issue = "none found")
catch e
    (error = sprint(showerror, e), issue = "none found")
end
