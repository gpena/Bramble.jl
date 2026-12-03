# Reproducer for Bramble issue #1418, the global-read site of
# test/ext/enzyme_polyester_ext.jl (`_reach_case(q, pol, Val(:global))`). Bramble is not
# involved. A function that is not inlined and reads an array through a global `Ref`, where
# the caller stored it, gets a zero derivative from Enzyme, without an error. Inlined, the
# same loop is right.
#
# Context in Bramble, measured 2026-12-02 at one thread: the test's sweep kernel
# `i -> (GV[]::Vector{eltype(p)})[i]^2`, with `GV[] = v` set by the caller, gives the right
# gradient under `CpuSerial` and zeros under `CpuPolyester`, reverse and forward. The
# `CpuPolyester` rule differentiates each slab in its own Enzyme call, so the kernel's read
# of `GV` sits behind a call boundary, like the `@noinline` read below. A kernel that
# captures `v` instead is right under both policies.
#
# The Enzyme docs (api.md, faq.md, index.md) say nothing about globals, so the zero is not
# documented behaviour. Runtime activity does not change it.
#
# Upstream searches, run 2026-12-02 with `gh search issues --repo EnzymeAD/Enzyme.jl`:
#   "global zero gradient", "global variable inactive", "noinline global", "Ref{Any} global",
#   "non-inlined global", "zero gradient global Ref", "global constant shadow",
#   "global shadow custom rule", "custom rule global variable", "nested autodiff global",
#   "global Ref shadow", "shadow global"                       no hits
#   "global Ref"          #203 (closed 2022, a `const` global `Ref` internalised), #3276
#                         (closed, Float32 zero-init)
#   "global variable"     #1882 (closed, zero gradient with a non-const global scalar),
#                         #1313 (closed, mixed activity with a global problem), #2194 and
#                         #2706 (open, unrelated)
#   "globals"             #4132, #4043, #3269 (open, unrelated)
# Reported as a comment on EnzymeAD/Enzyme.jl#635. The draft below is the record of what
# was posted.
#
# Draft report:
#
#   Title: Silent zero derivative through an array stored in a global `Ref` and read in a
#   non-inlined function
#
#   Enzyme 0.13.221, Julia 1.13.4. A caller stores an array `v` in a global `Ref`, then
#   calls a `@noinline` function that writes `v[i] = GA[][i]^2`. Enzyme returns a zero
#   derivative with no error, in `Reverse`, in `Reverse` with runtime activity and in
#   `Forward` with runtime activity, for `Ref{Any}` and for `Ref{Vector{Float64}}`. Mark
#   the function `@inline` and all three are right.
#
#       using Enzyme
#       const GA = Ref{Any}(nothing)
#       @noinline function sq!(v)
#           for i in eachindex(v)
#               v[i] = (GA[]::Vector{Float64})[i]^2
#           end
#       end
#       f(p) = (v = p .* [1.0, 2.0, 3.0]; GA[] = v; sq!(v); sum(v))
#       p = [0.5, 0.7, 1.1]
#       Enzyme.gradient(Reverse, Const(f), p)[1]
#
#   Expected `2 .* p .* [1, 4, 9]` = [1.0, 5.6, 19.8]. Got [0.0, 0.0, 0.0]. The same with
#   `set_runtime_activity(Reverse)`, with `set_runtime_activity(Forward)`, and with
#   `const GT = Ref{Vector{Float64}}(Float64[])` in place of `GA`. With `@inline` on `sq!`,
#   every mode gives [1.0, 5.6, 19.8].
#
#   If globals are meant to be inactive, an error would help more than a silent zero.
#   Related, closed: #1882 (zero gradient with a non-const global), #203.
#
# Run with Enzyme in an environment on the load path (from the repository root, Enzyme
# comes from a temporary environment as the test harness does):
#
#     julia --project=. --threads=1 --startup-file=no \
#         docs/notes/internals/ad_reductions/1418_global_shadow.jl
#
# The last expression is `(ad, reference, owner)`: Enzyme's reverse gradient through the
# `@noinline` loop, the exact gradient, and `:enzyme`.
_e = mktempdir()
write(joinpath(_e, "Project.toml"), "[deps]\nEnzyme = \"7da242da-08ed-463a-9acd-ee780be4f1d9\"\n")
push!(LOAD_PATH, _e)
using Enzyme

const GA = Ref{Any}(nothing)

@noinline function sq!(v)
    for i in eachindex(v)
        v[i] = (GA[]::Vector{Float64})[i]^2
    end
end
f(p) = (v = p .* [1.0, 2.0, 3.0]; GA[] = v; sq!(v); sum(v))

# The control: the same loop inlined.
@inline function sq_inline!(v)
    for i in eachindex(v)
        v[i] = (GA[]::Vector{Float64})[i]^2
    end
end
f_inline(p) = (v = p .* [1.0, 2.0, 3.0]; GA[] = v; sq_inline!(v); sum(v))

p = [0.5, 0.7, 1.1]
reference = 2 .* p .* [1.0, 4.0, 9.0]
@assert Enzyme.gradient(Reverse, Const(f_inline), p)[1] ≈ reference
(ad = Enzyme.gradient(Reverse, Const(f), p)[1], reference = reference, owner = :enzyme)
