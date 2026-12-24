# Reproducer for gpena/Bramble.jl#1599 with no Bramble in it: Enzyme's reverse mode with
# `BatchDuplicated` cannot build a struct whose type inference does not know. Here the struct
# is a closure over an untyped value. The `.md` beside this file has the cause and the fix.
#
# `batch_newstruct_widths()` returns one entry for each of the batch widths 1, 2 and 3: "ok"
# when the gradient is exact, otherwise the first line of the error. Nothing runs on
# `include`. From the repository root:
#
#     julia --startup-file=no --project=. --threads=1 -e 'include(
#         "docs/notes/internals/ad_reductions/1599_batch_newstruct.jl");
#         println(batch_newstruct_widths())'
#
# Enzyme is loaded from a temporary environment when the active one lacks it, with a copy of
# the Manifest in the working directory, which must hold it.
if Base.find_package("Enzyme") === nothing
    let e = mktempdir()
        write(joinpath(e, "Project.toml"), "[deps]\nEnzyme = \"7da242da-08ed-463a-9acd-ee780be4f1d9\"\n")
        cp(joinpath(pwd(), "Manifest.toml"), joinpath(e, "Manifest.toml"))
        push!(LOAD_PATH, e)
    end
end
using Enzyme

const UNTYPED = Any[2.0]

# `y[1] = p[1] * p[2] + b`. Inference does not know the type of `b`, so the closure's type is
# known only at run time and Enzyme builds it with `runtime_newstruct_augfwd`.
function untyped_closure!(y, p)
    b = UNTYPED[1]
    g = t -> p[1] * t + b
    y[1] = g(p[2])::Float64
    return nothing
end

# One reverse pass at batch width `W`. Lane `k` is seeded with `k`, so its gradient is
# `k * [p[2], p[1]]`.
function newstruct_width(W)
    p = [0.5, 0.25]
    dys = ntuple(k -> [Float64(k)], W)
    dps = ntuple(_ -> zero(p), W)
    mode = Enzyme.set_runtime_activity(Enzyme.Reverse)
    try
        if W == 1
            Enzyme.autodiff(mode, Enzyme.Const(untyped_closure!), Enzyme.Const,
                Enzyme.Duplicated(zeros(1), dys[1]), Enzyme.Duplicated(copy(p), dps[1]))
        else
            Enzyme.autodiff(mode, Enzyme.Const(untyped_closure!), Enzyme.Const,
                Enzyme.BatchDuplicated(zeros(1), dys), Enzyme.BatchDuplicated(copy(p), dps))
        end
    catch e
        return String(first(split(sprint(showerror, e), '\n')))
    end
    exact = all(k -> dps[k] ≈ k .* [p[2], p[1]], 1:W)
    return exact ? "ok" : "wrong: gradient differs from the exact one"
end

batch_newstruct_widths() = map(newstruct_width, (1, 2, 3))
