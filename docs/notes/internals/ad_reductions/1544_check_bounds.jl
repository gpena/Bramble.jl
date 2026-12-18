# Reproducer for gpena/Bramble.jl#1544: under `--check-bounds=yes`, Enzyme reverse mode
# throws an `EnzymeInternalError` ("Illegal GC setup in which rerooting is required") while
# differentiating `assemble` of a scalar form whose integrand is a generator sum of eight
# terms, `sum(p[k] * innerₕ(u, v) for k in 1:8)`. Seven terms differentiate correctly, and
# so do eight under `--check-bounds=auto`. The check-bounds flag is per process, so the
# script reads it from the command line it runs with.
#
# Run from the repository root, with the test environment (Enzyme is loaded from a
# temporary environment when the active one lacks it; the Manifest must hold it):
#
#     julia --startup-file=no --project=test --threads=1 --optimize=1 --check-bounds=yes docs/notes/internals/ad_reductions/1544_check_bounds.jl
#
# It runs in about three minutes. Output, one line per case:
# `RED1544|<name>|<result>|<seconds>s`. `k7` and `k8` are the seven- and eight-term sums,
# on a seeded non-uniform 2D mesh of 9 by 8 nodes. The loss is the sum of squares of the
# assembled matrix values, and the result compares Enzyme's gradient to ForwardDiff's:
# `ok <relative error>` when the relative error (maximum absolute difference over the
# maximum of the reference) is at most 1e-10, `wrong <relative error>` when it is larger,
# and the exception type's name when Enzyme throws. Under `--check-bounds=yes` `k7` reads
# `ok` and `k8` reads `EnzymeInternalError`; under `--check-bounds=auto` both read `ok`.
# Arguments pick the cases (`k7`, `k8`, or any `k<n>`); none means `k7 k8`. The exit status
# is 0 whatever Enzyme does.
if Base.find_package("Enzyme") === nothing
    let e = mktempdir()
        write(joinpath(e, "Project.toml"), "[deps]\nEnzyme = \"7da242da-08ed-463a-9acd-ee780be4f1d9\"\n")
        push!(LOAD_PATH, e)
    end
end
using Bramble, Enzyme, ForwardDiff, SparseArrays

# Each failing compile dumps about 500 MB of IR as `Could not find use of stored value`
# warnings; silence them before the first Enzyme call.
Base.CoreLogging.disable_logging(Base.CoreLogging.Warn)

function ghost_mesh(ns)
    Bramble._seed_mesh1d_rng!(11)
    be = backend(vector_type = Vector{Float64}, matrix_type = SparseMatrixCSC{Float64, Int}, policy = Serial())
    Ω = mesh(domain(interval(0.0, 1.0) × interval(0.0, 2.0)), ns, (false, false); backend = be)
    Bramble._unseed_mesh1d_rng!()
    return Ω
end
const W = gridspace(ghost_mesh((9, 8)))

# The closure is built by `eval` so the range is a literal, as a runtime `n` would make the
# term tree's type depend on a runtime value.
function loss(n)
    eval(Meta.parse("p -> sum(abs2, nonzeros(assemble(form(W, W, (u, v) -> " *
                    "sum(p[k] * innerₕ(u, v) for k in 1:$n)))))"))
end

relerr(g, ref) = maximum(abs, g .- ref) / maximum(abs, ref)

for name in (isempty(ARGS) ? ["k7", "k8"] : ARGS)
    n = parse(Int, name[2:end])
    f = Base.invokelatest(loss, n)
    p = collect(0.1:0.1:(0.1n))
    ref = Base.invokelatest(ForwardDiff.gradient, f, p)
    t = time()
    result = try
        g = Base.invokelatest(Enzyme.gradient, set_runtime_activity(Enzyme.Reverse), Enzyme.Const(f), p)
        e = relerr(only(g), ref)
        e <= 1e-10 ? "ok $e" : "wrong $e"
    catch err
        string(nameof(typeof(err)))
    end
    println("RED1544|", name, "|", result, "|", round(time() - t; digits = 1), "s")
    flush(stdout)
end
