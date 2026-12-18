# Reproducer for gpena/Bramble.jl#1531: Enzyme forward mode asserts in its ABI wrapper
# (`create_abi_wrapper`, Enzyme `src/compiler.jl:3809`) on a dynamic call that takes a
# large tuple of pointer-holding immutables by value, once the batch is wide enough:
#
#     AssertionError: isboxed == GPUCompiler.deserves_argbox(T)
#
# In Bramble the call is the `KroneckerLinearOperator` constructor in `_kron_build`
# (src/assembly/kronecker.jl), whose 33 terms are a tuple built from a `Vector{Any}`, and the
# batch width is the one DifferentiationInterface picks for 17 parameters. Nothing here is
# Bramble's: the types below mimic its operator, a tuple of 33 `Term`s of 240 bytes each
# (a scale `Ref`, four vectors, 24 numbers of padding that stand for the factors' integers
# and lengths, a flag) in an `Op` that holds the tuple and its size. A term of six words,
# 48 bytes, did not reproduce (see the note, "Reduction").
#
# Run from the repository root, with the test environment (Enzyme is loaded from a
# temporary environment when the active one lacks it; the Manifest must hold it):
#
#     julia --startup-file=no --project=test --threads=1 \
#         docs/notes/internals/ad_reductions/1531_forward_batch.jl [width ...]
#
# Without arguments it runs the widths 4 and 9. Each takes about 8 to 10 minutes of compile
# time and under 3 GB.
#
# Output, one line per width: `RED1531|<width>|<ok or the error's first line>|<seconds>`.
# The exit status is 0 whatever Enzyme does, so a fixed Enzyme shows as `ok` on the width-9
# line rather than as a status.
if Base.find_package("Enzyme") === nothing
    let e = mktempdir()
        write(joinpath(e, "Project.toml"), "[deps]\nEnzyme = \"7da242da-08ed-463a-9acd-ee780be4f1d9\"\n")
        push!(LOAD_PATH, e)
    end
end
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

# `f(p) = sum_k p[mod1(k, 17)] * (1 + k)`, computed through an `Op` built inside `f`.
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

# The first line of an exception's message, cut at 200 characters.
firstline(e) = first(first(split(sprint(showerror, e), '\n')), 200)

function run_width(x, ref, width)
    t0 = time()
    result = try
        g = collect(Enzyme.gradient(Enzyme.set_runtime_activity(Enzyme.Forward), Enzyme.Const(build), x;
            chunk = Val(width))[1])
        maximum(abs, g - ref) < 1e-10 ? "ok" : "wrong: gradient differs from the exact one"
    catch e
        firstline(e)
    end
    println("RED1531|", width, "|", result, "|", round(time() - t0; digits = 1))
    flush(stdout)
    return nothing
end

widths = isempty(ARGS) ? [4, 9] : parse.(Int, ARGS)
println("Julia ", VERSION, ", Enzyme ", pkgversion(Enzyme), ", threads ", Threads.nthreads(),
    ", optimize ", Base.JLOptions().opt_level, ", sizeof(Term) ",
    sizeof(Term{Tuple{Base.RefValue{Float64}}, Vector{Float64}}))
flush(stdout)
x = [0.1 * k for k in 1:NPARAMS]
ref = [sum(1.0 + k for k in 1:NTERMS if mod1(k, NPARAMS) == j) for j in 1:NPARAMS]
for width in widths
    run_width(x, ref, width)
end
