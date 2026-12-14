# Reproducer for gpena/Bramble.jl#1544: Enzyme reverse mode fails to compile with
# `EnzymeInternalError` and `Illegal GC setup in which rerooting is required` (raised in
# enzyme/Enzyme/FixupJuliaCallingConvention.cpp) once the tape of a callee compiled for a
# dynamic call grows just past 32 KiB. Larger tapes fail with a different assertion,
# `Illegal calling convention fixup`: with this script's `K`, twelve or more terms do.
#
# Nothing here is Bramble's. `Form` holds two vectors and a sum of `N` scales built with
# `+`, as a Bramble form holds its spaces and its tree of `OperatorScale`s; `g` stands for
# `assemble` and returns `Mat`, a stand-in for `SparseMatrixCSC`, so its return is an sret
# with three GC roots. `g` is reached through a dynamic call, so Enzyme compiles its
# augmented forward pass on its own, with the form as a mixed-activity argument. Its tape
# holds the tape of `sweep!`, which walks the tree; each term adds about 4 KiB to it.
# Both the dynamic call and the `@noinline` on `sweep!` are needed: without either, eight
# terms pass.
#
# What seems to break: Enzyme.jl builds the wrapper's sret type from the Julia layout of
# `(tape, primal, shadow)`. Julia does not store inline a type with GC pointers and a field
# over 32767 bytes (here `sweep!`'s tape, held in `g`'s), so the sret declares the tape as
# one boxed pointer and returnRoots counts 7 roots. The wrapper still writes the tape
# inline, field by field, past the end of that sret, and the GC pointers it stores have no
# copy in returnRoots, so `needsReRooting` returns true and FixupJuliaCallingConvention
# raises the error. With seven terms `g`'s tape is 29480 bytes and the case passes; eight
# fail. The failing wrapper, `augmented_julia_g_<n>_inner_<m>wrap`, has the same sret and
# returnRoots as Bramble's `assemble` wrapper, `sret({ ptr, Mat, Mat })` and
# `"enzymejl_returnRoots"="7"`, and like it takes the form by value and the shadow form by
# reference. The form's element types differ: here the scales are nested `[1 x double]`,
# in Bramble `{ double }`, and Bramble's form holds more pointers.
#
# Run from the repository root, with the test environment (Enzyme is loaded from a
# temporary environment when the active one lacks it; the Manifest must hold it):
#
#     julia --startup-file=no --project=test --threads=1 --optimize=1 --check-bounds=yes docs/notes/internals/ad_reductions/1544_rerooting.jl
#
# Output, one line per case, `RED1544B|<case>|<result>|<seconds>s`: `ok`, `rerooting` when
# the error message holds `rerooting is required`, or `other <first line of the message>`.
# On Enzyme 0.13.221, Julia 1.13.4:
#
#     RED1544B|big|rerooting|20.4s
#     RED1544B|small|ok|38.2s
#
# `big` has eight terms and `small` seven. `big` fails the same way under the default
# `--check-bounds=auto`: no access here is `@inbounds`, so the bounds checks are the same
# under both. Bramble fails only under `yes`, presumably because its `@inbounds` loops
# keep their checks there and the extra branches push its tape past the limit. The whole
# run takes about a minute. Enzyme's warnings are silenced: each failing compile prints
# the full IR of the function, hundreds of MB. The exit status is 0 whatever Enzyme does.
if Base.find_package("Enzyme") === nothing
    let e = mktempdir()
        write(joinpath(e, "Project.toml"), "[deps]\nEnzyme = \"7da242da-08ed-463a-9acd-ee780be4f1d9\"\n")
        push!(LOAD_PATH, e)
    end
end
using Enzyme
Enzyme.Compiler.VERBOSE_ERRORS[] = true
Base.CoreLogging.disable_logging(Base.CoreLogging.Warn)

struct Scale
    c::Float64
end
struct Add{A, B}
    a::A
    b::B
end
Base.:+(a::Union{Scale, Add}, b::Union{Scale, Add}) = Add(a, b)

struct Form{T}
    x::Vector{Float64}
    y::Vector{Float64}
    t::T
end
struct Mat
    m::Int
    n::Int
    colptr::Vector{Int}
    rowval::Vector{Int}
    nzval::Vector{Float64}
end

# One term: K indexed updates, written out, so its tape is about 24 bytes per update.
const K = 170
@eval function acc!(w, s::Scale, x, y)
    $([:(w[$i] = w[$i] * sin(s.c * x[$i] * y[$i])) for i in 1:K]...)
    return nothing
end
function acc!(w, s::Add, x, y)
    acc!(w, s.a, x, y)
    acc!(w, s.b, x, y)
end

@noinline function sweep!(w, F::Form)
    acc!(w, F.t, F.x, F.y)
    return nothing
end

@noinline function g(F::Form)
    n = length(F.x)
    colptr = Vector{Int}(undef, n + 1)
    rowval = Vector{Int}(undef, n)
    nz = ones(n)
    for i in 1:n
        colptr[i] = i
        rowval[i] = i
    end
    colptr[n + 1] = n + 1
    w = ones(n)
    sweep!(w, F)
    for i in 1:n
        nz[i] = w[i]
    end
    return Mat(n, n, colptr, rowval, nz)
end

const X = collect(range(0.1, 1.0; length = K))
const Y = collect(range(0.2, 2.0; length = K))

# `f(p) = sum(abs2, g(Form(X, Y, Scale(p[1]) + ... + Scale(p[N]))).nzval)`, with the call
# to `g` made dynamic by `Base.inferencebarrier`.
function loss(N)
    tree = join(["Scale(p[$k])" for k in 1:N], " + ")
    return eval(Meta.parse("p -> sum(abs2, (g(Base.inferencebarrier(Form(X, Y, $tree)))::Mat).nzval)"))
end

function run_case(f, p)
    try
        Enzyme.gradient(set_runtime_activity(Enzyme.Reverse), Enzyme.Const(f), p)
        return "ok"
    catch e
        m = sprint(showerror, e)
        return occursin("rerooting is required", m) ? "rerooting" : "other " * first(split(m, '\n'))
    end
end

for (case, N) in (("big", 8), ("small", 7))
    f = loss(N)
    p = collect(0.1:0.1:(0.1N))
    t = time()
    r = Base.invokelatest(run_case, f, p)
    println("RED1544B|", case, "|", r, "|", round(time() - t; digits = 1), "s")
    flush(stdout)
end
