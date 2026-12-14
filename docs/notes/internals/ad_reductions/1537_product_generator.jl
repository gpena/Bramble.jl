# Reproducer for gpena/Bramble.jl#1537: Enzyme reverse mode returns a zero gradient, with no
# error, for a `sum` over a generator of `Iterators.product` (two indices, literal ranges)
# whose accumulator changes type at each step:
#
#     sum(S(p[i + 3(j - 1)]) for i in 1:3, j in 1:3)
#
# In Bramble the accumulator is an expression tree of operators and the sum builds a form's
# terms. Nothing here is Bramble's: `S` stands for a scaled term and `A` for the sum of two,
# which is what `OperatorAdd` is. The derivative of every element is dropped while the sum
# is built, so the gradient is all zeros where the exact one is `2p`.
#
# Run from the repository root, with the test environment (Enzyme is loaded from a
# temporary environment when the active one lacks it; the Manifest must hold it):
#
#     julia --startup-file=no --project=test docs/notes/internals/ad_reductions/1537_product_generator.jl
#
# It runs in seconds. Output, one line per function:
# `RED1537|<name>|<relative error>|<gradient>`, with the relative error the maximum absolute
# error over the maximum of `2p`. `product` is the two-index sum, `one_index` the same sum
# over `for k in 1:9`, `product_loop` a `for` loop over `Iterators.product(1:3, 1:3)`.
# The relative errors are left in `RED1537_RESULTS`, a `Dict` keyed by those names, in the
# module the script runs in. The exit status is 0 whatever Enzyme does, so a fixed Enzyme
# shows as `0.0` on the `product` line rather than as a status.
if Base.find_package("Enzyme") === nothing
    let e = mktempdir()
        write(joinpath(e, "Project.toml"), "[deps]\nEnzyme = \"7da242da-08ed-463a-9acd-ee780be4f1d9\"\n")
        push!(LOAD_PATH, e)
    end
end
using Enzyme

struct S
    s::Float64
end
struct A{X, Y}
    a::X
    b::Y
end
Base.:+(a::Union{S, A}, b::Union{S, A}) = A(a, b)
val(x::S) = x.s^2
val(x::A) = val(x.a) + val(x.b)

# `val` of the sum is `sum(p .^ 2)`, so the gradient is `2p`.
gen(p) = val(sum(S(p[i + 3(j - 1)]) for i in 1:3, j in 1:3))
gen1(p) = val(sum(S(p[k]) for k in 1:9))
loopprod(p) = begin
    acc = S(0.0)
    for (i, j) in Iterators.product(1:3, 1:3)
        acc = acc + S(p[i + 3(j - 1)])
    end
    val(acc)
end

const RED1537_RESULTS = Dict{String, Float64}()
p = collect(0.1:0.1:0.9)
for (key, name, g) in (("product", "gen", gen), ("one_index", "gen1", gen1),
    ("product_loop", "loopprod", loopprod))
    d = try
        collect(Enzyme.gradient(Reverse, Const(g), p)[1])
    catch e
        println("RED1537|$name|THROWS|", first(replace(sprint(showerror, e), '\n' => ' '), 160))
        RED1537_RESULTS[key] = NaN
        continue
    end
    relerr = maximum(abs, d - 2p) / maximum(abs, 2p)
    RED1537_RESULTS[key] = relerr
    println("RED1537|$name|$relerr|$(round.(d; sigdigits = 3))")
end
