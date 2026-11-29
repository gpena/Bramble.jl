# Reduction of gpena/Bramble.jl#1180 with no Bramble in it: Enzyme's reverse mode drops the
# derivative of an entry `push!`ed onto a vector when that push grows the vector's memory.
#
# The fourth `push!` below grows the capacity from 3 to 9 (Julia 1.13) and its entry's
# derivative is lost: reverse mode gives 6p where the derivative is 8p. Forward mode is
# exact, and so is reverse mode once `sizehint!` has reserved the room before the pushes.
# The `.md` beside this file gives the Bramble case and how it led here.
#
# Run with Enzyme and ForwardDiff in an environment on the load path:
#
#     julia --threads=1 docs/notes/internals/ad_reductions/1180_push_growth.jl

using Enzyme, ForwardDiff

function four_pushes(p)
    vals = eltype(p)[]
    push!(vals, p[1])
    push!(vals, p[1])
    push!(vals, p[1])
    push!(vals, p[1])
    return sum(abs2, vals)
end

function four_pushes_hinted(p)
    vals = eltype(p)[]
    sizehint!(vals, 8)
    push!(vals, p[1])
    push!(vals, p[1])
    push!(vals, p[1])
    push!(vals, p[1])
    return sum(abs2, vals)
end

caps = let v = Float64[]
    [(push!(v, 1.0); length(v.ref.mem)) for _ in 1:4]
end
println("capacity after each push: ", caps)
for f in (four_pushes, four_pushes_hinted)
    rev = only(Enzyme.gradient(Enzyme.Reverse, Const(f), [0.7]))
    fwd = only(Enzyme.gradient(Enzyme.Forward, Const(f), [0.7]))
    println(f, ": reverse ", rev, ", forward ", fwd, ", ForwardDiff ",
        ForwardDiff.gradient(f, [0.7]))
end
