# Reduction of gpena/Bramble.jl#1226 with no Bramble in it. Enzyme's forward mode, with
# runtime activity, gives the third and fourth of four 216-byte structs, copied from Pairs by
# a call that is not inlined, a tangent on their constant datum equal to the datum. The wrong
# gradient comes with no error.
#
# Each struct's datum sits 200 bytes in, so slots 3 and 4 put it at bytes 632 and 848 of the
# returned tuple, past Enzyme's type-analysis limit (`maxtypeoffset`, 512 bytes by default).
# Slots 1 and 2 (bytes 200 and 416) are right. The numbers match Bramble's case: 4.5 and 4.3
# for a derivative of 4.0. The `.md` beside `1226_corner_forward.jl` gives that case.
#
# Run with Enzyme in an environment on the load path:
#
#     julia --threads=1 docs/notes/internals/ad_reductions/1226_bare.jl
#
# Every slot comes out 4.0 with `Enzyme.API.maxtypeoffset!(4096)` after `using Enzyme`, and
# with the pad cut to 2 entries. Writing the structs in place, without the Pairs and `map`,
# also gives 4.0 in every slot.

using Enzyme

struct Op
    scalar::Float64
    K::Vector{Float64}
    pad::NTuple{20, Float64}
end
struct Rel{O}
    d::Int
    s::Int
    name::Symbol
    op::O
    data::Float64
    c::Int
end

const PAD = ntuple(_ -> 0.0, 20)
_op(β) = Op(β, [1.0], PAD)
pairs_of(β) = (:xmin => _op(β) => 1.0, :xmin => _op(β) => 0.2, :ymin => _op(β) => 0.5,
    :ymin => _op(β) => 0.3)
_rel(p, i) = Rel(p.first === :xmin ? 1 : 2, 1, p.first, p.second.first, p.second.second, i)
@noinline build(prs) = map(_rel, prs, (1, 2, 3, 4))
@noinline scalar_and_datum(r) = ([r.op.scalar], [r.data])

# The loss `β² + datum` of slot `K`; its derivative is 2β = 4 at β = 2.
struct SlotLoss{K} end
function (::SlotLoss{K})(p) where {K}
    x, y = scalar_and_datum(build(pairs_of(p[1]))[K])
    return sum(abs2, x) + sum(y)
end

for k in 1:4
    g = only(Enzyme.gradient(set_runtime_activity(Enzyme.Forward), Const(SlotLoss{k}()), [2.0]))
    println("slot $k: ", g[1], ", exact 4.0")
end
