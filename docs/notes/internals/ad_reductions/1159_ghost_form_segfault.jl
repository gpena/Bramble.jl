# Reduction of gpena/Bramble.jl#1159, with no Bramble in it: Enzyme's forward mode, with
# runtime activity, segfaults when a closure captures a struct that starts past byte 512 and a
# dynamic call reads a mutable object through it.
#
# Enzyme's type analysis stops at `maxtypeoffset` (512 bytes by default). The closure `f`
# below captures `A` (680 bytes) first and `S` at offset 680, so `S`'s fields have no type
# information there, and the shadow `runtime_generic_fwd` builds for the dynamic `mk` call
# reads NULL. The `.md` beside this file gives the Bramble case and the cuts that led here.
#
# Run from the repository root, with Enzyme in an environment on the load path:
#
#     julia --threads=1 --optimize=1 --check-bounds=yes \
#         docs/notes/internals/ad_reductions/1159_ghost_form_segfault.jl
#
# Exit status: 139 (signal 11) when the crash reproduces, 0 when the derivative runs. Raising
# the limit (`Enzyme.API.maxtypeoffset!(4096)` after `using Enzyme`) or shrinking `pad` to 4
# entries gives the exact 33.75.

using Enzyme

mutable struct Points
    x::Vector{Float64}
    version::Int
end
struct Space
    m::Points
end
struct Form{S, F}
    s::S
    f::F
end
struct Padded{F}
    pad::NTuple{84, Float64}   # 672 bytes: pushes the next captured field past offset 512
    form::F
end

mk(S::Space, @nospecialize(f)) = Form(S, f)
asm(A::Padded, l::Form) = sum(A.form.f, A.form.s.m.x) + sum(l.f, l.s.m.x)

# A `let` block: `f` closes over its locals. Captured as globals, the gradient is exact.
let S = Space(Points(collect(0.0:0.25:1.0), 0))
    A = Padded(ntuple(_ -> 0.0, 84), Form(Space(Points(collect(0.0:0.25:1.0), 0)), x -> 1.0))
    f = p -> (l = Base.inferencebarrier(mk)(S, x -> p[1] * x);
        Base.inferencebarrier(asm)(A, l)^2)
    println("field offsets of f: ", [fieldoffset(typeof(f), i) for i in 1:fieldcount(typeof(f))])
    g = Enzyme.gradient(set_runtime_activity(Enzyme.Forward), Const(f), [0.7])
    println("ran: ", g, ", exact: ", 2 * (5 + 0.7 * 2.5) * 2.5)
end
