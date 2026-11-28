# Reduction of gpena/Bramble.jl#1159: Enzyme's forward mode segfaults through a ghost-space
# `form` that does not specialise on its function argument.
#
# `form(Vₕ::GhostGridSpace, f::F) where {F}` in src/assembly/ghost_assembly.jl specialises
# on `f`. This file redefines it without the `::F`, as it was before #1159, and runs the
# smallest case found so far. It still needs Bramble; see the `.md` beside it for what each
# cut kept and why no Bramble-free reproducer exists yet.
#
# Run from the repository root:
#
#     julia --project=test --threads=1 --optimize=1 --check-bounds=yes \
#         docs/notes/internals/ad_reductions/1159_ghost_form_segfault.jl
#
# Enzyme is loaded from a temporary environment; the root Manifest.toml must hold it.
# Exit status: 139 (signal 11) when the crash reproduces, 0 when the derivative runs.

_e = mktempdir()
write(joinpath(_e, "Project.toml"), "[deps]\nEnzyme = \"7da242da-08ed-463a-9acd-ee780be4f1d9\"\n")
push!(LOAD_PATH, _e)
using Bramble, Enzyme, SparseArrays

@eval Bramble function form(Vₕ::GhostGridSpace, f)
    Vₕ.rows.trial_only && _throw_polygon_trial_as_test()
    _check_ghost_host(Vₕ)
    return _ghost_linear_form(Vₕ, form(padded_space(Vₕ), f))
end

# A `let` block (or a top-level loop): `f` closes over its locals. Over globals the
# gradient is exact.
let
    be = backend(vector_type = Vector{Float64}, matrix_type = SparseMatrixCSC{Float64, Int},
        policy = Serial())
    C = constrained(gridspace(mesh(domain(interval(0.0, 1.0)), 4, true; backend = be);
            ghosts = (:xmax,)), u -> (:xmax => ∂ₙ(u) => 1.0,))
    A = form(C, C, (U, V) -> innerₕ(U, V))
    f = p -> (l = form(C, v -> innerₕ(x -> p[1], v));
    (_, F) = assemble(A, l);
    sum(abs2, F))
    g = Enzyme.gradient(set_runtime_activity(Enzyme.Forward), Enzyme.Const(f), [0.7])
    println("ran: ", g)
end
