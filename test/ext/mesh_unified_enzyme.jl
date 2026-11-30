# test/ext/mesh_unified_enzyme.jl: Enzyme forward and reverse gradients through a space on
# the unified `Mesh{D}` (gpena/Bramble.jl#787) against ForwardDiff, under `CpuSerial` and
# `CpuPolyester`, beside the same gradients on the old `Mesh1D`/`MeshnD` layout. Enzyme is
# not in test/Project.toml, so load it through a temporary environment first:
#
#   _e = mktempdir(); write(joinpath(_e, "Project.toml"),
#       "[deps]\nEnzyme = \"7da242da-08ed-463a-9acd-ee780be4f1d9\"\n"); push!(LOAD_PATH, _e)
#   using Bramble, Enzyme, ForwardDiff, Polyester
#   Base.include(Main, "test/ext/mesh_unified_enzyme.jl"); MeshUnifiedEnzyme.check_all()
#
# The pattern is test/ext/enzyme_policy_cases.jl: four parameters expand into the field
# through a seeded basis, and the meshes are graded. Run with at least 2 threads.

module MeshUnifiedEnzyme

using Bramble
using Bramble: CpuPolyester, CpuSerial, change_points!, _unified_mesh
using Enzyme
using ForwardDiff
using Polyester
using Random
using SparseArrays

Threads.nthreads() >= 2 ||
    error("mesh_unified_enzyme.jl needs at least 2 threads, got $(Threads.nthreads())")

const NPARAM = 4
const SEED = 1234
const SIZES = ((21,), (9, 7), (5, 4, 4))
const PATHS = (:assemble, :operator)
const MODES = (:reverse, :forward)
const POLICIES = (CpuSerial(), CpuPolyester())
const LAYOUTS = (:old, :unified)

# Graded points on [0, 1], a different grading per axis.
_graded(n, d) = collect(range(0.0, 1.0; length = n)) .^ (1.2 + 0.2d)

# A mesh of `layout` on the unit cube of dimension `length(n)`, moved to graded points.
function _mesh(layout::Symbol, n, policy)
    D = length(n)
    Ω = domain(reduce(×, ntuple(_ -> interval(0.0, 1.0), D)))
    be = backend(; policy)
    Ωₕ = layout === :old ? mesh(Ω, n; backend = be) : _unified_mesh(Ω, n; backend = be)
    change_points!(Ωₕ, D == 1 ? _graded(n[1], 1) : ntuple(d -> _graded(n[d], d), D))
    return Ωₕ
end

_basis(W) = randn(MersenneTwister(SEED), ndofs(W), NPARAM)
_start() = [0.5 + 0.3 * sin(k) for k in 1:NPARAM]

function _load(W, B, p::AbstractVector{T}) where {T}
    u = element(W, T)
    parent(u) .= B * p
    return u
end

α(u) = 3 + 1 / (1 + u^2)

# The coefficient averaged from the field: one element in 1D, one per axis otherwise.
_coefficient(m) = α.(m)
_coefficient(m::Tuple) = map(c -> α.(c), m)

# `assemble` of a diffusion form whose coefficient depends on the parameters.
function _build(::Val{:assemble}, Ωₕ)
    W = gridspace(Ωₕ)
    B = _basis(W)
    function f(p)
        κ = _coefficient(Mₕ(_load(W, B, p)))
        a = form(W, W, (U, V) -> inner₊(κ * ∇ₕ(U), ∇ₕ(V)))
        return sum(abs2, nonzeros(assemble(a)))
    end
    return f
end

# The squared entries of a grid function, or of every component of a tuple of them.
_sumsq(u) = sum(abs2, parent(u))
_sumsq(u::Tuple) = sum(_sumsq, u)

# A runtime operator applied to the parameters' field: `∇ₕ`, one element in 1D, a tuple of
# them otherwise. Its differences run on the threaded engine under `CpuPolyester`, so the
# cell checks that the unified layout keeps the threaded rule; `Δₕ` would not, it is a plain
# loop under every policy.
function _build(::Val{:operator}, Ωₕ)
    W = gridspace(Ωₕ)
    B = _basis(W)
    f(p) = _sumsq(∇ₕ(_load(W, B, p)))
    return f
end

_gradient(f, x, ::Val{:reverse}) = Enzyme.gradient(Enzyme.set_runtime_activity(Enzyme.Reverse), Enzyme.Const(f), x)[1]
function _gradient(f, x, ::Val{:forward})
    collect(Enzyme.gradient(Enzyme.set_runtime_activity(Enzyme.Forward), Enzyme.Const(f),
        x)[1])
end

_relerr(g, ref) = maximum(abs, g .- ref) / max(maximum(abs, ref), floatmin(Float64))

# How many times any Enzyme rule of a Bramble extension has been entered, summed over the
# extensions that count their rules' entries.
function _entries()
    n = 0
    for name in (:BrambleEnzymePolyesterExt, :BrambleEnzymeExt)
        ext = Base.get_extension(Bramble, name)
        if ext !== nothing && isdefined(ext, :_ENTRIES)
            n += @lock ext._ENTRIES_LOCK sum(values(ext._ENTRIES); init = 0)
        end
    end
    return n
end

_summary(err) = first(filter(isprint, first(split(sprint(showerror, err), '\n'))), 300)

# One layout's cell: the ForwardDiff oracle, the Enzyme gradient and the rule entries the
# gradient made.
function _cell(path, mode, policy, layout, n, x)
    try
        f = _build(Val(path), _mesh(layout, n, policy))
        ref = ForwardDiff.gradient(f, x)
        before = _entries()
        g = _gradient(f, x, Val(mode))
        return g, ref, _entries() - before, ""
    catch err
        err isa InterruptException && rethrow()
        nan = fill(NaN, length(x))
        return nan, nan, 0, _summary(err)
    end
end

"""
    check_all() -> Vector{NamedTuple}

One named tuple per path (`:assemble`, `:operator`), mode (`:reverse`, `:forward`), policy
(`CpuSerial`, `CpuPolyester`), layout (`:old`, `:unified`) and dimension (1, 2, 3): `relerr`
against `ForwardDiff.gradient` on the same layout, `norm` of the Enzyme gradient, `vs_old`,
the relative gap to the old layout's Enzyme gradient in the same cell (0 for the old layout
itself), `entered`, how many Enzyme rule entries the gradient made, and the `error` a cell
that throws raised (its numbers are then `NaN`).

The `:operator` path is `∇ₕ`, not `Δₕ`: `Δₕ` has no threaded kernel, so under `CpuPolyester`
it enters no rule and could not tell a serial fallback of the unified layout. A threaded
cell must have `entered > 0`, equal to the old layout's.
"""
function check_all()
    R = NamedTuple[]
    x = _start()
    for n in SIZES, path in PATHS, policy in POLICIES, mode in MODES
        grads = Dict{Symbol, Vector{Float64}}()
        for layout in LAYOUTS
            g, ref, entered, msg = _cell(path, mode, policy, layout, n, x)
            grads[layout] = g
            push!(R,
                (path = path, mode = mode, policy = nameof(typeof(policy)),
                    layout = layout, dim = length(n), relerr = _relerr(g, ref),
                    norm = sqrt(sum(abs2, g)), vs_old = _relerr(g, grads[:old]), entered,
                    error = msg))
            println(stderr, "S2.4 cell ", length(R), ": ", R[end])
            flush(stderr)
        end
    end
    return R
end

end # module MeshUnifiedEnzyme
