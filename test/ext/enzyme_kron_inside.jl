module ExtEnzymeKronInsideTests

# Enzyme through a Kronecker operator built inside the differentiated function
# (gpena/Bramble.jl#1599, gpena/Bramble.jl#1600, gpena/Bramble.jl#1601). Enzyme's batch
# reverse could not build the block operator of a 2-component space (#1599). The other cases
# pin a 3D operator with a grid-function coefficient (#1600) and an operator rebuilt term by
# term with parameter scales (#1601). Each `f` captures what it reads, so it is inferred,
# and runs under `CpuSerial` and `CpuThreadTeams` in reverse and batch reverse (width 3),
# against ForwardDiff.
#
# Enzyme is not in test/Project.toml: load it first, through a temporary environment
# (test/ext/enzyme_policy_cases.jl says how). Without it the file runs nothing, and with it
# the file runs only as its own `ENZYME_FILES` child, so its compiled code is released.

using Test
using Bramble
using Bramble: CpuSerial, CpuThreadTeams, D₋ₓ, kronecker_operator, KroneckerLinearOperator,
               KroneckerTerm
using ForwardDiff
using LinearAlgebra: mul!
using Random: MersenneTwister, randn
using ThreadTeams
using ..TestUtils: _have, TEST_FILE, with_mesh_seed

const RUN_ENZYME = _have(:Enzyme) && TEST_FILE == "ext/enzyme_kron_inside.jl"
RUN_ENZYME && @eval using Enzyme

const TOL = 1e-10
const COTANGENTS = (1.0, -0.5, 2.0)
const POLICIES = (CpuSerial = CpuSerial(), CpuThreadTeams = CpuThreadTeams())

# A seeded non-uniform mesh of `ns` nodes on the unit square or cube.
function _mesh(ns::NTuple{D, Int}, p) where {D}
    Ω = domain(reduce(×, ntuple(_ -> interval(0.0, 1.0), D)))
    return with_mesh_seed(1234) do
        mesh(Ω, ns, ntuple(_ -> false, D); backend = backend(policy = p))
    end
end

# A block operator of a 2-component space, with parameter scales and a literal one (#1599).
function _block(policy)
    V = gridspace(_mesh((8, 7), policy), Val(2))
    x = sin.(1:ndofs(V))
    function f(p::AbstractVector{T}) where {T}
        K = kronecker_operator(form(V, V,
            (u, v) -> p[1] * innerₕ(u(1), v(1)) + p[2] * innerₕ(D₋ₓ(u(2)), D₋ₓ(v(2))) +
                      innerₕ(u(2), v(2)) + p[3]^2 * innerₕ(D₋ₓ(u(1)), v(2))))
        y = zeros(T, size(K, 1))
        mul!(y, K, x)
        return sum(abs2, y)
    end
    return f
end

# Every scale a number literal, and the parameters in the vector alone (#1599).
function _block_literal(policy)
    V = gridspace(_mesh((6, 5), policy), Val(2))
    Bm = [sin(i * j) for i in 1:6, j in 1:4]
    function f(p::AbstractVector{T}) where {T}
        K = kronecker_operator(form(V, V,
            (u, v) -> 2.0 * innerₕ(u(1), v(1)) + innerₕ(D₋ₓ(u(2)), v(2)) +
                      3.0 * innerₕ(u(1), v(2))))
        y = zeros(T, size(K, 1))
        mul!(y, K, vec(repeat(Bm * p, 1, 10)))
        return sum(abs2, y)
    end
    return f
end

# A term that names no component, so on every diagonal block of a 3-component space, beside
# terms on two other blocks (#1599).
function _block_unnamed(policy)
    V = gridspace(_mesh((6, 5), policy), Val(3))
    x = sin.(1:ndofs(V))
    function f(p::AbstractVector{T}) where {T}
        K = kronecker_operator(form(V, V,
            (u, v) -> p[1] * innerₕ(u, v) + p[2] * innerₕ(D₋ₓ(u(3)), D₋ₓ(v(2))) +
                      p[4] * innerₕ(u(1), v(3))))
        y = zeros(T, size(K, 1))
        mul!(y, K, x)
        return sum(abs2, y)
    end
    return f
end

# A 3D operator with a grid-function coefficient, through the five-argument `mul!` (#1600).
function _threed(policy)
    W = gridspace(_mesh((6, 5, 4), policy))
    Bm = randn(MersenneTwister(2), 6, 4)
    x = sin.(1:ndofs(W))
    function f(p::AbstractVector{T}) where {T}
        g = element(W, T)
        parent(g) .= vec(repeat(1 .+ 0.1 .* (Bm * p), 1, 5 * 4))
        K = kronecker_operator(form(W, W,
            (U, V) -> p[1] * innerₕ(g * D₋ₓ(U), V) + p[2]^2 * innerₕ(U, V)))
        y = zeros(T, size(K, 1))
        mul!(y, K, x, p[3], 0.0)
        return sum(abs2, y)
    end
    return f
end

# An operator rebuilt inside `f` with the parameters as its terms' scales (#1601). `map`
# keeps each term's type. An `ntuple` closure that reads `K0.terms[k]` five times is too
# large to inline, and Enzyme then compiles it for a run-time `k` over a tuple of unlike
# terms (`IllegalTypeAnalysisException`).
_scaled(t::KroneckerTerm, c) = KroneckerTerm((c,), t.factors, t.line, t.rows, t.symmetric)

function _rescaled(policy)
    W = gridspace(_mesh((9, 7), policy))
    K0 = kronecker_operator(form(W, W, (U, V) -> innerₕ(D₋ₓ(U), V) + innerₕ(U, V)))
    x = sin.(1:size(K0, 1))
    function f(p)
        terms = map((t, k) -> _scaled(t, p[k]), K0.terms,
            ntuple(identity, Val(length(K0.terms))))
        K = KroneckerLinearOperator{eltype(p), 2, typeof(terms), typeof(K0.policy)}(
            terms, K0.dims, K0.n, K0.policy)
        y = zeros(eltype(p), size(K, 1))
        mul!(y, K, x)
        return sum(abs2, y)
    end
    return f
end

_relerr(g, ref) = maximum(abs, g .- ref) / maximum(abs, ref)

# The reverse and batch reverse gradients of `f` against ForwardDiff's. Each lane of the
# batch pulls its own cotangent of the value.
function _check_gradients(f)
    x = [0.5 + 0.3 * sin(k) for k in 1:4]
    ref = ForwardDiff.gradient(f, x)
    mode = Enzyme.set_runtime_activity(Enzyme.Reverse)
    @test _relerr(Enzyme.gradient(mode, Enzyme.Const(f), x)[1], ref) <= TOL
    g!(y, p) = (y[1] = f(p); nothing)
    dxs = ntuple(_ -> zero(x), length(COTANGENTS))
    Enzyme.autodiff(mode, Enzyme.Const(g!), Enzyme.Const,
        Enzyme.BatchDuplicated(zeros(1), map(c -> [c], COTANGENTS)),
        Enzyme.BatchDuplicated(copy(x), dxs))
    for (dx, c) in zip(dxs, COTANGENTS)
        @test _relerr(dx, c .* ref) <= TOL
    end
end

@testset verbose=true "Enzyme Kronecker built inside f" begin
    if RUN_ENZYME
        @testset "Block operator (#1599)" begin
            @testset "$pname" for pname in keys(POLICIES)
                _check_gradients(_block(POLICIES[pname]))
                _check_gradients(_block_literal(POLICIES[pname]))
                _check_gradients(_block_unnamed(POLICIES[pname]))
            end
        end
        @testset "3D operator (#1600)" begin
            @testset "$pname" for pname in keys(POLICIES)
                _check_gradients(_threed(POLICIES[pname]))
            end
        end
        @testset "Rescaled operator (#1601)" begin
            @testset "$pname" for pname in keys(POLICIES)
                _check_gradients(_rescaled(POLICIES[pname]))
            end
        end
    end
end

end
