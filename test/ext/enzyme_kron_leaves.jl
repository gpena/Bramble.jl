module ExtEnzymeKronLeavesTests

# Enzyme through a block Kronecker operator whose leaves differ in type, built inside the
# differentiated function: a `Ref` scale in one block beside a number scale in the other
# (gpena/Bramble.jl#1653), and a grid function of the parameters as the coefficient of two
# blocks, one of them scaled (gpena/Bramble.jl#1654). Enzyme's reverse refused to walk those
# leaves. A third case builds a 3D operator from terms of unlike factor kinds, which crashed
# Enzyme's compiler (gpena/Bramble.jl#1694). Each `f` captures what it reads, so it is
# inferred, and runs under `CpuSerial` and `CpuThreadTeams` in reverse and batch reverse
# (width 3), against ForwardDiff. These cases have a file of their own because
# ext/enzyme_kron_inside.jl already peaks near the memory limit of a run.
#
# Enzyme is not in test/Project.toml: load it first, through a temporary environment
# (test/ext/enzyme_policy_cases.jl says how). Without it the file runs nothing, and with it
# the file runs only as its own `ENZYME_FILES` child, so its compiled code is released.

using Test
using Bramble
using Bramble: CpuSerial, CpuThreadTeams, KroneckerLinearOperator, kronecker_operator
using ForwardDiff
using LinearAlgebra: Bidiagonal, Diagonal, SymTridiagonal, mul!
using Random: MersenneTwister
using SparseArrays: sparse
using ThreadTeams
using ..TestUtils: _have, TEST_FILE, with_mesh_seed

const RUN_ENZYME = _have(:Enzyme) && TEST_FILE == "ext/enzyme_kron_leaves.jl"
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

# A live `Ref` scale in one block and a number scale in the other (#1653).
function _ref_and_number(policy)
    V = gridspace(_mesh((6, 5), policy), Val(2))
    x = sin.(1:ndofs(V))
    function f(p::AbstractVector{T}) where {T}
        r = Ref(p[1])
        K = kronecker_operator(form(V, V,
            (u, v) -> r * innerₕ(u(1), v(1)) + p[2] * innerₕ(u(2), v(2))))
        y = zeros(T, size(K, 1))
        mul!(y, K, x)
        return sum(abs2, y)
    end
    return f
end

# A grid function of the parameters as the coefficient in two blocks, one scaled (#1654).
function _coefficient_twice(policy)
    W = gridspace(_mesh((6, 5), policy))
    V = gridspace(mesh(W), Val(2))
    x = sin.(1:ndofs(V))
    Bm = [sin(i * j) for i in 1:6, j in 1:4]
    function f(p::AbstractVector{T}) where {T}
        g = element(W, T)
        parent(g) .= vec(repeat(1 .+ 0.1 .* (Bm * p), 1, 5))
        K = kronecker_operator(form(V, V,
            (u, v) -> innerₕ(g * u(1), v(1)) + p[1] * innerₕ(g * u(2), v(2))))
        y = zeros(T, size(K, 1))
        mul!(y, K, x)
        return sum(abs2, y)
    end
    return f
end

# Four terms with parameter scales on a 4 × 3 × 5 grid, each axis factor diagonal,
# tridiagonal or upper bidiagonal, so both symmetric and not (#1694).
function _unlike_factors(policy)
    rng = MersenneTwister(4)
    dims = (4, 3, 5)
    factor(n, k) = k == 0 ? Diagonal(rand(rng, n)) :
                   k == 1 ? sparse(SymTridiagonal(rand(rng, n), rand(rng, n - 1))) :
                   sparse(Bidiagonal(rand(rng, n), rand(rng, n - 1), :U))
    w = Tuple([ntuple(d -> factor(dims[d], (t * (d + 1) + d) % 3), 3) for t in 1:4])
    x = sin.(1:prod(dims))
    function f(p::AbstractVector{T}) where {T}
        term(c, factors) = Bramble._kron_term((c,), factors)
        terms = (term(p[1], w[1]), term(p[2] * p[1], w[2]), term(p[3], w[3]), term(p[4], w[4]))
        K = KroneckerLinearOperator{T, 3, typeof(terms), typeof(policy)}(
            terms, dims, prod(dims), policy)
        y = zeros(T, prod(dims))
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

@testset verbose=true "Enzyme Kronecker mixed leaves" begin
    if RUN_ENZYME
        @testset "Ref and number scales (#1653)" begin
            @testset "$pname" for pname in keys(POLICIES)
                _check_gradients(_ref_and_number(POLICIES[pname]))
            end
        end
        @testset "Coefficient in two blocks (#1654)" begin
            @testset "$pname" for pname in keys(POLICIES)
                _check_gradients(_coefficient_twice(POLICIES[pname]))
            end
        end
        @testset "Unlike factor kinds (#1694)" begin
            @testset "$pname" for pname in keys(POLICIES)
                _check_gradients(_unlike_factors(POLICIES[pname]))
            end
        end
    end
end

end
