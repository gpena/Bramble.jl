module SpaceAdCoverageTests

using Test
using Bramble
using Bramble: D₊ₓ, D₋ₓ, D₋ᵧ, D₋₂, Mₓ, Mᵧ, M₂, εₕ, Δₕ!, CpuPolyester, CpuSerial, CpuThreaded, CpuThreadTeams,
               GhostVector, update_ghosts!, centered_difference!, semidiscretize_rhs,
               ast_sparsity_detector, dirac, polygon, polygon_spaces, sparse_factorize,
               KroneckerTerm, KroneckerLinearOperator, KroneckerBlockOperator, _KronBlock,
               _ghost_kron_closures
using DifferentiationInterface
using ForwardDiff
using Kronecker: Kronecker
using LinearAlgebra: ldiv!, mul!
using Polyester
using Random
using SparseArrays: SparseMatrixCSC, nonzeros, sparse
using SparseConnectivityTracer: TracerSparsityDetector
using SparseMatricesCSR: SparseMatricesCSR
using SparseMatrixColorings: GreedyColoringAlgorithm
using ThreadTeams
using ..TestUtils: _fd, _have, ghost_mesh, thrown, with_mesh_seed, AD_COVERAGE_SHARDS,
                   AD_COVERAGE_B_GROUPS, TEST_FILE, TEST_SHARD, WITH_3D_TESTS

# The AD coverage matrix of docs/notes/internals/ad_coverage.md: each public feature's
# smallest differentiable call, through DifferentiationInterface with ForwardDiff and with
# Enzyme, under each execution policy, on a uniform and on a non-uniform mesh.
#
# ForwardDiff runs here, in this process. Enzyme runs in child Julia processes, because one
# of its aborts (`needsCacheWholeAllocation`) ends the process that met it, and its compile
# memory adds up across features: one child per policy and group of cells, each loading
# Enzyme through a temporary environment. A child is this file again, told what to run by
# the environment variable `BRAMBLE_AD_COVERAGE_CHILD`, and prints one `CELL` line per
# call. Without Enzyme in the environment the child cells are skipped.
#
# What each call is checked against: a cell passes when its gradient matches ForwardDiff on
# the same policy to 1e-8 relative (ForwardDiff itself against a central difference, and
# every component of that reference clearly non-zero, so a backend that drops a parameter
# cannot pass). A cell the page records as failing must throw, never return a wrong value.

const SEED = 1234
const NP = 3
const DIMS = (9, 9)
const POLICIES = (CpuSerial = Serial(), CpuThreaded = Parallel(), CpuPolyester = CpuPolyester())
# A cell with `team = true` runs under `CpuThreadTeams` too.
const ALL_POLICIES = (; POLICIES..., CpuThreadTeams = CpuThreadTeams())
const MESHES = (:uniform, :nonuniform)
const ENZYME_TOML = "[deps]\nEnzyme = \"7da242da-08ed-463a-9acd-ee780be4f1d9\"\n"
const CHILD = get(ENV, "BRAMBLE_AD_COVERAGE_CHILD", "")

# --- The calls ---------------------------------------------------------------------- #

_basis(n) = randn(MersenneTwister(SEED), n, NP)
_start() = [0.5 + 0.3 * sin(k) for k in 1:NP]

# A mesh of `dims` nodes on `[0, b] x [0, 1]`, uniform or seeded non-uniform, under `policy`.
function _mesh(policy, kind::Symbol, dims::NTuple{2, Int} = DIMS, b = 1.0)
    with_mesh_seed(SEED) do
        mesh(domain(interval(0.0, b) × interval(0.0, 1.0)), dims,
            kind === :uniform ? (true, true) : (false, false);
            backend = backend(policy = policy))
    end
end

function _mesh1d(policy, kind::Symbol, n = 17)
    with_mesh_seed(SEED) do
        mesh(domain(interval(0.0, 1.0)), n, kind === :uniform; backend = backend(policy = policy))
    end
end

# A 5 x 5 x 5 mesh on the unit cube (#1128), uniform or seeded non-uniform, under `policy`.
function _mesh3d(policy, kind::Symbol)
    with_mesh_seed(SEED) do
        mesh(domain(interval(0.0, 1.0) × interval(0.0, 1.0) × interval(0.0, 1.0)),
            (5, 5, 5), kind === :uniform ? (true, true, true) : (false, false, false);
            backend = backend(policy = policy))
    end
end

# A grid function holding `shift + B p`.
function _field(W, B, p::AbstractVector{T}; shift = 0.0) where {T}
    u = element(W, T)
    parent(u) .= shift .+ B * p
    return u
end

# A builder is `(policy, kind) -> (f, x)`: a scalar function of the parameters `x`.
function build_mesh(policy, kind)
    f(p) = begin
        W = gridspace(_mesh(policy, kind, DIMS, p[1]))
        sum(abs2, parent(D₋ₓ(Rₕ(W, x -> sin(x[1]) * x[2]^2 + x[1]))))
    end
    return f, [1.3]
end

function build_difference(policy, kind)
    W = gridspace(_mesh(policy, kind))
    B = _basis(ndofs(W))
    return p -> sum(abs2, parent(D₋ₓ(_field(W, B, p)))), _start()
end

function build_average(policy, kind)
    W = gridspace(_mesh(policy, kind))
    B = _basis(ndofs(W))
    return p -> (u = _field(W, B, p); sum(abs2, parent(Mₓ(u))) + sum(abs2, parent(Mᵧ(u)))),
    _start()
end

function build_laplacian(policy, kind)
    W = gridspace(_mesh(policy, kind))
    B = _basis(ndofs(W))
    return p -> sum(abs2, parent(Δₕ(_field(W, B, p)))), _start()
end

function build_inner(policy, kind)
    W = gridspace(_mesh(policy, kind))
    B = _basis(ndofs(W))
    w = element(W)
    parent(w) .= cos.(1:ndofs(W))
    return p -> (u = _field(W, B, p); innerₕ(u, w) + normₕ(u)^2), _start()
end

function build_composite(policy, kind)
    W = gridspace(_mesh(policy, kind), Val(2))
    function f(p)
        u = Rₕ(W, x -> (p[1] * sin(x[1]) + p[2] * x[2]^2, p[3] * x[1] * x[2] + p[1] * cos(x[2])))
        return sum(c -> sum(abs2, parent(c)), Iterators.flatten(εₕ(u)))
    end
    return f, _start()
end

function build_interpolate(policy, kind)
    W = gridspace(_mesh(policy, kind))
    return p -> sum(abs2, parent(Rₕ(W, x -> p[1] * sin(x[1]) + p[2] * x[2]^2 + p[3] * x[1]))),
    _start()
end

function build_average_cell(policy, kind)
    W = gridspace(_mesh(policy, kind))
    return p -> sum(abs2, parent(avgₕ(W, x -> p[1] * sin(x[1]) + p[2] * x[2]^2 + p[3] * x[1]))),
    _start()
end

function build_assemble_linear(policy, kind)
    W = gridspace(_mesh(policy, kind))
    B = _basis(ndofs(W))
    return p -> (u = _field(W, B, p); sum(abs2, assemble(form(W, v -> innerₕ(u, v))))), _start()
end

function build_assemble_diffusion(policy, kind)
    W = gridspace(_mesh(policy, kind))
    B = _basis(ndofs(W))
    function f(p)
        κ = _field(W, B, p; shift = 2.0)
        return sum(abs2, nonzeros(assemble(form(W, W, (U, V) -> inner₊(κ * ∇ₕ(U), ∇ₕ(V))))))
    end
    return f, _start()
end

function build_assemble_averaged(policy, kind)
    W = gridspace(_mesh(policy, kind))
    B = _basis(ndofs(W))
    function f(p)
        κ = _field(W, B, p; shift = 2.0)
        return sum(abs2, nonzeros(assemble(form(W, W, (U, V) -> inner₊(Mₕ(κ) * ∇ₕ(U), ∇ₕ(V))))))
    end
    return f, _start()
end

# Three summands, the third scaled by a constant: the shape of gpena/Bramble.jl#1124.
function build_assemble_three(policy, kind)
    W = gridspace(_mesh(policy, kind))
    B = _basis(ndofs(W))
    function f(p)
        κ = _field(W, B, p; shift = 2.0)
        a = form(W, W,
            (U, V) -> inner₊(κ * ∇ₕ(U), ∇ₕ(V)) + innerₕ(κ * U, V) + innerₕ(κ * U, 0.5 * D₋ᵧ(V)))
        return sum(abs2, nonzeros(assemble(a)))
    end
    return f, _start()
end

# The mesh endpoint through an assembly: the coordinates reach the form through its plan.
function build_assemble_mesh(policy, kind)
    function f(p)
        W = gridspace(_mesh(policy, kind, DIMS, p[1]))
        a = form(W, W, (U, V) -> inner₊(∇ₕ(U), ∇ₕ(V)) + innerₕ(U, V))
        return sum(abs2, nonzeros(assemble(a)))
    end
    return f, [1.3]
end

# `Mₕ(κ)` on a 3D mesh.
function build_assemble_averaged_3d(policy, kind)
    W = gridspace(_mesh3d(policy, kind))
    B = _basis(ndofs(W))
    function f(p)
        κ = _field(W, B, p; shift = 2.0)
        return sum(abs2, nonzeros(assemble(form(W, W, (U, V) -> inner₊(Mₕ(κ) * ∇ₕ(U), ∇ₕ(V))))))
    end
    return f, _start()
end

# The 3D linear form, `inner₊(κ∇U, ∇V)` and the difference operators on a grid function
# (#1128): the calls that work in 3D once `Mₕ(κ)` is set aside.
function build_assemble_linear_3d(policy, kind)
    W = gridspace(_mesh3d(policy, kind))
    B = _basis(ndofs(W))
    return p -> (u = _field(W, B, p); sum(abs2, assemble(form(W, v -> innerₕ(u, v))))), _start()
end

function build_assemble_diffusion_3d(policy, kind)
    W = gridspace(_mesh3d(policy, kind))
    B = _basis(ndofs(W))
    function f(p)
        κ = _field(W, B, p; shift = 2.0)
        return sum(abs2, nonzeros(assemble(form(W, W, (U, V) -> inner₊(κ * ∇ₕ(U), ∇ₕ(V))))))
    end
    return f, _start()
end

function build_difference_3d(policy, kind)
    W = gridspace(_mesh3d(policy, kind))
    B = _basis(ndofs(W))
    return p -> (u = _field(W, B, p); sum(abs2, parent(D₋ₓ(u))) + sum(abs2, parent(D₋₂(u)))),
    _start()
end

# The averaging operator `M₂` (the third axis) on a grid function: its reverse mode was
# `EnzymeNoTypeError` (gpena/Bramble.jl#1155), fixed in v4.2.4.
function build_average_z_3d(policy, kind)
    W = gridspace(_mesh3d(policy, kind))
    B = _basis(ndofs(W))
    return p -> sum(abs2, parent(M₂(_field(W, B, p)))), _start()
end

function build_assemble_dirichlet(policy, kind)
    W = gridspace(_mesh1d(policy, kind))
    B = _basis(ndofs(W))
    function f(p)
        κ = _field(W, B, p; shift = 2.0)
        A, F = assemble(form(W, W, (U, V) -> inner₊(κ * ∇ₕ(U), ∇ₕ(V))),
            form(W, v -> innerₕ(x -> 1.0 + x[1], v)); dirichlet = :boundary => x -> 0.0)
        return sum(abs2, nonzeros(A)) + sum(abs2, F)
    end
    return f, _start()
end

function build_assemble_dirichlet_2d(policy, kind)
    W = gridspace(_mesh(policy, kind))
    B = _basis(ndofs(W))
    function f(p)
        κ = _field(W, B, p; shift = 2.0)
        A, F = assemble(form(W, W, (U, V) -> inner₊(κ * ∇ₕ(U), ∇ₕ(V))),
            form(W, v -> innerₕ(x -> 1.0, v)); dirichlet = :boundary => x -> 0.0)
        return sum(abs2, nonzeros(A)) + sum(abs2, F)
    end
    return f, _start()
end

function build_pde_solve(policy, kind)
    W = gridspace(_mesh1d(policy, kind))
    B = _basis(ndofs(W))
    function f(p)
        κ = _field(W, B, p; shift = 2.0)
        A, F = assemble(form(W, W, (U, V) -> inner₊(κ * ∇ₕ(U), ∇ₕ(V))),
            form(W, v -> innerₕ(x -> 1.0 + x[1], v)); dirichlet = :boundary => x -> 0.0)
        return sum(abs2, pde_solve(A, F))
    end
    return f, _start()
end

# A form whose matrix is not symmetric, so a reverse that applied `A` for `Aᵀ` is caught.
_nonsymmetric(W) = form(W, W, (U, V) -> inner₊(∇ₕ(U), ∇ₕ(V)) + innerₕ(U, D₋ᵧ(V)))

function build_semidiscretize(policy, kind)
    W = gridspace(_mesh(policy, kind))
    B = _basis(ndofs(W))
    w = element(W)
    parent(w) .= cos.(1:ndofs(W))
    rhs = semidiscretize_rhs(semidiscretize(_nonsymmetric(W), form(W, v -> innerₕ(w, v))))
    function f(p)
        du = zeros(eltype(p), ndofs(W))
        rhs(du, B * p, nothing, 0.0)
        return sum(abs2, du)
    end
    return f, _start()
end

function build_matrix_free(policy, kind)
    W = gridspace(_mesh(policy, kind))
    B = _basis(ndofs(W))
    op = matrix_free_operator(_nonsymmetric(W))
    function f(p)
        y = zeros(eltype(p), size(op, 1))
        mul!(y, op, B * p)
        return sum(abs2, y)
    end
    return f, _start()
end

function build_kronecker(policy, kind)
    W = gridspace(_mesh(policy, kind))
    B = _basis(ndofs(W))
    K = kronecker_operator(_nonsymmetric(W))
    function f(p)
        y = zeros(eltype(p), size(K, 1))
        mul!(y, K, B * p)
        return sum(abs2, y)
    end
    return f, _start()
end

# `mul!` through a Kronecker operator with a banded axis-1 line, `K` built outside `f` so the
# parameter is the vector `x` (gpena/Bramble.jl#1585). `_kron_line_kinds` is what `mul!`
# calls to pick each line's kernel; `check` reads its result and the builder throws when the
# band is gone, so a fallback to the gather fails the ForwardDiff and Enzyme cells alike.
function _build_kronecker_band(policy, kind, a, check, what)
    W = gridspace(_mesh(policy, kind))
    B = _basis(ndofs(W))
    K = kronecker_operator(a(W))
    check(Bramble._kron_line_kinds(terms -> map(t -> t.line, terms), K.terms)) ||
        error("kronecker_band: ", what)
    function f(p)
        y = zeros(eltype(p), size(K, 1))
        mul!(y, K, B * p)
        return sum(abs2, y)
    end
    return f, _start()
end

# The operator's only banded line, run as a `_KronBand`.
function build_kronecker_band(policy, kind)
    _build_kronecker_band(policy, kind,
        W -> form(W, W, (U, V) -> innerₕ(D₋ₓ(U), V) + innerₕ(U, V)),
        lines -> any(L -> L isa Bramble._KronBand, lines), "no `_KronBand` line")
end

# Two `_KronTridiag` lines, one holding five bands: the three-branch `_kron_line_apply!`.
function build_kronecker_band_poisson(policy, kind)
    _build_kronecker_band(policy, kind,
        W -> form(W, W, (U, V) -> innerₕ(D₋ₓ(U), V) + inner₊(∇ₕ(U), ∇ₕ(V))),
        lines -> count(L -> L isa Bramble._KronTridiag, lines) == 2 &&
                 any(L -> L isa Bramble._KronTridiag && Bramble._kron_has_band(L), lines),
        "not two `_KronTridiag` lines with a five-band one")
end

# The `SparseMatrixCSC` of a Kronecker operator whose entries depend on the parameters.
# Enzyme differentiates the triplets that the three sites `push!` or `append!` (#1509). The
# operator is built once, outside `f`; `f(p)` rebuilds it with each term's scales replaced
# by a parameter (term `k` takes `p[mod1(k, NP)]`), keeping its factors, `line` and `rows`.
# It builds the terms directly, so the scale is the only active field and the cells pin the
# three sites on their own; `kronecker_operator_sparse` differentiates `kronecker_operator`.
_kron_scaled(t::KroneckerTerm, c) = KroneckerTerm((c,), t.factors, t.line, t.rows, t.symmetric)

# #1601: keep the `ntuple` closure to this one call. One that reads `K.terms[k]` five times is
# not inlined, and Enzyme then throws on its run-time `k` over a tuple of unlike terms.
function _kron_rescaled(K::KroneckerLinearOperator{T, D}, p, offset::Int = 0) where {T, D}
    terms = ntuple(k -> _kron_scaled(K.terms[k], p[mod1(offset + k, NP)]),
        Val(fieldcount(typeof(K.terms))))
    return KroneckerLinearOperator{eltype(p), D, typeof(terms)}(terms, K.dims, K.n)
end

function _kron_rescaled(K::KroneckerBlockOperator, p)
    nterms = map(b -> length(b.op.terms), K.blocks)
    blocks = ntuple(Val(fieldcount(typeof(K.blocks)))) do k
        b = K.blocks[k]
        _KronBlock(_kron_rescaled(b.op, p, sum(nterms[1:(k - 1)]; init = 0)), b.rows, b.cols, b.first)
    end
    return KroneckerBlockOperator{eltype(p), typeof(blocks), typeof(K.idle)}(
        blocks, K.idle, K.nrows, K.ncols)
end

# Through a `KroneckerLinearOperator`.
function build_kronecker_apply_sparse(policy, kind)
    W = gridspace(_mesh(policy, kind))
    K = kronecker_operator(_nonsymmetric(W))
    f(p) = sum(abs2, nonzeros(SparseMatrixCSC(_kron_rescaled(K, p))))
    return f, _start()
end

# Through a `KroneckerBlockOperator` of a composite form.
function build_kronecker_block_sparse(policy, kind)
    W = gridspace(_mesh(policy, kind), Val(2))
    K = kronecker_operator(form(W, W,
        (u, v) -> innerₕ(u(1), v(1)) + innerₕ(D₋ₓ(u(2)), D₋ₓ(v(2))) +
                  innerₕ(D₋ᵧ(u(2)), D₋ᵧ(v(1))) + innerₕ(u(2), v(2))))
    K isa KroneckerBlockOperator || error("not a block operator: $(typeof(K))")
    f(p) = sum(abs2, nonzeros(SparseMatrixCSC(_kron_rescaled(K, p))))
    return f, _start()
end

# The closures `_ghost_kron_closures` builds for a ghost space, the Robin coefficient `p[1]`
# making their values active. It calls `_ghost_kron_closures` directly, so the cell pins the
# closures on their own; `kronecker_operator_ghost` differentiates `kronecker_operator`.
function build_kronecker_ghost_closures(policy, kind)
    W = gridspace(ghost_mesh(policy, (7, 6)); ghosts = (:xmin, :xmax, :ymax))
    function f(p)
        C = constrained(W,
            u -> (:xmin => ∂ₙ(u) => 0.0, :xmax => p[1] * u + ∂ₙ(u) => 1.0,
                :ymin => u => 0.0, :ymax => ∂ₙ(u) => 1.0))
        Es = _ghost_kron_closures(C)
        return sum(abs2, nonzeros(Es[1])) + sum(abs2, nonzeros(Es[2]))
    end
    return f, [1.3]
end

# `kronecker_operator` itself, built inside `f` (gpena/Bramble.jl#1524): the `SparseMatrixCSC`
# of the operator of a form whose coefficients are the parameters.
function build_kronecker_operator_sparse(policy, kind)
    W = gridspace(_mesh(policy, kind))
    function f(p)
        a = form(W, W,
            (U, V) -> p[1] * inner₊(∇ₕ(U), ∇ₕ(V)) + p[2] * innerₕ(U, D₋ᵧ(V)) + p[3] * innerₕ(U, V))
        return sum(abs2, nonzeros(SparseMatrixCSC(kronecker_operator(a))))
    end
    return f, _start()
end

# A form that mixes `Ref` and number coefficients (gpena/Bramble.jl#1529): four `Ref`s on
# the gradient product and a number on the mass term.
function build_kronecker_operator_mixed(policy, kind)
    W = gridspace(_mesh(policy, kind))
    function f(p)
        rs = [Ref(p[k]) for k in 1:4]
        a = form(W, W, (U, V) -> sum(r * inner₊(∇ₕ(U), ∇ₕ(V)) for r in rs) + p[5] * innerₕ(U, V))
        return sum(abs2, nonzeros(SparseMatrixCSC(kronecker_operator(a))))
    end
    return f, [0.1 * k for k in 1:5]
end

# Sixteen distinct `Ref`s never merge, so the operator has 33 terms (gpena/Bramble.jl#1529).
function build_kronecker_operator_ref33(policy, kind)
    W = gridspace(_mesh(policy, kind))
    function f(p)
        rs = [Ref(p[k]) for k in 1:16]
        a = form(W, W, (U, V) -> sum(r * inner₊(∇ₕ(U), ∇ₕ(V)) for r in rs) + Ref(p[17]) * innerₕ(U, V))
        return sum(abs2, nonzeros(SparseMatrixCSC(kronecker_operator(a))))
    end
    return f, [0.1 * k for k in 1:17]
end

# A `Ref` coefficient inside one side of a term (gpena/Bramble.jl#1530): `U + Ref(p[1]) * D₋ₓ(U)`
# in the first argument of `innerₕ`, and a `Ref` on the other term.
function build_kronecker_operator_live(policy, kind)
    W = gridspace(_mesh(policy, kind))
    function f(p)
        a = form(W, W,
            (U, V) -> innerₕ(U + Ref(p[1]) * D₋ₓ(U), V) + Ref(p[2]) * innerₕ(U, D₋ᵧ(V)))
        return sum(abs2, nonzeros(SparseMatrixCSC(kronecker_operator(a))))
    end
    return f, [0.8, 0.6]
end

# The same on a constrained ghost space (gpena/Bramble.jl#1530).
function build_kronecker_operator_ghost_live(policy, kind)
    C = _ghost_space(policy, kind)
    function f(p)
        a = form(C, C, (U, V) -> innerₕ(U + Ref(p[1]) * D₊ₓ(U), V) + Ref(p[2]) * innerₕ(U, V))
        return sum(abs2, nonzeros(SparseMatrixCSC(kronecker_operator(a))))
    end
    return f, [0.8, 0.6]
end

# The same through `kronecker_operator(::GhostBilinearForm)`, on `_ghost_space`.
function build_kronecker_operator_ghost(policy, kind)
    C = _ghost_space(policy, kind)
    function f(p)
        a = form(C, C, (U, V) -> p[1] * innerₕ(D₊ₓ(U), V) + p[2] * innerₕ(U, V))
        return sum(abs2, nonzeros(SparseMatrixCSC(kronecker_operator(a))))
    end
    return f, [0.8, 0.6]
end

# A ghost space: the parameters scale the form's coefficients, the relation data are
# constants. The Robin coefficient and the Neumann data are fixed.
function _ghost_space(policy, kind)
    Ωₕ = ghost_mesh(policy, (7, 6))
    return constrained(gridspace(Ωₕ; ghosts = (:xmin, :xmax, :ymax)),
        u -> (:xmin => ∂ₙ(u) => 0.0, :xmax => 2.0 * u + ∂ₙ(u) => 1.0,
            :ymin => u => 0.0, :ymax => ∂ₙ(u) => 1.0))
end

function build_ghost_assemble(policy, kind)
    C = _ghost_space(policy, kind)
    l = form(C, v -> innerₕ(x -> 1.0 + x[1], v))
    function f(p)
        a = form(C, C, (U, V) -> p[1] * innerₕ(-Δₕ(U), V) + p[2]^2 * innerₕ(U, V))
        A, F = assemble(a, l)
        return sum(abs2, nonzeros(A)) + 1e4 * p[3] * sum(F)
    end
    return f, _start()
end

# The same space with a form that reads no ghost: `inner₊` differences stay on the physical
# nodes, so only the reduction onto the ghost space is differentiated.
function build_ghost_inner(policy, kind)
    C = _ghost_space(policy, kind)
    l = form(C, v -> innerₕ(x -> 1.0 + x[1], v))
    function f(p)
        a = form(C, C, (U, V) -> p[1] * inner₊(∇ₕ(U), ∇ₕ(V)) + p[2]^2 * innerₕ(U, V))
        A, F = assemble(a, l)
        return sum(abs2, nonzeros(A)) + 1e4 * p[3] * sum(F)
    end
    return f, _start()
end

# The same space with relation data that depend on the parameter, and with a Robin
# coefficient that does.
function build_ghost_param(policy, kind, what::Symbol)
    W = gridspace(ghost_mesh(policy, (7, 6)); ghosts = (:xmin, :xmax, :ymax))
    function f(p)
        β = what === :robin ? p[1] : 2.0
        g = what === :data ? p[1] : 1.0
        C = constrained(W,
            u -> (:xmin => ∂ₙ(u) => 0.0, :xmax => β * u + ∂ₙ(u) => g,
                :ymin => u => 0.0, :ymax => ∂ₙ(u) => 1.0))
        a = form(C, C, (U, V) -> innerₕ(-Δₕ(U), V) + innerₕ(U, V))
        A, F = assemble(a, form(C, v -> innerₕ(x -> 1.0 + x[1], v)))
        return sum(abs2, nonzeros(A)) + sum(abs2, F)
    end
    return f, [1.3]
end
build_ghost_data(policy, kind) = build_ghost_param(policy, kind, :data)
build_ghost_robin(policy, kind) = build_ghost_param(policy, kind, :robin)

# A conormal relation `∂ₙ(u; K)` with a full `K` couples the ghosts of a corner, so the
# closure solves a dense block (gpena/Bramble.jl#1176, #1181); the datum depends on `p`.
function build_ghost_conormal(policy, kind)
    W = gridspace(ghost_mesh(policy, (7, 6)); ghosts = :boundary)
    K = [2.0 1.0; 1.0 2.0]
    function f(p)
        g = p[1]
        C = constrained(W,
            u -> map(F -> F => ∂ₙ(u; K) => (y -> g * (y[1] - y[2])), (:xmin, :xmax, :ymin, :ymax)))
        return sum(abs2, C.d) + sum(abs2, nonzeros(C.E))
    end
    return f, [1.3]
end

# The same relations on the composite space `W × W`, the datum of the first component
# depending on `p` (gpena/Bramble.jl#1180).
function build_ghost_composite_relation(policy, kind)
    W = gridspace(ghost_mesh(policy, (7, 6)); ghosts = (:xmin, :xmax, :ymax))
    rels(g) = u -> (:xmin => ∂ₙ(u(1)) => 0.0, :xmax => 2.0 * u(1) + ∂ₙ(u(1)) => g,
        :ymin => u(1) => 0.0, :ymax => ∂ₙ(u(1)) => 1.0, :xmin => ∂ₙ(u(2)) => 0.0,
        :xmax => ∂ₙ(u(2)) => 1.0, :ymin => u(2) => 0.0, :ymax => ∂ₙ(u(2)) => 0.5)
    function f(p)
        E, d = Bramble.closure(constrained(W × W, rels(p[1])))
        return sum(abs2, nonzeros(E)) + sum(abs2, d)
    end
    return f, [1.3]
end

# `build_ghost_assemble` on a (4, 4, 3) mesh with ghosts on `:xmin` and `:zmax` (gpena/Bramble.jl
# #1173, #1177). The cut leaves a region that the walk visits in slabs; a ghost space keeping
# more than 7/8 of its points walks whole and skips the loops the cell is there to run.
function build_ghost_assemble_3d(policy, kind)
    C = constrained(gridspace(ghost_mesh(policy, (4, 4, 3)); ghosts = (:xmin, :zmax)),
        u -> (:xmin => ∂ₙ(u) => 1.0, :zmax => 2.0 * u + ∂ₙ(u) => 1.0, :ymin => u => 0.0))
    l = form(C, v -> innerₕ(x -> 1.0 + x[1], v))
    function f(p)
        a = form(C, C, (U, V) -> p[1] * innerₕ(-Δₕ(U), V) + p[2]^2 * innerₕ(U, V))
        A, F = assemble(a, l)
        return sum(abs2, nonzeros(A)) + 1e4 * p[3] * sum(F)
    end
    return f, _start()
end

# `C^2` of a 2D ghost space with `Δₕ` on both components and a coupling term, assembled with
# the parameters in the form (gpena/Bramble.jl#1174).
function build_ghost_composite(policy, kind)
    C = constrained(gridspace(ghost_mesh(policy, (6, 5)); ghosts = (:xmin, :ymax)),
        u -> (:xmin => ∂ₙ(u) => 1.0, :ymax => u + ∂ₙ(u) => 0.0, :xmax => u => 0.0,
            :ymin => u => 0.0))
    W = C^2
    l = form(W, v -> innerₕ(x -> x[1] + 1.0, v(1)) + innerₕ(x -> 1.0, v(2)))
    function f(p)
        a = form(W, W,
            (u, v) -> p[1] * innerₕ(-Δₕ(u(1)), v(1)) + p[2]^2 * innerₕ(-Δₕ(u(2)), v(2)) +
                      innerₕ(u(2), v(1)))
        A, F = assemble(a, l)
        return sum(abs2, nonzeros(A)) + 1e4 * p[3] * sum(F)
    end
    return f, _start()
end

# The load alone: the form is constant and the parameters enter only the linear form, so the
# derivative must reach the load's own buffer (gpena/Bramble.jl#1127, the load half).
function build_ghost_load(policy, kind)
    C = _ghost_space(policy, kind)
    a = form(C, C, (U, V) -> innerₕ(U, V))
    function f(p)
        l = form(C, v -> innerₕ(x -> p[1] * (1.0 + x[1]) + p[2], v))
        _, F = assemble(a, l)
        return p[3] * sum(F) + sum(abs2, F)
    end
    return f, _start()
end

# The residual `sd(du, u, p, t)` of a ghost semidiscretisation, which a stiff integrator's
# Jacobian differentiates, with time-dependent relation data (gpena/Bramble.jl#1434). The
# call is inferred here, as in every cell. A dynamic call ends the process in forward mode;
# test/ext/enzyme_upstream_pins.jl pins it (EnzymeAD/Enzyme.jl#4142).
function build_ghost_residual(policy, kind)
    Ωₕ = ghost_mesh(policy, (7, 6))
    C = constrained(gridspace(Ωₕ; ghosts = (:xmin, :xmax, :ymax)),
        u -> (:xmin => ∂ₙ(u) => 0.0, :xmax => u + ∂ₙ(u) => (x, t) -> t * x[2],
            :ymin => u => (x, t) -> sin(t) * x[1], :ymax => ∂ₙ(u) => 1.0))
    sd = semidiscretize(form(C, C, (u, v) -> innerₕ(-Δₕ(u), v)),
        form(C, v -> innerₕ(x -> 1.0 + x[1], v)))
    n = ndofs(C)
    B = _basis(n)
    function f(p)
        du = zeros(eltype(p), n)
        sd(du, B * p, nothing, 0.7)
        return sum(abs2, du)
    end
    return f, _start()
end

# The runtime operators on a `GhostVector`, in place.
function build_ghost_runtime(policy, kind)
    C = _ghost_space(policy, kind)
    B = _basis(42)
    function f(p)
        v = update_ghosts!(GhostVector(C, B * p), C)
        out = zeros(eltype(p), 42)
        Δₕ!(out, v)
        return sum(abs2, out)
    end
    return f, _start()
end

# The first difference along x reads the ghosts at `:xmin` and `:xmax`.
function build_ghost_stencil(policy, kind)
    C = _ghost_space(policy, kind)
    B = _basis(42)
    function f(p)
        v = update_ghosts!(GhostVector(C, B * p), C)
        out = zeros(eltype(p), 42)
        centered_difference!(out, v, Val(1))
        return sum(abs2, out)
    end
    return f, _start()
end

# The diffusion residual of test/ext/sparse_ad_ext.jl: `A(u) u - F`.
policy_α(u) = 3 + 1 / (1 + u^2)

function sparse_problem(policy, kind)
    W = gridspace(_mesh1d(policy, kind, 41))
    g = element(W)
    avgₕ!(g, x -> exp(x[1]))
    F = assemble(form(W, v -> innerₕ(g, v)))
    diffusion(u) = form(W, W, (U, V) -> inner₊(policy_α.(Mₕ(u)) * ∇ₕ(U), ∇ₕ(V)))
    function residual(u::AbstractVector{T}) where {T}
        uₕ = element(W, T)
        uₕ .= u
        return assemble(diffusion(uₕ); dirichlet = :boundary) * u .- F
    end
    return residual, diffusion(element(W, 0.0)), [0.1 + 0.01 * i for i in 1:ndofs(W)]
end

# --- The geometric inputs (#1171) ------------------------------------------------- #

# A 12 x 12 mesh of `box` carrying the marker `pair`, uniform or seeded non-uniform, under
# `policy`: the grid-fitted mesh of a polygon or a level set.
function _marker_mesh(policy, kind::Symbol, box, pair::Pair)
    with_mesh_seed(SEED) do
        mesh(domain(box, pair), (12, 12), kind === :uniform ? (true, true) : (false, false);
            backend = backend(policy = policy))
    end
end

const POLYGON_BOX = interval(0.0, 3.0) × interval(0.0, 3.0)
const SQUARE = [(0.0, 0.0), (2.0, 0.0), (2.0, 2.0), (0.0, 2.0)]
_polygon_mesh(policy, kind, V = SQUARE) = _marker_mesh(policy, kind, POLYGON_BOX, :P => polygon(V))

# The Dirichlet datum `p₁ x₁ + p₂ x₂²` of the polygon spaces (#1170), on a mesh built
# outside `f`; it reaches the load through the boundary columns the reduction moves.
function build_polygon_datum(policy, kind)
    Ωₕ = _polygon_mesh(policy, kind)
    function f(p)
        U, W = polygon_spaces(Ωₕ, :P, x -> p[1] * x[1] + p[2] * x[2]^2)
        _, F = assemble(form(U, W, (u, v) -> inner₊(∇ₕ(u), ∇ₕ(v))),
            form(W, v -> innerₕ(x -> 1.0, v)))
        return sum(abs2, F)
    end
    return f, [0.5, 0.8]
end

# A coefficient and a load of the form on the polygon spaces, the datum fixed.
function _polygon_coefficient(Ωₕ, p)
    U, W = polygon_spaces(Ωₕ, :P, x -> 1.0 + x[1])
    A, F = assemble(form(U, W, (u, v) -> p[1] * inner₊(∇ₕ(u), ∇ₕ(v)) + p[2]^2 * innerₕ(u, v)),
        form(W, v -> innerₕ(x -> p[3] * (1.0 + x[1]), v)))
    return sum(abs2, nonzeros(A)) + sum(abs2, F)
end

function build_polygon_coefficient(policy, kind)
    Ωₕ = _polygon_mesh(policy, kind)
    return p -> _polygon_coefficient(Ωₕ, p), [0.5, 0.8, 1.1]
end

# The same call with the mesh built inside `f`, the vertices constant.
function build_polygon_mesh_inside(policy, kind)
    return p -> _polygon_coefficient(_polygon_mesh(policy, kind), p), [0.5, 0.8, 1.1]
end

# The mass matrix of a mesh built inside `f`: it reads the node coordinates, which a vertex
# or a level-set parameter moves, and no cell of it is near-singular.
function _mass_of(Ωₕ)
    W = gridspace(Ωₕ)
    return sum(abs2, nonzeros(assemble(form(W, W, (U, V) -> innerₕ(U, V)))))
end

# The vertices of the polygon, a rectangle of the square's corner, as the parameters.
function build_polygon_vertices(policy, kind)
    function f(p)
        V = [(0.0, 0.0), (p[1], 0.0), (p[1], p[2]), (0.0, p[2])]
        return _mass_of(_polygon_mesh(policy, kind, V))
    end
    return f, [2.0, 1.8]
end

# The circle `x₁² + x₂² − r²` at `r = 0.605`, the radius as the parameter.
function build_levelset_parameter(policy, kind)
    function f(p)
        φ = x -> x[1]^2 + x[2]^2 - p[1]^2
        box = interval(-1.0, 1.0) × interval(-1.0, 1.0)
        return _mass_of(_marker_mesh(policy, kind, box, :D => levelset(φ)))
    end
    return f, [0.605]
end

# The level-set mesh of `φ = x₁² + x₂² - 0.605²` on `box`, built inside the differentiated function.
_levelset_fixed(policy, kind, box) = _marker_mesh(policy, kind, box, :D => levelset(x -> x[1]^2 + x[2]^2 - 0.605^2))

# A level-set mesh whose box is constant and built inside `f`: the box is no input, so the
# parameter reaches the mass matrix through a factor only (gpena/Bramble.jl#1211).
function build_levelset_box_constant(policy, kind)
    f(p) = p[1]^2 * _mass_of(_levelset_fixed(policy, kind, interval(-1.0, 1.0) × interval(-1.0, 1.0)))
    return f, [0.8]
end

# The box half-width as the parameter: the grid lines are fitted to `φ = 0` and carry no
# derivative of the box, so both modes refuse it.
function build_levelset_box(policy, kind)
    f(p) = _mass_of(_levelset_fixed(policy, kind, interval(-p[1], p[1]) × interval(-1.0, 1.0)))
    return f, [1.0]
end

# `copy` of a mesh whose endpoint is the parameter: the points are `x₀ + (x₁ - x₀) i / 4`, so
# their sum has derivative 2.5 at any `p`. An inactive `copy` once gave zero (gpena/Bramble.jl#1212).
function build_mesh_copy_1d(policy, kind)
    f(p) = sum(points(copy(mesh(domain(interval(0.0, p[1])), 5, true; backend = backend(policy = policy)))))
    return f, [1.0]
end

function build_mesh_copy_nd(policy, kind)
    function f(p)
        Ωₕ = mesh(domain(interval(0.0, p[1]) × interval(0.0, 1.0)), (5, 4), (true, true);
            backend = backend(policy = policy))
        return sum(points(copy(Ωₕ))[1])
    end
    return f, [1.0]
end

oracle_mesh_copy(policy, kind) = (p -> 2.5 * p[1], [1.0])

# A point load on the 9 x 9 mesh, read through a fixed weight vector, off every node.
const DIRAC_POINT = (0.347, 0.612)

function build_dirac_location(policy, kind)
    W = gridspace(_mesh(policy, kind))
    c = cos.(1:ndofs(W))
    return p -> sum(c .* assemble(form(W, v -> innerₕ(dirac((p[1], p[2]), 2.0), v)))),
    collect(DIRAC_POINT)
end

function build_dirac_strength(policy, kind)
    W = gridspace(_mesh(policy, kind))
    return p -> sum(abs2, assemble(form(W, v -> innerₕ(dirac(DIRAC_POINT, p[1]), v)))), [2.5]
end

# --- The solver routes (#1165 to #1169) ------------------------------------------- #

# The solver cells run on the meshes the probes of the plan used: 17 x 17 uniform and 9 x 9
# seeded non-uniform in 2D, and 17 nodes in 1D for the factorizations.
_solver_mesh(policy, kind) = _mesh(policy, kind, kind === :uniform ? (17, 17) : (9, 9))

_load(n) = [1.0 + sin(i) for i in 1:n]

# The 1D diffusion system of the factorization cells: `κ` is `2 + B p`, the load a fixed
# function. `a(p)` is the form and `l` the linear form.
function _factor_system(policy, kind)
    W = gridspace(_mesh1d(policy, kind))
    B = _basis(ndofs(W))
    a(p) = (κ = _field(W, B, p; shift = 2.0);
        form(W, W, (U, V) -> inner₊(κ * ∇ₕ(U), ∇ₕ(V))))
    l = form(W, v -> innerₕ(x -> 1.0 + x[1], v))
    return W, B, a, l
end

# A factorization built inside the differentiated function from an active matrix
# (gpena/Bramble.jl#1165, departure D8).
function build_factor_matrix(policy, kind)
    _, _, a, l = _factor_system(policy, kind)
    function f(p)
        A, F = assemble(a(p), l; dirichlet = :boundary => x -> 0.0)
        return sum(abs2, pde_solve(sparse_factorize(A), F))
    end
    return f, _start()
end

# The factorization of the matrix at `_start()`, built outside the differentiated function,
# and a load that depends on the parameters.
function _factor_kept(policy, kind)
    W, B, a, l = _factor_system(policy, kind)
    A₀, F₀ = assemble(a(_start()), l; dirichlet = :boundary => x -> 0.0)
    return W, B, sparse_factorize(A₀), F₀
end

function build_factor_load(policy, kind)
    _, B, fact, F₀ = _factor_kept(policy, kind)
    return p -> sum(abs2, pde_solve(fact, (1 + p[1]) .* F₀ .+ B * p)), _start()
end

# The same solve in place, into a grid function of the parameters' type.
function build_factor_ldiv(policy, kind)
    W, B, fact, F₀ = _factor_kept(policy, kind)
    function f(p)
        u = element(W, eltype(p))
        ldiv!(u, fact, (1 + p[1]) .* F₀ .+ B * p)
        return sum(abs2, parent(u))
    end
    return f, _start()
end

# `pde_solve(RankOneUpdate(A, σ, w, w), F)` with `A` and `F` active, against the plain solve
# of `A + w wᵀ`, the same system without the border (gpena/Bramble.jl#1166).
function _rank_one_calls(policy, kind)
    W = gridspace(_mesh1d(policy, kind))
    B = _basis(ndofs(W))
    w = ones(ndofs(W))
    F₀ = _load(ndofs(W))
    function mat(p)
        κ = _field(W, B, p; shift = 2.0)
        return assemble(form(W, W, (U, V) -> inner₊(κ * ∇ₕ(U), ∇ₕ(V))))
    end
    rank_one(p) = sum(abs2, pde_solve(Bramble.RankOneUpdate(mat(p), 1.0, w, w), (1 + p[1]) .* F₀))
    plain(p) = sum(abs2, pde_solve(mat(p) + sparse(w * w'), (1 + p[1]) .* F₀))
    return rank_one, plain
end
build_rank_one(policy, kind) = (first(_rank_one_calls(policy, kind)), _start())
oracle_rank_one(policy, kind) = (last(_rank_one_calls(policy, kind)), _start())

# `fdm_solve` with a constant form built inside the function and an active load, and with an
# active coefficient, which both backends refuse (gpena/Bramble.jl#1167). One parameter: the
# forward rule has width 1 only, and DI's forward gradient batches at the parameters' number.
function build_fdm_load(policy, kind)
    W = gridspace(_solver_mesh(policy, kind))
    F₀ = _load(ndofs(W))
    function f(p)
        a = form(W, W, (U, V) -> 1.3 * inner₊(∇ₕ(U), ∇ₕ(V)))
        return sum(abs2, fdm_solve(a, (1 + p[1]) .* F₀; dirichlet = :boundary))
    end
    return f, [0.4]
end

function build_fdm_coefficient(policy, kind)
    W = gridspace(_solver_mesh(policy, kind))
    F₀ = _load(ndofs(W))
    function f(p)
        a = form(W, W, (U, V) -> p[1] * inner₊(∇ₕ(U), ∇ₕ(V)))
        return sum(abs2, fdm_solve(a, F₀; dirichlet = :boundary))
    end
    return f, [1.3]
end

# `gmg_solve` (gpena/Bramble.jl#1168). The mesh is built outside `f`, and the oracle is
# ForwardDiff of the direct solve of the same system: the multigrid iteration stops at
# `tol`, so its own derivative is exact only to about that.
const GMG_TOL = 1e-10
_gmg_form(V) = form(V, V, (u, v) -> innerₕ(u, v) + 0.7 * inner₊(∇ₕ(u), ∇ₕ(v)))

# A scalar `c` and a grid function filled with `d` as coefficients: one closure type, so the
# nested Enzyme call of the reverse rule compiles once.
function _gmg_both(c, d)
    return V -> (κ = element(V, typeof(d));
        fill!(parent(κ), d);
        form(V, V, (u, v) -> innerₕ(u, v) + c * inner₊(κ * ∇ₕ(u), ∇ₕ(v))))
end

function _gmg_load_calls(policy, kind)
    Ωₕ = _solver_mesh(policy, kind)
    W = gridspace(Ωₕ)
    B = _basis(npoints(Ωₕ))
    b₀ = _load(npoints(Ωₕ))
    load(p) = b₀ .+ B * p
    gmg_load(p) = sum(abs2, parent(gmg_solve(_gmg_form, Ωₕ, load(p); tol = GMG_TOL)))
    direct_load(p) = sum(abs2, pde_solve(assemble(_gmg_form(W)), load(p)))
    return gmg_load, direct_load
end

function _gmg_coefficient_calls(policy, kind)
    Ωₕ = _solver_mesh(policy, kind)
    W = gridspace(Ωₕ)
    b₀ = _load(npoints(Ωₕ))
    gmg_coef(p) = sum(abs2,
        parent(gmg_solve(_gmg_both(p[1], p[2]), Ωₕ, p[3] .* b₀; tol = GMG_TOL)))
    direct_coef(p) = sum(abs2, pde_solve(assemble(_gmg_both(p[1], p[2])(W)), p[3] .* b₀))
    return gmg_coef, direct_coef
end
build_gmg_load(policy, kind) = (first(_gmg_load_calls(policy, kind)), _start())
oracle_gmg_load(policy, kind) = (last(_gmg_load_calls(policy, kind)), _start())
build_gmg_coefficient(policy, kind) = (first(_gmg_coefficient_calls(policy, kind)), _start())
oracle_gmg_coefficient(policy, kind) = (last(_gmg_coefficient_calls(policy, kind)), _start())

# The Chebyshev preconditioner applied to a load: its λmax estimate draws the start vector
# in the coefficients' type (gpena/Bramble.jl#1169).
function build_chebyshev(policy, kind)
    W = gridspace(_solver_mesh(policy, kind))
    x = [sin(i) for i in 1:ndofs(W)]
    function f(p)
        a = form(W, W, (u, v) -> p[2] * innerₕ(u, v) + p[1] * inner₊(∇ₕ(u), ∇ₕ(v)))
        return sum(abs2, chebyshev_preconditioner(a) \ ((1 + p[3]) .* x))
    end
    return f, _start()
end

# The ILU(0) preconditioner built from a form with active coefficients and applied to a
# scaled load: the factorization and both triangular sweeps are differentiated.
function build_ilu(policy, kind)
    W = gridspace(_solver_mesh(policy, kind))
    x = [sin(i) for i in 1:ndofs(W)]
    function f(p)
        a = form(W, W, (u, v) -> p[2] * innerₕ(u, v) + p[1] * inner₊(∇ₕ(u), ∇ₕ(v)))
        return sum(abs2, ilu_preconditioner(a) \ ((1 + p[3]) .* x))
    end
    return f, _start()
end

# The row engine at `grain = 2`, so that a level of the 17 x 17 mesh enters a threaded region
# under `CpuPolyester` and `CpuThreadTeams`: the default grain leaves every level serial there,
# as in the `ilu` cell. Enzyme reverse runs the rules on `_ilu0_refactor!` and `ldiv!`
# (gpena/Bramble.jl#1492), forward the factorization and both sweeps through the levels.
function build_ilu_threaded(policy, kind)
    W = gridspace(_solver_mesh(policy, kind))
    x = [sin(i) for i in 1:ndofs(W)]
    grain = 2
    a(p) = form(W, W, (u, v) -> p[2] * innerₕ(u, v) + p[1] * inner₊(∇ₕ(u), ∇ₕ(v)))
    rows(p) = Bramble._ilu0_rows(assemble(a(p)), policy; grain = grain)
    f(p) = sum(abs2, rows(p) \ ((1 + p[3]) .* x))
    p₀ = _start()
    # `rows` is the preconditioner `f` builds, so a grain that threads no level fails here
    if policy isa Union{CpuPolyester, CpuThreadTeams} && Threads.nthreads() > 1
        Bramble._ilu_threaded_levels(rows(p₀)) > 0 || error("ilu_threaded: no level enters a threaded region")
    end
    return f, p₀
end

# The same form on a CSR mesh, through `ilu_preconditioner(a)`: the one-based CSR matrix goes
# to the row engine with no CSC copy.
function build_ilu_csr(policy, kind)
    Ωₕ = with_mesh_seed(SEED) do
        dims = kind === :uniform ? (17, 17) : (9, 9)
        mesh(domain(interval(0.0, 1.0) × interval(0.0, 1.0)), dims,
            kind === :uniform ? (true, true) : (false, false); backend = csr_backend(policy = policy))
    end
    W = gridspace(Ωₕ)
    x = [sin(i) for i in 1:ndofs(W)]
    function f(p)
        a = form(W, W, (u, v) -> p[2] * innerₕ(u, v) + p[1] * inner₊(∇ₕ(u), ∇ₕ(v)))
        return sum(abs2, ilu_preconditioner(a) \ ((1 + p[3]) .* x))
    end
    return f, _start()
end

# The IC(0) preconditioner of a symmetric form with the Dirichlet rows symmetrized away.
function build_ic(policy, kind)
    W = gridspace(_solver_mesh(policy, kind))
    x = [sin(i) for i in 1:ndofs(W)]
    function f(p)
        a = form(W, W, (u, v) -> p[2] * innerₕ(u, v) + p[1] * inner₊(∇ₕ(u), ∇ₕ(v)))
        return sum(abs2, ic_preconditioner(a; dirichlet = :boundary) \ ((1 + p[3]) .* x))
    end
    return f, _start()
end

# --- The cells -------------------------------------------------------------------- #

# `feature` is the row of the page and `group` the child process that runs the cell's Enzyme
# half. `fd`, `rev` and `fwd` are what the page records for ForwardDiff, Enzyme reverse and
# Enzyme forward. Where the policies differ, `rev`, `fwd` and the error texts are a
# NamedTuple by policy. `kinds` are the meshes a cell runs on.
#
# `:ok` means the gradient matches ForwardDiff's. `:throws` means an error whose message
# contains `fd_err`, `rev_err` or `fwd_err`. `:aborts` means Enzyme ends the process, whose
# output contains `rev_err` or `fwd_err`. `:wrong` is a gradient that differs from
# ForwardDiff's, a known upstream bug. `:skip` is a call not run. A `slow` cell compiles for
# tens of minutes before Enzyme fails, so it runs only with `BRAMBLE_AD_COVERAGE_SLOW=true`.
# An `oracle` is a builder of the same call with an exact derivative (a direct solve for an
# iterative one, the plain system for a refused one): the cell's gradients are compared with
# its ForwardDiff gradient to `tol`, in place of the call's own. A `team` cell runs under
# `CpuThreadTeams` as well, in a child of its own on the CpuPolyester `:a` shard.
function cell(name, feature, group, build; fd = :ok, rev = :ok, fwd = :ok, fd_err = "", rev_err = "",
        fwd_err = rev_err, kinds = MESHES, slow = false, oracle = nothing, tol = 1e-8, team = false)
    (; name, feature, group, build, fd, rev,
        fwd, fd_err, rev_err, fwd_err, kinds, slow, oracle, tol, team)
end

_policies(c) = pairs(c.team ? ALL_POLICIES : POLICIES)

const CELLS = (
    cell(:mesh_endpoint, "mesh", :dense, build_mesh),
    cell(:difference, "operator", :dense, build_difference),
    cell(:average, "operator", :dense, build_average),
    cell(:laplacian, "operator", :dense, build_laplacian),
    cell(:inner_norm, "operator", :dense, build_inner),
    cell(:composite, "operator", :dense, build_composite),
    cell(:interpolate, "interpolation", :dense, build_interpolate),
    cell(:cell_average, "interpolation", :dense, build_average_cell),
    cell(:assemble_linear, "assemble", :assemble, build_assemble_linear),
    cell(:assemble_diffusion, "assemble", :assemble, build_assemble_diffusion),
    cell(:assemble_averaged, "assemble", :assemble, build_assemble_averaged),
    # Forward mode was wrong under all three policies (relative error 0.17 uniform, 0.10
    # non-uniform, measured 2026-11-07), gpena/Bramble.jl#1124, fixed in v4.2.4 by holding
    # `SpaceWeights` by reference. A child of its own, like `boundary`: with the other
    # `assemble` cells, `CpuThreaded` peaks at 10 GB.
    cell(:assemble_three, "assemble", :three, build_assemble_three),
    cell(:assemble_dirichlet, "assemble", :assemble, build_assemble_dirichlet),
    cell(:mesh_copy_1d, "mesh", :geometry, build_mesh_copy_1d, oracle = oracle_mesh_copy,
        kinds = (:uniform,)),
    cell(:mesh_copy_nd, "mesh", :geometry, build_mesh_copy_nd, oracle = oracle_mesh_copy,
        kinds = (:uniform,)),
    cell(:assemble_mesh, "mesh", :geometry, build_assemble_mesh,
        rev = (CpuSerial = :ok, CpuThreaded = :skip, CpuPolyester = :skip),
        fwd = (CpuSerial = :ok, CpuThreaded = :skip, CpuPolyester = :skip)),
    # 3D (#1128). `Mₕ(κ)` and `M₂` differentiate at Enzyme's default type-analysis bounds
    # under all three policies (#1154, #1155); the other 3D cells ran under `CpuSerial` only.
    cell(:assemble_linear_3d, "assemble", :threed, build_assemble_linear_3d,
        rev = (CpuSerial = :ok, CpuThreaded = :skip, CpuPolyester = :skip),
        fwd = (CpuSerial = :ok, CpuThreaded = :skip, CpuPolyester = :skip)),
    cell(:assemble_diffusion_3d, "assemble", :threed, build_assemble_diffusion_3d,
        rev = (CpuSerial = :ok, CpuThreaded = :skip, CpuPolyester = :skip),
        fwd = (CpuSerial = :ok, CpuThreaded = :skip, CpuPolyester = :skip)),
    cell(:difference_3d, "operator", :threed, build_difference_3d,
        rev = (CpuSerial = :ok, CpuThreaded = :skip, CpuPolyester = :skip),
        fwd = (CpuSerial = :ok, CpuThreaded = :skip, CpuPolyester = :skip)),
    # `M₂` on a grid function: the reverse memset was gpena/Bramble.jl#1155.
    cell(:average_z_3d, "operator", :threed, build_average_z_3d),
    cell(:assemble_averaged_3d, "assemble", :threed, build_assemble_averaged_3d),
    # Reverse was an abort (gpena/Bramble.jl#1126), gone since Enzyme 0.13.221; the
    # threaded cells are the same form under the other policies. A child of its own: with
    # the `assemble` cells, `CpuThreaded` peaks at 11 GB (3.2 GB alone, measured
    # 2026-11-07).
    cell(:assemble_dirichlet_2d, "assemble", :boundary, build_assemble_dirichlet_2d,
        rev = (CpuSerial = :ok, CpuThreaded = :ok, CpuPolyester = :ok),
        fwd = (CpuSerial = :ok, CpuThreaded = :ok, CpuPolyester = :ok), kinds = (:nonuniform,)),
    # Forward was `EnzymeNoDerivativeError` (gpena/Bramble.jl#1129), since fixed.
    cell(:pde_solve, "pde_solve", :solve, build_pde_solve),
    cell(:semidiscretize, "semidiscretize", :solve, build_semidiscretize),
    # The ghost residual (gpena/Bramble.jl#1434), both modes under the three policies.
    # Under the team too: Enzyme's reverse fails there when the time data share one region.
    cell(:ghost_residual, "semidiscretize", :solve, build_ghost_residual,
        kinds = (:nonuniform,), team = true),
    cell(:matrix_free, "matrix_free", :operators, build_matrix_free),
    cell(:kronecker, "kronecker", :operators, build_kronecker),
    # `mul!` through a banded Kronecker line (gpena/Bramble.jl#1585).
    cell(:kronecker_band, "kronecker", :operators, build_kronecker_band),
    cell(:kronecker_band_poisson, "kronecker", :operators, build_kronecker_band_poisson),
    # The `SparseMatrixCSC` of a Kronecker operator and the ghost closures, the three sites
    # that `push!` or `append!` triplets (gpena/Bramble.jl#1509).
    cell(:kronecker_ghost_closures, "kronecker", :operators, build_kronecker_ghost_closures,
        kinds = (:nonuniform,)),
    cell(:kronecker_block_sparse, "kronecker", :operators, build_kronecker_block_sparse),
    cell(:kronecker_apply_sparse, "kronecker", :operators, build_kronecker_apply_sparse),
    # `kronecker_operator` built inside `f` (gpena/Bramble.jl#1524). The ghost cell has a group
    # of its own: both modes compile in 230 to 235 s and peak at 3.7 to 4.2 GB, one child per
    # policy at 1 thread (2026-12-13), and part `:a`'s shared child holds a dozen groups.
    cell(:kronecker_operator_sparse, "kronecker", :operators, build_kronecker_operator_sparse,
        kinds = (:nonuniform,)),
    cell(:kronecker_operator_ghost, "kronecker", :kronecker_ghost, build_kronecker_operator_ghost,
        kinds = (:nonuniform,)),
    # Forms with `Ref` coefficients (gpena/Bramble.jl#1529). The mixed cell runs both
    # modes in about 2 minutes at 3.3 GB. The 33-term form has a group of its own,
    # `kronecker_many`: reverse takes 16 to 18 minutes at 4.3 GB, one child per policy at 1
    # thread (2026-12-13). Forward goes through DifferentiationInterface at batch width 9 for
    # 17 parameters, and Enzyme throws `AssertionError: isboxed == GPUCompiler.deserves_argbox(T)`
    # while it compiles, after about 10.5 minutes (gpena/Bramble.jl#1531, upstream
    # EnzymeAD/Enzyme.jl#4222, `ad_reductions/1531_forward_batch.md`). Reverse is
    # unchanged. The cell fails the day forward works: flip it to `:ok` then.
    cell(:kronecker_operator_mixed, "kronecker", :operators, build_kronecker_operator_mixed,
        kinds = (:nonuniform,)),
    cell(:kronecker_operator_ref33, "kronecker", :kronecker_many, build_kronecker_operator_ref33,
        fwd = :throws, fwd_err = "deserves_argbox", kinds = (:nonuniform,)),
    # A `Ref` inside one side of a term (gpena/Bramble.jl#1530), both modes. The plain cell
    # shares part `:a`'s child. The ghost cell has a group of its own: both modes take
    # 4 minutes at 4.9 GB, and `kronecker_ghost`'s child compiles at 4 to 6 GB.
    cell(:kronecker_operator_live, "kronecker", :operators, build_kronecker_operator_live,
        kinds = (:nonuniform,)),
    cell(:kronecker_operator_ghost_live, "kronecker", :kronecker_ghost_live,
        build_kronecker_operator_ghost_live, kinds = (:nonuniform,)),
    # `Δₕ` in the form and the parameters in its coefficients (gpena/Bramble.jl#1152): both
    # modes under all three policies, 115 to 169 s and 2.3 to 3.3 GB per threaded cell
    # (docs/notes/internals/ad_reductions/1152_ghost_matrix.md). `CpuSerial` failed with
    # `EnzymeNoTypeError` between 3aefc79f and 9faf6345.
    cell(:ghost_assemble, "ghost", :ghost_fast, build_ghost_assemble, kinds = (:nonuniform,)),
    # The parameters scale the matrix and there is no `Δₕ`: reverse works under `CpuSerial`
    # (measured 2026-11-07 and again after 9faf6345); forward and the threaded policies were
    # not run.
    cell(:ghost_inner, "ghost", :ghost_fast, build_ghost_inner,
        rev = (CpuSerial = :ok, CpuThreaded = :skip, CpuPolyester = :skip), fwd = :skip,
        kinds = (:nonuniform,)),
    # Relation data that depend on the parameter, and a Robin coefficient that does
    # (gpena/Bramble.jl#1153, docs/notes/internals/ad_reductions/1153_constrained.md). Reverse
    # compiled for over 10 GB until the rule of #1182 over `_assemble_relation`
    # (ext/BrambleEnzymeExt/relations.jl): both modes match ForwardDiff under the three policies
    # (relerr 1.4e-16 or better under `CpuThreaded`, 8.7 GB footprint, 9 min alone). Under
    # `CpuThreaded` both modes failed with `EnzymeNoTypeError` in the relation's forms (#1179)
    # until `_threaded_bands!` was ruled so that Enzyme never compiles its `try`. Each cell has a
    # child of its own: in the `ghost_fast` child the group peaked at 10.2 GB under
    # `CpuPolyester` and 10.6 GB under `CpuThreaded`, where the 10 GB cap killed it.
    cell(:ghost_data, "ghost", :relation_data, build_ghost_data, kinds = (:nonuniform,)),
    # The Robin coefficient's ForwardDiff half works (gpena/Bramble.jl#1127); the Enzyme half
    # is the same as `ghost_data`.
    cell(:ghost_robin, "ghost", :relation_robin, build_ghost_robin, kinds = (:nonuniform,)),
    # A conormal relation with a full `K` took a dense `lu` Enzyme cannot differentiate
    # (#1176, #1181); it is now a function of its own with forward and reverse rules. Both
    # modes match ForwardDiff under the three policies (3.2e-16 or better; 260 s and 4.6 GB
    # under `CpuThreaded`, 244 s and 4.5 GB under `CpuPolyester`).
    cell(:ghost_conormal, "ghost", :relation_conormal, build_ghost_conormal, kinds = (:nonuniform,)),
    # Reverse through `constrained(W × W, …)` was an `EnzymeInternalError` in `_relation_rows`
    # (#1180). Both modes match ForwardDiff under `CpuSerial` (457 s together). Under the threaded
    # policies each mode alone matches (relerr 0): reverse 614 s and 9.73 GB under `CpuThreaded`,
    # 604 s and 9.90 GB under `CpuPolyester`, forward 451 s and 7.27 GB, 437 s and 7.22 GB. The two
    # together passed the 10 GB cap (11.3 GB, killed after the reverse) and the child runs
    # both, so the threaded policies stay `:skip`.
    cell(:ghost_composite_relation, "ghost", :relation_composite, build_ghost_composite_relation,
        rev = (CpuSerial = :ok, CpuThreaded = :skip, CpuPolyester = :skip),
        fwd = (CpuSerial = :ok, CpuThreaded = :skip, CpuPolyester = :skip),
        kinds = (:nonuniform,)),
    # Reverse aborted in LLVM verification (#1173, #1177) until the walk over a region's tail
    # became a flat loop. A (4, 4, 3) mesh with ghosts on two sides cuts the walk, so the changed
    # loops run. Both modes match ForwardDiff under the three policies (1.5e-16): 351 s and
    # 4.4 GB under `CpuSerial`, 486 s and 5.9 GB under `CpuThreaded`, 420 s and 4.9 GB under
    # `CpuPolyester`.
    cell(:ghost_assemble_3d, "ghost", :threed, build_ghost_assemble_3d, kinds = (:nonuniform,)),
    # `C^2` of a 2D ghost space with `Δₕ` on both components (#1174, #1229). Both modes threw
    # `IllegalTypeAnalysisException` in `simplify_ast` (982 s and 592 s, ad_reductions/
    # 1174_composite_ghost.md) until `simplify_ast` inferred a concrete type on composite
    # forms. Under `CpuSerial` now, alone, reverse matches ForwardDiff (0.0) in 296 s and
    # 2.92 GB, forward (1.2e-16) in 190 s and 2.06 GB (ad_reductions/1229_composite_ghost.md).
    # A child of its own: after the other cells of `ghost_fast` in one process the compile
    # passed the 10 GB cap (11 GB), and the threaded policies were not run.
    # Forward under `CpuSerial` segfaulted in `_check_ghost_host` on Enzyme 0.13.222 and
    # 0.13.223 (ad_reductions/ghost_forward_offset.md).
    cell(:ghost_composite, "ghost", :ghost_composite, build_ghost_composite,
        rev = (CpuSerial = :ok, CpuThreaded = :skip, CpuPolyester = :skip),
        fwd = (CpuSerial = :ok, CpuThreaded = :skip, CpuPolyester = :skip),
        kinds = (:nonuniform,)),
    # The load of `assemble(a, l)` alone (gpena/Bramble.jl#1127, the load half). The threaded
    # reverse is #1157 and the forward under Enzyme #1159, both fixed. Forward segfaulted in
    # `_padded` under all three policies on Enzyme 0.13.222 and 0.13.223.
    cell(:ghost_load, "ghost", :ghost_fast, build_ghost_load, kinds = (:nonuniform,)),
    # `Δₕ!` on a `GhostVector`, reverse under `CpuPolyester` fixed (#1127).
    cell(:ghost_runtime, "ghost", :ghost_fast, build_ghost_runtime,
        rev = (CpuSerial = :ok, CpuThreaded = :ok, CpuPolyester = :ok),
        fwd = (CpuSerial = :ok, CpuThreaded = :ok, CpuPolyester = :ok),
        kinds = (:nonuniform,)),
    # `centered_difference!` on a `GhostVector` (gpena/Bramble.jl#1158): differentiates in
    # both modes under all three policies, measured 2026-11-08.
    cell(:ghost_stencil, "ghost", :ghost_fast, build_ghost_stencil,
        rev = (CpuSerial = :ok, CpuThreaded = :ok, CpuPolyester = :ok),
        fwd = (CpuSerial = :ok, CpuThreaded = :ok, CpuPolyester = :ok),
        kinds = (:nonuniform,)),
    # The geometric inputs of gpena/Bramble.jl#1171, measured with Enzyme 0.13.219 on
    # 2026-11-11 (docs/notes/internals/ad_reductions/1171_geometric_inputs.md). The two
    # polygon `works` cells compile for about 5 minutes per mode, so they have a child of
    # their own. Forward was a `MethodError` (Enzyme has no forward rule for `deepcopy`, #1212)
    # until the mesh copy's marker copy was marked inactive: both modes now match ForwardDiff
    # under the three policies, on both meshes (6.6e-16 or better).
    # The datum of `polygon_spaces` (#1170): a `Dual` datum fills the padded space.
    cell(:polygon_datum, "polygon", :polygon, build_polygon_datum),
    cell(:polygon_coefficient, "polygon", :polygon, build_polygon_coefficient),
    # `dirac` converts its point to `Float64`: ForwardDiff has no method for a `Dual` and
    # Enzyme differentiates it in both modes. The reference of the Enzyme half is a central
    # difference. The threaded policies were not run.
    cell(:dirac_location, "dirac", :inputs, build_dirac_location, fd = :throws,
        fd_err = "no method matching Float64",
        rev = (CpuSerial = :ok, CpuThreaded = :skip, CpuPolyester = :skip),
        fwd = (CpuSerial = :ok, CpuThreaded = :skip, CpuPolyester = :skip)),
    cell(:dirac_strength, "dirac", :inputs, build_dirac_strength,
        rev = (CpuSerial = :ok, CpuThreaded = :skip, CpuPolyester = :skip),
        fwd = (CpuSerial = :ok, CpuThreaded = :skip, CpuPolyester = :skip)),
    # `polygon(V)` holds exact `Rational{BigInt}` vertices, which a `Dual` cannot become.
    # Enzyme meets the same illegal type analysis as `polygon_mesh_inside`, in both modes.
    cell(:polygon_vertices, "polygon", :inputs, build_polygon_vertices, fd = :throws,
        fd_err = "no method matching Rational{BigInt}",
        rev = (CpuSerial = :throws, CpuThreaded = :skip, CpuPolyester = :skip),
        fwd = (CpuSerial = :throws, CpuThreaded = :skip, CpuPolyester = :skip),
        rev_err = (CpuSerial = "IllegalTypeAnalysisException", CpuThreaded = "", CpuPolyester = "")),
    # The mesh built inside `f`, vertices constant: ForwardDiff works and Enzyme meets the
    # exact `Rational` and `BigFloat` arithmetic of the grid closure in both modes.
    cell(:polygon_mesh_inside, "polygon", :inputs, build_polygon_mesh_inside,
        rev = (CpuSerial = :throws, CpuThreaded = :skip, CpuPolyester = :skip),
        fwd = (CpuSerial = :throws, CpuThreaded = :skip, CpuPolyester = :skip),
        rev_err = (CpuSerial = "IllegalTypeAnalysisException", CpuThreaded = "", CpuPolyester = "")),
    # A `φ` that depends on the parameter is refused under ForwardDiff (#1172): a `Float64`
    # grid has no derivative to give. Enzyme refuses it by name in both modes under the three
    # policies (#1211): before the rules on `_levelset_grid` it returned a gradient of zeros
    # in one fresh process and aborted in LLVM in the next four. A child of its own, so an
    # abort cannot end the cells of another group.
    cell(:levelset_parameter, "levelset", :levelset, build_levelset_parameter, fd = :throws,
        fd_err = "Level-set marker", rev = :throws, fwd = :throws,
        rev_err = "Enzyme cannot differentiate a level-set mesh with respect to a parameter"),
    cell(:levelset_box_constant, "levelset", :levelset, build_levelset_box_constant),
    # The box depends on the parameter (gpena/Bramble.jl#1211, critic of the refusal): both
    # modes refuse it by name. Reverse returned a zero where the derivative is not zero until
    # the rule on the box's four bounds (gpena/Bramble.jl#1236), which throws when a bound is
    # `Active`. The constant box of the cell above has `Const` bounds and keeps its exact
    # derivative; a closure that captures a box and is annotated `Duplicated` is refused too.
    cell(:levelset_box, "levelset", :levelset, build_levelset_box, fd = :throws,
        fd_err = "Level-set marker", rev = :throws, fwd = :throws,
        rev_err = "box depends on the parameter"),
    # The solver routes of gpena/Bramble.jl#1165 to #1169.
    # Built inside the differentiated function the factorization is a `Union`, and Enzyme stops
    # at it before the rule on `sparse_factorize` runs (departure D8): `pde_solve(A, F)` is the
    # route with `A` active. A child of its own: forward mode can abort on an LLVM assertion.
    cell(:factor_matrix, "pde_solve", :factor_matrix, build_factor_matrix, rev = :throws,
        fwd = :throws, rev_err = "IllegalTypeAnalysisException"),
    cell(:factor_load, "pde_solve", :factor_kept, build_factor_load),
    cell(:factor_ldiv, "pde_solve", :factor_kept, build_factor_ldiv),
    cell(:rank_one, "pde_solve", :rank_one, build_rank_one, oracle = oracle_rank_one, fd = :throws,
        fd_err = "RankOneUpdate"),
    cell(:fdm_load, "fdm_solve", :fdm, build_fdm_load),
    cell(:fdm_coefficient, "fdm_solve", :fdm, build_fdm_coefficient, fd = :throws,
        fd_err = "fdm_solve: the operator has element type", rev = :throws, fwd = :throws,
        rev_err = "fdm_solve: the form or operator has a shadow"),
    # Both gmg cells compare with ForwardDiff of the direct solve (1e-6, the multigrid stops at
    # `tol`). A batched forward call (DI's gradient has the width of its parameters, here 3)
    # ended the process under the threaded policies, before the rule ran, because `gmg_solve`
    # inferred `Any` there (gpena/Bramble.jl#1232, fixed in v4.2.7 by typing its result for a
    # plain load). On Julia 1.13.4, Enzyme 0.13.219 aborted every child with `unsupported tag
    # julia.gc_alloc_ptr_offsets` (EnzymeAD/Enzyme.jl#4051); 0.13.220 passes both cells there.
    cell(:gmg_load, "gmg_solve", :gmg_load, build_gmg_load, oracle = oracle_gmg_load, tol = 1e-6),
    # Reverse differentiates the coefficients; forward refuses by name under every policy
    # (departure D9 of v4-2-4-solvers).
    cell(:gmg_coefficient, "gmg_solve", :gmg_coefficient, build_gmg_coefficient,
        oracle = oracle_gmg_coefficient, tol = 1e-6,
        rev = :ok, fwd = :throws, fwd_err = "forward mode"),
    # The λmax estimate under ForwardDiff works since gpena/Bramble.jl#1169 was fixed. Under
    # Enzyme all three policies match ForwardDiff in both modes (measured on 0.13.221 and
    # 0.13.223, 2026-12-15); `CpuSerial` stopped in the type analysis before. `CpuThreaded`
    # returned a gradient of zeros while the inactive matrix-free plan held the form, so the
    # coefficients were read from it; the plan now keeps only the form's identity and the
    # wrapper inlines (#1168).
    cell(:chebyshev, "chebyshev", :chebyshev, build_chebyshev),
    cell(:ilu, "ilu_preconditioner", :ilu, build_ilu),
    cell(:ilu_threaded, "ilu_preconditioner", :ilu, build_ilu_threaded, team = true),
    cell(:ilu_csr, "ilu_preconditioner", :ilu, build_ilu_csr),
    cell(:ic, "ic_preconditioner", :ilu, build_ic)
)

# --- Enzyme, in a child process ------------------------------------------------------ #

# The Enzyme half runs only as the file's own `ENZYME_FILES` run (test/runtests.jl), never
# inside the unit suite, which holds the ForwardDiff half.
const RUN_ENZYME = _have(:Enzyme) && TEST_FILE == "space/ad_coverage.jl"
CHILD == "" || @eval import Enzyme

function enzyme_backend(mode::Symbol; activity::Bool = true, annotation::Symbol = :const)
    m = mode === :reverse ? Enzyme.Reverse : Enzyme.Forward
    activity && (m = Enzyme.set_runtime_activity(m))
    annotation === :none && return AutoEnzyme(; mode = m)
    ann = annotation === :const ? Enzyme.Const : Enzyme.Duplicated
    return AutoEnzyme(; mode = m, function_annotation = ann)
end

_relerr(g, ref) = maximum(abs, g .- ref) / maximum(abs, ref)

# The reference gradient: ForwardDiff on the same policy, or a central difference where
# ForwardDiff cannot run.
function _reference(f, x)
    try
        return DifferentiationInterface.gradient(f, AutoForwardDiff(), x), 1e-8
    catch
        return [_fd(t -> f(setindex!(copy(x), t, k)), x[k]; h = 1e-4) for k in eachindex(x)], 1e-5
    end
end

# `CELL|name|policy|kind|mode|status|relerr|detail`, one line.
function _report(name, policy, kind, mode, status, relerr = NaN, detail = "")
    detail = replace(first(detail, 160), r"[\n|]" => " ")
    println("CELL|$name|$policy|$kind|$mode|$status|$relerr|$detail")
    flush(stdout)
end

function _gradient_cell(name, f, x, policy, kind, mode, ad, oracle = nothing, otol = 1e-8)
    ref, tol = oracle === nothing ? _reference(f, x) :
               (DifferentiationInterface.gradient(oracle, AutoForwardDiff(), x), otol)
    minimum(abs, ref) > 1e-6 * maximum(abs, ref) || return _report(name, policy, kind, mode, :weakref)
    g = try
        DifferentiationInterface.gradient(f, ad, x)
    catch err
        err isa InterruptException && rethrow()
        return _report(name, policy, kind, mode, :throws, NaN,
            string(nameof(typeof(err)), ": ", sprint(showerror, err)))
    end
    r = _relerr(g, ref)
    return _report(name, policy, kind, mode, isfinite(r) && r <= tol ? :ok : :wrong, r)
end

# The residual's sparse Jacobian through `AutoSparse`, against ForwardDiff's dense one.
function _sparse_cell(policy, kind, mode, backend)
    residual, a, u = sparse_problem(ALL_POLICIES[policy], kind)
    ref = DifferentiationInterface.jacobian(residual, AutoForwardDiff(), u)
    ad = AutoSparse(backend; sparsity_detector = ast_sparsity_detector(a, U -> Mₕ(U)),
        coloring_algorithm = GreedyColoringAlgorithm())
    J = try
        Matrix(DifferentiationInterface.jacobian(residual, ad, u))
    catch err
        err isa InterruptException && rethrow()
        return _report(:sparse_jacobian, policy, kind, mode, :throws, NaN,
            string(nameof(typeof(err)), ": ", sprint(showerror, err)))
    end
    r = _relerr(J, ref)
    return _report(:sparse_jacobian, policy, kind, mode, isfinite(r) && r <= 1e-8 ? :ok : :wrong, r)
end

# A closure that fills a buffer it captured from the parameters.
function build_buffer(policy, kind)
    W = gridspace(_mesh(policy, kind))
    B = _basis(ndofs(W))
    u = element(W)
    function f(p)
        parent(u) .= B * p
        return sum(abs2, parent(D₋ₓ(u)))
    end
    return f, _start()
end

# The DI settings: `(name, build, mode, activity, annotation)`, each run under `CpuSerial`.
const SETTINGS = (
    (:plain_reverse, build_difference, :reverse, false, :none),
    (:plain_forward, build_difference, :forward, false, :none),
    (:activity_reverse, build_difference, :reverse, true, :none),
    (:activity_forward, build_difference, :forward, true, :none),
    (:const_reverse, build_difference, :reverse, true, :const),
    (:const_forward, build_difference, :forward, true, :const),
    (:buffer_const_reverse, build_buffer, :reverse, true, :const),
    (:buffer_const_forward, build_buffer, :forward, true, :const),
    (:buffer_duplicated_reverse, build_buffer, :reverse, true, :duplicated),
    (:buffer_duplicated_forward, build_buffer, :forward, true, :duplicated)
)

# What the page records for each setting: `:wrong` is a gradient that differs from the
# reference, a captured buffer a `Const` function cannot write its derivative into.
const SETTING_EXPECT = (
    plain_reverse = (:throws, "EnzymeMutabilityException"),
    plain_forward = (:throws, "EnzymeMutabilityException"),
    activity_reverse = (:throws, "EnzymeMutabilityException"),
    activity_forward = (:throws, "EnzymeMutabilityException"),
    const_reverse = (:ok, ""),
    const_forward = (:ok, ""),
    buffer_const_reverse = (:silent_zero, ""),
    buffer_const_forward = (:silent_zero, ""),
    buffer_duplicated_reverse = (:ok, ""),
    buffer_duplicated_forward = (:ok, "")
)

# A batch child stops taking groups once its memory footprint passes this many GB: compiled
# code is never freed, and a Weekly runner has 7 GB.
const CHILD_GB = parse(Float64, get(ENV, "BRAMBLE_AD_COVERAGE_CHILD_GB", "4"))

# The process's memory in bytes. On macOS this is the footprint Activity Monitor and
# julia_slot.sh's watchdog read: `Sys.maxrss` leaves out compressed pages, and on 2026-11-17
# a batch child read 4 to 5 GB there when the watchdog killed it at 11 GB. `proc_pid_rusage`
# fills a `rusage_info_v0`, a 16-byte UUID and then ten `UInt64`s, the eighth of which is
# `ri_phys_footprint`.
function _footprint()
    Sys.isapple() || return Float64(Sys.maxrss())
    info = zeros(UInt64, 12)
    ccall(:proc_pid_rusage, Cint, (Cint, Cint, Ptr{UInt64}), getpid(), 0, info) == 0 ||
        return Float64(Sys.maxrss())
    return Float64(info[10])
end

# What a child runs: `policy:group`, `policy:group:cell`, `policy:group:cell:kind:mode`, or
# `policy:g1,g2,...`, a batch of groups in order. After each group it prints
# `GROUP|<group>`; it leaves the rest of a batch to another child once past `CHILD_GB`.
function child_main(spec::AbstractString)
    pname, groups, only, only_kind, only_mode = (split(spec, ':')..., "", "", "")[1:5]
    batch = split(groups, ',')
    for (i, group) in enumerate(batch)
        run_group(Symbol(pname), group, only, only_kind, only_mode)
        println("GROUP|$group")
        flush(stdout)
        i < length(batch) && _footprint() > CHILD_GB * 2^30 && break
    end
    println("FOOTPRINT|", round(_footprint() / 2^30; digits = 2))
    return nothing
end

function run_group(policy::Symbol, group, only, only_kind, only_mode)
    pol = ALL_POLICIES[policy]
    if group == "settings"
        for (name, build, mode, activity, annotation) in SETTINGS
            f, x = build(pol, :nonuniform)
            ad = enzyme_backend(mode; activity, annotation)
            _gradient_cell(name, f, x, policy, :nonuniform, mode, ad)
        end
    elseif group == "sparse"
        for kind in MESHES, mode in (:forward, :reverse)

            _sparse_cell(policy, kind, mode, enzyme_backend(mode))
        end
    else
        for c in CELLS
            string(c.group) == group || continue
            (c.team || haskey(POLICIES, policy)) || continue
            only == "" || string(c.name) == only || continue
            for kind in c.kinds
                only_kind in ("", string(kind)) || continue
                f, x = c.build(pol, kind)
                oracle = c.oracle === nothing ? nothing : first(c.oracle(pol, kind))
                c.fd === :throws && only_mode == "" && _forwarddiff_cell(c.name, f, x, policy, kind)
                for (mode, want) in ((:reverse, _want(c.rev, policy)), (:forward, _want(c.fwd, policy)))
                    want === :skip && continue
                    want === :aborts && only_mode == "" && continue
                    only_mode in ("", string(mode)) || continue
                    _gradient_cell(c.name, f, x, policy, kind, mode, enzyme_backend(mode), oracle, c.tol)
                end
            end
        end
    end
    return nothing
end

# ForwardDiff on a cell the page records as failing.
function _forwarddiff_cell(name, f, x, policy, kind)
    try
        DifferentiationInterface.gradient(f, AutoForwardDiff(), x)
    catch err
        err isa InterruptException && rethrow()
        return _report(name, policy, kind, :forwarddiff, :throws, NaN,
            string(nameof(typeof(err)), ": ", sprint(showerror, err)))
    end
    return _report(name, policy, kind, :forwarddiff, :ok)
end

# --- The parent -------------------------------------------------------------------- #

const THREADED = Threads.nthreads() > 1
const SLOW = get(ENV, "BRAMBLE_AD_COVERAGE_SLOW", "false") == "true"

# One child: whether it succeeded, the cells' results by `(cell, kind, mode)`, its output and
# the groups it finished. A child that failed, or ran clean but printed no cell or group, gets
# a report of its exit code, signal and output tail, unless `report = false`.
function run_child(spec::AbstractString; report::Bool = true)
    src = """
        _e = mktempdir()
        write(joinpath(_e, "Project.toml"), $(repr(ENZYME_TOML)))
        push!(LOAD_PATH, _e)
        include($(repr(joinpath(@__DIR__, "..", "TestUtils.jl"))))
        Base.include(Main, $(repr(@__FILE__)))
        """
    opt = max(Base.JLOptions().opt_level, 0)
    cmd = `$(Base.julia_cmd()) --startup-file=no --project=$(Base.active_project()) --threads=$(Threads.nthreads()) --optimize=$opt -e $src`
    cmd = addenv(cmd, "BRAMBLE_AD_COVERAGE_CHILD" => spec, "BRAMBLE_TEST_FILE" => nothing)
    out = IOBuffer()
    t = @elapsed p = run(pipeline(ignorestatus(cmd); stdout = out, stderr = out))
    text = String(take!(out))
    m = match(r"FOOTPRINT\|([0-9.]+)", text)
    # A group list is shown as its length; a single cell spec as it is.
    policy, rest = split(spec, ':'; limit = 2)
    what = occursin(',', rest) ? "$(count(==(','), rest) + 1) groups" : replace(rest, ':' => ' ')
    println("    ", success(p) ? "✓" : "✗", " ad_coverage $policy $what  ", round(Int, t), " s  ",
        m === nothing ? "?" : m[1], " GB at exit")
    printed = any(l -> startswith(l, "CELL|") || startswith(l, "GROUP|"), split(text, '\n'))
    if report && (!success(p) || !printed)
        println("    exit code ", p.exitcode, ", signal ", p.termsignal)
        println(last(text, 2000))
    end
    results = Dict{Tuple{Symbol, Symbol, Symbol}, @NamedTuple{status::Symbol, relerr::Float64, detail::String}}()
    done = String[]
    for line in split(text, '\n')
        startswith(line, "GROUP|") && push!(done, line[7:end])
        startswith(line, "CELL|") || continue
        _, name, _, kind, mode, status, relerr, detail = split(line, '|'; limit = 8)
        results[(Symbol(name), Symbol(kind), Symbol(mode))] = (status = Symbol(status),
            relerr = parse(Float64, relerr), detail = String(detail))
    end
    return success(p), results, text, done
end

# Each batch of groups under one policy, in as few children as `CHILD_GB` allows: a child
# loads Bramble and Enzyme and compiles the derivatives its groups share once, not once a
# group. A child that dies takes down only the group it was on, which then starts the next child:
# what killed it may have been the batch's memory. A group that kills a child of its own
# fails. Returns the results, the failed groups, and whether every child exited cleanly.
function run_batches(pname, batches)
    results = Dict{Tuple{Symbol, Symbol, Symbol}, @NamedTuple{status::Symbol, relerr::Float64, detail::String}}()
    failed, clean = String[], true
    for batch in batches
        remaining = collect(batch)
        while !isempty(remaining)
            ok, res, _, done = run_child("$pname:" * join(remaining, ','))
            merge!(results, res)
            filter!(g -> !(g in done), remaining)
            clean &= ok || !isempty(remaining)
            isempty(done) && !isempty(remaining) && push!(failed, popfirst!(remaining))
        end
    end
    return results, failed, clean
end

# The groups that keep a child of their own, as the cells' comments say: the ghost
# relation groups and `threed` reach 4 to 9 GB alone, `ghost_fast` passed 10 GB when it held
# the relation cells, and `levelset` and `factor_matrix` have aborted in LLVM. `polygon`
# took a `CpuThreaded` batch child past 10 GB of footprint after eight groups (2026-11-17).
# `ghost_composite` compiled past 10 GB after the other ghost cells in one process.
# `kronecker_ghost` compiles a ghost reverse at 4.9 to 6.1 GB, too much to share the
# `:a` part's child with a dozen groups. `kronecker_many` compiles a 33-term reverse for
# 16 to 18 minutes at 4.3 GB, then forward up to its throw for about 10 minutes at 2.6 to
# 3.4 GB. `kronecker_ghost_live` takes both modes at 4.7 to 4.9 GB, and in one child
# with `kronecker_ghost` the two would sit near the 10 GB cap.
# So do the `slow` groups, which have no measurement.
const SOLO_GROUPS = (:ghost_fast, :relation_data, :relation_robin, :relation_conormal,
    :relation_composite, :ghost_composite, :threed, :levelset, :factor_matrix, :polygon,
    :kronecker_ghost, :kronecker_many, :kronecker_ghost_live)
solo(group) = group in SOLO_GROUPS || any(c -> c.group === group && c.slow, CELLS)

_want(x::Union{Symbol, String}, ::Symbol) = x
_want(x::NamedTuple, policy::Symbol) = x[policy]

# One reported cell against what the page records.
function check_cell(got, expected::Symbol, err::AbstractString, label)
    if expected in (:skip, :aborts)
        return nothing
    elseif got === nothing
        @test "$label: the child reported nothing" == ""
    elseif expected === :ok
        # A failed @test shows only `wrong === ok`; name the cell.
        got.status === :ok ||
            @error "AD cell $label: $(got.status), relerr $(got.relerr)" got.detail
        @test got.status === :ok
    elseif expected === :throws
        @test got.status === :throws && occursin(err, got.detail)
    elseif expected === :silent_zero
        @test got.status === :wrong && got.relerr == 1.0
    elseif expected === :wrong
        # An upstream bug: the gradient is wrong, not an error. When Enzyme fixes it the
        # broken test passes and fails the run, and the page's open-issue paragraph goes.
        @test got.status === :wrong
        @test_broken got.status === :ok
    end
    return nothing
end

# A Weekly `ad-*` shard runs one part of one policy's Enzyme cells (`AD_COVERAGE_SHARDS`), and
# the ForwardDiff half of the file only on the CpuSerial `:a` shard. No shard, or another
# one (the unit suite's `rest` runs the ForwardDiff half), runs everything. `_part` is the
# part of a group; the sparse Jacobians and the DI settings are in `:a`.
_part(group) = group === :kronecker_many ? :c : Symbol(group) in AD_COVERAGE_B_GROUPS ? :b : :a
function in_this_shard(pname, part)
    return !haskey(AD_COVERAGE_SHARDS, TEST_SHARD) || AD_COVERAGE_SHARDS[TEST_SHARD] == (pname, part)
end

if CHILD == "" && in_this_shard(:CpuSerial, :a)
    @testset "AD coverage, ForwardDiff" begin
        for c in CELLS, (pname, policy) in _policies(c), kind in c.kinds
            c.fd === :ok || continue
            (c.group === :threed && !WITH_3D_TESTS) && continue
            pname === :CpuSerial || THREADED || continue
            @testset "$(c.name), $pname, $kind" begin
                f, x = c.build(policy, kind)
                g = DifferentiationInterface.gradient(f, AutoForwardDiff(), x)
                # The central difference is of the oracle where the cell has one: an
                # iteration stopped at `tol` has noise of that order.
                fo = c.oracle === nothing ? f : first(c.oracle(policy, kind))
                fd = [_fd(t -> fo(setindex!(copy(x), t, k)), x[k]; h = 1e-4) for k in eachindex(x)]
                @test minimum(abs, g) > 1e-6 * maximum(abs, g)
                @test isapprox(g, fd; rtol = 1e-5, atol = 1e-8 * maximum(abs, g))
                if c.oracle !== nothing
                    @test isapprox(f(x), fo(x); rtol = c.tol)
                    @test _relerr(g, DifferentiationInterface.gradient(fo, AutoForwardDiff(), x)) <= c.tol
                end
                if pname !== :CpuSerial
                    fs, xs = c.build(POLICIES.CpuSerial, kind)
                    @test _relerr(g, DifferentiationInterface.gradient(fs, AutoForwardDiff(), xs)) <= 1e-8
                end
            end
        end
        # A cell the page records as throwing under ForwardDiff: the call throws an error
        # whose message contains `fd_err`, and never returns.
        for c in CELLS, (pname, policy) in pairs(POLICIES), kind in c.kinds
            c.fd === :throws || continue
            pname === :CpuSerial || THREADED || continue
            @testset "$(c.name), $pname, $kind, throws" begin
                f, x = c.build(policy, kind)
                err = thrown(() -> DifferentiationInterface.gradient(f, AutoForwardDiff(), x))
                @test err isa Exception && occursin(c.fd_err, sprint(showerror, err))
                # The oracle is the same system: the primal values agree.
                c.oracle === nothing ||
                    @test isapprox(f(x), first(c.oracle(policy, kind))(x); rtol = c.tol)
            end
        end
        for (pname, policy) in pairs(POLICIES), kind in MESHES

            pname === :CpuSerial || THREADED || continue
            @testset "sparse Jacobian, $pname, $kind" begin
                residual, a, u = sparse_problem(policy, kind)
                ref = DifferentiationInterface.jacobian(residual, AutoForwardDiff(), u)
                ad = AutoSparse(AutoForwardDiff(); sparsity_detector = ast_sparsity_detector(a, U -> Mₕ(U)),
                    coloring_algorithm = GreedyColoringAlgorithm())
                @test _relerr(Matrix(DifferentiationInterface.jacobian(residual, ad, u)), ref) <= 1e-8
            end
        end
    end
end

if CHILD == ""
    @testset "AD coverage, Enzyme" begin
        if !RUN_ENZYME
            @test_skip "Enzyme is not in this environment"
        else
            groups = (:dense, :assemble, :three, :boundary, :geometry, :solve, :operators, :ghost_fast,
                :relation_data, :relation_robin, :relation_conormal,
                :relation_composite, :ghost_composite, :inputs, :levelset, :polygon, :factor_matrix,
                :kronecker_ghost, :kronecker_many, :kronecker_ghost_live, :factor_kept, :rank_one, :fdm,
                :gmg_load, :gmg_coefficient, :chebyshev, :ilu)
            WITH_3D_TESTS && (groups = (groups..., :threed))
            SLOW && (groups = (groups..., unique(c.group for c in CELLS if c.slow)...))
            for pname in keys(POLICIES), part in (:a, :b, :c)

                pname === :CpuSerial || THREADED || continue
                in_this_shard(pname, part) || continue
                pgroups = filter(g -> _part(g) === part, groups)
                @testset "$pname, part $part" begin
                    shared = [string(g) for g in pgroups if !solo(g)]
                    part === :a && push!(shared, "sparse")
                    batches = [filter(!isempty, [shared])...,
                        ([string(g)] for g in pgroups if solo(g))...]
                    res, failed, clean = run_batches(pname, batches)
                    @test clean
                    for group in pgroups
                        @test !(string(group) in failed)
                        for c in CELLS
                            c.group === group || continue
                            for kind in c.kinds
                                check_cell(get(res, (c.name, kind, :reverse), nothing), _want(c.rev, pname),
                                    _want(c.rev_err, pname), "$(c.name) $kind reverse")
                                check_cell(get(res, (c.name, kind, :forward), nothing), _want(c.fwd, pname),
                                    _want(c.fwd_err, pname), "$(c.name) $kind forward")
                                c.fd === :throws && check_cell(
                                    get(res, (c.name, kind, :forwarddiff), nothing),
                                    :throws, c.fd_err, "$(c.name) ForwardDiff")
                            end
                        end
                    end
                    # An abort ends the child, so each call has a child of its own.
                    for c in CELLS
                        c.group in pgroups || continue
                        for (mode, want, err) in ((:reverse, _want(c.rev, pname), _want(c.rev_err, pname)),
                            (:forward, _want(c.fwd, pname), _want(c.fwd_err, pname)))
                            want === :aborts || continue
                            ok, ares, text = run_child("$pname:$(c.group):$(c.name):nonuniform:$mode";
                                report = false)
                            @test !ok
                            @test isempty(ares)
                            @test occursin(err, text)
                        end
                    end
                    part === :a && @test !("sparse" in failed)
                    part === :a && for kind in MESHES, mode in (:forward, :reverse)

                        check_cell(get(res, (:sparse_jacobian, kind, mode), nothing), :ok, "",
                            "sparse $kind $mode")
                    end
                end
            end
            # The `team` cells under `CpuThreadTeams`, in one child.
            if THREADED && in_this_shard(:CpuPolyester, :a)
                @testset "CpuThreadTeams" begin
                    tcells = filter(c -> c.team, CELLS)
                    res, failed, clean = run_batches(:CpuThreadTeams, [unique(string(c.group) for c in tcells)])
                    @test clean
                    @test isempty(failed)
                    for c in tcells, kind in c.kinds

                        check_cell(get(res, (c.name, kind, :reverse), nothing), c.rev, c.rev_err,
                            "$(c.name) $kind reverse")
                        check_cell(get(res, (c.name, kind, :forward), nothing), c.fwd, c.fwd_err,
                            "$(c.name) $kind forward")
                    end
                end
            end
            # The sparse Jacobians under `CpuThreadTeams` (#1678), on the CpuSerial `:c` shard.
            if THREADED && in_this_shard(:CpuSerial, :c)
                @testset "CpuThreadTeams, sparse Jacobian" begin
                    ok, res, _ = run_child("CpuThreadTeams:sparse")
                    @test ok
                    for kind in MESHES, mode in (:forward, :reverse)

                        check_cell(get(res, (:sparse_jacobian, kind, mode), nothing), :ok, "",
                            "sparse $kind $mode")
                    end
                end
            end
            in_this_shard(:CpuSerial, :a) && @testset "DI settings" begin
                ok, res, _ = run_child("CpuSerial:settings")
                @test ok
                for (name, _, mode, _, _) in SETTINGS
                    want, err = SETTING_EXPECT[name]
                    check_cell(get(res, (name, :nonuniform, mode), nothing), want, err,
                        "setting $name")
                end
            end
        end
    end
else
    child_main(CHILD)
end

end # module SpaceAdCoverageTests
