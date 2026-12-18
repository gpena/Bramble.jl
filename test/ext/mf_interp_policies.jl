# test/ext/mf_interp_policies.jl: the matrix-free `πₕ` cell tables (#999) under `CpuPolyester`
# and `CpuThreadTeams` (gpena/Bramble.jl#1585).
#
# test/form/matrix_free.jl, "πₕ cell tables (#999)", checks the tables under the serial and
# threaded policies. `CpuThreadTeams` needs `using ThreadTeams`, which the form group must not
# load (it would change which extensions the form files see), so the other two policies are
# here. For each, on two non-nested graded meshes (and, in 2D, on ghost spaces):
#   1. the operator caches the tables (`op.geom isa _MFInterpCache`);
#   2. `op * x` matches `assemble(a) * x` to rounding on the first call and on a repeat;
#   3. a trial table recorded at an older source version is rebuilt before the product.
# At one thread the team chunks run inline, so the split bites at 2 or more.
#
# Gated like every other ext/*.jl file (test/runtests.jl reaches this group under
# BRAMBLE_TEST_GROUP=ext or full). Standalone:
#
#   julia --project=test -t 2 -e 'using Bramble, Test; include("test/TestUtils.jl");
#     include("test/ext/mf_interp_policies.jl")'
module TestMFInterpPolicies

using Test
using Bramble
using Bramble: Bramble, CpuPolyester, CpuThreadTeams, matrix_free_operator
using LinearAlgebra: norm
using Polyester: Polyester
using Random: Random
using ThreadTeams: ThreadTeams
using ..TestUtils: WITH_3D_TESTS, ghost_mesh

_agree(a, b) = isapprox(a, b; rtol = 1e-12, atol = 1e-12 * max(1.0, norm(b, Inf)))

const POLICIES = (CpuPolyester(), CpuThreadTeams())

# A mesh of `n` points per axis on the unit box, off the uniform grid and on `pol`'s backend.
function graded(pol, n::NTuple{D, Int}) where {D}
    Ωₕ = mesh(domain(reduce(×, ntuple(_ -> interval(0.0, 1.0), D))), n,
        ntuple(_ -> false, D); backend = backend(policy = pol))
    Bramble.change_points!(Ωₕ, ntuple(d -> range(0.0, 1.0; length = n[d]) .^ (1 + 0.25d), D))
    return Ωₕ
end

interp_form(Wc, Wf) = form(Wc, Wf, (u, v) -> innerₕ(πₕ(u), v) + innerₕ(u, πₕ(v)))

# The cell tables, wherever the operator holds them (`padded` on a ghost operator).
tables(op::Bramble.MatrixFreeOperator) = op.geom
tables(op::Bramble.GhostMatrixFreeOperator) = tables(op.padded)

# Both products against `assemble(a) * x`, the table at an older source version, and its
# rebuild. `op` is a fresh operator of `a` and `setgeom!` replaces its tables.
function check_tables(a, op, setgeom!)
    c = tables(op)
    @test c isa Bramble._MFInterpCache
    A = assemble(a)
    x = randn(size(op, 2))
    @test _agree(op * x, A * x)
    @test _agree(op * x, A * x)
    @test tables(op) === c
    t = c.trial
    bad = Bramble._MFInterpTable(fill(first(t.cells), length(t.cells)), t.src_uid,
        t.src_version - 1, t.uid, t.version)
    setgeom!(op, Bramble._MFInterpCache(c.geom, bad, c.test))
    @test _agree(op * x, A * x)
    @test tables(op).trial.src_version == t.src_version
    @test isequal(tables(op).trial.cells, t.cells)
    return nothing
end

@testset "mf πₕ cell tables, team policies" begin
    @testset "$(nameof(typeof(pol))) $(length(ns))D" for pol in POLICIES,
        (ns, nf) in (((9, 7), (17, 13)), ((6, 5, 4), (9, 7, 6)))

        length(ns) == 3 && !WITH_3D_TESTS && continue
        Wc, Wf = gridspace(graded(pol, ns)), gridspace(graded(pol, nf))
        a = interp_form(Wc, Wf)
        op = matrix_free_operator(a; policy = pol)
        check_tables(a, op, (o, c) -> (o.geom = c))
    end

    @testset "$(nameof(typeof(pol))) 2D ghost" for pol in POLICIES
        Wc = gridspace(ghost_mesh(pol, (9, 7)); ghosts = :boundary)
        Wf = gridspace(ghost_mesh(pol, (14, 11)); ghosts = :boundary)
        a = interp_form(Wc, Wf)
        op = matrix_free_operator(a; policy = pol)
        check_tables(a, op, (o, c) -> (o.padded.geom = c))
    end
end

end # module
