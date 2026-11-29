module MeshUnifiedTests

using Test
using Random
using Bramble
using Bramble: Mesh, MeshState, change_points!, set_points!, set_markers!, is_uniform,
               markers, dim, set, indices, boundary_indices, interior_indices, spacings, half_points,
               half_spacings, host_points, cell_measures, point, half_point, spacing,
               forward_spacing, half_spacing, cell_measure, hₘᵢₙ, topo_dim, is_collapsed,
               index_in_marker, _walk_mesh, _mesh_version, _unified_mesh, _marker_words,
               _marker_ids, _marker_stamp, _predicate_labels
using ..TestUtils: alloc_test, WITH_3D_TESTS, @test_allocs

# The unified `Mesh{D}` against `Mesh1D`/`MeshnD` on the same non-uniform points
# (gpena/Bramble.jl#787). The old meshes are the oracle: every quantity is compared with `==`,
# since both layouts run the same arithmetic on the same points.

nonuniform(n, a) = collect(range(0.0, 1.0; length = n)) .^ (1.2 + 0.2a)
points_for(n) = length(n) == 1 ? nonuniform(n[1], 1) : ntuple(d -> nonuniform(n[d], d), length(n))
unit_domain(D, args...) = domain(reduce(×, ntuple(_ -> interval(0.0, 1.0), D)), args...)

# A predicate of position, and a second one of another type.
_c(x) = sum(x) < 0.7
_d(x) = sum(x) > 0.2

# The type parameters of `T`, and theirs in turn, hold no function type (gpena/Bramble.jl#762).
hasfn(T) = T isa DataType && (T <: Function || any(hasfn, T.parameters))

# A mesh of each layout over `Ω`, moved to the non-uniform points of `n`.
function moved_pair(Ω, n)
    a, b = mesh(Ω, n), _unified_mesh(Ω, n)
    pts = points_for(n)
    change_points!(a, pts)
    change_points!(b, pts)
    return a, b
end

# An index into a mesh of `D` axes: an integer in 1D, a `CartesianIndex` from 2D on.
index_of(D, k) = D == 1 ? k : CartesianIndex(ntuple(_ -> k, D))

# Every geometric accessor of the old mesh `a` is answered the same by the unified `b`.
function agree_geometry(a, b, D; ks = (1, 3))
    @test points(a) == points(b)
    @test host_points(a) == host_points(b)
    @test spacings(a) == spacings(b)
    @test half_points(a) == half_points(b)
    @test half_spacings(a) == half_spacings(b)
    @test cell_measures(a) == cell_measures(b)
    @test npoints(a) == npoints(b)
    @test npoints(a, Tuple) == npoints(b, Tuple)
    @test size(a) == size(b)
    @test indices(a) == indices(b)
    @test collect(boundary_indices(a)) == collect(boundary_indices(b))
    @test interior_indices(a) == interior_indices(b)
    @test hₘₐₓ(a) == hₘₐₓ(b)
    @test hₘᵢₙ(a) == hₘᵢₙ(b)
    @test topo_dim(a) == topo_dim(b)
    @test is_uniform(a) == is_uniform(b)
    @test is_uniform(a; tol = 1.0e-3) == is_uniform(b; tol = 1.0e-3)
    @test is_collapsed(a) == is_collapsed(b)
    @test eltype(a) === eltype(b)
    @test dim(a) == dim(b) == D
    @test set(a) == set(b)
    for k in ks
        i = index_of(D, k)
        @test point(a, i) == point(b, i)
        @test half_point(a, i) == half_point(b, i)
        @test spacing(a, i) == spacing(b, i)
        @test forward_spacing(a, i) == forward_spacing(b, i)
        @test half_spacing(a, i) == half_spacing(b, i)
        @test cell_measure(a, i) == cell_measure(b, i)
        for d in 1:D
            @test spacing(a, i, d) == spacing(b, i, d)
            @test forward_spacing(a, i, d) == forward_spacing(b, i, d)
        end
    end
    return nothing
end

# The marker bits and the words assembly reads agree with the old mesh's.
function agree_markers(a, b)
    @test markers(a) == markers(b)
    @test _marker_ids(a) == _marker_ids(b)
    @test _marker_words(_walk_mesh(a)) == _marker_words(_walk_mesh(b))
    @test _marker_words(_walk_mesh(b)) isa Matrix{UInt64}
    @test _predicate_labels(a) == _predicate_labels(b)
    @test index_in_marker(a, :boundary) == index_in_marker(b, :boundary)
    return nothing
end

# The state is concrete, immutable and has no indices (gpena/Bramble.jl#1073, #437).
function check_state(b, D)
    S = fieldtype(typeof(b), :state)
    @test isconcretetype(S) && S <: MeshState{D}
    @test _walk_mesh(b) isa S
    @test _walk_mesh(b) === _walk_mesh(b)
    @test !(:indices in fieldnames(S))
    @test !ismutabletype(S)
    @test ismutabletype(typeof(b))
    @test b isa Mesh{D}
    @test b isa Bramble.AbstractMeshType{D}
    @test !hasfn(typeof(b))
    return nothing
end

function check_inference(b, D)
    I = index_of(D, 3)
    s = _walk_mesh(b)
    @test @inferred(_walk_mesh(b)) isa MeshState{D}
    @test @inferred(points(b)) isa (D == 1 ? Vector{Float64} : NTuple{D, Vector{Float64}})
    @test @inferred(spacings(b)) isa (D == 1 ? Vector{Float64} : NTuple{D, Vector{Float64}})
    @test @inferred(half_points(s)) isa (D == 1 ? Vector{Float64} : NTuple{D, Vector{Float64}})
    @test @inferred(half_spacings(s)) isa (D == 1 ? Vector{Float64} : NTuple{D, Vector{Float64}})
    @test @inferred(npoints(b)) isa Int
    @test @inferred(npoints(b, Tuple)) isa NTuple{D, Int}
    @test @inferred(indices(b)) isa CartesianIndices{D}
    @test @inferred(hₘₐₓ(b)) isa Float64
    @test @inferred(hₘᵢₙ(s)) isa Float64
    @test @inferred(eltype(b)) === Float64
    @test @inferred(_mesh_version(b)) isa Int
    @test @inferred(is_uniform(b)) isa Bool
    @test @inferred(point(b, I)) isa (D == 1 ? Float64 : NTuple{D, Float64})
    @test @inferred(spacing(b, I, 1)) isa Float64
    @test @inferred(forward_spacing(s, I)) isa (D == 1 ? Float64 : NTuple{D, Float64})
    @test @inferred(half_spacing(b, I)) isa (D == 1 ? Float64 : NTuple{D, Float64})
    @test @inferred(cell_measure(b, I)) isa Float64
    @test @inferred(s(D)) isa Bramble._Axis{Vector{Float64}}
    return nothing
end

# The indexed queries and the accessors allocate nothing, through a function barrier.
function check_allocations(b, D)
    I = index_of(D, 3)
    s = _walk_mesh(b)
    @test_allocs points(b)
    @test_allocs spacings(b)
    @test_allocs npoints(b, Tuple)
    @test_allocs npoints(b)
    @test_allocs indices(b)
    @test_allocs hₘₐₓ(b)
    @test_allocs is_uniform(b)
    @test_allocs _walk_mesh(b)
    @test_allocs _mesh_version(b)
    @test_allocs point(b, I)
    @test_allocs half_point(b, I)
    @test_allocs spacing(b, I)
    @test_allocs spacing(s, I, 1)
    @test_allocs forward_spacing(b, I)
    @test_allocs half_spacing(b, I)
    @test_allocs cell_measure(b, I)
    return nothing
end

# A refused point change leaves the geometry and the version as they were.
function check_refusals(b, D)
    v = _mesh_version(b)
    before = map(copy, D == 1 ? (points(b),) : points(b))
    n = npoints(b, Tuple)
    good = points_for(n)
    # a short vector on the last axis, after valid points on the others
    short = D == 1 ? good[1:(end - 1)] : (good[1:(D - 1)]..., good[D][1:(end - 1)])
    @test_throws DimensionMismatch change_points!(b, short)
    # points that do not increase on the last axis
    flat = D == 1 ? fill(0.5, n[1]) : (good[1:(D - 1)]..., fill(0.5, n[D]))
    @test_throws ArgumentError change_points!(b, flat)
    @test _mesh_version(b) == v
    @test (D == 1 ? (points(b),) : points(b)) == before
    return nothing
end

@testset "Unified mesh" begin
    # 1D and 2D; the 3D cases follow, gated.
    for (D, n) in ((1, (9,)), (2, (9, 7)))
        @testset "$(D)D geometry" begin
            Ω = unit_domain(D)
            a, b = moved_pair(Ω, n)
            agree_geometry(a, b, D)
            @test !is_uniform(b)
            check_state(b, D)
        end

        @testset "$(D)D uniform build" begin
            Ω = unit_domain(D)
            a, b = mesh(Ω, n), _unified_mesh(Ω, n)
            agree_geometry(a, b, D)
            @test is_uniform(b)
        end

        @testset "$(D)D seeded draw" begin
            Ω = unit_domain(D)
            Random.seed!(7)
            a = mesh(Ω, n, false)
            Random.seed!(7)
            b = _unified_mesh(Ω, n, false)
            agree_geometry(a, b, D)
            @test !is_uniform(b)
        end

        @testset "$(D)D inference" begin
            check_inference(moved_pair(unit_domain(D), n)[2], D)
        end

        @testset "$(D)D allocations" begin
            check_allocations(moved_pair(unit_domain(D), n)[2], D)
        end

        @testset "$(D)D refused changes" begin
            check_refusals(_unified_mesh(unit_domain(D), n), D)
        end

        @testset "$(D)D markers" begin
            Ω = unit_domain(D, :l => :left, :c => _c, :d => _d)
            a, b = mesh(Ω, n), _unified_mesh(Ω, n)
            agree_markers(a, b)
            @test _predicate_labels(b) == [:c, :d]
            pts = points_for(n)
            change_points!(a, markers(Ω), pts)
            change_points!(b, markers(Ω), pts)
            agree_geometry(a, b, D)
            agree_markers(a, b)
        end
    end

    @testset "Constructor forms" begin
        Ω = unit_domain(2)
        Random.seed!(3)
        b = _unified_mesh(Ω, (6, 5), (true, false))
        @test npoints(b, Tuple) == (6, 5)
        @test is_uniform(_walk_mesh(b)(1)) && !is_uniform(_walk_mesh(b)(2))
        @test npoints(_unified_mesh(Ω, 4), Tuple) == (4, 4)
        @test npoints(_unified_mesh(Ω, 4, false), Tuple) == (4, 4)
        @test npoints(_unified_mesh(Ω, 4; uniform = (false, true)), Tuple) == (4, 4)
        @test points(_unified_mesh(Ω, (6, 5))) == points(mesh(Ω, (6, 5)))
        @test_throws DimensionMismatch _unified_mesh(Ω, (4, 4, 4))
        @test_throws ArgumentError _unified_mesh(Ω, (0, 4))
    end

    @testset "Collapsed axis" begin
        Ω = domain(interval(0.0, 1.0) × interval(0.5, 0.5))
        a, b = mesh(Ω, (5, 4)), _unified_mesh(Ω, (5, 4))
        @test npoints(b, Tuple) == (5, 1)
        agree_geometry(a, b, 2; ks = (1,))
        a1, b1 = mesh(domain(interval(0.5, 0.5)), 4), _unified_mesh(domain(interval(0.5, 0.5)), 4)
        @test is_collapsed(b1)
        agree_geometry(a1, b1, 1; ks = (1,))
        @test_throws DimensionMismatch change_points!(b1, [0.5, 0.6])
        @test_throws ArgumentError set_points!(b1, 1, [0.5, 0.6])
    end

    @testset "Float32 storage" begin
        Ω = domain(interval(0.0f0, 1.0f0) × interval(0.0f0, 2.0f0))
        a, b = mesh(Ω, (6, 5)), _unified_mesh(Ω, (6, 5))
        @test eltype(b) === Float32
        @test eltype(typeof(b)) === Float32
        agree_geometry(a, b, 2)
        @test points(b) isa NTuple{2, Vector{Float32}}
    end

    @testset "Same type for any predicate (#762)" begin
        n = (6, 5)
        bs = (
            _unified_mesh(unit_domain(2), n),
            _unified_mesh(unit_domain(2, :c => _c), n),
            _unified_mesh(unit_domain(2, :c => _d, :l => :left), n),
            _unified_mesh(unit_domain(2, :c => x -> x[1] < 0.3), n),
            _unified_mesh(unit_domain(2, :c => x -> x[2] > 0.1), n)
        )
        @test allequal(typeof.(bs))
        @test all(b -> !hasfn(typeof(b)), bs)
        # the label sets differ, yet the type does not
        @test length(unique(size(_marker_words(b), 2) for b in bs)) > 1
    end

    @testset "A state is not the mesh" begin
        b = _unified_mesh(unit_domain(2), (6, 5))
        s0 = _walk_mesh(b)
        v = _mesh_version(b)
        change_points!(b, points_for((6, 5)))
        s1 = _walk_mesh(b)
        @test _mesh_version(s0) == v
        @test _mesh_version(s1) == v + 1 == _mesh_version(b)
        @test s0.uid == s1.uid
        # the arrays are updated in place, so the older state aliases them
        @test points(s0) == points(s1) == points(b)
        @test s0(1).pts === s1(1).pts
        @test_throws BoundsError s0(3)
        @test_throws BoundsError s0(0)
    end

    @testset "Markers and version" begin
        Ω = unit_domain(2, :l => :left, :c => _c)
        b = _unified_mesh(Ω, (6, 5))
        v, stamp = _mesh_version(b), _marker_stamp(b)
        set_markers!(b, markers(unit_domain(2, :r => :right)))
        # a label store redraws the stamp and rebuilds the words, never the geometry version
        @test _mesh_version(b) == v
        @test _marker_stamp(b) != stamp
        @test Set(keys(markers(b))) == Set([:r, :boundary, :interior])
        @test size(_marker_words(b), 2) == 3
        @test _predicate_labels(b) == Symbol[]
        # a predicate label refuses a bare point change, as Mesh1D does
        c = _unified_mesh(Ω, (6, 5))
        w = _mesh_version(c)
        @test_throws ArgumentError change_points!(c, points_for((6, 5)))
        @test _mesh_version(c) == w
    end

    @testset "copy and deepcopy" begin
        Ω = unit_domain(2, :l => :left, :c => _c)
        b = _unified_mesh(Ω, (6, 5))
        v = _mesh_version(b)
        for c in (copy(b), deepcopy(b))
            @test c !== b
            @test typeof(c) === typeof(b)
            @test points(c) == points(b)
            @test points(c)[1] !== points(b)[1]
            @test markers(c) == markers(b)
            @test markers(c)[:boundary] !== markers(b)[:boundary]
            @test _marker_words(c) == _marker_words(b)
            @test _marker_words(c) !== _marker_words(b)
            @test _predicate_labels(c) == _predicate_labels(b)
            @test _predicate_labels(c) !== _predicate_labels(b)
            @test _mesh_version(c) == v
            @test _walk_mesh(c).uid != _walk_mesh(b).uid
            @test _marker_stamp(c) != _marker_stamp(b)
            # moving the copy leaves the original alone
            before = map(copy, points(b))
            change_points!(c, markers(Ω), points_for((6, 5)))
            @test points(b) == before
            @test _mesh_version(b) == v
            @test _mesh_version(c) == v + 1
            @test points(c) != points(b)
        end
    end

    @testset "set_points! on one axis" begin
        Ω = unit_domain(2)
        a, b = mesh(Ω, (6, 5)), _unified_mesh(Ω, (6, 5))
        p = nonuniform(5, 2)
        v = _mesh_version(b)
        old1 = copy(points(b)[1])
        set_points!(a(2), p)
        set_points!(b, 2, p)
        @test _mesh_version(b) == v + 1
        @test points(b)[1] == old1
        agree_geometry(a, b, 2)
        @test_throws BoundsError set_points!(b, 3, p)
        @test_throws DimensionMismatch change_points!(b, (points(b)[1], p[1:(end - 1)]))

        # a new point count rebuilds the geometric markers for the new grid
        q = nonuniform(8, 1)
        set_points!(a(1), q)
        set_points!(b, 1, q)
        @test npoints(b, Tuple) == (8, 5)
        @test _mesh_version(b) == v + 2
        @test length(markers(b)[:boundary]) == 40
        @test size(_marker_words(b)) == (1, 2)
        @test points(b)[1] == q
        @test points(b)[1] !== q
        @test host_points(b) == host_points(a)
        @test spacings(b) == spacings(a)

        # a label with no domain to re-evaluate it refuses the resize and changes nothing
        c = _unified_mesh(unit_domain(2, :l => :left), (6, 5))
        w = _mesh_version(c)
        @test_throws ArgumentError set_points!(c, 1, q)
        @test _mesh_version(c) == w
        @test npoints(c, Tuple) == (6, 5)
    end

    @testset "Show" begin
        @test sprint(show, _unified_mesh(unit_domain(2), (6, 5))) == "Mesh{2}(6×5 pts)"
    end

    # 3D only: built in `slow` and by the nightly run (gpena/Bramble.jl#650).
    WITH_3D_TESTS && @testset "3D geometry" begin
        n = (5, 6, 7)
        Ω = unit_domain(3)
        a, b = moved_pair(Ω, n)
        agree_geometry(a, b, 3)
        @test !is_uniform(b)
        check_state(b, 3)
        agree_geometry(mesh(Ω, n), _unified_mesh(Ω, n), 3)
    end

    # 3D only: built in `slow` and by the nightly run (gpena/Bramble.jl#650).
    WITH_3D_TESTS && @testset "3D seeded draw" begin
        n = (5, 6, 7)
        Ω = unit_domain(3)
        Random.seed!(7)
        a = mesh(Ω, n, false)
        Random.seed!(7)
        b = _unified_mesh(Ω, n, false)
        agree_geometry(a, b, 3)
    end

    # 3D only: built in `slow` and by the nightly run (gpena/Bramble.jl#650).
    WITH_3D_TESTS && @testset "3D inference and allocations" begin
        b = moved_pair(unit_domain(3), (5, 6, 7))[2]
        check_inference(b, 3)
        check_allocations(b, 3)
        check_refusals(_unified_mesh(unit_domain(3), (5, 6, 7)), 3)
    end

    # 3D only: built in `slow` and by the nightly run (gpena/Bramble.jl#650).
    WITH_3D_TESTS && @testset "3D markers" begin
        n = (5, 6, 7)
        Ω = unit_domain(3, :l => :left, :c => _c)
        a, b = mesh(Ω, n), _unified_mesh(Ω, n)
        agree_markers(a, b)
        pts = points_for(n)
        change_points!(a, markers(Ω), pts)
        change_points!(b, markers(Ω), pts)
        agree_geometry(a, b, 3)
        agree_markers(a, b)
    end
end

end # module MeshUnifiedTests
