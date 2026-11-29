module MeshUnifiedTests

using Test
using Random
using Bramble
using Bramble: Mesh, MeshState, change_points!, set_points!, set_markers!, is_uniform,
               markers, dim, set, indices, boundary_indices, interior_indices, spacings, half_points,
               half_spacings, host_points, cell_measures, point, half_point, spacing,
               forward_spacing, half_spacing, cell_measure, hₘᵢₙ, topo_dim, is_collapsed,
               index_in_marker, iterative_refinement!, _walk_mesh, _mesh_version, _unified_mesh, _marker_words,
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

# The message of the `ArgumentError` that `f` throws, or fails the test.
function refusal(f)
    try
        f()
    catch e
        e isa ArgumentError && return sprint(showerror, e)
        rethrow()
    end
    @test false
    return ""
end

# The axis view `b(d)` answers what the old mesh's submesh `a(d)` answers, with the 1D shapes.
function agree_axis(a, b, D)
    for d in 1:D
        agree_geometry(a(d), b(d), 1)
        agree_geometry(a(d), b(d), 1; ks = (2, 4))
        @test keys(markers(a(d))) == keys(markers(b(d)))
        @test markers(a(d)) == markers(b(d))
        @test index_in_marker(a(d), :interior) == index_in_marker(b(d), :interior)
        @test b(d) isa Bramble.AbstractMeshType{1}
        @test !(b(d) isa Bramble.Mesh1D)
        @test !(b(d) isa Mesh)
        @test !hasfn(typeof(b(d)))
        @test backend(a(d)) === backend(b(d))
        @test Bramble.host_spacings(a(d)) == Bramble.host_spacings(b(d))
        @test Bramble.host_half_spacings(a(d)) == Bramble.host_half_spacings(b(d))
        @test Bramble.backward_spacings_for_derivative(a(d)) ==
              Bramble.backward_spacings_for_derivative(b(d))
        @test Bramble.forward_spacings_for_derivative(a(d)) ==
              Bramble.forward_spacings_for_derivative(b(d))
        for i in (1, 3, npoints(b(d)))
            @test Bramble.spacing_for_derivative(a(d), i) ==
                  Bramble.spacing_for_derivative(b(d), i)
            @test Bramble.forward_spacing_for_derivative(a(d), i) ==
                  Bramble.forward_spacing_for_derivative(b(d), i)
        end
    end
    return nothing
end

# A view taken before a change reads the points the parent holds after it.
function check_live_view(b, D)
    for d in 1:D
        v = b(d)
        n = npoints(v)
        p = nonuniform(n, D + d) .* 2.0
        ver = _mesh_version(b)
        set_points!(b, d, p)
        @test points(v) == p
        @test points(v) === points(b(d))
        @test spacings(v) == diff(p)[[1; 1:(n - 1)]]
        @test _mesh_version(v) == ver + 1 == _mesh_version(b)
        @test is_uniform(v) == is_uniform(_walk_mesh(b)(d))

        # a new point count: the view sees it, with the markers of the new length
        q = nonuniform(n + 3, d)
        set_points!(b, d, q)
        @test npoints(v) == n + 3
        @test points(v) == q
        @test length(markers(v)[:boundary]) == n + 3
        @test npoints(b, Tuple)[d] == n + 3
    end
    return nothing
end

# Every mutator refuses on the view, names the parent call and leaves the parent as it was.
function check_view_refusals(b, D)
    v = b(D)
    ver = _mesh_version(b)
    before = map(copy, D == 1 ? (points(b),) : points(b))
    n = npoints(v)
    p = nonuniform(n, 2)
    Ω = unit_domain(1)
    parent = "set_points!(Ωₕ, d, pts)"
    for f in (() -> set_points!(v, p), () -> change_points!(v, p),
        () -> change_points!(v, markers(Ω), p), () -> iterative_refinement!(v),
        () -> iterative_refinement!(v, markers(Ω)))
        @test occursin(parent, refusal(f))
    end
    for f in (() -> Bramble.markers!(v, markers(v)), () -> set_markers!(v, markers(Ω)))
        @test occursin("markers!(Ωₕ, mesh_markers)", refusal(f))
    end
    @test_throws ArgumentError set_points!(v, p)
    @test_throws ArgumentError change_points!(v, p)
    @test _mesh_version(b) == ver
    @test (D == 1 ? (points(b),) : points(b)) == before
    @test npoints(v) == n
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

    @testset "Axis view" begin
        for (D, n) in ((1, (9,)), (2, (9, 7)))
            @testset "$(D)D reads" begin
                a, b = moved_pair(unit_domain(D), n)
                agree_axis(a, b, D)
                agree_axis(mesh(unit_domain(D), n), _unified_mesh(unit_domain(D), n), D)
            end

            @testset "$(D)D live" begin
                check_live_view(_unified_mesh(unit_domain(D), n), D)
            end

            @testset "$(D)D refusals" begin
                check_view_refusals(moved_pair(unit_domain(D), n)[2], D)
            end
        end

        @testset "Inference and allocations" begin
            b = moved_pair(unit_domain(2), (9, 7))[2]
            v = b(2)
            @test @inferred(b(2)) isa Bramble._AxisView
            @test @inferred(points(v)) isa Vector{Float64}
            @test @inferred(spacings(v)) isa Vector{Float64}
            @test @inferred(npoints(v)) isa Int
            @test @inferred(npoints(v, Tuple)) isa NTuple{1, Int}
            @test @inferred(point(v, 3)) isa Float64
            @test @inferred(half_spacing(v, CartesianIndex(3))) isa Float64
            @test @inferred(eltype(v)) === Float64
            @test @inferred(hₘᵢₙ(v)) isa Float64
            @test @inferred(set(v)) isa Bramble.CartesianProduct{1}
            @test @inferred(markers(v)) isa Bramble.MeshMarkers
            @test_allocs b(2)
            @test_allocs points(b(2))
            @test_allocs npoints(b(2))
            @test_allocs point(b(2), 3)
            @test_allocs spacing(b(2), 3)
            @test_allocs hₘₐₓ(b(2))
        end

        @testset "The 1D set and the backend" begin
            Ω = domain(interval(0.0, 2.0) × interval(-1.0, 3.0))
            b = _unified_mesh(Ω, (6, 5))
            @test set(b(1)) == interval(0.0, 2.0)
            @test set(b(2)) == interval(-1.0, 3.0)
            @test set(b(2)) isa Bramble.CartesianProduct{1}
            @test backend(b(1)) === backend(b)
            @test eltype(b(1)) === eltype(b)
            @test eltype(typeof(b(1))) === Float64
        end

        @testset "The axis number" begin
            b = _unified_mesh(unit_domain(2), (6, 5))
            @test_throws BoundsError b(0)
            @test_throws BoundsError b(3)
            @test points(b(Int32(2))) == points(b)[2]
            @test b(1)(1) === b(1)
            @test_throws BoundsError b(1)(2)

            # A 1D mesh has the one axis: `Ωₕ(1)` is a view, `Ωₕ(2)` fails here, where a
            # `Mesh1D` answers itself for any integer (`difference.jl` checks the axis first).
            b1, a1 = _unified_mesh(unit_domain(1), (6,)), mesh(unit_domain(1), (6,))
            @test b1(1) isa Bramble._AxisView
            @test b1(1) !== b1
            @test points(b1(1)) == points(b1)
            @test_throws BoundsError b1(2)
            @test_throws BoundsError b1(0)
            @test a1(2) === a1
        end

        @testset "Markers of the axis" begin
            Ω = unit_domain(2, :l => :left, :c => _c)
            b = _unified_mesh(Ω, (6, 5))
            m = markers(b(1))
            @test sort(collect(keys(m))) == [:boundary, :interior]
            @test m[:boundary] == [true, false, false, false, false, true]
            @test m[:interior] == .!m[:boundary]
            @test index_in_marker(b(2), :boundary) == [true, false, false, false, true]

            # a copy: an edit reaches neither the view nor the parent
            m[:boundary][2] = true
            @test !markers(b(1))[:boundary][2]
            @test markers(b)[:l] isa BitVector
            c = _unified_mesh(unit_domain(2), (1, 4))
            @test markers(c(1))[:boundary] == [true]
        end

        @testset "The walk state's axis" begin
            b = moved_pair(unit_domain(2), (9, 7))[2]
            s = _walk_mesh(b)
            @test s(2) isa Bramble._Axis{Vector{Float64}}
            @test s(2) === s.axes[2]
            @test isconcretetype(typeof(s(2)))
            @test spacings(s(2)) == spacings(b)[2] == spacings(b(2))
            @test points(s(2)) === points(b(2))
            @test_throws BoundsError s(3)

            # the state taken before a change is replaced, and the new one has the points
            p = nonuniform(7, 4)
            set_points!(b, 2, p)
            t = _walk_mesh(b)
            @test t !== s
            @test t(2).pts == p
            @test t.version == s.version + 1
            @test t(1) === s(1)
        end

        @testset "set_points! with one axis: parent rules" begin
            p = nonuniform(5, 2)

            # the same count keeps a custom face label; a predicate label refuses it
            Ω = unit_domain(2, :l => :left)
            b = _unified_mesh(Ω, (6, 5))
            lbl = copy(markers(b)[:l])
            set_points!(b, 2, p)
            @test points(b)[2] == p
            @test markers(b)[:l] == lbl
            c = _unified_mesh(unit_domain(2, :c => _c), (6, 5))
            v = _mesh_version(c)
            before = copy(points(c)[2])
            msg = refusal(() -> set_points!(c, 2, p))
            @test occursin("change_points!(Ωₕ, markers(Ω), pts)", msg)
            @test occursin("set_points!(Ωₕ, d, pts)", msg)
            @test _mesh_version(c) == v
            @test points(c)[2] == before

            # a new count refuses a custom label, with the same remedy, and nothing changes
            q = nonuniform(8, 2)
            for m in (b, c)
                w = _mesh_version(m)
                msg = refusal(() -> set_points!(m, 2, q))
                @test occursin("change_points!(Ωₕ, markers(Ω), pts)", msg)
                @test _mesh_version(m) == w
                @test npoints(m, Tuple) == (6, 5)
            end

            # a bare mesh takes the new count, and so does its view
            d = _unified_mesh(unit_domain(2), (6, 5))
            vw = d(2)
            set_points!(d, 2, q)
            @test npoints(vw) == 8
            @test npoints(d, Tuple) == (6, 8)
            @test length(markers(d)[:boundary]) == 48
        end
    end

    @testset "Show" begin
        b = _unified_mesh(unit_domain(2), (6, 5))
        @test sprint(show, b) == "Mesh{2}(6×5 pts)"
        @test sprint(show, b(2)) == "Ωₕ(2) of Mesh{2}(5 pts)"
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

    # 3D only: built in `slow` and by the nightly run (gpena/Bramble.jl#650).
    WITH_3D_TESTS && @testset "3D axis view" begin
        n = (5, 6, 7)
        a, b = moved_pair(unit_domain(3), n)
        agree_axis(a, b, 3)
        check_view_refusals(b, 3)
        check_live_view(b, 3)
        @test_throws BoundsError b(4)
    end
end

end # module MeshUnifiedTests
