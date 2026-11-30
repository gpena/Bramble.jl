module MeshUnifiedGhostTests

using Test
using Bramble
using Bramble: GhostMesh, GhostMeshState, Mesh, MeshState, nghosts, ghost_index,
               boundary_node, is_absent, has_ghosts, physical_mesh, boundary_indices,
               index_in_marker, markers, change_points!, set_points!, set, _unified_mesh,
               _walk_mesh, _mesh_version, _padded, is_uniform, locate_cell, host_spacings,
               host_half_spacings, spacing_for_derivative, forward_spacing_for_derivative, _marker_stamp,
               _batch_state_type,
               _surface_weight, spacing, half_spacing, forward_spacing, CpuSerial,
               CpuThreaded
using ..TestUtils: alloc_test, @test_allocs, WITH_3D_TESTS

# The ghost mesh over a unified `Mesh{D}` against the one over `Mesh1D`/`MeshnD`, on the same
# non-uniform points (gpena/Bramble.jl#787): the padded mesh is a `Mesh{D}` that follows
# `change_points!` with one version step, and the ghost space assembles to the old layout's
# matrix. The old layout is the oracle.

nonuniform(n, a) = collect(range(0.0, 1.0; length = n)) .^ (1.2 + 0.2a)
points_for(n, s = 0) = length(n) == 1 ? nonuniform(n[1], 1 + s) :
                       ntuple(d -> nonuniform(n[d], d + s), length(n))
unit_domain(D) = domain(reduce(×, ntuple(_ -> interval(0.0, 1.0), D)))

bilinear(u, v) = inner₊(∇ₕ(u), ∇ₕ(v))

# The error `f` throws, or `nothing`.
function thrown(f)
    try
        f()
    catch e
        return e
    end
    return nothing
end

# `build()` with the mesh draw seeded: a non-uniform axis draws random points, so two builds
# agree only when both start from the same stream.
function seeded(build, seed = 7)
    Bramble._seed_mesh1d_rng!(seed)
    try
        return build()
    finally
        Bramble._unseed_mesh1d_rng!()
    end
end

# A mesh of each layout under `policy`, moved to the non-uniform points of `n`, and the
# ghost mesh over each.
function ghost_pair(n, policy; ghosts = :boundary, s = 0)
    Ω, be = unit_domain(length(n)), backend(; policy)
    a, b = mesh(Ω, n; backend = be), _unified_mesh(Ω, n; backend = be)
    change_points!(a, points_for(n, s))
    change_points!(b, points_for(n, s))
    return a, b, GhostMesh(a; ghosts), GhostMesh(b; ghosts)
end

# What the walk and the operators read off a ghost mesh: all of it equal to the old one's.
function agree_geometry(Ga, Gb)
    @test points(Gb) == points(Ga)
    @test Bramble.spacings(Gb) == Bramble.spacings(Ga)
    @test Bramble.half_points(Gb) == Bramble.half_points(Ga)
    @test Bramble.half_spacings(Gb) == Bramble.half_spacings(Ga)
    @test npoints(Gb, Tuple) == npoints(Ga, Tuple)
    @test npoints(Gb) == npoints(Ga)
    @test Bramble.indices(Gb) == Bramble.indices(Ga)
    @test nghosts(Gb) == nghosts(Ga)
    @test hₘₐₓ(Gb) == hₘₐₓ(Ga)
    for d in 1:dim(Ga)
        @test points(Gb(d)) == points(Ga(d))
        @test Bramble.half_spacings(Gb(d)) == Bramble.half_spacings(Ga(d))
    end
    @test boundary_indices(Gb) == boundary_indices(Ga)
    @test markers(Gb) == markers(Ga)
    for g in 1:nghosts(Ga)
        @test boundary_node(Gb, g) == boundary_node(Ga, g)
    end
    return nothing
end

# The ghost mesh over each layout on the same points, `ghosts` as given. A non-uniform mesh is
# moved onto explicit points, so the two layouts draw nothing.
function queries_pair(T, n, uni, ghosts)
    D = length(n)
    Ω = domain(reduce(×, ntuple(_ -> interval(T(0), T(1)), D)))
    a, b = mesh(Ω, n, uni), _unified_mesh(Ω, n, uni)
    if !uni
        pts = ntuple(d -> T.(range(0, 1; length = n[d]) .^ (1.2 + 0.2d)), D)
        change_points!(a, D == 1 ? only(pts) : pts)
        change_points!(b, D == 1 ? only(pts) : pts)
    end
    return GhostMesh(a; ghosts), GhostMesh(b; ghosts)
end

# The queries the generic mesh methods answer through the padded axis: they read the old
# layout's `Mesh1D`, where a padded `Mesh` has a view or nothing.
function agree_queries(Ga, Gb)
    D = dim(Ga)
    for tol in (nothing, 0.0, 1.0e-3, 1.0)
        @test is_uniform(Gb; tol) == is_uniform(Ga; tol)
    end
    xs = (-3.0, 0.0, 0.37, 0.5, 0.999, 1.0, 7.0, NaN, Inf, -Inf)
    for x in (D == 1 ? xs : tuple.(xs, reverse(xs))), (A, B) in ((Ga, Gb), (_walk_mesh(Ga), _walk_mesh(Gb)))

        @test locate_cell(B, x) == locate_cell(A, x)
    end
    D == 1 && @test locate_cell(Gb, (0.37,)) == locate_cell(Ga, (0.37,))
    for I in CartesianIndices(npoints(Ga, Tuple))
        idx = D == 1 ? I[1] : Tuple(I)
        @test Gb[idx...] == Ga[idx...]
        @test Gb[I] == Ga[I]
        @test _walk_mesh(Gb)[I] == _walk_mesh(Ga)[I]
    end
    if D == 1
        for (A, B) in ((Ga, Gb), (_walk_mesh(Ga), _walk_mesh(Gb)))
            @test host_spacings(B) == host_spacings(A)
            @test host_half_spacings(B) == host_half_spacings(A)
            for i in 1:npoints(Ga)
                @test spacing_for_derivative(B, i) == spacing_for_derivative(A, i)
                @test forward_spacing_for_derivative(B, i) == forward_spacing_for_derivative(A, i)
                @test spacing_for_derivative(B, CartesianIndex(i)) ==
                      spacing_for_derivative(A, CartesianIndex(i))
                @test forward_spacing_for_derivative(B, CartesianIndex(i)) ==
                      forward_spacing_for_derivative(A, CartesianIndex(i))
            end
        end
    end
    return nothing
end

function check_layouts(n, policy)
    D = length(n)
    a, b, Ga, Gb = ghost_pair(n, policy)
    @test Gb isa GhostMesh{D}
    @test physical_mesh(Gb) === b
    @test _padded(Gb) isa Mesh{D}
    @test !(_padded(Ga) isa Mesh)
    agree_geometry(Ga, Gb)

    # The padded mesh moves once per refresh: one `change_points!`, however many axes.
    v = _mesh_version(_padded(Gb))
    change_points!(b, points_for(n, 2))
    change_points!(a, points_for(n, 2))
    @test _mesh_version(_padded(Gb)) == v + 1
    @test _mesh_version(_padded(Gb)) == v + 1 # a second read finds it current
    agree_geometry(Ga, Gb)
    change_points!(b, points_for(n, 3))
    change_points!(a, points_for(n, 3))
    change_points!(b, points_for(n, 1))
    change_points!(a, points_for(n, 1))
    @test _mesh_version(_padded(Gb)) == v + 2 # two moves of the physical mesh, one step
    agree_geometry(Ga, Gb)

    # The physical and the padded state are one type, and a task rebuilds that type.
    S = typeof(_walk_mesh(Gb))
    @test S <: GhostMeshState{D}
    @test S.parameters[2] === S.parameters[3]
    @test S.parameters[2] <: MeshState{D}
    @test _batch_state_type(typeof(Gb)) === S
    @test _batch_state_type(S) === S

    # The ghost space assembles to the old layout's matrix.
    Wa, Wb = gridspace(a; ghosts = :boundary), gridspace(b; ghosts = :boundary)
    Fa, Fb = form(Wa, Wa, bilinear), form(Wb, Wb, bilinear)
    A, B = assemble(Fa), assemble(Fb)
    @test size(B) == size(A)
    @test maximum(abs, A) > 1
    @test B == A
    @test physical_mesh(Bramble.mesh(Wb)) === b

    # The mesh moves after the space was built: a space built afresh agrees again.
    change_points!(a, points_for(n, 4))
    change_points!(b, points_for(n, 4))
    A′, B′ = assemble(form(gridspace(a; ghosts = :boundary), gridspace(a; ghosts = :boundary), bilinear)),
    assemble(form(gridspace(b; ghosts = :boundary), gridspace(b; ghosts = :boundary), bilinear))
    @test B′ == A′
    @test A′ != A
    return nothing
end

@testset "Ghost mesh over a unified mesh" begin
    @testset "1D, $(nameof(typeof(p)))" for p in (CpuSerial(), CpuThreaded())
        check_layouts((33,), p)
    end

    @testset "2D, $(nameof(typeof(p)))" for p in (CpuSerial(), CpuThreaded())
        check_layouts((17, 13), p)
    end

    # 3D only: built in `slow` and by the nightly run (gpena/Bramble.jl#650).
    WITH_3D_TESTS && @testset "3D, $(nameof(typeof(p)))" for p in (CpuSerial(), CpuThreaded())
        check_layouts((7, 6, 5), p)
    end

    @testset "Generic queries on the padded axis" begin
        @testset "$T, $n, uniform $uni, ghosts $ghosts" for T in (Float64, Float32),
            n in ((9,), (2,), (7, 6)), uni in (true, false),
            ghosts in (:boundary, (:xmin,), (:xmax,), ())
            Ga, Gb = queries_pair(T, n, uni, ghosts)
            agree_queries(Ga, Gb)
            # After the physical mesh moves, the padded one is refreshed first.
            if all(>(2), n)
                pts = ntuple(d -> T.(range(0, 1; length = n[d]) .^ (1.5 + 0.2d)), length(n))
                for G in (Ga, Gb)
                    change_points!(physical_mesh(G), length(n) == 1 ? only(pts) : pts)
                end
                agree_queries(Ga, Gb)
                @test is_uniform(Gb) == false
            end
        end
    end

    @testset "Named facets and no ghosts" begin
        Ω = domain(interval(0.0, 1.0) × interval(0.0, 2.0))
        a, b = mesh(Ω, (5, 7), (false, true)), _unified_mesh(Ω, (5, 7), (false, true))
        pts = (nonuniform(5, 1), 2 .* nonuniform(7, 2))
        change_points!(a, pts)
        change_points!(b, pts)
        for (ghosts, psize, ng) in (((:xmin,), (6, 7), 7), ((:xmax, :ymin), (6, 8), 12),
            ((:left,), (6, 7), 7), (:ymax, (5, 8), 5), ((), (5, 7), 0))
            Ga, Gb = GhostMesh(a; ghosts), GhostMesh(b; ghosts)
            @test npoints(Gb, Tuple) == psize
            @test nghosts(Gb) == ng
            @test _padded(Gb) isa Mesh{2}
            @test [has_ghosts(Gb, d, s) for d in 1:2, s in (:min, :max)] ==
                  [has_ghosts(Ga, d, s) for d in 1:2, s in (:min, :max)]
            agree_geometry(Ga, Gb)
        end
        # A facet left out keeps the physical axis as it is.
        Gx = GhostMesh(b; ghosts = (:xmin,))
        @test points(Gx(2)) == points(b(2))
        @test length(points(Gx(1))) == 6 && points(Gx(1))[2:end] == points(b(1))
        # `ghosts = ()` is a copy of the physical points, not the physical arrays.
        G0 = GhostMesh(b; ghosts = ())
        @test points(G0) == points(b)
        @test all(((u, v),) -> u !== v, zip(points(G0), points(b)))
        # The refusals of the old layout.
        @test_throws ArgumentError GhostMesh(b; ghosts = (:zmin,))
        @test_throws ArgumentError GhostMesh(b; ghosts = (:nowhere,))
        @test_throws ArgumentError GhostMesh(b; ghosts = (1,))
        Ωc = domain(interval(0.0, 1.0) × interval(2.0, 2.0))
        bc = _unified_mesh(Ωc, (5, 1), true)
        @test npoints(bc, Tuple) == (5, 1)
        @test_throws ArgumentError GhostMesh(bc; ghosts = :boundary)
        @test npoints(GhostMesh(bc; ghosts = (:xmin, :xmax)), Tuple) == (7, 1)
    end

    @testset "Tight axis in floating point" begin # consecutive floats round 1.0
        x = [prevfloat(1.0, 4), prevfloat(1.0, 3), prevfloat(1.0, 2), prevfloat(1.0), 1.0,
            nextfloat(1.0)]
        Ω = domain(interval(x[1], x[end]))
        a, b = mesh(Ω, length(x), false), _unified_mesh(Ω, length(x), false)
        change_points!(a, x)
        change_points!(b, x)
        G = GhostMesh(b)
        @test points(G) == [x[1] - (x[2] - x[1]); x; x[end] + (x[end] - x[end - 1])]
        @test points(G) == points(GhostMesh(a))
    end

    @testset "Labels name physical nodes" begin
        Ω = domain(interval(0.0, 1.0) × interval(0.0, 2.0), :left => :xmin,
            :disk => x -> (x[1] - 0.5)^2 + (x[2] - 1.0)^2 < 0.3)
        a = seeded(() -> mesh(Ω, (6, 7), (false, true)))
        b = seeded(() -> _unified_mesh(Ω, (6, 7), (false, true)))
        @test points(a) == points(b) # the seed gives both layouts the same draw
        Ga, Gb = GhostMesh(a), GhostMesh(b)
        @test sort(collect(keys(markers(Gb)))) == sort(collect(keys(markers(Ga))))
        for label in (:xmin, :left, :boundary, :interior, :disk)
            @test index_in_marker(Gb, label) == index_in_marker(Ga, label)
        end
        pn = npoints(Gb, Tuple)
        lin, phys = LinearIndices(pn), CartesianIndices((6, 7))
        onx = [lin[I + CartesianIndex(1, 1)] for I in phys if I[1] == 1]
        @test findall(index_in_marker(Gb, :left)) == sort(onx)
        @test count(index_in_marker(Gb, :boundary)) == 2 * (6 + 7) - 4
        @test count(index_in_marker(Gb, :interior)) == (6 - 2) * (7 - 2)
        # No ghost and no absent point carries a label, and the labels are stored bits.
        outside = [J for J in CartesianIndices(pn) if !(J in Bramble.physical_indices(Gb))]
        for label in (:boundary, :interior, :left, :disk)
            @test !any(J -> markers(Gb)[label][lin[J]], outside)
        end
        @test isempty(Bramble._predicate_labels(Gb))
        @test Bramble.is_boundary_index(Gb, CartesianIndex(2, 3))
        @test !Bramble.is_boundary_index(Gb, CartesianIndex(1, 2))

        # A label added to the physical mesh reaches the padded one, with a new stamp.
        G = GhostMesh(_unified_mesh(unit_domain(2), (5, 7)))
        @test !haskey(markers(G), :corner)
        stamp = _marker_stamp(G)
        mm = copy(markers(physical_mesh(G)))
        bits = falses(35)
        bits[1] = true
        mm[:corner] = bits
        Bramble.markers!(physical_mesh(G), mm)
        @test findall(markers(G)[:corner]) == [LinearIndices((7, 9))[2, 2]]
        @test _marker_stamp(G) != stamp
    end

    # The prototype has no `iterative_refinement!`: a point count changed in place through
    # `set_points!(Ωₕ, d, pts)` is what makes a ghost mesh stale here.
    @testset "A resized physical mesh makes it stale" begin
        b = _unified_mesh(domain(interval(0.0, 1.0) × interval(0.0, 2.0)), (5, 7))
        G = GhostMesh(b)
        set_points!(b, 1, collect(range(0.0, 1.0; length = 6)))
        @test_throws ArgumentError points(G)
        @test_throws ArgumentError G(1)
        @test_throws ArgumentError _walk_mesh(G)
        err = thrown(() -> points(G))
        @test occursin("refined", err.msg) && occursin("gridspace", err.msg)
        # A fresh ghost mesh on the resized mesh works.
        @test npoints(GhostMesh(b), Tuple) == (8, 9)
    end

    @testset "Inference and allocations" begin
        Ω = domain(interval(0.0, 1.0) × interval(0.0, 2.0))
        a, b = mesh(Ω, (5, 7), (false, true)), _unified_mesh(Ω, (5, 7), (false, true))
        Ga, Gb = GhostMesh(a), GhostMesh(b)
        I, J = CartesianIndex(1, 3), CartesianIndex(3, 3)
        @test @inferred(ghost_index(Gb, I, 1, :min)) isa Int
        @test @inferred(boundary_node(Gb, 4)) isa Tuple{CartesianIndex{2}, Int, Symbol}
        @test @inferred(is_absent(Gb, J)) isa Bool
        @test @inferred(nghosts(Gb)) isa Int
        @test @inferred(npoints(Gb, Tuple)) == (7, 9)
        @test @inferred(GhostMesh(b; ghosts = :boundary)) isa GhostMesh{2}
        @test @inferred(GhostMesh(b; ghosts = (:xmin,))) isa GhostMesh{2}
        @test typeof(GhostMesh(b; ghosts = :boundary)) == typeof(GhostMesh(b; ghosts = (:xmin,)))
        @test @inferred(boundary_indices(Gb)) isa NTuple{4, CartesianIndices{2}}
        @test @inferred(_walk_mesh(Gb)) isa GhostMeshState{2}
        @test @inferred(_surface_weight(Gb, ((true, true), (true, true)), J)) isa Float64
        @test @inferred(half_spacing(Gb, (3, 3))) isa NTuple{2, Float64}
        @test @inferred(Bramble.point(Gb, J)) isa NTuple{2, Float64}
        @test @inferred(points(Gb)) isa NTuple{2, Vector{Float64}}
        @test @inferred(_mesh_version(Gb)) isa Int
        @test @inferred(Bramble._gridspace_ghosts(b, :boundary)) isa Bramble.GhostGridSpace

        # Where the old layout answers in 0 B the unified one does too.
        for (call, args) in ((ghost_index, (I, 1, :min)), (boundary_node, (4,)),
            (is_absent, (J,)), (nghosts, ()), (npoints, (Tuple,)), (points, ()),
            (_walk_mesh, ()), (_mesh_version, ()), (boundary_indices, ()),
            (_surface_weight, (((true, true), (true, true)), J)), (half_spacing, ((3, 3),)),
            (spacing, ((3, 3), 1)), (forward_spacing, ((3, 3), 2)),
            (Bramble.point, (J,)))
            old, new = alloc_test(call, Ga, args...), alloc_test(call, Gb, args...)
            @test old == 0
            @test new == old
        end
        @test_allocs Gb(1)
        @test_allocs Gb(2)

        G1 = GhostMesh(_unified_mesh(domain(interval(0.0, 1.0)), 6, false))
        @test @inferred(ghost_index(G1, CartesianIndex(1), 1, :min)) isa Int
        @test @inferred(boundary_node(G1, 2)) isa Tuple{CartesianIndex{1}, Int, Symbol}
        @test @inferred(points(G1)) isa Vector{Float64}
        @test_allocs ghost_index(G1, CartesianIndex(6), 1, :max)
        @test_allocs boundary_node(G1, 2)
        @test_allocs points(G1)
    end

    # Recorded for gpena/Bramble.jl#807, not decided here: `set(G)` is the padded mesh's set,
    # fixed at construction. `change_points!` moves points, never the set, so after a move
    # both layouts answer the interval of the padded points at construction, and the points
    # fall outside it; the physical set is the interval the mesh was built on.
    @testset "set(G) after change_points!" begin
        Ω = domain(interval(0.0, 1.0) × interval(0.0, 2.0))
        a, b = mesh(Ω, (5, 7)), _unified_mesh(Ω, (5, 7))
        Ga, Gb = GhostMesh(a), GhostMesh(b)
        set0 = set(Gb)
        @test set0 == set(Ga)
        change_points!(a, (nonuniform(5, 1), 2 .* nonuniform(7, 2)))
        change_points!(b, (nonuniform(5, 1), 2 .* nonuniform(7, 2)))
        @test points(Gb) == points(Ga)
        @test set(Gb) == set0
        @test set(Ga) == set0
        @test set(physical_mesh(Gb)) == set(Ω)
        @test set(Gb) != set(Ω)
        # The ghost below `x` sits at `-x₂` now, not at the uniform `-h` the set was built on.
        @test first(points(Gb)[1]) != first(extrema(Bramble.projection(set0, 1)))
    end
end

end # module MeshUnifiedGhostTests
