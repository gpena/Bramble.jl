module MeshUnifiedAxesTests

using Test
using Kronecker
using Bramble
using Bramble: Mesh, MeshState, change_points!, set_points!, set_markers!, markers!, markers,
               is_uniform, is_separable, kronecker_operator, points, spacings, npoints,
               _walk_mesh, _mesh_version, _marker_stamp, _unified_mesh, _axis_mesh,
               _kron_axis_space, GhostMesh
using ..TestUtils: WITH_3D_TESTS

# The axis meshes a unified `Mesh{D}` keeps (gpena/Bramble.jl#787): built once, refreshed in
# place by every mutator, read by the view `Ωₕ(d)` and by the Kronecker factors. The old
# layout is the oracle for the bytes of a moving-mesh loop.

warp(n, a, k, T) = collect(range(zero(T), one(T); length = n)) .^ T(1.2 + 0.2a + 0.01k)
unit_domain(D, T = Float64) = domain(reduce(×, ntuple(_ -> interval(zero(T), one(T)), D)))
lap = (u, v) -> innerₕ(u, v) + inner₊(∇ₕ(u), ∇ₕ(v))

# One step of a moving-mesh loop: move the points, rebuild the space and the form, run `op`.
function cycle(M, n, op, k, T)
    change_points!(M, ntuple(d -> warp(n[d], d, k, T), length(n)))
    W = gridspace(M)
    F = form(W, W, lap)
    op === fdm_solve ? op(F, ones(T, prod(n))) : op(F)
    return nothing
end

# The fewest bytes of a cycle, after three to compile it.
function cycle_bytes(M, n, op, T)
    foreach(k -> cycle(M, n, op, k, T), 1:3)
    return minimum(k -> @allocated(cycle(M, n, op, k, T)), 4:8)
end

# The fewest bytes of `op` on the form of an unmoved mesh.
function repeat_bytes(M, n, op, T)
    W = gridspace(M)
    F = form(W, W, lap)
    run() = op === fdm_solve ? op(F, ones(T, prod(n))) : op(F)
    foreach(_ -> run(), 1:3)
    return minimum(_ -> @allocated(run()), 1:5)
end

function check_bytes(n, T)
    Ω = unit_domain(length(n), T)
    for op in (is_separable, kronecker_operator, fdm_solve)
        @testset "$(nameof(op))" begin
            a, b = mesh(Ω, n), _unified_mesh(Ω, n)
            @test cycle_bytes(b, n, op, T) <= cycle_bytes(a, n, op, T)
            @test repeat_bytes(b, n, op, T) <= repeat_bytes(a, n, op, T)
        end
    end
    return nothing
end

# The axis mesh `d` holds the parent's axis, and the view and the factor space read it.
function check_current(b, D)
    for d in 1:D
        m = _axis_mesh(b, d)
        @test _walk_mesh(m).axes[1] === _walk_mesh(b).axes[d]
        @test _walk_mesh(b(d)) === _walk_mesh(m)
        @test points(b(d)) === points(b)[d]
        @test is_uniform(b(d)) == is_uniform(_walk_mesh(b)(d))
        @test npoints(m) == npoints(b, Tuple)[d]
        @test length(markers(m)[:boundary]) == npoints(m)
        @test count(markers(m)[:boundary]) == min(2, npoints(m))
        @test mesh(_kron_axis_space(b, d)) === m
    end
    return nothing
end

axis_versions(b, D) = ntuple(d -> _mesh_version(_axis_mesh(b, d)), D)
axis_stamps(b, D) = ntuple(d -> _marker_stamp(_axis_mesh(b, d)), D)

# Starting uniform, every move makes the moved axis non-uniform, so a stale stored flag
# shows up in `is_uniform(Ωₕ(d))` as well as in the version.
function check_mutators(n)
    D = length(n)
    Ω = unit_domain(D)
    b = _unified_mesh(Ω, n)
    ms = ntuple(d -> _axis_mesh(b, d), D)
    views = ntuple(d -> b(d), D)
    @test all(d -> is_uniform(b(d)), 1:D)
    check_current(b, D)

    @testset "change_points!" begin
        v = axis_versions(b, D)
        change_points!(b, ntuple(d -> warp(n[d], d, 0, Float64), D))
        @test axis_versions(b, D) == v .+ 1
        @test !any(d -> is_uniform(views[d]), 1:D)
        check_current(b, D)
    end

    @testset "change_points! with markers" begin
        v, s = axis_versions(b, D), axis_stamps(b, D)
        change_points!(b, markers(Ω), ntuple(d -> warp(n[d], d, 1, Float64), D))
        @test axis_versions(b, D) == v .+ 1
        @test axis_stamps(b, D) == s
        check_current(b, D)
    end

    @testset "set_points! with the same count" begin
        b2 = _unified_mesh(Ω, n)
        v = axis_versions(b2, D)
        set_points!(b2, 2, warp(n[2], 2, 2, Float64))
        @test axis_versions(b2, D) == ntuple(d -> v[d] + (d == 2), D)
        @test is_uniform(b2(1)) && !is_uniform(b2(2))
        check_current(b2, D)
    end

    @testset "set_points! with a new count" begin
        v, s = axis_versions(b, D), axis_stamps(b, D)
        set_points!(b, 1, warp(n[1] + 3, 1, 3, Float64))
        @test axis_versions(b, D) == ntuple(d -> v[d] + (d == 1), D)
        @test _marker_stamp(_axis_mesh(b, 1)) != s[1]
        @test axis_stamps(b, D)[2:end] == s[2:end]
        @test npoints(views[1]) == n[1] + 3
        check_current(b, D)
        @test is_separable(form(gridspace(b), gridspace(b), lap))
    end

    @testset "set_markers!" begin
        v, s = axis_versions(b, D), axis_stamps(b, D)
        set_markers!(b, markers(domain(Bramble.set(Ω), :l => :left)))
        @test axis_versions(b, D) == v
        @test axis_stamps(b, D) == s
        check_current(b, D)
    end

    # The same objects throughout: a move refreshes them, it never rebuilds them.
    @test all(d -> _axis_mesh(b, d) === ms[d], 1:D)
    return nothing
end

# An axis mesh reached through a factor space refuses to move or relabel itself, and the
# parent stays as it was.
function check_refusals(b)
    m = mesh(_kron_axis_space(b, 1))
    @test m isa Mesh{1}
    p, v = copy(points(b)[1]), _mesh_version(b)
    q = collect(range(0.0, 1.0; length = npoints(m))) .^ 2
    @test_throws ArgumentError change_points!(m, q)
    @test_throws ArgumentError change_points!(m, markers(domain(interval(0.0, 1.0))), q)
    @test_throws ArgumentError set_points!(m, 1, q)
    @test_throws ArgumentError markers!(m, markers(m))
    @test_throws ArgumentError set_markers!(m, markers(domain(interval(0.0, 1.0))))
    msg = sprint(showerror, try
        change_points!(m, q)
    catch e
        e
    end)
    @test occursin("set_points!(Ωₕ, d, pts)", msg)
    @test points(b)[1] == p
    @test _mesh_version(b) == v
    return nothing
end

# A copy keeps axis meshes of its own over its own arrays.
function check_copies(b, D)
    for c in (copy(b), deepcopy(b))
        for d in 1:D
            @test _axis_mesh(c, d) !== _axis_mesh(b, d)
            @test _walk_mesh(_axis_mesh(c, d)).uid != _walk_mesh(_axis_mesh(b, d)).uid
        end
        check_current(c, D)
        p = copy(points(b)[1])
        change_points!(c, ntuple(d -> warp(npoints(b, Tuple)[d], d, 7, Float64), D))
        @test points(b(1)) == p
        @test points(c(1)) != p
        check_current(c, D)
        check_current(b, D)
    end
    return nothing
end

@testset "Unified mesh axis meshes" begin
    @testset "move-cycle bytes 2D" begin
        check_bytes((17, 13), Float64)
    end
    @testset "move-cycle bytes 2D Float32" begin
        check_bytes((17, 13), Float32)
    end
    WITH_3D_TESTS && @testset "move-cycle bytes 3D" begin
        check_bytes((6, 5, 7), Float64)
    end
    @testset "mutators refresh 2D" begin
        check_mutators((9, 7))
    end
    WITH_3D_TESTS && @testset "mutators refresh 3D" begin
        check_mutators((6, 5, 7))
    end
    @testset "axis mesh refuses mutation" begin
        check_refusals(_unified_mesh(unit_domain(2), (9, 7)))
    end
    @testset "copies" begin
        check_copies(_unified_mesh(unit_domain(2), (9, 7)), 2)
    end
    @testset "1D mesh is its own axis" begin
        Ω = unit_domain(1)
        b = _unified_mesh(Ω, 9)
        @test _axis_mesh(b, 1) === b
        @test _walk_mesh(b(1)) === _walk_mesh(b)
        G, Ga = GhostMesh(b), GhostMesh(mesh(Ω, 9))
        @test is_uniform(G) == is_uniform(Ga) == true
        change_points!(b, warp(9, 1, 0, Float64))
        change_points!(Bramble.physical_mesh(Ga), warp(9, 1, 0, Float64))
        @test is_uniform(G) == is_uniform(Ga) == false
        @test Bramble.host_spacings(G) == Bramble.host_spacings(Ga)
        @test all(i -> Bramble.spacing_for_derivative(G, i) ==
                       Bramble.spacing_for_derivative(Ga, i), 1:npoints(G))
        @test all(
            i -> Bramble.forward_spacing_for_derivative(G, i) ==
                 Bramble.forward_spacing_for_derivative(Ga, i), 1:npoints(G))
    end
end

end
