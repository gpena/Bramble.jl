module MeshUnifiedQueriesTests

using Test
using Bramble
using Bramble: Mesh, MeshState, change_points!, _unified_mesh, _walk_mesh, points, half_points,
               spacings, half_spacings, host_points, host_spacings, host_half_spacings,
               cell_measures, npoints, point, half_point, spacing, forward_spacing, half_spacing,
               cell_measure, hₘₐₓ, hₘᵢₙ, is_uniform, is_collapsed, topo_dim, indices, set,
               spacing_for_derivative, forward_spacing_for_derivative,
               backward_spacings_for_derivative, forward_spacings_for_derivative,
               star_spacings
using ..TestUtils: WITH_3D_TESTS

# The geometry queries of a unified `Mesh{D}`, its walk state and its axis view `Ωₕ(d)` against
# the old layout's `Mesh1D`/`MeshnD` on the same points (gpena/Bramble.jl#787): `getindex`,
# the 1D spacing queries and every other query a consumer calls on an `AbstractMeshType`. The
# old layout is the oracle. `locate_cell` is in mesh_unified_locate.jl.

nonuniform(n, a) = collect(range(0.0, 1.0; length = n)) .^ (1.2 + 0.2a)
points_for(n) = length(n) == 1 ? nonuniform(n[1], 1) : ntuple(d -> nonuniform(n[d], d), length(n))
unit_domain(D) = domain(reduce(×, ntuple(_ -> interval(0.0, 1.0), D)))

# `build()` with the mesh draw seeded, so two builds draw the same non-uniform points.
function seeded(build, seed = 7)
    Bramble._seed_mesh1d_rng!(seed)
    try
        return build()
    finally
        Bramble._unseed_mesh1d_rng!()
    end
end

# Both layouts over `n` points, three ways: uniform, drawn at random and moved to graded points.
function layouts(n, how)
    Ω = unit_domain(length(n))
    how === :uniform && return mesh(Ω, n), _unified_mesh(Ω, n)
    if how === :random
        return seeded(() -> mesh(Ω, n, false)), seeded(() -> _unified_mesh(Ω, n, false))
    end
    a, b = mesh(Ω, n), _unified_mesh(Ω, n)
    change_points!(a, points_for(n))
    change_points!(b, points_for(n))
    return a, b
end

# What `f` answers, or the type of what it throws, so a query that errors in one layout and not
# in the other fails the comparison.
function outcome(f)
    try
        return (:answered, f())
    catch e
        return (:threw, typeof(e))
    end
end

# The new layout answers what the old one does. The old one must answer too, unless the query
# is meant to fail: two layouts that both throw would otherwise agree.
function agree(f, A, B; fails = false)
    old = outcome(() -> f(A))
    return outcome(() -> f(B)) == old && (fails ? old[1] === :threw : old[1] === :answered)
end

# The queries that take the mesh alone.
const WHOLE = (points, half_points, spacings, half_spacings, host_points, cell_measures,
    npoints, m -> npoints(m, Tuple), hₘₐₓ, hₘᵢₙ, is_uniform, m -> is_uniform(m; tol = 0.0),
    m -> is_uniform(m; tol = 1.0), topo_dim, indices, eltype, m -> typeof(backend(m)))

# `Ωₕ[idx]`, with a tuple index spread as `Ωₕ[i, j]`.
brackets(m, idx::Tuple) = m[idx...]
brackets(m, idx) = m[idx]

# The queries at one index. A `Mesh1D` takes `half_point` at an `Int` only, and the unified
# mesh also takes a `CartesianIndex{1}`, so that one is compared on the `Int`.
const AT = (point, spacing, forward_spacing, half_spacing, cell_measure, brackets)

# An index in each form a layout takes: from 2D on a tuple and a `CartesianIndex`, in 1D an
# `Int` and a `CartesianIndex{1}`.
index_forms(::Val{1}, I) = (I[1], I)
index_forms(::Val, I) = (Tuple(I), I)

function check_whole(A, B)
    for f in WHOLE
        @test agree(f, A, B)
    end
    @test agree(set, A, B)
    @test agree(is_collapsed, A, B)
end

function check_indexed(A, B, n)
    for I in CartesianIndices(n), idx in index_forms(Val(length(n)), I), f in AT
        @test agree(m -> f(m, idx), A, B)
    end
    # `half_point`, the integer-argument form of `getindex` and the dimension form of `spacing`.
    for I in CartesianIndices(n)
        idx = index_forms(Val(length(n)), I)[1]
        @test agree(m -> half_point(m, idx), A, B)
        @test B[Tuple(I)...] == A[Tuple(I)...]
        for d in 1:length(n)
            @test spacing(B, idx, d) == spacing(A, idx, d)
            @test forward_spacing(B, idx, d) == forward_spacing(A, idx, d)
        end
    end
end

# The 1D spacing queries: of a 1D mesh, of an axis view and of a walk state. `Mesh1D` has
# `star_spacings` on the mesh only, so the walk state skips it.
function check_line(A, B, n; star = true)
    for f in (host_spacings, host_half_spacings, backward_spacings_for_derivative,
        forward_spacings_for_derivative)
        @test agree(f, A, B)
    end
    star && @test agree(m -> collect(star_spacings(m)), A, B)
    for i in 1:n, idx in (i, CartesianIndex(i)),
        f in (spacing_for_derivative,
            forward_spacing_for_derivative, point, spacing, forward_spacing, half_spacing,
            cell_measure, brackets)
        @test agree(m -> f(m, idx), A, B)
    end
    for i in 1:n
        @test agree(m -> half_point(m, i), A, B)
    end
    # Past either end of the axis, an index fails the same way.
    for i in (0, n + 1), f in (point, spacing, brackets)

        @test agree(m -> f(m, i), A, B; fails = true)
    end
end

function check_mesh(n, how)
    D = length(n)
    a, b = layouts(n, how)
    @test b isa Mesh{D}
    @test points(b) == points(a)
    check_whole(a, b)
    check_indexed(a, b, n)
    check_whole(_walk_mesh(a), _walk_mesh(b))
    check_indexed(_walk_mesh(a), _walk_mesh(b), n)
    D == 1 && check_line(a, b, n[1])
    D == 1 && check_line(_walk_mesh(a), _walk_mesh(b), n[1]; star = false)
    for d in 1:D
        check_whole(a(d), b(d))
        check_line(a(d), b(d), n[d])
    end
    return nothing
end

@testset "queries on a unified mesh" begin
    @testset "1D, $how, $n" for how in (:uniform, :random, :moved), n in ((9,), (2,))

        check_mesh(n, how)
    end

    @testset "2D, $how" for how in (:uniform, :random, :moved)
        check_mesh((7, 6), how)
    end

    WITH_3D_TESTS && @testset "3D, $how" for how in (:uniform, :random, :moved)
        check_mesh((5, 4, 3), how)
    end

    @testset "after a move" begin
        a, b = layouts((7, 6), :uniform)
        change_points!(a, (nonuniform(7, 2), nonuniform(6, 3)))
        change_points!(b, (nonuniform(7, 2), nonuniform(6, 3)))
        check_whole(a, b)
        check_indexed(a, b, (7, 6))
        check_line(a(2), b(2), 6)
    end

    @testset "derivative spacings, other integers" begin
        # At the end points the stencil has no neighbour and the answer is zero for any
        # integer type; elsewhere a non-`Int` index fails in both layouts.
        for D in (1, 2), how in (:uniform, :moved)

            n = ntuple(_ -> 6, D)
            a, b = layouts(n, how)
            pairs = Tuple{Any, Any}[(a(d), b(d)) for d in 1:D]
            D == 1 && push!(pairs, (a, b), (_walk_mesh(a), _walk_mesh(b)))
            for (A, B) in pairs
                for T in (Int32, UInt, UInt8, Bool)
                    T === Bool || @test agree(m -> forward_spacing_for_derivative(m, T(6)), A, B)
                    @test agree(m -> spacing_for_derivative(m, T(1)), A, B)
                end
                @test agree(m -> spacing_for_derivative(m, Int32(3)), A, B; fails = true)
                @test agree(m -> forward_spacing_for_derivative(m, UInt8(3)), A, B; fails = true)
            end
        end
    end

    @testset "getindex is a point" begin
        _, b = layouts((7, 6), :moved)
        @test b[3, 4] == point(b, (3, 4))
        @test b[CartesianIndex(3, 4)] == point(b, (3, 4))
        @test b[3, 4] == (points(b)[1][3], points(b)[2][4])
        _, c = layouts((9,), :moved)
        @test c[4] == points(c)[4]
        @test c[CartesianIndex(4)] == points(c)[4]
        @test c(1)[4] == points(c)[4]
    end
end

end
