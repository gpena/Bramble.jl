module MeshUnifiedKronTests

using Test
using LinearAlgebra
using Kronecker
using Bramble
using Bramble: change_points!, D₋ₓ, D₋ᵧ, _unified_mesh, _kron_axis_space, points, markers,
               CpuSerial, CpuThreaded, execution_policy, restrict_to
using ..TestUtils: alloc_test, WITH_3D_TESTS

# `is_separable`, `kronecker_operator` and `fdm_solve` on the unified `Mesh{D}` against
# `MeshnD` on the same non-uniform points (gpena/Bramble.jl#787). The old layout is the
# oracle: both build the same 1D factors from the same axis arrays, so the products are
# compared with `==`, and a `mul!` may allocate no more than the old layout's does.

nonuniform(n, a) = collect(range(0.0, 1.0; length = n)) .^ (1.2 + 0.2a)
unit_domain(D) = domain(reduce(×, ntuple(_ -> interval(0.0, 1.0), D)))

function moved_pair(n; policy = CpuSerial())
    Ω, be = unit_domain(length(n)), backend(; policy)
    a, b = mesh(Ω, n; backend = be), _unified_mesh(Ω, n; backend = be)
    pts = ntuple(d -> nonuniform(n[d], d), length(n))
    change_points!(a, pts)
    change_points!(b, pts)
    return a, b
end

# The forms of `kronecker.jl`'s docstring, and one of each kind it lists, by name; the
# Boolean is the separability `main` gives.
function forms(W)
    g = Rₕ(W, x -> 1 + x[1])          # varies along axis 1 only
    h = Rₕ(W, x -> 2 + x[end])        # varies along the last axis only
    f = Rₕ(W, x -> 1 + x[1] * x[2])   # varies along both
    return (
        (:laplace, true, (u, v) -> innerₕ(u, v) + inner₊(∇ₕ(u), ∇ₕ(v))),
        (:coef_first_axis, true, (u, v) -> innerₕ(g * u, v) + inner₊(∇ₕ(u), ∇ₕ(v))),
        (:coef_last_axis, true, (u, v) -> innerₕ(h * u, v) + inner₊(∇ₕ(u), ∇ₕ(v))),
        (:coef_two_axes, false, (u, v) -> innerₕ(f * u, v)),
        (:mixed, true, (u, v) -> innerₕ(D₋ₓ(D₋ᵧ(u)), v) + innerₕ(u, v)),
        (:interior, true, (u, v) -> innerₕ(restrict_to(:interior, u), v)),
        (:gamma, true, (u, v) -> inner_Γ(u, v; markers = (:xmin, :ymax)) + innerₕ(u, v)))
end

# The products of both layouts' operators, and the bytes of a `mul!`.
function check_operators(Fa, Fb, x)
    Ka, Kb = kronecker_operator(Fa), kronecker_operator(Fb)
    ya, yb = zero(x), zero(x)
    mul!(ya, Ka, x)
    @inferred mul!(yb, Kb, x)
    @test yb == ya
    @test maximum(abs, yb) > 1e-3   # both comparisons pass on a zero product
    @test isapprox(yb, assemble(Fb) * x; rtol = 1e-10)
    @test alloc_test(mul!, yb, Kb, x) <= alloc_test(mul!, ya, Ka, x)
    return nothing
end

function check_layouts(n)
    a, b = moved_pair(n)
    Wa, Wb = gridspace(a), gridspace(b)
    x = collect(range(-1.0, 2.0; length = prod(n))) .^ 2
    for ((name, sep, fa), (_, _, fb)) in zip(forms(Wa), forms(Wb))
        Fa, Fb = form(Wa, Wa, fa), form(Wb, Wb, fb)
        @testset "$name" begin
            @test is_separable(Fa) == sep
            @test (@inferred is_separable(Fb)) == sep
            if !sep
                @test_throws ArgumentError kronecker_operator(Fa)
                @test_throws ArgumentError kronecker_operator(Fb)
            else
                check_operators(Fa, Fb, x)
            end
        end
    end
    # The 1D space of each axis: the old layout's submesh space, point for point and marker
    # for marker.
    for d in 1:length(n)
        ma, mb = mesh(_kron_axis_space(a, d)), mesh(_kron_axis_space(b, d))
        @test points(mb) == points(ma)
        @test sort!(collect(keys(markers(mb)))) == sort!(collect(keys(markers(ma))))
        @test all(k -> markers(mb)[k] == markers(ma)[k], keys(markers(ma)))
    end
    # A Laplacian-like form solves the same on both layouts.
    lap = (u, v) -> innerₕ(u, v) + inner₊(∇ₕ(u), ∇ₕ(v))
    F = collect(range(1.0, 3.0; length = prod(n)))
    Fa, Fb = form(Wa, Wa, lap), form(Wb, Wb, lap)
    ua = fdm_solve(Fa, F)
    ub = fdm_solve(Fb, F)
    @test ub == ua
    @test isapprox(assemble(Fb) * ub, F; rtol = 1e-9)
    @test fdm_solve(Fb, F; dirichlet = :boundary) == fdm_solve(Fa, F; dirichlet = :boundary)
    # The unified mesh builds and solves in no more bytes than the old layout (O18).
    @test least_bytes(is_separable, Fb) <= least_bytes(is_separable, Fa)
    @test least_bytes(kronecker_operator, Fb) <= least_bytes(kronecker_operator, Fa)
    @test least_bytes(fdm_solve, Fb, F) <= least_bytes(fdm_solve, Fa, F)
    # A point move after the axis spaces were built: the factors follow the new points.
    pts = ntuple(d -> nonuniform(n[d], d + 1), length(n))
    change_points!(a, pts)
    change_points!(b, pts)
    Wa, Wb = gridspace(a), gridspace(b)
    Fa, Fb = form(Wa, Wa, lap), form(Wb, Wb, lap)
    check_operators(Fa, Fb, collect(range(-1.0, 2.0; length = prod(n))) .^ 2)
end

# The fewest bytes `f(args...)` allocates over five warm calls.
function least_bytes(f, args...)
    f(args...)
    return minimum(_ -> alloc_test(f, args...), 1:5)
end

# A threaded mesh builds its factors on a serial host copy of each axis, as `MeshnD` does.
function check_threaded(n)
    a, b = moved_pair(n; policy = CpuThreaded())
    lap = (u, v) -> innerₕ(u, v) + inner₊(∇ₕ(u), ∇ₕ(v))
    Wa, Wb = gridspace(a), gridspace(b)
    Fa, Fb = form(Wa, Wa, lap), form(Wb, Wb, lap)
    @test is_separable(Fb)
    @test execution_policy(backend(mesh(_kron_axis_space(b, 1)))) isa CpuSerial
    check_operators(Fa, Fb, collect(range(-1.0, 2.0; length = prod(n))) .^ 2)
    return nothing
end

@testset "Unified mesh Kronecker" begin
    @testset "2D" begin
        check_layouts((17, 13))
    end
    @testset "2D threaded" begin
        check_threaded((17, 13))
    end
    WITH_3D_TESTS && @testset "3D" begin
        check_layouts((7, 6, 5))
    end
end

end
