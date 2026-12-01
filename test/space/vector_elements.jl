module SpaceVectorElementsTests

using Test
using Bramble
using Bramble: vector_type, matrix_type
using Bramble: CompositeGridSpace, Dcₓ, D₋ₓ, component_range, component_ranges, set_points!
import Bramble:
                VectorElement, spacing, points, half_points, space, ndofs, half_spacings, indices, point
using LinearAlgebra: norm, lu, ldiv!, mul!, dot
using SparseArrays
using Random
using Supposition
using ..TestUtils: WITH_SLOW_TESTS, WITH_3D_TESTS, TEST_DIMS
using ..TestUtils: alloc_test, @test_allocs, _nonuniform_points
using ..TestUtils: _Const, _x1, _x2, _x1_squared, _sin_x1

_idx_read2(u, i, j) = u[CartesianIndex(i, j)]
_reshape_read(u, i, j) = reshape(u)[i, j]
_idx_read2_inb(u, i, j) = @inbounds u[CartesianIndex(i, j)]
_idx_write2!(u, val, i, j) = (u[CartesianIndex(i, j)] = val; u)
_idx_write2_inb!(u, val, i, j) = (@inbounds u[CartesianIndex(i, j)] = val; u)

_idx_read3(u, i, j, k) = u[CartesianIndex(i, j, k)]
_idx_read3_inb(u, i, j, k) = @inbounds u[CartesianIndex(i, j, k)]
_idx_write3!(u, val, i, j, k) = (u[CartesianIndex(i, j, k)] = val; u)
_idx_write3_inb!(u, val, i, j, k) = (@inbounds u[CartesianIndex(i, j, k)] = val; u)

_idx_read_ci(u, I) = u[I]
_idx_read_ci_inb(u, I) = @inbounds u[I]
_idx_write_ci!(u, val, I) = (u[I] = val; u)
_idx_write_ci_inb!(u, val, I) = (@inbounds u[I] = val; u)

@inline function _func2array!(u::AbstractArray, g, mesh_indices)
    @inbounds for idx in mesh_indices
        u[idx] = g(idx)
    end
    return u
end

function valid_interior_range(i::Int, dims::NTuple{D}) where {D}
    return ntuple(k -> k == i ? (2:dims[k]) : (1:dims[k]), Val(D))
end

"""
Calculates the exact cell average of `x -> exp(-x)` over an interval.
"""
@inline function cell_avg_exp(v::NTuple{3, T}) where {T}
    h, x0, x1 = v
    return (exp(-x0) - exp(-x1)) / h
end

"""
Populates array `w` with cell-averaged values of the separable function
`f(x) = exp(-sum(x))` on the given `mesh`.
"""
function compute_exp_cell_averages!(w::Array{T, D}, mesh) where {T, D}
    # Create an iterator for each dimension that yields `(hᵢ, xᵢ, xᵢ₊₁)` for cell interfaces
    cell_data_iterators = ntuple(Val(D)) do i
        mesh_dim = mesh(i)
        return zip(
            half_spacings(mesh_dim),
            half_points(mesh_dim),
            Iterators.drop(half_points(mesh_dim), 1)
        )
    end

    # Iterate over the Cartesian product of the dimensional iterators
    @inbounds for (i, v_tuple) in enumerate(Iterators.product(cell_data_iterators...))
        w[i] = prod(cell_avg_exp, v_tuple)
    end
end

"""
Sets up the test grid, space, and a sample element for a given dimension `D`.
"""
function setup_test_grid(::Val{D}) where {D}
    # Using tuples indexed by D is a clean way to handle dimension-specific settings
    npts_options = ((4,), (4, 4), (4, 4, 4))
    unif_options = ((false,), (false, false), (false, false, false))

    dims = npts_options[D]
    unif = unif_options[D]

    intervals = ntuple(_ -> interval(-1.0, 4.0), Val(D))
    Ω = domain(reduce(×, intervals))

    Ωₕ = mesh(Ω, dims, unif)
    Wₕ = gridspace(Ωₕ)
    uₕ = element(Wₕ, 1)

    return dims, Wₕ, uₕ
end

@testset "Vector elements" begin
    # Setup a mock space
    W = gridspace(mesh(domain(box(0, 1)), 4, true))

    @testset "Constructors" begin
        u1 = element(W)
        @test u1 isa VectorElement
        @test space(u1) === W
        @test parent(u1) isa Vector
        @test length(parent(u1)) == ndofs(W)
        @test eltype(parent(u1)) == Float64
        @test typeof(u1) === typeof(element(W, Float64))
        @test isconcretetype(typeof(u1))

        u2 = element(W, 5.0)
        @test u2 isa VectorElement
        @test space(u2) === W
        @test all(==(5.0), parent(u2))
        @test length(u2) == 4

        v_init = collect(1.0:4.0)
        u3 = element(W, v_init)
        @test u3 isa VectorElement
        @test space(u3) === W
        @test parent(u3) == v_init
        @test_throws DimensionMismatch element(W, collect(1.0:5.0))

        u4 = element(W, 3) # Test with Int
        @test u4 isa VectorElement
        @test space(u4) === W
        @test all(==(3.0), parent(u4))
        @test eltype(u4) == Float64

        # Offset-axis data is refused at construction, under every policy
        O = Base.IdentityUnitRange
        d = view(zeros(6), O(2:5))
        @test_throws ArgumentError VectorElement(d, W)
        @test_throws ArgumentError VectorElement{typeof(W), Float64, typeof(d)}(d, W)
        Wt = gridspace(mesh(domain(box(0, 1)), 4, true; backend = backend(policy = Parallel())))
        @test_throws ArgumentError VectorElement(d, Wt)

        # One-based views still construct
        u5 = VectorElement(view(zeros(6), 2:5), W)
        @test u5 isa VectorElement
        @test space(u5) === W
    end

    @testset "ldiv!" begin
        A = [4.0 1.0 0.0 0.0
             1.0 3.0 1.0 0.0
             0.0 1.0 3.0 1.0
             0.0 0.0 1.0 2.0]
        F = [1.0, 2.0, 3.0, 4.0]
        expected = A \ F

        uₕ = element(W)
        luA = lu(A)
        @test ldiv!(uₕ, luA, F) === uₕ
        @test parent(uₕ) ≈ expected

        # Zero heap allocations once the factorisation is warmed (bramble-verification: a
        # function barrier, never a top-level @allocated).
        @test_allocs ldiv!(uₕ, luA, F)
    end

    @testset "Getters & setters" begin
        u = element(W, 1.0:4.0)
        @test space(u) === W
        @test copyto!(u, fill(2.0, 4)) === u
        @test parent(u) == fill(2.0, 4)

        @test copyto!(u, fill(3.0, 4)) === u
        @test parent(u) == fill(3.0, 4)
    end

    @testset "Forwarded methods" begin
        u = element(W, 1.0:4.0)
        @test size(u) == (4,)
        @test length(u) == 4
        @test firstindex(u) == 1
        @test lastindex(u) == 4
        @test collect(u) == collect(1.0:4.0)
    end

    @testset "mesh of an element" begin
        u = element(W, 1.0:4.0)
        @test mesh(u) === mesh(space(u))
        @test @inferred(mesh(u)) === mesh(W)
    end

    @testset "ndims" begin
        @test ndims(VectorElement) == 1
        u = element(W)
        @test ndims(u) == 1 # ndims often works on instances too
    end

    @testset "Indexing" begin
        # 1D Linear and Cartesian indexing
        u = element(W, 1.0:4.0)
        @test u[1] == 1.0
        @test u[4] == 4.0
        @test u[CartesianIndex(1)] == 1.0
        @test u[CartesianIndex(4)] == 4.0

        res = (u[3] = 99.0)
        @test res == 99.0
        @test u[3] == 99.0
        @test parent(u)[3] == 99.0

        u[CartesianIndex(2)] = 77.0
        @test u[2] == 77.0
        @test u[CartesianIndex(2)] == 77.0

        @test_throws BoundsError u[0]
        @test_throws BoundsError u[5]
        @test_throws BoundsError u[CartesianIndex(0)]
        @test_throws BoundsError u[CartesianIndex(5)]

        # 2D Multidimensional & Cartesian indexing (#155)
        Ωₕ_2d = mesh(domain(interval(0.0, 1.0) × interval(0.0, 1.0)), (5, 6))
        W_2d = gridspace(Ωₕ_2d)
        u_2d = element(W_2d, 0.0)

        for i in 1:5, j in 1:6

            u_2d[CartesianIndex(i, j)] = 10.0 * i + j
        end

        m_reshaped = reshape(u_2d)
        for i in 1:5, j in 1:6

            @test u_2d[CartesianIndex(i, j)] == 10.0 * i + j
            @test m_reshaped[i, j] == 10.0 * i + j
        end

        # Mutation via CartesianIndex
        u_2d[CartesianIndex(2, 3)] = 123.0
        @test u_2d[CartesianIndex(2, 3)] == 123.0
        @test m_reshaped[2, 3] == 123.0

        # Type inference
        @test @inferred(u_2d[CartesianIndex(2, 3)]) === 123.0

        # Bounds checks for 2D (grid-coordinate access via CartesianIndex)
        @test_throws BoundsError u_2d[CartesianIndex(0, 1)]
        @test_throws BoundsError u_2d[CartesianIndex(6, 1)]
        @test_throws BoundsError u_2d[CartesianIndex(1, 0)]
        @test_throws BoundsError u_2d[CartesianIndex(1, 7)]
        @test_throws BoundsError (u_2d[CartesianIndex(6, 1)] = 1.0)
        @test_throws BoundsError u_2d[CartesianIndex(1, 2, 3)] # Dimension mismatch

        # Verify BoundsError points to VectorElement
        try
            u_2d[CartesianIndex(6, 1)]
            @test false
        catch e
            @test e isa BoundsError
            @test e.a === u_2d
            @test e.i == (CartesianIndex(6, 1),)
        end

        # Integer multi-index is AbstractVector trailing-index access, not grid
        # coordinates (option 2, gpena/Bramble.jl#348): `uₕ[k, 1] == parent(uₕ)[k]`, and
        # any non-1 trailing index throws BoundsError.
        for k in 1:length(u_2d)
            @test u_2d[k, 1] == parent(u_2d)[k]
        end
        @test_throws BoundsError u_2d[1, 2]
        @test_throws BoundsError u_2d[1, 0]
        @test_throws BoundsError u_2d[length(u_2d) + 1, 1]
        @test_throws BoundsError (u_2d[1, 2] = 1.0)
        u_2d[3, 1] = 321.0
        @test u_2d[3, 1] == 321.0
        @test parent(u_2d)[3] == 321.0

        # Zero allocations check for 2D
        @test_allocs _idx_read2(u_2d, 2, 3)
        @test_allocs _idx_read2_inb(u_2d, 2, 3)
        @test_allocs _idx_write2!(u_2d, 5.0, 2, 3)
        @test_allocs _idx_write2_inb!(u_2d, 5.0, 2, 3)
        @test_allocs _idx_read_ci(u_2d, CartesianIndex(2, 3))
        @test_allocs _idx_read_ci_inb(u_2d, CartesianIndex(2, 3))
        @test_allocs _idx_write_ci!(u_2d, 5.0, CartesianIndex(2, 3))
        @test_allocs _idx_write_ci_inb!(u_2d, 5.0, CartesianIndex(2, 3))
        @test_allocs _reshape_read(u_2d, 2, 3)

        # A wrong-length element (the constructor does not size it, #968): a grid coordinate
        # past the coefficient vector is out of bounds, and `reshape` refuses the grid shape.
        u_short = VectorElement(zeros(3), W_2d)
        @test checkbounds(Bool, u_short, CartesianIndex(3, 1))
        @test !checkbounds(Bool, u_short, CartesianIndex(4, 1))
        @test !checkbounds(Bool, u_short, CartesianIndex(5, 6))
        @test !checkbounds(Bool, u_short, CartesianIndex(6, 1))
        @test_throws BoundsError u_short[CartesianIndex(4, 1)]
        @test_throws BoundsError (u_short[CartesianIndex(5, 6)] = 1.0)
        @test_throws DimensionMismatch reshape(u_short)
        @test_throws DimensionMismatch reshape(VectorElement(zeros(31), W_2d))
        # A composite refuses a coefficient vector one entry too long or too short.
        n_comp = ndofs(W_2d^2)
        @test_throws DimensionMismatch reshape(VectorElement(zeros(n_comp + 1), W_2d^2))
        @test_throws DimensionMismatch reshape(VectorElement(zeros(n_comp - 1), W_2d^2))

        if WITH_3D_TESTS
            # 3D Multidimensional & Cartesian indexing (#155)
            Ωₕ_3d = mesh(domain(interval(0.0, 1.0) × interval(0.0, 1.0) × interval(0.0, 1.0)), (3, 4, 5))
            W_3d = gridspace(Ωₕ_3d)
            u_3d = element(W_3d, 0.0)

            for i in 1:3, j in 1:4, k in 1:5
                u_3d[CartesianIndex(i, j, k)] = 100.0 * i + 10.0 * j + k
            end

            m3_reshaped = reshape(u_3d)
            for i in 1:3, j in 1:4, k in 1:5
                @test u_3d[CartesianIndex(i, j, k)] == 100.0 * i + 10.0 * j + k
                @test m3_reshaped[i, j, k] == 100.0 * i + 10.0 * j + k
            end

            u_3d[CartesianIndex(2, 3, 4)] = 999.0
            @test u_3d[CartesianIndex(2, 3, 4)] == 999.0
            @test m3_reshaped[2, 3, 4] == 999.0

            @test @inferred(u_3d[CartesianIndex(2, 3, 4)]) === 999.0

            # Bounds checks for 3D (grid-coordinate access via CartesianIndex)
            @test_throws BoundsError u_3d[CartesianIndex(0, 1, 1)]
            @test_throws BoundsError u_3d[CartesianIndex(4, 1, 1)]
            @test_throws BoundsError u_3d[CartesianIndex(1, 5, 1)]
            @test_throws BoundsError u_3d[CartesianIndex(1, 1, 6)]
            @test_throws BoundsError (u_3d[CartesianIndex(4, 1, 1)] = 1.0)

            # Integer multi-index is AbstractVector trailing-index access, not grid
            # coordinates (option 2, gpena/Bramble.jl#348).
            for k in 1:length(u_3d)
                @test u_3d[k, 1] == parent(u_3d)[k]
            end
            @test_throws BoundsError u_3d[1, 2]
            @test_throws BoundsError u_3d[1, 1, 2]
            @test_throws BoundsError u_3d[length(u_3d) + 1, 1]
            @test_throws BoundsError (u_3d[1, 2] = 1.0)
            u_3d[7, 1] = 741.0
            @test u_3d[7, 1] == 741.0
            @test parent(u_3d)[7] == 741.0

            # Zero allocations check for 3D
            @test_allocs _idx_read3(u_3d, 2, 3, 4)
            @test_allocs _idx_read3_inb(u_3d, 2, 3, 4)
            @test_allocs _idx_write3!(u_3d, 7.0, 2, 3, 4)
            @test_allocs _idx_write3_inb!(u_3d, 7.0, 2, 3, 4)
        end

        # Component view indexing
        V_comp = W_2d^2
        u_comp = element(V_comp, 0.0)
        u_x = components(u_comp)[1]
        u_y = u_comp(2)

        u_x[CartesianIndex(2, 3)] = 42.0
        u_y[CartesianIndex(2, 3)] = 84.0
        @test u_x[CartesianIndex(2, 3)] == 42.0
        @test u_y[CartesianIndex(2, 3)] == 84.0
        @test reshape(u_comp)[1][2, 3] == 42.0
        @test reshape(u_comp)[2][2, 3] == 84.0
    end

    @testset "AbstractVector interop (#348)" begin
        # `VectorElement <: AbstractVector`, so generic AbstractVector/AbstractMatrix code
        # (matrix-vector products, `dot`) must work on it directly, without going through
        # `parent`.
        Ωₕ_2d = mesh(domain(interval(0.0, 1.0) × interval(0.0, 1.0)), (5, 6))
        W_2d = gridspace(Ωₕ_2d)
        n = ndofs(W_2d)
        u_2d = element(W_2d, collect(1.0:n))

        A = spdiagm(0 => fill(2.0, n))
        @test A * u_2d == 2.0 .* parent(u_2d)

        y = similar(parent(u_2d))
        mul!(y, A, u_2d)
        @test y == 2.0 .* parent(u_2d)

        @test dot(u_2d, u_2d) ≈ sum(abs2, parent(u_2d))
        if WITH_3D_TESTS
            Ωₕ_3d = mesh(domain(interval(0.0, 1.0) × interval(0.0, 1.0) × interval(0.0, 1.0)), (3, 4, 5))
            W_3d = gridspace(Ωₕ_3d)
            m = ndofs(W_3d)
            u_3d = element(W_3d, collect(1.0:m))

            A3 = spdiagm(0 => fill(3.0, m))
            @test A3 * u_3d == 3.0 .* parent(u_3d)

            y3 = similar(parent(u_3d))
            mul!(y3, A3, u_3d)
            @test y3 == 3.0 .* parent(u_3d)

            @test dot(u_3d, u_3d) ≈ sum(abs2, parent(u_3d))
        end
    end

    @testset "similar" begin
        u = element(W, 1.0:4.0)
        s = similar(u)
        @test s isa VectorElement
        @test space(s) === space(u)
        @test length(s) == length(u)
        @test eltype(s) == eltype(u)
        # Values are uninitialized, so don't test their content directly
        s[1] = 1.0
        @test s[1] == 1.0
    end

    @testset "copyto!" begin
        u = element(W, 1.0:4.0)
        v = element(W, 11.0:14.0)
        z = element(W) # Uninitialized

        # VectorElement to VectorElement
        copyto!(z, u)
        @test parent(z) == parent(u)
        @test !(parent(z) === parent(u)) # Ensure it's a copy

        # AbstractVector to VectorElement
        vec_data = fill(5.5, 4)
        copyto!(z, vec_data)
        @test parent(z) == vec_data

        # `copyto!(dest::VectorElement, src::VectorElement)` must route through the
        # broadcast `_broadcast_copyto!` seam rather than Base's generic `AbstractArray`
        # fallback, so a `CpuThreaded` destination gets its own threaded copy
        # (gpena/Bramble.jl#346).
        Wt = gridspace(mesh(domain(box(0, 1)), 4, true; backend = backend(policy = Parallel())))
        ut = element(Wt, 1.0:4.0)
        zt = element(Wt) # Uninitialized
        copyto!(zt, ut)
        @test parent(zt) == parent(ut)
        @test which(copyto!, Tuple{typeof(zt), typeof(ut)}).module === Bramble

        # Mismatched sizes must raise `DimensionMismatch`, not silently truncate.
        W_short = gridspace(mesh(domain(box(0, 1)), 2, true))
        u_short = element(W_short, 1.0:2.0)
        @test_throws DimensionMismatch copyto!(u_short, u)
    end

    @testset "Broadcasting" begin
        u = element(W, 1.0:4.0)
        v = element(W, fill(2.0, 4))
        w = element(W)
        α = 3.0
        β = 2.0

        # Test similar for broadcast result
        bc = Base.broadcasted(+, u, v)
        s = similar(bc, Float64)
        @test s isa VectorElement
        @test space(s) === space(u)
        @test length(s) == length(u)

        # Test copyto! broadcast (u .= v)
        copyto!(u, Base.broadcasted(identity, v))
        @test parent(u) == parent(v)

        # Test materialize! / fused (w .= u .+ v .* α)
        w .= u .+ v .* α # Uses materialize! implicitly
        expected_w = parent(u) .+ parent(v) .* α
        @test parent(w) ≈ expected_w

        # Test copyto! variant (w .= β .* v)
        w .= β .* v
        expected_w2 = β .* parent(v)
        @test parent(w) ≈ expected_w2

        # Test scalar assignment via broadcast
        w .= 5.0
        @test all(==(5.0), parent(w))

        # Mixing VectorElements from two different (but same-length) grid spaces must
        # throw rather than silently mix coefficients across meshes (gpena/Bramble.jl#181).
        W_other = gridspace(mesh(domain(interval(0.0, 1.0)), 4))
        v_other = element(W_other, 1.0)
        @test_throws ArgumentError w .= u .+ v_other
    end

    @testset "Arithmetic" begin
        u_data = collect(1.0:4.0)
        v_data = fill(2.0, 4)
        u = element(W, u_data)
        v = element(W, v_data)
        α = 3.0
        β = 2.0

        # VectorElement + VectorElement
        r3 = u + v
        @test r3 isa VectorElement
        @test space(r3) === space(u)
        @test parent(r3) ≈ u_data .+ v_data

        # Scalar * VectorElement
        r4 = α * u
        @test parent(r4) ≈ α .* u_data

        # VectorElement * Scalar
        r5 = u * α
        @test parent(r5) ≈ u_data .* α

        # VectorElement * VectorElement
        r6 = u .* v
        @test parent(r6) ≈ u_data .* v_data

        # Subtraction
        r7 = u - v
        @test parent(r7) ≈ u_data .- v_data
        r8 = u .- α
        @test parent(r8) ≈ u_data .- α
        r9 = α .- u
        @test parent(r9) ≈ α .- u_data

        # Power
        r13 = u .^ β
        @test parent(r13) ≈ u_data .^ β

        r15 = u .^ v # Elementwise
        @test parent(r15) ≈ u_data .^ v_data
    end
end

@testset "PDE operators" begin
    for D in TEST_DIMS
        @testset "$D-Dimensional Tests" begin
            dims, Wₕ, uₕ = setup_test_grid(Val(D))
            @test length(uₕ) == prod(dims)

            @testset "Rₕ!" begin
                test_function(x) = exp(-sum(x))
                Rₕ!(uₕ, test_function)

                # Reference calculation
                w = Array{Float64, D}(undef, dims)
                test_function_idx(idx) = test_function(point(mesh(Wₕ), idx))
                _func2array!(w, test_function_idx, indices(mesh(Wₕ)))

                w_flat = reshape(w, prod(dims))
                @test norm(parent(uₕ) - w_flat) < 1e-15
            end

            @testset "avgₕ!" begin
                avgₕ!(uₕ, x -> exp(-sum(x)))

                w = Array{Float64, D}(undef, dims)
                compute_exp_cell_averages!(w, mesh(Wₕ))

                u_reshaped = reshape(parent(uₕ), dims)
                interior = valid_interior_range(D, dims)
                @test @views norm(u_reshaped[interior...] - w[interior...]) < 1e-4
            end

            # Defer ∇ₕ tests until operators/difference.jl is enabled
        end
    end

    @testset "Component indexing" begin
        m = mesh(domain(box((0, 0), (1, 1))), (5, 6), (true, true))
        W = gridspace(m)
        V = W^2

        u_vec = element(V)
        @test length(u_vec) == 2 * ndofs(W)
        @test ncomponents(space(u_vec)) == 2

        # Component extraction via functor call u(i)
        u1 = u_vec(1)
        u2 = u_vec(2)
        @test u1 isa VectorElement
        @test u2 isa VectorElement
        @test space(u1) === W
        @test space(u2) === W
        @test length(u1) == ndofs(W)
        @test length(u2) == ndofs(W)

        # Component ranges
        @test component_range(V, 1) == 1:ndofs(W)
        @test component_range(V, 2) == (ndofs(W) + 1):(2 * ndofs(W))
        @test component_ranges(V) == (1:ndofs(W), (ndofs(W) + 1):(2 * ndofs(W)))

        # components() tuple
        comps = components(u_vec)
        @test length(comps) == 2
        @test comps[1] isa VectorElement
        @test comps[2] isa VectorElement

        # Base's `map` over 32 or more leaves returns an abstract `Tuple`: `components` and
        # `reshape` stay concrete on both sides of that length (#1006).
        W1 = gridspace(mesh(domain(interval(0.0, 1.0)), 6, false))
        for NL in (31, 32, 40)
            V_long = W1^Val(NL)
            u_long = element(V_long, 0.0)
            parent(u_long) .= 1:ndofs(V_long)
            cs_long = @inferred components(u_long)
            @test length(cs_long) == NL
            @test isconcretetype(typeof(cs_long))
            @test all(k -> parent(cs_long[k]) == parent(u_long)[component_range(V_long, k)], 1:NL)
            rs_long = @inferred reshape(u_long)
            @test length(rs_long) == NL
            @test isconcretetype(typeof(rs_long))
            @test vec(rs_long[NL]) == parent(cs_long[NL])
        end

        # Scalar space component indexing
        u_scal = element(W, 3.0)
        @test u_scal(1) === u_scal
        @test components(u_scal) === (u_scal,)
        @test_throws BoundsError u_scal(2)
        @test_throws BoundsError u_vec(0)
        @test_throws BoundsError u_vec(3)

        # In-place mutation through component views
        u1 .= 10.0
        u2 .= 25.0
        @test all(==(10.0), parent(u_vec)[1:ndofs(W)])
        @test all(==(25.0), parent(u_vec)[(ndofs(W) + 1):(2 * ndofs(W))])

        # reshape on multi-component elements
        mats = reshape(u_vec)
        @test mats isa Tuple
        @test length(mats) == 2
        @test size(mats[1]) == (5, 6)
        @test size(mats[2]) == (5, 6)
        @test all(==(10.0), mats[1])
        @test all(==(25.0), mats[2])

        # Multi-component Rₕ
        Rₕ!(u_vec, (_x1, _x2))
        @test mats[1][1, 1] ≈ m[1, 1][1]
        @test mats[2][1, 1] ≈ m[1, 1][2]

        # Multi-component avgₕ
        u_avg = avgₕ(V, (_Const(2.0), _Const(5.0)))
        mats_avg = reshape(u_avg)
        @test mats_avg[1][2, 2] ≈ 2.0
        @test mats_avg[2][2, 2] ≈ 5.0
    end

    @testset "avgₕ quadrature" begin
        import Bramble: _gauss_rule, AVG_QUAD_POINTS

        Random.seed!(287)   # the bounds below sit near roundoff; an unseeded mesh failed them
        Ωₕ = mesh(domain(interval(0.0, 1.0)), 40, false)   # non-uniform
        W = gridspace(Ωₕ)
        u = element(W)
        f(x) = exp(-sum(x))

        # exact cell averages of exp(-x) over [xᵢ₋₁ᐟ₂, xᵢ₊₁ᐟ₂]
        xh = half_points(Ωₕ)
        exact = [(exp(-xh[i]) - exp(-xh[i + 1])) / (xh[i + 1] - xh[i]) for i in 1:npoints(Ωₕ)]

        @testset "Convergence" begin
            errs = map(1:4) do nq
                avgₕ!(u, f; quad_points = nq)
                maximum(abs, parent(u) .- exact)
            end
            # The mesh is randomly non-uniform, so assert the trend and generous
            # bounds rather than tight magic constants.
            @test errs[1] > errs[2] > errs[3]
            @test errs[1] < 1e-3             # 1 point is the midpoint rule
            @test errs[2] < 1e-7
            @test errs[4] < 1e-10

            # the shipped default must reach machine precision on this integrand
            avgₕ!(u, f)
            @test maximum(abs, parent(u) .- exact) < 1e-11

            @test_throws ArgumentError avgₕ!(u, f; quad_points = 0)
        end

        @testset "Exact degree" begin
            # with N points the rule must integrate x^(2N-1) exactly
            for nq in 1:4
                deg = 2nq - 1
                g(x) = sum(x)^deg
                avgₕ!(u, g; quad_points = nq)
                ex = [(xh[i + 1]^(deg + 1) - xh[i]^(deg + 1)) /
                      ((deg + 1) * (xh[i + 1] - xh[i])) for i in 1:npoints(Ωₕ)]
                @test maximum(abs, parent(u) .- ex) < 1e-12
            end
        end

        @testset "Rule construction" begin
            for T in (Float64, Float32)
                nodes, wts = _gauss_rule(Val(3), T)
                @test nodes isa NTuple{3, T}
                @test wts isa NTuple{3, T}
                @test sum(wts) ≈ one(T)
                # folded to a constant at compile time, so obtaining it allocates nothing
                get_rule() = _gauss_rule(Val(3), T)
                get_rule()
                @test (@allocated get_rule()) == 0
            end
        end

        @testset "Allocation scaling" begin
            # A direct call, one function-call frame between the test and avgₕ! itself,
            # matching how /tmp/verify_consolidation.jl checked this earlier -- and where a
            # Serial() backend really does measure exactly 0, at every grid size.
            function avg_bytes_direct(be, n)
                Ω2 = mesh(
                    domain(interval(0.0, 1.0) × interval(0.0, 1.0)), (n, n); backend = be
                )
                W2 = gridspace(Ω2)
                u2 = element(W2)
                avgₕ!(u2, f)
                avgₕ!(u2, f)
                return @allocated avgₕ!(u2, f)
            end

            # A second, more indirect wrapper -- an extra `run!` closure between the test
            # and avgₕ!, one function-call frame deeper than avg_bytes_direct. Measured
            # behind a function barrier so that, at global scope, @allocated does not also
            # count the boxing of the non-const globals it touches.
            #
            # This extra frame alone (unrelated to which policy is chosen -- confirmed by
            # checking out the commit right before this one, still costs the same 48 B) is
            # enough to lose the zero-allocation guarantee `avg_bytes_direct` gets: real,
            # deterministic, and not itself point 22's doing, but worth recording here since
            # it is exactly the "inlining budget nothing can query" class of risk this file's
            # own comments already warn about. A real caller wrapping avgₕ! in one more
            # closure than this file's own internal helpers do could hit the same thing.
            function avg_bytes_wrapped(be, n)
                Ω2 = mesh(
                    domain(interval(0.0, 1.0) × interval(0.0, 1.0)), (n, n); backend = be
                )
                W2 = gridspace(Ω2)
                u2 = element(W2)
                run!(uu, g) = avgₕ!(uu, g)
                run!(u2, f)
                run!(u2, f)
                return @allocated run!(u2, f)
            end

            # No threading threshold left to straddle (point 22): a `Serial()` backend runs
            # every grid size through the same plain loop, so the direct-call cost is
            # exactly 0 bytes regardless of how many points there are.
            be_serial = backend(policy = Serial())
            @test avg_bytes_direct(be_serial, 32) == 0        # 1_024 degrees of freedom
            @test avg_bytes_direct(be_serial, 1024) == 0      # 1_048_576 degrees of freedom
            @test avg_bytes_direct(be_serial, 8) == avg_bytes_direct(be_serial, 16) == 0

            # The wrapped path costs a small, size-independent constant instead of exactly
            # zero -- still O(1) in the grid, which is the property under test here.
            wrapped_small = avg_bytes_wrapped(be_serial, 32)
            wrapped_large = avg_bytes_wrapped(be_serial, 1024)
            @test wrapped_small == wrapped_large
            @test wrapped_large < 1000

            # `Parallel()` still costs the same regardless of grid size -- task spawn
            # overhead, not anything proportional to the number of points. A five-capture
            # anonymous closure can occasionally compile to a slow path costing 176 B *per
            # grid point*, which a named, concretely-typed kernel struct (`_AvgKernel`)
            # avoids. This guards against that class of bug returning.
            be_parallel = backend(policy = Parallel())
            small = avg_bytes_direct(be_parallel, 32)
            large = avg_bytes_direct(be_parallel, 1024)
            # let per_point = (large - small) / (1_048_576 - 1_024)
            #     @info "avgₕ! Parallel() allocation diagnostic: " *
            #           "small=$small large=$large per_point=$per_point " *
            #           "nthreads=$(Threads.nthreads())"
            # end
            @test large < 4 * small + 1     # +1 guards small == 0
            @test large < 100_000           # proportional (176 B/point) would be ~184 MB
        end

        @testset "Allocation scaling (composite)" begin
            # The composite (tuple-valued `f`) path shares the same `_cell_average` methods
            # as the scalar path above, distinguished by `f`'s own return type rather than a
            # separately written method (gpena/Bramble.jl#102). Same guarantee, checked the
            # same way.
            fvec(x) = (sin(x[1] + x[2]), cos(x[1] - x[2]))

            function avg_bytes_composite(be, n)
                Ω2 = mesh(
                    domain(interval(0.0, 1.0) × interval(0.0, 1.0)), (n, n); backend = be
                )
                V2 = gridspace(Ω2, Val(2))
                u2 = element(V2)
                avgₕ!(u2, fvec)
                avgₕ!(u2, fvec)
                return @allocated avgₕ!(u2, fvec)
            end

            be_serial = backend(policy = Serial())
            @test avg_bytes_composite(be_serial, 32) == 0
            @test avg_bytes_composite(be_serial, 1024) == 0
            @test avg_bytes_composite(be_serial, 8) ==
                  avg_bytes_composite(be_serial, 16) ==
                  0

            be_parallel = backend(policy = Parallel())
            small = avg_bytes_composite(be_parallel, 32)
            large = avg_bytes_composite(be_parallel, 1024)
            @test large < 4 * small + 1     # +1 guards small == 0
            @test large < 100_000           # proportional would be tens of MB
        end
    end
end

@testset "Composite evaluation" begin
    import Bramble: component_range, component_ranges, components, ndofs, spaces

    W5 = gridspace(mesh(domain(interval(0.0, 1.0)), 5, true))
    W9 = gridspace(mesh(domain(interval(0.0, 1.0)), 9, true))

    @testset "Cumulative indexing" begin
        # Subspaces of the same *type* can hold different numbers of degrees of
        # freedom, so component ranges must be summed, never inferred from types.
        V = W5 × W9
        @test ndofs(V) == 14
        @test component_range(V, 1) == 1:5
        @test component_range(V, 2) == 6:14
        @test component_ranges(V) == (1:5, 6:14)

        u = element(V, 0.0)
        cs = components(u)
        @test length.(cs) == (5, 9)

        # Writing through one component must not touch the other.
        cs[1] .= 1.0
        @test all(==(1.0), parent(u)[1:5])
        @test all(==(0.0), parent(u)[6:14])

        @test_throws BoundsError component_range(V, 3)
    end

    @testset "Nested composite spaces (#64)" begin
        # `×` deliberately nests (`(W5 × W9) × W9`), so the leaves underneath are not the
        # space's own immediate children -- `spaces(Wn)` has 2 entries, the leaves have 3.
        # Before this fix, `uₕ(i)`/`components`/`component_range` walked the immediate
        # children (`component_ranges`), while assembly and `dirichlet_components` walked
        # the leaves (`leaf_spaces_offsets`); the two disagreed the moment a space nested.
        # This checks the element-level accessors agree with `leaf_spaces_offsets`
        # directly, which is the ground truth assembly already uses correctly.
        Wn = CompositeGridSpace((W5 × W9, W9))
        leaves = Bramble.leaf_spaces_offsets(Wn)
        @test length(leaves) == 3                      # not 2 (the immediate-child count)
        @test ndofs.(first.(leaves)) == (5, 9, 9)
        @test component_ranges(Wn) == (1:5, 6:14, 15:23)
        @test component_range(Wn, 3) == 15:23
        @test_throws BoundsError component_range(Wn, 4)

        un = element(Wn, 0.0)
        parent(un) .= 1:23
        @test parent(un(1)) == 1:5
        @test parent(un(2)) == 6:14
        @test parent(un(3)) == 15:23                    # was a BoundsError before the fix
        @test_throws BoundsError un(4)

        comps = components(un)
        @test length(comps) == 3
        @test all(parent(comps[i]) == parent(un(i)) for i in 1:3)

        # Restriction and cell-averaging, one function per leaf: independent of shared
        # structure, so this exercises the heterogeneous nesting directly.
        r1 = element(Wn)
        Rₕ!(r1, (_Const(1.0), _Const(2.0), _Const(3.0)))
        @test parent(r1(1)) == fill(1.0, 5)
        @test parent(r1(3)) == fill(3.0, 9)

        # Two functions match the child count but not the leaf count (#506).
        @test_throws DimensionMismatch Rₕ!(element(Wn), (_Const(1.0), _Const(2.0)))
        @test_throws DimensionMismatch avgₕ!(element(Wn), (_Const(1.0), _Const(2.0)))

        # One function returns one value per leaf, three here (#1202): two values stopped
        # at a `BoundsError` and four dropped the last one without a word.
        @test parent(Rₕ!(element(Wn), x -> (1.0, 2.0, 3.0))) == parent(r1)
        for g in (x -> (1.0, 2.0), x -> (1.0, 2.0, 3.0, 4.0))
            @test_throws DimensionMismatch Rₕ!(element(Wn), g)
            @test_throws DimensionMismatch avgₕ!(element(Wn), g)
            @test_throws DimensionMismatch Rₕ(Wn, g)
        end

        a1 = element(Wn)
        avgₕ!(a1, (_Const(1.0), _Const(2.0), _Const(3.0)))
        @test all(≈(1.0), parent(a1(1)))
        @test all(≈(3.0), parent(a1(3)))

        # Masked, one function per leaf, on the heterogeneous nesting.
        r3 = element(Wn)
        Rₕ!(r3, (_Const(10.0), _Const(20.0), _Const(30.0)); markers = (:boundary,))
        @test parent(r3(1)) == [10.0, 0.0, 0.0, 0.0, 10.0]
        a3 = element(Wn)
        avgₕ!(a3, (_Const(10.0), _Const(20.0), _Const(30.0)); markers = (:boundary,))
        @test a3(1).data[1] ≈ 10.0 && a3(1).data[end] ≈ 10.0
        @test all(iszero, a3(1).data[2:(end - 1)])

        # The single vector-valued-function form (`f(x) -> (v1, v2, v3)`), on the
        # homogeneous nesting: three leaves of the same W9 mesh, where it must agree with
        # the tuple-of-functions form.
        Wn2 = (W9 × W9) × W9
        r4 = element(Wn2)
        r5 = element(Wn2)
        Rₕ!(r4, (_Const(1.0), _Const(2.0), _Const(3.0)))
        Rₕ!(r5, x -> (1.0, 2.0, 3.0))
        @test parent(r4) == parent(r5)

        a4 = element(Wn2)
        a5 = element(Wn2)
        avgₕ!(a4, (_Const(1.0), _Const(2.0), _Const(3.0)))
        avgₕ!(a5, x -> (1.0, 2.0, 3.0))
        @test parent(a4) ≈ parent(a5)

        # Difference operators, on the homogeneous nesting: `_apply_componentwise!` used to
        # recurse once per *immediate* child, so a nested composite's second child (itself a
        # CompositeGridSpace, not a ScalarGridSpace) had no `_apply_stencil!` method to
        # dispatch to at all -- this failed outright before the fix, rather than computing
        # a wrong answer.
        un2 = element(Wn2, 0.0)
        Rₕ!(un2, (_sin_x1, x -> cos(x[1]), _x1_squared))
        Dn2 = D₋ₓ(un2)
        @test parent(Dn2(1)) == parent(D₋ₓ(un2(1)))
        @test parent(Dn2(2)) == parent(D₋ₓ(un2(2)))
        @test parent(Dn2(3)) == parent(D₋ₓ(un2(3)))

        # gpena/Bramble.jl#78/#79: on the *heterogeneous* `Wn` (leaves of size 5, 9, 9), the
        # single vector-valued-function form of Rₕ!/avgₕ! and the whole-composite
        # difference operators used to read `mesh(Wₕ::CompositeGridSpace)`, which always
        # resolves to the first leaf's mesh regardless of nesting -- silently mis-sizing
        # every other leaf (Rₕ!/avgₕ!) or indexing a wrong-sized spacings vector, producing
        # `Inf` (the difference operators). Both are checked here against the
        # tuple-of-functions form (Rₕ!/avgₕ!) or against applying the operator to each leaf
        # directly (difference operators), which have always used each leaf's own mesh.
        r6 = element(Wn)
        Rₕ!(r6, x -> (sin(x), cos(x), x^2))
        @test parent(r6(1)) == parent(Rₕ(W5, x -> sin(x)))
        @test parent(r6(2)) == parent(Rₕ(W9, x -> cos(x)))
        @test parent(r6(3)) == parent(Rₕ(W9, x -> x^2))
        @test all(isfinite, parent(r6))

        a6 = element(Wn)
        avgₕ!(a6, x -> (sin(x), cos(x), x^2))
        @test parent(a6(1)) ≈ parent(avgₕ(W5, x -> sin(x)))
        @test parent(a6(2)) ≈ parent(avgₕ(W9, x -> cos(x)))
        @test parent(a6(3)) ≈ parent(avgₕ(W9, x -> x^2))

        # Masked, single vector-valued function, on the heterogeneous nesting.
        r7 = element(Wn)
        Rₕ!(r7, x -> (10.0, 20.0, 30.0); markers = (:boundary,))
        @test parent(r7(1)) == [10.0, 0.0, 0.0, 0.0, 10.0]
        @test parent(r7(2)) == [20.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 20.0]
        @test parent(r7(3)) == [30.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 30.0]

        a7 = element(Wn)
        avgₕ!(a7, x -> (10.0, 20.0, 30.0); markers = (:boundary,))
        @test a7(2).data[1] ≈ 20.0 && a7(2).data[end] ≈ 20.0
        @test all(iszero, a7(2).data[2:(end - 1)])

        un3 = element(Wn, 0.0)
        Rₕ!(un3, x -> (sin(x), cos(x), x^2))
        Dn3 = D₋ₓ(un3)
        @test parent(Dn3(1)) == parent(D₋ₓ(un3(1)))
        @test parent(Dn3(2)) == parent(D₋ₓ(un3(2)))
        @test parent(Dn3(3)) == parent(D₋ₓ(un3(3)))
        @test all(isfinite, parent(Dn3))

        # `Dcₓ` is a separate composite method from `D₋ₓ`'s (its own denominator and its
        # own `npoints >= 3` check), so it is checked here too rather than assuming one
        # family's fix covers the others.
        Cn3 = Dcₓ(un3)
        @test parent(Cn3(1)) == parent(Dcₓ(un3(1)))
        @test parent(Cn3(2)) == parent(Dcₓ(un3(2)))
        @test parent(Cn3(3)) == parent(Dcₓ(un3(3)))
        @test all(isfinite, parent(Cn3))

        # innerₕ sums leaf by leaf: 3 leaves of constant 1, 2, 3 against all-ones, over a
        # mesh whose cell measures sum to 1 per leaf, gives 1+2+3 = 6 exactly. Runs on the
        # heterogeneous `Wn`: innerₕ asks only that each pair of leaves share a mesh (#701).
        u_const = element(Wn)
        v_ones = element(Wn)
        Rₕ!(u_const, (_Const(1.0), _Const(2.0), _Const(3.0)))
        Rₕ!(v_ones, (_Const(1.0), _Const(1.0), _Const(1.0)))
        @test innerₕ(u_const, v_ones) ≈ 6.0

        # The leaf-count mismatch check has to compare leaf counts, not the space's own
        # structural type parameter -- two spaces can share that parameter (both are
        # `CompositeGridSpace{2}`) while nesting differently and so having different leaf
        # counts.
        Wflat2 = W5 × W9
        @test_throws DimensionMismatch innerₕ(element(Wn, 0.0), element(Wflat2, 0.0))
    end

    @testset "Vector vs component functions" begin
        Ωₕ = mesh(domain(interval(0.0, 1.0) × interval(0.0, 1.0)), (8, 8))
        W = gridspace(Ωₕ)
        for NC in (2, 3, 4)
            V = W^Val(NC)
            fvec = x -> ntuple(k -> sin(k * x[1]) + cos(k * x[2]), Val(NC))
            ftup = ntuple(k -> (x -> sin(k * x[1]) + cos(k * x[2])), Val(NC))

            a = element(V)
            b = element(V)
            Rₕ!(a, fvec)
            Rₕ!(b, ftup)
            @test parent(a) == parent(b)

            c = element(V)
            d = element(V)
            avgₕ!(c, fvec)
            avgₕ!(d, ftup)
            @test parent(c) == parent(d)

            # One function per leaf, no more and no fewer (#506): Base's tuple `map`
            # truncates, so a wrong length must throw rather than skip or drop a leaf.
            short, long = ftup[1:(NC - 1)], (ftup..., ftup[1])
            @test_throws DimensionMismatch Rₕ!(element(V), short)
            @test_throws DimensionMismatch Rₕ!(element(V), long)
            @test_throws DimensionMismatch avgₕ!(element(V), short)
            @test_throws DimensionMismatch avgₕ!(element(V), long)
            @test_throws DimensionMismatch Rₕ(V, short)
            @test_throws DimensionMismatch avgₕ(V, long)
            @test_throws DimensionMismatch Rₕ(V, short; markers = (:boundary,))

            # A single function returns one value per leaf (#1202): the scatter dropped
            # the extra values, so a wrong count throws before any sweep.
            fshort = x -> ntuple(k -> x[1] + k, Val(NC - 1))
            flong = x -> ntuple(k -> x[1] + k, Val(NC + 1))
            for g in (fshort, flong)
                @test_throws DimensionMismatch Rₕ!(element(V), g)
                @test_throws DimensionMismatch avgₕ!(element(V), g)
                @test_throws DimensionMismatch Rₕ!(element(V), g; markers = (:boundary,))
                @test_throws DimensionMismatch Rₕ(V, g)
                @test_throws DimensionMismatch avgₕ(V, g)
            end
        end
    end

    # The value count is read where the sweep itself evaluates `f` (#1202), so a right
    # count with `f` defined only there still works.
    @testset "Value count probe (#1202)" begin
        I = interval(0.0, 1.0)
        W = gridspace(mesh(domain(I), 9, false))
        # Undefined at the node x = 0, which no Gauss point reaches.
        g = x -> x == 0.0 ? throw(DomainError(x)) : (log(x), 1.0)
        @test parent(avgₕ!(element(W × W), g)) ==
              parent(avgₕ!(element(W × W), (x -> g(x)[1], x -> g(x)[2])))
        @test_throws DimensionMismatch avgₕ!(element(W × W), x -> (g(x)..., 1.0))

        # Defined on :mid only. A has no :mid point, B has one.
        Dm = domain(I, :mid => x -> abs(x - 0.5) < 1e-12)
        A = gridspace(mesh(Dm, 4, true))
        B = gridspace(mesh(Dm, 9, true))
        fm = x -> abs(x - 0.5) < 1e-12 ? (1.0, 2.0) : error("undefined off :mid")
        for V in (A × B, B × A)
            u = Rₕ!(element(V), fm; markers = (:mid,))
            @test count(!iszero, parent(u)) == 1 && sum(parent(u)) ∈ (1.0, 2.0)
            @test_throws DimensionMismatch Rₕ!(element(V), x -> (fm(x)..., 3.0); markers = (:mid,))
        end
        # Nothing selected, nothing evaluated: zeros, no count to check.
        @test iszero(parent(Rₕ!(element(A × A), fm; markers = (:mid,))))
        @test iszero(parent(Rₕ!(element(A × A), x -> (fm(x)..., 3.0); markers = (:mid,))))
    end

    @testset "One-tuple functions" begin
        Ωₕ = mesh(domain(interval(0.0, 1.0)), 8, true)
        W = gridspace(Ωₕ)
        f = _Const(2.0)

        u1 = element(W)
        u2 = element(W)
        Rₕ!(u1, f)
        Rₕ!(u2, (f,))
        @test parent(u1) == parent(u2)

        v1 = element(W)
        v2 = element(W)
        avgₕ!(v1, f)
        avgₕ!(v2, (f,))
        @test parent(v1) == parent(v2)
    end

    @testset "In-place return" begin
        Ωₕ = mesh(domain(interval(0.0, 1.0) × interval(0.0, 1.0)), (6, 6))
        W = gridspace(Ωₕ)
        V = W^Val(2)
        u = element(W)
        uv = element(V)
        f = _Const(1.0)
        ft = (_Const(1.0), _Const(2.0))
        fv = x -> (1.0, 2.0)

        @test Rₕ!(u, f) === u
        @test Rₕ!(uv, ft) === uv
        @test Rₕ!(uv, fv) === uv
        @test avgₕ!(u, f) === u
        @test avgₕ!(uv, ft) === uv
        @test avgₕ!(uv, fv) === uv

        # the allocating forms still hand back the element
        @test Rₕ(W, f) isa VectorElement
        @test avgₕ(W, f) isa VectorElement
    end
end

@testset "Rₕ & avgₕ interface" begin
    import Bramble: index_in_marker

    Ω = domain(interval(0.0, 1.0), :left => :left, :right => :right)
    Ωₕ = mesh(Ω, 6, true)
    W = gridspace(Ωₕ)

    @testset "Marker restriction" begin
        # index_in_marker returns a BitVector mask over the linear indices, not a
        # list of indices; iterating it would feed `true`/`false` to the kernel.
        @test index_in_marker(Ωₕ, :left) == Bool[1, 0, 0, 0, 0, 0]

        u = element(W)
        Rₕ!(u, _Const(1.0); markers = (:left,))
        @test parent(u) == [1.0, 0, 0, 0, 0, 0]

        # several markers act as a union
        Rₕ!(u, _Const(1.0); markers = (:left, :right))
        @test parent(u) == [1.0, 0, 0, 0, 0, 1.0]

        # avgₕ takes the same keyword
        v = element(W)
        avgₕ!(v, _Const(1.0); markers = (:right,))
        @test parent(v)[1:5] == zeros(5)
        @test parent(v)[6] ≈ 1.0

        w = avgₕ(W, _Const(1.0); markers = (:left,))
        @test w[1] ≈ 1.0
        @test parent(w)[2:6] == zeros(5)
    end

    @testset "Argument types" begin
        seen = Ref{Any}(nothing)
        u1 = element(W)
        Rₕ!(u1, x -> (seen[] = x; 0.0))
        @test seen[] isa Float64          # documented: never an SVector

        Ω2 = mesh(domain(interval(0.0, 1.0) × interval(0.0, 1.0)), (4, 4))
        W2 = gridspace(Ω2)
        u2 = element(W2)
        seen2 = Ref{Any}(nothing)
        Rₕ!(u2, x -> (seen2[] = x; 0.0))
        @test seen2[] isa Tuple{Float64, Float64}

        seen3 = Ref{Any}(nothing)
        avgₕ!(u2, x -> (seen3[] = x; 0.0))
        @test seen3[] isa Tuple{Float64, Float64}
    end

    @testset "Keyword sets" begin
        kw(f) = Set(vcat([collect(Base.kwarg_decl(m)) for m in methods(f)]...))
        # markers is shared; quad_points belongs only to the quadrature-based operator
        @test :markers in kw(Rₕ) && :markers in kw(Rₕ!)
        @test :markers in kw(avgₕ) && :markers in kw(avgₕ!)
        @test :quad_points in kw(avgₕ) && :quad_points in kw(avgₕ!)
        @test !(:quad_points in kw(Rₕ)) && !(:quad_points in kw(Rₕ!))
    end
end

@testset "Threaded scatter" begin
    import Bramble: components

    # Dispatched on the backend's policy now (point 22), not gated by size -- a `Parallel()`
    # backend exercises the threaded scatter path at any grid size, deterministically,
    # rather than needing a grid large enough to cross a since-removed threshold.
    n = 8
    Ωₕ = mesh(
        domain(interval(0.0, 1.0) × interval(0.0, 1.0)),
        (n, n);
        backend = backend(policy = Parallel())
    )
    W = gridspace(Ωₕ)

    for NC in (2, 3)
        V = W^Val(NC)
        fvec = x -> ntuple(k -> sin(k * x[1]) + cos(k * x[2]), Val(NC))
        ftup = ntuple(k -> (x -> sin(k * x[1]) + cos(k * x[2])), Val(NC))

        # threaded scatter must agree with the per-component route exactly
        a = element(V)
        b = element(V)
        Rₕ!(a, fvec)
        Rₕ!(b, ftup)
        @test parent(a) == parent(b)

        c = element(V)
        d = element(V)
        avgₕ!(c, fvec)
        avgₕ!(d, ftup)
        @test parent(c) == parent(d)

        # every component was written; nothing left at the uninitialised value
        @test all(isfinite, parent(a))
        @test length(components(a)) == NC

        # A wrong value count throws the bare `DimensionMismatch`, not one a task wrapped
        # (#1202).
        flong = x -> ntuple(k -> x[1] + k, Val(NC + 1))
        @test_throws DimensionMismatch Rₕ!(element(V), flong)
        @test_throws DimensionMismatch avgₕ!(element(V), flong)
        @test_throws DimensionMismatch Rₕ!(element(V), flong; markers = (:boundary,))
    end
end

@testset "Quadrature fallback" begin
    import Bramble: _gauss_rule

    # An isbits float that QuadGK cannot build a rule for must fall back to the run-time
    # path at generation time, not break precompilation. Julia 1.14 no longer expands a
    # generator from `code_lowered`. The call is the evidence instead. A frame for
    # `_gauss_rule_runtime` alone proves little: a generator with no fallback that calls
    # the helper at expansion time leaves one too, under a `GeneratedFunctionStub` frame.
    # So the frame must sit inside `_gauss_rule`, with no generator frame on the stack.
    primitive type OddFloat <: AbstractFloat 64 end
    @test isbitstype(OddFloat)
    err, trace = try
        _gauss_rule(Val(3), OddFloat)
        nothing, Base.StackTraces.StackFrame[]
    catch e
        e, stacktrace(catch_backtrace())
    end
    @test err isa MethodError
    funcs = [frame.func for frame in trace]
    i = findfirst(==(:_gauss_rule_runtime), funcs)
    @test i !== nothing
    @test :_gauss_rule in funcs[something(i, 1):end]
    @test :GeneratedFunctionStub ∉ funcs
end

@testset "Tuple arithmetic" begin
    import Bramble: _find_vec_in_broadcast, _gauss_rule, VectorElement

    Ωₕ = mesh(domain(interval(0.0, 1.0)), 6, true)
    W = gridspace(Ωₕ)

    @testset "Tuple scaling" begin
        u = element(W, 3.0)
        v = (element(W, 2.0), element(W, 5.0))

        # uₕ * (v₁, v₂) multiplies componentwise
        z = u * v
        @test z isa NTuple{2, VectorElement}
        @test parent(z[1]) == fill(6.0, 6)
        @test parent(z[2]) == fill(15.0, 6)

        # a * (v₁, v₂) and the two reversed forms
        z2 = 2.0 * v
        @test parent(z2[1]) == fill(4.0, 6)
        @test parent(z2[2]) == fill(10.0, 6)
        @test parent((v * 2.0)[1]) == parent(z2[1])
        @test parent((v * u)[2]) == parent(z[2])

        # the originals are untouched
        @test parent(v[1]) == fill(2.0, 6)
        @test parent(u) == fill(3.0, 6)

        # the result takes the type of the product, not of the tuple. Both of these
        # allocated their output with `similar(vₕ[i])`, which copies the element's type and
        # drops the other operand's, so a wider scalar was truncated into a narrower vector
        # (and a Dual scalar threw outright, which is what revealed this). They delegate to
        # broadcasting now, where `similar(::Broadcasted, ElType)` promotes.
        Ω32 = mesh(domain(interval(0.0f0, 1.0f0)), 6, true)
        W32 = gridspace(Ω32)
        v32 = (element(W32, 2.0f0), element(W32, 5.0f0))
        @test eltype(parent(v32[1])) === Float32
        @test eltype(parent((2.0 * v32)[1])) === Float64        # Float64 scalar widens it
        @test eltype(parent((2.0f0 * v32)[1])) === Float32       # Float32 leaves it alone
        @test parent((2.0 * v32)[2]) ≈ fill(10.0, 6)

        # and the space comes from the tuple's elements, as it did before
        @test all(space((u * v)[i]) === space(v[i]) for i in 1:2)
        @test all(space((2.0 * v)[i]) === space(v[i]) for i in 1:2)
    end

    @testset "Inhomogeneous restriction" begin
        # `_scalar_value_type` read the element type of a tuple return with `eltype`, and
        # `eltype(Tuple{Float64, Int})` is `Real` (abstract), so the element was allocated as
        # a `Vector{Real}` of boxed pointers with no contiguity and no SIMD. An integer
        # literal among the components was enough to trigger it.
        #
        # It promotes the field types now, which is what the arithmetic would have given.
        Ω = mesh(domain(interval(0.0, 1.0)), 6, true)
        V = gridspace(Ω)^Val(2)

        @test eltype(parent(Rₕ(V, x -> (1.0, 2)))) === Float64
        @test eltype(parent(Rₕ(V, x -> (1.0, 2.0)))) === Float64
        @test eltype(parent(Rₕ(V, x -> (1, 2)))) === Float64      # promoted against the space
        @test parent(Rₕ(V, x -> (1.0, 2))) == parent(Rₕ(V, x -> (1.0, 2.0)))
    end

    @testset "Empty broadcast" begin
        @test _find_vec_in_broadcast(()) === nothing
        @test _find_vec_in_broadcast((1, 2.0, :a)) === nothing
        u = element(W)
        @test _find_vec_in_broadcast((1, u, 2)) === u
    end

    @testset "Composite marker restriction" begin
        Ω = domain(interval(0.0, 1.0), :left => :left, :right => :right)
        Ω2 = mesh(Ω, 6, true)
        W2 = gridspace(Ω2)
        V = W2^Val(2)

        uv = element(V)
        Rₕ!(uv, x -> (1.0, 2.0); markers = (:left,))
        c = components(uv)
        @test parent(c[1]) == [1.0, 0, 0, 0, 0, 0]
        @test parent(c[2]) == [2.0, 0, 0, 0, 0, 0]

        # a tuple of functions takes the per-component route with the same result
        wv = element(V)
        Rₕ!(wv, (_Const(1.0), _Const(2.0)); markers = (:left,))
        @test parent(wv) == parent(uv)
    end

    @testset "nD marker averaging" begin
        Ω2 = domain(interval(0.0, 1.0) × interval(0.0, 1.0), :bottom => :bottom)
        Ωh = mesh(Ω2, (5, 5), (true, true))
        Wh = gridspace(Ωh)

        u = element(Wh)
        avgₕ!(u, _Const(1.0); markers = (:bottom,))
        marked = index_in_marker(Ωh, :bottom)
        @test all(parent(u)[i] ≈ 1.0 for i in eachindex(parent(u)) if marked[i])
        @test all(parent(u)[i] == 0.0 for i in eachindex(parent(u)) if !marked[i])
        @test any(marked)
    end
end

@testset "Composite vector avgₕ" begin
    # A composite grid function can be averaged either from a tuple of functions, one per
    # component, or from a single function returning all components. The two must agree.
    #
    # In one dimension the second form raised a MethodError: a 1D mesh answers
    # `half_points` with a plain vector rather than a one-tuple of vectors, and the
    # composite kernel only had a method for the D-dimensional shape. The tuple form was
    # unaffected, because it dispatches to the scalar path once per component, which is
    # why nothing caught it.
    for (lbl, Ωₕ, fs, f_all) in (
        (
        "1D",
        mesh(domain(interval(0.0, 1.0)), 17, true),
        (sin, cos),
        x -> (sin(x), cos(x))
    ),
        (
        "2D",
        mesh(domain(interval(0.0, 1.0) × interval(0.0, 1.0)), (7, 8), (true, false)),
        (_sin_x1, x -> cos(x[2])),
        x -> (sin(x[1]), cos(x[2]))
    ),
    # The 3D case is built only where `WITH_3D_TESTS` holds (not under `unit`).
        (WITH_3D_TESTS ?
         ((
        "3D",
        mesh(
            domain(box((0.0, 0.0, 0.0), (1.0, 1.0, 1.0))),
            (5, 4, 6),
            (true, true, false)
        ),
        (_sin_x1, x -> cos(x[3])),
        x -> (sin(x[1]), cos(x[3]))
    ),) :
         ())...
    )
        @testset "$lbl" begin
            Vₕ = gridspace(Ωₕ, Val(2))

            from_tuple = element(Vₕ)
            avgₕ!(from_tuple, fs)
            from_single = element(Vₕ)
            avgₕ!(from_single, f_all)
            @test parent(from_single) ≈ parent(from_tuple)

            # and the out-of-place form agrees with both
            @test parent(avgₕ(Vₕ, f_all)) ≈ parent(from_tuple)
            @test parent(avgₕ(Vₕ, fs)) ≈ parent(from_tuple)

            # the quadrature order still reaches the composite path
            @test parent(avgₕ(Vₕ, f_all; quad_points = 3)) ≈ parent(from_tuple) rtol=1e-8
        end
    end
end

@testset "avgₕ! alternate calling conventions" begin
    # `avgₕ!`'s keyword form (`quad_points`/`markers`) is what every other test in this
    # file uses. Two other spellings exist underneath it and agree with it exactly: an
    # explicit positional `Val(nq)` for a composite space (bypassing the keyword default),
    # and a scalar element wrapped in a one-element tuple (the shape a one-component
    # composite space's own dispatch produces) combined with the keyword form.
    Ωₕ = mesh(domain(interval(0.0, 1.0) × interval(0.0, 1.0)), (5, 5), (true, true))
    Vₕ = gridspace(Ωₕ, Val(2))
    fs = (_sin_x1, x -> cos(x[2]))
    f_all = x -> (sin(x[1]), cos(x[2]))

    u_tuple = element(Vₕ)
    avgₕ!(u_tuple, fs, Val(3))
    @test parent(u_tuple) ≈ parent(avgₕ(Vₕ, fs; quad_points = 3))

    u_single = element(Vₕ)
    avgₕ!(u_single, f_all, Val(3))
    @test parent(u_single) ≈ parent(avgₕ(Vₕ, f_all; quad_points = 3))

    Wₕ = gridspace(mesh(domain(interval(0.0, 1.0)), 21, true))
    v_tuple = element(Wₕ)
    avgₕ!(v_tuple, (sin,); quad_points = 3)
    @test parent(v_tuple) ≈ parent(avgₕ(Wₕ, sin; quad_points = 3))
end

@testset "_cell_average, any-dimension dispatch" begin
    import Bramble: _cell_average, _gauss_rule
    nodes, wts = _gauss_rule(Val(3), Float64)

    # `_cell_average`'s generic-D method (one method now, scalar or composite by `f`'s own
    # return type rather than a `::Val{NC}`, gpena/Bramble.jl#102): specialised 1D/2D/3D
    # methods exist and take priority for any mesh this package actually builds, so these
    # are checked directly at D = 4 rather than through avgₕ!/a mesh. Correctness, not just
    # reachability: an affine function's cell average equals its value at the cell's
    # midpoint, which is a property of the quadrature rule, not of the specific dimension.
    x4 = ntuple(_ -> [0.0, 0.5, 1.0], Val(4))
    idx4 = CartesianIndex(1, 1, 1, 1)
    mid4 = ntuple(_ -> 0.25, Val(4))

    f_affine(pt) = 1.0 + sum(pt)
    s_scalar = _cell_average(f_affine, x4, idx4, nodes, wts)
    @test s_scalar ≈ f_affine(mid4)

    f_affine_vec(pt) = (1.0 + sum(pt), 2.0 * sum(pt))
    s_vec = _cell_average(f_affine_vec, x4, idx4, nodes, wts)
    @test all(s_vec .≈ f_affine_vec(mid4))
end

@testset "_cell_average narrow-f accumulator" begin
    import Bramble: _cell_average, _gauss_rule
    nodes, wts = _gauss_rule(Val(3), Float64)

    # The return type was concrete before gpena/Bramble.jl#523 too, so `@inferred` cannot
    # see the defect: the accumulator `s`, seeded from `f` alone, changed type at the first
    # `wts[q] .*` and inferred as a Union. The slot type is what this pins, on every method
    # that owns an accumulator (1D `Int`, generic D = 1 and D = 4, 2D, 3D), on a non-uniform
    # cell. The 1D `CartesianIndex{1}` method only forwards to the `Int` one and has no `s`
    # slot, so it is checked by value alone.
    xs = [0.0, 0.1, 0.35, 1.0]
    cases = ((xs, 2, 0.225),
        ((xs,), CartesianIndex(2), 0.225),
        (ntuple(_ -> xs, Val(2)), CartesianIndex(2, 3), 0.9),
        (ntuple(_ -> xs, Val(3)), CartesianIndex(2, 3, 1), 0.95),
        (ntuple(_ -> xs, Val(4)), CartesianIndex(2, 3, 1, 2), 1.175))
    f_int(pt) = 1
    f_f32(pt) = Float32(sum(pt))
    for (x, idx, mid_sum) in cases, (f, want) in ((f_int, 1.0), (f_f32, mid_sum))

        ci = first(only(Base.code_typed(_cell_average,
            (typeof(f), typeof(x), typeof(idx), typeof(nodes), typeof(wts));
            optimize = false)))
        S = ci.slottypes[findfirst(==(:s), ci.slotnames)]
        @test S === Float64
        s = _cell_average(f, x, idx, nodes, wts)
        @test s isa Float64
        @test s ≈ want rtol = 1.0e-6
    end
    for (f, want) in ((f_int, 1.0), (f_f32, 0.225))
        s = _cell_average(f, xs, CartesianIndex(2), nodes, wts)
        @test s isa Float64
        @test s ≈ want rtol = 1.0e-6
    end
end

@testset "Quadrature reuse" begin
    # `avgₕ!` fetches the Gauss rule inside its kernel where `_gauss_rule` folds to a
    # compile-time constant, and hoists it out of the loop where it does not. Getting that
    # predicate wrong is silent: the answers stay correct and the cost moves from once per
    # call to once per grid point.
    #
    # `isbitstype(T)` is not the predicate. `Double64` is isbits, `_gauss_rule` takes its
    # folding branch for it, and building the rule costs thousands of bytes per call.
    #
    # BigFloat is used here because it cannot fold either, needs no extra dependency, and
    # makes the two costs easy to separate: the rule is a large constant and the
    # arithmetic is a much smaller per-point cost.
    rule_cost = (_gauss_rule(Val(6), BigFloat); @allocated _gauss_rule(Val(6), BigFloat))
    @test rule_cost > 10_000     # it really is expensive, so the test is not vacuous

    function avg_bytes(n)
        be = backend(
            vector_type = Vector{BigFloat},
            matrix_type = SparseArrays.SparseMatrixCSC{BigFloat, Int}
        )
        Ωₕ = mesh(domain(interval(BigFloat(0), BigFloat(1))), n, true; backend = be)
        uₕ = element(gridspace(Ωₕ))
        avgₕ!(uₕ, sin)
        return @allocated avgₕ!(uₕ, sin)
    end

    a64, a128 = avg_bytes(64), avg_bytes(128)
    marginal = (a128 - a64) / 64          # bytes per additional grid point

    # If the rule were rebuilt per point the marginal cost would be at least one rule
    # build; it is the BigFloat arithmetic instead, which is far cheaper.
    @test marginal < rule_cost / 10

    # and a folding type pays no per-point cost at all
    W64(n) = gridspace(mesh(domain(interval(0.0, 1.0)), n, true))
    b64(n) = (u = element(W64(n)); avgₕ!(u, sin); @allocated avgₕ!(u, sin))
    @test b64(64) == b64(1024)
end

@testset "Selective evaluation" begin
    # `Rₕ` and `avgₕ` learn the coefficient type by evaluating `f` once. That probe has to
    # land on a point the caller selected: `f` need not be defined anywhere else.
    #
    # Probing the first grid point regardless turned working calls into errors, and made
    # the out-of-place forms disagree with the in-place ones, which never probe.
    Ωₕ = mesh(domain(interval(0.0, 1.0), :right => :right), 11, true)
    Wₕ = gridspace(Ωₕ)
    Vₕ = gridspace(Ωₕ, Val(2))
    right_half(x) = sqrt(x - 0.5)          # a DomainError anywhere left of 0.5

    uₕ = Rₕ(Wₕ, right_half; markers = (:right,))
    ref = element(Wₕ)
    Rₕ!(ref, right_half; markers = (:right,))
    @test parent(uₕ) == parent(ref)

    @test parent(avgₕ(Wₕ, right_half; markers = (:right,))) isa AbstractVector

    # composite, both shapes of f
    @test parent(Rₕ(Vₕ, (right_half, right_half); markers = (:right,))) isa AbstractVector

    # and the unmarked path is unchanged
    @test parent(Rₕ(Wₕ, sin)) ≈ [sin(x) for x in points(Ωₕ)]
end

@testset "Composite avgₕ! restriction" begin
    # The marked branch used to hand `reshape(uₕ)` to `_masked_for!` unconditionally.
    # For a composite grid function that is an NTuple of matrices rather than one array,
    # and the scalar kernel was built where the composite one is needed, so the call
    # raised a MethodError. Both shapes of `f` are covered, and they must agree.
    Ωₕ = mesh(domain(interval(0.0, 1.0), :right => :right), 11, true)
    Vₕ = gridspace(Ωₕ, Val(2))

    from_tuple = element(Vₕ)
    avgₕ!(from_tuple, (sin, cos); markers = (:right,))
    from_single = element(Vₕ)
    avgₕ!(from_single, x -> (sin(x), cos(x)); markers = (:right,))
    @test parent(from_single) ≈ parent(from_tuple)
    @test parent(avgₕ(Vₕ, x -> (sin(x), cos(x)); markers = (:right,))) ≈ parent(from_tuple)

    # the mask is respected: marked entries written, the rest left at zero
    mask = index_in_marker(Ωₕ, :right)
    for k in 1:2
        vals = parent(components(from_tuple)[k])
        @test any(vals[i] != 0 for i in eachindex(vals) if mask[i])
        @test all(vals[i] == 0 for i in eachindex(vals) if !mask[i])
    end

    # 2D as well, where reshape really is multidimensional
    Ω2 = mesh(
        domain(interval(0.0, 1.0) × interval(0.0, 1.0), :bottom => :bottom),
        (5, 5),
        (true, true)
    )
    V2 = gridspace(Ω2, Val(2))
    c2 = element(V2)
    avgₕ!(c2, x -> (sin(x[1]), cos(x[2])); markers = (:bottom,))
    t2 = element(V2)
    avgₕ!(t2, (_sin_x1, x -> cos(x[2])); markers = (:bottom,))
    @test parent(c2) ≈ parent(t2)
end

# Polynomial reproduction of the cell average (gpena/Bramble.jl#120).
#
# `avgₕ` is a tensor-product Gauss-Legendre rule over each cell, so on a polynomial of
# degree at most `2 * quad_points - 1` per direction it is not an approximation: it is the
# exact cell average, on any partition whatsoever. The "Exact degree" testset above checks
# that on one mesh built from one random draw; this checks it on partitions drawn by
# Supposition, which is where a rule that silently used the cell's midpoint spacing instead
# of its own endpoints, or mismatched a weight to a node near the boundary half-cells, would
# show up.
WITH_SLOW_TESTS && @testset "Cell average reproduction (Supposition)" begin
    positive_h = Data.Floats{Float64}(;
        minimum = 0.01, maximum = 10.0, nans = false, infs = false
    )
    coefficient = Data.Floats{Float64}(;
        minimum = -5.0, maximum = 5.0, nans = false, infs = false
    )

    # A partition of [0, 1] from a vector of spacings: cumulative sum, rescaled. Same
    # construction as test/space/commutation.jl's, which is where this file's random
    # partitions have to match if a failure is to be comparable between them.
    # The exact mean of `c0 + c1 x + c2 x^2` over `[a, b]`, expanded about the midpoint `m`
    # with width `δ`: `c0 + c1 m + c2 (m^2 + δ^2 / 12)`. The antiderivative quotient cancels
    # on a thin cell near x = 1 (2.8e-11 off on a 1.4e-4 cell, #908); this form subtracts
    # nothing.
    function _exact_mean(c0, c1, c2, a, b)
        m, δ = (a + b) / 2, b - a
        return c0 + c1 * m + c2 * (m^2 + δ^2 / 12)
    end

    # Absolute floor alongside the relative tolerance: the drawn spacings get very small, so
    # a cell mean that is analytically zero lands at round-off and a purely relative
    # comparison would report a huge error on two values of order 1e-17.
    _agree(a, b) = isapprox(a, b; atol = 1e-11, rtol = 1e-11)

    @check function check_cell_average_is_exact_1d(
            h = Data.Vectors(positive_h; min_size = 3, max_size = 12),
            c0 = coefficient, c1 = coefficient, c2 = coefficient
    )
        pts = _nonuniform_points(h)
        n = length(pts)
        Ωₕ = mesh(domain(interval(0.0, 1.0)), n, false)
        set_points!(Ωₕ, pts)
        Wₕ = gridspace(Ωₕ)

        uₕ = avgₕ(Wₕ, x -> c0 + c1 * x + c2 * x^2)
        xh = half_points(Ωₕ)
        return all(
            _agree(parent(uₕ)[i], _exact_mean(c0, c1, c2, xh[i], xh[i + 1])) for i in 1:n
        )
    end

    # In 2D the integrand is a product of two one-dimensional polynomials, so its exact cell
    # mean is the product of the two one-dimensional means -- no two-dimensional quadrature
    # is needed on the test side to state what the answer must be.
    function _cell_average_is_exact_2d(hx, hy, c0, c1, c2, d0, d1)
        px, py = _nonuniform_points(hx), _nonuniform_points(hy)
        nx, ny = length(px), length(py)

        Ωₕ = mesh(
            domain(interval(0.0, 1.0) × interval(0.0, 1.0)), (nx, ny), (false, false)
        )
        set_points!(Ωₕ(1), px)
        set_points!(Ωₕ(2), py)
        Wₕ = gridspace(Ωₕ)

        f(x) = (c0 + c1 * x[1] + c2 * x[1]^2) * (d0 + d1 * x[2])
        uₕ = reshape(parent(avgₕ(Wₕ, f)), nx, ny)

        xh, yh = half_points(Ωₕ)
        for j in 1:ny, i in 1:nx
            expected = _exact_mean(c0, c1, c2, xh[i], xh[i + 1]) *
                       _exact_mean(d0, d1, 0.0, yh[j], yh[j + 1])
            _agree(uₕ[i, j], expected) || return false
        end
        return true
    end

    @check function check_cell_average_is_exact_2d(
            hx = Data.Vectors(positive_h; min_size = 3, max_size = 7),
            hy = Data.Vectors(positive_h; min_size = 3, max_size = 7),
            c0 = coefficient, c1 = coefficient, c2 = coefficient, d0 = coefficient,
            d1 = coefficient
    )
        return _cell_average_is_exact_2d(hx, hy, c0, c1, c2, d0, d1)
    end

    # The nightly counterexample of #908: corner cell (4, 8) is 1.4e-4 tall at y = 1, where
    # the antiderivative oracle cancelled to 2.8e-11 relative.
    @testset "Thin corner cell (#908)" begin
        hy = [0.44559120733122437, 9.877736172483251, 10.0, 5.470466347439395,
            4.544135568879552, 5.116704373241084, 0.01]
        @test _cell_average_is_exact_2d(
            [0.01, 0.01, 0.01], hy, 0.0, 0.0, 3.4190381180793334, -4.460815970192901,
            4.297859954940247
        )
    end

    # Non-vacuous: one quadrature point is the midpoint rule, exact for degree 1 and not for
    # degree 2, so the property above is a statement about the rule and not about any
    # arithmetic that happens to agree.
    @testset "Non-vacuous" begin
        Random.seed!(20260913)
        Ωₕ = mesh(domain(interval(0.0, 1.0)), 12, false)
        Wₕ = gridspace(Ωₕ)
        xh = half_points(Ωₕ)

        midpoint = avgₕ(Wₕ, x -> x^2; quad_points = 1)
        exact = [_exact_mean(0.0, 0.0, 1.0, xh[i], xh[i + 1]) for i in 1:npoints(Ωₕ)]
        @test !all(_agree(parent(midpoint)[i], exact[i]) for i in 1:npoints(Ωₕ))

        two_point = avgₕ(Wₕ, x -> x^2; quad_points = 2)
        @test all(_agree(parent(two_point)[i], exact[i]) for i in 1:npoints(Ωₕ))
    end
end

@testset "One-argument show (#700)" begin
    uₕ = Rₕ(gridspace(mesh(domain(interval(0.0, 1.0)), 5, false)), identity)
    printed = mktemp() do path, io
        redirect_stdout(io) do
            show(uₕ)
        end
        flush(io)
        close(io)
        return read(path, String)
    end
    @test printed == sprint(show, uₕ)
    @test startswith(printed, "VectorElement{1D")
    @test !occursin("0.25", printed)
end

end # module SpaceVectorElementsTests
