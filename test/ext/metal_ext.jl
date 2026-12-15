module ExtMetalExtTests

using Test
using Bramble
using Bramble: execution_policy, KroneckerLinearOperator, normal_vector
using Metal
# BrambleMetalExt's trigger is now the pair `["Metal", "GPUArrays"]`,
# not `Metal` alone -- both must be `using`'d here for the extension to load at all.
using GPUArrays
using WriteVTK
using SparseArrays
using Kronecker: Kronecker  # loads BrambleKroneckerExt, which owns `fdm_solve`
using LinearAlgebra: I, mul!
using Bramble: Backend, vector, matrix, _backend_eye, _backend_zeros, metal_sparse_csr,
               metal_sparse_csc, host_points, host_weights, half_spacings, CpuSerial,
               CpuThreaded, GpuKernel, half_points, index_in_marker, is_uniform,
               locate_cell, set_points!, spacings, host_spacings, weights, change_points!
using ..TestUtils: _run_gpu_tests

# BrambleMetalExt's backend allocation primitives
# (`vector`/`matrix`/`_backend_eye`/`_backend_zeros`/`metal_backend`). Meshes and
# gridspaces on a Metal-backed vector are built further below, in the
# device-quirk testsets: `mesh` construction no longer fills point coordinates with a
# scalar CPU loop (which GPUArrays refuses on a device array, "Scalar indexing is
# disallowed"). A uniform device mesh fills its four arrays in one `KernelAbstractions`
# launch, and a non-uniform one generates its coordinates on the
# host and transfers them in a single `copyto!`. What is still not
# exercised anywhere here is a full PDE assembly pipeline on a GPU-resident mesh; that
# remains a separate gap, outside the extension's own scope.
#
# `Metal.functional() && _run_gpu_tests()` gates every testset here that touches an actual
# device array. Precompiling and loading `Metal` succeeds on any platform (it degrades
# gracefully rather than erroring, the same convention CUDA.jl uses), but only a real Apple
# Silicon Mac has a working device, so a host without one skips those rather than fails.
# `_run_gpu_tests()` is the second half of that gate, not a restatement of it: GitHub's
# hosted macOS runners *are* real Apple Silicon hardware, so `Metal.functional()` alone is
# not enough to keep device kernels from actually executing, unattended, in CI (see its
# definition in TestUtils.jl). The "rejects a CPU policy over device storage" testset below
# is the one exception to both halves: it checks a construction-time `ArgumentError`
# derived from type information alone, so it runs whenever Metal is loaded, regardless.

@testset "BrambleMetalExt" begin
    # A device VT (MtlVector) under a host CpuPolicy is rejected at construction
    #: `_metal_backend` only builds `Backend{MtlVector{T},
    # MtlMatrix{T}, typeof(policy)}()`, a type-level construction that never allocates a
    # device array, so the rejection fires from `MtlVector`/`policy` type information alone.
    # That means it needs `using Metal` to be loaded (for the `MtlVector` type and the
    # `_metal_backend` method to exist) but not a functional device, so it runs outside the
    # `Metal.functional()` gate below and is exercised on any host with Metal loaded.
    @testset "metal_backend: CPU policy refused" begin
        for cpu_policy in (CpuSerial(), CpuThreaded())
            err = try
                metal_backend(; policy = cpu_policy)
                nothing
            catch e
                e
            end
            @test err isa ArgumentError
            msg = sprint(showerror, err)
            @test occursin("MtlVector", msg)
            @test occursin(string(typeof(cpu_policy)), msg)
        end
    end

    if !Metal.functional() || !_run_gpu_tests()
        @test_skip "Metal backend not exercised: Metal.functional() is false, or GPU tests are skipped in CI"
    else
        @testset "metal_backend element types" begin
            @test metal_backend() isa Backend
            # a GPU is massively parallel and cannot execute serially, so the default says
            # so; it used to be Serial()
            @test execution_policy(metal_backend()) === GpuKernel()
            @test execution_policy(metal_backend(Float16)) === GpuKernel()
            @test metal_backend(Float32) isa Backend
            @test metal_backend(Float16) isa Backend
            # Float64 is unsupported on Apple Silicon GPUs. With Metal loaded the extension
            # rejects the type by name, rather than falling through to the "requires
            # Metal.jl" stub in main `src/`.
            @test_throws ArgumentError metal_backend(Float64)
            @test_throws ArgumentError metal_backend(Int)
            err = try
                metal_backend(Float64)
            catch e
                e
            end
            @test occursin("Float64", sprint(showerror, err))
        end

        @testset "vector/matrix allocation" begin
            b = metal_backend()
            v = vector(b, 6)
            @test v isa MtlVector{Float32}
            @test length(v) == 6

            M = matrix(b, 3, 4)
            @test M isa MtlMatrix{Float32}
            @test size(M) == (3, 4)

            b16 = metal_backend(Float16)
            v16 = vector(b16, 4)
            @test v16 isa MtlVector{Float16}
        end

        @testset "_backend_eye / _backend_zeros" begin
            n = 5
            E = _backend_eye(MtlMatrix{Float32}, n)
            @test E isa MtlMatrix{Float32}
            @test Array(E) == Matrix{Float32}(I, n, n)

            Z = _backend_zeros(MtlMatrix{Float32}, n)
            @test Z isa MtlMatrix{Float32}
            @test Array(Z) == zeros(Float32, n, n)

            # A concrete storage-carrying type is not `MtlMatrix{Float32}` itself;
            # `Type{…}` is invariant, so it needs the `<:` signature (#713).
            MT = typeof(Metal.zeros(Float32, 3, 3))
            @test MT !== MtlMatrix{Float32}
            Ec = _backend_eye(MT, n)
            @test Ec isa MtlMatrix{Float32}
            @test Array(Ec) == Matrix{Float32}(I, n, n)
            Zc = _backend_zeros(MT, n)
            @test Zc isa MtlMatrix{Float32}
            @test Array(Zc) == zeros(Float32, n, n)
            ext = Base.get_extension(Bramble, :BrambleMetalExt)
            @test which(_backend_eye, Tuple{Type{MT}, Int}).module === ext
            @test which(_backend_zeros, Tuple{Type{MT}, Int}).module === ext

            # The requested storage mode is kept, Shared as well as Private.
            @test Ec isa MT
            @test Zc isa MT
            S = MtlMatrix{Float32, Metal.SharedStorage}
            Es = _backend_eye(S, n)
            @test Es isa S
            @test Array(Es) == Matrix{Float32}(I, n, n)
            Zs = _backend_zeros(S, n)
            @test Zs isa S
            @test Array(Zs) == zeros(Float32, n, n)
        end

        @testset "Round-trips through Array" begin
            b = metal_backend()
            data = Float32[1.0, 2.0, 3.0]
            v = vector(b, 3)
            copyto!(v, data)
            @test Array(v) == data
        end
    end
end

# ---------------------------------------------------------------------------
# Sparse CSR/CSC: construction, conversion, and SpMV/SpMM accuracy
# ---------------------------------------------------------------------------
#
# Gated on `Metal.functional()` like the testset above, but the skip path here `@warn`s
# instead of only `@test_skip`ing: a silent skip hides a failure, so a host
# without a functional device is loud about what it did not check.
if !Metal.functional() || !_run_gpu_tests()
    @warn "Skipping Metal sparse CSR/CSC tests: Metal.functional() is false, or GPU tests are skipped in CI"
    @test_skip "Metal sparse CSR/CSC tests not exercised: Metal.functional() is false, or GPU tests are skipped in CI"
else
    # `metal_sparse_csr` and `metal_sparse_csc` round-trip without densifying.
    @testset "metal_sparse_csr/csc round-trips" begin
        A = sprand(Float32, 100, 60, 0.05)
        @test nnz(A) > 0

        Gr = metal_sparse_csr(A)
        @test nnz(Gr) == nnz(A)
        @test SparseMatrixCSC(Gr) == A

        Gc = metal_sparse_csc(A)
        @test nnz(Gc) == nnz(A)
        @test SparseMatrixCSC(Gc) == A
    end

    # `mul!(y, A::CSR, x, α, β)` against the CPU `SparseMatrixCSC * Vector`.
    @testset "CSR SpMV matches CPU" begin
        m, n = 50, 90 # non-square
        A = sprand(Float32, m, n, 0.05)
        x = rand(Float32, n)
        G = metal_sparse_csr(A)

        # β = 0: an uninitialised destination is never read, only overwritten.
        y = MtlArray{Float32}(undef, m)
        mul!(y, G, mtl(x), 1.0f0, 0.0f0)
        @test isapprox(Array(y), A * x; atol = 1.0f-5)

        # β != 0 against a non-zero destination: `iszero(β)` is special-cased, so a test
        # that only ever passes β = 0 would not catch a destination wrongly left untouched
        # or wrongly zeroed.
        y0 = rand(Float32, m)
        α, β = 2.0f0, 3.0f0
        y = mtl(copy(y0))
        mul!(y, G, mtl(x), α, β)
        @test isapprox(Array(y), α .* (A * x) .+ β .* y0; atol = 1.0f-5)
    end

    # `mul!(C, A::CSR, B, α, β)`.
    @testset "CSR SpMM, dense right-hand sides" begin
        m, n, k = 50, 90, 4 # non-square A
        A = sprand(Float32, m, n, 0.05)
        B = rand(Float32, n, k)
        G = metal_sparse_csr(A)

        C = MtlArray{Float32}(undef, m, k)
        mul!(C, G, mtl(B), 1.0f0, 0.0f0)
        @test isapprox(Array(C), A * B; atol = 1.0f-5)

        # β != 0 against a non-zero destination -- same reason as the SpMV case above.
        C0 = rand(Float32, m, k)
        α, β = 2.0f0, 3.0f0
        C = mtl(copy(C0))
        mul!(C, G, mtl(B), α, β)
        @test isapprox(Array(C), α .* (A * B) .+ β .* C0; atol = 1.0f-5)
    end

    @testset "Float16 SpMV" begin
        A = sprand(Float16, 20, 20, 0.1)
        x = rand(Float16, 20)
        G = metal_sparse_csr(A)
        y = MtlArray{Float16}(undef, 20)
        mul!(y, G, mtl(x), Float16(1.0), Float16(0.0))
        @test isapprox(Array(y), A * x; atol = Float16(1.0e-2))
    end

    # CSC `mul!` raises an `ArgumentError` naming the conversion to CSR.
    @testset "CSC mul!: error names CSR" begin
        m, n = 20, 20
        A = sprand(Float32, m, n, 0.1)
        Gc = metal_sparse_csc(A)

        # Split into vector and matrix `mul!` methods on purpose: a single `::AbstractVecOrMat` signature ties with LinearAlgebra's own
        # generic `mul!` and raises `MethodError: ... is ambiguous` instead of this
        # `ArgumentError` -- so assert the error type and message, not merely that
        # something throws.
        err = try
            mul!(MtlArray{Float32}(undef, m), Gc, mtl(rand(Float32, n)), 1.0f0, 0.0f0)
            nothing
        catch e
            e
        end
        @test err isa ArgumentError
        @test occursin("CSR", sprint(showerror, err))

        err = try
            mul!(MtlArray{Float32}(undef, m, 3), Gc, mtl(rand(Float32, n, 3)), 1.0f0, 0.0f0)
            nothing
        catch e
            e
        end
        @test err isa ArgumentError
        @test occursin("CSR", sprint(showerror, err))
    end

    # An `ArgumentError` is also expected on `Float64`. That guard
    # (`_check_metal_sparse_eltype` inside `mul!`, ext/BrambleMetalExt.jl) is real but
    # unreachable through the normal path: `metal_sparse_csr` on a `Float64` matrix already
    # throws inside Metal.jl's own `mtl()`, because `MtlVector{Float64}` cannot be
    # constructed at all in this Metal.jl version -- confirmed directly rather than
    # contrived. So this tests the behaviour a user actually gets: refusal at construction,
    # with a message naming both `Float64` and `Float32`, rather than reaching for a way to
    # exercise the deeper, currently-unreachable guard.
    @testset "Float64 refused before mul!" begin
        A64 = sprand(Float64, 10, 10, 0.3)
        err = try
            metal_sparse_csr(A64)
            nothing
        catch e
            e
        end
        @test !isnothing(err)
        msg = sprint(showerror, err)
        @test occursin("Float64", msg)
        @test occursin("Float32", msg)
    end
end

# ---------------------------------------------------------------------------
# Mesh and space quirks one testset per quirk. None of them
# uses `@allowscalar` -- every device value below reaches the host through a bulk
# transfer (`Array`, `host_points`, `host_weights`, ...) or a closed-form/host-side
# computation, exactly the paths S1-S7 added, never a per-point scalar read of a device
# array. Gated on `Metal.functional()` with a loud `@warn` skip, like the sparse
# CSR/CSC block above.
# ---------------------------------------------------------------------------
if !Metal.functional() || !_run_gpu_tests()
    @warn "Skipping mesh/space device-quirk tests: Metal.functional() is false, or GPU tests are skipped in CI"
    @test_skip "mesh/space device-quirk tests not exercised: Metal.functional() is false, or GPU tests are skipped in CI"
else
    # `is_uniform` and `show` on a device mesh.
    @testset "device mesh: is_uniform, show (#307)" begin
        b = metal_backend()

        # Uniform Float32 device mesh: the tolerance regression. The old absolute
        # tol = 1e-10 was unreachable for Float32 (eps 1.19e-7), so a uniform Float32
        # device mesh used to answer false here.
        Ω_u = mesh(domain(interval(0.0f0, 1.0f0)), 10, true; backend = b)
        @test is_uniform(Ω_u)
        @test isapprox(host_spacings(Ω_u)[2], 1.0f0 / 9; rtol = 1.0f-5)

        # A genuinely non-uniform Float32 device mesh must still answer false -- the
        # widened tolerance must not swallow real non-uniformity.
        Ω_nu = mesh(domain(interval(0.0f0, 1.0f0)), 10, false; backend = b)
        @test !is_uniform(Ω_nu)

        # Small-domain spans: 1e-3, 1e-5 and 1e-6 all answered wrongly at some point
        # during development (the span-scaled eps term against the absolute 1e-10 floor).
        for span in (1.0f-3, 1.0f-5, 1.0f-6)
            Ω_span_u = mesh(domain(interval(0.0f0, span)), 10, true; backend = b)
            @test is_uniform(Ω_span_u)

            Ω_span_nu = mesh(domain(interval(0.0f0, span)), 10, false; backend = b)
            @test !is_uniform(Ω_span_nu)
        end

        s = sprint(show, MIME"text/plain"(), Ω_u)
        @test !isempty(s)
        @test occursin("Mesh1D", s)
    end

    # `host_points` and `locate_cell` on a device mesh.
    @testset "device mesh: locate_cell (#308)" begin
        b = metal_backend()

        # host_points is the identical object on a host mesh (===), and a genuine
        # Vector (a bulk-transferred copy, not a zero-copy alias) on a device mesh.
        Ω_host = mesh(domain(interval(0.0f0, 1.0f0)), 12, true)
        @test host_points(Ω_host) === points(Ω_host)

        Ω_dev = mesh(domain(interval(0.0f0, 1.0f0)), 12, true; backend = b)
        hp = host_points(Ω_dev)
        @test hp isa Vector
        @test length(hp) == 12

        # locate_cell must agree with searchsortedlast on the host points at every cell
        # midpoint, every grid node -- the case that was wrong: the closed-form branch
        # floored 2.9999999999999996 to the cell on the left -- one ULP either side of
        # every node, and outside both ends.
        for unif in (true, false), n in (5, 12, 33)

            Ω = mesh(domain(interval(0.0f0, 1.0f0)), n, unif; backend = b)
            pts = host_points(Ω)
            expected(x) = clamp(searchsortedlast(pts, x), 1, n - 1)

            for i in 1:(n - 1)
                mid = (pts[i] + pts[i + 1]) / 2
                @test locate_cell(Ω, mid) == expected(mid)
            end

            for i in 1:n
                x = pts[i]
                @test locate_cell(Ω, x) == expected(x)
                @test locate_cell(Ω, prevfloat(x)) == expected(prevfloat(x))
                @test locate_cell(Ω, nextfloat(x)) == expected(nextfloat(x))
            end

            @test locate_cell(Ω, pts[1] - 1.0f0) == 1
            @test locate_cell(Ω, pts[end] + 1.0f0) == n - 1
        end

        # a uniform device mesh moved off its domain's set by change_points! must search
        # its own points, not the set's closed form (gpena/Bramble.jl#495)
        let n = 11, Ω = mesh(domain(interval(0.0f0, 1.0f0)), n; backend = b)
            change_points!(Ω, Metal.MtlVector(collect(range(1.0f0, 2.0f0; length = n))))
            @test is_uniform(Ω)
            pts = host_points(Ω)
            expected(x) = clamp(searchsortedlast(pts, x), 1, n - 1)
            for i in 1:(n - 1)
                mid = (pts[i] + pts[i + 1]) / 2
                @test locate_cell(Ω, mid) == expected(mid)
            end
            for x in pts
                @test locate_cell(Ω, x) == expected(x)
                @test locate_cell(Ω, prevfloat(x)) == expected(prevfloat(x))
                @test locate_cell(Ω, nextfloat(x)) == expected(nextfloat(x))
            end
        end
    end

    # A non-uniform device mesh built on the host and copied over.
    @testset "host-built device mesh (#304)" begin
        b = metal_backend()

        Ω = mesh(domain(interval(0.0f0, 1.0f0)), 16, false; backend = b)
        p = Array(points(Ω))
        @test issorted(p)
        @test p[1] == 0.0f0
        @test p[end] == 1.0f0
        @test !is_uniform(Ω)

        # Independent control: device spacings/half_points/half_spacings match a host
        # mesh given the identical coordinates via set_points!.
        n = 24
        Ω_dev = mesh(domain(interval(0.0f0, 1.0f0)), n, false; backend = b)
        coords = Array(points(Ω_dev))

        Ω_host = mesh(domain(interval(0.0f0, 1.0f0)), n, true)
        set_points!(Ω_host, coords)

        @test Array(spacings(Ω_dev)) ≈ spacings(Ω_host)
        @test Array(half_points(Ω_dev)) ≈ half_points(Ω_host)
        @test Array(half_spacings(Ω_dev)) ≈ half_spacings(Ω_host)

        # 2D, mixed uniformity.
        Ω2 = mesh(
            domain(interval(0.0f0, 1.0f0) × interval(0.0f0, 1.0f0)),
            (12, 12), (true, false); backend = b
        )
        p1 = Array(points(Ω2(1)))
        p2 = Array(points(Ω2(2)))
        @test issorted(p1) && issorted(p2)
        @test is_uniform(Ω2(1))
        @test !is_uniform(Ω2(2))
    end

    # A mesh with one point (#1044): the metrics are built by the device kernels and compared
    # bitwise with the host's, at build time and after `set_points!` to one point.
    @testset "one-point device mesh matches host" begin
        metrics(Ω) = map(f -> Array(f(Ω)), (points, half_points, spacings, half_spacings))
        for (lo, hi, n) in ((0.5f0, 0.5f0, 1), (0.5f0, 0.5f0, 7), (0.0f0, 1.0f0, 1)), unif in (true, false)

            Ω_host = mesh(domain(interval(lo, hi)), n, unif; backend = backend(Float32))
            Ω_dev = mesh(domain(interval(lo, hi)), n, unif; backend = metal_backend())
            @test npoints(Ω_host) == 1
            @test npoints(Ω_dev) == 1
            mh, md = metrics(Ω_host), metrics(Ω_dev)
            for k in 1:4
                @test md[k] == mh[k]
            end

            # A device vector on the device mesh, a host vector on the host one.
            set_points!(Ω_host, Float32[0.25f0])
            set_points!(Ω_dev, MtlVector(Float32[0.25f0]))
            mh, md = metrics(Ω_host), metrics(Ω_dev)
            @test mh[1] == Float32[0.25f0]
            for k in 1:4
                @test md[k] == mh[k]
            end
        end
    end

    # Condition markers on device meshes match the host.
    @testset "device mesh markers (#309)" begin
        b = metal_backend()

        # 1D: a selective, an empty and a total predicate give index sets IDENTICAL to
        # the host's, not merely both non-empty.
        d1 = domain(
            interval(0.0f0, 1.0f0),
            :selective => (p -> p[1] < 0.3f0),
            :empty => (p -> p[1] < 0.0f0),
            :total => (p -> true)
        )
        Ω1_dev = mesh(d1, 11, true; backend = b)
        Ω1_host = mesh(d1, 11, true)
        for label in (:selective, :empty, :total)
            @test index_in_marker(Ω1_dev, label) == index_in_marker(Ω1_host, label)
        end
        @test count(index_in_marker(Ω1_dev, :selective)) > 0
        @test count(index_in_marker(Ω1_dev, :empty)) == 0
        @test count(index_in_marker(Ω1_dev, :total)) == 11

        # 2D
        d2 = domain(
            interval(0.0f0, 1.0f0) × interval(0.0f0, 1.0f0),
            :selective => (p -> p[1] < 0.3f0 && p[2] < 0.3f0),
            :empty => (p -> p[1] < 0.0f0),
            :total => (p -> true)
        )
        Ω2_dev = mesh(d2, (9, 9), (true, true); backend = b)
        Ω2_host = mesh(d2, (9, 9), (true, true))
        for label in (:selective, :empty, :total)
            @test index_in_marker(Ω2_dev, label) == index_in_marker(Ω2_host, label)
        end

        # 3D
        d3 = domain(
            interval(0.0f0, 1.0f0) × interval(0.0f0, 1.0f0) × interval(0.0f0, 1.0f0),
            :selective => (p -> p[1] < 0.5f0 && p[2] < 0.5f0 && p[3] < 0.5f0),
            :empty => (p -> p[1] < 0.0f0),
            :total => (p -> true)
        )
        Ω3_dev = mesh(d3, (7, 7, 7), (true, true, true); backend = b)
        Ω3_host = mesh(d3, (7, 7, 7), (true, true, true))
        for label in (:selective, :empty, :total)
            @test index_in_marker(Ω3_dev, label) == index_in_marker(Ω3_host, label)
        end
    end

    # `Array` and `host_weights` of `SeparableWeights` on a device space.
    @testset "device SeparableWeights (#310)" begin
        Ω = mesh(
            domain(interval(0.0f0, 1.0f0) × interval(0.0f0, 1.0f0)),
            (5, 5), (true, true); backend = metal_backend()
        )
        W = gridspace(Ω)
        w = weights(W, Bramble.Innerh())

        a = Array(w)
        @test length(a) == 25
        @test isapprox(sum(a), 1.0f0; rtol = 1.0f-4)

        hw = host_weights(w)
        @test hw isa Bramble.SeparableWeights
        @test Array(hw) ≈ a

        err = try
            w[CartesianIndex(1, 1)]
            nothing
        catch e
            e
        end
        @test !isnothing(err)
        @test occursin("host_weights", sprint(showerror, err))
    end

    # `inner_Γ` and `normal_vector` on a device space.
    @testset "device space: inner_Γ, normals (#311)" begin
        b = metal_backend()
        n = 16
        Ω_dev = mesh(
            domain(interval(0.0f0, 1.0f0) × interval(0.0f0, 1.0f0)), (n, n),
            (true, true); backend = b
        )
        Ω_host = mesh(
            domain(interval(0.0f0, 1.0f0) × interval(0.0f0, 1.0f0)), (n, n),
            (true, true)
        )
        W_dev = gridspace(Ω_dev)
        W_host = gridspace(Ω_host)

        # Non-constant: a constant integrand hides indexing errors.
        f(p) = 1.0f0 + p[1]^2 + 2.0f0 * p[2]

        u_dev = Rₕ(W_dev, f)
        u_host = Rₕ(W_host, f)

        for label in (:xmin, :ymax, :boundary)
            g_dev = inner_Γ(u_dev, u_dev, label)
            g_host = inner_Γ(u_host, u_host, label)
            @test isapprox(g_dev, g_host; rtol = 1.0f-4)
        end

        nu_dev = normal_vector(W_dev, :ymax)
        nu_host = normal_vector(W_host, :ymax)
        for d in 1:2
            @test Array(parent(nu_dev[d])) ≈ parent(nu_host[d])
        end

        # Outward and zero off the face: :ymax's normal is (0, 1) on the top row and
        # zero everywhere else.
        nx = Array(parent(nu_dev[1]))
        @test all(==(0.0f0), nx)

        ny = reshape(Array(parent(nu_dev[2])), n, n)
        @test all(==(0.0f0), ny[:, 1:(n - 1)])
        @test all(==(1.0f0), ny[:, n])

        # A 3D device space matches host on every face, and the fill builds only
        # O(facet) host data -- far below one full-volume host buffer.
        m3 = 64
        S3 = domain(interval(0.0f0, 1.0f0) × interval(0.0f0, 1.0f0) × interval(0.0f0, 1.0f0))
        W3_dev = gridspace(mesh(S3, (m3, m3, m3), (true, false, true); backend = b))
        W3_host = gridspace(mesh(S3, (m3, m3, m3), (true, false, true)))
        for label in (:xmin, :xmax, :ymin, :ymax, :zmin, :zmax, :back, :top)
            nd = normal_vector(W3_dev, label)
            nh = normal_vector(W3_host, label)
            @test parent(nd[1]) isa Metal.MtlArray
            @test all(Array(parent(nd[d])) == parent(nh[d]) for d in 1:3)
        end
        normal_vector(W3_dev, :ymax)
        @test (@allocated normal_vector(W3_dev, :ymax)) < m3^3 * sizeof(Float32) ÷ 4
    end

    # Interpolation between device spaces matches the host.
    @testset "device-space interpolation (#312)" begin
        b = metal_backend()

        # Non-linear: a constant or linear source would not exercise the corner
        # weights the way a genuinely curved function does.
        f(x) = x^2 - 2.0f0 * x + 1.0f0

        # Device-to-device, refinement (5 -> 9) and coarsening (9 -> 5).
        for (n_src, n_dst) in ((5, 9), (9, 5))
            Ω_src_dev = mesh(domain(interval(0.0f0, 1.0f0)), n_src, true; backend = b)
            Ω_dst_dev = mesh(domain(interval(0.0f0, 1.0f0)), n_dst, true; backend = b)
            W_src_dev = gridspace(Ω_src_dev)
            W_dst_dev = gridspace(Ω_dst_dev)

            Ω_src_host = mesh(domain(interval(0.0f0, 1.0f0)), n_src, true)
            Ω_dst_host = mesh(domain(interval(0.0f0, 1.0f0)), n_dst, true)
            W_src_host = gridspace(Ω_src_host)
            W_dst_host = gridspace(Ω_dst_host)

            u_src_dev = Rₕ(W_src_dev, f)
            u_src_host = Rₕ(W_src_host, f)

            u_dst_dev = element(W_dst_dev, 0.0f0)
            πₕ!(u_dst_dev, u_src_dev)
            u_dst_host = element(W_dst_host, 0.0f0)
            πₕ!(u_dst_host, u_src_host)

            @test Array(parent(u_dst_dev)) ≈ parent(u_dst_host)

            # host-to-device
            u_dst_h2d = element(W_dst_dev, 0.0f0)
            πₕ!(u_dst_h2d, u_src_host)
            @test Array(parent(u_dst_h2d)) ≈ parent(u_dst_host)

            # device-to-host
            u_dst_d2h = element(W_dst_host, 0.0f0)
            πₕ!(u_dst_d2h, u_src_dev)
            @test parent(u_dst_d2h) ≈ parent(u_dst_host)
        end

        # Non-uniform device source mesh: exercises locate_cell's search path, not the
        # closed-form uniform one.
        Ω_src_nu_dev = mesh(domain(interval(0.0f0, 1.0f0)), 11, false; backend = b)
        Ω_dst_dev = mesh(domain(interval(0.0f0, 1.0f0)), 15, true; backend = b)
        W_src_nu_dev = gridspace(Ω_src_nu_dev)
        W_dst_dev = gridspace(Ω_dst_dev)

        coords = Array(points(Ω_src_nu_dev))
        Ω_src_nu_host = mesh(domain(interval(0.0f0, 1.0f0)), 11, true)
        set_points!(Ω_src_nu_host, coords)
        W_src_nu_host = gridspace(Ω_src_nu_host)
        Ω_dst_host = mesh(domain(interval(0.0f0, 1.0f0)), 15, true)
        W_dst_host = gridspace(Ω_dst_host)

        u_src_nu_dev = Rₕ(W_src_nu_dev, f)
        u_src_nu_host = Rₕ(W_src_nu_host, f)

        u_dst_dev = element(W_dst_dev, 0.0f0)
        πₕ!(u_dst_dev, u_src_nu_dev)
        u_dst_host = element(W_dst_host, 0.0f0)
        πₕ!(u_dst_host, u_src_nu_host)

        @test Array(parent(u_dst_dev)) ≈ parent(u_dst_host)

        # 2D
        f2(p) = p[1]^2 - 2.0f0 * p[1] * p[2] + p[2]^2

        Ω1_2d_dev = mesh(
            domain(interval(0.0f0, 1.0f0) × interval(0.0f0, 1.0f0)), (5, 5),
            (true, true); backend = b
        )
        Ω2_2d_dev = mesh(
            domain(interval(0.0f0, 1.0f0) × interval(0.0f0, 1.0f0)), (9, 9),
            (true, true); backend = b
        )
        W1_2d_dev = gridspace(Ω1_2d_dev)
        W2_2d_dev = gridspace(Ω2_2d_dev)

        Ω1_2d_host = mesh(domain(interval(0.0f0, 1.0f0) × interval(0.0f0, 1.0f0)), (5, 5), (true, true))
        Ω2_2d_host = mesh(domain(interval(0.0f0, 1.0f0) × interval(0.0f0, 1.0f0)), (9, 9), (true, true))
        W1_2d_host = gridspace(Ω1_2d_host)
        W2_2d_host = gridspace(Ω2_2d_host)

        u1_2d_dev = Rₕ(W1_2d_dev, f2)
        u2_2d_dev = element(W2_2d_dev, 0.0f0)
        πₕ!(u2_2d_dev, u1_2d_dev)

        u1_2d_host = Rₕ(W1_2d_host, f2)
        u2_2d_host = element(W2_2d_host, 0.0f0)
        πₕ!(u2_2d_host, u1_2d_host)

        @test Array(parent(u2_2d_dev)) ≈ parent(u2_2d_host)
    end

    # `KroneckerLinearOperator` `mul!` on the device matches the host.
    @testset "device Kronecker mul! (#323)" begin
        # Non-uniform meshes draw fresh random points on every `mesh` call, so the host
        # reference is built from the device space's own host mirror (`host_weights`),
        # not from a second, independently drawn host mesh.
        I = interval(0.0f0, 1.0f0)
        f = (u, v) -> 2 * innerₕ(u, v) + inner₊(∇ₕ(u), ∇ₕ(v))
        for (dom, dims) in ((I × I, (31, 17)), (I × I × I, (9, 8, 7)))
            # Seeded as in "fdm_solve (#323)" below, so both testsets build the same meshes
            # whatever the global RNG holds (seeds 1:100 scanned unseeded: no fails).
            Bramble._seed_mesh1d_rng!(1)
            Ωd = try
                mesh(domain(dom), dims, ntuple(_ -> false, length(dims)); backend = metal_backend())
            finally
                Bramble._unseed_mesh1d_rng!()
            end
            Wd = gridspace(Ωd)
            Wh = host_weights(Wd)
            Kd = kronecker_operator(form(Wd, Wd, f))
            Kh = kronecker_operator(form(Wh, Wh, f))
            n = size(Kd, 1)
            xh = rand(Float32, n)
            y0 = rand(Float32, n)
            x = MtlArray(xh)
            ref = Kh * xh

            y = similar(x)
            mul!(y, Kd, x)
            @test y isa MtlArray
            @test isapprox(Array(y), ref; rtol = 1.0f-5)

            y = MtlArray(y0)
            mul!(y, Kd, x, -1, 1)
            @test isapprox(Array(y), y0 - ref; rtol = 1.0f-5)

            y = MtlArray(y0)
            mul!(y, Kd, x, 2.0f0, 0.5f0)
            @test isapprox(Array(y), 2 .* ref .+ 0.5f0 .* y0; rtol = 1.0f-5)

            s = (similar(x), similar(x))
            y = similar(x)
            mul!(y, Kd, x; scratch = s)
            @test isapprox(Array(y), ref; rtol = 1.0f-5)

            # `β = 0` overwrites `y`: a NaN already there must not survive the fused kernel.
            y = MtlArray(fill(NaN32, n))
            mul!(y, Kd, x, 1.0f0, 0.0f0)
            @test isapprox(Array(y), ref; rtol = 1.0f-5)

            @test_throws ArgumentError Kd[1, 1]
        end
    end

    @testset "fdm_solve (#323)" begin
        # A device-backed form's solve returns a device vector. The reference is built on
        # the device mesh's own host mirror: a separately drawn non-uniform mesh differs.
        I = interval(0.0f0, 1.0f0)
        f = (u, v) -> 2 * innerₕ(u, v) + inner₊(∇ₕ(u), ∇ₕ(v))
        for (dom, dims) in ((I × I, (31, 17)), (I × I × I, (9, 8, 7)))
            # Seeded: about 1 random mesh in 10 trips the Float32 singularity test (seeds 1:30
            # scanned on both dims: only 3 fails), so an unseeded draw made this testset flaky.
            Bramble._seed_mesh1d_rng!(1)
            Ωd = try
                mesh(domain(dom), dims, ntuple(_ -> false, length(dims)); backend = metal_backend())
            finally
                Bramble._unseed_mesh1d_rng!()
            end
            Wd = gridspace(Ωd)
            Wh = gridspace(Bramble._host_mirror_mesh(mesh(Wd)))
            ad = form(Wd, Wd, f)
            ah = form(Wh, Wh, f)
            n = prod(dims)

            Fh = rand(Float32, n)
            xd = fdm_solve(ad, MtlArray(Fh))
            @test xd isa MtlArray
            @test isapprox(Array(xd), fdm_solve(ah, Fh); rtol = 1.0f-5)

            Fb = zeros(Float32, dims)
            Fb[map(m -> 2:(m - 1), dims)...] .= rand(Float32, map(m -> m - 2, dims))
            Fb = vec(Fb)
            xb = fdm_solve(ad, MtlArray(Fb); dirichlet = :boundary)
            @test xb isa MtlArray
            @test isapprox(Array(xb), fdm_solve(ah, Fb; dirichlet = :boundary); rtol = 1.0f-5)
        end
    end

    # `fill!` and broadcast scalar assignment on a device `VectorElement`.
    @testset "device element: fill!, .= (#336)" begin
        Ω = mesh(domain(interval(0.0f0, 1.0f0)), 17, true; backend = metal_backend())
        W = gridspace(Ω)

        u = element(W, 0.0f0)
        r = fill!(u, 3.0f0)
        @test r === u
        @test all(==(3.0f0), Array(parent(u)))

        v = element(W, 0.0f0)
        v .= 2.0f0
        @test all(==(2.0f0), Array(parent(v)))
    end

    @testset "device interpolate_at refused (#336)" begin
        Ω = mesh(domain(interval(0.0f0, 1.0f0)), 17, true; backend = metal_backend())
        W = gridspace(Ω)
        u = Rₕ(W, x -> 2.0f0 * x[1])

        err = try
            interpolate_at(u, 0.5f0)
            nothing
        catch e
            e
        end
        @test err isa ArgumentError
        msg = sprint(showerror, err)
        @test occursin("interpolate_at", msg)
        @test occursin("πₕ!", msg)
        @test occursin("Array(parent(u))", msg)

        # Host path is unaffected: same source, no device storage in the way.
        Wh = gridspace(mesh(domain(interval(0.0, 1.0)), 17, true))
        uh = Rₕ(Wh, x -> 2 * x[1])
        @test isapprox(interpolate_at(uh, 0.5), 1.0)
    end

    # `export_vtk` on a device mesh/field routes coordinates and data through
    # `host_points`/`Array` before WriteVTK ever sees them -- otherwise WriteVTK's
    # `unsafe_write` fails on a device pointer. 1D scalar, 2D scalar, and 2D
    # vector/composite, matching the issue's own repro.
    # It writes .vtr files from device meshes and fields.
    @testset "device export_vtk (#336)" begin
        b = metal_backend()
        d = mktempdir()

        Ω1 = mesh(domain(interval(0.0f0, 1.0f0)), 9, true; backend = b)
        export_vtk(joinpath(d, "a"), Ω1, "u" => Rₕ(gridspace(Ω1), x -> x[1]))
        @test isfile(joinpath(d, "a.vtr"))

        Ω2 = mesh(
            domain(interval(0.0f0, 1.0f0) × interval(0.0f0, 1.0f0)), (9, 9),
            (true, true); backend = b
        )
        export_vtk(
            joinpath(d, "b"), Ω2,
            "u" => Rₕ(gridspace(Ω2), x -> x[1] + x[2]),
            "v" => Rₕ(gridspace(Ω2, Val(2)), x -> (x[1], x[2]))
        )
        @test isfile(joinpath(d, "b.vtr"))

        # a plain device array as field data, the other documented field shape
        export_vtk(joinpath(d, "c"), Ω2, "u" => MtlArray(ones(Float32, 9, 9)))
        @test isfile(joinpath(d, "c.vtr"))
    end

    # `copyto!(dest::VectorElement, src::VectorElement)` had no method of its own, so
    # it fell to Base's generic `AbstractArray` `copyto!` -- scalar `getindex`/`setindex!`,
    # which `GPUArrays` refuses on device storage. Device-to-device must now round-trip
    # through the same `_broadcast_copyto!` seam as `dest .= src` instead.
    @testset "device element copyto! (#346)" begin
        Ω = mesh(domain(interval(0.0f0, 1.0f0)), 17, true; backend = metal_backend())
        W = gridspace(Ω)

        u = Rₕ(W, x -> x[1])
        v = element(W, 0.0f0)
        r = copyto!(v, u)
        @test r === v
        @test Array(parent(v)) == Array(parent(u))
    end

    # Only a launcher that takes a user function rewords its error as "could not compile
    # the supplied function": a boxed capture in `Rₕ!` still does, while a host `Vector`
    # input to the average launcher (no user function) surfaces as its own error. The
    # launcher reads its device off the device destination.
    @testset "launch error wording (#712)" begin
        Ω = mesh(domain(interval(0.0f0, 1.0f0)), 9, true; backend = metal_backend())
        W = gridspace(Ω)
        a = 1.0f0
        boxed = x -> a * x[1]
        a = 2.0f0  # reassigned after capture, so `boxed` holds a `Core.Box`
        @test_throws "Rₕ! could not compile the supplied function" Rₕ(W, boxed)
        @test_throws ErrorException Rₕ(W, boxed)

        err = try
            Bramble._launch_average_engine!(
                MtlVector(zeros(Float32, 9)), ones(Float32, 9), (9,), Bramble.Forward(), Val(1))
            nothing
        catch e
            e
        end
        # Upstream's own error, whichever stack: `GPUCompiler.KernelError` (Metal 1.10,
        # GPUCompiler is no test dependency) or Metal's `ArgumentError` naming the CPU array
        # (Metal 1.12, raised while converting the launch arguments).
        @test nameof(typeof(err)) in (:KernelError, :ArgumentError)
        err isa ArgumentError && @test occursin("cannot use a CPU array", err.msg)
        @test !occursin("could not compile the supplied function", sprint(showerror, err))

        # A host destination on the Metal space is refused by name (#1070), not with a
        # MethodError from a host engine that has no `GpuKernel` method.
        host_dest = Bramble.VectorElement(zeros(Float32, 9), W)
        @test_throws ArgumentError Bramble.D₋ₓ!(host_dest, Rₕ(W, x -> x[1]))
        @test_throws "host-backed destination on a device-backed space" Bramble.Mₓ!(host_dest, Rₕ(W, x -> x[1]))
        # The vector-calculus forks refuse it too: divₕ!, curlₕ! and Δₕ!.
        @test_throws "host-backed destination on a device-backed space" Bramble.Δₕ!(host_dest, Rₕ(W, x -> x[1]))
        Ω2 = mesh(domain(interval(0.0f0, 1.0f0) × interval(0.0f0, 1.0f0)), (5, 4), (true, false);
            backend = metal_backend())
        W2 = gridspace(Ω2)
        v2 = (Rₕ(W2, x -> x[1]), Rₕ(W2, x -> x[2]))
        host_dest2 = Bramble.VectorElement(zeros(Float32, 20), W2)
        @test_throws "host-backed destination on a device-backed space" Bramble.divₕ!(host_dest2, v2)
        @test_throws "host-backed destination on a device-backed space" Bramble.curlₕ!(host_dest2, v2)
        # εₕ! and its variants refuse under the strain tensor's name, not a difference
        # operator's.
        host_eps = ntuple(_ -> ntuple(_ -> Bramble.VectorElement(zeros(Float32, 20), W2), 2), 2)
        strain_msg = "the strain tensor (εₕ!, εcₕ!, ε₊ₕ!, ε̽ₕ!)" *
                     " was given a host-backed destination on a device-backed space"
        @test_throws strain_msg Bramble.εₕ!(host_eps, v2)
        @test_throws strain_msg Bramble.εcₕ!(host_eps, v2)
    end
end

# The Backend constructor over Metal arrays, moved here from test/utils/backends.jl so that
# every Metal test lives in the `gpu` group's files.
@testset "Metal GPU backend" begin
    if !Metal.functional() || !_run_gpu_tests()
        @test_skip "Metal GPU backend tests skipped: Metal.functional() is false, or GPU tests are skipped in CI"
    else
        # MtlVector/MtlMatrix answer DeviceLocality()
        # (ext/BrambleMetalExt.jl), so the default Serial() policy -- HostLocality() -- no
        # longer agrees with them; GpuKernel() is required.
        be_metal = backend(
            vector_type = MtlVector{Float32}, matrix_type = MtlMatrix{Float32},
            policy = GpuKernel()
        )
        @test Bramble.vector_type(be_metal) === MtlVector{Float32}
        @test Bramble.matrix_type(be_metal) === MtlMatrix{Float32}

        v = vector(be_metal, 10)
        @test v isa MtlVector{Float32}
        @test length(v) == 10

        m = matrix(be_metal, 5, 5)
        @test m isa MtlMatrix{Float32}
        @test size(m) == (5, 5)

        z = Bramble.backend_zeros(be_metal, 4)
        @test z isa MtlMatrix{Float32}
        @test size(z) == (4, 4)
    end
end

end # module ExtMetalExtTests
