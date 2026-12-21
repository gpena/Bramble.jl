module UtilsBackendsTests

using Test
using Bramble
using Bramble: vector_type, matrix_type, backend_types, execution_policy
using Bramble:
               Backend,
               backend,
               vector,
               matrix,
               vector_type,
               matrix_type,
               backend_types,
               backend_eye,
               backend_zeros,
               execution_policy,
               Serial,
               Parallel,
               CpuPolicy,
               CpuPolyester,
               CpuThreadTeams,
               CpuSerial,
               CpuThreaded,
               ExecutionPolicy,
               GpuKernel,
               GpuOffload,
               GpuPolicy
using SparseArrays
using LinearAlgebra: diag, I
using ..TestUtils: alloc_test, @test_allocs, MockDeviceArray, MockDeviceMatrix, MockDeviceVector, child_julia,
                   refusal_message, seeded_mesh, thrown, TEST_DIMS, WITH_3D_TESTS

@testset "Execution policy hierarchy" begin
    # Invariants tested:
    # 1. CPU and GPU policies are separate branches under ExecutionPolicy.
    # 2. Serial and Parallel are aliases, identically, so every existing call site and every
    #    benchmark baseline key still resolves.
    # 3. A GpuPolicy handed to a CPU sweep is refused with a message, not a scalar-indexing
    #    failure several frames deeper.
    @test CpuSerial <: CpuPolicy <: ExecutionPolicy
    @test CpuThreaded <: CpuPolicy
    @test GpuKernel <: GpuPolicy <: ExecutionPolicy
    @test !(GpuPolicy <: CpuPolicy)
    @test !(CpuPolicy <: GpuPolicy)

    @test Serial === CpuSerial
    @test Parallel === CpuThreaded

    # a policy is still a singleton with nothing in it, so it costs nothing to carry
    @test isbitstype(CpuSerial)
    @test isbitstype(GpuKernel)

    # CpuPolyester ships as a policy type here; the sweeps it selects
    # are implemented by the BramblePolyesterExt package extension, not tested in this file.
    @test CpuPolyester <: CpuPolicy <: ExecutionPolicy
    @test CpuPolyester() isa CpuPolicy
    @test isbitstype(CpuPolyester)

    # CpuThreadTeams likewise: the type and its label are here, the sweeps live in the
    # BrambleThreadTeamsExt package extension.
    @test CpuThreadTeams <: CpuPolicy <: ExecutionPolicy
    @test CpuThreadTeams() isa CpuPolicy
    @test isbitstype(CpuThreadTeams)
    @test Bramble._profile_label(CpuThreadTeams()) == "CpuThreadTeams()"
    @test Base.ispublic(Bramble, :CpuThreadTeams)
    @test execution_policy(backend(policy = CpuThreadTeams())) isa CpuThreadTeams
end

@testset "Backend locality enforcement" begin
    # Invariants tested (rejection is
    # testable with no GPU): MockDeviceArray answers DeviceLocality() while remaining
    # host-backed, so every shape a real vendor array (MtlVector, a future CuArray) would
    # trigger is exercised here without any GPU hardware or optional dependency.
    @testset "locality trait" begin
        @test Bramble.locality(Vector{Float64}) === Bramble.HostLocality()
        @test Bramble.locality(Matrix{Float64}) === Bramble.HostLocality()
        @test Bramble.locality(MockDeviceVector{Float32}) === Bramble.DeviceLocality()
        @test Bramble.locality(MockDeviceMatrix{Float32}) === Bramble.DeviceLocality()

        @test Bramble.locality(CpuSerial()) === Bramble.HostLocality()
        @test Bramble.locality(CpuThreaded()) === Bramble.HostLocality()
        @test Bramble.locality(CpuPolyester()) === Bramble.HostLocality()
        @test Bramble.locality(CpuThreadTeams()) === Bramble.HostLocality()
        @test Bramble.locality(GpuKernel()) === Bramble.DeviceLocality()

        @test Bramble.HostLocality() isa Bramble.Locality
        @test Bramble.DeviceLocality() isa Bramble.Locality

        be_host = backend()
        @test Bramble.locality(be_host) === Bramble.HostLocality()
        @test Bramble.locality(typeof(be_host)) === Bramble.HostLocality()

        be_device = backend(
            vector_type = MockDeviceVector{Float32}, matrix_type = MockDeviceMatrix{Float32},
            policy = GpuKernel()
        )
        @test Bramble.locality(be_device) === Bramble.DeviceLocality()
        @test Bramble.locality(typeof(be_device)) === Bramble.DeviceLocality()
    end

    @testset "mismatched Backend is rejected" begin
        # device VT + a CpuPolicy: a host loop cannot scalar-index device memory.
        for cpu_policy in (CpuSerial(), CpuThreaded(), CpuPolyester(), CpuThreadTeams())
            err = thrown(
                () -> backend(
                vector_type = MockDeviceVector{Float32},
                matrix_type = MockDeviceMatrix{Float32}, policy = cpu_policy
            )
            )
            @test err isa ArgumentError
            msg = sprint(showerror, err)
            @test occursin("MockDeviceVector", msg) || occursin("MockDeviceArray", msg)
            @test occursin(string(typeof(cpu_policy)), msg)
        end

        # host VT + GpuKernel(): there is no device for the sweep to schedule against.
        err_host_gpu = thrown(
            () -> backend(
            vector_type = Vector{Float32}, matrix_type = Matrix{Float32},
            policy = GpuKernel()
        )
        )
        @test err_host_gpu isa ArgumentError
        msg_host_gpu = sprint(showerror, err_host_gpu)
        @test occursin("Vector{Float32}", msg_host_gpu)
        @test occursin("GpuKernel", msg_host_gpu)

        # device VT + host MT: a backend must be wholly host or wholly device.
        err_mixed = thrown(
            () -> backend(
            vector_type = MockDeviceVector{Float32}, matrix_type = Matrix{Float32},
            policy = GpuKernel()
        )
        )
        @test err_mixed isa ArgumentError
        msg_mixed = sprint(showerror, err_mixed)
        @test occursin("MockDeviceVector", msg_mixed) || occursin("MockDeviceArray", msg_mixed)
        @test occursin("Matrix{Float32}", msg_mixed)

        # Positive controls -- a constructor that threw for everything would pass a suite
        # that only checks that things throw.
        be_device = backend(
            vector_type = MockDeviceVector{Float32}, matrix_type = MockDeviceMatrix{Float32},
            policy = GpuKernel()
        )
        @test be_device isa Backend
    end
end

@testset "Backend configuration and allocation" begin
    # Invariants tested:
    # 1. Default configuration: Vector{Float64}, SparseMatrixCSC{Float64, Int}, Serial() policy.
    # 2. Positional constructor backend(T) deduces array element types from domain coordinate types.
    # 3. Execution policy selection (Serial vs Parallel) is preserved at type and instance level.
    # 4. DenseVector type parameter constraint rejects non-dense vector types at the type level.
    @testset "Backend constructors" begin
        be_default = backend()
        @test vector_type(be_default) === Vector{Float64}
        @test matrix_type(be_default) === SparseMatrixCSC{Float64, Int}
        @test execution_policy(be_default) === Serial()
        @test execution_policy(typeof(be_default)) === Serial()
        @test be_default isa Backend{Vector{Float64}, SparseMatrixCSC{Float64, Int}}

        # Positional constructor for scalar element type deduction
        be_pos_f64 = backend(Float64)
        @test be_pos_f64 === be_default
        be_pos_f32 = backend(Float32)
        @test vector_type(be_pos_f32) === Vector{Float32}
        @test matrix_type(be_pos_f32) === SparseMatrixCSC{Float32, Int}
        @test execution_policy(be_pos_f32) === Serial()

        be_pos_par = backend(Float32; policy = Parallel())
        @test execution_policy(be_pos_par) === Parallel()
        @test execution_policy(typeof(be_pos_par)) === Parallel()

        # Custom Float32 dense vector and sparse matrix backend
        be_f32_ds = backend(
            vector_type = Vector{Float32}, matrix_type = SparseMatrixCSC{Float32, Int}
        )
        @test vector_type(be_f32_ds) === Vector{Float32}
        @test matrix_type(be_f32_ds) === SparseMatrixCSC{Float32, Int}
        @test be_f32_ds isa Backend{Vector{Float32}, SparseMatrixCSC{Float32, Int}}

        # Custom Float64 dense vector and dense matrix backend
        be_f64_dd = backend(vector_type = Vector{Float64}, matrix_type = Matrix{Float64})
        @test vector_type(be_f64_dd) === Vector{Float64}
        @test matrix_type(be_f64_dd) === Matrix{Float64}
        @test be_f64_dd isa Backend{Vector{Float64}, Matrix{Float64}}

        # Non-dense vector types (e.g. SparseVector) are rejected at the type level
        @test_throws TypeError backend(vector_type = SparseVector{Float64, Int})

        # Complex element type backend
        be_c64_dd = backend(vector_type = Vector{ComplexF64}, matrix_type = Matrix{ComplexF64})
        @test vector_type(be_c64_dd) === Vector{ComplexF64}
        @test matrix_type(be_c64_dd) === Matrix{ComplexF64}
        @test be_c64_dd isa Backend{Vector{ComplexF64}, Matrix{ComplexF64}}
    end

    # Invariants tested:
    # 1. vector(backend, n) allocates storage matching configured vector_type.
    # 2. Length and element type match requested dimensions.
    # 3. Degenerate zero-length vector allocation succeeds.
    @testset "Vector allocation" begin
        n = 15

        be_default = backend()
        v_default = vector(be_default, n)
        @test v_default isa Vector{Float64}
        @test length(v_default) == n

        be_f32 = backend(vector_type = Vector{Float32}, matrix_type = Matrix{Float32})
        v_f32 = vector(be_f32, n)
        @test v_f32 isa Vector{Float32}
        @test length(v_f32) == n

        v_zero = vector(be_default, 0)
        @test v_zero isa Vector{Float64}
        @test length(v_zero) == 0
    end

    # Invariants tested:
    # 1. Sparse matrix allocation initializes empty storage with nnz == 0.
    # 2. Dense matrix allocation initializes dimensions matching (m, n).
    # 3. Degenerate dimensions (0 rows, 0 columns, 0x0) construct valid empty matrices.
    @testset "Matrix allocation" begin
        m, n = 10, 20

        be_default = backend()
        M_default = matrix(be_default, m, n)
        @test M_default isa SparseMatrixCSC{Float64, Int}
        @test size(M_default) == (m, n)
        @test nnz(M_default) == 0

        be_dense = backend(vector_type = Vector{Float64}, matrix_type = Matrix{Float64})
        M_dense = matrix(be_dense, m, n)
        @test M_dense isa Matrix{Float64}
        @test size(M_dense) == (m, n)

        be_f32_sparse = backend(
            vector_type = Vector{Float32}, matrix_type = SparseMatrixCSC{Float32, Int32}
        )
        M_f32 = matrix(be_f32_sparse, m, n)
        @test M_f32 isa SparseMatrixCSC{Float32, Int32}
        @test size(M_f32) == (m, n)

        # Degenerate matrix dimensions
        M_zero_row = matrix(be_default, 0, n)
        @test M_zero_row isa SparseMatrixCSC{Float64, Int}
        @test size(M_zero_row) == (0, n)

        M_zero_col = matrix(be_default, m, 0)
        @test M_zero_col isa SparseMatrixCSC{Float64, Int}
        @test size(M_zero_col) == (m, 0)

        M_zero_all = matrix(be_default, 0, 0)
        @test M_zero_all isa SparseMatrixCSC{Float64, Int}
        @test size(M_zero_all) == (0, 0)

        M_zero_row_dense = matrix(be_dense, 0, n)
        @test M_zero_row_dense isa Matrix{Float64}
        @test size(M_zero_row_dense) == (0, n)

        M_zero_col_dense = matrix(be_dense, m, 0)
        @test M_zero_col_dense isa Matrix{Float64}
        @test size(M_zero_col_dense) == (m, 0)
    end

    # Invariants tested:
    # 1. Custom DenseArray subtypes work with backend factory functions.
    # 2. backend_zeros and backend_eye fill correct dimensions and values.
    @testset "Mock GPU backend" begin
        # MockDeviceVector/MockDeviceMatrix now answer DeviceLocality(), so
        # the default Serial() policy -- HostLocality() -- no longer agrees with them; a
        # GpuKernel() policy is required for this Backend to construct at all.
        be_gpu = backend(
            vector_type = MockDeviceVector{Float32}, matrix_type = MockDeviceMatrix{Float32},
            policy = GpuKernel()
        )
        @test vector_type(be_gpu) === MockDeviceVector{Float32}
        @test matrix_type(be_gpu) === MockDeviceMatrix{Float32}
        @test eltype(be_gpu) === Float32

        v_gpu = vector(be_gpu, 25)
        @test v_gpu isa MockDeviceVector{Float32}
        @test length(v_gpu) == 25

        m_gpu = matrix(be_gpu, 10, 20)
        @test m_gpu isa MockDeviceMatrix{Float32}
        @test size(m_gpu) == (10, 20)

        z_gpu = backend_zeros(be_gpu, 8)
        @test z_gpu isa MockDeviceMatrix{Float32}
        @test size(z_gpu) == (8, 8)
        @test all(z_gpu .== 0.0f0)

        eye_gpu = backend_eye(be_gpu, 5)
        @test eye_gpu isa MockDeviceMatrix{Float32}
        @test size(eye_gpu) == (5, 5)
        @test eye_gpu[1, 1] == 1.0f0
        @test eye_gpu[1, 2] == 0.0f0
        @test eye_gpu[3, 3] == 1.0f0
    end

    # Invariants tested:
    # 1. backend_types returns (eltype(VT), VT, MT, Backend{VT, MT, EP}).
    # 2. Calling on instance and calling on type produce identical type tuples.
    @testset "Backend type reflection" begin
        be_default = backend()
        T, VT, MT, BType = backend_types(be_default)
        @test T === Float64
        @test VT === Vector{Float64}
        @test MT === SparseMatrixCSC{Float64, Int}
        @test BType === Backend{Vector{Float64}, SparseMatrixCSC{Float64, Int}, Serial}

        T2, VT2, MT2, BType2 = backend_types(typeof(be_default))
        @test T2 === Float64
        @test VT2 === Vector{Float64}
        @test MT2 === SparseMatrixCSC{Float64, Int}
        @test BType2 === Backend{Vector{Float64}, SparseMatrixCSC{Float64, Int}, Serial}

        be_f32 = backend(vector_type = Vector{Float32}, matrix_type = Matrix{Float32})
        T_f32, VT_f32, MT_f32, _ = backend_types(be_f32)
        @test T_f32 === Float32
        @test VT_f32 === Vector{Float32}
        @test MT_f32 === Matrix{Float32}
    end

    # Invariants tested:
    # 1. eltype returns scalar coordinate type of vector storage.
    # 2. Consistent across real, single precision, and complex backends.
    @testset "Element type reflection" begin
        be_default = backend()
        @test eltype(be_default) === Float64
        @test eltype(typeof(be_default)) === Float64

        be_f32 = backend(vector_type = Vector{Float32}, matrix_type = Matrix{Float32})
        @test eltype(be_f32) === Float32
        @test eltype(typeof(be_f32)) === Float32

        be_complex = backend(vector_type = Vector{ComplexF64}, matrix_type = Matrix{ComplexF64})
        @test eltype(be_complex) === ComplexF64
    end

    # Invariants tested:
    # 1. backend_eye produces identity matrices with ones on diagonal and zeros elsewhere.
    # 2. Sparse backend_eye creates exactly n non-zero entries.
    # 3. backend_zeros produces zero matrices matching backend matrix type.
    @testset "Identity and zero matrices" begin
        n = 5
        be_default = backend()
        be_dense = backend(vector_type = Vector{Float64}, matrix_type = Matrix{Float64})

        I_sparse = backend_eye(be_default, n)
        @test I_sparse isa SparseMatrixCSC{Float64, Int}
        @test size(I_sparse) == (n, n)
        @test diag(I_sparse) == ones(n)
        @test nnz(I_sparse) == n

        I_dense = backend_eye(be_dense, n)
        @test I_dense isa Matrix{Float64}
        @test I_dense == Matrix{Float64}(I, n, n)

        Z_sparse = backend_zeros(be_default, n)
        @test Z_sparse isa SparseMatrixCSC{Float64, Int}
        @test size(Z_sparse) == (n, n)
        @test nnz(Z_sparse) == 0

        Z_dense = backend_zeros(be_dense, n)
        @test Z_dense isa Matrix{Float64}
        @test size(Z_dense) == (n, n)
        @test all(Z_dense .== 0.0)
    end

    # Invariants tested:
    # 1. Backend constructors and accessors are type-inferred by the Julia compiler.
    # 2. Backend construction and metadata queries allocate zero heap bytes.
    @testset "Type stability and zero allocations" begin
        be = backend()
        @inferred backend()
        @inferred vector_type(be)
        @inferred matrix_type(be)
        @inferred execution_policy(be)
        @inferred eltype(be)
        @inferred backend_types(be)

        @test_allocs backend()
        @test_allocs vector_type(be)
        @test_allocs matrix_type(be)
        @test_allocs execution_policy(be)
        @test_allocs eltype(be)
        @test_allocs backend_types(be)
    end

    # Invariants tested:
    # 1. Standard show prints full type parameters and execution policy.
    # 2. Compact show outputs compact summary format Backend{T}.
    @testset "String representation" begin
        be = backend()
        io = IOBuffer()
        show(io, be)
        str = String(take!(io))
        @test occursin("Backend", str)
        @test occursin("vector = Vector{Float64}", str)

        show(IOContext(io, :compact => true), be)
        @test occursin("Backend{Float64}", String(take!(io)))
    end
end

@testset "Type accessors, fallback construction" begin
    # Invariants tested:
    # 1. vector_type and matrix_type resolve directly on Type{Backend{...}} without allocating an instance.
    @testset "Type-level accessors" begin
        BE = Backend{Vector{Float64}, SparseMatrixCSC{Float64, Int}, Serial}
        @test vector_type(BE) === Vector{Float64}
        @test matrix_type(BE) === SparseMatrixCSC{Float64, Int}
    end

    # Invariants tested:
    # 1. Types declaring supports_undef_construction = false are built by VT(n) and MT(n, m).
    # 2. Types declaring the trait they do not honour raise actionable ErrorException diagnostics.
    # 3. The trait's default is true, and it is read from the type rather than probed.
    @testset "Fallback constructors" begin
        struct SizeConstructibleVec{T} <: DenseVector{T}
            data::Vector{T}
        end
        SizeConstructibleVec{T}(n::Integer) where {T} = SizeConstructibleVec{T}(zeros(T, n))
        Base.size(v::SizeConstructibleVec) = size(v.data)
        Base.getindex(v::SizeConstructibleVec, i) = v.data[i]
        # The opt-out. Before the trait, this type was found by
        # calling `SizeConstructibleVec{Float64}(undef, n)` and catching the MethodError.
        Bramble.supports_undef_construction(::Type{<:SizeConstructibleVec}) = false

        struct SizeConstructibleMat{T} <: AbstractMatrix{T}
            data::Matrix{T}
        end
        SizeConstructibleMat{T}(n::Integer, m::Integer) where {T} = SizeConstructibleMat{T}(zeros(T, n, m))
        Base.size(v::SizeConstructibleMat) = size(v.data)
        Base.getindex(v::SizeConstructibleMat, i, j) = v.data[i, j]
        Bramble.supports_undef_construction(::Type{<:SizeConstructibleMat}) = false

        @test !Bramble.supports_undef_construction(SizeConstructibleVec{Float64})
        @test !Bramble.supports_undef_construction(SizeConstructibleMat{Float64})
        # the default, which is what an ordinary array type answers
        @test Bramble.supports_undef_construction(Vector{Float64})
        @test Bramble.supports_undef_construction(Matrix{Float64})
        # read from the type, so it folds rather than being probed at run time
        @test @inferred(Bramble.supports_undef_construction(Vector{Float64}))

        be_custom = backend(
            vector_type = SizeConstructibleVec{Float64},
            matrix_type = SizeConstructibleMat{Float64}
        )

        v = vector(be_custom, 5)
        @test v isa SizeConstructibleVec{Float64}
        @test length(v) == 5

        M = matrix(be_custom, 3, 4)
        @test M isa SizeConstructibleMat{Float64}
        @test size(M) == (3, 4)

        # A type keeping the default trait but defining no `undef` constructor: the one
        # failure the static choice leaves, and it still reports which constructor is
        # missing rather than "tried both, both failed"
        struct UnconstructibleVec{T} <: DenseVector{T} end
        struct UnconstructibleMat{T} <: AbstractMatrix{T} end

        be_fail = backend(
            vector_type = UnconstructibleVec{Float64}, matrix_type = UnconstructibleMat{Float64}
        )
        # A DenseMatrix type opting out of undef must not hit the Matrix fast path
        struct SizeConstructibleDense{T} <: DenseMatrix{T}
            data::Matrix{T}
        end
        SizeConstructibleDense{T}(n::Integer, m::Integer) where {T} = SizeConstructibleDense{T}(zeros(T, n, m))
        Base.size(a::SizeConstructibleDense) = size(a.data)
        Base.getindex(a::SizeConstructibleDense, i::Int...) = a.data[i...]
        Base.setindex!(a::SizeConstructibleDense, v, i::Int...) = (a.data[i...] = v)
        Bramble.supports_undef_construction(::Type{<:SizeConstructibleDense}) = false

        be_dense = backend(matrix_type = SizeConstructibleDense{Float64})
        Md = matrix(be_dense, 3, 4)
        @test Md isa SizeConstructibleDense{Float64}
        @test size(Md) == (3, 4)
        @test @inferred(matrix(be_dense, 3, 4)) isa SizeConstructibleDense{Float64}
        @test @inferred(matrix(backend(matrix_type = Matrix{Float64}), 3, 4)) isa Matrix{Float64}

        @test_throws ErrorException vector(be_fail, 5)
        @test_throws ErrorException matrix(be_fail, 3, 4)
        @test_throws ErrorException backend_zeros(be_fail, 4)
    end

    # Invariants tested:
    # 1. metal_backend() without Metal.jl loaded throws an ErrorException instructing the user to load Metal.
    @testset "Metal stub" begin
        if isdefined(@__MODULE__, :Metal)
            @test metal_backend() isa Backend
            @test metal_backend(Float32) isa Backend
        else
            @test_throws ErrorException metal_backend()
            @test_throws ErrorException metal_backend(Float32)
        end
    end

    # Invariants tested:
    # 1. gpu_backend() resolves to metal_backend() once the Metal extension is loaded,
    #    including element-type and policy keyword forwarding.
    # 1b. A CpuPolicy is refused, not accepted: Metal's device
    #     arrays answer DeviceLocality(), a CpuPolicy answers HostLocality(), and the two
    #     disagreeing is a construction error for both metal_backend and gpu_backend.
    # 2. Metal.functional() gates anything that actually touches a device -- a skip here
    #    warns and is recorded (@test_skip), rather than the branch simply being left out,
    #    a failure mode where a test that "passes" while running
    #    nothing.
    # 3. The no-extension diagnostic names the package this host's architecture needs.
    #    `using Metal`, once it happens (in an earlier test file of the same process, on
    #    this host), cannot be undone within this process, so gpu_backend()'s own no-extension
    #    branch cannot be driven for real here. test/ext/metal_ext.jl hits the identical
    #    wall testing metal_backend's Float64 stub and works around it by reaching the
    #    *same* fallback through a route that does not require unloading Metal; no
    #    equivalent route exists for gpu_backend (it does not branch on T), so the real
    #    branch is instead verified end-to-end in a fresh subprocess that never loads
    #    Metal -- the same idiom test/quality/invalidations.jl uses for what a live
    #    process cannot show directly.
    # 4. gpu_backend() refuses a loaded-but-non-functional extension, with a diagnostic distinct from the no-extension one. This host has a
    #    functional Metal device (checked below), so Metal.functional() cannot be made to
    #    answer false for real; `Bramble._gpu_functional_override[]` is set to
    #    `false` for the duration of one call and restored immediately after, in a
    #    try/finally so a failing @test still leaves the predicate correct for every test
    #    that follows.
    @testset "gpu_backend resolution" begin
        if isdefined(@__MODULE__, :Metal)
            @test gpu_backend() === metal_backend()
            @test gpu_backend(Float16) === metal_backend(Float16)
            @test gpu_backend(; policy = GpuKernel()) === metal_backend(; policy = GpuKernel())
            @test_throws ArgumentError gpu_backend(; policy = CpuSerial())
            @test_throws ArgumentError metal_backend(; policy = CpuSerial())
            @test execution_policy(gpu_backend()) === GpuKernel()

            if Metal.functional()
                v = vector(gpu_backend(), 6)
                @test v isa MtlVector{Float32}
                @test length(v) == 6
            else
                @warn "gpu_backend device allocation not exercised: Metal.functional() is false on this host"
                @test_skip "gpu_backend device allocation not exercised: Metal.functional() is false on this host"
            end

            @testset "refuses a non-functional extension" begin
                # `Bramble` provides `_gpu_functional_override` so tests can simulate a loaded
                # but non-functional GPU device without dynamically overwriting methods via `@eval`.
                really_functional = Metal.functional()
                Bramble._gpu_functional_override[] = false
                try
                    err = thrown(gpu_backend)
                    @test err isa ErrorException
                    msg = sprint(showerror, err)
                    @test occursin("functional", msg)
                    @test occursin("Metal", msg)
                    # distinct from the no-extension diagnostic's own wording
                    @test !occursin("no loaded GPU extension", msg)
                finally
                    Bramble._gpu_functional_override[] = nothing
                end
                # the predicate is back to reflecting reality
                @test Bramble._gpu_functional(Val(:metal)) === really_functional
            end

            jl = Base.julia_cmd()
            project = Base.active_project()
            script = "using Bramble; try; gpu_backend(); println(\"NO_ERROR\"); " *
                     "catch e; println(\"CAUGHT:\", sprint(showerror, e)); end"

            out = try
                read(`$jl --project=$project --startup-file=no -e $script`, String)
            catch e
                @test_skip "gpu_backend no-extension diagnostic (subprocess) failed to run: $e"
                nothing
            end

            if out !== nothing
                @test occursin("CAUGHT:", out)
                if Sys.isapple() && Sys.ARCH === :aarch64
                    @test occursin("Metal", out)
                elseif Sys.islinux() || Sys.iswindows()
                    @test occursin("CUDA", out)
                end
            end
        else
            # Metal genuinely never loaded in this process (e.g. Linux/Windows CI, or a
            # macOS host without the Metal package resolvable): gpu_backend()'s
            # no-extension branch fires for real, no subprocess needed.
            err = thrown(gpu_backend)
            @test err isa ErrorException
            msg = sprint(showerror, err)
            if Sys.isapple() && Sys.ARCH === :aarch64
                @test occursin("Metal", msg)
            elseif Sys.islinux() || Sys.iswindows()
                @test occursin("CUDA", msg)
            else
                @test occursin("no supported GPU hardware", msg)
            end
        end
    end
end

@testset "GpuOffload policy (#324)" begin
    # A device Backend stands in for a real GPU backend (MockDeviceVector/MockDeviceMatrix answer
    # DeviceLocality(), see the top of this file), so this testset exercises GpuOffload's own
    # behaviour without requiring Metal.jl.
    dev = backend(
        vector_type = MockDeviceVector{Float32}, matrix_type = MockDeviceMatrix{Float32},
        policy = GpuKernel()
    )

    # Invariants tested:
    # 1. GpuOffload is a public CpuPolicy: HostLocality() no matter the device it wraps.
    # 2. GpuOffload() with no inner policy argument defaults to CpuSerial().
    # 3. execution_policy on a Backend configured with a GpuOffload policy returns the wrapped
    #    inner policy instance, not the GpuOffload itself.
    @testset "wraps CpuPolicy and device Backend" begin
        @test Base.ispublic(Bramble, :GpuOffload)

        P_default = GpuOffload(dev)
        @test P_default isa CpuPolicy
        @test P_default isa GpuOffload{CpuSerial}
        @test Bramble.locality(P_default) === Bramble.HostLocality()

        P_threaded = GpuOffload(dev, CpuThreaded())
        @test P_threaded isa GpuOffload{CpuThreaded}

        be = backend(vector_type = Vector{Float32}, matrix_type = SparseMatrixCSC{Float32, Int},
            policy = P_threaded)
        @test Bramble.locality(be) === Bramble.HostLocality()
        @test execution_policy(be) === CpuThreaded()
        @test execution_policy(typeof(be)) === CpuThreaded()
    end

    # Invariants tested:
    # 1. A Backend built over a GpuOffload policy is refused at construction, not left to fail
    #    on first use, when its vector eltype cannot be represented by the wrapped device
    #    backend's own vector eltype.
    @testset "refuses unrepresentable device eltype" begin
        err = thrown(() -> backend(Float64; policy = GpuOffload(dev)))
        @test err isa ArgumentError
        msg = sprint(showerror, err)
        @test occursin("GpuOffload", msg)
        @test occursin("Float64", msg)

        # the matching element type still constructs
        @test backend(Float32; policy = GpuOffload(dev)) isa Backend
    end

    # Invariants tested:
    # 1. A host-local device backend is refused when GpuOffload is constructed: every
    #    offloaded call would otherwise fall back to the host without a word.
    @testset "refuses a host-local device backend" begin
        err = thrown(() -> GpuOffload(backend(Float32)))
        @test err isa ArgumentError
        msg = sprint(showerror, err)
        @test occursin("GpuOffload", msg)
        @test occursin("HostLocality", msg)
    end
end

@testset "Extension-backed backend stubs" begin
    # Invariants tested: csr_backend follows the metal_backend
    # precedent -- calling it without its package loaded errors, naming the package, rather
    # than a MethodError deeper in. The banded constructors were removed with their backend
    # on 2026-09-19, so there is nothing of theirs left to assert here.
    for (fn, pkg) in ((csr_backend, "SparseMatricesCSR"),)
        err = thrown(fn)
        @test err isa ErrorException
        @test occursin(pkg, sprint(showerror, err))

        # the policy keyword is still accepted, only the resolution errors
        err_policy = thrown(() -> fn(Float32; policy = Parallel()))
        @test err_policy isa ErrorException
        @test occursin(pkg, sprint(showerror, err_policy))
    end
end

@testset "GPU extension stubs" begin
    # Invariants tested:
    # 1. `_gpu_functional`'s generic method, which every device name without an extension
    #    method of its own reaches, answers `false` and ignores the override hook: the hook
    #    is read by `gpu_backend` (see "refuses a non-functional extension" above), not by
    #    the methods. The docstring is attached to it.
    @testset "_gpu_functional fallback" begin
        @test Base.Docs.hasdoc(Bramble, :_gpu_functional)
        dev = Val(:no_such_device)
        @test Bramble._gpu_functional(dev) === false
        try
            Bramble._gpu_functional_override[] = true
            @test Bramble._gpu_functional(dev) === false
            Bramble._gpu_functional_override[] = false
            @test Bramble._gpu_functional(dev) === false
        finally
            Bramble._gpu_functional_override[] = nothing
        end
        @test Bramble._gpu_functional(dev) === false
    end

    # Invariants tested:
    # 1. `metal_sparse_csr`/`metal_sparse_csc` without Metal.jl throw an ErrorException naming
    #    the function and Metal. A child process on the root project, where Metal is never
    #    loaded, runs them whatever this process has loaded; `Base.julia_cmd()` carries this
    #    process's coverage flag, so its hits count.
    @testset "metal_sparse_* without Metal (child)" begin
        code = """
        using Bramble, SparseArrays
        S = sparse([1, 2], [1, 2], [1.0f0, 2.0f0])
        println("METAL_LOADED ", Base.get_extension(Bramble, :BrambleMetalExt) !== nothing)
        for (name, f) in (("csr", Bramble.metal_sparse_csr), ("csc", Bramble.metal_sparse_csc))
            try
                f(S)
                println(name, " RETURNED")
            catch e
                println(name, " ", nameof(typeof(e)), " ", e.msg)
            end
        end
        """
        out = Dict(
            (p = split(l, ' '; limit = 2); p[1] => p[2])
        for l in split(chomp(child_julia(code; project = pkgdir(Bramble), stderr = devnull, check = true).out), '\n')
        )
        @test out["METAL_LOADED"] == "false"
        for name in ("csr", "csc")
            @test startswith(out[name], "ErrorException metal_sparse_$name requires Metal.jl")
        end
    end

    # 2. `ka_device`/`ka_synchronize` without KernelAbstractions throw the exact message
    #    naming the argument's type and the package to load (same child as above).
    @testset "ka_* without KA (child)" begin
        code = """
        using Bramble
        println("KA_LOADED\t", Base.get_extension(Bramble, :BrambleKernelAbstractionsExt) !== nothing)
        for (name, f) in (("device", Bramble.ka_device), ("sync", Bramble.ka_synchronize))
            try
                f([1.0])
                println(name, "\tRETURNED")
            catch e
                println(name, "\t", nameof(typeof(e)), " ", e.msg)
            end
        end
        for (name, f, args) in (
                ("spmv", Bramble._launch_spmv_csr!, ([1.0], [1], [1], [1.0], [1.0], 1.0, 0.0)),
                ("spmm", Bramble._launch_spmm_csr!, ([1.0;;], [1], [1], [1.0], [1.0;;], 1.0, 0.0)),
            )
            try
                f(args...)
                println(name, "\tRETURNED")
            catch e
                println(name, "\t", nameof(typeof(e)), " ", e.msg)
            end
        end
        """
        out = Dict(
            (p = split(l, '\t'; limit = 2); p[1] => p[2])
        for l in split(chomp(child_julia(code; project = pkgdir(Bramble), stderr = devnull, check = true).out), '\n')
        )
        @test out["KA_LOADED"] == "false"
        @test out["device"] ==
              "ErrorException ka_device has no method for Vector{Float64}. Add " *
              "`using KernelAbstractions` and the package providing this backend's device " *
              "(e.g. `using Metal`) before calling this function."
        @test out["sync"] ==
              "ErrorException ka_synchronize has no method for Vector{Float64}. Add " *
              "`using KernelAbstractions` before calling this function."
        # The two sparse stubs share the thrower and their docstrings promise `ErrorException`.
        for (key, fname) in (("spmv", "_launch_spmv_csr!"), ("spmm", "_launch_spmm_csr!"))
            @test out[key] ==
                  "ErrorException $fname has no method loaded. Add " *
                  "`using KernelAbstractions` before calling Metal sparse `mul!`."
        end
    end

    # 3. `_check_int32_extent` (#714) refuses more than `typemax(Int32)` entries with an
    #    `ArgumentError` naming the operation and the count, a count or a dims tuple alike.
    #    A tuple's product counts even when no single extent is too large, and overflowing
    #    `Int` still throws; a zero extent is an empty launch. Nothing is allocated.
    @testset "_check_int32_extent" begin
        m = Int(typemax(Int32))
        @test Bramble._check_int32_extent(m, "mul!") === nothing
        @test Bramble._check_int32_extent((m,), "mul!") === nothing
        @test Bramble._check_int32_extent((2^15, 2^16 - 1), "mul!") === nothing
        @test Bramble._check_int32_extent((), "mul!") === nothing
        @test Bramble._check_int32_extent((2^40, 2^40, 0), "mul!") === nothing
        msg(x) = refusal_message(() -> Bramble._check_int32_extent(x, "curl"))
        @test_throws ArgumentError Bramble._check_int32_extent(m + 1, "curl")
        @test occursin("curl on $(m + 1) entries", msg(m + 1))
        @test_throws ArgumentError Bramble._check_int32_extent((2^16, 2^15), "curl")
        @test occursin("curl on $(2^31) entries", msg((2^16, 2^15)))
        @test_throws ArgumentError Bramble._check_int32_extent((2^40, 2^40, 2), "curl")
        @test occursin("curl on $(big(2)^81) entries", msg((2^40, 2^40, 2)))
        @test_allocs Bramble._check_int32_extent(m, "mul!")
        @test_allocs Bramble._check_int32_extent((2^15, 2^15), "mul!")
    end

    # 4. Every `Int32`-index launcher in `BrambleKernelAbstractionsExt` refuses a launch past
    #    `typemax(Int32)` entries on the host, before it reaches the device. A lazy `1:2^31`
    #    stands in for the output, so no large array is allocated. Needs the extension, so it
    #    runs only where `KernelAbstractions` is loaded.
    ka_ext = Base.get_extension(Bramble, :BrambleKernelAbstractionsExt)
    if ka_ext !== nothing
        @testset "Int32 launchers refuse 2^31 entries" begin
            E = ka_ext
            o = 1:(2 ^ 31)
            d = (2^16, 2^15)
            F = Bramble.Forward()
            launches = (
                "difference" => () -> E._launch_difference_onesided!(o, o, 1.0, d, F, Val(1)),
                "difference" => () -> E._launch_difference_centered!(o, o, 1.0, d, F, Val(1)),
                "average" => () -> E._launch_average_engine!(o, o, d, F, Val(1)),
                "divergence" => () -> E._launch_fused_divergence!(o, (o, o), (1.0, 1.0), d, F),
                "curl" => () -> E._launch_fused_curl2d!(o, o, o, 1.0, 1.0, d, F),
                "curl" => () -> E._launch_fused_curl3d!(
                    o, o, o, o, o, o, 1.0, 1.0, 1.0, (2^11, 2^10, 2^10), F),
                "Laplacian" => () -> E._launch_fused_laplacian!(o, o, (1.0, 1.0), (1.0, 1.0), d),
                "strain" => () -> E._launch_fused_strain_offdiag!(o, o, o, 1.0, 1.0, d, Val(1), Val(2)),
                "Kronecker mul!" => () -> E._launch_kron_fused!(o, o, d, (1, 2^16), (), (), 0.0, true)
            )
            for (op, launch) in launches
                err = thrown(launch)
                @test err isa ArgumentError
                @test occursin("$op on $(2^31) entries", sprint(showerror, err))
            end
        end
    end

    # 5. The device fork of the difference, average and vector-calculus operators reads the
    #    locality of the destination's storage, not the space's policy (#1070). On a host
    #    space a `FakeDev` destination (a host `Vector` underneath that claims
    #    `DeviceLocality`) reaches the device launcher stub, which without KernelAbstractions
    #    throws the ErrorException naming it and the package; a host destination takes the
    #    host loop and matches the allocating operator. The strain tensor forks per entry: a
    #    host diagonal with `FakeDev` off-diagonals reaches the fused off-diagonal stub. A child
    #    process on the root project, where KernelAbstractions is never loaded, runs them.
    @testset "Device dispatch without KA (child)" begin
        code = """
        using Bramble
        const B = Bramble
        struct FakeDev{T} <: DenseVector{T}
            data::Vector{T}
        end
        Base.size(x::FakeDev) = size(x.data)
        Base.getindex(x::FakeDev, i::Int) = x.data[i]
        Base.setindex!(x::FakeDev, y, i::Int) = setindex!(x.data, y, i)
        Base.IndexStyle(::Type{<:FakeDev}) = IndexLinear()
        B.locality(::Type{<:FakeDev}) = B.DeviceLocality()
        W1 = gridspace(mesh(domain(interval(0.0, 1.0)), 6, false))
        W2 = gridspace(mesh(domain(interval(0.0, 1.0) × interval(0.0, 1.0)), (5, 4), (false, false)))
        u1 = Rₕ(W1, x -> sin(3x) + x^2)
        f2 = (Rₕ(W2, x -> x[1]^2 + x[2]), Rₕ(W2, x -> x[1] * x[2]^2))
        fake(W) = B.VectorElement(FakeDev(zeros(ndofs(W))), W)
        dest(W, dev) = dev ? fake(W) : element(W)
        pair(W, dev) = ((element(W), dest(W, dev)), (dest(W, dev), element(W)))
        calls = (
            "difference" => (dev -> B.D₋ₓ!(dest(W1, dev), u1), () -> B.D₋ₓ(u1)),
            "average" => (dev -> B.Mₓ!(dest(W1, dev), u1), () -> B.Mₓ(u1)),
            "divergence" => (dev -> B.divₕ!(dest(W2, dev), f2), () -> divₕ(f2)),
            "curl" => (dev -> B.curlₕ!(dest(W2, dev), f2), () -> curlₕ(f2)),
            "laplacian" => (dev -> B.Δₕ!(dest(W2, dev), f2[1]), () -> Δₕ(f2[1])),
            "strain_pair" => (dev -> B.εₕ!(pair(W2, dev), f2), () -> εₕ(f2)),
        )
        println("KA_LOADED\\t", Base.get_extension(B, :BrambleKernelAbstractionsExt) !== nothing)
        leaves(v) = v isa Tuple ? mapreduce(leaves, vcat, v) : [collect(parent(v))]
        for (name, (op, ref)) in calls
            for dev in (true, false)
                key = string(name, dev ? "_dev" : "_host")
                try
                    r = op(dev)
                    println(key, "\\tRETURNED ", leaves(r) == leaves(ref()))
                catch e
                    println(key, "\\t", nameof(typeof(e)), " ", replace(sprint(showerror, e), '\\n' => ' '))
                end
            end
        end
        # `εₕ!` accepts a destination that mixes host and device leaves. In 3D the pair (1, 2)
        # runs last, so a device leaf there reaches its launcher once every host leaf is written.
        if ARGS == ["3D"]
            W3 = gridspace(mesh(domain(box((0.0, 0.0, 0.0), (1.0, 1.0, 1.0))), (5, 4, 6), (false, false, false)))
            f3 = (Rₕ(W3, x -> x[1]^2 + x[2] * x[3]), Rₕ(W3, x -> x[1] * x[2]^2 + sin(x[3])),
                Rₕ(W3, x -> x[3]^2 * x[1] + x[2]))
            mixed(i, j) = (i, j) in ((1, 2), (2, 1))
            d3 = ntuple(i -> ntuple(j -> mixed(i, j) ? fake(W3) : element(W3, NaN), 3), 3)
            msg = try
                B.εₕ!(d3, f3)
                "RETURNED"
            catch e
                sprint(showerror, e)
            end
            r3 = εₕ(f3)
            println("mixed3d_stop\\t", replace(msg, '\\n' => ' '))
            println("mixed3d_host\\t",
                all(mixed(i, j) || parent(d3[i][j]) == parent(r3[i][j]) for i in 1:3, j in 1:3))
        end
        """
        dims3 = WITH_3D_TESTS ? ("3D",) : ()
        lines = chomp(child_julia(code, dims3...; project = pkgdir(Bramble), stderr = devnull, check = true).out)
        out = Dict((p = split(l, '\t'; limit = 2); p[1] => p[2]) for l in split(lines, '\n'))
        @test out["KA_LOADED"] == "false"
        for (name, stub) in (("difference", "_launch_difference_onesided!"),
            ("average", "_launch_average_engine!"), ("divergence", "divₕ!/div₊ₕ!"),
            ("curl", "curlₕ!/curl₊ₕ!"), ("laplacian", "Δₕ!"), ("strain_pair", "εₕ!"))
            @test startswith(out["$(name)_dev"], "ErrorException $stub requires KernelAbstractions.jl")
            @test out["$(name)_host"] == "RETURNED true"
        end
        if WITH_3D_TESTS
            @test startswith(out["mixed3d_stop"], "εₕ! requires KernelAbstractions.jl")
            @test out["mixed3d_host"] == "true"
        end
        # A host destination on a device space (a `GpuPolicy`) is refused with an
        # ArgumentError, not a MethodError from the host engine. No `GpuPolicy` space can be
        # built without KernelAbstractions, so the two forks are called with `GpuKernel()`.
        h = zeros(6)
        @test_throws ArgumentError Bramble._stencil_on!(
            Bramble.locality(typeof(h)), GpuKernel(), h, ones(6), nothing, (6,), Bramble.Backward(), Val(1))
        @test_throws ArgumentError Bramble._average_on!(
            Bramble.locality(typeof(h)), GpuKernel(), h, ones(6), (6,), Bramble.Backward(), Val(1))
        @test_throws "host-backed destination on a device-backed space" Bramble._average_on!(
            Bramble.HostLocality(), GpuKernel(), h, ones(6), (6,), Bramble.Forward(), Val(1))
        # The vector-calculus host forks: the per-direction band of divₕ!/curlₕ!, Δₕ!'s host
        # fork and εₕ!'s off-diagonal pair.
        Ω1 = mesh(domain(interval(0.0, 1.0)), 6, false)
        W1 = gridspace(Ω1)
        @test_throws "host-backed destination on a device-backed space" Bramble._accumulate_one!(
            GpuKernel(), h, ones(6), Ω1, (6,), Bramble.Backward(), Val(1), 1)
        @test_throws "host-backed destination on a device-backed space" Bramble._laplacian_into!(
            Bramble.HostLocality(), GpuKernel(), h, ones(6), Ω1, (6,))
        @test_throws "host-backed destination on a device-backed space" Bramble._strain_pair_into!(
            Bramble.HostLocality(), GpuKernel(), element(W1), element(W1),
            (element(W1, 1.0), element(W1, 2.0)), Ω1, (6,), Val(1), Val(2))
        # εₕ!'s diagonal, which runs before any pair, refuses under the strain name.
        strain_msg = "the strain tensor (εₕ!, εcₕ!, ε₊ₕ!, ε̽ₕ!)" *
                     " was given a host-backed destination on a device-backed space"
        @test_throws strain_msg Bramble._strain_diag_on!(
            Bramble.HostLocality(), GpuKernel(), h, ones(6), nothing, (6,), Bramble.Backward(), Val(1))
    end

    # The host pair of a destination that mixes host and device leaves, which `εₕ!` accepts:
    # each pair equals the fused host band's entries bit for bit, on a non-uniform mesh and
    # under either policy. Called directly, since the child above records no coverage.
    @testset "Host strain pair ($(D)D)" for D in filter(>(1), TEST_DIMS)
        for policy in (Serial(), Parallel())
            Ωₕ = seeded_mesh((7, 5, 6)[1:D]; seed = 1626, policy)
            Wₕ = gridspace(Ωₕ)
            F = ntuple(k -> Rₕ(Wₕ, x -> sin(k * x[1] + 2x[2]) + x[k]^2 * x[D]), D)
            ref = εₕ(F)
            for i in 1:(D - 1), j in (i + 1):D

                dij, dji = element(Wₕ, NaN), element(Wₕ, NaN)
                Bramble._strain_pair_into!(Bramble.HostLocality(), policy, dij, dji, F, Ωₕ,
                    npoints(Ωₕ, Tuple), Val(i), Val(j))
                @test parent(dij) == parent(ref[i][j])
                @test parent(dji) == parent(ref[j][i])
            end
        end
    end
end

@testset "Removed policy aliases (#353)" begin
    @test !isdefined(Bramble, :CpuBatch)
    @test !isdefined(Bramble, :GpuAsync)
    @test !isdefined(Bramble, :_warn_ast_keyword)
end

end # module UtilsBackendsTests
