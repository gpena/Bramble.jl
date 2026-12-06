module UtilsLinearAlgebraTests

using Test
using Bramble
using Bramble:
               _dot,
               _dot_masked,
               MarkedIndices,
               MarkedIndicesUnion,
               _sweep_for!,
               _serial_for!,
               _sweep_scatter_for!,
               _write_components!,
               Serial,
               Parallel,
               CpuSerial,
               CpuThreaded,
               GpuKernel
using LinearAlgebra: dot
using StaticArrays
using ..TestUtils: alloc_test, @test_allocs, MockDeviceArray

# A one-factor `SeparableWeights`: the weight every reduction below takes (a dense weight
# vector has no method), whose entries are those of `w`.
_sw(w) = Bramble.SeparableWeights((w,), (length(w),))

@testset "Linear algebra utilities" begin
    # Invariants tested (device and host locality):
    # 1. A host destination under a GpuPolicy is refused (message 1), naming both the
    #    destination's locality and the policy's.
    # 2. A device-locality destination under a CpuPolicy is refused too (message 2), naming
    #    both localities, and never advising a CpuPolicy backend rebuild -- that combination
    #    is itself rejected at construction. No GPU is needed to
    #    exercise this: the seam reads locality from the destination array's own type.
    # 3. Locality-agreeing pairs (a host destination under CpuSerial/CpuThreaded) are swept
    #    to exact values by the in-place iteration testsets, not by this one.
    @testset "Sweep guard refuses locality mismatches" begin
        v = zeros(4)
        @test_throws ArgumentError _sweep_for!(GpuKernel(), v, 1:4, identity)
        @test_throws ArgumentError _sweep_scatter_for!(
            GpuKernel(), (v,), 1:4, i -> (float(i),)
        )
        err = try
            _sweep_for!(GpuKernel(), v, 1:4, identity)
        catch e
            e
        end
        msg = sprint(showerror, err)
        @test occursin("destination array has host locality", msg)
        @test occursin("claims device locality", msg)
        @test occursin("GpuKernel", msg)

        # Reverse direction (device destination): a device-locality destination
        # under a CpuPolicy, with no GPU or KernelAbstractions involved -- the host-backed
        # `MockDeviceArray` of test/TestUtils.jl, which claims DeviceLocality(), is enough.
        v_dev = MockDeviceArray(zeros(4))
        @test_throws ArgumentError _sweep_for!(CpuSerial(), v_dev, 1:4, identity)
        err2 = try
            _sweep_for!(CpuSerial(), v_dev, 1:4, identity)
        catch e
            e
        end
        msg2 = sprint(showerror, err2)
        @test occursin("destination array has device locality", msg2)
        @test occursin("claims host locality", msg2)
        @test occursin("CpuSerial", msg2)
        @test !occursin("build this backend with a CpuPolicy", msg2)
        @test !occursin("build the backend with a CpuPolicy", msg2)
    end

    # Invariants tested:
    # 1. Trilinear form evaluation. ∑ u_i * v_i * w_i matches hand-calculated expected values.
    # 2. Annihilation. Any zero vector argument produces a zero result.
    # 3. Precision preservation. Float32 inputs produce Float32 outputs; mixed types promote correctly.
    # 4. Dimension checking. Mismatched vector lengths throw DimensionMismatch.
    # 5. Zero-allocation guarantee. Static arrays (SVector) execute with zero heap allocations.
    @testset "Weighted trilinear dot product" begin
        u = [1.0, 2.0, 3.0]
        v = [4.0, 5.0, 6.0]
        w = [2.0, 2.0, 2.0]

        result = _dot(u, _sw(v), w)
        expected = (1.0 * 4.0 * 2.0) + (2.0 * 5.0 * 2.0) + (3.0 * 6.0 * 2.0)
        @test result ≈ expected
        @test result ≈ 64.0

        # Annihilation with zero vectors
        u_zero = [0.0, 0.0, 0.0]
        @test _dot(u_zero, _sw(v), w) ≈ 0.0
        @test _dot(u, _sw(u_zero), w) ≈ 0.0
        @test _dot(u, _sw(v), u_zero) ≈ 0.0

        ones_vec = [1.0, 1.0, 1.0, 1.0]
        @test _dot(ones_vec, _sw(ones_vec), ones_vec) ≈ 4.0

        # Precision preservation and type promotion
        u_f32 = Float32[1.0, 2.0, 3.0]
        v_f32 = Float32[4.0, 5.0, 6.0]
        w_f32 = Float32[2.0, 2.0, 2.0]
        result_f32 = _dot(u_f32, _sw(v_f32), w_f32)
        @test result_f32 isa Float32
        @test result_f32 ≈ 64.0f0

        result_mixed = _dot(u_f32, _sw(v), w_f32)
        @test result_mixed isa Float64
        @test result_mixed ≈ 64.0

        @test _dot([2.0], _sw([3.0]), [4.0]) ≈ 24.0

        # Dimension mismatch detection
        @test_throws DimensionMismatch _dot([1.0, 2.0], _sw([1.0, 2.0, 3.0]), [1.0, 2.0])

        # Zero allocations on static arrays
        sv_u = SVector(1.0, 2.0, 3.0)
        sv_v = SVector(4.0, 5.0, 6.0)
        sv_w = SVector(2.0, 2.0, 2.0)
        @test _dot(sv_u, _sw(sv_v), sv_w) ≈ 64.0
        @test_allocs _dot(sv_u, _sw(sv_v), sv_w)

        n = 100
        u_large = collect(1.0:n)
        v_large = ones(n)
        w_large = fill(2.0, n)
        result_large = _dot(u_large, _sw(v_large), w_large)
        expected_large = 2.0 * sum(1:n)
        @test result_large ≈ expected_large
    end

    # Invariants tested:
    # 1. Sequential mutation across 1D linear index ranges and Cartesian index collections.
    # 2. Sub-range execution leaves untouched elements unmodified.
    @testset "Serial in-place iteration" begin
        n = 10
        v = zeros(n)
        idxs = 1:n

        f = i -> Float64(i^2)
        _serial_for!(v, idxs, f)
        @test v == [Float64(i^2) for i in 1:n]

        # Partial range iteration
        v2 = ones(n)
        idxs_partial = 3:7
        f2 = i -> Float64(i * 10)
        _serial_for!(v2, idxs_partial, f2)
        @test v2[1:2] == [1.0, 1.0]
        @test v2[3:7] == [30.0, 40.0, 50.0, 60.0, 70.0]
        @test v2[8:10] == [1.0, 1.0, 1.0]

        # Cartesian index iteration
        A = zeros(3, 4)
        cart_idxs = CartesianIndices(A)
        f3 = idx -> Float64(idx[1] + idx[2])
        _serial_for!(A, cart_idxs, f3)
        for i in 1:3, j in 1:4

            @test A[i, j] ≈ Float64(i + j)
        end

        # Zero allocations during serial iteration on preallocated buffer
        v_alloc = zeros(10)
        @test_allocs _serial_for!(v_alloc, 1:10, f)
    end

    # Invariants tested:
    # 1. Serial() and Parallel() policies produce mathematically identical array mutations.
    # 2. Multidimensional CartesianIndices work consistently under both policies.
    @testset "Threaded in-place iteration" begin
        for policy in (Serial(), Parallel())
            n = 100
            v = zeros(n)
            idxs = 1:n

            f = i -> Float64(i^2)
            _sweep_for!(policy, v, idxs, f)
            @test v == [Float64(i^2) for i in 1:n]

            v2 = ones(n)
            idxs_partial = 10:50
            f2 = i -> Float64(i * 2)
            _sweep_for!(policy, v2, idxs_partial, f2)
            @test v2[1:9] == ones(9)
            @test v2[10:50] == [Float64(i * 2) for i in 10:50]
            @test v2[51:100] == ones(50)

            B = zeros(10, 10)
            cart_idxs = CartesianIndices(B)
            f3 = idx -> Float64(idx[1] * idx[2])
            _sweep_for!(policy, B, cart_idxs, f3)
            for i in 1:10, j in 1:10

                @test B[i, j] ≈ Float64(i * j)
            end
        end

        # Zero allocations during Serial() policy execution
        v_serial_alloc = zeros(100)
        f_alloc = i -> Float64(i^2)
        @test_allocs _sweep_for!(Serial(), v_serial_alloc, 1:100, f_alloc)
    end

    # Invariants tested:
    # 1. Trilinear form restricted to indices in support of BitVector mask.
    # 2. 64-bit chunk bit-scanning accurately identifies active bit indices.
    # 3. All-true mask matches unmasked _dot.
    # 4. All-false mask produces exact zero.
    # 5. Length mismatches between vectors or between vector and mask raise DimensionMismatch.
    # 6. Allocation-free evaluation on static arrays.
    @testset "Masked dot product" begin
        u = [1.0, 2.0, 3.0, 4.0]
        v = [2.0, 3.0, 4.0, 5.0]
        w = [0.5, 1.0, 1.5, 2.0]

        # Mask selecting indices 2 and 4
        mask = BitVector([false, true, false, true])
        expected = (2.0 * 3.0 * 1.0) + (4.0 * 5.0 * 2.0)
        @test _dot_masked(u, _sw(v), w, mask) ≈ expected

        # Boundary cases: all-true and all-false masks
        mask_all = trues(4)
        @test _dot_masked(u, _sw(v), w, mask_all) ≈ _dot(u, _sw(v), w)

        mask_none = falses(4)
        @test _dot_masked(u, _sw(v), w, mask_none) == 0.0

        # Dimension validation
        @test_throws DimensionMismatch _dot_masked([1.0], _sw([1.0, 2.0]), [1.0], mask_all)
        @test_throws DimensionMismatch _dot_masked(u, _sw(v), w, BitVector([true, false]))

        # Static array evaluation and zero-allocation guarantee
        sv_u = SVector(1.0, 2.0, 3.0, 4.0)
        sv_v = SVector(2.0, 3.0, 4.0, 5.0)
        sv_w = SVector(0.5, 1.0, 1.5, 2.0)
        @test _dot_masked(sv_u, _sw(sv_v), sv_w, mask) ≈ expected
        @test_allocs _dot_masked(sv_u, _sw(sv_v), sv_w, mask)
    end

    # `MarkedIndices` is the one bit-walk `_dot_masked` above and
    # `_each_marked` (form/dirichlet_constraints.jl) both call, rather than each keeping its
    # own copy. Checked directly here, past a single 64-bit chunk, since the masks above are
    # all short enough to never exercise the chunk-skipping loop or the chunk-boundary
    # bit-index arithmetic at all.
    @testset "MarkedIndices" begin
        @test collect(MarkedIndices(falses(200))) == Int[]

        mask = falses(200)
        set_bits = [1, 5, 63, 64, 65, 127, 128, 129, 199, 200]
        mask[set_bits] .= true
        @test collect(MarkedIndices(mask)) == set_bits

        # A nonzero offset shifts every yielded index, as consulting a composite leaf's own
        # mask at its position in the global vector needs.
        @test collect(MarkedIndices(mask, 1000)) == set_bits .+ 1000

        # A mask whose length isn't a multiple of 64: the padding bits of the final chunk
        # must be zero (a `BitVector` invariant), so the walk must not yield past `length(mask)`.
        odd_mask = falses(70)
        odd_mask[[3, 70]] .= true
        @test collect(MarkedIndices(odd_mask)) == [3, 70]

        # Allocation-free: the whole point of walking chunks instead of `findall`.
        count_bits(m) = (
            n = 0;
            for _ in MarkedIndices(m)
                n += 1
            end;
            n
        )
        @test_allocs count_bits(mask)
    end

    # Invariants tested:
    # 1. _write_components! unrolls via recursion on tuple types without allocations.
    # 2. _sweep_scatter_for! scatters multi-component kernel evaluations in a single pass.
    # 3. Serial() and Parallel() execution policies yield identical results.
    @testset "Component scattering" begin
        a = zeros(3)
        b = zeros(3)
        c = zeros(3)
        _write_components!((a, b, c), (10.0, 20.0, 30.0), 2)
        @test a[2] == 10.0
        @test b[2] == 20.0
        @test c[2] == 30.0
        @test _write_components!((), (), 1) === nothing

        # Zero allocations during component unpacking
        targets = (zeros(3), zeros(3), zeros(3))
        vals = (10.0, 20.0, 30.0)
        @test_allocs _write_components!(targets, vals, 2)

        for policy in (Serial(), Parallel())
            n = 50
            m1 = zeros(n)
            m2 = zeros(n)
            g = i -> (Float64(i), Float64(2i))
            _sweep_scatter_for!(policy, (m1, m2), 1:n, g)
            @test m1 == [Float64(i) for i in 1:n]
            @test m2 == [Float64(2i) for i in 1:n]
        end

        # Zero allocations during Serial() component scattering
        scatter_targets = (zeros(50), zeros(50))
        g_scatter = i -> (Float64(i), Float64(2i))
        @test_allocs _sweep_scatter_for!(Serial(), scatter_targets, 1:50, g_scatter)
    end

    # Invariants tested (#459):
    # 1. A CpuThreaded() scatter of a tuple-valued closure equals the CpuSerial() scatter.
    # 2. Closure kernels reached through a dynamic call (a loop over policies, the seams
    #    with an explicit locality, a linear range or a CartesianIndices) never compile a
    #    sweep helper with a `Function` kernel: every wrapper takes the kernel as a type
    #    parameter. Only compiled instances count; code-less ones come from inference and
    #    the pkgimage. It is not thread-gated, since the widening happens at one thread too.
    @testset "Sweeps specialise on the kernel (#459)" begin
        n = 64
        g = i -> (Float64(i), Float64(2i))
        a_t, b_t = zeros(n), zeros(n)
        a_s, b_s = zeros(n), zeros(n)
        _sweep_scatter_for!(CpuThreaded(), (a_t, b_t), 1:n, g)
        _sweep_scatter_for!(CpuSerial(), (a_s, b_s), 1:n, g)
        @test a_t == a_s == Float64.(1:n)
        @test b_t == b_s == Float64.(2 .* (1:n))

        v = zeros(n)
        Bramble._threaded_for!(v, 1:n, i -> Float64(i))
        @test v == Float64.(1:n)

        for policy in (CpuSerial(), CpuThreaded())
            w = zeros(n)
            _sweep_for!(policy, w, 1:n, i -> 2.0i)
            @test w == 2.0 .* (1:n)
            w = zeros(n)
            _sweep_for!(Bramble.HostLocality(), policy, w, 1:n, i -> 3.0i)
            @test w == 3.0 .* (1:n)
            M = zeros(4, 4)
            _sweep_for!(policy, M, CartesianIndices(M), I -> Float64(I[1] * I[2]))
            @test M == [Float64(i * j) for i in 1:4, j in 1:4]
            c, d = zeros(n), zeros(n)
            _sweep_scatter_for!(policy, (c, d), 1:n, i -> (1.0i, 3.0i))
            @test c == 1.0 .* (1:n) && d == 3.0 .* (1:n)
            c, d = zeros(n), zeros(n)
            _sweep_scatter_for!(Bramble.HostLocality(), policy, (c, d), 1:n, i -> (2.0i, 3.0i))
            @test c == 2.0 .* (1:n) && d == 3.0 .* (1:n)
        end

        helpers = (_sweep_for!, _sweep_scatter_for!, Bramble._threaded_for!,
            Bramble._static_for!, _serial_for!, Bramble._threaded_scatter_for!,
            Bramble._static_scatter_for!, Bramble._serial_scatter_for!,
            Bramble._threaded_axis_for!, Bramble._static_bands!, Bramble._serial_bands!,
            Bramble._static_or_serial, Bramble._static_or_serial_out)
        widened = [mi.specTypes for fn in helpers for m in methods(fn)
                   for mi in Base.specializations(m)
                   if mi !== nothing && isdefined(mi, :cache) &&
                          Function in Base.unwrap_unionall(mi.specTypes).parameters]
        @test isempty(widened)
    end

    # Invariants tested:
    # 1. `_last_axis_chunks` splits the last axis into contiguous blocks, the remainder on
    #    the first blocks, a stride kept, and `firstindex`/`lastindex` bracket the blocks.
    # 2. Walked in order, the blocks visit exactly the points of the whole range.
    @testset "Last-axis chunks" begin
        idxs = CartesianIndices((2:4, 1:2:9))
        c = Bramble._last_axis_chunks(idxs, 3)
        @test length(c) == 3
        @test firstindex(c) == 1
        @test lastindex(c) == 3
        # five last-axis values over three blocks: sizes 2, 2, 1
        @test c[firstindex(c)] == CartesianIndices((2:4, 1:2:3))
        @test c[2] == CartesianIndices((2:4, 5:2:7))
        @test c[lastindex(c)] == CartesianIndices((2:4, 9:9))
        @test reduce(vcat, [vec(collect(c[k])) for k in firstindex(c):lastindex(c)]) ==
              vec(collect(idxs))
        # more blocks than last-axis values: clamped to one block per value
        @test lastindex(Bramble._last_axis_chunks(idxs, 50)) == 5
    end

    # Invariants tested:
    # 1. `_band_range` cuts any integer range, ascending or descending, signed or unsigned,
    #    into slabs that keep its step and, walked in order, visit exactly its points.
    # 2. Slab lengths differ by at most one, the remainder on the first slabs.
    # 3. A descending `StepRange{UInt64,Int64}` (whose `length` is a `UInt64`) keeps its
    #    negative step: indexing it by a `UnitRange{UInt64}` corrupts the step in Base.
    @testset "Band ranges of any integer range" begin
        axes_ = (1:9, Base.OneTo(7), 9:-1:1, 9:-2:1, 1:-1:2, UInt(1):UInt(9),
            UInt(9):-1:UInt(1), UInt(9):-2:UInt(1), Int32(9):Int32(-1):Int32(1),
            UInt8(9):Int8(-1):UInt8(1))
        for ax in axes_, nbands in 1:4

            bands = [Bramble._band_range(ax, nbands, b) for b in 1:nbands]
            @test reduce(vcat, collect.(bands)) == collect(ax)
            @test all(band -> length(band) < 2 || step(band) == step(ax), bands)
            @test issorted(length.(bands); rev = true)
            @test maximum(length, bands) - minimum(length, bands) <= 1
        end
        @test Bramble._band_range(UInt(9):-1:UInt(1), 2, 1) == UInt(9):-1:UInt(5)
    end

    # Invariants tested:
    # 1. A `CpuThreaded` scatter called from inside a user's `Threads.@threads` loop takes
    #    the serial fallback (`_serial_scatter_for!`) and writes what a hand loop writes, on a
    #    strided index set, leaving the other entries untouched.
    @testset "Scatter inside a threaded region" begin
        idxs = 2:3:20
        g = i -> (Float64(i)^2, -Float64(i))
        ref1, ref2 = fill(7.0, 20), fill(7.0, 20)
        for i in idxs
            ref1[i] = Float64(i)^2
            ref2[i] = -Float64(i)
        end
        outs = Vector{Any}(undef, 2 * Threads.nthreads())
        Threads.@threads for k in eachindex(outs)
            m1, m2 = fill(7.0, 20), fill(7.0, 20)
            _sweep_scatter_for!(CpuThreaded(), (m1, m2), idxs, g)
            outs[k] = (m1, m2)
        end
        @test all(o -> o == (ref1, ref2), outs)
    end

    # Invariants tested:
    # 1. `MarkedIndicesUnion` yields the sorted union of its masks' set bits across 64-bit
    #    chunk boundaries, each index once, and nothing for empty masks.
    # 2. It declares an unknown size and `Int` elements.
    # 3. The masked dot over a union sums exactly the union's entries (hand-written sum), under
    #    `CpuSerial` and through the policy-dispatched entry, and refuses a length mismatch.
    # 4. Masks of unequal lengths are refused at construction, not read past their words.
    @testset "Union of marker masks" begin
        n = 150
        m1, m2 = falses(n), falses(n)
        m1[[1, 64, 65]] .= true
        m2[[64, 130, 150]] .= true
        U = MarkedIndicesUnion((m1, m2))
        @test collect(U) == [1, 64, 65, 130, 150]
        @test collect(MarkedIndicesUnion((falses(n), falses(n)))) == Int[]
        # Against `findall` on the materialized union, with set bits on both sides of every
        # word boundary and a last partial word, for two and three masks.
        let n = 200, m1 = falses(200), m2 = falses(200), m3 = falses(200)
            m1[[3, 63, 64, 65, 190]] .= true
            m2[[1, 64, 128, 129, 200]] .= true
            m3[[64, 127, 192, 193]] .= true
            @test collect(MarkedIndicesUnion((m1, m2))) == findall(m1 .| m2)
            @test collect(MarkedIndicesUnion((m1, m2, m3))) == findall(m1 .| m2 .| m3)
            @test collect(MarkedIndicesUnion((m1,))) == findall(m1)
            # A shorter later mask would be read past its last word (it once iterated to 161).
            @test_throws DimensionMismatch MarkedIndicesUnion((trues(130), trues(64)))
            @test_throws DimensionMismatch MarkedIndicesUnion((trues(200), trues(1)))
        end
        @test Base.IteratorSize(typeof(U)) === Base.SizeUnknown()
        @test eltype(typeof(U)) === Int

        u = [sin(0.1 * i) + 2.0 for i in 1:n]
        v = [1.0 + 0.01 * i^2 for i in 1:n]
        w = [0.5 + 0.25 * isodd(i) for i in 1:n]
        hand = 0.0
        for i in (1, 64, 65, 130, 150)
            hand += u[i] * v[i] * w[i]
        end
        @test _dot_masked(u, _sw(v), w, U) ≈ hand
        @test _dot_masked(CpuSerial(), u, _sw(v), w, U) ≈ hand
        @test _dot_masked(u, _sw(v), w, U) isa Float64
        err = try
            _dot_masked(u[1:(n - 1)], _sw(v), w, U)
            nothing
        catch e
            e
        end
        @test err isa DimensionMismatch
        @test occursin("($(n - 1), $n, $n, $n)", sprint(showerror, err))
    end

    # Invariants tested:
    # 1. The policy-keyed reduction methods give the hand-written sums, for `_dot` and for
    #    `_dot_masked` with a `BitVector` and a union mask.
    # 2. No reduction method is keyed on a locality: each policy has its own method, and a
    #    locality in the policy slot is a `MethodError`.
    # 3. The device reductions (`sum` of a broadcast, the mask copied next to `u`) run on any
    #    `AbstractVector`, so on host storage they match the hand-written sums too, and refuse
    #    mismatched lengths.
    @testset "Policy-keyed reductions" begin
        H, D = Bramble.HostLocality(), Bramble.DeviceLocality()
        n = 70
        u = [1.0 + 0.3 * i for i in 1:n]
        v = [cos(0.2 * i) for i in 1:n]
        w = [1.0 / i for i in 1:n]
        bits = falses(n)
        bits[[2, 33, 64, 65, 70]] .= true
        other = falses(n)
        other[[3, 65]] .= true
        U = MarkedIndicesUnion((bits, other))
        full = 0.0
        for i in 1:n
            full += u[i] * v[i] * w[i]
        end
        masked = 0.0
        for i in (2, 33, 64, 65, 70)
            masked += u[i] * v[i] * w[i]
        end
        unioned = masked + u[3] * v[3] * w[3]

        for policy in (CpuSerial(), CpuThreaded())
            @test _dot(policy, u, _sw(v), w) ≈ full
            @test _dot_masked(policy, u, _sw(v), w, bits) ≈ masked
            @test _dot_masked(policy, u, _sw(v), w, U) ≈ unioned
        end

        # Each policy owns its method: none takes a locality, and none is a catch-all on
        # `ExecutionPolicy`.
        V = Vector{Float64}
        for P in (Bramble.CpuSerial, Bramble.CpuThreaded, Bramble.CpuPolyester,
            Bramble.CpuThreadTeams)
            @test which(_dot_masked, Tuple{P, V, V, V, BitVector}).sig.parameters[2] === P
        end
        for P in (Bramble.CpuSerial, Bramble.CpuThreaded, Bramble.CpuPolyester)
            @test which(_dot, Tuple{P, V, V, V}).sig.parameters[2] === P
        end
        for f in (_dot, _dot_masked), m in methods(f)

            @test !(Base.unwrap_unionall(m.sig).parameters[2] <: Bramble.Locality)
        end
        @test_throws MethodError _dot(D, CpuSerial(), u, _sw(v), w)
        @test_throws MethodError _dot(H, GpuKernel(), u, _sw(v), w)
        @test_throws MethodError _dot_masked(D, CpuSerial(), u, _sw(v), w, bits)
        @test_throws MethodError _dot_masked(H, GpuKernel(), u, _sw(v), w, bits)

        # GpuKernel() derives DeviceLocality() from itself and reaches the device methods.
        @test _dot(GpuKernel(), u, _sw(v), w) ≈ full
        @test _dot_masked(GpuKernel(), u, _sw(v), w, bits) ≈ masked
        @test _dot_masked(GpuKernel(), u, _sw(v), w, U) ≈ unioned
        @test_throws DimensionMismatch _dot(GpuKernel(), u[1:3], _sw(v), w)
        @test_throws DimensionMismatch _dot_masked(GpuKernel(), u, _sw(v[1:3]), w, bits)
        @test_throws DimensionMismatch _dot_masked(GpuKernel(), u, _sw(v), w[1:3], U)
    end

    # The CpuPolyester and GpuPolicy hooks error, naming what to load, when their extension is
    # absent. The test environment can load Polyester (test/ext/polyester_ext.jl), and a later
    # file asserts it is not loaded (test/space/inner_product.jl), so a child process on the
    # root project, where neither Polyester nor KernelAbstractions is available, runs them.
    # `Base.julia_cmd()` carries this process's coverage flag, so its hits count.
    # Invariants tested:
    # 1. Each CpuPolyester sweep, scatter and reduction stops at its `_batch_*` hook with the
    #    ArgumentError naming Polyester and the hook.
    # 2. A device destination under GpuKernel() reaches `_gpu_for!`/`_gpu_scatter_for!`, which
    #    without KernelAbstractions stop with the ArgumentError naming the missing sweep.
    @testset "Hooks without extensions (child)" begin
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
        u = [1.0, 2.0, 3.0]
        mask = BitVector([true, false, true])
        calls = (
            "sweep" => () -> B._sweep_for!(B.CpuPolyester(), zeros(3), 1:3, float),
            "sweep_cartesian" => () -> B._sweep_for!(B.CpuPolyester(), zeros(2, 3),
                CartesianIndices((2, 3)), I -> 1.0),
            "scatter" => () -> B._sweep_scatter_for!(B.CpuPolyester(), (zeros(3),), 1:3,
                i -> (1.0,)),
            "dot" => () -> B._dot(B.CpuPolyester(), u, u, u),
            "dot_masked" => () -> B._dot_masked(B.CpuPolyester(), u, u, u,
                mask),
            "gpu_sweep" => () -> B._sweep_for!(B.GpuKernel(), FakeDev(zeros(3)), 1:3, float),
            "gpu_scatter" => () -> B._sweep_scatter_for!(B.GpuKernel(), (FakeDev(zeros(3)),),
                1:3, i -> (1.0,)),
        )
        println("POLYESTER_LOADED ", Base.get_extension(B, :BramblePolyesterExt) !== nothing)
        for (name, f) in calls
            try
                f()
                println(name, " RETURNED")
            catch e
                println(name, " ", nameof(typeof(e)), " ", replace(e.msg, '\\n' => ' '))
            end
        end
        """
        root = pkgdir(Bramble)
        cmd = `$(Base.julia_cmd()) --project=$root --startup-file=no --threads=1 -e $code`
        out = Dict(
            (p = split(l, ' '; limit = 2); p[1] => p[2])
        for l in split(readchomp(pipeline(cmd; stderr = devnull)), '\n')
        )
        @test out["POLYESTER_LOADED"] == "false"
        for (name, hook) in (("sweep", "_batch_for!"), ("sweep_cartesian", "_batch_axis_for!"),
            ("scatter", "_batch_scatter_for!"), ("dot", "_batch_dot"),
            ("dot_masked", "_batch_dot_masked"))
            @test startswith(out[name], "ArgumentError CpuPolyester requires Polyester.jl")
            @test occursin("before calling $hook under", out[name])
        end
        for name in ("gpu_sweep", "gpu_scatter")
            @test startswith(out[name], "ArgumentError execution policy")
            @test occursin("GpuKernel is a GpuPolicy", out[name])
            @test occursin("no device sweep is loaded", out[name])
        end
    end

    # Invariants tested:
    # 1. Return types are completely inferred by compiler for _dot and _dot_masked.
    @testset "Type stability" begin
        u = [1.0, 2.0, 3.0]
        v = [4.0, 5.0, 6.0]
        w = [2.0, 2.0, 2.0]
        mask = BitVector([true, false, true])
        @inferred _dot(u, _sw(v), w)
        @inferred _dot_masked(u, _sw(v), w, mask)
    end
end

end # module UtilsLinearAlgebraTests
