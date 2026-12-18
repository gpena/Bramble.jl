module FormSymmetrizeTests

using Test
using Bramble
using SparseArrays
using LinearAlgebra: issymmetric
using Bramble: D₋ₓ, index_in_marker, inner₊ₓ, set_points!
using Supposition
using ..TestUtils: WITH_SLOW_TESTS, POSITIVE_H_KW
using ..TestUtils: _tri, _nonuniform_points

# Symmetrizing the constrained system.
#
# `dirichlet_bc!` zeros the marked *rows* and puts one on the diagonal, which destroys the
# symmetry of an operator that had it. `symmetrize!` restores it by eliminating the marked
# *columns* into the right-hand side. The pair is what lets a symmetric assembled operator
# stay symmetric under constraints, which is what a Cholesky factorization needs; the
# ordering matters: between the two calls the matrix is not symmetric.
#
# Two things this file pins that were wrong or absent:
#
#   - `symmetrize!` had no `CompositeGridSpace` method at all, while `dirichlet_bc!` did. A
#     coupled system met a MethodError on one and not the other, though a system is rarely
#     constrained by one and not the other.
#   - the dense path called `findall(mask)` to list the marked indices, allocating a vector
#     that grows with the boundary. Both paths now walk the mask's set bits.

@testset "Symmetrizing constraints" begin
    Ωₕ = mesh(
        domain(interval(0.0, 1.0) × interval(0.0, 1.0), :bottom => :bottom, :top => :top),
        (6, 6),
        (true, true)
    )
    Wₕ = gridspace(Ωₕ)
    Vₕ = gridspace(Ωₕ, Val(3))
    n = ndofs(Wₕ)

    @testset "Symmetry restoration" begin
        A = _tri(n)
        F = collect(1.0:n)
        @test issymmetric(A)

        @test dirichlet_bc!(A, Ωₕ, :bottom) === A
        @test !issymmetric(A)              # rows zeroed, columns untouched

        @test symmetrize!(A, F, Ωₕ, :bottom) === nothing
        @test issymmetric(A)
    end

    @testset "Constrained solve values" begin
        # the unmarked neighbours lie above the marked indices for `bottom` and below
        # them for `top`, so the elimination has to reach rows on both sides
        for label in (:bottom, :top)
            A0, F0 = _tri(n), collect(1.0:n)
            Abc = copy(A0)
            dirichlet_bc!(Abc, Ωₕ, label)
            A, F = copy(Abc), copy(F0)
            symmetrize!(A, F, Ωₕ, label)

            x = A \ F
            marked = index_in_marker(Ωₕ, label)
            @test any(marked)                  # the test is not vacuous
            for i in 1:n
                marked[i] && @test x[i] ≈ F[i]
            end
            # the row-constrained system is the oracle: eliminating the columns moves
            # their values into F and leaves the solution where it was
            @test x ≈ Abc \ F0
            @test F[marked] == F0[marked]
            @test F[.!marked] ≈ F0[.!marked] - A0[.!marked, marked] * F0[marked]
            @test F[.!marked] != F0[.!marked]  # the elimination moved something
        end
    end

    @testset "Dense & sparse agreement" begin
        As, Fs = _tri(n), collect(1.0:n)
        Ad, Fd = Matrix(_tri(n)), collect(1.0:n)
        for (A, F) in ((As, Fs), (Ad, Fd))
            dirichlet_bc!(A, Ωₕ, :bottom)
            symmetrize!(A, F, Ωₕ, :bottom)
        end
        @test Ad == Matrix(As)
        @test Fd == Fs
    end

    @testset "Composite block equivalence" begin
        Av = blockdiag(_tri(n), _tri(n), _tri(n))
        Fv = repeat(collect(1.0:n), 3)
        dirichlet_bc!(Av, Vₕ, :bottom)
        symmetrize!(Av, Fv, Vₕ, :bottom)

        As, Fs = _tri(n), collect(1.0:n)
        dirichlet_bc!(As, Ωₕ, :bottom)
        symmetrize!(As, Fs, Ωₕ, :bottom)

        for k in 0:2
            r = (k * n + 1):((k + 1) * n)
            @test Av[r, r] == As
            @test Fv[r] == Fs
        end
        @test issymmetric(Av)
        # the leaves are independent: nothing leaked across the block boundary
        @test all(iszero, Av[1:n, (n + 1):(2n)])
        @test all(iszero, Av[(n + 1):(2n), 1:n])
    end

    # Multiple labels at once match applying them sequentially.
    @testset "composite: labels at once (#334)" begin
        # `dirichlet_bc!`/`symmetrize!` on a `CompositeGridSpace` combine every label into
        # one mask per leaf and sweep once, instead of once per label
        # (gpena/Bramble.jl#334). The oracle is that combining changes nothing: applying
        # `:bottom, :top` together has to equal applying them one at a time.
        Av, Fv = blockdiag(_tri(n), _tri(n), _tri(n)), repeat(collect(1.0:n), 3)
        dirichlet_bc!(Av, Vₕ, :bottom, :top)
        symmetrize!(Av, Fv, Vₕ, :bottom, :top)
        @test issymmetric(Av)

        As, Fs = blockdiag(_tri(n), _tri(n), _tri(n)), repeat(collect(1.0:n), 3)
        dirichlet_bc!(As, Vₕ, :bottom)
        dirichlet_bc!(As, Vₕ, :top)
        symmetrize!(As, Fs, Vₕ, :bottom)
        symmetrize!(As, Fs, Vₕ, :top)

        @test Av == As
        @test Fv == Fs

        # Dense agrees with sparse.
        Avd, Fvd = Matrix(blockdiag(_tri(n), _tri(n), _tri(n))), repeat(collect(1.0:n), 3)
        dirichlet_bc!(Avd, Vₕ, :bottom, :top)
        symmetrize!(Avd, Fvd, Vₕ, :bottom, :top)
        @test Avd == Matrix(Av)
        @test Fvd == Fv

        # A corner shared by two labels: `symmetrize!`'s docstring reasons that combining
        # is safe because `dirichlet_bc!` has already zeroed every marked row off its
        # diagonal, so no marked index's elimination can read a value another marked
        # index's elimination wrote. Pin that on a mesh where the labels actually overlap,
        # not just where they happen not to.
        Ωo = mesh(
            domain(
                interval(0.0, 1.0) × interval(0.0, 1.0), :bottom => :bottom, :left => :left
            ),
            (5, 5),
            (true, true)
        )
        Vo = gridspace(Ωo, Val(2))
        no_leaf = ndofs(gridspace(Ωo))
        bottom_o = index_in_marker(Ωo, :bottom)
        left_o = index_in_marker(Ωo, :left)
        @test any(bottom_o .& left_o)      # the (0,0) corner is marked by both

        Ao, Fo = blockdiag(_tri(no_leaf), _tri(no_leaf)), repeat(collect(1.0:no_leaf), 2)
        dirichlet_bc!(Ao, Vo, :bottom, :left)
        symmetrize!(Ao, Fo, Vo, :bottom, :left)
        @test issymmetric(Ao)

        Aos, Fos = blockdiag(_tri(no_leaf), _tri(no_leaf)), repeat(collect(1.0:no_leaf), 2)
        dirichlet_bc!(Aos, Vo, :bottom)
        dirichlet_bc!(Aos, Vo, :left)
        symmetrize!(Aos, Fos, Vo, :bottom)
        symmetrize!(Aos, Fos, Vo, :left)
        @test Ao == Aos
        @test Fo == Fos

        # Restricted to a subset of leaves: combining still matches sequential, and the
        # untouched leaf (2) stays as it was.
        Ac0 = blockdiag(_tri(n), _tri(n), _tri(n))
        Ac = copy(Ac0)
        dirichlet_bc!(Ac, Vₕ, :bottom, :top; components = (1, 3))

        Acs = copy(Ac0)
        dirichlet_bc!(Acs, Vₕ, :bottom; components = (1, 3))
        dirichlet_bc!(Acs, Vₕ, :top; components = (1, 3))
        @test Ac == Acs
        @test Ac[1:n, :] != Ac0[1:n, :]
        @test Ac[(n + 1):(2n), :] == Ac0[(n + 1):(2n), :]
    end

    @testset "Nested leaf offsets" begin
        # a composite of composites must still see each leaf at its own offset
        inner = gridspace(Ωₕ, Val(2))
        nested = Bramble.CompositeGridSpace((Wₕ, inner, Wₕ))
        flat = gridspace(Ωₕ, Val(4))
        @test ndofs(nested) == ndofs(flat) == 4n

        An = blockdiag(ntuple(_ -> _tri(n), 4)...)
        Af = copy(An)
        Fn, Ff = repeat(collect(1.0:n), 4), repeat(collect(1.0:n), 4)

        dirichlet_bc!(An, nested, :bottom)
        symmetrize!(An, Fn, nested, :bottom)
        dirichlet_bc!(Af, flat, :bottom)
        symmetrize!(Af, Ff, flat, :bottom)
        @test An == Af
        @test Fn == Ff
    end

    @testset "Multiple & zero labels" begin
        A2, F2 = _tri(n), collect(1.0:n)
        dirichlet_bc!(A2, Ωₕ, :bottom, :top)
        symmetrize!(A2, F2, Ωₕ, :bottom, :top)
        @test issymmetric(A2)

        # applying them one at a time is the same as both at once
        A1, F1 = _tri(n), collect(1.0:n)
        dirichlet_bc!(A1, Ωₕ, :bottom)
        dirichlet_bc!(A1, Ωₕ, :top)
        symmetrize!(A1, F1, Ωₕ, :bottom)
        symmetrize!(A1, F1, Ωₕ, :top)
        @test A1 == A2
        @test F1 ≈ F2

        # no labels changes nothing
        A0, F0 = _tri(n), collect(1.0:n)
        Abefore, Fbefore = copy(A0), copy(F0)
        symmetrize!(A0, F0, Ωₕ)
        @test A0 == Abefore
        @test F0 == Fbefore
    end

    # dirichlet_bc! then symmetrize! preserves stored zeros.
    @testset "bc then symmetrize!: stored zeros" begin
        Ae, Fe = _tri(n), collect(1.0:n)
        dirichlet_bc!(Ae, Ωₕ, :bottom)
        symmetrize!(Ae, Fe, Ωₕ, :bottom)

        # the stored zeros stay stored: the sparsity pattern is the stencil's, and is not
        # allowed to start depending on the boundary data. This is why the `dropzeros`
        # option was removed rather than defaulted off.
        @test nnz(Ae) == nnz(_tri(n))
        @test count(iszero, nonzeros(Ae)) > 0
    end

    @testset "Diagonal preservation" begin
        # The diagonal is written where the sweep finds it rather than through
        # `A[i, i] = one(T)` afterwards, which would binary search the column for an entry
        # the loop has just walked past. Both paths have to end up in the same place.
        A, F = _tri(n), collect(1.0:n)
        dirichlet_bc!(A, Ωₕ, :bottom)          # leaves a stored diagonal
        symmetrize!(A, F, Ωₕ, :bottom)
        marked = index_in_marker(Ωₕ, :bottom)
        @test all(A[i, i] == 1.0 for i in 1:n if marked[i])

        # a matrix that stores no diagonal at all: the fallback has to supply it
        B = spzeros(n, n)
        for j in 1:n
            B[mod1(j + 1, n), j] = 2.0
        end
        @test !any(B[i, i] != 0 for i in 1:n if marked[i])
        symmetrize!(B, collect(1.0:n), Ωₕ, :bottom)
        @test all(B[i, i] == 1.0 for i in 1:n if marked[i])
    end

    @testset "Homogeneous conditions" begin
        # A zero boundary value contributes nothing to F, so the elimination is skipped:
        # worth about 12% on the conditions that are most common. The result must not
        # depend on which branch was taken.
        Az, Fz = _tri(n), zeros(n)
        dirichlet_bc!(Az, Ωₕ, :bottom)
        symmetrize!(Az, Fz, Ωₕ, :bottom)
        @test issymmetric(Az)
        @test all(iszero, Fz)

        # the matrix is the same one an inhomogeneous condition produces: only F differs
        An, Fn = _tri(n), collect(1.0:n)
        dirichlet_bc!(An, Ωₕ, :bottom)
        symmetrize!(An, Fn, Ωₕ, :bottom)
        @test Az == An
    end

    @testset "Interface types" begin
        # All three entry points now accept all three, which they did not: `symmetrize!`
        # was the one that rejected a `ScalarGridSpace`, so `dirichlet_bc!(A, Wₕ, :bottom)`
        # worked while `symmetrize!(A, F, Wₕ, :bottom)` was a MethodError (for two calls
        # that are almost always written together).
        bcs = dirichlet_constraints(Ωₕ, :bottom => (x -> 7.0))
        for (holder, nd) in ((Ωₕ, n), (Wₕ, n), (Vₕ, ndofs(Vₕ)))
            A = blockdiag(ntuple(_ -> _tri(n), nd ÷ n)...)
            F = ones(nd)
            dirichlet_bc!(A, holder, :bottom)
            symmetrize!(A, F, holder, :bottom)
            @test issymmetric(A)

            v = zeros(nd)
            dirichlet_bc!(v, holder, bcs, :bottom)
            @test any(==(7.0), v)
        end

        # a scalar space and its mesh give the same answer
        Aw, Fw = _tri(n), ones(n)
        Am, Fm = _tri(n), ones(n)
        symmetrize!(Aw, Fw, Wₕ, :bottom)
        symmetrize!(Am, Fm, Ωₕ, :bottom)
        @test Aw == Am
        @test Fw == Fm
    end

    @testset "Constraint method sharing" begin
        # `tb(t)` is a `DomainMarkers` like `tb`, and `dirichlet_bc!` writes its values at t.
        tb = dirichlet_constraints(
            Ωₕ, interval(0.0, 1.0), :bottom => ((x, t) -> t * x[1] + 1)
        )
        ev = tb(0.5)

        v = zeros(n)
        dirichlet_bc!(v, Ωₕ, ev, :bottom)
        marked = index_in_marker(Ωₕ, :bottom)
        pts = [Bramble.point(Ωₕ, Bramble.indices(Ωₕ)[i]) for i in 1:n if marked[i]]
        vals = v[marked]
        @test !isempty(pts)
        @test all(vals[k] ≈ 0.5 * pts[k][1] + 1 for k in eachindex(pts))
    end

    @testset "Zero allocations" begin
        # It runs once per step of a time loop. The dense path used to allocate a
        # `findall` vector that grew with the boundary; both paths now walk the mask's set
        # bits, which also does work proportional to what is marked rather than to the
        # whole grid. Measured inside a function on concrete locals: read from a
        # non-const global the arguments box at the call boundary.
        #
        # Each cell is the least of three warm calls: a real per-call allocation shows in
        # all three, a GC or compile event lands in one of them.
        function _min_bytes(f, args...)
            f(args...)
            return minimum(ntuple(_ -> @allocated(f(args...)), 3))
        end

        function counts(N)
            Ω = mesh(
                domain(interval(0.0, 1.0) × interval(0.0, 1.0), :bottom => :bottom),
                (N, N),
                (true, true)
            )
            W, V = gridspace(Ω), gridspace(Ω, Val(3))
            m, mv = ndofs(W), ndofs(V)
            As, Fs = _tri(m), ones(m)
            Ad, Fd = Matrix(_tri(m)), ones(m)
            Cs, Cf = blockdiag(_tri(m), _tri(m), _tri(m)), ones(mv)
            Cd, Cdf = Matrix(blockdiag(_tri(m), _tri(m), _tri(m))), ones(mv)

            symmetrize!(As, Fs, Ω, :bottom)
            symmetrize!(Ad, Fd, Ω, :bottom)
            symmetrize!(Cs, Cf, V, :bottom)
            symmetrize!(Cd, Cdf, V, :bottom)

            return (
                sparse_scalar = _min_bytes(symmetrize!, As, Fs, Ω, :bottom),
                dense_scalar = _min_bytes(symmetrize!, Ad, Fd, Ω, :bottom),
                sparse_composite = _min_bytes(symmetrize!, Cs, Cf, V, :bottom),
                dense_composite = _min_bytes(symmetrize!, Cd, Cdf, V, :bottom)
            )
        end

        for N in (8, 24)          # 9x the degrees of freedom apart
            c = counts(N)
            @test c.sparse_scalar == 0
            @test c.dense_scalar == 0
            @test c.sparse_composite == 0
            @test c.dense_composite == 0
        end
    end

    @testset "Zero allocations: positive control" begin
        # The same helper must read a call that does allocate: the composite `symmetrize!`
        # followed by a fresh vector, summed so it cannot be elided.
        function _min_bytes(f, args...)
            f(args...)
            return minimum(ntuple(_ -> @allocated(f(args...)), 3))
        end
        _symmetrize_then_allocate!(A, F, V, b) = (symmetrize!(A, F, V, b); sum(zeros(length(F))))

        function control(N)
            Ω = mesh(
                domain(interval(0.0, 1.0) × interval(0.0, 1.0), :bottom => :bottom),
                (N, N),
                (true, true)
            )
            V = gridspace(Ω, Val(3))
            m = ndofs(gridspace(Ω))
            C, F = blockdiag(_tri(m), _tri(m), _tri(m)), ones(ndofs(V))
            return _min_bytes(_symmetrize_then_allocate!, C, F, V, :bottom)
        end

        @test control(8) > 0
    end

    # A form whose test and trial spaces differ in size assembles a non-square matrix. The
    # sweeps use a marked test-space dof as a column index without bounds checks, so the
    # CSC one read past the last column (a bus error) and the dense one wrote past it. Every
    # entry point now refuses, tall or wide, before touching `A` or `F`
    # (gpena/Bramble.jl#663).
    @testset "Non-square matrix refused" begin
        dense = backend(matrix_type = Matrix{Float64})
        msgs = String[]
        for be in (backend(), dense)
            W = gridspace(mesh(domain(interval(0.0, 1.0)), 6, false; backend = be))
            tall = form(W, W × W, (u, V) -> innerₕ(u, V(1)) + innerₕ(u, V(2)))
            wide = form(W × W, W, (U, v) -> innerₕ(U(1), v) + innerₕ(U(2), v))
            for a in (tall, wide)
                A = assemble(a; dirichlet = :boundary)
                @test size(A, 1) != size(A, 2)
                F = collect(1.0:size(A, 1))
                A0, F0 = copy(A), copy(F)
                Vₜ = Bramble.test_space(a)
                err = try
                    symmetrize!(A, F, Vₜ, :boundary)
                    nothing
                catch e
                    e
                end
                @test err isa ArgumentError
                err isa ArgumentError && push!(msgs, err.msg)
                @test A == A0
                @test F == F0
                # mask level, with a mask as long as the rows and one marked dof
                mask = falses(size(A, 1))
                mask[end] = true
                @test_throws ArgumentError symmetrize!(A, F, mask, 0)
                @test A == A0
                @test F == F0
            end
            A = assemble(tall; dirichlet = :boundary)
            F = ones(size(A, 1))
            @test_throws ArgumentError symmetrize!(A, F, mesh(W), :boundary)
            @test_throws ArgumentError symmetrize!(A, F, W, :boundary)
            # no labels: refused at every level, the composite one included
            @test_throws ArgumentError symmetrize!(A, F, mesh(W))
            @test_throws ArgumentError symmetrize!(A, F, W)
            @test_throws ArgumentError symmetrize!(A, F, W × W)

            # positive control: the square form on the same mesh still symmetrizes
            Asq = assemble(form(W, W, (u, v) -> inner₊(∇ₕ(u), ∇ₕ(v))); dirichlet = :boundary)
            Fsq = ones(size(Asq, 1))
            @test symmetrize!(Asq, Fsq, W, :boundary) === nothing
            @test issymmetric(Asq)
        end
        # sparse and dense refuse with the same message
        @test length(msgs) == 4
        @test allequal(replace.(msgs, r"\d+×\d+" => ""))
    end
end

# Symmetry restoration as a property (gpena/Bramble.jl#120).
#
# The testsets above use one 6x6 grid and the `:bottom` marker. The pair
# `dirichlet_bc!`/`symmetrize!` is supposed to restore symmetry for *any* symmetric
# operator, any grid, and any set of marked labels, and the marker set is where it is
# easiest to be accidentally right: a constraint set that happens to be one full grid line
# hides an index arithmetic error that a corner shared by two labels exposes.
#
# The operator is assembled from a form rather than built by `_tri`, so what is checked is
# the constraint pair against the matrices Bramble actually produces, on partitions drawn by
# Supposition.
WITH_SLOW_TESTS && @testset "Symmetry restoration (Supposition)" begin
    positive_h = Data.Floats{Float64}(; POSITIVE_H_KW...)

    labels_all = (:bottom, :top, :left, :right)

    @check function check_symmetry_is_restored(
            hx = Data.Vectors(positive_h; min_size = 3, max_size = 6),
            hy = Data.Vectors(positive_h; min_size = 3, max_size = 6),
            use = Data.Vectors(Data.Booleans(); min_size = 4, max_size = 4)
    )
        labels = Tuple(labels_all[k] for k in 1:4 if use[k])
        isempty(labels) && return true          # nothing constrained, nothing to restore

        px, py = _nonuniform_points(hx), _nonuniform_points(hy)
        nx, ny = length(px), length(py)

        Ω = domain(
            interval(0.0, 1.0) × interval(0.0, 1.0),
            :bottom => :bottom,
            :top => :top,
            :left => :left,
            :right => :right
        )
        Ωₕ = mesh(Ω, (nx, ny), (false, false))
        set_points!(Ωₕ(1), px)
        set_points!(Ωₕ(2), py)
        Wₕ = gridspace(Ωₕ)

        A = assemble(
            form(Wₕ, Wₕ, (u, v) -> innerₕ(u, v) + inner₊ₓ(D₋ₓ(u), D₋ₓ(v)))
        )
        issymmetric(A) || return false
        F = collect(1.0:ndofs(Wₕ))

        for label in labels
            dirichlet_bc!(A, Ωₕ, label)
        end
        for label in labels
            symmetrize!(A, F, Ωₕ, label)
        end

        issymmetric(A) || return false

        # Each constrained row is the identity row, whatever the labels overlapped.
        for label in labels
            marked = index_in_marker(Ωₕ, label)
            for i in 1:ndofs(Wₕ)
                marked[i] || continue
                A[i, i] == 1 || return false
                count(!iszero, A[i, :]) == 1 || return false
            end
        end
        return true
    end

    # Non-vacuous: the marker sets these draws produce are not empty, they overlap at the
    # corners, and the constrained matrix is genuinely asymmetric between the two calls.
    @testset "Non-vacuous" begin
        Ω = domain(
            interval(0.0, 1.0) × interval(0.0, 1.0), :bottom => :bottom, :left => :left
        )
        Ωₕ = mesh(Ω, (5, 5), (true, true))
        Wₕ = gridspace(Ωₕ)

        bottom = index_in_marker(Ωₕ, :bottom)
        left = index_in_marker(Ωₕ, :left)
        @test any(bottom)
        @test any(left)
        @test any(bottom .& left)          # the corner belongs to both

        A = assemble(form(Wₕ, Wₕ, (u, v) -> innerₕ(u, v) + inner₊ₓ(D₋ₓ(u), D₋ₓ(v))))
        F = collect(1.0:ndofs(Wₕ))
        @test issymmetric(A)
        dirichlet_bc!(A, Ωₕ, :bottom)
        dirichlet_bc!(A, Ωₕ, :left)
        @test !issymmetric(A)
        symmetrize!(A, F, Ωₕ, :bottom)
        symmetrize!(A, F, Ωₕ, :left)
        @test issymmetric(A)
    end
end

end # module FormSymmetrizeTests
