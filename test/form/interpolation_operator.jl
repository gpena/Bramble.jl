module FormInterpolationOperatorTests

using Test
using Bramble
# Internal since v3.0 (gpena/Bramble.jl#211): defined and documented, not exported.
import Bramble: D₊ₓ
# Named, not bare: a bare `using LinearAlgebra` here would export its own `×` (cross
# product) into this shared Main session, ambiguous with Bramble's own `×` for every
# file included afterward -- the same trap flagged elsewhere in this suite.
using LinearAlgebra: Diagonal, dot, I, mul!
using SparseArrays
using Random: seed!
using DifferentiationInterface: AutoForwardDiff
import DifferentiationInterface as DI
using ForwardDiff
using Bramble:
               CompositeGridSpace,
               form,
               assemble,
               assemble!,
               assemble_parallel!,
               allocate_system_matrix,
               weights,
               Innerh,
               Innerplus,
               TrialFunction,
               TestFunction,
               InterpolationNode,
               AbsoluteColumn,
               _trial_column,
               _all_trial_interpolated,
               _bind_interp_spaces,
               stencil_shift_trait,
               TranslationInvariantStencil,
               PointDependentStencil,
               shifted_inner_stencil,
               shift_stencil,
               local_stencil,
               markers,
               LinearProduct,
               shift_op,
               jumpₓ,
               resolve_form_ast,
               D₋ₓ,
               Mₓ,
               indices,
               inner₊ₓ,
               interpolation_matrix,
               S₊ₓ,
               S₋ₓ,
               forward_shift,
               backward_shift,
               Dcₓ,
               Δₕ
using ..TestUtils: alloc_test, @test_allocs, WITH_3D_TESTS

# The interpolation operator: `πₕ(u)` over a trial function, as opposed to
# `πₕ(uₕ)` over a grid function whose values are known (test/form/interpolation.jl).
#
# What makes this its own mechanism rather than another wrapper is that its stencil entries
# name **absolute columns** of the trial leaf (the `2ᴰ` corners `locate_cell` picks out for the point
# being visited), where every other node's entries are offsets from that point. Two
# consequences, and this file exists to hold both to their word:
#
#  1. The assembled block is exactly `interpolation_matrix`'s own `P`, times whatever the
#     surrounding operators and quadrature weight amount to. That is a matrix identity, so it
#     is testable to the last bit rather than by "is finite and the right shape", and it is
#     checked against `interpolation_matrix` rather than against a hand-written expectation,
#     since the two share `_interp_cell_frac` and would have to *both* be wrong to agree with
#     a wrong third answer.
#
#  2. An outer operator can no longer produce a neighbour's contribution by relabelling
#     offsets (`shift_stencil`), which is what every difference, average, shift and jump did
#     unconditionally. It has to evaluate the interpolation again at the neighbour's own
#     point. `shifted_inner_stencil` is the one place that choice is made, so the identities
#     for `D₋ₓ(πₕ(…))` and friends are what test the re-evaluation path, and a direct
#     comparison against `shift_stencil` is what tests that the ordinary path did not change.

# The two quadrature weights as matrices, so a form's assembly can be written as the matrix
# product it is meant to equal.
Hh(W) = Diagonal(collect(weights(W, Innerh())))
Hp(W, d) = Diagonal(collect(weights(W, Innerplus(), d)))

@testset "Interpolation operator" begin
    @testset "1D matrix identities" begin
        Ω = domain(interval(0.0, 1.0))
        Wt = gridspace(mesh(Ω, 11, true))      # test space: the mesh integrated over
        Ws = gridspace(mesh(Ω, 7, true))       # source space: where the unknown lives
        P = interpolation_matrix(Wt, Ws)
        Dx, Mx = D₋ₓ(Wt), Mₓ(Wt)
        # `Hₕ · P`, the cross-mesh mass matrix: the term interpolation on trial spaces exists for
        A = assemble(form(Ws, Wt, (u, v) -> innerₕ(πₕ(u), v)))
        @test size(A) == (ndofs(Wt), ndofs(Ws))
        @test A ≈ Hh(Wt) * P

        # `Dₓᵀ H₊ Dₓ P`: an operator *outside* the interpolation, differencing on the mesh
        # being integrated over. This is the re-evaluation path: relabelling the absolute
        # columns would have named the wrong ones, or failed to name any.
        A = assemble(form(Ws, Wt, (u, v) -> inner₊ₓ(D₋ₓ(πₕ(u)), D₋ₓ(v))))
        @test A ≈ Dx' * Hp(Wt, 1) * Dx * P

        # the average, whose mask is ½ rather than 1/h: a different weight over the same shift
        A = assemble(form(Ws, Wt, (u, v) -> inner₊ₓ(Mₓ(πₕ(u)), v)))
        @test A ≈ Hp(Wt, 1) * Mx * P

        # `D₊ₓ`, which shifts the other way
        A = assemble(form(Ws, Wt, (u, v) -> innerₕ(D₊ₓ(πₕ(u)), v)))
        @test A ≈ Hh(Wt) * D₊ₓ(Wt) * P

        # a shift by more than one point, which is the `Int` delta rather than a `Val`
        A = assemble(form(Ws, Wt, (u, v) -> innerₕ(shift_op(πₕ(u), 1, 2), v)))
        Pshift = interpolation_matrix(Wt, Ws)
        # row I reads the interpolant two points along, and 0 past the far end: a shift reads
        # 0 off the grid over an interpolation too (gpena/Bramble.jl#352)
        pts = points(mesh(Wt))
        Pexpect = zero(Matrix(P))
        for i in eachindex(pts)
            i + 2 <= length(pts) && (Pexpect[i, :] .= Matrix(Pshift)[i + 2, :])
        end
        @test A ≈ Hh(Wt) * Pexpect

        # a jump, whose reach is a spacing rather than a mask
        A = assemble(form(Ws, Wt, (u, v) -> innerₕ(jumpₓ(πₕ(u)), v)))
        @test A ≈ Hh(Wt) * Matrix(jumpₓ(Wt)) * P

        # composition of the two kinds of coefficient: a constant, a live `Ref`, a sum
        β = Ref(3.0)
        a = form(
            Ws,
            Wt,
            (u, v) -> 2.0 * innerₕ(πₕ(u), v) + β * inner₊ₓ(D₋ₓ(πₕ(u)), D₋ₓ(v))
        )
        A = assemble(a)
        @test A ≈ 2.0 * Hh(Wt) * P + 3.0 * Dx' * Hp(Wt, 1) * Dx * P
        # the `Ref` stays live, and refilling costs nothing
        β[] = -1.0
        @test_allocs assemble!(A, a)
        @test A ≈ 2.0 * Hh(Wt) * P - Dx' * Hp(Wt, 1) * Dx * P

        # a grid-function coefficient on the interpolated side, read on the *test* mesh
        cₕ = Rₕ(Wt, x -> 1 + x^2)
        A = assemble(form(Ws, Wt, (u, v) -> innerₕ(cₕ * πₕ(u), v)))
        @test A ≈ Hh(Wt) * Diagonal(parent(cₕ)) * P
    end

    @testset "Higher dimensions" begin
        # the `2ᴰ`-corner blend, where the 1D case only exercises two corners
        for (nt, ns) in (((7, 5), (4, 3)), (WITH_3D_TESTS ? (((5, 4, 3), (3, 3, 2)),) : ())...)
            D = length(nt)
            Ω = if D == 2
                domain(box((0.0, 0.0), (1.0, 1.0)))
            else
                domain(box((0.0, 0.0, 0.0), (1.0, 1.0, 1.0)))
            end
            Wt = gridspace(mesh(Ω, nt, ntuple(_ -> true, D)))
            Ws = gridspace(mesh(Ω, ns, ntuple(_ -> true, D)))
            P = interpolation_matrix(Wt, Ws)
            @test nnz(P) == ndofs(Wt) * 2^D

            A = assemble(form(Ws, Wt, (u, v) -> innerₕ(πₕ(u), v)))
            @test size(A) == (ndofs(Wt), ndofs(Ws))
            @test A ≈ Hh(Wt) * P

            A = assemble(form(Ws, Wt, (u, v) -> inner₊ₓ(D₋ₓ(πₕ(u)), D₋ₓ(v))))
            Dx = D₋ₓ(Wt)
            @test A ≈ Dx' * Hp(Wt, 1) * Dx * P
        end
    end

    @testset "Collapsed axis" begin
        # A one-point source axis has no far corner: both sides of the form assemble to the
        # same `P` as `interpolation_matrix`, whose own collapsed-axis test pins it to the
        # per-axis Kronecker product.
        for (Ω, nt, ns) in (
            (domain(interval(0.0, 1.0) × interval(0.5, 0.5)), (9, 1), (5, 1)),
            (WITH_3D_TESTS ?
             ((domain(interval(0.5, 0.5) × interval(0.0, 1.0) × interval(0.0, 1.0)),
            (1, 7, 5), (1, 4, 3)),) :
             ())...
        )
            for unif in (true, false)
                D = length(nt)
                Wt = gridspace(mesh(Ω, nt, ntuple(_ -> unif, D)))
                Ws = gridspace(mesh(Ω, ns, ntuple(_ -> unif, D)))
                P = interpolation_matrix(Wt, Ws)
                @test assemble(form(Ws, Wt, (u, v) -> innerₕ(πₕ(u), v))) ≈ Hh(Wt) * P
                @test assemble(form(Wt, Ws, (u, v) -> innerₕ(u, πₕ(v)))) ≈ transpose(P) * Hh(Wt)
            end
        end
    end

    @testset "Non-uniform meshes" begin
        # `_interp_cell_frac` reads the mesh's own point coordinates rather than assuming a
        # step, so a non-uniform pair is not a special case, but it is the case that would
        # catch an implementation that quietly divided by a nominal `h`.
        Ω = domain(interval(0.0, 1.0))
        Wt = gridspace(mesh(Ω, 13, false))
        Ws = gridspace(mesh(Ω, 8, false))
        P = interpolation_matrix(Wt, Ws)
        @test assemble(form(Ws, Wt, (u, v) -> innerₕ(πₕ(u), v))) ≈ Hh(Wt) * P

        Dx = D₋ₓ(Wt)
        A = assemble(form(Ws, Wt, (u, v) -> inner₊ₓ(D₋ₓ(πₕ(u)), D₋ₓ(v))))
        @test A ≈ Dx' * Hp(Wt, 1) * Dx * P

        # a shift over an interpolation reads 0 off the target grid, as the grid function
        # does, alone and on either side of a difference (gpena/Bramble.jl#352)
        Sp, Sm = forward_shift(Wt, Val(1)), backward_shift(Wt, Val(1))
        uₛ = Rₕ(Ws, x -> 1 + x^2)
        w = collect(weights(Wt, Innerh()))
        for (op, M) in (
            (S₊ₓ, Sp), (S₋ₓ, Sm), (S₊ₓ ∘ D₋ₓ, Sp * Dx), (D₋ₓ ∘ S₊ₓ, Dx * Sp)
        )
            A = assemble(form(Ws, Wt, (u, v) -> innerₕ(op(πₕ(u)), v)))
            @test A ≈ Hh(Wt) * M * P
            @test A * parent(uₛ) ≈ w .* parent(op(πₕ(Wt, uₛ)))
        end
    end

    @testset "Same-mesh interpolation is the identity" begin
        # interpolating a space onto its own mesh must reproduce the un-interpolated form
        # exactly: every point sits on a corner, so `P` is `I`. Worth pinning because it is
        # the one case where the two code paths are answerable to the same number.
        Wₕ = gridspace(mesh(domain(interval(0.0, 1.0)), 9, false))
        @test interpolation_matrix(Wₕ, Wₕ) ≈ I

        plain = assemble(form(Wₕ, Wₕ, (u, v) -> inner₊ₓ(D₋ₓ(u), D₋ₓ(v)) + innerₕ(u, v)))
        interp = assemble(
            form(Wₕ, Wₕ, (u, v) -> inner₊ₓ(D₋ₓ(πₕ(u)), D₋ₓ(v)) + innerₕ(πₕ(u), v))
        )
        @test interp ≈ plain
    end

    @testset "Same-mesh stencil (#771)" begin
        # `πₕ` from the mesh being walked names the walked point's own column with weight one
        # (`_same_mesh_stencil`), so the pattern is the plain form's. The oracle is the
        # general path on a twin: a second mesh object with the same points, where
        # `locate_cell` runs and the other corners stay as explicit zeros. Every stored
        # entry must match it to the bit, and the bound term must keep its type.
        bits(x) = reinterpret(UInt64, x)
        function same_bits(A, R)
            ok = all(zip(findnz(A)...)) do (i, j, x)
                bits(x) == bits(R[i, j])
            end
            # and nothing the twin stores outside `A`'s pattern is other than zero
            return ok && all(((i, j, x),) -> iszero(x) || bits(x) == bits(A[i, j]),
                zip(findnz(R)...))
        end
        nonuniform(Ω, n::Int) = mesh(Ω, n, false)
        nonuniform(Ω, n::Tuple) = mesh(Ω, n, map(_ -> false, n))
        twins(Ω, n) = (seed!(771); M = nonuniform(Ω, n); seed!(771); (M, nonuniform(Ω, n)))

        trial_side = (u, v) -> innerₕ(πₕ(u), v) + inner₊ₓ(D₋ₓ(πₕ(u)), D₋ₓ(v))
        test_side = (u, v) -> innerₕ(u, πₕ(v)) + inner₊ₓ(D₋ₓ(u), D₋ₓ(πₕ(v)))
        plain = (u, v) -> innerₕ(u, v) + inner₊ₓ(D₋ₓ(u), D₋ₓ(v))
        unit = interval(0.0, 1.0)
        cases = [(domain(unit), 13), (domain(unit × unit), (9, 8))]
        WITH_3D_TESTS && push!(cases, (domain(unit × unit × unit), (6, 5, 7)))
        @testset "$(dim(Ω))D" for (Ω, n) in cases
            M, Mt = twins(Ω, n)
            @test M !== Mt && points(M) == points(Mt)
            W, Wt = gridspace(M), gridspace(Mt)
            P = assemble(form(W, W, plain))
            # the twin's space on the interpolated side: the trial leaf, then the test leaf
            for (f, twin) in ((trial_side, (Wt, W)), (test_side, (W, Wt)))
                a = @inferred form(W, W, f)
                A = assemble(a)
                R = assemble(form(twin..., f))
                @test rowvals(A) == rowvals(P) && A.colptr == P.colptr
                @test nnz(R) > nnz(A)   # the rule does not fire on a twin mesh
                @test same_bits(A, R)
                @test A ≈ P
                @test typeof(_bind_interp_spaces(a.ast, W, W)) ===
                      typeof(_bind_interp_spaces(a.ast, twin...))
                @test_allocs assemble!(A, a)
                Rf = form(twin..., f)
                Rm = assemble(Rf)
                @test_allocs assemble!(Rm, Rf)
            end

            # a second space on the same mesh object is the same mesh: the rule fires
            @test nnz(assemble(form(W, gridspace(M), trial_side))) == nnz(P)

            # the stencil itself: `2ᴰ` entries, all on the walked point's column, the
            # first with weight one, and the same type as the general path's
            node = πₕ(TrialFunction{dim(Ω)}())
            I = CartesianIndex(ntuple(d -> 2, dim(Ω)))
            j = LinearIndices(indices(M))[I]
            st = @inferred local_stencil(
                _bind_interp_spaces(node, W, W), W, I, markers(M), j
            )
            @test length(st) == 2^dim(Ω)
            @test all(e -> e[1] == AbsoluteColumn(j), st)
            @test bits(st[1][2]) == bits(1.0) && all(e -> bits(e[2]) == bits(0.0), st[2:end])
            @test typeof(st) ===
                  typeof(local_stencil(_bind_interp_spaces(node, Wt, W), W, I, markers(M), j))
        end

        @testset "composite leaves" begin
            M, Mt = twins(domain(unit × unit), (9, 8))
            W, Wt = gridspace(M), gridspace(Mt)
            V, Vt = CompositeGridSpace((W, W)), CompositeGridSpace((W, Wt))
            f = (u, v) -> innerₕ(u(1), v(1)) + innerₕ(πₕ(u(2)), v(1)) +
                          inner₊ₓ(D₋ₓ(u(1)), D₋ₓ(πₕ(v(2))))
            a = form(V, V, f)
            A = assemble(a)
            R = assemble(form(Vt, Vt, f))
            @test nnz(R) > nnz(A)
            @test same_bits(A, R)
            n = ndofs(W)
            @test nnz(A[1:n, (n + 1):(2n)]) == n   # the off-diagonal mass block is diagonal
            @test_allocs assemble!(A, a)
        end

        @testset "ghost leaves" begin
            # Not on a ghost space (`_same_mesh_rule`): the operator outside `πₕ` reads the
            # ghost layer, where `πₕ` is no identity, since it reads the physical nodes
            # `outside` clamps or extrapolates to instead of the ghost column. So the walked
            # mesh and a twin with the same points give one matrix, values and pattern,
            # constrained or not; the rule firing there gives `∂ₙ(πₕ(u))` the ghost column's
            # weights instead (max |A - R| 17.3). A ghost point is outside the domain, so
            # every form here that reads `πₕ` there under a nonzero weight names its policy:
            # the default `:error` throws there.
            same_matrix(A, R) = rowvals(A) == rowvals(R) && A.colptr == R.colptr &&
                                bits.(nonzeros(A)) == bits.(nonzeros(R))
            normal = (u, v) -> inner_Γ(∂ₙ(πₕ(u; outside = :extrapolate)), v;
                markers = :boundary)
            clamped = (u, v) -> innerₕ(Dcₓ(πₕ(u; outside = :clamp)), v)
            Δclamped = (u, v) -> innerₕ(Δₕ(πₕ(u; outside = :clamp)), v)
            test_clamped = (u, v) -> innerₕ(u, Dcₓ(πₕ(v; outside = :clamp)))
            trial_clamped = (u, v) -> innerₕ(πₕ(u; outside = :clamp), v) +
                                      inner₊ₓ(D₋ₓ(πₕ(u; outside = :clamp)), D₋ₓ(v))
            M1, Mt1 = twins(domain(unit), 9)
            M2, Mt2 = twins(domain(unit × unit), (9, 8))
            rel1(u) = (:xmin => ∂ₙ(u) => 0.0, :xmax => ∂ₙ(u) => 0.0)
            rel2(u) = map(F -> F => ∂ₙ(u) => 0.0, (:xmin, :xmax, :ymin, :ymax))
            cases = [(M1, Mt1, rel1, (normal, clamped, Δclamped, test_clamped)),
                (M2, Mt2, rel2, (trial_clamped, normal, Δclamped))]
            @testset "$(dim(M))D, $(nameof(wrap))" for (M, Mt, rel, fs) in cases,
                wrap in (identity, constrained)

                w = wrap === identity ? identity : X -> constrained(X, rel)
                X = w(gridspace(M; ghosts = :boundary))
                Xt = w(gridspace(Mt; ghosts = :boundary))
                for f in fs
                    a = form(X, X, f)
                    A = assemble(a)
                    # the twin on the interpolated side
                    twin = f === test_clamped ? (X, Xt) : (Xt, X)
                    @test same_matrix(A, assemble(form(twin..., f)))
                    @test_allocs assemble!(A, a)
                end
            end
        end

        @testset "ghost taps honour outside" begin
            # On a ghost space `πₕ` reads the physical mesh, as `interpolate_at` does: the
            # padded points reach past the domain, and read against them a ghost point is
            # inside, so `:clamp` and `:error` extrapolated. The stencil at each padded
            # point, applied to a grid function, is `interpolate_at` there. The source
            # mesh has other points than the walked one, and its ghost values are `NaN`:
            # a cell not shifted past the ghost layer, or a ghost column, shows.
            normal = (u, v) -> inner_Γ(∂ₙ(πₕ(u)), v; markers = :boundary)
            @testset "$(dim(Ω))D" for (Ω, n, ns) in ((domain(unit), 9, 7),
                (domain(unit × unit), (9, 8), (6, 7)))
                seed!(771)
                M, Ms = nonuniform(Ω, n), nonuniform(Ω, ns)
                X, Xs = gridspace(M; ghosts = :boundary), gridspace(Ms; ghosts = :boundary)
                P, Ps = Bramble.padded_space(X), Bramble.padded_space(Xs)
                G, Gs = mesh(P), mesh(Ps)
                us = Bramble.element(Xs, rand(ndofs(Xs)))
                lis = LinearIndices(indices(Gs))
                up = fill(NaN, npoints(Gs))
                for (k, I) in enumerate(Bramble.physical_indices(Gs))
                    up[lis[I]] = us[k]
                end
                li = LinearIndices(indices(G))
                walked = [J for J in indices(G) if !Bramble.is_absent(G, J)]
                ghost = [J for J in walked if !(J in Bramble.physical_indices(G))]
                @test !isempty(ghost)
                stencil(p, J) = local_stencil(
                    _bind_interp_spaces(πₕ(TrialFunction{dim(Ω)}(); outside = p), Ps, P),
                    P, J, markers(G), li[J])
                apply(st) = sum(w * up[c.col] for (c, w) in st)
                at(p, J) = interpolate_at(us, Bramble.point(G, J); outside = p)
                for p in (:clamp, :extrapolate)
                    @test all(J -> isapprox(apply(stencil(p, J)), at(p, J); rtol = 1e-12),
                        walked)
                end
                # the policy is read at the ghost points, and only there
                @test all(J -> apply(stencil(:clamp, J)) != apply(stencil(:extrapolate, J)),
                    ghost)
                @test_throws ArgumentError stencil(:error, first(ghost))
                @test_throws ArgumentError at(:error, first(ghost))
                # `πₕ`'s own refusal, not the absent-read one (#809), also an `ArgumentError`
                refused(f) =
                    try
                        assemble(form(X, X, f))
                        false
                    catch e
                        e isa ArgumentError &&
                            occursin("lies outside the domain", sprint(showerror, e))
                    end
                @test refused(normal)
                # the walk visits the ghost points, where a mass term's weight is zero: the
                # policy is not consulted there, so the default assembles, and every policy
                # gives one matrix (#1099)
                mass(p) = (u, v) -> innerₕ(πₕ(u; outside = p), v)
                Ac = assemble(form(X, X, mass(:clamp)))
                @test nnz(Ac) > 0 && Ac == assemble(form(X, X, mass(:extrapolate)))
                ad = form(X, X, (u, v) -> innerₕ(πₕ(u), v))
                @test findnz(assemble(ad)) == findnz(Ac)
                x = sin.(1:ndofs(X))
                @test mul!(similar(x), matrix_free_operator(ad), x) ≈ Ac * x
                # a difference at a physical node reads `πₕ` at a ghost point: still refused
                @test refused((u, v) -> innerₕ(D₋ₓ(πₕ(u)), v))
            end
        end

        @testset "cross-mesh cut walk product (#1576)" begin
            # The trial closure reads the walk's columns on the trial padded grid: built on
            # the test grid, a coarser source read past its end and a finer one left
            # columns unset. Graded meshes, so no index lines up with a point.
            graded(n, pol) =
                let D = length(n)
                    Ω = mesh(domain(reduce(×, ntuple(_ -> interval(0.0, 1.0), D))), n,
                        ntuple(_ -> true, D); backend = backend(policy = pol))
                    Bramble.change_points!(Ω,
                        ntuple(d -> collect(range(0.0, 1.0; length = n[d])) .^ (1 + 0.2d), D))
                    Ω
                end
            cases = (((4, 5), (3, 3)), ((5, 4), (4, 3)),
                (WITH_3D_TESTS ? (((4, 5, 3), (7, 9, 5)), ((7, 9, 5), (4, 5, 3))) : ())...)
            @testset "$(ns) → $(nt), $(nameof(typeof(pol)))" for (ns, nt) in cases,
                pol in (Bramble.CpuSerial(), Bramble.CpuThreaded())

                Xs = gridspace(graded(ns, pol); ghosts = :boundary)
                X = gridspace(graded(nt, pol); ghosts = :boundary)
                f = form(Xs, X, (u, v) -> innerₕ(πₕ(u), v))
                op = matrix_free_operator(f)
                @test !op.walk.whole
                x = sin.(1:ndofs(Xs))
                @test mul!(fill(NaN, ndofs(X)), op, x) ≈ assemble(f) * x rtol = 1e-12
            end
        end

        @testset "Float32" begin
            seed!(771)
            M = nonuniform(domain(interval(0.0f0, 1.0f0)), 11)
            W = gridspace(M)
            A = assemble(form(W, W, trial_side))
            @test eltype(A) === Float32
            @test A == assemble(form(W, W, plain))
        end
    end

    @testset "Action on a grid function" begin
        # the assembled matrix applied to a source vector is the weighted interpolant: the
        # numeric `πₕ` (operators/interpolation.jl) computing the same thing by an
        # entirely different route, which is the check that the two layers agree.
        Ω = domain(interval(0.0, 1.0))
        Wt = gridspace(mesh(Ω, 11, true))
        Ws = gridspace(mesh(Ω, 7, true))
        A = assemble(form(Ws, Wt, (u, v) -> innerₕ(πₕ(u), v)))

        for f in (x -> sin(3x) + 1, x -> 2x - 1, x -> exp(-x))
            uₛ = Rₕ(Ws, f)
            @test A * parent(uₛ) ≈ collect(weights(Wt, Innerh())) .* parent(πₕ(Wt, uₛ))
        end

        # and the interpolant is exact on an affine function, so there the action is the
        # weighted restriction of `f` itself: an oracle that does not go through `πₕ` at all
        uₛ = Rₕ(Ws, x -> 2x - 1)
        @test A * parent(uₛ) ≈ collect(weights(Wt, Innerh())) .* parent(Rₕ(Wt, x -> 2x - 1))
    end

    @testset "Composite blocks" begin
        # the motivating case: two leaves over different meshes, coupled. Cross-mesh terms refuse
        # this by name unless something says how to map between the two index spaces; `πₕ` is
        # what specifies that mapping.
        Ω = domain(interval(0.0, 1.0))
        Wbig = gridspace(mesh(Ω, 9, true))
        Wsmall = gridspace(mesh(Ω, 5, true))
        Vh = CompositeGridSpace((Wbig, Wsmall))
        nb, ns = ndofs(Wbig), ndofs(Wsmall)

        # trial on the small leaf, test on the big one: the direction that used to throw from
        # inside `sparse!`
        A = assemble(form(Vh, Vh, (u, v) -> innerₕ(πₕ(u(2)), v(1))))
        @test size(A) == (nb + ns, nb + ns)
        @test A[1:nb, (nb + 1):(nb + ns)] ≈ Hh(Wbig) * interpolation_matrix(Wbig, Wsmall)
        # and nothing landed anywhere else: the direction that used to write silently wrong
        # columns would have shown up here
        @test iszero(A[1:nb, 1:nb])
        @test iszero(A[(nb + 1):(nb + ns), :])

        # trial on the big leaf, test on the small one: the direction that used to assemble
        # in-range but wrong
        A = assemble(form(Vh, Vh, (u, v) -> innerₕ(πₕ(u(1)), v(2))))
        @test A[(nb + 1):(nb + ns), 1:nb] ≈ Hh(Wsmall) * interpolation_matrix(Wsmall, Wbig)
        @test iszero(A[1:nb, :])
        @test iszero(A[(nb + 1):(nb + ns), (nb + 1):(nb + ns)])

        # an interpolating off-diagonal term alongside ordinary diagonal ones: the diagonal
        # blocks must be untouched by the exemption the interpolating term gets
        a = form(
            Vh,
            Vh,
            (u, v) -> innerₕ(u(1), v(1)) + innerₕ(u(2), v(2)) + innerₕ(πₕ(u(2)), v(1))
        )
        A = assemble(a)
        @test A[1:nb, 1:nb] ≈ Hh(Wbig)
        @test A[(nb + 1):(nb + ns), (nb + 1):(nb + ns)] ≈ Hh(Wsmall)
        @test A[1:nb, (nb + 1):(nb + ns)] ≈ Hh(Wbig) * interpolation_matrix(Wbig, Wsmall)
        @test_allocs assemble!(A, a)

        # an operator outside the interpolation, on a composite block
        Dx = D₋ₓ(Wbig)
        A = assemble(form(Vh, Vh, (u, v) -> inner₊ₓ(D₋ₓ(πₕ(u(2))), D₋ₓ(v(1)))))
        @test A[1:nb, (nb + 1):(nb + ns)] ≈
              Dx' * Hp(Wbig, 1) * Dx * interpolation_matrix(Wbig, Wsmall)
    end

    @testset "Serial and parallel agree" begin
        Ω = domain(interval(0.0, 1.0))
        Wt = gridspace(mesh(Ω, 21, true))
        Ws = gridspace(mesh(Ω, 9, true))
        a = form(Ws, Wt, (u, v) -> inner₊ₓ(D₋ₓ(πₕ(u)), D₋ₓ(v)) + innerₕ(πₕ(u), v))

        As = assemble(a)
        Ap = allocate_system_matrix(a)
        assemble_parallel!(Ap, a)
        @test As ≈ Ap

        # Bilinear colouring (`_colour_strides(stencil_offsets(ast))`) reads only the *test*
        # side of the stencil (disjoint rows imply disjoint entries regardless of what
        # columns do), which is why an interpolation on the trial side needs no colouring
        # change. This is what would fail if that reasoning were wrong: two threads racing
        # on one entry would give a wrong sum, not an error.
        assemble_parallel!(Ap, a)
        @test As ≈ Ap
        @test_allocs assemble!(As, a)
    end

    # The mirror of everything above: the *test* side interpolates, so the trial mesh is the
    # one integrated over, the entries name absolute rows, and the assembled block is
    # `Pᵀ · H · (trial factor)` (gpena/Bramble.jl#263). Every identity here is checked against
    # `interpolation_matrix` and the quadrature weight, not against the trial-side path, so
    # the two would have to be wrong in the same way to agree.
    @testset "Test-side interpolation (#263)" begin
        Ω = domain(interval(0.0, 1.0))
        Wu = gridspace(mesh(Ω, 9, true))        # trial: stays native, supplies the weight
        Wv = gridspace(mesh(Ω, 6, false))       # test: interpolated from

        @testset "The mass block is Pᵀ H" begin
            A = assemble(form(Wu, Wv, (u, v) -> innerₕ(u, πₕ(v))))
            P = interpolation_matrix(Wu, Wv)
            @test size(A) == (ndofs(Wv), ndofs(Wu))
            @test A ≈ transpose(P) * Hh(Wu)
        end

        # An operator outside the interpolation acts on the walked mesh.
        @testset "outer operator: acts on walked mesh" begin
            # `D₋ₓ(πₕ(v))` differences on the trial mesh, the one being integrated over, so
            # the block is `(Dx P)ᵀ H₊ Dx` -- the same reading as the trial-side twin, with
            # the roles exchanged.
            Dx = D₋ₓ(Wu)
            A = assemble(form(Wu, Wv, (u, v) -> inner₊ₓ(D₋ₓ(u), D₋ₓ(πₕ(v)))))
            P = interpolation_matrix(Wu, Wv)
            @test A ≈ transpose(Dx * P) * Hp(Wu, 1) * Dx
        end

        # It is the transpose of the trial-side form.
        @testset "test side: transpose of trial side" begin
            # a(u, πₕ(v)) and a(πₕ(u), v) over the swapped spaces are the same bilinear form
            # read the other way round, so the matrices are transposes. This is what would
            # break if the rows and the columns disagreed about which mesh they live on.
            A = assemble(form(Wu, Wv, (u, v) -> innerₕ(u, πₕ(v))))
            B = assemble(form(Wv, Wu, (u, v) -> innerₕ(πₕ(u), v)))
            @test A ≈ transpose(B)
        end

        @testset "Higher dimensions" begin
            Ω2 = domain(interval(0.0, 1.0) × interval(0.0, 1.0))
            Wu2 = gridspace(mesh(Ω2, (7, 6), (true, true)))
            Wv2 = gridspace(mesh(Ω2, (4, 5), (false, false)))
            A = assemble(form(Wu2, Wv2, (u, v) -> innerₕ(u, πₕ(v))))
            @test A ≈ transpose(interpolation_matrix(Wu2, Wv2)) * Hh(Wu2)
        end

        @testset "Same-mesh interpolation is the identity" begin
            # P is then the identity, so the form is the plain mass matrix: the case where a
            # wrong row would still be in range, and so would pass a shape check.
            W = gridspace(mesh(Ω, 8, true))
            A = assemble(form(W, W, (u, v) -> innerₕ(u, πₕ(v))))
            @test A ≈ Hh(W)
        end

        # Composite blocks, where the interpolated leaf is not the first.
        @testset "composite: interpolated leaf not first" begin
            # A heterogeneous composite where the interpolated side is leaf 2: binding the
            # wrong leaf would still produce plausible numbers on leaf 1, so the assertion is
            # placed where only the right leaf can pass it.
            Wbig = gridspace(mesh(Ω, 9, true))
            Wsmall = gridspace(mesh(Ω, 5, true))
            Vh = CompositeGridSpace((Wbig, Wsmall))
            nb, ns = ndofs(Wbig), ndofs(Wsmall)

            # trial on the big leaf, test interpolated from the small one
            A = assemble(form(Vh, Vh, (u, v) -> innerₕ(u(1), πₕ(v(2)))))
            @test A[(nb + 1):(nb + ns), 1:nb] ≈
                  transpose(interpolation_matrix(Wbig, Wsmall)) * Hh(Wbig)
            @test iszero(A[1:nb, :])
            @test iszero(A[(nb + 1):(nb + ns), (nb + 1):(nb + ns)])

            # and the other direction, so neither leaf order is privileged
            A = assemble(form(Vh, Vh, (u, v) -> innerₕ(u(2), πₕ(v(1)))))
            @test A[1:nb, (nb + 1):(nb + ns)] ≈
                  transpose(interpolation_matrix(Wsmall, Wbig)) * Hh(Wsmall)
            @test iszero(A[(nb + 1):(nb + ns), :])

            # a test-side interpolation beside ordinary diagonal terms: the exemption the
            # interpolating term gets must not reach them
            a = form(
                Vh,
                Vh,
                (u, v) -> innerₕ(u(1), v(1)) + innerₕ(u(2), v(2)) + innerₕ(u(1), πₕ(v(2)))
            )
            A = assemble(a)
            @test A[1:nb, 1:nb] ≈ Hh(Wbig)
            @test A[(nb + 1):(nb + ns), (nb + 1):(nb + ns)] ≈ Hh(Wsmall)
            @test A[(nb + 1):(nb + ns), 1:nb] ≈
                  transpose(interpolation_matrix(Wbig, Wsmall)) * Hh(Wbig)
            @test_allocs assemble!(A, a)
        end

        # The pattern is exact. The threaded sweep of a test-side interpolation is
        # checked in threaded_replay.jl.
        @testset "exact pattern" begin
            a = form(Wu, Wv, (u, v) -> innerₕ(u, πₕ(v)) + inner₊ₓ(D₋ₓ(u), D₋ₓ(πₕ(v))))
            As = assemble(a)

            # the pattern reserves exactly what the trial-side twin reserves, transposed, so
            # binding or scattering the wrong side would show up as a different count. (Not
            # `count(!iszero, As)`, since a corner weight is legitimately zero where a point of
            # the walked mesh falls on a node of the interpolated one, so a reserved entry may
            # hold an exact zero. `_throw_missing_pattern_entry` guarantees the other
            # direction: an entry the sweep writes but the pattern did not reserve throws.)
            B = assemble(form(Wv, Wu, (u, v) -> innerₕ(πₕ(u), v) + inner₊ₓ(D₋ₓ(πₕ(u)), D₋ₓ(v))))
            @test nnz(As) == nnz(B)
            @test As ≈ transpose(B)
            @test_allocs assemble!(As, a)
        end
    end

    @testset "Refusals" begin
        Ω = domain(interval(0.0, 1.0))
        Wt = gridspace(mesh(Ω, 11, true))
        Ws = gridspace(mesh(Ω, 7, true))

        # an operator *inside* the interpolation would difference on the source mesh, which
        # is a different operator from `D₋ₓ(πₕ(…))` and is not implemented; refused rather
        # than quietly treated as the one that is
        @test_throws ArgumentError πₕ(D₋ₓ(TrialFunction{1}()))
        @test_throws ArgumentError πₕ(Mₓ(TrialFunction{1}()))
        # A test function is now accepted (gpena/Bramble.jl#263): it interpolates the rows,
        # and the trial mesh becomes the one integrated over.
        @test πₕ(TestFunction{1}()) isa InterpolationNode
        @test πₕ(Bramble.IndexedTestFunction{1}(2)) isa InterpolationNode
        # an operator inside is refused on that side too, for the same reason
        @test_throws ArgumentError πₕ(D₋ₓ(TestFunction{1}()))

        # both sides at once has no assembly: neither mesh is left to carry the quadrature
        # weight, and the blends have none of their own
        @test_throws ArgumentError innerₕ(πₕ(TrialFunction{1}()), πₕ(TestFunction{1}()))

        # Three refusals this file used to carry are gone with the space argument
        # (gpena/Bramble.jl#10): `πₕ` given a space that was not the trial function's, and
        # its two composite spellings. There is no longer a second space to disagree with --
        # `_bind_interp_spaces` hands the node the leaf whose columns it writes into, so the
        # wrong one cannot be named. What replaces those assertions is the binding testset
        # below, which checks the node is given the *right* leaf.

        Wbig = gridspace(mesh(Ω, 9, true))
        Wsmall = gridspace(mesh(Ω, 5, true))
        Vh = CompositeGridSpace((Wbig, Wsmall))

        # a cross-mesh pair with *no* interpolation is still refused: the exemption is for
        # the term that says how to map, not for cross-mesh generally. The composite-block
        # spelling of the same refusal is cross_mesh_blocks.jl's "Entry point refusal".
        @test_throws ArgumentError assemble(form(Ws, Wt, (u, v) -> innerₕ(u, v)))

        # a sum in which only one summand interpolates does not exempt the other
        @test_throws ArgumentError assemble(
            form(Vh, Vh, (u, v) -> innerₕ(πₕ(u(2)), v(1)) + innerₕ(u(1), v(2)))
        )
    end

    @testset "Mixed sums are refused" begin
        # A term contributing *both* absolute columns and ordinary offsets: the offsets are
        # still read out of the index space being walked, so the two leaves still have to
        # share one. The first version of this file asked only whether an interpolation
        # appeared anywhere in the term, which exempted the bare `u` along with it; and in
        # the direction where the trial space is the larger one, the bare `u`'s column landed
        # *in range* and simply wrong. Measured at 0.25 absolute error on a 5×9 block, with
        # no error raised: this is the silent-wrong answer cross-mesh blocks refuse.
        Ω = domain(interval(0.0, 1.0))
        Wbig = gridspace(mesh(Ω, 9, true))
        Wsml = gridspace(mesh(Ω, 5, true))
        Wt = gridspace(mesh(Ω, 11, true))

        # the silent direction, and the loud one
        @test_throws ArgumentError assemble(
            form(Wbig, Wsml, (u, v) -> innerₕ(πₕ(u) + u, v))
        )
        @test_throws ArgumentError assemble(
            form(Wsml, Wt, (u, v) -> innerₕ(πₕ(u) + u, v))
        )
        # under an outer operator, and with the plain factor on the left
        @test_throws ArgumentError assemble(
            form(Wbig, Wsml, (u, v) -> inner₊ₓ(D₋ₓ(πₕ(u) + u), D₋ₓ(v)))
        )
        @test_throws ArgumentError assemble(
            form(Wbig, Wsml, (u, v) -> innerₕ(u + πₕ(u), v))
        )
        # and at the pattern entry point, not only at assembly
        @test_throws ArgumentError allocate_system_matrix(
            form(Wbig, Wsml, (u, v) -> innerₕ(πₕ(u) + u, v))
        )

        A = assemble(
            form(
            Wbig,
            Wt,
            (u, v) -> innerₕ(πₕ(u), v) + inner₊ₓ(D₋ₓ(πₕ(u)), D₋ₓ(v))
        ),
        )
        P = interpolation_matrix(Wt, Wbig)
        Dx = D₋ₓ(Wt)
        @test A ≈ Hh(Wt) * P + Dx' * Hp(Wt, 1) * Dx * P

        # what must keep working: a sum of interpolations from the *same* space, and a mix on
        # a single mesh, where the offsets are meaningful and `P` is the identity. Two
        # interpolations in one term used to be checked one by one, since either could name
        # the wrong space; both now bind to the same leaf by construction, so the pair that
        # used to be refused is the pair that assembles: the walk still has to reach *both*
        # nodes.
        A = assemble(form(Wbig, Wt, (u, v) -> innerₕ(πₕ(u) + πₕ(u), v)))
        @test A ≈ 2 * Hh(Wt) * P
        A = assemble(form(Wt, Wt, (u, v) -> innerₕ(πₕ(u) + u, v)))
        @test A ≈ 2 * Hh(Wt)
    end

    @testset "Traits and stencils" begin
        Ω = domain(interval(0.0, 1.0))
        Wt = gridspace(mesh(Ω, 11, true))
        Ws = gridspace(mesh(Ω, 7, true))
        u, v = TrialFunction{1}(), TestFunction{1}()
        node = πₕ(u)

        @test node isa InterpolationNode

        # whether *every* trial column the term contributes is an absolute one, under any
        # tower of wrappers. Not "does an interpolation appear anywhere" (see the mixed-sum
        # testset below for why that distinction is the whole ballgame).
        @test _all_trial_interpolated(node)
        @test _all_trial_interpolated(D₋ₓ(Mₓ(node)))
        @test _all_trial_interpolated(2.0 * node)
        @test _all_trial_interpolated(node + node)
        @test _all_trial_interpolated(innerₕ(node, v))
        @test !_all_trial_interpolated(u)
        @test !_all_trial_interpolated(D₋ₓ(u))
        @test !_all_trial_interpolated(innerₕ(u, v))
        # one summand interpolating is not enough, in either position
        @test !_all_trial_interpolated(node + u)
        @test !_all_trial_interpolated(u + node)
        @test !_all_trial_interpolated(D₋ₓ(node + u))
        @test !_all_trial_interpolated(innerₕ(node + u, v))
        # a node contributing no trial column at all answers vacuously: there is nothing
        # there that would need a mesh correspondence
        @test _all_trial_interpolated(v)
        @test _all_trial_interpolated(πₕ(Rₕ(Ws, x -> x)))
        # a linear product contracts its left factor away, so it contributes no column
        @test _all_trial_interpolated(innerₕ(πₕ(Rₕ(Ws, x -> x)), v))
        @test innerₕ(πₕ(Rₕ(Ws, x -> x)), v) isa LinearProduct

        # every interpolation is given the leaf it writes into, not just the first one a
        # walk finds: the binding pass has to reach through every wrapper, both summands and
        # the trial side of a product
        @test node.src_space === nothing
        @test _bind_interp_spaces(node, Ws, Wt).src_space === Ws
        @test _bind_interp_spaces(D₋ₓ(node), Ws, Wt).inner_op.src_space === Ws
        @test _bind_interp_spaces(D₋ₓ(Mₓ(node)), Ws, Wt).inner_op.inner_op.src_space === Ws
        @test _bind_interp_spaces(2.0 * node, Ws, Wt).inner_op.src_space === Ws
        let bound = _bind_interp_spaces(node + node, Ws, Wt)
            @test bound.left_op.src_space === Ws
            @test bound.right_op.src_space === Ws
        end
        @test _bind_interp_spaces(innerₕ(node, v), Ws, Wt).left_op.src_space === Ws
        # a term carrying no interpolation is returned untouched, identically
        @test _bind_interp_spaces(u, Ws, Wt) === u
        @test _bind_interp_spaces(D₋ₓ(u), Ws, Wt) === D₋ₓ(u)
        # and binding is idempotent: rebinding a bound node to the same leaf changes nothing
        @test _bind_interp_spaces(_bind_interp_spaces(node, Ws, Wt), Ws, Wt) ===
              _bind_interp_spaces(node, Ws, Wt)
        # an unbound node reaching the sweep is an error, not a `nothing` dereference
        @test_throws ArgumentError local_stencil(
            node, Wt, CartesianIndex(1), markers(mesh(Wt)), 1
        )

        # the shift trait: an interpolation cannot be relabelled, a trial function can
        @test stencil_shift_trait(node) isa PointDependentStencil
        @test stencil_shift_trait(D₋ₓ(node)) isa PointDependentStencil
        @test stencil_shift_trait(u) isa TranslationInvariantStencil
        @test stencil_shift_trait(D₋ₓ(Mₓ(u))) isa TranslationInvariantStencil
        @test stencil_shift_trait(u + node) isa PointDependentStencil
        @test stencil_shift_trait(u + D₋ₓ(u)) isa TranslationInvariantStencil

        # `shifted_inner_stencil` on the translation-invariant path: a bare leaf is relabelled,
        # a nested operator is re-evaluated at the clamped neighbour and then relabelled
        # (gpena/Bramble.jl#287)
        Ωₕ = mesh(Wt)
        mk = markers(Ωₕ)
        I = CartesianIndex(5)
        nx = npoints(Ωₕ, Tuple)[1]
        for δ in (Val(-1), Val(1), 2)
            @test shifted_inner_stencil(u, local_stencil(u, Wt, I, mk, 5), Wt, I, mk, Val(1), δ) ==
                  shift_stencil(local_stencil(u, Wt, I, mk, 5), Val(1), δ)
        end
        for op in (D₋ₓ(u), Mₓ(D₊ₓ(u)), 2.0 * u)
            inner = local_stencil(op, Wt, I, mk, 5)
            for δ in (Val(-1), Val(1), 2)
                j = clamp(5 + (δ isa Val ? typeof(δ).parameters[1] : δ), 1, nx)
                @test shifted_inner_stencil(op, inner, Wt, I, mk, Val(1), δ) ==
                      shift_stencil(local_stencil(op, Wt, CartesianIndex(j), mk, j), Val(1), δ)
            end
        end

        # the interpolation's own stencil: `2ᴰ` entries naming absolute columns, weights
        # summing to one, which is what keeps the interpolant from overshooting. Bound
        # first: only assembly binds a node, and this walks one by hand.
        st = local_stencil(_bind_interp_spaces(node, Ws, Wt), Wt, I, mk, 5)
        @test length(st) == 2
        @test all(e -> e[1] isa AbsoluteColumn, st)
        @test sum(e -> e[2], st) ≈ 1
        # and they are the columns `interpolation_matrix` puts in that row
        P = interpolation_matrix(Wt, Ws)
        @test sort([e[1].col for e in st]) == sort(findnz(P[5, :])[1])
        for e in st
            @test P[5, e[1].col] ≈ e[2]
        end

        # `_trial_column` resolves the two kinds of entry: an offset against the index space
        # being walked, dropped when it falls off the grid, and an absolute column taken as
        # it stands
        li = LinearIndices(indices(Ωₕ))
        @test _trial_column(li, I, (0,)) == 5
        @test _trial_column(li, I, (-1,)) == 4
        @test _trial_column(li, CartesianIndex(1), (-1,)) == 0
        @test _trial_column(li, CartesianIndex(ndofs(Wt)), (1,)) == 0
        @test _trial_column(li, I, AbsoluteColumn(3)) == 3
        # an absolute column is not bounds-checked against the walked space, on purpose: it
        # numbers the *other* one, which may be larger
        @test _trial_column(li, CartesianIndex(1), AbsoluteColumn(ndofs(Wt) + 4)) ==
              ndofs(Wt) + 4
    end

    @testset "Element type" begin
        # the interpolation's weights come from the mesh's own coordinates, so a `Float32`
        # space must not be widened to `Float64` by them; the same rule every other stencil
        # leaf follows (test/form/common.jl, "Element type preservation")
        for T in (Float32, Float64)
            Ω = domain(interval(T(0), T(1)))
            Ωt, Ωs = mesh(Ω, 11, true), mesh(Ω, 7, true)
            @test eltype(Ωt) === T
            Wt, Ws = gridspace(Ωt), gridspace(Ωs)
            @test eltype(interpolation_matrix(Wt, Ws)) === T

            for f in (
                (u, v) -> innerₕ(πₕ(u), v),
                (u, v) -> inner₊ₓ(D₋ₓ(πₕ(u)), D₋ₓ(v)),
                (u, v) -> innerₕ(Mₓ(πₕ(u)), v)
            )
                @test eltype(assemble(form(Ws, Wt, f))) === T
            end
        end
    end

    @testset "Differentiation" begin
        # A coefficient in the integrand, differentiated through the assembly: the block is
        # `H·diag(c)·P`, so `d sum(A) / d cᵢ` is `Hᵢᵢ` times row `i` of `P` summed. Checked
        # against that, not against itself, so a gradient of the wrong thing cannot pass.
        #
        # What has to hold for this to work is the element-type-from-the-data rule: the
        # interpolation's own weights come from the mesh's coordinates and are ordinary
        # floats, so they must promote against a `Dual` coefficient rather than pin the
        # matrix to `Float64`. (The mesh geometry itself is not the differentiation variable
        # here: `interpolation_matrix` over a real-valued mesh stays real-valued.)
        Ω = domain(interval(0.0, 1.0))
        Wt = gridspace(mesh(Ω, 11, true))
        Ws = gridspace(mesh(Ω, 7, true))
        P = interpolation_matrix(Wt, Ws)
        c0 = fill(1.0, ndofs(Wt))
        want = collect(weights(Wt, Innerh())) .* vec(sum(Matrix(P), dims = 2))

        f(w) = form(Ws, Wt, (u, v) -> innerₕ(Bramble.element(Wt, w) * πₕ(u), v))
        @test DI.gradient(w -> sum(assemble(f(w))), AutoForwardDiff(), c0) ≈ want

        # the matrix has to be able to hold a `Dual` at all
        @test eltype(assemble(f(ForwardDiff.Dual.(c0, 1.0)))) <: ForwardDiff.Dual

        # and the in-place path, which allocates the matrix separately
        function sum_in_place(w)
            a = f(w)
            A = allocate_system_matrix(a)
            assemble!(A, a)
            return sum(A)
        end
        @test DI.gradient(sum_in_place, AutoForwardDiff(), c0) ≈ want

        # through the re-evaluation path, where the outer difference evaluates the
        # interpolation twice rather than relabelling it.
        #
        # Contracted against two fixed vectors rather than summed: `sum(Dₓᵀ H₊ diag(c) Dₓ P)`
        # is identically zero whatever `c` is, because each column of `Dₓᵀ …` telescopes away,
        # so a gradient of it is zero for reasons that have nothing to do with this operator
        # and would pass against any implementation at all. `rᵀ A s` does not degenerate:
        # `A = Dₓᵀ H₊ diag(c) Dₓ P`, so `d(rᵀAs)/dcᵢ = (Dₓr)ᵢ · H₊ᵢᵢ · (DₓPs)ᵢ`.
        fd(w) = form(Ws, Wt, (u, v) -> inner₊ₓ(Bramble.element(Wt, w) * D₋ₓ(πₕ(u)), D₋ₓ(v)))
        r = [inv(1.0 + i) for i in 1:ndofs(Wt)]
        sv = [cospi(i / 5) for i in 1:ndofs(Ws)]
        Dx = D₋ₓ(Wt)
        want_d = (Dx * r) .* collect(weights(Wt, Innerplus(), 1)) .* (Dx * (P * sv))
        @test DI.gradient(w -> dot(r, assemble(fd(w)) * sv), AutoForwardDiff(), c0) ≈ want_d
        # and the oracle is not itself zero, which is the mistake above
        @test maximum(abs, want_d) > 0.1
    end

    @testset "Resolved AST round-trips" begin
        # `resolve_form_ast` rebuilds the tree once, at `form(...)`, and every wrapper has to
        # rebuild itself with the resolved inner operator, including this one, or the node
        # would be dropped and the term would silently assemble as if un-interpolated
        Ω = domain(interval(0.0, 1.0))
        Wt = gridspace(mesh(Ω, 11, true))
        Ws = gridspace(mesh(Ω, 7, true))
        cₕ = Rₕ(Wt, x -> 1 + x)
        a = form(Ws, Wt, (u, v) -> innerₕ(cₕ * πₕ(u), v))
        @test _all_trial_interpolated(a.ast)
        # the resolved tree still carries the node, unbound, and binding still reaches it
        # through both the coefficient scale and the product
        @test _bind_interp_spaces(a.ast, Ws, Wt).left_op.inner_op.src_space === Ws
        @test assemble(a) ≈ Hh(Wt) * Diagonal(parent(cₕ)) * interpolation_matrix(Wt, Ws)
    end
end

end # module FormInterpolationOperatorTests
