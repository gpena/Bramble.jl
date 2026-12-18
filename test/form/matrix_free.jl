module TestFormMatrixFree

using Test
using Bramble
using Bramble: MatrixFreeOperator, VectorElement, trial_space, test_space, restrict_to, πₕ, jumpₓ, M₊ₓ, D₋ₓ, D₊ₓ, D₋ᵧ,
               D₊ᵧ
using LinearAlgebra: mul!, norm, dot
using ForwardDiff
using Polyester
using Random
using ..TestUtils: alloc_test, WITH_3D_TESTS, WITH_SLOW_TESTS, _graded_mesh, _grid_sample

# `matrix_free_operator` applies a bilinear form through the walk the
# assembly replays, so every check compares it against `assemble(a; dirichlet)` on the same
# vector. Meshes are non-uniform throughout: a uniform mesh hides a spacing read on the wrong
# side of a point.

const MF_SEED = 3261

_mf_agree(a, b) = isapprox(a, b; rtol = 1e-12, atol = 1e-12 * max(1.0, norm(b, Inf)))

# Seeded on every call, so two backends draw the same non-uniform meshes. The 3D space is
# built only where 3D meshes may be (`WITH_3D_TESTS`): callers index `[1]` and `[2]`.
function _mf_spaces(be = backend())
    Random.seed!(MF_SEED)
    return (
        gridspace(mesh(domain(interval(0.0, 1.0), :west => :left), 17, false; backend = be)),
        gridspace(mesh(
            domain(interval(0.0, 1.0) × interval(0.0, 2.0), :west => :left), (9, 11), (false, true);
            backend = be)),
        (WITH_3D_TESTS ?
         (gridspace(mesh(
            domain(interval(0.0, 1.0) × interval(0.0, 1.0) × interval(0.0, 1.0), :west => :left), (
                6, 7, 5), false; backend = be)),) : ())...
    )
end

function _mf_diffusion_case(W, κ = Rₕ(W, x -> 1 + sum(abs2, x)))
    (
        "$(dim(W))D diffusion", form(W, W, (u, v) -> innerₕ(u, v) + inner₊(κ * ∇ₕ(u), ∇ₕ(v))), :boundary)
end

function _mf_composite_case(W)
    V = W × W
    return ("composite",
        form(V, V, (u, v) -> innerₕ(u(1), v(1)) + inner₊(∇ₕ(u(2)), ∇ₕ(v(2))) + innerₕ(u(1), v(2))), :boundary)
end

function _mf_two_leaf_case(W)
    V2 = W × gridspace(mesh(W))
    return ("two-leaf pair",
        form(V2, V2, (u, v) -> innerₕ(D₋ₓ(u(1)), v(2)) + innerₕ(u(2), D₋ₓ(v(1))) + innerₕ(u(2), v(2))),
        (:west, :boundary))
end

# One space's four cases. A function of its own so each call is compiled for one concrete
# space type: looping over the 1D/2D/3D tuple inline makes inference pair a trial function of
# one dimension with a test function of another, which never happens.
function _mf_push_dim_cases!(out, W)
    D = dim(W)
    κ = Rₕ(W, x -> 1 + sum(abs2, x))
    push!(out, _mf_diffusion_case(W, κ))
    push!(out, ("$(D)D jump-avg", form(W, W, (u, v) -> innerₕ(jumpₓ(u), M₊ₓ(v)) + innerₕ(D₋ₓ(u), v)), nothing))
    push!(out, (
        "$(D)D restricted", form(W, W, (u, v) -> innerₕ(u, v) + innerₕ(κ * u, restrict_to(:boundary, v))), nothing))
    push!(out, ("$(D)D pair", form(W, W, (u, v) -> innerₕ(D₋ₓ(u), v) + 2.0 * innerₕ(u, D₋ₓ(v))), (:west,)))
    return out
end

# (name, form, dirichlet): variable diffusion, jump/average/difference, a region restriction,
# a transposed pair, per dimension; then composite spaces with crossed components, one on a
# single leaf object and one on two, so both halves of the pair walk run.
function _mf_cases(be = backend())
    out = Any[]  # Any: each form is its own type, and each Dirichlet label set too
    spaces = _mf_spaces(be)
    for W in spaces
        _mf_push_dim_cases!(out, W)
    end
    W = spaces[2]
    V = W × W
    push!(out, _mf_composite_case(W))
    push!(out,
        ("composite pair",
            form(V, V, (u, v) -> innerₕ(D₋ᵧ(u(1)), v(2)) + 3.0 * innerₕ(u(2), D₋ᵧ(v(1))) + innerₕ(u(1), v(1))),
            nothing))
    push!(out, _mf_two_leaf_case(W))
    return out
end

# The threaded check's `unit` cases, built alone so the others are not compiled for `Parallel`.
function _mf_threaded_cases(be)
    W = _mf_spaces(be)[2]
    return Any[_mf_diffusion_case(W), _mf_composite_case(W), _mf_two_leaf_case(W)]
end

_mf_op(a, dl) = dl === nothing ? matrix_free_operator(a) : matrix_free_operator(a; dirichlet = dl)
_mf_mat(a, dl) = dl === nothing ? assemble(a) : assemble(a; dirichlet = dl)

@testset "matrix-free operator (#326)" begin
    cases = _mf_cases()

    @testset "matrix-free: agrees with assemble" begin
        for (name, a, dl) in cases
            @testset "$name" begin
                A = _mf_mat(a, dl)
                op = _mf_op(a, dl)
                @test op isa MatrixFreeOperator{Float64}
                @test size(op) == size(A)
                @test eltype(op) == eltype(A)
                x = randn(size(A, 2))
                y0 = randn(size(A, 1))
                @test !iszero(A * x)
                @test _mf_agree(op * x, A * x)
                y = copy(y0)
                mul!(y, op, x)
                @test _mf_agree(y, A * x)
                y = copy(y0)
                mul!(y, op, x, 0.5, 2.0)
                @test _mf_agree(y, 0.5 * (A * x) + 2.0 * y0)
                # `β = 0` overwrites `y`: a `NaN` in it does not survive.
                y = fill(NaN, size(A, 1))
                mul!(y, op, x, -1.5, 0.0)
                @test _mf_agree(y, -1.5 * (A * x))

                uₕ = element(trial_space(a))
                parent(uₕ) .= x
                vₕ = op * uₕ
                @test vₕ isa VectorElement
                @test space(vₕ) === test_space(a)
                @test _mf_agree(parent(vₕ), A * x)
                wₕ = element(test_space(a))
                parent(wₕ) .= y0
                mul!(wₕ, op, uₕ, 0.5, 2.0)
                @test _mf_agree(parent(wₕ), 0.5 * (A * x) + 2.0 * y0)
                mul!(wₕ, op, uₕ)
                @test _mf_agree(parent(wₕ), A * x)
            end
        end
    end

    @testset "matrix-free: allocation-free mul!" begin
        for (name, a, dl) in cases
            @testset "$name" begin
                op = _mf_op(a, dl)
                x = randn(size(op, 2))
                y = randn(size(op, 1))
                @test alloc_test(mul!, y, op, x) == 0
                @test alloc_test(mul!, y, op, x, 0.5, 2.0) == 0
                # `op * x` allocates its result only, never a matrix read entry by entry.
                @test alloc_test(*, op, x) <= sizeof(y) + 256
                uₕ = element(trial_space(a))
                parent(uₕ) .= x
                wₕ = element(test_space(a))
                @test alloc_test(mul!, wₕ, op, uₕ) == 0
                @test alloc_test(mul!, wₕ, op, uₕ, 0.5, 2.0) == 0
            end
        end
    end

    # Every product under `CpuThreaded` equals the serial one, on every repeat: each task adds
    # only into the rows of its own band. Both backends draw the same meshes (`_mf_spaces`
    # reseeds). Run at `--threads=4` for the race to have a chance.
    @testset "matrix-free: threaded mul! race-free" begin
        # `unit` keeps one case per plan that differs under `Parallel`: Dirichlet rows on a
        # single leaf, a composite on one leaf object, and one on two leaves (the fused sweep
        # below covers 3D and the other composite), built alone so the others are not
        # compiled for `Parallel`. `slow` adds a random draw from the rest and `grids` runs
        # all of them (`TestUtils._grid_sample`, gpena/Bramble.jl#789).
        pbe = backend(policy = Parallel())
        threaded_names = ("2D diffusion", "composite", "two-leaf pair")
        pcases = if WITH_SLOW_TESTS
            _grid_sample("matrix-free threaded", _mf_cases(pbe), c -> c[1] in threaded_names, 3)
        else
            _mf_threaded_cases(pbe)
        end
        for (name, at, dl) in pcases
            a = cases[findfirst(c -> c[1] == name, cases)][2]
            @testset "$name" begin
                op = _mf_op(a, dl)
                opt = _mf_op(at, dl)
                @test Bramble.execution_policy(trial_space(at)) isa Parallel
                x = randn(size(op, 2))
                y0 = randn(size(op, 1))
                ref = op * x
                y = similar(ref)
                @test all(1:20) do _
                    mul!(y, opt, x)
                    return _mf_agree(y, ref)
                end
                @test _mf_agree(opt * x, ref)
                y = copy(y0)
                mul!(y, opt, x, 0.5, 2.0)
                @test _mf_agree(y, 0.5 * ref + 2.0 * y0)
                uₕ = element(trial_space(at))
                parent(uₕ) .= x
                @test _mf_agree(parent(opt * uₕ), ref)
                wₕ = element(test_space(at))
                mul!(wₕ, opt, uₕ)
                @test _mf_agree(parent(wₕ), ref)
            end
        end
        # The operator's own policy threads a serial space's product, and
        # `dirichlet_components` holds the named leaves' rows as it does serially.
        W = _mf_spaces()[2]
        V = W × W
        a = form(V, V, (u, v) -> inner₊(∇ₕ(u(1)), ∇ₕ(v(1))) + innerₕ(u(2), v(2)) + innerₕ(D₋ₓ(u(1)), v(2)))
        x = randn(ndofs(V))
        for comps in (1, 2, nothing)
            A = assemble(a; dirichlet = :boundary, dirichlet_components = comps)
            op = matrix_free_operator(a; dirichlet = :boundary, dirichlet_components = comps, policy = Parallel())
            @test _mf_agree(op * x, A * x)
        end
        # What a threaded product allocates is its task spawns, whatever the grid size. One
        # reading jitters by up to about 1 kB at four threads, so the least of five is compared.
        bytes = map((33, 3001)) do n
            Random.seed!(MF_SEED)
            Wn = gridspace(mesh(domain(interval(0.0, 1.0)), n, false; backend = backend(policy = Parallel())))
            κ = Rₕ(Wn, x -> 1 + x^2)
            op = matrix_free_operator(
                form(Wn, Wn, (u, v) -> innerₕ(u, v) + inner₊(κ * ∇ₕ(u), ∇ₕ(v))); dirichlet = :boundary)
            xn = randn(size(op, 2))
            y = similar(xn)
            return minimum(alloc_test(mul!, y, op, xn) for _ in 1:5)
        end
        @test bytes[1] == bytes[2]
    end

    # The fused sweep (M1.5): one band per thread along the last axis, every term walked in
    # each, a band widened by the rows' reach and keeping only the rows it owns, in the serial
    # order. Its reach is
    # the union over every term's row offsets, fixed when the operator is built: `D₊ᵧ` and
    # `D₋ᵧ` on the test side reach one row either way. A short last axis (fewer slices than
    # threads, bands narrower than the reach) and a test-side interpolation (walked serially
    # after the bands) must still give the serial product.
    @testset "matrix-free: fused threaded sweep" begin
        Random.seed!(MF_SEED)
        Ωc = mesh(domain(interval(0.0, 1.0) × interval(0.0, 1.0), :west => :left), (9, 7), (false, false))
        Ωf = mesh(domain(interval(0.0, 1.0) × interval(0.0, 1.0)), (13, 11), (false, false))
        Ωs = mesh(domain(interval(0.0, 1.0) × interval(0.0, 1.0)), (8, 3), (false, false))
        Wc, Wf, Ws = gridspace(Ωc), gridspace(Ωf), gridspace(Ωs)
        κ = Rₕ(Wc, x -> 1 + sum(abs2, x))
        V = Wc × Wc
        cases = Any[  # Any: each form is its own type, and each Dirichlet label set too
            ("union", form(Wc, Wc, (u, v) -> innerₕ(u, D₊ᵧ(v)) + innerₕ(u, D₋ᵧ(v))), nothing, (-1, 1)),
            ("wide", form(Wc, Wc, (u, v) -> innerₕ(u, D₋ᵧ(D₋ᵧ(v))) + innerₕ(D₊ᵧ(u), v)), :boundary, (-2, 0)),
            ("pair", form(Wc, Wc, (u, v) -> innerₕ(D₊ᵧ(u), v) + 2.0 * innerₕ(u, D₊ᵧ(v))), (:west,), (0, 1)),
            ("diffusion", form(Wc, Wc, (u, v) -> innerₕ(u, v) + inner₊(κ * ∇ₕ(u), ∇ₕ(v))), :boundary, (-1, 0)),
            ("short axis", form(Ws, Ws, (u, v) -> innerₕ(u, v) + inner₊(∇ₕ(u), ∇ₕ(v))), :boundary, (-1, 0)),
            # Three slices against a reach of two: the wide term's grid has no interior to
            # peel, so its band walks every point guarded.
            ("no interior", form(Ws, Ws, (u, v) -> innerₕ(u, D₋ᵧ(D₋ᵧ(v))) + innerₕ(D₊ᵧ(u), v)), :boundary, (-2, 0)),
            ("pointwise", form(Wc, Wc, (u, v) -> innerₕ(u, v) + innerₕ(κ * u, v)), nothing, (0, 0)),
            ("composite pair",
                form(V, V, (u, v) -> innerₕ(D₋ᵧ(u(1)), v(2)) + 3.0 * innerₕ(u(2), D₋ᵧ(v(1))) +
                                     inner₊(∇ₕ(u(1)), ∇ₕ(v(1)))),
                :boundary, (-1, 0)),
            ("test interpolation", form(Wc, Wf, (u, v) -> innerₕ(πₕ(u), v) + innerₕ(u, πₕ(v))), nothing, (0, 0)),
            # Each summand walks its own leaf: the fine one, then the coarse one (#398).
            ("test interpolation, fine trial", form(Wf, Wc, (u, v) -> innerₕ(πₕ(u), v) + innerₕ(u, πₕ(v))),
                nothing, (0, 0))
        ]
        if WITH_3D_TESTS  # the one 3D case runs nightly
            Ω3 = mesh(domain(interval(0.0, 1.0) × interval(0.0, 1.0) × interval(0.0, 1.0)), (5, 4, 6), false)
            W3 = gridspace(Ω3)
            push!(cases,
                ("3D", form(W3, W3, (u, v) -> innerₕ(u, v) + inner₊(∇ₕ(u), ∇ₕ(v))), :boundary, (-1, 0)))
        end
        # Unit keeps the cases that differ in the plan: the two-sided reach, the transposed pair,
        # a composite, the interpolation and the two fallbacks. `wide`, `diffusion` and
        # `pointwise` run under slow, their plans being the same as the kept ones'.
        fused_unit = ("union", "pair", "composite pair", "no interior", "short axis", "test interpolation",
            "test interpolation, fine trial")
        for (name, a, dl, reach) in cases
            WITH_SLOW_TESTS || name in fused_unit || continue
            @testset "$name" begin
                op = _mf_op(a, dl)
                opt = dl === nothing ? matrix_free_operator(a; policy = Parallel()) :
                      matrix_free_operator(a; dirichlet = dl, policy = Parallel())
                @test op.plan === nothing
                @test opt.plan isa Bramble._MFFusedPlan
                @test (opt.plan.omin, opt.plan.omax) == reach
                @test opt.plan.interp == startswith(name, "test interpolation")
                x = randn(size(op, 2))
                ref = op * x
                @test _mf_agree(ref, _mf_mat(a, dl) * x)
                # Each row receives its entries in the serial order: bitwise the serial
                # product, except where a term runs serially after the bands.
                same = startswith(name, "test interpolation") ? _mf_agree : (==)
                y = similar(ref)
                @test all(1:50) do _
                    mul!(y, opt, x)
                    return same(y, ref)
                end
                # Called from inside a user's threaded loop, each product still is.
                ys = [similar(ref) for _ in 1:8]
                Threads.@threads :static for i in 1:8
                    mul!(ys[i], opt, x)
                end
                @test all(yi -> same(yi, ref), ys)
            end
        end
        # Leaves of different sizes share no band cut: the per-unit sweep instead.
        Vm = Wc × Wf
        am = form(Vm, Vm, (u, v) -> inner₊(∇ₕ(u(1)), ∇ₕ(v(1))) + innerₕ(u(2), v(2)))
        opm = matrix_free_operator(am; policy = Parallel())
        @test opm.plan === nothing
        xm = randn(ndofs(Vm))
        @test _mf_agree(opm * xm, assemble(am) * xm)
        # A transposed pair on the larger leaf, swept in the colours of both terms' rows.
        ap = form(Vm, Vm, (u, v) -> inner₊(∇ₕ(u(1)), ∇ₕ(v(1))) + innerₕ(D₋ₓ(u(2)), v(2)) +
                                    2.0 * innerₕ(u(2), D₋ₓ(v(2))))
        opp = matrix_free_operator(ap; dirichlet = :boundary, policy = Parallel())
        @test opp.plan === nothing
        @test _mf_agree(opp * xm, assemble(ap; dirichlet = :boundary) * xm)
        # A test-side interpolation alone leaves no unit for the bands: walked whole.
        ai = form(Wc, Wf, (u, v) -> innerₕ(u, πₕ(v)))
        opi = matrix_free_operator(ai; policy = Parallel())
        @test opi.plan === nothing
        xi = randn(ndofs(Wc))
        @test !iszero(assemble(ai) * xi)
        @test _mf_agree(opi * xi, assemble(ai) * xi)
        # One parallel region per product, whatever the grid: the same bytes at two sizes
        # (the least of five readings, as above).
        bytes = map((17, 301)) do n
            Random.seed!(MF_SEED)
            Wn = gridspace(mesh(domain(interval(0.0, 1.0) × interval(0.0, 1.0)), (n, n + 2), (false, false)))
            κn = Rₕ(Wn, x -> 1 + sum(abs2, x))
            op = matrix_free_operator(
                form(Wn, Wn, (u, v) -> innerₕ(u, v) + inner₊(κn * ∇ₕ(u), ∇ₕ(v))); policy = Parallel())
            xn = randn(size(op, 2))
            y = similar(xn)
            return minimum(alloc_test(mul!, y, op, xn) for _ in 1:5)
        end
        @test bytes[1] == bytes[2]

        # A deepcopy's form has a cache of its own: the copied plan is keyed to it, so the
        # copy keeps the fused sweep and its bytes.
        @testset "deepcopy keeps the plan" begin
            opt = matrix_free_operator(cases[1][2]; dirichlet = :boundary, policy = Parallel())
            dop = deepcopy(opt)
            @test Bramble._mf_plan_for(dop.plan, dop.form)
            @test !Bramble._mf_plan_for(opt.plan, dop.form)
            d1, d2 = deepcopy((opt, opt))
            @test d1 === d2
            @test Bramble._mf_plan_for(d1.plan, d1.form)
            x = randn(size(opt, 2))
            y, yd = similar(x), similar(x)
            @test mul!(yd, dop, x) == mul!(y, opt, x)
            @test minimum(alloc_test(mul!, yd, dop, x) for _ in 1:5) ==
                  minimum(alloc_test(mul!, y, opt, x) for _ in 1:5)
            # The cached geometry is renamed to the copied mesh: read live instead, the
            # copy's weights round apart from the original's.
            ag = form(Wc, Wc, (u, v) -> innerₕ(u, v) + inner₊(∇ₕ(u), ∇ₕ(v)))
            opg = matrix_free_operator(ag; policy = Parallel())
            @test opg.plan.geom isa Bramble._MFGeometry
            g1, g2 = deepcopy((opg, opg))
            @test g1 === g2
            @test mul!(similar(x), g1, x) == mul!(similar(x), opg, x)
        end
    end

    # A sum interpolating on both sides walks each summand on its own leaf, and binds each
    # summand's region to that leaf's marker ids: under `CpuPolyester` on the host
    # (`_mf_host_ast`), the two meshes' label sets differing (#398). `:aa` labels the coarse
    # mesh alone, so only a summand walking the coarse leaf may restrict to it.
    @testset "matrix-free: region per summand" begin
        Random.seed!(MF_SEED)
        sq = interval(0.0, 1.0) × interval(0.0, 1.0)
        Wc = gridspace(mesh(domain(sq, :aa => :left, :ab => :bottom, :east => :right), (7, 6), (false, false)))
        Wf = gridspace(mesh(domain(sq, :east => :right), (13, 11), (false, false)))
        cases = Any[]
        for (U, V, o) in ((Wc, Wf, "coarse trial"), (Wf, Wc, "fine trial")), r in (:boundary, :east)

            push!(cases, ("$o, $r", form(U, V, (u, v) -> innerₕ(πₕ(u), restrict_to(r, v)) + innerₕ(u, πₕ(v)))))
        end
        push!(cases,
            ("fine trial, coarse-only label",
                form(Wf, Wc, (u, v) -> innerₕ(πₕ(u), restrict_to(:aa, v)) + innerₕ(u, πₕ(v)))))
        for (name, a) in cases, p in (Bramble.CpuSerial(), Parallel(), Bramble.CpuPolyester())

            @testset "$name, $(nameof(typeof(p)))" begin
                A = assemble(a)
                op = matrix_free_operator(a; policy = p)
                @test (op.plan isa Bramble._MFFusedPlan) == !(p isa Bramble.CpuSerial)
                x = randn(size(A, 2))
                y0 = randn(size(A, 1))
                @test !iszero(A * x)
                @test _mf_agree(op * x, A * x)
                y = copy(y0)
                mul!(y, op, x, 0.5, 2.0)
                @test _mf_agree(y, 0.5 * (A * x) + 2.0 * y0)
                p isa Bramble.CpuSerial && @test alloc_test(mul!, y, op, x, 0.5, 2.0) == 0
            end
        end
    end

    # An action sink's unit gathers each interior row from the points it reads, carrying a
    # point's stencil along axis 1 (`D₋ₓ` and `D₊ₓ` read the previous row's point, a pair's
    # transposed half by its trial offsets), and scatters only the shell. Grids wide enough
    # for unguarded lines (at least `4 * margin + 1` points; 3D is in the cases above), and
    # the fallbacks: a region restriction and an interpolation scatter, a short axis guards
    # every row, an axis of `2 * margin` points has no interior box, one narrower than that
    # does not peel, and a long stencil or a nested tap scatters. `gathers` is whether every
    # term of the form takes the gather. Each must agree with `assemble`, allocate nothing
    # (but the boxed sum, as it did scattered), and stay bitwise equal under the fused
    # threaded sweep, whose bands cut a 1D grid along the lines themselves.
    @testset "matrix-free: gathered interior" begin
        Random.seed!(MF_SEED)
        sq = interval(0.0, 1.0) × interval(0.0, 1.0)
        W1 = gridspace(mesh(domain(interval(0.0, 1.0)), 19, false))
        W2 = gridspace(mesh(domain(sq, :west => :left), (13, 12), (false, false)))
        Ws = gridspace(mesh(domain(sq), (8, 3), (false, false)))
        Wt = gridspace(mesh(domain(sq), (9, 2), (false, false)))
        Wf = gridspace(mesh(domain(sq), (15, 14), (false, false)))
        κ1 = Rₕ(W1, x -> 1 + x^2)
        κ2 = Rₕ(W2, x -> 1 + sum(abs2, x))
        V = W2 × W2
        dform(W, κ) = form(W, W, (u, v) -> innerₕ(u, v) + inner₊(κ * ∇ₕ(u), ∇ₕ(v)))
        lap(W) = form(W, W, (u, v) -> innerₕ(u, v) + inner₊(∇ₕ(u), ∇ₕ(v)))
        cases = Any[  # Any: each form is its own type, and each Dirichlet label set too
            ("1D diffusion", dform(W1, κ1), :boundary, true),
            ("2D diffusion", dform(W2, κ2), :boundary, true),
            ("forward", form(W2, W2, (u, v) -> innerₕ(D₊ₓ(u), D₊ₓ(v)) + innerₕ(D₋ᵧ(u), v)), nothing, true),
            ("pair", form(W2, W2, (u, v) -> innerₕ(D₋ₓ(u), v) + 2.0 * innerₕ(u, D₋ₓ(v))), (:west,), true),
            ("composite pair",
                form(V,
                    V,
                    (u, v) -> innerₕ(D₋ₓ(u(1)), v(2)) + 3.0 * innerₕ(u(2), D₋ₓ(v(1))) +
                              inner₊(∇ₕ(u(1)), ∇ₕ(v(1))) + 100.0 * innerₕ(u(2), v(2))),
                :boundary, true),
            ("restricted", form(W2, W2, (u, v) -> innerₕ(D₋ₓ(u), v) + innerₕ(κ2 * u, restrict_to(:boundary, v))),
                nothing, false),
            ("test interpolation", form(W2, Wf, (u, v) -> innerₕ(D₋ₓ(πₕ(u)), v) + innerₕ(u, πₕ(v))), nothing, false),
            ("test interpolation, fine trial",
                form(Wf, W2, (u, v) -> innerₕ(D₋ₓ(πₕ(u)), v) + innerₕ(u, πₕ(v))), nothing, false),
            ("short axis", lap(Ws), :boundary, true),
            ("empty interior box", lap(Wt), :boundary, true),
            ("no peel", form(Ws, Ws, (u, v) -> innerₕ(u, D₋ᵧ(D₋ᵧ(v))) + innerₕ(D₋ₓ(u), v)), :boundary, false),
            # These scatter: a sum under the product (boxed), 16 nested entries, and a tap over
            # anything but a (scaled) leaf, however few its entries.
            ("sum under product", form(W2, W2, (u, v) -> innerₕ(D₋ₓ(u) + u, D₋ₓ(v) + v)), nothing, false),
            ("16 entries", form(W2, W2, (u, v) -> innerₕ(D₋ₓ(D₊ₓ(u)), D₋ᵧ(D₊ᵧ(v)))), :boundary, false),
            ("nested tap", form(W2, W2, (u, v) -> innerₕ(D₋ₓ(D₊ₓ(u)), D₋ₓ(v))), nothing, false),
            ("scaled nested tap", form(W2, W2, (u, v) -> innerₕ(D₋ᵧ(κ2 * D₊ᵧ(u)), v)), :boundary, false),
            ("triple tap", form(W2, W2, (u, v) -> innerₕ(D₋ₓ(D₊ₓ(D₋ᵧ(u))), v)), nothing, false),
            ("tap over scaled leaf", form(W2, W2, (u, v) -> innerₕ(D₋ₓ(κ2 * u), D₋ₓ(v))), nothing, true)
        ]
        for (name, a, dl, gathers) in cases
            @testset "$name" begin
                @test Bramble._mf_gathers(a.ast) == gathers
                A = _mf_mat(a, dl)
                op = _mf_op(a, dl)
                x = randn(size(A, 2))
                y0 = randn(size(A, 1))
                @test !iszero(A * x)
                ref = op * x
                @test _mf_agree(ref, A * x)
                y = copy(y0)
                mul!(y, op, x, 0.5, 2.0)
                @test _mf_agree(y, 0.5 * (A * x) + 2.0 * y0)
                name == "sum under product" || @test alloc_test(mul!, y, op, x, 0.5, 2.0) == 0
            end
        end
        # The fused threaded product of each case, as the serial one above. Unit keeps the 1D
        # grid, whose bands cut its lines themselves; each other case's Parallel plan runs
        # under slow.
        @testset "gathered interior, fused threaded" begin
            for (name, a, dl, _) in cases
                WITH_SLOW_TESTS || name == "1D diffusion" || continue
                @testset "$name" begin
                    op = _mf_op(a, dl)
                    x = randn(size(op, 2))
                    ref = op * x
                    opt = dl === nothing ? matrix_free_operator(a; policy = Parallel()) :
                          matrix_free_operator(a; dirichlet = dl, policy = Parallel())
                    @test opt.plan isa Bramble._MFFusedPlan
                    same = startswith(name, "test interpolation") ? _mf_agree : (==)
                    yt = similar(ref)
                    @test all(1:20) do _
                        mul!(yt, opt, x)
                        return same(yt, ref)
                    end
                end
            end
        end
    end

    # The zero-byte cases above are small and carry a coefficient κ, so they never reach the
    # cached geometry, which only a constant-coefficient `inner₊(D₋ᵢu, D₋ᵢv)` reads, nor a
    # large gathered interior. #428's form on graded meshes: one with an empty interior box
    # (an axis of 2 points) and one large, in 2D and 3D. Besides the bytes, the asserts check
    # that every condition the serial walk tests to choose its route holds on the units it
    # walks (`_mf_apply!` to `_mf_walk!`): no unit is paired, each gathers and is peelable,
    # and both `inner₊(D₋ᵢu, D₋ᵢv)` units are answered by the cached geometry the sink
    # carries (`_mf_whole`). They do not prove the branch bodies run the gather and the cache.
    @testset "matrix-free: zero bytes at scale" begin
        for n in ((9, 2), (257, 257), (WITH_3D_TESTS ? ((5, 4, 2), (33, 33, 33)) : ())...)
            W = gridspace(_graded_mesh(n))
            @test !Bramble.is_uniform(mesh(W)(1))
            a = form(W, W, (u, v) -> innerₕ(u, v) + inner₊(∇ₕ(u), ∇ₕ(v)))
            for dl in (nothing, :boundary)
                @testset "$(join(n, '×')) $(something(dl, :none))" begin
                    op = _mf_op(a, dl)
                    @test op.policy === Bramble.CpuSerial()
                    @test Bramble._mf_gathers(a.ast)
                    @test op.geom isa Bramble._MFGeometry
                    @test op.geom.version == Bramble._mesh_version(mesh(W))
                    @test Bramble._mf_sink_geom(op.policy, op.geom) === op.geom
                    # The units and walked space `_mf_apply!` hands to `_mf_walk!`.
                    bound = Bramble._bind_interp_spaces(a.ast, W, W)
                    sp = Bramble.host_weights(Bramble._walked_leaf(bound, W, W))
                    units = Bramble._summands(bound)
                    @test all(p -> p[2] == 0, Bramble._pair_plan(fieldtypes(typeof(units))))
                    ax = axes(Bramble.indices(mesh(sp)))
                    @test all(t -> Bramble._mf_gathers(t), units)
                    @test all(t -> Bramble._peelable(ax, Bramble._stencil_margin(t)), units)
                    sep = filter(t -> t isa Bramble._MFSeparableTerm, units)
                    @test length(sep) == length(n)
                    @test all(t -> Bramble._mf_whole(op.geom, t, sp), sep)
                    A = _mf_mat(a, dl)
                    x = randn(size(A, 2))
                    y0 = randn(size(A, 1))
                    @test _mf_agree(op * x, A * x)
                    y = copy(y0)
                    mul!(y, op, x, 0.5, 2.0)
                    @test _mf_agree(y, 0.5 * (A * x) + 2.0 * y0)
                    @test alloc_test(mul!, y, op, x) == 0
                    @test alloc_test(mul!, y, op, x, 0.5, 2.0) == 0
                end
            end
        end
    end

    # The product on one colour's rows (`_mf_colour_mul!`, #875), the red-black sweep's: a row's
    # colour is the parity of its zero-based index sum on the test grid, Dirichlet rows
    # included. Every colour row must match `mul!`; the rest are left as they come, so `y`
    # starts as NaN to catch a colour row never written.
    @testset "matrix-free: one colour's rows (#875)" begin
        Random.seed!(MF_SEED)
        sizes = ((33, 29), (WITH_3D_TESTS ? ((17, 13, 15),) : ())...)
        for n in sizes, pol in (Bramble.CpuSerial(), Parallel())

            W = gridspace(_graded_mesh(n))
            Wc = gridspace(_graded_mesh(map(k -> (k + 1) ÷ 2, n)))
            κ = Rₕ(W, x -> 1 + sum(abs2, x))
            forms = (("diffusion", form(W, W, (u, v) -> innerₕ(u, v) + inner₊(κ * ∇ₕ(u), ∇ₕ(v)))),
                ("test interpolation", form(Wc, W, (u, v) -> innerₕ(D₋ₓ(πₕ(u)), v) + innerₕ(u, πₕ(v)))))
            for (name, a) in forms, dl in (nothing, :boundary)

                @testset "$(join(n, '×')) $name $(nameof(typeof(pol))) $(something(dl, :none))" begin
                    op = dl === nothing ? matrix_free_operator(a; policy = pol) :
                         matrix_free_operator(a; dirichlet = dl, policy = pol)
                    @test (op.plan isa Bramble._MFFusedPlan) == (pol isa Parallel)
                    x = randn(size(op, 2))
                    ref = similar(x, size(op, 1))
                    mul!(ref, op, x)
                    I = CartesianIndices(size(Bramble.indices(mesh(W))))
                    for c in (0, 1)
                        rows = [q for (q, i) in enumerate(I) if mod(sum(Tuple(i)) - length(n), 2) == c]
                        y = fill(NaN, size(op, 1))
                        Bramble._mf_colour_mul!(y, op, x, c)
                        @test isapprox(y[rows], ref[rows]; rtol = 1e-13)
                    end
                end
            end
        end
        # Five to seven points along axis 1 leave at most one unguarded point per line, serially
        # or in a band cut, of either colour: an empty run of the other colour must still leave
        # the rows after it to the guarded walk. The forms with κ and with `D₊ₓ` gather live
        # weights; the plain `D₋ₓ` one reads the cached geometry.
        @testset "one unguarded point per line" begin
            sizes = ((5,), (6,), (7,), (5, 5), (5, 6), (5, 17), (WITH_3D_TESTS ? ((5, 5, 5),) : ())...)
            for n in sizes, pol in (Bramble.CpuSerial(), Parallel())

                D = length(n)
                Ω = D == 1 ? mesh(domain(interval(0.0, 1.0)), n[1], true) :
                    mesh(domain(reduce(×, ntuple(_ -> interval(0.0, 1.0), D))), n, ntuple(_ -> true, D))
                pts = ntuple(d -> range(0.0, 1.0; length = n[d]) .^ (1 + 0.25d), D)
                Bramble.change_points!(Ω, D == 1 ? pts[1] : pts)
                W = gridspace(Ω)
                κ = Rₕ(W, x -> 1 + sum(abs2, x))
                forms = (("D₋ₓ", form(W, W, (u, v) -> innerₕ(D₋ₓ(u), v))),
                    ("κ diffusion", form(W, W, (u, v) -> innerₕ(u, v) + inner₊(κ * ∇ₕ(u), ∇ₕ(v)))),
                    ("D₊ₓ pair", form(W, W, (u, v) -> innerₕ(D₊ₓ(u), D₊ₓ(v)) + innerₕ(u, v))))
                for (name, a) in forms, dl in (nothing, :boundary)

                    @testset "$(join(n, '×')) $name $(nameof(typeof(pol))) $(something(dl, :none))" begin
                        op = dl === nothing ? matrix_free_operator(a; policy = pol) :
                             matrix_free_operator(a; dirichlet = dl, policy = pol)
                        x = collect(1.0:size(op, 2)) .^ 2
                        ref = op * x
                        I = CartesianIndices(n)
                        for c in (0, 1)
                            rows = [q for (q, i) in enumerate(I) if mod(sum(Tuple(i)) - D, 2) == c]
                            y = fill(NaN, size(op, 1))
                            Bramble._mf_colour_mul!(y, op, x, c)
                            @test all(isapprox.(y[rows], ref[rows]; rtol = 1e-13))
                        end
                    end
                end
            end
        end
    end

    # A sum of more than 32 terms, the `sum40` row of `benchmark/bool_audit.jl`: `_summands`
    # and the walk over it stay allocation-free past 32 entries (gpena/Bramble.jl#992).
    @testset "matrix-free: 40-term sum, 0 B (#992)" begin
        W = gridspace(_graded_mesh((9, 11)))
        a = form(W, W,
            (u, v) -> foldl(+, ntuple(k -> (k + 0.5) * inner₊(∇ₕ(u), ∇ₕ(v)), Val(40))))
        @test length(Bramble._summands(a.ast)) == 40
        op = matrix_free_operator(a)
        x = randn(size(op, 2))
        y = randn(size(op, 1))
        @test _mf_agree(op * x, assemble(a) * x)
        mul!(y, op, x)
        @test alloc_test(mul!, y, op, x) == 0
    end

    # The form call `a(u, v)` sums `vᴴ A u` through the same walk, storing neither `A` nor
    # `A * u`. A complex `v` checks the conjugate; the pairs walk their two terms in turn.
    @testset "form call contracts vᴴAu" begin
        # `_mf_cases()` afresh: the testsets above rebind `cases` to their own lists.
        contract_names = ("2D pair", "composite pair", "two-leaf pair")
        for (name, a, _) in _grid_sample("vᴴAu contract", _mf_cases(), c -> c[1] in contract_names, 3)
            @testset "$name" begin
                A = assemble(a)
                u = randn(size(A, 2))
                v = randn(ComplexF64, size(A, 1))
                @test !iszero(A * u)
                @test isapprox(a(u, v), dot(v, A * u); rtol = 1e-12)
                uₕ = element(trial_space(a))
                parent(uₕ) .= u
                vₕ = element(test_space(a))
                parent(vₕ) .= real.(v)
                @test isapprox(a(uₕ, vₕ), dot(real.(v), A * u); rtol = 1e-12)
            end
        end
    end

    @testset "entries, Dirichlet rows, live data" begin
        W = _mf_spaces()[1]
        κ = Rₕ(W, x -> 1 + x^2)
        c = Ref(2.0)
        a = form(W, W, (u, v) -> c * innerₕ(u, v) + inner₊(κ * ∇ₕ(u), ∇ₕ(v)))
        A = assemble(a; dirichlet = :boundary)
        op = matrix_free_operator(a; dirichlet = :boundary)
        @test [op[i, j] for i in axes(A, 1), j in axes(A, 2)] ≈ Matrix(A) atol = 1e-12
        # Dirichlet rows are identity rows: `(A * x)[i] = x[i]`, columns untouched.
        x = randn(size(A, 2))
        y = op * x
        @test y[1] == x[1] && y[end] == x[end]
        # A coefficient changed in place is read by the next product, as by `assemble!`.
        c[] = 5.0
        Rₕ!(κ, x -> 3 + x)
        @test _mf_agree(op * x, assemble(a; dirichlet = :boundary) * x)
        @test_throws DimensionMismatch mul!(zeros(3), op, x)
        # Only the matrix's rows are read from a `dirichlet` pair; the values are not.
        @test _mf_agree(matrix_free_operator(a; dirichlet = :boundary => (x -> 1.0)) * x, op * x)
    end

    # The sinks hold the Dirichlet mask as `BitVector` chunk words, and the cached geometry
    # names its mesh by the walk state's uid and version: a space rebuilt around a copy of
    # the state (as an in-task rebuild does) hits, a copied or other mesh, or a moved one,
    # misses. A 70-point axis puts mask bits past the first 64-bit word.
    @testset "sink mask words, geometry identity" begin
        W = gridspace(_graded_mesh((70, 5)))
        a = form(W, W, (u, v) -> innerₕ(u, v) + inner₊(∇ₕ(u), ∇ₕ(v)))
        op = _mf_op(a, :boundary)
        bm = Bramble.index_in_marker(mesh(W), :boundary)
        @test 0 < count(bm) < length(bm) && length(bm) > 64
        n = length(bm)
        s = Bramble.ActionSink(zeros(n), zeros(n), 1.0, Bramble._mf_mask(op))
        @test s.mask isa Bramble._MFMask{Vector{UInt64}}
        ps = Bramble._pair_action_sink(s, 1.0, 1.0, 0, 0, 0)
        live(m, r) = Bramble._mf_live(m, r)
        @test all(r -> live(s.mask, r) == live(ps.mask, r) == !bm[r], 1:n)
        @test op.geom isa Bramble._MFGeometry
        @test op.geom.uid == Bramble._walk_mesh(mesh(W)).uid
        term = first(filter(t -> t isa Bramble._MFSeparableTerm, Bramble._summands(a.ast)))
        sp = Bramble.host_weights(W)
        st = deepcopy(Bramble._walk_mesh(mesh(sp)))
        rebuilt = Bramble.ScalarGridSpace(st, deepcopy(sp.weights))
        @test Bramble._mf_evaluator(op.geom, term, sp) !== nothing
        @test Bramble._mf_evaluator(op.geom, term, rebuilt) !== nothing
        @test Bramble._mf_evaluator(op.geom, term, deepcopy(sp)) === nothing
        other = Bramble.host_weights(gridspace(_graded_mesh((70, 5))))
        @test Bramble._mf_evaluator(op.geom, term, other) === nothing
        x = randn(n)
        @test _mf_agree(op * x, _mf_mat(a, :boundary) * x)
        moved = (range(0.0, 1.0; length = 70) .^ 1.1, range(0.0, 1.0; length = 5))
        Bramble.change_points!(mesh(W), moved)
        @test Bramble._mf_evaluator(op.geom, term, Bramble.host_weights(W)) === nothing
    end

    # An operator caches the cell each point of the walked mesh falls in, per interpolation
    # side, and the product reads it instead of searching (#999). The table holds exactly
    # what the search returns, so the product is bitwise the one walking the bare AST, and
    # a point outside the source's domain is searched live under the node's `outside`. A
    # copy rebuilds its tables for its own meshes; a moved mesh throws, as `assemble!` does.
    @testset "πₕ cell tables (#999)" begin
        Ωc = _graded_mesh((9, 7))
        Wc, Wf = gridspace(Ωc), gridspace(_graded_mesh((17, 13)))
        a = form(Wc, Wf, (u, v) -> innerₕ(πₕ(u), v) + innerₕ(u, πₕ(v)))
        live(op, x) = (y = zeros(size(op, 1));
            Bramble._mf_apply!(Bramble.CpuSerial(), Bramble.ActionSink(y, x, 1.0, nothing),
                op.form);
            y)
        for pol in (Bramble.CpuSerial(), Bramble.CpuThreaded())
            op = matrix_free_operator(a; policy = pol)
            c = op.geom
            @test c isa Bramble._MFInterpCache
            for (t, Ωs, Ωw) in ((c.trial, mesh(Wc), mesh(Wf)), (c.test, mesh(Wf), mesh(Wc)))
                want = [Bramble._interp_cell_frac(Ωs, Bramble.point(Ωw, I), :error)
                        for I in Bramble.indices(Ωw)]
                @test isequal(t.cells, vec(want))
            end
            # The threaded product walks the test-side term after the bands: equal up to
            # rounding to the serial walk, bitwise when serial.
            same(p, q) = pol isa Bramble.CpuSerial ? isequal(p, q) : _mf_agree(p, q)
            x = randn(size(op, 2))
            @test same(op * x, live(op, x))
            @test _mf_agree(op * x, assemble(a) * x)
            # Built once: the products above kept the tables the operator was built with.
            @test op.geom === c && op.geom.trial.cells === c.trial.cells
            # A table recorded at another source version is rebuilt before the product
            # reads it; its cells here are all the first point's, so a product reading
            # them would differ from the live walk.
            t = c.trial
            bad = Bramble._MFInterpTable(fill(first(t.cells), length(t.cells)), t.src_uid,
                t.src_version - 1, t.uid, t.version)
            op.geom = Bramble._MFInterpCache(c.geom, bad, c.test)
            @test same(op * x, live(op, x))
            @test op.geom.trial.src_version == t.src_version
            @test isequal(op.geom.trial.cells, t.cells)
            cp = deepcopy(op)
            @test same(cp * x, live(cp, x))
            # The trial side's source is the trial mesh, read on the test mesh.
            uid(W) = Bramble._walk_mesh(mesh(W)).uid
            @test cp.geom.trial.src_uid == uid(trial_space(cp.form)) != c.trial.src_uid
            @test cp.geom.trial.uid == uid(test_space(cp.form)) != c.trial.uid
        end
        # Fine points past the coarse domain's right end take cell `0` and the search.
        Wo = gridspace(mesh(domain(box((0.0, 0.0), (1.25, 1.0))), (11, 7), (false, false)))
        for (o, throws) in ((:error, true), (:clamp, false), (:extrapolate, false))
            ao = form(Wc, Wo, (u, v) -> innerₕ(πₕ(u; outside = o), v))
            op = matrix_free_operator(ao)
            cells = op.geom.trial.cells
            @test any(e -> e[1][1] == 0, cells) && any(e -> e[1][1] > 0, cells)
            x = randn(size(op, 2))
            if throws
                @test_throws ArgumentError op * x
            else
                @test isequal(op * x, live(op, x))
                @test _mf_agree(op * x, assemble(ao) * x)
            end
        end
        op = matrix_free_operator(a)
        x = randn(size(op, 2))
        Bramble.change_points!(Ωc, (range(0.0, 1.0; length = 9) .^ 1.6,
            range(0.0, 1.0; length = 7) .^ 0.8))
        @test_throws ArgumentError op * x
        a2 = form(gridspace(Ωc), Wf, (u, v) -> innerₕ(πₕ(u), v) + innerₕ(u, πₕ(v)))
        op2 = matrix_free_operator(a2)
        @test _mf_agree(op2 * x, assemble(a2) * x)
    end

    # More test rows than trial columns: a row in Γ_D past the last column has no diagonal,
    # so the assembled matrix leaves it zero and `x` must not be read there. `x` is a view
    # into a longer buffer, so an out-of-range read would pick up the `1e6` past its end.
    @testset "rectangular Dirichlet rows" begin
        Ωc = mesh(domain(interval(0.0, 1.0)), 9, false)
        Ωf = mesh(domain(interval(0.0, 1.0)), 13, false)
        Wc, Wf = gridspace(Ωc), gridspace(Ωf)
        V = Wc × Wc
        for (name, a) in (
            ("πₕ onto finer", form(Wc, Wf, (u, v) -> innerₕ(πₕ(u), v))),
            ("scalar to composite", form(Wc, V, (u, v) -> innerₕ(u, v(1)) + innerₕ(D₋ₓ(u), v(2))))
        )
            @testset "$name" begin
                A = assemble(a; dirichlet = :boundary)
                op = matrix_free_operator(a; dirichlet = :boundary)
                @test size(op, 1) > size(op, 2)
                buf = fill(1.0e6, size(A, 1))
                buf[1:size(A, 2)] .= randn(size(A, 2))
                x = view(buf, 1:size(A, 2))
                @test _mf_agree(op * x, A * x)
                y0 = randn(size(A, 1))
                y = copy(y0)
                mul!(y, op, x, 0.5, 2.0)
                @test _mf_agree(y, 0.5 * (A * x) + 2.0 * y0)
                @test [op[i, j] for i in axes(A, 1), j in axes(A, 2)] == Matrix(A)
            end
        end
    end

    # `dirichlet_components` limits Γ_D to the named leaves, as it does in `assemble`.
    @testset "dirichlet_components" begin
        W = _mf_spaces()[1]
        V = W × W
        a = form(V, V, (u, v) -> inner₊(∇ₕ(u(1)), ∇ₕ(v(1))) + innerₕ(u(2), v(2)) + innerₕ(u(1), v(2)))
        x = randn(ndofs(V))
        for comps in (1, 2, (1, 2), nothing)
            A = assemble(a; dirichlet = :boundary, dirichlet_components = comps)
            op = matrix_free_operator(a; dirichlet = :boundary, dirichlet_components = comps)
            @test _mf_agree(op * x, A * x)
        end
        @test !(matrix_free_operator(a; dirichlet = :boundary) * x ≈
                assemble(a; dirichlet = :boundary, dirichlet_components = 2) * x)
        @test_throws ArgumentError matrix_free_operator(
            a; dirichlet = :boundary, dirichlet_components = 3)
        Ws = _mf_spaces()[1]
        as = form(Ws, Ws, (u, v) -> innerₕ(u, v))
        @test_throws ArgumentError matrix_free_operator(
            as; dirichlet = :boundary, dirichlet_components = 2)
    end

    # Leaves of different types, a Float64 leaf beside a Float32 one: every block is reached
    # by a static walk over the leaf tuple, not a runtime index into it (#553). Each block
    # row of `op * x` is checked against the forms on the scalar leaf spaces; the Dirichlet
    # rows, on the second leaf only, are the identity. A coupled block needs its two leaves
    # on one mesh, so the Float32 leaf takes the Float64 leaf's graded points, rounded to
    # Float32 first so the two compare equal.
    @testset "mixed-type leaves (#553)" begin
        m = 9
        pts = Float32.(collect(range(0.0, 1.0; length = m)) .^ 1.5)
        Ω1 = mesh(domain(interval(0.0, 1.0)), m, false)
        Bramble.set_points!(Ω1, Float64.(pts))
        Ω2 = mesh(domain(interval(0.0f0, 1.0f0)), m, false; backend = backend(Float32))
        Bramble.set_points!(Ω2, pts)
        @test Bramble._same_mesh(Ω1, Ω2)
        W1, W2 = gridspace(Ω1), gridspace(Ω2)
        V = W1 × W2
        k(u, v) = innerₕ(u, v) + Bramble.inner₊ₓ(D₋ₓ(u), D₋ₓ(v))
        ref(f, Wu, Wv) = Matrix(assemble(form(Wu, Wv, f)))
        A11, A22 = ref(k, W1, W1), ref(k, W2, W2)
        A21, A12 = ref(innerₕ, W1, W2), 3 * ref(innerₕ, W2, W1)
        pinned = (m + 1, 2m)  # the boundary points of leaf 2
        # Float32 tolerance: the rows of leaf 2 are computed in its precision.
        agree32(y, z) = isapprox(y, z; rtol = 1e-6)
        forms = (
            ("diagonal", (u, v) -> k(u, v), [A11 zeros(m, m); zeros(m, m) A22]),
            ("named pair", (u, v) -> innerₕ(u(1), v(2)) + 3 * innerₕ(u(2), v(1)),
                [zeros(m, m) A12; A21 zeros(m, m)]),
            ("diagonal and named", (u, v) -> k(u, v) + innerₕ(u(1), v(2)) +
                                             3 * innerₕ(u(2), v(1)),
                [A11 A12; A21 A22])
        )
        Random.seed!(MF_SEED)
        for (name, f, R) in forms
            @testset "$name" begin
                a = form(V, V, f)
                x = randn(2m)
                op = matrix_free_operator(a)
                @test agree32(op * x, R * x)
                @test alloc_test(mul!, zeros(2m), op, x) == 0
                @test alloc_test(mul!, zeros(2m), op, x, 0.5, 2.0) == 0

                opd = matrix_free_operator(a; dirichlet = :boundary, dirichlet_components = 2)
                y = opd * x
                free = setdiff(1:(2m), pinned)
                @test agree32(y[free], (R * x)[free])
                @test all(r -> y[r] == x[r], pinned)
                @test alloc_test(mul!, zeros(2m), opd, x) == 0
            end
        end
    end

    # An `Integer` or `Bool` α enters the walk in the operator's element type, so it
    # compiles no walk instance beyond a float α's and gives its bits (#991); a float or
    # `Dual` α keeps its type, a `Float64` one on a `Float32` operator unrounded.
    @testset "Integer and Bool α (#991)" begin
        g(n, k) = collect(range(0.0, 1.0; length = n)) .^ (1.2 + 0.2k)
        Ω = mesh(domain(Bramble.box((0.0, 0.0), (1.0, 1.0))), (9, 11))
        Bramble.change_points!(Ω, (g(9, 1), g(11, 2)))
        W = gridspace(Ω)
        a = form(W, W, (u, v) -> innerₕ(D₋ₓ(u), D₋ₓ(v)) + innerₕ(D₋ᵧ(u), v) +
                                 3.0 * innerₕ(u, v))
        op = matrix_free_operator(a; dirichlet = :boundary)
        n = size(op, 1)
        x = collect(range(0.1, 1.0; length = n))
        y0 = collect(range(-1.0, 1.0; length = n))
        walks() = sum(m -> count(!isnothing, Base.specializations(m)),
            [collect(methods(Bramble._mf_gather!));
             collect(methods(Bramble._mf_scatter_shell!))])
        yf = copy(y0)
        mul!(yf, op, x, -1.0, 1.0)
        c = walks()
        yi = copy(y0)
        mul!(yi, op, x, -1, 1)
        yb = copy(y0)
        mul!(yb, op, x, true, true)
        y3 = zeros(n)
        mul!(y3, op, x)
        @test walks() == c
        @test yi == yf
        yt = copy(y0)
        mul!(yt, op, x, 1.0, 1.0)
        @test yb == yt
        @test y3 == op * x
        @test y3 == mul!(zeros(n), op, x, 1.0, 0.0)

        # `false` stays a strong zero on every row, `NaN` in `x` or not, and a `BigInt` α
        # widens the product as `big(3) * w` does, rounding once on store.
        xn = copy(x)
        xn[50] = NaN
        yz = mul!(copy(y0), op, xn, false, true)
        @test yz == y0
        ybig = mul!(fill(1.0, n), op, x, big(3), 1)
        @test ybig == mul!(fill(1.0, n), op, x, big(3.0), 1)
        @test ybig != mul!(fill(1.0, n), op, x, 3.0, 1)

        @test Bramble._mf_alpha(Float64, -1) === -1.0
        @test Bramble._mf_alpha(Float32, true) === 1.0f0
        @test Bramble._mf_alpha(Float64, big(3)) == big(3)
        @test Bramble._mf_alpha(Float64, big(3)) isa BigInt
        @test Bramble._mf_alpha(Float32, 0.1) === 0.1
        @test Bramble._mf_alpha(Float64, 0.5f0) === 0.5f0
        @test Bramble._mf_alpha(Float64, 2.0im) === 2.0im
        d = ForwardDiff.Dual(2.0, 1.0)
        @test Bramble._mf_alpha(Float64, d) === d
        yd = mul!(zeros(typeof(d), n), op, x, d, false)
        @test ForwardDiff.value.(yd) == mul!(zeros(n), op, x, 2.0, false)
        @test ForwardDiff.partials.(yd, 1) == mul!(zeros(n), op, x, 1.0, false)
    end

    # Both `show` forms print one line, never the dense printer's one product per entry.
    @testset "show is a one-line summary" begin
        W = _mf_spaces()[1]
        op = matrix_free_operator(form(W, W, (u, v) -> innerₕ(u, v)); dirichlet = :boundary)
        s2 = repr(op)
        s3 = repr(MIME"text/plain"(), op)
        @test s2 == s3
        @test s2 == "17×17 MatrixFreeOperator{Float64} with Dirichlet rows on (:boundary,)"
        @test sprint(print, op) == s2
    end

    @testset "GpuPolicy refused (milestone 38)" begin
        W = _mf_spaces()[1]
        a = form(W, W, (u, v) -> innerₕ(u, v))
        err = try
            matrix_free_operator(a; policy = Bramble.GpuKernel())
            nothing
        catch e
            e
        end
        @test err isa ArgumentError
        @test occursin("milestone/38", sprint(showerror, err))
    end
end

end # module
