module FormSimplifierTests

using Test
using Bramble
using LinearAlgebra: Diagonal, issymmetric, isposdef
using SparseArrays: nnz
using Random: seed!
using ForwardDiff: ForwardDiff # loads DifferentiationInterface's ForwardDiff backend
using DifferentiationInterface: AutoForwardDiff
import DifferentiationInterface as DI
using Kronecker: Kronecker
using ..TestUtils: WITH_SLOW_TESTS, WITH_3D_TESTS, _grid_sample
using Bramble:
               D₋ᵧ,
               IdentityOperator,
               ZeroOperator,
               OperatorAdd,
               OperatorScale,
               GridFunctionScale,
               BilinearProduct,
               LinearProduct,
               InterpolationNode,
               DiracSource,
               ShiftNode,
               shift_op,
               source_function,
               dirac,
               simplify_ast,
               resolve_ast,
               resolve_form_ast,
               trial_function,
               test_function,
               form,
               assemble,
               Innerh,
               Innerplus,
               D₋₂,
               D₋ₓ,
               D₊ₓ,
               Dcₓ,
               D₊ᵧ,
               ∇₊ₕ,
               Mₓ,
               jumpₓ,
               inner₊ᵧ,
               inner₊ₓ,
               weights,
               S₊ₓ,
               S₋ₓ,
               forward_shift,
               backward_shift

# `simplify_ast` rewrites only the algebraic layer (`OperatorAdd`, `OperatorScale`,
# `GridFunctionScale`) that `ast.jl`'s `+`/`*`/`/` overloads build: zero terms drop out and
# nested static scales fold. Every check here is against either
# a hand-built reference matrix or a form assembled through a completely different call --
# never against another call to the code under test.

@testset "AST algebraic simplification" begin
    Ωₕ = mesh(domain(interval(0.0, 1.0) × interval(0.0, 1.0)), (5, 6), (true, true))
    Wₕ = gridspace(Ωₕ)
    A = IdentityOperator(Wₕ)   # a leaf standing in for an arbitrary operator
    B = D₋ₓ(A)                 # a second leaf, structurally different from `A`

    # `S` and `T` are inner products of a trial and a test function, the shape every form
    # built from operators alone has; `A` and `B` carry the grid space in a field.
    S = innerₕ(trial_function(Wₕ), test_function(Wₕ))
    T = inner₊ₓ(D₋ₓ(trial_function(Wₕ)), D₋ₓ(test_function(Wₕ)))

    @testset "Zero and identity" begin
        @test simplify_ast(0 * A) isa ZeroOperator
        @test simplify_ast(1 * A) === A

        # A floating-point coefficient is deliberately left alone, however it compares to
        # `0` or `1`: collapsing on the value would make the node
        # type -- and so the `AST` type parameter of any form built from it -- depend on a
        # number the compiler need not know, which costs `form` its inferred return type
        # for a runtime coefficient and raises `IllegalTypeAnalysisException` under Enzyme.
        @test simplify_ast(0.0 * A) isa OperatorScale
        @test simplify_ast(1.0 * A) isa OperatorScale

        # the zero side of a sum vanishes from the tree entirely, on either side
        @test simplify_ast(A + 0 * B) === A
        @test simplify_ast(0 * B + A) === A

        # `c * 0 == 0` regardless of what scales it, including a dynamic coefficient
        β = Ref(3.0)
        @test simplify_ast(β * (0 * A)) isa ZeroOperator

        # nested static scalars fold: `c1 * (c2 * A) -> (c1 * c2) * A`
        s = simplify_ast(2 * (3 * A))
        @test s isa OperatorScale
        @test s.scalar == 6
        @test s.inner_op === A

        # ... but never across a `RefValue`: its value can change after the form is built
        r = simplify_ast(3 * (β * A))
        @test r isa OperatorScale
        @test r.scalar == 3
        @test r.inner_op isa OperatorScale
        @test r.inner_op.scalar === β
        @test r.inner_op.inner_op === A
    end

    @testset "Int folding throws on overflow" begin
        # gpena/Bramble.jl#704: wrapping `Int` arithmetic turned `2^32 * (2^32 * S)` into a
        # `ZeroOperator`.
        u, v = trial_function(Wₕ), test_function(Wₕ)
        @test_throws OverflowError simplify_ast(2^32 * (2^32 * S))
        @test_throws OverflowError simplify_ast(innerₕ(2^32 * u, 2^32 * v))
        # the largest products that fit still fold exactly
        c = simplify_ast(2^31 * (2^31 * S))
        @test c isa OperatorScale && c.scalar === 2^62 && c.inner_op === S
        c = simplify_ast(innerₕ(2^31 * u, 2^31 * v))
        @test c isa OperatorScale && c.scalar === 2^62 && c.inner_op === S
    end

    @testset "Idempotent and recursive" begin
        vₕ_deep = Rₕ(Wₕ, x -> x[1])

        # simplifying an already-simplified tree is a no-op, here one the pass rebuilt
        t = simplify_ast(2 * (3 * A) + (0 * T + 1 * B))
        @test t isa OperatorAdd && t.right_op === B
        @test simplify_ast(t) === t

        # the rules apply however deep the algebra sits, not only at the root: a zero term
        # drops, a unit scale goes and a nested scale folds, three sums down
        nested = simplify_ast(S + (0 * T + (1 * (2 * (3 * S)))))
        @test nested isa OperatorAdd
        @test nested.left_op === S
        @test nested.right_op isa OperatorScale
        @test nested.right_op.scalar == 6
        @test nested.right_op.inner_op === S
        @test simplify_ast(nested) === nested

        # the zero and identity collapses themselves are leaf-agnostic -- they read the
        # coefficient, not the subtree -- so they still reach a data-carrying leaf
        @test simplify_ast(A + (0 * B + (1 * A))) isa OperatorAdd
        @test simplify_ast(0 * (vₕ_deep * B)) isa ZeroOperator
    end
end

# Full construction -> assembly round trips, checked against matrices built by code that
# shares nothing with the simplifier: either direct linear algebra, or a second `form` call
# whose own AST never touches the rule under test.
@testset "Simplified forms assemble correctly" begin
    S = interval(0.0, 1.0) × interval(0.0, 1.0)
    Ωₕ = mesh(domain(S, :walls => boundary_symbols(S)), (9, 7), (true, true))
    Wₕ = gridspace(Ωₕ)

    H = Matrix(Diagonal(collect(weights(Wₕ, Innerh()))))

    @testset "zero-scaled term: pattern elided" begin
        a_ref = form(Wₕ, Wₕ, (u, v) -> innerₕ(u, v))
        a_zero = form(Wₕ, Wₕ, (u, v) -> innerₕ(u, v) + 0 * inner₊ₓ(D₋ₓ(u), D₋ₓ(v)))

        A_ref = assemble(a_ref)
        A_zero = assemble(a_zero)
        @test Matrix(A_zero) ≈ Matrix(A_ref)
        # the zero-scaled `inner₊ₓ(D₋ₓ(u), D₋ₓ(v))` term contributes nothing to the
        # pattern: without elision it would add its own (much wider) stencil's nonzeros.
        @test nnz(A_zero) == nnz(A_ref)
        @test !(resolve_form_ast(a_zero) isa OperatorAdd)

        # The integer `0` above is what buys that, and the restriction is deliberate:
        # a floating-point `0.0` keeps its term, so the matrix
        # still holds the stiffness band as stored zeros. Same numbers, wider pattern.
        a_zero_float = form(Wₕ, Wₕ, (u, v) -> innerₕ(u, v) + 0.0 * inner₊ₓ(D₋ₓ(u), D₋ₓ(v)))
        A_zero_float = assemble(a_zero_float)
        @test Matrix(A_zero_float) ≈ Matrix(A_ref)
        @test nnz(A_zero_float) > nnz(A_ref)
    end

    # Two terms scaled by the same `Ref` stay two terms, and both track its updates
    # (gpena/Bramble.jl#527).
    @testset "RefValue coefficient tracks updates" begin
        β = Ref(1.0)
        a = form(Wₕ, Wₕ, (u, v) -> β * innerₕ(u, v) + β * innerₕ(u, v))
        @test resolve_form_ast(a) isa OperatorAdd

        @test Matrix(assemble(a)) ≈ 2 .* H
        β[] = 3.0
        @test Matrix(assemble(a)) ≈ 6 .* H
    end
end

# A sum is kept as written (gpena/Bramble.jl#771): no two terms are merged, whatever they
# share. The tree keeps every term and coefficient, and each matrix equals the sum of its
# terms assembled one form at a time, on a non-uniform mesh.
_rt_two_term(θ::Float64, W) = form(W, W,
    (u, v) -> θ * innerₕ(D₋ₓ(u), D₊ₓ(v)) + innerₕ(D₋ₓ(u), D₋ᵧ(v)))

@testset "Sums kept as written" begin
    Wₕ = gridspace(mesh(domain(interval(0.0, 1.0) × interval(0.0, 1.0)), (9, 8),
        (false, false)))
    A = IdentityOperator(Wₕ)
    B = D₋ₓ(A)
    M(g) = Matrix(assemble(form(Wₕ, Wₕ, g)))

    @testset "the tree" begin
        # one `Ref` on both terms stays on both, by identity, and is never read
        β = Ref(1.5)
        f = simplify_ast(β * A + β * B)
        @test f isa OperatorAdd
        @test f.left_op.scalar === β && f.right_op.scalar === β
        @test f.left_op.inner_op === A && f.right_op.inner_op === B
        # a difference of two equal terms is not collapsed to zero
        d = simplify_ast(A - A)
        @test d isa OperatorAdd && !(d isa ZeroOperator)
    end

    @testset "the matrix" begin
        # the same grid-function scaling in two terms
        gₕ = Rₕ(Wₕ, x -> 1.0 + x[1])
        @test M((u, v) -> 2 * innerₕ(gₕ * u, v) + 3 * innerₕ(gₕ * u, v)) ≈
              5 .* M((u, v) -> innerₕ(gₕ * u, v))
        # four terms, two pairs sharing an argument, one scaled
        @test M((u, v) -> innerₕ(D₋ₓ(u), D₊ₓ(v)) + innerₕ(Dcₓ(u), D₊ᵧ(v)) +
                          innerₕ(D₊ᵧ(u), D₋ᵧ(v)) + 2 * innerₕ(D₋ₓ(u), D₋ᵧ(v))) ≈
              M((u, v) -> innerₕ(D₋ₓ(u), D₊ₓ(v))) + M((u, v) -> innerₕ(Dcₓ(u), D₊ᵧ(v))) +
              M((u, v) -> innerₕ(D₊ᵧ(u), D₋ᵧ(v))) + 2 .* M((u, v) -> innerₕ(D₋ₓ(u), D₋ᵧ(v)))
        # two distinct `Ref`s, one changed after `form`: the next assembly reads it
        a, b = Ref(2.0), Ref(3.0)
        coef = form(Wₕ, Wₕ,
            (u, v) -> innerₕ(a * D₋ₓ(u), D₊ₓ(v)) + innerₕ(b * D₋ₓ(u), D₋ᵧ(v)))
        @test simplify_ast(coef.ast) === coef.ast
        a[] = 5.0
        @test Matrix(assemble(coef)) ≈
              5.0 .* M((u, v) -> innerₕ(D₋ₓ(u), D₊ₓ(v))) +
              3.0 .* M((u, v) -> innerₕ(D₋ₓ(u), D₋ᵧ(v)))
    end

    # a runtime `Float64` coefficient on one of two terms keeps `form` concrete
    @test isconcretetype(only(Base.return_types(_rt_two_term, (Float64, typeof(Wₕ)))))
end

# Scalar lifting out of an inner product, component distribution on a component-mixing sum
# inside one, nested grid-function scales, and shifts kept as built. Each reaches one layer
# deeper than the rules above (into `BilinearProduct`/`LinearProduct`/`ShiftNode`), so every
# one gets its own structural check plus a numeric check against an independent reference.
@testset "Scalar lifting out of inner products" begin
    Ωₕ = mesh(domain(interval(0.0, 1.0) × interval(0.0, 1.0)), (5, 6), (true, true))
    Wₕ = gridspace(Ωₕ)
    A = IdentityOperator(Wₕ)
    B = D₋ₓ(A)

    @testset "The rewrite itself" begin
        s = simplify_ast(innerₕ(2 * A, B))
        @test s isa OperatorScale
        @test s.scalar == 2
        @test s.inner_op isa BilinearProduct
        @test s.inner_op.left_op === A
        @test s.inner_op.right_op === B

        @test simplify_ast(innerₕ(A, 3 * B)).scalar == 3
        @test simplify_ast(innerₕ(2 * A, 3 * B)).scalar == 6

        # a zero coefficient on either side collapses the whole product, not just its side
        @test simplify_ast(innerₕ(0 * A, B)) isa ZeroOperator
        @test simplify_ast(innerₕ(A, 0 * B)) isa ZeroOperator
    end

    @testset "restores symmetry/SPD detection" begin
        # Before this rule, `innerₕ(2 * D₋ₓ(u), D₋ₓ(v))`'s trial side is an `OperatorScale`
        # and its test side a bare `BackwardDifference` -- different top-level types, so
        # `_same_operator_shape` (symmetry.jl) answered `false` even though `2 * ⟨Lu, Lv⟩`
        # is exactly the symmetric, positive-semidefinite shape it exists to recognise.
        a_hidden = form(Wₕ, Wₕ, (u, v) -> innerₕ(2 * D₋ₓ(u), D₋ₓ(v)))
        @test issymmetric(a_hidden)
        @test isposdef(a_hidden)
        @test issymmetric(Matrix(assemble(a_hidden)))

        # A negative lifted scale is still symmetric, but no longer positive-definite.
        a_neg = form(Wₕ, Wₕ, (u, v) -> innerₕ(-2 * D₋ₓ(u), D₋ₓ(v)))
        @test issymmetric(a_neg)
        @test !isposdef(a_neg)
    end

    # Each term of a sum lifts its own scalar; the two terms stay two.
    @testset "lifted scalar: bilinear sum" begin
        a = form(Wₕ, Wₕ, (u, v) -> innerₕ(2 * D₋ₓ(u), v) + innerₕ(3 * D₋ₓ(u), v))
        ast = resolve_form_ast(a)
        @test ast isa OperatorAdd
        @test ast.left_op isa OperatorScale && ast.left_op.scalar == 2
        @test ast.right_op isa OperatorScale && ast.right_op.scalar == 3
        @test ast.left_op.inner_op isa BilinearProduct
        @test ast.right_op.inner_op isa BilinearProduct
        @test Matrix(assemble(a)) ≈
              5 .* Matrix(assemble(form(Wₕ, Wₕ, (u, v) -> innerₕ(D₋ₓ(u), v))))
    end

    @testset "lifting: symbolic source, linear" begin
        # `2 * fₕ` for a plain `VectorElement` `fₕ` is an *eager* numeric scaling (the
        # source side is eager, per the forms tutorial) and never builds an `OperatorScale`
        # at all -- there is nothing for this rule to lift there. A `SourceFunction` (as
        # `πₕ(uₕ)` also builds) is a genuine `LazyOp`, so scaling *that* does.
        sf = source_function(x -> x[1] + 1, Val(2))
        l = form(Wₕ, v -> innerₕ(2 * sf, v) + innerₕ(3 * sf, v))
        ast = resolve_form_ast(l)
        @test ast isa OperatorAdd
        @test ast.left_op isa OperatorScale && ast.left_op.scalar == 2
        @test ast.right_op isa OperatorScale && ast.right_op.scalar == 3
        @test ast.left_op.inner_op isa LinearProduct
        @test assemble(l) ≈ 5 .* assemble(form(Wₕ, v -> innerₕ(sf, v)))
    end

    # Lifting a DiracSource.
    @testset "lifting: DiracSource, linear" begin
        # `dirac(...)` (a `DiracSource`) is a genuine `LazyOp` source exactly like
        # `source_function` above, so it lifts the same way: each coefficient out of its own
        # inner product, the two terms left two.
        d = dirac((0.3, 0.4), 1.0)
        @test d isa DiracSource
        l = form(Wₕ, v -> innerₕ(2 * d, v) + innerₕ(3 * d, v))
        ast = resolve_form_ast(l)
        @test ast isa OperatorAdd
        @test ast.left_op isa OperatorScale
        @test ast.left_op.inner_op isa LinearProduct
        @test ast.right_op isa OperatorScale
        @test assemble(l) ≈ 5 .* assemble(form(Wₕ, v -> innerₕ(d, v)))

        # a zero-scaled DiracSource collapses like any other source
        l_zero = form(Wₕ, v -> innerₕ(0 * d, v))
        @test resolve_form_ast(l_zero) isa ZeroOperator
    end
end

# Nested grid-function scales are not fused into one precomputed array: each keeps reading
# its own coefficient at evaluation time, so an in-place change to either one reaches the next
# `assemble!`. The reference is a freshly built form, and the diagonal
# of the bilinear case is checked against the hand-built product.
@testset "simplifier: nested scales stay live" begin
    for Ωₕ in (mesh(domain(interval(0.0, 1.0)), 9, true),
        mesh(domain(interval(0.0, 1.0) × interval(0.0, 1.0)), (5, 6), (false, true)))
        Wₕ = gridspace(Ωₕ)
        uₕ = Rₕ(Wₕ, x -> x[1] + 1.0)
        wₕ = Rₕ(Wₕ, x -> x[end] + 2.0)
        H = Matrix(Diagonal(collect(weights(Wₕ, Innerh()))))

        a = form(Wₕ, Wₕ, (U, V) -> innerₕ(uₕ * (wₕ * U), V))
        ast = resolve_form_ast(a)
        @test ast isa BilinearProduct
        @test ast.left_op isa GridFunctionScale
        @test ast.left_op.inner_op isa GridFunctionScale

        linear = (() -> form(Wₕ, v -> innerₕ(1.0, uₕ * (uₕ * v))),
            () -> form(Wₕ, v -> innerₕ(1.0, uₕ * (wₕ * v))))
        ls = map(mk -> mk(), linear)
        bs = map(assemble, ls)
        A = assemble(a)
        @test Matrix(A) ≈ Diagonal(parent(uₕ) .* parent(wₕ)) * H

        parent(uₕ) .*= 3
        parent(wₕ) .+= 1
        for k in eachindex(ls)
            assemble!(bs[k], ls[k])
            @test bs[k] ≈ assemble(linear[k]())
        end
        assemble!(A, a)
        @test Matrix(A) ≈ Diagonal(parent(uₕ) .* parent(wₕ)) * H
    end
end

# A shift by a runtime amount, along a `Val` direction: `simplify_ast` keeps every shift as
# built, so the node type never depends on the amount and `form` infers concretely
# (gpena/Bramble.jl#530).
_rt_shift(k::Int, W) = form(W, W, (u, v) -> innerₕ(shift_op(u, Val(1), k), v))

@testset "Shift kept as built" begin
    Ωₕ = mesh(domain(interval(0.0, 1.0) × interval(0.0, 1.0)), (5, 6), (true, true))
    Wₕ = gridspace(Ωₕ)
    A = IdentityOperator(Wₕ)

    # neither `Shift₀` nor nested shifts fold: the amount is a field, not a type parameter
    for op in (shift_op(A, 1, 0), shift_op(shift_op(A, 1, 2), 1, 3),
        shift_op(shift_op(A, 1, 2), 1, -2), shift_op(shift_op(A, 1, 2), 2, 3))
        @test simplify_ast(op) === op
    end

    u = Bramble.TrialFunction{2, 1}()
    for op in (S₊ₓ(u), S₊ₓ(S₊ₓ(u)), S₊ₓ(S₋ₓ(u)), shift_op(u, 1, 0))
        @test isconcretetype(only(Base.return_types(simplify_ast, (typeof(op),))))
    end
    @test isconcretetype(only(Base.return_types(_rt_shift, (Int, typeof(Wₕ)))))

    # values: a zero shift is the identity and nested shifts in one sense are their sum,
    # bitwise, on a non-uniform mesh, bilinear, under a difference, and over a source
    Wn = gridspace(mesh(domain(interval(0.0, 1.0) × interval(0.0, 1.0)), (6, 7), (false, false)))
    sf = source_function(x -> 1 + x[1]^2 + x[2], Val(2))
    bil(f) = Matrix(assemble(form(Wn, Wn, (u, v) -> innerₕ(f(u), v))))
    lin(f) = assemble(form(Wn, v -> innerₕ(f(sf), v)))
    @test bil(u -> shift_op(u, 1, 0)) == bil(identity)
    @test Matrix(assemble(_rt_shift(0, Wn))) == bil(identity)
    @test Matrix(assemble(_rt_shift(2, Wn))) == bil(u -> S₊ₓ(S₊ₓ(u)))
    @test lin(f -> shift_op(f, 1, 0)) == lin(identity)
    for (nested, single) in (
        (u -> shift_op(shift_op(u, 1, 1), 1, 2), u -> shift_op(u, 1, 3)),
        (u -> shift_op(shift_op(u, 1, -2), 1, -1), u -> shift_op(u, 1, -3)),
        (u -> S₊ₓ(S₊ₓ(u)), u -> shift_op(u, 1, 2))
    )
        @test bil(nested) == bil(single)
        @test bil(D₋ₓ ∘ nested) == bil(D₋ₓ ∘ single)
        @test bil(D₋ᵧ ∘ nested) == bil(D₋ᵧ ∘ single)
        @test lin(nested) == lin(single)
    end
    @test bil(u -> S₊ₓ(S₊ₓ(u))) != bil(u -> S₊ₓ(u))

    @testset "combined shift: numeric agreement" begin
        Ωₕ1 = mesh(domain(interval(0.0, 1.0)), 8, true)
        Wₕ1 = gridspace(Ωₕ1)
        sf = source_function(x -> x^2 + 1, Val(1))

        b_nested = assemble(form(Wₕ1, v -> innerₕ(shift_op(shift_op(sf, 1, 1), 1, 2), v)))
        b_combined = assemble(form(Wₕ1, v -> innerₕ(shift_op(sf, 1, 3), v)))
        @test b_nested == b_combined
    end

    # the bilinear form of a composed shift against the grid-function computation, on a
    # non-uniform mesh: same-sign shifts compose to their sum, opposite-sign ones keep the
    # boundary zero of the inner read
    @testset "composed shifts: grid function" begin
        W = gridspace(mesh(domain(interval(0.0, 1.0)), 7, false))
        H = Diagonal(collect(weights(W, Innerh())))
        uh = Rₕ(W, x -> 1 + x^2)
        Sp = Matrix(forward_shift(W, Val(1)))
        Sm = Matrix(backward_shift(W, Val(1)))
        for f in (S₊ₓ ∘ S₋ₓ, S₋ₓ ∘ S₊ₓ, S₊ₓ ∘ S₊ₓ, S₋ₓ ∘ S₋ₓ)
            A = assemble(form(W, W, (u, v) -> innerₕ(f(u), v)))
            @test A * parent(uh) ≈ H * parent(f(uh))
        end
        # `shift_op`'s amounts beyond one and zero, against the matrix powers
        for (f, M) in (
            (u -> shift_op(shift_op(u, 1, 2), 1, -2), Sm^2 * Sp^2),
            (u -> shift_op(shift_op(u, 1, 1), 1, 2), Sp^3),
            (u -> shift_op(u, 1, 0), Sp^0)
        )
            @test Matrix(assemble(form(W, W, (u, v) -> innerₕ(f(u), v)))) ≈ H * M
        end
    end
end

# Component distribution on a mixed sum inside one inner product.
@testset "mixed sum: component distribution" begin
    Ωₕ = mesh(domain(interval(0.0, 1.0)), 11, true)
    Wₕ = gridspace(Ωₕ)
    Vₕ = Wₕ^Val(2)
    fₕ = Rₕ(Wₕ, x -> sin(π * x[1]))

    @testset "linear: source to two test equations" begin
        # `innerₕ(fₕ, v(1) + v(2))` names test components 1 and 2 inside one product --
        # unroutable as a single term (`test_component_or_nothing` throws on it,
        # block_extract.jl) before this rule.
        l = form(Vₕ, v -> innerₕ(fₕ, v(1) + v(2)))
        @test resolve_form_ast(l) isa OperatorAdd

        l_ref = form(Vₕ, v -> innerₕ(fₕ, v(1)) + innerₕ(fₕ, v(2)))
        @test assemble(l) ≈ assemble(l_ref)
    end

    # One trial component coupling to two test equations.
    @testset "bilinear: one trial to two tests" begin
        a = form(Vₕ, Vₕ, (u, v) -> innerₕ(u(1), v(1) + v(2)))
        @test resolve_form_ast(a) isa OperatorAdd

        a_ref = form(Vₕ, Vₕ, (u, v) -> innerₕ(u(1), v(1)) + innerₕ(u(1), v(2)))
        @test Matrix(assemble(a)) ≈ Matrix(assemble(a_ref))
    end

    @testset "scaled mixed sum: scale distributes" begin
        # `2 * innerₕ(fₕ, v(1) + v(2))` must not simplify to an `OperatorScale` hiding the
        # distributed `OperatorAdd` from the router -- that would be exactly the
        # unroutable shape this rule exists to avoid, reached through a new path.
        l = form(Vₕ, v -> 2 * innerₕ(fₕ, v(1) + v(2)))
        ast = resolve_form_ast(l)
        @test ast isa OperatorAdd
        @test ast.left_op isa OperatorScale
        @test ast.right_op isa OperatorScale

        l_ref = form(Vₕ, v -> 2 * innerₕ(fₕ, v(1)) + 2 * innerₕ(fₕ, v(2)))
        @test assemble(l) ≈ assemble(l_ref)
    end

    # Distributing it would be a sweep-count regression.
    @testset "same-component sum: not distributed" begin
        # `v(1) + D₋ₓ(v(1))` names the same component on both sides, so it already routes
        # as one term; distributing it anyway would trade that single sweep for two.
        l = form(Vₕ, v -> innerₕ(fₕ, v(1) + D₋ₓ(v(1))))
        @test !(resolve_form_ast(l) isa OperatorAdd)
    end
end

@testset "3+ mixing components: no throw (#235)" begin
    # `_mixes_components` used to reuse `trial_component_or_nothing`/
    # `test_component_or_nothing` (block_extract.jl) directly, which *throw* the moment
    # either side already mixes components -- true of the inner `(A + B)` node on every
    # left-associated three-or-more-term sum, `2.0 * (A + B + C)` parsing as
    # `2.0 * ((A + B) + C)`. Every check below is against a hand-distributed reference
    # (never against another call to the code under test), following bramble-verification.
    Ωₕ = mesh(domain(interval(0.0, 1.0)), 11, true)
    Wₕ = gridspace(Ωₕ)
    V3 = Wₕ^Val(3)
    V4 = Wₕ^Val(4)
    fₕ = Rₕ(Wₕ, x -> sin(π * x[1]))
    cₕ = Rₕ(Wₕ, x -> 1.0 + x[1])

    # Scalar times a sum of 3 and 4 mixing test components.
    @testset "linear: scalar × 3- and 4-term sums" begin
        for (V, n) in ((V3, 3), (V4, 4))
            l = form(V, v -> 2.0 * sum(innerₕ(fₕ, v(i)) for i in 1:n))
            @test resolve_form_ast(l) isa OperatorAdd

            l_dist = form(V, v -> sum(2.0 * innerₕ(fₕ, v(i)) for i in 1:n))
            @test assemble(l) ≈ assemble(l_dist)
        end
    end

    # A grid-function coefficient distributes the same way.
    @testset "linear: grid-function coefficient" begin
        for (V, n) in ((V3, 3), (V4, 4))
            l = form(V, v -> cₕ * sum(innerₕ(fₕ, v(i)) for i in 1:n))
            @test resolve_form_ast(l) isa OperatorAdd

            l_dist = form(V, v -> sum(cₕ * innerₕ(fₕ, v(i)) for i in 1:n))
            @test assemble(l) ≈ assemble(l_dist)
        end
    end

    # One trial component against a sum of 3 and 4 test components.
    @testset "bilinear: one trial, 3- and 4-term sums" begin
        for (V, n) in ((V3, 3), (V4, 4))
            a = form(V, V, (u, v) -> innerₕ(u(1), sum(v(i) for i in 1:n)))
            @test resolve_form_ast(a) isa OperatorAdd

            a_dist = form(V, V, (u, v) -> sum(innerₕ(u(1), v(i)) for i in 1:n))
            @test Matrix(assemble(a)) ≈ Matrix(assemble(a_dist))
        end
    end

    @testset "Association does not change the result" begin
        # Left-associated (`+`'s own default) against an explicitly right-associated tree
        # built the same way `foldr` would.
        l_left = form(V4, v -> innerₕ(fₕ, v(1)) + innerₕ(fₕ, v(2)) + innerₕ(fₕ, v(3)) + innerₕ(fₕ, v(4)))
        l_right = form(
            V4,
            v -> innerₕ(fₕ, v(1)) +
                 (innerₕ(fₕ, v(2)) + (innerₕ(fₕ, v(3)) + innerₕ(fₕ, v(4))))
        )
        @test assemble(l_left) ≈ assemble(l_right)
    end

    # innerₕ(divₕ(u), divₕ(v)): a three-term mixing sum on both sides.
    # 3D only: runs nightly (`slow`).
    WITH_3D_TESTS && @testset "3D innerₕ(divₕ, divₕ): 3-term sums" begin
        # The motivating case: the 3D discrete divergence inner product could not be
        # written at all before this fix (its 2D counterpart, a two-term sum, already
        # worked). Checked against the nine written-out (i, j) single-component products.
        Ω3 = mesh(domain(box((0.0, 0.0, 0.0), (1.0, 1.0, 1.0))), (4, 4, 4), (true, true, true))
        W3 = gridspace(Ω3)
        V3d = W3 × W3 × W3
        ops = (D₋ₓ, D₋ᵧ, D₋₂)

        a_div = form(
            V3d, V3d,
            (p, q) -> innerₕ(
                D₋ₓ(p(1)) + D₋ᵧ(p(2)) + D₋₂(p(3)), D₋ₓ(q(1)) + D₋ᵧ(q(2)) + D₋₂(q(3))
            )
        )
        A_div = Matrix(assemble(a_div))

        # `unit` checks one diagonal and one off-diagonal (i, j) product against the matching
        # entries of the sum (the nine products have disjoint supports); `slow` sums all nine.
        A_ij(i, j) = Matrix(assemble(form(V3d, V3d,
            (p, q) -> innerₕ(ops[i](p(i)), ops[j](q(j))))))
        if WITH_SLOW_TESTS
            A_nine = zeros(size(A_div))
            for i in 1:3, j in 1:3
                A_nine .+= A_ij(i, j)
            end
            @test A_div ≈ A_nine
        else
            for (i, j) in ((1, 1), (1, 2))
                B = A_ij(i, j)
                mask = B .!= 0
                @test any(mask)
                @test B[mask] ≈ A_div[mask]
            end
        end
    end
end

# --- Linear wrappers over a component-mixing sum (gpena/Bramble.jl#759) ------------- #
#
# A difference, average, jump, shift or restriction is linear in its operand, so one over a
# sum naming two components distributes over it, as a scale does. Each form is checked
# against the sum of its parts, each part assembled as its own form: the parts land in
# different blocks, so a term routed to the wrong block fails the comparison.

_rt_comp_wrapped(i::Int, V) = form(V, V, (u, v) -> innerₕ(u(i), D₋ₓ(v(i))))
_lit_wrapped_mixed(V) = form(V, V, (u, v) -> innerₕ(u(1), D₋ₓ(v(1) + v(2))))
_lit_mixed_pair(V) = form(V, V, (u, v) -> innerₕ(u(1), (v(1) + v(2)) + (v(2) + v(1))))

@testset "wrapper over mixed sum (#759)" begin
    I = interval(0.0, 1.0)
    Ωd = domain(I × I, :l => :left, :r => :right, :b => :bottom, :t => :top)
    Wₕ = gridspace(mesh(Ωd, (7, 9), (false, false)))   # non-uniform in both directions
    Vₕ = Wₕ × Wₕ
    R = Bramble.restrict_to
    M(f) = Matrix(assemble(form(Vₕ, Vₕ, f)))

    cases = (
        "D₋ₓ, test side" => ((u, v) -> innerₕ(u(1), D₋ₓ(v(1) + v(2))),
            (u, v) -> innerₕ(u(1), D₋ₓ(v(1))), (u, v) -> innerₕ(u(1), D₋ₓ(v(2)))),
        "Mₓ, test side" => ((u, v) -> innerₕ(u(1), Mₓ(v(1) + v(2))),
            (u, v) -> innerₕ(u(1), Mₓ(v(1))), (u, v) -> innerₕ(u(1), Mₓ(v(2)))),
        "D₋ₓ, trial side" => ((u, v) -> innerₕ(D₋ₓ(u(1) + u(2)), v(1)),
            (u, v) -> innerₕ(D₋ₓ(u(1)), v(1)), (u, v) -> innerₕ(D₋ₓ(u(2)), v(1))),
        "jump" => ((u, v) -> innerₕ(u(2), jumpₓ(v(1) + 3.0 * v(2))),
            (u, v) -> innerₕ(u(2), jumpₓ(v(1))), (u, v) -> innerₕ(u(2), jumpₓ(3.0 * v(2)))),
        "shift" => ((u, v) -> innerₕ(u(1), S₊ₓ(v(1) + v(2))),
            (u, v) -> innerₕ(u(1), S₊ₓ(v(1))), (u, v) -> innerₕ(u(1), S₊ₓ(v(2)))),
        "restriction" => ((u, v) -> innerₕ(u(1), R(:l, v(1) + v(2))),
            (u, v) -> innerₕ(u(1), R(:l, v(1))), (u, v) -> innerₕ(u(1), R(:l, v(2)))),
        "D₋ₓ over restrictions" => (
            (u, v) -> innerₕ(u(1), D₋ₓ(R(:l, v(1)) + R(:r, v(2)))),
            (u, v) -> innerₕ(u(1), D₋ₓ(R(:l, v(1)))),
            (u, v) -> innerₕ(u(1), D₋ₓ(R(:r, v(2))))),
        "D₋ₓ ∘ D₊ᵧ, scaled summand" => (
            (u, v) -> innerₕ(u(1), D₋ₓ(D₊ᵧ(v(1) + 2.0 * v(2)))),
            (u, v) -> innerₕ(u(1), D₋ₓ(D₊ᵧ(v(1)))),
            (u, v) -> innerₕ(u(1), D₋ₓ(D₊ᵧ(2.0 * v(2))))),
        "D₋ₓ ∘ Mₓ" => ((u, v) -> innerₕ(u(1), D₋ₓ(Mₓ(v(1) + v(2)))),
            (u, v) -> innerₕ(u(1), D₋ₓ(Mₓ(v(1)))), (u, v) -> innerₕ(u(1), D₋ₓ(Mₓ(v(2))))),
        "R ∘ D₋ₓ" => ((u, v) -> innerₕ(u(1), R(:r, D₋ₓ(v(1) + v(2)))),
            (u, v) -> innerₕ(u(1), R(:r, D₋ₓ(v(1)))), (u, v) -> innerₕ(u(1), R(:r, D₋ₓ(v(2))))),
        "scale inside D₋ₓ" => ((u, v) -> innerₕ(u(1), D₋ₓ(2.0 * (v(1) + v(2)))),
            (u, v) -> innerₕ(u(1), D₋ₓ(2.0 * v(1))), (u, v) -> innerₕ(u(1), D₋ₓ(2.0 * v(2)))),
        "both sides" => ((u, v) -> innerₕ(D₋ₓ(u(1) + u(2)), Mₓ(v(1) + v(2))),
            (u, v) -> innerₕ(D₋ₓ(u(1)), Mₓ(v(1) + v(2))),
            (u, v) -> innerₕ(D₋ₓ(u(2)), Mₓ(v(1) + v(2))))
    )
    # Every bare wrapper runs on each push; the compositions are drawn in `slow` and all run
    # in `grids` (`TestUtils._grid_sample`, gpena/Bramble.jl#759).
    bare = ("D₋ₓ, test side", "Mₓ, test side", "D₋ₓ, trial side", "jump", "shift",
        "restriction")
    picked = _grid_sample("wrapper over mixed sum", cases, c -> c[1] in bare, 3)
    @testset "$name" for (name, (whole, p1, p2)) in picked
        a = form(Vₕ, Vₕ, whole)
        @test resolve_form_ast(a) isa OperatorAdd
        P1, P2 = M(p1), M(p2)
        @test any(!iszero, P1) && any(!iszero, P2)
        @test Matrix(assemble(a)) ≈ P1 + P2
    end

    @testset "two mixing summands, bare and under D₋ₓ" begin
        # Both halves already mix, so their classes are the same `Mixed()`: compared alone,
        # they read as agreeing and the sum was left whole.
        @test M((u, v) -> innerₕ(u(1), (v(1) + v(2)) + (v(2) + v(1)))) ≈
              2 .* (M((u, v) -> innerₕ(u(1), v(1))) + M((u, v) -> innerₕ(u(1), v(2))))
        @test M((u, v) -> innerₕ(u(1), D₋ₓ((v(1) + v(2)) + (v(2) + 2.0 * v(1))))) ≈
              M((u, v) -> innerₕ(u(1), D₋ₓ(3.0 * v(1)))) +
              M((u, v) -> innerₕ(u(1), D₋ₓ(2.0 * v(2))))
    end

    @testset "linear form" begin
        L(f) = assemble(form(Vₕ, f))
        whole = L(v -> innerₕ(1.0, D₋ₓ(v(1) + 100.0 * v(2))))
        p1, p2 = L(v -> innerₕ(1.0, D₋ₓ(v(1)))), L(v -> innerₕ(1.0, D₋ₓ(100.0 * v(2))))
        @test any(!iszero, p1) && any(!iszero, p2)
        @test whole ≈ p1 + p2
    end

    @testset "one component or none: returned as built" begin
        # The rewrite reads the operand's component class, a type when it holds no
        # mixing sum, so these come back as the very object given and compile as before.
        u, v = trial_function(Vₕ), test_function(Vₕ)
        uₛ, vₛ = trial_function(Wₕ), test_function(Wₕ)
        for raw in (innerₕ(u(1), D₋ₓ(v(1) + 2.0 * D₊ᵧ(v(1)))),
            innerₕ(u(1), R(:l, D₋ₓ(v(1) + v(1)))),
            innerₕ(D₋ₓ(u(2) + u(2)), Mₓ(v(1) + D₋ₓ(v(1)))),
            innerₕ(Mₓ(uₛ + D₋ₓ(uₛ)), jumpₓ(vₛ + 2 * vₛ)),
            innerₕ(R(:l, uₛ + uₛ), D₋ₓ(R(:r, vₛ) + vₛ)))
            ast = resolve_ast(raw)
            @test simplify_ast(ast) === ast
        end
    end

    @testset "inference" begin
        V = typeof(Vₕ)
        concrete(f, sig) = isconcretetype(only(Base.return_types(f, sig)))
        # A runtime index is not in the leaf's type, so this form cannot infer (#1229).
        @test !concrete(_rt_comp_wrapped, (Int, V))
        @test concrete(_lit_wrapped_mixed, (V,))
        @test concrete(_lit_mixed_pair, (V,))
    end

    # The routing query is still asked of an undistributed operand, and still refuses it.
    @test_throws ArgumentError Bramble.test_component_or_nothing(
        D₋ₓ(test_function(Vₕ)(1) + test_function(Vₕ)(2)))
end

# A shift is a stencil node like a difference (`StencilNode`, src/operators/node_family.jl,
# #767), so the restricted-product split distributes it over a restricted sum: one summand
# per restriction, each a shift of its own, where it was one summand before.
@testset "shift over a restricted sum: split" begin
    I = interval(0.0, 1.0)
    Ωd = domain(I × I, :l => :left, :r => :right, :b => :bottom, :t => :top)
    Wₕ = gridspace(mesh(Ωd, (7, 9), (false, false)))   # non-uniform in both directions
    R = Bramble.restrict_to
    v = test_function(Wₕ)

    for paired in (Val(false), Val(true)),
        op in (S₊ₓ(R(:b, v) + R(:t, v)), S₊ₓ(D₋ᵧ(R(:b, v) + R(:t, v))))

        parts = Bramble._summands_of(op, paired)
        @test length(parts) == 2
        @test all(p -> p isa ShiftNode, parts)
    end
    @test length(Bramble._summands_of(S₊ₓ(v + v), Val(false))) == 1

    # The split changes no matrix: the whole form is the sum of its pieces, each nonzero.
    M(f) = Matrix(assemble(form(Wₕ, Wₕ, f)))
    P1 = M((u, v) -> innerₕ(u, S₊ₓ(R(:b, v))))
    P2 = M((u, v) -> innerₕ(u, S₊ₓ(R(:t, v))))
    @test any(!iszero, P1) && any(!iszero, P2)
    @test M((u, v) -> innerₕ(u, S₊ₓ(R(:b, v) + R(:t, v)))) ≈ P1 + P2
end

# --- Type stability under a runtime coefficient ------------------------------------- #
#
# Every rewrite in `simplify_ast` decides what *node type* to return, so a rule that reads a
# coefficient's value makes `form`'s return type depend on that value: inferred as a `Union`
# of the rewritten and unrewritten trees whenever the compiler cannot fold the comparison.
# That costs every caller a dynamic dispatch into the assembly engine, and it is what Enzyme
# rejects with `IllegalTypeAnalysisException` when differentiating with respect to an
# operator's own coefficient. The value-reading rules are therefore
# restricted to `Integer` coefficients, and these are the checks that pin it: `isconcretetype`
# on the inferred return type, which is exactly the property the gate guarantees.
#
# `Float64` arguments rather than literals on purpose -- a literal coefficient is constant
# -folded by inference and comes out concrete either way, so a literal proves nothing here.
_rt_single(θ::Float64, W) = form(W, W, (u, v) -> θ * innerₕ(u, v))
_rt_sum(θ::Float64, W) = form(W, W, (u, v) -> θ * inner₊ₓ(D₋ₓ(u), D₋ₓ(v)) + (1 - θ) * innerₕ(u, v))
_rt_bare(θ::Float64, W) = form(W, W, (u, v) -> θ * inner₊ₓ(D₋ₓ(u), D₋ₓ(v)) + innerₕ(u, v))
_rt_equal(θ::Float64, W) = form(W, W, (u, v) -> θ * inner₊ₓ(D₋ₓ(u), D₋ₓ(v)) + θ * innerₕ(u, v))
_rt_lifted(θ::Float64, W) = form(W, W, (u, v) -> innerₕ(θ * u, v))
_rt_linear(θ::Float64, W, fₕ) = form(W, v -> θ * innerₕ(fₕ, v))

# Two terms of the *same shape* carrying runtime data. A rule deciding whether the two
# subtrees are equal by comparing them field by field at run time made `form` infer a
# `Union` of the merged and unmerged trees for any such sum. Two distinct diffusion
# coefficients in one bilinear form, or two source vectors in one linear form, are the
# ordinary way to write a model: these pin that both infer concretely.
_rt_two_coeffs(W, g₁, g₂) = form(W, W, (u, v) -> innerₕ(g₁ * u, v) + innerₕ(g₂ * u, v))
_rt_two_sources(W, g₁, g₂) = form(W, v -> innerₕ(g₁, v) + innerₕ(g₂, v))

# A runtime `Integer` coefficient, which is the one shape deliberately left unstable. The
# `0 * A -> 0` and `1 * A -> A` collapses read the coefficient's *value*, and that is free
# only when the value is a literal inference constant-folds. `n::Int` taken from an argument
# is not, so `_wrap_scale`/`simplify_ast(::OperatorScale)` return
# `Union{ZeroOperator, typeof(A), OperatorScale}` and `form`'s own return type follows.
# Removing the value branch would cost `0 * A` and `1 * A` their collapse -- both documented,
# and `1` is what `_scale_parts` reports for every bare node -- so the trade-off stands and the
# caller's fix is `float(n)` or a `Ref`. Pinned here, asserted *false*, so that changing the
# trade-off has to be a deliberate edit to this test rather than a silent drift either way.
_rt_runtime_int(n::Int, W) = form(W, W, (u, v) -> n * innerₕ(u, v))

# A runtime component index (gpena/Bramble.jl#529). The component is a type parameter of
# the indexed leaf (gpena/Bramble.jl#1229), so the distribution gates fold by type in any
# function compiled on its own, as Enzyme compiles a callee. The price, taken on purpose:
# `u(i)` with `i` an argument has a type inference cannot know, so neither form infers
# concretely any more, `_rt_comp_factor` included, which did before. Both still assemble
# what was written; the literal spellings below infer. Pinned as not inferring, so changing
# this is a deliberate edit here.
_rt_comp_factor(i::Int, V) = form(V, V, (u, v) -> 2 * innerₕ(u(i), v(i)) + 2 * innerₕ(D₋ₓ(u(i)), v(i)))
_rt_comp_mixed(i::Int, V) = form(V, V, (u, v) -> innerₕ(u(i), v(i) + v(1)))
_lit_comp_factor(V) = form(V, V, (u, v) -> 2 * innerₕ(u(2), v(2)) + 2 * innerₕ(D₋ₓ(u(2)), v(2)))
_lit_comp_mixed(V) = form(V, V, (u, v) -> innerₕ(u(2), v(2) + v(1)))

# Sums of `Ref`-scaled terms (gpena/Bramble.jl#527). A rule firing when both sides held the
# *same* `Ref` object made `form` infer a `Union`: `cl === cr` on two `RefValue{Float64}`
# field loads is a run-time value. `_rt_ref_two` scales one product twice, `_rt_ref_shared`
# two different products, `_rt_ref_linear` two sources of a linear form.
_rt_ref_two(β, γ, W) = form(W, W, (u, v) -> β * innerₕ(u, v) + γ * innerₕ(u, v))
_rt_ref_shared(β, W) = form(W, W, (u, v) -> β * inner₊ₓ(D₋ₓ(u), D₋ₓ(v)) + β * innerₕ(u, v))
_rt_ref_linear(β, W, f, g) = form(W, v -> β * innerₕ(f, v) + β * innerₕ(g, v))

_infers(f, sig) = isconcretetype(only(Base.return_types(f, sig)))

@testset "runtime coefficient: form type-stable" begin
    Ωₕ = mesh(domain(interval(0.0, 1.0) × interval(0.0, 1.0)), (5, 6), (true, true))
    Wₕ = gridspace(Ωₕ)
    W = typeof(Wₕ)
    fₕ = Rₕ(Wₕ, x -> x[1])

    @test _infers(_rt_single, (Float64, W))
    @test _infers(_rt_sum, (Float64, W))
    @test _infers(_rt_bare, (Float64, W))
    @test _infers(_rt_equal, (Float64, W))
    @test _infers(_rt_lifted, (Float64, W))
    @test _infers(_rt_linear, (Float64, W, typeof(fₕ)))

    # Two same-shaped terms carrying distinct runtime data, bilinear and linear.
    g₁ = Rₕ(Wₕ, x -> 1.0 + x[1])
    g₂ = Rₕ(Wₕ, x -> 2.0 - x[2])
    @test _infers(_rt_two_coeffs, (W, typeof(g₁), typeof(g₂)))
    @test _infers(_rt_two_sources, (W, typeof(g₁), typeof(g₂)))

    # `Ref` coefficients, shared or not: see `_rt_ref_two`'s comment.
    R = Base.RefValue{Float64}
    @test _infers(_rt_ref_two, (R, R, W))
    @test _infers(_rt_ref_shared, (R, W))
    @test _infers(_rt_ref_linear, (R, W, typeof(g₁), typeof(g₂)))

    # ... and the deliberate hole, asserted as such: see `_rt_runtime_int`'s comment.
    @test !_infers(_rt_runtime_int, (Int, W))

    # Runtime component index: see `_rt_comp_factor`'s comment. Neither infers a concrete
    # type, and neither infers `Union{}` (a throwing path); a literal index infers.
    Ω₁ = mesh(domain(interval(0.0, 1.0)), 11, true)
    V₂ = gridspace(Ω₁)^Val(2)
    for f in (_rt_comp_factor, _rt_comp_mixed)
        T = only(Base.return_types(f, (Int, typeof(V₂))))
        @test !isconcretetype(T) && T !== Union{}
    end
    @test _infers(_lit_comp_factor, (typeof(V₂),))
    @test _infers(_lit_comp_mixed, (typeof(V₂),))
    # Same-component terms are no longer factored, but assemble to what was written.
    M₂(f) = Matrix(assemble(form(V₂, V₂, f)))
    @test Matrix(assemble(_rt_comp_factor(2, V₂))) ≈
          2 .* M₂((u, v) -> innerₕ(u(2), v(2))) .+ 2 .* M₂((u, v) -> innerₕ(D₋ₓ(u(2)), v(2)))
    @test Matrix(assemble(_rt_comp_mixed(2, V₂))) ≈
          M₂((u, v) -> innerₕ(u(2), v(2))) .+ M₂((u, v) -> innerₕ(u(2), v(1)))

    # A `Float64` coefficient is carried through as written. Assembling it must give the
    # same matrix: this pass may change how a form is routed, never what it computes.
    @test Matrix(assemble(form(Wₕ, Wₕ, (u, v) -> 2.0 * innerₕ(u, v) + 2.0 * inner₊ₓ(D₋ₓ(u), D₋ₓ(v))))) ≈
          2.0 .* Matrix(assemble(form(Wₕ, Wₕ, (u, v) -> innerₕ(u, v) + inner₊ₓ(D₋ₓ(u), D₋ₓ(v)))))
end

# The component of an indexed leaf is in its type (gpena/Bramble.jl#1229), so `simplify_ast`
# infers a concrete tree on a resolved composite sum when compiled on its own, with no
# constant in sight, as Enzyme compiles it. Before, the gates compared two `Int` fields and
# the coupled sum inferred an `OperatorAdd` with abstract operands. A ghosted, constrained,
# non-uniform space, as in the reverse-mode probe of #1229.
_lap_comp(p) = (u, v) -> p[1] * innerₕ(-Δₕ(u(1)), v(1)) + p[2]^2 * innerₕ(-Δₕ(u(2)), v(2)) +
                         innerₕ(u(2), v(1))
_lap_comp1(p) = (u, v) -> p[1] * innerₕ(-Δₕ(u(1)), v(1)) + p[2]^2 * innerₕ(u(2), v(2)) +
                          innerₕ(u(2), v(1))
_lap_split(p) = (u, v) -> p[1] * innerₕ(-Δₕ(u(1)), v(1)) + p[2]^2 * innerₕ(-Δₕ(u(2)), v(2))

@testset "composite sum infers alone (#1229)" begin
    Ωₕ = mesh(domain(interval(0.0, 1.0) × interval(0.0, 2.0)), (6, 5), (false, false))
    C = constrained(gridspace(Ωₕ; ghosts = (:xmin, :ymax)),
        u -> (:xmin => ∂ₙ(u) => 1.0, :ymax => u + ∂ₙ(u) => 0.0, :xmax => u => 0.0,
            :ymin => u => 0.0))
    W = C^2
    Pw = Bramble.padded_space(W)
    p = [0.7, 1.3]
    for b in (_lap_comp, _lap_comp1, _lap_split)
        raw = b(p)(Bramble.trial_function(Pw), Bramble.test_function(Pw))
        res = Bramble._resolve_surfaces_for_space(resolve_ast(raw), Pw, Pw)
        @test isconcretetype(only(Base.return_types(simplify_ast, (typeof(res),))))
    end
end

# The `εₕ` and `divₘₕ` builders return the plain sum a user would write out (gpena/Bramble.jl
# #939), and a scale over it distributes by the component each leaf's type carries
# (#1229): one concrete type for `simplify_ast` and the same matrix as the scalar times the
# unscaled one.
function _hand_div(u, v, ::Val{D}) where {D}
    foldl(+,
        ntuple(Val(D)) do i
            foldl(+,
                ntuple(
                    j -> inner₊(Bramble._div_term(u, Val(i), Val(D)),
                        Bramble._div_term(v, Val(j), Val(D)), Val(ntuple(identity, D))),
                    Val(D)))
        end)
end

# A coefficient captured by the form closure, over a builder's sum: `form` infers one type.
_scaled_builder(b, c, W) = form(W, W, (u, v) -> c * inner₊(b(u), b(v)))
_scaled_rows(∇, c, W) = form(W, W, (u, v) -> c * inner₊(∇(u), ∇(v)))

# Each builder runs with `c = 2` and with `c = Ref(2.5)` on every push. The `2.5` and the
# `-1` repeat the first and are drawn in `slow`; `grids` runs all. 3D runs from `slow` on.
@testset "builder sums: scaled by type (#939)" begin
    asm(W, f) = Matrix(assemble(form(W, W, f)))
    picked = _grid_sample("simplifier builders 1",
        ((b, c) for b in (εₕ, divₘₕ) for c in (2.5, 2, -1, Ref(2.5))),
        p -> p[2] isa Ref || p[2] === 2, 2)
    for D in (WITH_3D_TESTS ? (2, 3) : (2,))
        Ωₕ = mesh(domain(box(ntuple(_ -> 0.0, D), ntuple(_ -> 1.0, D))), ntuple(d -> 4 + d, D))
        W = gridspace(Ωₕ)^Val(D)
        u, v = trial_function(W), test_function(W)
        @test inner₊(divₘₕ(u), divₘₕ(v)) === _hand_div(u, v, Val(D))
        for builder in (εₕ, divₘₕ)
            built = inner₊(builder(u), builder(v))
            @test built isa OperatorAdd
            res(x) = resolve_ast(x)
            for (_, c) in filter(p -> p[1] === builder, picked)
                c isa Union{Float64, Ref} &&
                    @test _infers(_scaled_builder, (typeof(builder), typeof(c), typeof(W)))
                c₀ = c isa Ref ? c[] : c
                @test asm(W, (u, v) -> c * inner₊(builder(u), builder(v))) ≈
                      c₀ * asm(W, (u, v) -> inner₊(builder(u), builder(v)))
            end
            @test simplify_ast(res(-built)) isa OperatorAdd
            @test simplify_ast(res(0 * built)) isa ZeroOperator
        end
    end

    # A user-written sum takes the same gates.
    Ω₁ = mesh(domain(interval(0.0, 1.0)), 11, true)
    V₂ = gridspace(Ω₁)^Val(2)
    u, v = trial_function(V₂), test_function(V₂)
    s = innerₕ(u(1), v(1)) + innerₕ(u(2), v(2))
    @test simplify_ast(2.5 * s) isa OperatorAdd   # this sum is distributed
end

# Wherever a builder's sum sits, `form` assembles what the hand-written sum assembles, bit
# for bit; the unsimplified tree prints as the plain one. A restriction keeps an operand
# naming one component as built, so a sum naming more than one must be unwrapped by it
# (the three forms that crashed when the builders labelled their sums).
_bits(A) = (A.colptr, A.rowval, reinterpret(UInt64, A.nzval))
_strain(u, v) = inner₊(εₕ(u), εₕ(v))
_div(u, v) = inner₊(divₘₕ(u), divₘₕ(v))
_wrapped_builders = ((_strain, b -> Bramble.restrict_to(:interior, 1.5 * b)),
    (_div, b -> 1.5 * Bramble.restrict_to(:interior, b)),
    (_strain, b -> Bramble.restrict_to(:interior, b)),
    (_div, b -> b + 2.0 * (1.5 * b)))

@testset "builder sums: plain sums (#939)" begin
    Ωₕ = mesh(domain(box((0.0, 0.0), (1.0, 1.0))), (7, 8))
    W = gridspace(Ωₕ)^Val(2)
    u, v = trial_function(W), test_function(W)
    hand = Dict(
        _strain =>
            (u, v) -> begin
                a(w) = (1 // 2) * Bramble.Mₓ(D₋ᵧ(w(1)))
                b(w) = (1 // 2) * Bramble.Mᵧ(D₋ₓ(w(2)))
                S = Val((1, 2))
                inner₊(D₋ₓ(u(1)), D₋ₓ(v(1)), Val((1,))) +
                inner₊(a(u), a(v), S) + inner₊(a(u), b(v), S) +
                inner₊(b(u), a(v), S) + inner₊(b(u), b(v), S) +
                inner₊(b(u), b(v), S) + inner₊(b(u), a(v), S) +
                inner₊(a(u), b(v), S) + inner₊(a(u), a(v), S) +
                inner₊(D₋ᵧ(u(2)), D₋ᵧ(v(2)), Val((2,)))
            end,
        _div => (u, v) -> _hand_div(u, v, Val(2)))
    for (build, wrap) in _wrapped_builders
        @test build(u, v) === hand[build](u, v)
        a = form(W, W, (u, v) -> wrap(build(u, v)))
        @test _bits(assemble(a)) == _bits(assemble(form(W, W, (u, v) -> wrap(hand[build](u, v)))))
    end
    for build in (_strain, _div)
        @test Bramble.expression(2.0 * build(u, v)) == Bramble.expression(2.0 * hand[build](u, v))
        @test Bramble.expression(build(u, v) + innerₕ(u(1), v(1))) ==
              Bramble.expression(hand[build](u, v) + innerₕ(u(1), v(1)))
    end
end

# `∇ₕ`/`∇₊ₕ` of a composite return their rows in a `Bramble._GradientRows` (#958). `inner₊`
# of two of them is the sum of the tuples they hold, a scale over it distributes by type,
# and a tuple of gradient tuples a user builds, which may repeat or mix components, takes the
# same gates. `form` stores no container and assembles the plain sum's bits.
_grad(u, v) = inner₊(∇ₕ(u), ∇ₕ(v))
_fgrad(u, v) = inner₊(∇₊ₕ(u), ∇₊ₕ(v))

# Same rule as the builder sums above: `c = 2` and `c = Ref(2.5)` on every push.
@testset "gradient rows (#958)" begin
    picked = _grid_sample("simplifier builders 2",
        ((∇, c) for ∇ in (∇ₕ, ∇₊ₕ) for c in (2.5, 2, -1, Ref(2.5))),
        p -> p[2] isa Ref || p[2] === 2, 2)
    for D in (WITH_3D_TESTS ? (2, 3) : (2,))
        Ωₕ = mesh(domain(box(ntuple(_ -> 0.0, D), ntuple(_ -> 1.0, D))), ntuple(d -> 4 + d, D))
        W = gridspace(Ωₕ)^Val(D)
        u, v = trial_function(W), test_function(W)
        for ∇ in (∇ₕ, ∇₊ₕ)
            built = inner₊(∇(u), ∇(v))
            plain = inner₊(Tuple(∇(u)), Tuple(∇(v)))
            @test built === plain
            @test built isa OperatorAdd
            @test inner₊(∇(u), Tuple(∇(v))) === plain
            @test inner₊(Tuple(∇(u)), ∇(v)) === plain
            @test inner₊(∇(u), ∇(v); markers = (:boundary,)) ===
                  Bramble.restrict_to(:boundary, plain)
            res(x) = resolve_ast(x)
            for (_, c) in filter(p -> p[1] === ∇, picked)
                c isa Union{Float64, Ref} &&
                    @test _infers(_scaled_rows, (typeof(∇), typeof(c), typeof(W)))
                @test simplify_ast(res(c * built)) === simplify_ast(res(c * plain))
            end
        end
        # Hand-built tuples: a repeated component, and rows mixing components within them.
        pick(c) = c == D ? 2 : 1
        rep = inner₊(∇ₕ(ntuple(c -> u(pick(c)), D)), ∇ₕ(ntuple(c -> v(pick(c)), D)))
        @test rep isa OperatorAdd
        mixed = inner₊((ntuple(d -> D₋ₓ(u(d)), D), ntuple(d -> D₋ₓ(u(1)), D)),
            (ntuple(d -> D₋ₓ(v(d)), D), ntuple(d -> D₋ₓ(v(1)), D)))
        @test mixed isa OperatorAdd
    end

    Ωₕ = mesh(domain(box((0.0, 0.0), (1.0, 1.0))), (7, 8))
    W = gridspace(Ωₕ)^Val(2)
    for build in (_grad, _fgrad), (_, wrap) in _wrapped_builders

        a = form(W, W, (u, v) -> wrap(build(u, v)))
        @test !occursin("_GradientRows", string(typeof(a)))
        plain(u, v) = build === _grad ? inner₊(Tuple(∇ₕ(u)), Tuple(∇ₕ(v))) :
                      inner₊(Tuple(∇₊ₕ(u)), Tuple(∇₊ₕ(v)))
        @test _bits(assemble(a)) == _bits(assemble(form(W, W, (u, v) -> wrap(plain(u, v)))))
    end
end

# The sign `-u` and `a - b` store (`_MinusOne`, src/ast/ast.jl) is decided by its type, so
# `simplify_ast` folds it whatever the operator's values. It is not a number: `form` lowers
# what is left of it to the `Int` `-1`, so every reader of the stored tree (assembly,
# symmetry, Kronecker, matrix-free, ForwardDiff) meets the `Int` `-1` tree, which the forms
# below check against the same form written with a numeric coefficient.
_rt_negated(W) = form(W, W, (u, v) -> innerₕ(u, v) - innerₕ(D₋ₓ(u), v))

@testset "the sign of minus acts as -1" begin
    # An unseeded mesh can leave the `fdm_solve` systems below ill-conditioned (cond up to
    # 7e8 in 200 draws), past the default `rtol`. This seed keeps cond near 2e3.
    seed!(771)
    Ωₕ = mesh(domain(interval(0.0, 1.0) × interval(0.0, 1.0)), (7, 6), (false, false))
    Wₕ = gridspace(Ωₕ)
    u = trial_function(Wₕ)
    M = (-u).scalar
    @test M isa Bramble._MinusOne
    @test (u - 2.0 * u).right_op.scalar isa Bramble._MinusOne
    @test isconcretetype(only(Base.return_types(simplify_ast, (typeof(-u),))))
    @test isconcretetype(only(Base.return_types(simplify_ast, (typeof(u - 2.0 * u),))))
    @test _infers(_rt_negated, (typeof(Wₕ),))
    @test simplify_ast(-(-u)) === u
    @test string(M) == "-1"
    # An unsimplified tree prints as it did with the `Int` `-1`.
    @test Bramble.expression(-u) == "-u"
    @test Bramble.expression(u - D₋ₓ(u)) == "u - D₋ₓ(u)"
    @test Bramble.expression(u - 2.0 * u) == "u - 2 * u"
    # The stored tree holds the `Int` `-1`, and prints as the `Int` `-1` tree does.
    ast = Bramble.resolve_form_ast(_rt_negated(Wₕ))
    @test ast.right_op.scalar === -1
    @test !occursin("_MinusOne", string(typeof(ast)))
    @test occursin(" - ", Bramble.expression(_rt_negated(Wₕ)))
    # One walk lowers the sign always and a loose scalar only when asked (#1053).
    Sc = Bramble.OperatorScale
    s = Sc(2.0f0, -u) + (-u)
    @test Bramble._lower_scalars(s, Val(false)) === Sc(2.0f0, Sc(-1, u)) + Sc(-1, u)
    @test Bramble._lower_scalars(s, Val(true)) === Sc(2.0, Sc(-1, u)) + Sc(-1, u)
    @test Bramble._lower_scalars(u + 2.0 * u, Val(true)) === u + 2.0 * u

    # Each of these threw `Int64(::_MinusOne)` while the sign was an `Integer`.
    lap(u, v) = innerₕ(D₋ₓ(u), D₋ₓ(v)) + innerₕ(D₋ᵧ(u), D₋ᵧ(v))
    mass = Matrix(assemble(form(Wₕ, Wₕ, (u, v) -> innerₕ(u, v))))
    L = Matrix(assemble(form(Wₕ, Wₕ, lap)))
    B = Matrix(assemble(form(Wₕ, Wₕ, (u, v) -> innerₕ(D₋ₓ(u), v))))
    @test isposdef(form(Wₕ, Wₕ, (u, v) -> lap(u, v) - innerₕ(u, v))) ===
          isposdef(form(Wₕ, Wₕ, (u, v) -> lap(u, v) + (-1.0) * innerₕ(u, v)))
    @test !isposdef(form(Wₕ, Wₕ, (u, v) -> -innerₕ(u, v)))
    S = form(Wₕ, Wₕ, Bramble.skew_symmetric(D₋ₓ))
    @test Matrix(assemble(S)) ≈ (B - B') / 2
    @test !issymmetric(S)
    F = collect(range(0.1, 1.0; length = ndofs(Wₕ)))
    a = form(Wₕ, Wₕ, (u, v) -> lap(u, v) + Bramble.skew_symmetric(D₋ₓ)(u, v))
    @test matrix_free_operator(a) * F ≈ (L + (B - B') / 2) * F
    @test Matrix(assemble(form(Wₕ, Wₕ, (u, v) -> innerₕ(-u / 2, v)))) ≈ -mass / 2
    @test Matrix(assemble(form(Wₕ, Wₕ, (u, v) -> innerₕ(Ref(2) * (-u), v)))) ≈ -2mass
    @test Matrix(assemble(form(Wₕ, Wₕ, (u, v) -> innerₕ((1 + 2im) * (-u), v)))) ≈
          -(1 + 2im) * mass
    # A `BigInt` divisor scales by a `BigFloat`, which the sign meets.
    @test Matrix(assemble(form(Wₕ, Wₕ, (u, v) -> -(innerₕ(u, v) / big(2))))) ≈ -mass / 2
    # Fast diagonalisation splits the scales into Kronecker factors.
    a₁ = form(Wₕ, Wₕ, (u, v) -> -(lap(u, v) / 2) + lap(u, v) + innerₕ(u, v))
    @test fdm_solve(a₁, F) ≈ (L / 2 + mass) \ F
    a₂ = form(Wₕ, Wₕ, (u, v) -> (lap(u, v) - innerₕ(u, v)) / 2 + lap(u, v))
    @test fdm_solve(a₂, F) ≈ (3L / 2 - mass / 2) \ F
    # A rank-one term under the sign, or with the sign on a factor, keeps it in its `σ`.
    g = element(Wₕ, collect(range(0.1, 1.0; length = ndofs(Wₕ))))
    r = form(Wₕ, Wₕ, (u, v) -> lap(u, v) - innerₕ(g, u) * innerₕ(g, v))
    @test only(r.scale) === -1
    w = assemble(form(Wₕ, v -> innerₕ(g, v)))
    for (f, σ) in (((u, v) -> -innerₕ(g, u) * innerₕ(g, v), -1),
        ((u, v) -> innerₕ(g, u) * (-innerₕ(g, v)), -1),
        ((u, v) -> -(innerₕ(g, u) / 2) * innerₕ(g, v), -1 // 2))
        rf = form(Wₕ, Wₕ, f)
        @test only(rf.scale) === σ
        K = assemble(rf)
        @test Matrix(K.A) + K.σ * K.ws * K.wt' ≈ σ * w * w'
    end
    # A ghost relation on a `BigFloat` mesh, the sign beside a conormal derivative. Its
    # padded mesh is slow-only.
    if WITH_SLOW_TESTS
        Ωᵇ = mesh(domain(interval(big"0.0", big"1.0") × interval(big"0.0", big"1.0")),
            (6, 7), (false, false))
        P = Bramble.padded_space(gridspace(Ωᵇ; ghosts = :boundary))
        K = BigFloat[2 0.5; 0.5 1]
        rel(c) = form(P, P, (u, v) -> inner_Γ(c(u), v; markers = (:xmin,)))
        A = assemble(rel(u -> -∂ₙ(u; K) - u))
        @test eltype(A) === BigFloat
        @test A == assemble(rel(u -> (-1) * ∂ₙ(u; K) + (-1) * u))
    end
    # `jumpₙ` is built with `-`; beside a `BigFloat` `K` it assembles what a `Float64`
    # one does.
    Pⱼ = Bramble.padded_space(gridspace(
        mesh(domain(interval(0.0, 1.0) × interval(0.0, 2.0)), (6, 7), (false, false));
        ghosts = :boundary))
    jmp(K) = assemble(form(Pⱼ, Pⱼ,
        (u, v) -> inner_Γ(∂ₙ(u; K) + jumpₙ(u), jumpₙ(v); markers = (:xmin,))))
    Aᵇ = jmp(BigFloat[1 0.5; 0 1])
    @test eltype(Aᵇ) === BigFloat
    @test Float64.(Matrix(Aᵇ)) ≈ Matrix(jmp([1.0 0.5; 0.0 1.0]))

    # d/ds of `s A - A` is `A`, and of `(s - 1) b` is `b`: their sums are the mass's.
    A₁ = assemble(form(Wₕ, Wₕ, (u, v) -> innerₕ(u, v)))
    b₁ = assemble(form(Wₕ, v -> innerₕ(1.0, v)))
    dA = DI.derivative(
        s -> sum(assemble(form(Wₕ, Wₕ, (u, v) -> s * innerₕ(u, v) - innerₕ(u, v)))),
        AutoForwardDiff(), 1.0)
    db = DI.derivative(
        s -> sum(assemble(form(Wₕ, v -> innerₕ(s, v) - innerₕ(1.0, v)))),
        AutoForwardDiff(), 1.0)
    @test dA ≈ sum(A₁)
    @test db ≈ sum(b₁)
    # and of `-(s u) / 2` is `-M / 2`.
    dM = DI.derivative(
        s -> sum(assemble(form(Wₕ, Wₕ, (u, v) -> innerₕ(-(s * u) / 2, v)))),
        AutoForwardDiff(), 1.0)
    @test dM ≈ -sum(A₁) / 2
end

# A sign or a `Signed` folded into an `Unsigned` threw `InexactError` (gpena/Bramble.jl#980):
# `-1 * UInt(2)` promotes to `UInt`. The two scales stay nested, each converted on assembly.
@testset "sign beside an unsigned scale (#980)" begin
    Wₕ = gridspace(mesh(domain(interval(0.0, 1.0)), 6))
    u, v = trial_function(Wₕ), test_function(Wₕ)
    S = innerₕ(u, v)
    mass = Matrix(assemble(form(Wₕ, Wₕ, (u, v) -> innerₕ(u, v))))
    asm(f) = Matrix(assemble(form(Wₕ, Wₕ, f)))
    @test asm((u, v) -> innerₕ(u, v) - UInt(2) * innerₕ(u, v)) ≈ -mass
    @test asm((u, v) -> -(UInt(2) * innerₕ(u, v))) ≈ -2mass
    @test asm((u, v) -> innerₕ(-u, UInt(2) * v)) ≈ -2mass
    @test asm((u, v) -> 3 * (UInt(2) * innerₕ(u, v))) ≈ 6mass
    @test asm((u, v) -> innerₕ(UInt(2) * u, Int8(-3) * v)) ≈ -6mass
    # each fold site leaves the two scales nested
    for t in (simplify_ast(-(UInt(2) * S)), simplify_ast(innerₕ(-u, UInt(2) * v)),
        simplify_ast(3 * (UInt(2) * S)))
        @test t isa OperatorScale && t.inner_op isa OperatorScale
        @test (t.scalar isa Unsigned) != (t.inner_op.scalar isa Unsigned)
    end
    # the sign distributed over a sum mixing components meets each unsigned scale
    Vₕ = Wₕ^Val(2)
    mixed(a, b) = (u, v) -> -(a * innerₕ(u(1), v(1)) + b * innerₕ(u(2), v(2)))
    ast = resolve_form_ast(form(Vₕ, Vₕ, mixed(UInt(2), UInt(3))))
    @test ast isa OperatorAdd && ast.left_op.inner_op isa OperatorScale
    @test Matrix(assemble(form(Vₕ, Vₕ, mixed(UInt(2), UInt(3))))) ≈
          Matrix(assemble(form(Vₕ, Vₕ, mixed(2, 3))))
    # unsigned with unsigned, and signed with signed, still fold to one literal
    c = simplify_ast(UInt(3) * (UInt(2) * S))
    @test c isa OperatorScale && c.scalar === UInt(6) && c.inner_op === S
    c = simplify_ast(-(2 * S))
    @test c isa OperatorScale && c.scalar === -2 && c.inner_op === S
    c = simplify_ast(innerₕ(-u, 3 * v))
    @test c isa OperatorScale && c.scalar === -3 && c.inner_op === S
    c = simplify_ast(2.0 * (UInt(2) * S))
    @test c isa OperatorScale && c.scalar === 4.0 && c.inner_op === S

    # The parts of a `Complex` count: these wrapped silently to ~1e18 when folded.
    Wₙ = gridspace(mesh(domain(interval(0.0, 1.0)), 6, false))
    uₙ, vₙ = trial_function(Wₙ), test_function(Wₙ)
    Mₙ = Matrix(assemble(form(Wₙ, Wₙ, (u, v) -> innerₕ(u, v))))
    asmₙ(f) = Matrix(assemble(form(Wₙ, Wₙ, f)))
    @test asmₙ((u, v) -> -(im * (UInt(2) * innerₕ(u, v)))) ≈ -2im .* Mₙ
    @test asmₙ((u, v) -> -(Complex{UInt}(0, 2) * innerₕ(u, v))) ≈ -2im .* Mₙ
    @test asmₙ((u, v) -> Complex(-1, 0) * (UInt(2) * innerₕ(u, v))) ≈ -2 .* Mₙ
    @test asmₙ((u, v) -> im * (Complex{UInt}(0, 2) * innerₕ(u, v))) ≈ -2 .* Mₙ
    @test asmₙ((u, v) -> innerₕ(-u, Complex{UInt}(0, 2) * v)) ≈ -2im .* Mₙ
    t = simplify_ast(-(im * (UInt(2) * innerₕ(uₙ, vₙ))))
    @test t isa OperatorScale && t.inner_op.scalar === Complex{UInt}(0, 2)
    # unsigned parts beside a `Bool` one, or a real, still fold
    c = simplify_ast(im * (UInt(2) * S))
    @test c isa OperatorScale && c.scalar === Complex{UInt}(0, 2) && c.inner_op === S
end

# The `same_mesh` rule of gpena/Bramble.jl#771 (`_same_mesh_stencil`,
# operators/interpolation.jl) acts in the stencil, after this pass: `πₕ(u)` stays in the
# stored tree, which is the same tree, of the same type, whether or not the two spaces
# share a mesh. Its matrices are tested in test/form/interpolation_operator.jl.
_rt_interp(W1, W2) = form(W1, W2, (u, v) -> innerₕ(πₕ(u), v) + inner₊ₓ(D₋ₓ(πₕ(u)), D₋ₓ(v)))

@testset "πₕ forms: the stored tree" begin
    seed!(771)
    Ω = domain(interval(0.0, 1.0) × interval(0.0, 1.0))
    W, W2 = gridspace(mesh(Ω, (9, 8), (false, false))), gridspace(mesh(Ω, (7, 6), (false, false)))
    a = @inferred _rt_interp(W, W)
    @test simplify_ast(a.ast) === a.ast
    @test _infers(_rt_interp, (typeof(W), typeof(W)))
    @test typeof(a.ast) === typeof(_rt_interp(W, W2).ast) === typeof(_rt_interp(W2, W).ast)
    @test a.ast.left_op.left_op isa InterpolationNode
    @test a.ast.right_op.left_op.inner_op isa InterpolationNode
end

# A coefficient over a sum of three or more terms naming different components, inside one
# product (gpena/Bramble.jl#804). The product distributed over the scaled sum by simplifying
# a rebuilt sum of products, a recursion through `simplify_ast` deeper than inference
# follows, so these forms inferred a non-concrete type; two terms inferred.
_rt_mix3_diff(V) = form(V, V, (u, v) -> innerₕ(3 * (u(1) + u(2) + D₋ₓ(u(1))), v(1)))
_rt_mix3_same(V) = form(V, V, (u, v) -> innerₕ(3 * (u(1) + u(2) + u(1)), v(1)))
_rt_mix3_grid(V, g) = form(V, V, (u, v) -> innerₕ(g * (u(1) + u(2) + D₋ₓ(u(1))), v(1)))
_rt_mix3_linear(V) = form(V, v -> innerₕ(1.0, 3 * (v(1) + v(2) + D₋ₓ(v(1)))))
_rt_mix3_both(V) = form(V, V, (u, v) -> innerₕ(2 * (u(1) + u(2)), 3 * (v(2) + v(1) + v(2))))

@testset "scaled 3-term mixing sum infers (#804)" begin
    Ωₕ = mesh(domain(interval(0.0, 1.0)), 9, true)
    Bramble.change_points!(Ωₕ, collect(range(0.0, 1.0; length = 9)) .^ 1.4)
    W = gridspace(Ωₕ)
    V = W^Val(2)
    gₕ = Rₕ(W, x -> 1.0 + x[1]^2)
    @test (@inferred _rt_mix3_diff(V)) isa Bramble.BilinearForm
    @test (@inferred _rt_mix3_same(V)) isa Bramble.BilinearForm
    @test (@inferred _rt_mix3_grid(V, gₕ)) isa Bramble.BilinearForm
    @test (@inferred _rt_mix3_linear(V)) isa Bramble.LinearForm
    @test (@inferred _rt_mix3_both(V)) isa Bramble.BilinearForm

    # Values: the unscaled form times the coefficient, and the grid-function coefficient
    # against each term scaled on its own.
    M(f) = Matrix(assemble(form(V, V, f)))
    @test Matrix(assemble(_rt_mix3_diff(V))) ≈
          3 .* M((u, v) -> innerₕ(u(1) + u(2) + D₋ₓ(u(1)), v(1)))
    @test Matrix(assemble(_rt_mix3_same(V))) ≈ 3 .* M((u, v) -> innerₕ(u(1) + u(2) + u(1), v(1)))
    @test Matrix(assemble(_rt_mix3_grid(V, gₕ))) ≈
          M((u, v) -> innerₕ(gₕ * u(1), v(1)) + innerₕ(gₕ * u(2), v(1)) +
                      innerₕ(gₕ * D₋ₓ(u(1)), v(1)))
    @test assemble(_rt_mix3_linear(V)) ≈
          3 .* assemble(form(V, v -> innerₕ(1.0, v(1) + v(2) + D₋ₓ(v(1)))))
    @test Matrix(assemble(_rt_mix3_both(V))) ≈
          6 .* M((u, v) -> innerₕ(u(1) + u(2), v(2) + v(1) + v(2)))
    # The distributed pieces: one product per term, each with its coefficient lifted.
    a = _rt_mix3_diff(V).ast
    @test a isa OperatorAdd && a.left_op isa OperatorAdd
    @test all(t -> t isa OperatorScale && t.scalar === 3 && t.inner_op isa BilinearProduct,
        (a.left_op.left_op, a.left_op.right_op, a.right_op))
end

# The same distribution under a coefficient or source holding run-time data, a `Ref` or a grid
# function: the tree around the literal indices is not a constant, and the gates fold only
# inside the caller that holds them. A grid-function source with two terms inferred before
# #804's distribution was split out; it pins that, and the sums below pin up to eight terms.
_terms8(u) = (u(1), u(2), u(3), D₋ₓ(u(1)), 2 * u(2), D₋ₓ(u(3)), 0.5 * u(1), D₋ₓ(u(2)))
_rt_lin2_src(V, g) = form(V, v -> innerₕ(g, 3.0 * (v(1) + v(2))))
_rt_lin3_src(V, g) = form(V, v -> innerₕ(g, 3.0 * (v(1) + v(2) + v(3))))
_rt_mix5(V, c) = form(V, V,
    (u, v) -> innerₕ(c * (u(1) + u(2) + u(3) + D₋ₓ(u(1)) + 2 * u(2)), v(1)))
function _rt_mix8(V, c)
    form(V, V,
        (u, v) -> innerₕ(
            c * (u(1) + u(2) + u(3) + D₋ₓ(u(1)) + 2 * u(2) + D₋ₓ(u(3)) + 0.5 * u(1) +
                 D₋ₓ(u(2))),
            v(1)))
end

@testset "run-time coefficient, mixing sum (#804)" begin
    Ωₕ = mesh(domain(interval(0.0, 1.0)), 8, true)
    Bramble.change_points!(Ωₕ, collect(range(0.0, 1.0; length = 8)) .^ 1.4)
    W = gridspace(Ωₕ)
    V = W^Val(3)
    gₕ = Rₕ(W, x -> 1.0 + x[1]^2)
    r = Ref(2.0)
    @test (@inferred _rt_lin2_src(V, gₕ)) isa Bramble.LinearForm
    @test (@inferred _rt_lin3_src(V, gₕ)) isa Bramble.LinearForm
    for c in (r, gₕ)
        @test (@inferred _rt_mix5(V, c)) isa Bramble.BilinearForm
        @test (@inferred _rt_mix8(V, c)) isa Bramble.BilinearForm
    end

    # Values: each against its terms one product at a time.
    L(f) = assemble(form(V, f))
    M(f) = Matrix(assemble(form(V, V, f)))
    @test assemble(_rt_lin2_src(V, gₕ)) ≈
          L(v -> innerₕ(gₕ, 3.0 * v(1)) + innerₕ(gₕ, 3.0 * v(2)))
    @test assemble(_rt_lin3_src(V, gₕ)) ≈
          L(v -> innerₕ(gₕ, 3.0 * v(1)) + innerₕ(gₕ, 3.0 * v(2)) + innerₕ(gₕ, 3.0 * v(3)))
    termwise(c, n) = M((u, v) -> foldl(+, map(t -> innerₕ(c * t, v(1)), _terms8(u)[1:n])))
    for c in (r, gₕ)
        @test Matrix(assemble(_rt_mix5(V, c))) ≈ termwise(c, 5)
        @test Matrix(assemble(_rt_mix8(V, c))) ≈ termwise(c, 8)
    end
    @test termwise(r, 8) ≈ 2.0 .* M((u, v) -> innerₕ(foldl(+, _terms8(u)), v(1)))
end

# One side mixing eight terms, the other a single term under its own scale. An `Integer`
# scale wraps by its value, so these infer only where constants reach every distributed
# piece: moving the product helpers out of line lost them on 1.13 (gpena/Bramble.jl#1282).
_one_side8(V, c) = form(V, V, (u, v) -> innerₕ(c * foldl(+, _terms8(u)), 3 * v(1)))
_one_side8r(V, c) = form(V, V, (u, v) -> innerₕ(3 * u(1), c * foldl(+, _terms8(v))))
_warm_bytes(f, V, c) = (f(V, c); @allocated f(V, c))

@testset "one-sided mixing, scaled single term" begin
    Ωₕ = mesh(domain(interval(0.0, 1.0)), 8, true)
    Bramble.change_points!(Ωₕ, collect(range(0.0, 1.0; length = 8)) .^ 1.4)
    W = gridspace(Ωₕ)
    V = W^Val(3)
    gₕ = Rₕ(W, x -> 1.0 + x[1]^2)
    r = Ref(2.0)
    for c in (r, gₕ)
        @test (@inferred _one_side8(V, c)) isa Bramble.BilinearForm
    end
    @test (@inferred _one_side8r(V, r)) isa Bramble.BilinearForm
    # Under `--code-coverage` (PR CI) both build with 240 B, on `main` as well: the
    # instrumentation stops the fold these rely on. Skipped there, so it shows as broken.
    covered = Base.JLOptions().code_coverage != 0
    @test _warm_bytes(_one_side8, V, r) == 0 skip = covered
    @test _warm_bytes(_one_side8r, V, r) == 0 skip = covered
    # Against the form summed a mixing term at a time.
    M(f) = Matrix(assemble(form(V, V, f)))
    @test Matrix(assemble(_one_side8(V, r))) ≈
          sum(i -> M((u, v) -> innerₕ(r * _terms8(u)[i], 3 * v(1))), 1:8)
    @test Matrix(assemble(_one_side8r(V, r))) ≈
          sum(i -> M((u, v) -> innerₕ(3 * u(1), r * _terms8(v)[i])), 1:8)
end

# Both sides of one product mixing components (gpena/Bramble.jl#1098). The trial side's gates
# were nested in every piece of the test side, one generated body quadratic in the terms: a
# form of 16 terms a side took 39 s to compile. The trial side is now split once, with one
# gate per sum reading classes already bound, and each piece of the test side meets the split
# without gates. Eight terms a side keep the test short; the counts below grow with them.
_rt_both8(V, c) = form(V, V,
    (u, v) -> innerₕ(c * foldl(+, _terms8(u)), 3 * foldl(+, _terms8(v))))
_rt_both_rt(V, i, j) = form(V, V, (u, v) -> innerₕ(u(i) + u(j), v(i) + v(j)))
_rt_left_rt(V, i, j) = form(V, V, (u, v) -> innerₕ(u(i) + u(j) + D₋ₓ(u(i)), v(1)))
_lit_both(V) = form(V, V, (u, v) -> innerₕ(u(1) + u(2), v(1) + v(2)))
_lit_left(V) = form(V, V, (u, v) -> innerₕ(u(1) + u(2) + D₋ₓ(u(1)), v(1)))

# How many statements of the lowered body of `f` for `types` name the global `name`.
function _lowered_refs(f, types, name)
    named(a) = a isa GlobalRef && a.name === name
    code = only(code_lowered(f, types)).code
    return count(st -> named(st) || (st isa Expr && any(named, st.args)), code)
end

_sum_terms(op::OperatorAdd) = _sum_terms(op.left_op) + _sum_terms(op.right_op)
_sum_terms(op) = 1

@testset "both-sides mixing, linear body (#1098)" begin
    Ωₕ = mesh(domain(interval(0.0, 1.0)), 8, true)
    Bramble.change_points!(Ωₕ, collect(range(0.0, 1.0; length = 8)) .^ 1.4)
    W = gridspace(Ωₕ)
    V = W^Val(3)
    op = resolve_ast(innerₕ(2 * foldl(+, _terms8(trial_function(V))),
        3 * foldl(+, _terms8(test_function(V)))))
    left, right = simplify_ast(op.left_op), simplify_ast(op.right_op)
    # One gate per sum of the test side in the product's body, one per sum of the trial side
    # in its split, and none where the two meet; each reads bound classes rather than walking
    # its subtree through `_mixes_components`.
    T = (typeof(op), typeof(left), typeof(right))
    @test _lowered_refs(Bramble._product_over_sums, T, :_MixedComponents) == 2 * 7
    @test _lowered_refs(Bramble._product_over_sums, T, :_mixes_components) == 0
    @test _lowered_refs(Bramble._mixing_split, Tuple{typeof(left)}, :_MixedComponents) == 2 * 7
    @test _lowered_refs(Bramble._mixing_split, Tuple{typeof(left)}, :_mixes_components) == 0
    ls = Bramble._mixing_split(left)
    S = (typeof(op), typeof(ls), typeof(right.right_op))
    @test _lowered_refs(Bramble._product_over_split, S, :_MixedComponents) == 0
    @test _lowered_refs(Bramble._product_over_split, S, :_mixes_components) == 0

    # A `Ref` coefficient: the tree around the literal indices is not a constant (#804).
    c = Ref(2.0)
    a = @inferred _rt_both8(V, c)
    # 8 × 8 products, none merged: the pieces of both sides are single components.
    @test _sum_terms(a.ast) == 64
    # Against the form summed a trial term at a time: only the test side mixes in these.
    M(f) = Matrix(assemble(form(V, V, f)))
    sides = map(s -> M((u, v) -> innerₕ(c * s(u), 3 * foldl(+, _terms8(v)))),
        ntuple(i -> u -> _terms8(u)[i], 8))
    @test Matrix(assemble(a)) ≈ sum(sides)

    # A run-time index is not in its leaf's type (#1229), so `form` infers no concrete type
    # for these (before, a `Union` of the trees the gates may build); literal ones infer.
    R(f) = Base.infer_return_type(f, Tuple{typeof(V), Int, Int})
    for f in (_rt_both_rt, _rt_left_rt)
        @test !isconcretetype(R(f)) && R(f) !== Union{}
    end
    @test isconcretetype(Base.infer_return_type(_lit_both, Tuple{typeof(V)}))
    @test isconcretetype(Base.infer_return_type(_lit_left, Tuple{typeof(V)}))
    @test Matrix(assemble(_rt_both_rt(V, 1, 2))) ≈
          M((u, v) -> innerₕ(u(1), v(1)) + innerₕ(u(2), v(1)) + innerₕ(u(1), v(2)) +
                      innerₕ(u(2), v(2)))
end

# A sum holding a Dirac source splits so each term keeps its own weight: the Dirac term takes
# none, the smooth one the cell measure (`_split_dirac_sum`). A scale left around the sum
# after the lift, as in `-(a + b) / 2`, splits the same way. The reference is each source in
# its own inner product, never the split itself.
@testset "a sum holding a dirac splits per term" begin
    Ωₕ = mesh(domain(interval(0.0, 1.0) × interval(0.0, 1.0)), (5, 6), (true, true))
    Wₕ = gridspace(Ωₕ)
    sf = source_function(x -> x[1] + 1, Val(2))
    d = dirac((0.3, 0.4), 1.0)
    part(s) = assemble(form(Wₕ, v -> innerₕ(s, v)))

    l = form(Wₕ, v -> innerₕ(sf + d, v))
    ast = resolve_form_ast(l)
    @test ast isa OperatorAdd
    @test ast.left_op isa LinearProduct && ast.right_op isa LinearProduct
    @test assemble(l) ≈ part(sf) + part(d)
    @test !(assemble(l) ≈ 2 .* part(sf))

    # a scale around the sum: the whole sum splits and the scale stays outside it
    scaled = form(Wₕ, v -> innerₕ(2 * (sf + 3 * d), v))
    @test resolve_form_ast(scaled) isa OperatorScale
    @test assemble(scaled) ≈ 2 .* (part(sf) .+ 3 .* part(d))

    # two scales: the lift peels the sign, and the `1 // 2` stays around the sum
    halved = form(Wₕ, v -> innerₕ(-(sf + d) / 2, v))
    @test resolve_form_ast(halved) isa OperatorScale
    @test assemble(halved) ≈ -(part(sf) .+ part(d)) ./ 2
end

# A shift is kept as built, but its operand is simplified first: when that changes the
# operand, the shift is rebuilt around the new one with the same amount.
@testset "shift rebuilt around its operand" begin
    Ωₕ = mesh(domain(interval(0.0, 1.0) × interval(0.0, 1.0)), (5, 6), (true, true))
    A = IdentityOperator(gridspace(Ωₕ))
    s = simplify_ast(shift_op(2 * (3 * A), 1, 1))
    @test s isa ShiftNode
    @test s.inner_op isa OperatorScale && s.inner_op.scalar == 6
    @test s.inner_op.inner_op === A
    @test s.shift_amount == 1
end

# The sign survives `simplify_ast` inside a difference, which it does not descend into, and
# `form` lowers it to `-1` there, in a linear product as in a bilinear one.
@testset "sign inside a difference, linear form" begin
    Ωₕ = mesh(domain(interval(0.0, 1.0) × interval(0.0, 1.0)), (5, 6), (true, true))
    Wₕ = gridspace(Ωₕ)
    sf = source_function(x -> x[1] + 1, Val(2))
    lin(f) = assemble(form(Wₕ, v -> innerₕ(sf, f(v))))
    @test lin(v -> D₋ₓ(-v)) ≈ -lin(D₋ₓ)
    @test !(lin(v -> D₋ₓ(-v)) ≈ lin(D₋ₓ))
end

# The helpers that decide folding read the types alone, so a form reaches them inlined or
# folded away and a one-line body leaves no counter. Calls through a `Ref{Any}` compile each
# out of line, on types no form here builds, and pin what they answer.
@testset "fold helpers called out of line" begin
    dyn(x) = Ref{Any}(x)[]
    m = dyn(Bramble._MinusOne())
    folds, fold_mul = Bramble._folds, Bramble._fold_mul

    @test folds(dyn(Float32(1))) === true
    @test folds(dyn(Complex{Int8}(1, 2))) === true
    @test folds(dyn(1 // 3)) === false
    @test folds(dyn(Ref(1.0))) === false
    @test folds(m) === true
    @test folds(dyn(Int8(1)), dyn(Int16(2))) === true
    @test folds(dyn(Int8(1)), dyn(UInt8(2))) === false
    @test folds(m, dyn(UInt16(2))) === false
    @test folds(m, dyn(Int16(2))) === true
    @test folds(dyn(1 // 3), dyn(Int16(2))) === false

    @test fold_mul(dyn(Float32(1.5)), dyn(Float32(2))) === Float32(3)
    @test fold_mul(dyn(Int16(3)), dyn(Int16(4))) === Int16(12)
    @test_throws OverflowError fold_mul(dyn(typemax(Int16)), dyn(Int16(2)))
    @test fold_mul(m, m) === 1
    @test fold_mul(m, dyn(Float32(3.5))) === Float32(-3.5)
    @test fold_mul(dyn(Float32(2.5)), m) === Float32(-2.5)
    @test fold_mul(m, dyn(Int16(5))) === -5  # the sign is the `Int` -1, so `Int` out

    for T in (UInt8, UInt16, Complex{UInt8})
        @test Bramble._unsigned_parts(dyn(T)) === true
        @test Bramble._signed_parts(dyn(T)) === false
    end
    for T in (Int8, Int16, Complex{Int8}, typeof(m))
        @test Bramble._unsigned_parts(dyn(T)) === false
        @test Bramble._signed_parts(dyn(T)) === true
    end
    for T in (Float32, Bool, ComplexF32)
        @test Bramble._unsigned_parts(dyn(T)) === false
        @test Bramble._signed_parts(dyn(T)) === false
    end
    @test Bramble._integer_complex(dyn(Complex{Int8})) === true
    @test Bramble._integer_complex(dyn(Complex{UInt8})) === true
    @test Bramble._integer_complex(dyn(Int8)) === false
    @test Bramble._integer_complex(dyn(ComplexF32)) === false

    clash = Bramble._sign_clash_types
    @test clash(dyn(Int8), dyn(UInt8)) === true
    @test clash(dyn(UInt8), dyn(typeof(m))) === true
    @test clash(dyn(Complex{Int8}), dyn(Complex{UInt8})) === true
    @test clash(dyn(Int8), dyn(Int16)) === false
    @test clash(dyn(Float32), dyn(UInt8)) === false
    @test clash(dyn(Complex{Int8}), dyn(Complex{Int16})) === false

    # the class of a subtree that names no component, and the dirac test on a plain node
    @test Bramble._component_class(dyn(Bramble.TestSide()), dyn(3)) === nothing
    @test Bramble._component_class(dyn(Bramble.TrialSide()), dyn("x")) === nothing
    @test Bramble._any_dirac(dyn(dirac((0.3, 0.4), 1.0))) === true
    @test Bramble._any_dirac(dyn(3)) === false
    @test Bramble._is_dirac(dyn(dirac((0.3, 0.4), 1.0) + dirac((0.6, 0.2), 2.0))) === true
    @test Bramble._is_dirac(dyn(dirac((0.3, 0.4), 1.0) + source_function(x -> x[1], Val(2)))) ===
          false

    # the component a class names, or the class itself when it names none
    @test Bramble._class_index(dyn(Bramble._ComponentClass{3}())) === 3
    @test Bramble._class_index(dyn(nothing)) === nothing
    @test Bramble._class_index(dyn(Bramble._MixedComponents())) isa Bramble._MixedComponents

    # a zero piece stays zero under a grid-function scale, anything else is scaled
    Ωₕ = mesh(domain(interval(0.0, 1.0)), 6, true)
    W = gridspace(Ωₕ)
    gₕ = Rₕ(W, x -> 1.0 + x[1])
    A = IdentityOperator(W)
    @test Bramble._grid_scale_piece(dyn(gₕ), dyn(ZeroOperator(W))) isa ZeroOperator
    @test Bramble._grid_scale_piece(dyn(gₕ), dyn(A)) isa GridFunctionScale

    # the sign lowers to the `Int` -1, any other scalar stays as it is
    @test Bramble._lowered_scalar(m, dyn(Val(false))) === -1
    @test Bramble._lowered_scalar(dyn(2.5f0), dyn(Val(false))) === 2.5f0
end

# A grid-function coefficient over a sum of products naming different components, where a
# product keeps a scale after the lift (`r * (2 * v(1))` leaves `2 * v(1)` inside): the pieces
# are simplified again, one `GridFunctionScale` over each. The reference scales each
# product's trial function itself and writes the coefficient `6` out.
@testset "grid scale over mixing sum of products" begin
    Ωₕ = mesh(domain(interval(0.0, 1.0)), 8, true)
    Bramble.change_points!(Ωₕ, collect(range(0.0, 1.0; length = 8)) .^ 1.4)
    W = gridspace(Ωₕ)
    V = W^Val(2)
    gₕ = Rₕ(W, x -> 1.0 + x[1]^2)
    r = Ref(3.0)
    M(f) = Matrix(assemble(form(V, V, f)))
    scaled = M((u, v) -> gₕ * (innerₕ(u(1), r * (2 * v(1))) + innerₕ(u(2), v(1))))
    @test scaled ≈ M((u, v) -> innerₕ(gₕ * u(1), 6.0 * v(1)) + innerₕ(gₕ * u(2), v(1)))
    @test !(scaled ≈ M((u, v) -> innerₕ(u(1), 6.0 * v(1)) + innerₕ(u(2), v(1))))
    r[] = 5.0   # the `Ref` is read when assembling, so the form follows it
    @test M((u, v) -> gₕ * (innerₕ(u(1), r * (2 * v(1))) + innerₕ(u(2), v(1)))) ≈
          M((u, v) -> innerₕ(gₕ * u(1), 10.0 * v(1)) + innerₕ(gₕ * u(2), v(1)))
end

end # module FormSimplifierTests
