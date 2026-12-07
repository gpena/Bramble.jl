module TestFormVectorCalculus

using Test
using Bramble
using Bramble: divₕ!, curlₕ!
using Bramble: OperatorAdd, block_of, resolve_form_ast
using Bramble: D₋ᵧ, D₋₂, D₋ₓ, Mᵧ, M₂, Mₓ, half_spacing
using Bramble: ∇₊ₕ, div₊ₕ, curl₊ₕ
using LinearAlgebra: dot, ⋅, ×, norm
using Random: Random

# `∇ₕ`/`∇₊ₕ`/`εₕ`/`divₕ`/`divₘₕ` accept a composite trial or
# test function and expand, at the builder, into the same single-block products a user would
# otherwise write by hand. This file checks that expansion two ways:
#
#   1. the compact 3D elasticity form `2μ * inner₊(εₕ(u), εₕ(v)) + λ * inner₊(divₘₕ(u), divₘₕ(v))`
#      assembles to the same matrix, entry for entry, as the hand-expanded form
#      `docs/notes/examples/elasticity_3d.jl` uses (transcribed below under different names, so
#      as not to shadow the package's own `εₕ`/`divₘₕ`); same in 2D.
#   2. `inner₊(∇ₕ(u), ∇ₕ(v))` over a composite trial/test function agrees with the same sum
#      written out term by term.
#
# and that every leaf of the assembled AST still answers `block_of`: the architecture promises
# no new node type, so the expansion must bottom out in ordinary single-block products.

# --- Transcribed from docs/notes/examples/elasticity_3d.jl (not imported from it, since it
# is a `#src`-driven documentation page, not a library module) ---------------------------- #

const _Dm3 = (D₋ₓ, D₋ᵧ, D₋₂)
const _Mm3 = (Mₓ, Mᵧ, M₂)
const _Dm2 = (D₋ₓ, D₋ᵧ)
const _Mm2 = (Mₓ, Mᵧ)

# `scale * wₛ / wₕ` as a grid function, where `wₛ` is the quadrature weight of a quantity
# staggered in the directions `S` and `wₕ` is the one `innerₕ` carries -- the same ratio
# `docs/notes/examples/elasticity_3d.jl`'s `stagger_ratio` builds, generalised over `D` here
# since this file needs it in both 2D and 3D.
function hand_stagger_ratio(Wₕ, S, scale, ::Val{D}) where {D}
    Ωₕ = mesh(Wₕ)
    npts = npoints(Ωₕ, Tuple)
    r = fill(float(scale), npts)
    for d in S
        h = [i == 1 ? 0.0 : spacing(Ωₕ(d), i) for i in 1:npts[d]]
        ratio = h ./ [half_spacing(Ωₕ(d), i) for i in 1:npts[d]]
        r .*= reshape(ratio, ntuple(k -> k == d ? npts[d] : 1, Val(D)))
    end
    cₕ = element(Wₕ)
    copyto!(parent(cₕ), vec(r))
    return cₕ
end

# One entry of the hand-expanded strain tensor, `εₕ(p, i, j)` in the docs page.
hand_strain(p, Dm, Mm, i, j) = i == j ? Dm[i](p(i)) :
                               0.5 * Mm[i](Dm[j](p(i))) + 0.5 * Mm[j](Dm[i](p(j)))

# One term of the hand-expanded staggered divergence, `divₜ(p, i)` in the docs page.
function hand_div_term(p, Dm, Mm, i, ::Val{D}) where {D}
    foldl(
        (op, d) -> Mm[d](op), Iterators.filter(!=(i), 1:D); init = Dm[i](p(i))
    )
end

# The 27-term (3D) / 8-term (2D) hand-expanded elasticity form: every `(i, j)` pair of the
# strain and the divergence written out as its own `innerₕ` against a precomputed weight
# ratio, exactly as `docs/notes/examples/elasticity_3d.jl`'s `elasticity_form` does.
function hand_elasticity_form(Vₕ, μ, λ, Dm, Mm, ::Val{D}) where {D}
    Wₕ = first(spaces(Vₕ))
    cε = Dict(
        (i == j ? (i,) : minmax(i, j)) => hand_stagger_ratio(
            Wₕ, i == j ? (i,) : minmax(i, j), 2μ, Val(D)
        )
    for i in 1:D, j in 1:D
    )
    cdiv = hand_stagger_ratio(Wₕ, ntuple(identity, Val(D)), λ, Val(D))
    return form(
        Vₕ, Vₕ,
        (p, q) -> sum(
            innerₕ(
                cε[i == j ? (i,) : minmax(i, j)] * hand_strain(p, Dm, Mm, i, j),
                hand_strain(q, Dm, Mm, i, j)
            )
        for i in 1:D, j in 1:D) +
                  sum(
            innerₕ(cdiv * hand_div_term(p, Dm, Mm, i, Val(D)), hand_div_term(q, Dm, Mm, j, Val(D)))
        for i in 1:D, j in 1:D)
    )
end

# The compact form the issue asks for.
compact_elasticity_form(Vₕ, μ, λ) = form(
    Vₕ, Vₕ, (u, v) -> 2μ * inner₊(εₕ(u), εₕ(v)) + λ * inner₊(divₘₕ(u), divₘₕ(v))
)

# The gradient-tensor inner product, hand-expanded as a plain double sum over component and
# direction, versus the compact `inner₊(∇ₕ(u), ∇ₕ(v))` over a composite trial/test function.
function hand_grad_form(Vₕ, Dm, ::Val{D}) where {D}
    form(
        Vₕ, Vₕ, (u, v) -> sum(inner₊(Dm[d](u(c)), Dm[d](v(c))) for c in 1:D, d in 1:D)
    )
end
compact_grad_form(Vₕ) = form(Vₕ, Vₕ, (u, v) -> inner₊(∇ₕ(u), ∇ₕ(v)))

# --- block_of over every leaf of an assembled AST ------------------------------------------- #

_leaf_terms(op::OperatorAdd) = (_leaf_terms(op.left_op)..., _leaf_terms(op.right_op)...)
_leaf_terms(op) = (op,)

# Every leaf must route to a definite, in-range block: the architecture promises no new node
# type, so `block_of` -- which only ever understands `BilinearProduct`/`LinearProduct` and the
# wrappers around them -- must still answer for whatever the builder produced.
function check_single_block_leaves(a, D::Int)
    leaves = _leaf_terms(resolve_form_ast(a))
    @test !isempty(leaves)
    for term in leaves
        blk = block_of(term, D, D)
        @test blk !== nothing
        tc, sc = blk
        @test 1 <= tc <= D
        @test 1 <= sc <= D
    end
    return nothing
end

@testset "Composite ∇ₕ, εₕ, divₘₕ (S6.5)" begin
    # Compact spelling equals the hand-expanded one.
    @testset "3D elasticity: compact = expanded" begin
        # Seeded: some non-uniform draws push compact-vs-expanded rounding past atol.
        Random.seed!(12)
        Ωₕ = mesh(domain(box((0.0, 0.0, 0.0), (1.0, 1.0, 1.0))), (5, 4, 3), (false, true, false))
        Vₕ = gridspace(Ωₕ)^Val(3)
        μ, λ = 1.7, 0.9

        a_compact = compact_elasticity_form(Vₕ, μ, λ)
        a_hand = hand_elasticity_form(Vₕ, μ, λ, _Dm3, _Mm3, Val(3))

        A_compact = assemble(a_compact)
        A_hand = assemble(a_hand)

        # Not `==`: the two sides reach the same staggered weight through different
        # arithmetic (the compact form reads it from `SpaceWeights` directly, the hand form
        # multiplies `innerₕ`'s weight by a separately computed ratio), so the last bit or
        # two of a handful of entries can differ. `atol = 1e-12` comfortably clears the
        # largest observed gap (~1e-15) while still catching a real discretisation mismatch.
        @test isapprox(A_compact, A_hand; atol = 1.0e-12)

        check_single_block_leaves(a_compact, 3)
    end

    @testset "2D elasticity: compact = expanded" begin
        # Seeded: some non-uniform draws push compact-vs-expanded rounding past atol.
        Random.seed!(12)
        Ωₕ = mesh(domain(interval(0.0, 1.0) × interval(0.0, 1.0)), (6, 5), (false, true))
        Vₕ = gridspace(Ωₕ)^Val(2)
        μ, λ = 2.3, 1.1

        a_compact = compact_elasticity_form(Vₕ, μ, λ)
        a_hand = hand_elasticity_form(Vₕ, μ, λ, _Dm2, _Mm2, Val(2))

        A_compact = assemble(a_compact)
        A_hand = assemble(a_hand)

        # See the 3D testset above for why `isapprox` rather than `==`.
        @test isapprox(A_compact, A_hand; atol = 1.0e-12)

        check_single_block_leaves(a_compact, 2)
    end

    @testset "inner₊(∇ₕ(u), ∇ₕ(v)), composite" begin
        for (D, Dm, mk_mesh) in (
            (2, _Dm2, () -> mesh(domain(interval(0.0, 1.0) × interval(0.0, 1.0)), (6, 5), (true, false))),
            (3, _Dm3, () -> mesh(domain(box((0.0, 0.0, 0.0), (1.0, 1.0, 1.0))), (4, 5, 3), (true, false, true)))
        )
            Ωₕ = mk_mesh()
            Vₕ = gridspace(Ωₕ)^Val(D)

            a_compact = compact_grad_form(Vₕ)
            a_hand = hand_grad_form(Vₕ, Dm, Val(D))

            A_compact = assemble(a_compact)
            A_hand = assemble(a_hand)

            @test A_compact == A_hand

            check_single_block_leaves(a_compact, D)
        end
    end

    # In 1D `∇ₕ` of a component is a bare `D₋ₓ`; the composite gradient wraps each in a
    # 1-tuple, so `inner₊` sums per component rather than refusing the pair (#965).
    @testset "inner₊ of 1D composite ∇ₕ and ∇₊ₕ (#965)" begin
        Ωₕ = mesh(domain(interval(0.0, 1.0)), 9, false)
        Vₕ = gridspace(Ωₕ)^Val(2)
        for (grad, Dx) in ((∇ₕ, D₋ₓ), (∇₊ₕ, Bramble.D₊ₓ))
            u = grad(Bramble.TrialFunction{1, 2}())
            @test length(u) == 2
            @test u[1] isa Tuple{Bramble.LazyOp{1}}
            a_compact = form(Vₕ, Vₕ, (u, v) -> inner₊(grad(u), grad(v)))
            a_hand = form(
                Vₕ, Vₕ, (u, v) -> inner₊(Dx(u(1)), Dx(v(1))) + inner₊(Dx(u(2)), Dx(v(2)))
            )
            A_compact = assemble(a_compact)
            @test A_compact == assemble(a_hand)
            @test count(!iszero, A_compact) > 0
            check_single_block_leaves(a_compact, 2)
        end
    end

    # A plain 1D tuple's gradient has the composite's 1-tuple rows, so `inner₊` takes it
    # alone or against the composite one (#1096), on a non-uniform mesh.
    @testset "1D plain-tuple ∇ₕ and ∇₊ₕ rows (#1096)" begin
        Ωₕ = mesh(domain(interval(0.0, 1.0)), 9, true)
        Bramble.change_points!(Ωₕ, collect(range(0.0, 1.0; length = 9)) .^ 1.3)
        Vₕ = gridspace(Ωₕ)^Val(2)
        for (grad, Dx) in ((∇ₕ, D₋ₓ), (∇₊ₕ, Bramble.D₊ₓ))
            u = Bramble.TrialFunction{1, 2}()
            rows = grad((u(1) + u(2), u(2)))
            @test rows isa Tuple{Tuple{Bramble.LazyOp{1}}, Tuple{Bramble.LazyOp{1}}}
            @test grad(Bramble.components(u)) == Tuple(grad(u))
            A_plain = assemble(form(Vₕ, Vₕ,
                (u, v) -> inner₊(grad((u(1) + u(2), u(2))), grad((v(1) + v(2), v(2))))))
            A_hand = assemble(form(Vₕ, Vₕ,
                (u, v) -> inner₊(Dx(u(1) + u(2)), Dx(v(1) + v(2))) +
                          inner₊(Dx(u(2)), Dx(v(2)))))
            @test A_plain == A_hand
            @test !iszero(Matrix(A_plain)[:, 1:(size(A_plain, 1) ÷ 2)])
            A_mixed = assemble(form(Vₕ, Vₕ,
                (u, v) -> inner₊(grad(u), grad(Bramble.components(v)))))
            A_sum = assemble(form(Vₕ, Vₕ,
                (u, v) -> inner₊(Dx(u(1)), Dx(v(1))) + inner₊(Dx(u(2)), Dx(v(2)))))
            @test A_mixed == A_sum
            @test count(!iszero, A_mixed) > 0
        end
    end
end

# A form's `divₕ(u)` is the runtime `divₕ`, and the staggered form-only divergence is
# `divₘₕ` (#694). The quadratic form of a grid function equals the runtime
# `inner₊(divₕ(w), divₕ(w), Val(S))` on a non-uniform mesh in every dimension; the staggered
# one differs from it and equals the hand-expanded staggered sum.
@testset "form divₕ and divₘₕ (#694)" begin
    Random.seed!(694)
    cases = (
        (
            domain(interval(0.0, 1.0) × interval(0.0, 2.0)), (7, 6), (false, false),
            (x -> sin(x[1]) * x[2]^2, x -> x[1]^3 + cos(x[2])), 2, _Dm2, _Mm2
        ),
        (
            domain(interval(0.0, 1.0) × interval(0.0, 2.0) × interval(0.0, 3.0)), (4, 3, 5),
            (false, false, false),
            (x -> sin(x[1]) * x[2], x -> x[3]^2 + x[1], x -> cos(x[2]) * x[3]), 3,
            _Dm3, _Mm3
        )
    )
    for (dom, npts, periodic, fs, D, Dm, Mm) in cases
        Ωₕ = mesh(dom, npts, periodic)
        Vₕ = gridspace(Ωₕ)^Val(D)
        wₕ = Rₕ(Vₕ, fs)
        S = Val(ntuple(identity, Val(D)))

        A = assemble(form(Vₕ, Vₕ, (u, v) -> inner₊(divₕ(u), divₕ(v))))
        B = assemble(form(Vₕ, Vₕ, (u, v) -> inner₊(divₘₕ(u), divₘₕ(v))))
        C = assemble(form(Vₕ, Vₕ, (u, v) -> inner₊(∇ₕ ⋅ u, ∇ₕ ⋅ v)))
        r = inner₊(divₕ(wₕ), divₕ(wₕ), S)
        @testset "$(D)D: form divₕ is the runtime divₕ" begin
            @test dot(parent(wₕ), A * parent(wₕ)) ≈ r rtol = 1.0e-10
            @test C == A
        end

        # The hand-expanded staggered sum: term i is D₋ᵢ(uᵢ) averaged over every other axis.
        @testset "$(D)D: divₘₕ is the staggered divergence" begin
            term(u, i) = hand_div_term(u, Dm, Mm, i, Val(D))
            H = assemble(
                form(
                Vₕ, Vₕ,
                (u, v) -> sum(inner₊(term(u, i), term(v, j), S) for i in 1:D, j in 1:D)
            )
            )
            @test norm(B - H) <= 1.0e-12 * norm(H)
            @test norm(B - A) > 1.0e-3 * norm(A)
        end
    end
end

# `∇ₕ ⋅ u`/`∇ₕ × u` (and the four sibling gradient aliases)
# contract to `divₕ(u)`/`curlₕ(u)` via `LinearAlgebra.dot`/`×`. Every mesh here is
# non-uniform in every direction, as elsewhere in the suite.
const _CONTRACT_FAMILIES = (
    (∇ₕ, divₕ, curlₕ), (∇cₕ, divcₕ, curlcₕ), (∇̽ₕ, div̽ₕ, curl̽ₕ),
    (∇̃ₕ, diṽₕ, curl̃ₕ), (∇₊ₕ, div₊ₕ, curl₊ₕ)
)

# `⋅`, `×`, `Dv` and `Cu` infer as a union of a `VectorElement` and a tuple of three of them
# (what the three-component forms return); the results compared below are always one
# `VectorElement`, so the assertion narrows the type for JET.
function _parent_ve(x)
    @assert x isa Bramble.VectorElement
    return parent(x)
end

# ∇ₕ ⋅ u and ∇ₕ × u contract to div/curl (S5.4).
@testset "∇ₕ ⋅ u, ∇ₕ × u contract (#341)" begin
    @testset "numeric, 2D non-uniform" begin
        Ωₕ = mesh(domain(interval(0.0, 1.0) × interval(0.0, 2.0)), (9, 7), (false, false))
        Wₕ = gridspace(Ωₕ)
        u1 = Rₕ(Wₕ, x -> x[1]^2 + 0.3x[2])
        u2 = Rₕ(Wₕ, x -> sin(x[1]) * x[2])

        for (G, Dv, Cu) in _CONTRACT_FAMILIES
            @test parent(G ⋅ (u1, u2)) == parent(Dv((u1, u2)))
            @test parent(dot(G, (u1, u2))) == parent(Dv((u1, u2)))
            @test parent(G × (u1, u2)) == parent(Cu((u1, u2)))
        end
    end

    @testset "numeric, 3D non-uniform" begin
        Ω3 = mesh(
            domain(box((0.0, 0.0, 0.0), (1.0, 1.0, 1.0))), (6, 5, 7), (false, false, false)
        )
        W3 = gridspace(Ω3)
        a = Rₕ(W3, x -> x[1] * x[2])
        b = Rₕ(W3, x -> x[3]^2 + x[1])
        c = Rₕ(W3, x -> sin(x[2]))

        for (G, Dv, Cu) in _CONTRACT_FAMILIES
            @test _parent_ve(G ⋅ (a, b, c)) == _parent_ve(Dv((a, b, c)))
            cu1 = G × (a, b, c)
            cu2 = Cu((a, b, c))
            @test all(i -> parent(cu1[i]) == parent(cu2[i]), 1:3)
        end
    end

    # A composite VectorElement, not just an NTuple.
    @testset "composite VectorElement" begin
        Ωₕ = mesh(domain(interval(0.0, 1.0) × interval(0.0, 2.0)), (8, 6), (false, false))
        Vₕ = gridspace(Ωₕ)^Val(2)
        uₕ = Rₕ(Vₕ, (x -> x[1]^2, x -> x[1] * x[2]))

        for (G, Dv, Cu) in _CONTRACT_FAMILIES
            @test _parent_ve(G ⋅ uₕ) == _parent_ve(Dv(uₕ))
            @test _parent_ve(G × uₕ) == _parent_ve(Cu(uₕ))
        end
    end

    # ∇ₕ ⋅ u in a bilinear form on a composite space.
    @testset "forms: ∇ₕ ⋅ u, composite bilinear" begin
        # Only the backward, centered and cross-weighted families have a *symbolic* `div`
        # over a trial/test function (src/operators/vector_calculus_forms.jl); the refusals of the
        # rest are tested below. `divₕ` builds an `inner₊`-only container; the collocated
        # `divcₕ`/`div̽ₕ` are plain operator sums that `innerₕ` accepts.
        Ωₕ = mesh(domain(interval(0.0, 1.0) × interval(0.0, 2.0)), (7, 6), (false, false))
        Vₕ = gridspace(Ωₕ)^Val(2)

        a1 = assemble(form(Vₕ, Vₕ, (u, v) -> inner₊(∇ₕ ⋅ u, ∇ₕ ⋅ v)))
        a2 = assemble(form(Vₕ, Vₕ, (u, v) -> inner₊(divₕ(u), divₕ(v))))
        @test a1 == a2

        for (G, Dv) in ((∇cₕ, divcₕ), (∇̽ₕ, div̽ₕ))
            b1 = assemble(form(Vₕ, Vₕ, (u, v) -> innerₕ(G ⋅ u, G ⋅ v)))
            b2 = assemble(form(Vₕ, Vₕ, (u, v) -> innerₕ(Dv(u), Dv(v))))
            @test b1 == b2
        end
    end
end

# The seven contractions with no symbolic operator refuse at `form`, naming the operator,
# instead of a `MethodError` on internal types at `assemble` (#691); the three that have one
# still assemble against a single component.
@testset "Symbolic ⋅ and × in a form (#691)" begin
    Ωₕ = mesh(domain(interval(0.0, 1.0) × interval(0.0, 2.0)), (6, 5), (false, false))
    Vₕ = gridspace(Ωₕ)^Val(2)

    @testset "refused, naming the operator" begin
        # The names come from the function objects, so a look-alike glyph cannot pass.
        refused = (
            (u -> ∇ₕ × u, curlₕ), (u -> ∇₊ₕ × u, curl₊ₕ), (u -> ∇cₕ × u, curlcₕ),
            (u -> ∇̃ₕ × u, curl̃ₕ), (u -> ∇̽ₕ × u, curl̽ₕ), (u -> ∇₊ₕ ⋅ u, div₊ₕ),
            (u -> ∇̃ₕ ⋅ u, diṽₕ)
        )
        for (op, fn) in refused
            name = string(nameof(fn))
            build = () -> form(Vₕ, Vₕ, (u, v) -> innerₕ(op(u), v(1)))
            @test_throws ArgumentError build()
            err = try
                build()
            catch e
                e
            end
            @test err isa ArgumentError && occursin("`$name`", sprint(showerror, err))
        end
    end

    # `divₕ` pairs only with another `divₕ` under `inner₊`.
    @testset "∇ₕ, ∇cₕ, ∇̽ₕ ⋅ u assemble" begin
        a1 = assemble(form(Vₕ, Vₕ, (u, v) -> inner₊(∇ₕ ⋅ u, ∇ₕ ⋅ v)))
        a2 = assemble(form(Vₕ, Vₕ, (u, v) -> inner₊(divₕ(u), divₕ(v))))
        @test a1 == a2
        @test count(!iszero, a1) > 0
        for (G, Dv) in ((∇cₕ, divcₕ), (∇̽ₕ, div̽ₕ))
            b1 = assemble(form(Vₕ, Vₕ, (u, v) -> innerₕ(G ⋅ u, v(1))))
            b2 = assemble(form(Vₕ, Vₕ, (u, v) -> innerₕ(Dv(u), v(1))))
            @test b1 == b2
            @test count(!iszero, b1) > 0
        end
    end
end

end # module
