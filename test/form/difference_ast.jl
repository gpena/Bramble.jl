module FormDifferenceAstTests

using Test
using Bramble
using Bramble: D₋
# Internal since v3.0 (gpena/Bramble.jl#211): defined and documented, not exported.
import Bramble: D₊ₓ, D₊ᵧ, ∇₊ₕ
using Bramble:
               IdentityOperator,
               IndexedTrialFunction,
               IndexedTestFunction,
               TrialFunction,
               TestFunction,
               BackwardDifference,
               ForwardDifference,
               is_symbolic,
               resolve_ast,
               trial_component_or_nothing,
               test_component_or_nothing,
               D₋ᵧ,
               D₋ₓ,
               Dcₓ,
               Dcᵧ,
               D̽ₓ,
               D̽ᵧ,
               Mₓ,
               Mᵧ,
               innerₕ,
               restrict_to,
               source_function

# The two one-sided difference nodes of the symbolic layer.
#
# They are meant to be interchangeable: whatever a form can do with D₋ it can do with D₊.
# Previously, `get_derivative_matrix_and_scale` existed for the backward node alone, so any
# form built on D₊ met a MethodError as soon as it was assembled.
#
# The one deliberate exception is `inner₊`, which takes backward differences only. Its
# weights are the staggered ones of the summation-by-parts identity, and those pair with a
# backward difference; a forward difference sits on the other staggering.

@testset "Difference nodes" begin
    Ωₕ = mesh(domain(interval(0.0, 1.0) × interval(0.0, 1.0)), (5, 6), (true, false))
    Wₕ = gridspace(Ωₕ)
    id = IdentityOperator(Wₕ)

    BD, FD = typeof(D₋ₓ(id)), typeof(D₊ₓ(id))

    @testset "Backward vs forward parity" begin
        # A structural guard rather than a list of cases: whatever generic function has a
        # method mentioning one node must have one mentioning the other. A method written
        # against a union holding both satisfies it for both at once.
        function mentioning(needle)
            found = Set{Symbol}()
            for nm in names(Bramble; all = true)
                startswith(string(nm), '#') && continue
                isdefined(Bramble, nm) || continue
                f = getfield(Bramble, nm)
                f isa Function || continue
                for m in methods(f)
                    occursin(needle, string(m.sig)) && (push!(found, nm); break)
                end
            end
            return found
        end

        backward_only = setdiff(
            mentioning("BackwardDifference"), mentioning("ForwardDifference")
        )
        forward_only = setdiff(
            mentioning("ForwardDifference"), mentioning("BackwardDifference")
        )

        # Three exceptions, and all are the same exception. `inner₊` is the documented one:
        # the modified inner product is defined against backward differences and has no
        # forward counterpart. `_mf_evaluator` and `_mf_reads_geometry`
        # (`src/assembly/matrix_free_geometry.jl`) match `_MFSeparableTerm`, the `inner₊(D₋ᵢu, D₋ᵢv)`
        # shape, so they inherit it rather than introducing a second asymmetry. A
        # forward-difference form falls back to live weights, the conservative way.
        @test backward_only == Set([:inner₊, :_mf_evaluator, :_mf_reads_geometry])
        @test isempty(forward_only)
    end

    @testset "inner₊ backward-only" begin
        @test hasmethod(inner₊, Tuple{IndexedTrialFunction{2}, BD})
        @test hasmethod(inner₊, Tuple{IndexedTestFunction{2}, BD})
        @test hasmethod(inner₊, Tuple{BD, IndexedTrialFunction{2}})

        # There is no symbolic method for the forward node, and none of the
        # direction-inferring ones accept it. It used to fall through to the *numeric*
        # `inner₊(uₕ, vₕ)` over grid functions and fail there, complaining about types the
        # caller never wrote; the guard in inner_plus_builders.jl now catches it as a usage
        # error.
        for T in (FD, typeof(D₊ᵧ(id)))
            m = which(inner₊, Tuple{IndexedTrialFunction{2}, T})
            @test !occursin("ForwardDifference", string(m.sig))
            @test occursin("operators/inner_plus_builders.jl", replace(string(m.file), "\\" => "/"))
        end

        u2, v2 = TrialFunction{2}(), TestFunction{2}()
        @test_throws ArgumentError inner₊(u2, D₊ₓ(v2))
        @test_throws ArgumentError inner₊(D₊ₓ(u2), D₊ₓ(v2))
    end

    @testset "AST equivalence" begin
        # an indexed trial/test pair, for the symbolic-leaf checks below. The component
        # walk over these nodes is block_extract.jl's "Component search".
        u, v = IndexedTrialFunction{2}(3), IndexedTestFunction{2}(2)

        for (bwd, fwd) in ((D₋ₓ(id), D₊ₓ(id)), (D₋ᵧ(id), D₊ᵧ(id)))
            @test is_symbolic(bwd) == is_symbolic(fwd) == false
            @test resolve_ast(bwd) isa BackwardDifference
            @test resolve_ast(fwd) isa ForwardDifference
            @test bwd isa Bramble._DifferenceNode
            @test fwd isa Bramble._DifferenceNode
        end

        # a symbolic leaf makes the whole node symbolic, either way round
        for D in (D₋ₓ, D₊ₓ)
            @test is_symbolic(D(u))
            @test is_symbolic(D(v))
            @test !is_symbolic(D(id))
        end
    end

    @testset "Gradient shapes" begin
        # `grad_backward`/`grad_forward` were these two under another name until
        # gpena/Bramble.jl#74 generated the families; the gradients themselves are what
        # they always were.
        @test ∇ₕ(id) isa NTuple{2, BackwardDifference}
        @test ∇₊ₕ(id) isa NTuple{2, ForwardDifference}
        @test ∇ₕ(id) === (D₋(id, Val(1)), D₋(id, Val(2)))
        @test ∇₊ₕ(id) === (Bramble.D₊(id, Val(1)), Bramble.D₊(id, Val(2)))

        # the tuple form, applied component-wise, which only ∇ₕ used to have
        @test ∇ₕ((id, id)) == map(∇ₕ, (id, id))
        @test ∇₊ₕ((id, id)) == map(∇₊ₕ, (id, id))
        @test length(∇₊ₕ((id, id))) == 2
        @test all(g -> g isa NTuple{2, ForwardDifference}, ∇₊ₕ((id, id)))

        # in one dimension the gradient is the node itself, not a 1-tuple
        Ω1 = mesh(domain(interval(0.0, 1.0)), 7, true)
        id1 = IdentityOperator(gridspace(Ω1))
        @test !(∇ₕ(id1) isa Tuple)
        @test !(∇₊ₕ(id1) isa Tuple)
    end

    @testset "Operator tuple scaling" begin
        k_elem = element(Wₕ, 2.5)
        kx_elem = element(Wₕ, 1.2)
        ky_elem = element(Wₕ, 3.4)

        # Scalar and VectorElement scaling
        g_sc = 3.0 * ∇ₕ(id)
        @test g_sc isa NTuple{2, Bramble.OperatorScale}
        @test ∇ₕ(id) * 3.0 isa NTuple{2, Bramble.OperatorScale}

        g_elem = k_elem * ∇ₕ(id)
        @test g_elem isa NTuple{2, Bramble.GridFunctionScale}
        @test ∇ₕ(id) * k_elem isa NTuple{2, Bramble.GridFunctionScale}

        # Component-wise tuple scaling
        g_tuple = (kx_elem, ky_elem) * ∇ₕ(id)
        @test g_tuple isa NTuple{2, Bramble.GridFunctionScale}
        @test g_tuple[1].grid_function === kx_elem
        @test g_tuple[2].grid_function === ky_elem
        @test @inferred((kx_elem, ky_elem) * ∇ₕ(id)) isa NTuple{2, Bramble.GridFunctionScale}

        # A coefficient tuple of the wrong length throws at the product
        @test_throws DimensionMismatch (kx_elem,) * ∇ₕ(id)
        @test_throws DimensionMismatch (kx_elem, ky_elem, k_elem) * ∇ₕ(id)
        @test_throws DimensionMismatch () * ∇ₕ(id)
        @test_throws r"3 coefficients for 2 operators" (1.0, 2.0, 3.0) * ∇ₕ(id)

        # Assembly correctness
        a_scaled = form(Wₕ, Wₕ, (u, v) -> inner₊(k_elem * ∇ₕ(u), ∇ₕ(v)))
        a_manual = form(Wₕ, Wₕ, (u, v) -> inner₊(k_elem * D₋ₓ(u), D₋ₓ(v)) + inner₊(k_elem * D₋ᵧ(u), D₋ᵧ(v)))
        @test assemble(a_scaled) ≈ assemble(a_manual)

        a_aniso = form(Wₕ, Wₕ, (u, v) -> inner₊((kx_elem, ky_elem) * ∇ₕ(u), ∇ₕ(v)))
        a_aniso_man = form(Wₕ, Wₕ, (u, v) -> inner₊(kx_elem * D₋ₓ(u), D₋ₓ(v)) + inner₊(ky_elem * D₋ᵧ(u), D₋ᵧ(v)))
        @test assemble(a_aniso) ≈ assemble(a_aniso_man)
    end
end

# A difference of a restricted source reads its neighbour through the restriction, so the
# source is never called outside its region, where it may throw or be infinite
# (gpena/Bramble.jl#642). The oracle is an unrestricted source that is zero outside the
# region: with a finite source the two agree bitwise, so they are compared with `===`.
@testset "Difference of a restricted source (#642)" begin
    inside1(x) = 0 < x < 1
    inside2(x) = 0 < x[1] < 1 && 0 < x[2] < 1
    strict(inside, f) = x -> inside(x) ? f(x) : throw(DomainError(x))
    extended(inside, f) = x -> inside(x) ? f(x) : zero(f(x))
    same(a, b) = length(a) == length(b) && all(map(===, a, b))
    vec_of(W, op, f) = assemble(form(W, v -> innerₕ(op(f), v)))

    W1 = gridspace(mesh(domain(interval(0.0, 1.0)), 9, false))
    W2 = gridspace(mesh(domain(interval(0.0, 1.0) × interval(0.0, 1.0)), (5, 6), (false, false)))
    ops1 = (D₋ₓ, D₊ₓ, Dcₓ, D̽ₓ, Mₕ)
    ops2 = (D₋ₓ, D₊ₓ, Dcₓ, D̽ₓ, Mₓ, D₋ᵧ, D₊ᵧ, Dcᵧ, D̽ᵧ, Mᵧ)
    # A positive source and one changing sign, so negative values and zeros are covered.
    fs1 = (x -> x + 1, x -> sin(7x) - 0.3)
    fs2 = (x -> x[1] * x[2] + 1, x -> sin(5x[1]) * cos(4x[2]) - 0.2)

    @testset "Matches the zero-extended source" begin
        for f in fs1, op in ops1

            g = source_function(strict(inside1, f), Val(1))
            r = vec_of(W1, op, restrict_to(:interior, g))
            s = vec_of(W1, op, source_function(extended(inside1, f), Val(1)))
            @test same(r, s)
        end
        for f in fs2, op in ops2

            g = source_function(strict(inside2, f), Val(2))
            r = vec_of(W2, op, restrict_to(:interior, g))
            s = vec_of(W2, op, source_function(extended(inside2, f), Val(2)))
            @test same(r, s)
        end
    end

    @testset "Never called outside" begin
        for op in ops1
            seen = Float64[]
            g = source_function(x -> (push!(seen, x); x + 1), Val(1))
            vec_of(W1, op, restrict_to(:interior, g))
            @test !isempty(seen)
            @test all(inside1, seen)
        end
        for op in ops2
            seen = Any[]
            g = source_function(x -> (push!(seen, x); x[1] + x[2]), Val(2))
            vec_of(W2, op, restrict_to(:interior, g))
            @test !isempty(seen)
            @test all(inside2, seen)
        end
    end

    @testset "Infinite on the boundary" begin
        fi = source_function(x -> 1 / (x * (1 - x)), Val(1))
        for op in ops1
            @test all(isfinite, vec_of(W1, op, restrict_to(:interior, fi)))
        end
        fi2 = source_function(x -> 1 / (x[1] * (1 - x[1]) * x[2] * (1 - x[2])), Val(2))
        for op in ops2
            @test all(isfinite, vec_of(W2, op, restrict_to(:interior, fi2)))
        end
    end

    @testset "Inferred, no refill allocation" begin
        g = source_function(strict(inside1, x -> x + 1), Val(1))
        l = form(W1, v -> innerₕ(D₋ₓ(restrict_to(:interior, g)), v))
        b = @inferred assemble(l)
        refill(b, l) = @allocated assemble!(b, l)
        refill(b, l)
        @test refill(b, l) == 0
        g2 = source_function(strict(inside2, x -> x[1] * x[2]), Val(2))
        l2 = form(W2, v -> innerₕ(D₋ᵧ(restrict_to(:interior, g2)), v))
        b2 = @inferred assemble(l2)
        refill(b2, l2)
        @test refill(b2, l2) == 0
    end
end

end # module FormDifferenceAstTests
