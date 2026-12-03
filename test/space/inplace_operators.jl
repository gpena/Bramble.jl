module SpaceInplaceOperatorsTests

using Test
using Bramble
using Bramble: D₋ₓ!, VectorElement
using Random
using ..TestUtils: alloc_test, @test_allocs, TEST_DIMS, WITH_3D_TESTS, WITH_SLOW_TESTS,
                   _stencil_op!, _STENCIL_FAMILIES

# The in-place forms of every directional operator.
#
# `_apply_stencil!` and `_average_engine!` were always the core of these operators; every
# allocating form was `similar(uₕ)` followed by a call to one of them. What was missing was
# a public name for that core, so a caller who already had somewhere to put the result had
# no way to say so. Each `!` form now holds the work and each allocating form is one line
# on top of it, which is also why there is no second implementation to keep in step.
#
# Per the return contract, a mutating function with a single destination returns it, so

# Base names for the 10 directional operator families across spatial dimensions.
# Deriving the per-dimension list mechanically from this tuple and `_DIR_SUFFIXES`
# ensures complete and uniform test coverage across 1D, 2D, and 3D.
const _INPLACE_FAMILIES = (:D₋, :D₊, :diff₋, :diff₊, :M, :M₊, :jump, :Dc, :D̃, :D̽)
const _DIR_SUFFIXES = ("ₓ", "ᵧ", "₂")

# `unit` runs one family per engine in the grid-mismatch sweep (a backward difference, an
# average, a centered difference and the one-sided fallback `D̽`, plus the centered average
# and the x shifts below): every `!` form compiles its own rejection path over a view-backed
# destination, which is what the sweep costs. `slow` runs every family.
const _UNIT_FAMILIES = (:D₋, :M, :Dc, :D̽)

function _ops(::Val{D}, families = _INPLACE_FAMILIES) where {D}
    entries = Tuple{Function, Function, String}[]
    for dim in 1:D, fam in families

        suffix = _DIR_SUFFIXES[dim]
        name = Symbol(fam, suffix)
        push!(
            entries,
            (
                getproperty(Bramble, Symbol(name, :!)),
                getproperty(Bramble, name),
                string(name)
            )
        )
    end
    return Tuple(entries)
end

# One dimension of "Allocating agreement", a function of its own so the dimension, mesh and
# test function are concrete types. Indexing the three-mesh tuple with a loop counter infers
# a union of the three meshes, which JET follows into pairs that never occur (a 1D mesh
# with a 3D function).
function _agreement_case(::Val{D}, Ωₕ, fun) where {D}
    @testset "$(D)D" begin
        Wₕ = gridspace(Ωₕ)
        Vₕ = gridspace(Ωₕ, Val(2))
        uₕ = Rₕ(Wₕ, fun)
        uv = Rₕ(Vₕ, (fun, fun))

        for (f!, f, nm) in _ops(Val(D))
            @testset "$nm" begin
                vₕ = similar(uₕ)
                # Most forms truncate a boundary slice to zero (D̽ instead falls back to a
                # one-sided difference there, but still writes a real, non-sentinel
                # value). If a `!` form skipped those entries instead of writing them,
                # whatever was in the destination would survive (in a fresh `similar` that
                # is uninitialised memory), so the allocating form would look right while
                # the in-place form returned garbage at the boundary. Pre-filling with a
                # value that cannot be a correct answer catches it.
                parent(vₕ) .= -999.0
                returned = f!(vₕ, uₕ)
                @test parent(vₕ) == parent(f(uₕ))
                @test !any(==(-999.0), parent(vₕ))
                @test returned === vₕ          # single destination returns it

                # and componentwise over a composite space
                vv = similar(uv)
                @test f!(vv, uv) === vv
                @test parent(vv) == parent(f(uv))
            end
        end
    end
end

@testset "In-place operators" begin
    @testset "Allocating agreement" begin
        Random.seed!(20260831)
        Ωs = (
            mesh(domain(interval(0.0, 1.0)), 9, false),
            mesh(domain(interval(0.0, 1.0) × interval(0.0, 1.0)), (6, 7), (true, false)),
            (WITH_3D_TESTS ?
             (mesh(
                domain(box((0.0, 0.0, 0.0), (1.0, 1.0, 1.0))),
                (4, 5, 4),
                (false, true, false)
            ),) : ())...
        )
        fs = (
            x -> x^3 + sin(4x) + 1,
            x -> exp(x[1]) * (x[2]^2 + 1),
            x -> x[1]^2 + 2x[2] + sin(x[3]) + 1
        )

        _agreement_case(Val(1), Ωs[1], fs[1])
        _agreement_case(Val(2), Ωs[2], fs[2])
        WITH_3D_TESTS && _agreement_case(Val(3), Ωs[3], fs[3])
    end

    @testset "Zero allocations" begin
        # The reason the forms exist. Measured inside a function on concrete locals.
        function counts()
            Ωₕ = mesh(
                domain(interval(0.0, 1.0) × interval(0.0, 1.0)), (24, 24), (true, false)
            )
            Wₕ = gridspace(Ωₕ)
            uₕ = Rₕ(Wₕ, x -> exp(x[1]) * (x[2]^2 + 1))
            vₕ = similar(uₕ)

            inplace = Int[]
            allocating = Int[]
            for (f!, f, _) in _ops(Val(2))
                f!(vₕ, uₕ)                       # warm up both paths
                f(uₕ)
                push!(inplace, @allocated f!(vₕ, uₕ))
                push!(allocating, @allocated f(uₕ))
            end
            # In-place copyto! assignment checks
            copyto!(vₕ, 0.0)
            copyto!(vₕ, parent(uₕ))
            push!(inplace, @allocated copyto!(vₕ, 0.0))
            push!(inplace, @allocated copyto!(vₕ, parent(uₕ)))

            return inplace, allocating
        end

        inplace, allocating = counts()
        @test all(iszero, inplace)
        @test all(>(0), allocating)             # the comparison is not vacuous
    end

    @testset "Aliasing rejected" begin
        # Every stencil here reads a neighbour of the point it writes, and the traversal
        # overwrites entries in place as it goes; calling `f!(uₕ, uₕ)` would silently
        # corrupt the result from the second write onward instead of raising an error
        # (this was the reported bug for `D₋ₓ!`). Each family must refuse aliased
        # destination and source rather than compute a wrong answer.
        Ωs = (
            mesh(domain(interval(0.0, 1.0)), 9, false),
            mesh(domain(interval(0.0, 1.0) × interval(0.0, 1.0)), (6, 7), (true, false)),
            (WITH_3D_TESTS ?
             (mesh(
                domain(box((0.0, 0.0, 0.0), (1.0, 1.0, 1.0))),
                (4, 5, 4),
                (false, true, false)
            ),) : ())...
        )
        fs = (
            x -> x^3 + sin(4x) + 1,
            x -> exp(x[1]) * (x[2]^2 + 1),
            x -> x[1]^2 + 2x[2] + sin(x[3]) + 1
        )

        for D in TEST_DIMS
            @testset "$(D)D" begin
                Ωₕ = Ωs[D]
                Wₕ = gridspace(Ωₕ)
                Vₕ = gridspace(Ωₕ, Val(2))
                uₕ = Rₕ(Wₕ, fs[D])
                uv = Rₕ(Vₕ, (fs[D], fs[D]))

                for (f!, _, nm) in _ops(Val(D))
                    @testset "$nm" begin
                        # the same object
                        @test_throws ArgumentError f!(uₕ, uₕ)
                        @test_throws ArgumentError f!(uv, uv)

                        # distinct `VectorElement`s sharing the same backing array
                        shared = VectorElement(parent(uₕ), space(uₕ))
                        @test_throws ArgumentError f!(uₕ, shared)
                        @test_throws ArgumentError f!(shared, uₕ)
                    end
                end
            end
        end
    end

    @testset "Grid mismatch rejected" begin
        # The engines index both vectors under `@inbounds` with the source's grid shape, so
        # a destination of another size was written past its end: on a 4x5 source, `D₋ₓ!`
        # wrote 11 entries beyond a 9-entry view, which on a plain `Vector` corrupts
        # memory. A destination of the right length on a differently shaped grid is not a
        # memory error, but it would still receive the source's values in the wrong
        # places. Every family has to refuse all three, before writing anything.
        Ωs = (
            mesh(domain(interval(0.0, 1.0)), 9, false),
            mesh(domain(interval(0.0, 1.0) × interval(0.0, 1.0)), (4, 5), (true, false)),
            (WITH_3D_TESTS ? (mesh(
                domain(box((0.0, 0.0, 0.0), (1.0, 1.0, 1.0))), (4, 5, 3), (false, true, false)
            ),) : ())...
        )
        bigger = (
            mesh(domain(interval(0.0, 1.0)), 12, true),
            mesh(domain(interval(0.0, 1.0) × interval(0.0, 1.0)), (6, 5), (true, true)),
            (WITH_3D_TESTS ? (mesh(
                domain(box((0.0, 0.0, 0.0), (1.0, 1.0, 1.0))), (4, 5, 4), (true, true, true)
            ),) : ())...
        )
        # the same number of points, arranged differently; a 1D grid has only one shape
        permuted = (
            nothing,
            mesh(domain(interval(0.0, 1.0) × interval(0.0, 1.0)), (5, 4), (true, false)),
            (WITH_3D_TESTS ? (mesh(
                domain(box((0.0, 0.0, 0.0), (1.0, 1.0, 1.0))), (3, 5, 4), (false, true, false)
            ),) : ())...
        )
        centered = (Bramble.Mcₓ!, Bramble.Mcᵧ!, Bramble.Mc₂!)
        shifts = (Bramble.S₊ₓ!, Bramble.S₋ₓ!, Bramble.S₊ᵧ!, Bramble.S₋ᵧ!, Bramble.S₊₂!,
            Bramble.S₋₂!)
        fs = (x -> x^2 + 1, x -> x[1] + 2x[2]^2 + 1, x -> x[1] * x[2] + x[3] + 1)

        # A NaN-filled destination of `len` entries, viewed from a longer array so that a
        # write past its end lands somewhere the test can see.
        nan_dest(len, Wₕ) = VectorElement(view(fill(NaN, len + 31), 1:len), Wₕ)

        # Throws an ArgumentError and leaves the whole backing array as it was.
        function rejects(f!, vₕ, uₕ)
            raw = parent(parent(vₕ))
            before = copy(raw)
            thrown = try
                f!(vₕ, uₕ)
                false
            catch err
                err isa ArgumentError
            end
            return thrown && isequal(raw, before)
        end

        families = WITH_SLOW_TESTS ? _INPLACE_FAMILIES : _UNIT_FAMILIES
        nshifts(D) = WITH_SLOW_TESTS ? 2D : 2
        for D in TEST_DIMS
            @testset "$(D)D" begin
                Wₕ, Vₕ = gridspace(Ωs[D]), gridspace(Ωs[D], Val(2))
                Bₕ, Bᵥ = gridspace(bigger[D]), gridspace(bigger[D], Val(2))
                uₕ, uv = Rₕ(Wₕ, fs[D]), Rₕ(Vₕ, (fs[D], fs[D]))
                n, m = ndofs(Wₕ), ndofs(Bₕ)

                for f! in (map(first, _ops(Val(D), families))..., centered[1:D]..., shifts[1:nshifts(D)]...)
                    @testset "$f!" begin
                        # smaller: the source's own space over too short a view
                        @test rejects(f!, nan_dest(n - 1, Wₕ), uₕ)
                        @test rejects(f!, nan_dest(2n - 1, Vₕ), uv)

                        # larger: a grid function of a bigger mesh
                        @test rejects(f!, nan_dest(m, Bₕ), uₕ)
                        @test rejects(f!, nan_dest(2m, Bᵥ), uv)

                        # equal length, different mesh shape
                        # (bound to a name so the `nothing` test narrows it for JET)
                        Ωp = permuted[D]
                        if Ωp !== nothing
                            Pₕ, Pᵥ = gridspace(Ωp), gridspace(Ωp, Val(2))
                            @test ndofs(Pₕ) == n
                            @test rejects(f!, nan_dest(n, Pₕ), uₕ)
                            @test rejects(f!, nan_dest(2n, Pᵥ), uv)
                        end

                        # a matching destination is still accepted
                        @test f!(nan_dest(n, Wₕ), uₕ) isa VectorElement
                        @test f!(nan_dest(2n, Vₕ), uv) isa VectorElement
                    end
                end
            end
        end
    end

    @testset "Vector-calculus grid mismatch rejected" begin
        # The same failure as above, one layer up. Every in-place divergence, curl,
        # gradient, Laplacian and strain form must check that its destinations are grid
        # functions of the source's grid before indexing them with its shape. Each
        # destination leaf has to be refused -- a short view, a bigger mesh, a
        # permuted shape -- before anything is written to any of them, and a matching
        # destination must stay allocation-free. The source's components are checked against
        # each other too, and must share one mesh. No destination leaf may share storage
        # with a source component.
        Ωs = (
            mesh(domain(interval(0.0, 1.0)), 9, false),
            mesh(domain(interval(0.0, 1.0) × interval(0.0, 1.0)), (4, 5), (true, false)),
            (WITH_3D_TESTS ? (mesh(
                domain(box((0.0, 0.0, 0.0), (1.0, 1.0, 1.0))), (4, 5, 3), (false, true, false)
            ),) : ())...
        )
        bigger = (
            mesh(domain(interval(0.0, 1.0)), 12, true),
            mesh(domain(interval(0.0, 1.0) × interval(0.0, 1.0)), (6, 5), (true, true)),
            (WITH_3D_TESTS ? (mesh(
                domain(box((0.0, 0.0, 0.0), (1.0, 1.0, 1.0))), (4, 5, 4), (true, true, true)
            ),) : ())...
        )
        permuted = (
            nothing,
            mesh(domain(interval(0.0, 1.0) × interval(0.0, 1.0)), (5, 4), (true, false)),
            (WITH_3D_TESTS ? (mesh(
                domain(box((0.0, 0.0, 0.0), (1.0, 1.0, 1.0))), (3, 5, 4), (false, true, false)
            ),) : ())...
        )
        # Fresh meshes of the same shape as `Ωs`, with different random non-uniform points.
        twin = (
            nothing,
            mesh(domain(interval(0.0, 1.0) × interval(0.0, 1.0)), (4, 5), (true, false)),
            (WITH_3D_TESTS ? (mesh(
                domain(box((0.0, 0.0, 0.0), (1.0, 1.0, 1.0))), (4, 5, 3), (false, true, false)
            ),) : ())...
        )
        fs = (x -> x^2 + 1, x -> x[1] + 2x[2]^2 + 1, x -> x[1] * x[2] + x[3] + 1)

        nan_dest(len, Wₕ) = VectorElement(view(fill(NaN, len + 31), 1:len), Wₕ)
        leaves(d) = d isa VectorElement ? [d] : reduce(vcat, map(leaves, collect(d)))

        # Throws an ArgumentError and leaves every destination's backing array as it was.
        function rejects(f!, dest, uₕ)
            raws = map(v -> parent(parent(v)), leaves(dest))
            before = map(copy, raws)
            thrown = try
                f!(dest, uₕ)
                false
            catch err
                err isa ArgumentError
            end
            return thrown && all(map(isequal, raws, before))
        end

        # Destination shape: () a grid function, (k,) a k-tuple, (k, k) a k-by-k tuple.
        shape(kind, D) = kind === :scalar ? () :
                         kind === :grad ? (D == 1 ? () : (D,)) :
                         kind === :curl ? (D == 2 ? () : (3,)) : (D, D)
        build(make, sh) = sh == () ? make() :
                          length(sh) == 1 ? ntuple(_ -> make(), sh[1]) :
                          ntuple(_ -> ntuple(_ -> make(), sh[2]), sh[1])
        slots(sh) = sh == () ? [()] :
                    length(sh) == 1 ? [(i,) for i in 1:sh[1]] :
                    [(i, j) for i in 1:sh[1] for j in 1:sh[2]]
        # `dest` with the leaf at `slot` replaced by `x`
        put(dest, ::Tuple{}, x) = x
        put(dest, s::Tuple, x) = ntuple(
            k -> k == s[1] ? put(dest[k], Base.tail(s), x) : dest[k], length(dest)
        )

        # Every pair of slots holding one shared leaf, then that leaf and a fresh view over
        # its data, is refused. A strain's pairs include its symmetric `(i, j)`/`(j, i)` pair
        # and a diagonal leaf against an off-diagonal one.
        function rejects_shared(f!, sh, good, uₕ)
            ss = slots(sh)
            refused = 0
            for a in eachindex(ss), b in (a + 1):lastindex(ss)

                shared = good()
                over = VectorElement(view(parent(shared), 1:length(shared)), space(shared))
                base = put(build(good, sh), ss[a], shared)
                refused += rejects(f!, put(base, ss[b], shared), uₕ)
                refused += rejects(f!, put(base, ss[b], over), uₕ)
            end
            return refused == length(ss) * (length(ss) - 1)
        end
        # `cs` as a `k`-by-`k` nested tuple, row by row. `Val(k)` keeps it inferred: a runtime
        # `ntuple` length over composite leaves did not finish compiling.
        square(cs, ::Val{k}) where {k} = ntuple(i -> ntuple(j -> cs[(i - 1) * k + j], Val(k)), Val(k))
        # A destination of shape `sh` built from the leaves of one composite element is
        # accepted and gives what separate leaves give.
        function accepts_packed(f!, sh, good, uₕ, Ωₕ, f)
            m = prod(sh)
            cs = components(Rₕ(gridspace(Ωₕ, Val(m)), ntuple(_ -> f, m)))
            packed = length(sh) == 1 ? cs : square(cs, Val(sh[1]))
            ref = f!(build(good, sh), uₕ)
            f!(packed, uₕ)
            return map(parent, leaves(packed)) == map(parent, leaves(ref))
        end

        from2d = filter(>=(2), TEST_DIMS)
        forms = (
            (Bramble.divₕ!, :scalar, :field, TEST_DIMS),
            (Bramble.div₊ₕ!, :scalar, :field, TEST_DIMS),
            (Bramble.divcₕ!, :scalar, :field, TEST_DIMS),
            (Bramble.diṽₕ!, :scalar, :field, TEST_DIMS),
            (Bramble.div̽ₕ!, :scalar, :field, TEST_DIMS),
            (Bramble.Δₕ!, :scalar, :scalar, TEST_DIMS),
            (Bramble.curlₕ!, :curl, :field, from2d), (Bramble.curl₊ₕ!, :curl, :field, from2d),
            (Bramble.curlcₕ!, :curl, :field, from2d), (Bramble.curl̃ₕ!, :curl, :field, from2d),
            (Bramble.curl̽ₕ!, :curl, :field, from2d),
            (Bramble.∇cₕ!, :grad, :scalar, TEST_DIMS),
            (Bramble.∇̃ₕ!, :grad, :scalar, TEST_DIMS),
            (Bramble.∇̽ₕ!, :grad, :scalar, TEST_DIMS),
            (Bramble.εₕ!, :strain, :field, TEST_DIMS),
            (Bramble.εcₕ!, :strain, :field, TEST_DIMS),
            (Bramble.ε₊ₕ!, :strain, :field, TEST_DIMS),
            (Bramble.ε̽ₕ!, :strain, :field, TEST_DIMS)
        )

        # `unit` keeps the first form of each kind (divergence, curl, gradient, Laplacian,
        # strain); every form compiles its own rejection path, so `slow` runs them all.
        unit_forms = (Bramble.divₕ!, Bramble.curlₕ!, Bramble.∇cₕ!, Bramble.Δₕ!, Bramble.εₕ!)
        for (f!, kind, src, dims) in forms, D in dims

            WITH_SLOW_TESTS || f! in unit_forms || continue

            @testset "$f! $(D)D" begin
                Wₕ = gridspace(Ωs[D])
                uₕ = src === :scalar ? Rₕ(Wₕ, fs[D]) :
                     Rₕ(gridspace(Ωs[D], Val(D)), ntuple(_ -> fs[D], D))
                n = ndofs(Wₕ)
                good() = nan_dest(n, Wₕ)
                wrongs = Tuple{Int, Bramble.AbstractSpaceType}[
                    (n - 1, Wₕ), (ndofs(gridspace(bigger[D])), gridspace(bigger[D]))]
                Ωp = permuted[D]  # bound to a name so the `nothing` test narrows it for JET
                if Ωp !== nothing
                    Pₕ = gridspace(Ωp)
                    @test ndofs(Pₕ) == n
                    push!(wrongs, (n, Pₕ))
                end
                sh = shape(kind, D)
                for s in slots(sh), (len, Xₕ) in wrongs

                    @test rejects(f!, put(build(good, sh), s, nan_dest(len, Xₕ)), uₕ)
                end
                # A source whose last component sits on a permuted grid, or on another
                # non-uniform mesh of the same shape, is refused before anything is written.
                if src === :field && D >= 2
                    @test rejects(f!, build(good, sh),
                        ntuple(k -> Rₕ(k == D ? gridspace(permuted[D]) : Wₕ, fs[D]), D))
                    @test Bramble.host_points(twin[D]) != Bramble.host_points(Ωs[D])
                    @test rejects(f!, build(good, sh),
                        ntuple(k -> Rₕ(k == D ? gridspace(twin[D]) : Wₕ, fs[D]), D))
                end
                # A destination leaf sharing storage with a source component -- the
                # component itself, or a fresh view over its data -- is refused, for the
                # composite source and its tuple-of-components spelling alike.
                srcs = src === :field ? components(uₕ) : (uₕ,)
                for v in (src === :field ? (uₕ, srcs) : (uₕ,)), c in srcs, s in slots(sh)
                    @test rejects(f!, put(build(good, sh), s, c), v)
                    @test rejects(f!,
                        put(build(good, sh), s, VectorElement(view(parent(c), 1:n), space(c))), v)
                end
                # Two destination leaves sharing storage -- one object in both slots, or a
                # fresh view over the other's data -- are refused too (#616), and the leaves
                # of one composite element, disjoint views of one parent, are accepted.
                if length(slots(sh)) > 1
                    @test rejects_shared(f!, sh, good, uₕ)
                    @test accepts_packed(f!, sh, good, uₕ, Ωs[D], fs[D])
                end
                @test alloc_test(f!, build(good, sh), uₕ) == 0
            end
        end

        # The allocating forms check a composite source's leaves the same way.
        @testset "Allocating forms, two grids" begin
            uₕ = Rₕ(gridspace(Ωs[2]) × gridspace(permuted[2]), (x -> x[1], x -> x[2]))
            @test_throws ArgumentError Bramble.divₕ(uₕ)
            @test_throws ArgumentError Bramble.curlₕ(uₕ)
            @test_throws ArgumentError Bramble.εₕ(uₕ)
        end

        # The in-place gradients difference a composite one leaf at a time, each on its own
        # mesh, into a 2-tuple of composite destinations: every leaf of both is written, and
        # each matches the scalar gradient of its source leaf on its own non-uniform mesh.
        @testset "In-place gradients, two grids" begin
            Wₕ = gridspace(Ωs[2]) × gridspace(permuted[2])
            uₕ = Rₕ(Wₕ, (fs[2], x -> sin(3x[1]) + x[2]^3))
            n = ndofs(Wₕ)
            for (g!, g) in ((Bramble.∇cₕ!, ∇cₕ), (Bramble.∇̃ₕ!, ∇̃ₕ), (Bramble.∇̽ₕ!, ∇̽ₕ))
                dest = (nan_dest(n, Wₕ), nan_dest(n, Wₕ))
                @test g!(dest, uₕ) === dest
                for d in 1:2
                    @test !any(isnan, parent(dest[d]))
                    @test parent(dest[d]) == parent(g(uₕ)[d])
                    for (v, u) in zip(components(dest[d]), components(uₕ))
                        @test parent(v) == parent(g(u)[d])
                    end
                end
                @test alloc_test(g!, dest, uₕ) == 0
            end
        end

        # Throws an `ArgumentError` and leaves every destination leaf bitwise as it was.
        function untouched(f!, dest, uₕ)
            outs = leaves(dest)
            before = map(v -> copy(parent(v)), outs)
            @test_throws ArgumentError f!(dest, uₕ)
            return all(map((v, b) -> all(map(===, parent(v), b)), outs, before))
        end

        # A composite is checked leaf by leaf before its first leaf is written, so a later
        # leaf failing a check leaves the destination unchanged (#1430). The leaves sit on
        # non-uniform meshes. The second has 2 points, too few for a centered stencil; or a
        # later destination leaf is on another grid with the same total; or the direction
        # is past the second leaf's dimension.
        @testset "Composite, later leaf fails" begin
            rng = Xoshiro(1430)
            rnd(Wₕ) = VectorElement(rand(rng, ndofs(Wₕ)), Wₕ)
            line(n) = gridspace(mesh(domain(interval(0.0, 1.0)), n, false))
            plane(n) = gridspace(mesh(domain(interval(0.0, 1.0) × interval(0.0, 1.0)), n,
                (false, false)))
            A, B, C = line(9), line(13), line(2)
            P46, P64 = plane((4, 6)), plane((6, 4))
            # one operator per family reaching `_apply_componentwise!`, two centered
            fams = WITH_SLOW_TESTS ? (_STENCIL_FAMILIES..., :S₊, :S₋) :
                   (:D₋, :diff₋, :M, :Mc, :S₊, :Dc, :D̽)
            for fam in fams
                @testset "$fam" begin
                    @test untouched(_stencil_op!(fam, 1), rnd(A × A × B), rnd(A × B × A))
                    @test untouched(_stencil_op!(fam, 2), rnd(P46 × P64), rnd(P46 × P46))
                    fam in (:Dc, :D̽) &&
                        @test untouched(_stencil_op!(fam, 1), rnd(A × C), rnd(A × C))
                end
            end
            for g! in (Bramble.∇cₕ!, Bramble.∇̃ₕ!, Bramble.∇̽ₕ!)
                @testset "$g!" begin
                    @test untouched(g!, rnd(A × A × B), rnd(A × B × A))
                    @test untouched(g!, (rnd(P46 × P64), rnd(P46 × P46)), rnd(P46 × P46))
                    g! === Bramble.∇̃ₕ! || @test untouched(g!, rnd(A × C), rnd(A × C))
                end
            end
            L24 = line(24)
            @test untouched(Bramble.D₋ᵧ!, rnd(P46 × L24), rnd(P46 × L24))
        end

        # The same one level down: with 2 points along one direction, the centered and
        # cross-weighted gradient, divergence, curl and strain throw before writing any
        # destination, whichever direction is the short one (#1430).
        @testset "Short direction, nothing written" begin
            rng = Xoshiro(1431)
            short_forms = (
                (Bramble.∇cₕ!, :grad, :scalar), (Bramble.∇̽ₕ!, :grad, :scalar),
                (Bramble.divcₕ!, :scalar, :field), (Bramble.div̽ₕ!, :scalar, :field),
                (Bramble.curlcₕ!, :curl, :field), (Bramble.curl̽ₕ!, :curl, :field),
                (Bramble.εcₕ!, :strain, :field), (Bramble.ε̽ₕ!, :strain, :field)
            )
            for D in filter(>=(2), TEST_DIMS), s in 1:D

                Ω = D == 2 ? domain(interval(0.0, 1.0) × interval(0.0, 1.0)) :
                    domain(box((0.0, 0.0, 0.0), (1.0, 1.0, 1.0)))
                Wₕ = gridspace(mesh(Ω, ntuple(d -> d == s ? 2 : 4 + d, D), ntuple(_ -> false, D)))
                rnd() = VectorElement(rand(rng, ndofs(Wₕ)), Wₕ)
                u, F = rnd(), ntuple(_ -> rnd(), D)
                for (f!, kind, src) in short_forms
                    @testset "$f! $(D)D, 2 points along $s" begin
                        @test untouched(f!, build(rnd, shape(kind, D)), src === :scalar ? u : F)
                    end
                end
            end
        end

        # `Δₕ!` also takes composite elements, whose totals agree on a permuted grid, so
        # each destination leaf is checked against its source leaf.
        # Its meshes are 3D, so it runs nightly (gpena/Bramble.jl#650).
        WITH_3D_TESTS && @testset "Δₕ! composite" begin
            Vₕ, Pᵥ = gridspace(Ωs[3], Val(2)), gridspace(permuted[3], Val(2))
            Bᵥ = gridspace(bigger[3], Val(2))
            uv = Rₕ(Vₕ, (fs[3], fs[3]))
            n = ndofs(Vₕ)
            @test ndofs(Pᵥ) == n
            @test rejects(Bramble.Δₕ!, nan_dest(n, Pᵥ), uv)
            @test rejects(Bramble.Δₕ!, nan_dest(n - 1, Vₕ), uv)
            @test rejects(Bramble.Δₕ!, nan_dest(ndofs(Bᵥ), Bᵥ), uv)
            @test alloc_test(Bramble.Δₕ!, nan_dest(n, Vₕ), uv) == 0
        end
    end

    @testset "Composite matching" begin
        Ωₕ = mesh(domain(interval(0.0, 1.0)), 7, true)
        Wₕ = gridspace(Ωₕ)
        Vₕ = gridspace(Ωₕ, Val(2))
        uₕ, uv = Rₕ(Wₕ, sin), Rₕ(Vₕ, (sin, cos))

        # a scalar destination cannot take a composite result, or the reverse
        @test_throws MethodError D₋ₓ!(similar(uₕ), uv)
        @test_throws MethodError D₋ₓ!(similar(uv), uₕ)
    end
end

end # module SpaceInplaceOperatorsTests
