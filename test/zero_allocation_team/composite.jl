# Calls on a composite grid function, component by component: a stencil, an average, a
# shift and a gradient, then the inner products (the team's reduction) and `Rₕ!` of one
# function returning a tuple on a composite that shares one mesh. `_accumulate_one!` has no
# caller in `src/`, so it is measured directly.

# `N` leaves on one mesh of dimension `D`. `graded_mesh` takes two axes or more, so the 1D
# points are moved here.
function composite_field(policy, D = 2, N = 2)
    if D == 1
        Ω = mesh(domain(interval(0.0, 1.0)), 13, false; backend = backend(policy = policy))
        Bramble.change_points!(Ω, collect(range(0.0, 1.0; length = 13) .^ 1.25))
    else
        Ω = graded_mesh(policy, SIZES[D])
    end
    return Rₕ(gridspace(Ω, Val(N)), ntuple(_ -> f_of_x, N))
end

function composite_stencil_case(op!, name)
    team_case("$name composite 2D", 2) do policy
        u = composite_field(policy)
        (op!, similar(u), u)
    end
end

composite_stencil_case(Bramble.D₋ₓ!, "D₋ₓ!")
composite_stencil_case(Bramble.Mₓ!, "Mₓ!")
composite_stencil_case(Bramble.S₊ₓ!, "S₊ₓ!")

# Every dimension, with three leaves in 3D: a `map` over the leaves that reads 0 B in 2D
# allocated there (#1628). In 1D the destination is one grid function, not a tuple of them.
for (op!, name) in ((Bramble.∇cₕ!, "∇cₕ!"), (Bramble.∇̃ₕ!, "∇̃ₕ!"), (Bramble.∇̽ₕ!, "∇̽ₕ!")), D in 1:3

    team_case("$name composite $(D)D", D) do policy
        u = composite_field(policy, D, D == 3 ? 3 : 2)
        (op!, D == 1 ? similar(u) : ntuple(_ -> similar(u), D), u)
    end
end

# The scalar results go into `out`, so the serial and team values can be compared.
function composite_inner(out, u, v)
    out[1] = innerₕ(u, v)
    out[2] = innerₕ(u, v; markers = (:boundary,))
    return out
end

team_case("innerₕ plain and masked composite 2D", 2) do policy
    u = composite_field(policy)
    v = Rₕ(Bramble.space(u), (x -> 2 + x[1], x -> 3 - x[2]))
    (composite_inner, zeros(2), u, v)
end

# Measured alone in a fresh process too, where the closure order read 96 B while the leaves
# were added by `sum`.
push!(FRESH_CLOSURE, "innerₕ plain and masked composite 2D")

composite_pair(x) = (f_of_x(x), 2 - f_of_x(x) * x[1])

team_case("Rₕ! one function composite 2D", 2) do policy
    (Rₕ!, element(vspace(policy, 2)), composite_pair)
end

function composite_accumulate(out, u, Ωₕ, pol, dims)
    Bramble._accumulate_one!(pol, out, u, Ωₕ, dims, Bramble.Backward(), Val(1), 1)
    return out
end

team_case("_accumulate_one! 2D", 2) do policy
    W = space(policy, 2)
    Ωₕ = mesh(W)
    u = parent(Rₕ(W, f_of_x))
    (composite_accumulate, zero(u), u, Ωₕ, Bramble.execution_policy(W), npoints(Ωₕ, Tuple))
end
