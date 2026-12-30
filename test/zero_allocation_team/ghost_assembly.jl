# The refills of ghost forms and the lifts of ghost composites (#1651): `assemble!` of the
# pair `(a, l)` with relation data, with `dirichlet` and `symmetrize`, of the load alone and
# of a form under the facet rule, on one ghost space and on a product of two, and `lift!` on
# that product and on a composite constrained as a whole.

ghost_asm_space(policy, ghosts) = gridspace(graded_mesh(policy, SIZES[2]); ghosts)

ghost_asm_x1(x) = x[1]
ghost_asm_x2(x) = x[2]
ghost_asm_top(x) = 1 - x[2]                 # zero where `:xmax` meets `:ymax`

# Relations with data on every facet, on two facets (the rows left are the physical nodes,
# as `dirichlet` needs), without data, and with a facet fixed by `u => g`.
function ghost_asm_robin(u)
    return (:xmin => ∂ₙ(u) => 1.0, :xmax => u + ∂ₙ(u) => ghost_asm_x2,
        :ymin => ∂ₙ(u) => 0.0, :ymax => 2.0 * u + ∂ₙ(u) => 1.0)
end
ghost_asm_sides(u) = (:xmin => ∂ₙ(u) => 1.0, :xmax => u + ∂ₙ(u) => ghost_asm_x2)
ghost_asm_neumann0(u) = map(F -> F => ∂ₙ(u) => 0.0, (:xmin, :xmax, :ymin, :ymax))
function ghost_asm_fixed(u)
    return (:xmin => ∂ₙ(u) => 0.0, :xmax => ∂ₙ(u) => 0.5, :ymin => u => f_of_x)
end
ghost_asm_timed(u) = (:xmin => ∂ₙ(u) => ghost_data, :xmax => u + 0.5 * ∂ₙ(u) => ghost_data)

ghost_asm_laplacian(u, v) = innerₕ(-Δₕ(u), v)
ghost_asm_load(v) = innerₕ(f_of_x, v)

# `assemble!(A, F, a, l)` with Dirichlet rows and columns, as one callable.
struct GhostPairDirichlet{B, C}
    conditions::B
    components::C
end
function (p::GhostPairDirichlet)(A, F, a, l)
    return assemble!(A, F, a, l; dirichlet = p.conditions,
        dirichlet_components = p.components, symmetrize = true)
end

team_case("assemble! ghost pair Robin 2D", 2) do policy
    C = constrained(ghost_asm_space(policy, :boundary), ghost_asm_robin)
    a, l = form(C, C, ghost_asm_laplacian), form(C, ghost_asm_load)
    (assemble!, assemble(a, l)..., a, l)
end

team_case("assemble! ghost pair dirichlet symmetrize 2D", 2) do policy
    C = constrained(ghost_asm_space(policy, (:xmin, :xmax)), ghost_asm_sides)
    a, l = form(C, C, ghost_asm_laplacian), form(C, ghost_asm_load)
    call = GhostPairDirichlet((:ymin => f_of_x, :ymax => ghost_asm_x1), nothing)
    (call, assemble(a, l)..., a, l)
end

team_case("assemble! ghost load 2D", 2) do policy
    C = constrained(ghost_asm_space(policy, :boundary), ghost_asm_neumann0)
    l = form(C, ghost_asm_load)
    (assemble!, assemble(l), l)
end

# ---------------------------------------------------------------------------------------
# A product of two ghost spaces

# The first component fixes `:ymin` by a relation, so only the second takes `dirichlet`.
function ghost_asm_product(policy)
    S = ghost_asm_space(policy, (:xmin, :xmax))
    return constrained(S, ghost_asm_fixed) × constrained(S, ghost_asm_sides)
end

function ghost_asm_coupled(u, v)
    return inner₊(∇ₕ(u(1)), ∇ₕ(v(1))) + innerₕ(-1.0 * Δₕ(u(2)), v(2)) +
           0.5 * innerₕ(u(2), v(1)) + innerₕ(u(1), v(2)) + innerₕ(u(2), v(2))
end
ghost_asm_coupled_load(v) = innerₕ(f_of_x, v(1)) + innerₕ(ghost_asm_x1, v(2))

team_case("assemble! ghost composite dirichlet symmetrize 2D", 2) do policy
    V = ghost_asm_product(policy)
    a, l = form(V, V, ghost_asm_coupled), form(V, ghost_asm_coupled_load)
    call = GhostPairDirichlet((:ymin => f_of_x, :ymax => ghost_asm_x1), 2)
    (call, assemble(a, l)..., a, l)
end

ghost_asm_dofs(V) = [0.3 + 0.7 * sin(0.37 * i) for i in 1:Bramble.ndofs(V)]

team_case("lift! ghost composite 2D", 2) do policy
    V = ghost_asm_product(policy)
    u = ghost_asm_dofs(V)
    (Bramble.lift!, Bramble.lift(V, zero(u)), V, u)
end

team_case("lift! ghost composite in time 2D", 2) do policy
    S = ghost_asm_space(policy, (:xmin, :xmax))
    V = constrained(S, ghost_asm_sides) × constrained(S, ghost_asm_timed)
    u = ghost_asm_dofs(V)
    (Bramble.lift!, Bramble.lift(V, zero(u), 0.0), V, u, 0.4)
end

# ---------------------------------------------------------------------------------------
# A composite constrained as a whole

# Elasticity with a traction on `:xmin` and `:ymin`. The relations there read both
# components, so the padded form carries the facet rule and its threaded refill splits each
# term at the marked points (`_SplitTerm`, #813).
const GHOST_ASM_λ, GHOST_ASM_μ = 2.0, 0.5
function ghost_asm_K(i, j)
    return [GHOST_ASM_λ * (i == d) * (j == e) +
            GHOST_ASM_μ * ((i == j) * (d == e) + (i == e) * (j == d)) for d in 1:2, e in 1:2]
end
function ghost_asm_traction(u, i)
    return ∂ₙ(u(1); K = ghost_asm_K(i, 1)) + ∂ₙ(u(2); K = ghost_asm_K(i, 2))
end
function ghost_asm_tractions(u)
    return (map(i -> :xmin => ghost_asm_traction(u, i) => 1.0, (1, 2))...,
        map(i -> :ymin => ghost_asm_traction(u, i) => 0.0, (1, 2))...,
        map(i -> :xmax => u(i) => ghost_asm_top, (1, 2))...,
        map(i -> :ymax => u(i) => 0.0, (1, 2))...,
        map(i -> :xmax => ∂ₙₙ(u(i)) => 0.0, (1, 2))...,
        map(i -> :ymax => ∂ₙₙ(u(i)) => 0.0, (1, 2))...)
end
function ghost_asm_elasticity(u, v)
    s = GHOST_ASM_λ + GHOST_ASM_μ
    return innerₕ(-GHOST_ASM_μ * Δₕ(u(1)), v(1)) + innerₕ(-GHOST_ASM_μ * Δₕ(u(2)), v(2)) +
           innerₕ(-s * Bramble.D̃ₓ(Bramble.D₋ₓ(u(1))), v(1)) +
           innerₕ(-s * Bramble.D̃ᵧ(Bramble.D₋ᵧ(u(2))), v(2)) +
           innerₕ(-s * Bramble.Dcₓ(Bramble.Dcᵧ(u(2))), v(1)) +
           innerₕ(-s * Bramble.Dcᵧ(Bramble.Dcₓ(u(1))), v(2))
end
function ghost_asm_whole(policy)
    return constrained(ghost_asm_space(policy, :boundary)^Val(2), ghost_asm_tractions)
end

team_case("assemble! ghost composite facet rule 2D", 2) do policy
    C = ghost_asm_whole(policy)
    a, l = form(C, C, ghost_asm_elasticity), form(C, ghost_asm_coupled_load)
    (assemble!, assemble(a, l)..., a, l)
end

team_case("lift! constrained composite 2D", 2) do policy
    C = ghost_asm_whole(policy)
    u = ghost_asm_dofs(C)
    (Bramble.lift!, Bramble.lift(C, zero(u)), C, u)
end
