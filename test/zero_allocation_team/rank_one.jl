# A form holding a rank-one term `σ * innerₕ(g, u) * innerₕ(h, v)` and the `RankOneUpdate`
# it assembles into (#1651): the products, the refill with Dirichlet rows, `symmetrize!` and
# the assembly of matrix and load together on a ghost space. The trial data `rank_one_g` and
# the test data `f_of_x` differ, so the two vectors do too.

rank_one_g(x) = 2 - x[1]
rank_one_plain(u, v) = innerₕ(u, v) + inner₊(∇ₕ(u), ∇ₕ(v)) +
                       2.0 * innerₕ(rank_one_g, u) * innerₕ(f_of_x, v)

# The term couples the first trial component with the second test one.
rank_one_vector(u, v) = innerₕ(u, v) + inner₊(∇ₕ(u), ∇ₕ(v)) +
                        2.0 * innerₕ(rank_one_g, u(1)) * innerₕ(f_of_x, v(2))

# The three- and five-argument products and the one at `α = 0`, each into its own vector.
function rank_one_products!(y, z, w, K, x)
    mul!(y, K, x)
    mul!(z, K, x, 0.5, 0.25)
    mul!(w, K, x, 0.0, 0.5)
    return nothing
end

team_case("mul! rank-one 2D", 2) do policy
    W = space(policy, 2)
    K = assemble(form(W, W, rank_one_plain))
    x = parent(Rₕ(W, f_of_x))
    (rank_one_products!, zero(x), copy(x), copy(x), K, x)
end

team_case("assemble! rank-one dirichlet 2D", 2) do policy
    W = space(policy, 2)
    a = form(W, W, rank_one_plain)
    (WithDirichlet(:boundary), assemble(a; dirichlet = :boundary), a)
end

# `symmetrize!` zeroes the Dirichlet entries of `K.wt`, so a second call alone would move
# nothing into the load. The refill and the copy of the load restore what it takes.
function rank_one_symmetrize!(K, F, F0, a, W)
    assemble!(K, a; dirichlet = :boundary)
    copyto!(F, F0)
    symmetrize!(K, F, W, :boundary)
    return nothing
end

function rank_one_symmetrize_case(W, a, l)
    K, F = assemble(a, l; dirichlet = :boundary => f_of_x)
    return (rank_one_symmetrize!, K, F, copy(F), a, W)
end

team_case("symmetrize! rank-one 2D", 2) do policy
    W = space(policy, 2)
    rank_one_symmetrize_case(W, form(W, W, rank_one_plain), form(W, v -> innerₕ(f_of_x, v)))
end

team_case("symmetrize! rank-one composite 2D", 2) do policy
    V = vspace(policy, 2)
    rank_one_symmetrize_case(V, form(V, V, rank_one_vector),
        form(V, v -> innerₕ(f_of_x, v(1)) + innerₕ(rank_one_g, v(2))))
end

# The relation at `:xmin` has nonzero data, so the term's lift enters the load, and `:xmax`
# is a Dirichlet face of the reduced space.
struct RankOneGhostPair{B}
    dirichlet::B
end
function (c::RankOneGhostPair)(K, F, a, l)
    assemble!(K, F, a, l; dirichlet = c.dirichlet, symmetrize = true)
    return nothing
end

team_case("assemble! rank-one ghost pair 2D", 2) do policy
    W = gridspace(graded_mesh(policy, (6, 7)); ghosts = (:xmin,))
    C = constrained(W, u -> (:xmin => u + 0.5 * ∂ₙ(u) => 1.5))
    a = form(C, C, (u, v) -> inner₊(∇ₕ(u), ∇ₕ(v)) +
                             2.0 * innerₕ(rank_one_g, u) * innerₕ(f_of_x, v))
    l = form(C, v -> innerₕ(f_of_x, v))
    bcs = :xmax => f_of_x
    K, F = assemble(a, l; dirichlet = bcs, symmetrize = true)
    (RankOneGhostPair(bcs), K, F, a, l)
end
