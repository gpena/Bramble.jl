# The direct solves of `solver = :default` (#1651), out of place and in place: CHOLMOD on a
# symmetric positive definite matrix, UMFPACK on an unsymmetric one. No policy threads them.

function direct_solve_factor(policy, sym)
    W = space(policy, 2)
    stiffness(u, v) = inner₊(∇ₕ(u), ∇ₕ(v)) + innerₕ(u, v)
    convection(u, v) = stiffness(u, v) + innerₕ(Bramble.D₋ₓ(u), v)
    A = assemble(form(W, W, sym === :spd ? stiffness : convection))
    return Bramble.sparse_factorize(A; sym), [1 + sin(0.37i) for i in 1:ndofs(W)]
end

# The load is copied into `b` first, so every call solves the same system.
function direct_solve_in_place!(b, fact, load)
    copyto!(b, load)
    return ldiv!(fact, b)
end

for (library, sym) in (("CHOLMOD", :spd), ("UMFPACK", :unsymmetric))
    team_case("ldiv! $library 2D", 2) do policy
        fact, load = direct_solve_factor(policy, sym)
        (ldiv!, similar(load), fact, load)
    end

    team_case("ldiv! in place $library 2D", 2) do policy
        fact, load = direct_solve_factor(policy, sym)
        (direct_solve_in_place!, similar(load), fact, load)
    end
end

# SparseArrays' own `ldiv!`: two CHOLMOD workspaces and six small objects per solve.
for name in ("ldiv! CHOLMOD 2D", "ldiv! in place CHOLMOD 2D")
    TEAM_BROKEN[name] = "3792 B at 99 unknowns, inside SparseArrays' CHOLMOD `ldiv!` (#1671)"
end
