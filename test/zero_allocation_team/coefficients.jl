# A semidiscrete problem whose coefficients `ax` and `ay` are refilled from the state `u`:
# the refill, and the right-hand side that runs it, which once allocated 864 B under the team
# (#1651). `coefficient_pick2` and `coefficient_pick1` read one component of `Mₕ(U)`, and
# `coefficient_law` maps it.

coefficient_law(s) = 3 + 1 / (1 + s^2)
coefficient_pick2(U) = Mₕ(U)[2]
coefficient_pick1(U) = Mₕ(U)[1]

function coefficient_problem(policy)
    W = space(policy, 2)
    g = element(W, 1.0)
    ax = element(W)
    ay = element(W)
    a = form(W, W, (U, V) -> inner₊((ax * ∇ₕ(U)[1], ay * ∇ₕ(U)[2]), ∇ₕ(V)))
    sd = semidiscretize(a, form(W, v -> innerₕ(g, v)); dirichlet = :boundary,
        coefficients = (ax => (coefficient_pick2, coefficient_law),
            ay => (coefficient_pick1, coefficient_law)))
    u = [0.3 + 0.7 * sin(0.37 * i) for i in 1:ndofs(W)]
    return sd, u
end

coefficient_refill(sd, u) = Bramble._sd_refill_coefficients!(sd.jacobian_form, u)
coefficient_rhs(sd, du, u) = sd(du, u, nothing, 0.0)

team_case("coefficient refill semidiscrete 2D", 2) do policy
    sd, u = coefficient_problem(policy)
    (coefficient_refill, sd, u)
end

team_case("right-hand side with coefficients 2D", 2) do policy
    sd, u = coefficient_problem(policy)
    (coefficient_rhs, sd, zeros(length(u)), u)
end
