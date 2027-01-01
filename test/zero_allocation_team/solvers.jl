# Solver calls the shared table never makes (#1651): the red-black sweep in 1D, where the team
# updates a colour serially, and a real smoother or preconditioner on complex `Dual` vectors,
# which runs by parts. A complex `Dual` takes both splits, the complex one and, on each of
# its parts, the `Dual` one.

solver_dual(i, s) = ForwardDiff.Dual{:solver_cases}(s * i, (s / i, 1.0 - s))
solver_vector(n, s) = [complex(solver_dual(i, s), solver_dual(i, -s)) for i in 1:n]

# The diffusion weights are live, so the sweep updates after the colour product and not
# inside it.
team_case("smooth! red-black 1D", 1) do policy
    Ω = mesh(domain(interval(0.0, 1.0)), 17, false; backend = backend(policy = policy))
    Bramble.change_points!(Ω, collect(range(0.0, 1.0; length = 17) .^ 1.25))
    W = gridspace(Ω)
    s = red_black_gauss_seidel(VariableDiffusion()(W))
    n = ndofs(W)
    (smooth!, s, ones(n), fill(0.5, n))
end

# Cached weights and Dirichlet rows: the sweep updates inside the product, and the rows of the
# boundary after it.
team_case("smooth! red-black dirichlet 2D", 2) do policy
    W = space(policy, 2)
    s = red_black_gauss_seidel(PlainDiffusion()(W); dirichlet = :boundary)
    n = ndofs(W)
    (smooth!, s, ones(n), fill(0.5, n))
end

team_case("smooth! jacobi complex Dual 2D", 2) do policy
    W = space(policy, 2)
    n = ndofs(W)
    (smooth!, jacobi_smoother(VariableDiffusion()(W)), solver_vector(n, 0.3), solver_vector(n, 0.7))
end

team_case("ldiv! chebyshev complex Dual 2D", 2) do policy
    W = space(policy, 2)
    x = solver_vector(ndofs(W), 0.7)
    (ldiv!, zero(x), chebyshev_preconditioner(VariableDiffusion()(W)), x)
end

# Twelve partials are more parts than are read and written an entry at a time, so the vectors
# are split and joined by blocks.
solver_wide(i, s) = ForwardDiff.Dual{:solver_cases}(s * i, ntuple(k -> s / (i + k), Val(12)))

team_case("ldiv! chebyshev Dual of 12 partials 2D", 2) do policy
    W = space(policy, 2)
    x = [solver_wide(i, 0.7) for i in 1:ndofs(W)]
    (ldiv!, zero(x), chebyshev_preconditioner(VariableDiffusion()(W)), x)
end

team_case("v_cycle! complex Dual 2D", 2) do policy
    Ω, P = multigrid(policy, 2)
    n = npoints(Ω)
    (v_cycle!, solver_vector(n, 0.3), P, solver_vector(n, 0.7))
end

# A closure compiled first makes these sweeps and products allocate unless inference resolves
# their loops in that order too (#1649).
push!(FRESH_CLOSURE, "smooth! red-black 2D", "smooth! red-black dirichlet 2D",
    "_mf_colour_mul! matrix-free 2D", "_mf_colour_mul! matrix-free 3D")
