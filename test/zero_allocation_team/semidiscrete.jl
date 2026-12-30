# The functions a time step of a semidiscrete problem runs: the residual `sd(du, u, p, t)` on
# a plain and on a ghost space, `dirichlet_bc!(u, sd, t, p)` and the right-hand side of
# `semidiscretize_rhs`. The cached reassembly of `semidiscretize(build, l)` and the refill of
# declared coefficients have files of their own. The last case is `symmetrize!`, which shares
# the walk over the constrained points.

# Boundary values that depend on time, and on the parameter too.
semidiscrete_left(x, t) = sin(t) + x[2]
semidiscrete_bottom(x, t) = cos(t) * x[1]
semidiscrete_left_param(x, t, p) = p * sin(t) + x[2]
semidiscrete_bottom_param(x, t, p) = p + cos(t) * x[1]

semidiscrete_state(n) = [0.3 + 0.7 * sin(0.37 * i) for i in 1:n]

function semidiscrete_problem(W; kwargs...)
    return semidiscretize(form(W, W, mass_stiffness), form(W, Source(W)); kwargs...)
end

# `sd` or its right-hand side, called as a stepper calls it.
semidiscrete_call(f, n) = (f, zeros(n), semidiscrete_state(n), nothing, 0.3)

team_case("semidiscrete residual, two labels in time 2D", 2) do policy
    W = aliased_space(policy, 2)
    sd = semidiscrete_problem(W; dirichlet = (:l => semidiscrete_left, :b => semidiscrete_bottom))
    semidiscrete_call(sd, ndofs(W))
end

# The operator reads the state, so each call assembles it again; labels without values clear
# their rows of the source.
team_case("semidiscrete residual, reassembled from the state 2D", 2) do policy
    W = aliased_space(policy, 2)
    c = element(W, 0.0)
    a = form(W, W, (u, v) -> inner₊(∇ₕ(u), ∇ₕ(v)) + innerₕ(c * u, v))
    sd = semidiscretize(a, form(W, Source(W)); dirichlet = (:l, :b), state = c, reassemble = true)
    semidiscrete_call(sd, ndofs(W))
end

# The padded state is lifted at `t`, the padded operator assembled from it, and the source
# corrected by the affine part of the relations at `t`.
team_case("semidiscrete residual, ghost space reassembled 2D", 2) do policy
    C = ghost_constrained(policy)
    c = element(Bramble.padded_space(C), 0.0)
    a = form(C, C, (u, v) -> innerₕ(-Δₕ(u), v) + innerₕ(c * u, v))
    l = form(C, v -> innerₕ(f_of_x, v))
    sd = semidiscretize(a, l; state = c, reassemble = true)
    semidiscrete_call(sd, Bramble.ndofs(C))
end

team_case("dirichlet_bc! semidiscrete, two labels in time 2D", 2) do policy
    W = aliased_space(policy, 2)
    sd = semidiscrete_problem(W;
        dirichlet = (:l => semidiscrete_left_param, :b => semidiscrete_bottom_param))
    (dirichlet_bc!, semidiscrete_state(ndofs(W)), sd, 0.3, 1.5)
end

team_case("dirichlet_bc! semidiscrete, labels without values 2D", 2) do policy
    W = aliased_space(policy, 2)
    sd = semidiscrete_problem(W; dirichlet = (:l, :b))
    (dirichlet_bc!, semidiscrete_state(ndofs(W)), sd, 0.3)
end

# No labels: the mass matrix is inverted, and the product runs on the team over the rows.
team_case("semidiscretize_rhs 2D", 2) do policy
    W = space(policy, 2)
    semidiscrete_call(Bramble.semidiscretize_rhs(semidiscrete_problem(W)), ndofs(W))
end

# `:xmin` has no stored mask, since `:left` is remapped to the face `:ymin`: 112 B once, for
# a mask of that face.
team_case("semidiscrete residual, hidden face in time 2D", 2) do policy
    W = marked_space(policy, 2, :hidden)
    sd = semidiscrete_problem(W; dirichlet = (:left => semidiscrete_bottom, :xmin => semidiscrete_left))
    semidiscrete_call(sd, ndofs(W))
end

# Two labels that share a corner on two leaves: 224 B once, a union mask per leaf.
team_case("symmetrize! composite, two labels 2D", 2) do policy
    V = gridspace(graded_mesh(policy, SIZES[2], aliased_domain(Val(2))), Val(2))
    a = form(V, V, (u, v) -> mass_stiffness(u(1), v(1)) + mass_stiffness(u(2), v(2)))
    F = semidiscrete_state(ndofs(V))
    (symmetrize!, assemble(a; dirichlet = (:l, :b)), F, V, :l, :b)
end
