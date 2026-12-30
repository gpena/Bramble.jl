# The assembly and Kronecker branches the table's forms do not take (#1651): a transposed
# pair, a test-side interpolation, a block Kronecker product, a Kronecker product wider than
# tridiagonal, a linear form on a composite space and a Dirac source. At one thread the
# composite linear forms take the serial route, `_route_terms!`.

# The two summands are each other's transpose, so they are walked as one pair.
forms_pair(u, v) = innerₕ(Bramble.D₋ₓ(u), v) + innerₕ(u, Bramble.D₋ₓ(v))

team_case("assemble! transposed pair 2D", 2) do policy
    W = space(policy, 2)
    a = form(W, W, forms_pair)
    (assemble!, assemble(a), a)
end

team_case("mul! matrix-free transposed pair 2D", 2) do policy
    W = space(policy, 2)
    n = ndofs(W)
    (mul!, zeros(n), matrix_free_operator(form(W, W, forms_pair)), fill(0.5, n))
end

# A test-side interpolation names its rows absolutely, so the term is swept on one thread.
team_case("assemble! test interpolation 2D", 2) do policy
    Wc = gridspace(graded_mesh(policy, (7, 6)))
    a = form(Wc, space(policy, 2), (u, v) -> innerₕ(u, Bramble.πₕ(v)))
    (assemble!, assemble(a), a)
end

# Three blocks, two of them on the rows of the second component.
function forms_blocks(u, v)
    return inner₊(∇ₕ(u(1)), ∇ₕ(v(1))) + innerₕ(u(1), v(2)) + innerₕ(u(2), v(2))
end

team_case("mul! Kronecker composite 2D", 2) do policy
    V = vspace(policy, 2)
    n = ndofs(V)
    (mul!, zeros(n), kronecker_operator(form(V, V, forms_blocks)), fill(0.5, n))
end

# `Dcₓ` on both sides couples nodes two apart, a band of five along the first axis.
forms_wide(u, v) = innerₕ(Bramble.Dcₓ(u), Bramble.Dcₓ(v))

team_case("mul! Kronecker five-band 2D", 2) do policy
    W = space(policy, 2)
    n = ndofs(W)
    (mul!, zeros(n), kronecker_operator(form(W, W, forms_wide)), fill(0.5, n))
end

team_case("assemble! linear composite 2D", 2) do policy
    V = vspace(policy, 2)
    g = Rₕ(space(policy, 2), f_of_x)
    l = form(V, v -> innerₕ(g, v(1)) + innerₕ(g, Bramble.D₋ₓ(v(2))))
    (assemble!, assemble(l), l)
end

# Two points, so the strengths are read from a vector.
forms_dirac() = Bramble.dirac([(0.3, 0.6), (0.71, 0.2)], [2.0, -1.5])

team_case("assemble! linear composite Dirac 2D", 2) do policy
    V = vspace(policy, 2)
    g = Rₕ(space(policy, 2), f_of_x)
    l = form(V, v -> innerₕ(forms_dirac(), v(1)) + innerₕ(g, v(2)))
    (assemble!, assemble(l), l)
end

team_case("assemble! linear Dirac 2D", 2) do policy
    W = space(policy, 2)
    l = form(W, v -> innerₕ(forms_dirac(), v))
    (assemble!, assemble(l), l)
end
