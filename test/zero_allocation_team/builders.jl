# Builders that run only while an object is built (#1651). Each setup builds one of them and
# the measured call is a warm operator on what it built: a level-set grid, a refined mesh,
# `SparseMatrixCSC(K)` of a Kronecker operator, the Kronecker operator of a ghost form, a
# ghost mesh whose physical mesh moved, a Jacobian pattern and `normal_vector`. The last two
# cases call directly the no-op `_release!` and `_unseed_mesh1d_rng!`.

using SparseArrays: SparseMatrixCSC

# A rotated ellipse, whose grid lines are closed by least squares on periodic orbits.
function builders_ellipse(p)
    c, s = cos(π / 6), sin(π / 6)
    return (c * p[1] + s * p[2])^2 + ((-s * p[1] + c * p[2]) / 0.6)^2 - 1
end

team_case("D₋ₓ! level-set grid 2D", 2) do policy
    Ω = domain(box((-1.25, -1.25), (1.25, 1.25)), :D => levelset(builders_ellipse))
    W = gridspace(mesh(Ω, (40, 40), (true, true); backend = backend(policy = policy)))
    u = Rₕ(W, f_of_x)
    (Bramble.D₋ₓ!, similar(u), u)
end

builders_half(x) = x[1] > 0.5

team_case("D₋ₓ! refined mesh 2D", 2) do policy
    Ω = domain(interval(0.0, 1.0) × interval(0.0, 1.0), :half => builders_half)
    Ωₕ = mesh(Ω, SIZES[2], (true, true); backend = backend(policy = policy))
    # A predicate marker is read again from the moved points.
    Bramble.change_points!(Ωₕ, markers(Ω), ntuple(d -> range(0.0, 1.0; length = SIZES[2][d]) .^ 1.5, 2))
    iterative_refinement!(Ωₕ, markers(Ω))
    u = Rₕ(gridspace(Ωₕ), f_of_x)
    (Bramble.D₋ₓ!, similar(u), u)
end

# Ten terms, so the triplets of `SparseMatrixCSC(K)` are appended in two halves.
builders_ten(u, v) = foldl(+, ntuple(k -> (k + 0.5) * innerₕ(u, v), Val(10)))

team_case("mul! Kronecker as sparse 2D", 2) do policy
    W = space(policy, 2)
    A = SparseMatrixCSC(kronecker_operator(form(W, W, builders_ten)))
    (mul!, zeros(ndofs(W)), A, fill(0.5, ndofs(W)))
end

# One Robin relation per facet, the case `kronecker_operator` takes on a ghost space.
function builders_robin(policy)
    W = gridspace(graded_mesh(policy, SIZES[2]); ghosts = :boundary)
    return constrained(W, u -> map(F -> F => u + ∂ₙ(u) => 1.0, (:xmin, :xmax, :ymin, :ymax)))
end

team_case("mul! Kronecker ghost 2D", 2) do policy
    C = builders_robin(policy)
    K = kronecker_operator(form(C, C, mass_stiffness))
    n = Bramble.ndofs(C)
    (mul!, zeros(n), K, fill(0.5, n))
end

# The physical mesh moves after the ghost vector is built, so the first operator on it brings
# the padded mesh up to date.
team_case("D₋ₓ! ghost vector, moved mesh 2D", 2) do policy
    Ω = graded_mesh(policy, SIZES[2])
    C = constrained(gridspace(Ω; ghosts = :boundary),
        u -> map(F -> F => ∂ₙ(u) => 0.0, (:xmin, :xmax, :ymin, :ymax)))
    n = Bramble.ndofs(C)
    v = update_ghosts!(GhostVector(C, fill(0.5, n)), C)
    Bramble.change_points!(Ω, ntuple(d -> range(0.0, 1.0; length = SIZES[2][d]) .^ 2, 2))
    out = zeros(n)
    Bramble.D₋ₓ!(out, v)
    (Bramble.D₋ₓ!, out, v)
end

# The Jacobian's pattern, with one dependency read at offsets and one through `πₕ`, is the
# `J` that `jacobian!` then fills.
team_case("jacobian! into a Jacobian pattern 2D", 2) do policy
    W = space(policy, 2)
    a = form(W, W, mass_stiffness)
    P = Bramble.jacobian_pattern(a, U -> Mₕ(U), U -> Bramble.πₕ(U))
    sd = semidiscretize(a, form(W, Source(W)); dirichlet = :boundary)
    J = SparseMatrixCSC(P.m, P.n, copy(P.colptr), copy(P.rowval), zeros(length(P.rowval)))
    (jacobian!, J, sd, fill(0.5, ndofs(W)), nothing, 0.3)
end

team_case("Mₓ! normal vector 2D", 2) do policy
    W = space(policy, 2)
    nₕ = Bramble.normal_vector(W, :xmin)
    (Bramble.Mₓ!, element(W), nₕ[1])
end

# `_release!` is what a one-shot solve does with its factorization once solved: a no-op for
# every backend but MUMPS.
function builders_release(out, fact)
    Bramble._release!(fact)
    out[1] = size(fact, 1)
    return nothing
end

team_case("_release! sparse factorization 2D", 2) do policy
    W = space(policy, 2)
    a = form(W, W, mass_stiffness)
    (builders_release, zeros(1), Bramble.sparse_factorize(assemble(a); sym = :spd))
end

# Giving the global generator back the random draws of a non-uniform 1D mesh.
function builders_unseed(out)
    Bramble._unseed_mesh1d_rng!()
    out[1] = Bramble._MESH1D_RNG_ARMED[]
    return nothing
end

team_case("_unseed_mesh1d_rng!", 1) do policy
    (builders_unseed, ones(1))
end
