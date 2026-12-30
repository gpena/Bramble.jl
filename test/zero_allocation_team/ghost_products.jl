# Forms on polygon and ghost spaces and what runs on them: the refill and the matrix-free
# product on a cut walk, the product on a whole walk, the operators on a `GhostVector`, the
# static `update_ghosts!`, a V-cycle on ghost levels; and the red-black sweep on a grid with
# a one-point axis (#1651).

ghost_products_laplacian(u, v) = innerₕ(-Δₕ(u), v)
ghost_products_g(x) = 1 + x[1] - 2x[2]
ghost_products_vector(n) = [0.3 + 0.7 * sin(0.37 * i) for i in 1:n]

# The spaces of an octagon in a box of 13 × 13 points, whose walk skips the corners. The
# random grid lines come from a fixed seed, so every policy gets the same ones.
const GHOST_PRODUCTS_OCTAGON = [(1.0, 0.0), (3.0, 0.0), (4.0, 1.0), (4.0, 3.0), (3.0, 4.0),
    (1.0, 4.0), (0.0, 3.0), (0.0, 1.0)]
function ghost_products_polygon(policy)
    box = interval(-1.0, 5.0) × interval(-1.0, 5.0)
    Bramble._seed_mesh1d_rng!(1651)
    Ω = try
        mesh(domain(box, :P => polygon(GHOST_PRODUCTS_OCTAGON)), (13, 13), (false, false);
            backend = backend(policy = policy))
    finally
        Bramble._unseed_mesh1d_rng!()
    end
    return Bramble.polygon_spaces(Ω, :P, ghost_products_g)
end

function ghost_products_polygon_form(policy)
    U, V = ghost_products_polygon(policy)
    a = form(U, V, ghost_products_laplacian)
    @assert !a.walk.whole
    return a
end

# Robin data on every facet, constant in time.
function ghost_products_space(W)
    return constrained(gridspace(mesh(W); ghosts = :boundary),
        u -> map(F -> F => u + ∂ₙ(u) => 1.0, (:xmin, :xmax, :ymin, :ymax)))
end

function ghost_products_ghost_form(W)
    C = ghost_products_space(W)
    return form(C, C, ghost_products_laplacian)
end

team_case("assemble! polygon 2D", 2) do policy
    a = ghost_products_polygon_form(policy)
    (assemble!, assemble(a), a)
end

# `Δₕ` is not gathered, so the product also walks the unguarded pieces of the octagon.
team_case("mul! polygon matrix-free 2D", 2) do policy
    op = matrix_free_operator(ghost_products_polygon_form(policy))
    (mul!, zeros(size(op, 1)), op, ghost_products_vector(size(op, 2)))
end

team_case("Rₕ! polygon 2D", 2) do policy
    U, _ = ghost_products_polygon(policy)
    (Rₕ!, element(U), f_of_x)
end

team_case("mul! ghost matrix-free 2D", 2) do policy
    a = ghost_products_ghost_form(space(policy, 2))
    @assert a.walk.whole
    op = matrix_free_operator(a)
    (mul!, zeros(size(op, 1)), op, ghost_products_vector(size(op, 2)))
end

# A difference, an average and the Laplacian: the three interior kernels a `GhostVector` has.
for (name, op!) in (("D₋ᵧ!", Bramble.D₋ᵧ!), ("Mₓ!", Bramble.Mₓ!), ("Δₕ!", Bramble.Δₕ!))
    team_case("$name ghost vector 2D", 2) do policy
        C = ghost_products_space(space(policy, 2))
        n = Bramble.ndofs(C)
        v = update_ghosts!(GhostVector(C, ghost_products_vector(n)), C)
        (op!, zeros(n), v)
    end
end

# The time-dependent data of `update_ghosts! 2D` take another band.
team_case("update_ghosts! static 2D", 2) do policy
    C = ghost_products_space(space(policy, 2))
    (update_ghosts!, GhostVector(C, ghost_products_vector(Bramble.ndofs(C))), C)
end

team_case("v_cycle! ghost 2D", 2) do policy
    Ω = graded_mesh(policy, (17, 9))
    P = gmg_preconditioner(ghost_products_ghost_form, Ω; levels = 3)
    n = npoints(Ω)
    (v_cycle!, ones(n), P, ghost_products_vector(n))
end

# One point along the first axis: the updating unit of the sweep has cached weights and no
# interior to gather, so each band walks it as the colour product does and then updates its
# rows (`_mf_rb_band_rows!`).
team_case("smooth! red-black one-point axis 2D", 2) do policy
    Ω = mesh(domain(interval(0.0, 0.0) × interval(0.0, 1.0)), (1, 11), (false, false);
        backend = backend(policy = policy))
    Bramble.change_points!(Ω, ([0.0], range(0.0, 1.0; length = 11) .^ 1.5))
    s = red_black_gauss_seidel(PlainDiffusion()(gridspace(Ω)))
    @assert s.sink > 0
    n = npoints(Ω)
    (smooth!, s, ghost_products_vector(n), fill(0.5, n))
end
