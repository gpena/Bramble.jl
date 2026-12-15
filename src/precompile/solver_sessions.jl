# precompile/solver_sessions.jl: the direct-solve entry points `pde_solve` reaches without
# any solver package loaded, so a fresh process's first `pde_solve(A, F)` after `assemble`
# compiles nothing. They are `A \ F` (`:default`) and, for a rectangular `A`, the sparse QR
# solve it sends there (`_sparse_qr_solve`, src/solvers/default_factorization.jl).
#
# `_pc_default_session` warms the `:default` factorization
# (src/solvers/default_factorization.jl): `_default_factorize`, `_default_solve`,
# `_default_refactor!`, the two `ldiv!` methods (one into a plain `Vector`, one into a
# `VectorElement`, which needs its own disambiguating method) and the `sparse_factorize` and
# `refactor!` entry points. `pde_solve(A, F; solver = :default)` does not reach them: it calls
# `_sparse_backslash` (src/solvers/pde_solve.jl), which `_pc_solver_session` warms. The
# session covers `:spd` (CHOLMOD) and `:unsymmetric` (UMFPACK) factorizations in 1D and 2D,
# since the `VectorElement` type the second `ldiv!` dispatches on depends on the mesh
# dimension.
#
# One tiny 1D mesh: `pde_solve` and `_sparse_qr_solve` only dispatch on
# `A::SparseMatrixCSC{Float64,Int}`/`F::Vector{Float64}`, not on mesh dimension, so a 2D
# shape would compile the same methods again for no new coverage.
function _pc_solver_session()
    Ω = domain(interval(0.0, 1.0), :boundary => boundary_symbols(interval(0.0, 1.0)))
    Ωₕ = mesh(Ω, 5, false)
    Wₕ = gridspace(Ωₕ)
    a = form(Wₕ, Wₕ, (u, v) -> inner₊(∇ₕ(u), ∇ₕ(v)))
    fₕ = element(Wₕ, 1.0)
    l = form(Wₕ, v -> innerₕ(fₕ, v))

    A = assemble(a; dirichlet = :boundary)
    F = assemble(l; dirichlet = :boundary => x -> 0.0)

    # Keep the first rectangular `pde_solve` warm: the QR solve it reaches and the `\` on a
    # `QRSparse` inside it.
    _sparse_qr_solve(A, F)
    qr(A) \ F
    pde_solve(A, F)
    pde_solve([A; A[1:1, :]], [F; F[1]])  # rectangular `A`: the sparse QR route

    # ILU(0) of the same matrix: the factorization, its refactor, and the three ways to apply it.
    P = ilu_preconditioner(A)
    ilu0!(P, A)
    P \ F
    ldiv!(zeros(length(F)), P, F)
    ldiv!(P, copy(F))

    # The row engine under `CpuSerial`, applied the same three ways. The threaded policies'
    # instances live behind extensions and compile on their first call.
    R = _ilu0_rows(A, CpuSerial())
    ilu0!(R, A)
    R \ F
    ldiv!(zeros(length(F)), R, F)
    ldiv!(R, copy(F))

    # IC(0) of the symmetrized matrix, from the matrix, a `Symmetric` wrapper and the form,
    # with and without keywords (a keyword call never reaches the positional method).
    Aₛ, _ = assemble(a, l; dirichlet = :boundary => x -> 0.0, symmetrize = true)
    C = ic_preconditioner(Aₛ)
    ic_preconditioner(Symmetric(Aₛ, :L))
    ic0!(C, Aₛ)
    ic0!(C, Symmetric(Aₛ, :L))
    C \ F
    ldiv!(zeros(length(F)), C, F)
    ldiv!(C, copy(F))
    ic_preconditioner(a; dirichlet = :boundary)
    ic_preconditioner(_pc_mass_stiffness(Wₕ))

    # The calls above run as static calls inside this function, so the compiler inlines
    # straight to each callee's body and never caches the entry signature itself as a
    # standalone method instance -- the positional wrapper `pde_solve(A, F)`, and the
    # `Core.kwcall` generated for `pde_solve(A, F; solver = ...)`. A REPL caller reaches
    # Bramble through ordinary dynamic dispatch, which resolves those entry signatures
    # first, so `precompile` here forces exactly that lookup to be cached too.
    precompile(pde_solve, (typeof(A), typeof(F)))
    precompile(
        Core.kwcall,
        (NamedTuple{(:solver,), Tuple{Symbol}}, typeof(pde_solve), typeof(A), typeof(F))
    )
    # The same lookup for the QR solve, so the first rectangular `pde_solve` stays warm.
    precompile(_sparse_qr_solve, (typeof(A), typeof(F)))

    # The matrix-free path, which nothing above reaches: the
    # operator's apply and the Jacobi and Chebyshev preconditioners in 1D, 2D and 3D on
    # non-uniform meshes, and a GMG V-cycle on the uniform 2D mesh it supports.
    # The loop over three dimensions stays although 2D and 3D run the methods 1D runs: its
    # variable is a union, and inferring `mesh`, `gridspace` and the session over it is what
    # gives the level-set and ghost branches of those functions their only instances.
    for (X, n) in (
        (interval(0.0, 1.0), 6),
        (interval(0.0, 1.0) × interval(0.0, 1.0), (5, 4)),
        (box((0.0, 0.0, 0.0), (1.0, 1.0, 1.0)), (4, 3, 3))
    )
        _pc_matrix_free_session(gridspace(mesh(domain(X), n, map(_ -> false, n))))
    end
    Ω₂ₕ = mesh(domain(interval(0.0, 1.0) × interval(0.0, 1.0)), (9, 9), (true, true))
    P = gmg_preconditioner(_pc_mass_stiffness, Ω₂ₕ)
    P \ ones(npoints(Ω₂ₕ))
    # `P \ x` reaches the cycle through `ldiv!`; call `v_cycle!` itself to cache its entry.
    v_cycle!(zeros(npoints(Ω₂ₕ)), P, ones(npoints(Ω₂ₕ)))

    # Left to first use, #1435: 1D `v_cycle!` (a 1D `gmg_preconditioner`) first runs in 161 ms.
    # Caching it here added 0.55 s to the core precompile.

    _pc_default_session()
    return nothing
end

function _pc_default_session()
    for D in (1, 2)
        S = D == 1 ? interval(0.0, 1.0) : interval(0.0, 1.0) × interval(0.0, 1.0)
        Ω = domain(S, :boundary => boundary_symbols(S))
        Ωₕ = D == 1 ? mesh(Ω, 8, false) : mesh(Ω, (2, 2), (false, false))
        _pc_default_session(gridspace(Ωₕ))
    end
    return nothing
end

# A function barrier: inside the loop above `Wₕ` is a 1D/2D `Union`, and JET then checks
# `innerₕ` on a trial and test function of different dimensions.
function _pc_default_session(Wₕ)
    a_spd = form(Wₕ, Wₕ, (u, v) -> innerₕ(u, v) + inner₊(∇ₕ(u), ∇ₕ(v)))
    fₕ = Rₕ(Wₕ, x -> 1.0)
    l = form(Wₕ, v -> innerₕ(fₕ, v))
    A = assemble(a_spd)
    F = assemble(l)

    x = zeros(length(F))
    uₕ = element(Wₕ, 0.0)
    for sym in (:spd, :unsymmetric)
        fact = _default_factorize(A; sym = sym)
        ldiv!(x, fact, F)
        ldiv!(uₕ, fact, F)
        _default_refactor!(fact, A)
        _default_solve(A, F; sym = sym)
    end
    _default_solve(A, F)
    _default_solve(A, element(Wₕ, 1.0))

    fs = sparse_factorize(A)
    refactor!(fs, A)
    return nothing
end

_pc_mass_stiffness(Wₕ) = form(Wₕ, Wₕ, (u, v) -> innerₕ(u, v) + inner₊(∇ₕ(u), ∇ₕ(v)))

function _pc_matrix_free_session(Wₕ)
    a = _pc_mass_stiffness(Wₕ)
    x = ones(ndofs(Wₕ))
    y = similar(x)
    mul!(y, matrix_free_operator(a; dirichlet = :boundary), x)
    jacobi_preconditioner(a; dirichlet = :boundary) \ x
    chebyshev_preconditioner(a; degree = 2) \ x
    chebyshev_preconditioner(a; dirichlet = :boundary, degree = 2) \ x
    return y
end
