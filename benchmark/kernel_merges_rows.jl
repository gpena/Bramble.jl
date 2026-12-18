#===========================================================================#
# The #949 merge rows (`m_*`) of the kernel-throughput harness (plan v4-5-0-kernel-throughput,
# S1.2). `kernel_throughput_ab.jl` includes this file into `KernelThroughputAB` after its own
# rows, so `register_row!`, `gm`, `xin` and the names `using Bramble, LinearAlgebra,
# SparseArrays, Random` bring in are already defined here.
#
# Each row repeats the calls of the plan's probe `merges.jl` fingerprints at full size, and
# uses public entry points only, so the base tree (637e4e78) runs it unchanged. `setup(smoke)`
# returns the timed closure and the closure that gives the output to CRC; smoke sizes are the
# probes' sizes.
#===========================================================================#

using Polyester, ThreadTeams
using Bramble: CpuSerial, CpuPolyester, CpuThreadTeams

m_backend(p) = Bramble.backend(policy = p)
m_f2(x) = exp(x[1]) * cos(2 * x[2]) + x[end]^3
m_g2(x) = 1 + sin(3 * x[1]) * x[2]

# The plain arrays behind a grid function, a nested tuple of them (`εₕ!`'s destination) or a
# lifted vector.
m_flat(e::Tuple) = map(m_flat, e)
m_flat(e) = parent(e)

# The probes' time-dependent ghost relations (`merges.jl`'s `_time_rel`) with conormal `K`.
function m_time_rel(u, K)
    (:xmin => ∂ₙ(u; K = K) => (x, t) -> sin(t) + x[2] * cos(t),
        :xmax => u + ∂ₙ(u; K = K) => (x, t) -> t * x[2],
        :ymin => ∂ₙ(u; K = K) => (x, t) -> exp(-t) * x[1], :ymax => 2.0 * u + ∂ₙ(u; K = K) => 1.0)
end

# The sum of both spacing components over every point.
function m_spacing_sum(Ω, inds)
    s = 0.0
    for I in inds
        s += sum(Bramble.spacing(Ω, I))
    end
    return s
end

# The semidiscretization of `merges.jl`'s `_fp_sd` on a mesh with `n` points per axis: the
# `:left`/`:right` markers, the stiffness form `a`, the load `l` and the mass form `m`.
function m_sd_parts(n)
    S = interval(0.0, 1.0) × interval(0.0, 1.0)
    dom = domain(S, :boundary => boundary_symbols(S), :left => x -> x[1] <= 0.0, :right => x -> x[1] >= 1.0)
    Ω = mesh(dom, n, (true, true))
    Bramble.change_points!(Ω, Bramble.markers(dom),
        (range(0.0, 1.0; length = n[1]) .^ 1.25, range(0.0, 1.0; length = n[2]) .^ 1.5))
    W = gridspace(Ω)
    f = Rₕ(W, m_g2)
    a = form(W, W, (u, v) -> inner₊(∇ₕ(u), ∇ₕ(v)))
    l = form(W, v -> innerₕ(f, v))
    m = form(W, W, (u, v) -> innerₕ(u, v))
    return W, a, l, m
end

# `sd(du, u, nothing, 0.3)`'s timed closure and output.
function m_sd_residual(sd, W)
    u = sin.(1:ndofs(W))
    du = zeros(ndofs(W))
    return () -> sd(du, u, nothing, 0.3), () -> du
end

# The timed closure of `ops` applied to one source, each into its own destination.
function m_apply_ops(u, ops)
    dsts = map(_ -> element(space(u)), ops)
    f = () -> foreach((op, d) -> op(d, u), ops, dsts)
    return f, () -> map(parent, dsts)
end

function define_merge_rows!()
    D₋ₓ! = Bramble.D₋ₓ!
    D₊ₓ! = Bramble.D₊ₓ!
    Dcₓ! = Bramble.Dcₓ!
    Dcᵧ! = Bramble.Dcᵧ!
    Dc₂! = Bramble.Dc₂!

    # S7.1: one-sided and centred differences on bands.
    register_row!("m_diff_onesided_2d", smoke -> begin
        u = Rₕ(gridspace(gm(pick(smoke, (33, 29), (1025, 1025)))), m_f2)
        return m_apply_ops(u, (D₋ₓ!, D₊ₓ!))
    end)
    register_row!("m_diff_centered_2d", smoke -> begin
        u = Rₕ(gridspace(gm(pick(smoke, (33, 29), (1025, 1025)))), m_f2)
        return m_apply_ops(u, (Dcₓ!, Dcᵧ!))
    end)
    register_row!("m_diff_onesided_3d", smoke -> begin
        u = Rₕ(gridspace(gm(pick(smoke, (9, 8, 7), (129, 129, 129)))), m_f2)
        return m_apply_ops(u, (D₋ₓ!, D₊ₓ!))
    end)
    register_row!("m_diff_centered_3d", smoke -> begin
        u = Rₕ(gridspace(gm(pick(smoke, (9, 8, 7), (129, 129, 129)))), m_f2)
        return m_apply_ops(u, (Dcₓ!, Dc₂!))
    end)

    # S7.2: the average and shift bands, serial and threaded.
    for (suffix, pol) in (("", nothing), ("_threaded", CpuThreaded()))
        be = pol === nothing ? Bramble.backend() : m_backend(pol)
        register_row!("m_average_2d$suffix", smoke -> begin
            u = Rₕ(gridspace(gm(pick(smoke, (33, 29), (1025, 1025)); backend = be)), m_f2)
            return m_apply_ops(u, (Bramble.Mₓ!, Bramble.M₊ₓ!))
        end)
        register_row!("m_shift_2d$suffix", smoke -> begin
            u = Rₕ(gridspace(gm(pick(smoke, (33, 29), (1025, 1025)); backend = be)), m_f2)
            return m_apply_ops(u, (Bramble.S₊ₓ!, Bramble.S₋ₓ!))
        end)
    end

    # S7.3: the strain tensor into a preallocated nested tuple.
    for (name, op!, op) in (("m_strain_2d", Bramble.εₕ!, εₕ),
        ("m_strain_plus_2d", Bramble.ε₊ₕ!, Bramble.ε₊ₕ))
        register_row!(name, smoke -> begin
            W = gridspace(gm(pick(smoke, (33, 29), (513, 513))))
            U = Rₕ(W × W, (m_f2, m_g2))
            E = op(U)
            return () -> op!(E, U), () -> m_flat(E)
        end)
    end

    # S7.4: ghost lift and ghost update.
    ghost_space(smoke) = begin
        Ω = Base.invokelatest(TESTUTILS[].ghost_mesh, CpuSerial(), pick(smoke, (9, 8), (257, 257)))
        return gridspace(Ω; ghosts = :boundary)
    end
    register_row!("m_ghost_lift", smoke -> begin
        C = constrained(ghost_space(smoke), TESTUTILS[].ghost_conormal2)
        u = sin.(1:ndofs(C))
        r = Ref{Any}(nothing)
        return () -> (r[] = Bramble.lift(C, u)), () -> m_flat(r[])
    end)
    register_row!("m_ghost_update", smoke -> begin
        C = constrained(ghost_space(smoke), TESTUTILS[].ghost_conormal2)
        v = GhostVector(C, cos.(1:length(Bramble.physical_indices(mesh(C)))))
        return () -> update_ghosts!(v, C), () -> Bramble.ghost_values(v)
    end)
    register_row!("m_ghost_update_time", smoke -> begin
        K = TESTUTILS[].GHOST_K
        Ct = constrained(ghost_space(smoke), u -> m_time_rel(u, K))
        v = GhostVector(Ct, cos.(1:length(Bramble.physical_indices(mesh(Ct)))))
        return () -> update_ghosts!(v, Ct, 0.7), () -> Bramble.ghost_values(v)
    end)

    # S7.5: the scatter of `Rₕ!` into a two-component space.
    for (name, pol) in (("m_scatter_threaded", CpuThreaded()), ("m_scatter_teams", CpuThreadTeams()))
        register_row!(name, smoke -> begin
            W = gridspace(gm(pick(smoke, (33, 29), (1025, 1025)); backend = m_backend(pol)))
            U = element(W × W)
            return () -> Rₕ!(U, (m_f2, m_g2)), () -> m_flat(U)
        end)
    end

    # S7.6: the unmasked dot under each policy.
    for (name, pol) in (("m_dot_serial", CpuSerial()), ("m_dot_threaded", CpuThreaded()),
        ("m_dot_teams", CpuThreadTeams()), ("m_dot_polyester", CpuPolyester()))
        register_row!(name, smoke -> begin
            W = gridspace(gm(pick(smoke, (33, 29), (1025, 1025)); backend = m_backend(pol)))
            u = Rₕ(W, m_f2)
            v = Rₕ(W, m_g2)
            f = () -> innerₕ(u, v)
            return f, f
        end)
    end

    # S7.7: one linear form added into a vector.
    register_row!("m_assemble_add_linear", smoke -> begin
        W = gridspace(gm(pick(smoke, (33, 29), (513, 513))))
        f, g = Rₕ(W, m_f2), Rₕ(W, m_g2)
        l = form(W, v -> innerₕ(f, v) + innerₕ(g, Bramble.D₋ₓ(v)))
        b = assemble(l)
        assemble_add!(b, l)
        return () -> assemble_add!(b, l, 3.0), () -> b
    end)

    # S7.8: the solver prologues, `ldiv!(y, P, x)`.
    register_row!("m_gmg_ldiv", smoke -> begin
        Ω = gm(pick(smoke, (33, 33), (257, 257)))
        P = gmg_preconditioner(TESTUTILS[]._mg_spd, Ω)
        x = cos.(1:npoints(Ω))
        y = similar(x)
        return () -> ldiv!(y, P, x), () -> y
    end)
    for (name, make) in (("m_chebyshev_ldiv", chebyshev_preconditioner),
        ("m_mf_preconditioner_ldiv", jacobi_preconditioner))
        register_row!(name, smoke -> begin
            W = gridspace(gm(pick(smoke, (33, 29), (257, 257))))
            op = Bramble.matrix_free_operator(TESTUTILS[]._mg_spd(W))
            P = make(op)
            x = cos.(1:size(op, 1))
            y = similar(x)
            return () -> ldiv!(y, P, x), () -> y
        end)
    end

    # S7.9: the semidiscrete residual, Jacobian and right-hand side.
    register_row!("m_semidiscrete_residual", smoke -> begin
        W, a, l, _ = m_sd_parts(pick(smoke, (17, 13), (257, 257)))
        sd = semidiscretize(a, l; dirichlet = :boundary => (x, t) -> t * x[1])
        return m_sd_residual(sd, W)
    end)
    register_row!("m_semidiscrete_jacobian", smoke -> begin
        W, a, l, _ = m_sd_parts(pick(smoke, (17, 13), (257, 257)))
        sd = semidiscretize(a, l; dirichlet = :boundary => (x, t) -> t * x[1])
        u = sin.(1:ndofs(W))
        J = Bramble.jacobian_prototype(sd)
        return () -> Bramble.jacobian!(J, sd, u, nothing, 0.3), () -> J
    end)
    register_row!("m_semidiscrete_rhs", smoke -> begin
        W, a, l, m = m_sd_parts(pick(smoke, (17, 13), (257, 257)))
        rhs = Bramble.semidiscretize_rhs(semidiscretize(a, l; mass = m))
        u = sin.(1:ndofs(W))
        du = zeros(ndofs(W))
        return () -> rhs(du, u, nothing, 0.3), () -> du
    end)

    # S7.10: mesh spacing and marker points.
    register_row!("m_mesh_spacing", smoke -> begin
        Ω = gm(pick(smoke, (9, 7), (1025, 1025)))
        inds = Bramble.indices(Ω)
        f = () -> m_spacing_sum(Ω, inds)
        return f, f
    end)
    register_row!("m_marker_points", smoke -> begin
        W, a, l, _ = m_sd_parts(pick(smoke, (17, 13), (257, 257)))
        sd = semidiscretize(a, l; dirichlet = (:left => (x, t) -> t, :right => (x, t) -> 0.5))
        return m_sd_residual(sd, W)
    end)
    return nothing
end

define_merge_rows!()
