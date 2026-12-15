#===========================================================================#
# IC(0) and ILU(0) setup, refactor and apply (gpena/Bramble.jl#1561).
#
# Included by `benchmarks.jl` as `SUITE["preconditioners 2D"]`, so the per-commit baseline
# carries it and `--compare` reads it like every other key. The matrix is the Dirichlet
# Laplacian `inner₊(∇ₕu, ∇ₕv)` on a graded 2D mesh, the grading `benchmarks.jl` calls `_graded`.
# IC(0) factors the `symmetrize = true` assembly of the same form.
#
# Three steps per factorisation:
#
#   - setup: `ilu_preconditioner` / `ic_preconditioner`, which builds the pattern and factors;
#   - refactor: `ilu0!` / `ic0!` on the same pattern, which is what a time loop pays;
#   - apply: `ldiv!(y, P, x)`, one preconditioner solve.
#
# ILU(0) is timed under `CpuSerial` and `CpuPolyester`. IC(0) has no policy keyword and no
# threaded engine, so it has `CpuSerial` rows only. The size is past the 2D Polyester
# crossover that `benchmark/ilu_threading.jl` records (36,864 dofs), so the threaded rows
# measure threading and not its overhead. Needs `using Polyester` (loaded by `benchmarks.jl`)
# for the `CpuPolyester()` rows.
#===========================================================================#

using LinearAlgebra: ldiv!

const _PC_N = 512

# `t + 0.1 sinpi(2t)`: smooth, increasing, same end points, as `_graded` in `benchmarks.jl`.
_pc_graded(n) = [t + 0.1 * sinpi(2t) for t in range(0.0, 1.0; length = n)]

# Dirichlet Laplacian on the graded `_PC_N x _PC_N` mesh, and its symmetrized assembly.
function _pc_matrices()
    Ωd = domain(interval(0.0, 1.0) × interval(0.0, 1.0))
    Ωₕ = mesh(Ωd, (_PC_N, _PC_N), (true, true))
    Bramble.change_points!(Ωₕ, map(_pc_graded, (_PC_N, _PC_N)))
    Wₕ = gridspace(Ωₕ)
    a = form(Wₕ, Wₕ, (u, v) -> inner₊(∇ₕ(u), ∇ₕ(v)))
    l = form(Wₕ, v -> innerₕ(x -> 1.0, v))
    A = assemble(a; dirichlet = :boundary)
    Aₛ, _ = assemble(a, l; dirichlet = :boundary => x -> 0.0, symmetrize = true)
    return A, Aₛ
end

function _preconditioner_group()
    A, Aₛ = _pc_matrices()
    g = BenchmarkGroup(["points:$(size(A, 1))"])
    x = rand(size(A, 1))
    y = similar(x)
    for (pname, pol) in ("CpuSerial" => Bramble.CpuSerial(), "CpuPolyester" => Bramble.CpuPolyester())
        P = ilu_preconditioner(A; policy = pol)
        g["ILU(0) setup, $pname"] = @benchmarkable ilu_preconditioner($A; policy = $pol) samples=5 evals=1
        g["ILU(0) refactor, $pname"] = @benchmarkable Bramble.ilu0!($P, $A)
        g["ILU(0) apply, $pname"] = @benchmarkable ldiv!($y, $P, $x)
    end
    C = ic_preconditioner(Aₛ)
    g["IC(0) setup, CpuSerial"] = @benchmarkable ic_preconditioner($Aₛ) samples=5 evals=1
    g["IC(0) refactor, CpuSerial"] = @benchmarkable Bramble.ic0!($C, $Aₛ)
    g["IC(0) apply, CpuSerial"] = @benchmarkable ldiv!($y, $C, $x)
    return g
end
