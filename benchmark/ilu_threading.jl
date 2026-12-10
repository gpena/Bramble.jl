#===========================================================================#
# Where threaded ILU(0) starts to beat serial (gpena/Bramble.jl#1462).
#
#     julia --startup-file=no --threads=4 --project=test benchmark/ilu_threading.jl \
#           [--only ladder|sweep] [--save benchmark/results/ilu_threading.toml]
#
# It runs in the `test` environment, which has Polyester, ThreadTeams and SparseMatricesCSR.
# The matrix is the Laplace form `inner₊(∇ₕu, ∇ₕv)` with a homogeneous Dirichlet boundary,
# assembled on a non-uniform mesh (random interior points, fixed seed) in 1D, 2D and 3D over a
# size ladder. ILU(0) cost depends on the pattern alone, so a symmetric matrix times it as well
# as an unsymmetric one with the same stencil.
#
# The ladder (`--only ladder`) times `ilu0!` and `ldiv!` for eight arms at the default grain:
# serial CSC (`ILU0Preconditioner`), serial CSR (natural row order), and the row engine under
# `CpuSerial`, `CpuPolyester` and `CpuThreadTeams`, each built from CSC and from CSR.
#
# A size is timed only after every arm passes two checks at the running thread count. Each
# arm is refactored with `ilu0!` from a copy of the matrix with perturbed values, then from
# the original, and its factors and solve must equal serial CSC's on the same values bit for
# bit. An `ilu0!` that skipped the refactor would keep the old factors and fail. A mismatch
# stops the run.
#
# A crossover is the smallest size that wins with the next size winning too (the
# twice-running rule of benchmark/policy_crossover.jl), else `none`. The threading crossover
# compares a threaded arm with the serial row engine on the same storage. Both have the
# level-ordered layout, so only threading shows in the ratio; sizes where no level threads
# are left out. The layout crossover compares serial CSR and the serial row engine with
# serial CSC. Both leave out short sizes. In 1D every level is one row, so no level threads
# and the threading crossover is `none`.
#
# The sweep (`--only sweep`) builds the row engine from CSC under both policies at grains 8,
# 16, 32 and 64 on the 2D and 3D ladders, and times each cell three times. Per size it names
# the fastest grain, its lead over the default grain and the spread (max - min) of the
# default's three runs: the default changes only for a lead beyond that spread.
#
# Per size the ladder also reports how the rows split across levels at the running thread
# count: the share in levels wide enough to thread (`width >= grain * nthreads`) and in
# mid-width levels (`grain * nthreads / 2 <= width < grain * nthreads`), forward and backward.
# Mid-width levels run on the caller; running them on fewer bands than threads is worth trying
# only where they hold most of the rows.
#
# Each timing is one warm-up call, then the minimum over enough calls to fill about 0.2 s,
# at least 5. A row whose serial references include one under 50 us is marked `short`; rows
# that fast drift with code placement. Use default optimisation, never -O1. Run on AC power
# with the machine otherwise idle, and expect a START and a DONE line for every size.
#
# Output lines:
#   ROW | <op> | <D>D | n=<per axis> | dofs=<N> | <arm>=<ms> per arm [| short] [| no threaded level]
#   LEVELS | <D>D | n=<per axis> | fwd=<levels> threaded=<pct> mid=<pct> | bwd=<same three>
#   CROSSOVER | <threading|layout> | <op> | <D>D | <arm>=<dofs or none> per arm | sizes used <k> of <m>
#   GRAIN | <op> | <D>D | <policy> | n=<per axis> | best=<g> | lead=<pct> | spread=<pct>
#
# `ILUThreading.smoke()` is for the probe. It runs the equality checks and one tiny timing
# per arm on tiny meshes, then the equality checks at grain 8, from CSC and from CSR, on a 2D
# mesh where a level does thread at two threads.
#===========================================================================#

module ILUThreading

using Bramble
using Bramble: CpuSerial, CpuPolyester, CpuThreadTeams, ILU0Preconditioner, ILU0RowPreconditioner, ilu0!
using Polyester
using ThreadTeams
using SparseMatricesCSR
using SparseArrays
using LinearAlgebra
using Random
using Printf

include(joinpath(@__DIR__, "results_io.jl"))

const SEED = 20261210
const ZERO_BC = :dir => (x -> 0.0)
const GRAINS = (8, 16, 32, 64)
const SWEEP_REPEATS = 3
const SHORT_MS = 0.05

# Points per axis. 1D never threads, so its ladder only measures the row engine's overhead.
const LADDER = Dict(
    1 => (1_000, 10_000, 100_000, 1_000_000),
    2 => (32, 64, 128, 192, 256, 384, 512, 768, 1024),
    3 => (12, 16, 24, 32, 48, 64, 80, 100)
)
const SMOKE_LADDER = Dict(1 => (50, 100), 2 => (8, 12), 3 => (5, 6))

const ARMS = ("serial_csc", "serial_csr", "serialrows_csc", "serialrows_csr", "polyester_csc",
    "polyester_csr", "threadteams_csc", "threadteams_csr")
const OPS = ("ilu0!", "ldiv!")

# Threaded arm => its serial reference: the row engine under `CpuSerial`, same storage, so
# the ratio holds the threading gain alone.
const THREADING = ("polyester_csc" => "serialrows_csc", "polyester_csr" => "serialrows_csr",
    "threadteams_csc" => "serialrows_csc", "threadteams_csr" => "serialrows_csr")
# Serial arm => serial CSC: the gain from the storage and the level-ordered row layout.
const LAYOUT = ("serial_csr" => "serial_csc", "serialrows_csc" => "serial_csc",
    "serialrows_csr" => "serial_csc")

_log(msg) = (println(msg); flush(stdout); nothing)

# --- Matrices ------------------------------------------------------------- #

_unit_cube(::Val{1}) = interval(0.0, 1.0)
_unit_cube(::Val{D}) where {D} = reduce(×, ntuple(_ -> interval(0.0, 1.0), Val(D)))

_grid(::Val{1}, Ωd, n) = mesh(Ωd, n, false)
_grid(::Val{D}, Ωd, n) where {D} = mesh(Ωd, ntuple(_ -> n, Val(D)), ntuple(_ -> false, Val(D)))

_poisson(u, v) = inner₊(∇ₕ(u), ∇ₕ(v))

# The Dirichlet Laplace matrix on a non-uniform mesh, as CSC and as one-based CSR.
function _matrices(D::Int, n::Int)
    Iᴰ = _unit_cube(Val(D))
    Ωd = domain(Iᴰ, :dir => boundary_symbols(Iᴰ))
    Random.seed!(SEED)
    Wₕ = gridspace(_grid(Val(D), Ωd, n))
    A = assemble(form(Wₕ, Wₕ, _poisson); dirichlet = ZERO_BC)
    Acsr = sparsecsr(findnz(A)..., size(A)...)
    SparseArrays.nnz(Acsr) == SparseArrays.nnz(A) ||
        error("CSR copy has $(SparseArrays.nnz(Acsr)) entries, CSC has $(SparseArrays.nnz(A))")
    return A, Acsr
end

_policy(name) = startswith(name, "polyester") ? CpuPolyester() : CpuThreadTeams()

function _build(arm::String, A, Acsr)
    arm == "serial_csc" && return ilu_preconditioner(A)
    arm == "serial_csr" && return ilu_preconditioner(Acsr)
    src = endswith(arm, "_csc") ? A : Acsr
    startswith(arm, "serialrows") && return Bramble._ilu0_rows(src, CpuSerial())
    return ilu_preconditioner(src; policy = _policy(arm))
end

_source(arm, A, Acsr) = endswith(arm, "_csc") ? A : Acsr

# --- Equality before timing ----------------------------------------------- #

# One size's matrices and serial CSC references. `A2` has `A`'s pattern and other values, so
# a refactor that leaves the old factors in place fails the check.
struct Case{M, C}
    A::M
    Acsr::C
    A2::M
    Acsr2::C
    x::Vector{Float64}
    Pref::ILU0Preconditioner{Float64}
    yref::Vector{Float64}
    Pref2::ILU0Preconditioner{Float64}
    yref2::Vector{Float64}
end

function Case(D::Int, n::Int)
    A, Acsr = _matrices(D, n)
    A2 = copy(A)
    nonzeros(A2) .*= 1 .+ 0.25 .* rand(Xoshiro(SEED + 1), SparseArrays.nnz(A2))
    Acsr2 = sparsecsr(findnz(A2)..., size(A2)...)
    x = rand(Xoshiro(SEED), size(A, 1))
    Pref, Pref2 = ilu_preconditioner(A), ilu_preconditioner(A2)
    yref, yref2 = ldiv!(similar(x), Pref, x), ldiv!(similar(x), Pref2, x)
    _same_factors(Pref, Pref2) && error("the perturbed values give the same factors")
    return Case(A, Acsr, A2, Acsr2, x, Pref, yref, Pref2, yref2)
end

function _same_factors(P, Pref)
    F, R = Bramble._ilu_matrix(P), Bramble._ilu_matrix(Pref)
    return SparseArrays.getcolptr(F) == SparseArrays.getcolptr(R) && rowvals(F) == rowvals(R) &&
           nonzeros(F) == nonzeros(R)
end

function _check_ref(label, P, Pref, x, yref)
    _same_factors(P, Pref) || error("MISMATCH: $label factors differ from serial CSC")
    y = similar(x)
    ldiv!(y, P, x)
    y == yref || error("MISMATCH: $label ldiv! differs from serial CSC")
    return nothing
end

# Throws unless `P` (an arm on CSC when `csc`, else on CSR) refactored from the perturbed
# values matches serial CSC on them, and refactored back matches it on the original ones.
function _assert_equal(label, P, c::Case, csc::Bool)
    ilu0!(P, csc ? c.A2 : c.Acsr2)
    _check_ref("$label (perturbed values)", P, c.Pref2, c.x, c.yref2)
    ilu0!(P, csc ? c.A : c.Acsr)
    _check_ref(label, P, c.Pref, c.x, c.yref)
    return nothing
end

# --- Timing --------------------------------------------------------------- #

function _min_ms(f::F, smoke::Bool) where {F}
    f()
    t1 = @elapsed f()
    best = t1
    smoke && return best * 1000
    for _ in 1:clamp(ceil(Int, 0.2 / max(t1, 1e-7)), 5, 1000)
        best = min(best, @elapsed f())
    end
    return best * 1000
end

function _time_op(op, P, src, y, x, smoke)
    op == "ilu0!" ? _min_ms(() -> ilu0!(P, src), smoke) :
    _min_ms(() -> ldiv!(y, P, x), smoke)
end

# --- Level widths --------------------------------------------------------- #

# Shares of rows in threaded and in mid-width levels at the running thread count.
function _level_shares(ptr, grain)
    full = grain * Threads.nthreads()
    n = ptr[end] - 1
    threaded = mid = 0
    for l in 1:(length(ptr) - 1)
        w = ptr[l + 1] - ptr[l]
        w >= full && (threaded += w)
        full ÷ 2 <= w < full && (mid += w)
    end
    return (levels = length(ptr) - 1, threaded = threaded / n, mid = mid / n)
end

_pct(x) = @sprintf("%.1f%%", 100x)

# --- Ladder --------------------------------------------------------------- #

function _ladder_size(D, n, smoke)
    _log("START ladder D=$D n=$n")
    t0 = time()
    c = Case(D, n)
    A, Acsr, x = c.A, c.Acsr, c.x
    dofs = size(A, 1)
    Ps = Dict(arm => _build(arm, A, Acsr) for arm in ARMS)
    for arm in ARMS
        _assert_equal("$arm D=$D n=$n", Ps[arm], c, endswith(arm, "_csc"))
    end
    Pt = Ps["polyester_csc"]
    nthreaded = Bramble._ilu_threaded_levels(Pt)
    fwd, bwd = _level_shares(Pt.lptr, Pt.grain), _level_shares(Pt.uptr, Pt.grain)
    _log("LEVELS | $(D)D | n=$n | fwd=$(fwd.levels) threaded=$(_pct(fwd.threaded)) " *
         "mid=$(_pct(fwd.mid)) | bwd=$(bwd.levels) threaded=$(_pct(bwd.threaded)) mid=$(_pct(bwd.mid))")
    rows = Dict{String, Any}[]
    for op in OPS
        y = similar(x)
        ms = Dict(arm => _time_op(op, Ps[arm], _source(arm, A, Acsr), y, x, smoke) for arm in ARMS)
        short = min(ms["serial_csc"], ms["serialrows_csc"], ms["serialrows_csr"]) < SHORT_MS
        _log("ROW | $op | $(D)D | n=$n | dofs=$dofs | " *
             join(("$arm=$(@sprintf("%.4f", ms[arm]))" for arm in ARMS), " ") *
             (short ? " | short" : "") * (nthreaded == 0 ? " | no threaded level" : ""))
        row = Dict{String, Any}("op" => op, "dim" => D, "n" => n, "dofs" => dofs, "short" => short,
            "threaded_levels" => nthreaded,
            "fwd_levels" => fwd.levels, "fwd_threaded" => fwd.threaded, "fwd_mid" => fwd.mid,
            "bwd_levels" => bwd.levels, "bwd_threaded" => bwd.threaded, "bwd_mid" => bwd.mid)
        for arm in ARMS
            row["$(arm)_ms"] = ms[arm]
        end
        push!(rows, row)
    end
    _log(@sprintf("DONE ladder D=%d n=%d (%.1f s)", D, n, time() - t0))
    return rows
end

# Smallest dofs whose ratio is below 1 with the next size below 1 as well; the last size
# counts on its own. An excluded size has ratio NaN, which never wins.
function _crossover(dofs, ratios)
    for i in eachindex(ratios)
        ratios[i] < 1 && (i == lastindex(ratios) || ratios[i + 1] < 1) && return dofs[i]
    end
    return nothing
end

# Threading crossovers leave out short sizes and sizes where no level threads; layout
# crossovers leave out short sizes only.
function _crossovers(rows)
    out = Dict{String, Any}[]
    for (kind, pairs) in (("threading", THREADING), ("layout", LAYOUT)), op in OPS, D in 1:3
        rs = sort(filter(r -> r["op"] == op && r["dim"] == D, rows); by = r -> r["dofs"])
        isempty(rs) && continue
        dofs = [r["dofs"] for r in rs]
        skip(r) = r["short"] || (kind == "threading" && r["threaded_levels"] == 0)
        rec = Dict{String, Any}("kind" => kind, "op" => op, "dim" => D,
            "sizes_used" => count(!skip, rs))
        parts = String[]
        for (arm, ref) in pairs
            c = _crossover(dofs, [skip(r) ? NaN : r["$(arm)_ms"] / r["$(ref)_ms"] for r in rs])
            c === nothing || (rec[arm] = c)
            push!(parts, "$arm=$(c === nothing ? "none" : c)")
        end
        _log("CROSSOVER | $kind | $op | $(D)D | " * join(parts, " ") *
             " | sizes used $(rec["sizes_used"]) of $(length(rs))")
        push!(out, rec)
    end
    return out
end

# --- Grain sweep ---------------------------------------------------------- #

function _sweep_size(D, n, smoke)
    _log("START sweep D=$D n=$n")
    t0 = time()
    c = Case(D, n)
    A, x = c.A, c.x
    dofs = size(A, 1)
    rows = Dict{String, Any}[]
    reps = smoke ? 1 : SWEEP_REPEATS
    for pname in ("polyester", "threadteams")
        Ps = Dict(g => Bramble._ilu0_rows(A, _policy(pname); grain = g) for g in GRAINS)
        for g in GRAINS
            _assert_equal("$pname grain=$g D=$D n=$n", Ps[g], c, true)
        end
        for op in OPS
            y = similar(x)
            ms = Dict(g => [_time_op(op, Ps[g], A, y, x, smoke) for _ in 1:reps] for g in GRAINS)
            med = Dict(g => sort(ms[g])[(reps + 1) ÷ 2] for g in GRAINS)
            best = argmin(g -> med[g], GRAINS)
            def = Bramble._ILU_GRAIN
            spread = (maximum(ms[def]) - minimum(ms[def])) / med[def]
            lead = (med[def] - med[best]) / med[def]
            _log("GRAIN | $op | $(D)D | $pname | n=$n | best=$best | lead=$(_pct(lead)) | " *
                 "spread=$(_pct(spread))" * (reps > 1 && lead > spread ? " | beyond spread" : ""))
            row = Dict{String, Any}("op" => op, "dim" => D, "policy" => pname, "n" => n,
                "dofs" => dofs, "best" => best, "lead" => lead, "spread" => spread)
            for g in GRAINS
                row["grain$(g)_ms"] = med[g]
                row["grain$(g)_spread_ms"] = maximum(ms[g]) - minimum(ms[g])
            end
            push!(rows, row)
        end
    end
    _log(@sprintf("DONE sweep D=%d n=%d (%.1f s)", D, n, time() - t0))
    return rows
end

# --- Driver --------------------------------------------------------------- #

function _header(smoke)
    _log("ILU(0) threading crossover (gpena/Bramble.jl#1462)" * (smoke ? ", smoke: not a measurement" : ""))
    _log("Julia $(VERSION), $(Threads.nthreads()) threads, $(Sys.cpu_info()[1].model), " *
         "-O$(Base.JLOptions().opt_level), default grain $(Bramble._ILU_GRAIN)")
    Base.JLOptions().opt_level < 2 && !smoke &&
        _log("WARNING: optimisation below -O2; these timings are not evidence")
    return nothing
end

function _run(; ladder::Bool, sweep::Bool, smoke::Bool, save = nothing)
    Threads.nthreads() >= 2 || error("ilu_threading.jl needs julia --threads=2 or more")
    set_zero_subnormals(true)
    _header(smoke)
    sizes = smoke ? SMOKE_LADDER : LADDER
    tables = Dict{String, Any}()
    if ladder
        rows = Dict{String, Any}[]
        for D in 1:3, n in sizes[D]

            append!(rows, _ladder_size(D, n, smoke))
            GC.gc()
        end
        tables["ladder"] = rows
        tables["crossover"] = _crossovers(rows)
    end
    if sweep
        rows = Dict{String, Any}[]
        for D in 2:3, n in sizes[D]

            append!(rows, _sweep_size(D, n, smoke))
            GC.gc()
        end
        tables["grain_sweep"] = rows
    end
    if save !== nothing
        save_results(save, "ilu_threading.jl", tables; smoke = smoke)
        _log("Results written to $save")
    end
    _log("OK-ILU-THREADING")
    return tables
end

"""
    smoke()

Equality checks and one tiny timing per arm on the smoke ladder, both parts, plus the
equality checks at grain 8, from CSC and from CSR, on a 2D mesh where a level threads at
two threads.
"""
function smoke()
    c = Case(2, 40)
    for pname in ("polyester", "threadteams"), csc in (true, false)

        P = Bramble._ilu0_rows(csc ? c.A : c.Acsr, _policy(pname); grain = 8)
        Bramble._ilu_threaded_levels(P) > 0 || error("smoke: no level threads at grain 8 under $pname")
        _assert_equal("$pname grain=8 csc=$csc smoke", P, c, csc)
    end
    return _run(; ladder = true, sweep = true, smoke = true)
end

function main(args = ARGS)
    i = findfirst(==("--save"), args)
    save = i === nothing ? nothing : i < length(args) ? args[i + 1] : error("--save needs a path")
    j = findfirst(==("--only"), args)
    only = j === nothing ? "both" : j < length(args) ? args[j + 1] : error("--only needs ladder or sweep")
    only in ("both", "ladder", "sweep") || error("--only takes ladder or sweep, got $only")
    _run(; ladder = only != "sweep", sweep = only != "ladder", smoke = false, save = save)
    return nothing
end

end # module

if abspath(PROGRAM_FILE) == @__FILE__
    ILUThreading.main()
end
