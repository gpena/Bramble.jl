#===========================================================================#
# First-call cost of each CpuThreadTeams path, with CpuPolyester beside it (gpena/Bramble.jl#1444).
#
# Plain Julia, Base and stdlib only, launched with no `--project` of its own, as
# benchmark/polyester_first_call.jl is: it orchestrates child `julia` processes against the
# `test` environment, which has ThreadTeams and Polyester.
#
#     julia --startup-file=no benchmark/threadteams_first_call.jl [--runs N] [--threads N]
#                                                                 [--project <dir>]
#
# `--project` names the environment the children run in (default `<tree>/test`), `--threads`
# their thread count (default 2: a team policy needs two). Each (policy, dimension, path)
# runs in its own fresh child, so one path's compilation never pays for another's. The child
# builds the policy's backend on a 1D (9 points), 2D (9x8) or 3D (7x6x5) non-uniform mesh
# (interior points jittered with a fixed seed), does `using Bramble` and then the policy's
# package, sets the path up, and times its first call. The parent reports the median and the
# spread of `--runs` (default 3) children per row (bramble-verification §2).
#
# Paths: `Rh` and `avg` (`Rₕ!`, `avgₕ!` with a user function), `diff` (`D₋ₓ!`), `mean`
# (`Mₓ!`), `innerh` (`innerₕ`), `inner_masked` (`inner₊` with a marker mask), `broadcast`,
# `assemble` (bilinear), `assemble_linear`, `matrix_free` and `kronecker` (`mul!` with each
# operator; the Kronecker product starts at 2D), `rhs` (a `semidiscretize_rhs` call) and
# `ghosts` (`update_ghosts!`, from 2D: the ghost space of the workload is 2D).
#
# Output lines:
#   BRAMBLE path=<directory of the src/Bramble.jl the children loaded>
#   FIRSTCALL policy=<name> dim=<d> path=<name> ms=<median> min=<ms> max=<ms>
#   CACHE policy=<name> bytes=<size of the extension image the children loaded>
#
# Run it alone on a quiet machine.
#===========================================================================#

const POLICIES = ["ThreadTeams", "Polyester"]
const DIMS = [1, 2, 3]
const PATHS = ["Rh", "avg", "diff", "mean", "innerh", "inner_masked", "broadcast", "assemble",
    "assemble_linear", "matrix_free", "kronecker", "rhs", "ghosts"]
const ROOT = dirname(@__DIR__)

# Kronecker products and ghost spaces are not built in 1D.
skipped(dim, path) = dim == 1 && path in ("kronecker", "ghosts")

# --- child ------------------------------------------------------------------ #

function child(policy::AbstractString, dim::Int, path::AbstractString)
    @eval using Bramble
    policy == "ThreadTeams" ? (@eval using ThreadTeams) : (@eval using Polyester)
    @eval using LinearAlgebra, Random, Libdl
    extname = policy == "ThreadTeams" ? :BrambleThreadTeamsExt : :BramblePolyesterExt
    call = Base.invokelatest(setup, policy, dim, path)
    ms = 1000 * @elapsed Base.invokelatest(call)
    println("CHILD bramble=", Base.invokelatest(() -> pathof(Main.Bramble)))
    println("CHILD cache_bytes=", Base.invokelatest(loaded_cache_bytes, extname))
    println("CHILD ms=", ms)
    return nothing
end

# The size of the extension image this process loaded: the `.ji` it came from, with the
# library suffix in place of `.ji`. No depot scan, which reports the newest image any tree
# built.
function loaded_cache_bytes(extname)
    ext = Base.get_extension(Main.Bramble, extname)
    ext === nothing && error("$extname is not loaded")
    ji = Base.pkgorigins[Base.PkgId(ext)].cachepath
    ji === nothing && error("$extname was not loaded from a cache file")
    lib = string(first(splitext(ji)), ".", Main.Libdl.dlext)
    return isfile(lib) ? filesize(lib) : 0
end

function setup(policy, dim, path)
    P = policy == "ThreadTeams" ? Bramble.CpuThreadTeams() : Bramble.CpuPolyester()
    sizes = dim == 1 ? (9,) : dim == 2 ? (9, 8) : (7, 6, 5)
    X = dim == 1 ? interval(0.0, 1.0) :
        box(ntuple(_ -> 0.0, dim), ntuple(_ -> 1.0, dim))
    Ω = mesh(domain(X), sizes, map(_ -> false, sizes); backend = backend(policy = P))
    # Jitter the interior points (fixed seed, endpoints kept, sorted): a non-uniform grid.
    rng = Main.Random.Xoshiro(4321)
    function pts(n)
        x = collect(range(0.0, 1.0; length = n)) .+ 0.3 / (n - 1) .* (2 .* rand(rng, n) .- 1)
        x[1], x[end] = 0.0, 1.0
        return sort!(x)
    end
    # A 1D mesh takes the vector, a box a tuple of them.
    Bramble.change_points!(Ω, dim == 1 ? pts(sizes[1]) : map(pts, sizes))
    W = gridspace(Ω)
    return Base.invokelatest(setup_path, Val(Symbol(path)), Ω, W)
end

g(x) = sum(x) + x[1]^2
poisson(W) = form(W, W, (u, v) -> innerₕ(u, v) + inner₊(∇ₕ(u), ∇ₕ(v)))

# One method per path behind `invokelatest`, so compiling `child` infers no other path.
setup_path(::Val{:Rh}, Ω, W) = (u = element(W); () -> Rₕ!(u, g))
setup_path(::Val{:avg}, Ω, W) = (u = element(W); () -> avgₕ!(u, g))
function setup_path(::Val{:diff}, Ω, W)
    u, w = element(W, 1.0), element(W, 2.0)
    return () -> Bramble.D₋ₓ!(w, u)
end
function setup_path(::Val{:mean}, Ω, W)
    u, w = element(W, 1.0), element(W, 2.0)
    return () -> Bramble.Mₓ!(w, u)
end
function setup_path(::Val{:innerh}, Ω, W)
    u, w = element(W, 1.0), element(W, 2.0)
    return () -> innerₕ(u, w)
end
function setup_path(::Val{:inner_masked}, Ω, W)
    u, w = element(W, 1.0), element(W, 2.0)
    return () -> inner₊(u, w, Val(()); markers = (:boundary,))
end
function setup_path(::Val{:broadcast}, Ω, W)
    u, w = element(W, 1.0), element(W, 2.0)
    return () -> (w .= 2.0 .* u .+ w)
end
function setup_path(::Val{:assemble}, Ω, W)
    a = poisson(W)
    A = Bramble.allocate_system_matrix(a)
    return () -> assemble!(A, a)
end
function setup_path(::Val{:assemble_linear}, Ω, W)
    u = element(W, 1.0)
    l = form(W, v -> innerₕ(u, v))
    b = zeros(ndofs(W))
    return () -> assemble!(b, l)
end
function setup_path(::Val{:matrix_free}, Ω, W)
    a, x = poisson(W), ones(ndofs(W))
    y = similar(x)
    return () -> LinearAlgebra.mul!(y, matrix_free_operator(a), x)
end
function setup_path(::Val{:kronecker}, Ω, W)
    a, x = poisson(W), ones(ndofs(W))
    y = similar(x)
    return () -> LinearAlgebra.mul!(y, kronecker_operator(a), x)
end
function setup_path(::Val{:rhs}, Ω, W)
    u, a = element(W, 1.0), poisson(W)
    l = form(W, v -> innerₕ(u, v))
    x = ones(ndofs(W))
    y = similar(x)
    return () -> Bramble.semidiscretize_rhs(semidiscretize(a, l))(y, x, nothing, 0.0)
end
function setup_path(::Val{:ghosts}, Ω, W)
    G = gridspace(Ω; ghosts = (:xmin, :xmax))
    gd = (x, t) -> sin(t) + x[1] * cos(t)
    C = Bramble.constrained(G, U -> (:xmin => Bramble.∂ₙ(U) => gd, :xmax => U + 0.5 * Bramble.∂ₙ(U) => gd))
    gv = Bramble.GhostVector(C, zeros(ndofs(C)))
    return () -> Bramble.update_ghosts!(gv, C, 0.4)
end

# --- orchestrator ----------------------------------------------------------- #

median(v) = (s = sort(v); n = length(s); isodd(n) ? s[(n + 1) ÷ 2] : (s[n ÷ 2] + s[n ÷ 2 + 1]) / 2)

function run_child(policy, dim, path, project, threads)
    cmd = `$(Base.julia_cmd()) --project=$project --threads=$threads --startup-file=no $(@__FILE__) --child $policy $dim $path`
    out = read(pipeline(cmd; stderr = stderr), String)
    m = match(r"^CHILD ms=([\d.eE+-]+)"m, out)
    c = match(r"^CHILD cache_bytes=(\d+)"m, out)
    b = match(r"^CHILD bramble=(.+)$"m, out)
    (m === nothing || c === nothing || b === nothing) && error("child $policy $dim $path printed no result:\n$out")
    return (ms = parse(Float64, m[1]), cache = parse(Int, c[1]), bramble = String(b[1]))
end

function main(args)
    option(name, default) = (i = findfirst(==(name), args); i === nothing ? default : args[i + 1])
    runs = parse(Int, option("--runs", "3"))
    threads = parse(Int, option("--threads", "2"))
    project = abspath(option("--project", joinpath(ROOT, "test")))
    # Warm-up children: build any missing pkgimage so no timed child pays for precompilation.
    warm = run_child("ThreadTeams", 1, "diff", project, threads)
    run_child("Polyester", 1, "diff", project, threads)
    println("BRAMBLE path=", dirname(warm.bramble))
    for policy in POLICIES
        caches = Int[]
        for dim in DIMS, path in PATHS

            skipped(dim, path) && continue
            rs = [run_child(policy, dim, path, project, threads) for _ in 1:runs]
            for r in rs
                r.bramble == warm.bramble ||
                    error("child $policy $dim $path loaded $(r.bramble), the warm-up child $(warm.bramble)")
            end
            append!(caches, (r.cache for r in rs))
            ms = [r.ms for r in rs]
            println("FIRSTCALL policy=", policy, " dim=", dim, " path=", path,
                " ms=", round(median(ms); digits = 1), " min=", round(minimum(ms); digits = 1),
                " max=", round(maximum(ms); digits = 1))
            flush(stdout)
        end
        println("CACHE policy=", policy, " bytes=", round(Int, median(caches)))
    end
end

if "--child" in ARGS
    i = findfirst(==("--child"), ARGS)
    child(ARGS[i + 1], parse(Int, ARGS[i + 2]), ARGS[i + 3])
else
    main(ARGS)
end
