#===========================================================================#
# Host Kronecker `mul!` per line-kernel shape, one Bramble tree against another
# (gpena/Bramble.jl#1061, S4.3 of the v4.4.0 part 3 plan).
#
#     .claude/scripts/julia_slot.sh 4 julia --startup-file=no --threads=4 \
#         benchmark/kronecker_lines_ab.jl --arm tip=<tree> --arm merged=<tree> \
#         [--launches 6] [--samples 30] [--policies CpuSerial,CpuThreaded,...] \
#         [--dims 2,3] [--forms adv_x,adv_dpx,...] [--out FILE]
#
# The host product (`_kron_fused!`, src/assembly/kronecker_kernels.jl) runs one grid line at a time
# and applies each term's axis-1 factor with a line kernel. Which kernel a term reaches is
# read off its factor types: the axis-1 factor (diagonal, tridiagonal sweep, five-band pass
# or CSC row gather) and how many axes `e >= 2` have a sparse factor (none, one, several).
# The forms below reach every shape on a seeded non-uniform `Float32` mesh, 2D 3000² and 3D
# 200³ (the sizes the figures in kronecker.jl came from); each row prints the shapes of its
# terms. Until #871, `adv_x`, `adv_dpx`, `penta_x` and `adv_diff` gathered their axis-1 rows,
# and the band pass now runs them. Pick a subset with `--forms`.
#
# The parent is plain Julia (Base, TOML and Printf only). Each launch runs one child per
# arm, arms alternating launch by launch; a child is `julia --project=<tree>/test` at the
# parent's thread count and `-O`, so each arm loads its own Bramble with Polyester and
# ThreadTeams. A child builds the mesh, the forms and the operators once per policy, calls
# `mul!(y, K, x)` twice to warm it, records the bytes of a third call, then times
# `--samples` calls one by one: its row is their minimum and median. A child also writes a
# CRC-32c of `mul!(y, K, x)` and of `mul!(y, K, x, 0.5f0, -2.0f0)` on a fixed `x` and `y`.
#
# Report, per row: the median over launches of each launch's median (`med`), the minimum
# over launches of each launch's minimum (`min`), and the spread, the lowest and highest of
# an arm's per-launch medians. `ratio` is an arm's `med` over the first arm's. A row is
# inside when its `med` lies within the first arm's spread (#949), faster below it and
# slower above it; the verdict NEUTRAL needs every row inside and FASTER every row faster.
# One launch gives no spread: the verdict is then NONE.
#
# Checks, which fail the run (exit 1) whatever the timings: the CRC of every row equal
# across arms and across policies of one arm (each line writes only its own slice of `y`,
# so every policy is bitwise the serial loop), and 0 B on the warm call under the policies
# in `ZERO_BYTES`. Timing figures need -O2 or above; a run below that, with `--samples` under
# 10, or with `BRAMBLE_TIMING_NOISY=1` (julia_slot.sh sets it), is labelled NOT A TIMING RUN
# or NOISY in the output. The results file (`--out`, default a temporary file) is TOML:
# `[meta]`, one `[[arm]]` per arm, one `[[launch]]` per child row.
#===========================================================================#

using TOML
using Printf

const POLICIES = ("CpuSerial", "CpuThreaded", "CpuPolyester", "CpuThreadTeams")
# Policies whose warm host Kronecker `mul!` allocates nothing (`CpuThreaded` spawns tasks).
const ZERO_BYTES = ("CpuSerial", "CpuPolyester", "CpuThreadTeams")
const SIZES = Dict(2 => (3000, 3000), 3 => (200, 200, 200))

# --- Child ------------------------------------------------------------------- #

const CHILD_SOURCE = raw"""
using Bramble
using Bramble: CpuSerial, CpuThreaded, CpuPolyester, CpuThreadTeams, D₋ₓ, D₋ᵧ, D₋₂, D₊ₓ, Mₓ
using LinearAlgebra: Diagonal, mul!
using SparseArrays: SparseMatrixCSC
using Random: Xoshiro, randn
using Polyester: Polyester
using ThreadTeams: ThreadTeams
using CRC32c: crc32c

const DIMS = parse.(Int, split(ARGS[1], ","))
const POLICY_NAMES = split(ARGS[2], ",")
const SAMPLES = parse(Int, ARGS[3])
const ONLY = ARGS[4] == "all" ? nothing : split(ARGS[4], ",")
const SIZES = Dict(2 => (3000, 3000), 3 => (200, 200, 200))

# name => (form, dimensions it runs in). The comment is the shape each term reaches.
const FORMS = (
    "mass" => ((u, v) -> innerₕ(u, v), (2, 3)),                   # diag, no neighbour
    "stiff_x" => ((u, v) -> inner₊(D₋ₓ(u), D₋ₓ(v)), (2, 3)),      # tridiagonal, none
    "adv_x" => ((u, v) -> innerₕ(D₋ₓ(u), v), (2, 3)),             # band (gather before #871)
    "adv_dpx" => ((u, v) -> innerₕ(D₋ₓ(u), D₊ₓ(v)), (2, 3)),      # band (gather before #871)
    "penta_x" => ((u, v) -> innerₕ(D₋ₓ(Mₓ(u)), D₋ₓ(Mₓ(v))), (2, 3)), # band (gather before)
    "adv_diff" => ((u, v) -> inner₊(∇ₕ(u), ∇ₕ(v)) + innerₕ(D₋ₓ(u), v), (2, 3)), # two lines
    "stiff_y" => ((u, v) -> inner₊(D₋ᵧ(u), D₋ᵧ(v)), (2, 3)),      # diag, one
    "mixed_xy" => ((u, v) -> innerₕ(D₋ₓ(u), D₋ᵧ(v)), (2, 3)),     # CSC, one
    "mixed_yz" => ((u, v) -> innerₕ(D₋ᵧ(u), D₋₂(v)), (3,)),       # diag, two
    "poisson" => ((u, v) -> innerₕ(u, v) + inner₊(∇ₕ(u), ∇ₕ(v)), (2, 3))
)

policy(name) = getfield(Bramble, Symbol(name))()

_line_name(::Nothing, F1) = F1 isa Diagonal ? "diag" : "?"
# A tree before #871 has no `band` field: its empty bands meant the gather.
function _line_name(L::Bramble._KronTridiag, _)
    isempty(L.dg) || return "tridiag"
    hasproperty(L, :band) && !isempty(L.band[3]) && return "band"
    return "gather"
end
_line_name(::SparseMatrixCSC, _) = "csc"
function shape(K)
    parts = map(K.terms) do t
        nb = count(r -> !(r isa Diagonal), Base.tail(t.rows))
        string(_line_name(t.line, t.rows[1]), "/", nb)
    end
    return join(parts, "+")
end

function nonuniform_mesh(D, be)
    n = SIZES[D]
    Ω = domain(reduce(×, ntuple(_ -> interval(0.0f0, 1.0f0), D)))
    Bramble._seed_mesh1d_rng!(1061)
    try
        return mesh(Ω, n, ntuple(_ -> false, D); backend = be)
    finally
        Bramble._unseed_mesh1d_rng!()
    end
end

bytes(y, K, x) = @allocated mul!(y, K, x)
crc(y) = crc32c(reinterpret(UInt8, y))

function time_row(y, K, x)
    t = Vector{Float64}(undef, SAMPLES)
    for s in 1:SAMPLES
        t0 = time_ns()
        mul!(y, K, x)
        t[s] = (time_ns() - t0) / 1.0e6
    end
    sort!(t)
    return t[1], t[(SAMPLES + 1) ÷ 2]
end

function run_row(D, fname, f, pname, W)
    K = kronecker_operator(form(W, W, f))
    N = size(K, 1)
    x = randn(Xoshiro(1), Float32, N)
    y0 = randn(Xoshiro(2), Float32, N)
    y = similar(x)
    mul!(y, K, x)
    mul!(y, K, x)
    b = bytes(y, K, x)
    c3 = crc(mul!(fill!(y, NaN32), K, x))
    c5 = crc(mul!(copyto!(y, y0), K, x, 0.5f0, -2.0f0))
    tmin, tmed = SAMPLES > 0 ? time_row(y, K, x) : (NaN, NaN)
    println("ROW\t", D, "\t", fname, "\t", pname, "\t", shape(K), "\t", b, "\t", tmin, "\t",
        tmed, "\t", c3, "\t", c5)
    flush(stdout)
    return nothing
end

for D in DIMS, pname in POLICY_NAMES
    be = backend(; vector_type = Vector{Float32}, matrix_type = SparseMatrixCSC{Float32, Int},
        policy = policy(pname))
    W = gridspace(nonuniform_mesh(D, be))
    for (fname, (f, dims)) in FORMS
        D in dims && (ONLY === nothing || fname in ONLY) && run_row(D, fname, f, pname, W)
    end
    GC.gc()
end
"""

# --- Parent ------------------------------------------------------------------ #

function fail(msg)
    println(stderr, "kronecker_lines_ab: ", msg)
    exit(2)
end

function parse_args(args)
    o = Dict{String, Any}("arms" => Pair{String, String}[], "launches" => 6, "samples" => 30,
        "policies" => collect(POLICIES), "dims" => [2, 3], "forms" => "all", "out" => "")
    i = 1
    while i <= length(args)
        a = args[i]
        i < length(args) || fail("$a needs a value")
        v = args[i + 1]
        if a == "--arm"
            name, tree = split(v, "="; limit = 2)
            push!(o["arms"], String(name) => abspath(expanduser(tree)))
        elseif a in ("--launches", "--samples")
            o[a[3:end]] = parse(Int, v)
        elseif a == "--policies"
            o["policies"] = String.(split(v, ","))
        elseif a == "--dims"
            o["dims"] = parse.(Int, split(v, ","))
        elseif a == "--forms"
            o["forms"] = v
        elseif a == "--out"
            o["out"] = abspath(expanduser(v))
        else
            fail("unknown argument $a")
        end
        i += 2
    end
    length(o["arms"]) >= 1 || fail("give at least one --arm name=tree")
    all(p -> p in POLICIES, o["policies"]) || fail("policies are $(join(POLICIES, ", "))")
    all(d -> haskey(SIZES, d), o["dims"]) || fail("dims are 2 and 3")
    for (_, tree) in o["arms"]
        isfile(joinpath(tree, "test", "Project.toml")) || fail("$tree has no test/Project.toml")
    end
    return o
end

git(tree, args...) = readchomp(Cmd(`git -C $tree $args`; ignorestatus = true))

function run_child(tree, script, o)
    cmd = `$(Base.julia_cmd()[1]) --startup-file=no --project=$(joinpath(tree, "test"))
           --threads=$(Threads.nthreads()) -O$(Base.JLOptions().opt_level) $script
           $(join(o["dims"], ",")) $(join(o["policies"], ",")) $(o["samples"]) $(o["forms"])`
    out = IOBuffer()
    p = run(pipeline(Cmd(cmd; ignorestatus = true); stdout = out, stderr = stderr))
    text = String(take!(out))
    p.exitcode == 0 || fail("child on $tree exited $(p.exitcode):\n$text")
    rows = Dict{String, Any}[]
    for line in eachline(IOBuffer(text))
        startswith(line, "ROW\t") || continue
        f = split(line, "\t")
        push!(rows,
            Dict("dim" => parse(Int, f[2]), "form" => f[3], "policy" => f[4],
                "shape" => f[5], "bytes" => parse(Int, f[6]), "min_ms" => parse(Float64, f[7]),
                "med_ms" => parse(Float64, f[8]), "crc3" => parse(UInt32, f[9]),
                "crc5" => parse(UInt32, f[10])))
    end
    isempty(rows) && fail("child on $tree printed no rows:\n$text")
    return rows
end

median_of(v) = (s = sort(v); n = length(s); isodd(n) ? s[(n + 1) ÷ 2] : (s[n ÷ 2] + s[n ÷ 2 + 1]) / 2)

function main(args)
    o = parse_args(args)
    timing = Base.JLOptions().opt_level >= 2 && o["samples"] >= 10
    noisy = get(ENV, "BRAMBLE_TIMING_NOISY", "unset")
    script = tempname() * ".jl"
    write(script, CHILD_SOURCE)
    launches = Dict{String, Any}[]
    for l in 1:o["launches"], (k, (name, tree)) in enumerate(o["arms"])
        # Alternate which arm goes first, so neither always runs on a fresher machine.
        name, tree = o["arms"][isodd(l) ? k : length(o["arms"]) + 1 - k]
        println(stderr, "launch $l/$(o["launches"]) arm $name: start")
        rows = run_child(tree, script, o)
        foreach(r -> (r["arm"] = name; r["launch"] = l; push!(launches, r)), rows)
        println(stderr, "launch $l/$(o["launches"]) arm $name: done, $(length(rows)) rows")
    end

    arms = first.(o["arms"])
    keys_ = unique((r["dim"], r["form"], r["policy"]) for r in launches)
    pick(a, key) = filter(r -> r["arm"] == a && (r["dim"], r["form"], r["policy"]) == key, launches)
    problems = String[]
    table = Dict{String, Any}[]
    all_inside = o["launches"] > 1
    all_faster = o["launches"] > 1
    for key in keys_
        D, fname, pname = key
        base = pick(arms[1], key)
        bmeds = [r["med_ms"] for r in base]
        bmed = median_of(bmeds)
        lo, hi = extrema(bmeds)
        for a in arms
            rs = pick(a, key)
            meds = [r["med_ms"] for r in rs]
            med = median_of(meds)
            ratio = med / bmed
            inside = lo <= med <= hi
            a == arms[1] || (all_inside &= inside; all_faster &= med < lo)
            push!(table,
                Dict("dim" => D, "form" => fname, "policy" => pname, "arm" => a,
                    "shape" => rs[1]["shape"], "bytes" => maximum(r["bytes"] for r in rs),
                    "min_ms" => minimum(r["min_ms"] for r in rs), "med_ms" => med,
                    "lo_ms" => minimum(meds), "hi_ms" => maximum(meds), "ratio" => ratio,
                    "inside" => inside, "where" => inside ? "" : med < lo ? " faster" : " slower"))
            for r in rs
                pname in ZERO_BYTES && r["bytes"] != 0 &&
                    push!(problems, "$a launch $(r["launch"]) $D D $fname $pname: $(r["bytes"]) B")
                for c in ("crc3", "crc5")
                    r[c] == base[1][c] ||
                        push!(problems, "$a launch $(r["launch"]) $D D $fname $pname: $c differs from $(arms[1])")
                end
            end
        end
    end
    # Every policy bitwise the serial loop, within each arm.
    for r in launches, c in ("crc3", "crc5")

        s = filter(
            q -> q["arm"] == r["arm"] && q["launch"] == r["launch"] && q["dim"] == r["dim"] &&
                 q["form"] == r["form"], launches)
        all(q -> q[c] == s[1][c], s) ||
            push!(problems, "$(r["arm"]) $(r["dim"]) D $(r["form"]): $c differs across policies")
    end
    unique!(problems)

    label = !timing ? "NOT A TIMING RUN (-O$(Base.JLOptions().opt_level), $(o["samples"]) samples)" :
            noisy == "1" ? "NOISY" : "timing"
    println("\n# kronecker_lines_ab: $label, $(o["launches"]) launches, $(o["samples"]) samples, ",
        Threads.nthreads(), " threads, load $(join(round.(Sys.loadavg(); digits = 2), " "))")
    for (name, tree) in o["arms"]
        println("#   $name = $tree @ $(git(tree, "rev-parse", "--short", "HEAD"))",
            isempty(git(tree, "status", "--porcelain", "--", "src", "ext")) ? "" : " (dirty)")
    end
    println("\n| dim | form | shape | policy | arm | min ms | med ms | spread ms | ratio | B |")
    println("|---|---|---|---|---|---:|---:|---|---:|---:|")
    for r in table
        @printf("| %dD | %s | %s | %s | %s | %.3f | %.3f | %.3f..%.3f | %.3f%s | %d |\n",
            r["dim"], r["form"], r["shape"], r["policy"], r["arm"], r["min_ms"], r["med_ms"],
            r["lo_ms"], r["hi_ms"], r["ratio"], r["where"], r["bytes"])
    end
    verdict = length(arms) < 2 || o["launches"] < 2 ? "NONE" :
              all_inside ? "NEUTRAL" :
              all_faster ? "FASTER" : "NOT NEUTRAL"
    println("\nverdict: $verdict ($label)")
    if isempty(problems)
        println("checks: bitwise across arms and policies, 0 B under $(join(ZERO_BYTES, ", ")): ok")
    else
        println("checks FAILED:")
        foreach(p -> println("  ", p), problems)
    end

    out = isempty(o["out"]) ? tempname() * ".toml" : o["out"]
    open(out, "w") do io
        TOML.print(io,
            Dict(
                "meta" => Dict("label" => label, "verdict" => verdict, "launches" => o["launches"],
                    "samples" => o["samples"], "forms" => o["forms"], "threads" => Threads.nthreads(),
                    "opt_level" => Base.JLOptions().opt_level, "julia" => string(VERSION),
                    "BRAMBLE_TIMING_NOISY" => noisy, "loadavg" => collect(Sys.loadavg()),
                    "script_sha" => git(@__DIR__, "hash-object", @__FILE__)),
                "arm" => [Dict("name" => n, "tree" => t, "commit" => git(t, "rev-parse", "HEAD"))
                 for (n, t) in o["arms"]],
                "row" => table, "launch" => [Dict(k => (v isa UInt32 ? Int(v) : v) for (k, v) in r)
                                             for r in launches]))
    end
    println("results: $out")
    return isempty(problems) ? 0 : 1
end

exit(main(ARGS))
