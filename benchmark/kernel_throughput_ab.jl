#===========================================================================#
# Kernel-throughput rows, one Bramble tree against another (plan v4-5-0-kernel-throughput,
# S1.1; the rows are the plan's "A/B rows" table).
#
#     BRAMBLE_JULIA_TIMING=1 .claude/scripts/julia_slot.sh 4 julia --startup-file=no --threads=2 \
#         benchmark/kernel_throughput_ab.jl --arm base=<tree> --arm branch=<tree> \
#         [--rows a,b,...] [--launches 5] [--samples 30] [--smoke] [--out FILE]
#
# The parent is plain Julia (Base, stdlib and TOML only, no `--project` of its own). Each
# launch runs one child per arm, `julia --project=<tree>/test --threads=<parent's> -O<parent's>`
# on this same file with `--child`, so each arm loads its own Bramble; the arm order
# alternates launch by launch, so neither arm always runs first. One child builds every row
# once (setup outside the timed call), calls the timed closure twice to warm it, records the
# bytes of a third call and a CRC-32c of the row's output, then times `--samples` calls one by
# one; its row is their minimum and median. A row uses only API that exists on both trees.
#
# The parent refuses to run below `-O2`, because at -O1 the SIMD loops do not vectorise and
# the arms are not comparable. `--smoke` is the exception. It times nothing worth keeping and
# only checks the plumbing on the probes' small sizes.
#
# Per row and non-first arm the report gives the arm's per-launch medians (lowest and
# highest, the spread), their median `med`, and `verdict` (Timing protocol step 4 of the
# plan). It is `faster` when every launch median of the arm is below the first arm's lowest,
# `slower` when every one is above its highest, `neutral` when all lie inside the first arm's
# spread, and `none` otherwise. `reopen` marks a row whose `med` is over 3% above the first
# arm's and outside its spread (step 6). A row whose output CRC differs between arms, or
# between launches of one arm fails the run. The results file is still written, then the
# exit code is 1 (step 5).
#
# `register_row!(name, setup)` adds a row. `setup(smoke)` builds it and returns the timed
# closure and a closure returning the output to CRC (an array, a sparse matrix, a number or
# a tuple of them). benchmark/kernel_merges_rows.jl, when it exists, is included into
# `KernelThroughputAB` after the rows below and registers the `m_*` rows (S1.2) with the
# names this file defines: `register_row!`, `gm(n; backend)`, `xin(n)`, `mf_setup(form)`,
# `assemble_setup(form)`, `masked_mesh(n; policy)`, and everything `using Bramble,
# LinearAlgebra, SparseArrays, Random` and `using Bramble: D₋ₓ, D₊ₓ, Mₓ, restrict_to,
# CpuThreaded` bring in. Bramble is loaded on the first `row_names()` or `run_row`, never by
# the parent. The results file (`--out`, default a temporary file) is TOML with `[meta]`, one
# `[[arm]]` per arm, one `[[row]]` per arm and row, one `[[launch]]` per child row.
#===========================================================================#

module KernelThroughputAB

using TOML
using Printf
using LinearAlgebra
using SparseArrays
using Random
using CRC32c: crc32c

const SAMPLES = 30
const SMOKE_SAMPLES = 5
const MERGES_ROWS = joinpath(@__DIR__, "kernel_merges_rows.jl")

# --- Rows -------------------------------------------------------------------- #

const ROWS = Pair{String, Any}[]
const ROWS_LOADED = Ref(false)
const TESTUTILS = Ref{Any}(nothing)

function register_row!(name::AbstractString, setup)
    any(p -> first(p) == name, ROWS) && throw(ArgumentError("row $name is registered twice"))
    push!(ROWS, String(name) => setup)
    return nothing
end

# The test helpers' graded mesh (`n` points per axis, axis `d` graded to t^(1 + d/4)), the
# probes' `gm`.
gm(n; backend = Bramble.backend()) = Base.invokelatest(TESTUTILS[]._graded_mesh, n; backend = backend)
xin(n) = collect(range(-1.0, 1.0; length = n)) .^ 3

# The mesh of S4.2's masked dots: markers `:boundary` and `:half` (`x[1] <= 0.5`), periodic in
# every axis, graded as `gm`; `policy = nothing` is the default backend.
function masked_mesh(n; policy = nothing)
    D = length(n)
    S = reduce(×, ntuple(_ -> interval(0.0, 1.0), D))
    b = policy === nothing ? Bramble.backend() : Bramble.backend(policy = policy)
    dom = domain(S, :boundary => boundary_symbols(S), :half => x -> x[1] <= 0.5)
    Ω = mesh(dom, n, ntuple(_ -> true, D); backend = b)
    Bramble.change_points!(Ω, Bramble.markers(dom), ntuple(d -> range(0.0, 1.0; length = n[d]) .^ (1 + 0.25d), D))
    return Ω
end

# The timed closure and the output closure of `mul!` of a form's matrix-free operator.
function mf_setup(a)
    op = Bramble.matrix_free_operator(a)
    x = xin(size(op, 2))
    y = zeros(size(op, 1))
    return () -> mul!(y, op, x), () -> y
end

# The same of `assemble!` into a stored matrix or vector.
function assemble_setup(a)
    A = assemble(a)
    return () -> assemble!(A, a), () -> A
end

pick(smoke, small, full) = smoke ? small : full

function define_rows!()
    for n in (250, 500, 1000)
        register_row!("inner_gamma_$n", smoke -> begin
            W = gridspace(gm(pick(smoke, (37, 29), (n, n))))
            u = Rₕ(W, x -> 1 + sum(abs2, x))
            w = Rₕ(W, x -> sin(3 * x[1]) + x[end])
            f = () -> inner_Γ(u, w, :boundary)
            return f, f
        end)
    end

    register_row!("normal_mf", smoke -> begin
        W = gridspace(gm(pick(smoke, (17, 13), (257, 257))))
        return mf_setup(form(W, W, (u, v) -> inner_Γ(dot((u, u), η), v; markers = :boundary)))
    end)
    register_row!("facet_mf", smoke -> begin
        W = gridspace(gm(pick(smoke, (17, 13), (257, 257))))
        return mf_setup(form(W, W, (u, v) -> inner_Γ(jumpₙ(u), v; markers = :boundary)))
    end)

    register_row!("interp_mf", smoke -> begin
        Wc = gridspace(gm(pick(smoke, (9, 7), (129, 129))))
        Wf = gridspace(gm(pick(smoke, (17, 13), (257, 257))))
        return mf_setup(form(Wc, Wf, (u, v) -> innerₕ(πₕ(u), v) + innerₕ(u, πₕ(v))))
    end)
    for (name, nc, nf, src) in (
        ("interp_values_2d", ((9, 7), (257, 257)), ((17, 13), (513, 513)), x -> exp(x[1]) * cos(2 * x[2])),
        ("interp_values_3d", ((5, 4, 6), (33, 33, 33)), ((9, 7, 8), (65, 65, 65)),
        x -> exp(x[1]) * cos(2 * x[2]) + x[3]))
        register_row!(name, smoke -> begin
            Wc = gridspace(gm(pick(smoke, nc[1], nc[2])))
            Wf = gridspace(gm(pick(smoke, nf[1], nf[2])))
            s = Rₕ(Wc, src)
            dst = element(Wf)
            return () -> πₕ!(dst, s), () -> parent(dst)
        end)
    end

    shifted(smoke) = begin
        W = gridspace(gm(pick(smoke, (13, 11), (257, 257))))
        return W, Rₕ(W, x -> 1 + x[1] + 2 * x[2]^2)
    end
    register_row!("shifted_assemble", smoke -> begin
        W, a = shifted(smoke)
        return assemble_setup(form(W, W, (u, v) -> innerₕ(D₋ₓ(a * D₊ₓ(u)), v)))
    end)
    register_row!("shifted_mf", smoke -> begin
        W, a = shifted(smoke)
        return mf_setup(form(W, W, (u, v) -> innerₕ(D₋ₓ(a * D₊ₓ(u)), v)))
    end)
    register_row!("restricted_shift_assemble",
        smoke -> begin
            W, _ = shifted(smoke)
            return assemble_setup(form(W, W, (u, v) -> innerₕ(Mₓ(D₋ₓ(restrict_to(:interior, u))), v)))
        end)

    for K in (1, 10, 100)
        register_row!("dirac_k$K", smoke -> begin
            W = gridspace(gm(pick(smoke, (129, 129), (257, 257))))
            rng = Xoshiro(993)
            pts = [Tuple(0.05 .+ 0.9 .* rand(rng, 2)) for _ in 1:K]
            return assemble_setup(form(W, v -> innerₕ(dirac(pts, 1.0), v)))
        end)
    end

    register_row!("elasticity_3d",
        smoke -> begin
            W = gridspace(gm(pick(smoke, (7, 6, 5), (30, 30, 30))))
            V = W × W × W
            return assemble_setup(form(V, V,
                (u, v) -> 2.0 * inner₊(εₕ(u), εₕ(v)) + 2.0 * inner₊(divₘₕ(u), divₘₕ(v))))
        end)
    register_row!("vector_laplacian_3d", smoke -> begin
        W = gridspace(gm(pick(smoke, (7, 6, 5), (30, 30, 30))))
        V = W × W × W
        return assemble_setup(form(V, V, (u, v) -> inner₊(∇ₕ(u), ∇ₕ(v))))
    end)

    masked(name, D, markers, policy) = register_row!(
        name, smoke -> begin
            n = D == 2 ? pick(smoke, (37, 29), (1025, 1025)) : pick(smoke, (9, 8, 7), (101, 101, 101))
            W = gridspace(masked_mesh(n; policy = policy))
            u = Rₕ(W, x -> 1 + sum(abs2, x))
            v = Rₕ(W, x -> sin(3 * x[1]) + x[end])
            f = () -> innerₕ(u, v; markers = markers)
            return f, f
        end)
    for D in (2, 3), (mname, markers) in (("half", (:half,)), ("boundary", (:boundary,)))

        masked("masked_dot_$(mname)_$(D)d", D, markers, nothing)
    end
    masked("masked_dot_half_2d_threaded", 2, (:half,), CpuThreaded())
    masked("masked_dot_boundary_3d_threaded", 3, (:boundary,), CpuThreaded())
    return nothing
end

# Loads Bramble and the rows once. `Core.eval` and `invokelatest` because the parent never
# has Bramble in its environment, so the rows' names do not exist when this file is parsed.
function ensure_rows!()
    ROWS_LOADED[] && return nothing
    Core.eval(@__MODULE__, :(using Bramble, LinearAlgebra, SparseArrays, Random))
    Core.eval(@__MODULE__, :(using Bramble: D₋ₓ, D₊ₓ, Mₓ, restrict_to, CpuThreaded))
    isdefined(Main, :TestUtils) ||
        Base.include(Main, joinpath(Base.invokelatest(pkgdir, Core.eval(@__MODULE__, :Bramble)), "test", "TestUtils.jl"))
    TESTUTILS[] = Base.invokelatest(getfield, Main, :TestUtils)
    Base.invokelatest(define_rows!)
    isfile(MERGES_ROWS) && Base.invokelatest(Base.include, @__MODULE__, MERGES_ROWS)
    ROWS_LOADED[] = true
    return nothing
end

function row_names()
    ensure_rows!()
    return String[first(p) for p in ROWS]
end

# --- One row ----------------------------------------------------------------- #

crc_of(x::Number, c::UInt32 = UInt32(0)) = crc32c(collect(reinterpret(UInt8, [x])), c)
crc_of(x::AbstractArray, c::UInt32 = UInt32(0)) = crc32c(collect(reinterpret(UInt8, vec(collect(x)))), c)
function crc_of(x::SparseMatrixCSC, c::UInt32 = UInt32(0))
    return crc_of(nonzeros(x), crc_of(rowvals(x), crc_of(x.colptr, c)))
end
crc_of(x::Tuple, c::UInt32 = UInt32(0)) = foldl((acc, y) -> crc_of(y, acc), x; init = c)

median_of(v) = (s = sort(v); n = length(s); isodd(n) ? s[(n + 1) ÷ 2] : (s[n ÷ 2] + s[n ÷ 2 + 1]) / 2)

bytes_of(f::F) where {F} = @allocated f()

function time_row(f::F, out::G, samples::Integer) where {F, G}
    f()
    f()
    bytes = bytes_of(f)
    crc = crc_of(out())
    GC.gc()
    t = Vector{Float64}(undef, samples)
    for s in 1:samples
        t0 = time_ns()
        f()
        t[s] = (time_ns() - t0) / 1.0e9
    end
    return (; min = minimum(t), med = median_of(t), bytes = bytes, crc = crc)
end

function run_row_now(name::String, smoke::Bool, samples::Int)
    i = findfirst(p -> first(p) == name, ROWS)
    i === nothing && throw(ArgumentError("unknown row $name"))
    f, out = last(ROWS[i])(smoke)
    return time_row(f, out, samples)
end

# `(; min, med, bytes, crc)`: seconds, bytes of a warm call and the CRC-32c of the output.
function run_row(name::AbstractString; smoke::Bool = false, samples::Integer = smoke ? SMOKE_SAMPLES : SAMPLES)
    ensure_rows!()
    return Base.invokelatest(run_row_now, String(name), smoke, Int(samples))
end

# --- Verdict and bit check --------------------------------------------------- #

# `base_meds` and `arm_meds` are per-launch medians. `none` also when either is empty.
function verdict(base_meds, arm_meds)
    (isempty(base_meds) || isempty(arm_meds)) && return :none
    lo, hi = extrema(base_meds)
    all(<(lo), arm_meds) && return :faster
    all(>(hi), arm_meds) && return :slower
    all(m -> lo <= m <= hi, arm_meds) && return :neutral
    return :none
end

struct CrcMismatch <: Exception
    msg::String
end
Base.showerror(io::IO, e::CrcMismatch) = print(io, "CrcMismatch: ", e.msg)

# `crcs` maps an arm to a map of row to CRC. Throws `CrcMismatch` when an arm lacks a row or
# two arms disagree on one.
function check_crcs(crcs::AbstractDict)
    arms = sort!(collect(keys(crcs)); by = string)
    rows = sort!(collect(union((keys(crcs[a]) for a in arms)...)); by = string)
    bad = String[]
    for r in rows
        got = [get(crcs[a], r, nothing) for a in arms]
        length(unique(got)) == 1 && continue
        push!(bad, "$r: " *
                   join(("$a=" * (c === nothing ? "missing" : @sprintf("0x%08x", c)) for (a, c) in zip(arms, got)), " "))
    end
    isempty(bad) || throw(CrcMismatch(join(bad, "; ")))
    return nothing
end

# --- Child ------------------------------------------------------------------- #

function child_main(o)
    wanted = isempty(o["rows"]) ? row_names() : o["rows"]
    unknown = setdiff(wanted, row_names())
    isempty(unknown) || throw(ArgumentError("unknown rows: $(join(unknown, ", "))"))
    samples = o["samples"] === nothing ? (o["smoke"] ? SMOKE_SAMPLES : SAMPLES) : o["samples"]
    for (i, name) in enumerate(wanted)
        println(stderr, "  row $i/$(length(wanted)) $name: start")
        r = run_row(name; smoke = o["smoke"], samples = samples)
        println("ROW\t", name, "\t", r.bytes, "\t", r.min, "\t", r.med, "\t", r.crc)
        flush(stdout)
    end
    return 0
end

# --- Parent ------------------------------------------------------------------ #

function fail(msg)
    println(stderr, "kernel_throughput_ab: ", msg)
    exit(2)
end

function parse_args(args)
    o = Dict{String, Any}("arms" => Pair{String, String}[], "launches" => 5, "samples" => nothing,
        "rows" => String[], "out" => "", "smoke" => false, "child" => false)
    i = 1
    while i <= length(args)
        a = args[i]
        if a in ("--smoke", "--child")
            o[a[3:end]] = true
            i += 1
            continue
        end
        i < length(args) || fail("$a needs a value")
        v = args[i + 1]
        if a == "--arm"
            occursin('=', v) || fail("--arm takes name=tree")
            name, tree = split(v, "="; limit = 2)
            push!(o["arms"], String(name) => abspath(expanduser(tree)))
        elseif a in ("--launches", "--samples")
            o[a[3:end]] = parse(Int, v)
        elseif a == "--rows"
            o["rows"] = String.(split(v, ","))
        elseif a == "--out"
            o["out"] = abspath(expanduser(v))
        else
            fail("unknown argument $a")
        end
        i += 2
    end
    return o
end

git(tree, args...) = readchomp(Cmd(`git -C $tree $args`; ignorestatus = true))

function run_child(tree, o, samples)
    args = String[]
    isempty(o["rows"]) || push!(args, "--rows", join(o["rows"], ","))
    o["smoke"] && push!(args, "--smoke")
    cmd = `$(Base.julia_cmd()) --startup-file=no --project=$(joinpath(tree, "test"))
           --threads=$(Threads.nthreads()) -O$(Base.JLOptions().opt_level) $(@__FILE__) --child
           --samples $samples $args`
    out = IOBuffer()
    p = run(pipeline(Cmd(cmd; ignorestatus = true); stdout = out, stderr = stderr))
    text = String(take!(out))
    p.exitcode == 0 || fail("child on $tree exited $(p.exitcode):\n$text")
    rows = Pair{String, Any}[]
    for line in eachline(IOBuffer(text))
        startswith(line, "ROW\t") || continue
        f = split(line, "\t")
        push!(rows,
            f[2] => (; bytes = parse(Int, f[3]), min = parse(Float64, f[4]), med = parse(Float64, f[5]),
                crc = parse(UInt32, f[6])))
    end
    isempty(rows) && fail("child on $tree printed no rows:\n$text")
    return rows
end

function main(args)
    o = parse_args(args)
    o["child"] && return child_main(o)
    arms = o["arms"]
    isempty(arms) && fail("give at least one --arm name=tree")
    smoke = o["smoke"]
    samples = o["samples"] === nothing ? (smoke ? SMOKE_SAMPLES : SAMPLES) : o["samples"]
    Base.JLOptions().opt_level < 2 && !smoke &&
        fail("-O$(Base.JLOptions().opt_level) is below -O2: the arms are not comparable (use --smoke to check plumbing)")
    for (_, tree) in arms
        isfile(joinpath(tree, "test", "Project.toml")) || fail("$tree has no test/Project.toml")
    end
    launches = o["launches"]
    results = Dict{Tuple{String, Int}, Vector{Pair{String, Any}}}()
    for l in 1:launches, k in eachindex(arms)
        # Alternate which arm goes first, so neither always runs on a fresher machine.
        name, tree = arms[isodd(l) ? k : length(arms) + 1 - k]
        println(stderr, "launch $l/$launches arm $name: start")
        results[(name, l)] = run_child(tree, o, samples)
        println(stderr, "launch $l/$launches arm $name: done, $(length(results[(name, l)])) rows")
    end

    names_ = first.(arms)
    rows = first.(results[(names_[1], 1)])
    get_(a, l, r) = last(results[(a, l)][findfirst(p -> first(p) == r, results[(a, l)])])
    mismatch = nothing
    try
        check_crcs(Dict("$a launch $l" => Dict(r => get_(a, l, r).crc for r in rows) for a in names_, l in 1:launches))
    catch e
        e isa CrcMismatch || rethrow()
        mismatch = e.msg
    end

    table = Dict{String, Any}[]
    for r in rows
        base = [get_(names_[1], l, r).med for l in 1:launches]
        blo, bhi = extrema(base)
        for a in names_
            meds = [get_(a, l, r).med for l in 1:launches]
            med = median_of(meds)
            v = a == names_[1] ? :base : verdict(base, meds)
            ratio = med / median_of(base)
            push!(table,
                Dict("row" => r, "arm" => a, "min" => minimum(get_(a, l, r).min for l in 1:launches),
                    "med" => med, "lo" => minimum(meds), "hi" => maximum(meds), "ratio" => ratio,
                    "verdict" => string(v), "reopen" => a != names_[1] && ratio > 1.03 && med > bhi,
                    "bytes" => maximum(get_(a, l, r).bytes for l in 1:launches),
                    "crc" => Int(get_(a, 1, r).crc)))
        end
    end

    timing = Base.JLOptions().opt_level >= 2 && !smoke && samples >= 10
    noisy = get(ENV, "BRAMBLE_TIMING_NOISY", "unset")
    label = !timing ?
            "NOT A TIMING RUN (-O$(Base.JLOptions().opt_level), $samples samples" *
            (smoke ? ", smoke sizes)" : ")") : noisy == "1" ? "NOISY" : "timing"
    println("# kernel_throughput_ab: $label, $launches launches, $samples samples, ", Threads.nthreads(),
        " threads, load $(join(round.(Sys.loadavg(); digits = 2), " "))")
    for (name, tree) in arms
        println("#   $name = $tree @ $(git(tree, "rev-parse", "--short", "HEAD"))",
            isempty(git(tree, "status", "--porcelain", "--", "src", "ext")) ? "" : " (dirty)")
    end
    println("\n| row | arm | min ms | med ms | spread ms | ratio | verdict | B |")
    println("|---|---|---:|---:|---|---:|---|---:|")
    for r in table
        @printf("| %s | %s | %.4g | %.4g | %.4g..%.4g | %.3f | %s%s | %d |\n", r["row"], r["arm"], 1e3 * r["min"],
            1e3 * r["med"], 1e3 * r["lo"], 1e3 * r["hi"], r["ratio"], r["verdict"], r["reopen"] ? " REOPEN" : "",
            r["bytes"])
    end
    println(mismatch === nothing ? "\nchecks: output bits equal across arms and launches: ok" :
            "\nchecks FAILED, output bits differ: $mismatch")

    out = isempty(o["out"]) ? tempname() * ".toml" : o["out"]
    mkpath(dirname(out))
    open(out, "w") do io
        TOML.print(io,
            Dict(
                "meta" => Dict("label" => label, "launches" => launches, "samples" => samples,
                    "smoke" => smoke, "threads" => Threads.nthreads(), "opt_level" => Base.JLOptions().opt_level,
                    "julia" => string(VERSION), "BRAMBLE_TIMING_NOISY" => noisy,
                    "loadavg" => collect(Sys.loadavg()), "crc_ok" => mismatch === nothing,
                    "script_sha" => git(@__DIR__, "hash-object", @__FILE__)),
                "arm" => [Dict("name" => n, "tree" => t, "commit" => git(t, "rev-parse", "HEAD")) for (n, t) in arms],
                "row" => table,
                "launch" => [Dict("arm" => a, "launch" => l, "row" => r, "min" => get_(a, l, r).min,
                     "med" => get_(a, l, r).med, "bytes" => get_(a, l, r).bytes,
                     "crc" => Int(get_(a, l, r).crc)) for a in names_ for l in 1:launches for r in rows]))
    end
    println("results: $out")
    mismatch === nothing || exit(1)
    return 0
end

end # module

if abspath(PROGRAM_FILE) == @__FILE__
    exit(KernelThroughputAB.main(ARGS))
end
