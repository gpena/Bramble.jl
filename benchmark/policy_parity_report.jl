# Note tables and the gap list from the policy-parity result files (#1395).
#
#     julia --project=test benchmark/policy_parity_report.jl [--note PATH] FILE...
#
# Every figure of the note comes from here. `render` prints one section per (machine, os,
# threads, phase) from paths, AD, workload and load files alike; with `--note` the sections
# go into the note between their markers (`update_note!`), without it to standard output.
# A section holds every file of its key, so pass all of a phase's files in one call: a block
# is replaced whole.
#
# Gap rule, per row (`gaps`). With r_k = team_k / min(T_k, P_k) for each run k, T and P being
# CpuThreaded and CpuPolyester:
#   `:time`               median r > 1.10 and minimum r > 1.10
#   `:time_inconclusive`  median r > 1.10 but some r <= 1.10; measure again with more runs
#   `:bytes`              team bytes > min(T, P) bytes + 64 (`BYTES_ALLOWANCE`; ThreadTeams'
#                         `notify` allocates up to that much per call)
#   `:serial_fallback`    the team opened no region, at more than one thread
# At one thread the reference is CpuSerial and the threshold 1.03 (the team-of-one question).
# The ratio is paired inside one run, so it absorbs the drift across runs.
#
# A row is read when it has runs and CpuThreadTeams is "ok" in its `policy_status`, and only
# the "ok" policies are its reference: a wrong gradient is timed, but is no yardstick. A row
# with no `policy_status` (paths, workloads) counts as ok. A partial AD row is therefore
# judged here and still listed under "Not measured" with its error.
#
# Does nothing on `include`: only a run as a script reads the command line.

isdefined(Main, :PolicyParityCommon) ||
    Base.include(Main, joinpath(@__DIR__, "policy_parity_common.jl"))

module PolicyParityReport

using TOML: TOML
using Main.PolicyParityCommon: median

export gaps, render, verdict, compare, update_note!

const POLICIES = ("CpuSerial", "CpuThreaded", "CpuPolyester", "CpuThreadTeams")
const SHORT = ("serial", "threaded", "polyester", "team")
const THRESHOLD = 1.10
const THRESHOLD_ONE = 1.03
const BYTES_ALLOWANCE = 64
const OS_NAMES = Dict("linux" => "Linux", "macos" => "macOS")

# ---------------------------------------------------------------------------------------
# Reading files

# A result file as a dictionary, whichever way the caller names it.
load(path::AbstractString) = TOML.parsefile(path)
load(t::AbstractDict) = t

"""
    kind(t) -> Symbol

`:load`, `:workloads`, `:ad` or `:paths`, from the tables a file carries.
"""
function kind(t::AbstractDict)
    (haskey(t, "load") || haskey(t, "first_call")) && return :load
    haskey(t, "idle") && return :workloads
    rows = get(t, "rows", [])
    any(r -> haskey(r, "mode"), rows) && return :ad
    return :paths
end

_meta(t) = get(t, "meta", Dict{String, Any}())
_threads(t) = Int(get(_meta(t), "threads", 1))
_rows(t) = get(t, "rows", Any[])

function key(t::AbstractDict)
    m = _meta(t)
    return (string(get(m, "machine", "unknown")), string(get(m, "os", "other")), _threads(t),
        string(get(m, "phase", "run")))
end

_osname(os) = get(OS_NAMES, lowercase(string(os)), string(os))
function _marker(k, end_)
    string("<!-- policy_parity: ", k[1], "-", k[2], " ", k[3], "t ", k[4],
        end_ ? " end -->" : " begin -->")
end

# ---------------------------------------------------------------------------------------
# Numbers

function _fmt(x::Real)
    isnan(x) && return "n/a"
    isinteger(x) && abs(x) < 1.0e15 && return string(Int(x))
    ax = abs(x)
    d = ax >= 100 ? 0 : ax >= 10 ? 1 : ax >= 1 ? 2 : 3
    return string(round(x; digits = d))
end
_fmt(x) = string(x)
_ratio(x) = isnan(x) ? "n/a" : string(round(x; digits = 3))

function _size(r)
    s = get(r, "size", nothing)
    s isa AbstractVector && return join(s, "×")
    return s === nothing ? "" : string(s)
end

_runs(r, p) = Float64.(get(get(r, "runs_us", Dict()), p, Float64[]))
_hasruns(r, p) = !isempty(_runs(r, p))
_bytes(r, p) = get(get(r, "bytes", Dict()), p, nothing)
_label(r) = haskey(r, "mode") ? string(r["case"], " [", r["mode"], "]") : string(r["case"])
_isok(r) = string(get(r, "status", "ok")) == "ok" && haskey(r, "runs_us")
_policy_ok(r, p) = get(get(r, "policy_status", Dict()), p, "ok") == "ok"
_usable(r, p) = _hasruns(r, p) && _policy_ok(r, p)

# The reference runs of a row: min(T, P) per run, or CpuSerial at one thread, over the "ok"
# policies only. `nothing` when the team or the reference has no runs.
function _reference(r, threads::Integer)
    _hasruns(r, "CpuThreadTeams") || return nothing
    if threads <= 1
        _usable(r, "CpuSerial") || return nothing
        return _runs(r, "CpuSerial")
    end
    have = [_runs(r, p) for p in ("CpuThreaded", "CpuPolyester") if _usable(r, p)]
    isempty(have) && return nothing
    n = minimum(length, have)
    return [minimum(v[i] for v in have) for i in 1:n]
end

"""
    paired_ratios(row, threads) -> Vector{Float64}

The team over the reference in each run of `row`; empty when the row lacks either.
"""
function paired_ratios(r, threads::Integer)
    ref = _reference(r, threads)
    ref === nothing && return Float64[]
    team = _runs(r, "CpuThreadTeams")
    n = min(length(ref), length(team))
    return [team[i] / ref[i] for i in 1:n]
end

function _reference_bytes(r, threads::Integer)
    names = threads <= 1 ? ("CpuSerial",) : ("CpuThreaded", "CpuPolyester")
    v = [_bytes(r, p) for p in names if _bytes(r, p) !== nothing && _policy_ok(r, p)]
    return isempty(v) ? nothing : minimum(v)
end

# ---------------------------------------------------------------------------------------
# The gap list

"""
    gaps(t) -> Vector{NamedTuple}

The rows of result file `t` (a path or a parsed dictionary) where the team lags the
reference, as `(; case, size, mode, kind, detail)`. See the file header for the rule.
"""
function gaps(x)
    t = load(x)
    n = _threads(t)
    limit = n <= 1 ? THRESHOLD_ONE : THRESHOLD
    out = NamedTuple[]
    for r in _rows(t)
        haskey(r, "runs_us") && _policy_ok(r, "CpuThreadTeams") || continue
        mk(kind, detail) = (; case = string(r["case"]), size = _size(r),
            mode = string(get(r, "mode", "")), kind, detail)
        rs = paired_ratios(r, n)
        if !isempty(rs)
            med, lo = median(rs), minimum(rs)
            if med > limit
                detail = string("median ", _ratio(med), ", minimum ", _ratio(lo))
                push!(out, mk(lo > limit ? :time : :time_inconclusive, detail))
            end
        end
        tb, rb = _bytes(r, "CpuThreadTeams"), _reference_bytes(r, n)
        if tb !== nothing && rb !== nothing && tb > rb + BYTES_ALLOWANCE
            push!(out, mk(:bytes, string(tb, " B against ", rb, " B")))
        end
        if n > 1 && get(r, "team_regions", nothing) == 0
            push!(out, mk(:serial_fallback, "no team region"))
        end
    end
    return out
end

function _kind_text(k::Symbol, n::Integer)
    ref = n <= 1 ? "CpuSerial" : "the best of CpuThreaded and CpuPolyester"
    k == :time && return "slower than $ref in every run"
    k == :time_inconclusive && return "slower than $ref in the median but not in every run: measure again"
    k == :bytes && return "allocates more than $BYTES_ALLOWANCE B above $ref"
    return "opened no team region at more than one thread: it runs serially"
end

# ---------------------------------------------------------------------------------------
# Tables

function _table(io, header, rows)
    println(io, "| ", join(header, " | "), " |")
    println(io, "|", join(("---" for _ in header), "|"), "|")
    for r in rows
        println(io, "| ", join(r, " | "), " |")
    end
    return println(io)
end

function _median_us(r, p)
    v = _runs(r, p)
    return isempty(v) ? NaN : median(v)
end

function _gap_section(io, t)
    g = gaps(t)
    println(io, "**Gaps**")
    println(io)
    if isempty(g)
        println(io, "None: the team is within the threshold on every row.")
        return println(io)
    end
    _table(io, ["case", "size", "kind", "detail"],
        [[isempty(x.mode) ? x.case : string(x.case, " [", x.mode, "]"), x.size, x.kind, x.detail] for x in g])
    for k in (:time, :time_inconclusive, :bytes, :serial_fallback)
        any(x -> x.kind == k, g) && println(io, "- `:", k, "`: ", _kind_text(k, _threads(t)))
    end
    return println(io)
end

# Time, bytes and regions tables for rows of the paths schema (paths, workloads, AD).
function _row_tables(io, t)
    n = _threads(t)
    rows = [r for r in _rows(t) if _isok(r)]
    refname = n <= 1 ? "team/serial" : "team/min(T,P)"
    ad = any(r -> haskey(r, "mode"), rows)
    head = ad ? ["case", "mode"] : ["case"]
    lead(r) = ad ? [string(r["case"]), string(get(r, "mode", ""))] : [string(r["case"])]
    println(io, "**Time**, median of the runs in µs; ", refname, " is the median of the paired ratios.")
    println(io)
    _table(io, vcat(head, ["size"], collect(POLICIES), [refname]),
        [vcat(lead(r), [_size(r)], [_fmt(_median_us(r, p)) for p in POLICIES],
             [_ratio(median(paired_ratios(r, n)))]) for r in rows])
    withbytes = [r for r in rows if haskey(r, "bytes")]
    if !isempty(withbytes)
        println(io, "**Bytes**, per warm call.")
        println(io)
        _table(io, vcat(head, ["size"], collect(POLICIES)),
            [vcat(lead(r), [_size(r)], [_fmt(something(_bytes(r, p), NaN)) for p in POLICIES])
             for r in withbytes])
    end
    if n > 1
        withregions = [r for r in rows if haskey(r, "team_regions")]
        if !isempty(withregions)
            println(io, "**Regions**, team regions one call opens.")
            println(io)
            _table(io, vcat(head, ["size", "regions"]),
                [vcat(lead(r), [_size(r), string(r["team_regions"])]) for r in withregions])
        end
    end
    _gap_section(io, t)
    if n <= 1
        println(io, "**Team of one**, CpuThreadTeams over CpuSerial.")
        println(io)
        _table(io, vcat(head, ["size", "team/serial", "team bytes"]),
            [vcat(lead(r), [_size(r), _ratio(median(paired_ratios(r, 1))),
                 _fmt(something(_bytes(r, "CpuThreadTeams"), NaN))])
             for r in rows
             if _hasruns(r, "CpuSerial") && _hasruns(r, "CpuThreadTeams")])
    end
    skipped = [r for r in _rows(t) if !_isok(r)]
    if !isempty(skipped)
        println(io, "**Not measured**")
        println(io)
        _table(io, vcat(head, ["status", "reason"]),
            [vcat(lead(r), [string(get(r, "status", "")),
                 _firstline(get(r, "error", get(r, "message", get(r, "reason", ""))))]) for r in skipped])
    end
    return nothing
end

_firstline(s) = first(split(string(s), '\n'; limit = 2))

function _omitted(io, t)
    om = get(t, "omitted", nothing)
    (om isa AbstractDict && !isempty(om)) || return nothing
    println(io, "**Omitted rows**")
    println(io)
    _table(io, ["case", "reason"], [[k, _firstline(om[k])] for k in sort!(collect(keys(om)))])
    return nothing
end

function _idle(io, t)
    idle = get(t, "idle", nothing)
    (idle isa AbstractDict && !isempty(idle)) || return nothing
    println(io, "**Idle cost**, CPU time per second asleep and the first call after it.")
    println(io)
    _table(io, ["policy", "cpu ms per s idle", "wake-up µs"],
        [[p, _fmt(get(idle[p], "cpu_ms_per_s_idle", NaN)), _fmt(get(idle[p], "wake_us", NaN))]
         for p in POLICIES if haskey(idle, p)])
    return nothing
end

function _load(io, t)
    ld = get(t, "load", nothing)
    if ld isa AbstractDict && !isempty(ld)
        println(io, "**Load cost**")
        println(io)
        _table(io, ["package", "load s", "invalidations", "image bytes"],
            [[k, _fmt(get(ld[k], "load_s", NaN)), _fmt(get(ld[k], "invalidations", NaN)),
                 _fmt(get(ld[k], "image_bytes", NaN))] for k in sort!(collect(keys(ld)))])
    end
    fc = get(t, "first_call", nothing)
    if fc isa AbstractDict && !isempty(fc)
        println(io, "**First call**, seconds in a fresh process.")
        println(io)
        names = [p for p in POLICIES if haskey(fc, p)]
        append!(names, sort!([k for k in keys(fc) if !(k in POLICIES)]))
        _table(io, ["policy", "first call s"], [[p, _fmt(get(fc[p], "s", NaN))] for p in names])
    end
    sk = get(t, "skipped", nothing)
    if sk isa AbstractDict && !isempty(sk)
        println(io, "**Skipped**")
        println(io)
        _table(io, ["what", "reason"], [[k, string(sk[k])] for k in sort!(collect(keys(sk)))])
    end
    return nothing
end

function _body(io, t)
    k = kind(t)
    k == :load && return _load(io, t)
    isempty(_rows(t)) || _row_tables(io, t)
    k == :workloads && _idle(io, t)
    return _omitted(io, t)
end

function _heading(io, k, t)
    machine, os, n, phase = k
    m = _meta(t)
    println(io, "## ", machine, " (", _osname(os), ", ", get(m, "arch", "?"), "), ", n,
        n == 1 ? " thread" : " threads", ", ", phase)
    println(io)
    bits = String[]
    for (f, label) in (("cpu", ""), ("julia", "Julia "), ("commit", "commit "), ("date", ""),
        ("governor", "governor "))
        haskey(m, f) && !isempty(string(m[f])) && push!(bits, string(label, m[f]))
    end
    haskey(m, "load1_start") && push!(bits, string("load ", _fmt(m["load1_start"]), " to ",
        _fmt(get(m, "load1_end", NaN))))
    isempty(bits) || (println(io, join(bits, "; "), "."); println(io))
    return nothing
end

# One section per key, in the order the keys first appear.
function _groups(items)
    ts = [load(x) for x in items]
    keys_ = unique(key.(ts))
    return [(k, [t for t in ts if key(t) == k]) for k in keys_]
end

function _section(k, ts)
    io = IOBuffer()
    _heading(io, k, ts[1])
    for t in ts
        _body(io, t)
    end
    return String(take!(io))
end

"""
    render(files...) -> String

The Markdown sections of `files`, paths or parsed dictionaries of any schema, one per
(machine, os, threads, phase): time, bytes and regions tables, the gap list, the idle and
load tables where the file has them, and at one thread the team-of-one table.
"""
render(items...) = join((_section(k, ts) for (k, ts) in _groups(items)), "\n")

# ---------------------------------------------------------------------------------------
# The note

"""
    update_note!(note, files...) -> note

Put the sections of `files` into the Markdown file `note`, each between its
`<!-- policy_parity: <machine>-<os> <n>t <phase> begin -->` and `... end -->` markers.
A block is replaced whole and the rest of the note is left alone; a block with no markers
yet is appended.
"""
function update_note!(note::AbstractString, items...)
    s = isfile(note) ? read(note, String) : ""
    for (k, ts) in _groups(items)
        b, e = _marker(k, false), _marker(k, true)
        block = string(b, "\n", _section(k, ts), e)
        i = findfirst(b, s)
        j = i === nothing ? nothing : findnext(e, s, last(i) + 1)
        if i !== nothing && j !== nothing
            s = string(s[1:(first(i) - 1)], block, s[(last(j) + 1):end])
        else
            s = string(s, isempty(s) || endswith(s, "\n\n") ? "" : endswith(s, "\n") ? "\n" : "\n\n",
                block, "\n")
        end
    end
    write(note, s)
    return note
end

# ---------------------------------------------------------------------------------------
# Winners

_isworkload(t, r) = kind(t) == :workloads || (kind(t) == :ad && occursin("workload", string(r["case"])))
_isplain(t, r) = kind(t) == :paths

function _winner(r)
    med = [(_median_us(r, p), p) for p in POLICIES if _hasruns(r, p)]
    length(med) < 2 && return nothing
    sort!(med)
    return (; winner = med[1][2], margin = med[2][1] / med[1][1])
end

"""
    verdict(files...) -> String

The winner tables. The first counts, per machine, threads, dimension and size, the paths each
policy wins on its median time. The second names the winner of each workload and its margin
over the runner-up.
"""
function verdict(items...)
    ts = [load(x) for x in items]
    counts = Dict{Tuple, Vector{Int}}()
    order = Tuple[]
    works = Vector{Vector{String}}()
    for t in ts
        m = _meta(t)
        mach = string(get(m, "machine", "?"), " (", _osname(get(m, "os", "?")), ")")
        n = _threads(t)
        for r in _rows(t)
            _isok(r) || continue
            w = _winner(r)
            w === nothing && continue
            if _isworkload(t, r)
                push!(works,
                    [mach, string(n), string(r["case"]), string(get(r, "dim", "")),
                        _size(r), SHORT[findfirst(==(w.winner), POLICIES)], _ratio(w.margin)])
            elseif _isplain(t, r)
                k = (mach, n, string(get(r, "dim", "")), _size(r))
                haskey(counts, k) || (counts[k] = zeros(Int, 4); push!(order, k))
                counts[k][findfirst(==(w.winner), POLICIES)] += 1
            end
        end
    end
    io = IOBuffer()
    println(io, "**Winner by size, dimension and threads**, paths won on the median time.")
    println(io)
    sort!(order; by = k -> (k[1], k[2], k[3], k[4]))
    _table(io, ["machine", "threads", "dim", "size", "paths", SHORT...],
        [[k[1], string(k[2]), k[3], k[4], string(sum(counts[k])), string.(counts[k])...] for k in order])
    println(io, "**Winner by workload**, margin is the runner-up's time over the winner's.")
    println(io)
    sort!(works)
    _table(io, ["machine", "threads", "workload", "dim", "size", "winner", "margin"], works)
    return String(take!(io))
end

# ---------------------------------------------------------------------------------------
# Machine against machine

"""
    compare(a, b) -> String

The rows of two result files side by side, for example sauron against the imac: the paired
ratio of the team in each, and the gap kinds each shows.
"""
function compare(a, b)
    ta, tb = load(a), load(b)
    ra = Dict(_rowkey(r) => r for r in _rows(ta) if _isok(r))
    rb = Dict(_rowkey(r) => r for r in _rows(tb) if _isok(r))
    ga = _gapkinds(ta)
    gb = _gapkinds(tb)
    name(t) = string(get(_meta(t), "machine", "?"), " ", _threads(t), "t")
    ks = sort!(collect(union(keys(ra), keys(rb))))
    cell(rs, t, k) = haskey(rs, k) ? _ratio(median(paired_ratios(rs[k], _threads(t)))) : "absent"
    gapcell(g, k) = join(get(g, k, String[]), ", ")
    io = IOBuffer()
    println(io, "**", name(ta), " against ", name(tb), "**, team over its reference.")
    println(io)
    _table(io, ["case", "size", name(ta), name(tb), string(name(ta), " gaps"), string(name(tb), " gaps")],
        [[k[1], k[2], cell(ra, ta, k), cell(rb, tb, k), gapcell(ga, k), gapcell(gb, k)] for k in ks])
    return String(take!(io))
end

_rowkey(r) = (_label(r), _size(r))

function _gapkinds(t)
    out = Dict{Tuple{String, String}, Vector{String}}()
    for g in gaps(t)
        k = (isempty(g.mode) ? g.case : string(g.case, " [", g.mode, "]"), g.size)
        push!(get!(out, k, String[]), string(g.kind))
    end
    return out
end

# ---------------------------------------------------------------------------------------
# Script

function main(args)
    note = nothing
    files = String[]
    i = 1
    while i <= length(args)
        if args[i] == "--note"
            note = args[i + 1]
            i += 2
        else
            push!(files, args[i])
            i += 1
        end
    end
    isempty(files) && error("usage: policy_parity_report.jl [--note PATH] FILE...")
    note === nothing ? print(render(files...)) : update_note!(note, files...)
    return nothing
end

end # module

if abspath(PROGRAM_FILE) == @__FILE__
    PolicyParityReport.main(ARGS)
end
