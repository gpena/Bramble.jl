# The warm bytes of every case of test/zero_allocation_cases.jl, the team's own `TEAM_CASES`
# included, in both compile orders, under CpuThreadTeams and CpuPolyester, one fresh process
# each (#1651).
#
# The full run, from the repository root, N being 2 or 4:
#
#     julia --startup-file=no --project=test --threads=N benchmark/zero_allocation_orders.jl \
#         --machine imac [--dir DIR]
#
# It writes `zero_allocation_orders_<machine>-<os>_<n>t.toml` into DIR (benchmark/results by
# default) once the last case is done, and a line per case to stderr as it goes. A case takes
# four children of a few seconds each, so allow hours. Do NOT wrap the command in
# julia_slot.sh: the parent only waits, and each child takes its own N slots, so other runs
# get the pool between two children. A parent that does hold slots has its children run inside
# them, as many at a time as they cover, and keeps them for the whole run.
#
# One child per case, policy and order. Whichever caller compiles a kernel first fixes its
# specialisation, so in a shared process a kernel that two cases use would be compiled by the
# first of them. A child calls `yield()` once before it builds the case: the first yield builds
# the main thread's work queue (80 B), which is then not counted against the case.
#
# `closure` compiles a closure over the case's arguments first and the plain call second;
# `direct` is the reverse. The closure has to be the generator of #1649's reproducer, which
# takes the least of three readings. For `_mf_colour_mul!`, both `() -> bytes(args...)` and a
# thunk that calls the case's function read 0 B in either order. Only the generator shows the
# bytes that issue reports.
#
# A row is `case`, `dim`, `status` and `bytes.<policy>.<order> = [first caller, second
# caller]`. A child that dies leaves no `bytes` entry, and the row's `status` names it.

isdefined(Main, :PolicyParityCommon) ||
    Base.include(Main, joinpath(@__DIR__, "policy_parity_common.jl"))
isdefined(Main, :ZeroAllocationCases) ||
    Base.include(Main, joinpath(@__DIR__, "..", "test", "zero_allocation_cases.jl"))

module ZeroAllocationOrders

using TOML: TOML
using Main.PolicyParityCommon: default_dir, meta, parse_args, write_toml
using Main.ZeroAllocationCases: CASES, THREADED_CASES, TEAM_CASES

const ROOT = dirname(@__DIR__)
const SCRIPT = "zero_allocation_orders"
const TEAM_POLICIES = ("CpuThreadTeams", "CpuPolyester")
const ORDERS = ("closure", "direct")
const MARK = "ORDER_BYTES"
const ERROR_CHARS = 300

# The child's program. ARGS are the case file, the policy, the order, and the case's index
# and name.
# `args` is not inferable in `main`, so `closure` and `direct` compile in the order called.
const CHILD = raw"""
using Bramble, ThreadTeams, Polyester
Base.include(Main, ARGS[1])
using Main.ZeroAllocationCases: CASES, THREADED_CASES, TEAM_CASES
function bytes(f::F, args...) where {F}
    f(args...)
    f(args...)
    return @allocated f(args...)
end
direct(args::T) where {T} = bytes(args...)
closure(args::T) where {T} = minimum(bytes(args...) for _ in 1:3)
function main(policy, order, k, name)
    yield()
    case = vcat(CASES, THREADED_CASES, TEAM_CASES)[k]
    case.name == name || error("case $k is $(case.name), not $name")
    args = case.setup(getfield(Bramble, policy)())
    a, b = order == "closure" ? (closure(args), direct(args)) : (direct(args), closure(args))
    println("ORDER_BYTES ", a, " ", b)
end
main(Symbol(ARGS[2]), ARGS[3], parse(Int, ARGS[4]), ARGS[5])
"""

# Children at a time: two at most, and one at 4 threads, so that they fit the imac's pool of 4
# slots. julia_slot.sh lets a nested call straight through without counting its siblings, so a
# parent that holds slots starts only as many children as those slots cover.
function _concurrency(threads::Int)
    held = tryparse(Int, get(ENV, "BRAMBLE_SLOTS_HELD", ""))
    return clamp(something(held, 4) ÷ threads, 1, 2)
end

# The line that says why a child died: Julia's or julia_slot.sh's last error, else the last
# line of its standard error.
function _reason(text::AbstractString)
    lines = filter(!isempty, strip.(split(text, '\n')))
    isempty(lines) && return "no output on stderr"
    i = findlast(l -> startswith(l, "ERROR") || startswith(l, "julia_slot:"), lines)
    return first(filter(isprint, lines[something(i, lastindex(lines))]), ERROR_CHARS)
end

# `(bytes, "")` of one child, or `(nothing, why)` when it died or printed no bytes.
function _child(k::Int, name::AbstractString, policy::AbstractString, order::AbstractString)
    threads = Threads.nthreads()
    cases_file = joinpath(ROOT, "test", "zero_allocation_cases.jl")
    julia = `$(Base.julia_cmd()[1]) --startup-file=no --project=$(joinpath(ROOT, "test"))
             --threads=$threads -e $CHILD $cases_file $policy $order $k $name`
    slot = joinpath(ROOT, ".claude", "scripts", "julia_slot.sh")
    cmd = isfile(slot) ? `$slot $threads $julia` : julia
    cmd = addenv(cmd, "BRAMBLE_SLOT_LABEL" => first("orders: $name $policy $order", 60),
        "BRAMBLE_SLOT_MINUTES" => "1")
    out, err = IOBuffer(), IOBuffer()
    proc = Base.run(pipeline(ignorestatus(cmd); stdout = out, stderr = err))
    found = match(Regex("^$MARK (\\d+) (\\d+)\$", "m"), String(take!(out)))
    success(proc) && found !== nothing && return [parse(Int, c) for c in found.captures], ""
    how = proc.termsignal != 0 ? "signal $(proc.termsignal)" : "exit $(proc.exitcode)"
    return nothing, "$how: $(_reason(String(take!(err))))"
end

# The row of case `k` of the table: its four children, `_concurrency` at a time.
function _row(k::Int, case)
    jobs = [(policy, order) for policy in TEAM_POLICIES for order in ORDERS]
    results = asyncmap(jobs; ntasks = _concurrency(Threads.nthreads())) do (policy, order)
        _child(k, case.name, policy, order)
    end
    bytes = Dict(policy => Dict{String, Any}() for policy in TEAM_POLICIES)
    failed = String[]
    for ((policy, order), (b, why)) in zip(jobs, results)
        b === nothing ? push!(failed, "$policy $order: $why") : (bytes[policy][order] = b)
    end
    status = isempty(failed) ? "ok" : join(failed, "; ")
    return Dict{String, Any}("case" => case.name, "dim" => case.dim, "status" => status,
        "bytes" => bytes)
end

"""
    run(; machine = nothing, cases = nothing, dir) -> path

Measure the cases of `CASES`, `THREADED_CASES` and `TEAM_CASES` at the indices `cases` (all by
default) of their concatenation, each in its own child per policy and compile order, at this process's
thread count, and write `zero_allocation_orders_<machine>-<os>_<n>t.toml` into `dir`,
returning its path.
"""
function run(; machine::Union{Nothing, AbstractString} = nothing, cases = nothing,
        dir::AbstractString = default_dir())
    load1 = Sys.loadavg()[1]
    table = vcat(CASES, THREADED_CASES, TEAM_CASES)
    todo = cases === nothing ? eachindex(table) : cases
    rows = Dict{String, Any}[]
    for (n, k) in enumerate(todo)
        t = @elapsed row = _row(k, table[k])
        push!(rows, row)
        shown = join(("$p $o $(get(row["bytes"][p], o, "died"))" for p in TEAM_POLICIES for o in ORDERS), ", ")
        println(stderr, "[$n/$(length(todo))] ", row["case"], ": ", shown, " (", round(t; digits = 1), " s)",
            row["status"] == "ok" ? "" : " " * row["status"])
        flush(stderr)
    end
    m = meta(; script = SCRIPT, phase = "run", scale = :full, load1_start = load1, machine)
    name = string(SCRIPT, "_", m["machine"], "-", m["os"], "_", m["threads"], "t.toml")
    return write_toml(joinpath(dir, name), Dict{String, Any}("meta" => m, "rows" => rows))
end

function main(args)
    a = parse_args(args)
    path = run(; machine = get(a, "machine", nothing), dir = get(a, "dir", default_dir()))
    println(path)
    return path
end

end # module

if abspath(PROGRAM_FILE) == @__FILE__
    ZeroAllocationOrders.main(ARGS)
end
