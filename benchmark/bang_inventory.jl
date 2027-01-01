# Lists every function whose name ends in `!` in src/ and ext/BrambleThreadTeamsExt*, says
# whether a case of test/zero_allocation_cases.jl measures it under `CpuThreadTeams`, and
# writes docs/notes/bang_inventory.md (gpena/Bramble.jl#1651). From the checkout root:
#
#   julia --startup-file=no --project=test --threads=2 benchmark/bang_inventory.jl
#
# Three children with line coverage run one after the other, a few minutes each. One builds
# every case of the table and calls it once, one only builds them, so a line the calls ran is
# one the first counted more often. The third runs at one thread, where the team takes the
# serial algorithm, and counts what the warm calls run. The coverage goes to a temporary
# directory as lcov files, and no `.cov` file is written beside the sources.
#
# `check_family` asks the same of one family of the team's cases (test/zero_allocation_team/),
# and also that each of its cases reads 0 B:
#
#   julia --startup-file=no --project=test --threads=2 -e 'using Bramble;
#     include("benchmark/bang_inventory.jl");
#     BangInventory.check_family("coefficients", [:_sd_refill_coefficients!])'
module BangInventory

using Bramble
using ThreadTeams: ThreadTeams
using TOML: TOML

const JS = Base.JuliaSyntax
const ROOT = realpath(dirname(@__DIR__))
const NOTE = joinpath("docs", "notes", "bang_inventory.md")
const COMMAND = "julia --startup-file=no --project=test --threads=2 benchmark/bang_inventory.jl"

# The macros of Bramble whose expansion defines functions.
const FAMILY_MACROS = ("@operator_family", "@node_family")

# The classes of a function that no case reaches, tried in this order. A function is in a
# class when its name matches `name`, or when every file that defines it matches `file`.
# `reason` says why, in the note's table too. What matches nothing stays `unmeasured`.
const RULES = (
    # The team falls back to `_serial_partials!`, so that one is left out.
    (class = "other policy",
        name = Regex("static|polyester|spawn|^_(threaded|batch)_|^_serial_(?!partials)|" *
                     "^_sweep_(linear_band_|band_|bilinear_)?colour!|^_launch_(colour|band)_replay!"),
        file = r"(?!)",
        reason = "a hook of `CpuSerial`, `CpuThreaded`, `CpuPolyester` or a static schedule"),
    (class = "other policy", name = r"^_jf_(value|beta)_band_split!$", file = r"(?!)",
        reason = "called from the `CpuPolyester` methods only"),
    (class = "other policy", name = r"^_replay_walk_line!$", file = r"(?!)",
        reason = "`_WalkLines` is built for `CpuPolyester` only"),
    (class = "other policy", name = r"^_ghost_mf_(bands|walk_band)!$", file = r"(?!)",
        reason = "the cut list of the ghost product is empty unless `CpuThreaded`"),
    (class = "other policy", name = r"^_kron_lines!$", file = r"(?!)",
        reason = "the line kernel of the generic Kronecker product, `CpuSerial` only"),
    # A `_launch_*colour!` is a CPU loop.
    (class = "device",
        name = Regex("^_gpu_|_device|^_launch_(?!(cut_)?(band_)?colour)|^_offload_|_mirror!|" *
                     "^_copy_back!"),
        file = r"src/utils/device_kernels\.jl",
        reason = "a GPU or KernelAbstractions kernel, or what only a device launch reaches"),
    (class = "device", name = r"^_nonuniform_mesh1d_metrics!$", file = r"(?!)",
        reason = "the fused mesh metrics of a device-backed mesh"),
    (class = "device", name = r"^_zero_fill!$", file = r"(?!)",
        reason = "the masked projection on `DeviceLocality` only"),
    (class = "device", name = r"^_strain_(diag|pair|offdiag|rows)", file = r"(?!)",
        reason = "the strain run on `DeviceLocality`; the host runs `_strain_band!`"),
    (class = "AD only", name = r"tangent|adjoint",
        file = r"src/utils/(adjoint_kernels|graph_copy)\.jl",
        reason = "a tangent, adjoint or graph-copy kernel of the AD rules"),
    (class = "AD only", name = r"^_ghost_mf_route_mul!$", file = r"(?!)",
        reason = "called by the Enzyme rule of the ghost product only"),
    # By name: what runs only while an object is built, where no warm call can follow.
    (class = "build", name = r"^(_kron_type_refs|_gated_expr)!$", file = r"(?!)",
        reason = "a helper of a generated function, run at compile time"),
    (class = "build", name = r"^_relocate!$", file = r"(?!)",
        reason = "a helper of a macro, run while the macro expands"),
    (class = "build", name = r"^refill!$", file = r"(?!)",
        reason = "a closure of the precompile workload"),
    (class = "build",
        name = r"^(accelerate_refactor|mumps_refactor|_default_refactor|_fall_back_to_lu)!$",
        file = r"(?!)",
        reason = "called by `refactor!`, which is in `EXCLUDED`"),
    (class = "build", name = r"^_seed_mesh1d_rng!$", file = r"(?!)",
        reason = "seeds the draws of a mesh about to be built, for tests and benchmarks; " *
                 "`Random.seed!` allocates, so no case can measure it")
)

const CLASSES = ("measured", "setup only", "excluded", "other policy", "device", "AD only",
    "build", "unmeasured")

# ---------------------------------------------------------------------------------------
# The children

# Builds each case under the team and, with `call`, calls it once. With `warm_only`, the
# coverage counters are then reset and every case is called twice more, so that only what a
# warm call runs keeps a count above zero (a line that ran once since the reset is written as
# 0, so one call would not do).
function run_cases(cases; call::Bool = true, warm_only::Bool = false)
    built = Any[]
    threw = String[]
    for (k, c) in enumerate(cases)
        try
            f, args... = c.setup(Bramble.CpuThreadTeams())
            call && f(args...)
            push!(built, (f, args))
        catch err
            push!(threw, c.name * ": " * first(sprint(showerror, err), 200))
        end
        k % 100 == 0 && println(stderr, "bang_inventory: case ", k, "/", length(cases))
    end
    isempty(threw) || error("cases of the table threw:\n" * join(threw, "\n"))
    if warm_only
        @ccall jl_clear_coverage_data()::Cvoid
        for (f, args) in built, _ in 1:2

            f(args...)
        end
    end
    return nothing
end

# The row-parallel ILU cases assert a level wide enough to thread, which one thread never
# has (test/ext/threadteams_one_thread.jl leaves them out too).
is_ilu_rows(c) = occursin("ilu0! rows", c.name) || occursin("ldiv! ilu rows", c.name)

function run_table(phase)
    table = Main.ZeroAllocationCases
    cases = vcat(table.CASES, table.THREADED_CASES, table.TEAM_CASES)
    phase == "serial" && filter!(!is_ilu_rows, cases)
    return run_cases(cases; call = phase != "setups", warm_only = phase == "serial")
end

# The child of `check_family`: the warm calls of the family's cases, the only ones loaded,
# and to `report` their names, `TEAM_BROKEN` and the lines of each function in `wanted`,
# read from the source this process loaded.
function run_family(report, wanted)
    table = Main.ZeroAllocationCases
    files, others = source_files()
    defs = definitions(files)
    elsewhere = definitions(others)
    lines = Dict{String, Vector{String}}()
    for g in functions(defs)
        g[1].name in wanted || continue
        append!(get!(lines, g[1].name, String[]),
            ("$file:$line" for (file, line) in function_lines(g, defs, elsewhere)))
    end
    run_cases(table.TEAM_CASES; warm_only = true)
    found = Dict("base" => length(table.CASES) + length(table.THREADED_CASES),
        "cases" => String[c.name for c in table.TEAM_CASES],
        "broken" => collect(String, keys(table.TEAM_BROKEN)), "lines" => lines)
    open(io -> TOML.print(io, found), report, "w")
    return nothing
end

run_child(args) = args[1] == "family" ? run_family(args[2], args[3:end]) : run_table(args[1])

# Runs the table in a child and returns its counts, `(file, line) => count`.
function coverage(phase, dir; threads = Threads.nthreads())
    out = mkpath(joinpath(dir, phase))
    println(stderr, "bang_inventory: start ", phase)
    run(Cmd(
        `$(Base.julia_cmd()) --startup-file=no --project=$(joinpath(ROOT, "test"))
         --threads=$threads --code-coverage=$(joinpath(out, "cov-%p.info"))
         $(@__FILE__) $phase`; dir = ROOT))
    println(stderr, "bang_inventory: done ", phase)
    return read_counts(out)
end

function read_counts(dir)
    counts = Dict{Tuple{String, Int}, Int}()
    for info in filter(endswith(".info"), readdir(dir; join = true))
        file = ""
        for line in eachline(info)
            if startswith(line, "SF:")
                path = line[4:end]
                file = isfile(path) ? relpath(realpath(path), ROOT) : path
            elseif startswith(line, "DA:")
                l, n = parse.(Int, split(line[4:end], ","))
                counts[(file, l)] = get(counts, (file, l), 0) + n
            end
        end
    end
    isempty(counts) && error("no coverage counts in $dir")
    return counts
end

# ---------------------------------------------------------------------------------------
# The definitions, read from the source

struct Definition
    name::String
    file::String
    lines::UnitRange{Int}
    parent::Int   # first line of the enclosing function, 0 at top level
end

function julia_files(dir)
    files = [relpath(joinpath(d, f), ROOT) for (d, _, fs) in walkdir(joinpath(ROOT, dir))
             for f in fs if endswith(f, ".jl")]
    return sort!(files)
end

# The files whose functions are listed, and the files of the other extensions.
function source_files()
    listed(f) = startswith(f, "ext/BrambleThreadTeamsExt")
    ext = julia_files("ext")
    return vcat(filter(listed, ext), julia_files("src")), filter(!listed, ext)
end

# The name a signature defines, or `nothing`: a callable object, a tuple (an anonymous
# function) and an interpolated name define none.
function defined_name(sig)
    sig isa Symbol && return String(sig)
    sig isa Expr || return nothing
    sig.head === :where && return defined_name(sig.args[1])
    sig.head === :(::) && Meta.isexpr(sig.args[1], (:call, :where)) &&
        return defined_name(sig.args[1])
    return sig.head === :call ? callee_name(sig.args[1]) : nothing
end

callee_name(f::Symbol) = String(f)
callee_name(f::QuoteNode) = callee_name(f.value)
callee_name(f::GlobalRef) = String(f.name)
callee_name(_) = nothing
function callee_name(f::Expr)
    f.head === :curly && return callee_name(f.args[1])
    return f.head === :. ? callee_name(f.args[2]) : nothing
end

# The definitions of a macro expansion, all attributed to the line of the macro call.
function expanded!(defs, ex, file, line, parent)
    ex isa Expr || return defs
    ex.head === :quote && return defs
    if ex.head === :function || (ex.head === :(=) && ex.args[1] isa Expr)
        name = defined_name(ex.args[1])
        name === nothing || push!(defs, Definition(name, file, line:line, parent))
    end
    foreach(a -> expanded!(defs, a, file, line, parent), ex.args)
    return defs
end

# `quote` and `macro` bodies are templates, not definitions.
function walk!(defs, node, file, parent)
    kind = string(JS.kind(node))
    kind in ("quote", "macro") && return defs
    children = JS.children(node)
    children === nothing && return defs
    line = JS.source_line(node)
    if kind == "macrocall"
        call = Expr(node)
        if string(call.args[1]) in FAMILY_MACROS
            expansion = macroexpand(Bramble, call; recursive = false)
            return expanded!(defs, expansion, file, line, parent)
        end
    elseif kind == "function"
        name = defined_name(Expr(children[1]))
        if name !== nothing
            last_line = JS.source_line(node.source, JS.last_byte(node))
            push!(defs, Definition(name, file, line:last_line, parent))
        end
        parent = line
    end
    foreach(c -> walk!(defs, c, file, parent), children)
    return defs
end

function definitions(files)
    defs = Definition[]
    for file in files
        text = read(joinpath(ROOT, file), String)
        walk!(defs, JS.parseall(JS.SyntaxNode, text; filename = file), file, 0)
    end
    return defs
end

# Every `!` name with a method in a listed file at run time must have been read from the
# source, so a definition the walk cannot see stops the script instead of going unlisted.
function check_complete(defs, files)
    ext = Base.get_extension(Bramble, :BrambleThreadTeamsExt)
    ext === nothing && error("BrambleThreadTeamsExt is not loaded")
    read_names = Set(d.name for d in defs)
    missed = String[]
    for M in (Bramble, ext), symbol in names(M; all = true, imported = true)

        name = String(symbol)
        endswith(name, "!") && !startswith(name, "#") && isdefined(M, symbol) || continue
        name in read_names && continue
        f = getfield(M, symbol)
        # An alias (`const sparse_refactor! = refactor!`) is the function it names.
        nameof(f) === symbol || continue
        for m in methods(f)
            file = String(m.file)
            isfile(file) && relpath(realpath(file), ROOT) in files || continue
            push!(missed, "$name $(relpath(realpath(file), ROOT)):$(m.line)")
        end
    end
    isempty(missed) || error("not read from the source:\n" * join(unique!(missed), "\n"))
    return nothing
end

# ---------------------------------------------------------------------------------------
# One row per function

# One function per name at top level, and per name and enclosing function when nested.
function functions(defs)
    groups = Dict{Tuple{String, String, Int}, Vector{Definition}}()
    for d in defs
        endswith(d.name, "!") || continue
        key = d.parent == 0 ? (d.name, "", 0) : (d.name, d.file, d.parent)
        push!(get!(groups, key, Definition[]), d)
    end
    order(d) = (!startswith(d.file, "src/"), d.file, first(d.lines))
    rows = [sort!(g; by = order) for g in values(groups)]
    return sort!(rows; by = g -> (order(g[1]), g[1].name))
end

# The lines of a function's own body: a named function nested in it is one of its own.
function own_lines(definition, defs)
    lines = Set(definition.lines)
    for d in defs
        d.file == definition.file && d.parent == first(definition.lines) || continue
        first(definition.lines) in d.lines || setdiff!(lines, d.lines)
    end
    return [(definition.file, l) for l in lines]
end

# The methods a listed function has in the other loaded extensions: `fdm_solve!` is declared
# in src/ and defined in the Kronecker one. They count for its class.
function extension_methods(group, elsewhere)
    name = Symbol(group[1].name)
    group[1].parent == 0 && isdefined(Bramble, name) || return Definition[]
    found = Definition[]
    for m in methods(getfield(Bramble, name))
        file = String(m.file)
        isfile(file) || continue
        key = (relpath(realpath(file), ROOT), Int(m.line))
        append!(found, filter(d -> (d.file, first(d.lines)) == key, elsewhere))
    end
    return found
end

# Every line that counts for a function.
function function_lines(group, defs, elsewhere)
    lines = reduce(vcat, (own_lines(d, defs) for d in group))
    for d in extension_methods(group, elsewhere)
        append!(lines, own_lines(d, elsewhere))
    end
    return lines
end

function classify(group, defs, elsewhere, calls, setups, excluded)
    name = group[1].name
    name in excluded && return "excluded"
    lines = function_lines(group, defs, elsewhere)
    any(l -> get(calls, l, 0) > get(setups, l, 0), lines) && return "measured"
    any(l -> get(setups, l, 0) > 0, lines) && return "setup only"
    for rule in RULES
        (occursin(rule.name, name) || all(d -> occursin(rule.file, d.file), group)) &&
            return rule.class
    end
    return "unmeasured"
end

# ---------------------------------------------------------------------------------------
# The note

function write_note(path, rows)
    n(class) = count(r -> r[3] == class, rows)
    rule(r) = "| $(r.class) | `$(replace(r.name.pattern, "|" => "\\|"))` " *
              "| `$(replace(r.file.pattern, "|" => "\\|"))` | $(r.reason) |"
    open(path, "w") do io
        print(io,
            """
            # The `!` functions and the 0 B table

            Every function whose name ends in `!` in `src/` and `ext/BrambleThreadTeamsExt*`,
            and whether a case of `test/zero_allocation_cases.jl` measures it under
            `CpuThreadTeams` ([#1651](https://github.com/gpena/Bramble.jl/issues/1651)). An
            `unmeasured` row needs a case, or a rule that says why it can have none.

            `benchmark/bang_inventory.jl` writes this file. Do not edit it by hand. To write
            it again, run this from the checkout root:

            ```
            $COMMAND
            ```

            ## How a row gets its class

            The script reads the definitions from the source. A function is one name, with all
            its methods, and a second name given to it by `const` has no row of its own. A
            function defined inside another is listed apart from a top-level function of the
            same name. The second column is the first definition, in `src/` when
            there is one.

            The table, `TEAM_CASES` included, runs three times with line coverage: at two
            threads once building and calling every case and once only building them, and at
            one thread, where the team runs the serial algorithm, counting the warm calls
            alone. The row-parallel ILU cases need two threads and are left out of the third.
            The classes are tried in this order:

            1. `excluded`: the name is an entry of `EXCLUDED` in the table. This comes first,
               so an excluded function that a call runs is still listed here.
            2. `measured`: a line of the function ran more often with the calls than without,
               or ran in a warm call at one thread. A method that another extension adds
               counts here and in the next class.
            3. `setup only`: a line of it ran while the cases were built, and no call added
               to it.
            4. `other policy` (only another execution policy reaches it), `device` (only a
               device reaches it), `AD only` (only an AD rule reaches it) and `build` (it runs
               only while an object is built, and no warm call can follow it): no case ran it
               and it matches a pattern below, by name, or by file when all its definitions
               match.
            5. `unmeasured`: the rest, including any function the patterns cannot place.

            | class | name pattern | file pattern | reason |
            |:--|:--|:--|:--|
            """)
        foreach(r -> println(io, rule(r)), RULES)
        print(io,
            """

            A pattern of `(?!)` matches nothing.

            Three limits apply. `measured` says that one method ran, not all of them. At two
            threads each case is called once, so a line that only the first call runs counts
            too. The methods an `@operator_family` call generates share its line, so one that
            runs marks all of them.

            ## Counts

            | class | functions |
            |:--|--:|
            """)
        foreach(c -> println(io, "| ", c, " | ", n(c), " |"), CLASSES)
        print(io,
            """
            | total | $(length(rows)) |

            ## Functions

            | function | first definition | class |
            |:--|:--|:--|
            """)
        foreach(r -> println(io, "| `", r[1], "` | ", r[2], " | ", r[3], " |"), rows)
    end
    return path
end

# Writes the note from the counts of the two children.
function report(calls, setups; path = joinpath(ROOT, NOTE))
    Base.include(Main, joinpath(ROOT, "test", "zero_allocation_cases.jl"))
    excluded = Base.invokelatest(() -> Set(first.(Main.ZeroAllocationCases.EXCLUDED)))
    files, others = source_files()
    defs = definitions(files)
    check_complete(defs, files)
    elsewhere = definitions(others)
    rows = Base.invokelatest() do
        [(g[1].name, "$(g[1].file):$(first(g[1].lines))",
             classify(g, defs, elsewhere, calls, setups, excluded)) for g in functions(defs)]
    end
    write_note(path, rows)
    for c in CLASSES
        println(c, ": ", count(r -> r[3] == c, rows))
    end
    println("total: ", length(rows))
    return rows
end

function main()
    mktempdir() do dir
        calls = coverage("calls", dir)
        setups = coverage("setups", dir)
        # What a warm call runs at one thread counts as run by the calls.
        for (line, n) in coverage("serial", dir; threads = 1)
            n > 0 && (calls[line] = get(calls, line, 0) + n)
        end
        report(calls, setups)
    end
    return nothing
end

# ---------------------------------------------------------------------------------------
# One family of the team's cases

# The scripts that start one child per case and compile order, loaded at the first use into a
# module of their own.
const ORDERS_SCRIPT = Ref{Module}()

function orders_script()
    isassigned(ORDERS_SCRIPT) && return ORDERS_SCRIPT[]
    m = Module(:BangInventoryOrders)
    Base.include(m, joinpath(ROOT, "benchmark", "zero_allocation_orders.jl"))
    return ORDERS_SCRIPT[] = Base.invokelatest(getfield, m, :ZeroAllocationOrders)
end

# The report of `run_family` and the coverage counts of its warm calls, from a child in a
# slot of its own when this process holds none.
function family_coverage(who, family, wanted)
    mktempdir() do dir
        report = joinpath(dir, "family.toml")
        threads = Threads.nthreads()
        cmd = `$(Base.julia_cmd()) --startup-file=no --project=$(joinpath(ROOT, "test"))
               --threads=$threads --code-coverage=$(joinpath(dir, "cov-%p.info"))
               $(@__FILE__) family $report $wanted`
        slot = joinpath(ROOT, ".claude", "scripts", "julia_slot.sh")
        isfile(slot) && (cmd = `$slot $threads $cmd`)
        cmd = addenv(Cmd(cmd; dir = ROOT),
            "BRAMBLE_SLOT_LABEL" => first("check_family $family: coverage", 60),
            "BRAMBLE_SLOT_MINUTES" => "5")
        out = IOBuffer()
        proc = run(pipeline(ignorestatus(cmd); stdout = out, stderr = out))
        success(proc) || error("$who: the coverage child failed:\n" * last(String(take!(out)), 3000))
        return TOML.parsefile(report), read_counts(dir)
    end
end

# What is wrong with the warm bytes of the family's cases, one child per case and order.
function wrong_bytes(orders, found, broken)
    cases = found["cases"]
    jobs = [(found["base"] + i, name, order) for (i, name) in enumerate(cases)
            for order in orders.ORDERS]
    results = asyncmap(jobs; ntasks = orders._concurrency(Threads.nthreads())) do (k, name, order)
        orders._child(k, name, "CpuThreadTeams", order)
    end
    wrong = ["$name is in broken and is no case of the family" for name in broken if !(name in cases)]
    for name in cases
        mine = [(job[3], r) for (job, r) in zip(jobs, results) if job[2] == name]
        died = ["$name, $order order: the child died: $why" for (order, (b, why)) in mine
                if b === nothing]
        if !isempty(died)
            append!(wrong, died)
            continue
        end
        bytes = join(("$order $b" for (order, (b, _)) in mine), ", ")
        allocates = any(((_, (b, _)),) -> any(!iszero, b), mine)
        if !(name in broken)
            allocates && push!(wrong, "$name allocates: $bytes B (first caller, second)")
        elseif !(name in found["broken"])
            push!(wrong, "$name is in broken and not in TEAM_BROKEN")
        elseif !allocates
            push!(wrong, "$name is in broken and reads 0 B in both orders")
        end
    end
    return wrong
end

"""
    check_family(family, names; broken = String[], dir = <default>)

Throw unless the team cases of `dir/<family>.jl` cover the functions of `names` at 0 B:

  - the family has a case;
  - a warm call of its cases under `CpuThreadTeams`, at this process's thread count (2 or
    more), runs every function of `names`; what only a setup runs does not count;
  - every case reads 0 B warm in the direct and in the closure compile order, each in a child
    of its own, except exactly the cases of `broken`, which must be in `TEAM_BROKEN` and
    allocate.

`dir` defaults to `ENV["BRAMBLE_TEAM_DIR"]`, else test/zero_allocation_team.
"""
function check_family(family::AbstractString, names; broken = String[],
        dir::AbstractString = get(ENV, "BRAMBLE_TEAM_DIR",
            joinpath(ROOT, "test", "zero_allocation_team")))
    who = "check_family($(repr(family)))"
    threads = Threads.nthreads()
    threads >= 2 || error("$who: needs 2 threads or more, this process has $threads")
    file = joinpath(abspath(dir), family * ".jl")
    isfile(file) || error("$who: no file $file")
    wanted = String[String(n) for n in names]
    orders = orders_script()
    withenv("BRAMBLE_TEAM_DIR" => dirname(file), "BRAMBLE_TEAM_FAMILIES" => String(family)) do
        found, counts = family_coverage(who, family, wanted)
        isempty(found["cases"]) && error("$who: the family has no case")
        lines = found["lines"]
        undefined = filter(n -> !haskey(lines, n), wanted)
        isempty(undefined) ||
            error("$who: no definition in the listed files of " * join(undefined, ", "))
        function ran(at)
            path, line = rsplit(at, ':'; limit = 2)
            return get(counts, (String(path), parse(Int, line)), 0) > 0
        end
        unrun = filter(n -> !any(ran, lines[n]), wanted)
        isempty(unrun) ||
            error("$who: no measured call of the family runs " * join(unrun, ", "))
        wrong = Base.invokelatest(wrong_bytes, orders, found, broken)
        isempty(wrong) || error("$who:\n" * join(wrong, "\n"))
        println("$who: ", length(found["cases"]), " cases, ", length(wanted),
            " functions, passed")
    end
    return nothing
end

end # module

if abspath(PROGRAM_FILE) == @__FILE__
    if isempty(ARGS)
        BangInventory.main()
    else
        # A child of `main` or of `check_family`, which names its phase.
        Base.include(Main, joinpath(BangInventory.ROOT, "test", "zero_allocation_cases.jl"))
        Base.invokelatest(BangInventory.run_child, ARGS)
    end
end
