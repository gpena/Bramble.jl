# Every parallel path under the four execution policies, timed in one process (#1395).
#
#     julia --project=test --threads=N benchmark/policy_parity_paths.jl \
#         [--machine NAME] [--phase NAME] [--scale full|smoke] [--families a,b] [--dir DIR]
#
# Use `--project=test`: it has ThreadTeams, Polyester, Kronecker and ForwardDiff, and
# `benchmark/Project.toml` has no ThreadTeams. A row is a case of the #854 table
# (`test/zero_allocation_cases.jl`, module `ZeroAllocationCases`, so a case added there joins
# this harness) or of `EXTRA_CASES` below, at one mesh size. Per row the file records, for
# CpuSerial, CpuThreaded, CpuPolyester and CpuThreadTeams: the time of every run (a minimum
# over samples, see `policy_parity_common.jl`), the order the policies ran in, the paired
# ratios of the team over each other policy, the warm bytes, and whether the result is
# bitwise equal, approximately equal or different against CpuSerial (`eq_serial`) and,
# for the team, against CpuThreaded (`eq_threaded`). `team_regions` counts the team regions
# one call opens, in a child process (`team_regions`): the redefinition that counts them
# invalidates compiled code, so it never runs in the timing process.
#
# Sizes: 2D 33^2, 129^2, 513^2 and 3D 17^3, 33^3, 65^3 on the graded meshes of the table
# (`graded_mesh`); `--scale smoke` runs the table's own sizes once and times for 0.02 s, to
# check the structure and never to read a figure. A case that fixes its own mesh (a cycle, a
# ghost space of the table) runs once, at the table's size.
#
# Rows that cannot be measured are not dropped: `[omitted]` maps the case name to the reason.
#
# Does nothing on `include`: only a run as a script reads the command line.

isdefined(Main, :PolicyParityCommon) ||
    Base.include(Main, joinpath(@__DIR__, "policy_parity_common.jl"))
isdefined(Main, :ZeroAllocationCases) ||
    Base.include(Main, joinpath(@__DIR__, "..", "test", "zero_allocation_cases.jl"))

module PolicyParityPaths

using Bramble
using Bramble: CpuSerial, CpuThreaded, CpuPolyester, CpuThreadTeams, VectorElement,
               matrix_free_operator
using LinearAlgebra: ldiv!, mul!
using Polyester: Polyester
using Random: Random, Xoshiro, randn
using SparseArrays: SparseMatrixCSC, nonzeros, rowvals
using ThreadTeams: ThreadTeams
using TOML: TOML
using Main.PolicyParityCommon

export check, team_regions, FAMILIES

const ZeroAllocationCases = Main.ZeroAllocationCases
const Z = ZeroAllocationCases
const Case = Z.Case

const SCRIPT = "policy_parity_paths"

# ---------------------------------------------------------------------------------------
# Cases the #854 table lacks: reductions, broadcasts, the gradient as axis stencils, the
# stiffness matrix and Kronecker product, the ghost products and the semidiscrete
# right-hand side with its coefficient refill. Each name carries the words S1.1's probe
# and the families look for.

g_of_x(x) = 1 + x[1]
stiffness(u, v) = inner₊(∇ₕ(u), ∇ₕ(v))

bcast!(v, u, w) = (v .= 2.0 .* u .+ w; nothing)

# `∇ₕ` has no in-place form: the gradient is the backward difference along every axis.
grad_backward!(dest::NTuple{2}, u) = (Bramble.D₋ₓ!(dest[1], u); Bramble.D₋ᵧ!(dest[2], u); nothing)
function grad_backward!(dest::NTuple{3}, u)
    Bramble.D₋ₓ!(dest[1], u)
    Bramble.D₋ᵧ!(dest[2], u)
    Bramble.D₋₂!(dest[3], u)
    return nothing
end

grad_case(D) = Case("∇ₕ! $(D)D", D) do policy
    W = Z.space(policy, D)
    (grad_backward!, Z.dest(W, Val(:grad), D), Rₕ(W, Z.f_of_x))
end

dot_case(name, D, f) = Case("dot $name $(D)D", D) do policy
    W = Z.space(policy, D)
    (f, Rₕ(W, Z.f_of_x), Rₕ(W, g_of_x))
end

norm_case(D) = Case("normₕ $(D)D", D) do policy
    (normₕ, Rₕ(Z.space(policy, D), Z.f_of_x))
end

broadcast_case(D) = Case("broadcast $(D)D", D) do policy
    W = Z.space(policy, D)
    (bcast!, element(W), Rₕ(W, Z.f_of_x), Rₕ(W, g_of_x))
end

# The semidiscrete right-hand side `du = M⁻¹ (l - A u)` of a form pair, through the
# compressed-row product (`reassemble = false`).
csr_call(r, du, u) = r(du, u, nothing, 0.4)
function rhs_args(r, W)
    return (csr_call, r, zeros(ndofs(W)), [0.3 + 0.7 * sin(0.37i) for i in 1:ndofs(W)])
end

rhs_csr_case(D) = Case("semidiscrete rhs csr $(D)D", D) do policy
    W = Z.space(policy, D)
    sd = semidiscretize(form(W, W, Z.mass_stiffness), form(W, Z.Source(W)); reassemble = false)
    rhs_args(Bramble.semidiscretize_rhs(sd), W)
end

# The coefficient `κ` of the form is refilled by the user's function at every call.
struct Refill{K}
    κ::K
end
(r::Refill)(t) = (Rₕ!(r.κ, Z.f_of_x); nothing)

rhs_refill_case(D) = Case("semidiscrete rhs refill $(D)D", D) do policy
    W = Z.space(policy, D)
    κ = Rₕ(W, Z.f_of_x)
    a = form(W, W, (u, v) -> innerₕ(u, v) + inner₊(κ * ∇ₕ(u), ∇ₕ(v)))
    sd = semidiscretize(a, form(W, Z.Source(W)); update_coefficients! = Refill(κ))
    rhs_args(Bramble.semidiscretize_rhs(sd), W)
end

# The multigrid of the table has its own small meshes; these follow `SIZES`. A hierarchy
# of three levels needs `(n - 1)` divisible by 4 along every axis, so the table's `(11, 9)`
# and `(7, 6, 5)` fall back to its own multigrid meshes. The coarsest level is factorised
# densely, so it may hold 4096 points at most: larger meshes take more levels.
function mg_size(D)
    n = Z.SIZES[D]
    all(k -> (k - 1) % 4 == 0, n) && return n
    return D == 2 ? (17, 9) : (9, 9, 9)
end
function mg_levels(n)
    L = 3
    coarsest(L) = prod(k -> (k - 1) ÷ 2^(L - 1) + 1, n)
    while coarsest(L) > 4096 && all(k -> (k - 1) % 2^L == 0, n)
        L += 1
    end
    return L
end
function mg_scaled(policy, D)
    n = mg_size(D)
    Ω = Z.graded_mesh(policy, n)
    return Ω, gmg_preconditioner(Z.VariableDiffusion(), Ω; levels = mg_levels(n))
end

vcycle_case(name, call, D) = Case("$name scaled $(D)D", D) do policy
    Ω, P = mg_scaled(policy, D)
    n = npoints(Ω)
    (call, ones(n), P, fill(0.5, n))
end

prolongate_scaled_case(D) = Case("prolongate! scaled $(D)D", D) do policy
    H = GeometricMeshHierarchy(Z.graded_mesh(policy, mg_size(D)), 3)
    (Bramble.prolongate!, zeros(npoints(H[3])), H, 3, ones(npoints(H[2])))
end

multigrid_scaled_case(D) = Case("ldiv! multigrid scaled $(D)D", D) do policy
    Ω, P = mg_scaled(policy, D)
    n = npoints(Ω)
    (ldiv!, zeros(n), P, fill(0.5, n))
end

# The table's ghost space is 6 by 7 points; this one follows `SIZES`.
function ghost_constrained_scaled(policy)
    W = gridspace(Z.graded_mesh(policy, Z.SIZES[2]); ghosts = (:xmin, :xmax))
    return constrained(W,
        u -> (:xmin => ∂ₙ(u) => Z.ghost_data, :xmax => u + 0.5 * ∂ₙ(u) => Z.ghost_data))
end

update_ghosts_scaled_case() = Case("update_ghosts! scaled 2D", 2) do policy
    C = ghost_constrained_scaled(policy)
    (update_ghosts!, GhostVector(C, zeros(Bramble.ndofs(C))), C, 0.4)
end

lift_scaled_case() = Case("lift! scaled 2D", 2) do policy
    C = ghost_constrained_scaled(policy)
    u = collect(range(-1.0, 2.0; length = Bramble.ndofs(C)))
    (Bramble.lift!, Bramble.lift(C, u, 0.4), C, u, 0.4)
end

# The matrix-free product on a polygon, the cut-cell ghost walk (the octagon of
# `test/TestUtils.jl`, in the box `[-1, 5]²`). Seeded: building the ghost space draws from
# the global generator, and the four policies must see the same mesh.
const OCTAGON = [(1.0, 0.0), (3.0, 0.0), (4.0, 1.0), (4.0, 3.0), (3.0, 4.0), (1.0, 4.0),
    (0.0, 3.0), (0.0, 1.0)]
ghost_data(x) = 1 + x[1] - 2x[2] + x[1] * x[2]
mixed(w) = Bramble.Dcₓ(Bramble.Dcᵧ(w)) + Bramble.Dcᵧ(Bramble.Dcₓ(w))
lapmix(u, v) = innerₕ(-1.0 * Δₕ(u) - 0.4 * mixed(u), v)

function ghost_op(policy)
    Random.seed!(2)
    n = map(k -> clamp(k, 19, 129), Z.SIZES[2])
    be = backend(vector_type = Vector{Float64}, matrix_type = SparseMatrixCSC{Float64, Int},
        policy = policy)
    box = interval(-1.0, 5.0) × interval(-1.0, 5.0)
    Ω = mesh(domain(box, :P => Bramble.polygon(OCTAGON)), n, (false, false); backend = be)
    U, W = Bramble.polygon_spaces(Ω, :P, ghost_data)
    return matrix_free_operator(form(U, W, lapmix); policy)
end

ghost_mul_case() = Case("mul! ghost matrix-free 2D", 2) do policy
    op = ghost_op(policy)
    (mul!, zeros(size(op, 1)), op, randn(Xoshiro(3), size(op, 2)))
end

function build_extra()
    cases = Case[]
    for D in (2, 3)
        push!(cases, grad_case(D), dot_case("innerₕ", D, innerₕ),
            dot_case("inner₊ₓ", D, Bramble.inner₊ₓ), norm_case(D), broadcast_case(D),
            Z.matrix_case("assemble! bilinear", D, stiffness),
            Z.mul_case("kron stiffness", D, W -> kronecker_operator(form(W, W, stiffness))),
            rhs_csr_case(D), rhs_refill_case(D),
            vcycle_case("v_cycle!", Bramble.v_cycle!, D), prolongate_scaled_case(D),
            multigrid_scaled_case(D))
    end
    push!(cases, update_ghosts_scaled_case(), lift_scaled_case(), ghost_mul_case())
    return cases
end

const EXTRA_CASES = build_extra()

all_cases() = vcat(Z.CASES, Z.THREADED_CASES, EXTRA_CASES)

const CASE_BY_NAME = let d = Dict{String, Case}()
    for c in all_cases()
        haskey(d, c.name) && error("duplicate case name: $(c.name)")
        d[c.name] = c
    end
    d
end

# ---------------------------------------------------------------------------------------
# Families and sizes

function family_of(name::AbstractString)
    startswith(name, "semidiscrete rhs") && return :semidiscrete
    (occursin("ghost", name) || startswith(name, "lift!")) && return :ghost
    any(p -> startswith(name, p),
        ("v_cycle!", "w_cycle!", "fmg!", "prolongate!", "smooth!", "ldiv! multigrid")) &&
        return :vcycle
    (startswith(name, "dot ") || startswith(name, "normₕ")) && return :reductions
    startswith(name, "jacobian!") && return :bilinear
    (occursin(" linear", name) || occursin(" 40 ", name) || startswith(name, "evaluate!")) &&
        return :linear
    any(p -> startswith(name, p),
        ("assemble", "dirichlet_bc!", "symmetrize!", "reaction", "type_cached_assemble!")) &&
        return :bilinear
    any(p -> startswith(name, p),
        ("mul! matrix-free", "_mf_colour_mul!", "mul! Kronecker", "mul! kron", "ldiv! jacobi",
            "ldiv! chebyshev")) && return :matrix_free
    any(p -> startswith(name, p), ("Rₕ!", "avgₕ!", "project!", "πₕ!", "broadcast")) && return :fills
    any(p -> startswith(name, p),
        ("D", "M", "S", "jump", "div", "curl", "∇", "ε", "Δ")) && return :divh
    return :other
end

"""
    FAMILIES

Family symbol => the names of its rows: `:divh` (stencils and vector calculus), `:bilinear`
(matrix assembly, `jacobian!`, boundary conditions), `:linear` (vector assembly), `:fills`,
`:reductions`, `:matrix_free`, `:ghost`, `:vcycle`, `:semidiscrete` and `:other` (the
factorisations and their solves, which no S3 family reaches).
"""
const FAMILIES = let d = Dict{Symbol, Vector{String}}(
        f => String[] for f in (:divh, :bilinear, :linear, :fills, :reductions, :matrix_free, :ghost,
        :vcycle, :semidiscrete, :other))
    for c in all_cases()
        push!(d[family_of(c.name)], c.name)
    end
    d
end

# The table's own sizes, read before any run changes them.
const DEFAULT_SIZES = Dict(D => s for (D, s) in Z.SIZES)

# The mesh sizes of each scale, per dimension.
const SCALE_SIZES = Dict(
    :full => Dict(2 => [(33, 33), (129, 129), (513, 513)],
        3 => [(17, 17, 17), (33, 33, 33), (65, 65, 65)]),
    :smoke => Dict(2 => [DEFAULT_SIZES[2]], 3 => [DEFAULT_SIZES[3]]))

# Cases that build their own mesh, whatever `SIZES` says: one row each, at the table's size.
const FIXED_SIZE = Set(vcat(
    vec(["$n $(D)D" for n in ("v_cycle!", "w_cycle!", "fmg!", "prolongate!", "ldiv! multigrid"),
        D in (2, 3)]),
    ["lift! 2D", "update_ghosts! 2D", "assemble! Δₕ² 3D"]))

sizes_of(c::Case, scale::Symbol) = c.name in FIXED_SIZE ? [DEFAULT_SIZES[c.dim]] :
                                   SCALE_SIZES[scale][c.dim]

# ---------------------------------------------------------------------------------------
# What a call leaves behind, and how two results compare

# Every array among the arguments and the returned value, copied; a grid function by its
# values. A call changes its arguments in place, so the state is read after it. A lazy
# operator, which a dense copy would not fit in memory, is left out.
_state(x::VectorElement) = copy(parent(x))
_state(x::SparseMatrixCSC) = copy(x)
_state(x::StridedArray{<:Number}) = collect(x)
_state(x::Number) = x
_state(x::Tuple) = map(_state, x)
_state(_) = nothing

# 0 bitwise, 1 approximately, 2 different. `isequal` is `==` that also tells the sign of a
# zero and treats a NaN as itself, which is what bitwise means for a float result.
function _level(a, b)
    a isa Tuple && return b isa Tuple && length(a) == length(b) ?
                          maximum(_level.(a, b); init = 0) : 2
    a === nothing && return b === nothing ? 0 : 2
    (a isa Number || a isa AbstractArray) && (b isa Number || b isa AbstractArray) || return 2
    size(a) == size(b) || return 2
    isequal(a, b) && return 0
    return isapprox(a, b; rtol = 1.0e-12) ? 1 : 2
end

# `isapprox` on two sparse matrices takes minutes at 3D sizes: compare the pattern, then the
# stored values.
function _level(a::SparseMatrixCSC, b::SparseMatrixCSC)
    size(a) == size(b) && a.colptr == b.colptr && rowvals(a) == rowvals(b) || return 2
    return _level(nonzeros(a), nonzeros(b))
end

_label(l) = l == 0 ? "bitwise" : l == 1 ? "approx" : "differs"

# ---------------------------------------------------------------------------------------
# One row

const ALL_POLICIES = (CpuSerial(), CpuThreaded(), CpuPolyester(), CpuThreadTeams())

# The case built under each policy of `policies` at `size`, and the state after the first
# call (which also compiles it).
function prepare(c::Case, size::Tuple, policies)
    Z.SIZES[c.dim] = size
    calls = map(policies) do p
        Call(c.setup(p))
    end
    states = map(calls) do call
        ret = call()
        (_state(ret), map(_state, Base.tail(call.args)))
    end
    return calls, states
end

function measure_row(c::Case, size::Tuple, params)
    calls, states = prepare(c, size, ALL_POLICIES)
    GC.gc()
    bytes = map(bytes_of, calls)
    times, order = paired_times(calls; params.runs, params.budget, params.samples)
    eq = [_level(states[1], states[p]) for p in 2:4]
    names = POLICY_NAMES
    return Dict{String, Any}(
        "case" => c.name,
        "family" => String(family_of(c.name)),
        "dim" => c.dim,
        "size" => collect(size),
        "runs_us" => Dict(names[p] => [t[p] for t in times] for p in 1:4),
        "order" => [[names[p] for p in o] for o in order],
        "ratios" => Dict(
            "team_over_threaded" => ratios(times, 4, 2),
            "team_over_polyester" => ratios(times, 4, 3),
            "team_over_serial" => ratios(times, 4, 1)),
        "bytes" => Dict(names[p] => bytes[p] for p in 1:4),
        "eq_serial" => Dict(names[p + 1] => _label(eq[p]) for p in 1:3),
        "eq_threaded" => _label(_level(states[2], states[4])),
        "team_regions" => -1)
end

# ---------------------------------------------------------------------------------------
# Team regions, counted in a child process

const REGIONS = Ref(0)

# The count of `test/ext/threadteams_ext.jl`: a method on `Function` is more specific than
# the extension's, counts the region and hands the chunks on to it.
function install_counter!()
    @eval Bramble function _team_chunks!(g::Function, n::Int)
        $(REGIONS)[] += 1
        return invoke(_team_chunks!, Tuple{Any, Int}, g, n)
    end
    return nothing
end

function count_regions(name::AbstractString, size::Tuple)
    c = CASE_BY_NAME[name]
    Z.SIZES[c.dim] = size
    call = Call(c.setup(CpuThreadTeams()))
    call()
    before = REGIONS[]
    call()
    return REGIONS[] - before
end

# The child's body: read `name<TAB>n1,n2,..` lines, print `REGIONS<TAB>i<TAB>count`, or -1
# for a row the child could not run.
function child_main(path::AbstractString)
    install_counter!()
    for (i, line) in enumerate(eachline(path))
        name, sz = split(line, '\t')
        size = Tuple(parse.(Int, split(sz, ',')))
        n = try
            Base.invokelatest(count_regions, name, size)
        catch err
            @warn "team_regions: $name $size failed" exception = err
            -1
        end
        println("REGIONS\t", i, "\t", n)
        flush(stdout)
    end
    return nothing
end

"""
    team_regions(rows) -> Vector{Int}

For `rows`, pairs of a case name and a mesh size, the number of `ThreadTeams` regions one warm
call of the case opens under `CpuThreadTeams`, counted in one child `julia --project=test`
with this process's thread count. A row the child cannot run is `-1`.
"""
function team_regions(rows::AbstractVector)
    isempty(rows) && return Int[]
    file = tempname()
    open(file, "w") do io
        for (name, size) in rows
            println(io, name, '\t', join(size, ','))
        end
    end
    root = dirname(@__DIR__)
    code = "using Bramble, Polyester, ThreadTeams; include($(repr(@__FILE__))); " *
           "PolicyParityPaths.child_main($(repr(file)))"
    cmd = `$(Base.julia_cmd()) --startup-file=no --project=$(joinpath(root, "test")) --threads=$(Threads.nthreads()) -e $code`
    out = try
        read(cmd, String)
    finally
        rm(file; force = true)
    end
    counts = fill(-1, length(rows))
    for line in eachline(IOBuffer(out))
        startswith(line, "REGIONS\t") || continue
        _, i, n = split(line, '\t')
        counts[parse(Int, i)] = parse(Int, n)
    end
    return counts
end

"""
    team_regions(case, size) -> Int

The count of `team_regions(rows)` for one row.
"""
team_regions(case::AbstractString, size::Tuple) = only(team_regions([(case, size)]))

# ---------------------------------------------------------------------------------------
# The run

default_dir() = joinpath(dirname(@__DIR__), "benchmark", "results")

_first_line(err) = first(split(sprint(showerror, err), '\n'))

"""
    run(; scale = :full, phase = "run", machine = nothing, families = nothing, dir, select = nothing) -> path

Time every row and write `policy_parity_paths_<machine>-<os>_<n>t_<phase>.toml` into `dir`,
returning its path. `families` (symbols) and `select` (a predicate on the case name) keep part
of the rows.
"""
function run(; scale::Symbol = :full, phase::AbstractString = "run",
        machine::Union{Nothing, AbstractString} = nothing, families = nothing,
        dir::AbstractString = default_dir(), select = nothing)
    params = scale_params(scale)
    load1 = Sys.loadavg()[1]
    keep(c) = (families === nothing || family_of(c.name) in families) &&
              (select === nothing || select(c.name))
    cases = filter(keep, all_cases())
    rows = Dict{String, Any}[]
    omitted = Dict{String, Any}()
    todo = [(c, s) for c in cases for s in sizes_of(c, scale)]
    try
        for (k, (c, s)) in enumerate(todo)
            try
                row = measure_row(c, s, params)
                push!(rows, row)
                r = row["ratios"]["team_over_threaded"]
                println(stderr, "[$k/$(length(todo))] $(c.name) $s team/T ",
                    round(sort(r)[cld(length(r), 2)]; digits = 3))
            catch err
                err isa InterruptException && rethrow()
                reason = "$s: $(_first_line(err))"
                omitted[c.name] = haskey(omitted, c.name) ? omitted[c.name] * "; " * reason : reason
                println(stderr, "[$k/$(length(todo))] $(c.name) $s OMITTED: ", reason)
            end
        end
    finally
        for (D, s) in DEFAULT_SIZES
            Z.SIZES[D] = s
        end
    end
    counts = team_regions([(r["case"], Tuple(r["size"])) for r in rows])
    for (r, n) in zip(rows, counts)
        r["team_regions"] = n
    end
    m = meta(; script = SCRIPT, phase, scale, load1_start = load1, machine)
    data = Dict{String, Any}("meta" => m, "rows" => rows)
    isempty(omitted) || (data["omitted"] = omitted)
    return write_toml(output_path(SCRIPT, m; dir), data)
end

# ---------------------------------------------------------------------------------------
# The check S3.x probes call

"""
    check(family::Symbol; sizes = DEFAULT_SIZES)

Throw unless, on every row of `family`, `CpuThreadTeams` is bitwise equal to `CpuThreaded`
(approximately equal where `CpuThreaded` is itself only approximately equal to `CpuSerial`,
or where the team is bitwise equal to `CpuPolyester`, the oracle of the compressed-row product)
and allocates 0 B on a warm call. `sizes` is a dimension => size dictionary, or a vector of
sizes; a case that fixes its own mesh runs at the table's size.
"""
function check(family::Symbol; sizes = DEFAULT_SIZES)
    haskey(FAMILIES, family) || throw(ArgumentError("no family :$family; have $(sort(collect(keys(FAMILIES))))"))
    wanted(c) = sizes isa AbstractDict ? [sizes[c.dim]] :
                [s for s in sizes if length(s) == c.dim]
    policies = (CpuSerial(), CpuThreaded(), CpuPolyester(), CpuThreadTeams())
    failures = String[]
    try
        for name in FAMILIES[family]
            c = CASE_BY_NAME[name]
            for s in (name in FIXED_SIZE ? [DEFAULT_SIZES[c.dim]] : wanted(c))
                calls, states = prepare(c, Tuple(s), policies)
                serial = _level(states[1], states[2])
                team = _level(states[2], states[4])
                # `CpuThreaded` leaves the compressed-row product to the generic `mul!`, so
                # its sums can be ordered differently from the team's, which are
                # `CpuPolyester`'s to the bit (the oracle of `test/ext/threadteams_ext.jl`).
                poly = _level(states[3], states[4])
                bytes = bytes_of(calls[4])
                (team == 0 || (team == 1 && (serial >= 1 || poly == 0))) || push!(failures,
                    "$name $s: team is $(_label(team)) to CpuThreaded (CpuThreaded is $(_label(serial)) to CpuSerial)")
                bytes == 0 || push!(failures, "$name $s: team allocates $bytes B warm")
            end
        end
    finally
        for (D, s) in DEFAULT_SIZES
            Z.SIZES[D] = s
        end
    end
    isempty(failures) ||
        error("check(:$family) failed on $(length(failures)) row(s):\n" * join(failures, "\n"))
    return nothing
end

# ---------------------------------------------------------------------------------------
# The script

function main(args)
    a = parse_args(args)
    families = haskey(a, "families") ? Symbol.(split(a["families"], ',')) : nothing
    path = run(; scale = Symbol(get(a, "scale", "full")), phase = get(a, "phase", "run"),
        machine = get(a, "machine", nothing), families,
        dir = get(a, "dir", default_dir()))
    println(path)
    return path
end

end # module

if abspath(PROGRAM_FILE) == @__FILE__
    PolicyParityPaths.main(ARGS)
end
