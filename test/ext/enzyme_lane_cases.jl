# test/ext/enzyme_lane_cases.jl: which lanes of a band under an Enzyme rule are
# differentiated, which shadows their tasks share, and what a load's reverse allocates.
# Enzyme is not in test/Project.toml, so load it through a temporary environment first
# (test/ext/enzyme_policy_cases.jl says how).
# Every reference is ForwardDiff's under `CpuSerial`.

module EnzymeLaneCases

using Bramble
using Bramble: CpuSerial, CpuThreaded, CpuThreadTeams, Backward, Forward, D₋ᵧ
using Enzyme
using ForwardDiff
using LinearAlgebra
using Random

Threads.nthreads() >= 2 ||
    error("enzyme_lane_cases.jl needs at least 2 threads, got $(Threads.nthreads())")

const TOL = 1e-10
const SEED = 1234

const REVERSE = set_runtime_activity(Enzyme.Reverse)
const FORWARD = set_runtime_activity(Enzyme.Forward)

_differs(a, b) = !(norm(a - b) <= TOL * norm(b))

# Writes a second array besides `out`, reading its old values, and reads `x` across the band
# edges.
@noinline function _second_band!(out, z, x, n, b)
    m = length(out)
    for i in Bramble._band_range(Base.OneTo(m), n, b)
        @inbounds z[i] = z[i] * x[i] * x[mod1(i + 1, m)]
        @inbounds out[i] = x[i]
    end
    return nothing
end
_second!(p, out, z, x) = (Bramble._run_bands!(p, _second_band!, out, z, x); nothing)

# A sweep over a `CartesianIndices` into a constant `v`, `Const` or its own shadow: it writes
# nothing else, so the derivative is exactly 0, also where the kernel's slope is infinite
# (gpena/Bramble.jl#1630). Under `CpuThreaded` the band is a `_FillBlock`, which holds `v`.
function _fill!(p, v, x)
    Bramble._sweep_for!(p, v, CartesianIndices((length(v),)), I -> 1 / x[I[1]])
    return nothing
end
function _constant_sweep_failures(policy)
    failures = String[]
    x0 = [1.0, 0.0, 3.0, 4.0, 5.0]
    for const_v in (true, false)
        v, d_x = zeros(5), zeros(5)
        Enzyme.autodiff(REVERSE, Const(_fill!), Const, Const(policy),
            const_v ? Const(v) : Duplicated(v, v), Duplicated(copy(x0), d_x))
        v == 1 ./ x0 && all(iszero, d_x) && continue
        push!(failures, "reverse, $(nameof(typeof(policy))), sweep into a constant, v \
            $(const_v ? "Const" : "its own shadow"): d_x = $d_x, v = $v")
    end
    return failures
end

# What `policy` gets wrong when `out` has no shadow and `z` and `x` have one
# (gpena/Bramble.jl#1640), a string each; empty when every derivative and primal is right.
# `out` is `Const`, or its own shadow, as runtime activity marks constant data. The mixed
# batches have one lane whose `z` and `x` are their own shadows too: that lane is dead and
# must write nothing, while the other is differentiated. Enzyme itself gets those wrong under
# `CpuSerial`, so this function is for the threaded policies. The calls with no shadow at all
# run the primal alone.
function no_shadow_out_failures(policy)
    n = 13
    rng = MersenneTwister(SEED)
    z0, x0 = randn(rng, n), randn(rng, n)
    seeds, tangents = ntuple(_ -> randn(rng, n), 2), ntuple(_ -> randn(rng, 2n), 2)
    function serial(v)
        z, x = v[1:n], v[(n + 1):end]
        _second!(CpuSerial(), similar(x), z, x)
        return z
    end
    v0 = [z0; x0]
    z1 = serial(v0)
    grads = map(s -> ForwardDiff.gradient(v -> dot(s, serial(v)), v0), seeds)
    pushed = map(t -> ForwardDiff.derivative(h -> serial(v0 .+ h .* t), 0.0), tangents)

    failures = String[]
    # Runs one call on fresh arrays, `annotate(z, x)` its annotations, and checks the primal.
    function run(label, mode, W, const_out, annotate)
        out, z, x = zeros(n), copy(z0), copy(x0)
        d_out = const_out ? Const(out) :
                W == 1 ? Duplicated(out, out) : BatchDuplicated(out, (out, out))
        Enzyme.autodiff(mode, Const(_second!), Const, Const(policy), d_out, annotate(z, x)...)
        out == x0 && x == x0 && !_differs(z, z1) || push!(failures, "$label: primal")
        return nothing
    end
    dup(a, ds) = length(ds) == 1 ? Duplicated(a, only(ds)) : BatchDuplicated(a, ds)
    name = nameof(typeof(policy))
    for const_out in (true, false), W in 1:2

        at = "$name, width $W, out $(const_out ? "Const" : "its own shadow")"
        d_z, d_x = map(copy, seeds[1:W]), ntuple(_ -> zeros(n), W)
        run("reverse, $at", REVERSE, W, const_out, (z, x) -> (dup(z, d_z), dup(x, d_x)))
        for w in 1:W
            _differs([d_z[w]; d_x[w]], grads[w]) && push!(failures, "reverse, $at: lane $w")
        end
        t_z, t_x = map(t -> t[1:n], tangents[1:W]), map(t -> t[(n + 1):end], tangents[1:W])
        run("forward, $at", FORWARD, W, const_out, (z, x) -> (dup(z, t_z), dup(x, t_x)))
        for w in 1:W
            _differs(t_z[w], pushed[w]) && push!(failures, "forward, $at: lane $w")
        end
    end
    for live in 1:2
        d_z, d_x = copy(seeds[1]), zeros(n)
        lanes(a, d) = live == 1 ? (d, a) : (a, d)
        at = "reverse, $name, lane $live alone live"
        run(at, REVERSE, 2, true,
            (z, x) -> (BatchDuplicated(z, lanes(z, d_z)), BatchDuplicated(x, lanes(x, d_x))))
        _differs([d_z; d_x], grads[1]) && push!(failures, at)
    end
    run("reverse, $name, no shadow", REVERSE, 1, true, (z, x) -> (Const(z), Const(x)))
    run("forward, $name, no shadow", FORWARD, 1, true, (z, x) -> (Const(z), Const(x)))
    return append!(failures, _constant_sweep_failures(policy))
end

# Bands whose `out` and an input are arrays over one vector `w` (gpena/Bramble.jl#1645). In
# the first both are views, disjoint, and every band reads the whole input through BLAS, whose
# adjoint adds into the input's shadow all at once. In the second the input covers `out` and
# one entry more: a band reads its own entries of `out` before it writes them, and every band
# reads the last entry. In the third `out` is `w` itself, of which the bands write the head,
# and the input a view of its tail.
@noinline function _dot_band!(out, x, c, n, b)
    for i in Bramble._band_range(Base.OneTo(length(out)), n, b)
        @inbounds out[i] = i * dot(c, x)
    end
    return nothing
end
@noinline function _overlap_band!(out, x, c, n, b)
    m = length(out)
    for i in Bramble._band_range(Base.OneTo(m), n, b)
        @inbounds out[i] = c[1] * x[i]^2 * x[m + 1]
    end
    return nothing
end
@noinline function _head_band!(out, x, c, m, n, b)
    for i in Bramble._band_range(Base.OneTo(m), n, b)
        @inbounds out[i] = i * dot(c, x)
    end
    return nothing
end
function _dot_views!(p, w, c, m)
    Bramble._run_bands!(p, _dot_band!, view(w, 1:m), view(w, (m + 1):length(w)), c)
    return nothing
end
function _overlap_views!(p, w, c, m)
    Bramble._run_bands!(p, _overlap_band!, view(w, 1:m), view(w, 1:(m + 1)), c)
    return nothing
end
function _whole_out!(p, w, c, m)
    Bramble._run_bands!(p, _head_band!, w, view(w, (m + 1):length(w)), c, m)
    return nothing
end

# How many of `reps` reverse passes of each band give a wrong gradient under `policy`, at
# batch widths 1 and 2, a string for each count that is not 0. The tasks race for the shared
# storage, so one pass can come out right by chance: with the storage shared, `CpuThreaded`,
# the policy that errs least, gets 36 of 50 passes of the first band wrong at width 1.
function view_failures(policy; reps = 50, m = 2000)
    rng = MersenneTwister(SEED)
    c = randn(rng, 8)
    failures = String[]
    for (band!, len) in ((_dot_views!, m + 8), (_overlap_views!, m + 1), (_whole_out!, m + 8))
        w0 = randn(rng, len)
        seeds = ntuple(_ -> randn(rng, len), 2)
        function serial(v)
            w = copy(v)
            band!(CpuSerial(), w, c, m)
            return w
        end
        refs = map(s -> ForwardDiff.gradient(v -> dot(s, serial(v)), w0), seeds)
        for W in 1:2
            wrong = count(1:reps) do _
                w, d_w = copy(w0), map(copy, seeds[1:W])
                Enzyme.autodiff(REVERSE, Const(band!), Const, Const(policy),
                    W == 1 ? Duplicated(w, only(d_w)) : BatchDuplicated(w, d_w), Const(c),
                    Const(m))
                any(map(_differs, d_w, refs[1:W]))
            end
            wrong == 0 || push!(failures, "$(nameof(typeof(policy))), $(nameof(band!)), \
                width $W: $wrong of $reps reverse passes wrong")
        end
    end
    return failures
end

# More bands than threads, so several share one copy of the shadows (`_tasks_reverse!`,
# ext/BrambleEnzymeExt/threaded_driver.jl). Each case has a band that reads what it
# overwrites, or an input over the written storage: a copy may be shared only while no band
# reads an entry another writes.
_many_bands!(::CpuSerial, f::F, n, args...) where {F} = Bramble._serial_bands!(f, n, args...)
_many_bands!(::CpuThreaded, f::F, n, args...) where {F} = Bramble._static_bands!(f, n, args...)
_many_bands!(::CpuThreadTeams, f::F, n, args...) where {F} = Bramble._team_bands!(f, n, args...)

const GRID = (23, 29)
const STEPS = cumsum(0.5 .+ rand(MersenneTwister(3), GRID[1]))

# A backward difference along the first axis from `u` into `out`, which may be one array:
# each line is walked away from the neighbour it reads.
@noinline function _inplace_difference_band!(out, u, h, dims, n, b)
    li = LinearIndices(dims)
    for j in Bramble._band_range(Base.OneTo(dims[2]), n, b)
        for i in dims[1]:-1:2
            @inbounds out[li[i, j]] = (u[li[i, j]] - u[li[i - 1, j]]) * h[i]
        end
        @inbounds out[li[1, j]] = 0
    end
    return nothing
end
# `β y` into two written arrays, `x` read across the band edges.
@noinline function _beta_band!(out, z, x, β, n, b)
    m = length(out)
    for i in Bramble._band_range(Base.OneTo(m), n, b)
        @inbounds z[i] = β[1] * z[i] + x[i] * x[mod1(i + 1, m)]
        @inbounds out[i] = β[1] * out[i] + z[i] * x[i]
    end
    return nothing
end

_average_first!(p, n, w, z, x, β) = _many_bands!(p, Bramble._avg_inplace!, n, w, GRID, Backward(), Val(1))
_average_last!(p, n, w, z, x, β) = _many_bands!(p, Bramble._avg_inplace!, n, w, GRID, Forward(), Val(2))
_difference_same!(p, n, w, z, x, β) = _many_bands!(p, _inplace_difference_band!, n, w, w, STEPS, GRID)
function _difference_view!(p, n, w, z, x, β)
    _many_bands!(p, _inplace_difference_band!, n, w, view(w, 1:length(w)), STEPS, GRID)
end
_beta_arrays!(p, n, w, z, x, β) = _many_bands!(p, _beta_band!, n, w, z, x, β)
# `β` by value, whose derivative is the sum of every band's.
_beta_scalar!(p, n, w, z, x, β) = _many_bands!(p, _beta_band!, n, w, z, x, β[1])
# The two written arrays and `x` as disjoint views of one vector.
function _beta_views!(p, n, w, z, x, β)
    m = length(w) ÷ 3
    _many_bands!(p, _beta_band!, n, view(w, 1:m), view(w, (m + 1):(2m)), view(w, (2m + 1):(3m)), β)
end
function _overlap_many!(p, n, w, z, x, β)
    m = length(w) - 1
    _many_bands!(p, _overlap_band!, n, view(w, 1:m), view(w, 1:(m + 1)), β)
end
_second_many!(p, n, w, z, x, β) = _many_bands!(p, _second_band!, n, w, z, x)

const SHARED_COPY_CASES = (_average_first!, _average_last!, _difference_same!,
    _difference_view!, _beta_arrays!, _beta_scalar!, _beta_views!, _overlap_many!,
    _second_many!)

# The cases whose reverse under `policy` differs from ForwardDiff's under `CpuSerial`, at
# batch widths 1 and 2, a string each. The parameters are the four arrays' values before the
# call, stacked, and the results their values after it. `_second_many!` also runs with `w`
# its own shadow, constant data that every band writes.
function shared_copy_failures(policy; nbands = 3 * Threads.nthreads() + 1)
    rng = MersenneTwister(SEED)
    N = prod(GRID)
    lens = (N, N, N, 1)
    cuts = cumsum((0, lens...))
    parts(v) = ntuple(k -> v[(cuts[k] + 1):cuts[k + 1]], 4)
    v0 = randn(rng, sum(lens))
    seeds = ntuple(_ -> randn(rng, length(v0)), 2)
    failures = String[]
    for band! in SHARED_COPY_CASES, idle in (false, true)

        idle && band! !== _second_many! && continue
        function serial(v)
            arrs = parts(v)
            band!(CpuSerial(), nbands, arrs...)
            return idle ? vcat(Base.tail(arrs)...) : vcat(arrs...)
        end
        first_seed = idle ? N + 1 : 1
        for W in 1:2
            arrs = parts(v0)
            ds = map(parts, seeds[1:W])
            anns = ntuple(4) do k
                a = arrs[k]
                shadows = ntuple(w -> idle && k == 1 ? a : ds[w][k], W)
                return W == 1 ? Duplicated(a, only(shadows)) : BatchDuplicated(a, shadows)
            end
            Enzyme.autodiff(REVERSE, Const(band!), Const, Const(policy), Const(nbands), anns...)
            wrong = count(1:W) do w
                ref = ForwardDiff.gradient(v -> dot(seeds[w][first_seed:end], serial(v)), v0)
                return _differs(vcat(ds[w]...)[first_seed:end], ref[first_seed:end])
            end
            at = "$(nameof(typeof(policy))), $(nameof(band!)), width $W, idle $idle"
            wrong == 0 || push!(failures, "$at: $wrong lanes wrong")
            reduce(vcat, arrs) == vcat(idle ? arrs[1] : Float64[], serial(v0)) ||
                push!(failures, "$at: primal")
        end
    end
    return failures
end

# The fused bands of the vector operators, `_fused_band!` and `_strain_band!`, which write
# `out` and every array of `more` (ext/BrambleEnzymeExt/threaded_driver.jl, `_more_outs`).
# `nothing` bands runs the policy's own `_run_bands!`, a number that many (`_many_bands!`).
# The four destinations `ds` and the two sources `us` have a point per entry of `g.dims`.
_fused_grid(dims) = (; dims, hs = map(m -> cumsum(0.5 .+ rand(MersenneTwister(m), m)), dims))
const FUSED_GRID = _fused_grid(GRID)

_fused_bands!(p, ::Nothing, f::F, args...) where {F} = Bramble._run_bands!(p, f, args...)
_fused_bands!(p, n::Int, f::F, args...) where {F} = _many_bands!(p, f, n, args...)

# Three destinations stored into, as a gradient does, or cleared and then added into, as a
# curl does. The fourth is not touched.
function _fused_terms(us, writers, g)
    h1, h2 = g.hs
    return ((Val(2), us[1], h2, Val(2), writers[1]), (Val(1), us[1], h1, Val(1), writers[2]),
        (Val(3), us[2], h2, Val(2), writers[1]))
end
function _fused_args(::Val{:store}, ds, us, g)
    return (Bramble._fused_band!, ds[1], (ds[2], ds[3]),
        _fused_terms(us, (Bramble._Store(), Bramble._Store()), g), g.dims, Backward(), Val(false))
end
function _fused_args(::Val{:add}, ds, us, g)
    writers = (Bramble._AddScaled(1), Bramble._AddScaled(-1))
    return (Bramble._fused_band!, ds[1], (ds[2], ds[3]), _fused_terms(us, writers, g), g.dims,
        Forward(), Val(true))
end
function _fused_args(::Val{:strain}, ds, us, g)
    return (Bramble._strain_band!, ds[1], (ds[2], ds[3], ds[4]), us, g.hs, g.dims, Backward())
end

# Where the six arrays lie: each a vector of its own, the destinations in one vector, all six
# in one, and the last three destinations in one with the sources, which leaves `out` alone.
const FUSED_LAYOUTS = (own = (1, 1, 1, 1, 1, 1), parent = (4, 1, 1), whole = (6,), more = (1, 5))
function _fused_pieces(v, ::Val{m}) where {m}
    N = length(v) ÷ m
    return ntuple(j -> view(v, ((j - 1) * N + 1):(j * N)), Val(m))
end
_fused_arrays(::Val{:own}, a) = (a[1:4], a[5:6])
_fused_arrays(::Val{:parent}, a) = (_fused_pieces(a[1], Val(4)), a[2:3])
function _fused_arrays(::Val{:whole}, a)
    d1, d2, d3, d4, u, v = _fused_pieces(a[1], Val(6))
    return ((d1, d2, d3, d4), (u, v))
end
function _fused_arrays(::Val{:more}, a)
    d2, d3, d4, u, v = _fused_pieces(a[2], Val(5))
    return ((a[1], d2, d3, d4), (u, v))
end
function _fused_sweep!(p, n, op, layout, g, a...)
    ds, us = _fused_arrays(layout, a)
    f, args... = _fused_args(op, ds, us, g)
    _fused_bands!(p, n, f, args...)
    return nothing
end

# The operators and layouts whose reverse under `policy` differs from ForwardDiff's under
# `CpuSerial`, a string each: at batch widths 1 and 2, and at width 2 with one lane's shadows
# all their own primals, as runtime activity marks constant data. That lane is dead and must
# write nothing. The primal is checked too.
function fused_band_failures(policy; nbands = 3 * Threads.nthreads() + 1)
    failures = String[]
    rng = MersenneTwister(SEED)
    N = prod(GRID)
    v0 = randn(rng, 6N)
    seeds = ntuple(_ -> randn(rng, 6N), 2)
    for op in (:store, :add, :strain), (layout, lens) in pairs(FUSED_LAYOUTS)

        cuts = N .* cumsum((0, lens...))
        parts(v) = ntuple(k -> v[(cuts[k] + 1):cuts[k + 1]], length(lens))
        function serial(v)
            a = parts(v)
            _fused_sweep!(CpuSerial(), nothing, Val(op), Val(layout), FUSED_GRID, a...)
            return vcat(a...)
        end
        v1 = serial(v0)
        refs = map(s -> ForwardDiff.gradient(v -> dot(s, serial(v)), v0), seeds)
        for n in (nothing, nbands), lanes in ((1,), (1, 2), (0, 1), (1, 0))

            at = "$(nameof(typeof(policy))), $op, $layout, bands $n, lanes $lanes"
            a = parts(v0)
            ds = map(w -> w == 0 ? a : parts(seeds[w]), lanes)
            anns = ntuple(length(lens)) do k
                length(lanes) == 1 ? Duplicated(a[k], ds[1][k]) :
                BatchDuplicated(a[k], map(d -> d[k], ds))
            end
            _fused_reverse!(policy, n, op, layout, FUSED_GRID, anns)
            vcat(a...) == v1 || push!(failures, "$at: primal")
            for (w, d) in zip(lanes, ds)
                w == 0 || !_differs(vcat(d...), refs[w]) || push!(failures, "$at: lane $w")
            end
        end
    end
    return append!(failures, _fused_bytes_failures(policy))
end
function _fused_reverse!(policy, n, op, layout, g, anns)
    Enzyme.autodiff(REVERSE, Const(_fused_sweep!), Const, Const(policy), Const(n), Const(Val(op)),
        Const(Val(layout)), Const(g), anns...)
    return nothing
end

# The bytes of a reverse with separate arrays, in grids: a copy of every array for the
# replay, one of each source for every thread and for the snapshot, and one grid for all
# else. Copies of the arrays of `more` would take as many again as the sources' or more.
function _fused_bytes_failures(policy; dims = (161, 163))
    failures = String[]
    g = _fused_grid(dims)
    for op in (:store, :add, :strain)
        anns = ntuple(_ -> Duplicated(randn(prod(dims)), randn(prod(dims))), 6)
        reverse!() = _fused_reverse!(policy, nothing, op, :own, g, anns)
        reverse!()
        grids = minimum(@allocated(reverse!()) for _ in 1:5) / (8 * prod(dims))
        limit = 6 + 2 * (Threads.nthreads() + 1) + 1
        grids <= limit || push!(failures,
            "$(nameof(typeof(policy))), $op: allocates $grids grids, limit $limit")
    end
    return failures
end

# What `_lane_keep` names as written and what each task's copies then share, for the inputs of
# both hooks, a string for each wrong answer. Two tasks sharing an input race for the points
# at the band edges alone, and 50 gradients in a row came out right, so this reads the copies
# themselves.
function fused_keep_failures()
    X = Base.get_extension(Bramble, :BrambleEnzymeExt)
    failures = String[]
    grid() = randn(prod(GRID))
    dup(a, d) = a isa Tuple || a isa AbstractArray ? Duplicated(a, d) : Const(a)
    # A hook's inputs: `anns` holds what follows the kernel `f`, `out` and `more` first.
    hooks = (bands = (f, anns) -> (Const(f), Const(4), anns...),
        run = (f, anns) -> (Const(CpuThreadTeams()), Const(f), anns...))
    named(hook, ins, w) = X._lane_keep(Val(hook), ins, w)
    # Whether `keep` holds exactly the arrays `want`, in any order.
    same(keep, want) = keep !== nothing && length(keep) == length(want) &&
                       all(d -> any(o -> o === d, keep), want)
    for (hook, inputs) in pairs(hooks), op in (:store, :strain)

        # Which storage the copies share, by layout: that of the written arrays, unless a
        # source lies over it.
        for (layout, shared) in pairs((own = 1:4, parent = 1:4, whole = 1:0, more = 1:1))
            a, d = ntuple(2) do _
                map(m -> randn(m * prod(GRID)), FUSED_LAYOUTS[layout])
            end
            (ds, us), (d_ds, d_us) = _fused_arrays(Val(layout), a), _fused_arrays(Val(layout), d)
            f, args... = _fused_args(Val(op), ds, us, FUSED_GRID)
            _, d_args... = _fused_args(Val(op), d_ds, d_us, FUSED_GRID)
            ins = inputs(f, map(dup, args, d_args))
            at = "$hook, $op, $layout"
            keep = named(hook, ins, 1)
            same(keep, (d_args[1], d_args[2]...)) || push!(failures, "$at: named as written")
            copies = ntuple(2) do _
                Bramble._seed_shadows(map(i -> X._shadow(i, 1), ins), map(i -> i.val, ins), keep)
            end
            sources(c) = op === :strain ? c[5] : (c[5][1][2], c[5][3][2])
            for (k, x) in enumerate((d_args[1], d_args[2]...))
                roots = map(c -> Bramble._root((c[3], c[4]...)[k]), copies)
                all(r -> (r === Bramble._root(x)) == (k in shared), roots) ||
                    push!(failures, "$at: destination $k")
            end
            for (k, x) in enumerate(d_us)
                r1, r2 = map(c -> Bramble._root(sources(c)[k]), copies)
                r1 !== r2 && r1 !== Bramble._root(x) && r2 !== Bramble._root(x) ||
                    push!(failures, "$at: source $k shared")
            end
        end

        # Entries with no shadow of their own.
        f = op === :store ? Bramble._fused_band! : Bramble._strain_band!
        out, d_out, d_x = grid(), grid(), grid()
        more, d_more = ntuple(_ -> grid(), 3), ntuple(_ -> grid(), 3)
        half = (d_more[1], more[2], d_more[3])
        views, d_views = map(x -> view(x, 1:9), more), map(x -> view(x, 1:9), half)
        x = Duplicated(grid(), d_x)
        O, M = Duplicated(out, d_out), Duplicated(more, d_more)
        cases = (("all", (O, M, x), (d_out, d_more...)),
            ("more Const", (O, Const(more), x), (d_out,)),
            ("more its own shadow", (O, Duplicated(more, more), x), (d_out,)),
            ("an entry its own shadow", (O, Duplicated(more, half), x), (d_out, half[1], half[3])),
            ("a view its own shadow", (O, Duplicated(views, d_views), x),
                (d_out, d_views[1], d_views[3])),
            ("out Const", (Const(out), M, x), d_more),
            ("out its own shadow", (Duplicated(out, out), M, x), d_more),
            ("no more", (O, Const(()), x), (d_out,)))
        for (at, anns, want) in cases
            same(named(hook, inputs(f, anns), 1), want) || push!(failures, "$hook, $op: $at")
        end
        # Lane 1 is dead, lane 2 live.
        dead = (BatchDuplicated(out, (out, d_out)), BatchDuplicated(more, (more, d_more)),
            BatchDuplicated(x.val, (x.val, d_x)))
        named(hook, inputs(f, dead), 1) === nothing || push!(failures, "$hook, $op: dead lane")
        same(named(hook, inputs(f, dead), 2), (d_out, d_more...)) ||
            push!(failures, "$hook, $op: lane beside a dead one")
        # Another kernel may read the tuple after `out`.
        same(named(hook, inputs(_second_band!, (O, M, x)), 1), (d_out,)) ||
            push!(failures, "$hook, $op: another kernel's tuple of arrays")
    end
    return failures
end

# A load's reverse under `policy` against `CpuSerial`'s, a string for each kind of sweep
# whose gradient differs or that allocates too much (gpena/Bramble.jl#1612). `v` alone is
# swept by bands, `D₋ᵧ(v)` by the colour runner. The limit is 3 times serial's bytes at 2
# threads and one more for each further thread, whose tasks have shadow copies of their own;
# with a tape for each grid point both sweeps took 10 times and more. The least of five calls
# leaves out what the first ones compile.
const LOAD_COEFS = [0.8, 0.7]
const LOAD_DIMS = (321, 321)
_band_load(u, v) = innerₕ(u, v)
_colour_load(u, v) = innerₕ(u, D₋ᵧ(v))
function _load_case(policy, load::L) where {L}
    Ω = domain(interval(0.0, 1.0) × interval(0.0, 1.0))
    Bramble._seed_mesh1d_rng!(1)
    W = try
        gridspace(mesh(Ω, LOAD_DIMS, (false, false); backend = backend(; policy)))
    finally
        Bramble._unseed_mesh1d_rng!()
    end
    B = randn(MersenneTwister(SEED), Bramble.ndofs(W), length(LOAD_COEFS))
    return function (p)
        u = element(W, eltype(p))
        parent(u) .= B * p
        return sum(abs2, assemble(form(W, v -> load(u, v))))
    end
end
_load_gradient(f::F) where {F} = Enzyme.gradient(REVERSE, Const(f), LOAD_COEFS)[1]
function _load_bytes(f::F) where {F}
    _load_gradient(f)
    return minimum(@allocated(_load_gradient(f)) for _ in 1:5)
end
function load_reverse_failures(policy; limit = 1 + Threads.nthreads())
    failures = String[]
    for load in (_band_load, _colour_load)
        serial, threaded = _load_case(CpuSerial(), load), _load_case(policy, load)
        at = "$(nameof(typeof(policy))), $(nameof(load))"
        _differs(_load_gradient(threaded), _load_gradient(serial)) &&
            push!(failures, "$at: gradient")
        ratio = _load_bytes(threaded) / _load_bytes(serial)
        ratio <= limit || push!(failures, "$at: $ratio times serial's bytes, limit $limit")
    end
    return failures
end

end # module
