module ExtEnzymeUpstreamPinsTests

# Pins on the upstream bugs that shape Bramble's Enzyme workarounds. Each pin is a
# `@test_broken`: while the bug stands it records Broken, and the day an upstream release
# fixes it the pin reports an Unexpected Pass and the Weekly `ad` run fails. That failure
# means "re-probe this workaround", not "remove it": revert the workaround in a scratch
# worktree, run the test file that pinned it, and only then delete it and its pin
# (.claude/skills/bramble-code-review/upstream-workarounds.md).
#
# Three kinds of pin:
#
# - A revert pin runs Bramble in a child process with one workaround undone at load time,
#   and checks the call that needed it. It flips only when Bramble itself no longer needs
#   the workaround. A bare reproducer passing is not enough: the bare `Threads.@threads`
#   loop passed on Enzyme 0.13.219 while Bramble's own entries still aborted.
# - A bare pin runs an upstream reproducer with no Bramble in it, the one an upstream issue
#   quotes.
# - A limit pin has no workaround to revert: it runs a Bramble case that crashes today as a
#   `@test_broken`, and the same case with the upstream limit raised as a plain `@test`,
#   which keeps the pin from passing for the wrong reason.
#
# A revert pin redefines one method inside `Bramble`, changing only the annotation or the
# signature the workaround added; each names the line it copies. The child prints
# `PIN_REPLACED true` once the redefinition replaced the method (a redefinition that adds
# a method instead would leave the workaround in force and the pin would pass for the
# wrong reason), and `PIN_OK true` when the derivative matches ForwardDiff. A crash prints
# neither.
#
# Enzyme is not in test/Project.toml: load it first, through a temporary environment
# (test/ext/enzyme_policy_cases.jl says how). Without it the file runs nothing, and with it
# the file runs only as its own `ENZYME_FILES` child.

using Test
using Bramble
using Polyester
using ..TestUtils: _have, TEST_FILE

const RUN_ENZYME = _have(:Enzyme) && TEST_FILE == "ext/enzyme_upstream_pins.jl"
RUN_ENZYME && @eval using Enzyme

const TOL = 1e-8

# The child's preamble: Enzyme through a temporary environment, as this process loads it.
const _PREAMBLE = """
    _e = mktempdir()
    write(joinpath(_e, "Project.toml"), "[deps]\\nEnzyme = \\"7da242da-08ed-463a-9acd-ee780be4f1d9\\"\\n")
    push!(LOAD_PATH, _e)
    using Bramble, Enzyme, ForwardDiff, LinearAlgebra, SparseArrays
    import DifferentiationInterface as DI
    _relerr(g, ref) = maximum(abs, g .- ref) / maximum(abs, ref)
    _replaced(ok) = (println("PIN_REPLACED ", ok); flush(stdout))
    _report(ok, detail) = (println("PIN_OK ", ok, " ", detail); flush(stdout))
    function _ghost_mesh(pol, ns)
        Bramble._seed_mesh1d_rng!(11)
        be = backend(vector_type = Vector{Float64},
            matrix_type = SparseMatrixCSC{Float64, Int}, policy = pol)
        Ω = mesh(domain(interval(0.0, 1.0) × interval(0.0, 2.0)), ns, (false, false);
            backend = be)
        Bramble._unseed_mesh1d_rng!()
        return Ω
    end
    """

# The child of `_pin`: its process, finished, and its stdout and stderr.
function _pin_run(script; threads = 1, check_bounds = nothing)
    bounds = check_bounds === nothing ? `` : `--check-bounds=$check_bounds`
    cmd = `$(Base.julia_cmd()) $bounds --startup-file=no --project=$(Base.active_project()) --threads=$threads -e $(_PREAMBLE * script)`
    out = IOBuffer()
    proc = run(pipeline(ignorestatus(cmd); stdout = out, stderr = out))
    return proc, String(take!(out))
end

# Runs `script` after the preamble in a child process of `threads` threads, with this
# process's flags, then `--check-bounds=$check_bounds` when given (the last flag wins).
# Returns whether the child exited cleanly, whether it replaced the method, and whether the
# derivative matched.
function _pin(script; threads = 1, check_bounds = nothing)
    proc, text = _pin_run(script; threads, check_bounds)
    # A crash leaves `exitcode` at 0 and sets `termsignal`: `success` reads both.
    replaced = occursin("PIN_REPLACED true", text)
    ok = success(proc) && occursin("PIN_OK true", text)
    replaced || @warn "pin child did not replace its method" tail = last(text, 2000)
    return replaced, ok
end

# --- Revert pins ------------------------------------------------------------------------ #

# gpena/Bramble.jl#1168, fixed in Bramble (gpena/Bramble.jl#1338): not a pin, a plain test
# of src/assembly/matrix_free_threaded.jl's own `_mf_run_bands!(::Union{CpuThreaded,
# CpuThreadTeams}, ...)`, which is `@inline`. Enzyme's reverse derivative of a matrix-free
# product with respect to `c` in `c * inner₊(∇ₕ(u), ∇ₕ(v))` was zero once that method
# inlined: `_mf_plan` is marked inactive, its plan held the form by value, and after
# `_mf_product!`'s `plan.form === a` the compiler read the form's fields from the plan
# (docs/notes/internals/ad_reductions/1168_inactive_plan_alias.md). The plan now keeps only
# the form's identity. The child prints `PIN_REPLACED true` when the method it differentiates
# through is the inlined one, nothing having been redefined.
const _MF_INLINE = raw"""
    m = which(Bramble._mf_run_bands!, Tuple{Bramble.CpuThreaded, Bramble.ActionSink,
        Bramble.BilinearForm, Any, Int, Nothing})
    _replaced(Base.uncompressed_ir(m).inlining == 1)
    W = gridspace(_ghost_mesh(Parallel(), (9, 9)))
    x = [sin(i) for i in 1:ndofs(W)]
    z = [cos(i) for i in 1:ndofs(W)]
    function f(c)
        op = matrix_free_operator(form(W, W, (u, v) -> c[1] * inner₊(∇ₕ(u), ∇ₕ(v))))
        y = zeros(eltype(c), ndofs(W))
        mul!(y, op, x)
        return dot(y, z)
    end
    ref = f([1.0])
    g = only(Enzyme.gradient(set_runtime_activity(Enzyme.Reverse), Enzyme.Const(f), [0.7]))
    _report(abs(g[1] - ref) <= 1e-8 * abs(ref), "enzyme=$(g[1]) exact=$ref")
    """

# gpena/Bramble.jl#1159: `form(Vₕ::GhostGridSpace, f::F) where {F}` in
# src/assembly/ghost_form_construction.jl specialises on `f`. Unspecialised, Enzyme's forward mode
# reaches it through `runtime_generic_fwd`, whose shadow of the captured space has NULL
# fields, and the process dies (signal 11, in `Rₕ` lowering the source). The captured space
# sits past Enzyme's 512-byte type-analysis offset in the closure; the bare pin
# `_BARE_TYPE_OFFSET` below reproduces that without Bramble.
const _GHOST_FORM_UNSPECIALISED = raw"""
    n0 = length(methods(Bramble.form))
    @eval Bramble function form(Vₕ::GhostGridSpace, f)
        Vₕ.rows.trial_only && _throw_polygon_trial_as_test()
        _check_ghost_host(Vₕ)
        return _ghost_linear_form(Vₕ, form(padded_space(Vₕ), f))
    end
    _replaced(length(methods(Bramble.form)) == n0)
    # A top-level loop, as the user's script of #1159: `f` closes over loop locals. Over
    # globals instead, the gradient is exact.
    for pol in (Serial(),)
        C = constrained(gridspace(_ghost_mesh(pol, (7, 6)); ghosts = (:xmin, :xmax, :ymax)),
            u -> (:xmin => ∂ₙ(u) => 0.0, :xmax => 2.0 * u + ∂ₙ(u) => 1.0,
                :ymin => u => 0.0, :ymax => ∂ₙ(u) => 1.0))
        A = form(C, C, (U, V) -> innerₕ(U, V))
        f = p -> (l = form(C, v -> innerₕ(x -> p[1] * (1.0 + x[1]) + p[2], v));
        (_, F) = assemble(A, l);
        p[3] * sum(F) + sum(abs2, F))
        p0 = [0.5 + 0.3 * sin(k) for k in 1:3]
        ref = DI.gradient(f, DI.AutoForwardDiff(), p0)
        ad = DI.AutoEnzyme(; mode = set_runtime_activity(Enzyme.Forward), function_annotation = Enzyme.Const)
        g = DI.gradient(f, ad, p0)
        _report(_relerr(g, ref) <= 1e-8, "relerr=$(_relerr(g, ref))")
    end
    """

# gpena/Bramble.jl#1226: `_composite_relations` in src/assembly/ghost_relations.jl is
# `@inline`. Kept a call, Enzyme's forward mode gives the data of the third and fourth of
# four tractions a tangent equal to their value, a wrong gradient with no error (4.5 and 4.3
# for a derivative of 4.0 on Enzyme 0.13.221). The cells are slots 3 and 4 of `_TractionsX`
# in test/ext/enzyme_relations_corner.jl, callable structs as there. Written as a closure,
# the same relations give the right tangent. Slots 3 and 4 put their datum past Enzyme's
# 512-byte type-analysis offset; the bare pin `_rel_slot` below reproduces that without
# Bramble.
const _COMPOSITE_RELATIONS_CALL = raw"""
    n0 = length(methods(Bramble._composite_relations))
    @eval Bramble @noinline function _composite_relations(Gs::Tuple, out)
        pairs = _relation_pairs(out)
        isempty(pairs) && _throw_relation_shape(out)
        keys = map(p -> _pair_key(Val(dim(first(Gs))), p, true), pairs)
        rels = _parse_in_order(p -> _composite_relation(Gs, p), pairs) do r, i
            _is_dirichlet(r) && any(j -> keys[j] == keys[i], 1:(i - 1)) &&
                _throw_facet_twice(r.name, true, r.c)
            return nothing
        end
        key(r) = (r.c, r.d, r.s, _is_dirichlet(r))
        return _with_components(rels, _attach_relations(collect(map(key, rels)), length(Gs)))
    end
    _replaced(length(methods(Bramble._composite_relations)) == n0)
    _kt(i, j, λ) = [λ * (i == d) * (j == e) + 0.5 * ((i == j) * (d == e) + (i == e) * (j == d))
                    for d in 1:2, e in 1:2]
    _t(u, i) = ∂ₙ(u(1); K = _kt(i, 1, 2.0)) + ∂ₙ(u(2); K = _kt(i, 2, 2.0))
    struct _TractionsX end
    function (::_TractionsX)(β)
        u -> (:xmin => β * u(1) + _t(u, 1) => 1.0,
            :xmin => β * u(2) + _t(u, 2) => 0.2, :ymin => β * u(1) + _t(u, 1) => 0.5,
            :ymin => β * u(2) + _t(u, 2) => 0.3)
    end
    @noinline _scalar_and_datum(r) = ([r.op.ops[1][1].left_op.scalar], [r.data])
    struct _SlotLoss{K, G, P}
        Gs::G
        P::P
    end
    _SlotLoss{K}(Gs, P) where {K} = _SlotLoss{K, typeof(Gs), typeof(P)}(Gs, P)
    function (f::_SlotLoss{K})(p) where {K}
        r = Bramble._composite_relations(f.Gs, _TractionsX()(p[1])(Bramble.trial_function(f.P)))[K]
        x, y = _scalar_and_datum(r)
        return sum(abs2, x) + sum(y)
    end
    Wb = gridspace(_ghost_mesh(Serial(), (7, 6)); ghosts = :boundary)
    Gs = map(((C, _, _),) -> mesh(C), Bramble._padded_leaves(Wb × Wb))
    P = Bramble.padded_space(Wb × Wb)
    ad = DI.AutoEnzyme(; mode = set_runtime_activity(Enzyme.Forward), function_annotation = Enzyme.Const)
    errs = map(3:4) do k
        f = _SlotLoss{k}(Gs, P)
        return _relerr(DI.gradient(f, ad, [2.0]), DI.gradient(f, DI.AutoForwardDiff(), [2.0]))
    end
    _report(maximum(errs) <= 1e-8, "relerr in slots 3 and 4: $errs")
    """

# gpena/Bramble.jl#1180: `_relation_rows(P, comps::Tuple, rels::Tuple; onesided)` in
# src/assembly/ghost_relation_rows.jl reserves the room of its `rows`, `cols` and `vals`
# before the first `push!`. Without that, the pushes of a one-sided corner of tractions grow
# `vals`, and Enzyme's reverse derivative of `constrained` on a composite with `λ` in the
# operators' `K` comes out wrong (-796.5 against ForwardDiff's 648.4 on Enzyme 0.13.221).
# The bare pin `_four_pushes` below reproduces that without Bramble. Copied from that
# method, the reserve removed.
const _RELATION_ROWS_UNRESERVED = raw"""
    n0 = length(methods(Bramble._relation_rows))
    @eval Bramble function _relation_rows(P, comps::Tuple, rels::Tuple; onesided = ())
        T = eltype(P)
        isempty(rels) && return spzeros(T, 0, ndofs(P)), T[], Tuple{Int, Int}[], Int[]
        ghosts, rel = Tuple{Int, Int}[], Int[]
        keys = map(r -> (r.c, r.d, r.s), rels)
        _relation_ghosts!(ghosts, rel, comps, keys)
        blocks = map(r -> _assemble_relation(P, r), rels)
        rows, cols, vals = Int[], Int[], promote_type(map(x -> eltype(first(x)), blocks)...)[]
        Tb = promote_type(eltype(vals), map(x -> eltype(last(x)), blocks)...)
        b = fill!(Vector{Tb}(undef, length(ghosts)), zero(Tb))
        for (k, (c, g)) in enumerate(ghosts)
            Rt, bF = blocks[rel[k]]
            I, i = _ghost_column(comps, c, g)
            start = length(rows) + 1
            for q in nzrange(Rt, i)
                push!(rows, k)
                push!(cols, rowvals(Rt)[q])
                push!(vals, nonzeros(Rt)[q])
            end
            _, d, s = keys[rel[k]]
            _facet_name(d, s) in onesided &&
                _one_sided_corner!(rows, cols, vals, start, k, comps, I, d, onesided)
            b[k] = bF[i]
        end
        return sparse(rows, cols, vals, length(ghosts), ndofs(P)), b, ghosts, rel
    end
    _replaced(length(methods(Bramble._relation_rows)) == n0)
    _kt(i, j, λ) = [λ * (i == d) * (j == e) + 0.5 * ((i == j) * (d == e) + (i == e) * (j == d))
                    for d in 1:2, e in 1:2]
    _trac(u, i, λ) = ∂ₙ(u(1); K = _kt(i, 1, λ)) + ∂ₙ(u(2); K = _kt(i, 2, λ))
    _clamped(F, u) = (F => u(1) => 0.0, F => u(2) => 0.0, F => ∂ₙₙ(u(1)) => 0.0,
        F => ∂ₙₙ(u(2)) => 0.0)
    Wb = gridspace(_ghost_mesh(Serial(), (7, 6)); ghosts = :boundary)
    function f(p)
        λ, β = p[1], 0.0
        C = constrained(Wb × Wb,
            u -> (:xmin => β * u(1) + _trac(u, 1, λ) => 1.0,
                :xmin => _trac(u, 2, λ) => 0.0, :ymin => _trac(u, 1, λ) => 0.0,
                :ymin => β * u(2) + _trac(u, 2, λ) => 0.3, _clamped(:xmax, u)...,
                _clamped(:ymax, u)...))
        E, d = Bramble.closure(C)
        return sum(abs2, nonzeros(E)) + sum(abs2, d)
    end
    ref = DI.gradient(f, DI.AutoForwardDiff(), [2.0])
    ad = DI.AutoEnzyme(; mode = set_runtime_activity(Enzyme.Reverse), function_annotation = Enzyme.Const)
    g = DI.gradient(f, ad, [2.0])
    _report(_relerr(g, ref) <= 1e-8, "enzyme=$g forwarddiff=$ref")
    """

# gpena/Bramble.jl#1434: nothing to revert. Forward mode through the residual of a ghost
# semidiscretisation ends the process (signal 11, in `_lift_affine!`) when the closure's call
# `sd(du, B * p, nothing, 0.7)` is dynamic, here because `n` is reassigned after the capture
# and so boxed. `sd` is 1640 bytes: past byte 512 the type analysis gives the shadow that
# `runtime_generic_fwd` builds for the call NULL where the space and the constraints sit
# (EnzymeAD/Enzyme.jl#4142, the cause of #1159 and #1226). Inferred, the call is exact.
# A user today keeps the call to the semidiscretisation inferred (no reassigned captures; a
# function that returns the closure) or raises `Enzyme.API.maxtypeoffset!`. The control
# runs the same script after `maxtypeoffset!(4096)` and must match ForwardDiff, so a script
# that dies of a typo fails it. The child prints `PIN_REPLACED true` once its setup ran,
# just before the Enzyme call. Copied from
# docs/notes/internals/ad_reductions/1434_ghost_residual_forward.jl, which says more.
const _GHOST_RESIDUAL_DYNAMIC = raw"""
    rels(u) = (:xmin => ∂ₙ(u) => 0.0, :xmax => u + ∂ₙ(u) => (x, t) -> t * x[2],
        :ymin => u => (x, t) -> sin(t) * x[1], :ymax => ∂ₙ(u) => 1.0)
    function boxed_residual()
        C = constrained(gridspace(_ghost_mesh(Serial(), (12, 13)); ghosts = (:xmin, :xmax, :ymax)),
            rels)
        sd = semidiscretize(form(C, C, (u, v) -> innerₕ(-Δₕ(u), v)),
            form(C, v -> innerₕ(x -> 1.0 + x[1], v)))
        n = Bramble.ndofs(C)
        B = [sin(i + 3j) for i in 1:n, j in 1:4]
        g = p -> (du = zeros(eltype(p), n); sd(du, B * p, nothing, 0.7); sum(abs2, du))
        n = n + 0
        return g
    end
    x = [0.5 + 0.3 * sin(k) for k in 1:4]
    g = boxed_residual()
    ref = ForwardDiff.gradient(g, x)
    _replaced(true)
    got = only(Enzyme.gradient(set_runtime_activity(Enzyme.Forward), Enzyme.Const(g), x))
    _report(_relerr(got, ref) <= 1e-8, "relerr=$(_relerr(got, ref))")
    """

# gpena/Bramble.jl#1537, nothing to revert. Enzyme reverse returns a zero gradient, with no
# error, for a form whose terms a `sum` collects from a generator over two indices. The
# derivative is gone in Enzyme's `sum` over a generator of `Iterators.product`, before `form`
# runs, under every policy. The expression alone, with no `form`, already loses it. Forward
# mode is exact. One index (`for k in 1:9`), a loop, or the terms written out are exact. A
# user today sums over one index, which is what the control below runs; it must match
# ForwardDiff, so a script that dies of a typo fails it. The child prints `PIN_REPLACED true`
# once its setup ran, just before the Enzyme call. Both run with `--check-bounds=auto`: under
# the `yes` this file inherits, Enzyme stops with an `EnzymeInternalError` on the one-index
# form, and on a loop over the same terms (gpena/Bramble.jl#1544). A pin that cannot tell
# that from the zero gradient would pass for the wrong reason. The `auto` override stays
# until the testset "one-index, check-bounds=yes" of #1544 turns into an
# Unexpected Pass; then drop it from both #1537 pins in the same change. Copied from
# docs/notes/internals/ad_reductions/1537_product_generator.md, which says more.
const _BLOCK_GENERATOR_PRODUCT = raw"""
    W = gridspace(_ghost_mesh(Serial(), (9, 8)), Val(3))
    f(p) = sum(abs2, nonzeros(assemble(form(W, W,
        (u, v) -> sum(p[i + 3(j - 1)] * innerₕ(u(i), v(j)) for i in 1:3, j in 1:3)))))
    x = collect(0.1:0.1:0.9)
    ref = ForwardDiff.gradient(f, x)
    _replaced(true)
    got = only(Enzyme.gradient(set_runtime_activity(Enzyme.Reverse), Enzyme.Const(f), x))
    _report(_relerr(got, ref) <= 1e-10, "relerr=$(_relerr(got, ref))")
    """
const _BLOCK_GENERATOR_ONE_INDEX = raw"""
    W = gridspace(_ghost_mesh(Serial(), (9, 8)), Val(3))
    f(p) = sum(abs2, nonzeros(assemble(form(W, W,
        (u, v) -> sum(p[k] * innerₕ(u(mod1(k, 3)), v(cld(k, 3))) for k in 1:9)))))
    x = collect(0.1:0.1:0.9)
    ref = ForwardDiff.gradient(f, x)
    _replaced(true)
    got = only(Enzyme.gradient(set_runtime_activity(Enzyme.Reverse), Enzyme.Const(f), x))
    _report(_relerr(got, ref) <= 1e-10, "relerr=$(_relerr(got, ref))")
    """

# gpena/Bramble.jl#1544 (EnzymeAD/Enzyme.jl#3953), nothing to revert. Under
# `--check-bounds=yes` Enzyme reverse stops with an `EnzymeInternalError`, "Illegal GC setup
# in which rerooting is required", while compiling `assemble` of a form with eight scaled
# terms (seven on a composite space); seven terms on a scalar space are exact. Julia's
# default `auto` is unaffected: the `auto` control of `_BLOCK_GENERATOR_ONE_INDEX` in the
# #1537 testset runs the same script and matches ForwardDiff, so the flag is the only
# difference. The script is that one, with nine terms; the child runs it through `_pin`, so
# the flag is explicit and a failed compile cannot take this file's own process down. Each
# failing compile writes about 500 MB of `Could not find use of stored value` warnings, so
# `_QUIET` silences them before the first Enzyme call. Copied from
# docs/notes/internals/ad_reductions/1544_check_bounds.md, which says more.
const _QUIET = "Base.CoreLogging.disable_logging(Base.CoreLogging.Warn)\n"

# Bare reproducer of #1159, in a child because it segfaults: a closure captures a struct
# placed past byte 512, where Enzyme's type analysis stops (`maxtypeoffset`), and a dynamic
# call reads a mutable object through it. Copied from
# docs/notes/internals/ad_reductions/1159_ghost_form_segfault.jl, which says more. Nothing is
# redefined, so the child reports the replacement as done.
const _BARE_TYPE_OFFSET = raw"""
    _replaced(true)
    mutable struct _Points
        x::Vector{Float64}
        version::Int
    end
    struct _Space
        m::_Points
    end
    struct _Form{S, F}
        s::S
        f::F
    end
    struct _Padded{F}
        pad::NTuple{84, Float64}
        form::F
    end
    _mk(S::_Space, @nospecialize(f)) = _Form(S, f)
    _asm(A::_Padded, l::_Form) = sum(A.form.f, A.form.s.m.x) + sum(l.f, l.s.m.x)
    let S = _Space(_Points(collect(0.0:0.25:1.0), 0))
        A = _Padded(ntuple(_ -> 0.0, 84), _Form(_Space(_Points(collect(0.0:0.25:1.0), 0)), x -> 1.0))
        f = p -> (l = Base.inferencebarrier(_mk)(S, x -> p[1] * x);
        Base.inferencebarrier(_asm)(A, l)^2)
        g = only(Enzyme.gradient(set_runtime_activity(Enzyme.Forward), Enzyme.Const(f), [0.7]))
        exact = 2 * (5 + 0.7 * 2.5) * 2.5
        _report(abs(g[1] - exact) <= 1e-8 * exact, "enzyme=$(g[1]) exact=$exact")
    end
    """

# gpena/Bramble.jl#1657 (EnzymeAD/Enzyme.jl#4422), with no Bramble in it. Enzyme reverse
# leaves 56 of the 60 shadow entries of a 4×3×5 array after a `@simd` loop over its
# `CartesianIndices` stores a constant into it, with no error. The control, the same loop
# without `@simd`, leaves none, as it should. Both run with `--check-bounds=auto`: under the
# `yes` of `Pkg.test`, `@inbounds` is ignored, the `@simd` loop is exact too, and the pin
# would report a fix that is not there. Bramble zeroes such slices in `_zero_slice!`
# (src/operators/difference_engine.jl). Copied from
# docs/notes/internals/ad_reductions/1657_simd_constant_store.jl; the .md beside it says more.
const _ZERO_SHADOW = raw"""
    function left(f!)
        out = rand(4, 3, 5)
        d_out = one.(out)
        Enzyme.autodiff(Enzyme.Reverse, Enzyme.Const(f!), Enzyme.Const,
            Enzyme.Duplicated(out, d_out))
        return count(!iszero, d_out)
    end
    """
const _CONSTANT_STORE_SIMD = _ZERO_SHADOW * raw"""
    function zero_simd!(out)
        @inbounds @simd for I in CartesianIndices(out)
            out[I] = 0.0
        end
        return nothing
    end
    _replaced(true)
    n = left(zero_simd!)
    _report(n == 0, "shadow entries left: $n")
    """
const _CONSTANT_STORE_PLAIN = _ZERO_SHADOW * raw"""
    function zero_plain!(out)
        @inbounds for I in CartesianIndices(out)
            out[I] = 0.0
        end
        return nothing
    end
    _replaced(true)
    n = left(zero_plain!)
    _report(n == 0, "shadow entries left: $n")
    """

# The bare pins' code, at top level: a rule must be defined outside a testset.
if RUN_ENZYME
    struct _Mixed{A}
        a::A
        k::Float64
    end
    @noinline function _mixed_hook(v, b::_Mixed, n)
        for i in 1:n
            v[i] = b.a[i] * b.k
        end
        return nothing
    end
    function Enzyme.EnzymeRules.augmented_primal(::Enzyme.EnzymeRules.RevConfig,
            func::Enzyme.Const{typeof(_mixed_hook)}, ::Type{<:Enzyme.Const}, args...)
        func.val(map(a -> a.val, args)...)
        return Enzyme.EnzymeRules.AugmentedReturn(nothing, nothing, nothing)
    end
    function Enzyme.EnzymeRules.reverse(::Enzyme.EnzymeRules.RevConfig,
            ::Enzyme.Const{typeof(_mixed_hook)}, ::Type{<:Enzyme.Const}, tape, args...)
        return map(_ -> nothing, args)
    end
    function _mixed_loss(p)
        x = p .* 2
        y = zeros(length(p))
        _mixed_hook(y, _Mixed(x, 3.0), length(p))
        return sum(abs2, y)
    end
    # Whether the rule runs at all: it discards the derivative, so only the call is pinned.
    _mixed_struct_rule_runs() = (Enzyme.gradient(Enzyme.Reverse, Enzyme.Const(_mixed_loss), [1.0, 2.0, 3.0]); true)

    const _LABELS = Dict(:a => 1, :b => 2, :c => 3, :d => 4)
    function _splat_loss(p)
        s = Symbol[setdiff(keys(_LABELS), (:a, :b))...]
        return length(s) * p[1]^2
    end
    function _set_splat_ok()
        rev = only(Enzyme.gradient(Enzyme.Reverse, Enzyme.Const(_splat_loss), [3.0]))
        fwd = only(Enzyme.gradient(Enzyme.Forward, Enzyme.Const(_splat_loss), [3.0]))
        return rev ≈ [12.0] && fwd ≈ [12.0]
    end

    # Copied from docs/notes/internals/ad_reductions/1226_bare.jl, which says more.
    struct _RelOp
        scalar::Float64
        K::Vector{Float64}
        pad::NTuple{20, Float64}
    end
    struct _Rel{O}
        d::Int
        s::Int
        name::Symbol
        op::O
        data::Float64
        c::Int
    end
    const _REL_PAD = ntuple(_ -> 0.0, 20)
    _rel_op(β) = _RelOp(β, [1.0], _REL_PAD)
    function _rel_pairs(β)
        (:xmin => _rel_op(β) => 1.0, :xmin => _rel_op(β) => 0.2,
            :ymin => _rel_op(β) => 0.5, :ymin => _rel_op(β) => 0.3)
    end
    _rel(p, i) = _Rel(p.first === :xmin ? 1 : 2, 1, p.first, p.second.first, p.second.second, i)
    @noinline _rel_build(prs) = map(_rel, prs, (1, 2, 3, 4))
    @noinline _rel_scalar_and_datum(r) = ([r.op.scalar], [r.data])
    struct _RelSlotLoss{K} end
    function (::_RelSlotLoss{K})(p) where {K}
        x, y = _rel_scalar_and_datum(_rel_build(_rel_pairs(p[1]))[K])
        return sum(abs2, x) + sum(y)
    end
    # Copied from docs/notes/internals/ad_reductions/1180_push_growth.jl: the fourth push
    # grows `vals` (capacity 3 to 9) and reverse mode loses its entry. The derivative is 8p.
    function _four_pushes(p)
        vals = eltype(p)[]
        push!(vals, p[1])
        push!(vals, p[1])
        push!(vals, p[1])
        push!(vals, p[1])
        return sum(abs2, vals)
    end
    _four_pushes_ok() = only(only(Enzyme.gradient(Enzyme.Reverse, Enzyme.Const(_four_pushes),
        [0.7]))) ≈ 8 * 0.7

    # The derivative of `β² + datum` is 4 at β = 2 in every slot.
    function _rel_slot(k)
        only(only(Enzyme.gradient(set_runtime_activity(Enzyme.Forward),
            Enzyme.Const(_RelSlotLoss{k}()), [2.0])))
    end

    # Copied from docs/notes/internals/ad_reductions/1537_product_generator.md: `+` grows the
    # accumulator's type each step, so `sum` over the two-index generator has no fixed one.
    struct _S1537
        s::Float64
    end
    struct _A1537{X, Y}
        a::X
        b::Y
    end
    Base.:+(a::Union{_S1537, _A1537}, b::Union{_S1537, _A1537}) = _A1537(a, b)
    _val1537(x::_S1537) = x.s^2
    _val1537(x::_A1537) = _val1537(x.a) + _val1537(x.b)
    _gen1537(p) = _val1537(sum(_S1537(p[i + 3(j - 1)]) for i in 1:3, j in 1:3))
    _gen1_1537(p) = _val1537(sum(_S1537(p[k]) for k in 1:9))
    # The derivative of `Σ pₖ²` is `2p`.
    function _gen1537_ok()
        p = collect(0.1:0.1:0.9)
        return collect(only(Enzyme.gradient(Enzyme.Reverse, Enzyme.Const(_gen1537), p))) ≈ 2 .* p
    end
    function _gen1_1537_ok()
        p = collect(0.1:0.1:0.9)
        return collect(only(Enzyme.gradient(Enzyme.Reverse, Enzyme.Const(_gen1_1537), p))) ≈ 2 .* p
    end

    # Copied from docs/notes/internals/ad_reductions/1599_batch_newstruct.jl: inference does
    # not know the type of `b`, so the closure's type is known only at run time.
    const _UNTYPED = Any[2.0]
    function _untyped_closure!(y, p)
        b = _UNTYPED[1]
        g = t -> p[1] * t + b
        y[1] = g(p[2])::Float64
        return nothing
    end
    # Lane `k` is seeded with `k`, so its gradient of `p₁p₂ + b` is `k [p₂, p₁]`.
    function _untyped_closure_ok(W)
        p = [0.5, 0.25]
        dys = ntuple(k -> [Float64(k)], W)
        dps = ntuple(_ -> zero(p), W)
        mode = set_runtime_activity(Enzyme.Reverse)
        if W == 1
            Enzyme.autodiff(mode, Enzyme.Const(_untyped_closure!), Enzyme.Const,
                Enzyme.Duplicated(zeros(1), dys[1]), Enzyme.Duplicated(copy(p), dps[1]))
        else
            Enzyme.autodiff(mode, Enzyme.Const(_untyped_closure!), Enzyme.Const,
                Enzyme.BatchDuplicated(zeros(1), dys), Enzyme.BatchDuplicated(copy(p), dps))
        end
        return all(k -> dps[k] ≈ k .* [0.25, 0.5], 1:W)
    end
end

# The Bramble-free reproducer of #1544 (EnzymeAD/Enzyme.jl#3953): Enzyme reverse fails to
# compile with `EnzymeInternalError` and `Illegal GC setup in which rerooting is required`
# once the tape of a callee compiled for a dynamic call grows just past 32 KiB. `Form` holds
# two vectors and a sum of `N` scales built with `+`, as a Bramble form holds its spaces and
# its tree of `OperatorScale`s; `g` stands for `assemble` and returns `Mat`, a stand-in for
# `SparseMatrixCSC`, so the return is an sret with three GC roots. Eight terms fail and seven
# pass. Both the dynamic call (`Base.inferencebarrier`) and the `@noinline` on `sweep!` are
# needed. Do not raise `N`: past about 50 KiB of tape (twelve terms at `K = 170`) Enzyme hits
# another assertion, `Illegal calling convention fixup`. Unlike Bramble, this fails under
# `--check-bounds=auto` too; the pin runs it under `yes` like the Bramble one. `ok` is
# whether the gradient was computed, and `VERBOSE_ERRORS` keeps the message in the child's
# output. Copied from docs/notes/internals/ad_reductions/1544_rerooting.jl, with `_replaced`
# before the Enzyme call and `_report` after, which says more.
const _REROOTING_SETUP = raw"""
    Enzyme.Compiler.VERBOSE_ERRORS[] = true
    struct Scale
        c::Float64
    end
    struct Add{A, B}
        a::A
        b::B
    end
    Base.:+(a::Union{Scale, Add}, b::Union{Scale, Add}) = Add(a, b)
    struct Form{T}
        x::Vector{Float64}
        y::Vector{Float64}
        t::T
    end
    struct Mat
        m::Int
        n::Int
        colptr::Vector{Int}
        rowval::Vector{Int}
        nzval::Vector{Float64}
    end
    const K = 170
    @eval function acc!(w, s::Scale, x, y)
        $([:(w[$i] = w[$i] * sin(s.c * x[$i] * y[$i])) for i in 1:K]...)
        return nothing
    end
    function acc!(w, s::Add, x, y)
        acc!(w, s.a, x, y)
        acc!(w, s.b, x, y)
    end
    @noinline function sweep!(w, F::Form)
        acc!(w, F.t, F.x, F.y)
        return nothing
    end
    @noinline function g(F::Form)
        n = length(F.x)
        colptr = Vector{Int}(undef, n + 1)
        rowval = Vector{Int}(undef, n)
        nz = ones(n)
        for i in 1:n
            colptr[i] = i
            rowval[i] = i
        end
        colptr[n + 1] = n + 1
        w = ones(n)
        sweep!(w, F)
        for i in 1:n
            nz[i] = w[i]
        end
        return Mat(n, n, colptr, rowval, nz)
    end
    const X = collect(range(0.1, 1.0; length = K))
    const Y = collect(range(0.2, 2.0; length = K))
    function loss(N)
        tree = join(["Scale(p[$k])" for k in 1:N], " + ")
        return eval(Meta.parse("p -> sum(abs2, (g(Base.inferencebarrier(Form(X, Y, $tree)))::Mat).nzval)"))
    end
    function run_case(f, p)
        try
            Enzyme.gradient(set_runtime_activity(Enzyme.Reverse), Enzyme.Const(f), p)
            return true, "ok"
        catch e
            m = sprint(showerror, e)
            return false, occursin("rerooting is required", m) ? "rerooting" : first(split(m, '\n'))
        end
    end
    """
const _REROOTING_BIG = _QUIET * _REROOTING_SETUP * raw"""
    f = loss(8)
    p = collect(0.1:0.1:0.8)
    _replaced(true)
    ok, detail = Base.invokelatest(run_case, f, p)
    _report(ok, detail)
    """
const _REROOTING_SMALL = _QUIET * _REROOTING_SETUP * raw"""
    f = loss(7)
    p = collect(0.1:0.1:0.7)
    _replaced(true)
    ok, detail = Base.invokelatest(run_case, f, p)
    _report(ok, detail)
    """

@testset verbose=true "Enzyme upstream pins" begin
    if RUN_ENZYME
        @testset "revert: $name" for (name, script, threads) in (
            ("unspecialised ghost form, forward (#1159, Enzyme.jl#4142)",
            _GHOST_FORM_UNSPECIALISED, 1),
            ("relation rows unreserved, λ reverse (#1180, Enzyme.jl#4143)",
            _RELATION_ROWS_UNRESERVED, 1))
            replaced, ok = _pin(script; threads)
            @test replaced
            @test_broken ok
        end

        # gpena/Bramble.jl#1226, EnzymeAD/Enzyme.jl#4142: see `_COMPOSITE_RELATIONS_CALL`.
        # Fixed upstream in Enzyme 0.13.223; the `@inline` workaround is still in place.
        @testset "revert: composite relations call (#1226)" begin
            replaced, ok = _pin(_COMPOSITE_RELATIONS_CALL; threads = 1)
            @test replaced
            @test ok
        end

        # gpena/Bramble.jl#1168: see `_MF_INLINE`. Fixed in Bramble, so a plain `@test`.
        @testset "_mf_run_bands! inlined, reverse (#1168)" begin
            inlined, ok = _pin(_MF_INLINE; threads = 2)
            @test inlined
            @test ok
        end

        # gpena/Bramble.jl#1434, EnzymeAD/Enzyme.jl#4142: see `_GHOST_RESIDUAL_DYNAMIC`.
        @testset "ghost residual, dynamic call (#1434)" begin
            replaced, ok = _pin(_GHOST_RESIDUAL_DYNAMIC)
            @test replaced
            @test_broken ok
            replaced, ok = _pin("Enzyme.API.maxtypeoffset!(4096)\n" * _GHOST_RESIDUAL_DYNAMIC)
            @test replaced
            @test ok
        end

        # gpena/Bramble.jl#1537: see `_BLOCK_GENERATOR_PRODUCT`. The control sums over one
        # index, the workaround. Fixed upstream in Enzyme 0.13.223; the workaround is still
        # in place.
        @testset "two-index generator form (#1537)" begin
            replaced, ok = _pin(_BLOCK_GENERATOR_PRODUCT; check_bounds = "auto")
            @test replaced
            @test ok
            replaced, ok = _pin(_BLOCK_GENERATOR_ONE_INDEX; check_bounds = "auto")
            @test replaced
            @test ok
        end

        # gpena/Bramble.jl#1544: see `_QUIET`. The nine-term one-index form of the testset
        # above, under the flag that stops it.
        @testset "one-index, check-bounds=yes (#1544)" begin
            replaced, ok = _pin(_QUIET * _BLOCK_GENERATOR_ONE_INDEX; check_bounds = "yes")
            @test replaced
            @test_broken ok
        end

        # --- Bare pins --------------------------------------------------------------------- #

        # EnzymeAD/Enzyme.jl#392: reverse mode through a `Polyester.@batch` loop throws
        # `IllegalTypeAnalysisException` on the `BatchClosure` store. Bramble's
        # `CpuPolyester` hooks carry their own rules (BrambleEnzymePolyesterExt).
        @testset "bare: @batch reverse (Enzyme.jl#392)" begin
            function sq!(y, x)
                Polyester.@batch for i in eachindex(y)
                    y[i] = x[i]^2
                end
                return nothing
            end
            function batch_ok()
                x = collect(1.0:100.0)
                dx, y, dy = zeros(100), zeros(100), ones(100)
                Enzyme.autodiff(Enzyme.Reverse, sq!, Enzyme.Const, Enzyme.Duplicated(y, dy),
                    Enzyme.Duplicated(x, dx))
                return dx ≈ 2 .* x
            end
            @test_broken batch_ok()
        end

        # EnzymeAD/Enzyme.jl#3875: a custom rule whose argument is a struct holding a
        # duplicated array beside a constant `Float64` throws `CallingConventionMismatchError`.
        # So Bramble's threaded and Polyester hooks take their kernels, sinks, plans and
        # `Broadcasted` trees behind a `Ref` (`_sweep_for!`, `_mf_run_bands!`,
        # `_threaded_bands!`, `_polyester_broadcast!`, gpena/Bramble.jl#1179).
        @testset "bare: mixed-struct rule (Enzyme.jl#3875)" begin
            @test_broken _mixed_struct_rule_runs()
        end

        # EnzymeAD/Enzyme.jl#4109: splatting a `Set` whose length inference does not know
        # throws `map is not defined on sets`. So src/mesh/interface.jl builds the extra labels
        # with a comprehension (gpena/Bramble.jl#1246).
        @testset "bare: splat of a Set (Enzyme.jl#4109)" begin
            @test_broken _set_splat_ok()
        end

        # EnzymeAD/Enzyme.jl#4142. Bramble's ghost `form` specialises on `f`, so its call is
        # static (gpena/Bramble.jl#1159).
        @testset "bare: capture offset (Enzyme.jl#4142)" begin
            _, ok = _pin(_BARE_TYPE_OFFSET)
            @test_broken ok
        end

        # EnzymeAD/Enzyme.jl#4142. Slots 3 and 4 put their datum past byte 512 of the returned
        # tuple and get a tangent equal to it (4.5 and 4.3). Slots 1 and 2 are right today.
        # Bramble's `_composite_relations` is `@inline`, so the tuple is not passed through
        # a call (gpena/Bramble.jl#1226). Fixed upstream in Enzyme 0.13.223; the `@inline`
        # workaround is still in place.
        @testset "bare: tuple offset (Enzyme.jl#4142)" begin
            @test _rel_slot(1) ≈ 4.0 && _rel_slot(2) ≈ 4.0
            @test _rel_slot(3) ≈ 4.0 && _rel_slot(4) ≈ 4.0
        end

        # EnzymeAD/Enzyme.jl#4143 (#3908 is a reallocation bug of the same kind). Bramble's
        # `_relation_rows` reserves the room of its entries before the first `push!`
        # (gpena/Bramble.jl#1180).
        @testset "bare: growing push! (Enzyme.jl#4143)" begin
            @test_broken _four_pushes_ok()
        end

        # The Bramble-free reproducer of #1537 (EnzymeAD/Enzyme.jl#4228): `sum` over a
        # generator of `Iterators.product` drops the derivative when the accumulator's type
        # changes each step. The one-index sum beside it is exact. Bramble's block forms with
        # two-index generators lose their gradient through it (see `_BLOCK_GENERATOR_PRODUCT`).
        # Fixed upstream in Enzyme 0.13.223; the workaround is still in place.
        @testset "bare: two-index sum (#1537)" begin
            @test _gen1_1537_ok()
            @test _gen1537_ok()
        end

        # The Bramble-free reproducer of #1544 (EnzymeAD/Enzyme.jl#3953): seven terms are the
        # control, eight the pin (see `_REROOTING_SETUP`).
        @testset "bare: sret rerooting (#1544)" begin
            replaced, ok = _pin(_REROOTING_SMALL; check_bounds = "yes")
            @test replaced
            @test ok
            replaced, ok = _pin(_REROOTING_BIG; check_bounds = "yes")
            @test replaced
            @test_broken ok
        end

        # gpena/Bramble.jl#1599 and #1600: reverse mode with `BatchDuplicated` cannot build a
        # struct whose type inference does not know (`runtime_newstruct_augfwd`). Width 1 is
        # the control. See docs/notes/internals/ad_reductions/1599_batch_newstruct.md.
        @testset "bare: batch reverse, untyped new (#1599)" begin
            @test _untyped_closure_ok(1)
            @test_broken _untyped_closure_ok(3)
        end

        # gpena/Bramble.jl#1657 (EnzymeAD/Enzyme.jl#4422): see `_ZERO_SHADOW`. The loop
        # without `@simd` is the control, the `@simd` loop the pin. Enzyme 0.13.237 fixed it,
        # and older versions down to the compat floor still have it.
        @testset "bare: @simd constant store (#1657)" begin
            replaced, ok = _pin(_CONSTANT_STORE_PLAIN; check_bounds = "auto")
            @test replaced
            @test ok
            replaced, ok = _pin(_CONSTANT_STORE_SIMD; check_bounds = "auto")
            @test replaced
            @test ok broken=(pkgversion(Enzyme) < v"0.13.237")
        end
    end

    # The threaded matrix-free reverse gradient of `_MF_INLINE`, at 2 threads. On
    # 1.14.0-beta2 every Enzyme gradient died with SIGILL (gpena/Bramble.jl#1376), and with
    # Enzyme 0.13.223 this case still failed with an LLVM error. 1.14.0-rc1 runs it.
    if RUN_ENZYME
        @testset "Enzyme on Julia 1.14 (#1376)" begin
            proc, text = _pin_run(_MF_INLINE; threads = 2)
            ok = success(proc) && occursin("PIN_OK true", text)
            @test ok
        end
    end
end

end
