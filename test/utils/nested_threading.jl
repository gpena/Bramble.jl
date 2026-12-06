module UtilsNestedThreadingTests

# Every `CpuThreaded` (`Parallel()`) sweep runs a `Threads.@threads :static` loop. Base
# refuses to start one of those inside another threaded region ("`@threads :static` cannot be
# used concurrently or nested"). So a user who wraps Bramble calls in their own
# `Threads.@threads for p in params ... end` -- a parameter sweep, say -- used to get that
# error from `innerₕ`, `assemble`, the stencil engines or the vector-calculus operators.
# `_in_threaded_region()` (src/utils/linear_algebra.jl) is the exact test Base makes.
# Every such sweep now branches on it, running the same per-chunk or per-band body serially
# on the calling task when nested. That counter is process-wide, so two `Threads.@spawn`ed
# tasks can race: one reads `false`, then the other enters its region before Base's own
# check. So `_static_or_serial` also catches exactly Base's error (raised before any
# iteration runs) and answers it serially.
#
# Invariants tested:
# 1. `_in_threaded_region()` is `false` at top level and in a spawned task outside a
#    threaded region, `true` inside a `Threads.@threads` loop, and inferred as `Bool`.
# 2. Each `Parallel()` operation called from inside a user's `Threads.@threads` loop returns
#    exactly (`==`) what the same call returns at top level -- reductions included, since
#    the nested path sums the same partial sums in the same order.
# 3. A top-level call still spreads its work over at least two threads (when there are two),
#    while a nested call stays on the calling task's thread.
# 4. `_is_static_nesting_error` recognises the error Base actually raises; `_static_or_serial`
#    answers that error with the serial body, given the same arguments, and rethrows any
#    other.
# 5. Many concurrent `Threads.@spawn`ed calls (no threaded region of their own) never throw
#    and each returns the top-level result.
#
# The mesh is non-uniform, so a band that picked up the wrong spacing index would not agree.
using Test
using Bramble
using Bramble: CpuThreaded, MarkedIndicesUnion, _dot, _dot_masked, _in_threaded_region,
               _is_static_nesting_error, _static_or_serial, _serial_for!, _threaded_for!,
               assemble_add!, assemble_parallel!, D₋ₓ!, Mₓ!, divₕ!, εₕ!, εcₕ!, curlₕ!, ∇̃ₕ!
using SparseArrays: nonzeros
using ..TestUtils: WITH_SLOW_TESTS, _reset_seen!, _Spy, _threads_seen

# A one-factor `SeparableWeights` with the entries of `w`: the reductions take no dense weight.
_sw(w) = Bramble.SeparableWeights((w,), (length(w),))

const _D2 = domain(interval(0.0, 1.0) × interval(0.0, 2.0))
_mesh(n, policy) = mesh(_D2, (n, n), (false, false); backend = backend(policy = policy))

# Run `f` once per iteration of a user-level `Threads.@threads` loop and return every result.
function _nested_results(f)
    out = Vector{Any}(undef, 2 * Threads.nthreads())  # Any: `f` is an arbitrary closure, its result type is the caller's
    Threads.@threads for i in eachindex(out)
        out[i] = f()
    end
    return out
end

# The shape of `_threaded_bands!`: a point boxed in a `Ref`, unwrapped inline, handed to
# `_static_or_serial`, whose threaded call meets Base's error. With `_static_or_serial`
# inlined, Julia (1.13.3, 1.13.4, 1.14.0-beta1) passed garbage for every argument to the
# serial call after the `catch` (#1243): `nbands == 0` there, a segfault elsewhere.
struct _BoxedPoint{V}
    v::V
    offset::Int
    flag::Bool
end
@noinline _raise_static(p, n, k) = error("`@threads :static` cannot be used concurrently or nested")
@noinline _echo(p, n, k) = (p.v, p.offset, p.flag, n, k)
@inline _via_ref(r::Base.RefValue, n::Int, k) = _static_or_serial(_raise_static, _echo, r[], n, k)
@inline _via(p::P, n::Int, k) where {P} = _via_ref(Ref(p), n, k)
@noinline _caught_then_serial(v, n, k) = _via(_BoxedPoint(v, 7, true), n, k)

@testset "Parallel() inside user threaded region" begin
    @testset "_in_threaded_region" begin
        @test !_in_threaded_region()
        @test (@inferred _in_threaded_region()) isa Bool
        @test !fetch(Threads.@spawn _in_threaded_region())
        @test all(_nested_results(_in_threaded_region))
    end

    @testset "Only Base's :static error is caught" begin
        base_err = _nested_results() do
            try
                Threads.@threads :static for _ in 1:2
                end
                return nothing
            catch err
                return err
            end
        end
        @test all(_is_static_nesting_error, base_err)
        @test !_is_static_nesting_error(ErrorException("something else"))
        @test !_is_static_nesting_error(ArgumentError("`@threads :static` cannot be used concurrently or nested"))

        # A `threaded!` that meets Base's error falls back to the serial body; any other error
        # propagates.
        raises_static(v, idxs, f) = error("`@threads :static` cannot be used concurrently or nested")
        raises_other(v, idxs, f) = error("unrelated")
        dest = zeros(Int, 10)
        @test _static_or_serial(raises_static, _serial_for!, dest, 1:10, i -> 2i) === nothing
        @test dest == 2 .* (1:10)
        @test_throws ErrorException("unrelated") _static_or_serial(
            raises_other, _serial_for!, dest, 1:10, i -> i)

        # The serial call after the catch gets the arguments the threaded call was given.
        v = [1.0]
        @test _caught_then_serial(v, 3, 2:2:4) === (v, 7, true, 3, 2:2:4)
    end

    W = gridspace(_mesh(60, Parallel()))
    Ws = gridspace(_mesh(60, Serial()))
    u = Rₕ(W, x -> sin(sum(x)))
    v = Rₕ(W, x -> prod(x))
    comps = (Rₕ(W, x -> x[1]^2), Rₕ(W, x -> x[2]))
    bilinear(p, q) = innerₕ(p, q) + inner₊(∇ₕ(p), ∇ₕ(q))
    a = form(W, W, bilinear)
    as = form(Ws, Ws, bilinear)
    l = form(W, q -> innerₕ(u, q))
    A0 = assemble(a)
    As0 = assemble(as)
    zeroed(A) = (B = copy(A); fill!(nonzeros(B), 0); B)
    tensor() = ntuple(_ -> ntuple(_ -> similar(u), 2), 2)

    # The assembly cases return the sparse matrix itself: `==` on two sparse matrices
    # compares their values, and a dense copy of this 3721-dof matrix is 110 MB, held
    # 2 * nthreads times at once by `_nested_results`, which pushed the macOS nightly past
    # its memory budget.
    cases = [
        ("Rₕ!", () -> parent(Rₕ!(similar(u), x -> sum(x)))),
        ("Rₕ! masked", () -> parent(Rₕ!(copy(u), x -> sum(x); markers = (:boundary,)))),
        ("innerₕ", () -> innerₕ(u, v)),
        ("innerₕ masked", () -> innerₕ(u, v; markers = (:boundary,))),
        ("inner₊", () -> inner₊(u, v, Val(()))),
        ("inner₊ masked", () -> inner₊(u, v, Val(()); markers = (:boundary,))),
        ("inner₊ two markers", () -> inner₊(u, v, Val(()); markers = (:boundary, :interior))),
        ("assemble bilinear", () -> assemble(a)),
        ("assemble! bilinear", () -> (A = copy(A0); assemble!(A, a); A)),
        ("assemble_add!", () -> (A = zeroed(A0); assemble_add!(A, a); A)),
        ("assemble_parallel!", () -> (A = zeroed(A0); assemble_parallel!(A, a); A)),
        ("assemble_parallel! from Serial()",
            () -> (A = zeroed(As0); assemble_parallel!(A, as); A)),
        ("assemble linear", () -> assemble(l)),
        ("D₋ₓ!", () -> (o = similar(u); D₋ₓ!(o, u); parent(o))),
        ("Mₓ!", () -> (o = similar(u); Mₓ!(o, u); parent(o))),
        ("∇̃ₕ!", () -> (o = (similar(u), similar(u)); ∇̃ₕ!(o, u); parent.(o))),
        ("divₕ!", () -> (o = similar(u); divₕ!(o, comps); parent(o))),
        ("curlₕ!", () -> (o = similar(u); curlₕ!(o, comps); parent(o))),
        ("εₕ!", () -> (o = tensor(); εₕ!(o, comps); map(r -> parent.(r), o))),
        ("εcₕ!", () -> (o = tensor(); εcₕ!(o, comps); map(r -> parent.(r), o)))
    ]

    # Each case compiles its own operation, so `unit` runs one per kind of sweep (a pointwise
    # fill, a masked reduction, a staggered reduction, a threaded refill from a serial form, a
    # linear assembly, a stencil engine, a vector-calculus operator); `slow` runs them all.
    unit_cases = ("Rₕ!", "innerₕ masked", "inner₊ two markers", "assemble_parallel! from Serial()",
        "assemble linear", "D₋ₓ!", "divₕ!")
    WITH_SLOW_TESTS || filter!(c -> first(c) in unit_cases, cases)

    @testset "$name: nested == top level" for (name, f) in cases
        ref = f()
        @test all(==(ref), _nested_results(f))
        # A spawned task outside any threaded region is not nested: it threads as usual.
        @test fetch(Threads.@spawn f()) == ref
    end

    @testset "Concurrent spawned calls never throw" begin
        # The critic's scenario (a task-parallel sweep, no threaded region anywhere): a small
        # space so each call is short and the calls overlap as often as possible. `slow` uses
        # Float32; `unit` stays on Float64, which reuses the operations compiled above.
        T = WITH_SLOW_TESTS ? Float32 : Float64
        M = mesh(_D2, (23, 17), (false, false); backend = backend(T; policy = Parallel()))
        W32 = gridspace(M)
        u32 = Rₕ(W32, x -> sin(sum(x)))
        l32 = form(W32, q -> innerₕ(u32, q))
        a32 = form(W32, W32, bilinear)
        work() = (copy(assemble(l32)), Matrix(assemble(a32)), inner₊(u32, u32, Val(())))
        ref = work()
        ok = Threads.Atomic{Int}(0)
        threw = Threads.Atomic{Int}(0)
        # The first exception and its backtrace, so a failure says what was thrown (#1243).
        first_err = Ref{Any}(nothing)
        err_lock = ReentrantLock()
        calls = 0
        # `slow` races for longer; `unit` still overlaps dozens of calls.
        deadline = time() + (WITH_SLOW_TESTS ? 3.0 : 1.0)
        while time() < deadline
            calls += 6
            @sync for _ in 1:6
                Threads.@spawn try
                    work() == ref && Threads.atomic_add!(ok, 1)
                catch err
                    Threads.atomic_add!(threw, 1)
                    bt = catch_backtrace()
                    lock(err_lock) do
                        first_err[] === nothing && (first_err[] = (err, bt))
                    end
                end
            end
        end
        if first_err[] !== nothing
            err, bt = first_err[]
            @error "Concurrent spawned call threw ($(threw[]) of $calls)" exception = (err, bt)
        end
        @test threw[] == 0
        @test ok[] == calls
    end

    @testset "Top-level threads, nested stays serial" begin
        n = 200_000
        x, y, z = rand(n), rand(n), rand(n)
        P = CpuThreaded()

        _reset_seen!()
        ref = _dot(P, _Spy(x), _sw(y), z)
        if Threads.nthreads() >= 2
            @test _threads_seen() >= 2
        else
            @test_skip "top-level threading needs --threads >= 2"
        end
        @test all(==(ref), _nested_results(() -> _dot(P, _Spy(x), _sw(y), z)))

        # The masked seam likewise: a serial fall-through (the pre-#301 `_dot_masked(
        # ::CpuThreaded, ...)`) returns the same value, so only the spread can pin it.
        # The masks are sparse and marked in both thread bands, as boundary markers are.
        odd = BitVector(isodd.(1:n))
        late_even = BitVector(iseven.(1:n)) .& (1:n .> n ÷ 2)
        for mask in (odd, MarkedIndicesUnion((odd, late_even)))
            _reset_seen!()
            ref_m = _dot_masked(P, _Spy(x), _sw(y), z, mask)
            if Threads.nthreads() >= 2
                @test _threads_seen() >= 2
            else
                @test_skip "top-level threading needs --threads >= 2"
            end
            @test all(==(ref_m), _nested_results(() -> _dot_masked(P, _Spy(x), _sw(y), z, mask)))
        end

        # `_threaded_for!` at top level spreads over the threads; nested, every index is
        # written by the task that made the call.
        dest = zeros(Int, n)
        _threaded_for!(dest, 1:n, _ -> Threads.threadid())
        if Threads.nthreads() >= 2
            @test length(unique(dest)) >= 2
        else
            @test_skip "top-level threading needs --threads >= 2"
        end
        onecaller = _nested_results() do
            d = zeros(Int, 1000)
            tid = Threads.threadid()
            _threaded_for!(d, 1:1000, _ -> Threads.threadid())
            return all(==(tid), d)
        end
        @test all(onecaller)
    end
end

end # module
