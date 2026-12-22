module ExtEnzymeConstantDestinationTests

# Enzyme through a call that returns its destination, with that destination annotated `Const`
# (gpena/Bramble.jl#1630, gpena/Bramble.jl#1631). It has nowhere to put a derivative: the
# plain modes must refuse the call and runtime activity must give 0. A Kronecker `mul!`
# returned 0 in the plain modes, and the reverse rules of the row-wise ILU(0) failed with
# `FieldError: Const has no field dval` in both.
#
# Two constant destinations reach the rules, or skip them, in a form of their own. A
# `VectorElement` holds several pointers, and Enzyme gives such a returned constant its own
# primal as shadow, so a Kronecker `mul!` into one returned a wrong nonzero number. A call
# that is not inferred hands the rule `Duplicated(u, u)`, which the `ldiv!` rules took for a
# destination with a derivative.
#
# Enzyme is not in test/Project.toml: load it first, through a temporary environment
# (test/ext/enzyme_policy_cases.jl says how). Without it the file runs nothing, and with it
# the file runs only as its own `ENZYME_FILES` child, so its compiled code is released.

using Test
using Bramble
using Bramble: CpuSerial, CpuThreaded, CpuPolyester, CpuThreadTeams, D₋ₓ, kronecker_operator,
               KroneckerLinearOperator, ILU0RowPreconditioner, ilu_preconditioner
using ForwardDiff
using LinearAlgebra: mul!, ldiv!, lu, dot, I
using SparseArrays: nonzeros
using Polyester
using ThreadTeams
using ..TestUtils: _have, TEST_FILE

const RUN_ENZYME = _have(:Enzyme) && TEST_FILE == "ext/enzyme_constant_destination.jl"
RUN_ENZYME && @eval using Enzyme

const POLICIES = (CpuSerial = CpuSerial(), CpuThreaded = CpuThreaded(),
    CpuPolyester = CpuPolyester(), CpuThreadTeams = CpuThreadTeams())

function _space(p)
    return gridspace(mesh(domain(interval(0.0, 1.0) × interval(0.0, 1.0)), (6, 5),
        (false, false); backend = backend(policy = p)))
end
function _element(W, v)
    u = element(W, 0.0)
    copyto!(parent(u), v)
    return u
end
_form(W) = form(W, W, (u, v) -> innerₕ(D₋ₓ(u), v) + innerₕ(u, v))

# What `f()` did: `:refused` for Enzyme's own refusal or the rules' `ArgumentError`,
# `:returned`, or the type of any other error (a `FieldError` is a failure, not a refusal).
function _outcome(f)
    try
        f()
    catch e
        e isa Enzyme.Compiler.EnzymeRuntimeActivityError && return :refused
        e isa ArgumentError && occursin("constant argument", e.msg) && return :refused
        return typeof(e)
    end
    return :returned
end

# Constant destinations: refused in the plain modes, 0 under runtime activity (#1630, #1631).
@testset verbose=true "Enzyme constant destination (#1630)" begin
    if RUN_ENZYME
        ra = Enzyme.set_runtime_activity
        @testset "Kronecker $pname" for pname in keys(POLICIES)
            W = _space(POLICIES[pname])
            K = kronecker_operator(_form(W))
            @test K isa KroneckerLinearOperator
            N = ndofs(W)
            x0, y0 = collect(range(0.1, 1.0; length = N)), cos.(1:N)
            tx, ty = sin.(1:N), cos.(2:(N + 1))
            f = (y, x, β) -> sum(abs2, mul!(y, K, x, 0.7, β))
            g = (y, x, β, p) -> p^2 * sum(mul!(y, K, x, 0.7, β))
            @testset "$dname, β = $β" for β in (0.0, 0.4),
                (dname, dest) in (("Vector", copy), ("VectorElement", v -> _element(W, v)))

                fwd(m, y) = only(Enzyme.autodiff(
                    m, Const(f), y, Duplicated(copy(x0), copy(tx)), Const(β)))
                function rev(m, y)
                    dx = zero(x0)
                    Enzyme.autodiff(m, Const(f), Active, y, Duplicated(copy(x0), dx), Const(β))
                    return dx
                end
                @test _outcome(() -> fwd(Enzyme.Forward, Const(dest(y0)))) === :refused
                @test _outcome(() -> rev(Enzyme.Reverse, Const(dest(y0)))) === :refused
                @test fwd(ra(Enzyme.Forward), Const(dest(y0))) == 0
                @test all(iszero, rev(ra(Enzyme.Reverse), Const(dest(y0))))

                # The same calls with a `Duplicated` `y`.
                ref = ForwardDiff.gradient(z -> f(z[1:N], z[(N + 1):end], β), [y0; x0])
                dy = dest(zero(y0))
                dx = rev(Enzyme.Reverse, Duplicated(dest(y0), dy))
                @test isapprox([dy; dx], ref; rtol = 1e-10)
                t = fwd(Enzyme.Forward, Duplicated(dest(y0), dest(ty)))
                @test isapprox(t, dot(ref, [ty; tx]); rtol = 1e-10)

                # `y` and `x` both constant: the product is inactive and nothing is lost.
                dp = 3.0 * g(dest(y0), x0, β, 1.0)
                @test abs(dp) > 1e-3
                t = only(Enzyme.autodiff(Enzyme.Forward, Const(g), Const(dest(y0)), Const(x0),
                    Const(β), Duplicated(1.5, 1.0)))
                @test isapprox(t, dp; rtol = 1e-10)
                # Not covered under `CpuPolyester`: Enzyme fails there in reverse with an
                # `EnzymeNoDerivativeError` ("No create nofree of empty function"), whether
                # `_kron_apply!` returns `y` or the result of `_kron_fused!`
                # (gpena/Bramble.jl#1634).
                if pname !== :CpuPolyester
                    r = Enzyme.autodiff(Enzyme.Reverse, Const(g), Active, Const(dest(y0)),
                        Const(x0), Const(β), Active(1.5))
                    @test isapprox(r[1][4], dp; rtol = 1e-10)
                end
            end
        end
        # The factorization comes out of a `Ref{Any}`, so `ldiv!` is not inferred.
        @testset "VectorElement ldiv!, not inferred" begin
            W = _space(CpuSerial())
            A = assemble(_form(W)) + 5I
            N = ndofs(W)
            fact = Ref{Any}(lu(A))
            solve = (y, x) -> ldiv!(y, fact[], x)
            f = (y, x) -> sum(abs2, solve(y, x))
            g = (y, x, p) -> p^2 * sum(solve(y, x))
            x0, tx = collect(range(0.1, 1.0; length = N)), sin.(1:N)
            u() = element(W, 1.0)
            fwd(m, y) = only(Enzyme.autodiff(m, Const(f), y, Duplicated(copy(x0), copy(tx))))
            function rev(m, y)
                dx = zero(x0)
                Enzyme.autodiff(m, Const(f), Active, y, Duplicated(copy(x0), dx))
                return dx
            end
            function fwd2(m)
                return Enzyme.autodiff(m, Const(f), Const(u()),
                    BatchDuplicated(copy(x0), (copy(tx), 2 .* tx)))
            end
            @test _outcome(() -> fwd(Enzyme.Forward, Const(u()))) === :refused
            @test _outcome(() -> fwd2(Enzyme.Forward)) === :refused
            @test _outcome(() -> rev(Enzyme.Reverse, Const(u()))) === :refused
            @test fwd(ra(Enzyme.Forward), Const(u())) == 0
            @test all(iszero, only(fwd2(ra(Enzyme.Forward))))
            @test all(iszero, rev(ra(Enzyme.Reverse), Const(u())))

            # The same calls with a `Duplicated` destination.
            ref = 2 .* (Matrix(A)' \ (Matrix(A) \ x0))
            t = fwd(Enzyme.Forward, Duplicated(u(), element(W, 0.0)))
            @test isapprox(t, dot(ref, tx); rtol = 1e-10)
            dx = rev(Enzyme.Reverse, Duplicated(u(), element(W, 0.0)))
            @test isapprox(dx, ref; rtol = 1e-10)

            # With `x` constant too, the rule sees the same `Duplicated(u, u)`: refused, and not
            # a wrong number.
            @test _outcome(() -> Enzyme.autodiff(Enzyme.Forward, Const(g), Const(u()), Const(x0),
                Duplicated(1.5, 1.0))) === :refused
            @test _outcome(() -> Enzyme.autodiff(Enzyme.Reverse, Const(g), Active, Const(u()),
                Const(x0), Active(1.5))) === :refused
        end
        # The other two policies build an `ILU0Preconditioner`, which these rules don't take.
        @testset "ILU(0) $pname" for pname in (:CpuPolyester, :CpuThreadTeams)
            A = assemble(_form(_space(CpuSerial()))) + 5I
            N = size(A, 1)
            P = ilu_preconditioner(A; policy = POLICIES[pname])
            @test P isa ILU0RowPreconditioner
            solve = (y, x) -> sum(abs2, ldiv!(y, P, x))
            refactor = (Q, a) -> sum(abs2, Bramble._ilu0_refactor!(Q, a).nzval)
            @testset "$name" for (name, h, d0, v0) in (
                ("ldiv!", solve, zeros(N), collect(range(0.1, 1.0; length = N))),
                ("_ilu0_refactor!", refactor, P, copy(nonzeros(A))))
                function rev(m)
                    dv = zero(v0)
                    Enzyme.autodiff(m, Const(h), Active, Const(deepcopy(d0)),
                        Duplicated(copy(v0), dv))
                    return dv
                end
                @test _outcome(() -> rev(Enzyme.Reverse)) === :refused
                @test all(iszero, rev(ra(Enzyme.Reverse)))
            end
        end
    end
end

end
