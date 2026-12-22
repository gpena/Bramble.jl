using SparseArrays, LinearAlgebra, Enzyme, Random
Random.seed!(1);
const N = 12
const A = sprand(N, N, 0.3) + I;
const x0 = collect(range(0.1, 1.0; length = N));
const y0 = cos.(1:N)
for (name, M) in (("SparseMatrixCSC", A), ("Adjoint", A'), ("Transpose", transpose(A)))
    for β in (0.0, 1.0, 0.4)
        r = Enzyme.autodiff(
            Reverse, mul!, Const, Duplicated(copy(y0), ones(N)), Const(M), Const(x0), Const(0.7), Active(β))[1][5]
        f = Enzyme.autodiff(
            Forward, mul!, Const, Duplicated(copy(y0), zeros(N)), Const(M), Const(x0), Const(0.7), Duplicated(β, 1.0))
        y = copy(y0)
        dy = zeros(N)
        Enzyme.autodiff(Forward, mul!, Const, Duplicated(y, dy), Const(M), Const(x0), Const(0.7), Duplicated(β, 1.0))
        println(rpad(name, 16), " β=$β  reverse dβ ", round(r; sigdigits = 6), "  forward ẏ = y₀? ",
            dy ≈ y0, "  (expected dβ ", round(sum(y0); sigdigits = 6), ")")
    end
end
println("Enzyme ", pkgversion(Enzyme), ", Julia ", VERSION)
