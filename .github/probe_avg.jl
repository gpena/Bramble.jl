# The avgₕ! "Allocation scaling" checks of test/space/vector_elements.jl, standalone, so the
# probe needs only Bramble. Prints each figure and exits 1 if any check fails.
using Bramble

f(x) = exp(-sum(x))

function avg_bytes_direct(be, n)
    Ω2 = mesh(domain(interval(0.0, 1.0) × interval(0.0, 1.0)), (n, n); backend = be)
    u2 = element(gridspace(Ω2))
    avgₕ!(u2, f)
    avgₕ!(u2, f)
    return @allocated avgₕ!(u2, f)
end

function avg_bytes_wrapped(be, n)
    Ω2 = mesh(domain(interval(0.0, 1.0) × interval(0.0, 1.0)), (n, n); backend = be)
    u2 = element(gridspace(Ω2))
    run!(uu, g) = avgₕ!(uu, g)
    run!(u2, f)
    run!(u2, f)
    return @allocated run!(u2, f)
end

ser = backend(policy = Serial())
par = backend(policy = Parallel())
d8, d16, d32, d1024 = (avg_bytes_direct(ser, n) for n in (8, 16, 32, 1024))
w32, w1024 = avg_bytes_wrapped(ser, 32), avg_bytes_wrapped(ser, 1024)
p32, p1024 = avg_bytes_direct(par, 32), avg_bytes_direct(par, 1024)

checks = [
    "serial direct n=8,16,32,1024 all 0" => d8 == d16 == d32 == d1024 == 0,
    "serial wrapped size-independent" => w32 == w1024,
    "serial wrapped < 1000" => w1024 < 1000,
    "parallel large < 4 small + 1" => p1024 < 4 * p32 + 1,
    "parallel large < 100_000" => p1024 < 100_000,
]
println("direct=($d8,$d16,$d32,$d1024) wrapped=($w32,$w1024) parallel=($p32,$p1024) ",
    "threads=$(Threads.nthreads())")
for (name, ok) in checks
    println(ok ? "PASS " : "FAIL ", name)
end
exit(all(last, checks) ? 0 : 1)
