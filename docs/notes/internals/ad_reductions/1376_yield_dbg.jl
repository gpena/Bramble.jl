# Reduction of gpena/Bramble.jl#1376 with no Bramble in it: on Julia 1.14.0-beta2, Enzyme's
# reverse mode fails LLVM verification on any function that calls `yield()`, with
#
#     inlinable function call in a function with debug info must have a !dbg location
#       %45 = call i64 @julia_threadid_1()
#
# Both calls below fail on 1.14.0-beta2 and give 2.0 on 1.13.5, with Enzyme 0.13.225 on
# each, at 1 thread and at 2. `wait` on a task fails the same way, since it yields. Both
# give 2.0 on 1.14.0-beta2.148 (EnzymeAD/Enzyme.jl#3834, fixed by JuliaLang/julia#65588).
# The `.md` beside this file gives the Bramble case and how it led here.
#
# Run with Enzyme in an environment on the load path:
#
#     julia +1.14 --threads=1 docs/notes/internals/ad_reductions/1376_yield_dbg.jl

using Enzyme

f_yield(c) = (yield(); 2.0 * c[1])
f_wait(c) = (t = Task(() -> nothing); schedule(t); wait(t); 2.0 * c[1])

println("julia ", VERSION, ", Enzyme ", pkgversion(Enzyme), ", ", Threads.nthreads(), " threads")
for (name, f) in (("yield", f_yield), ("wait", f_wait))
    try
        g = only(Enzyme.gradient(Reverse, Const(f), [0.7]))
        println(name, ": ", g[1], " (expected 2.0)")
    catch e
        println(name, ": ", first(sprint(showerror, e), 200))
    end
end
