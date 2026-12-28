# The stray 80 B of gpena/Bramble.jl#1651, written up in `../threadteams_policy.md`.
# Run from the repository root.
#
#     julia --startup-file=no --threads=2 docs/notes/internals/threadteams_first_yield.jl
#
# Without an argument no package is loaded: the first `yield()` a thread makes builds that
# thread's work queue (`Base.workqueue_for`, an `IntrusiveLinkedListSynchronized{Task}`).
# Printing through a pipe or waiting builds the queue too, so nothing may do either before
# the first measurement.
#
# With a number of seconds it runs the loop of the issue, ThreadTeams alone, for that long:
#
#     julia --startup-file=no --project=test --threads=2 \
#         docs/notes/internals/threadteams_first_yield.jl 300 [warm]
#
# Every measured warm region runs under `Profile.Allocs` at sample rate 1, and a region that
# allocates has the type, size and stack of each allocation printed. `warm` is the control:
# the main thread yields once before any region is measured. The stray is rare, so a short
# run may find none without `warm` as well.
@noinline y() = (yield(); nothing)
precompile(y, ())
function first_yield()
    a = @allocated y()
    b = @allocated y()
    println("YIELD first=", a, " second=", b)
    t = Threads.@spawn begin
        c = @allocated y()
        d = @allocated y()
        (Threads.threadid(), c, d)
    end
    println("YIELD spawned task (thread, first, second)=", fetch(t))
    return nothing
end
if isempty(ARGS)
    first_yield()
    exit()
end

using Profile
using ThreadTeams: ThreadTeams, run_chunks, StaticSchedule

const S = StaticSchedule(; busy = :serial)

# `N` makes each region a new type, so each one is compiled and warmed on its own.
struct F{N}
    v::Vector{Float64}
end

@inline function (f::F{N})(c::Int) where {N}
    for i in 1:20
        @inbounds f.v[c] += sin(N * i * f.v[c])
    end
    return nothing
end

@noinline region(f::G) where {G} = (run_chunks(f, 2, S); nothing)

@noinline function profiled(f::G) where {G}
    Profile.Allocs.clear()
    Profile.Allocs.start(; sample_rate = 1)
    w0 = Base.tls_world_age()
    b = @allocated region(f)
    w1 = Base.tls_world_age()
    Profile.Allocs.stop()
    return b, w0, w1
end

@noinline function three(f::G, n::Int) where {G}
    region(f)
    out = Any[]
    for k in 1:3
        b, w0, w1 = profiled(f)
        b == 0 && continue
        r = Profile.Allocs.fetch()
        push!(out, (n, k, b, w0, w1, r.allocs))
    end
    return out
end

function main(seconds)
    t = time()
    n = 0
    found = 0
    while time() - t < seconds && found < 4
        n += 1
        for (m, k, b, w0, w1, allocs) in Base.invokelatest(three, F{n}(ones(2)), n)
            found += 1
            println("ALLOCS type ", m, " call ", k, " bytes=", b, " world ", w0, " -> ", w1,
                " allocations=", length(allocs))
            for a in allocs
                println("  ", a.type, " size=", a.size, " task=", a.task, " stack:")
                for fr in a.stacktrace[1:min(end, 14)]
                    println("      ", fr)
                end
            end
            flush(stdout)
        end
    end
    println("ALLOCS types=", n, " strays=", found)
    return nothing
end

"warm" in ARGS && yield()
main(parse(Int, ARGS[1]))
