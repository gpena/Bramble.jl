# Reproducer for gpena/Bramble.jl#1657 with no Bramble in it, the script of
# EnzymeAD/Enzyme.jl#4422: after a `@simd` loop over `CartesianIndices` stores a constant into
# an array of three or more dimensions, Enzyme's reverse mode leaves most of the array's shadow
# uncleared. The `.md` beside this file says more.
#
# Each count is the number of shadow entries left non-zero, and the right answer is 0 every
# time. Keep the default `--check-bounds=auto`: under `yes` every count is 0. From the
# repository root:
#
#     julia --startup-file=no --project=. --threads=1 \
#         docs/notes/internals/ad_reductions/1657_simd_constant_store.jl
#
# Enzyme is loaded from a temporary environment when the active one lacks it, with a copy of
# the Manifest in the working directory, which must hold it.
if Base.find_package("Enzyme") === nothing
    let e = mktempdir()
        write(joinpath(e, "Project.toml"), "[deps]\nEnzyme = \"7da242da-08ed-463a-9acd-ee780be4f1d9\"\n")
        cp(joinpath(pwd(), "Manifest.toml"), joinpath(e, "Manifest.toml"))
        push!(LOAD_PATH, e)
    end
end
using Enzyme

function zero_simd!(out)
    @inbounds @simd for I in CartesianIndices(out)
        out[I] = 0.0
    end
    return nothing
end

function zero_plain!(out)
    @inbounds for I in CartesianIndices(out)
        out[I] = 0.0
    end
    return nothing
end

# Every entry is overwritten, so reverse mode should clear the whole shadow.
function left(f!, dims)
    out = rand(dims...)
    d_out = one.(out)
    Enzyme.autodiff(Reverse, Const(f!), Const, Duplicated(out, d_out))
    return count(!iszero, d_out)
end

for dims in ((4, 3), (4, 3, 5), (4, 3, 5, 2))
    println(dims, ": @simd ", left(zero_simd!, dims), ", plain ", left(zero_plain!, dims),
        " of ", prod(dims), " shadow entries left")
end
