module FormSplitFileCoverageTests

# Code the file splits of v4.4.0 part 5 left below the nightly per-file coverage floor (90%):
# no other test reaches it. A call that the compiler can inline reports no hit, so the
# one-line methods go through `invokelatest`.

using Test
using Bramble
import Bramble
using Bramble: CpuSerial
using LinearAlgebra: Diagonal
using SparseArrays: SparseMatrixCSC, nonzeros, rowvals, getcolptr
using ..TestUtils: ghost_mesh

const U2 = Bramble.TrialFunction{2}()
const V2 = Bramble.TestFunction{2}()
const BOTH = ((true, true), (true, true))

@testset "ghost forms print, name space" begin
    G = gridspace(ghost_mesh(CpuSerial(), (6, 7)); ghosts = :boundary)
    a = form(G, G, (u, v) -> innerₕ(u, v))
    l = form(G, v -> innerₕ(1.0, v))
    @test sprint(show, a) == "GhostBilinearForm{2D}($G → $G)"
    @test sprint(show, l) == "GhostLinearForm{2D}($G)"
    @test Bramble.test_space(l) === G
end

@testset "a facet-marked function" begin
    m = Bramble._FacetExtrapolated(U2, BOTH)
    offsets = Bramble.stencil_offsets(m)
    # the point, and one to three steps inward across each of the four marked facets
    @test length(offsets) == 1 + 4 * 3
    @test allunique(offsets)
    @test issorted(offsets)
    @test Bramble.expression(m) == Bramble.expression(U2)
    # unmarked for the walk's interior: a sum of two marked functions is a sum of the two
    # functions themselves
    s = invokelatest(Bramble._unmark, m + m)
    @test s isa Bramble.OperatorAdd
    @test s.left_op === U2 && s.right_op === U2
    # no facet marked: the reach is the function's own
    @test Bramble.stencil_offsets(Bramble._FacetExtrapolated(U2, ((false, false), (false, false)))) ==
          Bramble.stencil_offsets(U2)
end

@testset "interpolation node traits" begin
    node = πₕ(U2)
    @test Bramble.expression(node) == "πₕ(" * Bramble.expression(U2) * ")"
    @test !invokelatest(Bramble._is_source_only, node)
    trial, test = Bramble.TrialSide(), Bramble.TestSide()
    # a function that is no interpolation names its slot uninterpolated
    @test !invokelatest(Bramble._all_interpolated, trial, U2)
    @test !invokelatest(Bramble._has_interp, trial, U2)
    # the other side's function names no slot of this side, so it counts as interpolated
    @test invokelatest(Bramble._all_interpolated, trial, V2)
    @test invokelatest(Bramble._all_interpolated, test, U2)
end

@testset "a surface label left unresolved" begin
    err = try
        Bramble._throw_surface_unresolved(Int)
        nothing
    catch e
        e
    end
    @test err isa ArgumentError
    @test occursin("surface label was left unresolved in Int", err.msg)
end

@testset "device Kronecker factors on host" begin
    # the device storage types hold any vector, so a host one stands in for a device array
    d = Bramble._KronDeviceDiagonal([1.0, 2.0, 3.0])
    A = SparseMatrixCSC(3, 3, [1, 2, 4, 5], [1, 2, 3, 3], [4.0, 5.0, 6.0, 7.0])
    s = Bramble._KronDeviceSparse(
        Int32.(getcolptr(A)), Int32.(rowvals(A)), copy(nonzeros(A)))
    @test eltype(d) === Float64 && eltype(typeof(d)) === Float64
    @test eltype(s) === Float64 && eltype(typeof(s)) === Float64
    @test Bramble._kron_host_factor(d) == Diagonal([1.0, 2.0, 3.0])
    @test Bramble._kron_host_factor(s) == A
    @test Bramble._kron_host_factor(s) isa SparseMatrixCSC{Float64, Int}
    @test Bramble._kron_host_factor(A) === A
    # without `BramblePolyesterExt` the batched line product only throws
    if Base.get_extension(Bramble, :BramblePolyesterExt) === nothing
        @test_throws ArgumentError Bramble._batch_kron_lines!(
            nothing, nothing, nothing, nothing, 0.0, nothing, nothing, 1)
    end
end

end
