module ExportersVtkExportTests

using Test
using Bramble
using WriteVTK
using ..TestUtils: WITH_3D_TESTS

# `export_vtk` is a thin wrapper: it reshapes what is already there (`to_matrix`, whose
# correctness is pinned in test/space/vector_elements.jl) and hands it to WriteVTK, which
# writes its own well-formed XML. So what is worth checking here is the wiring: that a
# 1D mesh does not hit the "not implemented" wall the exporter this replaces had, that a
# composite element becomes a multi-component vector field rather than one field per
# component, and that a call with no WriteVTK loaded fails with a message that says why
# rather than a bare MethodError (not the XML byte-for-byte, which is WriteVTK's job to
# get right, not this package's to re-verify).
#
# `Base.read` on the produced file, rather than opening it in ParaView, is enough: the
# structural facts under test (extents, field names, component counts) are all in the
# header, in plain text ahead of the compressed appended data. The values are compressed,
# so they are checked where Bramble produces them instead: `_vtk_axes` and `_vtk_data`, on
# a non-uniform mesh, where a uniform range or a zeroed or swapped component would show.

@testset "VTK export" begin
    @testset "1D export" begin
        Ωₕ = mesh(domain(interval(0.0, 1.0)), 6, false)   # non-uniform, on purpose
        Wₕ = gridspace(Ωₕ)
        uₕ = Rₕ(Wₕ, sin)

        # The values handed to WriteVTK: the compressed appended data is not read back.
        @test Bramble._vtk_data("u", Ωₕ, uₕ) == sin.(points(Ωₕ))
        @test Bramble._vtk_axes(Ωₕ) == (points(Ωₕ), [0.0])

        mktempdir() do dir
            files = export_vtk(joinpath(dir, "u"), Ωₕ, "u" => uₕ)
            @test length(files) == 1
            @test isfile(only(files))

            xml = read(only(files), String)
            @test occursin("RectilinearGrid", xml)
            # 6 points along x, one along the degenerate y and z axes: extent is
            # point-count minus one in each direction.
            @test occursin("WholeExtent=\"0 5 0 0 0 0\"", xml)
            @test occursin(r"Name=\"u\"[^>]*NumberOfComponents=\"1\"", xml)
        end
    end

    @testset "Space in place of the mesh" begin
        Ωₕ = mesh(domain(interval(0.0, 1.0) × interval(0.0, 1.0)), (5, 4), (true, true))
        Wₕ = gridspace(Ωₕ)
        uₕ = Rₕ(Wₕ, x -> sin(x[1]) * x[2])
        vₕ = Rₕ(Wₕ, x -> x[1] + x[2])

        mktempdir() do dir
            # The same file as the mesh call, byte for byte, and not a FieldError from the
            # solution method, which would read `sol.t` off the pair (#1472).
            fs = only(export_vtk(joinpath(dir, "s"), Wₕ, "u" => uₕ))
            fm = only(export_vtk(joinpath(dir, "m"), Ωₕ, "u" => uₕ))
            @test read(fs, String) == read(fm, String)
            @test occursin("WholeExtent=\"0 4 0 3 0 0\"", read(fs, String))

            # Every pair is written, not only the first.
            two = only(export_vtk(joinpath(dir, "two"), Wₕ, "u" => uₕ, "w" => vₕ))
            xml = read(two, String)
            @test occursin(r"Name=\"u\"[^>]*NumberOfComponents=\"1\"", xml)
            @test occursin(r"Name=\"w\"[^>]*NumberOfComponents=\"1\"", xml)
            twom = only(export_vtk(joinpath(dir, "twom"), Ωₕ, "u" => uₕ, "w" => vₕ))
            @test xml == read(twom, String)

            # A solution still goes to the solution method, not to this one.
            sol = (t = [0.0, 1.0], u = [copy(parent(uₕ)), copy(parent(vₕ))])
            @test length(export_vtk(joinpath(dir, "sol"), Wₕ, sol)) == 3   # two steps and the .pvd
        end
    end

    @testset "2D export" begin
        Ωₕ = mesh(domain(interval(0.0, 1.0) × interval(0.0, 1.0)), (5, 4), (true, true))
        Wₕ = gridspace(Ωₕ)
        uₕ = Rₕ(Wₕ, x -> sin(x[1]) * x[2])

        mktempdir() do dir
            f1 = only(export_vtk(joinpath(dir, "a"), Ωₕ, "u" => uₕ))
            f2 = only(export_vtk(joinpath(dir, "b"), uₕ))   # shorthand, named "u"
            @test read(f1, String) == read(f2, String)

            xml = read(f1, String)
            @test occursin("WholeExtent=\"0 4 0 3 0 0\"", xml)
        end
    end

    @testset "Composite field" begin
        Ωₕ = mesh(domain(interval(0.0, 1.0) × interval(0.0, 1.0)), (5, 4), (false, true))
        Wₕ = gridspace(Ωₕ)
        Vₕ = Wₕ^Val(2)
        vₕ = Rₕ(Vₕ, x -> (x[1], x[2]))

        # One array per component, in order, each shaped like the grid; the axes are the
        # mesh's own (non-uniform in x) points rather than a uniform range.
        X, Y = points(Ωₕ)
        @test Bramble._vtk_data("v", Ωₕ, vₕ) == ([x for x in X, y in Y], [y for x in X, y in Y])
        @test Bramble._vtk_axes(Ωₕ) == (X, Y)

        mktempdir() do dir
            f = only(export_vtk(joinpath(dir, "v"), Ωₕ, "velocity" => vₕ))
            xml = read(f, String)
            @test occursin(r"Name=\"velocity\"[^>]*NumberOfComponents=\"2\"", xml)
        end
    end

    @testset "heterogeneous composite refused" begin
        Ω = domain(interval(0.0, 1.0))
        Wa = gridspace(mesh(Ω, 5, true))
        Wb = gridspace(mesh(Ω, 5, false))
        c = Rₕ(Wa × Wb, (x -> x[1], x -> x[1]))
        # Leaves sharing one mesh are the positive control.
        cc = Rₕ(Wb × Wb, (x -> x[1], x -> 2x[1]))

        @test_throws ArgumentError Bramble._vtk_data("c", mesh(Wa), c)
        mktempdir() do dir
            @test_throws ArgumentError export_vtk(joinpath(dir, "t"), c)
            @test_throws "different meshes" export_vtk(joinpath(dir, "t"), mesh(Wa), "c" => c)
            @test !ispath(joinpath(dir, "t.vtr"))
            f = only(export_vtk(joinpath(dir, "ok"), cc))
            @test isfile(f)
            @test occursin("NumberOfComponents=\"2\"", read(f, String))
        end
    end

    # Runs nightly: `unit` builds no 3D mesh.
    WITH_3D_TESTS && @testset "3D export" begin
        Ωₕ = mesh(
            domain(box((0.0, 0.0, 0.0), (1.0, 1.0, 1.0))), (3, 4, 3), (true, true, true)
        )
        Wₕ = gridspace(Ωₕ)
        uₕ = Rₕ(Wₕ, x -> x[1] + x[2] + x[3])
        raw = reshape(collect(1.0:ndofs(Wₕ)), 3, 4, 3)

        mktempdir() do dir
            f = only(export_vtk(joinpath(dir, "m"), Ωₕ, "u" => uₕ, "raw" => raw))
            xml = read(f, String)
            @test occursin("WholeExtent=\"0 2 0 3 0 2\"", xml)
            @test occursin(r"Name=\"u\"[^>]*NumberOfComponents=\"1\"", xml)
            @test occursin(r"Name=\"raw\"[^>]*NumberOfComponents=\"1\"", xml)
        end
    end

    @testset "wrong-sized field refused" begin
        X = interval(0.0, 1.0) × interval(0.0, 1.0)
        Ωc = mesh(domain(X), (3, 4), (false, false))
        Ωf = mesh(domain(X), (5, 6), (false, false))
        Ω1 = mesh(domain(interval(0.0, 1.0)), 9, false)
        Wc = gridspace(Ωc)
        uc = Rₕ(Wc, x -> x[1])
        uf = Rₕ(gridspace(Ωf), x -> x[1])
        vc = Rₕ(Wc × Wc, x -> (x[1], x[2]))
        vf = Rₕ(gridspace(Ωf) × gridspace(Ωf), x -> (x[1], x[2]))

        mktempdir() do dir
            p(s) = joinpath(dir, s)
            ok = export_vtk(
                p("ok"), Ωc, "u" => uc, "v" => vc, "w" => reshape(collect(1.0:12.0), 3, 4)
            )
            @test length(ok) == 1
            @test length(export_vtk(p("ok1"), Ω1, "u" => collect(1.0:9.0))) == 1

            # a flat vector of `npoints` values, as `u = A \ F` gives, is the reshaped array
            flat = collect(1.0:12.0)
            fflat = only(export_vtk(p("flat"), Ωc, "u" => flat))
            fshaped = only(export_vtk(p("shaped"), Ωc, "u" => reshape(flat, 3, 4)))
            @test read(fflat) == read(fshaped)
            @test Bramble._vtk_data("u", Ωc, flat) == reshape(flat, 3, 4)
            @test Bramble._vtk_data("u", Ωc, view(flat, 1:12)) == reshape(flat, 3, 4)

            @test_throws ArgumentError("\"u\" has size (5, 6), but the mesh has (3, 4) points") export_vtk(
                p("a"), Ωc, "u" => uf
            )
            @test_throws ArgumentError("\"u\" has length 30, but the mesh has 12 points") export_vtk(
                p("b"), Ωc, "u" => parent(uf)
            )
            @test_throws ArgumentError("\"u\" has length 6, but the mesh has 12 points") export_vtk(
                p("c"), Ωc, "u" => ones(6)
            )
            @test_throws ArgumentError("\"u\" has size (4, 3), but the mesh has (3, 4) points") export_vtk(
                p("d"), Ωc, "u" => ones(4, 3)
            )
            @test_throws ArgumentError("\"v\" has size (5, 6), but the mesh has (3, 4) points") export_vtk(
                p("e"), Ωc, "v" => vf
            )
            @test_throws ArgumentError("\"u\" has length 8, but the mesh has 9 points") export_vtk(
                p("f"), Ω1, "u" => ones(8)
            )
            @test_throws ArgumentError export_vtk(p("g"), Ωc, "ok" => uc, "u" => uf)
        end
    end

    @testset "Non-Array AbstractArray field data" begin
        Ωₕ = mesh(domain(interval(0.0, 1.0) × interval(0.0, 1.0)), (5, 4), (false, false))
        backing = collect(1.0:40.0)
        field = reshape(view(backing, 1:20), 5, 4)   # a ReshapedArray over a SubArray
        @test !(field isa Array)
        copied = Bramble._vtk_data("view", Ωₕ, field)
        @test copied isa Array{Float64, 2}
        @test copied == [Float64(i + 5 * (j - 1)) for i in 1:5, j in 1:4]

        mktempdir() do dir
            f = only(export_vtk(joinpath(dir, "v"), Ωₕ, "view" => field))
            xml = read(f, String)
            @test occursin("WholeExtent=\"0 4 0 3 0 0\"", xml)
            @test occursin(r"Name=\"view\"[^>]*NumberOfComponents=\"1\"", xml)
        end
    end

    # WriteVTK serialises on `vtk[name] = data`, so a host field is handed over without a
    # copy; a field over a view must still be copied into an `Array`.
    @testset "Host field shared, view field copied" begin
        Ωₕ = mesh(domain(interval(0.0, 1.0) × interval(0.0, 1.0)), (6, 5), (false, false))
        Wₕ = gridspace(Ωₕ)
        uₕ = Rₕ(Wₕ, x -> x[1] * x[2])
        @test parent(uₕ) isa Vector{Float64}
        d = Bramble._vtk_data("u", Ωₕ, uₕ)
        @test d isa Array{Float64, 2}
        @test d == reshape(parent(uₕ), 6, 5)
        @test Base.mightalias(d, parent(uₕ))
        Bramble._vtk_data("u", Ωₕ, uₕ)
        @test @allocated(Bramble._vtk_data("u", Ωₕ, uₕ)) < sizeof(parent(uₕ))

        backing = collect(1.0:60.0)
        vₕ = Bramble.VectorElement(view(backing, 1:30), Wₕ)
        c = Bramble._vtk_data("v", Ωₕ, vₕ)
        @test c isa Array{Float64, 2}
        @test c == reshape(1.0:30.0, 6, 5)
        @test !Base.mightalias(c, backing)

        short = Bramble.VectorElement(zeros(29), Wₕ)
        @test_throws DimensionMismatch Bramble._vtk_data("u", Ωₕ, short)
    end

    # Not tested via the public `export_vtk` is what it does when WriteVTK has not been
    # loaded. Once this file's `using WriteVTK` above runs, the extension is active for the
    # rest of this process: multiple dispatch has already resolved `_export_vtk`'s
    # specialization over its `::Any` fallback for any `AbstractMeshType` argument,
    # permanently, since Julia does not un-load a method. Reproducing the unloaded case
    # honestly needs a subprocess that never touches WriteVTK, which nothing else in test/
    # does (only benchmark/benchmarks.jl spawns Julia, for timing), which is disproportionate
    # machinery for one error string. Checked by hand instead: `export_vtk("x", Ωₕ)` without
    # `using WriteVTK` gives "export_vtk requires WriteVTK.jl. Add `using WriteVTK` before
    # calling this function.", which is also in the docstring's own words.
    #
    # The fallback stub itself is still directly reachable, though: the extension's method
    # is a strict *specialization* of `_export_vtk(::AbstractString, ::Any, ::Pair...)` over
    # `::AbstractMeshType`, not a replacement of it, so a second positional argument that is
    # not an `AbstractMeshType` still resolves to the generic stub regardless of whether
    # WriteVTK is loaded.
    @testset "Fallback stub, called directly" begin
        @test_throws "export_vtk requires WriteVTK.jl" Bramble._export_vtk("x", 42)
    end
end

end # module ExportersVtkExportTests
