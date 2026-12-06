module ExportersVtkCollectionTests

using Test
using Bramble
using WriteVTK
using LightXML

# `.pvd` XML: real parsing this time (see test/exporters/vtk_export.jl for the plain-text
# `occursin` checks that suffice for a single `.vtr`). A collection's own correctness lives
# in the `<DataSet>` entries -- their count, their `timestep` values, and that the files they
# name actually exist -- so this reads the XML with `LightXML` (the library WriteVTK itself
# writes with) rather than grepping the text.
function _dataset_entries(pvd_path::AbstractString)
    xdoc = parse_file(pvd_path)
    xroot = root(xdoc)
    collection = something(find_element(xroot, "Collection"))
    entries = [(
                   timestep = parse(Float64, attribute(c, "timestep")),
                   file = attribute(c, "file")
               ) for c in child_elements(collection)]
    free(xdoc)
    return entries
end

@testset "VTK time-series collection" begin
    @testset "do-block: non-uniform times, values" begin
        Ωₕ = mesh(domain(interval(0.0, 1.0) × interval(0.0, 1.0)), (5, 4), (true, true))
        Wₕ = gridspace(Ωₕ)
        times = (0.0, 0.1, 0.35, 1.0)  # deliberately non-uniform

        mktempdir() do dir
            pvd_path = joinpath(dir, "series")
            files = export_vtk(pvd_path) do pvd
                # The wrapper holds the WriteVTK collection in a concrete field (an
                # abstract one costs a dynamic dispatch per written step).
                @test isconcretetype(fieldtype(typeof(pvd), :pvd))
                for (i, t) in enumerate(times)
                    uₕ = Rₕ(Wₕ, x -> t * (x[1] + x[2]))
                    pvd[t] = (joinpath(dir, "step_$i"), Ωₕ, "u" => uₕ)
                end
            end
            @test length(files) == length(times) + 1  # + the .pvd itself
            @test all(isfile, files)

            entries = _dataset_entries(pvd_path * ".pvd")
            @test length(entries) == length(times)
            @test [e.timestep for e in entries] == collect(times)
            @test all(e -> isfile(joinpath(dir, e.file)), entries)
        end
    end

    @testset "do-block: composite field, 1D axis" begin
        Ωₕ = mesh(domain(interval(0.0, 1.0) × interval(0.0, 1.0)), (4, 4), (true, true))
        Vₕ = gridspace(Ωₕ)^Val(2)

        Ω1 = mesh(domain(interval(0.0, 1.0)), 6, true)
        W1 = gridspace(Ω1)

        mktempdir() do dir
            pvd_path = joinpath(dir, "mixed")
            export_vtk(pvd_path) do pvd
                vₕ = Rₕ(Vₕ, x -> (x[1], x[2]))
                pvd[0.0] = (joinpath(dir, "vec"), Ωₕ, "velocity" => vₕ)

                u1 = Rₕ(W1, sin)
                pvd[1.0] = (joinpath(dir, "curve"), Ω1, "u" => u1)
            end

            # The per-file content is vtk_export.jl's ("Composite field", "1D export"),
            # written by the same per-step writer; what the series owes is both files.
            @test isfile(joinpath(dir, "vec.vtr"))
            @test isfile(joinpath(dir, "curve.vtr"))

            entries = _dataset_entries(pvd_path * ".pvd")
            @test length(entries) == 2
        end
    end

    @testset "do-block: exception keeps valid file" begin
        Ωₕ = mesh(domain(interval(0.0, 1.0)), 5, true)
        Wₕ = gridspace(Ωₕ)

        mktempdir() do dir
            pvd_path = joinpath(dir, "partial")
            @test_throws ErrorException export_vtk(pvd_path) do pvd
                uₕ = Rₕ(Wₕ, x -> x[1])
                pvd[0.0] = (joinpath(dir, "ok"), Ωₕ, "u" => uₕ)
                error("simulated failure mid-series")
            end

            @test isfile(pvd_path * ".pvd")
            entries = _dataset_entries(pvd_path * ".pvd")
            @test length(entries) == 1
            @test only(entries).timestep == 0.0
        end
    end

    @testset "do-block: wrong-sized field refused" begin
        X = interval(0.0, 1.0) × interval(0.0, 1.0)
        Ωc = mesh(domain(X), (3, 4), (false, false))
        Ωf = mesh(domain(X), (5, 6), (false, false))
        uc = Rₕ(gridspace(Ωc), x -> x[1])
        uf = Rₕ(gridspace(Ωf), x -> x[1])

        mktempdir() do dir
            pvd_path = joinpath(dir, "bad")
            @test_throws ArgumentError("\"u\" has size (5, 6), but the mesh has (3, 4) points") export_vtk(
                pvd_path
            ) do pvd
                pvd[0.0] = (joinpath(dir, "ok"), Ωc, "u" => uc)
                pvd[1.0] = (joinpath(dir, "s"), Ωc, "u" => uf)
            end
            @test length(_dataset_entries(pvd_path * ".pvd")) == 1
        end
    end

    @testset "do-block: append" begin
        Ωₕ = mesh(domain(interval(0.0, 1.0)), 5, true)
        Wₕ = gridspace(Ωₕ)

        mktempdir() do dir
            pvd_path = joinpath(dir, "grown")
            export_vtk(pvd_path) do pvd
                pvd[0.0] = (joinpath(dir, "a"), Ωₕ, "u" => Rₕ(Wₕ, x -> x[1]))
            end
            export_vtk(pvd_path; append = true) do pvd
                pvd[1.0] = (joinpath(dir, "b"), Ωₕ, "u" => Rₕ(Wₕ, x -> 2x[1]))
            end

            entries = _dataset_entries(pvd_path * ".pvd")
            @test length(entries) == 2
            @test [e.timestep for e in entries] == [0.0, 1.0]
        end
    end

    @testset "Fallback stubs, called directly" begin
        @test_throws "export_vtk requires WriteVTK.jl" Bramble._export_vtk_collection(identity, 42)
    end
end

# A duck-typed solution: `t`, `u` and `sol(t)` are all `export_vtk(filename, Wₕ, sol)` reads,
# so no SciMLBase is needed here. `sol(t)` interpolates linearly, as `build_solution` does
# (test/ext/sciml_ext.jl pins the call against the real type).
struct _LinearSolution
    t::Vector{Float64}
    u::Vector{Vector{Float64}}
end
function (s::_LinearSolution)(τ)
    k = clamp(searchsortedlast(s.t, τ), 1, length(s.t) - 1)
    w = (τ - s.t[k]) / (s.t[k + 1] - s.t[k])
    return s.u[k] .+ w .* (s.u[k + 1] .- s.u[k])
end

# `sol(t)` records how many step files (not the `.pvd`) are in `dir` at that moment.
struct _StreamProbeSol
    n::Int
    dir::String
    seen::Vector{Int}
end
function (s::_StreamProbeSol)(t)
    push!(s.seen, count(f -> !endswith(f, ".pvd"), readdir(s.dir)))
    return fill(float(t), s.n)
end

# The appended data of a `.vtr` is compressed, so what a step wrote is checked by writing
# the expected snapshot directly and comparing the two files' bytes.
_bytes(path::AbstractString) = read(path)

@testset "VTK solution export" begin
    Ωₕ = mesh(domain(interval(0.0, 1.0) × interval(0.0, 1.0)), (4, 4), (true, true))
    Wₕ = gridspace(Ωₕ)
    Vₕ = Wₕ^Val(2)

    u0 = collect(parent(Rₕ(Wₕ, x -> x[1])))
    u1 = collect(parent(Rₕ(Wₕ, x -> x[1] + x[2])))
    u2 = collect(parent(Rₕ(Wₕ, x -> 2 * (x[1] + x[2]))))
    ts = [0.0, 0.4, 1.0]  # non-uniform, on purpose
    sol = _LinearSolution(ts, [u0, u1, u2])

    @testset "every saved step" begin
        mktempdir() do dir
            pvd_path = joinpath(dir, "sol")
            files = export_vtk(pvd_path, Wₕ, sol)
            @test length(files) == length(ts) + 1

            entries = _dataset_entries(pvd_path * ".pvd")
            @test [e.timestep for e in entries] == ts
            @test [e.file for e in entries] == ["sol_1.vtr", "sol_2.vtr", "sol_3.vtr"]
            @test all(e -> isfile(joinpath(dir, e.file)), entries)

            xml = read(joinpath(dir, entries[1].file), String)
            @test occursin(r"Name=\"u\"[^>]*NumberOfComponents=\"1\"", xml)

            # Each step wrote its own state.
            for (i, u) in enumerate((u0, u1, u2))
                export_vtk(joinpath(dir, "direct"), Ωₕ, "u" => element(Wₕ, u))
                @test _bytes(joinpath(dir, "sol_$i.vtr")) == _bytes(joinpath(dir, "direct.vtr"))
            end
        end

        @test Bramble._step_times(sol, nothing) == ts
        @test [Bramble._step_state(sol, nothing, i, t) for (i, t) in enumerate(ts)] == [u0, u1, u2]
    end

    @testset "interpolated times, custom field name" begin
        mktempdir() do dir
            pvd_path = joinpath(dir, "sol_interp")
            interp_times = range(0.0, 1.0; length = 5)
            export_vtk(pvd_path, Wₕ, sol; name = "temperature", times = interp_times)

            entries = _dataset_entries(pvd_path * ".pvd")
            @test length(entries) == length(interp_times)
            @test [e.timestep for e in entries] ≈ collect(interp_times)

            xml = read(joinpath(dir, entries[1].file), String)
            @test occursin(r"Name=\"temperature\"[^>]*NumberOfComponents=\"1\"", xml)
        end

        # Linear interpolation: t = 0.25 is 0.625 of the way across [0, 0.4], and t = 0.75
        # is 0.35/0.6 of the way across [0.4, 1].
        itimes = Bramble._step_times(sol, range(0.0, 1.0; length = 5))
        @test itimes == collect(range(0.0, 1.0; length = 5))
        states = [Bramble._step_state(sol, itimes, i, t) for (i, t) in enumerate(itimes)]
        @test states[1] ≈ u0
        @test states[2] ≈ u0 .+ 0.625 .* (u1 .- u0)
        @test states[3] ≈ u1 .+ (0.1 / 0.6) .* (u2 .- u1)
        @test states[4] ≈ u1 .+ (0.35 / 0.6) .* (u2 .- u1)
        @test states[5] ≈ u2
    end

    @testset "interpolated times stream states" begin
        mktempdir() do dir
            probe = _StreamProbeSol(ndofs(Wₕ), dir, Int[])
            export_vtk(joinpath(dir, "s"), Wₕ, probe; times = (0.0, 0.5, 1.0))
            @test probe.seen == [0, 1, 2]
        end
    end

    @testset "composite space, string and tuple name" begin
        vu = [collect(float.(1:ndofs(Vₕ))), collect(2.0 .* (1:ndofs(Vₕ)))]
        vsol = _LinearSolution([0.0, 1.0], vu)

        mktempdir() do dir
            export_vtk(joinpath(dir, "vec"), Vₕ, vsol; name = "vel")
            xml = read(joinpath(dir, "vec_1.vtr"), String)
            @test occursin(r"Name=\"vel\"[^>]*NumberOfComponents=\"2\"", xml)
            export_vtk(joinpath(dir, "direct"), Ωₕ, "vel" => element(Vₕ, vu[1]))
            @test _bytes(joinpath(dir, "vec_1.vtr")) == _bytes(joinpath(dir, "direct.vtr"))

            export_vtk(joinpath(dir, "cmp"), Vₕ, vsol; name = ("ux", "uy"))
            for i in 1:2
                xml = read(joinpath(dir, "cmp_$i.vtr"), String)
                @test occursin(r"Name=\"ux\"[^>]*NumberOfComponents=\"1\"", xml)
                @test occursin(r"Name=\"uy\"[^>]*NumberOfComponents=\"1\"", xml)
                @test !occursin("NumberOfComponents=\"2\"", xml)

                ux, uy = components(element(Vₕ, vu[i]))
                export_vtk(joinpath(dir, "direct"), Ωₕ, "ux" => ux, "uy" => uy)
                @test _bytes(joinpath(dir, "cmp_$i.vtr")) == _bytes(joinpath(dir, "direct.vtr"))
            end
        end
    end

    @testset "tuple name of the wrong length refused" begin
        mktempdir() do dir
            @test_throws ArgumentError("name has length 3, but the space has 2 components") export_vtk(
                joinpath(dir, "v"), Vₕ, sol; name = ("a", "b", "c")
            )
            @test_throws ArgumentError("name has length 1, but the space has 2 components") export_vtk(
                joinpath(dir, "v"), Vₕ, sol; name = ("a",)
            )
            @test_throws ArgumentError("name has length 2, but the space has 1 component") export_vtk(
                joinpath(dir, "w"), Wₕ, sol; name = ("a", "b")
            )
            @test isempty(readdir(dir))
        end
    end

    @testset "Function field derived each step" begin
        calls = Tuple{Float64, Vector{Float64}}[]
        err = (t, uₕ) -> (push!(calls, (t, collect(parent(uₕ)))); t .* parent(uₕ))

        mktempdir() do dir
            export_vtk(joinpath(dir, "d"), Wₕ, sol, "err" => err)
            @test [c[1] for c in calls] == ts
            @test [c[2] for c in calls] == [u0, u1, u2]

            for (i, (t, u)) in enumerate(zip(ts, (u0, u1, u2)))
                xml = read(joinpath(dir, "d_$i.vtr"), String)
                @test occursin("Name=\"u\"", xml) && occursin("Name=\"err\"", xml)
                # The result of the call is what is written, beside the solution.
                export_vtk(joinpath(dir, "direct"), Ωₕ, "u" => element(Wₕ, u), "err" => t .* u)
                @test _bytes(joinpath(dir, "d_$i.vtr")) == _bytes(joinpath(dir, "direct.vtr"))
            end
        end
    end

    @testset "static field written each step" begin
        kₕ = Rₕ(Wₕ, x -> x[2])
        raw = collect(1.0:length(parent(kₕ)))

        mktempdir() do dir
            export_vtk(joinpath(dir, "k"), Wₕ, sol, "k" => kₕ, "raw" => raw)
            for (i, u) in enumerate((u0, u1, u2))
                export_vtk(joinpath(dir, "direct"), Ωₕ, "u" => element(Wₕ, u), "k" => kₕ, "raw" => raw)
                @test _bytes(joinpath(dir, "k_$i.vtr")) == _bytes(joinpath(dir, "direct.vtr"))
            end
        end
    end
end

end # module ExportersVtkCollectionTests
