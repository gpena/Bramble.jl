module BrambleVTKExt

using Bramble:
               Bramble,
               AbstractMeshType,
               export_vtk,
               domain,
               interval,
               ×,
               mesh,
               gridspace,
               Rₕ,
               _vtk_axes,
               _vtk_data

using WriteVTK: WriteVTK, vtk_grid, vtk_save, paraview_collection
using PrecompileTools: @setup_workload, @compile_workload

function _vtk_file(filename::AbstractString, Ωₕ::AbstractMeshType, fields)
    vtk = vtk_grid(filename, _vtk_axes(Ωₕ)...)
    for (name, data) in fields
        vtk[name] = _vtk_data(name, Ωₕ, data)
    end
    return vtk
end

function Bramble._export_vtk(
        filename::AbstractString, Ωₕ::AbstractMeshType, fields::Pair...
)
    return vtk_save(_vtk_file(filename, Ωₕ, fields))
end

# Wraps the `WriteVTK.CollectionFile` (a type WriteVTK does not make public) so that
# `pvd[t] = (filename, Ωₕ, fields...)` can be a `Base.setindex!` method without committing
# type piracy: neither `CollectionFile` nor `Tuple` belongs to Bramble, so the method needs a
# Bramble-owned first argument to be legal. The parameter keeps the field concrete without
# importing the non-public `CollectionFile` name just to annotate it. Not exported -- the
# user only ever sees it as the `pvd` argument of their own `do`-block.
struct _VTKCollection{P}
    pvd::P
end

function Base.setindex!(coll::_VTKCollection, entry::Tuple, t::Real)
    filename, Ωₕ, fields... = entry
    coll.pvd[t] = _vtk_file(filename, Ωₕ, fields)
    return coll
end

# `paraview_collection(filename; append) do pvd ... end` already closes over `try`/`finally`
# and calls `vtk_save` on both a normal return and an exception (verified by hand: an error
# raised mid-loop still leaves a `.pvd` with every step assigned before it, and one raised
# before any assignment still leaves a valid empty `<Collection/>`) -- nothing further to
# add here beyond wrapping the raw `CollectionFile` `f` receives.
function Bramble._export_vtk_collection(f::Function, filename::AbstractString; append::Bool = false)
    return paraview_collection(filename; append = append) do pvd
        f(_VTKCollection(pvd))
    end
end

# The stand-in solution of the precompile workload below: `sol.t`, `sol.u` and `sol(t)` are
# all the solution method of `export_vtk` (src/exporters/vtk_export.jl) reads, and no solver
# package is available at this dependency level to integrate anything.
struct _PrecompileSolution
    t::Vector{Float64}
    u::Vector{Vector{Float64}}
end
(sol::_PrecompileSolution)(t) = sol.u[1] .+ t .* (sol.u[2] .- sol.u[1])

# Warms `export_vtk` (the public entry point calling `_export_vtk` above) for a 1D and a 2D
# mesh, writing to a scratch directory removed once precompilation finishes. Only reachable
# once `WriteVTK` is loaded, so only this extension's own precompile pass reaches it.
# The solution method is warmed once per method, saved steps and `times`, which covers both
# branches of `_step_times` and `_step_state`.
if Bramble.PRECOMPILE_WORKLOAD
    @setup_workload begin
        Ωₕ1 = mesh(domain(interval(0.0, 1.0)), 5, true)
        Ωₕ2 = mesh(domain(interval(0.0, 1.0) × interval(0.0, 1.0)), (4, 4), (true, true))
        W1 = gridspace(Ωₕ1)
        W2 = gridspace(Ωₕ2)
        u1 = Rₕ(W1, x -> x[1])
        u2 = Rₕ(W2, x -> x[1] * x[2])
        sol = _PrecompileSolution([0.0, 1.0], [collect(parent(u2)), 2 .* parent(u2)])

        @compile_workload begin
            mktempdir() do dir
                export_vtk(joinpath(dir, "pc1"), Ωₕ1, "u" => u1)
                export_vtk(joinpath(dir, "pc2"), u2)

                export_vtk(joinpath(dir, "pc3")) do pvd
                    for (i, t) in enumerate((0.0, 0.5, 1.0))
                        uₜ = Rₕ(W2, x -> t * x[1] * x[2])
                        pvd[t] = (joinpath(dir, "pc3_$i"), Ωₕ2, "u" => uₜ)
                    end
                end

                export_vtk(joinpath(dir, "pc4"), W2, sol, "k" => u2, "tu" => (t, uₕ) -> t .* parent(uₕ))
                export_vtk(joinpath(dir, "pc5"), W2, sol; times = (0.0, 0.5, 1.0))
            end
        end
    end
end

end
