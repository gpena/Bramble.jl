"""
    export_vtk(filename::AbstractString, Ωₕ::AbstractMeshType, fields::Pair...) -> Vector{String}
    export_vtk(filename::AbstractString, Wₕ::AbstractSpaceType, field::Pair, fields::Pair...) -> Vector{String}
    export_vtk(filename::AbstractString, uₕ::VectorElement, name::AbstractString = "u") -> Vector{String}

Write `Ωₕ`, and any number of named fields over it, to a VTK rectilinear grid file
(`.vtr`).

Each entry in `fields` is `name => data`, where `data` is a [`VectorElement`](@ref) over a
grid space on `Ωₕ` (scalar or composite), a plain array already shaped like the grid, or
a flat vector of one value per mesh point in the mesh's own order.
A field, or a composite's component, whose size is not the mesh's throws an
`ArgumentError`, as does a composite whose components live on different meshes. Export
each component against its own mesh.
The second method takes the grid space `Wₕ` in place of the mesh and writes the same file as
`mesh(Wₕ)` would. The third is a shorthand for a single field, named `"u"` unless told
otherwise.

A 1D mesh gets a degenerate second axis rather than being refused: VTK has no dedicated 1D
grid type, but a rectilinear grid one point deep in `y` opens and renders correctly.

Requires [WriteVTK.jl](https://github.com/JuliaVTK/WriteVTK.jl); call `using WriteVTK` before
calling this.

# Examples

```julia
using Bramble, WriteVTK

Ωₕ = mesh(domain(interval(0.0, 1.0) × interval(0.0, 1.0)), (20, 20), (true, true))
Wₕ = gridspace(Ωₕ)
uₕ = Rₕ(Wₕ, x -> sin(x[1]) * x[2])

export_vtk("solution", Ωₕ, "u" => uₕ)   # writes solution.vtr
export_vtk("solution", uₕ)              # the same field, named "u"
```

See also `export_vtk(f::Function, filename)` below, for a time series of these.
"""
function export_vtk(filename::AbstractString, Ωₕ::AbstractMeshType, fields::Pair...)
    return _export_vtk(filename, Ωₕ, fields...)
end

function export_vtk(filename::AbstractString, Wₕ::AbstractSpaceType, field::Pair, fields::Pair...)
    return export_vtk(filename, mesh(Wₕ), field, fields...)
end

function export_vtk(filename::AbstractString, uₕ::VectorElement, name::AbstractString = "u")
    return export_vtk(filename, mesh(uₕ), name => uₕ)
end

# Errors by default, same idiom as `metal_backend`/`_metal_backend`: a helpful message
# rather than a bare `MethodError` when the weak dependency has not been loaded. The
# `BrambleVTKExt` extension overrides this with the real implementation.
#
# `Ωₕ` is untyped here on purpose. `export_vtk` above already restricts it to
# `AbstractMeshType`, so nothing is given up by loosening it in this internal fallback,
# but the extension's method has to be a strict *specialization* of this one rather than an
# identical signature, or loading it overwrites a method during precompilation, which Julia
# refuses.
function _export_vtk(::AbstractString, ::Any, ::Pair...)
    return error(
        "export_vtk requires WriteVTK.jl. Add `using WriteVTK` before calling this " *
        "function.",
    )
end

# What `vtk_grid` for a rectilinear grid wants for its coordinate axes and what `vtk[name] =
# ...` wants for one field's data. Neither touches a WriteVTK type -- both only reshape what
# Bramble already has -- so they live here rather than in `BrambleVTKExt`.
#
# `vtk_grid` wants at least two coordinate vectors, `z` defaulting to a single point when
# omitted. A 1D mesh gets a degenerate second axis for the same reason, built by hand since
# there is only one axis to pad.
_vtk_axes(Ωₕ::AbstractMeshType{1}) = (host_points(Ωₕ), [zero(eltype(Ωₕ))])
_vtk_axes(Ωₕ::AbstractMeshType) = host_points(Ωₕ)

# A scalar space gives an array shaped like the grid: `reshape(uₕ)` already reshapes a
# `VectorElement`'s flat storage that way, in the same column-major order `points(Ωₕ)`'s
# axes imply, so no permutation is needed. A composite space gives a `Tuple` of them:
# WriteVTK reads `length(data)` off a `Tuple` as the number of vector components, one array
# per component. Wrapping each with `Array` brings a device-backed field's storage to the
# host before `WriteVTK` sees it. A plain array passed as field data gets the same copy
# unless it is already an `Array`. A scalar field stored in an `Array` is shared, not
# copied, since WriteVTK serialises the values on `vtk[name] = data` and keeps no reference.
function _vtk_data(name, Ωₕ::AbstractMeshType, uₕ::VectorElement{<:CompositeGridSpace})
    _require_one_mesh("export_vtk", uₕ)
    return map(c -> _vtk_data(name, Ωₕ, Array(reshape(c))), components(uₕ))
end
_vtk_data(name, Ωₕ::AbstractMeshType, uₕ::VectorElement) = _vtk_data(name, Ωₕ, Array(reshape(uₕ)))
function _vtk_data(name, Ωₕ::AbstractMeshType, uₕ::VectorElement{<:ScalarGridSpace, <:Any, <:Array})
    # `reshape(uₕ)` checks the length against the grid; `reshape` of the `Array` shares it.
    return _vtk_data(name, Ωₕ, reshape(parent(uₕ), size(reshape(uₕ))))
end
_vtk_data(name, Ωₕ::AbstractMeshType, a::AbstractArray) = _vtk_data(name, Ωₕ, Array(a))

# A flat vector of `prod(npoints(Ωₕ, Tuple))` values, such as the `u = A \ F` of a linear
# solve, is Bramble's own column-major order, the grid's order, so it is reshaped. That is
# what `export_pgfplots` does too. A field of any other size is refused here, worded as
# `export_pgfplots` words it. Left alone, WriteVTK rejects a field whose length is not the
# mesh's, and writes an array of the right length but another shape, such as a transposed
# matrix, against the wrong points.
function _vtk_data(name, Ωₕ::AbstractMeshType, a::Array)
    dims = npoints(Ωₕ, Tuple)
    size(a) == dims ||
        throw(ArgumentError("\"$name\" has size $(size(a)), but the mesh has $dims points"))
    return a
end
function _vtk_data(name, Ωₕ::AbstractMeshType, a::Vector)
    dims = npoints(Ωₕ, Tuple)
    length(a) == prod(dims) || throw(
        ArgumentError(
        "\"$name\" has length $(length(a)), but the mesh has $(prod(dims)) points"
    ),
    )
    return reshape(a, dims)
end

"""
    export_vtk(f::Function, filename::AbstractString; append::Bool = false) -> Vector{String}

Write a ParaView time-series collection (`.pvd`) alongside the `.vtr` file each step of `f`
writes, closing the collection when `f` returns *and* when it throws -- an interrupted run
leaves a valid, readable partial animation rather than truncated XML.

`f` is called with a collection handle `pvd`; assign into it with `pvd[t] = (step_filename,
Ωₕ, fields...)`, the same `(filename, Ωₕ, name => data, ...)` shape [`export_vtk`](@ref)
itself takes, once per time value `t`. Steps do not need a uniform spacing: `t` is recorded
exactly as given, which is what an adaptive `OrdinaryDiffEq` integrator's own saved times
already are.

# Keywords
- `append`: `true` to append new steps to an existing `.pvd` at `filename` rather than
  overwrite it (default `false`).

Requires [WriteVTK.jl](https://github.com/JuliaVTK/WriteVTK.jl); call `using WriteVTK` before
calling this.

# Examples

```julia
using Bramble, WriteVTK

Ωₕ = mesh(domain(interval(0.0, 1.0)), 41, true)
Wₕ = gridspace(Ωₕ)

export_vtk(joinpath(mktempdir(), "wave")) do pvd
    for (i, t) in enumerate((0.0, 0.3, 1.0))
        uₕ = Rₕ(Wₕ, x -> sin(x[1] - t))
        pvd[t] = ("step_\$(lpad(i, 3, '0'))", Ωₕ, "u" => uₕ)
    end
end
```

See also `export_vtk(filename, Ωₕ, fields...)` above, for a single snapshot, and
`export_vtk(filename, Wₕ, sol, fields...)` below, for a one-call solution export.
"""
function export_vtk(f::Function, filename::AbstractString; append::Bool = false)
    return _export_vtk_collection(f, filename; append = append)
end

# Same fallback idiom as `_export_vtk` above: the extension specializes the second,
# `::Any`-typed argument down to `AbstractString`, a strict specialization rather than an
# identical signature.
function _export_vtk_collection(::Function, ::Any; kwargs...)
    return error(
        "export_vtk requires WriteVTK.jl. Add `using WriteVTK` before calling this " *
        "function.",
    )
end

"""
    export_vtk(filename::AbstractString, Wₕ::AbstractSpaceType, sol, fields::Pair...;
               name = "u", times = nothing) -> Vector{String}

Write an ODE solution `sol` -- the result of solving an [`ode_problem`](@ref) -- as a
ParaView time-series collection (`.pvd`), one `.vtr` step per saved (or interpolated)
time, with the solution and any further fields in each step.

`sol` is anything with `sol.t`, `sol.u` and `sol(t)`, which a solver's `SciMLBase` solution
is, so no solver package needs to be loaded. `sol.u[i]` is a plain coefficient vector with
no shape of its own; `Wₕ`, the space the problem was built over, is what turns it back
into a properly reshaped field, the same way [`element`](@ref)`(Wₕ, ::AbstractVector)`
does anywhere else.

Each entry in `fields` is `name => data`, written beside the solution at every step. A
`Function` is called as `f(t, uₕ)`, with `t` the step's time and `uₕ` the step's solution
as a [`VectorElement`](@ref), and its result is written like any field of
[`export_vtk`](@ref)`(filename, Ωₕ, fields...)`: a derived quantity such as an error is
recomputed each step. Any other `data` is written unchanged at every step, for a
coefficient or a fixed reference field.

# Keywords
- `name`: how the solution is named. A string (default `"u"`) writes one field, which on a
  composite space is one vector. A tuple of strings, one per component, writes one scalar
  field per component; any other length throws an `ArgumentError`.
- `times`: `nothing` (default) writes exactly `sol`'s own saved steps, at their true,
  possibly non-uniform values -- the common case for an adaptive integrator. With an
  iterable of times, each is sampled from `sol`'s continuous interpolation (`sol(t)`).

Requires [WriteVTK.jl](https://github.com/JuliaVTK/WriteVTK.jl); call `using WriteVTK` before
calling this.

# Examples

```julia
using Bramble, WriteVTK, OrdinaryDiffEqBDF

prob = ode_problem(sd, u₀, I)
sol = solve(prob, FBDF())

export_vtk(joinpath(mktempdir(), "solution"), Wₕ, sol)                       # every saved step
export_vtk(joinpath(mktempdir(), "solution"), Wₕ, sol; times = 0:0.1:1.0)     # interpolated

# A fixed field and one computed from each step, beside the solution
export_vtk(joinpath(mktempdir(), "solution"), Wₕ, sol,
    "k" => kₕ, "twice" => (t, uₕ) -> 2 .* parent(uₕ))
```

See also [`ode_problem`](@ref), [`element`](@ref).
"""
function export_vtk(
        filename::AbstractString, Wₕ::AbstractSpaceType, sol, fields::Pair...;
        name::Union{AbstractString, Tuple{Vararg{AbstractString}}} = "u", times = nothing
)
    _check_component_names(name, Wₕ)
    ts = _step_times(sol, times)
    Ωₕ = mesh(Wₕ)
    # Each state is evaluated as its step is written, so a failing `sol(t)` leaves the
    # earlier steps on disk.
    return export_vtk(filename) do pvd
        for (i, t) in enumerate(ts)
            uₕ = element(Wₕ, _step_state(sol, times, i, t))
            extra = map(f -> first(f) => _field_value(last(f), t, uₕ), fields)
            pvd[t] = (_step_name(filename, i, length(ts)), Ωₕ, _solution_fields(name, uₕ)..., extra...)
        end
    end
end

# Padded step index, so filenames sort the same way their times do -- cosmetic only,
# WriteVTK's own `relpath` bookkeeping in `collection_add_timestep` does not care.
_step_name(filename::AbstractString, i::Integer, n::Integer) = string(filename, "_", lpad(i, ndigits(n), '0'))

# The times and states `export_vtk(filename, Wₕ, sol)` writes. Without `times`, `sol`'s own
# saved steps, non-uniform and all, each already a plain coefficient vector. Given `times`,
# each state is sampled from `sol`'s continuous interpolation (`sol(t)`, the same call
# `heat_equation.jl`'s surface plot uses). Only the times are collected up front, since
# `_step_name` needs their count; each state is read as its step is written.
_step_times(sol, ::Nothing) = sol.t
_step_times(_, times) = collect(times)
_step_state(sol, ::Nothing, i, _) = sol.u[i]
_step_state(sol, _, i, t) = sol(t)

# One field for a string `name`, which on a composite space is one VTK vector, or one scalar
# field per component for a tuple of names.
_solution_fields(name::AbstractString, uₕ) = (name => uₕ,)
function _solution_fields(names::Tuple, uₕ)
    cs = components(uₕ)
    return ntuple(k -> names[k] => cs[k], length(names))
end

_check_component_names(::AbstractString, ::AbstractSpaceType) = nothing
function _check_component_names(names::Tuple, Wₕ::AbstractSpaceType)
    n = leaf_count(Wₕ)
    length(names) == n || throw(
        ArgumentError(
        "name has length $(length(names)), but the space has $n component$(n == 1 ? "" : "s")"
    ),
    )
    return nothing
end

# A `Function` in `fields` is derived from the step; anything else is the same at every step.
_field_value(f::Function, t, uₕ) = f(t, uₕ)
_field_value(data, _, _) = data
