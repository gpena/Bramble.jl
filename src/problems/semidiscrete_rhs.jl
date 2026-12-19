# semidiscrete_rhs.jl: `SemidiscretizeRHS`, the matrix-free explicit right-hand side
# `uₕ' = M⁻¹(F(t) - A uₕ)` for a `Semidiscretization` (`semidiscrete.jl`) with no Dirichlet
# constraints, `M`'s diagonal folded into a precomputed scaling instead of left for a solver
# to factorise at every step.

# --- The matrix-free explicit right-hand side --------------------------------------- #
#
# `M uₕ' = F(t) - A uₕ` (the residual above) is deliberately *not* divided by `M`: that
# residual is handed to SciML as an `ODEFunction` carrying `M` as its own `mass_matrix`,
# and the solver factorises `M` itself -- the only correct way to do it once any Dirichlet
# row is constrained, since a constrained row of `M` is zero and dividing by it is nonsense
# (that zero row *is* the algebraic constraint `0 = g(x, t) - uₕ[i]`, not an equation for
# `uₕ'[i]`).
#
# `M` is genuinely invertible everywhere only when there is no such row at all --
# `NoConstraints`, the plain `M = diag(weights)` the discrete `L²` inner product always
# assembles into. Only then does `uₕ' = M⁻¹(F(t) - A uₕ)` mean the same thing as the
# constrained residual above, and only then is dividing by `M`'s diagonal, once, outside
# the time loop, a valid substitute for a mass-matrix-aware solver -- gpena/Bramble.jl#163's
# whole premise ("H is diagonal") holds for this one case, not in general: a caller's own
# `mass` keyword to `semidiscretize` can be any `BilinearForm`, including a non-diagonal
# one, so this is checked here rather than assumed.

"""
    SemidiscretizeRHS{S,V,C}

The right-hand side of `uₕ' = M⁻¹(F(t) - A uₕ)`, `M` folded into a precomputed diagonal
scaling rather than solved for -- for a [`Semidiscretization`](@ref) with no Dirichlet
constraints, where that fold is valid. Built by [`semidiscretize_rhs`](@ref); callable with
the `(du, u, p, t)` signature a plain (non-mass-matrix) `SciMLBase.ODEProblem` expects.

Named `SemidiscretizeRHS`/[`semidiscretize_rhs`](@ref) rather than the free function
`semidiscretize_rhs!(du, u, p, t)` gpena/Bramble.jl#163 proposes: that signature is exactly
`SciMLBase.ODEFunction`'s own, which leaves no argument to pass a
[`Semidiscretization`](@ref) or the precomputed scaling through -- both have to be closed
over somehow, and a callable struct is what every other stateful callable in this package
does instead of a closure (`Semidiscretization` itself, `TypeCachedOperator`).

The `csr` field holds the compressed-row pattern of `A` that a [`CpuPolyester`](@ref) or
[`CpuThreadTeams`](@ref) space with `reassemble = false` multiplies by (see
[`semidiscretize_rhs`](@ref)), and is `nothing` otherwise. The `twins` field caches, per
element type of a `u` the state cannot hold (a `ForwardDiff.Dual`), the right-hand side of
the residual's twin at that type.
"""
struct SemidiscretizeRHS{S <: Semidiscretization, V <: AbstractVector, C}
    sd::S
    inv_mass_diag::V
    csr::C
    twins::Dict{DataType, Any}
end

# `M`'s own storage, not `weights(space(sd))`: `mass` is a caller-supplied keyword to
# `semidiscretize`, so the diagonal actually assembled -- which the default `innerₕ(u, v)`
# happens to make equal to `weights`, but a coefficient-scaled custom `mass` would not --
# is what has to be inverted.
function _diagonal_or_throw(M::SparseMatrixCSC)
    n = size(M, 1)
    d = zeros(eltype(M), n)
    nz = nonzeros(M)
    rv = rowvals(M)
    for j in 1:n
        rng = nzrange(M, j)
        if length(rng) > 1 || (length(rng) == 1 && rv[first(rng)] != j)
            throw(
                ArgumentError(
                "semidiscretize_rhs requires a diagonal mass matrix; column $j of the " *
                "assembled `mass` form has an off-diagonal entry.",
            ),
            )
        end
        length(rng) == 1 && (d[j] = nz[first(rng)])
    end
    return d
end

# Generic `AbstractMatrix` fallback (the matrix-type seam, gpena/Bramble.jl#12): no
# `nonzeros`/`rowvals` to walk on a dense-backend matrix, so the off-diagonal check reads
# every entry directly instead.
function _diagonal_or_throw(M::AbstractMatrix)
    n = size(M, 1)
    d = zeros(eltype(M), n)
    for j in 1:n, i in 1:n

        if i == j
            d[j] = M[i, j]
        elseif !iszero(M[i, j])
            throw(
                ArgumentError(
                "semidiscretize_rhs requires a diagonal mass matrix; column $j of the " *
                "assembled `mass` form has an off-diagonal entry.",
            ),
            )
        end
    end
    return d
end

"""
    semidiscretize_rhs(sd::Semidiscretization) -> SemidiscretizeRHS

Build the matrix-free right-hand side of `uₕ' = M⁻¹(F(t) - A uₕ)` from `sd`, folding `M`'s
diagonal into a precomputed scaling instead of leaving `M` for a solver to factorise at
every step -- valid only because `M` is diagonal and, here, invertible everywhere.

Requires `sd` to have been built with `dirichlet = nothing`: any Dirichlet label makes the
corresponding row of `M` zero by construction (see [`semidiscretize`](@ref)), which is an
algebraic constraint on `uₕ`, not an equation for `uₕ'` -- there is no `uₕ'` value that
divides it away. Also requires `mass_matrix(sd)` to actually be diagonal: the default
`mass` (the discrete `L²` inner product) always assembles diagonally, but a caller-supplied
`mass` keyword to [`semidiscretize`](@ref) need not.

When the space's execution policy is [`CpuPolyester`](@ref) (`using Polyester` required),
`sd` was built with `reassemble = false` and `A` is a `SparseMatrixCSC`, the product `A u`
runs one row per `Polyester.@batch` iteration, each row writing its own entry of `du`.
Under [`CpuThreadTeams`](@ref) (`using ThreadTeams` required) the same rows run on the team
in `Threads.nthreads()` slabs, each summed in the same order, so `du` equals
`CpuPolyester`'s bit for bit; at one thread the team runs the serial column product. That
needs `A`'s pattern in compressed-row order, which is built here once. It takes two `Int`
arrays of length `nnz(A)` (the column of each entry, and its position in `nonzeros(A)`) and
one of length `size(A, 1) + 1`, and costs about three products to build. The values are not
copied. They are read from `A` itself at every call, so editing
`nonzeros(operator_matrix(sd))` afterwards is seen. A change to `A`'s stored pattern is not
seen, and if it changes `nnz(A)` the call falls back to the serial product. The row sums run
in a different order than the serial column product, so the result agrees with
[`CpuSerial`](@ref)'s to rounding, not bit for bit. With `reassemble = true`, `A` changes
at every step and a fresh copy would cost more than the threads save. That case, like every
other policy, keeps the serial product.

It writes into `sd`'s buffers, so it serves one task at a time, and a `semidiscretize_rhs`
of a shared `sd` is not enough: call [`semidiscretize`](@ref) once per task and build the
right-hand side from that one, with the sharing rules given there.

# Examples

```julia
using Bramble: semidiscretize_rhs
sd = semidiscretize(a, l)  # no `dirichlet` keyword: NoConstraints
rhs = semidiscretize_rhs(sd)
prob = ODEProblem(rhs, parent(u₀), (0.0, 1.0))  # no mass_matrix to factorise
sol = solve(prob, Tsit5())
```

See also [`semidiscretize`](@ref), [`ode_problem`](@ref).
"""
function semidiscretize_rhs(sd::Semidiscretization)
    sd.constraints isa NoConstraints || throw(
        ArgumentError(
        "semidiscretize_rhs requires a Semidiscretization with dirichlet = nothing " *
        "(NoConstraints): a Dirichlet row's zero mass-matrix entry is an algebraic " *
        "constraint, not something `M⁻¹` can be taken through. Got constraints of " *
        "kind $(typeof(sd.constraints)).",
    ),
    )
    d = _diagonal_or_throw(mass_matrix(sd))
    any(iszero, d) && throw(
        ArgumentError("semidiscretize_rhs: the assembled mass matrix has a zero diagonal entry."),
    )
    A = operator_matrix(sd)
    return SemidiscretizeRHS(sd, inv.(d), _rhs_csr(execution_policy(sd.space), sd.reassemble, A),
        Dict{DataType, Any}())
end

# The right-hand side of the residual's twin at element type `T` (`_state_twin`), built at
# the first call there with its own inverse mass diagonal and pattern. Untyped, so the
# barrier keeps it out of the typed path.
@noinline function _rhs_twin(rhs::SemidiscretizeRHS, ::Type{T}) where {T}
    return get!(() -> semidiscretize_rhs(_state_twin(rhs.sd, T)), rhs.twins, T)
end

# The compressed-row pattern of `A` the `CpuPolyester` or `CpuThreadTeams` product walks,
# with the policy that runs it: `rowptr[i]:rowptr[i + 1] - 1` are row `i`'s entries,
# `colval[k]` the column of entry `k` and `perm[k]` its index in `nonzeros(A)`. Only the
# pattern is kept, not the values, so the product reads `A`'s current values and an
# in-place edit of them is never stale.
struct _CSRPattern{P <: CpuPolicy}
    policy::P
    rowptr::Vector{Int}
    colval::Vector{Int}
    perm::Vector{Int}
end

# Transposing a copy of `A` whose values are their own positions `1:nnz(A)` gives the
# row-major pattern and, as its values, the permutation into `nonzeros(A)`. Every other case
# keeps no pattern and runs the serial column product.
_rhs_csr(policy, reassemble, A) = nothing
function _rhs_csr(policy::Union{CpuPolyester, CpuThreadTeams}, ::Val{false},
        A::SparseMatrixCSC)
    n = SparseArrays.nnz(A)
    P = SparseMatrixCSC(size(A)..., Vector{Int}(A.colptr), Vector{Int}(rowvals(A)[1:n]),
        collect(1:n))
    Pt = copy(transpose(P))
    return _CSRPattern(policy, Pt.colptr, rowvals(Pt), nonzeros(Pt))
end

# `du .-= A u`: the serial column product, or the row-parallel one over the pattern. A
# pattern whose entry count no longer matches `A`'s (an entry inserted or dropped since
# `semidiscretize_rhs`) would index past `nonzeros(A)`, so that case runs serially, as does a
# team at one thread. That is decided here, at the call, so `_rhs_csr` keeps one return type.
_rhs_spmv!(du, A, ::Nothing, u) = mul!(du, A, u, -1, 1)
# The row loop runs under `@inbounds`, so the lengths `mul!` would check are checked here.
function _rhs_spmv!(du, A::SparseMatrixCSC, csr::_CSRPattern, u)
    length(csr.perm) == SparseArrays.nnz(A) || return mul!(du, A, u, -1, 1)
    (length(du) == size(A, 1) && length(u) == size(A, 2)) || _throw_rhs_dims(du, A, u)
    csr.policy isa CpuThreadTeams && _team_serial() && return _csc_sub_mul!(du, A, u)
    _csr_spmv!(csr.policy, du, csr.rowptr, csr.colval, csr.perm, nonzeros(A), u)
    return du
end

# `mul!(du, A, u, -1, 1)` as `mul!` sums it, the columns in order, but a plain loop, which
# Enzyme differentiates with no rule for `SparseArrays`' product.
function _csc_sub_mul!(du, A::SparseMatrixCSC, u)
    nz, rv, cp = nonzeros(A), rowvals(A), A.colptr
    @inbounds for j in axes(A, 2)
        axj = -u[j]
        for k in cp[j]:(cp[j + 1] - 1)
            du[rv[k]] += nz[k] * axj
        end
    end
    return du
end

@inline _csr_spmv!(::CpuPolyester, args::Vararg{Any, N}) where {N} = _late(
    _batch_csr_spmv!, args...)

# One row `i` of the product, `du[i] - Σₖ nzval[perm[k]] * u[colval[k]]`, summed in
# `_batch_csr_spmv!`'s order. A named type, not a closure, so the team's row sweep and its
# Enzyme rule (`_team_csr_spmv!`) share one kernel that a rule can match by type.
struct _CSRRow{D, R, C, P, N, U, T}
    du::D
    rowptr::R
    colval::C
    perm::P
    nzval::N
    u::U
    z::T
end

@inline function (r::_CSRRow)(i)
    acc = r.z
    @inbounds for k in r.rowptr[i]:(r.rowptr[i + 1] - 1)
        acc += r.nzval[r.perm[k]] * r.u[r.colval[k]]
    end
    return @inbounds r.du[i] - acc
end

# `_batch_csr_spmv!`'s rows on the team: each row sums in that method's order and writes
# only its own `du[i]`, so the result is `CpuPolyester`'s to the bit. The row, arrays and
# the `z` beside them, crosses `_team_for!` behind a `Ref` for Enzyme's calling convention
# (`_sweep_for!`'s team method gives the reason). `_team_csr_spmv!` takes no policy, so
# that `BrambleEnzymeExt` can rule it with the argument list of `_batch_csr_spmv!`.
@inline _csr_spmv!(::CpuThreadTeams, args::Vararg{Any, N}) where {N} = _team_csr_spmv!(args...)

@noinline function _team_csr_spmv!(du, rowptr, colval, perm, nzval, u)
    z = zero(promote_type(eltype(du), eltype(nzval), eltype(u)))
    row = _CSRRow(du, rowptr, colval, perm, nzval, u, z)
    _team_for!(du, 1:(length(rowptr) - 1), Ref(row))
    return nothing
end

@noinline function _throw_rhs_dims(du, A, u)
    throw(
        DimensionMismatch(
        "the operator matrix has size $(size(A)), but du has length $(length(du)) and u " *
        "has length $(length(u))",
    ),
    )
end

"""
    _batch_csr_spmv!(du, rowptr, colval, perm, nzval, u) -> Nothing

[`CpuPolyester`](@ref)'s explicit right-hand-side product, filled by `BramblePolyesterExt`:
`du[i] -= Σₖ nzval[perm[k]] * u[colval[k]]` over `k in rowptr[i]:(rowptr[i + 1] - 1)`, with
`(rowptr, colval, perm)` the compressed-row pattern of `A` and `nzval = nonzeros(A)`, one
row `i` per `Polyester.@batch` iteration. Its `src/` method only throws, naming Polyester;
`BramblePolyesterExt` defines the one that runs.
"""
@noinline function _batch_csr_spmv!(du, rowptr, colval, perm, nzval, u)
    return _throw_cpubatch_without_polyester(:_batch_csr_spmv!)
end

"""
    (rhs::SemidiscretizeRHS)(du, u, p, t) -> du

Evaluate `du = M⁻¹(F(t) - A u)`, the explicit right-hand side [`semidiscretize_rhs`](@ref)
built.

Under [`CpuSerial`](@ref) it allocates nothing (**0 bytes**) under the same condition the
underlying [`Semidiscretization`](@ref) residual does: `eltype(du)` and `typeof(t)`
matching the assembled element type. Under [`CpuPolyester`](@ref) a warm call allocates
nothing either: its sweeps pass `@batch` only plain arrays and isbits values, so Polyester's
argument box stays on the stack. Under [`CpuThreadTeams`](@ref) a warm call allocates
nothing too.

A `u` the state cannot hold (a `ForwardDiff.Dual` `u`) is evaluated by the right-hand side
of the residual's twin at that type, built once and cached, so automatic differentiation
gives the Jacobian of `M⁻¹(F(t) - A u)`; it is refused where the residual's is. That call
reaches the twin through an untyped cache, so it allocates.
"""
function (rhs::SemidiscretizeRHS)(du::AbstractVector, u::AbstractVector, p, t)
    sd = rhs.sd
    # Folded at compile time: a `u` the state holds takes the path below, unchanged.
    if !_step_prelude!(sd, u, p, t)
        _rhs_twin(rhs, eltype(u))(du, u, p, t)
        return du
    end
    _sd_refill_coefficients!(sd.jacobian_form, u)

    # The operator before the source, as in the `Semidiscretization` residual: a `build`
    # whose `refill!` also sets data the source reads would otherwise leave `F` at the
    # previous call's `t`.
    A = _refresh_operator!(sd, sd.reassemble, du, t)

    F = _source_buffer(sd, du, t)
    _assemble_source!(F, sd, sd.constraints, p, t)

    copyto!(du, F)
    _rhs_spmv!(du, A, rhs.csr, u)
    du .*= rhs.inv_mass_diag
    return du
end
