# ext/BrambleKroneckerExt/fdm_factorizations.jl: the two factorisations `fdm_solve` builds:
# the symmetric-definite eigenproblem (LAPACK `sygvd`) and the generalised Schur form
# (`gges3`, its pointer cache in `__init__`), with their workspaces and the in-place
# decompositions. `ext/BrambleKroneckerExt.jl` includes `fdm_factorizations.jl` after
# `fdm_classify.jl`; the solve that applies them is in `fdm_solve.jl`.

# The LAPACK workspace of one axis's symmetric-definite eigenproblem (`xsygvd`), sized by a
# query at build so that `_fdm_decompose!` allocates nothing: `B` takes a copy of `M_d` (and
# then its Cholesky factor), `w` the eigenvalues, `info` LAPACK's status.
struct _SygvdWork{T}
    B::Matrix{T}
    w::Vector{T}
    work::Vector{T}
    iwork::Vector{BlasInt}
    info::Vector{BlasInt}
end

# `A Q = B Q Λ`, `Q' B Q = I` in place: `A` becomes `Q`, `g.w` the eigenvalues. This is the
# call `eigen(Symmetric(A), Symmetric(B))` makes (`LAPACK.sygvd!(1, 'V', 'U', A, B)`), with
# `g`'s stored buffers in place of the ones `sygvd!` allocates. Returns LAPACK's `info`.
for (sygvd, T) in ((:dsygvd_, :Float64), (:ssygvd_, :Float32))
    @eval function _sygvd!(A::Matrix{$T}, g::_SygvdWork{$T}, lwork::BlasInt, liwork::BlasInt)
        n = size(A, 1)
        ld = max(1, n)
        ccall((@blasfunc($sygvd), libblastrampoline), Cvoid,
            (Ref{BlasInt}, Ref{UInt8}, Ref{UInt8}, Ref{BlasInt},
                Ptr{$T}, Ref{BlasInt}, Ptr{$T}, Ref{BlasInt},
                Ptr{$T}, Ptr{$T}, Ref{BlasInt}, Ptr{BlasInt},
                Ref{BlasInt}, Ptr{BlasInt}, Clong, Clong),
            1, 'V', 'U', n,
            A, ld, g.B, ld,
            g.w, g.work, lwork, g.iwork,
            liwork, g.info, 1, 1)
        return g.info[1]
    end
end

# The workspace for an `n x n` axis, `A` its (unread) input. Only Float32 and Float64 reach
# the query: no LAPACK takes another eltype, which `fdm_solve` cannot factorise.
function _SygvdWork(A::Matrix{T}, query::Bool) where {T}
    n = size(A, 1)
    g = _SygvdWork{T}(Matrix{T}(undef, n, n), Vector{T}(undef, n), Vector{T}(undef, 1),
        Vector{BlasInt}(undef, 1), zeros(BlasInt, 1))
    query || return g
    # `lwork = liwork = -1` returns the optimal sizes in `work[1]` and `iwork[1]`.
    LinearAlgebra.LAPACK.chkargsok(_sygvd!(A, g, BlasInt(-1), BlasInt(-1)))
    resize!(g.work, BlasInt(g.work[1]))
    resize!(g.iwork, g.iwork[1])
    return g
end

# The factorisation `fdm_solve` applies: everything before the apply, done once
# (classification, restriction, per-axis generalised eigenproblem, `Λ_total`, singularity
# refusal), plus the workspace that lets `ldiv!` on host vectors allocate nothing. `u`/`w`
# are the two ping-pong buffers of the solved (interior, under `:boundary`) unknowns;
# `u3[d]`/`w3[d]` are the same memory viewed as `(pre, n_d, post)` for the axis-`d` mode
# product, built here because a `reshape` per application would allocate. `interior` holds
# the linear indices of the solved unknowns in the full vector (empty for
# `dirichlet = nothing`). `M[d]`, `A[d]` are the dense restricted mass and operator of axis
# `d` and `c_m` the mass coefficient, from which `_fdm_decompose!` recomputes `Q`, `Λ` (and
# `λ`, `vec(Λ)`) through the LAPACK workspaces `lapack`; `precond` words its refusal.
# `fdm_factorize!` refills `M`, `A` and `c_m` by replaying `recipe`; `valid` is false from
# the moment it starts writing them until it succeeds, and `ldiv!` refuses meanwhile.
# `form` and `op` hold what `fdm_factorize!(f, a)` reuses (`_fdm_record!`), `nothing` until
# then. Mutable so that the function barrier behind them receives `f` without a box.
mutable struct _FDMFactorization{T, D}
    n::Int
    boundary::Bool
    interior::Vector{Int}
    Q::NTuple{D, Matrix{T}}
    Λ::Array{T, D}
    λ::Vector{T}
    u::Vector{T}
    w::Vector{T}
    u3::NTuple{D, Array{T, 3}}
    w3::NTuple{D, Array{T, 3}}
    M::NTuple{D, Matrix{T}}
    A::NTuple{D, Matrix{T}}
    c_m::Base.RefValue{T}
    precond::Bool
    lapack::NTuple{D, _SygvdWork{T}}
    recipe::_FDMRecipe{T, D}
    valid::Base.RefValue{Bool}
    form::Base.RefValue{Any}
    op::Base.RefValue{Any}
end

function _fdm_slabs(v::Vector, dims::NTuple{D, Int}) where {D}
    ntuple(d -> reshape(v, prod(dims[1:(d - 1)]; init = 1), dims[d],
            prod(dims[(d + 1):end]; init = 1)), Val(D))
end

# `precond`: factorise the Laplacian-like part `K_L` of `K` (see `_fdm_axis_data`), and word
# every refusal for `fdm_preconditioner`.
function _fdm_factorize(K::KroneckerLinearOperator{T, D}, dirichlet;
        precond::Bool = false) where {T, D}
    (dirichlet === nothing || dirichlet === :boundary) ||
        _throw_fdm_bad_dirichlet(dirichlet; precond = precond)
    T <: Real || _throw_fdm_complex_form(T; precond = precond)
    dims_full = K.dims
    boundary = dirichlet === :boundary
    rng = ntuple(d -> boundary ? (2:(dims_full[d] - 1)) : (1:dims_full[d]), Val(D))
    dims = map(length, rng)
    interior = boundary ? vec(LinearIndices(dims_full)[rng...]) : Int[]
    if prod(dims) == 0
        # A 2-point axis leaves no interior: every unknown is a Dirichlet one, and zero.
        Z = ntuple(d -> zeros(T, dims[d], dims[d]), Val(D))
        return _fdm_symmetric(K.n, boundary, interior, Z, map(copy, Z), zero(T), dims,
            precond, _fdm_no_recipe(T, Val(D)))
    end
    M, A, c_m, symmetric, recipe = _fdm_axis_data(K, rng; precond = precond)
    Md = ntuple(d -> Matrix(M[d]), Val(D))
    Ad = ntuple(d -> Matrix(A[d]), Val(D))
    # In a narrower precision, an SPD axis whose boundary rows are tiny against its largest
    # (a mesh fine in the middle, coarse at both ends) also passes for one with a constant
    # kernel: the refusal then names Float64 too.
    _fdm_check_kernel(Ad, c_m, _fdm_data_eps(K), precond)
    symmetric ||
        return _schur_factorize(K.n, boundary, interior, Md, Ad, c_m, dims, recipe;
            precond = precond)
    return _fdm_decompose!(_fdm_symmetric(K.n, boundary, interior, Md, Ad, c_m, dims,
        precond, recipe))
end

# An `_FDMFactorization` holding `M`, `A`, `c_m` and every buffer, its LAPACK workspaces
# sized (no query on an empty interior), `Q` and `Λ` zero until `_fdm_decompose!` fills them.
function _fdm_symmetric(n::Int, boundary::Bool, interior::Vector{Int},
        M::NTuple{D, Matrix{T}}, A::NTuple{D, Matrix{T}}, c_m::T, dims::NTuple{D, Int},
        precond::Bool, recipe::_FDMRecipe{T, D}) where {T, D}
    Q = map(copy, A)
    lapack = ntuple(d -> _SygvdWork(Q[d], prod(dims) > 0), Val(D))
    Λ = zeros(T, dims)
    u = Vector{T}(undef, prod(dims))
    w = similar(u)
    return _FDMFactorization{T, D}(n, boundary, interior, Q, Λ, vec(Λ), u, w,
        _fdm_slabs(u, dims), _fdm_slabs(w, dims), M, A, Ref(c_m), precond, lapack, recipe,
        Ref(true), Ref{Any}(nothing), Ref{Any}(nothing))
end

# Recomputes `f`'s per-axis decompositions from `f.M`, `f.A` and `f.c_m` alone, allocating
# nothing: per axis, `A_d Q_d = M_d Q_d Λ_d` with `Q_d' M_d Q_d = I` (see the derivation in
# `fdm_classify.jl`), then `Λ_total[j] = c_m + Σ_d Λ_d[j_d]`, summed in the order
# `fill(c_m) .+= Λ_d` takes, then the singularity refusal. An empty interior has nothing to
# decompose.
function _fdm_decompose!(f::_FDMFactorization{T, D}) where {T, D}
    isempty(f.Λ) && return f
    for d in 1:D
        g = f.lapack[d]
        copyto!(f.Q[d], f.A[d])
        copyto!(g.B, f.M[d])
        info = _sygvd!(f.Q[d], g, BlasInt(length(g.work)), BlasInt(length(g.iwork)))
        # An invalid argument; `M_d` not definite (`info > n_d`, possible only on a refill:
        # a build checks the mass first), refused as a build refuses it; else no convergence.
        LinearAlgebra.LAPACK.chkargsok(info)
        info > size(f.M[d], 1) && _throw_fdm_stage(2, d; precond = f.precond)
        info > 0 && throw(LinearAlgebra.LAPACKException(info))
    end
    Λ, c_m = f.Λ, f.c_m[]
    @inbounds for j in CartesianIndices(Λ)
        s = c_m
        for d in 1:D
            s += f.lapack[d].w[j[d]]
        end
        Λ[j] = s
    end
    # A zero (to rounding) of `Λ_total` is a zero eigenvalue of the system: dividing by it
    # would return a huge `x` that does not solve it. `Λ_total` sums `D` per-axis
    # eigenvalues, each off by about `eps(T) * maximum(abs, Λ)`, whatever the grid size.
    # Measured on graded 2D meshes, a singular system's smallest entry is below
    # `0.07 eps(T) * maximum(abs, Λ)`, and a nonsingular Float32 one with condition 2e4 sits
    # at 15 eps, so the bound is `D eps`, not more. A cancellation test per entry misses the
    # zero of a pure-Neumann operator, which is one per-axis eigenvalue.
    _fdm_check_global(Λ, T, D; precond = f.precond)
    return f
end

# One mode product `Y = R' *_d X` between the ping-pong buffers, `X` in `u` when `inu`:
# `Y[i, :, k] = X[i, :, k] * R`, a `mul!` per `pre x n_d` slab (one `mul!` on the
# `n_d x post` matricisation when `pre == 1`). Returns where the result now lives.
function _fdm_mode!(f, inu::Bool, d::Int, R::AbstractMatrix)
    X, Y = inu ? (f.u3[d], f.w3[d]) : (f.w3[d], f.u3[d])
    if size(X, 1) == 1
        mul!(view(Y, 1, :, :), transpose(R), view(X, 1, :, :))
    else
        for k in axes(X, 3)
            mul!(view(Y, :, :, k), view(X, :, :, k), R)
        end
    end
    return !inu
end

# `x = K \ F` on full-length host vectors: gather the solved unknowns, apply every `Q_d'`,
# divide by `Λ_total`, apply every `Q_d`, scatter back (zero on the boundary, or with `keep`
# `F`'s own boundary values, the identity rows `fdm_preconditioner` applies there). `2D`
# mode products, an even number, so the result always ends in `u`. `x` may alias `F`, as the
# gather reads `F` before `x` is written.
LinearAlgebra.ldiv!(x::AbstractVector, f::_FDMFactorization, F::AbstractVector) = _fdm_ldiv!(x, f, F, false)

# --- 3. Generalised Schur factorisation --------------------------------------------- #
#
# Derivation. When the classification (`fdm_classify.jl`) finds the masses `M_d` and
# operators `A_d` but some `A_d` is not symmetric (advection), each axis takes the complex
# generalised Schur form `schur(complex(A_d), complex(M_d))`: unitary `Q_d`, `Z_d` with
#
#     Q_d' A_d Z_d = S_d,     Q_d' M_d Z_d = T_d     (S_d, T_d upper triangular)
#
# and, with `Q = Q_D ⊗ ... ⊗ Q_1` and `Z` likewise, the mixed-product rule gives
#
#     Q' K Z = Σ_d T_D ⊗ ... ⊗ S_d ⊗ ... ⊗ T_1 + c_m (T_D ⊗ ... ⊗ T_1),
#
# upper triangular in lexicographic order. Solve `(Q' K Z) y = Q' F`, then `x = Z y`.
# The complex form is triangular where the real QZ form is only quasi-triangular (2x2
# blocks for complex pairs), and every transform is unitary, so none of the eigenvector
# ill-conditioning of a non-symmetric eigendecomposition enters.
#
# The triangular solve is Bartels-Stewart back substitution along the last axis. The
# level-`k` operator is `α Σ_{d≤k} T_k ⊗ ... ⊗ S_d ⊗ ... ⊗ T_1 + β P_k`, with
# `P_k = T_k ⊗ ... ⊗ T_1` (`α = 1`, `β = c_m` at level `D`). Splitting off axis `k`,
#
#     Op_k = T_k ⊗ L + α S_k ⊗ P_{k-1},     L = α Σ_{d<k} (...) + β P_{k-1},
#
# so slab `i` (unknowns with axis-`k` index `i`, contiguous in column-major order) solves
# `(T_k[i,i] L + α S_k[i,i] P_{k-1}) y_i = r_i`: a level-`k-1` operator with
# `α' = α T_k[i,i]`, `β' = β T_k[i,i] + α S_k[i,i]`, by recursion down to a division at level
# 0. Slabs go `i = n_k` down to `1`; each solved one updates the earlier ones,
# `r_j -= T_k[j,i] L y_i + α S_k[j,i] P_{k-1} y_i`, where `P_{k-1} y_i` is a product with
# triangular factors and `L y_i = (r_i - α S_k[i,i] P_{k-1} y_i) / T_k[i,i]` (`T_k[i,i] ≠ 0`
# because `M_k` is definite) reuses the slab's right-hand side. That is O(N Σ_d n_d) per
# level, after O(n_d³) setup. The diagonal entry at `j` is `Π_d T_d[j_d, j_d]` times
# `c_m + Σ_d S_d[j_d, j_d] / T_d[j_d, j_d]` (the `Λ_total` analogue), and the latter
# zero to rounding is refused as singular, as above. `F` and `K` are real, so `x` is the
# real part of `Z y`.

# The LAPACK workspace of one axis's complex generalised Schur form (`xgges3`), sized by a
# query at build so that `_fdm_decompose!` allocates nothing: `vsl`, `vsr` receive `Q_d`,
# `Z_d`; `sdim` and `info` are LAPACK's one-element outputs.
struct _Gges3Work{R}
    alpha::Vector{Complex{R}}
    beta::Vector{Complex{R}}
    vsl::Matrix{Complex{R}}
    vsr::Matrix{Complex{R}}
    work::Vector{Complex{R}}
    rwork::Vector{R}
    sdim::Vector{BlasInt}
    info::Vector{BlasInt}
end

# The factorisation the Schur route applies, the `_FDMFactorization` contract (`n`,
# `boundary`, `interior`, `u`/`w` and their slab views `u3`/`w3`, all complex here). `Qc[d]`
# is `conj(Q_d)` and `Zt[d]` is `transpose(Z_d)`, the right factors of the mode products
# applying `Q_d'` and `Z_d`. `stride[k]` is `n_1 ... n_{k-1}` (`stride[D + 1]` the total),
# the length of a level-`k` slab; `r[k]`, `p[k]` are that level's buffers for a slab's
# right-hand side (then `L y_i`) and `P_{k-1} y_i`. `M[d]`, `A[d]`: axis `d`'s dense
# restricted mass and operator. `_fdm_decompose!` recomputes every factor from them alone
# and `c_m`, through the LAPACK workspaces `lapack`; `Λ` serves only the singularity
# refusal. `fdm_factorize!` refills `M`, `A` and `c_m` by replaying `recipe`; `valid`,
# `form` and `op` as in `_FDMFactorization`, mutable for the same reason.
mutable struct _SchurFactorization{T, D}
    n::Int
    boundary::Bool
    interior::Vector{Int}
    Qc::NTuple{D, Matrix{Complex{T}}}
    Zt::NTuple{D, Matrix{Complex{T}}}
    S::NTuple{D, Matrix{Complex{T}}}
    Tr::NTuple{D, Matrix{Complex{T}}}
    c_m::Base.RefValue{Complex{T}}
    dims::NTuple{D, Int}
    stride::Vector{Int}
    r::Vector{Vector{Complex{T}}}
    p::Vector{Vector{Complex{T}}}
    u::Vector{Complex{T}}
    w::Vector{Complex{T}}
    u3::NTuple{D, Array{Complex{T}, 3}}
    w3::NTuple{D, Array{Complex{T}, 3}}
    M::NTuple{D, Matrix{T}}
    A::NTuple{D, Matrix{T}}
    Λ::Array{Complex{T}, D}
    precond::Bool
    lapack::NTuple{D, _Gges3Work{T}}
    recipe::_FDMRecipe{T, D}
    valid::Base.RefValue{Bool}
    form::Base.RefValue{Any}
    op::Base.RefValue{Any}
end

# Whether the adjoint of a solve with `f` is the same solve: true on the symmetric route, false
# on the generalised Schur one. Bramble's Enzyme rule for `fdm_solve` asks (`src/solvers/fdm.jl`).
Bramble._fdm_adjoint_symmetric(::_FDMFactorization) = true
Bramble._fdm_adjoint_symmetric(::_SchurFactorization) = false

# The complex QZ comes from OpenBLAS directly, never through libblastrampoline's forwarding:
# loading AppleAccelerate forwards LAPACK to Accelerate, whose `zgges3` fails to converge on
# strongly non-normal advection pencils (LAPACKException 63) and whose `dgges3` can crash
# (gpena/Bramble.jl#443). No upstream issue, as Accelerate is Apple's closed library.
# OpenBLAS stays loaded after the forward is replaced, so its `zgges3`/`cgges3` are found in it by
# name, in `__init__` (a pointer cached at precompile time would be invalid).
# `(C_NULL, C_NULL)` means no OpenBLAS: the active LAPACK's `xgges3` is called instead,
# through libblastrampoline.
const _OPENBLAS_GGES3 = Ref((C_NULL, C_NULL))

function __init__()
    _OPENBLAS_GGES3[] = _openblas_gges3()
    return nothing
end

# `(zgges3, cgges3)` from the OpenBLAS libblastrampoline loaded at start-up, else from the
# OpenBLAS_jll LinearAlgebra loads it with (an Accelerate forward may drop it from the list).
function _openblas_gges3()
    interface = BlasInt === Int64 ? :ilp64 : :lp64
    openblas(lib) = occursin("openblas", lowercase(basename(lib.libname))) &&
                    lib.interface === interface
    libs = [(lib.libname, lib.suffix)
            for lib in filter(openblas, LinearAlgebra.BLAS.get_config().loaded_libs)]
    jll = isdefined(LinearAlgebra, :OpenBLAS_jll) ?
          getfield(LinearAlgebra, :OpenBLAS_jll) : nothing
    jll !== nothing && isdefined(jll, :libopenblas_path) &&
        push!(libs, (jll.libopenblas_path, interface === :ilp64 ? "64_" : ""))
    for (path, suffix) in libs
        h = Libc.Libdl.dlopen(path; throw_error = false)
        h === nothing && continue
        z = Libc.Libdl.dlsym(h, "zgges3_" * suffix; throw_error = false)
        c = Libc.Libdl.dlsym(h, "cgges3_" * suffix; throw_error = false)
        z !== nothing && c !== nothing && return (z, c)
    end
    return (C_NULL, C_NULL)
end

# The `xgges3` to call and whether it is OpenBLAS's: the handle `__init__` found, else the
# active LAPACK's through libblastrampoline.
for (gges3, R) in ((:zgges3_, :Float64), (:cgges3_, :Float32))
    @eval function _gges3_ptr(::Type{$R})
        fptr = _OPENBLAS_GGES3[][$(R === :Float64 ? 1 : 2)]
        fptr == C_NULL || return fptr, true
        return cglobal((@blasfunc($gges3), libblastrampoline)), false
    end
end

# `(A, B) = (Q S Z', Q T Z')` in place: `A` becomes `S`, `B` becomes `T`, `g.vsl` `Q` and
# `g.vsr` `Z`. The call `LinearAlgebra.LAPACK.gges3!` makes (so the factors are the ones
# `schur` returns under the same LAPACK), with `g`'s stored buffers. Returns LAPACK's `info`.
function _gges3!(fptr::Ptr{Cvoid}, A::Matrix{Complex{R}}, B::Matrix{Complex{R}},
        g::_Gges3Work{R}, lwork::BlasInt) where {R <: Union{Float64, Float32}}
    n = size(A, 1)
    ld = max(1, n)
    ccall(fptr, Cvoid,
        (Ref{UInt8}, Ref{UInt8}, Ref{UInt8}, Ptr{Cvoid},
            Ref{BlasInt}, Ptr{Complex{R}}, Ref{BlasInt}, Ptr{Complex{R}},
            Ref{BlasInt}, Ptr{BlasInt}, Ptr{Complex{R}}, Ptr{Complex{R}},
            Ptr{Complex{R}}, Ref{BlasInt}, Ptr{Complex{R}}, Ref{BlasInt},
            Ptr{Complex{R}}, Ref{BlasInt}, Ptr{R}, Ptr{Cvoid},
            Ptr{BlasInt}, Clong, Clong, Clong),
        'V', 'V', 'N', C_NULL,
        n, A, ld, B,
        ld, g.sdim, g.alpha, g.beta,
        g.vsl, ld, g.vsr, ld,
        g.work, lwork, g.rwork, C_NULL,
        g.info, 1, 1, 1)
    return g.info[1]
end

# OpenBLAS's failure is LAPACK's own exception. Any other LAPACK's failure to converge is a
# property of that LAPACK, named as such, not a raw LAPACKException.
function _gges3_check(info::BlasInt, openblas::Bool)
    (openblas || info <= 0) && return LinearAlgebra.LAPACK.chklapackerror(info)
    return _throw_gges3_failed(info)
end

@noinline function _throw_gges3_failed(info)
    # The libraries by name: `string(get_config())` can print only `LBTConfig(...)`.
    libs = join((lib.libname for lib in LinearAlgebra.BLAS.get_config().loaded_libs), ", ")
    throw(ArgumentError("fdm_solve: the generalised Schur factorisation (`xgges3`, info " *
                        "$info) failed in the active LAPACK, loaded from $libs, and no " *
                        "OpenBLAS was found to call instead"))
end

# The workspace for an `n x n` axis, `A`, `B` its (unread) inputs.
function _Gges3Work(A::Matrix{Complex{R}}, B::Matrix{Complex{R}}) where {R}
    n = size(A, 1)
    ld = max(1, n)
    g = _Gges3Work{R}(Vector{Complex{R}}(undef, n), Vector{Complex{R}}(undef, n),
        Matrix{Complex{R}}(undef, ld, n), Matrix{Complex{R}}(undef, ld, n),
        Vector{Complex{R}}(undef, 1), Vector{R}(undef, 8n), zeros(BlasInt, 1),
        zeros(BlasInt, 1))
    n == 0 && return g
    # `lwork = -1` returns the optimal size in `work[1]`.
    fptr, openblas = _gges3_ptr(R)
    _gges3_check(_gges3!(fptr, A, B, g, BlasInt(-1)), openblas)
    resize!(g.work, BlasInt(real(g.work[1])))
    return g
end

function _schur_factorize(n::Int, boundary::Bool, interior::Vector{Int},
        M::NTuple{D, Matrix{T}}, A::NTuple{D, Matrix{T}}, c_m::T, dims::NTuple{D, Int},
        recipe::_FDMRecipe{T, D}; precond::Bool = false) where {T, D}
    C = Complex{T}
    S = ntuple(d -> Matrix{C}(undef, dims[d], dims[d]), Val(D))
    Tr = map(similar, S)
    lapack = ntuple(d -> _Gges3Work(S[d], Tr[d]), Val(D))
    stride = [prod(dims[1:(k - 1)]; init = 1) for k in 1:(D + 1)]
    u = Vector{C}(undef, prod(dims))
    w = similar(u)
    f = _SchurFactorization{T, D}(n, boundary, interior, map(similar, S),
        map(similar, S), S, Tr, Ref(C(c_m)), dims, stride,
        [Vector{C}(undef, stride[k]) for k in 1:D], [Vector{C}(undef, stride[k]) for k in 1:D],
        u, w, _fdm_slabs(u, dims), _fdm_slabs(w, dims), M, A, Array{C}(undef, dims), precond,
        lapack, recipe, Ref(true), Ref{Any}(nothing), Ref{Any}(nothing))
    return _fdm_decompose!(f)
end

# Recomputes `f`'s per-axis generalised Schur forms from `f.M` and `f.A` alone, allocating
# nothing (see the derivation), then the `Λ_total` analogue
# `c_m + Σ_d S_d[j_d, j_d] / T_d[j_d, j_d]`, summed in the order `fill(c_m) .+= ...` takes:
# zero to rounding is a singular system, the same test (and tolerance) as on the symmetric
# route. An empty interior has nothing to decompose.
function _fdm_decompose!(f::_SchurFactorization{T, D}) where {T, D}
    isempty(f.Λ) && return f
    fptr, openblas = _gges3_ptr(T)
    for d in 1:D
        g, S, Tr = f.lapack[d], f.S[d], f.Tr[d]
        copyto!(S, f.A[d])
        copyto!(Tr, f.M[d])
        _gges3_check(_gges3!(fptr, S, Tr, g, BlasInt(length(g.work))), openblas)
        Qc, Zt, n = f.Qc[d], f.Zt[d], f.dims[d]
        @inbounds for j in 1:n, i in 1:n

            Qc[i, j] = conj(g.vsl[i, j])
            Zt[j, i] = g.vsr[i, j]
        end
    end
    Λ = f.Λ
    @inbounds for j in CartesianIndices(Λ)
        s = f.c_m[]
        for d in 1:D
            s += f.S[d][j[d], j[d]] / f.Tr[d][j[d], j[d]]
        end
        Λ[j] = s
    end
    _fdm_check_global(Λ, T, D; precond = f.precond)
    return f
end

# `p = (T_k ⊗ ... ⊗ T_1) p` in place, `p` the first `stride[k + 1]` entries read as an
# `n_1 x ... x n_k` array. Along each fibre of axis `d`, `p_i = Σ_{j≥i} T_d[i,j] p_j` in
# ascending `i` reads only entries not yet overwritten.
function _schur_triangular!(p::Vector, f::_SchurFactorization, k::Int)
    @inbounds for d in 1:k
        Td = f.Tr[d]
        pre, nd = f.stride[d], f.dims[d]
        for b in 0:(f.stride[k + 1] ÷ (pre * nd) - 1), i in 1:nd, a in 1:pre
            base = a + pre * nd * b
            s = zero(eltype(p))
            for j in i:nd
                s += Td[i, j] * p[base + pre * (j - 1)]
            end
            p[base + pre * (i - 1)] = s
        end
    end
    return p
end

# Solves the level-`k` system `α Σ_{d≤k} (...) + β P_k` (derivation in `fdm_classify.jl`) in place on
# `y[off + 1 : off + stride[k + 1]]`.
function _schur_solve!(y::Vector, f::_SchurFactorization, k::Int, off::Int, α, β)
    if k == 0
        @inbounds y[off + 1] /= β
        return y
    end
    S, Tk = f.S[k], f.Tr[k]
    m = f.stride[k]
    r, p = f.r[k], f.p[k]
    @inbounds for i in f.dims[k]:-1:1
        o = off + (i - 1) * m
        i > 1 && copyto!(r, 1, y, o + 1, m)
        _schur_solve!(y, f, k - 1, o, α * Tk[i, i], β * Tk[i, i] + α * S[i, i])
        i == 1 && break
        copyto!(p, 1, y, o + 1, m)
        _schur_triangular!(p, f, k - 1)
        a, t = α * S[i, i], inv(Tk[i, i])
        for l in 1:m
            r[l] = (r[l] - a * p[l]) * t  # now `L y_i`
        end
        for j in 1:(i - 1)
            tj, sj, oj = Tk[j, i], α * S[j, i], off + (j - 1) * m
            for l in 1:m
                y[oj + l] -= tj * r[l] + sj * p[l]
            end
        end
    end
    return y
end
