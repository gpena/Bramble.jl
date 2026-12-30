# A semidiscrete problem of `semidiscretize(build, l)` at a time of another element type than
# the one it was built for, a `Dual` as in the time gradient of a Rosenbrock method: the
# operator comes from the cache, already built. The residual once allocated 1888 B there under
# the team, most of it a source vector per call (#1651). The other two cases are `jacobian!`
# into a dense `J` and into a sparse one of a wider pattern, which once allocated 9248 B.

struct CachedLaw{T}
    t::T
end
(c::CachedLaw)(x) = (1 + x[1]) * (2 + c.t) + x[2]

struct CachedOperator{S} <: Function
    W::S
end
function (b::CachedOperator)(t)
    c = element(b.W, typeof(t))
    a = form(b.W, b.W, (U, V) -> inner₊(c * ∇ₕ(U), ∇ₕ(V)))
    refill!(t) = (Rₕ!(c, CachedLaw(t)); nothing)
    return a, refill!
end

cached_state(W) = [0.3 + 0.7 * sin(0.37 * i) for i in 1:ndofs(W)]

function cached_problem(policy)
    W = space(policy, 2)
    sd = semidiscretize(CachedOperator(W), form(W, Source(W)); dirichlet = :boundary)
    return sd, cached_state(W), ForwardDiff.Dual(0.3, 1.0)
end

cached_residual(sd, du, u, t) = sd(du, u, nothing, t)
cached_jacobian(J, sd, u, t) = jacobian!(J, sd, u, nothing, t)

team_case("residual at a Dual time 2D", 2) do policy
    sd, u, t = cached_problem(policy)
    (cached_residual, sd, zeros(typeof(t), length(u)), u, t)
end

team_case("jacobian! at a Dual time 2D", 2) do policy
    sd, u, t = cached_problem(policy)
    A = Bramble.operator_matrix(sd)
    # `A`'s pattern, stored zeros included, which `typeof(t).(A)` would drop.
    J = similar(A, typeof(t))
    (cached_jacobian, J, sd, u, t)
end

function cached_fixed_problem(policy)
    W = space(policy, 2)
    sd = semidiscretize(form(W, W, mass_stiffness), form(W, Source(W)); dirichlet = :boundary)
    return sd, cached_state(W)
end

team_case("jacobian! into a dense matrix 2D", 2) do policy
    sd, u = cached_fixed_problem(policy)
    (cached_jacobian, zeros(length(u), length(u)), sd, u, 0.3)
end

team_case("jacobian! into a wider pattern 2D", 2) do policy
    sd, u = cached_fixed_problem(policy)
    B = abs.(Bramble.operator_matrix(sd))
    (cached_jacobian, B * B, sd, u, 0.3)
end
