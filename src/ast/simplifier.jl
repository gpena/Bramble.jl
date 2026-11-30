# simplifier.jl

#=
Algebraic simplification of a resolved AST, run once after `resolve_ast` and before a
`BilinearForm`/`LinearForm` stores it (gpena/Bramble.jl#159).

Each rule below either measured faster or is needed for a form to assemble. The audit of
gpena/Bramble.jl#771 gives the forms, meshes, machine and spread in
`docs/notes/internals/simplify_rules.md`. Most of this rewrites only three node types,
`OperatorAdd`, `OperatorScale` and `GridFunctionScale`, exactly what `ast.jl`'s `+`, `*`
and `/` overloads build. That matters because the router splits work on `OperatorAdd` alone
(`_visit_operator_add*` in `stencil_eval.jl`); every other node is one routed term, one mesh
sweep, however large the subtree underneath it. The rules kept for speed, each with its gain
over the same form without it:

  - Zeros (rule 3): `0 * A` collapses to a zero term with a one-point sparsity pattern
    instead of `A`'s full stencil, and `A + 0` / `0 + A` drops the zero term from the tree
    entirely. Steady-state 2D `assemble!` 456 µs against 530 µs, 14% faster. Only for an
    `Integer` coefficient -- `0.0 * A` keeps its term. See `_wrap_scale` below for why
    (gpena/Bramble.jl#240): that collapse reads the coefficient's *value*, so allowing it on
    a `Float64` would make `form`'s return type depend on a number the compiler need not
    know.
  - Nested scales (rule 4): `c1 * (c2 * A)` folds to `(c1 * c2) * A` when both coefficients
    are static numbers. First 2D `form` and `assemble` 873 ms against 945 ms, steady-state
    3D 407 µs against 422 µs. Not across a `Ref`, whose value can change after the form is
    built, nor a `Rational` (`_folds`): `op / 2` builds `1 // 2`, and checked `Rational`
    products overflow where the floats they stand for do not (gpena/Bramble.jl#633).
  - Same mesh (`same_mesh`, not in this pass): `πₕ(u)` read on the mesh it interpolates
    from is the identity, on a plain mesh only (a ghost mesh's layer is read through the
    clamped physical nodes, `_same_mesh_rule`). Which two meshes meet is known only once
    a block binds its leaves, so this pass keeps `πₕ(u)` in the stored tree and the
    stencil decides (`_same_mesh_stencil`, operators/interpolation.jl): the point's own
    column, weight one, no `locate_cell`, and a pattern without the other corners'
    explicit zeros.
    Steady-state 2D `assemble!` 56-71 µs against 260-328 µs, 4.6x faster, and 3D
    200-236 µs against 410-511 µs, 2.1x (one thread, 61x57 and 17x15x16 points; the notes
    time the dropped-node prototype the `Union` ruled out). It is for `πₕ` written where
    two meshes may coincide (a form over the leaves of a composite space, some on one
    mesh, or two spaces sharing one); interpolating a space onto itself is not a form
    anyone writes for its own sake.

A sum is otherwise kept as written: `c * A + c * B`, `c1 * A + c2 * A` and two inner
products sharing an argument each stay two routed terms. Rules merging them (1, 2 and 7)
were measured and removed; of the candidate rules, four were measured and dropped and two
were not built (`simplify_rules.md`).

Four more rules are needed for correctness and carry no timing (rules 5, 6, 8 and 9). The
first three reach one layer deeper, into `BilinearProduct`/`LinearProduct` (the nodes
`innerₕ`/`inner₊`/... build):

  - Scalar lift (rule 5): `⟨c * u, v⟩` / `⟨u, c * v⟩` lifts the scalar out to
    `c * ⟨u, v⟩`, exposing it to the nested-scale fold above and to `symmetry.jl`'s
    structural shape check, which only recognises `⟨L(u), L(v)⟩` when nothing else sits
    between the product and its arguments.
  - Component distribution (rule 6): `⟨u, v(i) + v(j)⟩` (or the mirror on the trial side)
    distributes to `⟨u, v(i)⟩ + ⟨u, v(j)⟩` -- but *only* when `i ≠ j` (or one side names a
    component the other does not): that shape has no valid single-term routing
    (`test_component_or_nothing`/`trial_component_or_nothing`, `block_extract.jl`, throw on
    it), so distributing is the only way to assemble it at all. A same-component sum, the
    ordinary `innerₕ(uₕ, v + 2 * D₋ₓ(v))` case, is left as the single term it already is.
  - Dirac split (rule 8): `⟨a + δ, v⟩ -> ⟨a, v⟩ + ⟨δ, v⟩` when the sum holds a Dirac
    source, so each term gets its own weight, none for the Dirac one (`_split_dirac_sum`).
  - Wrapper distribution (rule 9): a difference, average, jump, shift or restriction over a
    component-mixing sum distributes over it, `D₋ₓ(v(1) + v(2)) -> D₋ₓ(v(1)) + D₋ₓ(v(2))`,
    so that sum assembles whatever wraps it (gpena/Bramble.jl#759).

A `ShiftNode` is simplified inside but kept as built: `Shift₀(u)` stays, and nested shifts
are not merged, since the amount is a runtime field (gpena/Bramble.jl#530).

What is not attempted otherwise: this stops at `BilinearProduct`/`LinearProduct`/
`ShiftNode` and does not descend into differences, averages, jumps, restrictions or
interpolation -- a scalar or shift buried one layer further in (`D₋ₓ(2 * u)`, say) is not
reached.

Bit-exact with the unsimplified AST for finite coefficients: every rule is an algebraic
identity over the scalars, grid functions and components involved. The one exception is the
`Integer` zero collapse, which drops a term whose coefficients hold `NaN` or `Inf`, where
`0 * NaN` would have given `NaN`.
=#

# --- Zero/identity recognition ------------------------------------------------------ #

# The zero operator of a subtree's dimension. A `ZeroOperator` carries no space, only `D`,
# so the one synthesised here is `===` to `ZeroOperator(Wₕ)` for any `Wₕ` of dimension `D`.
@inline _zero_of(::LazyOp{D}) where {D} = ZeroOperator{D}()

# `(scalar, inner)` for a node the lifting rule can read a coefficient from. A bare
# (non-`OperatorScale`) node is `1 * itself`. The scalar is returned exactly as stored -- a
# `Base.RefValue` is never dereferenced, since its value can change after the form is built
# (`β[] = 3.0`, gpena/Bramble.jl#159's own worked example).
@inline _scale_parts(op::OperatorScale) = (op.scalar, op.inner_op)
@inline _scale_parts(op::LazyOp) = (1, op)

# `c * A` for a freshly computed coefficient, collapsing `0 * A` and `1 * A`. Only for an
# `Integer` `c` (gpena/Bramble.jl#240): the collapse reads the value, so it is type-stable
# only when `c` is a compile-time constant. A runtime `Float64` would make `form` a `Union`
# (and Enzyme rejects that). A runtime `Int` does the same, deliberately: pass `float(n)` or
# a `Ref`. `test/form/simplifier.jl` pins that `Union`.
@inline function _wrap_scale(c::Integer, A::LazyOp)
    iszero(c) && return _zero_of(A)
    isone(c) && return A
    return OperatorScale(c, A)
end
# Any other coefficient wraps unconditionally: a non-`Integer` `Number`, the sign `_MinusOne`
# (ast.jl, neither zero nor one by its type) and a `RefValue` (never statically zero or one).
# The `Union` keeps a `MethodError` for any other scalar (a `Symbol`, a function, `nothing`).
@inline function _wrap_scale(c::Union{Number, _MinusOne, Base.RefValue}, A::LazyOp)
    return OperatorScale(c, A)
end

# Whether a coefficient may be multiplied into another at simplify time, decided by its
# type. A `RefValue` may not: its value can change after the form is built. Nor may a
# `Rational` (`op / 2` is `1 // 2`, gpena/Bramble.jl#633): its arithmetic is checked, so
# `(1 // 2^40) * (1 // 2^40)` overflows and `1 // 0 - 1 // 0` throws, where the floats it
# stands for give `2.0^-80` and `NaN`. Left apart, each converts to the space's element type
# on its own when assembled.
@inline _folds(c) = c isa Number && !(c isa Rational)
@inline _folds(::_MinusOne) = true

# The product of two folding coefficients. Two `Integer`s use checked arithmetic, so
# `2^32 * (2^32 * u)` throws `OverflowError` instead of wrapping to `0 * u` and vanishing
# (gpena/Bramble.jl#704), as an overflowing `Rational` scale throws. Same type as `*`.
@inline _fold_mul(a, b) = a * b
@inline _fold_mul(a::Integer, b::Integer) = Base.Checked.checked_mul(a, b)
# The sign `_MinusOne` (ast.jl) folds as the `Int` `-1` it stands for, against each scalar
# type as `-1` would; two give the literal `1`, so `-(-u)` collapses to `u` from the types
# alone.
@inline _fold_mul(::_MinusOne, ::_MinusOne) = 1
@inline _fold_mul(::_MinusOne, b) = _fold_mul(-1, b)
@inline _fold_mul(a, ::_MinusOne) = _fold_mul(a, -1)

# Whether two coefficients may be folded into one, decided by their types. A sign, or any
# `Signed`, never folds with an `Unsigned`, since `-1 * UInt(2)` promotes to `UInt` and
# throws `InexactError` (and `checked_mul` would too). The parts of a `Complex` count, as
# `-1 * Complex{UInt}(0, 2)` multiplies part by part in `UInt` and wraps silently. Nor do
# two integer `Complex`es fold when one has `Unsigned` parts, because their product
# subtracts and `im * Complex{UInt}(0, 2)` wraps too. A `Bool` part is neither. Left nested,
# each converts to the space's element type on its own when assembled. Decided by dispatch
# on the types, so it compiles to a constant: as `isa` tests on the values, the `Union`s
# were built at run time and `form` allocated 512 B more for one grid-function coefficient.
@inline _folds(a, b) = _folds(a) && _folds(b) && !_sign_clash(a, b)
@inline _unsigned_parts(::Type) = false
@inline _unsigned_parts(::Type{<:Union{Unsigned, Complex{<:Unsigned}}}) = true
@inline _signed_parts(::Type) = false
@inline _signed_parts(::Type{<:Union{Signed, _MinusOne, Complex{<:Signed}}}) = true
@inline _integer_complex(::Type) = false
@inline _integer_complex(::Type{<:Complex{<:Integer}}) = true
@inline _sign_clash(a, b) = _sign_clash_types(typeof(a), typeof(b))
@inline function _sign_clash_types(A::Type, B::Type)
    _unsigned_parts(A) && _signed_parts(B) && return true
    _signed_parts(A) && _unsigned_parts(B) && return true
    return _integer_complex(A) && _integer_complex(B) &&
           (_unsigned_parts(A) || _unsigned_parts(B))
end

# Two coefficients just lifted out of the two arguments of one inner product, wrapped around
# the product they were lifted from.
@inline function _lift_scalars(cl, cr, inner::LazyOp)
    _folds(cl, cr) && return _wrap_scale(_fold_mul(cl, cr), inner)
    return _wrap_scale(cl, _wrap_scale(cr, inner))
end

# --- Component-routing safety -------------------------------------------------------- #

# `_mixes_components` is a *classifying* query -- it must answer for the exact shape it is
# asked to tell apart, a component-mixing `OperatorAdd`, not refuse to look at it
# (gpena/Bramble.jl#235). `trial_component_or_nothing`/`test_component_or_nothing`
# (block_extract.jl) cannot be reused directly for that: they throw
# (`_throw_mixed_components`) the moment *either side itself* already mixes components,
# which a three-or-more-term sum's left-associated `+` makes true of an inner node on every
# recursive call past the first two terms -- `2.0 * (A + B + C)` parses as `2.0 * ((A + B)
# + C)`, and asking whether `(A + B)` and `C` route as one term meant first asking what
# component `(A + B)` itself names, which is exactly the question that node has no single
# answer to and is not what is being asked here.
#
# `_component_class` is the non-throwing mirror those two need: a third value, `Mixed()`,
# stands for "this subtree already names more than one component" instead of throwing.
# `_mixes_components` asks whether the two sides *combine* to `Mixed()`, so a side that
# already mixes makes the pair mix, even beside another mixing side: `Mixed()` is a singleton,
# so two of them are `===`, and comparing the classes alone let `(v(1) + v(2)) + (v(2) +
# v(1))` through undistributed (mixed *anything* is never routable as one term). This mirrors
# `trial_component_or_nothing`/`test_component_or_nothing`'s own recursion field for field,
# not just the top-level shape, so it agrees with them everywhere they do answer.
struct _MixedComponents end

# The class of a subtree naming the one component `C`. A singleton, like the other classes
# (`nothing`, `_MixedComponents`), so two classes are equal exactly
# when their types are, and `_component_combine` joins them by dispatch: every gate folds
# from the types of the tree alone, with no constant propagation of a component index
# (gpena/Bramble.jl#1229).
struct _ComponentClass{C} end

const _ClassValue = Union{Nothing, _MixedComponents, _ComponentClass}

@inline _component_combine(l, r) = _MixedComponents()
@inline _component_combine(l::T, ::T) where {T <: _ClassValue} = l

# The component a class names, or the class itself when it names no single one.
@inline _class_index(::_ComponentClass{C}) where {C} = C
@inline _class_index(k) = k

# One method set over the side (`TestSide`/`TrialSide`, operators/interpolation.jl), mirroring
# `_component_or_nothing`'s recursion; the two names below forward to it.
@inline function _component_class(::TestSide, ::IndexedTestFunction{D, C}) where {D, C}
    return _ComponentClass{C}()
end
@inline function _component_class(::TrialSide, ::IndexedTrialFunction{D, C}) where {D, C}
    return _ComponentClass{C}()
end
@inline _component_class(side, op::UnaryWrapper) = _component_class(side, op.inner_op)
@inline function _component_class(
        side::TestSide, op::Union{LinearProduct, BilinearProduct})
    return _component_class(side, op.right_op)
end
@inline function _component_class(side::TrialSide, op::BilinearProduct)
    return _component_class(side, op.left_op)
end
@inline function _component_class(side, op::OperatorAdd)
    return _component_combine(
        _component_class(side, op.left_op), _component_class(side, op.right_op)
    )
end
@inline _component_class(::Any, ::Any) = nothing

@inline _test_component_class(op) = _component_class(TestSide(), op)
@inline _trial_component_class(op) = _component_class(TrialSide(), op)

# Whether the router could route `a` and `b` as one opaque term. So a rewrite may hide
# `OperatorAdd(a, b)` inside a scale or a grid-function scaling only when this answers
# `false`; when it answers `true`, distributing over `a`/`b` is the only routing-safe
# shape -- and, since it never throws, that distribution itself is what eventually turns
# every mixing subtree into single-component leaves, the distribution `simplify_ast` already
# performs (`OperatorScale`, `GridFunctionScale`, `BilinearProduct`) reaching a fixed point
# where `_component_class` on every remaining node is one component or `nothing`, never
# `Mixed()` -- at which point `block_of`'s own throwing query is the one that runs, and only
# ever on a term that genuinely cannot route (one side named, the other not).
#
# The answer is a type. Each leaf carries its component as a type parameter, so every gate
# below (`OperatorScale`, `GridFunctionScale`, `BilinearProduct`, `LinearProduct`,
# `_LinearWrapper`) folds in any function compiled on its own, Enzyme's callees included
# (gpena/Bramble.jl#1229). Until then it compared two `Int` fields. Only constant
# propagation folded that, and Enzyme met a `Union` of trees. A runtime index (`v(i)`, `i`
# an argument) pays: its leaf's type is unknown and `form` cannot infer it (#529 kept the
# value for that case).
@inline function _mixes_components(a::LazyOp, b::LazyOp)
    trial = _component_combine(_trial_component_class(a), _trial_component_class(b))
    test = _component_combine(_test_component_class(a), _test_component_class(b))
    return trial isa _MixedComponents || test isa _MixedComponents
end

# --- The pass ------------------------------------------------------------------------ #

"""
    simplify_ast(op) -> LazyOp

Rewrite a resolved AST into a form that routes to fewer, cheaper mesh sweeps, and exposes a
few patterns the router could not assemble at all, without changing what it computes. See
the module comment at the top of this file for the rules.

Every node type not named there is a leaf as far as this pass is concerned and is returned
unchanged; `form(Wₕ, Vₕ, f)`/`form(Wₕ, f)` call this immediately after `resolve_ast`.
"""
@inline simplify_ast(op::LazyOp) = op

simplify_ast(op::OperatorScale) = _scale_simplified(op, simplify_ast(op.inner_op))

# `simplify_ast(op)` once `op.inner_op` is simplified to `inner`. Split out so a scale over a
@inline function _scale_simplified(op::OperatorScale, inner::LazyOp)
    inner isa ZeroOperator && return inner  # `c * 0 == 0`, whatever `c` is.

    if inner isa OperatorAdd && _mixes_components(inner.left_op, inner.right_op)
        # `c * (A + B)` cannot route as one term when `A`/`B` name different components:
        # distributing is the only routing-safe shape, so it takes priority over keeping
        # the scaled sum as one term. Each piece is simplified again when that can change
        # it (`_resimplify_moves`); otherwise one generated body distributes the scale.
        _resimplify_moves(typeof(inner)) && return simplify_ast(
            OperatorAdd(
            _wrap_scale(op.scalar, inner.left_op),
            _wrap_scale(op.scalar, inner.right_op)
        ),
        )
        return _scale_over_sum(op.scalar, inner)
    end
    return _scale_piece(op.scalar, inner, op)
end

function simplify_ast(op::GridFunctionScale)
    inner = simplify_ast(op.inner_op)
    inner isa ZeroOperator && return inner

    if inner isa OperatorAdd && _mixes_components(inner.left_op, inner.right_op)
        # Same reasoning as `OperatorScale` above: a grid-function coefficient distributes
        # over a component-mixing sum rather than hiding it from the router, in one generated
        # body unless simplifying the pieces again could change them.
        _resimplify_moves(typeof(inner)) ||
            return _grid_scale_over_sum(op.grid_function, inner)
        return simplify_ast(
            OperatorAdd(
            GridFunctionScale(op.grid_function, inner.left_op),
            GridFunctionScale(op.grid_function, inner.right_op)
        ),
        )
    end

    # Nested scalings `u_h * (v_h * A)` are left as two `GridFunctionScale`s, each reading
    # its own array at evaluation time, so in-place changes to either coefficient reach the
    # next `assemble!` (gpena/Bramble.jl#365). Fusing them into one `u_h .* v_h` array would
    # save a multiply per point but snapshot both coefficients at `form` time.
    return inner === op.inner_op ? op : GridFunctionScale(op.grid_function, inner)
end

# --- Sums: one generated body each (gpena/Bramble.jl#763) ---------------------------- #

# The expression simplifying the node of type `T` reached as `path`. The generators below
# call it, so it is defined before them.
function _simplified_sum_expr(@nospecialize(T), path)
    T <: OperatorAdd || return :(simplify_ast($path))
    l, r = gensym(:l), gensym(:r)
    return quote
        $l = $(_simplified_sum_expr(fieldtype(T, :left_op), :($path.left_op)))
        $r = $(_simplified_sum_expr(fieldtype(T, :right_op), :($path.right_op)))
        $(_sum_dropping_zeros(l, r))
    end
end

_sum_dropping_zeros(l, r) = :($l isa ZeroOperator ? $r :
                              $r isa ZeroOperator ? $l : OperatorAdd($l, $r))

# A sum is simplified from one generated body, not one method per partial sum: each term
# through `simplify_ast`, then every `+` rebuilt with a zero operand dropped, as a recursion
# over `left_op` and `right_op` would. A sum whose terms come back unchanged is rebuilt
# equal (`===`) to itself.
@generated function simplify_ast(op::OperatorAdd)
    return _simplified_sum_expr(op, :op)
end

# The expression distributing over every sum in the node of type `T` reached as `path` that
# mixes components, `piece(p)` the expression for each piece `p` left and `node(l, r)` the
# one joining two distributed operands. By default a piece is scaled by `c`
# (`_scale_over_sum`) and two operands are summed.
function _distributed_expr(@nospecialize(T), path, piece = p -> :(_scale_piece(c, $p)),
        node = _sum_dropping_zeros)
    classes = Expr(:block)
    ex = _gated_expr!(classes, T, path, piece, node)[1]
    return Expr(:block, classes.args..., ex)
end

# `_distributed_expr`'s expression for the node of type `T` at `path`, and the names its
# trial and test classes are bound to by the statements pushed to `classes`, bottom-up. A
# sum's class joins its operands' (`_component_class(side, ::OperatorAdd)`), so each gate
# joins two names already bound, where `_mixes_components` walked the whole subtree again
# and a left-nested sum of `N` terms held `N²` class calls (gpena/Bramble.jl#1098).
function _gated_expr!(classes, @nospecialize(T), path, piece, node)
    t, s = gensym(:trial), gensym(:test)
    if !(T <: OperatorAdd)
        push!(classes.args, :($t = _trial_component_class($path)),
            :($s = _test_component_class($path)))
        return piece(path), t, s
    end
    le, lt, ls = _gated_expr!(classes, fieldtype(T, :left_op), :($path.left_op), piece, node)
    re, rt, rs = _gated_expr!(classes, fieldtype(T, :right_op), :($path.right_op), piece, node)
    push!(classes.args, :($t = _component_combine($lt, $rt)),
        :($s = _component_combine($ls, $rs)))
    l, r = gensym(:l), gensym(:r)
    ex = quote
        if $t isa _MixedComponents || $s isa _MixedComponents
            $l = $le
            $r = $re
            $(node(l, r))
        else
            $(piece(path))
        end
    end
    return ex, t, s
end

# `simplify_ast(c * x)` for a sum `x` already simplified whose two operands mix components:
# `c` goes into every sum in `x` that mixes them, and each piece left is scaled by
# `_scale_piece`, which is what simplifying `OperatorAdd(c * x.left_op, c * x.right_op)`
# gives, one sum at a time, without simplifying the terms of `x` a second time. That holds
# only where simplifying `x` again returns it, which `_resimplify_moves` answers before
# this is called. One generated body for the whole of `x`.
@generated function _scale_over_sum(c, x::OperatorAdd)
    return _distributed_expr(x, :x)
end

# Whether simplifying again a tree of type `T`, itself the output of `simplify_ast`, may
# change it. Only a product with a scale operand can: the lift peels one scale off each
# operand per pass, so `⟨r * (2 * u), v⟩` lifts `r` and keeps `2 * u`, and a Dirac split
# keeps `k * f` inside `⟨k * f + δ, v⟩`'s pieces. Every other node it outputs is returned
# as it is, so a sum without such a product distributes a scale without simplifying its
# terms again (`_scale_over_sum`). Read off the type and folded at compile time; a field
# whose type is not concrete answers `true`.
Base.@nospecializeinfer Base.@assume_effects :foldable function _resimplify_moves(
        @nospecialize(T))
    return _type_any(_scale_operand, T, true)
end
function _scale_operand(@nospecialize(T))
    T <: Union{BilinearProduct, LinearProduct} || return false
    return fieldtype(T, :left_op) <: OperatorScale ||
           fieldtype(T, :right_op) <: OperatorScale
end

# `simplify_ast(_wrap_scale(c, x))` for an `x` already simplified that is not a sum mixing
# components: dropped or kept whole for an `Integer` zero or one, a zero kept, a nested
# static scale folded (rule 4), anything else scaled. Serves `_scale_simplified`, past its
# distribution, and every piece `_scale_over_sum` leaves. `orig`, the node being simplified,
# is returned itself when `x` is its operand unchanged (`_scale_kept_or_rebuilt`).
@inline function _scale_piece(c, x::LazyOp, orig = nothing)
    # `Integer`, not `Number`, and for the reason `_wrap_scale` spells out: collapsing on the
    # value of a `Float64` coefficient makes this method's return type depend on a number the
    # compiler may not know (gpena/Bramble.jl#240).
    if c isa Integer
        iszero(c) && return _zero_of(x)
        isone(c) && return x
    end
    x isa ZeroOperator && return x
    # `c1 * (c2 * A) -> (c1 * c2) * A`, only when both scalars are static numbers: a
    # `RefValue` on either side can change after construction, so folding through one
    # would bake in whatever value it happened to hold right now. Type-stable whatever
    # the values are: both operands' types are known here, so `_wrap_scale` dispatches
    # on a known type and the product's type follows from them alone. A `Rational` on
    # either side does not fold either (`_folds`).
    if x isa OperatorScale && _folds(c, x.scalar)
        return _wrap_scale(_fold_mul(c, x.scalar), x.inner_op)
    end
    return _scale_kept_or_rebuilt(c, x, orig)
end

# `orig` itself rather than a rebuilt copy, whose type parameters would be re-inferred from
# the fields, so `simplify_ast` returns a scale whose operand it left alone unchanged.
@inline _scale_kept_or_rebuilt(c, x, ::Nothing) = OperatorScale(c, x)
@inline function _scale_kept_or_rebuilt(c, x, orig::OperatorScale)
    return x === orig.inner_op ? orig : OperatorScale(c, x)
end

# `simplify_ast(GridFunctionScale(g, x))` for a sum `x` already simplified whose operands mix
# components, as `_scale_over_sum` is for a scalar (gpena/Bramble.jl#804): one generated body,
# where simplifying the rebuilt sum of `GridFunctionScale`s recursed through `simplify_ast`
# deeper than inference follows. `_resimplify_moves` is answered before this is called.
@generated function _grid_scale_over_sum(g, x::OperatorAdd)
    return _distributed_expr(x, :x, p -> :(_grid_scale_piece(g, $p)))
end

@inline _grid_scale_piece(g, x::LazyOp) = GridFunctionScale(g, x)
@inline _grid_scale_piece(g, x::ZeroOperator) = x

# --- Dirac sources inside a sum ------------------------------------------------------ #

# `local_stencil(::LinearProduct)` weights a source by the cell measure unless `_is_dirac`
# holds for the whole source (`operators/inner.jl`, beside the other `_is_dirac` methods;
# the wrapper method is in `assembly/stencil_eval.jl`). A sum of Dirac sources is a Dirac
# source too; a sum mixing one with a smooth source is neither, and `simplify_ast` below
# splits it at the top or rejects it under a wrapper. Both read the type alone.
@inline _is_dirac(op::OperatorAdd) = _is_dirac(op.left_op) && _is_dirac(op.right_op)

@inline _any_dirac(::DiracSource) = true
@inline _any_dirac(op::OperatorAdd) = _any_dirac(op.left_op) || _any_dirac(op.right_op)
@inline _any_dirac(op::UnaryWrapper) = _any_dirac(op.inner_op)
@inline _any_dirac(::Any) = false

@noinline function _throw_mixed_dirac_source()
    throw(ArgumentError("a source mixing a dirac term with a non-dirac term under an \
                         operator or grid-function factor is not supported: the dirac \
                         term would be scaled by the cell measure. Write the dirac term in \
                         its own inner product, e.g. `innerₕ(Mₓ(f), v) + innerₕ(Mₓ(δ), v)`."))
end

# A point load has no surface measure to be integrated against, so `inner_Γ` refuses one
# (gpena/Bramble.jl#1199). `_product` (operators/inner.jl) calls this for every surface
# weight. Every `inner_Γ` method that can take a dirac on the left also calls it first,
# before it reads its markers, so a missing marker does not hide the dirac. It reads types
# only.
@inline function _refuse_surface_dirac(left)
    _any_dirac(left) && _throw_surface_dirac()
    return nothing
end

@noinline function _throw_surface_dirac()
    throw(ArgumentError("inner_Γ does not take a dirac source: a point load has no surface \
                         measure to integrate against. Write it under innerₕ instead, \
                         `innerₕ(dirac(x0, s), v)`, which loads the strength s at x0 \
                         whether or not x0 lies on Γ."))
end

# --- Inner products: scalar lifting and component distribution ---------------------- #

function simplify_ast(op::BilinearProduct{D, W}) where {D, W}
    left = simplify_ast(op.left_op)
    right = simplify_ast(op.right_op)

    left isa ZeroOperator && return _zero_of(op)
    right isa ZeroOperator && return _zero_of(op)

    # Distribute over a component-mixing sum on either side: `⟨u, v(i) + v(j)⟩ ->
    # ⟨u, v(i)⟩ + ⟨u, v(j)⟩` for `i ≠ j`. This is the only case that fires -- a
    # same-component (or component-free) sum is left as the single term it already is, so
    # `innerₕ(uₕ, v + 2 * D₋ₓ(v))` keeps assembling as one sweep. One generated body
    # distributes both sides (`_product_over_sums`) unless simplifying a piece again could
    # change it; simplifying the rebuilt sum of products instead recursed through
    # `simplify_ast` deeper than inference follows past two terms (gpena/Bramble.jl#804).
    moves = _resimplify_moves(typeof(left)) || _resimplify_moves(typeof(right))
    if right isa OperatorAdd && _mixes_components(right.left_op, right.right_op)
        moves || return _product_over_sums(op, left, right)
        return simplify_ast(
            OperatorAdd(
            BilinearProduct{D, W}(op.inner, left, right.left_op),
            BilinearProduct{D, W}(op.inner, left, right.right_op)
        ),
        )
    end
    if left isa OperatorAdd && _mixes_components(left.left_op, left.right_op)
        moves || return _product_over_sums(op, left, right)
        return simplify_ast(
            OperatorAdd(
            BilinearProduct{D, W}(op.inner, left.left_op, right),
            BilinearProduct{D, W}(op.inner, left.right_op, right)
        ),
        )
    end
    return _bilinear_lifted(op, left, right)
end

# Lift a scalar (static or `Ref`) out of either argument: `⟨c * u, v⟩ -> c * ⟨u, v⟩`,
# `⟨u, c * v⟩ -> c * ⟨u, v⟩`. Exposes it to the nested-scale fold, and to
# `symmetry.jl`'s `_same_operator_shape`, which only recognises `⟨L(u), L(v)⟩` when
# nothing else sits between the product and its two arguments. `left` and `right` are
# simplified and neither is a sum mixing components.
@inline function _bilinear_lifted(op::BilinearProduct{D, W}, left, right) where {D, W}
    left isa ZeroOperator && return _zero_of(op)
    right isa ZeroOperator && return _zero_of(op)
    cl, al = _scale_parts(left)
    cr, ar = _scale_parts(right)
    inner = BilinearProduct{D, W}(op.inner, al, ar)
    return _lift_scalars(cl, cr, inner)
end

# `simplify_ast(op)` for simplified operands `left` and `right`, at least one a sum mixing
# components, that simplifying again leaves as they are: the test side distributed first,
# then the trial side of each piece, as the recursion through `simplify_ast` orders them.
# The trial side is split once (`_mixing_split`). Each piece of the test side then meets
# that split (`_product_over_split`), so the gates grow linearly with the terms; nesting the
# trial side's gates in every piece of the test side made one body quadratic in them, and a
# form mixing on both sides took 39 s to compile at 16 terms (gpena/Bramble.jl#1098). A
# run-time component index leaves a gate unfolded: each piece then meets a `Union` of
# splits, and `form` infers the `Union` it did.
#
# An `Integer` scale (`3 * v`) wraps a piece by its value (`_wrap_scale`), so these two
# bodies infer their sum only when `_bilinear_form` propagates constants into them. Julia
# 1.14 does not do that for an inlineable body: it runs semi-concrete interpretation
# instead, which kept only the last piece's type, so `form` widened to an abstract
# `OperatorAdd` (gpena/Bramble.jl#1282). There the bodies are `:noinline`, so 1.14 skips
# that pass, and `@constprop :aggressive` makes constants reach them. On 1.13 the same
# change cost inference: it semi-concretely interprets the caller, `simplify_ast`, whose
# calls to bodies left out of line then lost the constants, and an eight-term sum beside
# one scaled term widened. So 1.13 keeps them inlined, as before.
@static if VERSION >= v"1.14-"
    _product_inlining(ex) = Expr(:block, Expr(:meta, :noinline), ex)
else
    _product_inlining(ex) = Expr(:block, Expr(:meta, :inline), ex)
end
Base.@constprop :aggressive @generated function _product_over_sums(
        op::BilinearProduct, left, right)
    return _product_inlining(quote
        ls = _mixing_split(left)
        $(_distributed_expr(right, :right, r -> :(_product_over_split(op, ls, $r))))
    end)
end

# The pieces `_distributed_expr` would leave in `x`, as a `_Split` at each sum it distributes
# over and the piece itself elsewhere: a piece is a `LazyOp`, never a `_Split`, so the type
# of the split records where the gates fired. A struct, not a pair: where a gate does not
# fold (a run-time component index), inference merges two tuples into one abstract tuple, but
# keeps two structs as a `Union`, as it keeps the two sums the gate would build.
struct _Split{L, R}
    left::L
    right::R
end

@generated function _mixing_split(x)
    return _distributed_expr(x, :x, identity, (l, r) -> :(_Split($l, $r)))
end

# `_distributed_expr` over the trial side's split `ls` for one piece `r` of the test side,
# without gates: every piece of `ls` meets `r` in `_bilinear_lifted`. Inlined on 1.13 only,
# as `_product_over_sums` (above) explains.
Base.@constprop :aggressive @generated function _product_over_split(
        op::BilinearProduct, ls, r)
    return _product_inlining(_split_expr(ls, :ls, l -> :(_bilinear_lifted(op, $l, r))))
end

function _split_expr(@nospecialize(T), path, piece)
    T <: _Split || return piece(path)
    l, r = gensym(:l), gensym(:r)
    return quote
        $l = $(_split_expr(fieldtype(T, :left), :($path.left), piece))
        $r = $(_split_expr(fieldtype(T, :right), :($path.right), piece))
        $(_sum_dropping_zeros(l, r))
    end
end

function simplify_ast(op::LinearProduct{D, W}) where {D, W}
    left = simplify_ast(op.left_op)
    right = simplify_ast(op.right_op)

    left isa ZeroOperator && return _zero_of(op)
    right isa ZeroOperator && return _zero_of(op)

    # As `BilinearProduct` above; only the test side can name a component here, since a
    # `LinearProduct`'s left side is always a source (`_is_source_only`).
    if right isa OperatorAdd && _mixes_components(right.left_op, right.right_op)
        _resimplify_moves(typeof(left)) || _resimplify_moves(typeof(right)) ||
            return _linear_over_sum(op, left, right)
        return simplify_ast(
            OperatorAdd(
            LinearProduct{D, W}(op.inner, left, right.left_op),
            LinearProduct{D, W}(op.inner, left, right.right_op)
        ),
        )
    end
    return _linear_lifted(op, left, right)
end

# `_bilinear_lifted` for a `LinearProduct`, splitting a source sum that holds a Dirac term.
@inline function _linear_lifted(op::LinearProduct{D, W}, left, right) where {D, W}
    left isa ZeroOperator && return _zero_of(op)
    right isa ZeroOperator && return _zero_of(op)
    cl, al = _scale_parts(left)
    cr, ar = _scale_parts(right)
    # `⟨a + b, v⟩ -> ⟨a, v⟩ + ⟨b, v⟩` when the sum holds a Dirac source, so each term gets
    # its own weight (none for the Dirac one). A second scale left after the peel, as in
    # `-(a + b) / 2`, splits the same way.
    if al isa Union{OperatorAdd, OperatorScale} && _any_dirac(al)
        return _lift_scalars(cl, cr, _split_dirac_sum(op, al, ar))
    end
    _any_dirac(al) && !_is_dirac(al) && _throw_mixed_dirac_source()
    inner = LinearProduct{D, W}(op.inner, al, ar)
    return _lift_scalars(cl, cr, inner)
end

# `_product_over_sums` for a `LinearProduct`, whose test side alone is distributed.
@generated function _linear_over_sum(op::LinearProduct, left, right)
    return _distributed_expr(right, :right, r -> :(_linear_lifted(op, left, $r)))
end

# `⟨a, v⟩` distributed over every sum in `a` that holds a Dirac source, keeping each
# `OperatorScale` as a node around its product. Built from the types alone and never through
# `_wrap_scale`, whose value branch on a stored `Integer` (the `-1` of `δa - δb`) would leave
# `form` a `Union`; a sum with no Dirac term stays one product.
@inline function _split_dirac_sum(op::LinearProduct, a::OperatorAdd, ar)
    _any_dirac(a) || return _dirac_piece(op, a, ar)
    l = _split_dirac_sum(op, a.left_op, ar)
    return OperatorAdd(l, _split_dirac_sum(op, a.right_op, ar))
end
@inline function _split_dirac_sum(op::LinearProduct, a::OperatorScale, ar)
    _any_dirac(a.inner_op) || return _dirac_piece(op, a, ar)
    return OperatorScale(a.scalar, _split_dirac_sum(op, a.inner_op, ar))
end
@inline _split_dirac_sum(op::LinearProduct, a::LazyOp, ar) = _dirac_piece(op, a, ar)

@inline function _dirac_piece(op::LinearProduct{D, W}, a, ar) where {D, W}
    _any_dirac(a) && !_is_dirac(a) && _throw_mixed_dirac_source()
    return LinearProduct{D, W}(op.inner, a, ar)
end

# --- Stencil shifts: simplified inside, never folded --------------------------------- #

# A shift is kept as built, `Shift₀(u)` and nested shifts included: the amount is a field, so
# folding would choose the node type from a runtime value and `form` would infer a `Union`
# (gpena/Bramble.jl#530). Opposite senses never cancel: a shift reads 0 off the grid, so
# `S₊ₓ(S₋ₓ(u))` is 0 at the last point (gpena/Bramble.jl#352).
function simplify_ast(op::ShiftNode{D, Dim}) where {D, Dim}
    inner = simplify_ast(op.inner_op)
    _mixes(inner) && return _distribute_wrapper(op, inner)
    return if inner === op.inner_op
        op
    else
        ShiftNode{D, Dim, typeof(inner)}(op.shift_amount, inner)
    end
end

# --- Linear wrappers over a component-mixing sum ------------------------------------ #

# Differences, averages, jumps, shifts and restrictions are linear in their operand, entry
# for entry, so `D₋ₓ(v(1) + v(2))` is `D₋ₓ(v(1)) + D₋ₓ(v(2))` exactly. Left whole, a sum
# naming two components is one term `block_of` cannot route, while the same sum bare or
# under a scale is distributed above, so whether a form assembled hung on how it was
# grouped (gpena/Bramble.jl#759). Each of these now distributes over a mixing operand, all
# the way down a chain of them, as a scale does. An operand naming one component, or none,
# is returned as built and never simplified. `_mixes` reads `_component_class`, which is
# `nothing` or one component by type for an operand with no sum, so such a form compiles as
# it did. A sum of indexed terms under a wrapper is told apart by its leaves' types, as the
# other gates do.
# `InterpolationNode` is linear too but is left whole. Its source space is bound per block,
# by the leaf it wraps (`_bind_interp_spaces`), and that path is not exercised here. The
# stencil nodes are the list `_summands_of` splits over too (node_family.jl); a shift
# keeps its own `simplify_ast` above, which simplifies its operand first.
const _LinearWrapper = Union{StencilNode, RegionRestriction}

# Whether `op` names more than one component on either side. Only a sum can, so an operand
# whose type holds none (`_may_hold_sum`) answers `false` without compiling the class
# queries over it (gpena/Bramble.jl#763).
@inline _mixes(op) = _may_hold_sum(typeof(op)) &&
                     (_trial_component_class(op) isa _MixedComponents ||
                      _test_component_class(op) isa _MixedComponents)

# Whether a node of type `T` may hold an `OperatorAdd`, read off the type alone and folded
# at compile time; a field whose type is not concrete answers `true`.
Base.@nospecializeinfer Base.@assume_effects :foldable function _may_hold_sum(
        @nospecialize(T))
    return _type_any(_is_sum, T, true)
end
_is_sum(@nospecialize(T)) = T <: OperatorAdd

function simplify_ast(op::_LinearWrapper)
    _mixes(op.inner_op) || return op
    return _distribute_wrapper(op, op.inner_op)
end

# `op` distributed over its mixing operand `inner`. A sum is split as it stands, each piece
# simplified on its own, so the branch a same-component sum compiles but never takes stays
# small. Anything else (a scale, another wrapper) is simplified first and split if that
# leaves a sum; a mixing operand that does not (a wrapper this pass does not split) is
# rewrapped, and `block_of` rejects it as before.
function _distribute_wrapper(op, inner::OperatorAdd)
    return OperatorAdd(
        simplify_ast(_rewrap_inner(op, inner.left_op)),
        simplify_ast(_rewrap_inner(op, inner.right_op))
    )
end
function _distribute_wrapper(op, inner)
    s = simplify_ast(inner)
    return s isa OperatorAdd ? _distribute_wrapper(op, s) : _rewrap_inner(op, s)
end

# --- The sign and the loose scalars, lowered ----------------------------------------- #

# `op` with every constant scale's scalar lowered in one walk: each sign `_MinusOne`
# (ast.jl) left after `simplify_ast` stored as the `Int` `-1` it stands for, and, when `N`,
# each loose scalar made a `Float64` (`_LooseScalar`, bilinear.jl, which decides `N`); every
# other node as it was. `form` calls it on the simplified tree (`_normalise_scalars`), so
# what assembles, checks symmetry, splits into Kronecker factors or prints holds the `Int`
# `-1` and the sign never meets Base's arithmetic. A node whose scalars do not change comes
# back as itself (`_rewrap_inner`'s shortcut, a sum or product rebuilt equal). When `N` is
# `false`, a product, a sum or a summand whose type holds no sign (`_holds_sign`) is
# returned before its walk is compiled. The test sits there only, not in every node's
# method, so a tree with a sign compiles no more instances than the walk itself.
@inline _lower_scalars(op, ::Val) = op
@inline _lower_scalars(op::UnaryWrapper, n::Val) = _rewrap_inner(
    op, _lower_scalars(op.inner_op, n))
@inline _lower_scalars(op::OperatorScale, n::Val) = OperatorScale(
    _lowered_scalar(op.scalar, n), _lower_scalars(op.inner_op, n))
@inline _lowered_scalar(c, ::Val) = c
@inline _lowered_scalar(::_MinusOne, ::Val) = -1

# Whether a node of type `T` holds a sign `_MinusOne` (ast.jl) as a scale's scalar; a field
# whose type is not concrete answers `true`. Folded at compile time, and defined before the
# generator below, which calls it.
Base.@nospecializeinfer Base.@assume_effects :foldable function _holds_sign(
        @nospecialize(T))
    return _type_any(_is_sign_scale, T, true)
end
_is_sign_scale(@nospecialize(T)) = T <: OperatorScale{<:Any, _MinusOne}
_holds_no_sign(@nospecialize(T)) = !_holds_sign(T)
precompile(_holds_sign, (Any,))
precompile(_holds_no_sign, (Any,))

# A sum from one generated body (`_lowered_sum_expr`, common.jl), as `simplify_ast(
# ::OperatorAdd)`: one method per partial sum took 1.5 s to infer over the 256 products of a
# form mixing 16 terms on both sides (gpena/Bramble.jl#1098). The recursion it unrolls is
# kept for a sum whose type is not concrete, where a generator cannot run and inference
# would give up on the whole tree: `form` with run-time component indices infers a `Union`
# holding such a sum.
@inline function _lower_scalars(op::OperatorAdd, n::Val{N}) where {N}
    if @generated
        return _lowered_sum_expr(:_lower_scalars, :n, op, :op,
            N ? Returns(false) : _holds_no_sign)
    else
        !N && !_holds_sign(typeof(op)) && return op
        return OperatorAdd(_lower_scalars(op.left_op, n), _lower_scalars(op.right_op, n))
    end
end
@inline function _lower_scalars(op::BilinearProduct{D, W}, n::Val{N}) where {D, W, N}
    !N && !_holds_sign(typeof(op)) && return op
    l, r = _lower_scalars(op.left_op, n), _lower_scalars(op.right_op, n)
    return BilinearProduct{D, W}(op.inner, l, r)
end
@inline function _lower_scalars(op::LinearProduct{D, W}, n::Val{N}) where {D, W, N}
    !N && !_holds_sign(typeof(op)) && return op
    l, r = _lower_scalars(op.left_op, n), _lower_scalars(op.right_op, n)
    return LinearProduct{D, W}(op.inner, l, r)
end
