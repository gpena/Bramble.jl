"""
    _forward_result(config, RT, primal, shadow)

What an Enzyme forward rule returns, from the primal and the shadow it computed: the
primal, the shadow, both as an `RT` annotation, or `nothing`, as `config` asks. `shadow`
is one value at width one and a tuple of the lanes otherwise. Defined in `BrambleEnzymeExt`;
`BrambleEnzymePolyesterExt` reaches it through this stub, since an extension cannot load
another.
"""
function _forward_result end

"""
    _shadow(x, w)

The shadow of the Enzyme-annotated argument `x` in lane `w`, or `nothing` where `x` has none
to write: a `Const`, an `Active` value, or under runtime activity a shadow that is the primal
itself. Defined in `BrambleEnzymeExt` on the annotation types; `BrambleEnzymePolyesterExt`
reaches it through this stub, since an extension cannot load another.
"""
function _shadow end

"""
    _lanes(x, ::Val{W})

The shadows of `x` in lanes `1:W`, one per `EnzymeRules.width(config)`, `nothing` in a lane
where `x` is inactive. Defined in `BrambleEnzymeExt` from `_shadow`.
"""
function _lanes end
