# traits.jl

# The symbolic traits and the `OperatorAdd` walk, moved out of `stencil_eval.jl`. It sits
# right after `ast/structure.jl`, earlier than its source: its callers use it at run time
# only.
