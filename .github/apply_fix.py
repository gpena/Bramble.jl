# Throwaway: patch the 2D `_cell_average` with workaround candidates named in argv.
# Optional --file PATH patches a copy instead of the source.
import sys
args = sys.argv[1:]
p = 'src/operators/cell_average.jl'
if args[:1] == ['--file']:
    p, args = args[1], args[2:]
s = open(p).read()
head = '@inline function _cell_average(\n        f, x::NTuple{2}'
assert head in s
for fix in args:
    if fix == 'noinline':
        s = s.replace(head, '@noinline function _cell_average(\n        f, x::NTuple{2}')
    elif fix == 'nontuple':
        i0 = s.index(head if head in s else head.replace('@inline', '@noinline'))
        i1 = s.index('function _cell_average(', i0 + len(head))
        m = s[i0:i1]
        for a, b in [
            ('    p1s = ntuple(q -> a1 + nodes[q] * d1, Val(NQ))\n    p2s = ntuple(q -> a2 + nodes[q] * d2, Val(NQ))\n', ''),
            ('f((p1s[1], p2s[1]))', 'f((a1 + nodes[1] * d1, a2 + nodes[1] * d2))'),
            ('        p2 = p2s[q2]\n', '        p2 = a2 + nodes[q2] * d2\n'),
            ('            p1 = p1s[q1]\n', '            p1 = a1 + nodes[q1] * d1\n'),
        ]:
            assert m.count(a) == 1, a
            m = m.replace(a, b)
        s = s[:i0] + m + s[i1:]
    elif fix == 'nontuple3':
        h3 = '@inline function _cell_average(\n        f, x::NTuple{3}'
        i0 = s.index(h3)
        i1 = s.index('function _cell_average(', i0 + len(h3))
        m = s[i0:i1]
        for a, b in [
            ('    p1s = ntuple(q -> a1 + nodes[q] * d1, Val(NQ))\n    p2s = ntuple(q -> a2 + nodes[q] * d2, Val(NQ))\n    p3s = ntuple(q -> a3 + nodes[q] * d3, Val(NQ))\n', ''),
            ('f((p1s[1], p2s[1], p3s[1]))', 'f((a1 + nodes[1] * d1, a2 + nodes[1] * d2, a3 + nodes[1] * d3))'),
            ('        p3 = p3s[q3]\n', '        p3 = a3 + nodes[q3] * d3\n'),
            ('            p2 = p2s[q2]\n', '            p2 = a2 + nodes[q2] * d2\n'),
            ('                p1 = p1s[q1]\n', '                p1 = a1 + nodes[q1] * d1\n'),
        ]:
            assert m.count(a) == 1, a
            m = m.replace(a, b)
        s = s[:i0] + m + s[i1:]
    elif fix != 'none':
        sys.exit('unknown fix ' + fix)
open(p, 'w').write(s)
