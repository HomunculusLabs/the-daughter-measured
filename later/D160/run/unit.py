"""Implementation checks, NOT reading data; never touches the answer files."""
import sys
sys.dont_write_bytecode=True
from prepare import replay,checkpack
from estimates import contrasts,sharp,intervals,boot,Q
from itertools import product
from math import isclose
from premise import P,sha
key,texts,fr=replay();checkpack('grade',key,texts)
for y in product((0,1),repeat=4):
    for flags in product((0,1),repeat=2):
        a=contrasts(y,flags)
        assert a['D']==a['Pg']-a['Ug']==a['F']-a['S']
        assert a['D0']==a['F0']-a['S0'] and a['A']==a['Pacc']-a['Uacc']
        if not any(flags):assert a['D0']==a['A0']==0
        if all(flags):assert a['D0']==a['D'] and a['A0']==a['A']
assert sharp([.25]*5)==2/32 and sharp([0]*4)==1
assert intervals([[1]*10,[2]*10])==(1+Q,1+Q,1+Q,0)
assert isclose(intervals([[1,2,3],[2,3,4]],(1,0))[3],(1/3)**.5)
assert boot([[0]*50,[0]*50],n=500)=='[+0.00, +0.00]'
assert len({x['name'] for people in key['people'].values() for x in people})==8
print('PASS frozen design replay and grade packet equality, contrast identities, sign tail, interval and bootstrap unit checks. No responses read.')
for f in ['PREREG.md','draw.json','analyze.py','estimates.py','unit.py']:print(f,sha(f))
