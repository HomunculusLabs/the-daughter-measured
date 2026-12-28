"""Additional exact replication of the D155 engine's *diagnostic* error number.
No study measurements derive from this script. Only audited read-only methods of
that worker are called; no invocation of its main(), init(), or file writers.
"""
import sys
sys.dont_write_bytecode=True
from utility import *
assert 'ALL D155 MODEL CHECKS PASSED' in Path('output.txt').read_text()
m=init()
for name in ('generate.py','lab.py'):
    assert name+' '+H(D/name) in LOG
sys.path.insert(0,str(D.resolve()))
import generate as orig
assert Path(orig.__file__).resolve()==(D/'generate.py').resolve()
reader=orig.Reader(m); book=t.load(D/'draws.pt',map_location='cpu',weights_only=True)
errs=[]; paths=0;checked=0
for batch,start in enumerate(range(0,N,orig.BATCH)):
    end=min(start+orig.BATCH,N)
    if batch%6 and end!=N: continue
    ids,st,diffs,_=orig.batch(reader,start,end-start,True)
    assert t.equal(ids,book['ids'][:,start:end]) and t.equal(st,book['stats'][:,start:end])
    paths+=end-start; checked+=min(4,end-start)
    errs.append(diffs)
worst=[max(v) for v in zip(*errs)]
emit('Worker diagnostic batches replayed exactly:',len(errs),'total batch seeds',paths,'spot-checked per arm',checked,'tokens',checked*len(ARMS)*80,'worst reference error',format(worst[-1],'.3e'))
assert f'{checked*len(ARMS)*80} sampled tokens exact' in LOG and f'{worst[-1]:.3e}' in LOG
check('END gate')
