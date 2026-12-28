"""Post-result display and effect-size precision checks; dpy diagnostics.py after analyze.py. No model calls."""
import sys
sys.dont_write_bytecode=True
import csv,io,hashlib
from pathlib import Path
import torch as t
t.set_num_threads(1); t.set_default_dtype(t.float64)
log=io.StringIO()
def show(*args): print(*args,file=log)
def h(data): return hashlib.sha256(data).hexdigest()
path=Path('output.txt'); initial=path.read_bytes(); assert b'GATES PASS hashes unchanged' in initial and b'DIAGNOSTICS' not in initial
show('\nDIAGNOSTICS 2026-12-27, exploratory after the results; no new votes. Margins around size bars, not preregistered tests.')
show('Primary output sha256',h(initial),'diagnostics.py sha256',h(Path('diagnostics.py').read_bytes()))
show('Absolute pooled effect / mean of absolute character-specific means. 4000 paired draws of units, 95% percentile; recomputed from 11-place TSVs.')

def interval(x):
    mu=float(x[-1]); lo,hi=t.quantile(x[:-1],t.tensor([.025,.975])).tolist(); return f'{mu:.5f} [{lo:.5f}, {hi:.5f}]'
for name,size in [('short',1),('long',1),('matched',4)]:
    p=Path(name+'.tsv'); assert h(p.read_bytes()).encode() in initial
    with p.open() as f: rows=list(csv.DictReader(f,delimiter='\t'))
    assert len(rows)==size*256 and all(int(r['group'])==i//size for i,r in enumerate(rows))
    if size>1:
        assert [r['origin'] for r in rows]==['TT','TN','NT','NN']*256
        assert len({r['source'] for r in rows})==len(rows)
        for i in range(0,len(rows),4): assert len({tuple(len(r[c]) for c in 'ABC') for r in rows[i:i+4]})==1
    def sample(fields):
        a=t.tensor([[float(r[k]) for k in fields] for r in rows if r[fields[-1]]]).view(-1,size,len(fields)).mean(1)
        j=t.randint(len(a),(4000,len(a)),generator=t.Generator().manual_seed(191127))
        return t.cat((a[j].mean(1),a.mean(0)[None]))
    pool,ew,ek=sample(['pool','eqW','eqK']).T
    probes=sample(['pool']+['final_eq'+c for c in '我你愛月']); stop=probes[:,0].abs(); denom=probes[:,1:].abs().mean(1)
    show(name,'ratio',interval(stop/denom),'abs(stop) minus 2x probe size',interval(stop-2*denom),'retained eqW',interval((ew/pool).abs()),'eqK',interval((ek/pool).abs()))
    show(name,'depression counts by frozen Q, averaged over recipient bases',*[o+'='+str(sum(float(r['D'+o])<0 for r in rows))+'/'+str(len(rows)) for o in ('TT','TN','NT','NN')])
    if size==4:
        for o in ('NT','NN'):
            relevant=[r for r in rows if r['origin']==o]
            r=next(r for r in relevant if float(r['lost'+o])==1)
            x,y=({'T':'~','N':'⏎'}[z] for z in o)
            s='~'+r['A']+'。'+x+r['B']+'。'+y+r['C']+'。'
            show('Illustration: first original',o,'where the N-derived write flips the winner to slot 1. Seed',r['source'],s,'⏎ = newline')
            show(' Scored as N minus T on this fixed recipient:',*[k+'='+format(float(r[k+o]),'.5f') for k in ['own','PT','PN','S1','S2','gap']])
show('DIAGNOSTICS complete. Primary verdict unchanged.')
assert path.read_bytes()==initial
with path.open('a') as f: f.write(log.getvalue())
print(log.getvalue())
