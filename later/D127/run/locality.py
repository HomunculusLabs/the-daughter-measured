"""D127, optional post-result tabulation. Run via campaign dpy after analyze.py.
Reads the event data only. No model load. See ADDENDUM.md for timing and scope.
"""
import sys
sys.dont_write_bytecode = True
from pathlib import Path
import gzip
import csv
import hashlib
from collections import defaultdict
import torch as t

t.set_num_threads(1)
t.set_num_interop_threads(1)
root=Path(__file__).resolve().parent
assert root==Path.cwd()
text=(root/'output.txt').read_text()
marker='=== POST HOC: sign overlap versus current-position opposition ==='
assert 'GATES PASS | D127 COMPLETE' in text

def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()
assert sha('events.tsv.gz') in text and sha('PREREG.md') in text and sha('analyze.py') in text
with gzip.open('events.tsv.gz','rt') as f:
    rd=csv.DictReader(f,delimiter='\t')
    rec=list(rd)

def get(k):
    return t.tensor([float(r[k]) for r in rec],dtype=t.float64)

def signed(mode):
    return [(get(mode+'_R'+k)+get(mode+'_K'+k))/2 for k in 'ABJ']

pid=get('pid').long()
prev=get('previous_seen')
# Independent all-pairs expectation via integral of empirical CDF differences
# for cross distances |a - (-b)|. Either member of a tie may come first.
a,b,j=signed('full')
g=a.abs()+b.abs()
strata=defaultdict(list)
for row in range(len(rec)):
    key=(int(20*float(rec[row]['full_C'])),int(prev[row]>=0))
    strata[key].extend([(float(a[row]),0),(-float(b[row]),1)])
expected=0.
for pairs in strata.values():
    count=[0,0]
    n=len(pairs)//2
    last=min(pairs)[0]
    for value,side in sorted(pairs):
        x,y=count
        expected+=(value-last)*(x*(n-y)+y*(n-x))/n
        count[side]+=1
        last=value
    assert count==[n,n]
actual=float(j.abs().sum()/g.sum())
null=float(expected/g.sum())
assert f'H u {null:.5f}' in text and f'H r {actual:.5f}' in text
for mode in ['full','held','locked','off']:
    A,B,J=signed(mode)
    G=A.abs()+B.abs()
    yes,other=[float(J[prev==k].sum()/G[prev==k].sum()) for k in [1,0]]
    assert f'{mode} H yes-other b {yes-other:+.5f}' in text

# Isolate current-position swaps; classify by a change, not by clean firing.
ha,hb,hj=signed('held')
hg=ha.abs()+hb.abs()
def opposite(v,w):
    return ((v>1.e-10)&(w< -1.e-10))|((v< -1.e-10)&(w>1.e-10))
changed=(get('C_n101')-get('D_n101')).abs()>1.e-10
rows=t.stack([t.ones_like(g),opposite(a,b).double(),opposite(ha,hb).double(),hg,hj.abs(),ha.abs(),hb.abs()],dim=1)
X=t.cat([rows, rows*changed[:,None],rows*(~changed)[:,None]],dim=1)
byseed=t.zeros(20000,X.shape[1],dtype=t.float64).index_add_(0,pid,X)
samples=[byseed.sum(0,keepdim=True)]
gen=t.Generator().manual_seed(1272026)
for _ in range(75):
    ix=t.randint(20000,(40,20000),generator=gen)
    weights=t.zeros_like(ix,dtype=t.float64).scatter_add_(1,ix,t.ones_like(ix,dtype=t.float64))
    samples.append(weights@byseed)
all_data=t.cat(samples,dim=0).reshape(-1,3,rows.shape[1])
assert t.allclose(all_data[:,0],all_data[:,1]+all_data[:,2])
gain=all_data[:,0,3]-all_data[:,0,4]
lines=[marker,'Exploratory only | see ADDENDUM.md sha256 '+sha('ADDENDUM.md')+' | locality.py sha256 '+sha('locality.py'),
       f'Event table checks PASS: H r {actual:.5f}, exact CDF-distance shuffle u {null:.5f}; all H balance contrasts match registered output.',
       'Group by current |C n101 - D n101| > 1e-10; H effects; 3000 paired whole-poem draws, 95% intervals. Only sign rates shown for full; remaining metrics held.']

def f(v,n=5):
    assert v.isfinite().all()
    lo,hi=v[1:].quantile(t.tensor([.025,.975],dtype=t.float64)).tolist()
    return f'{v[0]:.{n}f} [{lo:.{n}f}, {hi:.{n}f}]'
for k,label in enumerate(['all','changed','unchanged']):
    n,op,h_op,gross,left,ma,mb=all_data[:,k].T
    lines.extend([f'{label} sites {int(n[0])}: full opposed % {f(100*op/n,2)} held opposed % {f(100*h_op/n,2)}',
                  f'{label} held mean absolute pp: n97 {f(100*ma/n)} n101 {f(100*mb/n)} G {f(100*gross/n)} L {f(100*left/n)}',
                  f'{label} held r {f(left/gross)} share of held (G-L) % {f(100*(gross-left)/gain,2)}'])
assert f(100*all_data[:,0,1]/all_data[:,0,0],2) in text
assert f(all_data[:,0,4]/all_data[:,0,3]) in text
lines.append('End of post hoc description | no additional model run; primary verdict unchanged.')
section='\n'.join(lines)+'\n'
if marker not in text:
    with open('output.txt','a',encoding='utf8') as out:
        out.write('\n'+section)
else:
    assert text.endswith(section)
print(section)
