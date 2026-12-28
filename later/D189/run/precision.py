"""Post-run numerical precision check only, 2026-12-27. No altered verdict.
Run via dpy after analyze.py. The twins had an estimated p near the 0.05 bar.
Enumerate the same reference law without Monte Carlo, using already saved margins.
Also express headline fractions as percentages from unrounded bootstrap estimates.
"""
import csv, math, bisect, hashlib
from pathlib import Path
import torch as t

t.set_num_threads(1); t.set_default_dtype(t.float64)

def rows(path):
    with open(path) as f: return list(csv.DictReader(f,delimiter='\t'))

def subset(a):
    s=[0.0]
    for v in a: s+=[u+v for u in s]
    return sorted(s)

out=Path('output.txt'); initial=out.read_text()
assert 'D189 COMPLETE' in initial and 'POST-RUN PRECISION' not in initial
report=[]
def log(s): report.append(s); print(s)
log('POST-RUN PRECISION 2026-12-27 | numerical audit, not a new decision rule; registered results above stand.')
log('SHA256 precision.py '+hashlib.sha256(Path('precision.py').read_bytes()).hexdigest())
v=rows('vocab_pairs.tsv'); case=[r for r in v if float(r['twins.active'])>0]; assert len(case)==20
z=rows('summary.tsv'); summary={r['label']:r for r in z}
N=math.fsum(float(r['twins.n']) for r in v)
# Flipping a subset subtracts twice the subset sum. Count all nonpositive subset sums (ties included).
for metric in ('total','pp','nat','final','resid','residPP'):
    key='twins.qk.'+metric; u=[float(row[key])/N for row in case]
    assert abs(math.fsum(u)-float(summary[key]['obs']))<1e-10
    a,b=subset(u[:10]),subset(u[10:]); denom=len(a)*len(b)
    rank=sum(bisect.bisect_right(b,5e-12-x) for x in a)
    # Complemented signs should count negative and positive tails symmetrically.
    lo=sum(bisect.bisect_left(b,-5e-12-x) for x in a)
    assert rank-lo==1
    log('Exact %s one-sided rank %d/%d = %.6f (registered %.5f)'%(key,rank,denom,rank/denom,float(summary[key]['p_upper'])))
# Recover unrounded ratio CIs using the same whole-pair resamples, solely for formatting.
p=rows('page_pairs.tsv'); n=len(p)
idx=t.randint(n,(4000,n),generator=t.Generator().manual_seed(1892702))
weight=t.zeros(4000,n).scatter_add_(1,idx,t.ones_like(idx,dtype=t.float64)); del idx
cache={}
def sums(k):
    if k not in cache:
        x=t.tensor([float(r[k]) for r in p]); cache[k]=t.cat([x.sum().view(1),weight@x])
    return cache[k]
for panel in ['all','twins','strict']:
    for route in ['qk','pos']:
        root=panel+'.'+route+'.'
        for label,num,den in [('resid/total',root+'resid',root+'total'),('residPP/pp',root+'residPP',root+'pp'),('final/total',root+'final',root+'total'),('total/qk.total',root+'total',panel+'.qk.total'),('keep/base.total',panel+'.'+route+'_keep.total',root+'total'),('keep/base.final',panel+'.'+route+'_keep.final',root+'final')]:
            if route=='qk' and label=='total/qk.total' or num not in p[0]: continue
            vals=sums(num)/sums(den); lo,hi=vals[1:].quantile(t.tensor([.025,.975])).tolist()
            assert ('%-34s %+.5f [%+.5f, %+.5f]'%(root+label,vals[0],lo,hi)) in initial
            log('Percentage %-34s %.2f%% [%.2f%%, %.2f%%]'%(root+label,100*vals[0],100*lo,100*hi))
log('Erasure band -20% to +20% on both scales; D120 balanced 50:50, absolute magnitude not free-text frequency.')
log('POST-RUN precision checks PASS; registered verdict unchanged.')
with out.open('a') as fp: print('\n'.join(report),file=fp)
