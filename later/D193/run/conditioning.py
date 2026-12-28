"""D193 post-hoc support check. Run from the same directory, after analyze.py.
No model calls: arithmetic on saved per-history weights and potential g only.
"""
import sys
sys.dont_write_bytecode = True
import csv
from pathlib import Path
from collections import defaultdict
from statistics import fmean
from hashlib import sha256
from math import fsum

assert Path.cwd() == Path(__file__).resolve().parent
base = Path('output.txt').read_bytes()
primary = base.decode('utf-8')
assert 'PASS: stock checks' in primary and 'POST HOC' not in primary
trace_hash = sha256(Path('trace.tsv').read_bytes()).hexdigest()
assert trace_hash in primary
with Path('trace.tsv').open(encoding='utf-8',newline='') as f:
    data = [r for r in csv.DictReader(f,delimiter='\t') if r['primary']=='1']
for r in data:
    for k in ('on','voc','shuf','swap','AA','AB','H'):
        r[k] = float(r[k])
    assert abs((r['AA']+r['AB'])/2-r['H'])<1e-12


def strata(rows,more=()):
    out = defaultdict(list)
    for r in rows:
        out[tuple(r[k] for k in ('X','gap')+more)].append(r)
    return list(out.values())


def gap(group,policy='on'):
    # Independent ratio calculation. Unrounded stored probabilities, not samples.
    pm = fsum(r[policy] for r in group)
    pn = fsum(1-r[policy] for r in group)
    return fsum(r['H']*(r[policy]/pm-(1-r[policy])/pn) for r in group)


def std(groups,policy='on'):
    return 100*fsum(len(c)*gap(c,policy) for c in groups)/sum(map(len,groups))


def split(groups,more):
    # Law of total covariance conditional on each outer stratum; normalize once.
    count = sum(map(len,groups))
    within = between = 0.
    for c in groups:
        u = fmean(r['on'] for r in c)
        h = fmean(r['H'] for r in c)
        mult = 100/(u*(1-u)*count)
        for f in strata(c,more):
            uf = fmean(r['on'] for r in f)
            hf = fmean(r['H'] for r in f)
            within += mult*fsum((r['on']-uf)*(r['H']-hf) for r in f)
            between += mult*len(f)*(uf-u)*(hf-h)
    assert abs(within+between-std(groups))<1e-10
    return within,between


checks = [(k,std(strata(data),k)) for k in ('on','voc','shuf')]
for k,val in checks:
    assert f'{"S_"+k:20s} {val:+.4f} ' in primary
out = ['','POST HOC descriptive support check only (POSTHOC.md, conditioning.py). No change to registered findings.',
       'Base output SHA256 '+sha256(base).hexdigest(),
       'Conditioning on the SAME seeds before and after adding A or q. Values in percentage points.',
       'Original retained N=%d '%len(data)+' '.join(f'S_{k}={val:+.4f}' for k,val in checks)]
for more in [('A',),('q',)]:
    fine = [c for c in strata(data,more) if len(c)>=4]
    kept = [r for c in fine for r in c]
    coarse = strata(kept)
    w,b = split(coarse,more)
    inner = std(fine)
    assert f'N {len(kept)} S_on={inner:+.4f}' in primary
    mixed = sum(len(c) for c in coarse if len(strata(c,more))>1)
    out.append(f'add {more[0]}: N={len(kept)} outer cells={len(coarse)} inner cells={len(fine)} seeds in outer cells with multiple inner groups={mixed}')
    for k in ('on','voc','shuf'):
        out.append(f'  S_{k} same support: cue+gap {std(coarse,k):+.4f} vs cue+gap+{more[0]} {std(fine,k):+.4f}')
    out.append(f'  S_on covariance split, fixed cue+gap denominators: within {more[0]} {w:+.4f}, between {more[0]} {b:+.4f}, sum {w+b:+.4f}')
out.append('Finite-sample split, affected by noisy inner means. Within is not the re-normalized inner gap. Same-support arithmetic PASS.')
text = '\n'.join(out)+'\n'
with Path('output.txt').open('a',encoding='utf-8') as f:
    f.write(text)
print(text,end='')
