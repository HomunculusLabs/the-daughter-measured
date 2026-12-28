"""Cheap readback from the saved margins without torch. Run via dpy after writing brief/index."""
import csv, math, re, hashlib
from pathlib import Path

def table(path):
    with open(path) as f: return list(csv.DictReader(f,delimiter='\t'))
def columns(rows):
    return {key:math.fsum(float(r[key]) for r in rows) for key in rows[0] if key!='id'}

def close(a,b):
    assert math.isclose(a,b,abs_tol=1e-7,rel_tol=1e-10),(a,b)

p=table('page_pairs.tsv'); v=table('vocab_pairs.tsv'); matches=table('matches.tsv')
assert [r['id'] for r in v]==[r['a']+r['b'] for r in matches]
assert len(p)==1536 and len(v)==56 and len(Path('fresh.txt').read_text().splitlines())==2*len(p)
a,b=columns(p),columns(v)
for k in b: close(a[k],b[k])
for r,m in zip(v,matches):
    if m['extra_bit']=='-':
        assert r['all.n']==r['twins.n']
        for key in r:
            if key.endswith('.tags'): assert float(r[key])==0
    else: assert float(r['twins.n'])==0
    if m['f_a']==m['f_b']:
        assert float(r['all.active'])==0
        assert not any(float(s) for k,s in r.items() if k.endswith(('.total','.resid','.pp')))
print('PASS margins, tag cancellation and equal-final neutral pairs;',len(b),'common columns')
summary=table('summary.tsv')
for row in summary:
    panel,route,metric=row['label'].split('.')
    def parts(rt):
        key=panel+'.'+rt+'.'
        if metric.startswith('without_'): return a[key+'total']-a[key+metric[8:]]
        return a[key+metric]
    terms=route.split('-'); z=parts(terms[0])-(parts(terms[1]) if len(terms)==2 else 0)
    close(float(row['obs']),z/a[panel+'.n'])
    assert float(row['lo'])<=float(row['hi'])
print('PASS independently recombined summary means:',len(summary))
out=Path('output.txt').read_text()
assert 'D189 COMPLETE' in out and 'GATES PASS' in out
for f in ['PREREG.md','analyze.py','stats189.py','fresh.txt','page_pairs.tsv','vocab_pairs.tsv','poem.txt','matches.tsv']:
    assert hashlib.sha256(Path(f).read_bytes()).hexdigest() in out,f
print('PASS output hash readback')
for f in ['brief.md','index_line.txt']:
    text=Path(f).read_text()
    if f=='brief.md':
        assert text.startswith('---\ntags: [daughter-eim1, brief, runner-astra]\n---\n# D189')
        assert all(h in text for h in ['## Verified','## What it means','## Open questions'])
    else: assert len(text.splitlines())==1
    nums=re.findall(r'[+-]?\d+(?:\.\d+)?(?:e[+-]?\d+)?',text)
    missing=[num for num in nums if num not in out]
    print(f,len(nums),'numeric strings; absent:',missing); assert not missing
print('PASS local receipt checks')
