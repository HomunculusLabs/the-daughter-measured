"""Receipt and table invariants, without loading the model. Run via campaign dpy."""
import csv, hashlib, json, re
from pathlib import Path
from collections import Counter

def sha(path): return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def tsv(name):
    with open(name,encoding='utf8',newline='') as f: return list(csv.DictReader(f,delimiter='\t'))

def run():
    out=Path('output.txt').read_text()
    assert out.endswith('GATES PASS\n')
    assert sha('PREREG.md') in out and sha('analyze.py') in out
    wt=sha('~/Projects/daughter-eim1/weights/daughter-eim1/model.safetensors')
    assert wt=='7a1e5c2a1074104870392f6f1f6995eb4e647aa276b9835d286857a66c36ba90' and out.count(wt)==2
    for name,n,h in re.findall(r'^TABLE (\S+) rows (\d+) sha256 (\w+)$',out,re.M):
        assert len(tsv(name))==int(n) and h==sha(name)
        print('checked digest/count',name,n)
    assert len(Path('index_line.txt').read_text().splitlines())==1
    brief=Path('brief.md').read_text()
    assert brief.startswith('---\ntags: [daughter-eim1, brief, runner-astra]\n---\n# D138')
    assert all(brief.count(sec)==1 for sec in ['## Verified','## What it means','## Open questions'])
    assert len(json.loads(Path('followups.json').read_text()))<=2
    for name in ['brief.md','index_line.txt','followups.json']:
        values=re.findall(r'[+-]?\d+(?:\.\d+)?(?:e[-+]?\d+)?',Path(name).read_text())
        missing=[v for v in values if not re.search(r'(?<![0-9.])'+re.escape(v)+r'(?!\d|\.\d)',out)]
        print(name,'numeric occurrences',len(values),'unmatched',missing)
        assert not missing
    controls=tsv('controls.tsv'); motifs=set(r['unit'] for r in controls)
    assert len(controls)==380 and len(motifs)==123
    assert len(set(r['prompt'] for r in controls))==380
    cells=[d for d in tsv('grid.tsv') if d['unit'] in motifs]
    assert len(cells)==27712 and all(float(d['gap'])>0 and d['win']==d['want'] for d in cells)
    assert sum(d['want']=='~' for d in cells)==3840
    assert all(0==int(r['off_miss']) and float(r['min_on'])>0 for r in controls)
    rows=tsv('pairs.tsv'); trace=tsv('free.tsv'); seam=tsv('seams.tsv')
    for a,p,f0,n in [('~喚',7,4,197),('~知',10,4,1)]:
        focus=[r for r in rows if r['prompt']==a]
        assert len(focus)==p*64
        assert all(r['want']==r['unit'][(int(r['L'])+int(r['r']))%p] for r in focus)
        mark=[z for z in focus if z['want']=='~']; assert len(mark)==64
        bad=[z for z in focus if z['win']!=z['want']]
        assert all(z['want']=='~' and z['win']==a[1] for z in bad)
        assert len(bad)==(1 if p==7 else 64)
        assert all(float(z['v'])>0>float(z['c']) and (float(z['D'])<0)==(z['win']!=z['want']) for z in mark)
        for z in focus:
            g,v,c,D=[float(z[k]) for k in ('g','v','c','D')]
            assert abs((1-g)*v+g*c-D)<1e-12
        # Simulate the schedule by updating the current page strings, not modular block indexing.
        G={(r['unit']*130)[int(r['r']):int(r['r'])+int(r['L'])]:r for r in focus}
        assert len(G)==len(focus)
        waits=[]
        for r in range(p):
            page=(focus[0]['unit']*130)[r:r+65]; seen=set()
            while page not in seen:
                z=G[page]
                if z['want']!=z['win']: break
                seen.add(page)
                page=(page[-64:] if len(page)==128 else page)+z['win']
            else: raise AssertionError('unexpected cycle')
            waits.append(len(seen))
        assert waits[f0]==n and ','.join(map(str,waits)) in out
        tr=[z for z in trace if z['prompt']==a]
        assert next(i for i,x in enumerate(tr) if x['chosen']!=x['expected'])==n
        pos=[int(x['next_generated']) for x in tr[n:] if x['chosen']=='~']
        assert ','.join(map(str,pos)) in out
        for cond in ('S','F'):
            Z=[x for x in seam if x['condition']==cond and x['prompt']==a]
            if p==10 and cond=='S': assert not Z; continue
            assert len(Z)==p and len(set(x['recent'] for x in Z))==1
            assert all(Counter(x['left'])==Counter(Z[0]['left']) for x in Z)
            assert sum(x['win']=='~' for x in Z[1:])==({'F':3,'S':6}[cond] if p==7 else 0)
        print('page simulation',a,'waits',waits,'miss L',tr[n]['L'],'later mark positions',pos)
    print('All receipt and table checks passed; weights unchanged',wt)

if __name__=='__main__': run()
