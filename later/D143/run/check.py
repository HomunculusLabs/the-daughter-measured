"""Local consistency tests; use dpy check.py after writing the brief. Not a review verdict."""
import sys
sys.dont_write_bytecode=True
from pathlib import Path
from collections import defaultdict
import math, csv, gzip, re, hashlib, json

log=Path('output.txt').read_text()
assert 'DONE D143' in log and 'FAIL' not in log
for piece in ('PREREG.md','sample.py','analyze.py','blocks.tsv.gz','poem.txt'):
    digest=hashlib.sha256(Path(piece).read_bytes()).hexdigest()
    assert digest in log or (piece=='PREREG.md' and hashlib.sha256(Path(piece).read_bytes().split(b'None at registration.\n')[0]+b'None at registration.\n').hexdigest() in log)
# Reconstruct point-estimate arithmetic from the flat export, no model or tensor code.
n=json.loads(Path('sampling.json').read_text())['n']; matched=0
rows=defaultdict(list); label='春夏秋冬'; seen=set()
with gzip.open('blocks.tsv.gz','rt') as fp:
    for item in csv.DictReader(fp,delimiter='\t'):
        arm,seed,f,p,c=(item[x] for x in ('design','seed','frame','pointer','cue'))
        j=int(seed)-143270001-1000*int(f)
        assert j in range(n if arm=='free' else min(n,64))
        assert item['donor']==('-' if arm=='free' else label[j%4])
        k=(arm,seed,p,c); assert k not in seen; seen.add(k)
        for a,w in enumerate('花聲'):
            def num(q): return float(item[w+'.'+q])
            def near(x,y): assert math.isclose(x,y,rel_tol=1e-10,abs_tol=1.e-10)
            near(num('L'),num('firsthalf')+num('secondhalf'))
            near(num('B_late_total_mass'),sum(num('B_late_'+s) for s in ['first_mass','pre40_repeat','new_repeat']))
            near(num('D_draw'),num('FN'[a]+'_first_draw'))
            near(num('rel41'),num('FN'[a]+'_h41'))
            near(num('early')+num('eligible'),1)
            assert num('FN'[a]+'_early_draw')==0 and 0<=num('rel41')<=num('L')+1e-12<=1+1e-12
            if arm=='free': near(num('L')*num('eligible'),num('B_weighted'))
            for name in ('L','rel41'):
                rows[arm,p,c,w,name].append(num(name))
        matched+=1
assert matched==8*8*(n+min(n,64))
for a in ('free','shared'):
    for p in ('ON','OFF'):
        for w in '花聲':
            line=next(l for l in log.splitlines() if l.startswith(f'{a} {p} {w}: window'))
            for key,d in [('L',3),('rel41',5)]:
                vals=[100*math.fsum(rows[a,p,c,w,key])/len(rows[a,p,c,w,key]) for c in label]
                assert f'{vals[0]-math.fsum(vals[1:])/3:+.{d}f}' in line,line
print('PASS block export arithmetic & decision lines',matched,'rows')
for path in ('brief.md','index_line.txt'):
    txt=Path(path).read_text()
    if path=='brief.md':
        assert txt.startswith('---\ntags: [daughter-eim1, brief, runner-astra]\n---\n# ')
        assert all('\n## '+s+'\n' in txt for s in ('Verified','What it means','Open questions'))
    else: assert len(txt.splitlines())==1
    tok=re.findall(r'[+\-]?\d+(?:[.,]\d+)*(?:[eE][+\-]?\d+)?',txt)
    missing=[s for s in tok if s not in log]
    print(path,len(tok),'numeric references; missing',missing)
    assert not missing
