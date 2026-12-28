"""Pure file arithmetic checks; no model or inference. Use dpy test_tables.py."""
import sys
sys.dont_write_bytecode=True
import csv, json, gzip, math, itertools, hashlib
from pathlib import Path
from collections import defaultdict

def table(name):
    with open(name+'.tsv',encoding='utf8') as f: return list(csv.DictReader(f,delimiter='\t'))
def avg(values):
    vals=list(values); return math.fsum(vals)/len(vals)
def equal(a,b,eps=2e-9):
    assert abs(a-b)<eps,(a,b)
with gzip.open('new.jsonl.gz','rt',encoding='utf8') as f: corpus=[json.loads(r) for r in f]
meta=json.loads(Path('ready.json').read_text())
assert len(corpus)==meta['count']==14400
actual=[(seed,s.index('疼'),s.split('疼')[0]+'疼') for seed,s in corpus if '疼' in s]
assert actual==[(int(r['seed']),int(r['position']),json.loads(r['prefix_JSON'])) for r in table('prefixes')]
keys={s for s,k,_ in actual if k<80}
rows=defaultdict(dict)
for v in table('sites'):
    if int(v['primary']):
        k=(v['mode'],v['cut']); s=int(v['seed']); assert s not in rows[k] and s in keys
        rows[k][s]={a:float(b) for a,b in v.items() if a not in ['mode','cut']}
        x=rows[k][s]; equal(x['TV'],x['P']+x['C']+abs(x['D'])); equal(x['B'],abs(x['D']))
        equal(x['Pmin'],max(x['P']-x['C'],0))
        equal(x['D'],x['intoP']-x['outP'])
expected={'none'}|{','.join(map(str,c)) for n in [1,2,3] for c in itertools.combinations([10,11,31,45,79,87],n)}
sums={(r['mode'],r['cut']):r for r in table('subsets')}
assert set(rows)==set(sums)==set(itertools.product(('ON','OFF'),expected))
for (mode,cut),sites in rows.items():
    assert sites.keys()==keys
    for s,r in sites.items(): equal(r['D'],r['PERSON%']-rows[mode,'none'][s]['PERSON%'])
    result=sums[mode,cut]
    for field in ['TV','P','C','B','D','intoP','outP','Pmin','d你','d我','PERSON%']:
        equal(float(result[field]),avg(x[field] for x in sites.values()))
    equal(float(result['cancel']),float(result['B'])-abs(float(result['D'])))
    if cut!='none':
        for field in ['P','C','B','absD','cancel','Pmin']: equal(float(result[field+'%']),100*float(result[field])/float(result['TV']))
log=Path('output.txt').read_text()
for mode in ['ON','OFF']:
    tgt=rows[mode,'31,45,87']; mean=lambda key:avg(x[key] for x in tgt.values())
    gains={r['char']:r for r in table('characters') if r['mode']==mode}
    assert len(gains)==384
    for r in gains.values():
        equal(float(r['gross_gain_pp'])-float(r['gross_loss_pp']),float(r['net_pp']))
        equal(float(r['net_pp']),float(r['triple_pct'])-float(r['base_pct']))
    equal(math.fsum(float(r['gross_gain_pp']) for r in gains.values()),mean('TV'))
    equal(math.fsum(float(r['gross_loss_pp']) for r in gains.values()),mean('TV'))
    equal(math.fsum(float(r['net_pp']) for r in gains.values() if int(r['in_P'])),mean('D'))
    for a,b in [('P','intoP'),('C','outP')]:
        equal(math.fsum(float(r['gross_gain_pp']) for r in gains.values() if int(r['in_P'])==(a=='P')),mean(a)+mean(b))
    print('recomputed',mode,len(tgt),'TV P C B D cancel P%:',*[f'{v:.6f}' for v in [mean('TV'),mean('P'),mean('C'),mean('B'),mean('D'),mean('B')-abs(mean('D')),100*mean('P')/mean('TV')]])
    for k in ['TV','P','C','B','Pmin']:
        assert f'HURT {mode} {k} {mean(k):.3f} [' in log
    assert f"HURT {mode} D {mean('D'):+.3f} [" in log
    assert f"HURT {mode} P% {100*mean('P')/mean('TV'):.3f} [" in log
    residual=avg(tgt[s]['D']-sum(rows[mode,c][s]['D'] for c in ['31','45','87']) for s in keys)
    assert f'NONADDITIVE {mode} actual - sum D {residual:+.3f} [' in log
    print('same-site triple minus singles',mode,f'{residual:+.6f}')
    print('largest losses by negative net outside PERSON',mode,sorted([(float(r['net_pp']),c) for c,r in gains.items() if not int(r['in_P'])])[:3])
    print('largest gross loss outside PERSON',mode,max((float(r['gross_loss_pp']),c) for c,r in gains.items() if not int(r['in_P'])))
for fn in ['prefixes.tsv','subsets.tsv','sites.tsv','characters.tsv','PREREG.md','analyze.py','prepare.py']:
    assert hashlib.sha256(Path(fn).read_bytes()).hexdigest() in log
print('PASS: seed-ordered first prefixes, full grid, paired site identities, aggregate tables, character totals, headline text, recorded hashes.')
