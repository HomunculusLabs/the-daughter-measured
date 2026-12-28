"""Local receipt / formatting checks only. dpy receipts.py. No model calls."""
from pathlib import Path
import hashlib, json, re, csv, math, statistics, itertools

def sha(n): return hashlib.sha256(Path(n).read_bytes()).hexdigest()
log=Path('output.txt').read_text()
lock, end=[s.split()[1:] for s in log.splitlines() if s.startswith(('FORECAST_LOCK ','FORECAST_END '))]
assert lock==end==[sha(k) for k in ('forecast.tsv','PREREG.md','analyze.py')]
assert sha('outcomes.tsv') in log
assert log.count(sha('~/Projects/daughter-eim1/weights/daughter-eim1/model.safetensors'))==2
for path in ['brief.md','index_line.txt','followups.json']:
    txt=Path(path).read_text()
    if path=='brief.md':
        assert txt.startswith('---\ntags: [daughter-eim1, brief, runner-astra]\n---\n# D194')
        assert re.findall('^## (.*)',txt,re.M)==['Verified','What it means','Open questions']
    if path=='index_line.txt': assert len(txt.splitlines())==1
    if path=='followups.json':
        items=json.loads(txt); assert 0<len(items)<=2 and all(set(x)=={'title','goal'} for x in items)
    nums=re.findall(r'[+-]?\d+(?:\.\d+)?(?:e[+-]?\d+)?',txt)
    missing=[x for x in nums if x not in log]
    print(path,len(nums),'numeric occurrences, missing:',missing)
    assert not missing

# Read back numeric tables independently of tensor storage, redo gate and
# shuffled predictions from A/B pairs and recompute the key comparisons.
mean=statistics.fmean
panels={p:[] for p in ['main','short','long']}
with open('forecast.tsv') as f,open('outcomes.tsv') as o:
    for a,b in zip(csv.DictReader(f,delimiter='\t'),csv.DictReader(o,delimiter='\t'),strict=True):
        assert all(a[k]==b[k] for k in ['seed','base_json','AB','panel','p','q','i','j'])
        def col(row,k,n): return [float(row[f'{k}_{j}']) for j in range(n)]
        bids=col(a,'table',8)
        obs=col(b,'g',4)
        for g,s,v in zip(obs,col(b,'S',4),col(b,'V',4)):
            assert abs(g-s/(s+v))<1e-12
        y=[100*(obs[j]-obs[j+2]) for j in [0,1]]
        pred=[]
        for u,p in enumerate(itertools.permutations(range(4))):
            gates=[]
            for word in ['AABB','BBAA','BAAB','ABBA']:
                S=float(a['bg'])+sum(bids[2*i+int(c=='B')] for c,i in zip(word,p))
                gates.append(S/(S+float(a['Vbar'])))
            d=[100*(gates[j]-gates[j+2]) for j in [0,1]]
            assert all(abs(d[j]-float(a[f'd_{2*u+j}']))<1e-10 for j in [0,1])
            pred.append(d)
        err=mean(y)-mean(pred[0]); mae=abs(err)
        skill=mean(abs(mean(y)-mean(v)) for v in pred)
        keys=mean(map(abs,col(b,'pct_K_late',2)))
        both=100*int(all(z*w>0 for z,w in zip(y,pred[0])))
        for j in [0,1]:
            reco=sum(float(b[f'gate_{k}_{j}']) for k in ['Q','K','QxK','V','baseline'])
            assert abs(reco-(y[j]-pred[0][j]))<1e-10
        panels[a['panel']].append((int(a['seed']),mean(y),mean(pred[0]),err,mae,skill,keys,both))
for panel,rows in panels.items():
    vals=[f'{mean(z):.6f}' for z in list(zip(*rows))[1:]]
    print(panel,len(rows),'actual pred err mae shuffle lateK_abs bothcorrect',*vals)
    assert all(x in log for x in vals)
assert [x[0] for x in panels['short']]==[x[0] for x in panels['long']]
for j in (3,4,6):
    delta=mean(y[j]-x[j] for x,y in zip(panels['short'],panels['long']))
    assert f'{delta:+.6f}' in log
    print('long-short',j,f'{delta:+.6f}')
print('PASS: headline receipts, held-out lock and output IDs, layouts mapped to all forecasts, gate arithmetic and paired summaries.')
