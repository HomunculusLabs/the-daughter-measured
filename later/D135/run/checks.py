"""Local receipt invariants only, no model import or writes. Run: dpy checks.py"""
import sys
sys.dont_write_bytecode=True
from pathlib import Path
from collections import Counter,defaultdict
import gzip,csv,re,json,hashlib,math,statistics

def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()

def sg(x):return (x>0)-(x<0)

out=Path('output.txt').read_text()
assert out.endswith('DONE\n') and 'all numerical gates PASS' in out
assert len(Path('index_line.txt').read_text().splitlines())==1
brief=Path('brief.md').read_text()
assert brief.startswith('---\ntags: [daughter-eim1, brief, runner-astra]\n---\n# D135')
assert [q for q in brief.splitlines() if q.startswith('## ')]==['## Verified','## What it means','## Open questions']
follow=json.loads(Path('followups.json').read_text())
assert len(follow)<=2 and all(set(d)=={'title','goal'} for d in follow)
for path in ('brief.md','index_line.txt','followups.json'):
    txt=Path(path).read_text()
    nums=re.findall(r'(?:D)?[+-]?\d+(?:\.\d+)?(?:e[+-]?\d+)?',txt)
    missing=[x for x in nums if x not in out]
    print(path,'number tokens',len(nums),'missing',missing)
    assert not missing
for f in ('PREREG.md','analyze.py','fixed.tsv.gz','natural.tsv.gz','poem.txt'):
    assert sha(f) in out,f
print('logged artifact digests match')
for panel in ('fixed','natural'):
    by_seed=defaultdict(set); scores=defaultdict(list); count=Counter(); maxerr=0.
    with gzip.open(panel+'.tsv.gz','rt',encoding='utf-8') as fp:
        for r in csv.DictReader(fp,delimiter='\t'):
            kind=r['kind']; count[kind]+=1
            s=r['prefix'];a=r['A'];x=r['Xold'];y=r['Ynew']
            seed,t,j,k=(int(r[n]) for n in ('seed','t','j','k'))
            assert len(s)==t+1 and [i for i,w in enumerate(s) if w==a]==[j-1,k-1,t]
            assert (s[j],s[k])==(x,y)
            c,d,p=[float(r[z+'_o'])-float(r[z+'_n']) for z in 'CDP']
            raw,sc,sd=[float(r[f]) for f in ('logCopyOdds','swapC_logOdds','swapD_logOdds')]
            maxerr=max(maxerr,abs(raw-(p+c+d)),abs(sc-(p-c+d)),abs(sd-(p+c-d)))
            if kind not in ('N1','F+','F-'):continue
            assert len({a,x,y})==3 and s.count(x)==s.count(y)==1
            assert all('\u4e00'<=ch<='\u9fff' for ch in (a,x,y))
            by_seed[seed].add((t-j,t-k,kind))
            v=sg(float(r['logPv_o'])-float(r['logPv_n']))
            assert v!=0
            measures=dict(AC=c*v, AD=d*v, AL=(raw-p)*v, leadC=(c-d)*v,
                          hitC=c*v>0, hitD=d*v>0, flipC=(raw-p)*(sc-p)<0,flipD=(raw-p)*(sd-p)<0,
                          rawFlipC=raw*sc<0,rawFlipD=raw*sd<0)
            for label,offset in [('L',raw-p),('SwapC',sc-p),('SwapD',sd-p),('Raw',raw),('RawSwapC',sc),('RawSwapD',sd)]:
                measures['fav'+label]=1/(1+math.exp(-v*offset))
            for label,value in measures.items():scores[label].append(value)
    if panel=='fixed':
        assert all(z=={(j,k,s) for j in (24,40) for k in (4,12) for s in ('F+','F-')} for z in by_seed.values())
    for label,values in scores.items():
        needle=f'{panel} {label} {statistics.fmean(values):.5f} ['
        assert needle in out,needle
    assert maxerr<1e-9 and f'PRIMARY {panel} n {len(scores["AC"])} source clusters {len(by_seed)}' in out
    print(panel,'row digests and mean checks',len(scores),'max absolute log-odds residual',maxerr,'rows',dict(count))
print('receipt checks PASS')
