"""Mechanical checks on D74 receipts. No model jobs here. Recount independently from the saved text and tables."""
import sys
sys.dont_write_bytecode=True
import csv, json, math, re, hashlib, itertools, statistics
from pathlib import Path
from contextlib import redirect_stdout
from collections import Counter

def check():
    out=Path('output.txt').read_text(); doc=Path('brief.md').read_text(); line=Path('index_line.txt').read_text()
    assert 'D74 COMPLETE; implementation gates PASS' in out and len(line.splitlines())==1
    assert all(x in doc for x in ['tags: [daughter-eim1, brief, runner-astra]','## Verified','## What it means','## Open questions'])
    if Path('followups.json').exists():
        proposals=json.loads(Path('followups.json').read_text()); assert len(proposals)<=2 and all(set(a)=={'title','goal'} for a in proposals)
    sources='core.py prepare.py est.py behavior.py paths.py atlas.py analyze.py explore.py EXPLORATION.md PREREG.md stock.txt calibration.txt cut.txt preflight.txt atlas.tsv writes.tsv contexts.tsv endings.tsv poem.txt'.split()
    weights=Path('~/Projects/daughter-eim1/weights/daughter-eim1/model.safetensors')
    for f in sources+[weights]:
        a=hashlib.sha256(Path(f).read_bytes()).hexdigest(); assert a in out, f
        print('receipt hash PASS',Path(f).name,a)
    def tsv(f):
        with open(f+'.tsv') as handle: return list(csv.DictReader(handle,delimiter='\t'))
    def poems(f):
        rr=Path(f+'.txt').read_text().splitlines(); assert all(len(s)==81 and s[0]=='~' and '＊' not in s for s in rr); return rr
    stock,cut,cal=map(poems,['stock','cut','calibration']); assert len(stock)==len(cut)==2048 and len(cal)==256
    for data in (stock,cut):
        # Include prompt-start bigrams but never predict from the last generated token.
        di=statistics.mean(len({s[t:t+2] for t in range(80)})/80 for s in data)
        ai=sum(s.count('愛你') for s in data); denom=sum(s[:-1].count('愛') for s in data)
        l=sum(s[:-1].count('愛你。') for s in data); close=sum(s.count('愛你。~') for s in data)
        for x in [di,ai/len(data),ai/denom,close/l]: assert f'{x:.5f}' in out
        print('recount distinct 愛你 你|愛 ~|愛你。',*[f'{x:.5f}' for x in [di,ai/len(data),ai/denom,close/l]])
    rows=tsv('endings'); assert len(rows)==sum(s[:-1].count('愛你。') for s in stock)
    # Reconstruct outer-game credit by explicitly walking the 24 orders (not subset weights).
    credits=[]; err=0; sites=set(); named=['L0H0','L0H1','L1H0','L1H1']
    for z in rows:
        i,t,j,d=[int(z[k]) for k in ('seed','t','donor_seed','donor_t')]
        assert stock[i-7400001][t-2:t+1]=='愛你。' and cal[j-7403001][d-2:d+1]==z['ending']+'。' and z['ending']!='愛你'
        sites.add((i,t)); f=[float(z['f'+str(k)]) for k in range(16)]
        credit=[0.]*4
        for order in itertools.permutations(range(4)):
            mask=0
            for h in order:
                new=mask|(1<<h); credit[h]+=(f[new]-f[mask])/24; mask=new
        credits.append(credit[2]); inner=sum(float(z[k]) for k in ['V2(愛)','V1(你)','ownK2','shiftK2','ownK1','shiftK1'])
        err=max(err,abs(credit[2]-inner),max(abs(float(z[k])-credit[i]) for i,k in enumerate(named)))
    assert len(sites)==len(rows) and err<1e-7 and f'{statistics.mean(credits):.5f}' in out
    print('all endpoints and 24 orders from rounded table',len(sites),'largest absolute discrepancy',err)
    query=tsv('atlas'); write=tsv('writes'); context=tsv('contexts'); assert len(query)==len(write)==384
    counts=Counter(''.join(s[:-1] for s in stock)); actual=Counter(''.join(s[1:] for s in stock)); alternative=Counter(''.join(s[1:] for s in cut))
    for q,v in zip(query,write):
        assert q['query']==v['next'] and int(q['n'])==counts[q['query']]
        assert abs(float(v['free_stock'])*2048-actual[v['next']])<1e-4
        assert abs(float(v['free_cut'])*2048-alternative[v['next']])<1e-4
        if int(q['n']): assert abs(sum(float(q[name]) for name in ['lag0','lag1','lag2','lag3-5','lag6-10','lag11+'])-1)<1e-7
    assert sum(int(z['n']) for z in query)==2048*80
    avg=lambda key:sum(float(z[key])*int(z['n']) for z in query if int(z['n']))/(2048*80)
    for k in ('zero','shVoc','grandMean','queryMean','pRepeat','tvZero'):
        assert abs(avg(k)-float(context[0][k]))<1e-7 and f'{avg(k):.5f}' in out
        print('from query table',k,f'{avg(k):.5f}')
    assert abs(sum(float(z['d_mean_p']) for z in write))<1e-7 and abs(sum(float(z['mean_abs_dp']) for z in write)*.5-avg('tvZero'))<1e-7
    # Reconstruct lengths and eligibility directly with strings.
    marks='~。，？！⏎␣'; eligible=0
    for s in stock:
        prev=0
        for i,c in enumerate(s[:-1]):
            if c=='。' and 3<=i-prev-1<=5: eligible+=1
            if c in marks: prev=i
    assert f'eligible {eligible} sites' in out
    print('H2 eligibility',eligible,'context and mass checks PASS')
    for name,text in [('brief',doc),('index',line)]:
        tokens=re.findall(r'(?<![A-Za-z])[-+]?\d+(?:\.\d+)?(?:e[+-]?\d+)?%?',text)
        missing={z for z in tokens if z not in out}
        print(name,'numeric literals',len(tokens),'missing',sorted(missing)); assert not missing
    print('ALL PASS')
if __name__=='__main__':
    with open('verify.txt','w') as f,redirect_stdout(f): check()
