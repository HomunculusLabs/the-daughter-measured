"""Run via dpy after analyze.py. Stored-text validation plus the cue-overlap sensitivity check."""
from pathlib import Path
import hashlib, math, re, sys, json, io
from collections import defaultdict, Counter
from statistics import mean, variance
from contextlib import redirect_stdout
sys.dont_write_bytecode=True

def sha(path): return hashlib.sha256(Path(path).read_bytes()).hexdigest()
marker='\nD149 CUE OVERLAP SUPPLEMENT'
base=Path('output.txt').read_text().split(marker)[0]
assert 'GATES PASS;' in base and 'VERDICT REGISTERED' in base
for f in ('PREREG.md','analyze.py','prefixes.jsonl','tails-period.jsonl','tails-question.jsonl'):
    assert sha(f) in base,f
assert sha('SUPPLEMENT.md')=='d6a15c13fb057ff2f0647d70146efe974f06e9251518f53b78e58456e9ffacb5'
assert hashlib.sha256(Path('PREREG.md').read_bytes().split(b'\n## Run note')[0]).hexdigest()=='c51d8063a55dfcc84c2571ddff03c30f19eb0c2ab410615ff9b1b4aade3f009b'

def last(txt):
    assert 1<=len(txt)<=16 and '＊' not in txt
    lines=re.split(r'[。？！~，\n]',txt.replace(' ',''))
    full=[s for s in lines[:-1] if s]
    if full:
        assert len(full)==1 and lines[-1]==''
        return full[0][-1]
    assert len(txt)==16
    return ''

def read(name,sign):
    cells=defaultdict(list); check=defaultdict(Counter); steps=0; seen=set()
    for line in open(name):
        r=json.loads(line); g=r['group']; c=r['page'][-1]
        assert r['page'] not in seen; seen.add(r['page']); assert len(r['tails'])==3
        k=16 if sign=='。' else 6
        arms=[[last(tx) for tx in z] for z in r['tails']]; assert all(len(z)==k for z in arms)
        steps+=sum(map(len,arms))
        for ix,idx in enumerate((0,3)):
            N=sum(len(rep[idx]) for rep in r['tails']); hits=sum((sign+rep[idx][:-1]).count(c) for rep in r['tails'])
            assert [N,hits]==r['diag'][ix][:2]
        for ep,yes in [('M',{'嗎'}),('O',{'呢','誰'})]:
            counts=[sum(w in yes for w in arm) for arm in zip(*arms)]
            for which in [g,'pool']: check[which,ep].update(dict(enumerate(counts)))
            if k!=16: continue
            a,b,c1,d,e,f,u,v,h,j,l,m,ak,bk,ck,dk=counts
            # Express all contrasts as a linear combination of counts before rescaling.
            cc=(a-b+c1-d)/2; ii=a-d-cc; gg=(a-b+c1-d+h-j+l-m)/4; cutoff=(ak-bk+ck-dk)/2
            cells[g,c,ep].append({key:100*val/3 for key,val in dict(C=cc,I=ii,F=e-f,G=gg,match_margin=gg-cc/2,cut_margin=cc/2-cutoff).items()})
    for (g,ep),counts in check.items():
        row=next(x for x in base.splitlines() if x.startswith(f'{g}{sign} {ep} ') and '%(' in x)
        numbers=list(map(int,re.findall(r'%\((\d+)\)',row)))
        assert numbers==[counts[i] for i in range(k)],(row,counts)
    print('TEXT CHECK',name,'distinct pages',len(seen),'continuations',steps,'regex parser complete/miss, match opportunities and all main endpoint counts PASS')
    return cells

def weighted(parts,k):
    tot=sum(w for w,items in parts)
    mus=[]; vs=[]
    for w,items in parts:
        x=[v[k] for v in items]; mus.append(w/tot*mean(x)); vs.append((w/tot)**2*variance(x)/len(items))
    return sum(mus),math.sqrt(sum(vs))

def disp(x,z=1.96):
    m,s=x
    return '%+.3f [%+.3f, %+.3f]'%(m,m-z*s,m+z*s)

def diff(a,b): return (a[0]-b[0],math.hypot(a[1],b[1]))

def analyze():
    print(marker,'2026-12-27; registered outcomes unchanged. SUPPLEMENT.md sha256',sha('SUPPLEMENT.md'),'supplement.py',sha('supplement.py'))
    cells=read('tails-period.jsonl','。'); read('tails-question.jsonl','？')
    cues=sorted({c for g,c,k in cells}); common=[c for c in cues if min(len(cells[g,c,'M']) for g in 'AN')>=10]
    weights={c:min(len(cells[g,c,'M']) for g in 'AN') for c in common}
    print('Pooled family checks from raw text, prefix averaging, fixed equal stratum weights')
    for ep in 'MO':
        parts=[(1,[x for c in cues for x in cells[g,c,ep]]) for g in 'AN']
        for k in (['C','I','F','match_margin','cut_margin'] if ep=='M' else ['C','I','F']):
            term=k+'_'+ep+' pp family95 '+disp(weighted(parts,k),2.74)
            assert term in base,term
    print('All eight main interval checks PASS')
    print('Overlapping cue counts A/N (>=10 each) and fixed weights:',[(c,len(cells['A',c,'M']),len(cells['N',c,'M']),weights[c]) for c in common])
    print('Common cues',len(common),'total min weight',sum(weights.values()),'pages A',sum(len(cells['A',c,'M']) for c in common),'N',sum(len(cells['N',c,'M']) for c in common))
    for ep in 'MO':
        u=[x for c in cues if c in '你妳' for x in cells['A',c,ep]]
        v=[x for c in cues if c not in '你妳' for x in cells['A',c,ep]]
        print(ep,'A last 你/妳 n',len(u),'A last other n',len(v))
        for k in ('C','I','F','G'):
            a,b=[weighted([(1,z)],k) for z in (u,v)]
            print('A strata',ep,k,'pp point95 你/妳',disp(a),'other',disp(b),'difference',disp(diff(a,b)))
            if common:
                a,b=[weighted([(weights[c],cells[g,c,ep]) for c in common],k) for g in 'AN']
                print('Cue standardized',ep,k,'pp point95 A',disp(a),'N',disp(b),'A minus N',disp(diff(a,b)))
    print('SUPPLEMENT PASS; descriptive only, no new registered judgments.')

s=io.StringIO()
with redirect_stdout(s): analyze()
Path('output.txt').write_text(base+s.getvalue()); print(s.getvalue())
