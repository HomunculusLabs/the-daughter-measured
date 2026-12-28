"""Audit D190 prose, diagnostics, bootstrap gates and artifacts from model-checked records."""
import sys
sys.dont_write_bytecode=True
from pathlib import Path
import gzip, re, csv, itertools, json, hashlib, math, io, warnings
import xml.etree.ElementTree as ET
from collections import defaultdict
from statistics import NormalDist
warnings.filterwarnings('ignore',message='Failed to initialize NumPy')
import torch as t
t.set_num_threads(1);t.set_default_dtype(t.float64);t.set_grad_enabled(False)
parent=Path('../20261227-burn-D190'); assert Path.cwd().name=='20261227-burn-D190-v'
rd=lambda f:(parent/f).read_text(encoding='utf8')
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
receipt=Path('output.txt').read_text();assert 'verified before/after SHA256' in receipt
for p in parent.iterdir():assert 'initial '+p.name+' '+sha(p) in receipt
lines=rd('output.txt'); brief=rd('brief.md').splitlines();index=rd('index_line.txt').splitlines();follow=json.loads(rd('followups.json'))
assert len(index)==1 and len(follow)==1 and set(follow[0])=={'title','goal'}
assert brief[:3]==['---','tags: [daughter-eim1, brief, runner-astra]','---'] and brief[3].startswith('# D190')
assert [s for s in brief if s.startswith('## ')]==['## Verified','## What it means','## Open questions']
report=io.StringIO()
def record(*a):print(*a,file=report)
record('\nD190-v | score, interval and artifact audit | audit.py',sha('audit.py'))
record('Author output.txt',sha(parent/'output.txt'))
fields=['G','RN','RT','aT','aN','LtT','LnT','LtN','LnN','ptT','pnT','ptN','pnN']
mods=['live','cut','ctrl','K','U','KU','Ucut','mass','Kall']
punct='。？！';forms=[x+y for x in punct for y in punct];gaps=[3,6,8,10,11,12,13,14,16];D,H,V,R='。。','？。','。？','？？'
with gzip.open(parent/'natural.json.gz','rt') as f:sites=json.load(f)
raw=defaultdict(dict);back=defaultdict(dict);obs={}
with gzip.open(parent/'scores.jsonl.gz','rt') as f:
    for s in f:
        name,i,j,end,k,pq,x,c,arr=json.loads(s)
        if name=='grid':raw[c,k][i]=arr
        elif name=='obs':obs[i,j,end]=arr
        else:back[name,c][i]=arr
seeds=sorted(raw[D,3]);n=len(seeds);assert n==384
# [source,PQ,gap,edit,field]
y=t.tensor([[[raw[c,k][seed] for k in gaps] for c in forms] for seed in seeds]);del raw
assert y.isfinite().all() and (y[...,0]-y[...,1]+y[...,2]).abs().max()<2e-10
assert (y[...,6]-y[...,8]+y[...,1]).abs().max()<2e-10 and (y[...,5]-y[...,7]+y[...,2]).abs().max()<2e-10
assert not y[:,:,:,[1,6],3:5].any() and (y[:,:,:,3,3:5]==y[:,:,:,8,3:5]).all()
assert (y[:,:,:,7,3:5]==y[:,:1,:,0,3:5]).all()
for i,c in enumerate(forms):
    for m in ([3,8] if c[0]=='。' else [])+([4] if c[1]=='。' else [])+([5,7] if i==0 else []):
        assert (y[:,i,:,m]-y[:,i,:,0]).abs().max()<2e-10
record('Full coverage: 384 sources × 9 gaps × 9 marks × 2 break arms =',n*len(gaps)*len(forms)*2,'prefixes; every self-patch and equalized mass verified; per-output log-odds identities PASS.')

# Recreate the reported draws but implement the intervals with bincount + sorted interpolation.
def draw(n,seed,count):
    idx=t.randint(n,(count,n),generator=t.Generator().manual_seed(seed))
    return t.bincount((idx+n*t.arange(count)[:,None]).flatten(),minlength=count*n).view(count,n)/n
weights={}
def conf(x,other=None):
    a=len(x)
    if a not in weights:weights[a]=draw(a,190027+a,2000)
    w=weights[a] if other is None else other
    sortedavg=(w@x.reshape(a,-1)).sort(dim=0).values
    def interp(q):
        low=int(q);f=q-low
        return ((1-f)*sortedavg[low]+f*sortedavg[low+1]).reshape(x.shape[1:])
    return (x.mean(dim=0),interp(.025*(len(w)-1)),interp(.975*(len(w)-1)))
fmt=lambda z:f'{float(z):+.5f}'
absfmt=lambda z:f'{float(z):.5f}'
ci=lambda z:list(map(fmt,conf(z)))
g=y[...,0];mu,lo,hi=conf(g);muf=y.mean(0)
def loc(prefix,*items):
    matches=[z for z in lines.splitlines() if z.startswith(prefix) and not (prefix.endswith(' G ') and z.startswith(prefix+'edits '))]
    assert len(matches)==1 and all(v in matches[0] for v in items),(prefix,items,matches)
    return matches[0]

# Check every exported row (including error bars), every curve in output, and rendered coordinates.
rows=list(csv.DictReader(io.StringIO(rd('gaps.tsv')),delimiter='\t'))
assert len(rows)==len(forms)*len(gaps)*len(mods)
ref={(row['P']+row['Q'],row['edit'],int(row['k'])):row for row in rows}
firstpos={}
for i,c in enumerate(forms):
    for m,mode in enumerate(mods):
        first=next((k for h,k in enumerate(gaps) if mu[i,h,m]>0),None);firstpos[c,mode]=first
        loc('curve '+c+' '+mode+' ',' '.join(map(fmt,mu[i,:,m])),f'first+ {first}')
        for h,k in enumerate(gaps):
            vals=[mu[i,h,m],lo[i,h,m],hi[i,h,m],muf[i,h,m,1],muf[i,h,m,2]]
            assert list(ref[c,mode,k].values())[4:]==list(map(fmt,vals))
    for h,tag in [(0,'short3'),(-1,'long16')]:
        loc(tag+' '+c+' G ',*ci(g[:,i,h,0]),*ci(g[:,i,h,1]))
        for m in [0,1]:
            loc(tag+' '+c+' '+mods[m]+' ',*[fields[f]+'='+fmt(muf[i,h,m,f]) for f in (1,2,3,4,9,10,11,12)])
        loc(tag+' '+c+' G edits ',*[mode+'='+fmt(mu[i,h,m]) for m,mode in enumerate(mods) if m>=3])
record('gaps.tsv rows incl G, both bounds, RN and RT',len(rows),'curves with first-positive checks',len(firstpos),'PASS')
root=ET.fromstring(rd('clock.svg'));polys=root.findall('.//{*}polyline');dots=root.findall('.//{*}circle')
bars=[a for a in root.findall('.//{*}line') if a.get('stroke-width')=='1.5']
series=[(D,0),(H,0),(V,0),(R,0),(D,0),(R,3),(R,4),(R,0),(R,5)]
assert len(dots)==len(bars)==len(series)*len(gaps) and len(polys)==len(series)
assert not root.findall('.//{*}script') and all('href' not in k for elt in root.iter() for k in elt.attrib)
for a,(p,m) in enumerate(series):
    i=forms.index(p);coords=polys[a].attrib['points'].split();assert len(coords)==len(gaps)
    for h,k in enumerate(gaps):
        dot=dots[a*9+h];bar=bars[a*9+h]
        xx=float(dot.get('cx'));yy=float(dot.get('cy'));Y=lambda v:(318.2-float(v))/540
        assert abs(Y(yy)-mu[i,h,m])<1e-10 and abs(3+(xx-(676 if a>=4 else 92))*13/464-k)<1e-10
        assert bar.get('stroke')==dot.get('fill')==polys[a].get('stroke') and xx==float(bar.get('x1'))==float(bar.get('x2'))
        assert abs(Y(bar.get('y1'))-lo[i,h,m])<1e-10 and abs(Y(bar.get('y2'))-hi[i,h,m])<1e-10
        assert coords[h]==f'{xx:.2f},{yy:.2f}'
record('clock.svg XML, legends by order, polylines',len(polys),'points',len(dots),'CI bars',len(bars),'all coordinates, colors, no links/scripts PASS')

# The gate inequalities are evaluated from the primitive response fields, not authored G summaries.
G=y[...,1]-y[...,2];rise=G[:,:,-1]-G[:,:,0];eff=G[:,:,:,0]-G[:,:,:,1]
err=lambda i,j=0:(G[:,i]-G[:,j,:,0,None]).abs().mean(1)
E={p:err(i) for i,p in enumerate(forms)};goal=err(forms.index(R),forms.index(V))
xH=E[H];xR=E[R]
closure=lambda x,m:f'{(1-x[:,m].mean()/x[:,0].mean())*100:.2f}%'
def test(name,z):
    a,b,c=conf(z); record(name,'mean/95% CI',fmt(a),fmt(b),fmt(c),'lower positive',bool(b>0));return bool(b>0)
A=[]
for i in (0,3):
    margin=.5*rise[:,i,0]-rise[:,i,1]
    for label,x in [('short sign',-G[:,i,0,0]),('long sign',G[:,i,-1,0]),('short link',-eff[:,i,0]),('link above half',margin),('neighbor vs cut',rise[:,i,2]-rise[:,i,1])]:
        A.append(test('A '+forms[i]+' '+label,x))
    loc('RISE '+forms[i]+' G ',*ci(margin),*ci(rise[:,i,2]-rise[:,i,1]))
    loc('A '+forms[i]+' ','all required margins positive True')
A=all(A)
for i,p in enumerate(forms):
    for d in dict.fromkeys([0,forms.index('。'+p[1])]):
        er=err(i,d)
        for m in (0,3,4,5,7,8):
            want=ci(er[:,m]);loc(f'ERROR grid {p} to {forms[d]} {mods[m]} ',*want)
        if i!=d:
            entry=loc(f'CLOSURE grid {p} to {forms[d]} ')
            for m in (3,4,5,7,8):
                val=fmt(1-er[:,m].mean()/er[:,0].mean())
                printed=entry.split(' '+mods[m]+'=')[1].split()[0]
                if printed!=val:
                    assert m==8 and p[0]=='。' and printed=='-0.00000' and val=='+0.00000'
                    record('Signed zero on Kall self-donor',p,printed,'from full precision vs',val,'from rounded records; numerical equality.')
            if (p,forms[d]) in [(H,D),(V,D),(R,D),(R,V),('！。',D),('！！',D)]:
                vals=[mods[m]+'='+closure(er,m) for m in (3,4,5,7,8)]
                loc(f'error closed {p} to {forms[d]} ',*vals);record('closure',p,'to',forms[d],*vals)
assert xH[:,0].mean()>=.020 and xR[:,0].mean()>=.020
record('Both E floors 0.020 exceeded',fmt(xH[:,0].mean()),fmt(xR[:,0].mean()))
bM=.5*xH[:,0]-xH[:,3];bWin=xH[:,0]-xH[:,3]
B=all([test('B half-K',bM),test('B sham-K',bWin)])
loc('B ？。 → 。。 ',*ci(bM),*ci(bWin))
slopes=rise[:,:,0].reshape(n,3,3)
q=(slopes[:,:,1]-slopes[:,:,0]).abs().mean(dim=1);p=(slopes[:,1]-slopes[:,0]).abs().mean(dim=1)
C=test('C |change at Q|-|change at P|',q-p)
loc('FACTOR ？ G ',*ci(q),*ci(p),*ci(q-p))
dM=.5*xR[:,0]-xR[:,4];dWin=xR[:,3]-xR[:,4]
Dvote=all([test('D half-U',dM),test('D K-U',dWin)])
loc('D ？？ → 。。 ',*ci(dM),*ci(dWin))
votes=[A,B,C,Dvote];res=' '.join(k+'='+str(v) for k,v in zip('ABCD',votes))
verdict=f'PARTIALLY SUPPORTED {sum(votes)}/4';assert votes==[True,True,True,False]
loc('D190 A=',res,verdict);record('D190',res,verdict)
# Test precision with a normal approximation for the paired means, and the D margin under other draws.
scale=NormalDist().inv_cdf(.975)+NormalDist().inv_cdf(.8)
record('Sensitivity only, not new votes: approx 80% paired MDE = (z.975+z.80)*SD/sqrt(n); plug-in variability, no multiplicity claim.')
for name,metric in [('A vs neighbor',rise[:,3,2]-rise[:,3,1]),('B majority',bM),('C Q-P',q-p),('D majority',dM),('D U over K',dWin)]:
    record(name,'se',f'{metric.std()/math.sqrt(n):.8f}','MDE',f'{metric.std()/math.sqrt(n)*scale:.8f}')
for seed in (190222,190333):
    W=draw(n,seed,5000);a,l,h=conf(dM,W);assert l<0
    record('alternate paired 5000 draws, seed',seed,'D half-U 95% bounds',f'{l:+.8f}',f'{h:+.8f}','required lower positive still false')
# Does the stronger color in the prose actually follow? Compare both outputs, aT & aN, B, swap and cut.
change=muf[:,-1,0,1:3]-muf[:,0,0,1:3]
assert (change<0).all() and (change[:,1]<change[:,0]).all() and (mu[:,0,1]>0).all()
assert (mu[:,0,0]<0).all() and (mu[:,-1,0]>0).all()
att=muf[:,:,0,3:5].view(3,3,9,2);b=eff.mean(0).reshape(3,3,9)
record('Lower attention at current ? than stop, over held P, k, X',int((att[:,1]<att[:,0]).sum()),'of',att[:,1].numel())
record('Smaller absolute link effect at current ? than stop, over held P, k',int((b[:,1].abs()<b[:,0].abs()).sum()),'of',b[:,1].numel())
assert (att[:,1]<att[:,0]).all() and (b[:,1].abs()<b[:,0].abs()).all()
assert (muf[:,0,0,9]<muf[:,0,1,9]).all() and (muf[:,0,0,9]<muf[:,0,0,11]).all()
assert ((muf[:,0,1,9]-muf[:,0,0,9])>(muf[:,-1,1,9]-muf[:,-1,0,9])).all()
record('All rows: both Han-referenced responses shrink; RT more; cut short mean G positive; short P(~ | X=~) below cut and X=N, and cut impact larger short than long.')

# Natural rows, retained in their original strata; resample whole poems, not individual edits.
for band in ('short','long'):
    for c in forms:
        tag='nat'+band
        scores=t.tensor([back[tag,c][i] for i,j,e in sites['full'][band]])
        loc(tag+' '+c+' G ',*ci(scores[:,0,0]),*ci(scores[:,1,0]));loc(tag+' '+c+' G edits ','K='+fmt(scores[:,3,0].mean()))
        cell=sites['observed'][band+c]
        assert len(set(x[0] for x in cell))==len(cell)
        if cell:
            z=t.tensor([obs[tuple(k)] for k in cell]);vals=ci(z[:,0,0]) if len(cell)>=40 else [fmt(z[:,0,0].mean())+'[sparse]']
            loc(f'OBS {band} {c} n {len(cell)} ',*vals,'cut '+fmt(z[:,1,0].mean()))
        else:loc(f'OBS {band} {c} n 0 ','sparse; not estimated')
        if c==D:continue
        pairs=sites['matched'][band+c]
        if not pairs:loc(f'MATCH {band} {c} n 0 ','sparse; not estimated');continue
        a=t.tensor([[obs[tuple(k)][0][0] for k in pair] for pair in pairs]);ab=a.mean(0)
        loc(f'MATCH {band} {c} n {len(a)} ',f'G {fmt(ab[0])} vs 。。 {fmt(ab[1])} difference {fmt(ab[0]-ab[1])}')
record('Natural same-page/observed/matched, both bands, all reported cells: eligibility, n, means, cutoff, observed intervals and exact contrasts PASS.')

# Semantic receipt for each line of prose and each table cell. Keep signed tokens in order.
number=re.compile(r'[+-]?\d+(?:\.\d+)?(?:e[+-]?\d+)?(?:%|/\d+)?')
seen=set()
def check(line,*vals):
    actual=number.findall(brief[line-1]);target=list(map(str,vals));assert actual==target,(line,actual,target)
    record('brief line',line,*target);seen.add(line)
check(2,1);check(4,190);check(8,f'{sum(votes)}/4',closure(xH,3),closure(xR,4),'50%')
check(16,376);check(18,n,53,24,len(gaps),2*len(forms),'95%',2000);check(20,gaps[0],gaps[-1])
for i,c in enumerate(forms):
    assert brief[21+i].startswith('| '+c+' |')
    check(22+i,*map(fmt,[*muf[i,0,0,1:3],*muf[i,-1,0,1:3],mu[i,0,0],mu[i,-1,0],mu[i,0,1],mu[i,-1,1]]))
check(32,0,0,*[absfmt(muf[3,h,m,9]) for h in [0,-1] for m in [0,1]],*map(fmt,rise[:,3,:3].mean(0)),*ci(.5*rise[:,3,0]-rise[:,3,1]))
for c in (D,R):
    first=firstpos[c,'live'];h=gaps.index(first);i=forms.index(c)
    assert lo[i,h,0]<0<hi[i,h,0];loc(f'{c} k {first} ',fmt(lo[i,h,0]),fmt(hi[i,h,0]))
    record('first positive',c,first,fmt(mu[i,h,0]),fmt(lo[i,h,0]),fmt(hi[i,h,0]))
check(34,absfmt(q.mean()),absfmt(p.mean()),*ci(q-p),8,*[fmt(mu[forms.index(c),gaps.index(8),0]) for c in (D,H,V,R)],firstpos[D,'live'],firstpos[R,'live'])
check(38,0,0,64)
for line,c in enumerate((H,V,R,'！。','！！'),42):
    assert brief[line-1].startswith('| '+c+' |');check(line,*map(absfmt,E[c].mean(0)[[0,3,4,5]]))
shift=next(z.split()[-1] for z in receipt.splitlines() if z.startswith('content ？。 K shift'))
check(48,shift,fmt(mu[3,0,3]),fmt(mu[3,-1,3]),closure(xH,8),closure(goal,3))
check(50,*[closure(xR,m) for m in [3,4,5]],absfmt(dWin.mean()),*ci(dM),closure(xR,7),fmt(mu[4,0,7]),fmt(mu[0,0,0]))
check(54,'0.85')
check(56,len(sites['full']['short']),2,4,12,20,*[fmt(t.tensor([a[m][0] for a in back['nat'+band,c].values()]).mean()) for c,m in [(H,0),(H,3),(D,0)] for band in ['short','long']])
observed=lambda key,m:t.tensor([obs[tuple(z)][m][0] for z in sites['observed'][key]])
a=observed('short'+H,0);z=observed('long'+H,0)
check(57,fmt(a.mean()),len(a),*ci(z),len(z),*[fmt(observed(band+c,m).mean()) for c,m in [(H,1),(V,0)] for band in ('short','long')],len(sites['observed']['long'+R]))
assert not sites['observed']['long！！']
mat=lambda key:t.tensor([[obs[tuple(z)][0][0] for z in pair] for pair in sites['matched'][key]])
a,b,u,v=[mat(band+c) for band in ('short','long') for c in (H,V)];assert len(a)==len(b)
diff=lambda z:fmt((z[:,0]-z[:,1]).mean())
check(58,len(a),diff(a),diff(b),diff(u),len(u),diff(v),len(v),fmt(u[:,1].mean()))
check(60,123,72,'5.5511e-16');check(68,0,0)
assert seen=={i for i,line in enumerate(brief,1) if number.search(line)}
assert number.findall(index[0])==['190','3/4',fmt(mu[3,0,0]),fmt(mu[3,-1,0]),fmt(mu[3,0,1]),fmt(mu[3,-1,1]),closure(xH,3),closure(xR,3),closure(xR,4),closure(xR,5)]
assert number.findall(rd('followups.json'))==['190',fmt(mu[4,0,7]),fmt(mu[0,0,0]),'0','0','0','0','0']
record('index',index[0]);record('followup: short mass-pasted ？？ G vs target',fmt(mu[4,0,7]),fmt(mu[0,0,0]),'L0H0 and MLP0; proposed experiment, not reported evidence')
for name in ('brief.md','index_line.txt','followups.json'):
    nums=number.findall(rd(name));missing=[p for p in nums if p not in lines]
    record(name,'numeric tokens',len(nums),'not greppable in D190 output',missing);assert not missing
record('All numeric line mappings checked. Separate original instrumentation replay covers the final check figure.')
with open('output.txt','a') as f:f.write(report.getvalue())
print(report.getvalue())
