"""Run via dpy audit.py AFTER dpy replay.py; all supporting scripts are local. No source-run writes."""
import sys,os
sys.dont_write_bytecode=True
from pathlib import Path
import math,statistics,torch
from material import material,original,sha,W,WH,D
assert os.nice(0)>=15 and Path.cwd().name=='20261227-burn-D183-v'
torch.set_num_threads(1);torch.set_default_dtype(torch.float64)
receipt=[Path('replay.txt').read_text().strip()]
def show(*msg):
    t=' '.join(map(str,msg));print(t,flush=True);receipt.append(t)
def match(*msg):
    v=' '.join(map(str,msg));assert v in original,v
    show(v)

def exact(w,n):
    # Sum outcomes at least as imbalanced, in integer coefficients over all 2**n equally probable strings.
    dev=abs(2*w-n);return sum(math.comb(n,k) for k in range(n+1) if abs(2*k-n)>=dev)/2**n

def holm(p):
    q=sorted(p,key=p.get)
    return {k:min(1,max(p[v]*(len(q)-i) for i,v in enumerate(q[:j+1]))) for j,k in enumerate(q)}

def interval(w,n):
    # Direct inversion of the binomial score inequality in the parameter.
    z=statistics.NormalDist().inv_cdf(.975);a=n*n+n*z*z;b=2*n*w+n*z*z;root=math.sqrt(b*b-4*a*w*w)
    return f'{w}/{n} = {w/n:.2%} [{50*(b-root)/a:.2f}, {50*(b+root)/a:.2f}]'

def power(show):
    # Pascal recursion, including all rejection regions and both alternatives' tails; no log-gamma or worker power code.
    N=1152;params=[(d,r) for d in [.15,.25,.50] for r in [.03,.05,.07]]
    p=torch.tensor([.5+r/(2*d) for d,r in params]+[112/192]).unsqueeze(1)
    pdis=torch.tensor([d for d,r in params]).unsqueeze(1)
    countdis=torch.ones(len(params),1)
    def grow(a,p):
        b=a*(1-p);c=a*p
        return torch.nn.functional.pad(b,(0,1))+torch.nn.functional.pad(c,(1,0))
    for _ in range(N):countdis=grow(countdis,pdis)
    assert (countdis.sum(1)-1).abs().max()<1e-12
    ret=torch.zeros(len(params));pm=torch.ones(len(p),1);half=[1];chance=[]
    for m in range(N+1):
        if m:
            pm=grow(pm,p);half=[a+b for a,b in zip(half+[0],[0]+half)]
        def boundary(den):
            total=0
            for i,v in enumerate(half):
                total+=v
                if 2*total*den>2**m:return i
        i=boundary(60)
        if i:ret+=countdis[:,m]*(pm[:-1,:i].sum(1)+pm[:-1,-i:].sum(1))
        if m in [64,N]:
            k=boundary(20 if m==64 else 60)
            chance.append((m,m-k+1,float(pm[-1,:k].sum()+pm[-1,-k:].sum())))
    show('Independent planning power by discordance and change (McNemar, first Holm step 0.05/3)')
    for (d,r),prob in zip(params,ret):match(f'paired {d:.2f} {r:.2f} {prob:.4f}')
    for m,k,powr in chance:
        s=f'high threshold {k} power at 112/192 {powr:.4f}';assert s in original
        show('chance, n',m,s)

def scoring(data,half):
    n=len(data);hits={c:[r[c+'_hit'] for r in data] for c in 'SEFBX'}
    acc={c:sum(u) for c,u in hits.items()};nom={k:exact(a,n) for k,a in acc.items()}
    adj=holm({c:nom[c] for c in 'SEF'})
    show('Forced accuracies; independent score inversion for Wilson 95% and exact two-sided probabilities')
    for c in hits:
        h=hits[c];ties=sum(r[c+'_margin']==0 for r in data);neutral=sum(.5 if r[c+'_margin']==0 else r[c+'_hit'] for r in data)
        if c!='B':assert neutral==sum(half[c])
        msg=f'{c} {interval(sum(h),n)} ties {ties} tie-half {neutral:g}/{n} = {neutral/n:.2%}'
        match(msg,(f'p={nom[c]:.8g} Holm p={adj[c]:.8g}' if c in adj else f'nominal p={nom[c]:.8g}'))
        if c in adj:
            assert adj[c]<.05 and acc[c]>n/2
            side=[sum(r[c+'_hit'] for r in data if r[c+'_side']==z) for z in 'AB'];a=sum(r[c+'_pick']=='A' for r in data)
            control=sum(r[c+'_side']=='A' for r in data);assert control==n//2
            match(f'always A {control} / {n} = {control/n:.2%} hits CUT-left / CUT-right',*side,'A guesses',a)
            match('by session',[(k,sum(r[c+'_hit'] for r in data if r[c+'_session']==k)) for k in '123'],'out of',n//3)
    non=[r for r in data if r['B_margin']!=0]
    match('B benchmark: more 1–5 Han runs ending in 。 ， ？ ！ / (ties A on S). Across ON and CUT totals',*[sum(r['short_'+arm] for r in data) for arm in ('on','cut')])
    match('B non-ties',interval(sum(r['B_hit'] for r in non),len(non)))
    for c in 'SEF':match(c,'agreement with B when B decides',interval(sum(r[c+'_hit']==r['B_hit'] for r in non),len(non)))
    show('Bootstrap: generator 183; 10000 whole-row draws, 95% percentile indices 250 and 9749; matrix of resample counts')
    g=torch.Generator().manual_seed(183)
    # resample weighted-count matrix, for simultaneous intervals on all estimands
    counts=[]
    for _ in range(100):
        ix=torch.randint(n,(100,n),generator=g)
        counts.append(torch.zeros(100,n).scatter_add_(1,ix,torch.ones(100,n)))
    counts=torch.cat(counts,dim=0)
    def estimate(u,v):
        diffs=torch.tensor(u,dtype=torch.float64)-torch.tensor(v,dtype=torch.float64)
        vals=counts.mv(diffs)
        out=[float(diffs.sum()),float(vals.kthvalue(251).values),float(vals.kthvalue(9750).values)]
        return '{:+.2f} pp [{:+.2f}, {:+.2f}]'.format(*[x/n*100 for x in out])
    for contrasts in [('ES','FE','FS'),('SB','EB','FB')]:
        P={};C={}
        for a,b in contrasts:
            w,l=[sum(x>y for x,y in zip(hits[f],hits[s])) for f,s in [(a,b),(b,a)]]
            C[a+b]=(w,l); P[a+b]=exact(w,w+l)
        H=holm(P);decision={}
        for a,b in contrasts:
            w,l=C[a+b]; q=H[a+b];decision[a+b]='unresolved' if q>=.05 else ('positive' if w>l else 'inverse')
            match(f'{a} minus {b}: first-only {w}, second-only {l}, discordant {w+l};',estimate(hits[a],hits[b]),f'raw p={P[a+b]:.8g} Holm p={q:.8g}',decision[a+b])
        if 'ES' in contrasts:
            assert decision=={'ES':'positive','FE':'unresolved','FS':'positive'}
            match('Increment verdict: E ONLY')
        else: assert set(decision.values())=={'positive'}
    match('S-X',estimate(hits['S'],hits['X']))
    match('d min/max',min(r['d'] for r in data),max(r['d'] for r in data),'d hidden by S',sum(r['hidden_d'] for r in data),'S identical pairs',sum(r['same_S'] for r in data),'first raw difference follows 。',sum(r['prior_stop'] for r in data))
    for name,f in [('all',lambda r:True),('S identical',lambda r:r['same_S']),('d hidden',lambda r:r['hidden_d']),('d retained',lambda r:not r['hidden_d'])]+[(x,lambda r,x=x:r['raw_split']==x) for x in ('cut_tilde','on_tilde','neither')]:
        it=[r for r in data if f(r)];sz=len(it);cx=[sum(r[k+'_hit'] for r in it) for k in 'SEFXB']
        lag=[f"{sum(r['lag_'+k] for r in it)/sz:+.4f}" for k in ('sign','word')]
        match(name,f'{sz}/{n} = {sz/n:.2%}',*cx,'lag',*lag,f'{(cx[1]-cx[0])/sz*100:+.2f} pp {(cx[2]-cx[1])/sz*100:+.2f} pp')
    show('Direct eyea choices only, unpaired across view, descriptive')
    for k in ('all','S','E','F'):
        it=[r for r in data if 'eye_hit' in r and (k=='all' or r['eye_fmt']==k)]
        sz=len(it);picked=sum(r['eye_pick']=='A' for r in it); benchmark=sum(r['eye_B'] for r in it)
        nt=[r for r in it if r['eye_B_non_tie']];a=sum(r['eye_B']==r['eye_hit'] for r in nt)
        dec=sum(r[r['eye_fmt']+'_hit'] for r in it);agree=sum(r[r['eye_fmt']+'_hit']==r['eye_hit'] for r in it)
        match(k,'direct',interval(sum(r['eye_hit'] for r in it),sz),'picked A',picked,'B matched side',benchmark,'decoder',dec,'agree B non-ties',interval(a,len(nt)),'agree decoder',agree,'of',sz)
    show('POST HOC diagnostics checked on independently refitted submodels:')
    for f,t in half.items():
        match(f,'half ties',f'{sum(t):g}/{n} = {sum(t)/n:.2%}, ties',t.count(.5))
    for a,b in [('S+within','S'),('S+across','S'),('E','S+within'),('E','S+across'),('X+within','X'),('X+within+words','X+within')]:
        match(a,'minus',b,estimate(half[a],half[b]))
    for c,ks in [('sign',['sign']),('word',['word']),('all',['sign','word'])]:
        d=[sum(r['lag_'+k] for k in ks) for r in data];w=sum(a>0 for a in d);l=sum(a<0 for a in d);t=d.count(0)
        match(c,'won',w,'tied',t,'lost',l,'half-credit',f'{(w+t/2)/n:.2%}')
    show('Audit sensitivity only: exclude any tie in each comparison to remove side randomization. Holm within each family (not a new endpoint).')
    for fam in [('ES','FE','FS'),('SB','EB','FB')]:
        vals={};rec={}
        for a,b in fam:
            d=[r[a+'_hit']-r[b+'_hit'] for r in data if r[a+'_margin'] and r[b+'_margin']]
            w,l=d.count(1),d.count(-1);vals[a+b]=exact(w,w+l);rec[a+b]=(len(d),w,l)
        for pair,hp in holm(vals).items():show(pair,'non-tied n,w,l',*rec[pair],f'Holm {hp:.8g}')

if __name__=='__main__':
    data,half=material(show);power(show);scoring(data,half)
    assert sha(W)==WH
    show('Final weights unchanged SHA256',sha(W))
    show('All programmed checks passed; independent replay and refit. No further Astra reading conducted. Original D183 receipts and data read only.')
    Path('output.txt').write_text('\n'.join(receipt)+'\n')
