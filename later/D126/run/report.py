"""D126 paired statistics. Probabilities enter in [0,1]; CIs resample whole poems."""
import itertools
import torch as t
D=t.float64
NBOOT=5000; BS=12627501
KEYS=['B','Q','~','LF','space','Q-no-space','Q-logit']
B,Q,Y,L,S,QS,LOG=range(len(KEYS))
MODES=['ON','OFF']

def measures(v):
    y,lf,sp=v.unbind(-1); b=y+lf+sp
    assert (b>0).all() and (b<=1+1e-9).all() and (lf>0).all() and (y>0).all()
    return t.stack((b*100,100*y/b,y*100,lf*100,sp*100,100*y/(y+lf),(y/(lf+sp)).log()),-2)

class Bootstrap:
    def __init__(self,which,n):
        self.where=t.tensor(which); self.n=n
        g=t.Generator().manual_seed(BS)
        draw=t.randint(n,(NBOOT,n),generator=g)
        # First 3 rows are actual and split weights, then paired resamples.
        w=t.zeros((NBOOT+3,n),dtype=D)
        w[0]=1; w[1,:n//2]=1; w[2,n//2:]=1
        w[3:].scatter_add_(1,draw,t.ones_like(draw,dtype=D))
        self.count=t.bincount(self.where,minlength=n).double()
        self.size=w@self.count
        assert self.size.min()>0 and self.size[0]==len(which)
        self.w=w/self.size[:,None]
    def __call__(self,x):
        flat=x.reshape(-1,len(self.where))
        a=t.zeros((len(flat),self.n),dtype=D).index_add_(1,self.where,flat)
        res=(a@self.w.T).reshape(*x.shape[:-1],NBOOT+3)
        assert (res[...,0]-x.mean(-1)).abs().max()<1e-9
        return res

def ci(x): return t.quantile(x[3:],t.tensor([.025,.975],dtype=D)).tolist()
def show(x,split=False):
    lo,hi=ci(x)
    s=f'{x[0]:+.4f} [{lo:+.4f}, {hi:+.4f}]'
    if split: s+=f' halves {x[1]:+.4f} {x[2]:+.4f}'
    return s

def pos(x): return ci(x)[0]>1 and bool((x[1:3]>0).all())
def neg(x): return pos(-x)
def small(x):
    lo,hi=ci(x); return lo>=-1 and hi<=1

def interaction(note,s,k,T,idx):
    ds=t.stack([s[idx((j,)),k] for j in T]); joint=s[idx(T),k]; added=ds.sum(0); a=joint-added
    label=KEYS[k]
    if k==LOG:
        note(f'  {label} joint {show(joint)} sum {show(added)} residual {show(a)} (nats)'); return
    band=(.10*ds.abs().sum(0)).clamp_min(.50); r=a/band
    lo,hi=ci(r)
    state='near-additive' if small(r) else 'supra' if lo>1 else 'sub' if hi< -1 else 'unclear'
    note(f'  {label} joint {show(joint)} sum {show(added)} A {show(a)} margin {band[0]:.4f} A/margin {show(r)} {state}')
    higher=a.clone()
    for pair in itertools.combinations(T,2):
        d=s[idx(pair),k]-sum(s[idx((j,)),k] for j in pair); higher-=d
        note(f'    {label} pair {pair} interaction {show(d)}')
    note(f'    {label} pure triple {show(higher)}')

def analyze(note,rows,val,hybrid,N,T,C,native,panel,allg,donors,labels):
    z=measures(val); h=measures(hybrid)
    # z=mode x condition x metric x stop; h=which hybrid x metric x stop.
    idx=native.index; j=idx(T); ref=[idx(g) for g in panel]; wide=[idx(g) for g in allg]
    rep=[len(native)+donors.index(g) for g in panel]
    single30=len(native)+donors.index((30,))
    assert z.shape==(2,len(labels),len(KEYS),len(rows)) and h.shape==(2,len(KEYS),len(rows))
    bt=Bootstrap([p for p,_,_ in rows],N); counts=bt.count
    note(f'{N} poems, {int((counts>0).sum())} contribute, {len(rows)} stops, halves {int(bt.size[1])} and {int(bt.size[2])}, stop count range {int(counts.min())}..{int(counts.max())}')
    note(f'Paired whole-poem bootstrap draws {NBOOT} seed {BS}, percentile 95% intervals. Positive gate: full lower limit above +1.00 pp for joint and BOTH excesses; each half positive; reverse for negative. Negligible within ±1.00. Planning: 10 pp SD at {N} → {1.96*10/N**.5:.4f} pp 95% half-width ignoring unequal weights.')
    note('Sums and probabilities in %; Δ in percentage points (pp), except Q-logit in nats. Q per-prefix = ~ / B, B = ~ + LF + space. pooled Q = Σ~ / ΣB.')
    note('Native effect intact − muted; replacement effect added to target-muted state; excess intact − replacement. All match means evaluated within stop.')
    raw=bt(z); truth=raw[:,0]; outputs=[]; results={}; panels=[]
    for md,mode in enumerate(MODES):
        # These are resampled statistics, not position vectors.
        a=raw[md]; base=a[0]; d=base[None]-a
        d[len(native):]=a[len(native):]-a[j]
        outputs.append(d)
        note(f'\n{mode} | actual probabilities (not effects): label B Q ~ LF space Q-no-space Q-logit pooled-Q')
        for q in [0,j]+[idx((u,)) for u in T+C]:
            note(f'  {labels[q]} '+' '.join(f'{y:.4f}' for y in a[q,:,0])+f' {100*a[q,Y,0]/a[q,B,0]:.4f}')
        note(f'  min stock B {z[md,0,B].min():.5f} min target-muted B {z[md,j,B].min():.5f}')
        note(f'{mode} | effects on B Q ~ LF space Q-no-space Q-logit; all native mutes and strength replacements:')
        for q in range(1,len(labels)): note(f'  {labels[q]} '+' '.join(f'{v:+.4f}' for v in d[q,:,0]))
        native_avg=d[ref].mean(0); matched_avg=d[rep].mean(0)
        panels.append((native_avg,matched_avg))
        note(f'{mode} | target and control effects ± sampling uncertainty')
        for k in (B,Q,Y):
            for u in T+C: note(f'  {KEYS[k]} n{u} {show(d[idx((u,)),k])}')
            for tag,group in [('native15',ref),('replace15',rep),('native35',wide)]:
                m=d[group,k].mean(0); y=d[group,k,0]
                note(f'  {KEYS[k]} {tag} mean {show(m)} range {y.min():+.4f} ({labels[group[y.argmin().item()]]}) .. {y.max():+.4f} ({labels[group[y.argmax().item()]]}) ; at least target {int((y>=d[j,k,0]).sum())}/{len(group)}')
            note(f'  {KEYS[k]} replace-n30 {show(d[single30,k])}')
            comp=[d[j,k],d[j,k]-native_avg[k],d[j,k]-matched_avg[k]]
            for tag,u in zip(['joint','excess-native','excess-equal'],comp):
                se=u[3:].std().item()
                note(f'  {mode} {KEYS[k]} {tag} {show(u,True)} SE {se:.4f} detect80 {1+2.80*se:.4f}')
            if k in (B,Q):
                passes=all(pos(u) for u in comp); below=any(ci(u)[1]<1 for u in comp)
                reverse=all(neg(u) for u in comp); equiv=small(comp[0])
                results[md,k]=(passes,below,reverse,equiv)
                note(f'  {mode} {KEYS[k]} gate positive {passes}, below scale on ≥1 requirement {below}, reverse {reverse}, negligible joint {equiv}')
                fake=0; anyreverse=0
                for g in ref:
                    other=d[[i for i in ref if i!=g],k].mean(0)
                    fake+=int(pos(d[g,k]) and pos(d[g,k]-other))
                    anyreverse+=int(neg(d[g,k]) and neg(d[g,k]-other))
                note(f'  {mode} {KEYS[k]} native-only overlapping leave-one-out placebo pass + {fake}/{len(ref)}, - {anyreverse}/{len(ref)}')
        for k in (L,S,QS,LOG): note(f'  {mode} {KEYS[k]} joint {show(d[j,k])}')
        pooled=100*base[Y]/base[B]-100*a[j,Y]/a[j,B]
        note(f'  {mode} pooled Q change {show(pooled)} (ratio of totals)')
        note(f'{mode} | break and choice contributions to P(~) via midpoints, pointwise then averaged')
        for u in [idx((x,)) for x in T]+[j]:
            orig=z[md,0]; muted=z[md,u]
            bpart=(orig[B]-muted[B])*(orig[Q]+muted[Q])/200
            qpart=(orig[Q]-muted[Q])*(orig[B]+muted[B])/200
            e=(orig[Y]-muted[Y]-bpart-qpart).abs().max().item(); assert e<1e-9
            ap,aq=bt(t.stack([bpart,qpart])); net=d[u,Y]
            note(f'  {mode} {labels[u]} Δ~ {show(net)} via B {show(ap)} via Q {show(aq)} max err {e:.3g} pp')
        note(f'{mode} | additivity: A=joint−sum; equivalence ±max(0.50 pp, 10% Σ|single means|), resampled margin; pair/triple use inclusion-exclusion')
        for k in (B,Q,LOG): interaction(note,d,k,T,idx)
        note(f'{mode} | controls on the statistic, not neuron effects: multiply all break probabilities by 2, or ~ alone by 2, and renormalize')
        stock=val[md,0]
        for mult in ((2,2,2),(2,1,1)):
            up=stock*t.tensor(mult,dtype=D); up=up/(1+(up-stock).sum(-1,keepdim=True))
            fake=bt(measures(up)-z[md,0]); note(f'  {mult} ΔB {show(fake[B])}, ΔQ {show(fake[Q])}, Q joint bar {pos(fake[Q])}')
            if mult[1]==2: assert fake[Q].abs().max()<1e-9 and pos(fake[B])
            else: assert pos(fake[Q])
    # Symmetric mean of the two one-component substitutions at fixed raw scores.
    note('\nCopy competition | ON minus OFF, and exact ON split into changing vocabulary vs pointer scores (mean of both substitution orders)')
    v1=z[0,0]; v0=z[0,j]; cross_v,cross_p=h
    by_v=((cross_v-v0)+(v1-cross_p))/2
    by_p=((cross_p-v0)+(v1-cross_v))/2
    err=(v1-v0-by_v-by_p).abs().max().item(); assert err<1e-9
    bv,bp=bt(t.stack((by_v,by_p)))
    note(f'  max identity error {err:.3g}; V term includes competition with copying, not the OFF effect')
    for k in (B,Q,Y,L,S):
        interaction_mode=outputs[0][j,k]-outputs[1][j,k]
        note(f'  {KEYS[k]} ON−OFF {show(interaction_mode)}; ON via vocabulary {show(bv[k])} via pointer {show(bp[k])}')
    note('\nHistory | observed followers of earlier 。 in this prefix only. White=LF or space. Descriptive: stratum N stock-B stock-Q ΔB ΔQ Δ~.')
    for grp in ('first','previous','tilde','white','both','neither'):
        pick=t.tensor([q!='first' if grp=='previous' else q==grp for p,i,q in rows]); n=int(pick.sum())
        if not n: note(f'  {grp} 0'); continue
        for md,mode in enumerate(MODES):
            intact=z[md,0][:,pick].mean(-1); diff=intact-z[md,j][:,pick].mean(-1)
            note(f'  {mode} {grp} {n} {intact[B]:.4f} {intact[Q]:.4f} {diff[B]:+.4f} {diff[Q]:+.4f} {diff[Y]:+.4f}')
    count=sum(results[md,Q][0] for md in range(2)); bcount=sum(results[md,B][0] for md in range(2))
    generic=bcount==2 and all(results[md,Q][3] for md in range(2))
    final='SUPPORTED' if count==2 else 'PARTIAL' if count else 'REFUTED' if all(results[md,Q][1] for md in range(2)) else 'UNRESOLVED'
    note('detect80 = +1.00 pp plus 2.80 × bootstrap SE; approximate single-contrast power, not joint power. Controls fixed, intervals over poems only.')
    return f'D126 verdict: {final} Q privilege at +1.00 pp, Q positive {count}/2 modes; B positive {bcount}/2 modes; generic-only {generic}.'
