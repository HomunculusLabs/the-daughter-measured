"""D81: execute from this directory with dispatcher/dpy analyze.py.
If not already completed, prepare.py gates D51 and writes the fresh data. Uses only stock read-only external assets.
Output: output.txt (tee), summary.json, and the deterministic fresh corpus stock.jsonl.gz (one JSON string per seed).
"""
import sys
sys.dont_write_bytecode=True
import math, json, random, time
from pathlib import Path
from collections import Counter,defaultdict
from statistics import NormalDist
import prepare as prep
import timed
from prepare import torch, gate, sha, FRESH, TRIO, FAMILY, FIRST, F64
from recount import check
from power import benchmark, shuffles
from swap import swaps

BLOCK,BOOT=100,2000
NORM=NormalDist()
Z=NORM.inv_cdf(.975)
Z20=NORM.inv_cdf(1-.025/20)
ZPAIR=NORM.inv_cdf(1-.025/2)
TARGET=108-96
ENG=110-96
REAL=[i for i in range(19)]
OTHER=[i for i in REAL if i!=TARGET]
LABELS='a o/e ie i -i ü u ai ei an ian en in ang eng ing ong ao ou er'.split()

def tag(i): return (str(i+96) if i!=19 else 'er')+'-'+LABELS[i]
def vec(z): return torch.tensor(z,dtype=F64)
def heading(s): print('\n'+s,flush=True)
def ci(t,se,z): return (t*math.exp(-z*se),t*math.exp(z*se))
def show(x): return f'[{x[0]:.3f}, {x[1]:.3f}]'

def fit(h,e):
    # Full data in row zero, halves in 1,2; bootstrap rows thereafter. Point estimate is unsmoothed.
    t=float(h[0]/e[0]); logs=(h[3:]+.5).log()-(e[3:]+.5).log(); se=float(logs.std())
    c0=math.exp(math.log((float(h[0])+.5)/(float(e[0])+.5)))
    return t,logs,se,ci(c0,se,Z),ci(c0,se,Z20)

def extract(m,rows,meta,slots):
    alphabet=''.join(rows); K=len(alphabet); idx={c:i for i,c in enumerate(alphabet)}
    lab=[rows[c]-96 for c in alphabet]; groups=torch.tensor(lab)
    B=meta['n']//BLOCK
    # Nuisance marginals and all hit counts by block, including all triad strata, no outcome-based filtering.
    X=[[0]*K for _ in range(B)]; Y=[[0]*K for _ in range(B)]
    H=[[0]*20 for _ in range(B)]; T=[[0]*3 for _ in range(B)]
    F={key:[[0.,0.,0.] for _ in range(B)] for key in [(108,0),(108,1),(110,0),(110,1)]}
    raw_x=[0]*K; raw_y=[0]*K; raw_h=0; O=Counter()
    total=adj=ident=hit_poems=0
    seedrng=random.Random(8108301); picked=[]; common=Counter(); starts=Counter(); seen_raw=0
    valid=set(m.vocab)-{'＊'}
    for p,text in enumerate(prep.texts(FRESH)):
        assert len(text)==81 and text[0]=='~' and not (set(text)-valid)
        b=p//BLOCK; seen=set(); any_hit=False
        ls=prep.lines(text,rows); total+=len(ls)
        if p<10000: common.update(a for a,_,_ in ls)
        for i,a,c in prep.adjacent(ls):
            adj+=1
            if a==c:
                ident+=1; continue
            u,v=idx[a],idx[c]; r,s=rows[a],rows[c]
            raw_x[u]+=1; raw_y[v]+=1; raw_h+=int(r==s==108)
            seen_raw+=1
            if slots:
                # Reservoir sampling over raw non-identical within-stanza neighbour slots, as for E5.
                j=seen_raw-1 if seen_raw<=slots else seedrng.randrange(seen_raw)
                if j<slots:
                    slot=(p,ls[i][2],text[:ls[i+1][2]])
                    if j==len(picked): picked.append(slot)
                    else: picked[j]=slot
            if not prep.unique(a,c,seen): continue
            X[b][u]+=1; Y[b][v]+=1; O[u,v]+=1
            if r==s:
                H[b][r-96]+=1
                if r==108:
                    T[b][(a in TRIO)+(c in TRIO)]+=1; any_hit=True
            if r in (108,110):
                starts[r]+=1
                for local in (0,1):
                    share=prep.alternative(ls,i,a,rows,local)
                    if share is not None:
                        acc=F[r,local][b]; acc[0]+=1; acc[1]+=float(r==s); acc[2]+=share
        hit_poems+=any_hit
    n=p+1
    size_ok=(n==1000*(meta['complete']//1000) and n>0) if meta.get('timed') else (120000<=n<=180000 and n%10000==0)
    gate(n==meta['n'] and size_ok, f'corpus validated: {n} stock poems, {n:,} in seed order, exactly 81 tokens including starter, no unknowns')
    gate(seen_raw==adj-ident and len(picked)==slots, f'distinct adjacent slots before deduplication={seen_raw} reservoir={len(picked)}')
    matrix=torch.zeros((K,K),dtype=F64); u,v=zip(*O.keys()); matrix[list(u),list(v)]=vec(list(O.values()))
    X,Y,H,T=map(vec,[X,Y,H,T]); N=O.total()
    gate(torch.equal(matrix.sum(1),X.sum(0)) and torch.equal(matrix.sum(0),Y.sum(0)) and N==int(matrix.sum()) and int(matrix.diag().sum())==0,'pair table and block marginals agree; identity diagonal empty')
    summary=dict(poems=n,lines=total,adjacent=adj,identical=ident,N=N,hits=int(H[:,TARGET].sum()),hit_poems=hit_poems)
    print(f'FRESH ONLY: {n} poems = {n/30000:.2f}x D51, {total} complete lines, {adj} neighbours ({ident} identical); {seen_raw-N} duplicate dyads dropped; N={N} ({N:,}) retained.')
    print(f'Row 108 hit poems {hit_poems}/{n} ({100*hit_poems/n:.3f}%), distinct dyads within a poem may still be correlated.')
    return dict(X=X,Y=Y,H=H,T=T,F=F,raw=(vec(raw_x),vec(raw_y),raw_h),O=matrix,summary=summary,groups=groups,alphabet=alphabet,slots=picked,common=common,starts=starts)

def resample(d):
    B=len(d['X']); g=torch.Generator().manual_seed(81081)
    W=torch.zeros(BOOT+3,B,dtype=F64); W[0]=1; W[1,:B//2]=1; W[2,B//2:]=1
    W[3:].scatter_add_(1,torch.randint(B,(BOOT,B),generator=g),torch.ones((BOOT,B),dtype=F64))
    gate(bool((W[3:].sum(1)==B).all()) and B%2==0, f'{BOOT} bootstrap draws, seed 81081, {B} blocks of {BLOCK} whole poems, two halves of {B*BLOCK//2}')
    x,y,h,t=(W@d[k] for k in ('X','Y','H','T'))
    n=x.sum(1); den=n.square()-(x*y).sum(1); norm=n/den
    G=torch.nn.functional.one_hot(d['groups'],20).double()
    e=norm[:,None]*((x@G)*(y@G)-((x*y)@G))
    ids=torch.where(d['groups']==TARGET)[0].tolist(); core=[i for i in ids if d['alphabet'][i] in TRIO]
    rest=[i for i in ids if i not in core]
    def internal(k): return norm*(x[:,k].sum(1)*y[:,k].sum(1)-(x[:,k]*y[:,k]).sum(1))
    e0,e2=internal(rest),internal(core)
    te=torch.stack((e0,e[:,TARGET]-e0-e2,e2),dim=1)
    mask=d['groups'][:,None]==d['groups'][None,:]
    obs=d['O']; exp=x[0,:,None]*y[0,None,:]*norm[0]; exp.fill_diagonal_(0.)
    gate(torch.equal(t.sum(1),h[:,TARGET]) and torch.allclose(te.sum(1),e[:,TARGET]) and torch.allclose(h[0].sum(),obs[mask].sum()) and torch.allclose(e[0].sum(),exp[mask].sum()) and abs(float(exp.sum())-float(n[0]))<1e-6,'all strata reconcile and non-self chance table sums to N')
    d.update(W=W,x=x,y=y,h=h,e=e,t=t,te=te,ids=ids,core=core,rest=rest,n=n,E=exp)
    d['summary']['E']=float(e[0,TARGET]); d['summary']['tilt']=float(h[0,TARGET]/e[0,TARGET]); d['summary']['parts']=[[int(t[0,k]),float(te[0,k])] for k in range(3)]

def replication(d):
    heading('Phase II — primary row 108, locked. D51 ALL is excluded from the following estimates.')
    S=d['summary']; h=d['h'][:,TARGET]; e=d['e'][:,TARGET]; n=S['N']; p=S['poems']
    t,logs,se,ci0,ci20=fit(h,e); halves=[float(h[i]/e[i]) for i in (1,2)]
    decision='REPLICATED' if ci0[0]>1 and min(halves)>1 else ('REFUTED at D51 scale' if ci0[1]<1.5 else 'INCONCLUSIVE')
    print('Tilt = hits / expected. E=N*(Xg*Yg-sum_g XY)/(N*N-sum_all XY). Whole-block bootstrap recomputes marginals. Log CIs add 0.5 to hits and expectation only for logs.')
    print(f'PRIMARY 108: H={int(h[0])} ({int(h[0]):,}) E={float(e[0]):.6f} ({float(e[0]):.2f} rounded, {float(e[0]):,.2f}) tilt={t:.6f} = {t:.3f} nominal 95% {show(ci0)} se_log={se:.6f} Bonferroni {show(ci20)}')
    print(f'Rate of ALL kept pairs for 108: {100*float(h[0])/n:.4f}% vs {100*float(e[0])/n:.4f}%; surplus {float(h[0]-e[0]):.2f} or {1000*float(h[0]-e[0])/p:.3f} per 1000 poems')
    for j in (1,2): print(f'half {j}: {int(d["n"][j])} pairs, {int(h[j])} vs {float(e[j]):.3f}, tilt {halves[j-1]:.3f}')
    print(f'95% includes D51 point 1.57: {ci0[0]<=1.57<=ci0[1]}; D51 size line 1.5: '+('cleared' if ci0[0]>1.5 else 'excluded' if ci0[1]<1.5 else 'straddled'))
    print('Preregistered verdict on statistical tilt ONLY: '+decision)
    S.update(verdict=decision,halves=halves,ci=ci0)

def finals(d):
    heading('All finals — primary rows, plus er bucket; shorthand names only, not a Pinyin recoding.')
    h,e=d['h'],d['e']; tests=[]; sizes=d['summary']['poems']; cutoff=100*sizes/30000
    print('row label | hits | E | H/E | nominal 95% | simultaneous 95% over 20 | half 1 2 | character set. * E<100 sparse, + D51 exposure floor.')
    for i in range(20):
        t,l,se,c,b=fit(h[:,i],e[:,i]); tests.append((t,l,se,c,b))
        members=''.join(a for j,a in enumerate(d['alphabet']) if int(d['groups'][j])==i)
        print(f'{tag(i):8s} {int(h[0,i]):7d} {float(e[0,i]):10.2f} {t:6.3f} {show(c)} {show(b)}  {float(h[1,i]/e[1,i]):.3f} {float(h[2,i]/e[2,i]):.3f} {members} {"*" if e[0,i]<100 else ""}{"+" if e[0,i]>=cutoff else ""}')
    ranks=sorted(REAL,key=lambda i:-tests[i][0]); eligible=[i for i in ranks if float(e[0,i])>=cutoff]
    print(f'108 rank {1+ranks.index(TARGET)}/{len(ranks)} actual finals; at E >= {cutoff:.3f} (100 per 30000 poems) rank {1+eligible.index(TARGET) if TARGET in eligible else "NA"}/{len(eligible)}. Descriptive, not simultaneous ordering.')
    for name,ok in [('clear 1',lambda c:c[0]>1),('upper below 1.57',lambda c:c[1]<1.57),('lower above 1.57',lambda c:c[0]>1.57),('contain 1.57',lambda c:c[0]<=1.57<=c[1])]:
        found=[i+96 for i in OTHER if ok(tests[i][4])]
        print(f'Bonferroni: {name}: {len(found)}/{len(OTHER)} other actual finals: {found}')
    print('Paired tilt ratios, simultaneous for 2 prespecified contrasts (97.5% each)')
    for k,which in [('others pooled (exclude er)',OTHER),('110',[ENG])]:
        t0,l0,_,c0,_=fit(h[:,which].sum(1),e[:,which].sum(1))
        t,l,*_=tests[TARGET]; ratio=t/t0; bounds=ci(ratio,float((l-l0).std()),ZPAIR)
        print(f'108 vs {k}: comparator tilt {t0:.3f} (95% {show(c0)}); ratio {ratio:.3f} {show(bounds)}')
    return tests,cutoff

def words(d):
    heading('Interpretation controls — partition the target, same chance table throughout')
    t,te=d['t'],d['te']; O,E=d['O'],d['E']; vocab=d['alphabet']; members=d['ids']
    for lab,keys in [('among 音君心',[2]),('exactly one',[1]),('neither',[0]),('all except their internal pairs',[0,1])]:
        u=t[:,keys].sum(1); v=te[:,keys].sum(1); q,_,_,c,_=fit(u,v)
        print(f'{lab:32s} H={int(u[0])} E={float(v[0]):.2f} tilt={q:.3f} 95% {show(c)} surplus={float(u[0]-v[0]):.2f} ({100*float((u[0]-v[0])/(t[0].sum()-te[0].sum())):.2f}% of excess)')
    stats=[]
    for i in members:
        for j in members:
            if i>=j: continue
            a,b=vocab[i],vocab[j]; obs=int(O[i,j]+O[j,i]); exp=float(E[i,j]+E[j,i]); k=(a in TRIO)+(b in TRIO)
            stats.append((obs-exp,a+b,obs,exp,k,int(O[i,j]),int(O[j,i])))
    print('Row 108 individual unordered pairs, descending excess; descriptive only. In vocabulary order, then counts for each direction.')
    for delta,name,obs,exp,k,forward,back in sorted(stats,reverse=True):
        print(f'  {name}  {obs} vs {exp:.3f} excess={delta:+.3f} ({k} in triad; {forward} forward, {back} reverse)')
    x,y,n=d['x'],d['y'],d['n']
    alt=(x[:,members]*(y[:,members].sum(1,keepdim=True)-y[:,members])/(n[:,None]-y[:,members])).sum(1)
    q,_,_,c,_=fit(t.sum(1),alt)
    print(f'Condition separately on each first character, exclude its identical second: E={float(alt[0]):.2f} tilt={q:.3f} 95% {show(c)}')
    a,b,h=d['raw']; n=float(a.sum()); e=n*float(a[members].sum()*b[members].sum()-a[members]@b[members])/(n*n-float(a@b))
    print(f'No deduplication, still different characters: N={int(n)} H={h} E={e:.2f} tilt={h/e:.3f}')
    heading('E6 and same-stanza control — eligible first ends only; average share over alternatives separately per anchor.')
    print('far = >=3 lines away within poem; local = >=2 lines away within stanza. Both directions. Exclude identical to first. Nominal paired 95%.')
    for (r,local),table in d['F'].items():
        n,a,b=(d['W']@vec(table)).T
        q=float(a[0]/b[0]); se=float((a[3:]/b[3:]).log().std()); c=ci(q,se,Z)
        print(f'{r} {"local" if local else "far"}: eligible {int(n[0])}/{d["starts"][r]}, next {100*float(a[0]/n[0]):.3f}% ({int(a[0])}), alternative {100*float(b[0]/n[0]):.3f}%, next/alt {q:.3f} {show(c)}')

def verify(d):
    heading('Independent check — regex reparse from saved file, fresh per-poem sets, direct non-diagonal cross-product sum')
    independent=check(FRESH); s=d['summary']
    print('recount.py: '+json.dumps(independent,ensure_ascii=False))
    gate(all(independent[k]==s[k] for k in ('poems','lines','adjacent','identical','N','hits')) and math.isclose(independent['E'],s['E'],rel_tol=1e-12) and torch.allclose(vec(independent['parts']),vec(s['parts']),rtol=1e-12,atol=1e-12),'separate parser agrees on counts, H, E and triad split')

def main():
    t0=time.monotonic()
    meta=json.loads(Path('sample.json').read_text())
    assert sha('prepare.log')==meta['log_sha'] and sha('prepare.py')==meta['prep_sha']
    print(Path('prepare.log').read_text(),end='')
    heading('D81 — fresh measurement, '+time.strftime('%F %T %Z'))
    print('Run 20261225-burn-D81 | EIM1 | runner-astra | phase I and phase II scripts:')
    for name in ('prepare.py','analyze.py','power.py','swap.py','recount.py','timed.py'):
        print('SHA256 '+name+' '+sha(name))
    gate(sha('TIME-CONTINGENCY.md')==timed.NOTE,'timing note SHA256 '+timed.NOTE)
    prep.gates('analysis start'); m=prep.getmodel(); rows=prep.rowmap(m)
    gate(sha(FRESH)==meta['sha256'] and meta['first']==FIRST,'fresh file hash and first seed confirmed')
    if meta.get('timed'):
        timed.report(m,meta); slots=0
    else:
        slots=3600 if meta['elapsed']<1200 else (1800 if meta['elapsed']<3750 else 0)
        print('No sample deviation: registered time-based generation stopping rule. Swap slots:',slots)
    d=extract(m,rows,meta,slots); resample(d); verify(d); replication(d); tests,cutoff=finals(d)
    benchmark(d['h'],d['e'],int(d['summary']['N']),tests,Z,Z20)
    shuffles(d,cutoff)
    words(d)
    Path('summary.json').write_text(json.dumps(d['summary'],indent=2)+'\n')
    prep.gates('primary complete')
    print(f'Primary and specificity done after {time.monotonic()-t0:.2f}s.',flush=True)
    heading('D51 E5 — secondary stock word-swap probe, not in the verdict')
    if slots: swaps(m,d['slots'],d['common'])
    else: print('No swap: registered time allowance exceeded 1200 s. No direct response estimate here.')
    if meta.get('timed') and meta['n']<90000: timed.archive(m,rows)
    gate(sha(FRESH)==meta['sha256'],'fresh corpus unchanged')
    prep.gates('end')
    print(f'D81 complete. Time phase II {time.monotonic()-t0:.2f}s. Verdict: {d["summary"]["verdict"]}.',flush=True)

if __name__=='__main__':
    if not Path('sample.json').exists():
        if '--timed-prefix' in sys.argv: timed.retain()
        else: prep.main()
    sys.stdout=tee=prep.Tee('output.txt')
    try: main()
    finally: sys.stdout=tee.stdout; tee.close()
