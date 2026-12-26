"""Independent joint-label and masking diagnostics for D35-reread-v."""
from collections import Counter,defaultdict
from math import comb,fsum
import torch
from sources import OUT,row

N=10000

def quantiles(x):
    # Ranks, not interpolated percentiles
    assert x.numel()==N and torch.isfinite(x).all()
    return tuple(x.kthvalue(k).values.item() for k in (250,9750))

def kappa(table):
    n=sum(table.values()); keys={i for ij in table for i in ij}
    match=sum(v for (a,b),v in table.items() if a==b)
    expected=sum(sum(table[x,j] for j in keys)*sum(table[i,x] for i in keys) for x in keys)/n**2
    return match,(match/n-expected)/(1-expected)

def summarize(label,pairs):
    n=len(pairs); tab=Counter((p[0],q[0]) for p,q in pairs)
    btab=Counter((int(p[0]==2),int(q[0]==2)) for p,q in pairs)
    old=btab[1,0]+btab[1,1];new=btab[0,1]+btab[1,1];ag,k=kappa(btab);same,k3=kappa(tab)
    tagged=sum(sorted(x[1])==sorted(y[1]) for x,y in pairs)
    parts=[f'first_ready={old}/{n}',f'second_ready={new}/{n}',f'binary agreement={ag}/{n} ({ag/n:.3f}) kappa={k:.4f}',f'grade agreement={same}/{n} ({same/n:.3f}) kappa3={k3:.4f}',f'theme-set exact={tagged}/{n} ({tagged/n:.3f})']
    target=row(OUT,label+':')
    assert all(x in target for x in parts),(label,parts,target)
    cross=' | '.join(' '.join(str(tab[i,j]) for j in range(3)) for i in range(3))
    flips=btab[0,1]+btab[1,0];jn=flips+btab[1,1]
    assert f'grades rows first 0/1/2, cols second 0/1/2 {cross}' in OUT
    extra=f'both ready {btab[1,1]} first only {btab[1,0]} second only {btab[0,1]} neither {btab[0,0]} total flips {flips} Jaccard {btab[1,1]}/{jn} ({btab[1,1]/jn:.3f})'
    assert extra in OUT
    print(target);print(' old/new',cross,extra)
    return k,(n,old,new,btab[1,1])

def fixed(n,k,j):
    # unnormalised intersection distribution for independent subsets sized k and j
    return {i:comb(k,i)*comb(n-k,j-i) for i in range(max(0,k+j-n),min(k,j)+1)}

def guess(g):
    assert sum(g.values())==100 and sum(g['f',y] for y in 'fo')==50
    x=g['f','f'];y=g['o','o'];k=50-y+x
    def fisher(z,chosen):
        pm=fixed(100,50,chosen)
        return sum(v for v in pm.values() if v<=pm[z])/sum(pm.values())
    p=fisher(x,k)
    check=f'Guess correct={x+y}/100 off={x}/50 on={y}/50 predicted-off={k} exact p={p:.6f} detectability flag={p<0.05}'
    assert check in OUT;print(check)
    print('Source guesses, truth:answer',dict(g))
    detect={50-k+2*i for i in fixed(100,50,k) if fisher(i,k)<.05}
    print('Verifier diagnostic only: at observed prediction margin, extreme hit counts needed (two-sided p<.05): <=',max(h for h in detect if h<50),'or >=',min(h for h in detect if h>50))
    # For each class independent successes, equal accuracy p. Recompute conditional margins on each outcome.
    rejection=[(i,j) for i in range(51) for j in range(51) if fisher(i,i+50-j)<.05]
    for acc in [.5,.55,.60,.65,.70,.75]:
        b=[comb(50,i)*acc**i*(1-acc)**(50-i) for i in range(51)]
        prob=fsum(b[i]*b[j] for i,j in rejection)
        print(f'Illustrative source test rejection probability {prob:.5f} for independent symmetric accuracy {acc:.2f}')
    print('Limited ability to detect modest leakage. Not a proof of blindness, not tested on BOOK or size.')

def agreement(rows,repeat):
    print('\nAGREEMENT AND CONTROLS')
    coll=defaultdict(list)
    for r in rows:coll[r.text].append((r.old,r.new))
    k,tot=summarize('POOLED',[(r.old,r.new) for r in rows])
    parts=[];groups=[]
    for s in (1,2):
        pairs=[(r.old,r.new) for r in rows if r.sheet==s];groups.append(pairs)
        parts.append(summarize(f'sheet {s}',pairs)[1])
    summarize('First blind occurrence only',[v[0] for v in coll.values()]);summarize('Hidden rechecks Astra first -> later',repeat)
    ct=[]
    for ps in coll.values():
        d=Counter(2*(x[0]==2)+(y[0]==2) for x,y in ps)
        ct.append([d[z] for z in range(4)])
    m=torch.tensor(ct,dtype=torch.int32)
    gen=torch.Generator().manual_seed(35)
    samples=[]
    for b in range(0,N,100):
        idx=torch.randint(high=len(ct),size=(100*len(ct),),generator=gen)
        a,b,c,d=m.index_select(0,idx).reshape(100,len(ct),4).sum(1).double().unbind(1)
        size=a+b+c+d; obs=(a+d)/size; exp=((a+b)*(a+c)+(c+d)*(b+d))/(size*size)
        samples.append((obs-exp)/(1.-exp))
    lo,hi=quantiles(torch.cat(samples)); msg=f'Pooled kappa {k:.4f} 95% text bootstrap [{lo:.4f}, {hi:.4f}]'
    assert msg in OUT,msg;print(msg,'bar >=0.50')
    # Reproduce within-sheet permutation at seed 35 by gathering the columns marked ready by reader B.
    gen.manual_seed(35);overlap=torch.zeros(N,dtype=torch.int64)
    for ps in groups:
        old=torch.tensor([u[0]==2 for u,v in ps]);col=torch.tensor([v[0]==2 for u,v in ps]).nonzero()[:,0]
        for start in range(0,N,100):
            order=torch.sort(torch.rand((100,len(ps)),generator=gen,dtype=torch.float64),dim=1).indices
            overlap[start:start+100]+=old[order.index_select(1,col)].sum(1)
    n,A,B,both=tot; expectation=(A*B+(n-A)*(n-B))/n**2
    sims=(((n-A-B+2*overlap).double()/n)-expectation)/(1-expectation)
    l,h=quantiles(sims);nm=int((overlap>=both).sum())
    msg=f'Null within-sheet label permutations mean kappa={float(sims.mean()):.4f} [{l:.4f}, {h:.4f}] >=observed {nm}/{N} plus-one p={(nm+1)/(N+1):.6f}'
    assert msg in OUT,msg;print(msg)
    p,q=[fixed(nn,aa,bb) for nn,aa,bb,_ in parts]
    exact=sum(u*v for i,u in p.items() for j,v in q.items() if i+j>=both)/(sum(p.values())*sum(q.values()))
    print('Verifier exact conditional upper tail, sum of two hypergeometrics',f'{exact:.7g}')
    print('Null rejected; tests marginal-only agreement, not shared linguistic shortcuts or human validity.')
    # Test whether rerating drift might compromise the minimum kappa within a quarter (descriptive).
    for j in range(4):
        sub=rows[len(rows)*j//4:len(rows)*(j+1)//4]
        counts=Counter((r.old[0]==2,r.new[0]==2) for r in sub)
        print('Verifier-only order quarter',j+1,'kappa',f'{kappa(counts)[1]:.4f}')
    return k>=.50
