"""Readable effect sizes; additional post hoc checks per DEVIATIONS.md, no role in decisions."""
import math
from sample import torch, BASE
from experiment import WAY, SPLIT, TYPE

def ratio(x,base):
    # Direct cross-product form for the 2 x 2 donor/original and opposite/control probabilities.
    return (x[...,1,0]*x[...,base,1]/(x[...,1,1]*x[...,base,0])).log()

def report(a):
    r=math.exp(float(a))
    return f'{r:.7f}x = {100*(r-1):+.2f}%'

def interval(z):
    r=torch.quantile(z[1:],torch.tensor([.025,.975],dtype=TYPE)).exp()
    return f'{report(z[0])} [{r[0]:.7f}, {r[1]:.7f}]'

def boot(x,g,n):
    # Within-direction matched pair resampling; exact same sampled pairs for both outcomes.
    total=[x.mean(0,keepdim=True)]
    for k in range(0,n,100):
        draw=torch.randint(len(x),(100,len(x)),generator=g)
        total.append(x[draw].mean(1))
    return torch.cat(total)

def supplement(raw,texts):
    n=raw['n']; slots=raw['slots']; w=torch.tensor([x.way for x in slots])
    val=raw['data'][:,0]; pairs=raw['matches']; end,inside,prev=torch.tensor(pairs).T
    vok=raw['vocabulary']
    print('\nDisplay conversions (odds gains are relative percent changes, NOT percentage points).')
    print(f'{len(texts):,} poems; {n:,} chosen; {len(pairs):,} matches.')
    for j,name in enumerate(SPLIT):
        both=[]
        for a,title in enumerate(WAY):
            good=(w[:n]==a)&(raw['counts'][:n,j]>0).all(1); x=val[:n,j][good]
            g=ratio(x,0).mean().item(); both.append(g)
            print(f'{name} {title} n={len(x):,} odds={report(g)}, vs same {report(ratio(x,2).mean())}, vs norm {report(ratio(x,3).mean())}')
            if j==0:
                z=x.mean(0)
                for tag,b in [('donor',0),('original',1)]:
                    print(f'    {tag} mean mass % {z[0,b]*100:.4f}% to {z[1,b]*100:.4f}%, change {(z[1,b]-z[0,b])*100:+.4f} pp')
                i=int(good.nonzero()[0,0]); s=slots[i]; t=texts[s.poem]
                print('    first slot only: seed',BASE+s.poem,'cue',t[s.cue],'opposite/same',vok[s.donors[0]]+'/'+vok[s.donors[1]],'prefix',repr(t[:s.slot]),'observed next',t[s.slot],'gain',report(ratio(val[i,0],0)))
        print(name,'balanced',report(sum(both)/2))
    for j,name in enumerate(SPLIT[:2]):
        h=ratio(val[:,j],0); trial=torch.stack([h[end],h[inside]],dim=1)
        a,b=((trial[w[end]==0].mean(0)+trial[w[end]==1].mean(0))/2).tolist()
        print(f'matched balanced {name}: end {report(a)} inside {report(b)} premium {report(a-b)}')
    print('\nPOST HOC only, no change to registered verdict. Matched pairs bootstrap by direction, balanced log means, 95%.')
    h=ratio(val[:,:2],3); diff=h[end,1]-h[inside,1]
    gen=torch.Generator().manual_seed(12910)
    estimates=[boot(diff[w[end]==a],gen,30000) for a in (0,1)]
    print('RNG 12910 precision check 30000 redraws balanced unseen end/inside premium vs unrelated:',interval(sum(estimates)/2))
    strict=torch.tensor([slots[i].slot!=slots[i].han[0] for i in inside])
    assert strict.tolist()==[len(slots[i].han)>1 for i in end]
    gen=torch.Generator().manual_seed(12911)
    print(f'RNG 12911 no opening in either slot; dropped {int((~strict).sum())} one-Han ends; retained {int(strict.sum())}/{len(strict)} pairs, 3000 redraws')
    g=ratio(val[:,:2],0); table=torch.stack((g[end],g[inside],g[end]-g[inside],h[end]-h[inside]),2)
    estimates=[boot(table[(w[end]==a)&strict],gen,3000) for a in (0,1)]
    for label,est in zip((*WAY,'balanced'),estimates+[sum(estimates)/2]):
        for j,name in enumerate(SPLIT[:2]):
            print(f'strictly interior {label} {name} end={interval(est[:,j,0])} inside={interval(est[:,j,1])} premium={interval(est[:,j,2])} premium vs unrelated={interval(est[:,j,3])}')
