"""D101-v only: scope and power follow-up per SENSITIVITY.md. Use campaign dpy."""
import sys
sys.dont_write_bytecode=True
from engine import Check,T,LEADS as L,DIG4 as X,NUM,DETS as DET,OTHER as Y,COUNTERS as C,NOUNS as N,provenance,digest
from counting import prefix
import math,random,torch
from contextlib import redirect_stdout
from itertools import product,combinations,permutations
from collections import defaultdict,Counter
from statistics import fmean


def stock_inputs():
    b=[]
    for pool in combinations('花月風雪星人',2):
        for fmt in ('','，'):
            for order in product(pool,repeat=5):
                if len(set(order))==1:continue
                b+=['~'+fmt.join(order)+'。有幾個'+w+'字？'+('' if fmt else '有') for w in pool]
    yield 'B',b
    seq=[''.join(s) for s in permutations('一二三四七',3)]+['一二','二三','四三','三二','十百千']
    yield 'C',[s for code in seq for s in prefix(code)]
    mids=list(X+'二'+Y+DET)
    yield 'D',[l+x for x in mids+['第',''] for l in L]
    yield 'tag control',[l+x for l in L for x in X]
    yield 'EF',[l+x+c for x in mids+[''] for l in L for c in C]


def allsingle(m):
    def probs(txts,cache):
        z=m.model.forward(torch.tensor(list(map(m.ids,txts))),cache)[:,-1]
        z[:,1]=-math.inf
        return (z/T).softmax(-1)
    allvals=[];sub=[]
    for lab,txt in stock_inputs():
        groups=defaultdict(list)
        for t in txt:groups[len(t)].append(t)
        rec=[]
        for n,part in groups.items():
            for j in range(0,len(part),64):
                batch=part[j:j+64]
                p=probs(batch,{} if lab=='C' else None)
                for i,t in enumerate(batch):
                    e=(probs([t],None)[0]-p[i]).abs()
                    item=(e.max().item(),t,m.name(e))
                    if i+j==0:sub.append(item)
                    rec.append(item)
        print('Full',lab,'count',len(rec),'maximum',max(rec));allvals+=rec
    print('Sentinel count',len(sub),'max',max(sub),'formatted',f'{max(sub)[0]:.4g}')
    print('All stock calls checked',len(allvals),'max',max(allvals),'formatted',f'{max(allvals)[0]:.4g}','higher than sentinel max',sum(t[0]>max(sub)[0] for t in allvals))
    assert len(sub)==22 and len(allvals)==3800 and max(allvals)[0]<1e-11


def power(m):
    exclude=set(''.join(L)+X+Y+N+C+NUM+DET+'第')
    choices=[c for i,c in enumerate(m.v) if '一'<=c<='鿿' and c not in exclude and m.w['descriptors'][58,i]<=.3]
    v=choices+list(X+Y)
    data,_=m.sample([l+x for l in L for x in v])
    pooled={x:torch.stack([data[l+x].exp() for l in L]).mean(0) for x in v}
    def mean(xs):return torch.stack([pooled[x] for x in xs]).mean(0)
    pn,pc=mean(X),mean(Y);ii=m.ids(N);jj=m.ids(C)
    print('D keyed noun control breakdown; across-lead means')
    print('group',' '.join(N),'pooled_mass')
    for group in [X,Y,*Y,Y.replace('冬',''),Y.replace('夏','')]:
        row=mean(group)[ii]
        print(group,*[f'{v:.9f}' for v in row],f'{row.sum():.8f}')
    ratios=pn[ii]/pc[ii]
    print('per-noun ratios',*[f'{c}:{r:.4f}x' for c,r in zip(N,ratios)])
    print('noun rises',str(int((ratios>1).sum()))+'/9','rising',''.join(c for c,r in zip(N,ratios) if r>1),'falling',''.join(c for c,r in zip(N,ratios) if r<1))
    print('summed ratio',f'{pn[ii].sum()/pc[ii].sum():.4f}x','without 冬',f'{pn[ii].sum()/mean(Y.replace("冬",""))[ii].sum():.4f}x','without 夏',f'{pn[ii].sum()/mean(Y.replace("夏",""))[ii].sum():.4f}x')
    print('D sensitivity: size-matched null quartets (descriptive only; sampling glyph sets, not poems or users)')
    print('eligible unrelated alternatives',len(choices),'control arm',Y)
    masses={k:p[jj].sum().item() for k,p in pooled.items()}
    base=fmean(masses[k] for k in Y);obs=fmean(masses[k] for k in X)/base
    best=sorted(choices,key=masses.get,reverse=True)[:4]
    print('best possible alternative quartet',''.join(best),'ratio',f'{fmean(masses[k] for k in best)/base:.4f}x','observed',f'{obs:.4f}x')
    rng=random.Random(20261225);D=20000
    cases=[rng.sample(choices,4) for _ in range(D)]
    arr=torch.stack([pooled[k][jj] for k in choices]);idx={k:i for i,k in enumerate(choices)}
    group=arr[torch.tensor([[idx[k] for k in w] for w in cases])]
    ctrl=pc[jj];ratios=group.mean(1).sum(1)/base
    score=(ratios>=2)&((group.mean(1)>ctrl).sum(1)>=7)&(group[:,1:,:].mean(1).sum(1)/base>=1.5)
    print('Random seed 20261225: unrelated D-gate passes',str(int(score.sum()))+'/'+str(D),f'{score.double().mean():.3%}','at least actual lift',str(int((ratios>=obs).sum()))+'/'+str(D),'max',f'{ratios.max():.4f}x')
    print('Extra-prompt max independent vs stock error',m.maxerr)

@torch.inference_mode()
def run():
    signatures=provenance('start')
    print('Verifier-only supplementary exploration. Scope was stated before supplementary computation.',digest('SENSITIVITY.md'),digest('sensitivity.py'))
    m=Check();allsingle(m);power(m)
    assert signatures==provenance('end')
    print('Supplementary checks complete; no gate changes.')

if __name__=='__main__':
    with open('sensitivity.txt','w',encoding='utf8',buffering=1) as f,redirect_stdout(f):run()
    print('See sensitivity.txt')
