"""Audit P3 on identical cached contexts. Suffix from text; control aggregates grouped by donor poem. No target-run imports."""
import sys
sys.dont_write_bytecode=True
from base import *
setup('streak.txt')

def sample(name,n,dense=True):
    a=arm(name); rec=[(j,*l) for j,l in enumerate(a['rec'].tolist()) if l[0]<n]
    slot={(p,t):(i,prev,end) for i,p,t,prev,first,end in rec}
    if dense:
        probs=T.load(CACHE/f'odds-{name}.pt',weights_only=True,map_location='cpu').double()
    else:
        probs=T.zeros((len(rec),len(V)),dtype=F);probs.scatter_(1,a['cand'][:len(rec)].long(),a['own'][:len(rec)].double())
    assert len(rec)==len(probs)==len(slot) and max(i for i,*_ in rec)==len(rec)-1
    assert (probs.sum(1)-1).abs().max()<1e-5
    picks=[]; examples={}
    for j,(seed,s) in enumerate(poems(name)[:n]):
        ended=set()
        for block in lines(s):
            past=[]
            for ln,t,mark,ok in block:
                if (j,t) in slot:
                    i,prev,end=slot.pop((j,t)); assert V[prev]==past[-1] and V[end]==ln[-1]
                    r=sheet[past[-1]]
                    if r>=0:
                        suffix=list(itertools.takewhile(lambda c: sheet[c]==r, reversed(past)))
                        width=len(set(suffix)); strict=len(set(suffix[:3]))==3
                        edges=len(suffix)>=3 and suffix[0]!=suffix[1] and suffix[1]!=suffix[2]
                        if width>=3 and not strict:
                            examples.setdefault('not-three-distinct' if edges else 'not-two-rhymes',(seed,t,''.join(past)))
                        if edges and width<3: examples.setdefault('ABA-excluded',(seed,t,''.join(past)))
                        picks.append((i,j,prev,width,strict,edges,tuple(ended)))
                past.append(ln[-1]);ended.add(I[ln[-1]])
    assert not slot
    i,p,b,u,strict,edges,ended=zip(*picks);idx=T.tensor(i);P=T.tensor(p);prev=T.tensor(b);width=T.tensor(u)
    seen=T.zeros((len(picks),len(V)),dtype=T.bool)
    zz=[(i,c) for i,z in enumerate(ended) for c in z]; seen[tuple(T.tensor(zz).T)]=True
    return probs[idx],P,prev,width,T.tensor(strict),T.tensor(edges),seen,examples,probs

def result(data,select,n,salt,reps,kind='new',sensitivity=False):
    pr,po,prev,width,st,ed,seen,_,_=data
    mask=mates[prev[select]]; seen=seen[select]; targets=(mask & (seen if kind=='echo' else ~seen)).double()
    po=po[select]; pr=pr[select]; rows=row[prev[select]]; actual=(targets*pr).sum(1)
    assert int(rows.min())>=96
    nn=len(po);groups=[];d0=0.;dmatched=0.;minD=nn
    # For each row, aggregate ALL other-row donor distributions by poem, then remove same-poem contributions.
    for r in rows.unique().tolist():
        al=(row==r).nonzero().flatten(); who=(rows==r).nonzero().flatten(); donors=rows!=r
        def group(x):
            M=T.zeros((n,len(al)),dtype=F)
            return M.index_add_(0,po[donors],x[donors][:,al].double())
        M=group(pr); numbers=T.bincount(po[donors],minlength=n).double(); pid=po[who]; targ=targets[who][:,al]; nc=numbers[pid];corr=(targ*M[pid]).sum(1)
        d0+=float(((targ@M.sum(0)-corr)/(numbers.sum()-nc)).sum());minD=min(minD,int((numbers.sum()-nc).min()))
        if sensitivity:
            valid=~seen; Vmass=group(pr*valid); Nv=group(valid)
            probs=(Vmass.sum(0)-Vmass[pid])/(Nv.sum(0)-Nv[pid]).clamp_min(1)
            dmatched+=float((probs*targ).sum())
        groups.append((M,numbers,pid,targ.T,corr,nc))
    lift=float(actual.sum())/d0
    def draw(w):
        den=0.
        for M,numbers,pid,targ,corr,nc in groups:
            wp=w[:,pid]; cn=(w@M)@targ-wp*corr; cd=(w@numbers)[:,None]-wp*nc
            den=den+(wp*cn/cd.clamp_min(1e-9)).sum(1)
        return (w[:,po]@actual)/den
    x=T.cat([draw(w) for w in weights(n,salt,reps)]) if reps else None
    print(f'n={nn:,} ({nn}) poems={len(set(po.tolist()))} minControls={minD} {kind} {float(actual.mean()):.2%} / {d0/nn:.2%} =',tri(lift,x,'.2f') if reps else f'{lift:.2f}',end='')
    if sensitivity: print(f'; donor also unused target (point diagnostic) {dmatched/nn:.2%} lift {float(actual.sum())/dmatched:.3f}',end='')
    if reps: print(' upper <1.5?',ci(x)[1]<1.5,'includes 1?',ci(x)[0]<=1<=ci(x)[1],end='')
    print('')

for nm,n,salt in [('push-4',1000,300),('push-8',500,301),('pointer-off-push-4',500,9300),('STOCK',500,310)]:
    data=sample(nm,n);pr,p,b,w,s,e,seen,ex,d=data; this=w>=3
    print(nm,n,'poems, 376-way odds; rec',len(d),'eligible',len(w))
    if nm=='STOCK':
        allprev=arm(nm)['rec'][:len(d),2];t=d*mates[allprev];r=t.sum(1)
        print(f'STOCK eligible rec including previous without row {len(d):,}; all rhymes under 1% {int((r<.01).sum())}/{len(d)}={(r<.01).double().mean():.1%}; mean {r.mean():.1%} median {r.median():.1%}')
        print('E5 max >=5%,1%,0.2%',*[f'{(t.max(1).values>=z).double().mean():.1%}' for z in (.05,.01,.002)])
    if nm!='STOCK':
        print('suffix vs strict: admitted without 3 distinct trailing',int((this&~s).sum()),'of which without 2 rhyming edges',int((this&~e).sum()),'admitted despite ABA',int((this&e&~s).sum()),'ABA-only rejected',int((e&~this).sum()))
        print('examples (seed, zero-based target position, earlier stanza ends):',ex)
        print('as coded',end=' ');result(data,this,n,salt,2000 if nm!='pointer-off-push-4' else 1000,sensitivity=True)
        print('E4 coded',end=' ');result(data,this,n,9300,1000,'echo')
        print('strict ABC',end=' ');result(data,s,n,salt,2000,sensitivity=True)
        print('strict ABC used',end=' ');result(data,s,n,9300,1000,'echo')
        if nm.startswith('push-'):
            print('two valid edges (incl ABA)',end=' ');result(data,e,n,salt,2000)
            old=sample(nm,1000,False);print('obsolete crosscheck 128, 1000',end=' ');result(old,old[3]>=3,1000,0,0)
        if nm=='pointer-off-push-4':continue
    for z in range(1,6):
        sel=w.clamp_max(5)==z
        if sel.sum()>=20:
            print('S5 coded length',z,end=' ');result(data,sel,n,310,400)
print('exploratory x4 new: 128 candidate odds, all lengths',end=' ')
small=sample('turned-up-4',1000,False);result(small,small[3]>=1,1000,230,400,sensitivity=True)
finish()
