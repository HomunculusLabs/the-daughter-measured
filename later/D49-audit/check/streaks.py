"""Independent P3 from raw poem and conditional odds. Direct all-site comparison kernel for resampling."""
import sys
sys.dont_write_bytecode=True
from vbase import *
receipt('streaks.txt')

def extract(nm,n,wide):
    ar=cache(nm);r=ar['rec']; mask=r[:,0]<n; rec=r[mask];assert T.equal(r[:len(rec)],rec)
    if wide:prob=cache(nm,'odds').double()
    else:prob=T.zeros((len(rec),len(V)),dtype=F).scatter_(1,ar['cand'][mask].long(),ar['own'][mask].double())
    assert len(prob)==len(rec) and (prob.sum(1)-1).abs().max()<1e-5
    if nm=='STOCK':
        small=int(((prob*match[rec[:,2]]).sum(1)<.01).sum());print('stock under 1%',f'{small}/{len(rec)}={small/len(rec):.1%}','first',n,'poems');return
    by={(p,t):(k,a,y) for k,(p,t,a,x,y) in enumerate(rec.tolist())};result=[];unit=[];used=[]
    for p,(seed,text) in enumerate(itertools.islice(raw(nm),n)):
        seen=set()
        for stanza in stanzas(text):
            uniq=set();trail=[];last=None;row=-1
            for tok,t,_,_ in stanza:
                here=ids[tok[-1]]
                if last is not None and text[t+1] in '。？！~\n':
                    k,previous,end=by.pop((p,t));assert previous==last and end==here
                    if row!=-1:
                        strict=len(trail)>=3 and len(set(trail[-3:]))==3
                        edges=len(trail)>=3 and trail[-3]!=trail[-2] and trail[-2]!=trail[-1]
                        result.append([k,p,row,previous,len(uniq),int(strict),int(edges)]);used.append(list(seen));unit.append((seed,t,M.decode(trail)))
                if R[tok[-1]]!=row:trail=[];uniq=set()
                last=here;row=R[tok[-1]];trail.append(last);uniq.add(last);seen.add(last)
    assert not by
    index,po,rr,prev,sz,s,e=T.tensor(result).T
    already=T.zeros((len(used),len(V)),dtype=T.bool)
    ij=[(i,j) for i,ls in enumerate(used) for j in ls];already[tuple(T.tensor(ij).T)]=True
    print(nm,'n',n,'wide',wide,'recorded',len(rec),'has previous row',len(index))
    return prob[index],po,rr,prev,sz,s.bool(),e.bool(),already,unit

def compare(d,wh,n,tag,seed,draws,echo=False,inject=False):
    q,p,r,a,l,s,e,u,units=d; q,p,r,a,u=(z[wh] for z in (q,p,r,a,u)); target=(match[a] & (u if echo else ~u)).double()
    # positive control: make all new targets on a site's running row 4x heavier and renormalize
    if inject:
        q=q*(1+3*target);q=q/q.sum(1,keepdim=True)
    actual=(target*q).sum(1);m=len(p);N=len(set(p.tolist()));
    if draws:
        cols=(target.sum(0)>0);kern=target[:,cols]@q[:,cols].T
        ok=(p[:,None]!=p[None,:]) & (r[:,None]!=r[None,:]);kern.masked_fill_(~ok,0.)
        ct=T.zeros((m,n),dtype=F).index_add_(1,p,ok.double());mass=T.zeros_like(ct).index_add_(1,p,kern)
        assert (ct.sum(1)>0).all();w=resample(n,seed,draws)
        observed=w[:,p]@actual; ctrl=[]
        for b in w.split(125):
            denom=b@ct.T; assert ((denom>0)|(b[:,p]==0)).all()
            ctrl.append((b[:,p]*(b@mass.T)/denom.clamp_min(1)).sum(1))
        null=T.cat(ctrl); lift=observed/null
        print(tag,'used' if echo else 'new',f'{m:,}',f'n={m} poems={N}',f'{observed[0]/m:.2%} vs {null[0]/m:.2%}',show(lift,'.2f'))
        return bounds(lift)
    # Point checks only for larger exploratory or obsolete sample. Sum row-specific subset per focal site in chunks.
    ctrl=[]
    for b in T.arange(m).split(200):
        yes=((p[b,None]!=p[None,:]) & (r[b,None]!=r[None,:])).double()
        ctrl.append((((yes@q)*target[b]).sum(1)/yes.sum(1)))
    v=T.cat(ctrl);print(tag,m,f'{actual.mean():.2%} vs {v.mean():.2%}',f'{actual.mean()/v.mean():.2f}')

extract('STOCK',500,True)
for nm,n,salt in [('push-4',1000,300),('push-8',500,301),('pointer-off-push-4',500,9300)]:
    d=extract(nm,n,True);_,p,_,_,k,s,e,_,ex=d;coded=k>=3
    print('non-strict',int((coded&~s).sum()),'lack two edges',int((coded&~e).sum()),'excluded ABA',int((e&~coded).sum()))
    for cond in [coded&~e,e&~coded]:print('first mismatch',ex[cond.nonzero()[0].item()])
    if nm=='push-4':
        compare(d,k>=5,n,'longest 5+ distinct',310,400)
        compare(d,s,n,'positive-control diagnostic 4x injected weight; strict',salt,400,inject=True)
    if not nm.startswith('pointer'):
        for label,pick in [('coded',coded),('ABC',s),('two edges',e)]:
            est=compare(d,pick,n,label,salt,2000);assert est[2]<1.5
        old=extract(nm,1000,False); compare(old,old[4]>=3,1000,'old 128-candidate',0,0)
    if nm!='push-8':
        for label,pick in [('coded',coded),('ABC',s)]:compare(d,pick,n,label,9300,1000,echo=True)
explore=extract('turned-up-4',1000,False);compare(explore,explore[4]>=1,1000,'sheet x4 all widths 128-candidate',0,0)
print('P3 both upper bounds <1.5 for coded, ABC and two-edge definitions');done()
