"""Ancillary counterfactuals, locked separately. Not used to set primary verdict."""
import sys
sys.dont_write_bytecode=True
from support import *
from collect import by_poem
from analyze import fmt,ci,bootstrap,share,centers
from rotate import disrupt
from fresh import Engine

SUPP='efc411ef511cbfc7213ceac914c44fcbd225cb369404b4877d2a2b1e7e15d275'

def validate_shifts(m,ids,ix,ts,b,copy,match,cues):
    # Rebuild *key vectors*, not multipliers, on 24 prefixes sampled across the ordered queries.
    # Recompute the full softmax from both banks of logits using the stock final hidden rows.
    idx=torch.linspace(0,len(ix)-1,steps=24).round().long()
    rows=ix[idx]; clocks=ts[idx]
    fast=disrupt(b[idx],copy[idx],ids[rows,:K],clocks,match[idx],cues[idx])
    proxy=copy_model(m)
    state=[]
    def save(h,n,j):
        if n=='pointer': state.append(h[0])
        return m._scores(h,n,j)
    proxy._scores=save
    errs=[]; rotations=0
    for i,(r,t) in enumerate(zip(rows.tolist(),clocks.tolist())):
        page=ids[r,:t+1]
        proxy.forward(page[None])
        h=state.pop(); W=m.W
        q=W['pointer.q']@h[-1]; keys=h@W['pointer.k'].T
        low=torch.stack([torch.roll(keys[:-1,:64],int(k),0) for k in range(t)])
        shifted=torch.cat([torch.nn.functional.pad(low,(0,0,1,0)),keys[None,:,64:].expand(t,-1,-1)],-1)
        scores=shifted@q/(len(q)**.5)+W['position.2'][t,:t+1]
        vocab=m.unembed@h[-1]+W['bias'][t]
        renorm=scores.logsumexp(1,keepdim=True)
        fixed=scores-renorm+renorm[0]
        uniform=torch.full_like(scores,float(renorm[0])-torch.log(torch.tensor(t+1,dtype=DT)))
        ismatch=torch.nn.functional.pad(page[:-1]==m.id['。'],(1,0))
        for name,z in [('stock',scores[:1]),('rotated',scores[1:]),('fixed',fixed[1:]),('uniform',uniform[:1])]:
            pooled=torch.cat([vocab.expand(len(z),-1),z],1).softmax(1)
            mass=pooled[:,384:]; raw=pooled[:,:384].scatter_add(1,page.expand(len(z),-1),mass)
            raw[:,1]=0
            target=raw.pow(1/TEMP)
            close=(target[:,0]/target.sum(1)).mean()
            budget=mass.sum(1); located=mass[:,ismatch].sum(1)/budget
            for kind,value in [('',close),('gate_',budget.mean()),('match_',located.mean())]:
                errs.append(float(abs(value-fast['rot_'+kind+name][i])))
        rotations+=t-1
    say('Literal vector rotation vs multiplier method: prefixes',len(idx),'nonzero shifts',rotations,'comparisons',len(errs),'maximum abs error across P(~)/gate/match means',f'{max(errs):.3e}')
    assert max(errs)<1e-9

def copy_model(m):
    import copy
    return copy.copy(m)

def first_counts():
    for arm in ARMS:
        ids=take('old-'+arm+'.pt')['ids']
        pct=[100*float((ids[:,1:top+1]==0).any(1).double().mean()) for top in (40,41)]
        say('Anchor exploratory first ~ by draw 40 / 41 (= at most 40 preceding non-~), %',arm, f'{pct[0]:.2f}',f'{pct[1]:.1f}')

def deletion(m):
    data=take('new-on.pt'); ids=data['ids']
    page=ids[:,:K]; stop=page==m.id['。']; late=depth(page)>=41
    ix,ts=torch.where(stop&late)
    visible=torch.arange(K)<=ts[:,None]
    copy=data['pointers'][late[stop]]; b=data['base']; cues=data['cues']
    labels=page[ix]
    matches=torch.nn.functional.pad(stop[ix,:-1],(1,0))&visible
    validate_shifts(m,ids,ix,ts,b,copy,matches,cues)
    kept=copy.masked_fill(matches&(labels!=0),0.)
    raw_budget=copy.sum(1,keepdim=True)
    new_budget=kept.sum(1,keepdim=True)/(kept.sum(1,keepdim=True)+b.sum(1,keepdim=True))
    cond=b/b.sum(1,keepdim=True)
    original=copy/raw_budget
    remaining=kept/kept.sum(1,keepdim=True)
    assert torch.isfinite(remaining).all()
    def ablate(g,r):
        return cool(((1-g)*cond).scatter_add(1,labels,g*r))[:,0]
    tab={'n':by_poem(ix),'B':by_poem(ix,data['pred'][ix,ts,1,0])}
    for label,g,r in [('intact',raw_budget,original),('amount',new_budget,original),('where',raw_budget,remaining),('both',new_budget,remaining)]:
        tab[label]=by_poem(ix,ablate(g,r))
    ref=take('new-by-seed.pt')
    for src,tgt in [('intact','onlate0'),('B','onlate1'),('both','delete')]:
        assert torch.allclose(tab[src],ref[tgt],rtol=0,atol=1e-9)
    archive('deletion-by-seed.pt',tab)
    out=bootstrap(tab,322792000)
    a,g,r,z,b=[out[key]/out['n'] for key in ('intact','amount','where','both','B')]
    say('Deletion accounting: P(~) %, recovery vs B-A')
    for label,value in [('intact',a),('change gate only',g),('change route only',r),('change both',z),('vocab',b)]:
        say(label,fmt(100*value,'.3f'),fmt((value-a)/(b-a)))
    w=share(a,g,r,z)
    say('Gate share of deletion effect mean of orders',fmt(w),'route share',fmt(1-w),'lower gate >2/3',ci(w)[0]>2/3)
    say('Gate share if changed first',fmt((g-a)/(z-a)),'gate share if changed last',fmt((z-r)/(z-a)))
    say('Deletion-specific gate part pp',fmt(100*w*(z-a),'+.3f'),'route part pp',fmt(100*(1-w)*(z-a),'+.3f'))

def pairs(m):
    # For a virtual 愛 at t+1, the engine reads keys through t and a current token.
    # It only writes value[t+1], right Key[t+1] and delayed Key[t+2], all of which
    # are overwritten before use when reading the next REAL token at t+1.
    net=Engine(m); ai=m.id['愛']; ni=m.id['你']; worst=0.; tested=0
    s={'n':torch.full((M,),K-1,dtype=DT)}
    for arm in ['on','off']:
        d=take('new-'+arm+'.pt'); x=d['ids']; pred=d['pred']
        acc=[]
        for j in range(0,M,125):
            seq=x[j:j+125,:K].clone(); n=len(seq);net.reset(n)
            prob=torch.zeros(n,2,dtype=DT); cols=targets(m)
            for t in range(K-1):
                on,off,*_=net.next(seq,t,False)
                # End-to-end check on the replayed prefixes, including after hypothetical writes.
                got=torch.stack([on[:,cols],off[:,cols]],1)
                err=float((got-pred[j:j+n,t]).abs().max())
                worst=max(worst,err)
                before=seq[:,t+1].clone();seq[:,t+1]=ai
                yes,no,*_=net.next(seq,t+1,False)
                if j%1250==0 and t in (0,11,26,43,64,78):
                    p,q,_,_=stock(m,seq[:2,:t+2])
                    worst=max(worst,float((p[:,-1]-yes[:2]).abs().max()),float((q[:,-1]-no[:2]).abs().max()))
                    tested+=2
                seq[:,t+1]=before
                prob[:,0]+=on[:,ai]*yes[:,ni]
                prob[:,1]+=off[:,ai]*no[:,ni]
            assert worst<1e-9
            acc.append(prob)
            if (j+n)%1000==0: stamp(f'joint {arm} {j+n}')
        s[arm+'ON'],s[arm+'OFF']=torch.cat(acc).T
    say('Joint test',2*M*(K-1),'eligible prefixes; literal extensions',tested,'max abs natural and virtual error',f'{worst:.3e}')
    archive('joint-by-seed.pt',s)
    out=bootstrap(s,322792000)
    vals=[out[k]/out['n'] for k in ['onON','onOFF','offON','offOFF']]
    a,b,c,d=[v.log() for v in vals]; w=share(a,b,c,d)
    say('Actual joint P(愛你) per 1000 eligible slots A B C D',centers(*(1000*v for v in vals),f='.4f'))
    say('Joint log total',fmt(d-a),'direct share',fmt(w),'bar 2/3',bool(w[0]>=2/3))
    say('Joint direct routes',fmt((b-a)/(d-a)),fmt((d-c)/(d-a)))
    ref=take('new-by-seed.pt')
    # Same bootstrap indices for paired comparison against the registered product-of-means metric.
    small={k:v for k,v in ref.items() if ('entry' in k or 'exit' in k or 'loven' in k or k=='one')}
    old=bootstrap(small,322792000)
    mix=[(old[h+'entry'+r]/((K-1)*old['one'])*old[h+'exit'+r]/old[h+'loven']).log() for h in ['on','off'] for r in ['0','1']]
    say('Joint share minus original log-factor direct share',fmt(w-share(*mix),'+.4f'))

@torch.inference_mode()
def run():
    assert sys.argv[1:] in (['delete'],['joint'])
    mode=sys.argv[1]; label='Ancillary '+mode
    m=start(label)
    say('SUPPLEMENT.md sha256',digest('SUPPLEMENT.md'),'supplement.py',digest('supplement.py'))
    assert digest('SUPPLEMENT.md')==SUPP
    if mode=='delete':
        first_counts();deletion(m)
    else: pairs(m)
    assert digest('SUPPLEMENT.md')==SUPP
    assure(label+' END')

if __name__=='__main__':run()
