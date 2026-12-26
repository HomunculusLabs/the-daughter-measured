"""Descriptive follow-through on D74 H4. See EXPLORATION.md; not in the verdict."""
from est import *

def make_cues(ids):
    h=th.cat([rms(first_layer(z)[0]) for z in ids.split(B)])
    vectors={}
    for s in ['。','~','我','你','nonmark']:
        mask=ids==m.id[s] if s!='nonmark' else ~th.isin(ids,SIGNS)
        vectors[s]=lin(h[mask].mean(0),A,'k')[:64]
    return vectors

def intervene(g,bank):
    # Score of the token t-2 contains a contribution from the state at t-3.
    ids=g.ids; word=~th.isin(ids,SIGNS); group=love(ids)
    r,t=((ids==DOT)&(TIME>=3)&word.roll(1,1)&word.roll(2,1)).nonzero(as_tuple=True)
    idx=th.arange(len(r)); j=t-2
    q=lin(g.h[r,t],A,'q')[:,:64]; base=lin(g.h[r,t-3],A,'k')[:,:64]
    prev=(q*base).sum(-1)/R
    old=g.a[r,t,j]; orig=g.out[r,t]; target=lin(g.v[r,j],A,'o')
    def closing(u):
        z=g.x[r,t]+(g.other[r,t]+u)
        return draw(rms(z+mlp(z,1))@m.unembed.T+w['bias'][t])[:,OPEN]
    d={'actual.a':old,'actual.p':closing(orig),'actual.score':prev}
    for name,vec in bank.items():
        s=(q*vec).sum(-1)/R; ds=s-prev
        new=(old.logit()+ds).sigmoid()
        # Only the unnormalized mass of slot j changes, all other relative weights fixed.
        bump=old*th.expm1(ds); out=(orig+bump[:,None]*target)/(1+bump[:,None])
        d[name+'.a']=new; d[name+'.p']=closing(out); d[name+'.score']=s
        if name=='。':
            fresh=g.s[r,t].clone(); fresh[idx,j]+=ds; att=fresh.softmax(-1)
            direct=lin((att[:,None]@g.v[r]).squeeze(1),A,'o')
            err=max(float((att[idx,j]-new).abs().max()),float((direct-out).abs().max()))
    return r,group[r,t],th.isin(ids[r,t-3],SIGNS),d,err

def outcome(cases):
    print('\nEXPLORATORY after seeing H4: change ONLY the predecessor key half at t-2; no text, query or value edits; pointer off; ~ draw law.')
    who,lv,mark=[th.cat([row[k] for row in cases]) for k in range(3)]
    gate('patched shifted score vs closed-form weight and write update',max(row[-1] for row in cases))
    stats={k:th.cat([row[3][k] for row in cases]) for k in cases[0][3]}
    for tag,mask in [('愛你。',lv),('other two-word endings',~lv),('mark愛你。',lv&mark),('word愛你。',lv&~mark)]:
        print(tag,int(mask.sum()),'calibration predecessor | shifted score | attention at t-2 | P(~)')
        for s in ['actual','。','~','我','你','nonmark']:
            print(' ',s,*[f'{val(stats[s+u][mask]):.5f}' for u in ['.score','.a','.p']])
        contrast=siteavg(th.stack([stats['。.a']-stats['nonmark.a'],stats['。.p']-stats['nonmark.p']],-1)[mask],who[mask])
        print('  。 minus nonmark: attention',fmt(contrast[:,0]),'P(~)',fmt(contrast[:,1]))
