"""D110-v. Rebuild every seed and period independently. No D110 imports or external writes."""
import sys
sys.dont_write_bytecode=True
from pathlib import Path
import hashlib, time, os, math, copy
from collections import defaultdict
import torch as th
sys.path.insert(0,str(Path('../../tools').resolve()))
import common

DIR=Path('../20261227-burn-D110')
WEIGHTS=Path(common.WDIR)/'model.safetensors'
def hashf(f): return hashlib.sha256(Path(f).read_bytes()).hexdigest()
assert Path.cwd().name=='20261227-burn-D110-v'
assert hashf(WEIGHTS)=='7a1e5c2a1074104870392f6f1f6995eb4e647aa276b9835d286857a66c36ba90'
assert hashf('PREREG.md')=='8a1f2f4fc85e8213fa7a1b9d2729e084bec65dfb5e1fff4878daa0897881d844'
assert hashf(DIR/'PREREG.md')=='c783757ae584aa6c7930e79f9432501a67c580e8ba52ec415e302e8bd266b3ef'
T=80
TEMP=.85
CAL=range(487319001,487319513)
TEST=range(487319513,487322585)
start=time.monotonic()
errors=defaultdict(float)
def check(tag,a,b):
    err=float((a-b).abs().max()); assert err<1e-9,(tag,err)
    errors[tag]=max(errors[tag],err)
def log(*args):
    print(*args,file=out,flush=True)
    print(*args,flush=True)
def hashes(tag):
    for f in [WEIGHTS,Path('PREREG.md'),Path('rebuild.py'), DIR/'PREREG.md',DIR/'analyze.py',DIR/'output.txt',Path(common.ROOT)/'daughter.py']:
        log(tag,f,hashf(f))

def norm(x): return x*th.rsqrt(x.square().mean(-1,keepdim=True)+1e-6)
def cool(x):
    # x is pooled raw mass; power instead of a second log-softmax
    y=x.pow(1/TEMP); y[...,1]=0
    return y/y.sum(-1,keepdim=True)
def gen(m,seeds):
    """An incremental implementation storing UNSHIFTED keys, adding past and current scores separately."""
    W=m.W; size=len(seeds); width=m.c['width']; half=width//2
    table=th.full((size,T+1),m.id['~'],dtype=th.long)
    r=[th.Generator().manual_seed(seed) for seed in seeds]
    keys={}; values={}
    # record the two parts of the pointer score for independent redistributions
    prev=th.zeros(size,T,T); local=th.zeros_like(prev); proposed=th.zeros(size,T,T)
    def dot(a,b): return th.einsum('bi,bji->bj',a,b)*width**-.5
    def address(prefix,h,head,t):
        if t==0: keys[prefix]=th.empty(size,T,width)
        buf=keys[prefix]
        buf[:,t]=th.nn.functional.linear(h,W[prefix+'.k'])
        u,v=th.nn.functional.linear(h,W[prefix+'.q']).chunk(2,dim=-1)
        own=dot(v,buf[:,:t+1,half:])+W[f'position.{head}'][t,:t+1]
        past=dot(u,buf[:,:t,:half]); z=own.clone(); z[:,1:]+=past
        if prefix=='pointer':
            local[:,t,:t+1]=own; prev[:,t,1:t+1]=past
        return z
    for t in range(T):
        x=m.embed[table[:,t]]
        for l in range(m.c['layers']):
            layer=f'layers.{l}'; h=norm(x)
            for i in range(m.c['heads']):
                prefix=f'{layer}.heads.{i}'
                logits=address(prefix,h,i,t)
                if not t: values[prefix]=th.empty(size,T,width)
                values[prefix][:,t]=h@W[prefix+'.v'].T
                o=th.einsum('bt,bti->bi',logits.softmax(-1),values[prefix][:,:t+1])
                x=x+o@W[prefix+'.o'].T
            x+=th.relu(norm(x)@W[layer+'.first'].T)@W[layer+'.second'].T
        h=norm(x); p=address('pointer',h,m.c['heads'],t)
        words=th.nn.functional.linear(h,m.unembed,W['bias'][t]); denom=th.logaddexp(p.logsumexp(1),words.logsumexp(1))
        slots=th.exp(p-denom[:,None]); proposed[:,t,:t+1]=slots
        mass=th.exp(words-denom[:,None]); mass.scatter_add_(1,table[:,:t+1],slots)
        table[:,t+1]=th.stack([th.multinomial(row,1,generator=g) for row,g in zip(cool(mass),r)]).flatten()
    return table,prev,local,proposed

def paths(m,seeds,name):
    # Different reads: ordinary stock forward + cache, and OFF via no finite pointer slot.
    nop=copy.copy(m)
    def only_words(x,which,i):
        if which=='pointer': return x.new_full((x.shape[0],x.shape[1],x.shape[1]),-th.inf)
        return m._scores(x,which,i)
    nop._scores=only_words
    texts=[]; results=defaultdict(list); mismatch=0; slices=0; final_stops=0
    for offset in range(0,len(seeds),128):
        ss=seeds[offset:offset+128]
        tokens,prior,here,cand=gen(m,ss); assert (tokens!=1).all()
        texts+=list(map(m.decode,tokens.tolist()))
        x=tokens[:,:-1]; cache={}; lp=m.forward(x,cache)
        check('copy incremental vs stock (all slots)',cand,cache['copy'])
        lp2=lp.clone(); lp2[...,1]=-th.inf; replay=(lp2/TEMP).softmax(-1)
        for row,seed in enumerate(ss):
            rng=th.Generator().manual_seed(seed)
            actual=th.cat([th.multinomial(p,1,generator=rng) for p in replay[row]])
            mismatch+=int((actual!=tokens[row,1:]).sum())
        idx,t=(x==m.id['。']).nonzero(as_tuple=True)
        final_stops+=int((tokens[:,-1]==m.id['。']).sum())
        v=nop.forward(x)[idx,t].exp(); c=cache['copy'][idx,t]; g=c.sum(1); y=x[idx]
        assert (t>=1).all() and (g>0).all() and (g<1).all()
        joint=((1-g[:,None])*v).scatter_add(1,y,c)
        check('full OFF / raw stock',joint,lp[idx,t].exp()); check('all stock probabilities',cool(joint),replay[idx,t])
        for r in (0,len(idx)//2,len(idx)-1):
            clipped=x[idx[r],:t[r]+1].unsqueeze(0)
            check('clipped stock',m.forward(clipped)[0,-1].exp(),joint[r]); check('clipped OFF',nop.forward(clipped)[0,-1].exp(),v[r]); slices+=1
        batch={'text':y,'p':idx+offset,'t':t,'gate':g,'v':v,'q':c/g[:,None], 'stock':replay[idx,t,0], 'observed':tokens[idx,t+1]==0,'prev':prior[idx,t],'local':here[idx,t]}
        for field,value in batch.items(): results[field].append(value)
        if (offset+len(ss))%512==0: print(name,offset+len(ss),'elapsed',round(time.monotonic()-start,2),flush=True)
    fingerprint=hashlib.sha256(b'\0'.join(x.encode() for x in texts)).hexdigest()
    log(name,'seeds',seeds[0],seeds[-1],len(seeds),'draws',len(seeds)*T,'mismatches',mismatch,'clipped',slices,'excluded terminal full stops (no next draw)',final_stops,'digest',fingerprint)
    assert not mismatch and fingerprint in (DIR/'output.txt').read_text()
    data={k:th.cat(a) for k,a in results.items()}; annotate(m,data)
    return data

def annotate(m,d):
    # Parse ordinary Python prefixes, not padded positions. Tie-break by left-to-right scan.
    fields=defaultdict(list); til=m.id['~']; stop=m.id['。']
    han={i for i,ch in enumerate(m.vocab) if '\u4e00'<=ch<='\u9fff' and len(ch)==1}
    for seq,t in zip(d['text'].tolist(),d['t'].tolist()):
        x=seq[:t+1]; slots=[i for i,k in enumerate(x) if k==til]; a=slots[-1]
        pairs=[j for j in slots if j and x[j-1]==stop]; before=[j for j in pairs if j<a]
        old=before[-1] if before else -1
        b=j=-1
        if a in pairs and t-a<=5:
            ordered=sorted((i for i,c in enumerate(x) if c in han), key=lambda i:abs(i-a))
            b=next((i for i in ordered if x[i-1] in han),-1)
            if b>=0: j=next((i for i in ordered if x[i]!=x[b]),-1)
        tags=dict(a=a,K=len(slots),internal=a in pairs,old=old,b=b,j=j,depth=t-a)
        for key,val in tags.items(): fields[key].append(val)
    d.update({k:th.tensor(a) for k,a in fields.items()})
    d['Y']=d['internal']&(d['depth']<=5)
    d['seen']=th.arange(T)[None,:]<=d['t'][:,None]; d['mark']=d['seen'] & (d['text']==til)
    assert (d['mark'].sum(1)==d['K']).all() and (d['q'][~d['seen']]==0).all()

def fit(d):
    y=d['Y']; g=d['gate'][y]; k=d['K'][y].double(); other=d['t'][y]+1-k
    target=(g*(d['q'][y]*d['mark'][y]).sum(1)).mean()
    # Newton in multiplier space (no beta bisection).
    u=th.tensor(1.)
    for _ in range(20):
        den=k*u+other
        u=u-( (g*k*u/den).mean()-target ) / (g*k*other/den.square()).mean()
    attained=(g*k*u/(k*u+other)).mean(); check('calibration',attained,target)
    log('calibration Y',int(y.sum()),'raw target %.9f achieved %.9f multiplier %.6f beta %.8f'%(target,attained,u,u.log()))
    return float(u)

def score(d,m,u):
    t=d['t']; a=d['a']; g=d['gate']; x=d['text']; v=d['v']; base=(1-g[:,None])*v
    valid=d['seen']; M=d['mark']; n=len(t); index=th.arange(n); z=d['q']
    off=cool(v)[:,0]; H={k:d[k] for k in ['p','t','K','depth','a','internal','old','b','j','gate','observed']}
    H['off']=off*100; H['observed']=H['observed'].double()*100; H['displaced']=100*g*v[:,0]
    assert not z[~valid].any()
    ps=m.W['position.2'][t,:T]; pos=th.exp(ps)*valid
    pos/=pos.sum(1,keepdim=True)
    tilted=valid.double(); tilted[M]=u; tilted/=tilted.sum(1,keepdim=True)
    older=tilted.clone(); target=(a>0)
    older[index[target],a[target]]=0
    older[ M & (th.arange(T)<a[:,None]) ]*=(d['K']/(d['K']-1).clamp_min(1))[:,None].expand_as(older)[M & (th.arange(T)<a[:,None])]
    def evaluate(name,Q):
        assert not Q[~valid].any() and Q.min()>=0
        weights=Q*g[:,None]; check('raw gate (unchanged)',weights.sum(-1),g)
        raw=base.scatter_add(1,x,weights); check('all mass',raw.sum(1),1.)
        prob=cool(raw); close=prob[:,0]
        if name=='stock': check('self delivery',close,d['stock'])
        values(name,close,Q[index,a],(Q*M).sum(1),raw[:,0]); return raw
    def values(name,c,opening,tot,raw):
        H['prob'+name]=c*100; H['B'+name]=(c-off)*100; H['R'+name]=(raw-v[:,0])*100
        H['a'+name]=opening; H['m'+name]=tot; H['copy'+name]=tot*g; H['loss'+name]=z[index,a]-opening
        check('raw g(q−v)',H['R'+name],100*g*(tot-v[:,0]))
    native=evaluate('stock',z)
    evaluate('U',valid.double()/valid.sum(1,keepdim=True)); evaluate('P',pos)
    tiltraw=evaluate('tilt',tilted); otherraw=evaluate('older',older)
    check('older tilt raw',tiltraw,otherraw);check('older tilt sampler',cool(tiltraw),cool(otherraw))
    assert (H['aolder'][target]==0).all()
    # All shifts of the incremental delayed term (leftwards); score in the reduced
    # alphabet of observed slots + one constant powered-denominator remainder.
    rot=th.empty(n,4); count=0
    for length in range(1,T):
        starts=th.arange(length); ix=(starts[:,None]+starts[None,:])%length
        L=length+1
        for rows in (t==length).nonzero().flatten().split(96):
            if not len(rows): continue
            ids=x[rows,:L]; nr=len(rows); row=th.arange(nr)
            scores=d['local'][rows,None,:L].expand(-1,length,-1).clone()
            scores[:,:,1:]+=d['prev'][rows,1:L][:,ix]
            Q=scores.softmax(2);check('unrotated q vs cache',Q[:,0],z[rows,:L])
            weights=Q*g[rows,None,None];check('raw gate (unchanged)',weights.sum(2),g[rows,None])
            # Unique vocab labels are compacted per batch row via sort scatter (always includes ~ as bin 0).
            sid,order=ids.sort(1); new=th.ones_like(sid); new[:,1:]=(sid[:,1:]!=sid[:,:-1]); rank=new.cumsum(1)-1
            addr=th.zeros_like(ids).scatter_(1,order,rank)
            include=th.zeros(nr,m.c['vocab'],dtype=th.bool).scatter_(1,ids,True)
            only=base[rows].clone(); only[:,1]=0
            const=(only.masked_fill(include,0)**(1/TEMP)).sum(1)
            init=th.zeros(nr,L).scatter_(1,rank,only.gather(1,sid))
            mass=init[:,None,:].expand_as(Q).scatter_add(2,addr[:,None,:].expand_as(Q),weights)
            power=mass.pow(1/TEMP); close=power[:,:,0]/(const[:,None]+power.sum(2))
            check('unrotated sampling vs stock',close[:,0],d['stock'][rows])
            summary=th.stack([close,Q[row,:,a[rows]],(Q*(ids[:,None,:]==0)).sum(2),mass[:,:,0]],dim=2)
            rot[rows]=summary[:,1:].mean(1) if length>1 else summary[:,0]; count+=nr*(length-1)
    assert count==int((t-1).sum()); log('test periods',n,'rotations',count,'t=1',int((t==1).sum()))
    values('R',*rot.T)
    # Delivered-label swap evaluated as probability transfer on the two CHARACTER bins.
    b=d['b']; j=d['j']; old=d['old']; use=d['Y']&(b>=0)&(j>=0)
    subset=use & (old>=0)
    for label,w in [('swap',a),('prompt',th.zeros_like(t)),('Han',j),('prior',old)]:
        r=index[subset if label=='prior' else use]; left=w[r]; right=b[r]
        i=x[r,left]; k=x[r,right]; assert (i!=k).all()
        diff=g[r]*(z[r,left]-z[r,right]); m2=native[r].clone(); l=th.arange(len(r))
        m2[l,i]-=diff; m2[l,k]+=diff
        assert m2.min()>0; check('id swap raw sum',m2.sum(1),1.); check('id swap tilde loss',native[r,0]-m2[:,0],diff*(i==0))
        H[label]=th.full((n,),th.nan); H[label][r]=100*(cool(m2)[:,0]-off[r]); H['q_'+label]=z[index,w]
    H.update(q_a=z[index,a],q_b=z[index,b],q_drop=z[index,a]-z[index,b],lag_diff=(a-b).abs(),q_pos_drop=pos[index,a]-pos[index,b],q_prior_margin=z[index,a]-z[index,old],p_prior_margin=pos[index,a]-pos[index,old])
    H['excess']=H['q_prior_margin']-H['p_prior_margin']; H['stock']=H['Bstock']
    log('Y',int(d['Y'].sum()),'no donor',int((d['Y']&(b<0)).sum()),'no other after donor',int((d['Y']&(b>=0)&(j<0)).sum()),'eligible',int(use.sum()),'prior',int(subset.sum()))
    return H

@th.inference_mode()
def main():
    hashes('START'); th.set_default_dtype(th.float64); m=common.load(threads=1)
    log('D110-v',th.__version__,'CPU',m.embed.device,m.embed.dtype,'threads',th.get_num_threads(),'nice',os.nice(0),'T',TEMP,'draws',T)
    assert m.id['~']==0 and m.id['＊']==1 and th.get_num_threads()==1 and m.embed.dtype==th.float64
    pos=m.W['position.2']
    for lag in range(T):
        vals=pos.diagonal(-lag)[:T-lag]; check('position table by distance',vals,vals[0])
    ritual=m.generate('~',T,temperature=TEMP,seed=20261227)+'\n'
    assert ritual==(DIR/'poem.txt').read_text(); log('ritual exact replay 20261227',hashf(DIR/'poem.txt'))
    u=fit(paths(m,CAL,'calibration'))
    findings=score(paths(m,TEST,'test'),m,u)
    for tag,e in sorted(errors.items()): log('max error',tag,format(e,'.4e'))
    hashes('END'); log('numerical gates PASS at 1e-9')
    th.save(findings,'stats.pt'); log('per-period scalars only stats.pt',hashf('stats.pt'))
if __name__=='__main__':
    with open('engine.log','w') as out: main()
