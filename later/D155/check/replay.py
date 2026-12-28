"""D155-v: replay all prefixes with the unmodified stock forward math.
Capture pre-softmax inputs at pointer scoring, derive gate from two partitions.
Causal re-draw agreement certifies each free run by induction, from one ~.
"""
import sys
sys.dont_write_bytecode=True
from utility import *
from collections import Counter

def freeze(m,x):
    # A read-only tap into the stock project, not the worker's KV reader.
    cap={}; original=m._scores
    def observe(h,name,index):
        score=original(h,name,index)
        if name=='pointer':cap.update(final=h, QK=score)
        return score
    m._scores=observe
    try: stock_lp=m.forward(x,cache=cap)
    finally: del m._scores
    length=x.size(1)
    v=cap['final']@m.unembed.T+m.W['bias'][:length]
    q=cap['QK']
    g=t.sigmoid(t.logsumexp(q,-1)-t.logsumexp(v,-1))
    assert t.allclose(g,cap['copy'].sum(-1),rtol=0,atol=1e-11) and not cap['copy'].triu(1).any()
    # Prefix-only prior constructed with visible exp weights (including self and prompt).
    exp_pos=m.W['position.2'][:length,:length].tril().exp().tril()
    prior=exp_pos/exp_pos.sum(-1,keepdim=True)
    # First collapse positions to tokens; only then attach the gate and mix.
    dist=t.zeros_like(v).scatter_add_(2,x[:,None,:].expand_as(q),prior.expand_as(q))
    d=t.lerp(t.softmax(v,-1),dist,g.unsqueeze(-1))
    assert float((d.sum(-1)-1).abs().max())<1e-11
    # A target at j>0 follows an earlier stop iff x[j-1] is that stop.
    target=t.nn.functional.pad(x[:,:-1].eq(m.id['。']),(1,0)).double()
    destS=(q.softmax(-1)@target.unsqueeze(-1)).squeeze(-1)
    destD=target@prior.T
    def cooled(logits):
        logits[...,1]=-t.inf
        return t.softmax(logits/.85,-1)
    p=[cooled(y) for y in (stock_lp,d.log(),v)]
    stats=t.stack([g,destS,destD]+[a[:,:,j] for j in (0,m.id['\n']) for a in p],-1)
    assert all((a[...,1]==0).all() for a in p)
    return p,stats

def prior_check(m):
    ledger=A/'fresh-on.pt'
    assert H(ledger) in OLD and H(ledger) in LOG and H(A/'output.txt') in LOG
    z=t.load(ledger,weights_only=True,map_location='cpu'); x=z['poems'].long(); n,w=x.shape
    assert (n,w)==(5000,81) and x[:,0].eq(0).all() and not x.eq(1).any()
    emit('cut1 digest',H(ledger),'seed range',627270001,627270000+n)
    use=t.zeros(n,80,dtype=t.bool); edit=[]; discard=Counter(); r=t.Generator().manual_seed(627276002)
    for i,ids in enumerate(x.tolist()):
        poem=m.decode(ids)
        late=[j for j in range(41,80) if poem[j]=='。' and '~' not in poem[j-40:j+1]]
        if not late: discard['no late']+=1;continue
        use[i,late]=True
        j=late[int(t.randint(len(late),(1,),generator=r))]
        mark=poem.rindex('~',0,j); stanza=poem[mark+1:j+1]
        if stanza.count('。')<2:discard['no previous']+=1;continue
        if re.search('。[ \n]*。',stanza):discard['adjacent']+=1;continue
        for k,insert in enumerate('~\n'):
            txt=poem[:mark+1]+re.sub('。[ \n]*','。'+insert,stanza[:-1])+'。'
            seq=m.encode(txt); assert len(seq)<=128 and 1 not in seq
            edit.append((len(seq),i,k,seq))
    emit('cut1 eligible',int(use.sum()),'across',int(use.any(1).sum()),'poems of',n,'paired edits',len(edit)//2,'discard',dict(discard))
    totals=t.zeros(n,4);worst=0.; errors=0
    for part in t.arange(n).split(32):
        p,s=freeze(m,x[part,:-1]);mask=use[part]
        for j,key in enumerate(('p','q','budget')):
            zz=z[key][part];a,b=((p[j*2][...,0],zz[...,0]) if j!=2 else (s[...,0],zz))
            worst=max(worst,(a-b).abs().max().item())
        totals[part,:3]=(s[...,3:6]*mask.unsqueeze(-1)).sum(1);totals[part,3]=mask.sum(1).double()
        for u,prob in zip(part.tolist(),p[0]):
            rng=t.Generator().manual_seed(627270001+u)
            replay=t.cat([t.multinomial(probrow,1,generator=rng) for probrow in prob])
            errors+=int((replay!=x[u,1:]).sum())
    emit('cut1 all stock draws replayed',n*80,'errors',errors,'all-step closure S/O and g max error',worst)
    assert not errors and worst<1e-9
    # Score edits at the actual final token. Width-sorted for efficiency.
    edit.sort(); change=t.zeros(n,2,2,2); included=t.zeros(n)
    for start in range(0,len(edit),32):
        rows=edit[start:start+32]; mx=rows[-1][0]
        ids=t.tensor([v+[0]*(mx-size) for size,i,k,v in rows]); p,s=freeze(m,ids)
        for b,(size,i,k,_) in enumerate(rows):
            change[i,k]=s[b,size-1,3:].reshape(2,3)[:,:2]-s[b,size-1,3:].reshape(2,3)[:,2:]
            included[i]=1.
    f=resampler(n,627276001); mass=f@totals; S,Dp,O=(mass[:,:3]/mass[:,3:]).T
    retention=report((O-Dp)/(O-S),3)
    emit('cut1 eligible means S D O (%)',*[report(p*100,2) for p in [S,Dp,O]],'retention',retention)
    assert retention in OLD and retention in LOG
    effects=(100*(f@change.flatten(1))/(f@included)[:,None]).reshape(-1,2,2,2).permute(3,1,2,0)
    for reader,a in zip('SD',effects):
        (tt,tl),(lt,ll)=a
        flip=interval(tt)[1]>0 and interval(lt)[2]<0
        strong=flip and interval(ll)[1]>0 and interval(ll-tl)[1]>0
        emit('cut1',reader,'minus off pp closure ~ / LF pages',report(tt,2),report(lt,2),'LF outcomes',report(tl,2),report(ll,2),'LF difference',report(ll-tl,2),'flip',flip,'strong',strong)
        assert flip==strong==(reader=='S')
        for v in (tt,tl,lt,ll):
            assert report(v,2) in LOG and report(v,1 if reader=='S' else 2) in OLD
    emit('CUT1 VERIFIED')

def main(m):
    assert H(D/'draws.pt') in LOG
    book=t.load(D/'draws.pt',weights_only=True,map_location='cpu')
    ids=book['ids'];st=book['stats']
    assert ids.shape==(4,N,81) and st.shape==(4,N,80,9) and ids[:,:,0].eq(0).all() and not (ids==1).any()
    emit('D155 SPDO replay:',SEED,SEED+N-1,'seeds per arm',N,'prompt ~ ; ＊ masked ; temperature 0.85 after token mix ; g before mask ; softmax(position.2) on prefix')
    # For P, check the actual prefix through the first stop or the entire sample if absent.
    pre=0;first=0
    for i,(s,p) in enumerate(zip(ids[0].tolist(),ids[1].tolist())):
        cutoff=s.index(m.id['。'])+1 if m.id['。'] in s else 81
        assert s[:cutoff]==p[:cutoff]
        assert t.equal(st[0,i,:cutoff,0],st[1,i,:cutoff,0])
        pre+=min(cutoff,80);first+=cutoff-1<=63
    emit('S=P all',N,'through first period including g; query comparisons',pre,'first at or before 63',first)
    # Check every key/value against a full causal stock forward, paired arms sharing race noise.
    total=0;maxerr=t.zeros(9);errors=t.zeros(4,dtype=t.long); winners=[]; alt_err=t.zeros(4,dtype=t.long)
    for ii in t.arange(N).split(8):
        x=ids[:,ii,:-1].flatten(0,1); (s,d,o),probe=freeze(m,x)
        maxerr=t.maximum(maxerr,(probe-st[:,ii].flatten(0,1)).abs().amax((0,1)))
        b=len(ii)
        noises=t.stack([t.empty(80,384).exponential_(generator=t.Generator().manual_seed(SEED+i)) for i in ii.tolist()]).log()
        assert t.isfinite(noises).all()
        # log-score minus log Exp = Gumbel-max. Negative control: swap stock and distance routing.
        for a in range(4):
            r=slice(b*a,b*(a+1)); wasStop=x[r].eq(m.id['。']).unsqueeze(-1)
            prob=(s[r] if a==0 else t.where(wasStop,d[r],s[r]) if a==1 else d[r] if a==2 else o[r])
            wrong=d[r] if a in (0,3) else s[r]
            pred=(prob.log()-noises).argmax(2); y=ids[a,ii,1:]
            errors[a]+=(y!=pred).sum();alt_err[a]+=(y!=(wrong.log()-noises).argmax(2)).sum()
            total+=pred.numel()
    emit('D155 independently replayed draws',total,'per-arm mismatches',errors.tolist(),'wrong-reader mismatches (D,S,S,D)',alt_err.tolist())
    emit('all nine channels g / follower S D / closure S D O / LF S D O, worst abs differences',maxerr.tolist(),'max',float(maxerr.max()))
    assert not errors.any() and (alt_err>0).all() and maxerr.max()<1e-9
    sample=m.generate('~',n=80,temperature=.85,seed=20261227)+'\n'
    assert sample==(D/'poem.txt').read_text() and H(D/'poem.txt') in LOG
    emit('Stock ritual 20261227 exact',H(D/'poem.txt'))
    emit('ALL D155 MODEL CHECKS PASSED')

if __name__=='__main__':
    model=init(); prior_check(model);main(model);check('END replay')
