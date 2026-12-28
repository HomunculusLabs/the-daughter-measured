"""D155 generation. Same-weight causal KV implementation with simultaneous
cross-reads. Follows daughter.py (and the incremental convention of cut1); no
prior run's code or poems used for D155 writing. dpy anchor.py must run first.
"""
import sys
sys.dont_write_bytecode=True
from lab import (init,end,log,sha,torch,ref,Path,N,T,FIRST,TEMP,ARMS,sample,time,start)

BATCH=48

class Stream:
    # Store only past and current keys/values. Shift the first half of each key
    # by writing it into the following slot; the id copied is NOT shifted.
    def __init__(self,b,w,position,heads=True):
        self.keys=torch.zeros(b,T+1,w)
        self.vals=torch.empty(b,T,w) if heads else None
        self.bias=position; self.hl=w//2; self.scale=w**-.5
    def scores(self,t,q,k):
        f=self.hl
        self.keys[:,t+1,:f]=k[:,:f]; self.keys[:,t,f:]=k[:,f:]
        raw=torch.bmm(self.keys[:,:t+1],q[...,None]).squeeze(2)
        return raw*self.scale+self.bias[t,:t+1]
    def attend(self,t,src):
        q,k,v=src.chunk(3,dim=1)
        self.vals[:,t]=v
        a=self.scores(t,q,k).softmax(1)
        return torch.bmm(a[:,None,:],self.vals[:,:t+1]).squeeze(1)

def norm(t): return t/torch.sqrt(t.square().mean(-1,keepdim=True)+1.e-6)

class Reader:
    def __init__(self,m):
        self.m=m; z=m.W; self.width=m.c['width']
        assert m.c['heads']==m.c['layers']==2
        self.v=m.c['vocab']; self.emb=m.embed.contiguous(); self.readout=m.unembed.T.contiguous()
        self.pos=[z[f'position.{k}'] for k in range(3)]
        self.layers=[]
        for l in range(2):
            key=f'layers.{l}.'
            pair=[key+f'heads.{h}.' for h in range(2)]
            mat=torch.cat([z[h+s] for h in pair for s in 'qkv']).T.contiguous()
            out=torch.cat([z[h+'o'] for h in pair],dim=1).T.contiguous()
            self.layers.append((norm(self.emb)@mat if l==0 else mat,out,z[key+'first'].T,z[key+'second'].T))
        self.ptr=torch.cat([z['pointer.'+s] for s in 'qk']).T.contiguous()
        self.bias=z['bias']; self.dot=m.id['。']; self.lf=m.id['\n']
        self.pick=[0,self.lf]
    def context(self,b):
        return [Stream(b,self.width,self.pos[i],i!=2) for i in (0,1,0,1,2)]
    def step(self,ctx,t,ids):
        ch=ids[:,t]; x=self.emb[ch]
        for l,(mat,out,up,down) in enumerate(self.layers):
            qkv=mat[ch] if not l else norm(x)@mat
            a,b=qkv.chunk(2,1)
            vals=torch.cat([ctx[2*l].attend(t,a),ctx[2*l+1].attend(t,b)],dim=1)
            x=x+vals@out
            x=x+torch.relu(norm(x)@up)@down
        h=norm(x); vocab=h@self.readout+self.bias[t]
        scores=ctx[-1].scores(t,*(h@self.ptr).chunk(2,1))
        joint=torch.cat((vocab,scores),1).softmax(1)
        base,slots=joint.split((self.v,t+1),dim=1)
        g=slots.sum(1)
        # IMPORTANT: original total on THIS writer's page, distance in the
        # conditional branch ONLY. Weighted copies merge before mask/cooling.
        dist=self.pos[2][t,:t+1].softmax(0)
        diverted=g[:,None]*dist
        xvis=ids[:,:t+1]
        on=sample(base.scatter_add(1,xvis,slots))
        alt=sample(base.scatter_add(1,xvis,diverted))
        vocab[:,1]=-torch.inf
        off=(vocab/TEMP).softmax(1)
        # A target follows some earlier period. The current slot may qualify.
        following=(ids[:,:t]==self.dot)
        to_S=(slots[:,1:]*following).sum(1)/g
        to_D=(dist[1:]*following).sum(1)
        stats=torch.stack((g,to_S,to_D,on[:,0],alt[:,0],off[:,0],on[:,self.lf],alt[:,self.lf],off[:,self.lf]),1)
        drift=(diverted.sum(1)-g).abs().max()
        return on,alt,off,stats,slots,drift

def muted(m,x):
    before=m._scores
    def score(*args):
        v=before(*args)
        return torch.full_like(v,-torch.inf) if args[1]=='pointer' else v
    m._scores=score
    try: return sample(m.forward(x).exp())
    finally: del m._scores

def check(engine,small,ledger,seqs,weights,races):
    # Independently re-score complete sequences in parallel with the stock
    # model. Scoring the prefix at t cannot use a future key or id.
    m=engine.m; x=small[:,:-1]; b=len(x)//4
    s,d,o,g,c,prior=ref(m,x)
    rawoff=muted(m,x)
    # Additional algebra check: independent normalized vocabulary (mute
    # pointer in score space), plus original g, distance via logit prior.
    before=m._scores
    def score(y,name,index):
        a=before(y,name,index)
        if name=='pointer':
            logsum=a.logsumexp(-1,keepdim=True)
            pure=m.W['position.2'][:T,:T].masked_fill(torch.ones(T,T,dtype=torch.bool).triu(1),-torch.inf)
            return logsum+pure.log_softmax(-1)
        return a
    m._scores=score
    try:
        cache={}; dd=sample(m.forward(x,cache).exp())
    finally: del m._scores
    targets=torch.cat([torch.zeros(len(x),1,dtype=torch.bool),x[:,:-1]==engine.dot],1)
    testS=(c*targets[:,None,:]).sum(-1)/g
    testD=(prior*targets[:,None,:]).sum(-1)
    refs=[(seqs[0],s),(seqs[1],d),(seqs[2],o),(o,rawoff),(d,dd),(g,cache['copy'].sum(2)),(c,weights),
          (g,ledger[:,:,0]),(testS,ledger[:,:,1]),(testD,ledger[:,:,2])]
    for j,p in enumerate([s,d,o]):
        refs.extend([(p[:,:,0],ledger[:,:,3+j]),(p[:,:,engine.lf],ledger[:,:,6+j])])
    err=max(float((a-bb).abs().max()) for a,bb in refs)
    assert err<1e-9,err
    pick=torch.cat((s[:b],torch.where((x[b:2*b]==engine.dot).unsqueeze(-1),dd[b:2*b],s[b:2*b]),dd[2*b:3*b],rawoff[3*b:]))
    redrawn=(pick/races.repeat(4,1,1)).argmax(2)
    assert torch.equal(redrawn,small[:,1:])
    return err

def batch(engine,offset,b,verify):
    b4=4*b
    # Independent Exp(1) for each seed/time/token, shared across all writers.
    # argmax(P_i/E_i) gives P; the minimum E_i/P_i has race rate sum(P_i).
    races=torch.stack([torch.empty(T,engine.v).exponential_(generator=torch.Generator().manual_seed(FIRST+offset+i)) for i in range(b)])
    assert (races>0).all() and torch.isfinite(races).all()
    ids=torch.zeros(b4,T+1,dtype=torch.long)
    stats=torch.empty(b4,T,9); ctx=engine.context(b4)
    if verify:
        n=min(b,4); idx=torch.cat([j*b+torch.arange(n) for j in range(4)])
        seqs=torch.empty(3,len(idx),T,engine.v); weights=torch.zeros(len(idx),T,T)
    drift=0.;err=0.; prob_err=0.
    for t in range(T):
        s,d,o,stats[:,t],c,diff=engine.step(ctx,t,ids)
        if verify:
            for j,p in enumerate((s,d,o)): seqs[j,:,t]=p[idx]
            weights[:,t,:t+1]=c[idx]
        chosen=s.clone()
        chosen[b:2*b]=torch.where((ids[b:2*b,t]==engine.dot)[:,None],d[b:2*b],s[b:2*b])
        chosen[2*b:3*b]=d[2*b:3*b]
        chosen[3*b:]=o[3*b:]
        drift=max(drift,float(diff)); prob_err=max(prob_err,float((chosen.sum(1)-1).abs().max()))
        assert (chosen[:,1]==0).all()
        ids[:,t+1]=(chosen.view(4,b,-1)/races[None,:,t,:]).argmax(2).flatten()
    if verify: err=check(engine,ids[idx],stats[idx],seqs,weights,races[:n])
    assert torch.isfinite(stats).all() and (ids!=1).all() and (stats[:,:,0]>0).all() and (stats[:,:,0]<1).all()
    ids=ids.view(4,b,T+1); stats=stats.view(4,b,T,9)
    # No difference is possible before the first period is read, even on
    # pages with multiple ~ or no period. Include the first period query.
    pre=(ids[0,:,:-1]==engine.dot).long().cumsum(1)==0
    same=torch.cat([torch.ones(b,1,dtype=torch.bool),pre],1)
    assert torch.equal(ids[0][same],ids[1][same])
    same_g=(stats[0,:, :,0]-stats[1,:,:,0])[same[:,:-1]].abs().max().item()
    assert max(drift,prob_err,same_g,err)<1e-9
    return ids,stats,(drift,prob_err,same_g,err),int(same[:,:-1].sum())

def main():
    assert 'ANCHOR COMPLETE' in Path('output.txt').read_text().splitlines()
    m=init('2 | free generation & in-flight cross-reading')
    log('ADDENDUM.md sha256',sha('ADDENDUM.md'))
    log('order',ARMS,'stock, after 。 only, distance everywhere, off; prompt ~ ; ＊ masked; Exp race coupling')
    log('seed range',FIRST,FIRST+N-1,'n per arm',N,'arms',len(ARMS),'total poems',len(ARMS)*N,'draws',len(ARMS)*N*T)
    gen=Reader(m); saved=[]; worst=[0.]*4; npre=0; checked=0
    for k,offset in enumerate(range(0,N,BATCH)):
        b=min(BATCH,N-offset); verify=k%6==0 or offset+b==N
        ids,stats,errs,pre_n=batch(gen,offset,b,verify)
        worst=[max(x,y) for x,y in zip(worst,errs)]; npre+=pre_n; checked+=min(b,4)*int(verify)
        # Minimize disk use; only selected marginals and g, not weights.
        saved.append((ids,stats))
        if verify: print('progress',offset+b,'seeds',round(time.monotonic()-start,1),'s, check err',max(errs),flush=True)
    book={name:torch.cat([a[j] for a in saved],1) for j,name in enumerate(('ids','stats'))}
    log('pre-first period, through the period itself S=P:',N,'of',N,'prefix cohorts, steps compared',npre)
    log('worst |g - sum(distance mass)|, |sum(p)-1|, initial g gap, reference abs err:',*(f'{e:.3e}' for e in worst))
    log('stock forward + cache, independent mute and score-space distance reallocation, all S/D/O distributions + g + slots/targets, tolerance 1e-9')
    log('same race replays',checked,'trajectories per arm;',checked*len(ARMS)*T,'sampled tokens exact, failures 0')
    torch.save(book,'draws.pt'); log('draws.pt sha256',sha('draws.pt'))
    Path('poem.txt').write_text(m.generate('~',T,temperature=TEMP,seed=20261227)+'\n',encoding='utf8')
    log('poem.txt stock ritual seed 20261227 sha256',sha('poem.txt'))
    end();log('GENERATION COMPLETE')
if __name__=='__main__': main()
