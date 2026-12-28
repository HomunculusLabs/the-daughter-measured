"""D159: vectorized streaming float64, one absolute clock for a batch.
The first half-key at position t comes from t-1, not from the token indexed by t.
A one-step look-ahead overwrites scratch slots; the real next step then replaces them.
"""
from analyze import t,T,K,TEMP,gold,log

def rms(x):
    return x/(x.square().mean(-1,keepdim=True)+1.e-6).sqrt()

def policy(lp,k):
    # mixed log-probability; avoid full sort; ties across cutoff get NO slot
    if k:
        cutoff=lp.kthvalue(lp.shape[-1]-k,dim=-1,keepdim=True).values
        lp=lp.masked_fill(lp<=cutoff,-t.inf)
    return (lp/TEMP).softmax(-1)

def mask(lp):
    lp[...,1]=-t.inf
    return lp

def rank(lp,tok):
    return (lp>=lp[...,tok:tok+1]).sum(-1)

class Fast:
    def __init__(self,m):
        self.m=m; self.w=m.W; self.d=m.c['width']; self.half=self.d//2
        self.P=[]; self.O=[]; self.ff=[]; self.pos=[self.w['position.'+str(i)] for i in (0,1,0,1,2)]
        for l in range(2):
            p='layers.'+str(l)+'.'
            self.ff.append(tuple(self.w[p+v].T for v in ('first','second')))
            for h in range(2):
                a=p+'heads.'+str(h)+'.'
                self.P.append(t.cat([self.w[a+v].T for v in 'qkv'],dim=1).contiguous())
                self.O.append(self.w[a+'o'].T)
        self.P.append(t.cat([self.w['pointer.'+v].T for v in 'qk'],1).contiguous())
        self.first=[rms(m.embed)@self.P[h] for h in range(2)]
        self.last=t.cat([m.unembed.T,self.P[-1]],dim=1).contiguous()
        self.proj=t.cat([self.P[2],self.P[3]],dim=1).contiguous()
    def cache(self,n,limit=T): return KV(self,n,limit)

class KV:
    def __init__(self,f,n,limit):
        self.f=f
        self.ids=t.empty(n,limit,dtype=t.long)
        self.buf=t.empty((9,n,limit+1,f.d),dtype=t.float64)
        self.buf[:5,:,0,:f.half]=0.
    def inherit(self,old,which,count):
        self.ids[:,:count]=old.ids[:,:count].index_select(0,which)
        for i in range(9):
            self.buf[i,:,:count]=old.buf[i,:,:count].index_select(0,which)
        h=self.f.half
        self.buf[:5,:,count,:h]=old.buf[:5,:,count,:h].index_select(1,which)
    def read(self,tok,j):
        f=self.f; h=f.half; self.ids[:,j]=tok
        def head(index,packed):
            q,k,*v=packed.split(f.d,-1)
            key=self.buf[index]; key[:,j+1,:h]=k[:,:h]; key[:,j,h:]=k[:,h:]
            logits=t.bmm(key[:,:j+1],q.unsqueeze(-1)).squeeze(-1)
            logits.div_(f.d**0.5).add_(f.pos[index][j,:j+1])
            if not v: return logits
            val=self.buf[5+index]; val[:,j]=v[0]
            a=logits.softmax(-1)
            return t.bmm(a.unsqueeze(1),val[:,:j+1]).squeeze(1) @ f.O[index]
        x=f.m.embed.index_select(0,tok)
        for l in range(2):
            if l==0:
                lft,rt=(p.index_select(0,tok) for p in f.first)
            else:
                lft,rt=(rms(x)@f.proj).chunk(2,-1)
            x=x+(head(2*l,lft)+head(2*l+1,rt))
            a,b=f.ff[l]; x=x+((rms(x)@a).relu_()@b)
        z,ptr=(rms(x)@f.last).split((384,2*f.d),dim=1)
        z.add_(f.w['bias'][j]); a=head(4,ptr)
        both=t.cat((z,a),dim=1).softmax(-1)
        probs=both[:,:384].scatter_add_(1,self.ids[:,:j+1],both[:,384:])
        return mask(probs.log())

def check(m,engine):
    # Validate both plain stepping and repeated branch slots, including long history.
    b=8; g=t.Generator().manual_seed(1592700)
    ids=t.randint(2,384,(b,T),generator=g); ids[:,0]=0; ids[1,1:]=m.id['的']
    cache=engine.cache(b); ref=mask(m.forward(ids)); actual=[]; branch=0.; checks=0
    for j in range(T):
        actual.append(cache.read(ids[:,j],j))
        if j<T-1:
            add=t.full((b,),m.id['的'])
            lp=cache.read(add,j+1)
            if j in [0,1,4,21,44,78]:
                truth=mask(m.forward(t.cat([ids[:,:j+1],add[:,None]],1))[:,-1])
                branch=max(branch,(truth[:,2:]-lp[:,2:]).abs().max().item(),(truth[:,0]-lp[:,0]).abs().max().item()); checks+=b
    actual=t.stack(actual,1)
    keep=t.isfinite(ref)
    err=float((ref[keep]-actual[keep]).abs().max()); assert t.equal(keep,t.isfinite(actual))
    delta=max(float((gold(ref,k)-policy(actual,k)).abs().max()) for k in (0,K))
    assert max(delta,err,branch)<1e-9
    # Exact synthetic tie straddling the cutoff: the tied group must be dropped.
    tt=mask((-t.arange(384,dtype=t.float64))[None,:]); tt[0,201]=tt[0,200]
    assert (policy(tt,K)>0).sum().item()==199 and t.equal(policy(tt,K),gold(tt,K))
    log('reader PASS vs stock.forward:',b*T,'steps max |dlogp|',f'{err:.4g}',checks,'的 branches',f'{branch:.4g}','max |dq|',f'{delta:.4g}','cutoff tie unit PASS')
