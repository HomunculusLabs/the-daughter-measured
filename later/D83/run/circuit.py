"""D83 analysis kernels. For every ordinary prefix score a distinct counterfactual next input.
All scores in the same precision as the model. No mutation of m or W.
"""
import sys
sys.dont_write_bytecode=True
from pages import rms,sample,t
import math

HEADS=('L0H0','L0H1','L1H0','L1H1')
NAMES=('D.in','W.in','L0H0','L0H1','L0MLP','L1H0','L1H1','L1MLP')

def mat(x, W): return x @ W.T

def at(arr, pos):
    # arr B x T x d, pos B x J
    return arr.gather(1,pos[:,:,None].expand(-1,-1,arr.shape[-1]))

class Net:
    def __init__(self,m):
        self.m=m; self.w=w=m.W; self.v=m.c['vocab']; self.d=m.c['width']; self.half=self.d//2
        self.A,self.N,self.W,self.P,self.Y,self.M,self.G=(m.id[s] for s in '愛你我疼也月給')
        self.desc=D=w['descriptors']
        self.ei=(w['input.meaning']@D).T.contiguous()
        self.oi=w['input.word'].T.contiguous()
        self.eo=(w['output.meaning']@D).T.contiguous()
        self.oo=w['output.word'].T.contiguous()
        self.tags=(w['output.meaning'][:,:96]@D[:96]).T.contiguous()
        self.sound=(w['output.meaning'][:,96:]@D[96:]).T.contiguous()
        self.bias=w['bias'][0]
        self.bins=t.arange(128)
        assert t.equal(self.ei+self.oi,m.embed) and t.equal(self.eo+self.oo,m.unembed)
        assert t.equal(self.bias[None].expand_as(w['bias']), w['bias'])
    def drop(self,ch,rows):
        return self.w['input.meaning'][:,rows]@self.desc[rows,ch]
    def mlp(self,x,l):
        return mat(mat(rms(x),self.w[f'layers.{l}.first']).relu(),self.w[f'layers.{l}.second'])
    def past(self,x,off=(),ledger=None):
        """Standard masked history, also returns h before attention for forced branches."""
        memory=[]
        for l in range(2):
            r=rms(x); memory.append(r)
            add=0
            for i in range(2):
                name=f'L{l}H{i}'
                if name in off: continue
                n=f'layers.{l}.heads.{i}'
                a=self.m._scores(r,n,i).softmax(-1)
                u=mat(a@mat(r,self.w[n+'.v']),self.w[n+'.o'])
                add=add+u
                if ledger is not None: ledger[name]=u
            x=x+add
            name=f'L{l}MLP'
            if name not in off:
                z=self.mlp(x,l); x=x+z
                if ledger is not None: ledger[name]=z
        return memory,x
    def kv(self,r,n):
        k=mat(r,self.w[n+'.k']); h=self.half
        # keep the unshifted first half for use in the branch's own key
        lag=t.nn.functional.pad(k[:,:-1,:h],(0,0,1,0))
        v=mat(r,self.w[n+'.v']) if n!='pointer' else None
        return t.cat((lag,k[:,:,h:]),-1),k[:,:,:h],v
    def bank(self,memory,off=()):
        return {j:self.kv(memory[j//2],f'layers.{j//2}.heads.{j%2}')
                for j in range(4) if HEADS[j] not in off}
    def scores(self,r,pos,n,idx,kv):
        # pos is the index of the appended char (=length of old prefix). Mask later history.
        k,first,_=kv; T=k.shape[1]
        q=mat(r,self.w[n+'.q'])
        own=t.cat((at(first,pos-1),mat(r,self.w[n+'.k'][self.half:])),dim=-1)
        p=self.w[f'position.{idx}']
        s=(q @ k.transpose(-1,-2))/math.sqrt(self.d) + p[:,:T][pos]
        s.masked_fill_(self.bins[:T] >= pos.unsqueeze(2),-t.inf)
        self_score=(q*own).sum(-1)/math.sqrt(self.d)+p[pos,pos]
        return t.cat((s,self_score.unsqueeze(2)),dim=-1)
    def branch(self,y,pos,bank,off=(),ledger=None):
        """One current input per (batch, position); these inputs never see each other."""
        for l in range(2):
            r=rms(y); add=0
            for i in range(2):
                j=2*l+i; name=HEADS[j]
                if name in off: continue
                n=f'layers.{l}.heads.{i}'
                a=self.scores(r,pos,n,i,bank[j]).softmax(-1)
                value=(a[:,:,:-1]@bank[j][2])+a[:,:,-1:]*mat(r,self.w[n+'.v'])
                u=mat(value,self.w[n+'.o']); add=add+u
                if ledger is not None: ledger[name]=u
            y=y+add
            name=f'L{l}MLP'
            if name not in off:
                z=self.mlp(y,l); y=y+z
                if ledger is not None: ledger[name]=z
        return y
    def logits(self,x,uo=None,bias=None):
        return mat(rms(x),self.m.unembed if uo is None else uo)+(self.bias if bias is None else bias)
    def decompose(self,x,ledger,c1,c2):
        out=t.stack([tab[c1]-tab[c2] for tab in (self.tags,self.sound,self.oo)])
        scale=(x.square().mean(-1,keepdim=True)+1e-6).sqrt()
        M=t.stack([mat(ledger[k]/scale,out) for k in NAMES],-2)
        return M,self.bias[c1]-self.bias[c2]
    def read(self,ids,x,y,pos,cue):
        """Raw vocabulary and copy mass for all tokens on both legs."""
        r,s=rms(x),rms(y)
        z0=r@self.m.unembed.T+self.bias
        z1=s@self.m.unembed.T+self.bias
        s0=self.m._scores(r,'pointer',2)
        s1=self.scores(s,pos,'pointer',2,self.kv(r,'pointer'))
        def info(z,sc,ix):
            pq=t.cat((z,sc),-1).softmax(-1)
            v,c=pq[:,:,:self.v],pq[:,:,self.v:]
            copied=t.zeros_like(v).scatter_add_(2,ix[:,None,:].expand(-1,c.shape[1],-1),c)
            return dict(f=z.softmax(-1),v=v,cp=copied,on=v+copied,gate=c.sum(-1),src=c)
        return info(z0,s0,ids),info(z1,s1,t.nn.functional.pad(ids,(0,1),value=cue))
    def streams(self,ids,ei=None,off=(),keep=False):
        B,T=ids.shape
        ei=self.m.embed if ei is None else ei
        pos=self.bins[1:T+1][None].expand(B,-1)
        d0={'D.in':self.ei[ids],'W.in':self.oi[ids]} if keep else None
        d1={'D.in':self.ei[self.A].expand(B,T,-1),'W.in':self.oi[self.A].expand(B,T,-1)} if keep else None
        mem,x=self.past(ei[ids],off,d0)
        y=self.branch(ei[self.A].expand(B,T,-1),pos,self.bank(mem,off),off,d1)
        return x,y,pos,d0,d1

def shapley(tab,n):
    """Exact, zero-index feature j toggled 0 -> 1. First axis bit mask."""
    return t.stack([sum((tab[k|(1<<j)]-tab[k])/(n*math.comb(n-1,k.bit_count()))
                        for k in range(1<<n) if not k&(1<<j)) for j in range(n)])
