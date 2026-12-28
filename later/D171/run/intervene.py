"""D171. Prefix readout, equal-size active controls and stock-hook gates. CPU double."""
from math import sqrt
from collections import Counter
import torch as t
from daughter import rms_norm
from generate import C, CUES, U, TEMP, T, draw
F=t.float64
ARMS=['V','M','Vraw','Mraw']
METRICS=['Z%','J%','dZ','dJ','L','pair','baseZ','splitZ','diff','baseDiff','splitDiff','logZ','logJ','vs5Z','vs5J','winZ5','ratioPositive']
CONTROL=['dZ','dJ','L']
MECH=['direct','scale','copy','available']

def err(x,y):
    assert x.shape==y.shape,(x.shape,y.shape)
    return float((x-y).abs().max())

def logits_ratio(p):return p.log().diff(dim=-1).squeeze(-1).neg()

class Hook(dict):
    """Stock forward exposes a reference to the post-ReLU tensor before the write."""
    def __init__(self,j,v):
        super().__init__(); self.j=j; self.v=v; self.n=0
    def __setitem__(self,key,value):
        if key=='layers.1.mlp':
            self.n+=1
            if self.j is not None: value[0,-1,self.j]=self.v
        super().__setitem__(key,value)

class Batch:
    def __init__(self,lab,ids):
        self.lab=lab
        m,w=lab.m,lab.m.W
        self.ids=ids; self.k=ids.size(1)-1
        assert 1<=self.k<T
        x=m.embed[ids]
        for l in range(2):
            norm=rms_norm(x); out=0
            for h in range(2):
                n=f'layers.{l}.heads.{h}'
                pattern=m._scores(norm,n,h).softmax(-1)
                out=out+(pattern@(norm@w[n+'.v'].T))@w[n+'.o'].T
            x=x+out
            a=(rms_norm(x)@w[f'layers.{l}.first'].T).relu()
            x=x+a@w[f'layers.{l}.second'].T
        self.x=x[:,-1].contiguous(); self.acts=a[:,-1].contiguous()
        # Earlier pointer keys never see the edit. Only second half of last key can change.
        prior=rms_norm(x[:,:-1])@w['pointer.k'].T
        left=t.cat([t.zeros_like(prior[:,:1,:64]),prior[:,:,:64]],1)
        self.lag=left[:,-1].contiguous()
        self.prev=t.cat((left[:,:-1],prior[:,:,64:]),dim=2)
    def read(self,x,r=None):
        m,w=self.lab.m,self.lab.m.W
        ids,lag,prev=(self.ids,self.lag,self.prev) if r is None else (self.ids[r],self.lag[r],self.prev[r])
        h=rms_norm(x)
        q=h@w['pointer.q'].T
        own=t.cat((lag,h@w['pointer.k'][64:].T),1)
        s=t.cat([t.bmm(prev,q.unsqueeze(2)).squeeze(-1),(q*own).sum(1,keepdim=True)],1)/sqrt(128)
        s=s+w['position.2'][self.k,:self.k+1]
        v=h@m.unembed.T+w['bias'][self.k]
        joint=t.cat((v,s),1).softmax(1)
        lex=joint[:,:384]; cp=t.zeros_like(lex).scatter_add_(1,ids,joint[:,384:])
        mixed=lex+cp
        p=t.stack((draw(v),draw(mixed.log()),v.softmax(1),mixed),dim=1)
        correction=(cp[:,self.lab.zj]/lex[:,self.lab.zj]).log1p()
        return p,(correction[:,0]-correction[:,1])/TEMP
    def verify(self,r,j,val,expected,label):
        lab=self.lab; hook=Hook(j,val)
        ids=self.ids[r:r+1]
        mixed=lab.m.forward(ids,hook)[0,-1].exp()
        assert hook.n==1
        # Independent V recovery: remove scattered copy probabilities, then normalize.
        pcopy=t.zeros_like(mixed).scatter_add_(0,ids[0],hook['copy'][0,-1])
        lex=mixed-pcopy; lex=lex/lex.sum(); assert (lex>0).all()
        target=t.stack([draw(lex.log()),draw(mixed.log()),lex,mixed])
        lab.check('stock_'+label,err(expected,target)); lab.hooks[label]+=1
    def donor(self,rows,dose,stock,effect,slots,store):
        lab=self.lab
        size=dose*lab.norm[U]; req=size[:,None]/lab.norm[None,:]
        ok=(self.acts[rows]>=req); ok[:,U]=False
        n=ok.sum(1); a,j=ok.nonzero(as_tuple=True)
        store['nd'][slots]=n
        if not a.numel(): return
        lab.ndonors+=len(j)
        delta=req[a,j,None]*lab.write[j]; lab.check('length',err(delta.norm(dim=1),size[a]))
        assert (j!=U).all() and (self.acts[rows[a],j]-req[a,j]>=0).all()
        sums=t.zeros((len(rows),2,6),dtype=F)
        for sub in t.arange(len(j)).split(320):
            i=a[sub]; r=rows[i]
            p,_=self.read(self.x[r]-delta[sub],r)
            x=stock[i,:2][:,:,lab.zj]; y=p[:,:2][:,:,lab.zj]
            D=t.cat([100*(x-y),(logits_ratio(x)-logits_ratio(y)).unsqueeze(-1)],2)
            better=(effect[i]>D).double()
            sums.index_add_(0,i,t.cat([D,better],2))
            if lab.hooks['donor']<24:
                col=int(j[sub[0]]); rr=int(r[0]); v=float(self.acts[rr,col]-req[i[0],col])
                self.verify(rr,col,v,p[0],'donor')
        valid=n>0
        store['donor'][slots[valid]]=sums[valid]/n[valid,None,None]

class Lab:
    def __init__(self,m,log):
        self.m=m; self.log=log
        self.write=m.W['layers.1.second'].T.contiguous()
        self.norm=self.write.norm(dim=1); assert self.norm.min()>0
        self.zj=m.encode('知見'); Z,J=self.zj
        self.contrast=m.unembed[Z]-m.unembed[J]
        self.projection=self.write@self.contrast
        self.han=t.tensor(['\u4e00'<=c<='\u9fff' and c not in '知見' for c in m.vocab])
        self.errors={}; self.hooks=Counter(); self.ndonors=0
        self.sums=t.zeros(3,2,384,dtype=F); self.top5=t.zeros(3,2,384,dtype=t.long)
        self.ids=t.tensor(m.encode(CUES))
    def check(self,key,e):
        self.errors[key]=max(self.errors.get(key,0.),e)
        assert e<1.e-9,(key,e)
    def metrics(self,ph,pl,hi,lo,dose,ah,al,ids):
        x=ph[:,:,self.zj]; y=pl[:,:,self.zj]
        bh=x.sum(-1); bl=y.sum(-1); sh=x[:,:,0]/bh; sl=y[:,:,0]/bl
        dz,dj=(100*(x-y)).unbind(-1)
        pair=100*(bh-bl); split=100*bl*(sh-sl)
        lz,lj=(x.log()-y.log()).unbind(-1)
        L=logits_ratio(x)-logits_ratio(y)
        self.check('log',err(L,lz-lj)); self.check('Z_split',err(dz,sh*pair+split))
        self.check('diff_split',err(dz-dj,(2*sh-1)*pair+2*split))
        top=ph.masked_fill(~self.han,-t.inf).topk(5,dim=2).indices
        others=ph.gather(2,top).log()-pl.gather(2,top).log(); avg=others.mean(-1)
        values=t.stack([x[:,:,0]*100,x[:,:,1]*100,dz,dj,L,pair,sh*pair,split,dz-dj,(2*sh-1)*pair,2*split,lz,lj,lz-avg,lj-avg,(lz[:,:,None]>others).double().mean(-1),(L>0).double()],dim=2)
        rh=(hi.square().mean(1)+1e-6).sqrt(); rl=(lo.square().mean(1)+1e-6).sqrt()
        direct=dose*self.projection[U]/(rh*TEMP)
        scale=(lo@self.contrast)*(1/rh-1/rl)/TEMP
        self.check('V_algebra',err(direct+scale,L[:,0]))
        self.check('M_algebra',err(L[:,1]-L[:,0],ah-al))
        self.check('temperature',err(L[:,:2]*TEMP,L[:,2:]))
        has=(ids[:,:,None]==t.tensor(self.zj)).any(2).any(1)
        if (~has).any(): self.check('no_copy',err(L[~has,1],L[~has,0]))
        mech=t.stack([direct,scale,ah-al,has.double()],dim=1)
        return values,mech,top
    def planted(self,p):
        q=p[:,:2]; a=q.log()*TEMP
        # Bonuses before sampler temperature, on either the pair or Z alone.
        for which,key,goal in [(self.zj,'common',0.),(self.zj[:1],'Zonly',.1)]:
            b=a.clone(); b[:,:,which]+=TEMP*.1
            boosted=draw(b)
            L=logits_ratio(boosted[:,:,self.zj])-logits_ratio(q[:,:,self.zj])
            self.check('planted_'+key,err(L,t.full_like(L,goal)))
            if key=='common': assert (boosted[:,:,self.zj]>q[:,:,self.zj]).all()
    def run(self,data,jobs):
        # rows: mode, history eligibility row, destination cue, actual dose donor row, triple id
        mode,h,c,don,grp=jobs.T; pos=data.k[h]; n=len(jobs)
        out=dict(values=t.empty(n,4,len(METRICS),dtype=F),mech=t.empty(n,len(MECH),dtype=F),
                 donor=t.full((n,2,6),t.nan,dtype=F),nd=t.zeros(n,dtype=t.long),a=t.empty(n,dtype=F))
        isdiag=(mode==0)&(data.c[h]==c)
        isown=data.c[h]==c
        assert (don[isdiag]==h[isdiag]).all()
        tested=False
        for k in range(1,T):
            for ix in (pos==k).nonzero().flatten().split(64):
                if not len(ix): continue
                hh=h[ix]; dest=c[ix]; dose=data.a[don[ix]]-C; assert (dose>0).all()
                ids=data.pages[data.pid[hh],:k+1].clone(); ids[:,-1]=self.ids[dest]
                b=Batch(self,ids); a=b.acts[:,U]; out['a'][ix]=a
                local=mode[ix]==3
                high=t.where(local,a,data.a[don[ix]])
                low=t.where(local,a-dose,t.full_like(a,C)); assert (low>=0).all()
                hi=b.x+(high-a)[:,None]*self.write[U]
                lo=b.x+(low-a)[:,None]*self.write[U]
                self.check('write',err(hi-lo,dose[:,None]*self.write[U]))
                ph,ah=b.read(hi); pl,al=b.read(lo)
                own=isown[ix]
                if own.any():
                    self.check('a',err(a[own],data.a[hh[own]]))
                    ps,_=b.read(b.x)
                    self.check('stock_ledger',err(ps[own,:2][:,:,self.zj],data.p[hh[own]]))
                    self.check('zero_dose',err(b.read(b.x-0.*self.write[U])[0],ps))
                    if not tested: self.planted(ps); tested=True
                    if self.hooks['intact']<24:
                        i=int(own.nonzero()[0,0]); b.verify(i,None,None,ps[i],'intact')
                vals,mech,top=self.metrics(ph,pl,hi,lo,dose,ah,al,ids)
                out['values'][ix]=vals; out['mech'][ix]=mech
                diag=isdiag[ix]; rr=diag.nonzero().flatten()
                if len(rr):
                    self.check('diagonal',err(ph[rr],ps[rr]))
                    self.check('diagonal_state',err(hi[rr],b.x[rr]))
                    e=vals[rr,:2,2:5]
                    b.donor(rr,dose[rr],ps[rr],e,ix[rr],out)
                    self.sums.index_add_(0,dest[rr],100*(ph[rr,:2]-pl[rr,:2]))
                    for u in range(3):
                        take=rr[dest[rr]==u]
                        if len(take):
                            for arm in range(2): self.top5[u,arm]+=t.bincount(top[take,arm].flatten(),minlength=384)
                for v,lab in [(diag,'clip'),((mode[ix]==0)&~diag,'exchange'),(mode[ix]==2,'lower'),(local,'local')]:
                    for u,cue in enumerate(CUES):
                        key=lab+cue
                        if self.hooks[key]>=8: continue
                        indices=(v&(dest==u)).nonzero()
                        if len(indices):
                            i=int(indices[0,0]); b.verify(i,U,float(low[i]),pl[i],key); b.verify(i,U,float(high[i]),ph[i],key)
            if k%20==0: print('interventions through position',k,flush=True)
        assert tested and self.hooks['donor'] and self.hooks['intact']
        for u,cue in enumerate(CUES):
            if (isdiag&(c==u)).any(): assert self.hooks['clip'+cue]
            if ((mode==0)&~isdiag&(c==u)).any(): assert self.hooks['exchange'+cue]
        assert out['values'].isfinite().all() and out['mech'].isfinite().all()
        assert int(out['nd'].sum())==self.ndonors and out['donor'][out['nd']>0].isfinite().all()
        self.log('CHECKS PASS stock hooks across 4 arms, counts',dict(self.hooks),'donor edits',self.ndonors)
        self.log('CHECKS PASS max errors',self.errors)
        self.log('Calibration on pair scores: common bonus +0.10 nat raises both pp with L=0; Z-only bonus recovered L=+0.10 within 1e-9. No-copy and other identities pass.')
        self.log('V fixed-divisor projection of write on Z-J before /RMS and /temperature: n97=%.9f; rank=%d/128 (raw projections; descriptive)'%(self.projection[U],1+int((self.projection>self.projection[U]).sum())))
        return out
