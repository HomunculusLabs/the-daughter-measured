"""D147. Read many possible last characters against one unchanged prefix.
No previous cat, so neither input nor output edits require replaying that prefix.
Compare with literal Daughter forwards on independent in-memory copies.
"""
import sys
sys.dont_write_bytecode=True
from sampling import Daughter, T, TARGET, HEAD, sha, t, math, rms, check, rng, L

MODE=['ON','OFF']

def worst(a):return a.abs().max().item()

def probs(logit,copy,ids):
    # ids matches copy, including any branched final tokens. The common partition
    # over vocabulary+slots cancels under the final temperature and renormalization.
    on=logit.exp().scatter_add(-1,ids,copy.exp()).log()
    both=t.stack([on,logit],-2)/T
    both[...,1]=-t.inf
    return both.softmax(-1)

def metrics(p,design):
    # [page,arm,mode,vocab]. Removing both name channels before normalization
    # also removes any discrepancy in which name the pointer copies at the slot.
    u=p.index_select(-1,design.keep)
    q=u/u.sum(-1,keepdim=True)
    k=(q[:,:1]*(q[:,:1].log()-q.log())).sum(-1)
    return q,k

class Design:
    def __init__(self,m,ch):
        self.m=m;self.ch=ch
        self.d=d=m.id[ch]; self.c=c=m.id['貓']
        w=m.W; X=w['descriptors']; I=w['input.word']; Y=w['input.meaning']
        self.keep=t.tensor([i for i in range(384) if i not in (c,d,1)])
        self.counter=X[59,self.keep]>.3
        self.base=base=I[:,c]+Y@X[:,d]
        self.v=v=I[:,d]
        self.u=w['output.word'][:,c]+w['output.meaning']@X[:,d]
        cat=I[:,c]
        # Store the *own* vectors separately to check through the stock constructor.
        self.own={'real':v,'cat':cat,'card':cat,'add':cat+v,'swap':v,'half':cat+.5*v,
                  'alone':cat+v,'scale':cat+base*((base+v).norm()/base.norm()-1)}
        self.lend=[]; self.rot=[]
        for j in TARGET:
            if j==ch:continue
            key='borrow'+j; self.lend.append(key)
            b=I[:,m.id[j]];self.own[key]=cat+b*(v.norm()/b.norm())
        if ch=='次':
            for r in (58,59):
                off=X[r,X[r]<=.3].mean();self.own['no'+str(r)]=cat+Y[:,r]*(off-X[r,d])
                self.own['no'+str(r)+'add']=self.own['no'+str(r)]+v
            unit=base/base.norm(); fixed=unit*(unit@v)
            randoms=t.randn(39,len(unit),generator=rng(14713))
            perp=randoms-(randoms@unit)[:,None]*unit
            rotate=fixed+perp*(v-fixed).norm()/perp.norm(dim=1,keepdim=True)
            for k,b in enumerate(rotate):
                name='rot%02d'%k; self.rot.append(name);self.own[name]=cat+b
            a=worst(rotate.norm(dim=1)-v.norm());b=worst((rotate+base).norm(dim=1)-(v+base).norm())
            check('39 rotations: perturbation and total lengths',max(a,b)<1e-12,'max errors',f'{a:.2e}',f'{b:.2e}')
        self.names=list(self.own)
        self.idx={s:i for i,s in enumerate(self.names)}
        self.tok=t.tensor([d if k=='real' else c for k in self.names])
        self.edit=[k not in ('real','cat','alone') for k in self.names]
        self.emb=t.stack([self.own[k]+Y@X[:,d if edit or k=='real' else c] for k,edit in zip(self.names,self.edit)])
        self.out=t.stack([self.u if edit else m.unembed[c] for edit in self.edit])
        eps=max(worst(self.emb[self.idx['swap']]-m.embed[d]),worst(self.emb[self.idx['cat']]-m.embed[c]),
                max(worst((self.own[k]-cat).norm()-v.norm()) for k in self.lend),
                worst(self.emb[self.idx['scale']].norm()-(base+v).norm()))
        check(ch+' design & norms',eps<1e-12,'max error',f'{eps:.2e}','tags',(X[:96,d]>.3).nonzero().flatten().tolist(),
              'own=%.7f card=%.7f add=%.7f'%(v.norm(),base.norm(),(base+v).norm()))

    def fork(self,k,mute):
        cls=NoPointer if mute else Daughter
        m=self.m;w=dict(m.W)
        # Make independent copies of the only columns we will touch.
        w['input.word']=w['input.word'].clone();w['descriptors']=w['descriptors'].clone()
        if k!='real':w['input.word'][:,self.c]=self.own[k]
        if self.edit[self.idx[k]]:w['descriptors'][:,self.c]=w['descriptors'][:,self.d]
        z=cls(w,dict(config=m.c,vocab=m.vocab))
        assert all(t.equal(a,m.W[n]) for n,a in z.W.items() if n not in ('input.word','descriptors'))
        for key in ('input.word','descriptors'):
            assert set((w[key]!=m.W[key]).any(0).nonzero().flatten().tolist())<={self.c}
        a=self.idx[k];assert worst(z.embed[self.tok[a]]-self.emb[a])<1e-11 and worst(z.unembed[self.c]-self.out[a])<1e-11
        return z

class NoPointer(Daughter):
    def _scores(self,x,name,index):
        scores=super()._scores(x,name,index)
        if name=='pointer':return t.full_like(scores,-t.inf)
        return scores

def direct(m,ids):
    y=m.forward(ids)/T;y[:,:,1]=-t.inf
    return y.softmax(-1)

class Reader:
    def __init__(self,m):
        self.m=m;self.w=m.W;self.c=m.id['貓']
        self.proj=[t.cat([m.W[n+'.'+p] for p in ('qk' if n=='pointer' else 'qkv')]).T.contiguous() for n in HEAD]
        self.post=[m.W[n+'.o'].T.contiguous() for n in HEAD[:4]]
        self.des={ch:Design(m,ch) for ch in TARGET}
        self.out=t.stack([m.unembed[self.c]]+[d.u for d in self.des.values()])

    def trace(self,ids,branch=True,placement=False):
        # Shift the first half of each key rightward once. Cache the last
        # unshifted half for the next character's self-slot.
        assert not (ids==self.c).any()
        w=self.w;b,s=ids.shape;cache=[]
        mask=t.ones(s,s,dtype=t.bool).triu(1)
        def score(h,n,a):
            q,k,*v=(h@self.proj[n]).split(128,-1)
            shift=k.clone();shift[:,0,:64]=0;shift[:,1:,:64]=k[:,:-1,:64]
            if branch:cache.append((shift,k[:,-1:,:64],v[0] if v else None))
            if n!=4 or placement:
                z=(q@shift.transpose(1,2))/math.sqrt(128)+w[f'position.{a}'][:s,:s]
                z.masked_fill_(mask,-t.inf)
                if n==4:return z
                return (z.softmax(-1)@v[0])@self.post[n]
        x=self.m.embed[ids]
        for l in range(2):
            h=rms(x);x=x+(score(h,l*2,0)+score(h,l*2+1,1))
            x=x+(rms(x)@w[f'layers.{l}.first'].T).relu()@w[f'layers.{l}.second'].T
        r=rms(x);ptr=score(r,4,2)
        if not placement:return cache,None
        # Unseen 貓 has no pointer mass. Replace its unnormalized weight
        # in both normalizers; every non-cat score stays the same.
        logits=r@self.m.unembed.T+w['bias'][:s]
        both=probs(logits,ptr,ids[:,None,:].expand(-1,s,-1))
        old=t.logit(both[...,self.c])
        shift=(r@(self.out-self.out[:1]).T)/T
        place=t.sigmoid(old.unsqueeze(-1)+shift.unsqueeze(-2))
        return cache,place

    def fan(self,ids,cache,d):
        assert not (ids==d.d).any()
        w=self.w;b,s=ids.shape;narm=len(d.names)
        def step(h,n,a):
            past,last,values=cache[n]
            q,k,*v=(h@self.proj[n]).split(128,-1)
            self_score=(q[:,:,:64]*last+q[:,:,64:]*k[:,:,64:]).sum(-1,keepdim=True)
            scores=t.cat([q@past.transpose(1,2),self_score],2)/math.sqrt(128)+w[f'position.{a}'][s,:s+1]
            if n==4:return scores
            att=scores.softmax(-1)
            return (att[:,:,:s]@values+att[:,:,s:]*v[0])@self.post[n]
        x=d.emb.unsqueeze(0).expand(b,-1,-1)
        for l in range(2):
            h=rms(x);x=x+(step(h,l*2,0)+step(h,l*2+1,1))
            x=x+(rms(x)@w[f'layers.{l}.first'].T).relu()@w[f'layers.{l}.second'].T
        r=rms(x);z=r@self.m.unembed.T+w['bias'][s]
        z[:,:,self.c]=(r*d.out).sum(-1)+w['bias'][s,self.c]
        ptr=step(r,4,2)
        labels=t.cat([ids[:,None,:].expand(-1,narm,-1),d.tok[None,:,None].expand(b,-1,-1)],2)
        return probs(z,ptr,labels)

    def validate(self,bank):
        m=self.m;v=m.id
        # Known D97 named-case probability, independent of the 次 results.
        w=dict(m.W);w['descriptors']=w['descriptors'].clone();w['descriptors'][:,self.c]=w['descriptors'][:,v['愛']]
        alt=Daughter(w,dict(config=m.c,vocab=m.vocab))
        ex=t.tensor([m.encode('~我貓')]);y=[float(direct(z,ex)[0,-1,v['你']]) for z in [m,alt]]
        check('D97 ~我貓→你',max(abs(a-b) for a,b in zip(y,[.0828567257,.828759566]))<1e-9,'cat %.10f 愛 card %.10f'%tuple(y))
        err=pos=kl=0.;num=0
        for s in (2,21,77):
            seq=bank[:,:s];batch=seq[~t.isin(seq,t.tensor(m.encode('貓'+TARGET))).any(1)][:2].clone()
            if s==2:batch[0,-1]=v['一']
            cache,place=self.trace(batch,placement=True)
            for j,d in enumerate(self.des.values(),1):
                p=self.fan(batch,cache,d);q,k=metrics(p,d)
                names=d.names if d.ch!='次' else [z for z in d.names if not z.startswith('rot')]+['rot00','rot15','rot38']
                for h in (0,1):
                    for name in names:
                        u=d.idx[name]; zz=d.fork(name,h)
                        suffix=d.tok[u].expand(len(batch),1)
                        raw=direct(zz,t.cat([batch,suffix],1));num+=len(batch)
                        err=max(err,worst(p[:,u,h]-raw[:,-1]))
                        which=j if d.edit[u] else 0
                        pos=max(pos,worst(place[:,:,h,which].log()-raw[:,:-1,self.c].log()))
                        s0=raw[:,-1,d.keep];s0=s0/s0.sum(1,keepdim=True)
                        if name=='real':ref=s0
                        kl=max(kl,worst((ref*(ref/s0).log()).sum(1)-k[:,u,h]))
        check('ON/OFF materialized forks and untouched placement',max(err,pos,kl)<1e-9,'traces',num,'worst probability=%.3e placement_log=%.3e KL=%.3e'%(err,pos,kl))

    def normalizers(self,bank):
        n=len(self.des);sums=t.zeros(n,2,2);counts=t.zeros(n,dtype=t.long)
        for batch in bank.split(24):
            # An edit to an earlier cat need not be simulated since no later slot
            # qualifies. Truncate the risk mask and use a filler only in its future.
            original=batch[:,:L];ids=original.masked_fill(original==self.c,0)
            _,p=self.trace(ids,branch=False,placement=True)
            for j,d in enumerate(self.des.values()):
                good=((original==self.c)|(original==d.d)).cumsum(1)==0
                counts[j]+=good.sum();sums[j]+=p[good][:,:,[0,j+1]].sum(0)
        norm=sums[:,:,1].log()-sums[:,:,0].log()
        for j,name in enumerate(self.des):print('placement calibration',name,'eligible',int(counts[j]),'ln(mass_card/mass_cat) ON %.7f OFF %.7f'%tuple(norm[j].tolist()))
        return {name:norm[j] for j,name in enumerate(self.des)}
