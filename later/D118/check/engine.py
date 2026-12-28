"""Independent D118 verification engine. No imports from D118 or D72.
Use stock forward's attention tape, pool before OV, manual RMS/MLP Jacobians.
Additional full recomputation (including QK and pointer) as a positive control.
"""
import sys
sys.dont_write_bytecode=True
from pathlib import Path
import torch as t
from torch.nn.functional import normalize as unit
sys.path.insert(0,str(Path.cwd().parents[1]/'tools'))
from common import WDIR,load
from types import SimpleNamespace as NS

t.set_grad_enabled(False)
t.set_default_dtype(t.float64)
file=Path(WDIR)/'model.safetensors'
P='聲音 時候 歲月 花兒 月亮 眼淚 心情 身影 童年 星光 歌曲'.split()
labels=''.join(p[1] for p in P)
N=len(P)
seq=range(N)
groups=[range(5),range(5,N)]

def norm(x):return t.sqrt(1e-6+t.mean(x*x,-1,keepdim=True))
def ren(x):return x/norm(x)
def nback(x,v):
    # d/dx of the rowwise contraction v . RMSNorm(x)
    r=norm(x)
    return v/r - x*(v*x).mean(-1,keepdim=True)/(r**3)

def head(l,i):return f'layers.{l}.heads.{i}'
def peak(z):return z.abs().max().item()
def gen(s):return t.Generator().manual_seed(s)
def projection(rows,d):
    return (rows@d)[:,None]*rows/rows.square().sum(-1,keepdim=True)
def align(v,d):
    return t.where((v@d[:,None])<0,-v,v)

def scores(w,h,name,i):
    # Independent query and delayed key plus causal mask.
    q=h@w[name+'.q'].T
    k=h@w[name+'.k'].T
    D=q.size(-1); n=h.size(1)
    k1=k[:,:,:D//2].roll(1,dims=1); k1[:,0]=0
    s=q[:,:,:D//2]@k1.mT+q[:,:,D//2:]@k[:,:,D//2:].mT
    logits=s/(D**.5)+w[f'position.{i}'][:n,:n]
    return logits+t.full((n,n),-t.inf).triu(diagonal=1)

class Engine:
    def __init__(self):
        self.m=m=load(threads=1)
        assert t.get_num_threads()==1 and m.embed.dtype==t.float64 and m.embed.device.type=='cpu'
        self.w=w=m.W
        self.emb=(w['descriptors'].T@w['input.meaning'].T)+w['input.word'].T
        self.U=(w['descriptors'].T@w['output.meaning'].T)+w['output.word'].T
        assert peak(self.U-m.unembed)<1e-13 and peak(self.emb-m.embed)<1e-13
        self.D=self.U.shape[1]
        self.ov={head(l,i):(w[head(l,i)+'.o']@w[head(l,i)+'.v']).T for l in range(2) for i in range(2)}
        self.de,self.yi=ren(self.emb[m.encode('的一')])@self.ov[head(0,0)]
        self.words=[i for i,c in enumerate(m.vocab) if c not in '＊~。？！ ，\n']
        assert all('\u4e00'<=m.vocab[i]<='\u9fff' for i in self.words)
        self.Y=m.encode(labels); self.WY=[self.words.index(y) for y in self.Y]
        self.ref=sorted(set(self.words)-set(m.encode(''.join(P))))
        assert len(self.ref)==355 and len(self.words)==376 and all(m.id[c]!=1 for c in ''.join(P))
        self.du=self.U[self.Y]-self.U[self.ref].mean(0)
        self.axes=unit(self.du)
        # Dual frame row i gives a direction orthogonal to all j != i in the readout span.
        self.dual=t.linalg.pinv(self.du).T
        assert peak(self.dual@self.du.T-t.eye(N))<1e-12
        self.proj=self.dual.T@self.du
        self.core=t.linalg.pinv(self.du[:5])@self.du[:5]
        self.boot=t.randint(128,(2000,128),generator=gen(11827))
        self.rnd=unit(t.randn(63,self.D,generator=gen(11863)))
        self.perp=self.de@(t.eye(self.D)-self.proj)
        self.other_rand=unit(t.randn(63,self.D,generator=gen(11864))@(t.eye(self.D)-self.proj))
        self.other_rand=align(self.other_rand,self.de)*self.perp.norm()
        assert peak(self.du@self.perp)<1e-12 and peak(self.other_rand@self.du.T)<1e-12
        self.errors={}
    def check(self,key,delta):
        e=peak(delta)
        assert e<1e-9,(key,e)
        self.errors[key]=max(self.errors.get(key,0.),e)
    def ff(self,x,l):
        return (ren(x)@self.w[f'layers.{l}.first'].T).clamp(min=0)@self.w[f'layers.{l}.second'].T
    def ffback(self,x,l,v):
        a=self.w[f'layers.{l}.first'];b=self.w[f'layers.{l}.second']
        active=(x@a.T)>0
        return v+nback(x,((v@b)*active)@a)
    def ids(self,pages,src,k):
        return t.tensor([self.m.encode(p+src+P[k][0]) for p in pages])
    def scan(self,ids,change=None,frz=None):
        # Complete pass, all positions. Free attention unless given stock tape.
        w=self.w; x=self.emb[ids]; L=ids.size(1)
        for layer in range(2):
            h=ren(x)
            for i in range(2):
                key=head(layer,i)
                att=frz[key] if frz is not None else scores(w,h,key,i).softmax(-1)
                if layer==i==0:a=att[:,-1,-2,None]
                x=x+att@(h@self.ov[key])
            if not layer and change is not None:x[:,-1]+=a*change
            x=x+self.ff(x,layer)
        h=ren(x); logits=h@self.U.T+w['bias'][:L]
        ptr=scores(w,h,'pointer',2)
        prob=t.cat((logits,ptr),dim=-1).softmax(-1)
        v=len(self.U)
        mixed=prob[:,:,:v]+prob[:,:,v:]@t.nn.functional.one_hot(ids,v).double()
        return logits[:,-1],mixed
    def tape(self,pages,src,k,gate=False):
        ids=self.ids(pages,src,k); c={}; truth=self.m.forward(ids,c).exp()
        e=self.emb[ids]; h=ren(e); a=c[head(0,0)][:,-1,-2,None]
        for i in range(2):
            name=head(0,i);e=e+(c[name]@h)@self.ov[name]
        pre=e[:,-1]; ff0=c['layers.0.mlp']@self.w['layers.0.second'].T
        self.check('ff0',self.ff(e,0)-ff0)
        h=ren(e+ff0)
        base=[c[head(1,i)][:,-1:]@h for i in range(2)]
        mass=[c[head(1,i)][:,-1:,-1:] for i in range(2)]
        B=NS(x=pre,a=a,bias=self.w['bias'][ids.size(1)-1],base=base,mass=mass,h=h[:,-1:],k=k)
        B.stock=self.replay(B,t.zeros(1,self.D))
        self.check('ff1',B.stock.m1[:,0]-c['layers.1.mlp'][:,-1]@self.w['layers.1.second'].T)
        # Remove the recorded copy contribution analytically on every test case.
        ptr=c['copy'][:,-1]; pp=t.zeros_like(truth[:,-1]).scatter_add(1,ids,ptr)
        self.check('stock mixed',B.stock.logit[:,0].softmax(-1)*(1-ptr.sum(1,keepdim=True))+pp-truth[:,-1])
        if gate:
            z,p=self.scan(ids[:3]);self.check('full stock vs cache',z-B.stock.logit[:3,0]);self.check('stock incl pointer',p-truth[:3])
            for v in ((-self.de if src=='的' else self.de-self.yi), projection(self.du,-self.de if src=='的' else self.de-self.yi)[k]):
                z,_=self.scan(ids[:3],v,{n:mat[:3] for n,mat in c.items()}); self.check('frozen edit',z-self.replay(B,v[None]).logit[:3,0])
        return B
    def replay(self,B,delta,clamp=False):
        # Batch x changes x hidden; replace only last normalized token inside each L1 pool.
        x=B.x[:,None]+B.a[:,None]*delta[None]
        m0=B.stock.m0 if clamp else self.ff(x,0)
        x1=x+m0; hh=ren(x1)-B.h
        pool=sum((B.base[i]+B.mass[i]*hh)@self.ov[head(1,i)] for i in range(2))
        x2=x1+pool
        m1=B.stock.m1 if clamp else self.ff(x2,1)
        f=x2+m1
        return NS(x=x,x1=x1,x2=x2,m0=m0,m1=m1,v1=pool,f=f,div=norm(f),logit=ren(f)@self.U.T+B.bias)
    def gradient(self,pages,j):
        B=self.tape(pages,'的',j)
        r=self.replay(B,-.5*self.de[None])
        g=self.ffback(r.x2,1,nback(r.f,self.du[j]))
        gv=sum(B.mass[i]*(g@self.ov[head(1,i)].T) for i in range(2))
        g=self.ffback(r.x,0,g+nback(r.x1,gv))
        # Analytic gradient checked along a probe using a finite difference in the pre-MLP state.
        eps=2e-6; u=self.rnd[j]
        direction=self.replay(B,-.5*self.de[None]+t.tensor([eps,-eps])[:,None]*u)
        contrast=ren(direction.f)@self.du[j]
        fd=(contrast[:,0]-contrast[:,1])/(2*eps*B.a[:,0])
        err=peak(fd-g[:,0]@u)
        assert err<1e-6,err
        return g[:,0].mean(0),err
    def fit(self,pages):
        grad,errs=zip(*(self.gradient(pages,j) for j in groups[0]))
        core=unit(t.stack(grad))
        def omit(x):
            a=x.sum(0)
            return unit(t.stack([a-x[j] if j<len(x) else a for j in seq]))
        self.shared=omit(core);self.byread=omit(self.axes[:5])
        assert peak(self.shared[5:]-self.shared[5])==0
        return max(errs)
    def edits(self,arm,k,prev):
        cut=arm=='CUT'; d=self.de if cut else self.de-self.yi
        pro=projection(self.du,d); ownnorm=pro.norm(dim=1)
        edits={'whole':d,'span':d@self.proj,'span_core':d@self.core}
        for typ,vec in [('p',pro),('u',projection(self.dual,d)),('raw',projection(self.U[self.Y],d))]:
            for i,x in enumerate(vec): edits[typ,i]=x
        if cut:
            edits['rem']=self.perp
            for i,x in enumerate(self.other_rand):edits['rp',i]=x
            self.check('perpendicular controls length',self.other_rand.norm(dim=1)-self.perp.norm())
            if k<2:
                for i in [0,1]:edits['short',i]=pro[i]*ownnorm[:2].min()/ownnorm[i]
        for j in ([k,prev] if cut else [k]):
            edits['G',j]=projection(self.shared,d)[j]
            edits['R',j]=projection(self.byread,d)[j]
            edits['match',j]=align(self.shared,d)[j]*ownnorm[j]
            rand=align(self.rnd,d)*ownnorm[j]
            self.check('shared length',edits['match',j].norm()-ownnorm[j])
            self.check('null length',rand.norm(dim=1)-ownnorm[j])
            assert (rand@d>=0).all()
            for i,x in enumerate(rand):edits['random',j,i]=x
        return edits
    def odds(self,logit):
        # Use a leave-one-out log normalizer; excludes every non-Han token.
        words=logit[...,self.words]
        return t.logit(words.softmax(-1)[...,self.WY])
    def evaluate(self,B,arm,edits):
        sg=-1 if arm=='CUT' else 1
        s=B.stock; end=self.Y
        def conditional(z):return z[...,self.words].softmax(-1)[...,self.WY]
        def unconditional(z):return z.softmax(-1)[...,end]
        # logit(target) minus logsumexp(all other Han) via stable log probabilities
        def logodds(z):
            lp=z[...,end]-t.logsumexp(z[...,self.words],dim=-1,keepdim=True)
            return lp-t.log(-t.expm1(lp))
        ref=logodds(s.logit); pw=conditional(s.logit); p=unconditional(s.logit)
        out={}; keys=list(edits)
        for start in range(0,len(keys),18):
            kk=keys[start:start+18];vec=t.stack([edits[v] for v in kk]);r=self.replay(B,sg*vec)
            z=r.logit; delta=sg*(z-s.logit)
            q=sg*(logodds(z)-ref)
            margin=delta[...,end]-delta[...,self.ref].mean(-1,keepdim=True)
            base=sg*(self.odds(self.replay(B,sg*vec,True).logit)-ref)
            self.check('odds algebra',self.odds(z)-logodds(z))
            fixed=r.f/s.div@self.U.T+B.bias
            parts=dict(direct=(B.a[:,None]/s.div)*(vec@self.du.T))
            for label in ('m0','v1','m1'):
                parts[label]=sg*((getattr(r,label)-getattr(s,label))/s.div)@self.du.T
            parts['scale']=sg*((ren(r.f)-r.f/s.div)@self.du.T)
            self.check('accounting',sum(parts.values())-margin)
            parts.update(word_logodds=q,word_pp=100*sg*(conditional(z)-pw),vocab_pp=100*sg*(unconditional(z)-p),
                         target_logit=delta[...,end],margin=margin,competition=q-margin,clamp=base,increment=q-base,
                         nofinal=sg*(logodds(fixed)-ref),mlp_raw=sg*((r.m0-s.m0+r.m1-s.m1)/B.a[:,None])@self.du.T,
                         direct_raw=sg*((r.x-s.x)/B.a[:,None])@self.du.T)
            for i,key in enumerate(kk):
                rec={label:v[:,i].mean(0).clone() for label,v in parts.items()}
                rec['q']=q[:,i].clone(); rec['wp']=parts['word_pp'][:,i,B.k].clone()
                rec['inc']=parts['increment'][:,i,B.k].clone();out[key]=rec
        return out,100*pw[:,0].mean(0),100*p[:,0].mean(0)
