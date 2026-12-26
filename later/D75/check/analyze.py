"""Verifier's independent measurements. dpy analyze.py after dpy samples.py.
Uses unshifted keys and sums two attention maps; mixtures are conditional distributions
and a sigmoid; Shapley taken by averaging intervention orders. No D75 program imports.
"""
import sys
sys.dont_write_bytecode=True
import itertools as it, math, re, time, json
from pathlib import Path
from types import SimpleNamespace as NS
from collections import defaultdict
import torch as t
from torch.nn.functional import linear, pad, normalize
from samples import gate,setup,stems,say,digest,rn,H,D75,start

def pages(name):return json.loads(Path(name+'.json').read_text())

def stack(rows):return {key:t.cat([part[key] for part in rows],dim=0) for key in rows[0]}

def shapley(f,n):
    # Average over paths from empty to full coalition; no subset weights needed.
    result=[t.zeros_like(f[(0,)*n]) for _ in range(n)]
    for perm in it.permutations(range(n)):
        mask=[0]*n
        for p in perm:
            a=f[tuple(mask)];mask[p]=1
            result[p]+=f[tuple(mask)]-a
    out=t.stack(result)/math.factorial(n)
    assert (out.sum(0)-(f[(1,)*n]-f[(0,)*n])).abs().max()<1.e-11
    return out

def interval(data,den=None,r=4000,seed=1750107):
    data=data.double().view(-1);N=len(data)
    rng=t.Generator().manual_seed(seed)
    den=t.ones_like(data) if den is None else den.double().view(-1)
    draws=t.randint(N,(r,N),generator=rng)
    vals=data[draws].sum(-1)/den[draws].sum(-1)
    return (float(data.sum()/den.sum()),*t.quantile(vals,t.tensor([.025,.975])).tolist())

def CI(data,den=None,replicate=False):
    a,b,c=interval(data,den,2000,7501225) if replicate else interval(data,den)
    return f'{a:+.5f} [{b:+.5f},{c:+.5f}]'

def both(name,x,den=None):
    orig=CI(x,den,True); new=CI(x,den)
    say(name,'D75 RNG',orig,'verifier RNG',new)
    return orig

def tv(p,q):return t.linalg.vector_norm(p-q,ord=1,dim=-1)/2

def zero_safe_max(x):return float(x.abs().max())

def log_ratio(x):return (x[...,N]/x[...,T]).log()

def install():
    global model,cut,W,N,T,F,width,sep
    model,cut=setup();W=model.W;N,T,F=model.encode('\n~。');width=model.c['width'];sep='~。\n？！ ，＊'

def encode(s):
    b=t.tensor([model.encode(p) for p in s]); assert not b.eq(1).any()
    return b

def mlp(x,l=1):
    return linear(linear(rn(x),W[f'layers.{l}.first']).relu(),W[f'layers.{l}.second'])

def score(q,k,index,mode='both'):
    # The previous-character part of QK has a zero column prepended. Operates on the full map or its last row.
    L=k.shape[-2];R=q.shape[-2]; h=width//2
    assert R==L or R==1
    z=W['position.'+str(index)][L-R:L,:L]
    if R>1:z=z.masked_fill(t.arange(L)[None]>t.arange(L)[:,None],-t.inf)
    if mode!='previous':z=z+(q[...,h:]@k[...,h:].transpose(-2,-1))/math.sqrt(width)
    if mode!='current':z=z+pad(q[...,:h]@k[...,:-1,:h].transpose(-2,-1),(1,0))/math.sqrt(width)
    return z

class Read:
    def __init__(self,x,l,i):
        path=f'layers.{l}.heads.{i}.'
        self.q=linear(x,W[path+'q']);self.k=linear(x,W[path+'k'])
        self.val=linear(x,W[path+'o']@W[path+'v'])
        self.a=score(self.q,self.k,i).softmax(-1)
        self.w=self.a@self.val

class Frame:
    def __init__(self,tokens):
        self.ids=tokens
        x=model.embed[tokens]; xx=rn(x)
        r=x+Read(xx,0,0).w+Read(xx,0,1).w
        self.inp=r+mlp(r,0); self.u=rn(self.inp)
        self.b=Read(self.u,1,0); self.h=Read(self.u,1,1)
        self.base=self.inp+self.b.w
    def full(self,w=None,background=None):
        if background is None: background=self.base
        y=background+(self.h.w if w is None else w)
        return rn(y+mlp(y))
    def last(self,w,freeze=False):
        x=self.base[:, -1:]+w
        return rn(x+mlp((self.base+self.h.w)[:, -1:] if freeze else x))
    def finalF(self,w,freeze=False):
        # Pure vocabulary, pre-copy and pre-temperature
        return (self.last(w,freeze)[:,0]@(model.unembed[N]-model.unembed[T]))+(W['bias'][self.ids.size(1)-1,N]-W['bias'][self.ids.size(1)-1,T])
    def terms(self,y,last=True):
        x=y[:,-1:] if last else y
        logits=linear(x,model.unembed)+W['bias'][y.shape[1]-x.shape[1]:y.shape[1]]
        return logits,linear(x,W['pointer.q']),linear(y,W['pointer.k'])
    def hybrid(self,*terms):
        z,q,k=terms; pointers=score(q,k,2)
        copies=t.zeros_like(z); idx=self.ids[:,None,:].expand_as(pointers)
        c=pointers.softmax(-1); v=z.softmax(-1)
        g=(pointers.logsumexp(-1)-z.logsumexp(-1)).sigmoid()
        copies.scatter_add_(-1,idx,c)
        p=t.lerp(v,copies,g[...,None])
        return NS(v=v,p=p,g=g,c=copies,ptr=c*g[...,None])
    def lastP(self,y):return self.hybrid(*self.terms(y)).p[:,0]
    def lastpatch(self,y,w):return self.lastP(t.cat((y[:,:-1],self.last(w)),1))

def anchor():
    raw=encode([x[:-1] for x in pages('anchor')]);dr=[];ss=[];ds=[];worst=0.
    for b in raw.split(25):
        d=Frame(b); ss.append(d.h.q.square().sum(-1))
        cache={}; native=model.forward(b,cache); ablated=cut.forward(b)
        p=d.hybrid(*d.terms(d.full(),False)); o=d.hybrid(*d.terms(d.full(0),False))
        worst=max(worst,*(zero_safe_max(x) for x in [p.p.log()-native,p.ptr-cache['copy'],d.h.a-cache[H],o.p.log()-ablated,d.h.a.triu(1),p.p.sum(-1)-1]))
        ds.append((ablated.exp()-native.exp())[b==F][:,[T,N]])
    assert worst<1.e-10
    for suffix in ('','。'):
        q=[Frame(encode([x+suffix+sign for x in stems()])).h.q[:,-1] for sign in '~。']; dr.append(q[0]-q[1])
    ref=t.cat(dr); rms=t.cat(ss).mean().sqrt(); dist=ref.norm(dim=1).mean(); dp=t.cat(ds)
    say('Anchor 1..200 full logP, zero-O, attention, copy, causal and sum worst',f'{worst:.3e}', 'Family A n',len(ref),f'rms {rms:.4f} norm {dist:.4f} ratio {dist/rms:.4f}',len(dp),'dots',*(f'{u*100:+.2f}pp' for u in dp.mean(0)))
    assert f'{dist/rms:.4f}'=='1.1897' and len(dp)==2846 and [f'{u*100:+.2f}' for u in dp.mean(0)]==['+2.00','-1.37']
    return ref.mean(0)

def testA(corpus,reference):
    rows=[]; controls=t.zeros(128)
    directions=normalize(t.randn(128,width,generator=t.Generator().manual_seed(7501)),dim=-1)
    for batch in corpus.split(32):
        last=batch[:,:41].clone();last[:,-1]=F;dot=Frame(last)
        other=last.clone();other[:,-1]=T;tilde=Frame(other)
        q=dot.h.q[:,-1:];qt=tilde.h.q[:,-1:];delta=qt-q
        sel=((last==T)|(last==N)).double(); noPrompt=sel.clone(); noPrompt[:,0]=0.
        base=dot.h.a[:,-1]; new=score(qt,dot.h.k,1).softmax(-1)
        y=dot.full();p=dot.lastP(y);p_new=dot.lastpatch(y,new@dot.h.val)
        # Compare fixed-direction perturbations at each poem's observed displacement length.
        # Treat the directions as an additional batch index, not a query position.
        pred=q[:,None]+directions[None,:,None,:]*delta.norm(dim=-1,keepdim=True)[:,None]
        null=score(pred,dot.h.k[:,None],1).softmax(-1).squeeze(2)
        controls+=((base[:,None]-null)*sel[:,None]).sum((0,2))
        def mass(query,keys=dot.h.k):return (score(query,keys,1).softmax(-1)[:,0]*sel).sum(1)
        rows.append(dict(b=(base*sel).sum(1),n=(new[:,0]*sel).sum(1),vdelta=delta[:,0],
                         reverse=mass(q,tilde.h.k),t0=mass(qt,tilde.h.k),donor=mass(q.roll(1,0)),
                         prev=mass(t.cat((qt[:,:,:64],q[:,:,64:]),-1)),cur=mass(t.cat((q[:,:,:64],qt[:,:,64:]),-1)),
                         tva=tv(base,new[:,0]),tvp=tv(p_new,p),p0=p[:,N],pn=p_new[:,N],
                         b_inner=(base*noPrompt).sum(1),n_inner=(new[:,0]*noPrompt).sum(1),
                         normOnly=mass(normalize(q,dim=-1)*qt.norm(dim=-1,keepdim=True)),
                         directionOnly=mass(normalize(qt,dim=-1)*q.norm(dim=-1,keepdim=True))))
    data=stack(rows); diff=data['b']-data['n']; controls/=len(diff); direction=data.pop('vdelta').mean(0)
    say('A prefix 40 n',len(diff),'cos(D44)',f'{normalize(direction,dim=0)@normalize(reference,dim=0):.6f}')
    say('A',*(f'{key}={v.mean():.5f}' for key,v in data.items()))
    say('A normOnly and directionOnly and excluding prompt (_inner) are verifier-only stress checks')
    say('A 128 isotropic mean, p95, max',*(f'{u:+.5f}' for u in [controls.mean(),controls.quantile(.95),controls.max()]))
    both('A drop',diff);both('A fraction',diff,data['b']);both('A minus prompt drop',data['b_inner']-data['n_inner'])
    return bool(interval(diff)[1]>0 and diff.mean()/data['b'].mean()>=.4 and diff.mean()>controls.quantile(.95))

def testCpair(fr):
    def target(w,freeze=False):return sum(a.finalF(w,freeze) for a in fr)/2
    results={}; x=10
    for switches in it.product((0,1),repeat=4):
        q,k,v,r=switches
        attention=score(fr[q].h.q[:,-1:],fr[k].h.k,1).softmax(-1)
        ov=t.cat((fr[r].h.val[:,:x],fr[v].h.val[:,x:x+1],fr[r].h.val[:,x+1:]),1)
        results[switches]=target(attention@ov)
    H1=fr[1].h.w[:,-1:];H0=fr[0].h.w[:,-1:]
    total=target(H1)-target(H0); frozen=target(H1,True)-target(H0,True)
    parts=shapley(results,4)
    assert zero_safe_max(parts.sum(0)-total)<1.e-11
    # Single-source patch: use pre-shift key rows. Two orientations, both recipient backgrounds.
    cuts={}
    for kind in ('current','next','keyval','sham'):
        shifts=[]
        for base,donor in ((fr[0],fr[1]),(fr[1],fr[0])):
            v=base.h.val.clone(); k=base.h.k.clone()
            if kind in ('current','keyval'):k[:,x,64:]=donor.h.k[:,x,64:]
            if kind in ('next','keyval'):k[:,x,:64]=donor.h.k[:,x,:64]
            if kind=='keyval':v[:,x]=donor.h.val[:,x]
            if kind=='sham':v[:,x-1]=donor.h.val[:,x-1]
            patch=score(base.h.q[:,-1:],k,1).softmax(-1)@v
            shifts.append(target(patch)-target(base.h.w[:,-1:]))
        cuts[kind]=(shifts[0]-shifts[1])/2
    assert zero_safe_max(cuts['sham'])<1e-11
    return dict(total=total,frozen=frozen,Q=parts[0],K=parts[1],mark=parts[2],rest=parts[3],**cuts)

def testBC(corpus):
    lex=[s.translate(str.maketrans('','',sep))[:24] for s in corpus[:1024]]
    lex=[s for s in lex if len(s)==24]
    say('B/C primary, lexical material n',len(lex),'first',lex[0]);assert len(lex)==1024
    for k in (5,3,8,16):
        rows=[];shap=[]
        for j in range(0,len(lex),64):
            fr=[]; stats=[]
            for flag in ('~','\n'):
                ids=encode(['~'+w[:8]+'。'+flag+w[8:8+k]+'。' for w in lex[j:j+64]])
                d=Frame(ids);fr.append(d); y=d.full(); a=d.h.a[:,-1]; s={'attX':a[:,10],'attNext':a[:,11]}
                variants={'stock':y,'off':d.full(0)}
                if k==5:
                    variants['sib']=d.full(background=d.inp)
                    itilde=ids.clone(); itilde[:,-1]=T
                    q=Frame(itilde).h.q[:,-1:];qt=score(q,d.h.k,1).softmax(-1)
                    a0=score(d.h.q[:,-1:],d.h.k,1); a0[...,10]=-t.inf
                    for label,att in [('link',a0.softmax(-1)),('qpatch',qt)]:
                        variants[label]=t.cat((y[:,:-1],d.last(att@d.h.val)),1)
                for arm,u in variants.items():
                    b=d.hybrid(*d.terms(u));s[arm+'v']=log_ratio(b.v[:,0]);s[arm+'p']=log_ratio(b.p[:,0]);s[arm+'NL']=b.p[:,0,N];s[arm+'vNL']=b.v[:,0,N]
                stats.append(s)
            rows.append({a:t.stack([c[a] for c in stats],dim=1) for a in stats[0]})
            if k==5:shap.append(testCpair(fr))
        tab=stack(rows);G={key:x[:,1]-x[:,0] for key,x in tab.items() if key.endswith(('p','v'))}
        say('B k',k,'X=⏎ minus ~',*(f'{u}={g.mean():+.5f}' for u,g in G.items()))
        dv=G['stockv']-G['offv'];both(f'B k={k} head contribution in vocab',dv)
        if k==5:
            for i,sym in enumerate('~⏎'):
                say('B k=5 X='+sym,*(f'{u}={y[:,i].mean():.5f}' for u,y in tab.items() if u in ['attX','attNext','stockNL','stockvNL','offNL','offvNL']))
            bpass=bool(dv.mean()>=.5 and interval(dv)[1]>0)
            c=stack(shap); h=c['total']; v=c['mark']-h/2
            say('C exact 4! path split',*(f'{u}={y.mean():+.5f}' for u,y in c.items()),f'share={c["mark"].mean()/h.mean():.5f}')
            both('C H',h);both('C Vmarker - H/2',v)
            cpass=bool(h.mean()>=.5 and interval(h)[1]>0 and interval(v)[1]>0)
    return bpass,cpass

def counts(seqs,L):
    x=[s[-L:] for s in seqs]
    cnt=t.tensor([s.count('。\n') for s in x],dtype=t.double);hit=(cnt>0).double()
    stop=t.tensor([s[:-1].count('。') for s in x],dtype=t.double)
    return dict(hit=hit,count=cnt,opp=stop,extra=cnt-hit,love=t.tensor([s.count('愛你') for s in x],dtype=t.double),
                distinct=t.tensor([len(set(zip(s,s[1:])))/(L-1) for s in x]))

def behavior(corpus):
    s={}
    for label in ('stock','zero'):
        for suffix,sign in [('T','~'),('N','\n')]:
            arm=label+suffix;data=pages(arm);assert len(data)==1536
            prompts=stems()
            assert all(x[:-64]==prompts[i%12].split('。')[0]+'。'+sign for i,x in enumerate(data))
            d=counts(data,64); s[arm]=d
            say(arm,'64 draws, 12 stems',*(f'{u}={x.mean():.5f}' for u,x in d.items()),f'rate={d["count"].sum()/d["opp"].sum():.5f}','hits/pairs',int(d['hit'].sum()),int(d['count'].sum()))
    for measure in ('hit','count','opp','extra'):
        a=s['stockN'][measure]-s['stockT'][measure];b=s['zeroN'][measure]-s['zeroT'][measure]
        say('D',measure,f'priming {a.mean():+.5f} off {b.mean():+.5f}');both('D Δ '+measure,a-b)
        if measure=='hit':
            both('D stock incidence lift',a);both('D fraction removed',a-b,a)
            both('D one-third margin',a-b-a/3)
            both('D head-on minus off for newline primed first pair',s['stockN']['hit']-s['zeroN']['hit'])
            stem_means=(a-b).reshape(-1,12).mean(0)
            say('D fixed-stem differences',*(f'{x:+.5f}' for x in stem_means))
            loo=(stem_means.sum()-stem_means)/11
            say('D leave-one-stem-out DID range',f'{loo.min():+.5f}',f'{loo.max():+.5f}')
            dpass=bool(a.mean()>=.08 and interval(a)[1]>0 and (a-b).mean()/a.mean()>=1/3 and interval(a-b)[1]>0)
    stock=counts(corpus[:1024],80);ab=counts(pages('bareoff'),80)
    for key in stock:both('bare off-stock '+key,ab[key]-stock[key])
    return dpass

def supplement():
    spans=defaultdict(list);gaps=[];nnew=0
    for s in pages('ext'):
        m=re.search('。([~\n])([^'+re.escape(sep)+']{1,16})。',s)
        if not m:continue
        nnew+=int(m[1]=='\n');gaps.append(len(m[2]));spans[m.end()].append((s[:m.end()],m.start(1)))
    say('Exploratory exact windows, independent regex and grouping by length (no padding):',len(gaps),'of 512 median',sorted(gaps)[len(gaps)//2],'~',len(gaps)-nnew,'NL',nnew)
    results=[]
    for length in sorted(spans):
        tag=[]
        for sign in ('~','\n'):
            d=Frame(encode([u[:j]+sign+u[j+1:] for u,j in spans[length]]))
            arms=[d.terms(d.full(0)),d.terms(d.full())]
            m=[d.hybrid(*a) for a in arms]; y0,y1=m
            # Gate, conditional copy, vocabulary as three independent factors (interaction distributed by paths).
            prob={}; lr={}
            for mask in it.product((0,1),repeat=3):
                vg,cg,gg=mask;gate1=m[gg].g[:,0]
                prob[mask]=t.lerp(m[vg].v[:,0,N],m[cg].c[:,0,N],gate1)
                parts=[arms[i][j] for j,i in enumerate(mask)]
                lr[mask]=log_ratio(d.hybrid(*parts).p[:,0])
            v,c,g=shapley(prob,3);z,q,k=shapley(lr,3)
            p=y1.p[:,0,N]-y0.p[:,0,N];assert zero_safe_max(p-v-c-g)<1.e-10
            tag.append(dict(p=p,v=v,copy=c,gate=g,Fvoc=log_ratio(y1.v[:,0]),Fmix=log_ratio(y1.p[:,0]),
                            delta=log_ratio(y1.p[:,0])-log_ratio(y0.p[:,0]),logits=z,Q=q,K=k))
        results.append({key:t.stack([r[key] for r in tag],dim=1) for key in tag[0]})
    x=stack(results)
    for i,lab in enumerate('~⏎'):
        for key in ['p','v','copy','gate']:both('extension pp X='+lab+' '+key,100*x[key][:,i])
    for key in ['Fvoc','Fmix','delta','logits','Q','K']:both('extension nats '+key,x[key][:,1]-x[key][:,0])

def main():
    gate('analysis start'); install()
    say('CIs: within-seed/page paired percentile. D75 RNG = 2000 draws seed 7501225, verifier RNG = 4000 draws seed 1750107; 95%.')
    ref=anchor(); corpus=pages('bare'); assert len(corpus)==2048
    a=testA(encode(corpus),ref); b,c=testBC(corpus);d=behavior(corpus)
    say('D75 independent scoring A B C D',a,b,c,d,f'{sum((a,b,c,d))}/4')
    supplement();gate('analysis end')

if __name__=='__main__':main()
