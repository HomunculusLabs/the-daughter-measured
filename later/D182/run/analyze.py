"""D182 measurement. Run with the campaign dpy analyze.py, then dpy summarize.py.
All work is local, CPU, float64, one thread. No edits to the model or its source.
"""
import sys
sys.dont_write_bytecode = True
from pathlib import Path
import contextlib, copy, csv, gzip, hashlib, importlib.util, json, math, time, traceback
import torch
sys.path.insert(0,str(Path('../../tools').resolve()))
from common import load, WDIR, ROOT

OLD=Path('../20261227-burn-D113')
MODEL=Path(WDIR)/'model.safetensors'
PINS={MODEL:'7a1e5c2a1074104870392f6f1f6995eb4e647aa276b9835d286857a66c36ba90',
      OLD/'analyze.py':'5e776bd0ea23af682e078cc1abfb973b40608b42aa538a00be5f94db111accba',
      OLD/'trace.tsv':'3f12c50655e3acac3c4ae996f5e4f9f348cc82f38ccc5e5f67845d5970cc1106',
      OLD/'holdout.jsonl':'772ae9a6d5df91c0ea7f2193c4c6fbc33af0297c876f4b5697fe5548bf908c69',
      OLD/'frozen.tsv':'c346733f7440bfd88c400cb0734266a55624d7999fd1dcfd328a602fdc48b698',
      Path('PREREG.md'):'b210766657a4c40df9684b6ae1042941576126ac520481cb9af3008135835d46'}
N,T,SEED=2048,80,1822727001
K,CAP,BOOT=199,160,400
D=torch.float64
PANELS=1+K*2
FAMILIES={'real':slice(0,1),'A':slice(1,K+1),'E':slice(K+1,PANELS)}
COLS=['H_P','H_L','N_P','N_L']

def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def pin(stage):
    for p,h in PINS.items():
        a=sha(p);print(stage,str(p), 'sha256',a);assert a==h

def readtsv(p):
    with open(p,encoding='utf8') as f:return list(csv.DictReader(f,delimiter='\t'))
def table(p,header,rows):
    opener=gzip.open if p.endswith('.gz') else open
    with opener(p,'wt',encoding='utf8',newline='') as f:
        w=csv.writer(f,delimiter='\t',lineterminator='\n');w.writerow(header);w.writerows(rows)
    print('file',p,sha(p))
def rms(x):return (x.square().mean(-1,keepdim=True)+1e-6).sqrt()
def unit(x):return x/x.norm(dim=-1,keepdim=True)
def absmax(x):return float(x.abs().max())
def gen(s):return torch.Generator().manual_seed(s)
def flip_counts(prob):
    h1,h2,n1,n2=torch.logit(prob).unbind(-1)
    h,n=h1-h2,n1-n2
    return torch.stack([((h>=.10)&(n<=-.10)).sum(-1),((h<=-.10)&(n>=.10)).sum(-1)],-1)

class Panel:
    def __init__(self,m):
        rows=[r for r in readtsv(OLD/'frozen.tsv') if r['role'] in ('original','anchor')]
        self.pairs=[r['pair'] for r in rows];self.cues=list(dict.fromkeys(q[0] for q in self.pairs))
        assert len(rows)==49 and rows[-1]['role']=='anchor' and self.pairs[-1]=='歲月' and len(self.cues)==44
        self.who=torch.full((len(m.vocab),),-1,dtype=torch.long)
        self.ids=torch.tensor([m.id[q] for q in self.cues]);self.who[self.ids]=torch.arange(len(self.ids))
        self.owner=torch.tensor([self.cues.index(q[0]) for q in self.pairs]);self.target=torch.tensor([m.id[q[1]] for q in self.pairs])
        self.same=torch.tensor([q[0]==q[1] for q in self.pairs]);self.n=len(rows)-1
        self.group=[[j for j,q in enumerate(self.pairs) if q[0]==a] for a in self.cues]
        self.y=torch.zeros(len(self.ids),max(map(len,self.group)),dtype=torch.long)
        for c,js in enumerate(self.group):self.y[c,:len(js)]=self.target[js]
        self.slot=torch.tensor([self.group[c].index(j) for j,c in enumerate(self.owner.tolist())])
        self.trace=readtsv(OLD/'trace.tsv')[:len(rows)]
        for j,r in enumerate(rows):
            assert int(r['row'])==j and int(r['cueID'])==m.id[r['pair'][0]] and int(r['targetID'])==self.target[j]
            assert self.trace[j]['pair']==self.pairs[j] and r['role']==('original' if j<self.n else 'anchor')
        print('D113 frozen',self.n,'transitions',len(self.cues),'cues',int(self.same.sum()),'self;',len(self.cues)-sum(len(x)==1 for x in self.group),'cues shared incl anchor')
        print('Originals:',' '.join(self.pairs[:-1]),'| separate anchor',self.pairs[-1])
        print('Shared among originals:',[(a,[self.pairs[j] for j in js if j<self.n]) for a,js in zip(self.cues,self.group) if sum(j<self.n for j in js)>1])
    def archive(self,fields):return torch.tensor([[float(r[k]) for k in fields] for r in self.trace],dtype=D)

    def rotations(self,m):
        S=m.embed[self.ids];w=m.W;P=(w['input.meaning']@w['descriptors']).T[self.ids];L=w['input.word'].T[self.ids]
        assert torch.equal(S,P+L)
        a=(P*S).sum(-1,keepdim=True)/S.square().sum(-1,keepdim=True);parallel=a*S;b=P-parallel
        self.real=torch.stack((P,L),dim=1);self.S=S
        _,sv,vh=torch.linalg.svd(m.embed,full_matrices=False);eng=sv.square().cumsum(0)/sv.square().sum()
        dim=int((eng<.90).sum())+1;E=vh[:dim]
        print('Empirical E: uncentered vocabulary',tuple(m.embed.shape),'rank',int(torch.linalg.matrix_rank(m.embed)), 'leading modes',dim,'captured',f'{eng[dim-1]:.5%}','previous',f'{eng[dim-2]:.5%}','free dims per cue',dim-1)
        print('All-space A free dims per cue',S.shape[1]-1,'draws per family',K,'orthogonal radius range',float(b.norm(dim=1).min()),float(b.norm(dim=1).max()))
        blocks=[self.real[:,None]]
        for name,seed,V in [('A',18202,torch.eye(S.shape[-1],dtype=D)),('E',18203,E)]:
            # Orthogonalize in coefficients, not in ambient space after mapping back.
            direction=unit(S@V.T)[:,None];g=torch.randn((len(S),K,len(V)),dtype=D,generator=gen(seed))
            u=unit(g-(g*direction).sum(-1,keepdim=True)*direction)@V
            proj=parallel[:,None]+b.norm(dim=1)[:,None,None]*u
            split=torch.stack((proj,S[:,None]-proj),2)
            errs={'S':absmax(split.sum(2)-S[:,None]),'normP':absmax(split[:,:,0].norm(dim=-1)-P.norm(dim=-1)[:,None]),
                  'normL':absmax(split[:,:,1].norm(dim=-1)-L.norm(dim=-1)[:,None]),'orthogonality':absmax((u*unit(S)[:,None]).sum(-1)),
                  'radius':absmax((proj-parallel[:,None]).norm(dim=-1)-b.norm(dim=-1)[:,None]),
                  'parallel':absmax(((proj-P[:,None])*unit(S)[:,None]).sum(-1)),
                  'dotPL':absmax((split[:,:,0]*split[:,:,1]).sum(-1)-(P*L).sum(-1)[:,None]),
                  'subspace':absmax(u-(u@V.T)@V)}
            assert all(h<1e-11 for h in errs.values())
            print('GATE geometry',name,'seed',seed,'splits',len(S)*K,'max errors',*[f'{k}={v:.3g}' for k,v in errs.items()])
            blocks.append(split)
        self.x=torch.cat(blocks,1)
        lp,ll=self.real.norm(dim=-1).unbind(1);assert (lp>ll).all()
        print('P longer',f'{int((lp>ll).sum())}/{len(lp)}','unique cues; P/L median',f'{(lp/ll).quantile(.5):.4f}', 'range',f'{(lp/ll).min():.4f}..{(lp/ll).max():.4f}')
        table('geometry.tsv',['cue','normP','normL','normS','a','radius','gainP','gainL'],([q,*v] for q,v in zip(self.cues,torch.column_stack([lp,ll,S.norm(dim=1),a,b.norm(dim=1),rms(S)/rms(P),rms(S)/rms(L)]).tolist())))
    def bare(self,m):
        bias=m.W['bias'][0];assert torch.equal(bias.expand_as(m.W['bias']),m.W['bias'])
        def read(z):return (z@m.unembed.T+bias).softmax(-1)
        intact=read(self.S/rms(self.S));added=self.x.sum(2)
        err=absmax(read(added/rms(added))-intact[:,None]);assert err<1e-9
        print('GATE bare reconstructed intact all rows and symbols; max probability error',f'{err:.3g}')
        self.b0=intact[self.owner,self.target];self.b=torch.empty(len(self.pairs),PANELS,4,dtype=D)
        for c,js in enumerate(self.group):
            parts=self.x[c];prob=read(torch.cat((parts/rms(self.S[c]),parts/rms(parts)),dim=1))
            for j in js:self.b[j]=prob[:,:,self.target[j]]
        old=self.archive(['bare'+q for q in COLS]);e=max(absmax(old-self.b[:,0]),absmax(self.b0-self.archive(['bare_intact'])[:,0]));assert e<1e-9
        print('GATE D113 bare probability max abs error',f'{e:.3g}','anchor 歲月 H_P H_L N_P N_L',*[f'{v:.3%}' for v in self.b[-1,0]])

def sample(m):
    # The verified D113 cached sampler is imported for sample() only. All intervention, history-cache,
    # matching and measurement code below is local. No code is run from its __main__.
    spec=importlib.util.spec_from_file_location('sampler113',OLD/'analyze.py');mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod)
    sampler=mod.Local(m);seq=[];err=0.;ncheck=0
    print('Fresh',N,'stock ~ poems, seeds',f'{SEED}..{SEED+N-1}','draws',T,'mask ＊, temperature 0.85; scored t=0..79, unmasked temperature 1')
    for j in range(0,N,64):
        a=sampler.sample(SEED+j,64);seq.append(a)
        err=max(err,absmax(m.forward(a[:,:T]).exp()-sampler.prob));assert err<1e-9
        if j==0:
            for i in (0,1,2):ncheck+=int(m.generate('~',T,temperature=.85,seed=SEED+i)==m.decode(a[i].tolist()))
    assert ncheck==3
    print('GATE stock generation',f'{ncheck}/3','stock all distributions',N*T,'max abs error',f'{err:.3g}')
    data=torch.cat(seq);assert not (data==1).any()
    with open('holdout.jsonl','w',encoding='utf8') as f:
        for j,row in enumerate(data.tolist()):f.write(json.dumps(dict(seed=SEED+j,text=m.decode(row)),ensure_ascii=False)+'\n')
    print('file holdout.jsonl',sha('holdout.jsonl'))
    return data[:,:T]

class Scorer:
    """Stock-past, fresh-present scorer. Branches: recombined N, then PH, LH, PN, LN."""
    def __init__(self,m):
        w=m.W;self.m=m;self.W=m.c['width'];self.half=self.W//2;self.V=len(m.vocab)
        self.names=[f'layers.{l}.heads.{h}' for l in range(2) for h in range(2)]+['pointer']
        self.pos=[];self.mat=[];self.out=[];self.mlp=[]
        for j,name in enumerate(self.names):
            i=j%2 if j<4 else 2
            self.pos.append(w[f'position.{i}'][:T,:T].masked_fill(torch.ones(T,T,dtype=torch.bool).triu(1),-torch.inf))
            # The earlier page supplies the shifted first half. Need only the new own half-key.
            mats=[w[name+'.q'],w[name+'.k'][self.half:]]
            if j<4:mats.append(w[name+'.v']);self.out.append(w[name+'.o'].T)
            self.mat.append(torch.cat(mats).T.contiguous())
        for l in range(2):self.mlp.append([w[f'layers.{l}.{s}'].T for s in ['first','second']])
        self.held=torch.tensor([False,True,True,False,False]).reshape(1,1,5,1)
    def cache(self,ids):
        # Full intact pass; store shifted keys, unshifted values and five intact divisors.
        m=self.m;w=m.W;self.ids=ids;self.den=[];self.keys=[];self.values=[];x=m.embed[ids]
        for j,name in enumerate(self.names):
            if j%2==0:
                self.den.append(rms(x));z=x/self.den[-1];inc=0
            k=z@w[name+'.k'].T;delayed=torch.zeros_like(k);delayed[:,1:,:self.half]=k[:,:-1,:self.half];delayed[:,:,self.half:]=k[:,:,self.half:]
            self.keys.append(delayed)
            if j==4:break
            v=z@w[name+'.v'].T;self.values.append(v)
            att=((z@w[name+'.q'].T)@delayed.transpose(1,2)/math.sqrt(self.W)+self.pos[j]).softmax(-1)
            inc=inc+(att@v)@self.out[j]
            if j%2:
                x=x+inc;self.den.append(rms(x));a,b=self.mlp[j//2];x=x+((x/self.den[-1])@a).relu()@b
        self.den=torch.cat(self.den,dim=2);self.ref=m.forward(ids).exp()
    def score(self,r,t,parts,ys=None):
        # parts [site, split, component, width]; t is the current column for that site.
        n,k=parts.shape[:2];i=torch.arange(n);x=torch.cat((parts.sum(2,keepdim=True),parts,parts),2)
        scales=self.den[r,t]
        def norm(x,l):
            den=torch.where(self.held,scales[:,l,None,None,None],rms(x));return (x/den).reshape(n,k*5,self.W)
        def attend(z,j):
            u=z@self.mat[j];q=u[:,:,:self.W];key=u[:,:,self.W:self.W+self.half]
            past=self.keys[j].index_select(0,r);past[i,t,self.half:]=0
            scores=q@past.transpose(1,2)
            scores[i,:,t]+=(q[:,:,self.half:]*key).sum(-1)
            scores=scores/math.sqrt(self.W)+self.pos[j][t,None,:]
            if j==4:return scores
            a=scores.softmax(-1);v=self.values[j].index_select(0,r);v[i,t]=0
            return (a@v+a[i,:,t,None]*u[:,:,-self.W:])@self.out[j]
        for l,(a,b) in enumerate(self.mlp):
            z=norm(x,2*l);x=x+(attend(z,2*l)+attend(z,2*l+1)).view_as(x)
            z=norm(x,2*l+1);x=x+((z@a).relu()@b).view_as(x)
        z=norm(x,4);logits=z@self.m.unembed.T+self.m.W['bias'][0];ptr=attend(z,4)
        joint=torch.cat([logits,ptr],-1).softmax(-1)
        probs=joint[:,:,:self.V].scatter_add_(2,self.ids[r,None].expand_as(ptr),joint[:,:,self.V:]).view(n,k,5,self.V)
        e=absmax(probs[:,:,0]-self.ref[r,t,None]);assert e<1e-9
        if ys is None:return probs
        return probs[:,:,1:].gather(-1,ys[:,None,None,:].expand(-1,k,4,-1)),e

# Separate slow gates using the stock attention routine and full prefixes, no cache reuse.
def slow(m,ids,last=None,held=None):
    x=m.embed[ids];w=m.W;den=[]
    if last is not None:x[:,-1]=last
    def norm(z):
        d=rms(z) if held is None else held[len(den)];den.append(d);return z/d
    for l in range(2):
        z=norm(x);add=0
        for h in range(2):
            key=f'layers.{l}.heads.{h}'
            add=add+(m._scores(z,key,h).softmax(-1)@(z@w[key+'.v'].T))@w[key+'.o'].T
        x=x+add;x=x+(norm(x)@w[f'layers.{l}.first'].T).relu()@w[f'layers.{l}.second'].T
    z=norm(x);v=z@m.unembed.T+w['bias'][:ids.shape[1]];q=m._scores(z,'pointer',2);p=torch.cat([v,q],-1).softmax(-1)[:,-1]
    return p[:,:v.shape[-1]].scatter_add(1,ids,p[:,v.shape[-1]:])[0],den
class LastOnly:
    def __init__(self,m,x):self.table=m.embed;self.x=x
    def __getitem__(self,ids):
        z=self.table[ids];z[:,-1]=self.x;return z

def gate(m,sc,p,seq):
    sc.cache(seq[:64]);r,t=(p.who[sc.ids]>=0).nonzero(as_tuple=True)
    idx=t.argsort()[torch.linspace(0,len(r)-1,10).long()];r,t=r[idx],t[idx]
    xx=p.x[p.who[sc.ids[r,t]]][:,[0,1,K+1]];y=sc.score(r,t,xx);errs=torch.zeros(5,dtype=D)
    def update(j,d):errs[j]=max(float(errs[j]),absmax(d))
    for i in range(len(r)):
        ids=seq[r[i]:r[i]+1,:t[i]+1];ref,den=slow(m,ids);update(0,ref-y[i,:,0]);update(1,torch.cat(den,-1)[0]-sc.den[r[i],:t[i]+1])
        for j in range(3):
            for h in range(2):
                last=xx[i,j,h];ph,_=slow(m,ids,last,den);pn,_=slow(m,ids,last)
                patch=copy.copy(m);patch.embed=LastOnly(m,last);stock=patch.forward(ids)[0,-1].exp()
                update(2,ph-y[i,j,1+h]);update(3,pn-y[i,j,3+h]);update(4,stock-y[i,j,3+h])
    print('GATE slow prefix replays t',t.tolist(),'real A E x P L max errors intact/divisor/H/N/stock_native',*[f'{x:.3g}' for x in errs]);assert errs.max()<1e-9

class Sites:
    def __init__(self,p,seq,select=False):
        self.r,self.t=(p.who[seq]>=0).nonzero(as_tuple=True);self.c=p.who[seq[self.r,self.t]]
        self.idx=[(self.c==i).nonzero().flatten() for i in range(len(p.cues))]
        assert all(len(js)>0 for js in self.idx)
        self.n=len(self.c);self.ns=0;self.smap=torch.full((self.n,),-1,dtype=torch.long)
        if select:
            g=gen(18201);idx=torch.cat([v[torch.randperm(len(v),generator=g)[:CAP]] for v in self.idx]).sort().values
            self.sub=idx;self.ns=len(idx);self.smap[idx]=torch.arange(len(idx));self.subidx=[(self.c[idx]==i).nonzero().flatten() for i in range(len(p.cues))]
            table('sites.tsv',['seed','position','cue'],([SEED+int(self.r[j]),int(self.t[j]),p.cues[int(self.c[j])]] for j in idx))
            print('Fresh distinct cue sites',self.n,'matched',self.ns,'uniform cap',CAP,'seed 18201','available/cue',min(map(len,self.idx)),max(map(len,self.idx)),'matched/cue',min(map(len,self.subidx)),max(map(len,self.subidx)))
        self.raw=torch.empty((self.n,4,p.y.shape[1]),dtype=D);self.base=torch.empty((self.n,p.y.shape[1]),dtype=D)
        if select:self.rot=torch.empty((self.ns,PANELS,4,p.y.shape[1]),dtype=D)
    def measure(self,p,seq,sc,label):
        start=time.monotonic();ne=0;mx=0.;match=0.;last=0
        for off in range(0,N,64):
            sc.cache(seq[off:off+64]);ix=((self.r>=off)&(self.r<off+64)).nonzero().flatten()
            for j in ix.split(96):
                rr,tt,cc=self.r[j]-off,self.t[j],self.c[j]
                out,e=sc.score(rr,tt,p.real[cc,None],p.y[cc]);mx=max(mx,e);self.raw[j]=out[:,0];self.base[j]=sc.ref[rr,tt].gather(1,p.y[cc])
            if self.ns:
                chosen=ix[self.smap[ix]>=0]
                for j in chosen.split(2):
                    if not len(j):continue
                    rr,tt,cc=self.r[j]-off,self.t[j],self.c[j]
                    y,e=sc.score(rr,tt,p.x[cc],p.y[cc]);mx=max(mx,e);match=max(match,absmax(y[:,0]-self.raw[j]));self.rot[self.smap[j]]=y;ne+=len(j)
            last+=len(ix)
            if (off+64==N) or (self.ns and (off==0 or (off+64)%256==0)):
                print('Progress',label,off+64,'pages',last,'all sites',ne,'rotated sites',f'{time.monotonic()-start:.1f}s',flush=True)
        assert ne==self.ns and last==self.n and mx<1e-9 and match<1e-9
        print('GATE',label,'intact vs stock full, all output symbols: actual sites',self.n,'plus matched sites x panels',self.ns*PANELS,'max abs error',f'{mx:.3g}','real cuts in batch vs solo',f'{match:.3g}')
        def per_pair(v):return torch.stack([v[self.idx[c],...,k].mean(0) for c,k in zip(p.owner.tolist(),p.slot.tolist())])
        self.intact=per_pair(self.base);self.full=per_pair(self.raw)
        assert torch.isfinite(self.full).all() and (self.full>0).all()
        if not self.ns:
            e=max(absmax(self.full-p.archive(COLS)),absmax(self.intact-p.archive(['full_intact'])[:,0]));assert e<1e-9
            assert [len(self.idx[c]) for c in p.owner]==[int(r['sites']) for r in p.trace]
            print('GATE D113 full archive 48 originals plus 歲月, intact and H/N max abs probability error',f'{e:.3g}')
            print('D113 archive real, clear H->N F R:', 'bare',flip_counts(p.b[:-1,0]).tolist(),'full',flip_counts(self.full[:-1]).tolist());return
        assert torch.isfinite(self.rot).all() and (self.rot>0).all() and (self.rot<1).all()
        self.subbase=torch.stack([self.base[self.sub[self.subidx[c]],k].mean() for c,k in zip(p.owner.tolist(),p.slot.tolist())])
        self.subprobs=torch.stack([self.rot[self.subidx[c],:,:,k].mean(0) for c,k in zip(p.owner.tolist(),p.slot.tolist())])
        # All recombinations have now passed; comparisons use the paired site arrays only.
        print('Intact probability, mean over original pairs: bare',f'{p.b0[:-1].mean():.5%}','full matched',f'{self.subbase[:-1].mean():.5%}','full pool',f'{self.intact[:-1].mean():.5%}')
    def save(self,p):
        def rows():
            for j,(q,c) in enumerate(zip(p.pairs,p.owner.tolist())):
                idx=self.idx[c];sel=self.sub[self.subidx[c]]
                yield [q,len(idx),len(self.r[idx].unique()),len(sel),len(self.r[sel].unique()),float(p.b0[j]),float(self.intact[j]),float(self.subbase[j]),*self.full[j].tolist()]
        table('pool.tsv',['pair','all','all_pages','selected','selected_pages','bare_intact','full_pool_intact','full_selected_intact',*COLS],rows())
        def endpoints():
            for j,q in enumerate(p.pairs):
                both=torch.cat((p.b[j],self.subprobs[j]),1).tolist()
                for fam,s in FAMILIES.items():
                    for k,v in enumerate(both[s]):yield [q,fam,k,*v]
        table('splits.tsv.gz',['pair','family','panel',*['bare_'+s for s in COLS],*['full_'+s for s in COLS]],endpoints())
    def resample(self,p):
        # Same poem multiplicities for all sides, cues, targets and artificial panels.
        weights=torch.zeros(BOOT,N,dtype=D).scatter_add_(1,torch.randint(N,(BOOT,N),generator=gen(18204)),torch.ones(BOOT,N,dtype=D))
        counts=torch.zeros(BOOT,PANELS,2,dtype=torch.long);nmin=N
        for j,(c,k) in enumerate(zip(p.owner[:-1].tolist(),p.slot[:-1].tolist())):
            js=self.subidx[c];wt=weights[:,self.r[self.sub[js]]];total=wt.sum(1,keepdim=True);nmin=min(nmin,int(total.min()));assert nmin>0
            means=((wt/total)@self.rot[js,:,:,k].reshape(len(js),-1)).view(BOOT,PANELS,1,4)
            counts+=flip_counts(means)
        print('Paired poem bootstrap',BOOT,'seed 18204, min cue exposure',nmin,'fixed sites/draws')
        table('resamples.tsv',['replicate','family','panel','F','R'],([i,f,k,*row] for i,res in enumerate(counts.tolist()) for f,s in FAMILIES.items() for k,row in enumerate(res[s])))

@torch.inference_mode()
def run():
    print('D182 | EIM-1 | length and sum preserving splits | D113 frozen | run analyze.py then summarize.py')
    pin('start');print('analyze.py',sha('analyze.py'),'model code',sha(Path(ROOT)/'daughter.py'),'config',sha(Path(WDIR)/'config.json'))
    m=load(threads=1);assert torch.get_num_threads()==1 and m.embed.dtype==D and m.embed.device.type=='cpu'
    print('CPU threads',torch.get_num_threads(),'dtype',m.embed.dtype,'torch',torch.__version__)
    p=Panel(m);p.rotations(m);p.bare(m);sc=Scorer(m)
    old=torch.tensor([m.encode(json.loads(line)['text'])[:T] for line in (OLD/'holdout.jsonl').read_text().splitlines()])
    assert old.shape==(N,T)
    Sites(p,old).measure(p,old,sc,'archive')
    fresh=sample(m);gate(m,sc,p,fresh)
    sites=Sites(p,fresh,select=True);sites.measure(p,fresh,sc,'fresh');sites.save(p);sites.resample(p)
    Path('poem.txt').write_text(m.generate('~',80,temperature=.85,seed=20261227),encoding='utf8');print('Ritual poem seed 20261227',sha('poem.txt'))
    pin('end');print('MEASUREMENT GATES PASS, weights and preregistration unchanged.')

if __name__=='__main__':
    with open('measurement.log','w',encoding='utf8',buffering=1) as f,contextlib.redirect_stdout(f):
        try:run()
        except Exception:traceback.print_exc(file=f);raise
