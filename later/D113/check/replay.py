"""Independent D113-v: full-page counterfactuals and exact seeded stock replay.
Use campaign dpy; no imports from the study. Emit computed statistics for audit.py.
"""
import sys
sys.dont_write_bytecode=True
import csv, json, math, hashlib, contextlib, time
from pathlib import Path
from collections import defaultdict
import torch as t
import torch.nn.functional as nn
sys.path.insert(0,str(Path('../../tools').resolve()))
from common import load, WDIR
import daughter
orig=Path('../20261227-burn-D113')
weights=Path(WDIR)/'model.safetensors'
path=orig/'holdout.jsonl'
base=1132727001
wpin='7a1e5c2a1074104870392f6f1f6995eb4e647aa276b9835d286857a66c36ba90'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
# Each release set specifies the divisors recomputed rather than taken from stock.
release={'H':'','I':'I','B':'B','C':'C','D':'D','M':'BCD','F':'F','IF':'IF','MI':'IBCD','MF':'BCDF','N':'IBCDF'}
cols=list(release)+['H_vocab','N_vocab']

def denom(x):return ((x*x).sum(-1,True)/x.size(-1)+1.e-6).sqrt()
def gap(pr):return t.logit(pr[...,0])-t.logit(pr[...,1])
def turns(g,d):return (g.prod(-1)<0)&(g.abs().amin(-1)>=max(d,1.00000001e-10))

class Eval:
    # This implementation doesn't sample incrementally or gather K/V by cue.
    # Each counterfactual row on a page is its own universe. Only the diagonal
    # key and value may see a changed input. All columns strictly left of it
    # see the stock normalized history, including the shifted half of self.
    def __init__(self,m,ids):
        self.m=m; self.ids=ids; self.w=m.W; self.T=ids.size(1); self.W=m.c['width']; self.h=self.W//2
        keep=daughter.rms_norm
        self.d=[];h=[]
        def collect(x):
            self.d.append(denom(x));z=keep(x);h.append(z);return z
        try:
            daughter.rms_norm=collect
            self.stock=m.forward(ids)
        finally: daughter.rms_norm=keep
        assert len(self.d)==5
        self.k={};self.v={};self.pos={}
        for idx in (0,1,2):
            self.pos[idx]=self.w['position.'+str(idx)][:self.T,:self.T].masked_fill(t.ones(self.T,self.T,dtype=t.bool).triu(1),-t.inf)
        for block in range(3):
            z=h[block*2]
            for head in (range(2) if block!=2 else [2]):
                name=self.name(block,head)
                key=nn.linear(z,self.w[name+'.k'])
                key[:,:,:self.h]=nn.pad(key[:,:-1,:self.h],(0,0,1,0))
                self.k[name]=key
                if block!=2:self.v[name]=nn.linear(z,self.w[name+'.v'])
    def name(self,b,j):return 'pointer' if b==2 else f'layers.{b}.heads.{j}'
    def att(self,z,b,j):
        n=self.name(b,j);w=self.w;K=self.k[n]
        query=nn.linear(z,w[n+'.q']); score=t.bmm(query,K.mT)
        change=nn.linear(z,w[n+'.k'][self.h:])-K[...,self.h:]
        score.diagonal(dim1=-2,dim2=-1).add_((query[...,self.h:]*change).sum(-1))
        score=score/math.sqrt(self.W)+self.pos[j]
        if b==2:return score
        a=score.softmax(-1); V=self.v[n]; dz=nn.linear(z,w[n+'.v'])-V
        mix=t.bmm(a,V)+a.diagonal(dim1=-2,dim2=-1).unsqueeze(-1)*dz
        return nn.linear(mix,w[n+'.o'])
    def interventions(self,part,keys):
        # Branch after each held/native change. No state shared across interventions
        # once earlier decisions differ. The vocabulary and pointer are normalized
        # separately, then weighted by the difference in their log partitions.
        def step(x,i,arms):
            for flag in (True,False):
                todo=[a for a in arms if ('IBCDF'[i] in release[a])==flag]
                if not todo:continue
                z=x/(denom(x) if flag else self.d[i]); b=i//2
                if i==4:
                    assert len(todo)==1
                    voc=nn.linear(z,self.m.unembed)+self.w['bias'][:self.T]
                    cop=self.att(z,b,2)
                    g=t.sigmoid(cop.logsumexp(-1,True)-voc.logsumexp(-1,True))
                    plain=voc.softmax(-1)
                    prob=(plain*(1-g)).scatter_add_(2,self.ids[:,None].expand_as(cop),cop.softmax(-1)*g)
                    yield todo[0],prob,plain
                    continue
                if i in (0,2):dx=self.att(z,b,0)+self.att(z,b,1)
                else:
                    n=f'layers.{b}.'
                    dx=nn.linear(nn.relu(nn.linear(z,self.w[n+'first'])),self.w[n+'second'])
                yield from step(x+dx,i+1,todo)
        yield from step(part,0,keys)
    def check(self,parts):
        # Literal prefix forward (stock, not independent algebra). Intercept only
        # embedding and normalization to test the simultaneous-diagonal trick.
        model=self.m; old=model.embed; nr=daughter.rms_norm; worst=0.; cases=0
        trials=[(0,0),(1,7),(4,41),(7,79)]
        class Patched:
            def __getitem__(_,ids):
                x=old[ids];x[:,-1]=edit;return x
        try:
            for tensor in (old[self.ids],*parts):
                for key,p,_ in self.interventions(tensor,list(release)):
                    for r,c in trials:
                        edit=tensor[r,c];model.embed=Patched();it=iter(range(5))
                        def fix(x):
                            i=next(it);v=nr(x)
                            if 'IBCDF'[i] not in release[key]:v[:,-1]=x[:,-1]/self.d[i][r,c]
                            return v
                        daughter.rms_norm=fix
                        ref=model.forward(self.ids[r:r+1,:c+1]).exp()[0,-1]
                        worst=max(worst,float((ref-p[r,c]).abs().max()));cases+=1
        finally:model.embed=old;daughter.rms_norm=nr
        print('Independent full-page vs stock patched literal prefixes: cases',cases,'maximum abs discrepancy',f'{worst:.4g}')
        assert worst<1e-9

@t.inference_mode()
def run():
    print('D113-v independent forward and seed replay')
    print('Preregistration sha256',sha(Path('PREREG.md')))
    print('Start weights',sha(weights));assert sha(weights)==wpin
    m=load(threads=1);w=m.W;t.set_default_dtype(t.float64)
    assert m.embed.dtype==t.float64 and m.embed.device.type=='cpu' and t.get_num_threads()==1
    alt=nn.linear(w['descriptors'].T,w['input.meaning']); L=w['input.word'].T
    P=t.mm(w['input.meaning'],w['descriptors']).T
    print('Transposed GEMM vs stock max abs on embed',float((alt+L-m.embed).abs().max()))
    assert (alt+L-m.embed).abs().max()<1e-12 and t.equal(P+L,m.embed)
    # The file supplies the universe to score; it is rebuilt from weights
    # and discovery pairs, including exact matching, in the second pass.
    pairs=[z['pair'] for z in csv.DictReader((orig/'frozen.tsv').open(),delimiter='\t')];n=len(pairs)
    ia,ib=t.tensor([m.encode(q) for q in pairs]).T
    def bare(X,D):return (nn.linear(X/D,m.unembed)+w['bias'][0]).softmax(-1)[ia,ib]
    rsum=denom(P+L)
    baredata=t.stack([t.stack([bare(x,rsum if k=='H' else denom(x)) for x in (P,L)],1) for k in 'HN'],1)
    data=dict(bare=baredata,bintact=bare(P+L,rsum),rms=t.hstack([denom(P),denom(L),rsum])[ia],pairs=pairs,cols=cols)
    print('Bare 歲月 independently H then N (P,L)',*[f'{v:.3%}' for v in baredata[pairs.index('歲月')].flatten()])
    pages=[json.loads(s) for s in path.open()];sz=len(pages);assert sz==2048
    for j,item in enumerate(pages):
        assert item['seed']==base+j and len(item['text'])==81 and item['text'][0]=='~' and set(item['text'])<=set(m.vocab)-{'＊'}
    print('Holdout bytes sha256',sha(path),'poems',sz, 'seeds',base,base+sz-1)
    for j in (0,1,2,1024,2047):assert m.generate('~',n=80,temperature=.85,seed=base+j)==pages[j]['text']
    assert m.generate('~',n=80,temperature=.85,seed=20261227)==(orig/'poem.txt').read_text()
    print('Stock generate first 3/3 plus 1024 and 2047 OK; poem.txt seed 20261227 reproduced')
    chunks=t.tensor([m.encode(u['text']) for u in pages]).split(32)
    tally=t.zeros((sz,n),dtype=t.long); bypage=t.zeros((sz,n,2,2)); grand=t.zeros((n,len(cols),2)); full=t.zeros(n)
    meanD=t.zeros(n,5); site=t.zeros(n,2); flips=t.zeros(n,3);total=0; nm=0;start=time.monotonic(); off=0
    for seq in chunks:
        ids=seq[:,:-1];ev=Eval(m,ids);parts=[P[ids],L[ids]]
        if off==0:ev.check(parts)
        # Conditional replay of every draw from stock full-page probabilities.
        lp=ev.stock.clone();lp[...,1]=-t.inf; pi=(lp/.85).softmax(-1)
        for h,line in enumerate(pi):
            rng=t.Generator().manual_seed(base+off+h)
            draws=t.cat([t.multinomial(prob,1,generator=rng) for prob in line])
            nm+=int((draws!=seq[h,1:]).sum())
        # Equality grid: full Cartesian cue comparison, including repeated cue rows.
        r,c,j=t.where(ids.unsqueeze(-1)==ia)
        acct=r+off; y=ib[j]
        hits=t.zeros_like(ids,dtype=t.bool);hits[r,c]=True;total+=int(hits.sum())
        tally.index_put_((acct,j),t.ones_like(j),accumulate=True)
        full.index_add_(0,j,ev.stock[r,c,y].exp())
        meanD.index_add_(0,j,t.cat(ev.d,dim=-1)[r,c])
        selected=t.empty(len(j),len(cols),2)
        for k,x in enumerate(parts):
            for name,p,v in ev.interventions(x,list(release)):
                selected[:,cols.index(name),k]=p[r,c,y]
                if name in ('H','N'): selected[:,cols.index(name+'_vocab'),k]=v[r,c,y]
        grand.index_add_(0,j,selected)
        hn=selected[:,[cols.index('H'),cols.index('N')]]
        bypage.index_put_((acct,j),hn,accumulate=True)
        g=gap(hn);site.index_add_(0,j,g)
        flips.index_add_(0,j,t.stack([turns(g,d) for d in (0,.1,.25)],1).double())
        off+=len(seq)
        if off%512==0:print('Replay progress',off,'elapsed seconds',round(time.monotonic()-start,2),flush=True)
    print('Stock conditional replay',sz*80,'draws; mismatches',nm,'distinct cue positions',total,'incl repeated rows',int(tally[:,:48].sum()))
    assert nm==0 and off==sz
    counts=tally.sum(0); assert counts.min()>0
    data.update(counts=counts,poems=(tally>0).sum(0),where=t.nonzero(tally),visits=tally[tally>0],sums=bypage[tally>0],full=grand/counts[:,None,None],fintact=full/counts,meanD=meanD/counts[:,None],site=site/counts[:,None],flips=flips/counts[:,None])
    print('Own full aggregates, arms',len(cols),'incl no-copy; rows',n,'nonempty seed-pairs',len(data['sums']))
    for pair in ['聽見','歲月','長長']:
        i=pairs.index(pair);print(pair,int(counts[i]),'sites',*[f'{q}={float(a):.3%},{float(b):.3%}' for q,(a,b) in zip(cols,data['full'][i])])
    print('End weights',sha(weights));assert sha(weights)==wpin
    t.save(data,'independent.pt') # aggregates only, no model tensors
    print('Independent aggregate archive sha256',sha(Path('independent.pt')))
if __name__=='__main__':
    with open('replay.log','w',buffering=1) as f,contextlib.redirect_stdout(f):run()
