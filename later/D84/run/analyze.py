"""D84: run with dpy analyze.py from the directory containing PREREG.md.
All intervention sites are at the last position. No model tensor is changed.
"""
import sys
sys.dont_write_bytecode = True
from pathlib import Path
import hashlib, json, gzip, math, time, collections, random, functools
RUN=Path(__file__).resolve().parent
assert Path.cwd() == RUN
sys.path.insert(0,str(RUN.parents[1]))
from tools.common import load, WDIR, poem
from daughter import rms_norm as norm
import torch
from types import SimpleNamespace as NS
print=functools.partial(print,flush=True)
torch.set_grad_enabled(False)
D=torch.float64
T0=time.monotonic()
TEMP=.85
FIRST=84026001
N=2048
ANCHOR=RUN.parent/'20261224-wave6-D47'/'poems-fresh-on.jsonl.gz'
WEIGHTS=Path(WDIR)/'model.safetensors'
SHA='7a1e5c2a1074104870392f6f1f6995eb4e647aa276b9835d286857a66c36ba90'
IMAGES='月花春青日白風天輕晚夜枝雨落冬梨秋葉水雪光紅流朵吹雲空星霜舟冷山飛寒夏塵依荷桃香淚蝶漢潮樹煙草木橋江滴'
NONWORD='~＊。，？！\n '
PEOPLE='我你妳君'
HEADS=['L0H0','L0H1','L1H0','L1H1']
UNIT=['L%dn%d'%divmod(j,128) for j in range(256)]
PLAYERS=['input','L0H0','L0H1','MLP0','L1H0','L1H1','MLP1']
NAM=['image','person','image-no-names','other-things','image-if-nonperson','image-unconditional','Pword','off-image','off-person','raw-copy-share']

def sha(f): return hashlib.sha256(Path(f).read_bytes()).hexdigest()
def gate(name,ok):
    print('GATE',name, 'PASS' if ok else 'FAILED')
    if not ok: raise AssertionError(name)

def progress(*s):print('progress',*s, 'elapsed %.1fs'%(time.monotonic()-T0),file=sys.stderr)
def fg(seed):return torch.Generator().manual_seed(seed)
def idx(s):return [m.id[k] for k in s]
def member(s):return torch.tensor([k in s for k in m.vocab])
def chars(ind): return ''.join(k for k,t in zip(m.vocab,ind) if t)
def take(lst,k):
    for i in range(0,len(lst),k):yield lst[i:i+k]

def init():
    global m,W,H,M,PTR,img,person,word,notname,things,sets,DEN
    m=load(threads=1); W=m.W
    gate('CPU threads=1 float64 2 layers 2 heads 128 wide 384 vocab',torch.get_num_threads()==1 and m.embed.device.type=='cpu' and m.embed.dtype==D and m.embed.size()==(384,128) and m.c['heads']==m.c['layers']==2)
    DEN=128**.5
    def bank(name,hi,att=True):
        return NS(q=W[name+'.q'].T,k=W[name+'.k'].T,p=W['position.%d'%hi],v=W[name+'.v'].T if att else None,o=W[name+'.o'].T if att else None)
    H=[bank('layers.%d.heads.%d'%(l,j),j) for l in range(2) for j in range(2)]
    PTR=bank('pointer',2,False)
    M=[(W[f'layers.{l}.first'].T,W[f'layers.{l}.second'].T) for l in range(2)]
    img,person,word=member(IMAGES),member(PEOPLE),~member(NONWORD)
    notname=img&~member('月花梨枝')
    tags=lambda rr: (W['descriptors'][rr]>.3).any(dim=0)
    things=tags([30,31,46,89,91])&~img
    sets=torch.stack([word,img,person,notname,things],dim=1).to(D)
    derived=tags([32,33,34,35,36,37,38,92])|member('月花雪風雨雲星霜春秋冬山水夜晚梨桃荷蝶')
    gate(f'D47 51 images {chars(img)}',int(img.sum())==51 and torch.equal(derived,img) and chars(img)==IMAGES and int(word.sum())==376)
    print('persons',PEOPLE,'other things',int(things.sum()),chars(things),'non-word exclusions',repr(NONWORD),'no names removes 月花梨枝')
    gate('shared sign descriptor ~ 。 newline',W['descriptors'][:,idx('~。\n')].diff(dim=1).abs().max()==0)
    print('D84', 'torch',torch.__version__,'python',sys.version.split()[0],'daughter.py',sha(Path(WDIR).parents[1]/'daughter.py'))

# Incremental batched generator following daughter.py: split-key K/V cache, one RNG per poem.
def generate(seeds):
    B=len(seeds); gens=[fg(s) for s in seeds]
    out=torch.full((B,81),m.id['~'],dtype=torch.long)
    keys=torch.zeros(5,B,80,128,dtype=D); vals=torch.empty(4,B,80,128,dtype=D)
    def score(j,x,h):
        k=x@h.k
        keys[j,:,t,64:]=k[:,64:]
        if t<79: keys[j,:,t+1,:64]=k[:,:64]
        return torch.bmm(keys[j,:,:t+1],(x@h.q).unsqueeze(2)).squeeze(2)/DEN+h.p[t,:t+1]
    for t in range(80):
        x=m.embed[out[:,t]]
        for l,(u,v) in enumerate(M):
            r=norm(x); add=0
            for j in [2*l,2*l+1]:
                h=H[j];vals[j,:,t]=r@h.v
                a=score(j,r,h).softmax(1)
                add=add+torch.bmm(a.unsqueeze(1),vals[j,:,:t+1]).squeeze(1)@h.o
            x=x+add; x=x+(norm(x)@u).relu()@v
        x=norm(x); z=x@m.unembed.T+W['bias'][t]
        q=torch.cat([z,score(4,x,PTR)],1).softmax(1)
        p=q[:,:384].scatter_add(1,out[:,:t+1],q[:,384:]).log()
        p[:,1]=-torch.inf;p=(p/TEMP).softmax(1)
        for b,g in enumerate(gens):out[b,t+1]=torch.multinomial(p[b],1,generator=g)
    return [m.decode(ids) for ids in out.tolist()]

# One uniformly selected eligible clause start per poem and condition, in D47's draw order.
def draws(texts,seed):
    cand=[[],[]]; g=fg(seed)
    for i,text in enumerate(texts):
        assert len(text)==81 and text[0]=='~' and '＊' not in text
        already=False; in_clause=False
        for j,c in enumerate(text):
            if c=='~':already=False;in_clause=False
            elif c in '。，？！\n':in_clause=False
            elif c!=' ' and not in_clause:
                if already and text[j-1]=='。':cand[0].append((i,j))
                if not already and text[max(0,j-2):j]=='。~':cand[1].append((i,j))
                in_clause=True;already=True
    def sample(pairs,k):
        val=torch.rand(len(pairs),generator=g,dtype=D).tolist()
        keep={}
        for (i,j),r in zip(pairs,val):
            if i not in keep or r<keep[i][0]:keep[i]=(r,j)
        return [(i,texts[i][:j-k],(j-1)//10) for i,(_,j) in keep.items()]
    return sample(cand[0],0),sample(cand[1],1)

def placeweights(a,b):
    buckets=lambda t:torch.tensor([row[2] for row in t])
    n=torch.bincount(buckets(a),minlength=8); nb=torch.bincount(buckets(b),minlength=8)
    print('place buckets inside',n.tolist(),'between',nb.tolist())
    assert n.min()>0
    return (nb.double()/len(b)/n)[buckets(a)]

# For every query the first 64 coordinates of the key are inherited from the prior token.
# Compute the frozen histories once. Queries of A see history up to but not including the last 。;
# T,C,newline see the entire page through that 。. B=pages, R=parallel interventions per page.
class Pages:
    def __init__(self,texts):
        self.B=len(texts); self.L=max(map(len,texts)); self.length=torch.tensor(list(map(len,texts)))
        self.ids=torch.tensor([m.encode(s)+[0]*(self.L-len(s)) for s in texts])
        assert self.length.min()>=2 and self.ids.ne(1).all()
        self.k=[];self.v=[];self.pre=[]
        def hist(h,r):
            k=r@h.k
            self.pre.append(k[:,:,:64]); self.k.append(torch.cat((torch.nn.functional.pad(k[:,:-1,:64],(0,0,1,0)),k[:,:,64:]),dim=2))
        x=m.embed[self.ids]
        for l,(u,v) in enumerate(M):
            r=norm(x);add=0
            for j in (2*l,2*l+1):
                h=H[j];hist(h,r); self.v.append(r@h.v)
                a=((r@h.q)@self.k[j].transpose(1,2)/DEN+h.p[:self.L,:self.L]).masked_fill(torch.triu(torch.ones(self.L,self.L,dtype=torch.bool),1),-torch.inf).softmax(-1)
                add=add+(a@self.v[j])@h.o
            x=x+add; x=x+(norm(x)@u).relu()@v
        hist(PTR,norm(x))
        self.add=Site(self,self.length);self.asis=Site(self,self.length-1)

class Site:
    def __init__(self,p,t):
        self.p=NS(v=p.v,ids=p.ids,B=p.B);self.t=t;self.b=torch.arange(p.B);self.keys=[k.transpose(1,2) for k in p.k]
        self.pre=[k[self.b,t-1][:,None] for k in p.pre]
        self.bias=W['bias'][t][:,None]
        self.pos=[];self.selfpos=[]
        for h in H+[PTR]:
            self.pos.append(h.p[t,:p.L].masked_fill(torch.arange(p.L)>=t[:,None],-torch.inf)[:,None])
            self.selfpos.append(h.p[t,t][:,None,None])
    def scores(self,j,r,withself):
        h=PTR if j==4 else H[j]
        q=r@h.q; old=q@self.keys[j]/DEN+self.pos[j]
        if not withself:return old
        new=((q[:,:,:64]*self.pre[j]).sum(2,True)+(q[:,:,64:]*(r@h.k[:,64:])).sum(2,True))/DEN+self.selfpos[j]
        return torch.cat((old,new),dim=2)
    def head(self,j,r,detail=False):
        h=H[j];a=self.scores(j,r,True).softmax(-1)
        self_v=r@h.v
        y=(a[:,:,:-1]@self.p.v[j]+a[:,:,-1:]*self_v)@h.o
        return (y,a[:,:,-1:],self_v@h.o) if detail else y
    def read(self,x):
        # Unnormalized masses suffice. Current token is a sign: its copy adds no word.
        r=norm(x)
        return self.y(r@m.unembed.T+self.bias,self.scores(4,r,False))
    def mix(self,z,s):
        return z.exp().scatter_add_(2,self.p.ids[:,None,:].expand_as(s),s.exp())
    def y(self,z,s):
        mass=self.mix(z,s).pow_(1/TEMP)
        small=mass@sets[:,:2]
        return small[:,:,1]/small[:,:,0]
    def endpoint(self,token,read_as=None):
        e=m.embed[m.id[read_as or token]].reshape(1,1,128).expand(self.p.B,1,128)
        x=e; writes=[e]; heads=[];acts=[];sa=[];sv=[]
        for l,(u,v) in enumerate(M):
            r=norm(x)
            for j in (2*l,2*l+1):
                y,a,w=self.head(j,r,True);sa.append(a);sv.append(w);heads.append(y);writes.append(y)
            x=x+(heads[-2]+heads[-1]); act=(norm(x)@u).relu();acts.append(act)
            writes.append(act@v);x=x+writes[-1]
        r=norm(x); z=r@m.unembed.T+self.bias; s=self.scores(4,r,True)
        # check the actual complete distribution (including self copy, even though excluded for Y)
        mass=self.mix(z,s[:,:,:-1]); mass[:,:,m.id[token]]+=s[:,:,-1].exp()
        raw=mass/mass.sum(-1,True)
        mass[:,:,1]=0;hot=mass.pow(1/TEMP); met=hot@sets
        cond=met[:,:,1:]/met[:,:,:1]
        off=(z/TEMP).exp()@sets; off=off[:,:,1:3]/off[:,:,:1]
        i=cond[:,:,:1];pp=cond[:,:,1:2]
        share=s.exp().sum(2,True)/(s.exp().sum(2,True)+z.exp().sum(2,True))
        stats=torch.cat([cond,i/(1-pp),met[:,:,1:2]/hot.sum(-1,True),met[:,:,:1]/hot.sum(-1,True),off,share],2)[:,0]
        return NS(site=self,e=e,x=x,heads=heads,acts=acts,sa=sa,sv=sv,w=writes,z=z,s=s[:,:,:-1],stats=stats,y=i[:,:,0],raw=raw[:,0],prob=hot[:,0]*word/met[:,0,:1],copy=(s.exp()/(s.exp().sum(2,True)+z.exp().sum(2,True)))[:,0])

# Frozen real output replacement with all unpatched downstream computations still live.
def head_patch(src,don,att):
    # scenarios: individual heads, both in L0, both in L1, all, optional weight-only and value-only for each
    labels=HEADS+['heads0','heads1','allHeads']
    choices=[{0},{1},{2},{3},{0,1},{2,3},{0,1,2,3}]
    if att:
        labels+=['weights-'+x for x in HEADS]+['value-'+x for x in HEADS]
        choices+=[{j} for j in range(4)]*2
    R=len(choices)
    x=src.e.expand(-1,R,-1)
    for l,(u,v) in enumerate(M):
        r=norm(x);add=0
        for j in (2*l,2*l+1):
            y=src.heads[j].expand(-1,R,-1).clone() if l==0 else src.site.head(j,r)
            for i,js in enumerate(choices):
                if j not in js:continue
                custom=don.heads[j]
                if i>=11:custom=src.heads[j]+src.sa[j]*(don.sv[j]-src.sv[j])
                elif i>=7:custom=don.heads[j]+don.sa[j]*(src.sv[j]-don.sv[j])
                y[:,i:i+1]=custom
            add=add+y
        x=x+add; x=x+(norm(x)@u).relu()@v
    return labels,src.site.read(x)

def mlp_patch(src,don,selections,chunk=32):
    # All selected neurons clamped to donor at post-ReLU. Unselected L1 neurons see changed L0.
    out=[]
    for block in take(selections,chunk):
        mask=torch.zeros(len(block),256,dtype=torch.bool)
        for i,js in enumerate(block):mask[i,list(js)]=True
        a0=torch.where(mask[None,:,:128],don.acts[0],src.acts[0])
        if bool(mask[:,:128].any()):
            x=src.e+(src.heads[0]+src.heads[1])+a0@M[0][1]
            r=norm(x);x=x+(src.site.head(2,r)+src.site.head(3,r))
            a1=(norm(x)@M[1][0]).relu()
        else:
            x=src.e+(src.heads[0]+src.heads[1])+src.w[3]+(src.heads[2]+src.heads[3]); a1=src.acts[1]
        a1=torch.where(mask[None,:,128:],don.acts[1],a1)
        out.append(src.site.read(x+a1@M[1][1]))
    return torch.cat(out,dim=1)

def both(hi,lo,fun,*args):
    return torch.stack((hi.y-fun(hi,lo,*args),fun(lo,hi,*args)-lo.y),dim=2)

def patched(hi,lo,att=True):
    labels,val=head_patch(hi,lo,att)
    pairs=torch.stack((hi.y-val,head_patch(lo,hi,att)[1]-lo.y),dim=2)
    if att:
        # The two paths through a head interact. Split the interaction equally, also for reverse patch.
        q=pairs[:,7:11]; v=pairs[:,11:15]; j=pairs[:,:4]
        split=torch.cat([(q+j-v)/2,(v+j-q)/2],dim=1)
        pairs=torch.cat([pairs[:,:7],split],dim=1)
    labels+=['MLP0','MLP1','bothMLP','all6writes','inputOnly']
    p=both(hi,lo,mlp_patch,[range(128),range(128,256),range(256)])
    def all_writes(src,don):return src.site.read(src.e+(don.x-don.e))
    def just_embedding(src,don):return src.site.read(don.e+(src.x-src.e))
    return labels,torch.cat([pairs,p,both(hi,lo,all_writes),both(hi,lo,just_embedding)],dim=1)

@functools.lru_cache(None)
def coalitions():
    mask=torch.tensor([[(i>>j)&1 for j in range(7)] for i in range(128)],dtype=torch.bool)
    weights=torch.zeros(128,7,dtype=D)
    for i,bits in enumerate(mask):
        n=int(bits.sum())
        for j,on in enumerate(bits):
            if not on:
                w=1/(7*math.comb(6,n));weights[i,j]-=w;weights[i+(1<<j),j]+=w
    return mask,weights

def allocation(hi,lo):
    assert hi.site is lo.site
    s=hi.site
    mask,sw=coalitions();first=[];last=[]
    for bits in take(mask,32):
        def choose(j):return torch.where(bits[None,:,j,None],hi.e,lo.e)
        # First reader: all earlier NEW writes are propagated, no earlier raw embedding is propagated.
        z=0
        for l,(u,v) in enumerate(M):
            a=s.head(2*l,norm(choose(1+3*l)+z));b=s.head(2*l+1,norm(choose(2+3*l)+z))
            z=z+(a+b); z=z+(norm(choose(3+3*l)+z)@u).relu()@v
        first.append(s.read(z+choose(0)))
        # Last writer: no re-computing these writes; all seven chosen from natural states.
        x=sum(torch.where(bits[None,:,j,None],h,c) for j,(h,c) in enumerate(zip(hi.w,lo.w)))
        last.append(s.read(x))
    f=torch.cat(first,dim=1);l=torch.cat(last,dim=1)
    a=f@sw;b=l@sw
    dp=hi.y-lo.y
    # Freeze only the vector of old pointer scores (including each score's position term) or vocabulary logits.
    v=(s.y(hi.z,lo.s)-lo.y+hi.y-s.y(lo.z,hi.s))/2
    err=max((x-y).abs().max().item() for x,y in [(f[:,0:1],lo.y),(f[:,-1:],hi.y),(l[:,0:1],lo.y),(l[:,-1:],hi.y),(a.sum(1,True),dp),(b.sum(1,True),dp)])
    return torch.cat([a,b,v,dp-v],1),err

# Data and instrumentation gates.
def stock_checks(sample):
    e1=e2=e3=e4=0.
    for text in sample:
        p=Pages([text]);a=p.asis.endpoint('。');c=p.add.endpoint('。');t=p.add.endpoint('~');d=p.add.endpoint('~','。')
        for site,suffix in [(a,''),(c,'。'),(t,'~')]:
            ids=torch.tensor([m.encode(text+suffix)]);cache={}
            raw=m.forward(ids,cache)[0,-1].exp();cop=cache['copy'][0,-1]
            ours=torch.cat([site.copy[0,:len(cop)-1],site.copy[0,-1:]])
            e1=max(e1,float((raw-site.raw[0]).abs().max()),float((cop-ours).abs().max()))
            e2=max(e2,float((site.y-(raw[img]**(1/TEMP)).sum()/(raw[word]**(1/TEMP)).sum()).abs().max()))
            for j in range(2):e3=max(e3,float((cache[f'layers.{j}.mlp'][0,-1]-site.acts[j][0,0]).abs().max()))
        e4=max(e4,float((d.y-c.y).abs().max()),float(patched(t,t)[1].abs().max()),float((t.y-mlp_patch(t,t,[[1],[1,129],[]])).abs().max()))
    print('stock samples',len(sample),'max error raw + copy %.3g Y %.3g MLP %.3g no-change and id-equivalence %.3g'%(e1,e2,e3,e4))
    gate('stock vs cached T C A, patch identities',len(sample)>=16 and max(e1,e2,e3,e4)<1e-9)

def anchor(a,b):
    gate(f'D47 sites {len(a)} inside {len(b)} between',len(a)==9592 and len(b)==8914)
    ws=placeweights(a,b); rec=[]
    for rows in take(sorted(enumerate(a),key=lambda x:len(x[1][1])),96):
        p=Pages([r[1] for _,r in rows]);met=torch.stack([o.stats[:,:2] for o in [p.asis.endpoint('。'),p.add.endpoint('~'),p.add.endpoint('。')]],dim=1)
        rec.append((ws[[i for i,_ in rows]][:,None,None]*met).sum(0))
    q=100*sum(rec); vals=['%.1f%%'%v for v in q[:,0]]
    print('D47 place-standardized anchor A T C image',' '.join(vals),'person',' '.join('%.1f%%'%v for v in q[:,1]))
    gate('anchor E2/E5',vals==['8.5%','19.0%','8.0%'])

def process(rows,mode,groups=None):
    # Rows always returned in requested order. Discovery selects units on unweighted rows.
    buf=collections.defaultdict(list);total=0; err=0;order=[]
    for block in take(sorted(enumerate(rows),key=lambda x:len(x[1][1])),48):
        order.extend(i for i,_ in block)
        p=Pages([r[1] for _,r in block]); T=p.add.endpoint('~'); C=p.add.endpoint('。')
        buf['T'].append(T.stats);buf['C'].append(C.stats)
        if mode!='natural':
            buf['units'].append(both(T,C,mlp_patch,[[j] for j in range(256)]))
            buf['act'].append(torch.stack([torch.cat(o.acts,2)[:,0] for o in [T,C]],dim=2))
        if mode!='discover':
            labs,pt=patched(T,C);buf['patch'].append(pt)
            buf['group'].append(both(T,C,mlp_patch,groups))
            buf['self'].append(torch.stack([torch.cat(o.sa,2)[:,0] for o in [T,C]],dim=2))
            buf['prob'].append(torch.stack([T.prob,C.prob],dim=2))
            a,check=allocation(T,C);buf['alloc'].append(a);err=max(err,check)
            err=max(err,float((pt[:,7:11]+pt[:,11:15]-pt[:,:4]).abs().max()))
            err=max(err,float((C.y-p.add.endpoint('~','。').y).abs().max()))
            if mode=='primary':
                for key,o in [('A',p.asis.endpoint('。')),('N',p.add.endpoint('\n'))]:
                    buf[key].append(o.stats)
                    buf['patch'+key].append(patched(T,o,False)[1]);buf['group'+key].append(both(T,o,mlp_patch,groups[:19]))
        total+=len(block)
        if total%384==0:progress(mode,total,'/',len(rows))
    inv=torch.tensor(order).argsort();out=NS(**{k:torch.cat(sequence,0)[inv] for k,sequence in buf.items()})
    if mode!='discover':
        out.labels=labs;gate(f'{mode} 128 subsets per game: endpoints, allocation sums, head split, sign id equivalence max err {err:.3g}',err<1e-8)
    progress('end',mode,len(rows));return out

def selection(d):
    score=d.units.mean((0,2));rank=score.argsort(descending=True,stable=True).tolist()
    neg=score.argsort(stable=True).tolist()
    hi=rank[:8];lo=neg[:8]
    print('D47 discovery n',len(d.T),'T−C %.4fpp'%(100*(d.T-d.C)[:,0].mean()),'ranking by (loss+rescue)/2')
    for name,ls in [('top8',hi),('bottom8',lo)]:
        print('FREEZE',name,' '.join(UNIT[j] for j in ls),'discovery pp',' '.join('%+.4f'%(score[j]*100) for j in ls))
    rng=random.Random(84084)
    def randoms(ls):
        k=sum(j<128 for j in ls)
        return [rng.sample(range(128),k)+rng.sample(range(128,256),8-k) for _ in range(128)]
    return NS(hi=hi,lo=lo,rank=rank,groups=[hi,lo]+[[x] for x in hi+lo]+[[128+87]]+randoms(hi)+randoms(lo))

class Boot:
    def __init__(self,n,seed):
        gen=fg(seed)
        self.mat=torch.stack([torch.bincount(torch.randint(n,(n,),generator=gen),minlength=n) for _ in range(2000)]).to(D)/n
    def __call__(self,x):
        return torch.cat((x.mean(0,True),self.mat@x),0)

def ci(x):return tuple(float(y) for y in torch.quantile(x[1:],torch.tensor([.025,.975],dtype=D)))
def fmt(x):return '%.3f [%.3f, %.3f]'%(float(x[0]),*ci(x))
def pct(x):return '%.3f%%'%(100*x)
def pp(d):return '%+.3f'%(100*d)
def tier(i):return UNIT[i]
def marks(sel):return ['top8','bottom8']+[tier(j) for j in sel.hi+sel.lo]+['L1n87-foil']
def report_sweep(d,r,sel):
    disc=d.units.mean(0)*100;val=r.units.mean(0)*100
    ds=disc.mean(1);vs=val.mean(1);rank=vs.argsort(descending=True,stable=True).tolist()
    corr=float(torch.corrcoef(torch.stack([ds.argsort(stable=True),vs.argsort(stable=True)]).argsort(1).to(D))[0,1])
    print('Discovery-to-primary ordinal rank Spearman %.5f; top8 overlap %d/8; bottom8 overlap %d/8'%(corr,len(set(sel.hi)&set(rank[:8])),len(set(sel.lo)&set(rank[-8:]))))
    for cut in (0,1):
        v=vs[128*cut:128*(cut+1)]
        print('layer',cut,'largest and smallest primary',' '.join('%s %+.4f'%(tier(j),vs[j]) for j in (next(j for j in rank if j//128==cut),next(j for j in reversed(rank) if j//128==cut))))
    print('CENSUS discovery order; confirmation means in pp. ReLU_ fields are mean post-ReLU and firing fractions; ranks start at 1; neuron ids at 0.')
    header='unit\tdiscovery_rank\tprimary_rank\tdiscovery_loss\tdiscovery_rescue\tdiscovery_score\tloss\trescue\tscore\tReLU_T\tReLU_C\tfiring_T\tfiring_C'
    rows=[header];v=torch.cat([disc,ds[:,None],val,vs[:,None],r.act.mean(0),(r.act>0).to(D).mean(0)],1)
    for n,j in enumerate(sel.rank):
        rows.append('\t'.join([tier(j),str(n+1),str(rank.index(j)+1)]+['%.6f'%q for q in v[j]]))
    table='\n'.join(rows)+'\n';(RUN/'neurons.tsv').write_text(table);print(table,end='')

def pagefile(rows,r,suffix):
    cols=['seed','prefix_length','position_bin','prefix_json']
    names='TCAN' if suffix=='primary' else 'TC'
    fields=[]
    for label in names:
        cols.extend(label+'_'+s for s in NAM);fields.append(getattr(r,label))
    for label in ('first','last'):cols.extend(label+'_'+s for s in PLAYERS)
    cols.extend(['vocab','pointer']);fields.append(r.alloc)
    for label,arr in [('patch',r.patch),('groups',r.group[:,:2])]:
        for s in (r.labels if label=='patch' else ['top8','bottom8']):
            cols.extend([s+'_loss',s+'_rescue'])
        fields.append(arr.flatten(1))
    x=torch.cat(fields,1);assert len(cols)==x.size(1)+4
    with (RUN/(suffix+'-sites.tsv')).open('w',encoding='utf8') as f:
        print('\t'.join(cols),file=f)
        for (i,text,b),vals in zip(rows,x.tolist()):
            print('\t'.join([str(FIRST+i),str(len(text)),str(b),json.dumps(text,ensure_ascii=False)]+['%.12g'%v for v in vals]),file=f)

def tabpatch(labels,arr,den,boot,desc):
    av=boot(arr.flatten(1)).view(-1,len(labels),2);both=av.mean(2)
    print(desc,'loss_pp rescue_pp score_pp [95% CI] fraction [95% CI]')
    for j,label in enumerate(labels):
        print('  %-16s %s %s %s %s'%(label,pp(av[0,j,0]),pp(av[0,j,1]),fmt(100*both[:,j]),fmt(both[:,j]/den)))
    return both/den[:,None]

def report(r,sel,name):
    primary=name=='primary';n=len(r.T); boot=Boot(n,84098 if primary else 84099)
    t=boot(r.T);c=boot(r.C);gap=t[:,0]-c[:,0]
    print('\n==',name,'one paired page per poem n',n,'==')
    print('T=append ~, C=same position read as 。, A=neither inserted, N=append newline. Point probabilities; 2000 paired bootstrap replicates; 95% percentile intervals.')
    a=boot(r.A) if primary else None;new=boot(r.N) if primary else None
    print('metric       C T  T−C pp [CI]'+('  A N' if primary else ''))
    for j,k in enumerate(NAM):
        print('%-23s %s %s %s'%(k,pct(c[0,j]),pct(t[0,j]),fmt(100*(t[:,j]-c[:,j]))),*( [pct(a[0,j]),pct(new[0,j])] if primary else []))
    print('T/C',fmt(t[:,0]/c[:,0]),'T−C positive pages',pct(((r.T-r.C)[:,0]>0).double().mean()))
    if primary:
        print('T/A',fmt(t[:,0]/a[:,0]),'T−A pp',fmt(100*(t[:,0]-a[:,0])),'C−A pp',fmt(100*(c[:,0]-a[:,0])),'T−N pp',fmt(100*(t[:,0]-new[:,0])))
    print('Pointer-off T−C divided by ordinary T−C',fmt((t[:,7]-c[:,7])/gap))
    print('Image / other-things, ratio T vs C',fmt((t[:,0]/t[:,3])/(c[:,0]/c[:,3])))
    prob=r.prob.mean(0);increase=prob[:,0]-prob[:,1];it=img.nonzero().flatten().tolist()
    print('Individual image signs:',int((increase[img]>0).sum()),'of 51 up, T−C pp (descriptive)')
    print('  '+' '.join('%s:%+.4f'%(m.vocab[j],increase[j]*100) for j in sorted(it,key=lambda j:-float(increase[j]))))
    print('Largest losses',' '.join('%s:%+.4f'%(m.vocab[j],increase[j]*100) for j in increase.argsort()[:10]))
    print('Self-attention T / C',' '.join('%s %s / %s'%(k,pct(v[0]),pct(v[1])) for k,v in zip(HEADS,r.self.mean(0))))
    alloc=boot(r.alloc)
    for start,kind,roles in [(0,'FIRST-reader',PLAYERS),(7,'LAST-writer',PLAYERS),(14,'OUTPUT-score',['vocab','pointer'])]:
        print(kind,'Shapley pp [95% CI] fraction [95% CI]')
        for j,role in enumerate(roles):print('  %-10s %s %s'%(role,fmt(100*alloc[:,start+j]),fmt(alloc[:,start+j]/gap)))
        if start<14:
            for fam,jjs in [('heads',[1,2,4,5]),('mlps',[3,6])]:
                agg=alloc[:,[j+start for j in jjs]].sum(1)
                print('  sum-%-6s %s %s'%(fam,fmt(100*agg),fmt(agg/gap)))
    head=tabpatch(r.labels,r.patch,gap,boot,'T−C activation patches (weights/value rows split each head score, not separate units)')
    groups=tabpatch(marks(sel),r.group[:,:19],gap,boot,'T−C frozen neuron patches')
    print('Observed T, T with C group, C with T group, observed C')
    for lab,ar in list(zip(r.labels,r.patch.transpose(0,1)))[:7]+list(zip(r.labels[-5:],r.patch[:,-5:].transpose(0,1)))+list(zip(marks(sel)[:3],r.group[:,:3].transpose(0,1))):
        print('  %-13s'%lab,pct(t[0,0]),pct(t[0,0]-ar[:,0].mean()),pct(c[0,0]+ar[:,1].mean()),pct(c[0,0]))
    for k in [0,1]:
        actual=float(r.group[:,k].mean()); null=r.group[:,19+k*128:19+(k+1)*128].mean((0,2)); assert len(null)==128
        q05,med,q95=torch.quantile(null,torch.tensor([.05,.5,.95],dtype=D))
        extreme=int((null>=actual if k==0 else null<=actual).sum())
        print('%s mean %s pp vs random 128 matched groups 5/50/95 pct %s %s %s pp; as extreme %d/128; min %s max %s'%(marks(sel)[k],pp(actual),pp(q05),pp(med),pp(q95),extreme,pp(null.min()),pp(null.max())))
        if k==0:better=actual>float(q95)
    if not primary:return
    for key,u in [('A',a),('N',new)]:
        labs=r.labels[:7]+r.labels[-5:];altgap=t[:,0]-u[:,0]
        tabpatch(labs,getattr(r,'patch'+key),altgap,boot,'TRANSFER T−'+key+' heads and groups')
        tabpatch(marks(sel),getattr(r,'group'+key),altgap,boot,'TRANSFER T−'+key+' frozen units')
    bets=[ci(t[:,0]/a[:,0])[0]>=1.8 and ci(gap*100)[0]>=8,
          ci(alloc[:,7]/gap)[0]>=.4,
          all(max(map(abs,ci(head[:,j])))<.50 for j in range(4)),
          ci(groups[:,0])[0]>=.15 and bool((r.group[:,0].mean(0)>0).all()) and better]
    print('\nBETS (primary only)')
    for j,(ok,desc) in enumerate(zip(bets,['T/A >=1.8 and T−C >=8 pp','last-writer residual >=0.40','each signed head within (−0.50,+0.50)','top8 >=0.15, positive loss and rescue, >random p95'])):print(j+1,desc,'MET' if ok else 'MISSED')
    print('PREREGISTERED VERDICT:',('SUPPORTED' if all(bets) else 'PARTIALLY SUPPORTED' if bets[0] else 'REFUTED'),f'{sum(bets)}/4')

def main():
    print('D84 2026-12-25 20261225-burn-D84 | the look at the world switch | daughter-eim1 | D47 E2/E5 | runner-astra')
    print('PREREG.md sha256',sha(RUN/'PREREG.md'),'analyze.py sha256',sha(__file__))
    gate('weights SHA256 before '+sha(WEIGHTS),sha(WEIGHTS)==SHA)
    init()
    gate('D47 fresh-on 10000 poems '+sha(ANCHOR),sha(ANCHOR)=='f2a98b47a67e70d4d0c144b542129c03ebcf1a2219a93033d587642eab060295')
    with gzip.open(ANCHOR,'rt',encoding='utf8') as f:old=[json.loads(x) for x in f]
    assert len(old)==10000
    da,db=draws(old,20261224+50);disc=da[:512]
    stock_checks([z[1] for z in disc[::24]])
    progress('anchor start');anchor(da,db);progress('anchor done')
    d=process(disc,'discover');sel=selection(d)
    print('Fresh seeds',FIRST,'..',FIRST+N-1,'n',N,'prompt ~ 80 tokens temperature',TEMP,'seed per generator; site draw seed 84047; random group seed 84084')
    texts=[]
    for ss in take(list(range(FIRST,FIRST+N)),128):texts+=generate(ss)
    check=[0,6,128,511,1023,N-1]
    exact=sum(texts[k]==poem(m,FIRST+k) for k in check)
    gate(f'batched vs stock generate {exact}/{len(check)} fresh',exact==len(check))
    data=''.join(json.dumps(s,ensure_ascii=False)+'\n' for s in texts).encode('utf8')
    (RUN/'poems-D84.jsonl.gz').write_bytes(gzip.compress(data,mtime=0))
    print('uncompressed fresh corpus sha256',hashlib.sha256(data).hexdigest())
    ia,ib=draws(texts,84047);seen={v for i,v,t in disc};rows=[z for z in ia if z[1] not in seen]
    print('eligible inside',len(ia),'between',len(ib),'removed discovery prefix repeats',len(ia)-len(rows),'analyzed',len(rows),'distinct prefixes',len(set(v for _,v,_ in rows)))
    progress('primary start');r=process(rows,'primary',sel.groups)
    ws=placeweights(rows,ib)
    print('Fresh place-weighted image after discovery exclusion A T C',*[pct(ws@getattr(r,s)[:,0]) for s in 'ATC'])
    gate('duplicates of selected neurons equal the census',float((r.units[:,sel.hi+sel.lo+[215]]-r.group[:,2:19]).abs().max())<1e-8)
    pagefile(rows,r,'primary');report(r,sel,'primary');report_sweep(d,r,sel)
    print('\nNATURAL: 。~ transitions in fresh poems, compared with the last ~ only read as 。; earlier ~ unchanged.')
    nat=process(ib,'natural',sel.groups);pagefile(ib,nat,'natural');report(nat,sel,'natural')
    text=poem(m,20261225);(RUN/'poem.txt').write_text(text+'\n',encoding='utf8')
    print('stock ritual seed 20261225, poem.txt SHA256',sha(RUN/'poem.txt'))
    gate('weights SHA256 after '+sha(WEIGHTS),sha(WEIGHTS)==SHA)
    print('END D84')

if __name__=='__main__':
    with (RUN/'output.txt').open('w',encoding='utf8') as receipt:
        sys.stdout=receipt
        main()
