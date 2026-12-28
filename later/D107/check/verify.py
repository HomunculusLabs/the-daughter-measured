"""D107-v. Run with the assigned dpy. No imports of the target experiment or other run code."""
import sys
sys.dont_write_bytecode = True
from pathlib import Path
import collections, dataclasses, gzip, hashlib, math, random, re, os, time
import torch as t
sys.path.insert(0, str(Path('../../tools').resolve()))
from common import load, WDIR

t.set_num_threads(1)
t.set_num_interop_threads(1)
t.set_grad_enabled(False)
t.set_default_dtype(t.float64)
base=Path('../20261227-burn-D107')
old=Path('../20261225-burn-D15-repl')
table=Path('../20261224-wave2-D15/pinyin.tsv')
wfile=Path(WDIR)/'model.safetensors'
seen=1071227001
nfit=12288
nnew=45056
clock=time.monotonic()
log=Path('model.txt').open('w',buffering=1)
def msg(*args):
    print(*args,file=log); print(round(time.monotonic()-clock,2),*args,flush=True)
def sha(path): return hashlib.sha256(path.read_bytes()).hexdigest()
def pins():
    for p,h in [(wfile,'7a1e5c2a1074104870392f6f1f6995eb4e647aa276b9835d286857a66c36ba90'),(Path('PREREG.md'),'2ac476543a0dee43eeeedb1eaf769ed01d5713d9e1f552ecf7725ebaa59dc773'),(base/'PREREG.md','21515d7966005afab11d5653ca517e9d529570f353f22bedc2c66b1ff492118f'),(base/'output.txt','90b5b36533a1667a6d7f76f7167b8bfd939229fe9276bcd4946115c6f8a44eb2')]:
        v=sha(p); msg('sha256',p,v); assert h==v
pins()
m=load(threads=1)
assert t.get_num_threads()==1 and m.embed.device.type=='cpu' and m.embed.dtype==t.float64
msg('Model',t.__version__,m.embed.device,m.embed.dtype,'threads',t.get_num_threads(),'nice',os.nice(0))

# Pronunciation equivalence by Pinyin orthographic ending, without calling D15 functions.
finals=['a ia ua','o uo','e','ie ve','apical','er','i','ei ui uei','ai uai','u','v','ou iu iou','ao iao','an ian uan van','en in un uen vn','ang iang uang','eng ing ueng','ong iong']
classes={f:i for i,g in enumerate(finals) for f in g.split()}
def classify(reading):
    s=reading.lower().replace('ü','v').strip('12345')
    if s in ('zi','ci','si','zhi','chi','shi','ri'): return classes['apical']
    if s.startswith('y'):
        f=('v'+s[2:] if s.startswith('yu') else s[1:] if s.startswith('yi') else 'i'+s[1:])
    elif s.startswith('w'): f='u' if s=='wu' else 'u'+s[1:]
    elif s[:2] in ('qu','ju','xu'): f='v'+s[2:]
    else: f=re.sub('^(?:[zsc]h|[^aeiou])','',s)
    return classes[f]
labels=[len(finals)]*len(m.vocab)
for line in table.read_text().splitlines()[1:]:
    c,r,_=line.split('\t'); labels[m.id[c]]=classify(r)
assert [x for x in m.vocab if '\u4e00'<=x<='\u9fff']==[x for x,j in zip(m.vocab,labels) if j<len(finals)]
msg('Pinyin counts (last bin = other)',t.bincount(t.tensor(labels)).tolist())

def texts(path):
    with gzip.open(path,'rt') as f: return [line.removesuffix('\n').replace('⏎','\n') for line in f]
@dataclasses.dataclass(slots=True)
class Item:
    seed:int
    s:str
    q:int
    h:list
    def key(self,u):
        k=self.h.index(u)
        return self.s[self.q],self.s[self.q+1:self.h[0]],u-self.q,self.s[u-1],self.s[self.h[k-1] if k else self.q]
    def cue(self): return m.id[self.s[self.q]]

def parse(text,seed,census=None):
    assert text[0]=='~' and 1<len(text)<=81 and '＊' not in text
    q=None; inside=[]; item=None
    for j,ch in enumerate(text):
        if ch.isalpha(): inside.append(j); continue
        if ch in '， ': continue
        assert ch in '~。？！\n'
        if inside:
            if census is not None: census[m.id[text[inside[-1]]]]+=1
            if q is not None and item is None:
                item=Item(seed,text,q,inside)
                if census is None: assert j+1==len(text)
            q=inside[-1]; inside=[]
        if ch=='~': q=None
    if not item: assert len(text)==81
    return item

def olddata():
    corpus=texts(old/'fresh.txt.gz'); assert len(corpus)==9600
    ctr=collections.Counter(); pages=[]
    for k,s in enumerate(corpus):
        page=parse(s,151225001+k,ctr)
        if page: pages.append(page)
    pool=[i for i,j in ctr.items() if j>=5]
    g=t.Generator().manual_seed(151206); jobs=[]
    for item in pages:
        opts=pool.copy(); v=item.cue()
        if v in opts: opts.remove(v)
        draws=t.randperm(len(opts),generator=g)[:8].tolist()
        distinct={}
        for di in draws:
            k=opts[di]
            if labels[k]!=labels[v]: distinct.setdefault(labels[k],k)
        if len(distinct)>=2 and len(item.h)>=2:
            a,b=list(distinct.values())[:2]
            jobs.append((item,item.h[-2:],a,b,True))
    msg('D15-repl first links, endings, pool, crossovers',len(pages),sum(ctr.values()),len(pool),len(jobs))
    assert (len(pages),len(pool),len(jobs))==(9569,342,8760)
    return pool,jobs

def split(corpus):
    fit=[]; ev=[]; out=collections.Counter()
    for i,s in enumerate(corpus):
        pg=parse(s,seen+i)
        out['fit' if i<nfit else 'test', 'none' if not pg else min(3,len(pg.h))]+=1
        if pg and len(pg.h)>1: (fit if i<nfit else ev).append(pg)
    msg('Independent parse: none / 1 / 2 / 3+ Han',out)
    msg('fit',len(fit),'test',len(ev),'disjoint seed ranges',seen,seen+nfit-1,seen+nfit,seen+len(corpus)-1)
    assert (len(fit),len(ev))==(11191,29774)
    return fit,ev

def pairing(ev):
    g=random.Random(10703); allpages=list(ev); g.shuffle(allpages); n=len(ev)//2
    F,I=allpages[:n],allpages[n:]
    options=collections.defaultdict(list); ends=set()
    for y in I:
        for j in y.h[:-1]: options[y.key(j)].append((y,j))
    es,isets,slots,keys,used=set(),set(),set(),set(),set(); matched=[]; active=set(); same=0; by_lag=collections.Counter()
    for x in F:
        u=x.h[-1]; key=x.key(u); ends.add(key); eligible=[]
        for y,v in options.get(key,[]):
            if len(y.h)<=len(x.h): continue
            es.add(x.seed); isets.add(y.seed); slots.add((y.seed,v)); keys.add(key)
            if y.seed not in used: eligible.append((y,v))
        if not eligible: continue
        y,v=g.choice(eligible); used.add(y.seed); active.add(key)
        assert key==y.key(v) and v<y.h[-1] and v-y.q==u-x.q and y.h[-1]-y.q>u-x.q
        same+=x.s[:u]==y.s[:v]; by_lag[u-x.q]+=1
        matched.extend([(x,[u]),(y,[v])])
    assert len({pg.seed for pg,ts in matched})==len(matched)
    msg('Independent support keys end / inside / overlap / longer compatible / used',len(ends),len(options),len(ends.intersection(options)),len(keys),len(active))
    for name,v,den in [('ends',len(es),len(F)),('interiors',len(isets),len(I)),('interior slots',len(slots),sum(map(len,options.values()))),('matched',len(matched),len(ev))]:
        msg('retention',name,f'{v}/{den} {v/den:.2%}')
    msg('disjoint pairs',len(matched)//2,'matching to identical text before target',same,'by lag',sorted(by_lag.items()))
    assert (len(es),len(isets),len(matched),same)==(6168,6439,8152,83)
    return matched

def jobs_and_table(name,rows,pool,seed,draws=1):
    # Regenerate both panels and slot indices before accepting any saved value.
    rnd=random.Random(seed); jobs=[]; observed=[]
    with gzip.open(base/(name+'.tsv.gz'),'rt') as inp:
        head=next(inp).split(); assert head[9:]==['M','X','TV','exact_M','exact_X']
        for pid,(pg,ts) in enumerate(rows):
            if draws==1 or pid%2==0:
                panel=[]
                for _ in range(draws):
                    forbidden={labels[pg.cue()]}; picks=[]
                    while len(picks)<2:
                        w=pool[rnd.randrange(len(pool))]; l=labels[w]
                        if l not in forbidden:
                            forbidden.add(l); picks.append(w)
                    panel.append(tuple(picks))
            saved=[[] for _ in panel]
            for slot in ts:
                for k,(a,b) in enumerate(panel):
                    z=next(inp).split(); h=list(map(int,z[:9]))
                    assert h==[pid,pg.seed,pg.q,slot,slot-pg.q,len(pg.h),k,a,b],(h,pg.seed)
                    assert len({labels[a],labels[b],labels[pg.cue()]})==3
                    saved[k].append(list(map(float,z[9:])))
            for k,(a,b) in enumerate(panel):
                jobs.append((pg,ts,a,b,name!='fit' and k==0)); observed.extend(saved[k])
        assert inp.read()==''
    msg(name,'all seed/slot/donor rows checked',len(observed),'page x donor-pair jobs',len(jobs))
    return jobs,t.tensor(observed)

def verify_seeds(corpus):
    # Full conditional replay. Every draw uses the stock probability given the recorded earlier draws.
    total=0; bad=0; g=t.Generator(); nfree=0
    for i in [0,1,1997,4200,12287,12288,13288,15531,22528,45053,45054,45055]:
        assert m.generate('~',80,temperature=.85,seed=seen+i).startswith(corpus[i]); nfree+=1
    assert m.generate('~',80,temperature=.85,seed=20261227)==(base/'poem.txt').read_text()
    msg('stock generate 0.85 80 exact prefixes',nfree,'ritual 20261227 exact')
    by_length=collections.defaultdict(list)
    for i,s in enumerate(corpus): by_length[len(s)].append(i)
    for L,group in sorted(by_length.items()):
        for pos in range(0,len(group),128):
            ii=group[pos:pos+128]; x=t.tensor([m.encode(corpus[i]) for i in ii]); assert not (x==1).any()
            logits=m.forward(x[:,:-1]); logits[:,:,1]=-t.inf
            probs=(logits/.85).softmax(-1)
            for a,i in enumerate(ii):
                g.manual_seed(seen+i)
                draw=[int(t.multinomial(q,1,generator=g)) for q in probs[a].unbind()]
                bad+=sum(u!=v for u,v in zip(draw,x[a,1:].tolist(),strict=True)); total+=L-1
    msg('stock conditional replay: poems',len(corpus),'draws',total,'mismatches',bad)
    assert total==591342 and bad==0

# Independent full forward: compose value/output maps and use raw vocabulary and copy
# scores on requested rows; patch projected differences in the residual, never any table.
W=m.W; half=64
maps={}
for stem in ['pointer']+[f'layers.{i}.heads.{j}' for i in range(2) for j in range(2)]:
    maps[stem]=t.cat([W[stem+'.q'],W[stem+'.k']]).T.contiguous()
    if stem!='pointer': maps[stem+'.vo']=(W[stem+'.o'] @ W[stem+'.v']).T.contiguous()
card=W['descriptors'][96:115].T
lab=t.tensor(labels)
def norm(x): return x*(x.square().mean(-1,keepdim=True)+1e-6).rsqrt()
def forward(tokens,q,donor,full,owner,step):
    n,L=tokens.shape; batch=t.arange(n); cue=tokens[batch,q]; ids=tokens.clone()
    ids[batch[full],q[full]]=donor[full]
    h=m.embed[ids]
    delta=(card[donor]-card[cue]) @ W['input.meaning'][:,96:115].T
    h[batch,q]+=delta*(~full)[:,None]
    def attention(x,key,j):
        Q,K=(x @ maps[key]).chunk(2,-1)
        shifted=K.clone(); shifted[:,0,:half]=0; shifted[:,1:,:half]=K[:,:-1,:half]
        # The position tables themselves mask future tokens; mask explicitly too.
        z=t.bmm(Q,shifted.transpose(1,2)) / math.sqrt(2*half) + W['position.'+str(j)][:L,:L]
        return z.masked_fill(t.ones(L,L,dtype=t.bool).triu(1),-t.inf)
    for l in range(2):
        x=norm(h); prefix=f'layers.{l}.'
        for j in range(2):
            name=prefix+'heads.'+str(j)
            a=attention(x,name,j).softmax(-1)
            h+=t.bmm(a,x) @ maps[name+'.vo']
        h+=((norm(h) @ W[prefix+'first'].T).clamp_min(0) @ W[prefix+'second'].T)
    x=norm(h); pt=attention(x,'pointer',2)[owner,step]; v=x[owner,step] @ m.unembed.T + W['bias'][step]
    joined=t.cat((v,pt),dim=1).softmax(1); p=joined[:,:384].clone()
    return p.scatter_add_(1,ids[owner],joined[:,384:])

def sanity(corpus):
    worst=0.
    for L in [5,9,14,20,31,57]:
        ids=t.tensor([m.encode(s[:L]) for s in corpus if len(s)>=L][:20]); n=len(ids)
        wh=t.arange(n).repeat_interleave(L); pos=t.arange(L).repeat(n); q=t.arange(n)%L
        p=forward(ids,q,ids[t.arange(n),q],t.zeros(n,dtype=t.bool),wh,pos)
        worst=max(worst,float((p-m.forward(ids).exp().flatten(0,1)).abs().max()))
    msg('Independent unedited forward vs stock max |p difference|',worst); assert worst<1e-11

def measure(name,jobs,observed=None):
    buckets=collections.defaultdict(list); offsets=[]; total=0
    for j,(pg,ts,a,b,extra) in enumerate(jobs):
        offsets.append(total); total+=len(ts); buckets[(ts[-1],extra)].append(j)
    out=t.full((total,5),t.nan)
    for (L,extra),idx in sorted(buckets.items()):
        narms=4 if extra else 2
        for at in range(0,len(idx),64):
            chosen=idx[at:at+64]; arrays=[]; q=[]; hits=[]; order=[]; donors=[]; positions=[]
            for r,k in enumerate(chosen):
                page,ts,a,b,_=jobs[k]; arrays.append(m.encode(page.s[:L])); q.append(page.q); donors.append([a,b])
                for col,u in enumerate(ts):
                    hits.append(r); order.append(offsets[k]+col); positions.append(u-1)
            d=t.tensor(donors); take=t.tensor(hits); pair=d[take]; size=len(chosen)
            tok=t.tensor(arrays).repeat(narms,1); where=t.tensor(q).repeat(narms)
            values=d.T.reshape(-1).repeat(narms//2); full=t.arange(len(tok))>=2*size
            owner=(take[None,:]+size*t.arange(narms)[:,None]).flatten()
            pos=t.tensor(positions).repeat(narms)
            p=forward(tok,where,values,full,owner,pos).reshape(narms,len(hits),-1)
            # Accumulate by pronunciation then remove the donor itself, including any copy contribution.
            summed=t.zeros(2,len(hits),len(finals)+1).scatter_add_(2,lab.expand_as(p[:2]),p[:2])
            ids=pair.expand(2,-1,-1); mass=summed.gather(2,lab[ids])-p[:2].gather(2,ids)
            out[order,0]=mass[0,:,0]+mass[1,:,1]; out[order,1]=mass[1,:,0]+mass[0,:,1]
            out[order,2]=(p[0]-p[1]).abs().sum(1)/2
            if extra:
                e=p[2:].gather(2,ids); out[order,3]=e[0,:,0]+e[1,:,1]; out[order,4]=e[1,:,0]+e[0,:,1]
    assert t.isfinite(out[:,:3]).all()
    msg(name,'TV nonzero',int((out[:,2]>1e-12).sum()),'of',len(out),'mean',f'{out[:,2].mean():.9f}')
    if observed is not None:
        assert t.equal(t.isnan(observed),t.isnan(out)) and not t.isinf(observed).any()
        delta=(observed-out).abs().nan_to_num(); count=int(t.isfinite(out).sum()); worst=delta.max().item()
        msg(name,'all finite table measurements checked',count,'max absolute discrepancy',worst,'per column',delta.amax(0).tolist()); assert worst<1e-11
    if name!='fit':
        for label,cols in [('sound',[0,1]),('exact',[3,4])]:
            z=out[:,cols].nan_to_num()
            if name=='matched': z=z.reshape(-1,2,4,2).sum(2)
            else: z=z.view(-1,2,2).flip(1)
            t0=z.sum(0); a,b=(t0[:,0]/t0[:,1]).tolist(); precision=6 if name=='anchor' else 7
            s=' '.join(f'{num:.{precision}f}' for num in [a,b,a/b]); msg(name,label,'final other ratio',s)
            if name=='anchor': assert s in ('1.002766 1.004915 0.997862','7.935681 6.188556 1.282315')
    return total

def run():
    pool,anchor=olddata(); news=texts(base/'prefixes.txt.gz'); assert len(news)==nnew
    fit,ev=split(news); pairs=pairing(ev)
    f=jobs_and_table('fit',[(pg,pg.h[:-1]) for pg in fit],pool,10701)
    e=jobs_and_table('test',[(pg,pg.h[-2:]) for pg in ev],pool,10702)
    b=jobs_and_table('matched',pairs,pool,10704,4)
    sanity(news)
    measure('anchor',anchor)
    for name,data in zip(['fit','test','matched'],[f,e,b]): measure(name,*data)
    verify_seeds(news); pins(); msg('PASS: independent replay, reconstruction, matching, and numerical cells')
if __name__=='__main__': run()
