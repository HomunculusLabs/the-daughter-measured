"""Independent D177-v. dpy check_model.py. No D177 executable imported.
Rescore all saved data with stock forward, rebuilt descriptor columns and distribution ratios.
"""
import sys
sys.dont_write_bytecode=True
from pathlib import Path
import time,os,hashlib,csv,gzip,re,random,copy,math,itertools,traceback,contextlib
from collections import Counter,defaultdict,deque,namedtuple
HERE=Path.cwd(); ROOT=HERE.parent; REF=ROOT/'20261227-burn-D177'
OLD=ROOT/'20261225-burn-D15-repl'; PINYIN=ROOT/'20261224-wave2-D15/pinyin.tsv'
TOOLS=ROOT.parent/'tools'; sys.path.insert(0,str(TOOLS))
import torch as t
t.set_num_threads(1); t.set_num_interop_threads(1); t.set_grad_enabled(False); t.set_default_dtype(t.float64)
from common import load,WDIR
S=1771227001; NF=12288; NT=32768
WEIGHTS=Path(WDIR)/'model.safetensors'
def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def pins():
    h=sha(WEIGHTS); assert h=='7a1e5c2a1074104870392f6f1f6995eb4e647aa276b9835d286857a66c36ba90'
    v=sha('PREREG.md'); assert v=='055ae2aea07832a943ec23a3377614c3d662a75fab00439134a360b92cd1bc92'
    r=sha(REF/'PREREG.md'); assert r=='6c99017bdea0a8dbba3f43ff9cb89446c763f77bbec2b8a95f6d52d6c24a3f0c'
    print('sha256 weights',h,'D177',r,'D177-v',v)

def poems(f):
    with gzip.open(f,'rt') as g: return [s.rstrip('\n').replace('⏎','\n') for s in g]
def table(f):
    with gzip.open(REF/f,'rt') as g:
        r=csv.reader(g,delimiter='\t'); h=next(r); a=t.tensor([list(map(float,row)) for row in r])
        assert len(h)==a.size(1) and t.isfinite(a).all(); print('table',f,'records/columns',*a.shape); return h,a

def run_batches(indices,lim):
    for s in range(0,len(indices),lim): yield indices[s:s+lim]

def replay(m,texts):
    # Teacher-force the entire stored trajectory, independently testing the stock draw
    # at each step. By induction, exact draws imply exact free prefixes.
    n=ntok=0
    for ix in run_batches(sorted(range(len(texts)),key=lambda j:len(texts[j])),96):
        seq=[t.tensor(m.encode(texts[j])) for j in ix]
        x=t.nn.utils.rnn.pad_sequence(seq,batch_first=True)
        lp=m.forward(x[:,:-1]); lp[:,:,1]=-t.inf; dist=(lp/.85).softmax(-1)
        for j,ids,p in zip(ix,seq,dist,strict=True):
            stream=t.Generator().manual_seed(S+j)
            draws=t.cat([t.multinomial(row,1,generator=stream) for row in p[:len(ids)-1]])
            assert t.equal(draws,ids[1:]),(S+j,texts[j],draws)
            ntok+=len(draws); n+=1
    assert n==len(texts)
    print('Per-seed stock teacher-forced multinomial match temperature 0.85, all prefixes',n,'draws',ntok)
    sample=sorted(set([0, NF-1,NF,NF+1,len(texts)-1]+random.Random(77177).sample(range(len(texts)),16)))
    for i in sample: assert m.generate('~',80,temperature=.85,seed=S+i).startswith(texts[i])
    assert m.generate('~',80,temperature=.85,seed=20261227)==(REF/'poem.txt').read_text()
    print('Stock free replay sample exact',len(sample),'plus separate ritual seed 20261227')

def final(s):
    # Frozen D15-repl spelling convention, including the special apical vowel.
    s=s.lower().translate(str.maketrans('v','ü','12345'))
    if s in 'zhi chi shi ri zi ci si'.split(): return 'apical'
    if s.startswith('y'): s=('ü'+s[2:] if s.startswith('yu') else (s[1:] if s.startswith('yi') else 'i'+s[1:]))
    elif s.startswith('w'): s='u' if s=='wu' else 'u'+s[1:]
    elif s.startswith(('ju','qu','xu')): s='ü'+s[2:]
    else: s=re.sub(r'^(?:[czs]h|[bpmfdtnlgkhjqxrzcsyw])','',s)
    for entry in ('a ia ua','o uo','e','ie üe','er','i','ei ui uei','ai uai','u','ü','ou iu iou','ao iao','an ian uan üan','en in un uen ün','ang iang uang','eng ing ueng','ong iong'):
        if s in entry.split(): return entry.split()[0]
    raise ValueError(s)

def phonology(m):
    lab={}
    for s in PINYIN.read_text().splitlines():
        if s and s[0]!='#':
            c,syl,_=s.split('\t'); lab[m.id[c]]=final(syl)
    assert set(lab)=={i for i,c in enumerate(m.vocab) if '\u4e00'<=c<='\u9fff'}
    assert len(lab)==376 and len(set(lab.values()))==18
    clas=t.zeros((len(m.vocab),len(m.vocab)),dtype=t.bool)
    for i,x in lab.items():
        for j,y in lab.items():
            if i!=j and x==y: clas[i,j]=True
    ends=Counter()
    for poem in poems(OLD/'fresh.txt.gz'):
        for seg in re.split('[~。？！\n]',poem)[:-1]:
            words=[m.id[c] for c in seg if m.id[c] in lab]
            if words: ends[words[-1]]+=1
    pool=[c for c,n in ends.items() if n>=5]; assert len(pool)==342
    print('D15-repl Han',len(lab),'classes',len(set(lab.values())),'frozen donor ids seen >=5 times',len(pool))
    return lab,clas,pool

Page=namedtuple('Page','seed ids cue targets')
def select(m,lab,texts,base,name):
    accepted=[]; none=short=0
    for j,s in enumerate(texts):
        ids=tuple(m.id[c] for c in s); assert 1 not in ids and s.startswith('~') and len(ids)<=81
        before=None; current=[]
        for i,c in enumerate(s):
            if ids[i] in lab: current.append(i)
            if c not in '~。？！\n': continue
            if current:
                if before is not None:
                    assert i+1==len(ids)
                    if len(current)<2: short+=1
                    else: accepted.append(Page(base+j,ids,before,tuple(current)))
                    break
                before=current[-1]; current=[]
            if c=='~': before=None
        else:
            none+=1; assert len(ids)==81
    print(name,'range',base,base+len(texts)-1,'no complete pair',none,'one Han',short,'eligible',len(accepted))
    return accepted

def pairup(test):
    def key(p,k,strict=False):
        j=p.targets[k]; key=(p.ids[p.cue],j-p.cue,p.ids[p.cue+1:p.targets[0]])
        if strict:
            last=next((h for h in reversed(p.targets) if h<j),p.cue)
            key+=(p.ids[j-1],p.ids[last])
        return key
    order=list(range(len(test))); random.Random(17703).shuffle(order)
    ends=order[:len(test)//2]; interior=order[len(ends):]
    pbank=defaultdict(deque); allStrict=defaultdict(set)
    for j in reversed(interior):
        pg=test[j]; pbank[key(pg,-2)].append(j)
        for k in range(len(pg.targets)-1): allStrict[key(pg,k,True)].add(len(pg.targets))
    tags=[[0]*4 for _ in test]; pairs=[]
    for i in ends:
        pg=test[i]; main=key(pg,-1); strict=key(pg,-1,True)
        tags[i]=[1,int(bool(pbank.get(main))),int(main not in pbank),int(not any(x>len(pg.targets) for x in allStrict[strict]))]
        if tags[i][1]: pairs.append((i,pbank[main].popleft()))
    assert len({test[j].seed for pair in pairs for j in pair})==len(pairs)*2
    assert all(key(test[a],-1)==key(test[b],-2) for a,b in pairs)
    e,match,lack,strict=map(sum,zip(*tags)); print('RNG 17703 E',e,'P',len(interior),'pairs',match,'unmatched',e-match,'no counterpart',lack,'depleted',e-match-lack,'strictly unsupported',strict)
    return tags,pairs

def panel(pg,rng,lab,pool,n):
    d=[]
    for k in range(n):
        excluded={lab[pg.ids[pg.cue]]}
        while len(excluded)<3:
            u=pool[rng.randrange(len(pool))]
            if lab[u] not in excluded: excluded.add(lab[u]); d.append(u)
    return d

class Patched:
    # Replace a single occurrence, not the word lookup table; copy routes untouched.
    def __init__(self,m,cues,donors): self.m=m; self.cues=cues; self.donors=donors
    def __getitem__(self,ids):
        w=self.m.W; out=self.m.embed[ids]; ix=t.arange(len(ids)); original=ids[ix,self.cues]
        desc=w['descriptors']; f=desc.index_select(1,original)
        f[96:115]=desc[96:115].index_select(1,self.donors)
        out[ix,self.cues]=(w['input.word'].index_select(1,original)+w['input.meaning'].mm(f)).T
        return out

def predict(m,pgs,tt,donors,relabel=None):
    # Native first, then the alternating donor order. Use the released stock
    # joint-softmax/scatter. No per-position logit or hidden-state code from D177.
    panel=t.tensor([[pg.ids[pg.cue],*ds] for pg,ds in zip(pgs,donors,strict=True)])
    nc=panel.shape[1]; ids=t.nn.utils.rnn.pad_sequence([t.tensor(pg.ids[:max(ks)]) for pg,ks in zip(pgs,tt,strict=True)],batch_first=True)
    if relabel is not None:
        for r,new in enumerate(relabel):
            assert len(tt[r])==1 and tt[r][0]-1>pgs[r].cue
            ids[r,tt[r][0]-1]=new
    who=t.tensor([r for r,ks in enumerate(tt) for k in ks]); pos=t.tensor([k-1 for ks in tt for k in ks]); assert (pos>t.tensor([pgs[r].cue for r in who.tolist()])).all()
    alt=copy.copy(m); alt.embed=Patched(m,t.tensor([p.cue for p in pgs]).repeat_interleave(nc),panel.flatten())
    lp=alt.forward(ids.repeat_interleave(nc,dim=0)).reshape(len(ids),nc,ids.size(1),-1)
    return lp[who,:,pos].exp()

def masses(p,mask):
    # [pages, draws, 2, vocab]. Compute four group sums independently.
    a,b=p.unbind(2); u,v=mask.unbind(2)
    red=lambda x: x.sum(-1).mean(-1)
    return t.stack([red(a*u)+red(b*v),red(a*v)+red(b*u)],dim=1)

def compare(data,ref,name):
    assert data.shape==ref.shape
    dif=(data-ref).abs(); mx=dif.max().item()
    print(name,'compared',data.numel(),'max abs',mx,'over tolerance',int((dif>1e-10).sum()))
    if not mx<1e-10:
        i=int(dif.amax(1).argmax()); print('worst row',i,data[i],ref[i]); raise ValueError(name)

def ordinary(m,pages,tags,name,rng_id,lab,mask,pool):
    rng=random.Random(rng_id); hdr,data=table(name+'.tsv.gz')
    assert ' '.join(hdr)=='page seed cue target lag prev cue_id A B M X peak TV roleE selectedE unsupportedE noStrictE'
    meta=[]; which=[]; choices=[]; dst=[]
    for i,p in enumerate(pages):
        ds=panel(p,rng,lab,pool,1); choices.append(ds)
        tt=p.targets[:-1] if name=='fit' else p.targets[-1:-3:-1]; which.append(tt); dst.append(list(range(len(meta),len(meta)+len(tt))))
        for k in tt: meta.append([i,p.seed,p.cue,k,k-p.cue,p.ids[k-1],p.ids[p.cue],*ds,*(tags[i] if tags else [0]*4)])
    assert t.equal(t.tensor(meta),t.cat([data[:,:9],data[:,13:]],1)); print('Exact metadata, RNG',rng_id,'donors and inclusion flags',name,'slots',len(meta))
    result=t.full((len(meta),4),t.nan)
    for js in run_batches(sorted(range(len(pages)),key=lambda i:max(which[i])),48):
        probs=predict(m,[pages[j] for j in js],[which[j] for j in js],[choices[j] for j in js])
        native=probs[:,0].amax(1); p=probs[:,1:]; tgt=t.tensor([r for j in js for r in dst[j]])
        pol=mask[data[tgt,7:9].long()]
        result[tgt,:2]=masses(p[:,None],pol[:,None]); result[tgt,2]=native; result[tgt,3]=.5*(p[:,0]-p[:,1]).abs().sum(-1)
    compare(result,data[:,9:13],name+' M X native peak TV')
    print(name,'TV mean %.9f nonzero %d'%(result[:,3].mean(),int((result[:,3]>1e-12).sum())))

# Normalizing Z_d introduces only a common factor. Reweight a new baseline
# by P_d/P_native, then normalize again: exactly the log-Z exchange without
# using the worker's exp+scatter code, raw logs or log subtraction.
def mix(base,mult):
    u=base[:,None,None,:]*mult
    return u/u.sum(-1,keepdim=True)

def rebuilt(base,other):
    # Sort the source mass, scatter by the *recipient* character order.
    order=t.argsort(other,dim=-1,descending=True,stable=True)
    return t.empty_like(other).scatter_(1,order,base.sort(descending=True).values)

def control(b,r,msk):
    def calc(u,v):
        def lift(i,j):
            x,y=masses(mix(u[i],v[j]),msk).sum(0); return math.log(x/y)
        a,b,c,d=[lift(i,j) for i,j in itertools.product(range(2),repeat=2)]
        return (a+b-c-d)/2,(a-b+c-d)/2
    x,y=b.unbind(1); u,v=r.unbind(1)
    bb,ss=calc((x,x),(u,v)); bc,sc=calc((x,y),(v,v)); pos=calc((x,x),((.25*msk).exp(),t.ones_like(u)))
    print('Control common baseline B',bb,'common change S',sc,'planted +0.25 B/S',*pos,'noncollapsed',ss,bc)
    assert max(abs(bb),abs(sc),abs(pos[0]))<1e-12 and pos[1]>0

def crossover(m,test,pairs,lab,mask,pool):
    hdr,data=table('pairs.tsv.gz'); n=len(pairs); rng=random.Random(17704)
    expect='E P seedE seedP posE posP lag cue peakE peakP prevE prevP tvE tvP'.split()+[a+str(i) for i in range(6) for a in 'AB']
    expect+=[a+format(i,'03b') for i in range(8) for a in 'MX']+['edit'+a+format(i,'02b') for i in range(4) for a in 'MX']
    assert hdr==expect and n==len(data)
    meta=[]; pages=[]; donors=[]; positions=[]; different=[]
    for a,c in pairs:
        p,q=test[a],test[c]; k,l=p.targets[-1],q.targets[-2]; x,y=p.ids[k-1],q.ids[l-1]
        ds=panel(p,rng,lab,pool,6)
        meta.append([a,c,p.seed,q.seed,k,l,k-p.cue,p.ids[p.cue],x,y,*ds]); pages.append((p,q)); donors.append(ds); positions.append((k,l)); different.append(x!=y and x in lab and y in lab)
    assert t.equal(t.tensor(meta),data[:,list(range(8))+[10,11]+list(range(14,26))]); ok=t.tensor(different)
    assert t.equal(ok,data[:,42:].abs().sum(1)>0)
    print('All pair and panel metadata verified. RNG 17704. 6 donor pairs each. edit eligible',int(ok.sum()))
    cube=t.full((n,8,2),t.nan); edit=t.zeros((n,4,2)); diag=t.full((n,4),t.nan)
    worst=arms=blocks=0
    def call(js,exchange):
        pgs=[p for i in js for p in pages[i]]; tt=[(k,) for i in js for k in positions[i]]; ds=[donors[i] for i in js for _ in (0,1)]
        new=[pgs[i^1].ids[tt[i^1][0]-1] for i in range(len(pgs))] if exchange else None
        pr=predict(m,pgs,tt,ds,relabel=new).view(len(js),2,13,-1)
        base=pr[:,:,0]; draws=pr[:,:,1:].reshape(len(js),2,6,2,-1)
        return base,draws,draws/base[:,:,None,None,:]
    start=time.monotonic()
    for js in run_batches(sorted(range(n),key=lambda j:max(positions[j])),8):
        b,d,r=call(js,False); msk=mask[t.tensor([donors[i] for i in js]).view(-1,6,2)]
        if not blocks: control(b,r,msk)
        diag[js,:2]=b.amax(-1); diag[js,2:]=.5*(d[:,:,:,0]-d[:,:,:,1]).abs().sum(-1).mean(2)
        for cell in range(8):
            s,v,k=cell>>2,(cell>>1)&1,cell&1
            out=mix(rebuilt(b[:,s],b[:,v]),r[:,k]); cube[js,cell]=masses(out,msk)
            if s==v==k:
                worst=max(worst,(out-d[:,s]).abs().max().item()); arms+=out.numel()//len(m.vocab)
        sub=[j for j,i in enumerate(js) if different[i]]
        if sub:
            ii=[js[j] for j in sub]; _,_,er=call(ii,True)
            for k in range(4): edit[ii,k]=masses(mix(b[sub,k//2],er[:,k%2]),msk[sub])
        blocks+=len(js)
        if blocks%1600==0: print('pairs complete',blocks,'seconds',round(time.monotonic()-start,2))
    compare(diag,data[:,[8,9,12,13]],'peak/TV pairs')
    compare(cube.flatten(1),data[:,26:42],'all shape × ranking × change × mass cells')
    compare(edit.flatten(1),data[:,42:],'both original baselines × exchanged changes × mass cells incl ineligible zeros')
    assert worst<1e-10 and arms==n*2*6*2
    print('Recombined donor predictions vs independent stock (ratio reconstruction)',arms,'my maximum absolute error',worst)

def run():
    print('D177-v verification using stock forward, no imported D177 code. cpu threads',t.get_num_threads(),'nice',os.nice(0)); pins()
    try: m=load(threads=1)
    except Exception as e: print('blocked:',e); raise
    assert m.embed.device.type=='cpu' and m.embed.dtype==t.float64 and t.get_num_threads()==1
    lab,mask,pool=phonology(m); texts=poems(REF/'prefixes.txt.gz'); assert len(texts)==NT+NF
    fit=select(m,lab,texts[:NF],S,'fit'); test=select(m,lab,texts[NF:],S+NF,'test'); tags,pairs=pairup(test)
    print('separate ranges D15-repl 151225001..151234600, D107 1071227001..1071272056 < D177',S); assert 151234600<1071227001<1071272056<S
    replay(m,texts)
    ordinary(m,fit,None,'fit',17701,lab,mask,pool); ordinary(m,test,tags,'test',17702,lab,mask,pool)
    crossover(m,test,pairs,lab,mask,pool); pins(); print('MODEL CHECK PASS')
if __name__=='__main__':
    with open('model.log','w',buffering=1) as f,contextlib.redirect_stdout(f):
        try: run()
        except Exception: traceback.print_exc(file=f); raise
