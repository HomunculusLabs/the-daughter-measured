"""D107. Run from this directory: 20261227/dpy fresh.py, then 20261227/dpy analyze.py.
The first stage samples; this stage replays D15-repl, matches and measures. No training.
"""
import sys
sys.dont_write_bytecode=True
import dataclasses, gzip, contextlib, random, re, math, hashlib, copy, traceback
from collections import defaultdict, Counter
from pathlib import Path
from fresh import check, model, note, sha, START, FIT, TEST, TABLE, OLD, HERE
import torch as t

@dataclasses.dataclass(frozen=True, slots=True)
class Page:
    seed: int
    ids: tuple
    cue: int
    hs: tuple  # Han token indices of line two
    def key(self,k):
        u=self.hs[k]
        # Exact punctuation sequence even if multiple breaks or spaces intervene.
        return (u-self.cue,self.ids[self.cue+1:self.hs[0]],self.ids[self.cue],self.ids[u-1],self.ids[self.hs[k-1] if k else self.cue])


def first(m,s,seed,early=False):
    assert s[0]=='~' and '＊' not in s and 1<len(s)<=81
    previous=None
    for z in re.finditer('[^~。？！\\n]*[~。？！\\n]',s):
        slots=tuple(z.start()+i for i,c in enumerate(z[0]) if '\u4e00'<=c<='\u9fff')
        if slots:
            if previous is not None:
                if early: assert z.end()==len(s)
                return Page(seed,tuple(m.encode(s)),previous,slots)
            previous=slots[-1]
        if z[0][-1]=='~': previous=None
    if early: assert len(s)==81
    return None


def readtexts(path):
    b=gzip.decompress(path.read_bytes()); assert b.endswith(b'\n')
    return [r.replace('⏎','\n') for r in b.decode().splitlines()]


def eligible(m,texts,start,label):
    pages=[first(m,s,start+i,True) for i,s in enumerate(texts)]
    clean=[p for p in pages if p is not None and len(p.hs)>=2]
    missing=pages.count(None)
    print(label,'poems',len(texts),'seeds',start,'to',start+len(texts)-1,'no complete pair',missing,'single-Han second line',len(texts)-missing-len(clean),'eligible',len(clean),f'{len(clean)/len(texts):.2%}')
    print(label,'2-Han lines',sum(len(p.hs)==2 for p in clean),'longer',sum(len(p.hs)>2 for p in clean),'nonconsecutive last two Han',sum(p.hs[-1]-p.hs[-2]!=1 for p in clean))
    return clean


def panel(pages,pool,labels,seed,k=1):
    g=random.Random(seed); pairs=[]
    for pg in pages:
        row=[]; q=labels[pg.ids[pg.cue]]
        for _ in range(k):
            a=g.choice(pool)
            while labels[a]==q: a=g.choice(pool)
            b=g.choice(pool)
            while labels[b]==q or labels[b]==labels[a]: b=g.choice(pool)
            row.append((a,b))
        pairs.append(row)
    return t.tensor(pairs,dtype=t.long)


def match(m,pages):
    # Randomized poem roles. Every eligible page or prefix contributes to at most one block.
    g=random.Random(10703); order=list(range(len(pages))); g.shuffle(order)
    a,b=order[:len(order)//2],order[len(order)//2:]; assert not set(a).intersection(b)
    finals=defaultdict(list); internals=defaultdict(list)
    for i in a: finals[pages[i].key(len(pages[i].hs)-1)].append(i)
    for j in b:
        for k in range(len(pages[j].hs)-1): internals[pages[j].key(k)].append((j,k))
    common=set(finals)&set(internals)
    # Also require the inside line to be strictly longer in Han (in addition to tokens).
    sf=set(); si=set(); iss=set(); ck=set()
    for key in common:
        minf=min(len(pages[i].hs) for i in finals[key]); maxi=max(len(pages[j].hs) for j,k in internals[key])
        if maxi<=minf: continue
        ck.add(key); sf.update(i for i in finals[key] if len(pages[i].hs)<maxi)
        for j,k in internals[key]:
            if len(pages[j].hs)>minf: si.add(j); iss.add((j,k))
    nint=sum(map(len,internals.values()))
    print('MATCH pre-depletion unique keys: end',len(finals),'internal',len(internals),'overlap',len(common),'with longer line',len(ck))
    def rate(label,n,d): print('retention',label,f'{n}/{d}',f'{n/d:.2%}')
    rate('support end poems',len(sf),len(a)); rate('support inside poems',len(si),len(b)); rate('support internal slots',len(iss),nint)
    used=set(); blocks=[]; active_keys=set()
    for i in a:
        f=pages[i]; key=f.key(len(f.hs)-1)
        if key not in ck: continue
        available=[(j,k) for j,k in internals[key] if j not in used and len(pages[j].hs)>len(f.hs)]
        if not available: continue
        j,k=g.choice(available); used.add(j); active_keys.add(key); blocks.append((i,j,k))
        v=pages[j]; assert v.key(k)==key and k<len(v.hs)-1 and v.hs[-1]-v.cue>key[0]
    n=len(blocks); assert len({pages[r].seed for i,j,k in blocks for r in (i,j)})==2*n
    print('MATCH blocks',n,'disjoint poems',2*n,'unique active keys',len(active_keys),'roles',len(a),len(b),'random seed 10703')
    rate('matched end poems',n,len(a)); rate('matched inside poems',n,len(b)); rate('matched internal slots',n,nint); rate('matched eligible',2*n,len(pages)); rate('matched all test',2*n,TEST)
    rate('matched among supported ends',n,len(sf))
    print('matched breaks',Counter(m.decode(pages[i].ids[pages[i].cue+1:pages[i].hs[0]]).replace('\n','⏎') for i,j,k in blocks).most_common(10))
    print('matched different full prefixes',sum(pages[i].ids[:pages[i].hs[-1]]!=pages[j].ids[:pages[j].hs[k]] for i,j,k in blocks),'of',n)
    print('matched distinct cues',len(set(pages[i].ids[pages[i].cue] for i,j,k in blocks)),'predecessors',len(set(pages[i].ids[pages[i].hs[-1]-1] for i,j,k in blocks)))
    L=Counter(pages[i].hs[-1]-pages[i].cue for i,j,k in blocks); print('matched lag coverage',sorted(L.items()))
    for lag in sorted(set(pages[i].hs[-1]-pages[i].cue for i in a)):
        print('support lag',lag,'end',sum(pages[i].hs[-1]-pages[i].cue==lag for i in a),'supported',sum(pages[i].hs[-1]-pages[i].cue==lag for i in sf),'pairs',L[lag])
    return blocks


class Override:
    def __init__(self,ids,values): self.ids,self.values=ids,values
    def __getitem__(self,ix):
        assert ix is self.ids
        return self.values

class Probe:
    def __init__(self,m,lab):
        self.m=m; self.lab=lab
        self.partner=((lab[:,None]==lab[None,:]) & (lab[:,None]>=0)).fill_diagonal_(False).double()
        self.d=(m.W['input.meaning'][:,96:115] @ m.W['descriptors'][96:115]).T
        self.passed=False
    def sound(self,ids,cue,d):
        # Rebuild the full input (including the unmodified own vector) at ONE occurrence only.
        m=self.m; W=m.W; row=t.arange(len(ids)); old=ids[row,cue]
        features=W['descriptors'].T[old]; features[:,96:115]=W['descriptors'].T[d,96:115]
        h=m.embed[ids]; h[row,cue]=features @ W['input.meaning'].T + W['input.word'].T[old]
        alt=copy.copy(m); alt.embed=Override(ids,h)
        assert alt.unembed is m.unembed
        return alt.forward(ids).exp()
    def validate(self,pages,donors):
        # Independent additive patch on an unpadded slice, including repeated cue characters.
        m=self.m; errors=[]; repeated=0
        for i,pg in enumerate(pages):
            ids=t.tensor([pg.ids[:pg.hs[-1]]]); q=t.tensor([pg.cue]); d=donors[i,0,:1]; orig=ids[0,q]
            multi=int((ids==orig).sum())>1
            if len(errors)>=12 and not multi: continue
            repeated+=multi
            edited=self.sound(ids,q,d); base=m.forward(ids).exp(); sham=self.sound(ids,q,orig)
            h=m.embed[ids]; h[0,q]+=self.d[d]-self.d[orig]
            alt=copy.copy(m); alt.embed=Override(ids,h)
            other=alt.forward(ids).exp(); at=pg.hs[-2]
            before=self.sound(ids[:,:at],q,d)[0,-1]
            errors.append([(edited-other).abs().max().item(),(sham-base).abs().max().item(),(before-edited[0,at-1]).abs().max().item()])
            if len(errors)>=12 and repeated>=3: break
        peak=t.tensor(errors).amax(0)
        print('GATE cue patch n',len(errors),'including repeated cues',repeated,'max |delta p| additive, sham, truncated prefix',peak.tolist())
        assert repeated>=3 and float(peak.max())<1e-10; self.passed=True
    def score(self,name,pages,targets,donors,exact):
        # R[slot, donor-draw, {M,X,TV,exact M,exact X}]. Entries indexed in input order.
        n,k,_=donors.shape; assert len(pages)==n==len(targets) and self.passed
        sizes=t.tensor([len(us) for us in targets]); offs=sizes.cumsum(0)-sizes
        out=t.full((int(sizes.sum()),k,5),t.nan); ll=self.lab
        order=sorted(range(n),key=lambda j:targets[j][-1]); bs=96
        note(name,'score pages',n,'slots',len(out),'donor pairs per page',k,'exact first pair',exact)
        for b in range(0,n,bs):
            ii=order[b:b+bs]; z=len(ii); L=targets[ii[-1]][-1]
            ids=t.zeros((z,L),dtype=t.long); cue=t.tensor([pages[j].cue for j in ii]); r=t.arange(z)
            loc=[]; pos=[]; dst=[]
            for a,j in enumerate(ii):
                end=targets[j][-1]; ids[a,:end]=t.tensor(pages[j].ids[:end])
                loc.extend([a]*len(targets[j])); pos.extend(x-1 for x in targets[j]); dst.extend(range(int(offs[j]),int(offs[j]+sizes[j])))
            loc=t.tensor(loc); pos=t.tensor(pos); dst=t.tensor(dst); assert (pos>cue[loc]).all()
            batch=ids.repeat_interleave(2,0); where=cue.repeat_interleave(2); rr=t.arange(2*z)
            for u in range(k):
                pair=donors[ii,u]; d=pair.flatten(); src=ids[r,cue]
                assert (ll[pair]!=ll[src,None]).all() and (ll[pair[:,0]]!=ll[pair[:,1]]).all()
                probs=self.sound(batch,where,d).reshape(z,2,L,-1)[loc,:,pos]
                masks=self.partner[pair[loc]]
                out[dst,u,0]=(probs*masks).sum((1,2)); out[dst,u,1]=(probs*masks.flip(1)).sum((1,2))
                out[dst,u,2]=.5*(probs[:,0]-probs[:,1]).abs().sum(-1)
                if exact and u==0:
                    full=batch.clone(); full[rr,where]=d
                    p=self.m.forward(full).reshape(z,2,L,-1)[loc,:,pos].exp()
                    group=pair[loc,:,None]
                    out[dst,u,3]=p.gather(2,group).sum((1,2)); out[dst,u,4]=p.gather(2,group.flip(1)).sum((1,2))
            if b and b%6144==0: note(name,'pages through',b+z)
        assert t.isfinite(out[:,:,:3]).all() and (out[:,:,:3]>=0).all()
        if exact: assert t.isfinite(out[:,0,3:]).all() and (out[:,0,3:]>0).all()
        print(name,'TV mean',f'{out[:,:,2].mean():.9f}','nonzero',int((out[:,:,2]>1e-12).sum()),'of',out[:,:,2].numel(),flush=True)
        return out


def anchor(m,probe):
    import measures
    note('ANCHOR D15-repl on its saved 9600 poems (old data); sound rows 96–114, NOT token swap')
    file=OLD/'fresh.txt.gz'; assert sha(file)=='48a27de6123d9a57c804cacef04f1bf690e46aea5e21bc0685f5b32d131a016a'
    texts=readtexts(file); ends,_,_,slots=measures.extract(m,texts)
    pool=[j for j in ends if ends[j]>=5]; assert len(texts)==9600 and len(slots)==9569 and len(pool)==342
    labels=probe.lab.tolist(); g=t.Generator().manual_seed(151206); pages=[]; pairs=[]
    for z,c,q,f in slots:
        pg=first(m,texts[z],151225001+z); assert pg.cue==c and pg.hs[-1]==f and (pg.hs[-2] if len(pg.hs)>1 else -1)==q
        old=pg.ids[c]; opts=[j for j in pool if j!=old]; draw=t.randperm(len(opts),generator=g)[:8].tolist()
        used={labels[old]}; chosen=[]
        for j in draw:
            char=opts[j]
            if labels[char] not in used:
                chosen.append(char); used.add(labels[char])
            if len(chosen)==2: break
        if q>=0 and len(chosen)==2: pages.append(pg); pairs.append([chosen])
    assert len(pages)==8760
    pairs=t.tensor(pairs); probe.validate(pages,pairs)
    raw=probe.score('anchor',pages,[p.hs[-2:] for p in pages],pairs,True).reshape(len(pages),2,5)
    for name,cols,expected in [('sound',(0,1),['1.002766','1.004915','0.997862']),('exact word',(3,4),['7.935681','6.188556','1.282315'])]:
        total=raw.sum(0); pen,fin=total[:,cols[0]]/total[:,cols[1]]
        vals=[f'{x:.6f}' for x in [fin,pen,fin/pen]]; print('anchor',name,'final penultimate ratio',*vals,'match',vals==expected)
        assert vals==expected
    print('GATE anchor PASS n',len(pages),'donor pool',len(pool),'first adjacent links',len(slots),'seed 151206')
    return pool


def save_rows(name,pages,targets,donors,out):
    f=Path(name+'.tsv.gz'); r=0
    with gzip.open(f,'wt',compresslevel=3) as fh:
        print('page_index\tseed\tcue_j\tslot_j\tlag\tline_Han\tdraw\tA_id\tB_id\tM\tX\tTV\texact_M\texact_X',file=fh)
        pairs=donors.tolist(); values=out.tolist()
        for a,(pg,ts) in enumerate(zip(pages,targets,strict=True)):
            for j in ts:
                for k,(x,y) in enumerate(pairs[a]):
                    print(a,pg.seed,pg.cue,j,j-pg.cue,len(pg.hs),k,x,y,*values[r][k],sep='\t',file=fh)
                r+=1
    assert r==len(out); print('saved',f,'slots',r,'sha256',sha(f),flush=True)


def run():
    log=Path('generate.log').read_text(); print(log,end=''); assert 'GENERATION PASS' in log and sha(Path('prefixes.txt.gz')) in log
    check('pre-analysis'); m=model()
    import measures
    lab=measures.pronunciations(m,TABLE)[4]; probe=Probe(m,lab); pool=anchor(m,probe)
    texts=readtexts(Path('prefixes.txt.gz')); assert len(texts)==FIT+TEST
    note('FRESH primary sample; scores unmasked and untempered on fixed prefixes, 1 eligible pair per poem')
    fit=eligible(m,texts[:FIT],START,'fit'); ev=eligible(m,texts[FIT:],START+FIT,'test')
    assert not {pg.seed for pg in fit}&{pg.seed for pg in ev}
    blocks=match(m,ev)
    pages=[ev[r] for i,j,k in blocks for r in (i,j)]
    selected=[(x,) for i,j,k in blocks for x in (ev[i].hs[-1],ev[j].hs[k])]
    labels=lab.tolist(); df=panel(fit,pool,labels,10701); de=panel(ev,pool,labels,10702)
    dm=panel(pages[::2],pool,labels,10704,4).repeat_interleave(2,0)
    assert t.equal(dm[::2],dm[1::2])
    print('GATE matched donor panels equal for every pair. Fit, test and panel seeds 10701 10702 10704')
    ftargets=[p.hs[:-1] for p in fit]; etargets=[p.hs[-2:] for p in ev]
    train=probe.score('fit',fit,ftargets,df,False); save_rows('fit',fit,ftargets,df,train)
    test=probe.score('test',ev,etargets,de,True); save_rows('test',ev,etargets,de,test)
    matched=probe.score('matched',pages,selected,dm,True); save_rows('matched',pages,selected,dm,matched)
    from inference import results
    results(fit,ev,pages,train,test,matched)
    check('post-analysis'); note('END D107 PASS: integrity gates and computation, not a vote on the hypothesis')

if __name__=='__main__':
    with open('output.txt','w',buffering=1) as f, contextlib.redirect_stdout(f):
        try: run()
        except BaseException:
            traceback.print_exc(file=f); raise
