"""D129: choose stock slots and controls before scoring; probe exactly one input occurrence."""
import sys
sys.dont_write_bytecode=True
import copy, itertools, gzip, json, re, time, random
from collections import Counter, defaultdict
from dataclasses import dataclass, replace
from pathlib import Path
from sample import BASE, FILE, LOCK, PLAN, D81, digest, check, torch, PUN

ROWS=(108,110)
OTHER=[r for r in range(96,115) if r not in ROWS]
WAY=('108->110','110->108')
SPLIT=('all','unseen','seen')
ARM=('stock','opposite','same','unrelated')
READ=('raw','vocab','sample085','dropTwo')
TYPE=torch.float64
TRIO='音君心'

def corpus():
    info=json.loads(Path('sample.json').read_text())
    assert info['registration']==LOCK and digest('sample.py')==info['generator'] and info['first_seed']==BASE
    check(info['corpus_sha']==digest(FILE),'stock corpus SHA256 '+digest(FILE))
    with gzip.open(FILE,'rt',encoding='utf8') as f: ts=[json.loads(l) for l in f]
    assert len(ts)==info['n'] and 0<len(ts)<=PLAN and len(ts)%1024==0
    old=(D81/'output.txt').read_text().splitlines()
    for start,needle in [('PRIMARY 108:', '1.564'), ('108 far:', '1.089')]:
        line,=[x for x in old if x.startswith(start)]
        check(needle in line,'Historical D81 (not new results): '+line)
    assert json.loads((D81.parent/(D81.name+'-v')/'VERDICT.json').read_text())['verdict']=='PASS'
    print('D81 verifier PASS. D15-repl and D107 are distinct designs. D129 targets the D81 families directly.')
    return ts

# Pairs store the cue character's absolute index and every Han position of its following line.
def adjacent(s):
    prev=None; line=[]; pairs=[]
    for i,c in enumerate(s):
        if c not in PUN: line.append(i)
        elif c in '。？！~\n':
            if line:
                if prev is not None: pairs.append((prev,tuple(line)))
                prev=line[-1]; line=[]
            if c=='~': prev=None
    return pairs

def independent(s):
    # Collect complete lines by punctuation first. Only pair if no intervening tilde.
    lines=[]
    for z in re.finditer(r'[^。？！~\n]*[。？！~\n]',s):
        idx=tuple(z.start()+k for k,c in enumerate(z.group()) if '\u4e00'<=c<='\u9fff')
        if idx: lines.append(idx)
    return [(l[-1],r) for l,r in zip(lines,lines[1:]) if '~' not in s[l[-1]:r[0]]]

@dataclass(frozen=True)
class Slot:
    poem:int
    cue:int
    han:tuple
    way:int
    slot:int
    # donors: cross, same, base of unrelated axis, tip of unrelated axis
    donors:tuple

def select(m,lab,ts):
    test='~音， 。\n我，君？聲~心。\n~生。聲。夢'
    check(adjacent(test)==independent(test) and [(test[c],''.join(test[i] for i in h)) for c,h in adjacent(test)]==[('音','我君'),('君','聲'),('生','聲')], 'hand parse: punctuation, comma, trailing space, empty lines, stanza reset and incomplete tail')
    pool={r:(lab==r).nonzero().flatten().tolist() for r in range(96,115)}
    row=dict(zip(m.vocab,lab.tolist()))
    choose=random.Random(12901); dr=random.Random(12902)
    main=[]; totals=Counter(); count=Counter(); allpairs=0
    for i,s in enumerate(ts):
        pairs=adjacent(s); assert pairs==independent(s)
        allpairs+=len(pairs)
        elig=[(c,h) for c,h in pairs if row[s[c]] in ROWS]
        totals.update(row[s[c]] for c,h in elig)
        if not elig: continue
        c,h=choose.choice(elig); w=ROWS.index(row[s[c]]); tok=m.id[s[c]]
        cross=dr.choice(pool[ROWS[1-w]]); same=dr.choice([a for a in pool[ROWS[w]] if a!=tok])
        a,b=dr.sample(OTHER,2)
        main.append(Slot(i,c,h,w,h[-1],(cross,same,dr.choice(pool[a]),dr.choice(pool[b]))))
        count[w]+=1
    check(len(main)==len({x.poem for x in main}),f'two parsers agree on {len(ts)} poems, {allpairs} within-stanza adjacencies; eligible cues {sum(totals.values())} (108={totals[108]} 110={totals[110]}); one/page n={len(main)} (108={count[0]} 110={count[1]})')
    for w in (0,1):
        q=[x for x in main if x.way==w]
        print(WAY[w],'actual target equals cue',sum(ts[x.poem][x.cue]==ts[x.poem][x.slot] for x in q),'cue counts',dict(Counter(ts[x.poem][x.cue] for x in q)))
    return main,pool

def matching(ts,main,m_decode):
    rng=random.Random(12904)
    def key(x,pos):
        t=ts[x.poem]
        return (t[x.cue],t[x.cue+1:x.han[0]],pos-x.cue,x.han.index(pos)+1)
    def previous(x,pos): return ts[x.poem][pos-1]
    matches=[]; extra=[]
    for w in (0,1):
        ids=[j for j,x in enumerate(main) if x.way==w]; rng.shuffle(ids)
        ends,ins=ids[:len(ids)//2],ids[len(ids)//2:]
        books=defaultdict(list)
        for j in ins:
            x=main[j]
            for pos in x.han[:-1]: books[key(x,pos)].append((j,pos))
        used=set(); n=avail=exact=0
        for e in ends:
            x=main[e]; prev=previous(x,x.slot); k=key(x,x.slot)
            opts=books.get(k,[]); avail+=bool(opts)
            opts=[(j,pos) for j,pos in opts if j not in used]
            if not opts: continue
            def priority(jp):
                j,pos=jp
                return (prev!=previous(main[j],pos),abs(x.slot-pos),rng.random())
            j,pos=min(opts,key=priority); used.add(j)
            y=replace(main[j],slot=pos,donors=x.donors)
            assert key(y,pos)==k and x.way==y.way and pos<y.han[-1] and len(y.han)>len(x.han)
            same=prev==previous(y,pos); exact+=same
            matches.append((e,len(main)+len(extra),same)); extra.append(y); n+=1
        print(f'MATCH {WAY[w]} end_pool={len(ends)} interior_pool={len(ins)} supported_before_depletion={avail} matched={n} retention={n/len(ends):.3%} strict_prev_token={exact}/{n} ({exact/n:.3%})')
    pages=main+extra
    check(len({pages[i].poem for e,j,_ in matches for i in (e,j)})==2*len(matches),f'{len(matches)} disjoint pairs, no poem reuse in matched test; cue, exact break string, lag in tokens, ordinal and donors locked')
    for w in (0,1):
        lags=Counter(pages[i].slot-pages[i].cue for i,j,_ in matches if pages[i].way==w)
        print('Matched lag histogram both arms',WAY[w],dict(sorted(lags.items())))
        e,j,same=next(z for z in matches if pages[z[0]].way==w)
        for k in (e,j):
            x=pages[k]; text=ts[x.poem]
            print(f'Example row={k} seed={BASE+x.poem} {"end" if k==e else "inside"} cue={text[x.cue]} at={x.cue} donor={m_decode(x.donors)} lag={x.slot-x.cue} ordinal={x.han.index(x.slot)+1} prefix={text[:x.slot]!r} observed suffix={text[x.slot:x.han[-1]+2]!r}')
    return pages,matches

class Occurrence:
    """Only the lookup result changes. Daughter.forward uses its original ids for scatter_add_."""
    def __init__(self,table,where,delta):
        self.table=table; self.where=where; self.delta=delta
    def __getitem__(self,ids):
        h=self.table[ids]; h[torch.arange(len(ids)),self.where]+=self.delta; return h

class Rebuild:
    def __init__(self,table,spot,vector): self.table,self.spot,self.vector=table,spot,vector
    def __getitem__(self,ids):
        h=self.table[ids]; h[:,self.spot]=self.vector; return h

def shifts(m,pages,ts):
    tok=torch.tensor([m.id[ts[x.poem][x.cue]] for x in pages]); don=torch.tensor([x.donors for x in pages])
    effect=(m.W['input.meaning'][:,96:115] @ m.W['descriptors'][96:115]).T.contiguous()
    cross=effect[don[:,0]]-effect[tok]; same=effect[don[:,1]]-effect[tok]
    rand=effect[don[:,3]]-effect[don[:,2]]
    rand=rand*(cross.norm(dim=1)/rand.norm(dim=1))[:,None]
    delta=torch.stack([torch.zeros_like(cross),cross,same,rand],dim=1)
    norm=delta.norm(dim=2)
    err=float((norm[:,1]-norm[:,3]).abs().max())
    check(err<1.e-10 and float(norm[:,1].min())>0,f'pre-RMS unrelated norms vs opposite max abs error {err:.3g}')
    return effect,tok,don,delta

def batch(m,pages,ts):
    ids=torch.nn.utils.rnn.pad_sequence([torch.tensor(m.encode(ts[x.poem][:x.slot])) for x in pages],batch_first=True,padding_value=0)
    cue=torch.tensor([x.cue for x in pages]); idx=torch.tensor([x.slot-1 for x in pages])
    assert (cue<idx).all()
    return ids,cue,idx

def forward(m,ids,cue,idx,delta,need_vocab=False):
    n,k=delta.shape[:2]; ix=torch.arange(n*k)
    tab=copy.copy(m); tab.embed=Occurrence(m.embed,cue.repeat_interleave(k),delta.flatten(0,1))
    feed=ids.repeat_interleave(k,0); last=idx.repeat_interleave(k)
    cache={} if need_vocab else None
    p=tab.forward(feed,cache=cache)[ix,last].exp()
    assert torch.equal(feed,ids.repeat_interleave(k,0))
    out=p.view(n,k,-1)
    if not need_vocab: return out
    copied=torch.zeros_like(p).scatter_add_(1,feed,cache['copy'][ix,last])
    # The forward cache gives pointer mass after the joint softmax. Undo only its final scatter.
    assert (p-copied).min()>0
    v=(p-copied); v=v/v.sum(-1,keepdim=True)
    return out,v.view_as(out)

def validate(m,ts,pages,delta):
    # Both directions and multiple instances in the exact prefix.
    def repeats(x):
        s=ts[x.poem]; return s[:x.slot].count(s[x.cue])>1
    picks=[]
    for w in (0,1):
        for rep in (False,True): picks.extend([k for k,x in enumerate(pages) if x.way==w and repeats(x)==rep][:5])
    these=[pages[j] for j in picks]; ids,cue,idx=batch(m,these,ts)
    p,v=forward(m,ids,cue,idx,delta[picks],True)
    stock=m.forward(ids)[torch.arange(len(picks)),idx].exp()
    sham=float((p[:,0]-stock).abs().max()); rec=hidden=0.; safe=True
    for i,(x,b) in enumerate(zip(these,picks)):
        orig=ids[i,x.cue]; short=ids[i:i+1,:x.slot].clone()
        for arm in (0,1,2):
            D=m.W['descriptors'][:,orig].clone()
            if arm:
                donor=x.donors[arm-1]
                D[96:115]=m.W['descriptors'][96:115,donor]
                rebuilt=m.W['input.word'][:,orig]+m.W['input.meaning']@D
                ref=copy.copy(m); ref.embed=Rebuild(m.embed,x.cue,rebuilt)
                actual=Occurrence(m.embed,torch.tensor([x.cue]),delta[b:b+1,arm])[short]
                hidden=max(hidden,float((actual[0,x.cue]-rebuilt).abs().max()))
                elsewhere=torch.arange(x.slot)!=x.cue
                safe &= torch.equal(actual[:,elsewhere],m.embed[short][:,elsewhere])
            else: ref=m
            pred=ref.forward(short)[0,-1].exp()
            rec=max(rec,float((p[i,arm]-pred).abs().max()))
    check(rec<1e-10 and sham<1e-10 and hidden<1e-10 and safe and sum(map(repeats,these))>0,
          f'lookup hook vs genuine unpadded stock and independent rebuilt descriptor (cross & same) on {len(picks)} prefixes incl {sum(map(repeats,these))} repeated cues; max raw error={rec:.3g}, zero vs stock={sham:.3g}, input error={hidden:.3g}, noncue rows exact={safe}')
    # Independent vocab readout: feed the true stock hidden path without pointer competition.
    q=copy.copy(m); old=q._scores
    def nop(h,name,index):
        z=old(h,name,index); return torch.full_like(z,-torch.inf) if name=='pointer' else z
    q._scores=nop; alt=q.forward(ids)[torch.arange(len(picks)),idx].exp()
    ve=float((v[:,0]-alt).abs().max()); check(ve<1e-10,f'vocabulary-only reconstruction vs stock pointer-off absolute error {ve:.3g}')

def groups(labels,ids,tok,don,ways,two=False):
    n=len(ids); ix=torch.arange(n)
    rows=torch.tensor(ROWS); target=torch.stack((rows[1-ways],rows[ways]),dim=1)
    mask=labels[None,None,:]==target[:,:,None]
    mask[ix,:,tok]=False; mask[ix,:,don[:,0]]=False
    if not two: mask[ix,:,don[:,1]]=False
    seen=torch.zeros(n,len(labels),dtype=torch.bool).scatter_(1,ids,True)
    assert not mask[:,:,0].any() # padding never scored
    return torch.stack((mask,mask & ~seen[:,None,:],mask & seen[:,None,:]),dim=1)

def masses(p,mask):
    # page x split x arm x (donor, original). Empty sets give exactly zero, not a pseudocount.
    total=torch.einsum('nav,nsgv->nsag',p,mask.to(TYPE))
    assert torch.allclose(total[:,0],total[:,1]+total[:,2],atol=1e-14,rtol=1e-14)
    return total

def evaluate(m,ts,pages,lab,tok,don,ways,delta):
    n=len(pages)
    data=torch.zeros(n,len(READ),len(SPLIT),len(ARM),2,dtype=TYPE)
    count=torch.zeros(n,len(SPLIT),2,dtype=torch.long); tv=torch.zeros(n,4,dtype=TYPE)
    order=sorted(range(n),key=lambda i:pages[i].slot); start=time.monotonic()
    for a in range(0,n,16):
        take=order[a:a+16]; chunk=[pages[i] for i in take]
        ids,cue,idx=batch(m,chunk,ts)
        assert torch.equal(ids[torch.arange(len(chunk)),cue],tok[take])
        raw,vocab=forward(m,ids,cue,idx,delta[take],True)
        assert (raw.sum(-1)-1).abs().max()<1e-12
        sm=raw.log(); sm[:,:,1]=-torch.inf; sm=(sm/.85).softmax(-1)
        mask=groups(lab,ids,tok[take],don[take],ways[take]); count[take]=mask.sum(-1)
        two=groups(lab,ids,tok[take],don[take],ways[take],True)
        data[take]=torch.stack([masses(raw,mask),masses(vocab,mask),masses(sm,mask),masses(raw,two)],1)
        tv[take]=(raw-raw[:,0:1]).abs().sum(2)/2
        if (a+16)%2048==0: print(f'probe pages {a+16}/{n} {time.monotonic()-start:.2f}s',flush=True)
    assert torch.equal(data[:,:3]>0,(count[:,:,None,:]>0)[:,None].expand_as(data[:,:3]))
    both=(count[:,1]>0).all(-1)
    z=data[both,:2,1].log(); z=z[:,:,:,0]-z[:,:,:,1]
    err=float((z[:,0]-z[:,1]).abs().max())
    check(err<1e-10,f'unseen log odds full vs vocabulary-only max error {err:.3g} across arms (shared normalization cancels); all batch copy IDs exact')
    print(f'probe scored {n} prefixes × 4 arms, elapsed {time.monotonic()-start:.2f}s')
    return data,count,tv

def panel(m,ts,main,lab,tok,don,ways,delta,effect,pool,data):
    rng=random.Random(12909); picks=[]
    for w in (0,1):
        ids=[i for i,x in enumerate(main) if x.way==w]
        picks.extend(rng.sample(ids,min(384,len(ids))))
    picks.sort(key=lambda i:main[i].slot)
    rows=rng.sample(list(itertools.combinations(OTHER,2)),39)
    axes=[(rng.choice(pool[a]),rng.choice(pool[b])) for a,b in rows]
    versor=torch.stack([effect[b]-effect[a] for a,b in axes]); versor/=versor.norm(dim=1,keepdim=True)
    # Fixed axis for every page; reversed if testing 110->108. Same amplitude as true edit.
    controls=[]; start=time.monotonic(); maxerr=0.
    for a in range(0,len(picks),8):
        idx=picks[a:a+8]; sub=[main[i] for i in idx]
        ids,cue,last=batch(m,sub,ts)
        mag=delta[idx,1].norm(dim=1); shifts=(mag*(1-2*ways[idx]))[:,None,None]*versor[None]
        maxerr=max(maxerr,float((shifts.norm(dim=2)-mag[:,None]).abs().max()))
        mask=groups(lab,ids,tok[idx],don[idx],ways[idx]); results=[]
        for part in shifts.split(8,dim=1):
            results.append(masses(forward(m,ids,cue,last,part),mask))
        controls.append(torch.cat(results,dim=2))
    check(maxerr<1e-10,f'coherent control projected norm max error={maxerr:.4g}; {len(axes)} axes × {len(picks)} pages took {time.monotonic()-start:.2f}s')
    masses_all=torch.cat([data[picks,0,:,:2],torch.cat(controls)],dim=2)
    return picks,axes,masses_all

def design(m,ts,lab):
    main,pool=select(m,lab,ts); pages,matches=matching(ts,main,m.decode)
    ways=torch.tensor([x.way for x in pages]); effect,tok,don,delta=shifts(m,pages,ts)
    for i,j,_ in matches:
        assert torch.equal(delta[i],delta[j])
    validate(m,ts,pages,delta)
    n=len(main); norms=delta.norm(dim=2)
    for w in (0,1):
        use=ways[:n]==w
        for k in (1,2,3):
            z=norms[:n,k][use]
            print(f'input shift {WAY[w]} {ARM[k]} L2 mean={float(z.mean()):.7f} min={float(z.min()):.7f} max={float(z.max()):.7f}')
    return main,pages,matches,ways,effect,tok,don,delta,pool
