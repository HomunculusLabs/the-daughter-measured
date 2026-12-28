"""D125. Run `dispatcher/dpy analyze.py`
in this directory. Reuses only hash-checked writer.py generation; if absent
regenerates in-process. No modified tensors are saved. Outputs per-seed totals
and output.txt; stderr is only progress and any errors.
"""
import sys
sys.dont_write_bytecode=True
import contextlib, time
from collections import defaultdict
from writer import (th, HERE, FIRST, N, T, TEMP, V, D, WT, WFILE, LOG, CELLS, CORNERS,
                    LAYERS, SWITCH, sha, load_checked, generate, retrieve, sampler, ref,
                    noise, gzip, json)
BOOT, BSEED = 3000,1252712
W=range(2,7)
A='keep_on'
STAT=HERE/'by_seed.tsv.gz'

def step(msg):print(msg,file=sys.stderr,flush=True)
def err(a,b):return float((a-b).abs().max())
def prev(x):return th.cat((th.zeros_like(x[:,:1]),x[:,:-1]),1)
def point(a):return f'{float(a[0]):.6f}'
def ci(a):
    assert a.shape==(BOOT+1,) and th.isfinite(a).all()
    return th.quantile(a[1:],th.tensor([.025,.975],dtype=D)).tolist()
def fmt(a):
    lo,hi=ci(a);return f'{float(a[0]):+.6f} [{lo:+.6f}, {hi:+.6f}]'

class Book:
    """Store additive statistics (one row per seed), then bootstrap ratios of sums."""
    def __init__(self):self.x={}
    def add(self,name,x):
        assert name not in self.x and x.shape==(N,) and th.isfinite(x).all(),name
        self.x[name]=x.double()
    def finish(self):
        keys=list(self.x); mat=th.stack(list(self.x.values()),1)
        with gzip.GzipFile(filename=str(STAT),mode='wb',mtime=0) as f:
            f.write(('seed\t'+'\t'.join(keys)+'\n').encode())
            for i,row in enumerate(mat.tolist()):f.write((str(FIRST+i)+'\t'+'\t'.join(map(str,row))+'\n').encode())
        rng=th.Generator().manual_seed(BSEED)
        ids=th.randint(N,(BOOT,N),generator=rng)
        mult=th.zeros((BOOT,N),dtype=D); mult.scatter_add_(1,ids,th.ones_like(ids,dtype=D))
        assert bool((mult.sum(1)==N).all())
        totals=th.cat((mat.sum(0,keepdim=True),mult@mat))
        self.x=dict(zip(keys,totals.T))
        print(f'by_seed.tsv.gz rows={N} columns={len(keys)} plus seed sha256 {sha(STAT)}')
        print(f'Intervals: 95% paired percentile bootstrap; {BOOT} resamples, seed {BSEED}; pooled ratios rebuilt, same seeds across cells.')
    def __call__(self,key):return self.x[key]
    def count(self,key):return int(self.x[key][0])

class Opp:
    """All indices t refer to predicting generated x[t], after reading seq[:,t].
    seq includes prompt; x excludes it. Each row contains only prefix-defined
    event targets, never conditioned on whether the draw actually hit one.
    """
    def __init__(self,seq,han):
        x=seq[:,1:]; b,n=x.shape; t=th.arange(n)
        can=th.zeros((b,n,len(W)),dtype=th.bool); rep=th.zeros_like(can)
        varied=th.zeros_like(x,dtype=th.bool); triple=th.zeros_like(varied)
        for i,w in enumerate(W):
            eq=(x[:,w:]==x[:,:-w]); first=2*w-1
            # Compare the w-1 visible pairs before the draw; the wth is unknown.
            can[:,first:,i]=eq[:,:-1].unfold(1,w-1,1).all(-1)
            rep[:,first:,i]=eq.unfold(1,w,1).all(-1)
            if n>=3*w:triple[:,3*w-1:] |= eq.unfold(1,2*w,1).all(-1)
            syll=x.unfold(1,w,1)[:,w:]
            varied[:,first:] |= rep[:,first:,i] & han[syll].all(-1) & (syll!=syll[:,:,:1]).any(-1)
        self.src=(t[:,None]+1-th.tensor(list(W))[None,:]).clamp_min(0).expand(b,n,-1)
        self.target=seq.gather(1,self.src.reshape(b,-1)).view(b,n,-1)
        assert th.equal(rep,can & (self.target==x[:,:,None]))
        self.end=rep.any(-1); self.triple=triple; self.varied=varied
        # eqid[i,j] = same target from widths i and j. Prefer extension,
        # then lowest qualifying width; keep all qualifying slots for aligned C.
        eqid=self.target[:,:,:,None]==self.target[:,:,None,:]
        ext=prev(rep); assert not bool((ext & ~can).any())
        start=can & ~(eqid & ext[:,:,None,:]).any(-1)
        self.aligned={'S':start,'E':ext}; self.unique={}; self.hit={}; self.available={}
        for kind,mask in self.aligned.items():
            distinct=mask & ~(eqid.tril(-1) & mask[:,:,None,:]).any(-1)
            self.unique[kind]=distinct; self.hit[kind]=(distinct & (self.target==x[:,:,None])).any(-1)
            self.available[kind]=distinct.any(-1)
        assert not bool((self.hit['S'] & self.hit['E']).any())
        assert th.equal(self.hit['S']|self.hit['E'],self.end)
        assert th.equal(self.available['E'],prev(self.end))
        self.adj=prev(self.end)&self.end
        assert (self.hit['E']<=self.adj).all() and (triple<=self.end).all()
    def literal(self,seq,n):
        # Independent brute append over every possible character seen so far.
        # Future-containing variants cannot define a repeat of a known block.
        def square(y):return {w for w in W if len(y)>=2*w and y[-2*w:-w]==y[-w:]}
        for b,row in enumerate(seq[:n,1:].tolist()):
            for t,ch in enumerate(row):
                y=row[:t]; old=square(y); q={'S':set(),'E':set()}
                for v in set(y):
                    widths=square(y+[v])
                    if widths:q['E' if widths&old else 'S'].add(v)
                for k in q:
                    vs=self.target[b,t][self.unique[k][b,t]].tolist()
                    assert sorted(vs)==sorted(q[k]) and bool(self.hit[k][b,t])==(ch in q[k])
                assert bool(self.end[b,t])==bool(square(y+[ch]))

def events(m,rows,book):
    han=th.tensor([len(v)==1 and '\u4e00'<=v<='\u9fff' for v in m.vocab]); print('Han control: U+4E00..U+9FFF, nonconstant, alphabet size',int(han.sum()))
    toys=['ABABABABABAB','AAAAAAAAAAAA','ABCABCABCABC','ABCDEFABCDEF','ABCDEABCDEAB','ABACABACABAC','ABABACABABAC','ABCDEFGHIJKL']
    sample=th.tensor([[0]+[ord(c) for c in y] for y in toys]); op=Opp(sample,han);op.literal(sample,len(sample))
    for i,y in enumerate(toys):
        labels=''.join('E' if e else 'S' if s else '.' for s,e in zip(op.hit['S'][i],op.hit['E'][i]))
        print('literal',y,labels)
        if i==0:assert labels=='...SEEEEEEEE'
        if i==7:assert labels=='............'
    out={}
    for c in CELLS:
        op=Opp(rows[c],han); op.literal(rows[c],8)
        if c in CORNERS:out[c]=op
        for k,mat in dict(total=op.end,S=op.hit['S'],E=op.hit['E'],So=op.available['S'],Eo=op.available['E'],
                          any=op.end.any(1,keepdim=True),adj=op.adj,han=op.varied,triple=op.triple,
                          end80=op.end[:,-1:],multiS=op.unique['S'].sum(-1)>1,bothSE=op.available['S']&op.available['E']).items():
            book.add(c+'.'+k,mat.sum(-1))
    print('literal opportunity brute-force controls PASS for toys and first 8 per cell; complete partition checked on all endpoints')
    return out

def fixed(m,rows,ops,book):
    """On common pages, use official forward with named-layer score hook. For
    the off counterfactual the normalized vocabulary is exact because pointer
    slots occur only in the last softmax. Check it against explicit masking.
    """
    worst=0.; replays=0; offcheck=0
    for hist in CORNERS:
        step('fixed history '+hist); op=ops[hist]; seq=rows[hist]
        hs=list(LAYERS) if hist==A else ['keep','both']
        sums=defaultdict(list)
        for lo in range(0,N,32):
            sl=slice(lo,lo+32); inp=seq[sl,:-1]; tar=op.target[sl]; src=op.src[sl]; tmp={}
            for h in hs:
                tap={}; cache={}; model=ref(m,h+'_on',tap=tap)
                p=model.forward(inp,cache).exp(); c=cache['copy']; g=c.sum(-1)
                assert bool(((g>0)&(g<1)).all()) and not c.triu(1).any()
                v=(tap['x']@m.unembed.T+m.W['bias'][:T]).softmax(-1)
                cv=th.zeros_like(v).scatter_add_(2,inp[:,None,:].expand_as(c),c)
                vm=(1-g[:,:,None])*v
                pon=sampler(p); poff=sampler(v)
                worst=max(worst,err(p,vm+cv),err(pon,sampler(vm+cv)))
                if lo==0:
                    alt=ref(m,h+'_off').forward(inp).exp();worst=max(worst,err(v,alt),err(poff,sampler(alt)))
                    offcheck+=inp.numel()
                if hist.split('_')[0]==h:
                    pred=pon if hist.endswith('_on') else poff
                    replay=(pred/noise(range(FIRST+lo,FIRST+lo+len(inp)))).argmax(-1)
                    assert th.equal(replay,seq[sl,1:]); replays+=replay.numel()
                for k in ['S','E']:
                    mask=op.unique[k][sl]; avail=op.available[k][sl]
                    def mass(z):return (z.gather(2,tar)*mask).sum(-1)
                    v0=mass(v); copy=mass(cv); route=copy/g; joint=mass(vm)
                    aligned=(c.gather(2,src)*op.aligned[k][sl]).sum(-1)
                    worst=max(worst,err(mass(p),joint+copy))
                    assert (aligned<=copy+1e-12).all() and (route<=1+1e-12).all()
                    tmp[h,k]=(g,route)
                    for field,x in dict(V=joint,C=copy,align=aligned,raw=mass(p),floor=v0,g=g*avail,r=route,on=mass(pon),off=mass(poff)).items():
                        sums[h+'.'+k+'.'+field].append(x.sum(1))
            for k in ['S','E']:
                g0,r0=tmp['keep',k];g1,r1=tmp['both',k]
                dxg=(g1-g0)*.5*(r0+r1);dxr=(r1-r0)*.5*(g0+g1)
                worst=max(worst,err(dxg+dxr,g1*r1-g0*r0))
                sums['split.'+k+'.gate'].append(dxg.sum(1)); sums['split.'+k+'.route'].append(dxr.sum(1))
        for key,parts in sums.items():book.add('f.'+hist+'.'+key,th.cat(parts))
    print(f'fixed identity checks max_abs={worst:.3g}; explicit pointer-off rows={offcheck}; corner free choices replayed by full forward={replays}')
    assert worst<1e-9 and replays==N*T*len(CORNERS)

def blocks(m,seq,book):
    """Force exactly two more copies of the current suffix to get the exact
    probabilities of the second and third full blocks, not sampled hit rates."""
    origin=40; counts=th.zeros(N,dtype=D); sums=defaultdict(lambda:th.zeros(N,dtype=D)); mx=0.
    for w in W:
        step(f'full block w={w}'); prefix=seq[:,:origin+1]; x=prefix[:,-w:]
        valid=prefix[:,-w-1]!=x[:,-1]
        for d in range(1,w):
            if w%d==0:valid &= ~(x[:,d:]==x[:,:-d]).all(1)
        counts+=valid; ids=valid.nonzero().flatten(); print(f'blocks w={w} eligible={len(ids)}')
        for ix in ids.split(32):
            labels=th.cat((x[ix],x[ix]),1); test=th.cat((prefix[ix],labels[:,:-1]),1)
            for h in LAYERS:
                tap={}; z=ref(m,h+'_on',tap=tap); p=z.forward(test)[:,origin:].exp()
                v=(tap['x'][:,origin:]@m.unembed.T+m.W['bias'][origin:test.size(1)]).softmax(-1)
                for s,q in [('on',sampler(p)),('off',sampler(v))]:
                    probs=q.gather(2,labels[:,:,None]).squeeze(-1)
                    assert probs.shape==(len(ix),2*w)
                    if ix[0]==ids[0]:
                        direct=ref(m,h+'_'+s).forward(prefix[ix[:1]])[:,-1].exp()
                        mx=max(mx,err(q[:1,0],sampler(direct)))
                    for k,arr in dict(begin2=probs[:,0],whole2=probs[:,:w].prod(1),begin3=probs[:,w],whole3=probs[:,w:].prod(1)).items():
                        sums[h+'_'+s+'.'+k][ix]+=arr
    assert mx<1e-9
    print(f'block prefix check vs unforced forward max_abs={mx:.3g} after {origin} generated symbols eligible={int(counts.sum())}')
    book.add('blocks.count',counts)
    for k,x in sums.items():book.add('blocks.'+k,x)

def free_report(b):
    print('\n[FREE] Widths 2..6, prompt excluded, overlaps retained, one vote per endpoint. S=start (complete the first pair); E=extend the same period.')
    print('counts: arm total S E Sopp Eopp poemsWithAny atDraw80 multipleSchoices bothTypesOffered')
    for c in CELLS:print(c,*(b.count(c+'.'+k) for k in ['total','S','E','So','Eo','any','end80','multiS','bothSE']))
    def free(c,k):
        get=lambda a:b(c+'.'+a)
        if k=='length':return get('total')/get('S')
        if k=='starts':return get('S')/N
        if k=='any':return get(k)/N
        if k in ['qS','qE']:return get(k[1])/get(k[1]+'o')
        return get(k)/(N*T)
    fields='total S E any starts length So qS Eo qE adj triple han'.split()
    print('fractions except starts=starts/poem length=endpoints/start, qS qE are conditional, So Eo are offered/step')
    print('arm',*fields)
    for c in CELLS:print(c,*(point(free(c,k)) for k in fields))
    def delta(s,k,h='both'):return free(h+'_'+s,k)-free('keep_'+s,k)
    changes={}
    for s in SWITCH:
        print('free changes vs keep:',s,'joint and single layer; nonadd=joint−L0−L1')
        for k in fields:
            d=delta(s,k); l=delta(s,k,'L0'); r=delta(s,k,'L1')
            print(k,'both',fmt(d),'L0',fmt(l),'L1',fmt(r),'nonadd',fmt(d-l-r))
        a='keep_'+s;y='both_'+s
        inc=delta(s,'S')*(free(a,'length')+free(y,'length'))/2
        length=delta(s,'length')*(free(a,'S')+free(y,'S'))/2
        assert err(inc+length,delta(s,'total'))<1e-10
        print('symmetric per-step changes from starts',fmt(inc),'from endpoints/start',fmt(length))
        print('same-period extension gain minus start gain',fmt(delta(s,'E')-delta(s,'S')))
        print('fraction extra endpoints E',fmt(delta(s,'E')/delta(s,'total')) if (delta(s,'total')>0).all() else 'unstable denominator')
        changes[s]=delta(s,'total')
    print('interaction (change on minus change off)')
    for k in fields:print(k,fmt(delta('on',k)-delta('off',k)))
    if (changes['on']>0).all():
        print('fraction of endpoint change surviving off',fmt(changes['off']/changes['on']))
        print('fraction of endpoint change lost off',fmt(1-changes['off']/changes['on']))
    print('layer contrast L0 minus L1 (on)',fmt(delta('on','total','L0')-delta('on','total','L1')))
    print('layer contrast L0 minus L1 (off)',fmt(delta('off','total','L0')-delta('off','total','L1')))
    return {'A':[changes['on']-.040], 'B':[.20*changes['on']-changes['off'].abs()], 'C':[delta('on','E')-delta('on','S')]}

def fixed_report(b):
    print('\n[FIXED] pooled per opportunity, before observing the draw; V,C=joint raw mass, align=immediate slots subset of C; raw=V+C, floor=normalized vocab; g=gate r=route; on/off=draw after mask and temperature')
    fields='V C align raw floor g r on off'.split(); margins=[]
    for hist in CORNERS:
        for k in ['S','E']:
            den=b(hist+'.'+k+'o'); hs=LAYERS if hist==A else ('keep','both')
            print(f'history={hist} {k} n={int(den[0])} seeds represented={b.count(hist+"."+k+"contrib")}')
            def f(h,u):return b('f.'+hist+'.'+h+'.'+k+'.'+u)/den
            def d(u):return f('both',u)-f('keep',u)
            print('read',*fields)
            for h in hs:
                print(h,*(point(f(h,u)) for u in fields))
                assert err(f(h,'V')+f(h,'C'),f(h,'raw'))<1e-10
            print('joint change by field:')
            for u in fields:print(u,fmt(d(u)))
            print('C minus V change',fmt(d('C')-d('V')),'on minus off change',fmt(d('on')-d('off')))
            gate,route=(b('f.'+hist+'.split.'+k+'.'+q)/den for q in ('gate','route'))
            print('midpoint change in C via gate',fmt(gate),'via route',fmt(route),'other than aligned',fmt(d('C')-d('align')))
            assert err(gate+route,d('C'))<1e-10
            if hist==A:
                for h in ('L0','L1'):
                    print(h,'minus keep',*(u+' '+fmt(f(h,u)-f('keep',u)) for u in ('V','C','on','off')))
                if k=='E':margins=[d('on'),d('C'),d('C')-d('V')]
    print('\n[STANDARDIZATION] expected events per generated step across ALL prefixes; H=history source; compare readouts on each H. Observed fractions need not equal their conditional expectations averaged over the sample.')
    for s in SWITCH:
        a='keep_'+s; y='both_'+s
        for label,ks in [('total','SE'),('S','S'),('E','E')]:
            def rate(hist,h):return sum(b('f.'+hist+'.'+h+'.'+k+'.'+s) for k in ks)/(N*T)
            aa,ay,ya,yy=rate(a,'keep'),rate(a,'both'),rate(y,'keep'),rate(y,'both')
            direct=(ay-aa+yy-ya)*.5; feedback=(ya-aa+yy-ay)*.5
            assert err(direct+feedback,yy-aa)<1e-10
            print(s,label,'Hkeep[Rkeep,Rboth]',point(aa),point(ay),'Hboth[Rkeep,Rboth]',point(ya),point(yy))
            print('own change',fmt(yy-aa),'direct',fmt(direct),'history',fmt(feedback))
            print('observed minus expected, keep',fmt(b(a+'.'+label)/(N*T)-aa),'both',fmt(b(y+'.'+label)/(N*T)-yy))
    return {'D':margins}

def block_report(b):
    print('\n[FORCED] common stock-on histories; equally weighted eligible (seed,width); second and forced-third first token and full sequence')
    def f(c,k):return b('blocks.'+c+'.'+k)/b('blocks.count')
    fields='begin2 whole2 begin3 whole3'.split(); print('arm',*fields)
    for c in CELLS:print(c,*(point(f(c,k)) for k in fields))
    for s in SWITCH:
        for k in fields:print(s,k,'both vs keep',fmt(f('both_'+s,k)-f('keep_'+s,k)))

def verdict(margins):
    print('\n[VERDICT] All registered margins require lower 95% endpoint > 0')
    names={'A':['D_on minus 0.040'],'B':['0.20 D_on minus abs(D_off)'],'C':['extension gain minus start gain on'],'D':['stock extension on','stock extension C','stock extension C minus V']}
    wins=0
    for call,tests in margins.items():
        assert len(tests)==len(names[call]);passed=all(ci(a)[0]>0 for a in tests);wins+=int(passed)
        for tag,a in zip(names[call],tests):print(call,tag,fmt(a))
        print(call,'PASS' if passed else 'MISS')
    print('D125',('SUPPORTED' if wins==4 else 'PARTIALLY SUPPORTED' if wins else 'REFUTED'),f'{wins}/4')

@th.inference_mode()
def main():
    start=time.monotonic();m=load_checked()
    if not LOG.exists():generate(m)
    pages=retrieve(m);reg=sha('PREREG.md'); code=sha(__file__)
    print('D125 following D77. New sample, original weights. Analysis SHA256',code)
    print('analysis start SHA256',sha(WFILE),'daughter.py sha256',sha(PathOfSource()))
    print(LOG.read_text(),end='')
    print('Prior planning only, D77: 0.039539 to 0.110889; 2048-seed change interval [+0.065020, +0.077594].')
    print('Projected half-width',(.077594-.065020)/2*(2048/N)**.5,'expected stock endpoints',N*T*.039539)
    b=Book();ops=events(m,pages,b)
    for c in CORNERS:
        for k in ['S','E']:b.add(c+'.'+k+'contrib',ops[c].available[k].any(1))
    fixed(m,pages,ops,b);blocks(m,pages[A],b);b.finish()
    margins=free_report(b);margins.update(fixed_report(b));block_report(b);verdict(margins)
    poem=m.generate('~',T,temperature=TEMP,seed=20261227)
    (HERE/'poem.txt').write_text(poem+'\n',encoding='utf8')
    print('Stock ritual outside sample seed=20261227',json.dumps(poem,ensure_ascii=False))
    print('analysis end weight SHA256',sha(WFILE),'PREREG.md SHA256',sha('PREREG.md'))
    assert sha(WFILE)==WT and sha('PREREG.md')==reg and sha(__file__)==code
    print('D125 integrity gates PASS, weights and registration unchanged.')
    step(f'analysis complete {time.monotonic()-start:.1f}s')

def PathOfSource():return WFILE.parents[2]/'daughter.py'

if __name__=='__main__':
    with (HERE/'output.txt').open('w',encoding='utf8',buffering=1) as f, contextlib.redirect_stdout(f):main()
