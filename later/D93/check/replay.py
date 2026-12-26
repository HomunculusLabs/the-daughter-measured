"""D93-v: causal full-page rescoring from stock weights; no D93 module imports.
Run through dpy. Reproduce ancestral paths by checking every next categorical draw
against the distribution for its causal prefix, starting at the last prompt token.
"""
import sys
sys.dont_write_bytecode=True
from pathlib import Path
import csv, gzip, hashlib, json, os, time
sys.path.insert(0,str(Path.cwd().parents[1]))
from tools.common import load, WDIR
import torch as t

torch=t
t.set_num_threads(1); t.set_num_interop_threads(1); t.set_default_dtype(t.float64)
t.set_grad_enabled(False)
D=Path('../20261225-burn-D93')
WEIGHT=Path(WDIR)/'model.safetensors'
SHA='7a1e5c2a1074104870392f6f1f6995eb4e647aa276b9835d286857a66c36ba90'
F='~S ~初S ~S天 ~S的 ~S。 ~S天。 ~S又來了。 ~又是S天。'.split()
S='春夏秋冬'; LISTS='花桃蝶草暖 荷螢 葉黃落霜 雪寒冷'.split(); SYM=''.join(LISTS)+S
ARMS=['STOCK','BAN','OFF','BARE']; n=128; N=n*len(F); T=80; tau=.85
A=13; H=len(SYM); K=64

def hashfile(f): return hashlib.sha256(f.read_bytes()).hexdigest()
def log(*args):
    print(*args, flush=True)
    with open('replay.log','a') as fd: print(*args,file=fd)
def seed(b): return 93000001+(b//n)*512+b%n
def draw(p,k):
    return t.multinomial(p,1,generator=t.Generator().manual_seed(k)).squeeze(-1)

def check():
    start=time.monotonic(); Path('replay.log').write_text('')
    log('D93-v replay.py start:',time.strftime('%F %T %z'),'dpy CPU nice',os.nice(0),'torch',t.__version__,'threads',t.get_num_threads())
    log('sha256 PREREG.md',hashfile(Path('PREREG.md')),'replay.py',hashfile(Path('replay.py')))
    log('sha256 before',hashfile(WEIGHT)); assert hashfile(WEIGHT)==SHA
    info=json.loads((D/'sampling.json').read_text()); assert info['n']==int((D/'sample_n.txt').read_text())==n
    assert SHA==info['weights']==info['after']
    assert info['model']==hashfile(Path(WDIR).parents[1]/'daughter.py') and info['config']==hashfile(Path(WDIR)/'config.json')
    assert hashfile(D/'generate.py')==info['source']
    m=load(threads=1); assert m.embed.dtype==t.float64 and m.embed.device.type=='cpu' and t.get_num_threads()==1
    assert m.id['＊']==1 and m.id['~']==0 and len(m.vocab)==384
    assert len(set(SYM))==H and all(x in m.id for x in SYM)
    for f in F: assert len(f)+T<=m.c['period'] and set(f).isdisjoint(SYM)
    assert len(set(map(seed,range(N))))==N
    log('Design:',len(F),'frames:',*F,'; season names',S,'; target lists',*LISTS,'; arms',*ARMS)
    log(n,'per frame with seed=93000001+512*f+j;',N,'seeds,',N*4,'per seasonal arm, bare',N,'total paths',N*A,'steps/path',T,'temperature',tau,'generated steps',N*A*T)
    ids=t.tensor(m.encode(SYM)); owner=t.tensor(m.encode(''.join(c*len(w) for c,w in zip(S,LISTS))+S))
    allx=t.empty(N,A,T,dtype=t.long); late_text=t.empty(N,A,H)
    with gzip.open(D/'continuations.jsonl.gz','rt') as texts, gzip.open(D/'late-blocks.tsv.gz','rt') as blocks:
        tab=csv.DictReader(blocks,delimiter='\t')
        assert tab.fieldnames==['seed','frame','arm','cue']+['expected_'+v for v in SYM]
        for b in range(N):
            for a in range(A):
                rec=json.loads(next(texts)); row=next(tab); f=b//n; s=S[a%4] if a<12 else ''; mode=ARMS[a//4]
                p=F[f].replace('S',s) if s else '~'; text=rec['continuation']
                expect=(seed(b),f,mode,s)
                assert expect==(int(row['seed']),int(row['frame']),row['arm'],row['cue'])
                assert expect==(rec['seed'],rec['frame'],rec['arm'],rec['cue']) and p==rec['prompt']
                assert len(text)==T and 1 not in m.encode(p+text) and (not s or p.count(s)==1)
                assert m.decode(m.encode(p+text))==p+text
                assert mode!='BAN' or set(text).isdisjoint(S)
                allx[b,a]=t.tensor(m.encode(text)); late_text[b,a]=t.tensor([float(row['expected_'+v]) for v in SYM])
        assert not next(texts,None) and not next(tab,None)
    assert t.isfinite(late_text).all() and late_text.min()>=0 and (late_text[:,4:8,-4:]==0).all()
    saved=t.empty(N,A,10,H)
    for j in [0,64]:
        file=D/f'part-{j:03}.pt'; assert hashfile(file)==info['parts'][file.name]
        origin=t.load(file,map_location='cpu',weights_only=True)
        assert origin['j']==j and origin['source']==info['source']
        assert t.equal(origin['paths'],allx.view(8,n,A,T)[:,j:j+64])
        saved.view(8,n,A,10,H)[:,j:j+64]=origin['stats']
    assert t.equal(saved[:,:,4]+saved[:,:,5],late_text)
    log('PASS all path labels, IDs, order, match to parts, masks, prompt disjointness, TSV agreement with cached 41–80 per-marker expected counts.')
    # Read final normalized hidden state before pointer scoring WITHOUT modifying
    # scores. OFF calculated directly from unembedding + bias, not a logit mask.
    scores=m._scores; hidden=[]
    def tap(x,name,i):
        if name=='pointer': hidden.append(x)
        return scores(x,name,i)
    def calc(page,off=False):
        hidden.clear(); z=m.forward(page)[:,-T:]
        assert len(hidden)==1
        if off:
            x=hidden.pop()[:,-T:]
            v=x @ m.unembed.T + m.W['bias'][page.shape[1]-T:page.shape[1]]
            v[:,:,1]=-t.inf
            return z,(v/tau).softmax(-1)
        hidden.clear(); return z,None
    # Before tap, test defaults using the same 32 within-sample prompts/seeds
    # checked by the author, plus the out-of-cohort bare seed and ritual poem.
    assert m.generate('~',T,tau,20261225)+'\n'==(D/'poem.txt').read_text()
    assert hashfile(D/'poem.txt')==info['poem']
    log('PASS ritual 20261225 exactly stock; elapsed %.1fs'%(time.monotonic()-start))
    # Registered preflight and archive subset are also tested inside the replay below.
    m._scores=tap
    derived=t.empty_like(saved); fixed=t.empty(2,len(F),K,4,3,H)
    maxerr=0.; maxlate=0.; sampleerr=0.; exact=0; arch=0; pilot=0
    bare_q=t.empty(N,T,H)
    def calcstats(q,x):
        # Independent first-use test: each late candidate is new iff the
        # earliest matching position in the generated sequence is not earlier.
        pos=t.arange(T); late=pos[40:]; hits=(x[...,None]==ids)
        first=t.where(hits,pos[None,:,None],T).amin(dim=1)
        opening=t.where(x==m.id['~'],pos,T).amin(dim=1)
        y=q[:,40:]; prev=x[:,39:-1,None]
        extra=[late[None,:,None]<=first[:,None],late[None,:,None]>opening[:,None,None],
               (prev==ids[-4:]).any(-1,keepdim=True),prev==owner]
        return t.stack([v.sum(1) for v in q.split([1,7,12,20,20,20],dim=1)]+[t.where(k,y,0.).sum(1) for k in extra],dim=1)
    def replay(q,b,a):
        nonlocal exact,arch,pilot
        val=draw(q,seed(b)); assert t.equal(val,allx[b,a]),(b,a,(val!=allx[b,a]).nonzero())
        exact+=1
        f=b//n
        if b%n in {0,(17*f+11)%n}:
            gen=t.Generator().manual_seed(seed(b))
            check=t.stack([t.multinomial(dist,1,generator=gen)[0] for dist in q])
            assert t.equal(check,val)
            if b%n==(17*f+11)%n: arch+=1
        if a<12 and b%n==19+a%4: pilot+=1
    # Full stock bare controls.
    for j in range(0,N,16):
        x=allx[j:j+16,12]; page=t.cat((t.zeros(len(x),1,dtype=t.long),x[:,:-1]),1)
        z,_=calc(page); z[:,:,1]=-t.inf; q=(z/tau).softmax(2)
        for r in range(len(q)): replay(q[r],j+r,12)
        bare_q[j:j+len(q)]=q[:,:,ids]
        derived[j:j+len(q),12]=calcstats(q[:,:,ids],x)
    log('PASS all bare draws from full forward;',exact,'paths; elapsed %.1fs'%(time.monotonic()-start))
    for f,frame in enumerate(F):
        P=t.tensor([m.encode(frame.replace('S',s)) for s in S]); L=P.shape[1]
        for j in range(0,n,2):
            b0=f*n+j
            # Score whole causal pages; input includes prompt and 79 written tokens.
            x=allx[b0:b0+2,:12].reshape(-1,T); prm=P.repeat(6,1)
            if j<K:
                bare=allx[b0:b0+2,12].repeat_interleave(4,dim=0)
                inp=t.cat([x,bare]); prm=t.cat((prm,P.repeat(2,1)))
            else: inp=x
            page=t.cat([prm,inp[:,:-1]],dim=1); z,v=calc(page,True)
            z[:,:,1]=-t.inf
            for h in (4,16): z[h:h+4,:,ids[-4:]]=-t.inf
            q=(z/tau).softmax(-1)
            for h in (8,20): q[h:h+4]=v[h:h+4]
            assert t.isfinite(q).all() and (q.sum(2)-1.).abs().max()<1e-12
            for r in range(24): replay(q[r],b0+r//12,r%12)
            derived[b0:b0+2,:12]=calcstats(q[:24,:,ids],x).view(2,12,10,H)
            if j<K:
                for k,probs in enumerate((q[24:],v[24:])):
                    u=probs[:,:,ids].reshape(2,4,T,H)
                    fixed[k,f,j:j+2]=t.stack((u[:,:,0],u[:,:,1:8].sum(2),u[:,:,40:].sum(2)),dim=2)
        bs=slice(f*n,(f+1)*n)
        err=(derived[bs]-saved[bs]).abs().max().item(); assert err<1e-9
        maxerr=max(maxerr,err)
        err=(derived[bs,:,4:6].sum(2)-late_text[bs]).abs().max().item(); assert err<1e-9
        maxlate=max(maxlate,err)
        k=f*n+(17*f+11)%n
        sampleerr=max(sampleerr,(derived[k,:,4:6].sum(-2)-late_text[k]).abs().max().item())
        log('PASS full replay, fixed pages and cached stats frame',f,frame,'paths so far',exact,'elapsed %.1fs'%(time.monotonic()-start))
    for k,a in enumerate((0,8)):
        assert (fixed[k,:,:,:,0]-derived[:,a:a+4,0].reshape(8,n,4,H)[:,:K]).abs().max()<1e-9
    assert exact==N*A and arch==104 and pilot==96
    log('PASS independent full-page multinomial replay',str(exact)+'/'+str(N*A), 'paths;',exact*T,'tokens. Includes 104/104 author spot checks and first seed per frame/condition via token-at-a-time RNG.')
    log('PASS max abs errors: cached bins, first use, ~ and predecessor summaries',format(maxerr,'.8g'),'; late TSV',format(maxlate,'.8g'),'; original spot subset',format(sampleerr,'.8g'))
    log('PASS fixed pages',K,'bare tails per frame per season, both stock and vocab-only; step 1 matches ordinary prompts')
    # Save only independently recomputed summaries, not model parameters.
    t.save(dict(vals=derived,fixed=fixed,alphabet=SYM), 'recomputed.pt')
    log('Saved recomputed.pt:',hashfile(Path('recomputed.pt')))
    m._scores=scores
    stock=0
    for f,frame in enumerate(F):
        for a,s in enumerate(S):
            b=f*n+19+a; p=frame.replace('S',s)
            assert m.generate(p,T,tau,seed(b))==p+m.decode(allx[b,a].tolist()); stock+=1
    # Bare preflight seed lies beyond the archive. Regenerate it and check the same seed via forward replay.
    key=93000001+len(F)*512+19; poem=m.generate('~',T,tau,key)
    l=m.forward(t.tensor([m.encode(poem[:-1])]))[0]; l[:,1]=-t.inf
    assert m.decode(draw((l/tau).softmax(-1),key).tolist())==poem[1:]; stock+=1
    assert stock==sum(z['same'] for z in info['preflight'])==33
    assert all(z['maxerr']<1e-9 for z in info['preflight'])
    log('PASS',str(stock)+'/33 stock generate references (32 vs archival paths; extra bare vs full forward and preflight metadata; original bare cache not retained).')
    log('sha256 after',hashfile(WEIGHT)); assert hashfile(WEIGHT)==SHA
    log('END REPLAY PASS elapsed %.1fs'%(time.monotonic()-start))
if __name__=='__main__': check()
