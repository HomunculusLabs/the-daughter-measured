"""D91-v, independent rerun from stock code. dpy verify.py; dpy nulls.py."""
import sys
sys.dont_write_bytecode=True
from pathlib import Path
import csv,gzip,hashlib,json,os,time,copy,math
from datetime import datetime
here=Path(__file__).resolve().parent
assert here==Path.cwd()
src=here.parent/'20261225-burn-D91'
sys.path.insert(0,str(here.parents[1]))
from tools.common import load,WDIR
import torch as t
t.set_num_threads(1); t.set_num_interop_threads(1); t.set_grad_enabled(False)
t.set_default_dtype(t.float64)
start=time.monotonic()
dst=open('output.txt','a',encoding='utf8',buffering=1)
def log(*x): print(*x,file=dst,flush=True)
def stamp(*x):
    line=f'{datetime.now().astimezone().isoformat(timespec="seconds")} real={time.monotonic()-start:.2f}s cpu={time.process_time():.2f}s'
    log(line,*x); print(line,*x,flush=True)
def sha(file): return hashlib.sha256(Path(file).read_bytes()).hexdigest()
def gate(msg):
    digest=sha(Path(WDIR)/'model.safetensors'); log(msg,'weights sha256',digest,'PREREG.md',sha('PREREG.md'))
    assert digest=='7a1e5c2a1074104870392f6f1f6995eb4e647aa276b9835d286857a66c36ba90'
    assert sha('PREREG.md')=='211948500d4421c37a47905334bdc294b569ccc17b161b9980401a839737cef5'
stamp('D91-v',sys.argv[0],sha(sys.argv[0]))
gate('start')
m=load(threads=1)
E=m.embed; W=m.W; I,Y=m.encode('我你'); pair=[I,Y]
assert E.device.type=='cpu' and t.get_num_threads()==1 and E.dtype==t.float64
log('CPU',t.__version__,'threads',t.get_num_threads(),'nice',os.nice(0),E.dtype)
core='妳你她我他汝吾們'
first=91000001
labels=['stock','plus','minus','half+','half-']
def gen(s): return t.Generator().manual_seed(s)
def norm(a): return a/t.linalg.vector_norm(a)
def pcs(chars):
    x=E[m.encode(chars)]; x=x-x.mean(0)
    eig,u=t.linalg.eigh(x@x.T)
    return norm(x.T@u[:,-1]),norm(x.T@u[:,-2]),eig[-2]/eig.sum(),x
pc1,v,share,X=pcs(core)
pc1*=t.sign(X[3]@pc1); v*=t.sign(X[3]@v)
delta=E[I]-E[Y]; g=delta@v; role=g*v
pts=X@v; margin=(pts[[3,6]].min()-pts[[1,0,5]].max())/(pts.max()-pts.min())
arch=norm(E[m.id['吾']]-E[m.id['汝']]); modern=norm(E[I]-E[m.encode('你妳')].mean(0))
log('D03 PC2',core,'scores',' '.join(f'{j:+.5f}' for j in pts))
log(f'D03 PC2 {100*share:.1f}% margin {margin:.3f} transfer {arch@modern:.3f}, gap={g:.6f} dose=0.25 gap={g/4:.6f}, half={g/8:.6f} PC1 positive 我 {X[3]@pc1:.6f}')
assert g>0 and f'{share*100:.1f} {margin:.3f} {arch@modern:.3f}'=='24.4 0.746 0.582'
tag=(W['descriptors'][2:4,I]-W['descriptors'][2:4,Y])@W['input.meaning'][:,2:4].T
word=W['input.word'][:,I]-W['input.word'][:,Y]
log('rows 2/3 我 你',W['descriptors'][2:4,pair].tolist())
def rows(path):
    with (src/path).open(encoding='utf8') as f: return list(csv.DictReader(f,delimiter='\t'))
r=rows('per_seed.tsv')
assert [int(o['seed']) for o in r]==list(range(first,first+1024))
records={key:[] for key in labels}
with gzip.open(src/'poems.jsonl.gz','rt',encoding='utf8') as f:
    for l in f:
        label,seed,line=json.loads(l)
        assert seed==first+len(records[label]) and len(line)==81 and line[0]=='~'
        ids=m.encode(line); assert 1 not in ids and m.decode(ids)==line
        records[label].append(ids)
assert all(len(z)==1024 for z in records.values())
records={k:t.tensor(z) for k,z in records.items()}
fixed=records['stock'][:256,:80]
back=records['stock'][:256,:25]
def tab(key): return E+dict(zip(labels,[0,.25,-.25,.125,-.125]))[key]*role
class SinglePosition:
    def __init__(self,pos,change): self.pos=pos; self.change=change
    def __getitem__(self,keys):
        emb=E[keys]; emb[t.arange(len(keys)),self.pos]+=self.change
        return emb

def predict(ids,table,off=False):
    # Run original Daughter.forward with a position-specific table where necessary.
    obj=copy.copy(m); obj.embed=table
    if off:
        def suppress(x,name,index):
            if name=='pointer': return t.full((len(ids),ids.size(1),ids.size(1)),-t.inf)
            return m._scores(x,name,index)
        obj._scores=suppress
    logits=obj.forward(ids); logits[:,:,1]=-t.inf
    return t.softmax(logits/0.85,dim=2)
def matrix(ids,table,off=False): return t.cat([predict(sl,table,off) for sl in ids.split(16)])
def fixedpair(ids,table): return t.cat([predict(sl,table)[:,:,pair].sum(1) for sl in ids.split(16)])
def ratio(x): return 100*x[...,0]/(x[...,0]+x[...,1])
def pct(x): return ratio(x.sum(0))
def D(p,n): return pct(p)-pct(n)
def interval(x): return t.quantile(x,t.tensor([.025,.975])).tolist()
def ab(stage,values,seed):
    n=len(values['stock']); p,q=values['plus'],values['minus']; z=values['stock']
    for label in labels:
        h=values[label]; tot=h.sum(0)
        if label in labels[:3]:
            chk=t.tensor([[float(o[f'{stage}_{label}_{ch}']) for ch in '我你'] for o in r[:n]])
            err=(h-chk).abs().max(); log(stage,label,'per_seed max abs',float(err))
            assert err<1e-9 and (stage!='B' or t.equal(h,chk))
        log(f'{stage} {label} n={n} 我={h[:,0].mean():.4f} 你={h[:,1].mean():.4f} pct={pct(h):.3f}% pair={tot.sum()/n:.4f} totals={tot.tolist()}')
    # A common seed resample, aggregated via bootstrap multiplicity matrices.
    idx=t.randint(n,(2000,n),generator=gen(seed)); w=t.zeros((2000,n)).scatter_add_(1,idx,t.ones(idx.shape))
    lo,hi=interval(ratio(w@p)-ratio(w@q)); ret=min(p.sum(),q.sum())/z.sum()
    d=D(p,q); small=D(p[:96],q[:96]); between=min(pct(p),pct(q))<pct(z)<max(pct(p),pct(q))
    ok=abs(d)>=5 and between and ret>=.50 and lo*hi>0 and small*d>0
    log(f'{stage} D={d:+.3f} pp 95% [{lo:+.3f}, {hi:+.3f}] first 96={small:+.5f} halves={D(p[:n//2],q[:n//2]):+.3f} {D(p[n//2:],q[n//2:]):+.3f} half dose D={D(values["half+"],values["half-"]):+.3f} stock between={bool(between)} retention={ret:.4f} non-null gates={bool(ok)}')
    return float(d),float(small),bool(ok)

def cprops(ch,edit,suffix='愛',off=False):
    end=t.tensor(m.encode('~'+ch+suffix)).repeat(len(back),1); ids=t.cat([back,end],1)
    return t.cat([predict(sl,SinglePosition(26,edit),off)[:,-1,pair] for sl in ids.split(32)])
def local(suffix='愛',off=False): return t.stack([cprops(ch,0,suffix,off) for ch in '我你'])
def cy(outs): return outs[...,1]-outs[...,0]
def effects(orig,changed):
    a,b=cy(orig); x,y=cy(changed)
    return t.stack([a-b,a-x,y-b,((a-b)-(x-y))/2],1)
def Ccheck(name,step=role,suffix='愛',off=False,orig=None):
    if orig is None: orig=local(suffix,off)
    changed=t.stack([cprops('我',-step,suffix,off),cprops('你',step,suffix,off)])
    e=effects(orig,changed); means=e.mean(0); frac=means[-1]/means[0]
    for key,mat in zip(['我','你','我→你','你→我'],[*orig,*changed]):
        mu=mat.mean(0); log(f'C {name} {suffix} off={off} {key} P我={mu[0]:.5f} P你={mu[1]:.5f} Y={cy(mu):+.5f}')
    log(f'C {name} {suffix} off={off} G={means[0]:+.5f} from我={means[1]:+.5f} from你={means[2]:+.5f} T={means[3]:+.5f} T/G={frac:.4f}')
    if name=='PC2' and not off and suffix=='愛':
        ref=t.tensor([[float(o[k]) for k in ('G','from_I','from_you','T')] for o in r[:256]])
        err=(e-ref).abs().max(); assert err<1e-9
        idx=t.randint(256,(2000,256),generator=gen(910703))
        res=e[idx].sum(1); lo,hi=interval(res[:,3]/res[:,0]); ok=means[0]>=.20 and frac>=.50 and lo>0
        log(f'C max seed error={err:.3g} T/G 95% [{lo:+.3f}, {hi:+.3f}] non-null gates={bool(ok)}')
        # Distinguish ensemble sign from universal flips.
        for i,ch in enumerate('我你'):
            log('C',ch,'individual pair leader changed',int((cy(orig[i])*cy(changed[i])<0).sum()),'of',len(back),'mean leader changed',bool(cy(orig[i]).mean()*cy(changed[i]).mean()<0))
        return float(means[3]),bool(ok)
def natural():
    for ch,sign in [('我',1),('你',-1)]:
        shifts=[]; poems=set()
        for i,txt in enumerate(fixed):
            s=m.decode(txt.tolist())
            for u in range(len(s)-1):
                if s[u:u+2]!=ch+'愛': continue
                ids=txt[:u+2].view(1,-1)
                y=[cy(predict(ids,emb)[0,-1,pair]) for emb in [E,SinglePosition(u,-sign*role)]]
                shifts.append(float(sign*(y[0]-y[1]))); poems.add(i)
        log(f'C natural {ch}愛 n={len(shifts)} poems={len(poems)} correct sign={sum(z>0 for z in shifts)} min={min(shifts):.6f} mean={sum(shifts)/len(shifts):+.5f}')

def replay():
    for k in labels:
        nr=0; table=tab(k)
        for batch in records[k].split(16):
            probs=predict(batch[:,:80],table)
            for hist,dist in zip(batch,probs):
                rng=gen(first+nr)
                sampled=t.cat([t.multinomial(p,1,generator=rng) for p in dist])
                assert t.equal(sampled,hist[1:]),(k,first+nr,t.where(sampled!=hist[1:]))
                nr+=1
        obj=copy.copy(m); obj.embed=table
        assert obj.generate('~',80,temperature=.85,seed=first+1023)==m.decode(records[k][-1].tolist())
        stamp('B',k,'exact stock forward + per-seed torch.multinomial replay',nr,'poems',nr*80,'draws; last seed generate() exact')
    ritual=m.generate('~',80,temperature=.85,seed=20261225)
    assert ritual==(src/'poem.txt').read_text(); Path('poem.txt').write_text(ritual)
    log('stock excluded ritual 20261225 exact',json.dumps(ritual,ensure_ascii=False))

def control_receipts(target):
    crows=rows('controls.tsv'); assert len(crows)==78
    alls=[]
    for bank in ('gauss','standin'):
        group=[o for o in crows if o['bank']==bank]; assert [int(o['index']) for o in group]==list(range(39))
        for o in group:
            for s in 'AB':
                counts=t.tensor([[float(o[f'{s}_{arm}_{c}']) for c in '我你'] for arm in ['plus','minus']])
                assert abs((ratio(counts)[0]-ratio(counts)[1]).item()-float(o[s]))<1e-9
        effects=t.tensor([[float(j[k]) for k in 'ABC'] for j in group]); assert t.isfinite(effects).all()
        for name,h,ref in zip('ABC',effects.abs().T,target):
            ge=int((h>=abs(ref)).sum()); tail=(ge+1)/(len(group)+1); alls.append(tail<=.05)
            log(f'{bank} {name} target={ref:+.5f} median={t.quantile(h,.5):.5f} p95={t.quantile(h,.95):.5f} max={max(h):.5f} ≥target={ge}/39 tail={tail:.3f}')
        log('control power',bank,'number ≥5 pp A/B (not sufficient to pass):', (effects[:,:2].abs()>=5).sum(0).tolist(),'both same sign ≥5',int(((effects[:,:2].abs()>=5).all(1)&(effects[:,0]*effects[:,1]>0)).sum()),'of',len(group))
    return [a and b for a,b in zip(alls[:3],alls[3:])]

def main():
    out=(src/'output.txt').read_text()
    for file in sorted(src.iterdir()):
        if file.is_file(): log('source sha256',file.name,sha(file))
    assert sha(src/'PREREG.md') in out and sha(src/'analyze.py') in out
    b={}
    for label,ids in records.items():
        b[label]=t.tensor([[row.count(I),row.count(Y)] for row in ids[:,1:].tolist()],dtype=t.float64)
    db,tb,passb=ab('B',b,910702)
    stamp('B recounted all poems',sum(map(len,records.values())))
    a={}; blocks={}
    for label in labels:
        if label in labels[:3]:
            p=matrix(fixed,tab(label)); blocks[label]=p; a[label]=p[:,:,pair].sum(1)
        else: a[label]=fixedpair(fixed,tab(label))
    da,ta,passa=ab('A',a,910701)
    mask=t.logical_or(fixed==I,fixed==Y).cumsum(1)==0
    none=[h[mask][:,pair] for h in blocks.values()]
    log(f'A neither seen steps={mask.sum()} D={D(*none[1:]):+.3f} pp')
    change=(blocks['plus']-blocks['minus']).sum(1).mean(0)
    log('A expected count delta per 80:', ' '.join(f'{ch}={change[m.id[ch]]:+.4f}' for ch in '。我你'))
    del blocks,p
    stamp('A stock method done')
    orig=local(); tc,passc=Ccheck('PC2',orig=orig)
    clear=control_receipts([ta,tb,tc]); aok,bok,cok=[b and z for b,z in zip([passa,passb,passc],clear)]
    verdict='SUPPORTED' if aok and bok and da*db>0 else ('PARTIAL' if aok or bok else 'REFUTED')
    stamp('Independent A/C and B recount using control TSV:',verdict,'A',aok,'B',bok,'separate C',cok,'reverse sign A/B',da<0,db<0)
    natural()
    for suffix,off in [('愛',True),('也愛',False),('疼',False)]: Ccheck('PC2',suffix=suffix,off=off)
    for name,d in [('tags 2/3',tag),('input.word',word)]: Ccheck(name,d,orig=orig)
    stamp('C diagnostics done')
    pick=t.zeros((len(m.vocab),1)); pick[pair]=1
    for tagname,d in [('pointer off',role),('only 我你',pick*role),('except 我你',(1-pick)*role),('classical',g*arch),('PC1',g*pc1)]:
        if tagname=='pointer off': x=[matrix(fixed,E+s*d/4,True)[:,:,pair].sum(1) for s in (1,-1)]
        else: x=[fixedpair(fixed,E+s*d/4) for s in (1,-1)]
        log(f'A {tagname} D={D(*x):+.3f} pp')
    stamp('A diagnostics done')
    replay()
    gate('end')
    stamp('Primary rerun complete')
if __name__=='__main__': main()
