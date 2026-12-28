"""Independent D141-v forward replay. Run with dpy here. No imports from D141."""
import sys
sys.dont_write_bytecode=True
import json, hashlib, gzip, os, re, time, copy, itertools
from pathlib import Path
from collections import defaultdict
sys.path.insert(0,str(Path.cwd().parents[1]))
from tools.common import load, WDIR, torch as t
from torch.nn import functional as F
t.set_num_threads(1); t.set_num_interop_threads(1); t.set_grad_enabled(False); t.set_default_dtype(t.float64)
assert Path.cwd()==Path(__file__).resolve().parent
source=Path('../20261227-burn-D141')
D91=Path('../20261225-burn-D91/poems.jsonl.gz'); D53=Path('../20261225-wave7-D53/poems.jsonl.gz')
weight=Path(WDIR)/'model.safetensors'
expected='7a1e5c2a1074104870392f6f1f6995eb4e647aa276b9835d286857a66c36ba90'
reg='6f818f4a9942d9c87633ff18b891785401edccf2cb2df3d2c07066114ec19932'
start=time.monotonic(); receipt=open('replay.txt','w',buffering=1)
def log(*args): print(*args,file=receipt)
def progress(*args):
    msg=f'{time.monotonic()-start:.2f}s'; print(msg,*args,flush=True); log(msg,*args)
def digest(p):
    with p.open('rb') as fp: return hashlib.file_digest(fp,'sha256').hexdigest()
def rng(seed): return t.Generator().manual_seed(seed)
def err(a,b): return float((a-b).abs().amax())
def norm(a): return t.linalg.vector_norm(a,dim=-1)
assert digest(Path('PREREG.md'))==reg and digest(weight)==expected
log('D141-v verifier prereg SHA256',reg,'start weights SHA256',expected)
source_hashes={p.name:digest(p) for p in sorted(source.iterdir())}
text=(source/'output.txt').read_text()
for fname,val in source_hashes.items(): log('D141 source',fname,val)
for p in ('PREREG.md','analyze.py'): assert source_hashes[p] in text
assert text.count(source_hashes['PREREG.md'])>=2 and text.count(expected)>=2 and 'GATE FAIL' not in text
assert (source/'PREREG.md').stat().st_mtime_ns < (source/'analyze.py').stat().st_mtime_ns < (source/'output.txt').stat().st_mtime_ns < (source/'brief.md').stat().st_mtime_ns
for f in [D91,D53]:
    h=digest(f); log('archive',f,h); assert h in text
m=load(threads=1); E=m.embed; W=m.W; y,i=m.encode('你我'); dim=E.size(1)
log('Daughter stock',t.__version__,E.device,E.dtype,'threads',t.get_num_threads(),'nice',os.nice(0))
assert t.get_num_threads()==1 and os.nice(0)==15 and E.device.type=='cpu' and E.dtype==t.float64
# Get first eligible position independently via a look-ahead requiring the next draw.
keys=[p+v for v in ['愛','也愛','疼'] for p in '你我']; selected={}; cons=[]
with gzip.open(D91,'rt') as fp:
    for row in fp:
        arm,seed,s=json.loads(row)
        if arm=='stock' and 91000001<=seed<=91000256:
            assert seed==91000001+len(cons)
            cons.append((seed,s[:25]+'~')); selected[seed]=s
assert len(cons)==256
hist={'C'+x:cons for x in keys}; excluded=set(q for _,q in cons)
ns={x:[] for x in keys}; pat={x:re.compile('(?='+x+'[\\s\\S])') for x in keys}
with gzip.open(D53,'rt') as inp:
    for n,row in enumerate(inp,53000001):
        s=json.loads(row); assert len(s)==81 and s[0]=='~'
        for phrase,rows in ns.items():
            if len(rows)>=384 or phrase not in s: continue
            for hit in pat[phrase].finditer(s):
                bg=s[:hit.start()]
                if bg not in excluded:
                    rows.append((n,bg)); selected[n]=s; break
        if n in [53000001,53145001,53290000]: selected[n]=s
assert n==53290000
hist.update({'N'+x:ns[x] for x in keys})
log('D91 91000001..91000256: stock ~ plus 24 characters then ~. D53 53000001..53290000: 290000 stock lines; one draw required after suffix.')
for group,items in hist.items():
    assert len(items)==len({s for s,bg in items})==(256 if group[0]=='C' else 384)
    log(group,'n',len(items),'distinct histories',len(set(b for _,b in items)),'last seed',items[-1][0])
log('N unique selected seeds',len(set(sd for pages in ns.values() for sd,_ in pages)),'overlap of natural 愛 sets',len(set(s for s,b in ns['你愛']) & set(s for s,b in ns['我愛'])))
# Teacher forcing proves stock provenance by exact replay of the seeded exponential race.
# Cross-check with actual multinomial generate on archive anchors and ritual.
for sd in [91000001,91000256,53000001,53145001,53290000]: assert m.generate('~',80,temperature=.85,seed=sd)==selected[sd]
ritual=m.generate('~',80,temperature=.85,seed=20261227)
assert ritual==(source/'poem.txt').read_text() and json.dumps(ritual,ensure_ascii=False) in text
log('stock generate 5/5 and poem.txt seed 20261227 identical',json.dumps(ritual,ensure_ascii=False))
seq=list(selected.items()); bad=0
for j in range(0,len(seq),16):
    chunk=seq[j:j+16]; ids=t.tensor([m.encode(s) for _,s in chunk]); assert not (ids==1).any()
    lp=m.forward(ids[:,:-1]); lp[:,:,1]=-t.inf
    for k,(sd,_) in enumerate(chunk): lp[k].div_(.85).sub_(t.empty_like(lp[k]).exponential_(generator=rng(sd)).log_())
    bad+=int((lp.argmax(2)!=ids[:,1:]).sum())
progress('all selected + archive check seeds',len(seq),'stock token mismatches',bad,'of',len(seq)*80); assert bad==0
# Assemble columns in [pronoun, component, width] order. Derive the remainder by subtraction.
word=W['input.word'].T[[y,i]]; tag=W['descriptors'][[2,3]][:,[y,i]].T @ W['input.meaning'].T[[2,3]]
parts=t.stack([tag,word,E[[y,i]]-word-tag],dim=1)
diffs=t.where(W['descriptors'][:,y]!=W['descriptors'][:,i])[0].tolist(); log('descriptor differences',diffs); assert diffs==[2,3]+list(range(96,128))
bias=W['bias'][:,y]-W['bias'][:,i]; assert t.all(bias==bias[0]); log('bias 你−我',f'{bias[0]:+.5f}')
levels=t.tensor(list(itertools.product(range(2),repeat=3)))
def cube(p): return p[...,levels,t.arange(3),:].sum(-2)
real=cube(parts); assert err(real[[0,-1]],E[[y,i]])<1e-12
balanced=cube(parts*(norm(parts).mean(0)/norm(parts)).unsqueeze(-1))
fixed=(real.square().mean(1)+1e-6).sqrt().mean()
log('TWR 0=你 1=我, 8 cells. Component lengths',norm(parts).tolist(),'first attention divisor',float(fixed))
# Conditioning on midpoints: project via the Gram system, use positive-diagonal
# Gram-Schmidt on the Gaussian columns, match QR convention for the original basis.
mid=parts.mean(0); diff=parts[1]-parts[0]
P=mid.T @ t.linalg.solve(mid@mid.T,mid); perp=t.eye(dim)-P
triangle=t.linalg.qr(perp@diff.T).R
base=perp @ t.randn((63,dim,3),generator=rng(141001))
axes=[]
for v in base.unbind(2):
    for ax in axes: v=v-ax*(v*ax).sum(1,keepdim=True)
    axes.append(F.normalize(v,dim=1))
change=(t.stack(axes,-1)@triangle).transpose(1,2)+diff@P
randparts=t.stack([mid-change/2,mid+change/2],dim=1)
rots=cube(randparts)
geom=max(err(norm(randparts),norm(parts)),err(norm(rots),norm(real)),err(randparts.mean(1),mid),err(change@change.mT,diff@diff.T),err(t.cdist(rots,rots),t.cdist(real,real)))
log('63 joint rotations seed 141001, max component length/total length/midpoint/delta Gram/pair-distance error',geom); assert geom<1e-12
# Use Daughter.forward for all real cells. Capture the x going to the pointer to
# get an unmixed vocabulary prediction, not by subtracting copied probabilities.
class Site:
    def __init__(self,pos): self.pos=pos
    def __getitem__(self,index):
        z=E[index]; z[:,self.pos]=real.repeat(len(index)//8,1); return z

def stock(ids,cut):
    states={}; obs=copy.copy(m)
    def record(h,name,idx):
        states[name]=h
        return m._scores(h,name,idx)
    obs._scores=record; obs.embed=Site(cut)
    on=obs.forward(ids.repeat_interleave(8,0))[:,-1].clone()
    off=states['pointer'][:,-1]@m.unembed.T+W['bias'][ids.shape[1]-1]
    scores=t.stack([off,on],dim=1).reshape(len(ids),8,2,-1).transpose(1,2)
    L=scores[...,y]-scores[...,i]; scores[...,1]=-t.inf
    prob=t.softmax(scores/.85,dim=-1)[...,[y,i]]
    past={name:h[::8,:cut].contiguous() for name,h in states.items()}
    return t.cat([L.unsqueeze(-1),prob],-1),past
# Independent tail engine: pre-contract Q,K and V,O matrices. Rather than shifting
# keys, shift scores for the predecessor bilinear form. Pointer-on odds via 2
# log-sum-exp reductions, without building a combined softmax or a copy scatter.
kernels={}
for name in [k[:-2] for k in W if k.endswith('.q')]:
    q,k=W[name+'.q'],W[name+'.k']; d=dim//2
    kernels[name]=[a.T@b/dim**.5 for a,b in zip(q.split(d),k.split(d))]
    if name!='pointer': kernels[name].append((W[name+'.o']@W[name+'.v']).T)

def normalized(x): return x*t.rsqrt((x*x).mean(-1,keepdim=True)+1e-6)

def alt(ids,cut,past,with_null):
    b,total=ids.shape; k=total-cut
    edits=t.cat([real,balanced,real,rots.flatten(0,1) if with_null else real[:0]])
    r=len(edits); x=E[ids[:,cut:]][:,None].expand(b,r,k,dim).clone(); x[:,:,0]=edits
    def att(h,name,idx):
        pre=past[name]; mat=kernels[name]
        def sim(q):
            old=t.bmm(q.flatten(1,2),pre.mT).reshape(b,r,k,cut)
            return t.cat([old,q@h.mT],-1)
        z=sim(h@mat[1])+F.pad(sim(h@mat[0])[...,:-1],(1,0))
        z+=W['position.'+str(idx)][cut:total,:total]
        z.masked_fill_(t.ones(k,total,dtype=t.bool).triu(cut+1),-t.inf)
        if name=='pointer': return z[:,:,-1]
        w=z.softmax(-1)
        prev=t.bmm(w[...,:cut].flatten(1,2),pre).reshape_as(h)
        return (prev+w[...,cut:]@h)@mat[2]
    for stage in range(m.c['layers']):
        u=f'layers.{stage}'; h=normalized(x)
        if stage==0: h[:,16:24,0,:]=x[:,16:24,0,:]/fixed
        for head in range(m.c['heads']): x=x+att(h,u+'.heads.'+str(head),head)
        x=x+F.linear(F.relu(F.linear(normalized(x),W[u+'.first'])),W[u+'.second'])
    h=normalized(x); pointer=att(h,'pointer',2)
    vals=h[:,:,-1]@m.unembed[[y,i]].T+W['bias'][total-1,[y,i]]
    terms=[]
    for index,token in enumerate([y,i]):
        cp=pointer.masked_fill(ids[:,None,:]!=token,-t.inf)
        terms.append(t.logsumexp(t.cat([cp,vals[...,index:index+1]],dim=-1),-1))
    return t.stack([vals[...,0]-vals[...,1],terms[0]-terms[1]],1).reshape(b,2,-1,8)

maxalt=0.; nobs=nnull=0
with gzip.open('replay.jsonl.gz','wt',encoding='utf8') as fout:
    for group,pages in hist.items():
        phrase=group[1:]; n=len(pages); buckets=defaultdict(list)
        for row,(_,bg) in enumerate(pages): buckets[len(bg),row<64].append(row)
        panel=t.empty(n,2,8,5); ctl=t.empty(64,2,63,8); worst=0.
        for (cut,want),rows in buckets.items():
            blocksize=4 if want else 12
            for j in range(0,len(rows),blocksize):
                batch=rows[j:j+blocksize]; ids=t.tensor([m.encode(pages[z][1]+phrase) for z in batch]); assert not (ids==1).any()
                data,h=stock(ids,cut); rec=alt(ids,cut,h,want)
                worst=max(worst,err(rec[:,:,0],data[...,0])); assert worst<1e-9,(group,worst)
                panel[batch]=t.cat([data,rec[:,:,1:3,:].transpose(-2,-1)],-1)
                if want: ctl[batch]=rec[:,:,3:]
        assert t.isfinite(panel).all() and t.isfinite(ctl).all()
        maxalt=max(maxalt,worst); nobs+=n*2*8; nnull+=ctl.numel()
        payload={'group':group,'keys':[(sd,len(bg),hashlib.sha256(bg.encode()).hexdigest()[:16]) for sd,bg in pages],
                 'cells':panel.tolist(),'means':ctl.mean(0).tolist()}
        print(json.dumps(payload,separators=(',',':')),file=fout)
        progress(group,'N',n,'stock vs bilinear reader max err',worst)
log('Real rows both modes',nobs,'rotated cell readouts both modes',nnull,'largest stock/bilinear error',maxalt)
assert digest(weight)==expected and digest(Path('PREREG.md'))==reg and all(digest(source/k)==v for k,v in source_hashes.items())
log('end weights SHA256',digest(weight),'D141 files and both prereg locks unchanged')
progress('REPLAY PASS')
