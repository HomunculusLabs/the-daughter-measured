"""D144-v full replay from stock, no import/execution of D144. dpy replay.py"""
import sys, os, ast, csv, json, re, random, hashlib, gzip, types, itertools, time
from pathlib import Path
from collections import Counter
sys.dont_write_bytecode=True
here=Path.cwd()
assert Path(__file__).resolve().parent==here and here.name=='20261227-burn-D144-v'
os.environ['TMPDIR']=str(here)
sys.path.insert(0,str(here.parents[1]))
orig=here.parent/'20261227-burn-D144'; old=here.parent/'20261225-burn-D94'
stock=here.parent/'20261225-xmas-D70'/'main-stock.jsonl.gz'
stream=open('replay.txt','w',buffering=1)
def log(*a):
    print(*a,file=stream); print(*a,flush=True)
def sha(x): return hashlib.sha256(x).hexdigest()
def h(path): return sha(path.read_bytes())
def fingerprint(x): return sha(bytes(x.contiguous().clone().untyped_storage()))
worker={p.name:h(p) for p in orig.iterdir() if p.is_file()}
text=(orig/'output.txt').read_text(); discovery=(old/'output.txt').read_text()
primary=text.split('\nEXPLORATORY D144')[0]
log('D144-v','verifier prereg',h(here/'PREREG.md'),'replay.py',h(here/'replay.py'))
assert h(here/'PREREG.md')=='2e58f5082b155ec0416736df8bd75fa463e96cb3e6ee680fbba97c36c4ebc284'
for name,hh in sorted(worker.items()):
    if name in ('PREREG.md','ADDENDUM.md','analyze.py','overlap.py','natural.tsv.gz','forced.tsv.gz','prefixes.tsv','freeze.json'): assert hh in text
    log('D144',name,hh)
assert sha(primary.encode()) in (orig/'ADDENDUM.md').read_text() and sha(primary.encode()) in text
log('primary SHA256 pinned in post-result ADDENDUM and appendix:',sha(primary.encode()))
assert worker['PREREG.md']=='5c38c69b53aef60dc419057db49ef20eeb3562bb4d7a3dafa47680b2beced1b7'
assert text.index('FROZEN before')<text.index('GENERATE fresh')<text.index('VERDICT D144')<text.index('EXPLORATORY D144')
chain=['PREREG.md','analyze.py','freeze.json','prefixes.tsv','natural.tsv.gz','forced.tsv.gz','poem.txt','ADDENDUM.md','overlap.py','output.txt','brief.md']
mt=[(orig/f).stat().st_mtime_ns for f in chain]; assert mt==sorted(mt)
log('File order consistent:', ' < '.join(chain))
lock=json.loads((orig/'freeze.json').read_text()); specs=lock['specs']
assert lock['prereg']==worker['PREREG.md'] and lock['source']==h(old/'analyze.py')=='2da8ae1c9778c417517c3729d999c6bb1f6cae01e8d5d50205acbfd57c51a24a'
assert lock['source'] in discovery and h(stock) in discovery and h(stock) in primary
log('D94 source',lock['source'],'D70 stock archive',h(stock))
try:
    import torch as t
    from tools.common import load,WDIR
    weights=Path(WDIR)/'model.safetensors'; wh=h(weights)
    log('weights SHA256 before',wh)
    assert wh=='7a1e5c2a1074104870392f6f1f6995eb4e647aa276b9835d286857a66c36ba90'
    t.set_num_interop_threads(1); t.set_grad_enabled(False)
    model=load(threads=1)
except Exception as ex:
    log('blocked:',repr(ex)); raise
assert model.embed.dtype==t.float64 and model.embed.device.type=='cpu' and t.get_num_threads()==1
log('CPU',t.__version__,'threads',t.get_num_threads(),'nice',os.nice(0))
# Tap the input to the pointer score function, i.e. exactly what stock reads after final normalization.
score=model._scores
ptr=[]
def tapped(x,key,idx):
    if key=='pointer': ptr.append(x)
    return score(x,key,idx)
def states(batch):
    assert not ptr
    cache={}; model._scores=tapped
    try: lp=model.forward(batch,cache)
    finally: model._scores=score
    assert len(ptr)==1
    return ptr.pop().float(),t.cat([cache['layers.0.mlp'],cache['layers.1.mlp']],2).float(),lp

def gen(seed): return t.Generator().manual_seed(int(seed))
def natural(batch,seed):
    residuals=[]; neurons=[]; misses=0
    for block in batch.split(16):
        x,a,lp=states(block); probs=lp[:,:-1]; probs[:,:,1]=-t.inf
        for draw,real in zip((probs/.85).softmax(-1),block[:,1:]):
            rng=gen(seed); seed+=1
            got=t.cat([t.multinomial(p,1,generator=rng) for p in draw])
            misses+=int((got!=real).sum())
        residuals.append(x[:,1:].flatten(0,1)); neurons.append(a[:,1:].flatten(0,1))
    log('Stock all draws seed',seed-len(batch),'to',seed-1,'disagreements',f'{misses}/{batch[:,1:].numel()}')
    assert not misses
    return t.cat(residuals), t.cat(neurons)

# Use D94's original fixed fitter as the fit definition, restricted to its pure methods.
funcs={'unit','draw','encode','learn','gen'}
tree=ast.parse((old/'analyze.py').read_text()); tree.body=[node for node in tree.body if isinstance(node,ast.FunctionDef) and node.name in funcs]
assert len(tree.body)==len(funcs)
d94=dict(t=t,F=t.nn.functional,K=6,M=256,say=log,stamp=lambda *_:None)
exec(compile(tree,'<pinned D94 fit functions>','exec'),d94)
# Implement the scoring coder separately. Greedy residual projection, no repeats;
# on selected support solve coordinate-by-coordinate with two nonnegative sweeps.
def code(x,mean,dic):
    gram=dic@dic.T
    output=[]
    for rows in x.split(2048):
        corr=(rows-mean)@dic.T; residual=corr.clone(); chosen=[]; init=[]
        for _ in range(6):
            strength,index=residual.max(1); strength=strength.relu()
            chosen.append(index); init.append(strength)
            residual=t.addcmul(residual,gram[index],strength[:,None],value=-1)
            residual[t.arange(len(rows)),index]=-t.inf
        I=t.stack(chosen,1); amps=t.stack(init,1); corr=corr.gather(1,I)
        G=gram[I.unsqueeze(-1),I.unsqueeze(-2)]
        for j in list(range(6))*2:
            delta=corr[:,j]-(G[:,j,:]*amps).sum(-1)
            amps[:,j]=(amps[:,j]+delta/G[:,j,j]).relu()
        output.append(t.zeros_like(residual).scatter_(1,I,amps))
    return t.cat(output)

# Ties: for each unit compute ascending positive score levels, cumulative tails,
# then maximize objective -> threshold -> -unit; no reference to D144 routines.
def choose(bank,pos,sep=False,fixed=None):
    best=(-float('inf'),-1,-999)
    for j in range(256) if fixed is None else [fixed]:
        v=bank[:,j]; use=v>0
        if not use.any(): continue
        levels,order=v[use].sort(); ranks=t.where(t.cat([t.tensor([True]),levels[1:]!=levels[:-1]]))[0]
        hits=pos[use][order].long(); above=hits.flip(0).cumsum(0).flip(0)[ranks].double()
        count=len(hits)-ranks; total=int(pos.sum())
        obj=above/total-(count-above)/(len(pos)-total) if sep else 2*above/(count+total)
        k=int((obj==obj.max()).nonzero()[-1,0]); key=(float(obj[k]),float(levels[ranks[k]]),-j)
        if key>best: best=key
    score,cut,neg=best; active=bank[:,-neg]>=cut
    return dict(id=-neg,cut=cut,score=score,calls=int(active.sum()),truth=int(pos.sum()),tp=int((pos&active).sum()))

with gzip.open(stock,'rt') as f: poems=[json.loads(s) for s in itertools.islice(f,1920)]
assert all(p['seed']==70000001+i and p['label']=='stock (original weights)' and p['pointer']=='on' for i,p in enumerate(poems))
oldtexts=set(p['text'] for p in poems); assert len(oldtexts)==1920
oldrows=t.tensor([model.encode(p['text']) for p in poems]); assert oldrows.shape==(1920,81) and not (oldrows==1).any()
oldx,olda=natural(oldrows,70000001)
xa,xb,xt=oldx.chunk(3); ta=olda.chunk(3)[-1]
D={}; Aids=[71,131]; Bids=[217,54]
for label,xx,seed in [('A',xa,9401),('B',xb,9402)]:
    mu,base,z=d94['learn'](types.SimpleNamespace(x=xx),seed)
    D[label]=(mu,base)
    if label=='A': za=z[:,Aids]
    draw=(xx-mu)[t.randperm(len(xx),generator=gen(seed))[:256]]
    D['Rand'+label]=(mu,draw/draw.norm(dim=1,keepdim=True))
    del z

def norm(z):
    z=z.double()-z.double().mean(0)
    return z/z.norm(dim=0)
partner=(norm(za).T@norm(code(xa,*D['B']))).argmax(1).tolist(); assert partner==Bids
log('A training partner mapping',list(zip(Aids,partner)))
Z={'ReLU':ta}
for name,pair in D.items():
    sig=list(map(fingerprint,pair)); assert sig==lock['meansAndBases'][name]
    z=Z[name]=code(xt,*pair)
    fve=1-(xt.double()-(pair[0]+z@pair[1]).double()).square().sum()/(xt.double()-D['A'][0].double()).square().sum()
    log('D94',name,'old T FVE',f'{fve:.5f}','mean,basis',*sig)
    assert f'old T check {name} FVE={fve:.5f}' in primary
    if name in ('A','B'): assert f'FVE={fve:.5f}' in discovery
signs=model.encode('~ \n。'); assert signs==[0,17,6,2]
Y=oldrows[-640:]
for i,j in zip(Aids,Bids):
    r=t.corrcoef(t.stack([Z['A'][:,i],Z['B'][:,j]]).double())[0,1]
    top=Z['A'][:,i].argsort(descending=True)[:100]; assert (Y[:,1:].flatten()[top]==model.id['我']).all()
    prev=Y[:,:-1].flatten()[top]; counts=[int((prev==s).sum()) for s in signs]
    assert f'A{i} B{j} r={r:.5f}' in primary and str(counts) in primary
    assert re.search(f'^FEATURE {i}\\t.*\\t{j}\\t{r:.5f}\\t',discovery,re.M)
    log('D94 peak A',i,'B',j,f'old r={r:.5f}','previous ~ space newline 。',counts)
# Control character selection, including row 2 from the proposed followup.
chars=lock['chars']; c=oldrows[:1280,2:].flatten(); p=oldrows[:1280,1:-1].flatten()
exp=t.stack([t.bincount(v,minlength=384) for v in (c,c[p==0],c[(p==17)|(p==6)])]).T
lx=exp.double().log1p(); dist=(lx-lx[model.encode('我你')].mean(0)).square().sum(1)
pron=model.W['descriptors'][5]>.3
pool=[i for i,ch in enumerate(model.vocab) if 0x4e00<=ord(ch)<=0x9fff and not pron[i]]
assert chars=='我你吾妳'+model.decode(sorted(pool,key=lambda i:(float(dist[i]),i))[:4])
for ch in chars:
    idx=model.id[ch]; row=f'{ch} {exp[idx].tolist()} squaredDistance={dist[idx]:.5f} pronounTag={int(pron[idx])}'
    assert row in primary; log(row)
speaker=model.decode(t.where(model.W['descriptors'][2]>.3)[0]); assert set(speaker)==set('我吾自')
follow=json.loads((orig/'followups.json').read_text()); assert len(follow)==1 and set(follow[0])=={'title','goal'} and all(isinstance(v,str) and v for v in follow[0].values())
assert 'row 2' in follow[0]['goal'] and '自' in follow[0]['goal']
log('followups.json schema PASS, row 2',speaker)
# Recompute every locked choice without using any new data.
basechars=Y[:,2:].flatten(); before=Y[:,1:-1].flatten(); typ=t.stack([before==0,(before==6)|(before==17)],1)
for b,bank in Z.items():
    v=bank.view(640,80,256)[:,1:].reshape(-1,256)
    for suffix in (('', '-you') if b in ['A','B'] else ('','-sep')):
        name=b+suffix; sp=specs[name]; target='你' if suffix=='-you' else '我'; mode=suffix[1:] or 'joint'
        assert (sp['bank'],sp['ch'],sp['mode'])==(b,target,mode)
        truth=typ & (basechars==model.id[target])[:,None]; subset=truth.any(1) if mode=='sep' else slice(None)
        for k in range(2):
            fixed={'A':Aids,'B':Bids}[name][k] if name in ['A','B'] else None
            pick=choose(v[subset],truth[subset,k],mode=='sep',fixed)
            assert pick==sp['pair'][k],(name,pick,sp['pair'][k])
            unit=pick['id']; show=f'L{unit//128}n{unit%128}' if b=='ReLU' else str(unit)
            log('calibration exact',name,'TW'[k],show,pick)
log('calibration, references, all dictionaries and comparator selections PASS')
del Z,oldx,olda,xa,xb,ta,xt,v,bank,z

def load_table(file,nmeta):
    with gzip.open(orig/file,'rt') as inp:
        reader=csv.reader(inp,delimiter='\t'); header=next(reader); names=header[nmeta:]
        assert sorted(names)==sorted([f'{key}_{suffix}' for key in specs for suffix in 'TW'])
        meta=[]; blocks=[]; buf=[]
        for row in reader:
            assert len(row)==len(header); meta.append(row[:nmeta]); buf.append(list(map(float,row[nmeta:])))
            if len(buf)==4096: blocks.append(t.tensor(buf,dtype=t.float32)); buf=[]
        if buf: blocks.append(t.tensor(buf,dtype=t.float32))
    return names,meta,t.cat(blocks)

def compare_table(header,tab,xx,aa,kind):
    column={}
    for bank in list(D)+['ReLU']:
        z=aa if bank=='ReLU' else code(xx,*D[bank])
        for name,sp in specs.items():
            if sp['bank']==bank:
                for k,q in enumerate(sp['pair']): column[name+'_'+'TW'[k]]=z[:,q['id']].clone()
    actual=t.stack([column[n] for n in header],1)
    cut=t.tensor([specs[n[:-2]]['pair']['TW'.index(n[-1])]['cut'] for n in header])
    drift=(actual-tab).abs(); calls=((actual>=cut)!=(tab>=cut)).sum()
    log(kind,'all float32 coefficients compared',tab.numel(),'unequal',int((drift!=0).sum()),'max abs',float(drift.max()),'call mismatches',int(calls))
    assert drift.max()<1e-5 and calls==0

names,meta,obs=load_table('natural.tsv.gz',4)
arr=t.tensor([list(map(int,row)) for row in meta]).reshape(2048,80,4)
assert (arr[:,:,0]==t.arange(144270000,144272048)[:,None]).all() and (arr[:,:,1]==t.arange(1,81)).all()
batch=t.cat([t.zeros((2048,1),dtype=t.long),arr[:,:,3]],1)
assert (batch[:,:-1]==arr[:,:,2]).all() and not (batch==1).any() and batch.min()>=0 and batch.max()<384
log('test fresh IDs hash',fingerprint(batch)); assert fingerprint(batch) in primary
texts=[model.decode(x) for x in batch.tolist()]; assert len(set(texts))==2048 and not oldtexts.intersection(texts)
log('test poems',len(texts),'distinct',len(set(texts)),'old overlap',len(oldtexts.intersection(texts)),'natural interior positions',batch[:,2:].numel())
for idx in [0,511,1024,2047]: assert model.generate('~',80,.85,seed=144270000+idx)==texts[idx]
log('direct stock replay 4/4, pointer on 0.85, prompt ~')
xx,aa=natural(batch,144270000); compare_table(names,obs,xx,aa,'natural')
del meta,obs,xx,aa
poem=model.generate('~',80,.85,seed=20261227)+'\n'
assert poem==(orig/'poem.txt').read_text() and poem in primary
log('poem.txt 20261227 stock replay exact')
# Reconstruct the registered prefix schedule; verify hashes and ordering independently.
with (orig/'prefixes.tsv').open() as f: manifest=list(csv.DictReader(f,delimiter='\t'))
rng=random.Random(14401); selected=[]
for i,s in enumerate(texts):
    k=len(selected); han=bool(k%2)
    if k==640: break
    ix=[j for j in range(12,71) if (0x4e00<=ord(s[j])<=0x9fff if han else s[j]=='。')]
    if not ix: continue
    end=rng.choice(ix); prefix=s[:end+1]; selected.append(prefix)
    assert manifest[k]==dict(number=str(k),seed=str(i+144270000),last_retained_index=str(end),stratum='Han' if han else '。',prefix_sha256=sha(prefix.encode()))
assert len(selected)==len(set(selected))==len(manifest)==640
log('prefixes.tsv selection and hashes exact; distinct 640, strata 。 320 Han 320')
names,meta,obs=load_table('forced.tsv.gz',3)
# Run literal truncated strings with stock forward; no custom forward or modified parameters.
fx=[]; fa=[]
for i,prefix in enumerate(selected):
    arms=[]
    for target in chars:
        for mark in '~ \n。':
            assert meta[len(fx)*32+len(arms)]==[str(i),target,str(model.id[mark])]
            arms.append(model.encode(prefix+mark+target))
    x,a,_=states(t.tensor(arms)); fx.append(x[:,-1].clone()); fa.append(a[:,-1].clone())
assert len(meta)==len(selected)*len(chars)*4
log('stock truncated forced rows',len(meta),'characters',chars,'all 4 signs tested')
compare_table(names,obs,t.cat(fx),t.cat(fa),'forced')
assert {p.name:h(p) for p in orig.iterdir() if p.is_file()}==worker and h(weights)==wh
log('D144 files unchanged. weights SHA256 after',h(weights))
log('REPLAY PASS')
