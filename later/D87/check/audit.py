"""D87-v independent verification. Run from here with campaign dpy audit.py.
Only candidate ports, loader and stock reference imported, never sibling measurement code.
"""
import sys
sys.dont_write_bytecode=True
from pathlib import Path
import hashlib, os, re, json, itertools, math, importlib.util
from collections import defaultdict
from datetime import datetime
here=Path.cwd()
peer=here.parent/'20261225-burn-D87'
base=Path('~/Projects/daughter-eim1')
root=base/'weights/daughter-eim1'
weights=root/'model.safetensors'
identity='7a1e5c2a1074104870392f6f1f6995eb4e647aa276b9835d286857a66c36ba90'
sha=lambda f:hashlib.sha256(Path(f).read_bytes()).hexdigest()
now=lambda:datetime.now().astimezone().isoformat()
print('D87-v independent audit START',now(),flush=True)
print('weights before',sha(weights),'own PREREG',sha('PREREG.md'),'audit',sha('audit.py'))
assert sha(weights)==identity
before={f:sha(f) for f in peer.iterdir() if f.is_file()}
report=(peer/'output.txt').read_text(); lines=report.splitlines()
def get(pattern):
    hits=[x for x in lines if x.startswith(pattern)]
    assert len(hits)==1,(pattern,hits)
    return hits[0]
for receipt in ('freeze.txt','freeze_b.txt','output.txt'):
    checks=0
    for line in (peer/receipt).read_text().splitlines():
        hit=re.fullmatch(r'(\S+) ([a-f0-9]{64})',line)
        if hit:
            f=peer/hit[1]; assert f in before or f in [weights,base/'daughter.py',root/'config.json']
            assert sha(f)==hit[2],f
            checks+=1
    print(receipt,sha(peer/receipt),'embedded digest pairs matched',checks)
pr=(peer/'PREREG.md').read_bytes(); pre=pr.split(b'### 2026-12-25 19:32')[0].rstrip()+b'\n'
hash0=hashlib.sha256(pre).hexdigest();print('prereg before timestamped env addendum',hash0,'match',hash0.encode() in pr)
assert hash0.encode() in pr
for f in ['PREREG.md','blind.py','freeze.txt','stock_api.py','diagnostic.txt','grid.txt','odds.txt','lag.txt','numpy_port.py','freeze_b.txt','analyze.py','output.txt','brief.md','index_line.txt']:
    print('peer mtime',datetime.fromtimestamp((peer/f).stat().st_mtime).astimezone().isoformat(),f,before[peer/f])
for f in ('poem.txt','anchors.json','analyze.py'):assert before[peer/f] in report
for f in ('brief.md','index_line.txt'):
    literals=re.findall(r'\d+(?:\.\d+)?(?:[Ee][-+]?\d+)?',(peer/f).read_text())
    print(f,'literals',len(literals),'in peer output',sum(n in report for n in literals),':',' '.join(literals))
    assert all(n in report for n in literals)
print('dpy native numpy spec',importlib.util.find_spec('numpy'))
if not importlib.util.find_spec('numpy'):
    sys.path.append('~/.cache/uv/archive-v0/7TJG-v8aCu3xJpYh')
import numpy as np
sys.path.insert(0,str(peer))
import tables, blind, numpy_port
for mod in (tables,blind,numpy_port): assert Path(mod.__file__).parent==peer
print('no torch/reference dependency on port import:',not {'torch','daughter'}.intersection(sys.modules))
assert not {'torch','daughter'}.intersection(sys.modules)
config,vocab,W0=tables.load(root)
a=blind.Blind(config,vocab,W0)
b=numpy_port.NumpyDaughter.load(root,dtype=np.float32)
d=numpy_port.NumpyDaughter.load(root,dtype=np.float64)
assert tuple(blind.DIAG)==('~','愛','~我是','~我愛你。我愛','~冬月兒\n你我~春天。','~唱時絲詩＊誰愛誰','妳愛妳愛妳')
for s in blind.DIAG:
    ids=b.encode(s); tr={}; p=a.forward(ids,tr); z=b.forward(ids)
    assert p.dtype==z.dtype==np.float32
    expected=f'A guess {s!r} best {vocab[int(p[-1].argmax())]!r} P {str(p[-1].max())} copy sum {str(tr["joint"][-1,384:].sum())} shape {p.shape}'
    assert expected in (peer/'freeze.txt').read_text(),expected
print('reproduced A freeze guesses',len(blind.DIAG),'before importing stock; NumPy',np.__version__,np.__file__,flush=True)
sys.path.insert(0,str(base))
import torch
torch.set_num_threads(1)
torch.set_num_interop_threads(1)
from daughter import Daughter
from safetensors.numpy import load_file
stock=Daughter.load(str(root))
stock32=Daughter.load(str(root),dtype=torch.float32)
print('CPU stock',stock.embed.device,'dtype',stock.embed.dtype,'torch',torch.__version__,'threads',torch.get_num_threads(),'nice',os.nice(0),flush=True)
assert torch.get_num_threads()==1 and stock.embed.dtype==torch.float64
assert config==stock.c and vocab==stock.vocab
# Different reader than either candidate; the official Python safetensors numpy adapter.
W={k:x.astype('float64') for k,x in load_file(str(weights)).items()}
assert W.keys()==stock.W.keys()==W0.keys()
for k in W:
    assert not W0[k].flags.writeable and np.array_equal(W[k],W0[k]) and np.array_equal(W[k],stock.W[k].numpy()),k
print('reader agreement stock+candidate+independent',len(W),'tensors',sum(x.size for x in W.values()),'values exact',config)
assert np.array_equal(d.embedding,stock.embed.numpy()) and np.array_equal(d.unembed.T,stock.unembed.numpy())
for j in range(3):
    up=W['position.'+str(j)][np.triu_indices(128,k=1)];print('future position',j,np.unique(up))
    assert np.all(up==-100000)
# Independent forward in column space. Compose bilinear forms and OV upfront.
# Vocabulary and copy combine as unnormalised weights via a one-hot matrix.
# Explicit triangle. No dependence on candidate/reference math or caches.
paths=[f'layers.{l}.heads.{h}' for l in range(2) for h in range(2)]+['pointer']
QK={};OV={}
for k in paths:
    Q=W[k+'.q'];K=W[k+'.k'];QK[k]=tuple(Q[i:i+64].T@K[i:i+64]/math.sqrt(128) for i in (0,64))
    if k!='pointer':OV[k]=W[k+'.o']@W[k+'.v']
E=W['input.meaning']@W['descriptors']+W['input.word']; eye=np.eye(384)
def own(ids,mode='normal',record=None):
    n=len(ids);tri=np.triu_indices(n,1); eps=1e-5 if mode in ('epsilon_only','A') else 1e-6
    def unit(x):return x*(np.sum(x*x,axis=0)/128+eps)**(-0.5)
    def attention(k,idx):
        f,s=QK[k]; comp=z.T@f@z; sec=z.T@s@z
        delay=not (mode in ('A','all_unlagged') or (mode=='heads_unlagged' and idx<2) or (mode=='pointer_unlagged' and idx==2))
        if delay:
            part=sec if mode=='wrong_half' else comp
            part[:,1:]=part[:,:-1].copy(); part[:,0]=0
        if mode=='swap' and idx!=2: idx=1-idx
        score=comp+sec+W[f'position.{idx}'][:n,:n];score[tri]=-np.inf
        as_w=np.exp(score)
        return as_w if k=='pointer' else as_w/as_w.sum(1,keepdims=True)
    state=E[:,ids]
    for l in range(2):
        z=unit(state);u=[]
        for j in range(2):
            key=paths[2*l+j];att=attention(key,j)
            if record is not None:record[key]=att
            u.append(OV[key]@(z@att.T))
        mid=state+(u[0]+u[1]); mlp=(W[f'layers.{l}.first']@unit(mid)).clip(0)
        if record is not None:record[f'layers.{l}.mlp']=mlp.T
        state=mid+W[f'layers.{l}.second']@mlp
    z=unit(state)
    word=np.exp(z.T@W['output.word']+(z.T@W['output.meaning'])@W['descriptors']+W['bias'][:n])
    cp=attention('pointer',2)
    if mode=='off': cp.fill(0)
    if record is not None:record['copy']=cp/(cp.sum(1)+word.sum(1))[:,None]
    targets=ids[-1:]+ids[:-1] if mode=='shift' else ids
    out=word+cp@eye[targets];return out/out.sum(axis=1)[:,None]

def stockseq(xs,m=stock):
    cc={};y=m.forward(torch.as_tensor([xs],dtype=torch.long),cc)[0].numpy()
    return y,{k:x[0].numpy() for k,x in cc.items()}
def toprob(lp):return np.exp(lp.astype(np.float64))
def tv(p,q):return np.linalg.norm(p-q,ord=1,axis=-1)*0.5
fmt=lambda x:format(x,'.8g')
class Audit:
    def __init__(self):self.slices=[];self.ties=[];self.worst=[]
    def add(self,case,ref,test,keep=slice(None)):
        y=ref[keep].astype(float);x=test[keep].astype(float)
        if not len(y):return
        assert x.shape==y.shape==(len(y),384)
        p,q=np.exp(y),np.exp(x)
        assert np.isfinite(x).all() and np.isfinite(q).all() and (q>=0).all() and np.isfinite(y).all()
        rtv=tv(p,q);diff=np.abs(p-q)
        pos=rtv.argmax();worst=f'{case}:row{pos}:id{diff[pos].argmax()}'
        self.worst.append((rtv[pos],worst))
        changed=(y.argmax(axis=1)!=x.argmax(axis=1)); which=np.flatnonzero(changed)
        pair=np.sort(p[changed],axis=1)[:,-2:]; margins=pair[:,1]-pair[:,0]
        for ii,gap in zip(which,margins):
            if gap<=2e-5:self.ties.append((case,int(ii),int(y[ii].argmax()),int(x[ii].argmax()),float(gap)))
        self.slices.append((len(y),rtv.sum(),rtv.max(),diff.max(),np.max(np.abs(x-y)),np.abs(q.sum(1)-1).max(),int(changed.sum()),int((margins>2e-5).sum()),margins.max(initial=0),int(np.count_nonzero(x!=y))))
    def results(self):
        z=np.array(self.slices); s=z.sum(0);m=z.max(0); n=int(s[0])
        fields=dict(cases=len(z),rows=n,probs=n*384,meanTV=fmt(s[1]/n),maxTV=fmt(m[2]),maxPerr=fmt(m[3]),maxLogErr=fmt(m[4]),massErr=fmt(m[5]),nonfinite=0,neg=0,flips=int(s[6]),clear=int(s[7]),maxFlipMargin=fmt(m[8]),unequalLog=int(s[9]))
        return ('PASS' if m[2]<=2e-5 and m[3]<=1e-5 and m[5]<=1e-5 and s[7]==0 else 'FAIL'),fields

def cases():
    for i in range(384):yield 'single',str(i),[i]
    for chunk in np.arange(384).reshape(-1,128):yield 'alphabet',str(chunk[0]),chunk.tolist()
    rng=np.random.default_rng(870087)
    for n in range(1,129):yield 'uniform',str(n),rng.integers(384,size=n).tolist()
    for pat in ['~','＊','。','我','貓','我愛你。','~。~\n','貓幸＊貓','愛你我愛她']:
        yield 'motif' if len(pat)>1 else 'constant',repr(pat),[vocab.index(c) for c in itertools.islice(itertools.cycle(pat),128)]
    for seed in range(870000,870024):
        text=stock.generate('~',80,seed=seed,temperature=0.85)
        assert len(text)==81 and '＊' not in text and text.startswith('~')
        yield 'poem',str(seed),[vocab.index(c) for c in text]

def stats_check(stat):
    saved={x.split()[0]:x for x in lines if ' cases=' in x}
    print('SUMMARY: independent metrics vs peer, unrounded comparisons for threshold classifications')
    missing=set(saved)-set(stat);print('missing summaries',missing);assert not missing
    mismatches=[]; checks=0
    for name,store in stat.items():
        verdict,fields=store.results();print(name,verdict,*[f'{k}={v}' for k,v in fields.items()])
        if name in saved:
            key,v,*items=saved[name].split();r=dict(item.split('=',1) for item in items)
            vals={k:str(a) for k,a in fields.items()}; vals['verdict']=verdict;r['verdict']=v
            for k,val in vals.items():
                checks+=1
                if r[k]!=val:mismatches.append((name,k,val,r[k]))
            if float(fields['maxTV'])>0:
                checks+=1
                if r['worstTV']!=max(store.worst,key=lambda v:v[0])[1]:mismatches.append((name,'worstTV',max(store.worst),r['worstTV']))
        if store.ties and (name=='A32/ALL' or name.endswith('/multi')):print(name,'near tie flips (row 0-based, old, new, stock top-two P gap):',store.ties)
    print('printed peer summaries',len(saved),'fields checked',checks,'mismatches',mismatches,flush=True)
    assert not mismatches

def lag_diagnostic():
    # Recompute with the stated rounding/order convention; second check uses
    # different row reference, no cached states, all stages in column form.
    designs=defaultdict(list); obs=defaultdict(list);other=defaultdict(list)
    for text in blind.DIAG:
        ids=stock.encode(text);n=len(ids);lp,cache=stockseq(ids)
        print('diag',repr(text),'stock top',repr(vocab[lp[-1].argmax()]),'P',format(np.exp(lp[-1].max()),'.10f'))
        assert format(np.exp(lp[-1].max()),'.10f') in get('diagnostic '+repr(text)+' stock top')
        x=E.T[ids];tri=np.tril_indices(n); cc={};own(ids,record=cc)
        for layer,group in enumerate([paths[:2],paths[2:4],paths[4:]]):
            z=x/np.sqrt(np.mean(x*x,axis=-1,keepdims=True)+1e-6)
            for key in group:
                slot=2 if key=='pointer' else int(key[-1]); field=key if slot!=2 else 'copy';att=cache[field]
                center=lambda a:(a-a.diagonal()[:,None])[tri]
                pos=W['position.'+str(slot)][:n,:n]
                obs[key].append(center(np.log(np.where(att>0,att,1))-pos))
                q=z@W[key+'.q'].T;k=z@W[key+'.k'].T
                def shifted(t):return np.pad(t,((1,0),(0,0)))[:n,:]
                design=np.empty((len(tri[0]),16));
                for col in range(16):
                    u=shifted(q) if col>=8 else q; v=shifted(k) if col%8>=4 else k
                    part=slice(32*(col%4),32*(col%4+1))
                    design[:,col]=center(u[:,part]@v[:,part].T)
                designs[key].append(design)
                i,j=tri
                other[key].append(np.max(np.abs(np.log(cc[field][i,j]/cc[field][i,0])-np.log(att[i,j]/att[i,0]))))
                if key!='pointer':x=x+(att@(z@W[key+'.v'].T))@W[key+'.o'].T
            if layer<2:x=x+cache[f'layers.{layer}.mlp']@W[f'layers.{layer}.second'].T
    print('lag regression independently rebuilt: first 64 delayed of 128, remainder current; 1e-6 RMS')
    mx=[];cur=[]
    for key in paths:
        X=np.vstack(designs[key]);Y=np.hstack(obs[key]);rule=np.zeros(16);rule[2:6]=1
        rank=np.linalg.matrix_rank(X); beta=np.linalg.pinv(X)@Y*np.sqrt(128)
        mx.append(abs(X@rule/np.sqrt(128)-Y).max());cur.append(abs(X[:,:4].sum(1)/np.sqrt(128)-Y).max())
        print('fit',key,'rows',len(Y),'rank',rank,'coeffMaxDelta',fmt(abs(beta-rule).max()),'fixed',fmt(mx[-1]),'all-current',fmt(cur[-1]),'own vs stock log odds first col',fmt(max(other[key])))
        assert rank==16 and abs(beta-rule).max()<1e-10 and mx[-1]<1e-12 and max(other[key])<1e-12
        assert f'lag={fmt(mx[-1])} current={fmt(cur[-1])}' in get(key+' rows ')
    print('worst lag',fmt(max(mx)),'worst all-current',fmt(max(cur)),flush=True)

@torch.inference_mode()
def run():
    lag_diagnostic()
    stat=defaultdict(Audit);abls=dict(epsilon_only={'eps':1e-5},heads_unlagged={'head_lag':'none'},pointer_unlagged={'pointer_lag':'none'},all_unlagged={'head_lag':'none','pointer_lag':'none'},wrong_half={'head_lag':'second','pointer_lag':'second'},shift={'copy_mode':'shift'},off={'copy_mode':'off'},swap={'swap_positions':True})
    seen={s[:j+1] for s in blind.DIAG for j in range(len(s))};cnt=defaultdict(int)
    cuts=defaultdict(list);future=defaultdict(int);cachedev=defaultdict(float);mask=[];batch=[];manifest=hashlib.sha256(); versiondiff=defaultdict(float)
    for g,name,ids in cases():
        cnt[g]+=1; t=len(ids); tag=g+'/'+name
        if cnt[g]==1 or g=='poem' and cnt[g]%6==0:print('evaluating',tag,now(),flush=True)
        manifest.update(json.dumps([g,name,ids]).encode());text=stock.decode(ids);assert ids==b.encode(text)
        keep=[text[:j] not in seen for j in range(1,t+1)]
        y,c=stockseq(ids);y32,_=stockseq(ids,stock32);T=toprob(y)
        ca={};cb={};cd={};cp={}
        A=np.log(a.forward(ids,ca).astype(float));B=b.forward(ids,cb);D=d.forward(ids,cd)
        assert B.dtype==np.float32 and D.dtype==np.float64
        ownP=own(ids,record=cp);stat['own64/ALL'].add(tag,y,np.log(ownP))
        versiondiff['own-A-vs-A32']=max(versiondiff['own-A-vs-A32'],tv(own(ids,'A'),toprob(A)).max())
        for label,cc in [('stock',c),('B32',cb),('B64',cd),('own64',cp)]:
            assert cc.keys()==c.keys()
            for key,value in cc.items():
                assert np.isfinite(value).all() and value.shape==c[key].shape
                cachedev[label,key]=max(cachedev[label,key],abs(value-c[key]).max())
                if not key.endswith('mlp'):future[label]+=np.count_nonzero(value[np.triu_indices(t,1)])
        for key in paths:future['A32']+=np.count_nonzero(np.triu(ca[key] if key!='pointer' else ca['joint'][:,384:],1))
        for label,x in [('A32',A),('B32',B),('B64',D),('stock',y),('Torch32',y32)]:
            stat[label+'/ALL'].add(tag,y,x)
            if label!='stock':stat[label+'/novel'].add(tag,y,x,keep)
            if label in ('A32','B32','B64'):stat[label+'/'+g].add(tag,y,x)
        stat['B32-vs-Torch32/ALL'].add(tag,y32,B)
        if t==128:
            for n in [1,2,7,63,64,65,127]:
                part=ids[:n]
                for label,full,short in [('A32',toprob(A),a.forward(part).astype(float)),('B32',toprob(B),toprob(b.forward(part))),('B64',toprob(D),toprob(d.forward(part))),('stock',T,toprob(stockseq(part)[0]))]:
                    cuts[label].append(tv(full[:n],short).max())
        if g=='poem':
            mask.extend(T[:,1]);batch.append(ids)
        if t>1:
            for key,kwargs in abls.items():
                u=b.forward(ids,**kwargs);stat[key+'/multi'].add(tag,y,u)
                if g=='poem':
                    stat[key+'/poem'].add(tag,y,u)
                    selfp=own(ids,key);versiondiff[key]=max(versiondiff[key],tv(selfp,toprob(u)).max());stat['own64-'+key+'/poem'].add(tag,y,np.log(selfp))
    print('input manifest',manifest.hexdigest(),'counts',dict(cnt));assert manifest.hexdigest() in report
    assert len(batch)==24
    # Peer batch is the first 8, not extra fresh poems.
    for j in range(0,len(batch),8):
        cohort=batch[j:j+8];out=stock.forward(torch.tensor(cohort)).numpy(); test=b.forward(cohort)
        assert out.shape==test.shape==(8,81,384)
        stat['B32/batch' if j==0 else 'B32/extraBatch'+str(j)].add('batch',out.reshape(-1,384),test.reshape(-1,384))
    print('batch rerun uses first 8 of same 24 poems, plus disjoint remaining groups')
    for what in cuts:
        print('cut check',what,'cases',len(cuts[what]),'maxTV',fmt(max(cuts[what])),'future nonzeros',future[what]);assert len(cuts[what])==91 and max(cuts[what])<=2e-5 and future[what]==0
        assert f'{what} 91 {fmt(max(cuts[what]))} ' in report
    for key in ('B32','B64','own64'):
        errs={k:v for (impl,k),v in cachedev.items() if impl==key}
        print(key,'maxCacheErr',fmt(max(errs.values())),*(f'{k}={fmt(v)}' for k,v in errs.items()))
        if key!='own64':
            cacheline=get(key+' maxCacheErr ');assert cacheline.split()[2]==fmt(max(errs.values()))
            assert all(f'{k}={fmt(v)}' in cacheline for k,v in errs.items())
    print('own independent implementations vs ports, max TV (A full battery, mutants poems)',{k:fmt(v) for k,v in versiondiff.items()});assert max(versiondiff.values())<2e-5
    print('poem id 1 raw',len(mask),'mean',fmt(np.mean(mask)),'peak',fmt(max(mask)),'sampled',sum(x.count(1) for x in batch))
    print('negative control power bar TV 2e-5, abs and mass 1e-5')
    for name in ('shift','off','swap'):assert float(stat[name+'/multi'].results()[1]['maxTV'])>2e-5
    for key in abls:assert stat[key+'/poem'].results()[1]['flips']==stat['own64-'+key+'/poem'].results()[1]['flips']
    assert stat['own64/ALL'].results()[0]=='PASS'
    stats_check(stat)
    print('recreating stock anchors and ritual',now(),flush=True)
    anchor=json.loads((peer/'anchors.json').read_text());assert anchor['sha256']==identity
    for case in anchor['cases']:
        ids=case['input_ids'];ly,c=stockseq(ids); sel=case['check_ids']
        assert np.array_equal(ly[-1,sel],case['stock_logp']) and case['copy_mass']==c['copy'][-1].sum()
    poem=stock.generate('~',80,temperature=0.85,seed=20261225)
    assert poem.encode()==(peer/'poem.txt').read_bytes();Path('poem.txt').write_bytes(poem.encode())
    print('anchors matched',len(anchor['cases']),'ritual poem 20261225 byte exact',sha('poem.txt'))
    print('fresh challenge seed 870088, lengths 1..128 uniform and duplicate-heavy',now(),flush=True)
    random=np.random.default_rng(870088)
    for category,alphabet in [('uniform',np.arange(384)),('small',np.array([0,1,2,3,4,5,6,259,377]))]:
        checks=defaultdict(Audit)
        for n in range(1,129):
            ids=random.choice(alphabet,n).tolist(); y,c=stockseq(ids)
            for key,x in [('B32',b.forward(ids)),('B64',d.forward(ids)),('own64',np.log(own(ids)))]:checks[key].add(category+'/'+str(n),y,x)
        for key,z in checks.items():
            verdict,f=z.results();print('fresh',category,key,verdict,*[f'{k}={v}' for k,v in f.items()],'ties',z.ties);assert verdict=='PASS'
    print('D87-v independent checks complete',now())
try:
    run()
finally:
    print('weights after',sha(weights),'sibling unchanged',before=={f:sha(f) for f in peer.iterdir() if f.is_file()})
    assert sha(weights)==identity and before=={f:sha(f) for f in peer.iterdir() if f.is_file()}
print('END PASS',now())
