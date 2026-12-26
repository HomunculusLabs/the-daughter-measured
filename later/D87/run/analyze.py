"""D87 conformance run: dpy analyze.py | tee output.txt

Uses the pre-source frozen NumPy implementations. Torch only supplies stock
outputs and the generation corpus. All error aggregation is in double.
"""
import sys
sys.dont_write_bytecode=True
from np_env import np
from pathlib import Path
from datetime import datetime
import os, json, hashlib
from collections import defaultdict, Counter
from tables import ROOT, BASE, STOCK, digest, load
from blind import Blind, DIAG
from numpy_port import NumpyDaughter
from diagnose import get_stock, torch

POST='e0538fa5b60789445e7817c1da83540cb503d2c546abd09ae8fbfad7c268770f'
LOCKS={'PREREG.md':POST,'freeze_b.txt':'ffc62eeb3f33195231527aaea1795f2178368c8f6ed20e06860a0e4522b287cb',
       'blind.py':'44c885543f624775e738f13ee6d177efc2e2d34b36246e0a62df373789786500',
       'numpy_port.py':'b71d5d1ff8d89131c43a964bf45b421be2412cd9ceda9a2c595a75be5e38c709',
       'tables.py':'1518f3e185674c635a4bddfeeddace605bd368dbbd98f54d3f4debd7c93a6634'}

def gates(phase):
    print('GATES',phase,'sha256',flush=True)
    for name,expected in {**LOCKS,ROOT/'model.safetensors':STOCK,
          BASE/'daughter.py':'f1afeb0d0acbd0552134c7456c0be9619642d320530636df6fdfe314b4d35dfb',
          ROOT/'config.json':'36905e2a909714a867c95c0b68c1d2563d7e7048c81532bddb2acd359bc80092'}.items():
        actual=digest(name);print(name,actual);assert actual==expected
    for path in ('freeze.txt','freeze_b.txt'):
        for line in Path(path).read_text().splitlines():
            words=line.split()
            if len(words)==2 and len(words[-1])==64:
                assert digest(words[0])==words[-1],line
    print('GATES',phase,'PASS',flush=True)


def torch_eval(stock,ids):
    c={}
    y=stock.forward(torch.tensor([ids],dtype=torch.long),cache=c)
    return y[0].numpy(),{k:v[0].numpy() for k,v in c.items()}


def p64(logp):
    return np.exp(logp.astype(np.float64))


def row_tv(p,q):
    return 0.5*np.abs(p-q).sum(axis=-1)


def diagnostic(stock,port):
    """Repeat the post-A evidence on diagnostic prompts, never evaluation cases.
    Fit attention log-odds (position removed) against products of quarters
    of current or previous projections, each with its own coefficient.
    Public cache supplied only in this diagnostic, never for NumPy prediction.
    """
    print('\nA executed:',Path('freeze.txt').read_text().splitlines()[1])
    print('B executed:',Path('freeze_b.txt').read_text().splitlines()[0])
    print('A blind; B inferred from 7 short input calls via public cache BEFORE source read; input-rank traceback T=ids.shape[1] seen after A.')
    print('dpy: NumPy absent from site-packages; read-only local NumPy import via np_env.py, no installation. Daughter.load has no threads parameter; set torch.set_num_threads(1) around load.')
    print('B locks checked. Inspection afterward: daughter.py lines 13-14 RMS epsilon 1e-6; 38-44 key first 64 of 128 delayed, 0 at start; 46-70 returns logP, includes id 1; 81 generate masks 1.')
    print('A assumed 1e-5 and all current keys; returns probabilities. Position indices 0/1 by head, 2 pointer, repeated ids add. B uses two dot products; relies on stock -100000 upper triangles vs explicit -inf.')
    print('A grid excerpt: norm eps scale | A00 A01 A10 A11 ReLU0 ReLU1 copy logP TV')
    for line in Path('grid.txt').read_text().splitlines():
        if line.startswith(('RMS 1e-05 0.088','RMS 1e-06 0.088')):print(line)
    print('Intermediate (stock attention and previous ReLU supplied):',Path('lag.txt').read_text().splitlines()[1])
    print('Linear inversion of unscattered log scores, diagnostic only:')
    for line in Path('odds.txt').read_text().splitlines():
        if line.startswith('output.meaning'): print(line)
    print(Path('freeze_b.txt').read_text().splitlines()[-3]);print(Path('freeze_b.txt').read_text().splitlines()[-2])
    X=defaultdict(list);Y=defaultdict(list); delayfit=[]; curfit=[]; w=port.w
    for text in DIAG:
        ids=stock.encode(text); y,c=torch_eval(stock,ids);n=len(ids)
        print('diagnostic',repr(text),'stock top',repr(stock.vocab[y[-1].argmax()]),'P',f'{np.exp(y[-1]).max():.10f}')
        x=port.embedding[ids]; index=np.tril_indices(n)
        for i in range(3):
            z=x/np.sqrt((x*x).mean(axis=1,keepdims=True)+1e-6)
            for j in ([2] if i==2 else [0,1]):
                key='pointer' if i==2 else f'layers.{i}.heads.{j}'
                q=z@w[key+'.q'].T; k=z@w[key+'.k'].T
                mat=c['copy' if i==2 else key]
                # Row constants cancel on both channels, including joint softmax.
                assert np.all(mat[index]>0)
                obs=np.log(mat[index])-w[f'position.{j}'][:n,:n][index]
                obs-=(np.log(mat.diagonal())-w[f'position.{j}'].diagonal()[:n])[index[0]]
                lag=lambda v:np.vstack([np.zeros_like(v[:1]),v[:-1]])
                features=[]
                for u in (q,lag(q)):
                    for v in (k,lag(k)):
                        for l,r in zip(np.split(u,4,1),np.split(v,4,1)):
                            dots=l@r.T
                            features.append((dots-dots.diagonal()[:,None])[index])
                X[key].append(np.stack(features,1));Y[key].append(obs)
                if i<2:
                    x=x+mat@(z@w[key+'.v'].T)@w[key+'.o'].T
            if i<2: x=x+c[f'layers.{i}.mlp']@w[f'layers.{i}.second'].T
    print('Lag regression diagnostic only, 16 columns in order QK,QKprev,QprevK,QprevKprev x contiguous quarters. Rank, coeffs * sqrt(128), max error of fixed lag rule vs all-current.')
    for key in X:
        A=np.concatenate(X[key]);b=np.concatenate(Y[key]);coef,_,rank,_=np.linalg.lstsq(A,b,rcond=None)
        factor=np.sqrt(128); rule=np.array([0,0,1,1,1,1,0,0]+[0]*8)
        d=abs(A@rule/factor-b).max(); c=abs(A[:,:4].sum(1)/factor-b).max()
        delayfit.append(d);curfit.append(c)
        print(key,'rows',len(b),'rank',rank,'coef',np.round(coef*factor,7).tolist(),'dev',f'{abs(coef*factor-rule).max():.6g}',f'lag={d:.8g} current={c:.8g}')
    print(f'diagnostic lag odds worst {max(delayfit):.8g}; all-current worst {max(curfit):.8g}')


class Summary:
    def __init__(self):
        self.n=self.rows=self.flips=self.clear=self.bad=self.neg=self.diff=0
        self.s=self.tv=self.mass=self.err=self.lp=self.margin=0.
        self.where='';self.first=''
    def add(self,tag,y,other,keep=None):
        assert y.shape==other.shape
        if keep is not None:
            y=y[keep];other=other[keep]
            if len(y)==0:return
        self.n+=1;self.rows+=len(y)
        p=p64(y);q=p64(other)
        self.bad+=int((~np.isfinite(other)|~np.isfinite(q)).sum());self.neg+=int((q<0).sum())
        self.diff+=int((y!=other).sum());self.mass=max(self.mass,float(abs(q.sum(1)-1).max()))
        self.lp=max(self.lp,float(abs(other.astype(np.float64)-y).max()))
        delta=abs(p-q);self.err=max(self.err,float(delta.max()));tv=delta.sum(axis=1)*0.5
        self.s+=float(tv.sum())
        if tv.max()>self.tv:
            i=int(tv.argmax());self.tv=float(tv[i]);self.where=f'{tag}:row{i}:id{delta[i].argmax()}'
        flip=p.argmax(1)!=q.argmax(1)
        if flip.any():
            two=np.partition(p[flip],-2,axis=1)[:,-2:];m=two[:,1]-two[:,0]
            self.margin=max(self.margin,float(m.max()));self.flips+=len(m);self.clear+=int((m>2e-5).sum())
            if not self.first:
                i=int(np.flatnonzero(flip)[0]);self.first=f'{tag}:row{i}:{p[i].argmax()}->{q[i].argmax()}:gap={m[0]:.8g}'
    def ok(self):
        return (self.rows>0 and self.bad==self.neg==self.clear==0 and self.mass<=1e-5 and self.err<=1e-5 and self.tv<=2e-5)
    def show(self,name):
        print(f'{name} {"PASS" if self.ok() else "FAIL"} cases={self.n} rows={self.rows} probs={self.rows*384} meanTV={self.s/self.rows:.8g} maxTV={self.tv:.8g} maxPerr={self.err:.8g} maxLogErr={self.lp:.8g} massErr={self.mass:.8g} nonfinite={self.bad} neg={self.neg} flips={self.flips} clear={self.clear} maxFlipMargin={self.margin:.8g} unequalLog={self.diff} worstTV={self.where} firstFlip={self.first or "-"}')


def cases(stock):
    for i in range(384):yield 'single',str(i),[i]
    for i in range(0,384,128):yield 'alphabet',str(i),list(range(i,i+128))
    rng=np.random.default_rng(870087)
    for n in range(1,129):yield 'uniform',str(n),rng.integers(0,384,size=n).tolist()
    for x in ('~','＊','。','我','貓','我愛你。','~。~\n','貓幸＊貓','愛你我愛她'):
        yield 'constant' if len(x)==1 else 'motif',repr(x),stock.encode((x*128)[:128])
    for seed in range(870000,870024):
        text=stock.generate('~',n=80,temperature=0.85,seed=seed)
        ids=stock.encode(text)
        assert len(ids)==81 and ids[0]==0 and 1 not in ids
        yield 'poem',str(seed),ids


def battery(stock,s32,arrays,port,hi):
    print('\nEVAL D87: primary A32 and B32 vs default stock Torch float64; B64 diagnostic. A probability -> log in double. Compute probabilities exp(native log cast to double). Rows 0-based.')
    print('Bars 1e-5 mass & abs P, 2e-5 TV and flip margin; CPU. Config',stock.c)
    print('Uniform seed 870087 all lengths 1..128; 24 poems seeds 870000..870023 temp 0.85 prompt ~ plus 80 draws; 128-long repeats, alphabet and constants. Same texts for every port.')
    print('Case overlap: ALL includes required singletons and any prefixes also in diagnostic set. Novel excludes every prefix of each of the 7 diagnostic texts. Repeats within evaluation retained.')
    print('Controls: shift=roll input ids by +1 at scatter only; off=word-only softmax; swap exchanges position.0 and position.1 for both layers.')
    blind=Blind(*arrays);ablations={'epsilon_only':dict(eps=1e-5),'heads_unlagged':dict(head_lag='none'),
        'pointer_unlagged':dict(pointer_lag='none'),'all_unlagged':dict(head_lag='none',pointer_lag='none'),
        'wrong_half':dict(head_lag='second',pointer_lag='second'),
        'shift':dict(copy_mode='shift'),'off':dict(copy_mode='off'),'swap':dict(swap_positions=True)}
    stats=defaultdict(Summary);cachemax=defaultdict(float);prefix=defaultdict(float);count=Counter()
    seen={tuple(stock.encode(text[:i])) for text in DIAG for i in range(1,len(text)+1)}
    h=hashlib.sha256();mask=[];badfuture=Counter();lengths=set();tokens=set();anchors=[];batch=[]
    for group,name,ids in cases(stock):
        tag=group+'/'+name;h.update(json.dumps([group,name,ids]).encode())
        if group=='uniform':lengths.add(len(ids))
        if group=='alphabet':tokens.update(ids)
        y,c=torch_eval(stock,ids); y32,_=torch_eval(s32,ids)
        assert np.isfinite(y).all() and y.shape==(len(ids),384)
        assert port.encode(stock.decode(ids))==ids
        base=np.log(blind.forward(ids).astype(np.float64)); c32={};c64={}
        b=port.forward(ids,c32);db=hi.forward(ids,c64)
        assert b.dtype==np.float32 and db.dtype==np.float64 and c32.keys()==c64.keys()==c.keys()
        for label,cache in (('B32',c32),('B64',c64),('stock',c)):
            for key,v in cache.items():
                assert np.isfinite(v).all()
                cachemax[label,key]=max(cachemax[label,key],float(abs(c[key]-v).max()))
                if key=='copy' or '.heads.' in key:
                    badfuture[label]+=int(np.count_nonzero(np.triu(v,1)))
        novel=np.array([tuple(ids[:j]) not in seen for j in range(1,len(ids)+1)])
        for label,pred in [('A32',base),('B32',b),('B64',db),('Torch32',y32),('stock',y)]:
            stats[label,'ALL'].add(tag,y,pred)
            if label!='stock':stats[label,'novel'].add(tag,y,pred,novel)
            if label in ('A32','B32','B64'):stats[label,group].add(tag,y,pred)
        stats['B32-vs-Torch32','ALL'].add(tag,y32.astype(np.float64),b)
        if group=='poem':mask.extend(np.exp(y[:,1]))
        if len(ids)>1:
            for label,kw in ablations.items():
                alt=port.forward(ids,**kw)
                stats[label,'multi'].add(tag,y,alt)
                if group=='poem':stats[label,'poem'].add(tag,y,alt)
        if group in ('motif','constant','alphabet') or (group=='uniform' and len(ids)==128):
            for cut in (1,2,7,63,64,65,127):
                for label,full,partial in [('stock',y,torch_eval(stock,ids[:cut])[0]),('B32',b,port.forward(ids[:cut])),('B64',db,hi.forward(ids[:cut])),('A32',base,np.log(blind.forward(ids[:cut]).astype(np.float64)))]:
                    prefix[label]=max(prefix[label],float(row_tv(p64(full[:cut]),p64(partial)).max()));count[label]+=1
        if group=='motif' or (group=='poem' and len(batch)<8):
            if group=='poem':batch.append(ids)
        if (group=='single' and name=='0') or group=='motif' or (group=='alphabet' and name=='256'):
            idx=np.unique(np.r_[1,np.argsort(-y[-1])[:5],ids[-1]])
            anchors.append(dict(input_ids=ids,check_ids=idx.tolist(),stock_logp=y[-1,idx].tolist(),copy_mass=float(c['copy'][-1].sum())))
    assert len(lengths)==128 and len(tokens)==384
    print('input manifest sha256',h.hexdigest())
    for key,val in stats.items():
        val.show('/'.join(key))
    print('Cache absolute maxima vs stock')
    for label in ('B32','B64'):
        errors={k:v for (name,k),v in cachemax.items() if name==label}
        print(label,'maxCacheErr',f'{max(errors.values()):.8g}',*(f'{k}={v:.8g}' for k,v in sorted(errors.items())))
    print('prefix cut positions 1,2,7,63,64,65,127. Checks, max TV, exact nonzero future attention/copy entries in full cases (B and stock):')
    for label,mx in prefix.items():print(label,count[label],f'{mx:.8g}',badfuture[label] if label!='A32' else 'not counted')
    print('power guards',' '.join(f'{label}={stats[label,"multi"].tv:.8g}' for label in ('shift','off','swap')))
    power=all(stats[label,'multi'].tv>2e-5 for label in ('shift','off','swap'))
    causality=all(v<=2e-5 for v in prefix.values()) and not any(badfuture.values())
    print('NEGATIVE CONTROLS', 'PASS' if power else 'FAIL','PREFIX','PASS' if causality else 'FAIL')
    print('＊ id 1 in raw stock on poems, n',len(mask),'mean',f'{np.mean(mask):.8g}','peak',f'{np.max(mask):.8g}','generation suppresses; sampled ＊ count 0')
    print('Extra: batched on the first',len(batch),'poems')
    by=stock.forward(torch.tensor(batch)).numpy();cache={};out=port.forward(batch,cache)
    bm=Summary();bm.add('batch',by.reshape(-1,384),out.reshape(-1,384));bm.show('B32/batch')
    Path('anchors.json').write_text(json.dumps(dict(source='D87 stock CPU float64, last row raw, tolerance in probability space 1e-5',sha256=STOCK,cases=anchors),indent=2)+'\n')
    print('anchors.json',len(anchors),'cases',digest('anchors.json'))
    okA=stats['A32','ALL'].ok();okB=stats['B32','ALL'].ok();okD=stats['B64','ALL'].ok()
    print('VERDICT A32', 'PASS' if okA else 'FAIL','B32','PASS' if okB else 'FAIL','B64','PASS' if okD else 'FAIL')
    print('Prediction A (blind mismatch)', 'SUPPORTED' if not okA else 'REFUTED','B (reconciled parity)', 'SUPPORTED' if okB and power and causality else 'NOT ESTABLISHED')
    return power and causality and bm.ok()


@torch.inference_mode()
def run():
    print('D87 EIM-1 / 2026-12-25',datetime.now().astimezone().isoformat())
    gates('START')
    print('Python',sys.version.split()[0],'numpy',np.__version__,'torch',torch.__version__,'nice',os.nice(0),'threads',torch.get_num_threads())
    print('ENV', {k:os.getenv(k) for k in ('MKL_NUM_THREADS','OMP_NUM_THREADS','OPENBLAS_NUM_THREADS')})
    stock=get_stock();s32=get_stock(torch.float32);arrays=load();cfg,vocab,w=arrays
    assert cfg==stock.c and vocab==stock.vocab and set(w)==set(stock.W)
    assert all(np.array_equal(w[key],stock.W[key].numpy()) and not w[key].flags.writeable for key in w)
    print('Independent loader verified',len(w),'of',len(stock.W),'tensors,',sum(v.size for v in w.values()),'values exact, read-only; config/vocab exact')
    for j in range(3):
        a=w[f'position.{j}'];print('future values position',j,np.unique(a[np.triu_indices(128,1)]))
    port=NumpyDaughter(*arrays);hi=NumpyDaughter(*arrays,dtype=np.float64)
    print('Input & output dictionary max errors float64',abs(hi.embedding-stock.embed.numpy()).max(),abs(hi.unembed-stock.unembed.T.numpy()).max())
    diagnostic(stock,hi)
    print('Starting held-out battery',flush=True)
    guards=battery(stock,s32,arrays,port,hi)
    poem=stock.generate('~',n=80,temperature=0.85,seed=20261225)
    Path('poem.txt').write_text(poem,encoding='utf-8')
    print('poem.txt stock seed=20261225 prompt=~ temp=0.85 n=80 sha256',digest('poem.txt'))
    print('analyze.py sha256',digest('analyze.py'),'guard checks',guards)
    gates('END');print('END',datetime.now().astimezone().isoformat())
    assert guards

if __name__=='__main__':run()
