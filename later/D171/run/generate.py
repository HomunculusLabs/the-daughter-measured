"""D171 sampling stage. Run via dispatcher/dpy generate.py.
The only incoming data are the frozen threshold and weights; reader from D02-repl.
"""
import sys
sys.dont_write_bytecode = True
import csv, gzip, json, os, time, hashlib, traceback
from pathlib import Path
from datetime import datetime
HERE = Path(__file__).resolve().parent
assert HERE == Path.cwd() and __debug__
OLD = HERE.parent/'20261225-burn-D02-repl'
TOOLS = HERE.parents[1]/'tools'
ROOT = Path('~/Projects/daughter-eim1')
MODEL = ROOT/'weights/daughter-eim1/model.safetensors'
sys.path[:0] = [str(TOOLS),str(OLD)]
S,N,T,U,C,TEMP,CUES = 1971710000,24576,80,97,0.714310359104622,.85,'相不我'
PINS = {HERE/'PREREG.md':'65ad7fb42df5d971a91ac2d1efa2cf79807036652d29832fc51bd77dcb76226f',
        MODEL:'7a1e5c2a1074104870392f6f1f6995eb4e647aa276b9835d286857a66c36ba90',
        MODEL.with_name('config.json'):'36905e2a909714a867c95c0b68c1d2563d7e7048c81532bddb2acd359bc80092',
        ROOT/'daughter.py':'f1afeb0d0acbd0552134c7456c0be9619642d320530636df6fdfe314b4d35dfb',
        TOOLS/'common.py':'99b8ab5645c1c93a8c4d10b030f6e2fb8fce088603328debcd12e6d91d8e6cc5',
        OLD/'stream.py':'778fb406e17491aed237bbcf0b5db92b26ea651d2e44bdb5f3277c643c8da834',
        OLD/'cuts-C.tsv':'ea3f5ab5f63ff7cf3d3cda2e0245fe88f2bf035ea05d36f913f8991f3ce0ee08'}

def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def gate(label,log):
    log(label,datetime.now().astimezone().isoformat(timespec='seconds'))
    for p,h in PINS.items():
        got=sha(p); log(label,p.name,'sha256',got); assert got==h,p
    log(label,'generate.py sha256',sha(__file__))
    with (OLD/'cuts-C.tsv').open(encoding='utf8') as f:
        row,=[x for x in csv.DictReader(f,delimiter='\t') if x['layer']=='1' and int(x['neuron'])==U]
        assert row['target']=='相' and row['threshold_ge']==str(C)

def load_model(log):
    try:
        import torch as t
        from common import load, WDIR
        assert Path(WDIR)==MODEL.parent
        m=load(threads=1)
    except Exception as e:
        log('blocked:',repr(e)); raise
    assert t.get_num_threads()==1 and m.embed.device.type=='cpu' and m.embed.dtype==t.float64 and os.nice(0)>=15
    assert m.id['＊']==1 and len(m.vocab)==384 and m.id['相']==64 and 1 not in m.encode(CUES+'知見')
    log('model stock EIM-1',t.__version__,m.embed.dtype,m.embed.device,'nice',os.nice(0),'threads',t.get_num_threads())
    return m,t

def draw(lp):
    scaled=lp/TEMP; scaled[...,1]=float('-inf')
    return scaled.softmax(-1)

def generate(log):
    gate('GEN_PRE',log)
    m,t=load_model(log)
    from stream import Stream
    reader=Stream(m)
    z,j=m.encode('知見'); cue_ids=t.tensor(m.encode(CUES)); x=m.id['相']
    log(f'D171 L1 n{U} >= {C} target 相; seeds {S}..{S+N-1}; {N} stock poems, ~ + {T} draws at T={TEMP} id 1 blocked, inputs 0..79, total={N*T}')
    attn=m._scores
    # Observe final normalized states only, without changing the forward computation.
    seen=[]
    def observe(h,name,idx):
        if name=='pointer': seen.append(h)
        return attn(h,name,idx)
    t0=time.monotonic(); ma=mp=0.; raw=[]; evs=0; freq=t.zeros(384,dtype=t.long); highs=t.zeros_like(freq); nearest=float('inf')
    with t.inference_mode(),gzip.open('eligibility.tsv.gz','wt',encoding='utf8',compresslevel=2) as ef,gzip.open('poems.jsonl.gz','wt',encoding='utf8',compresslevel=2) as pf:
        print('seed','pos','cue','act','VZ','VJ','MZ','MJ',sep='\t',file=ef)
        for ix in range(0,N,64):
            batch=range(ix+S,min(S+N,ix+S+64)); b=len(batch)
            rng=[t.Generator().manual_seed(s) for s in batch]
            pages=[t.full((b,),m.id['~'],dtype=t.long)]; state=reader.blank(); acts=[]; logs=[]
            for pos in range(T):
                state,a,_,lp=reader.step(pages[-1],state,pos)
                acts.append(a[:,128+U].clone()); logs.append(lp)
                pages.append(t.cat([t.multinomial(p,1,generator=g) for p,g in zip(draw(lp),rng,strict=True)]))
            full=t.stack(pages,1); assert not (full==1).any()
            raw.append(full); ids=full[:,:T]
            for seed,p in zip(batch,full.tolist(),strict=True):
                print(json.dumps(dict(seed=seed,text=m.decode(p)),ensure_ascii=False),file=pf)
            cache={}; seen.clear(); m._scores=observe
            try: ref=m.forward(ids,cache)
            finally: del m._scores
            h,=seen; seen.clear()
            A=cache['layers.1.mlp'][:,:,U]
            mp=max(mp,float((ref-t.stack(logs,1)).abs().max()))
            ma=max(ma,float((A-t.stack(acts,1)).abs().max()))
            assert ma<1e-9 and mp<1e-9
            nearest=min(nearest,float((A-C).abs().min()))
            freq+=t.bincount(ids.flatten(),minlength=384)
            highs+=t.bincount(ids[A>=C],minlength=384)
            r,k=(ids[:,:,None]==cue_ids).any(2).nonzero(as_tuple=True)
            assert (k>0).all()
            v=draw(h[r,k]@m.unembed.T+m.W['bias'][k])[:,[z,j]]
            mix=draw(ref[r,k])[:,[z,j]]
            arr=t.cat([A[r,k,None],v,mix],1); assert t.isfinite(arr).all() and (arr[:,1:]>0).all()
            for i,p,c,row in zip(r.tolist(),k.tolist(),ids[r,k].tolist(),arr.tolist(),strict=True):
                print(S+ix+i,p,m.vocab[c],*row,sep='\t',file=ef)
            evs+=len(r)
            if (ix+b)%2048==0: print('sampling',ix+b,'elapsed',round(time.monotonic()-t0,1),flush=True)
            del h,cache,ref,logs,acts
        raw=t.cat(raw)
        probes=[0,N//2,N-1]
        for i in probes:
            assert m.decode(raw[i].tolist()).encode()==m.generate('~',T,temperature=TEMP,seed=S+i).encode()
        Path('poem.txt').write_text(m.generate('~',80,temperature=.85,seed=20261227),encoding='utf8')
    log('GENERATION PASS all positions vs stock max abs logP',mp,'n97',ma,'min |a-C|',nearest,'generate byte matches',[i+S for i in probes])
    log('all calls',int(highs.sum()),'correct',int(highs[x]),'targets',int(freq[x]),'false alarms',int(highs.sum()-highs[x]),'by cue',','.join(f'{m.vocab[i]!r}:{int(highs[i])}' for i in highs.argsort(descending=True).tolist() if i!=x and highs[i]))
    log('stock rows for matching',evs,'counts',[(c,int(freq[m.id[c]]),int(highs[m.id[c]])) for c in CUES])
    log('poem.txt stock excluded seed 20261227')
    for p in ['poem.txt','poems.jsonl.gz','eligibility.tsv.gz']: log('ARCHIVE',p,'sha256',sha(p))
    gate('GEN_POST',log); log('elapsed sampling %.2fs'%(time.monotonic()-t0)); log('GEN_COMPLETE PASS')

if __name__=='__main__':
    with open('generation.txt','w',encoding='utf8') as out:
        def log(*args): print(*args,file=out,flush=True)
        try: generate(log)
        except Exception:
            log(traceback.format_exc()); raise
        print('GEN_COMPLETE PASS',flush=True)
