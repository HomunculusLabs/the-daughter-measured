"""D109-v. Run dpy replay.py in verifier folder. No worker imports or writes."""
import sys
sys.dont_write_bytecode=True
import csv, datetime, gzip, hashlib, json, os, re, time
from pathlib import Path
from collections import Counter
HERE=Path(__file__).resolve().parent
assert Path.cwd()==HERE and HERE.name=='20261227-burn-D109-v'
SRC=HERE.with_name('20261227-burn-D109'); OLD=HERE.with_name('20261225-burn-D26-repl')
HOME=Path.home()/'Projects/daughter-eim1'; MODEL=HOME/'weights/daughter-eim1/model.safetensors'
sys.path.insert(0,str(HERE.parents[1]))
from tools.common import load
import torch as t
FIRST=2109100001; N=14400; NSTEP=80; TEMP=0.85
ORIG=(SRC/'output.txt').read_text()
PINS={MODEL:'7a1e5c2a1074104870392f6f1f6995eb4e647aa276b9835d286857a66c36ba90',
      SRC/'PREREG.md':'1ea86146947c08095f98204f338e05d11ae53fd7f856acd6328b183d1eabffe3',
      HERE/'PREREG.md':'fbd17e925a1de7d9dda1ba55232ce7ed3e1858e3d09c5275805ad7f21eb52445',
      HOME/'daughter.py':'f1afeb0d0acbd0552134c7456c0be9619642d320530636df6fdfe314b4d35dfb'}
def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def stamp(): return datetime.datetime.now().astimezone().isoformat(timespec='seconds')
def log(*args):
    print(*args,flush=True)
    with (HERE/'output.txt').open('a',encoding='utf8') as f: print(*args,file=f)
def pins(stage):
    log(stamp(),stage,'D109-v')
    for path,ref in PINS.items():
        got=sha(path); assert got==ref,(path,got)
        log(path.parent.name+'/'+path.name,got,'PASS')
    log('source output hash',sha(SRC/'output.txt'))
def stock():
    t.set_num_interop_threads(1); model=load(threads=1)
    log('torch',t.__version__,model.embed.device,model.embed.dtype,'threads',t.get_num_threads(),'interop',t.get_num_interop_threads(),'nice',os.nice(0))
    assert model.embed.device.type=='cpu' and model.embed.dtype==t.float64 and t.get_num_threads()==1 and os.nice(0)>=15
    assert model.vocab[1]=='＊' and model.vocab[0]=='~' and len(model.vocab)==384
    return model
def table(name,base=SRC):
    with (base/name).open(encoding='utf8',newline='') as f: return list(csv.DictReader(f,delimiter='\t'))
def archive(name,base=SRC):
    with gzip.open(base/name,'rt',encoding='utf8') as f: return [json.loads(l) for l in f]
def prefix_data():
    corpus=archive('new.jsonl.gz')
    assert len(corpus)==N and [k for k,_ in corpus]==list(range(FIRST,FIRST+N))
    sites=[]
    for seed,s in corpus:
        assert s.startswith('~') and len(s)==NSTEP+1 and '＊' not in s
        before,hit,after=s.partition('疼')
        if hit: sites.append((seed,len(before),bool(after),before+hit))
    records=table('prefixes.tsv')
    assert [(int(x['seed']),int(x['position']),bool(int(x['primary'])),json.loads(x['prefix_JSON'])) for x in records]==sites
    assert all(x['primary'] in ('0','1') for x in records)
    return corpus,sites

def integrity():
    allfiles={p.name:sha(p) for p in SRC.iterdir() if p.is_file()}
    Path('source_sha256.json').write_text(json.dumps(allfiles,sort_keys=True,indent=2)+'\n')
    log('snapshot original files',len(allfiles),'source_sha256.json')
    for key in ['PREREG.md','ADDENDUM.md','prepare.py','d26_draw.py','new.jsonl.gz','poem.txt','analyze.py','prefixes.tsv','subsets.tsv','sites.tsv','characters.tsv']:
        assert allfiles[key] in ORIG,key
        log('source pin matched output',key,allfiles[key])
    for path,digest in PINS.items():
        if path.parent!=HERE: assert ORIG.count(digest)==4
    assert (SRC/'d26_draw.py').read_bytes()==(OLD/'sample.py').read_bytes()
    assert json.loads((SRC/'ready.json').read_text())=={'count':N,'digest':allfiles['new.jsonl.gz'],'log':allfiles['preparation.txt'],'script':allfiles['prepare.py'],'prereg':allfiles['PREREG.md']}
    assert ORIG.startswith((SRC/'preparation.txt').read_text()) and ORIG.endswith('CHECKS PASS\n')
    attempt=(SRC/'preparation-attempt1.txt').read_text()
    assert 'assert HERE == Path.cwd()' in attempt and 'AssertionError' in attempt and 'FRESH prompt' not in attempt
    names=['sizing.py','PREREG.md','preparation-attempt1.txt','ADDENDUM.md','d26_draw.py','new.jsonl.gz','ready.json','output.txt','brief.md']
    ts=[(SRC/name).stat().st_mtime_ns for name in names]
    assert ts==sorted(ts)
    log('time order by mtime',*names,'; pinned calibration before draw; sampler byte-identical; ready and output header match')
    log('D26-repl fresh calibration pins',sha(OLD/'fresh.jsonl.gz'),sha(OLD/'fresh-sites.tsv'))
    assert sha(OLD/'fresh.jsonl.gz')=='f927984137853491f48e1be635127b754b1e2a666cc8d58102ee2a9fe1b8ba12'
    assert sha(OLD/'fresh-sites.tsv')=='35aecac33586a61777fb3f9b7316011a13b9c79de8958b9c3222db898778bf78'

def replay():
    start=time.monotonic(); pins('begin replay'); integrity(); m=stock(); corpus,sites=prefix_data()
    primary=[s for k,pos,b,s in sites if b]
    log('prompt ~ T=0.85 blocked id 1 steps',NSTEP,'seeds',FIRST,FIRST+len(corpus)-1,'poems',len(corpus),'first 疼',len(sites),'at position 1',sum(k==1 for _,k,_,_ in sites),'at 80',len(sites)-len(primary),'primary',len(primary),'distinct',len(set(primary)))
    assert (len(sites),len(primary),len(set(primary)))==(244,241,241)
    assert all(1 not in m.encode(s) for _,s in corpus)
    checks=[0,N//2,N-1]+[sites[k][0]-FIRST for k in (0,len(sites)//2,-1)]+[i-FIRST for i,_,b,_ in sites if not b]
    for idx in sorted(set(checks)):
        seed,text=corpus[idx]; assert m.generate('~',NSTEP,temperature=TEMP,seed=seed)==text
    assert m.generate('~',NSTEP,temperature=TEMP,seed=20261227)+'\n'==(SRC/'poem.txt').read_text()
    log('explicit stock generate matches',len(set(checks)),'spread incl hits and excluded endings; poem.txt exact date seed',20261227)
    # Inductive replay: each draw on the archived history, consuming the stock RNG in order.
    # With every draw equal there is no first differing token. Forward here is stock, not the worker cache.
    batch=32; verified=0
    with t.inference_mode():
        for i in range(0,N,batch):
            block=corpus[i:i+batch]; ids=t.tensor([m.encode(s) for _,s in block])
            lp=m.forward(ids[:,:-1]); lp[:,:,1]=-t.inf
            pr=(lp/TEMP).softmax(-1)
            for j,(seed,s) in enumerate(block):
                rng=t.Generator().manual_seed(seed)
                draws=t.cat([t.multinomial(row,1,generator=rng) for row in pr[j]])
                assert t.equal(draws,ids[j,1:]),(seed,(draws!=ids[j,1:]).nonzero())
                verified+=draws.numel()
            if (i+len(block))%4800==0: log('stock replayed',i+len(block),'elapsed',round(time.monotonic()-start,2))
    assert verified==N*NSTEP
    log('PASS fresh stock teacher-forced seeded draws',verified,'mismatches 0; compressed archive + prefixes.tsv agree')
    pins('end replay')
if __name__=='__main__':
    Path('output.txt').write_text('D109-v | fresh-instance same-model verification; independent code, fixed sample\n')
    replay()
