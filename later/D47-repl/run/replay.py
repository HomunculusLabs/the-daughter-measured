"""D47 independent seed replay. Run first. No data are read from cut1."""
import sys
sys.dont_write_bytecode = True
from pathlib import Path
import gzip, hashlib, time, json, copy, os
import torch
HERE = Path(__file__).resolve().parent
assert HERE == Path.cwd()
sys.path.insert(0,str(HERE.parents[1]/'tools'))
from common import load, WDIR
WEIGHT=Path(WDIR)/'model.safetensors'
PIN='7a1e5c2a1074104870392f6f1f6995eb4e647aa276b9835d286857a66c36ba90'
PLAN='7515214e0bd818a8df6c8cc9a90192ebe1c4aa25e7bd36dbf9345f3ae165dbd3'
D42=HERE.parent/'20261224-wave5-D42'
D47=HERE.parent/'20261224-wave6-D47'
ARMS=('on','off')
TEMP=.85
DD=torch.float64
LENGTH=80

def digest(f): return hashlib.sha256(Path(f).read_bytes()).hexdigest()

def gate():
    w,p=digest(WEIGHT),digest('PREREG.md')
    assert (w,p)==(PIN,PLAN), (w,p)
    return dict(weights=w,prereg=p)

def sources():
    return {arm:[D47/f'poems-fresh-{arm}.jsonl.gz',D42/f'poems-{arm}.jsonl.gz',D42/f'poems-fresh-{arm}.jsonl.gz'] for arm in ARMS}

def manifest():
    return {'sources':{str(f.relative_to(HERE.parent)):digest(f) for paths in sources().values() for f in paths},'code':digest('replay.py'),**gate()}

def readpoems(path):
    with gzip.open(path,'rt',encoding='utf8') as r:
        out=[json.loads(line) for line in r]
    assert all(len(s)==81 and s[0]=='~' and '＊' not in s for s in out)
    return out

def pointer_off(model):
    # Replace only pointer-position scores, no edits to the stock object or file.
    clone=copy.copy(model)
    def masked(x,name,index):
        if name=='pointer':
            return x.new_full((x.size(0),x.size(1),x.size(1)),-torch.inf)
        return model._scores(x,name,index)
    clone._scores=masked
    return clone

def writer(lp):
    lp[...,1]=-torch.inf
    return torch.softmax(lp/TEMP,dim=-1)

def verify_library_rng():
    # Multinomial for one sample uses the exponential race. Check if a contiguous
    # race has exactly the stream of one race per step on this backend.
    x=torch.arange(1,385,dtype=DD).repeat(80,1)
    for seed in (4700001,4700913,374700145):
        g=torch.Generator().manual_seed(seed)
        direct=torch.cat([torch.multinomial(p,1,generator=g) for p in x])
        h=torch.Generator().manual_seed(seed)
        race=(x/torch.empty_like(x).exponential_(generator=h)).argmax(-1)
        if not torch.equal(race,direct) or not torch.equal(g.get_state(),h.get_state()):return False
    return True

def races(seeds,vector):
    z=torch.empty((len(seeds),LENGTH,384),dtype=DD)
    for row,seed in zip(z,seeds):
        g=torch.Generator().manual_seed(seed)
        if vector: row.exponential_(generator=g)
        else:
            for step in row: step.exponential_(generator=g)
    return z

@torch.inference_mode()
def main():
    ts=time.monotonic()
    tlog=[]
    def log(*args):
        text=' '.join(map(str,args)); tlog.append(text); print(text,flush=True)
    reg=manifest()
    m=load(threads=1)
    log('D47-repl | runs/20261224-wave6-D47 | D42 REUSED runs/20261224-wave5-D42')
    log('before replay weights',reg['weights'],'PREREG',reg['prereg'])
    log('cpu torch',torch.__version__,'nice',os.nice(0),'threads',torch.get_num_threads(),'dtype',m.embed.dtype,'~ + 80; temperature 0.85; id 1 masked')
    assert torch.get_num_threads()==1 and m.embed.dtype==DD
    v=verify_library_rng()
    log('Vector exponential race RNG vs stock multinomial (outcome + stream, 3x80):',v,'| replay mode:', 'bulk race' if v else 'individual torch.multinomial')
    for arm,files in sources().items():
        model=m if arm=='on' else pointer_off(m)
        data,oldA,oldB=[readpoems(f) for f in files]
        assert len(data)==len(oldA)==len(oldB)==10000
        for tag,base,poems in (('D47',4700001,data),('D42A',4200001,oldA),('D42B',4210001,oldB)):
            tests=(0,2071,5574,8211,9999)
            checks=sum(model.generate('~',80,temperature=TEMP,seed=base+i)==poems[i] for i in tests)
            log(arm,tag,'stock generate archive spot',f'{checks}/{len(tests)}','seed offsets',*tests)
            assert checks==len(tests)
        mismatches=badpoems=0
        for off in range(0,len(data),50):
            src=torch.tensor([model.encode(s) for s in data[off:off+50]])
            probs=writer(model.forward(src[:,:-1]))
            seeds=range(4700001+off,4700001+off+len(src))
            if v: got=(probs/races(seeds,True)).argmax(-1)
            else:
                got=torch.empty_like(src[:,1:])
                for seed,row,out in zip(seeds,probs,got):
                    gen=torch.Generator().manual_seed(seed)
                    out.copy_(torch.cat([torch.multinomial(step,1,generator=gen) for step in row]))
            wrong=(got!=src[:,1:])
            mismatches+=int(wrong.sum()); badpoems+=int(wrong.any(1).sum())
            if (off+len(src))%1000==0:
                print('replay',arm,off+len(src),'elapsed %.2fs'%(time.monotonic()-ts),flush=True)
        log('D47 exact causal replay',arm,'seeds 4700001..4710000','draw mismatches',f'{mismatches}/800000','poem mismatches',f'{badpoems}/10000')
        assert not mismatches
    log('after replay weights',gate()['weights'],'seconds %.3f'%(time.monotonic()-ts))
    assert manifest()==reg
    Path('replayed.json').write_text(json.dumps(dict(reg=reg,lines=tlog,bulk=v),ensure_ascii=False,indent=2)+'\n')
    print('Replay PASS',flush=True)

if __name__=='__main__':main()
