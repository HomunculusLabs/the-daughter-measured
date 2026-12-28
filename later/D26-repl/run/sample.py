"""D26-repl | regenerate an entire arm independently, checking stock and immutable pins.
Run with the campaign dpy wrapper. No third-party analysis or cached poems used for generation.
"""
import sys
sys.dont_write_bytecode = True
from pathlib import Path
import os, time, datetime, json, gzip, hashlib, traceback
HERE = Path(__file__).resolve().parent
assert HERE == Path.cwd()
sys.path.insert(0, str(HERE.parents[1]))
STOCK = Path.home() / 'Projects/daughter-eim1'
MODEL = STOCK / 'weights/daughter-eim1/model.safetensors'
ORIG = HERE.parent / '20261224-wave4-D26'
PR = HERE / 'PREREG.md'
PIN = '7a1e5c2a1074104870392f6f1f6995eb4e647aa276b9835d286857a66c36ba90'
FROZEN = '629394c3ca9fd8049425a1d47691795b1fc7cf8072e7df114bf3ef24a5829634'
START = {'anchor':26000001, 'fresh':1726030001}
N, STEPS, BATCH = 20000, 80, 160

def sha(p):
    with open(p, 'rb') as fp:
        return hashlib.file_digest(fp, 'sha256').hexdigest()

def stamp():
    return datetime.datetime.now().astimezone().isoformat(timespec='seconds')

def pins(note, fn):
    weights, reg = sha(MODEL), sha(PR)
    fn(note, stamp(), 'weights sha256', weights, 'PREREG sha256', reg)
    assert (weights, reg) == (PIN, FROZEN), 'pin failure'

def load_cpu():
    import torch
    torch.set_num_interop_threads(1)
    from tools.common import load
    m = load(threads=1)
    assert torch.get_num_threads() == 1 and m.embed.device.type == 'cpu' and m.embed.dtype == torch.float64
    assert m.id['~']==0 and m.id['＊']==1
    return m

def draw(m, start, size, gate):
    """Append one key/value column per step to each attention bank. Use the
    projected dictionary directly for the first layer (time invariant)."""
    import torch as th
    from torch.nn.functional import linear
    w, width, vv = m.W, m.c['width'], len(m.vocab)
    def unit(x):
        return x / th.sqrt((x*x).mean(dim=-1,keepdim=True)+1.e-6)
    inputs = unit(m.embed)
    lut = {}
    for head in range(2):
        name = f'layers.0.heads.{head}'
        for kind in ('q','k','v'):
            key = name+'.'+kind
            lut[key]=linear(inputs,w[key])
    def buf():
        return th.empty(size,STEPS,width,dtype=inputs.dtype)
    chains = [f'layers.{l}.heads.{h}' for l in range(2) for h in range(2)]
    K = {name:buf() for name in chains+['pointer']}
    V = {name:buf() for name in chains}
    for k in K.values():
        k[:,0,:width//2].zero_()
    def attend(label, h, p, ch, pos):
        def project(letter):
            nm=label+'.'+letter
            return lut[nm][ch] if nm in lut else linear(h,w[nm])
        query = project('q')
        delay, now = project('k').chunk(2,dim=-1)
        keys=K[label]
        keys[:,pos,width//2:]=now
        if pos+1 < STEPS:
            keys[:,pos+1,:width//2]=delay
        dot=th.bmm(keys[:,:pos+1],query.unsqueeze(-1)).squeeze(-1)
        s=dot/(width**0.5)+w[f'position.{p}'][pos,:pos+1]
        if label=='pointer':
            return s
        values=V[label]
        values[:,pos]=project('v')
        ctx=th.bmm(s.softmax(dim=1).unsqueeze(1),values[:,:pos+1]).squeeze(1)
        return linear(ctx,w[label+'.o'])
    seeds=[th.Generator().manual_seed(i) for i in range(start,start+size)]
    data=th.zeros(size,STEPS+1,dtype=th.long)
    ref=[]
    for t in range(STEPS):
        cur=data[:,t]
        x=m.embed[cur]
        for l in range(2):
            z=None if l==0 else unit(x)
            both=attend(chains[l*2],z,0,cur,t)+attend(chains[l*2+1],z,1,cur,t)
            x=x+both
            mid=linear(unit(x),w[f'layers.{l}.first']).clamp_min_(0)
            x=x+linear(mid,w[f'layers.{l}.second'])
        z=unit(x)
        raw=linear(z,m.unembed)+w['bias'][t]
        ptr=attend('pointer',z,2,cur,t)
        joint=th.cat((raw,ptr),dim=1).softmax(dim=1)
        total=joint[:,:vv].scatter_add(1,data[:,:t+1],joint[:,vv:])
        logp=total.log()
        if gate:
            ref.append(logp[:8].clone())
        logp[:,1]=-th.inf
        probs=(logp/0.85).softmax(dim=1)
        data[:,t+1]=th.cat([th.multinomial(pr,1,generator=g) for pr,g in zip(probs.unbind(0),seeds)])
    if gate:
        diff=(m.forward(data[:8,:STEPS])-th.stack(ref,dim=1)).abs().max().item()
        gate('cache vs stock',8,'poems x',STEPS,'all logits (log probabilities), max abs',f'{diff:.10g}')
        assert diff < 1e-10
        good=sum(m.generate('~',STEPS,temperature=.85,seed=start+i)==m.decode(data[i].tolist()) for i in range(8))
        gate('stock generate first seeds match',f'{good}/8')
        assert good==8
    assert not (data[:,1:]==1).any()
    return [m.decode(row) for row in data.tolist()]

def replay(arm, report):
    pins('sample-start',report)
    if arm=='fresh':
        assert (HERE/'anchor.pass').is_file(), 'fresh is gated'
        assert (HERE/'anchor.pass').read_text().strip()==sha('analysis-anchor.txt'), 'invalid anchor receipt'
    try:
        m=load_cpu()
    except Exception:
        report('BLOCKED: venv or model load', traceback.format_exc())
        raise
    import torch
    report('dpy torch',torch.__version__, 'cpu threads',torch.get_num_threads(),'nice',os.nice(0),'precision',m.embed.dtype)
    report('stock daughter.py',sha(STOCK/'daughter.py'),'config',sha(MODEL.parent/'config.json'))
    report('sample.py sha256',sha('sample.py'))
    start = START[arm]
    report(arm, N, 'poems',f'{start}..{start+N-1}', 'prompt ~ T=0.85 steps', STEPS,'batch',BATCH)
    t0=time.monotonic()
    dest=HERE/(arm+'.jsonl.gz')
    tmp=dest.with_suffix('.part')
    with torch.inference_mode(), gzip.open(tmp,'wt',compresslevel=2, encoding='utf-8') as file:
        for i in range(0,N,BATCH):
            batch=draw(m,start+i,min(BATCH,N-i),report if not i else None)
            for text in batch:
                file.write(json.dumps(text,ensure_ascii=False)+'\n')
            count=i+len(batch)
            if count==BATCH or count%1600==0 or count==N:
                report('drew',count,'elapsed s',round(time.monotonic()-t0,2))
    if arm=='anchor':
        source=ORIG/'corpus.jsonl.gz'
        report('comparison only after generation: D26 archive sha256',sha(source))
        with gzip.open(tmp,'rt',encoding='utf-8') as a,gzip.open(source,'rt',encoding='utf-8') as b:
            left, right = [json.loads(r) for r in a], [json.loads(r) for r in b]
        ok=sum(x==y for x,y in zip(left,right))
        report('exact poem matches',f'{ok}/{N}','D26 archived length',len(right))
        if ok!=N:
            report('mismatch seeds:',[start+i for i,(x,y) in enumerate(zip(left,right)) if x!=y][:20])
        assert left==right and ok==N, 'anchor failure'
    tmp.replace(dest)
    report(dest.name, 'sha256',sha(dest))
    pins('sample-end',report)
    report('sample gate PASS', arm)

if __name__=='__main__':
    arm=sys.argv[1]
    assert arm in START
    with open(f'sample-{arm}.txt','w',encoding='utf-8',buffering=1) as fp:
        def log(*args):
            print(*args,file=fp)
            print(*args,flush=True)
        try:
            replay(arm,log)
        except Exception:
            log(traceback.format_exc())
            pins('exception',log)
            raise
