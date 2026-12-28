"""Verify raw ON/CUT without the generating worker's sampler. No writes outside this directory."""
import sys, time, os, hashlib, json, gzip
sys.dont_write_bytecode=True
from pathlib import Path
sys.path.insert(0,str(Path.cwd().parents[1]))
from tools.common import load, WDIR
import torch
assert os.nice(0)>=15
started=time.monotonic()
D=Path('../20261227-burn-D183'); H=Path('../20261227-burn-D111'); A=Path('../20261224-wave4-D34')
sha=lambda f:hashlib.sha256(f.read_bytes()).hexdigest()
W=Path(WDIR)/'model.safetensors'
WH='7a1e5c2a1074104870392f6f1f6995eb4e647aa276b9835d286857a66c36ba90'
log=[]
def show(*args):
    msg=' '.join(map(str,args)); print(msg,flush=True);log.append(msg)
assert sha(W)==WH
show('D183-v independent replay; weights before',sha(W),'PREREG-v',sha(Path('PREREG.md')))
m=load(threads=1)
assert torch.get_num_threads()==1 and m.embed.device.type=='cpu' and m.embed.dtype==torch.float64
show(torch.__version__,m.embed.dtype,m.embed.device,'threads',torch.get_num_threads(),'nice',os.nice(0),'D34 D111 D183 ~ T 0.85 ＊ suppressed, pointer on')
base=m._scores
head='layers.0.heads.0'
# Matrix of the CUT locations computed from the text itself. Slice to current T in free generation.
block=None
def edited(x, name, idx):
    y=base(x,name,idx)
    if name!=head:return y
    n=y.shape[-1]
    return y.masked_fill(block[:,:n,:n],float('-inf'))
def stops(strings):
    n=len(strings[0])-1
    b=torch.zeros(len(strings),n,n,dtype=torch.bool); indices=[]
    for a,t in enumerate(strings):
        assert t[0]=='~' and len(t)==n+1 and '＊' not in t
        for j,c in enumerate(t[:-1]):
            if c=='。':indices.append((a,j,t.rindex('~',0,j)))
    if indices:b[tuple(torch.tensor(indices).T)]=True
    return b
@torch.inference_mode()
def replay(rows,tag):
    global block
    count=0; stopct=[0,0]
    for width in sorted({len(a) for s,o,a,b in rows}):
        q=[r for r in rows if len(r[2])==width]
        for off in (0,1):
            m._scores=edited if off else base
            for i in range(0,len(q),12):
                grp=q[i:i+12]; texts=[row[2+off] for row in grp]; block=stops(texts)
                ids=torch.tensor([m.encode(t) for t in texts]); assert 1 not in ids
                cache={}; y=m.forward(ids[:,:-1],cache)
                assert ((cache[head][block]==0)==bool(off)).all() and (cache['copy'].sum((1,2))>0).all()
                stopct[off]+=int(block.sum()); y[:,:,1]=-torch.inf; probs=torch.softmax(y/0.85,dim=-1)
                for row,p,expected in zip(grp,probs,ids,strict=True):
                    g=torch.Generator().manual_seed(row[0]); seq=torch.cat([torch.multinomial(x,1,generator=g) for x in p.unbind()])
                    assert torch.equal(seq,expected[1:]),(row[0],off,(seq!=expected[1:]).nonzero())
                    count+=seq.numel()
    show(tag,'pairs',len(rows),'causal draws',f'{count}/{count}','stop-to-latest-~ gates ON CUT',*stopct)
    m._scores=base
    return count
@torch.inference_mode()
def independent_free(rows):
    global block
    # For prefix-dependent CUT, do not consult either archived text to construct the mask.
    f=m.forward
    def forward(ids,cache=None):
        global block
        block=stops([m.decode(r)+'?' for r in ids.tolist()])
        return f(ids,cache)
    for off in (0,1):
        m._scores=edited if off else base;m.forward=forward if off else f
        for r in rows:
            s=r[0]; text=r[2+off]; n=len(text)-1
            assert m.generate('~',n,temperature=.85,seed=s)==text
    m._scores=base; m.forward=f
    show('stock generate() + prefix-only CUT, ON and CUT exact, first 8 candidates, first 8 accepted and last accepted (union)',len(rows),'pairs')
rows=lambda r:[json.loads(k) for k in (r/'candidates.jsonl').read_text().splitlines()]
assert sha(H/'candidates.jsonl')=='99f66a559f0ca18b3dc42e4a7dc8dd2009e0abe6477f7c4389a3ac4864a1a472'
replay(rows(H)[:8],'D111 first 8/8')
arch=[]
for side in ('ON','CUT'):
    with gzip.open(A/f'corpus-{side}.txt.gz','rt') as f:arch.append([t.rstrip('\n').replace('⏎','\n') for t in f])
replay([(3400001+i,None,arch[0][i],arch[1][i]) for i in [0,1,2,998,999,1000,1001,1500,1999,2998,2999]],'D34 checkpoint sample')
assert m.generate('~',80,temperature=.85,seed=20261227)+'\n'==(D/'poem.txt').read_text()
show('stock poem.txt 20261227 byte match',sha(D/'poem.txt'))
fresh=rows(D);accepted=[r for r in fresh if r[1]]
independent_free(list({r[0]:r for r in fresh[:8]+accepted[:8]+accepted[-1:]}.values()))
assert replay(fresh,'D183 accepted + excluded')==2*sum(len(t)-1 for s,o,t,b in fresh)
assert sha(W)==WH
show('weights after',sha(W),'seconds',round(time.monotonic()-started,2),'PASS')
Path('replay.txt').write_text('\n'.join(log)+'\n')
