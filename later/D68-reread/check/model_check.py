"""D68-reread-v: independent generation anchor. Run only via campaign dpy, inside verifier run."""
import sys
sys.dont_write_bytecode=True
import gzip, json, hashlib
from pathlib import Path
from datetime import datetime
sys.path.insert(0, str(Path('../../tools').resolve()))
S=Path('../20261225-xmas-D68')
R=Path('../20261225-burn-D68-reread')
W=Path('~/Projects/daughter-eim1/weights/daughter-eim1')
F=Path('~/Projects/daughter-furnished')
weights=[p/'model.safetensors' for p in (W,F)]
def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def state():return [(sha(p),p.stat().st_mtime_ns) for p in weights]
pre=state()
assert pre[0][0]=='7a1e5c2a1074104870392f6f1f6995eb4e647aa276b9835d286857a66c36ba90'
assert pre[1][0]=='87d96e8032d4b12513b4e3afd1cfc7fa24f6a91d6b877406f6c3ca0081c59fff'
print('Start',datetime.now().astimezone().isoformat(),pre,flush=True)
import torch
from common import load, Daughter
torch.set_num_threads(1)
torch.set_grad_enabled(False)
stock=load(threads=1)
fork=Daughter.load(str(F))
assert torch.get_num_threads()==1 and all(t.device.type=='cpu' for m in (stock,fork) for t in m.W.values())
assert sha(W/'config.json')==sha(F/'config.json') and sha(W.parents[1]/'daughter.py')==sha(F/'daughter.py')
assert stock.W.keys()==fork.W.keys()
assert {k for k in stock.W if not torch.equal(stock.W[k],fork.W[k])}=={'bias'}
a,b=stock.W['bias'],fork.W['bias']
assert a.shape==b.shape==(128,384) and torch.all(a[0]==a) and torch.all(b[0]==b) and torch.all(b>=a)
columns=[i for i,d in enumerate(b[0]-a[0]) if d>0]
design=json.loads((S/'design.json').read_text())['edit']
assert len(columns)==len(design)==16 and sorted(e['id'] for e in design)==columns
assert all(a[0,e['id']]==e['old'] and b[0,e['id']]==e['new'] and stock.vocab[e['id']]==e['char'] for e in design)
print('Only output bias raised, 128 rows x 16 columns:',stock.decode(columns),'CPU threads',torch.get_num_threads())
# Regenerate from the same prompt, either by direct stock generate or replay on all stored prefixes.
# Under a causal model the logits at each stored prefix are the same as in generation (up to rounding).
# Use a single forward pass per poem group and exactly the independent draw stream for each seed.
# Equality at EVERY step implies the full rollout by induction; a mismatch triggers a direct recheck.
seeds=[]; targets={'stock':{},'fork':{}}
with gzip.open(S/'stock-poems.jsonl.gz','rt') as s, gzip.open(S/'fork-poems.jsonl.gz','rt') as f:
    for x,y in zip(s,f,strict=True):
        left,right=json.loads(x),json.loads(y)
        assert left['seed']==right['seed']
        if left['text'][1:41]==right['text'][1:41]:continue
        seed=left['seed'];seeds.append(seed)
        targets['stock'][seed]=left['text'];targets['fork'][seed]=right['text']
        if len(seeds)==480:break
assert len(seeds)==480
sample=sorted({seeds[0],seeds[119],seeds[120],seeds[-1],68000228,68000099})
print('Also direct generate() in both arms:',*sample,flush=True)
ledger={}; anomalies=[]
for arm,model in [('stock',stock),('fork',fork)]:
    for seed in sample:
        assert model.generate('~',80,temperature=0.85,seed=seed)==targets[arm][seed]
    count=0
    for start in range(0,len(seeds),16):
        group=seeds[start:start+16]
        inp=torch.tensor([model.encode(targets[arm][k][:-1]) for k in group])
        scores=model.forward(inp)
        scores[:,:,1]=-torch.inf
        probs=torch.softmax(scores/0.85,dim=2)
        for k,p in zip(group,probs,strict=True):
            generator=torch.Generator().manual_seed(k)
            generated='~'+model.decode([torch.multinomial(q,num_samples=1,generator=generator).item() for q in p])
            if generated!=targets[arm][k]:
                anomalies.append((k,arm))
                generated=model.generate('~',80,temperature=0.85,seed=k)
            assert generated==targets[arm][k], (arm,k)
            ledger[k,arm]=hashlib.sha256(generated.encode()).hexdigest();count+=1
    print(arm,'~ + 80 draws at T=0.85, matches',count,'/',len(seeds),'direct generate() sample',len(sample),flush=True)
ledger_lines=''.join(f'{k}\t{arm}\t{ledger[k,arm]}\n' for k in seeds for arm in ('stock','fork'))
assert ledger_lines.encode()==(R/'regenerated.tsv').read_bytes()
print('Independent causal prefix / RNG replay vs source texts and ledger',len(ledger),'of',len(ledger),'total. Direct rechecks due to anomalies:',anomalies)
print('Ledger sha256',sha(R/'regenerated.tsv'))
poem=stock.generate('~',80,temperature=0.85,seed=20261225)
assert (R/'poem.txt').read_text().split('\n',1)[1]==poem+'\n'
Path('poem.txt').write_text('Stock | seed 20261225 | ~ | T=0.85 | 80 draws\n'+poem+'\n')
print('Stock ritual matched 20261225',sha(Path('poem.txt')))
assert pre==state()
print('End',datetime.now().astimezone().isoformat(),'both SHA256 and mtimes unchanged',state(),'MODEL CHECK PASS')
