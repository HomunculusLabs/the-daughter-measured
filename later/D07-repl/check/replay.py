"""Stock regeneration, without importing or executing any worker code."""
import sys
sys.dont_write_bytecode = True
from pathlib import Path
import hashlib, json, os, time
sys.path.insert(0, str(Path('../../tools').resolve()))
from common import WDIR, load
import torch

torch.set_num_interop_threads(1)
weights = Path(WDIR) / 'model.safetensors'
subject = Path('../20261225-burn-D07-repl')
ref = Path('../20261224-wave1-D07')

def sha(f):
    return hashlib.sha256(f.read_bytes()).hexdigest()

def check():
    for f, expect in [(weights,'7a1e5c2a1074104870392f6f1f6995eb4e647aa276b9835d286857a66c36ba90'),(Path('PREREG.md'),'20b9adecb158da7f38307894a6ec5161ab7b443db21b998c107cec0d0935d158'),(subject/'PREREG.md','ac4dccb3348a506aee49990d345740059fd09500f431801a4e18f228e3cc3798')]:
        print(f,sha(f))
        assert sha(f)==expect

with Path('replay.txt').open('w',buffering=1) as log, torch.inference_mode():
    sys.stdout = log
    t0=time.monotonic()
    print('D07-repl-v | direct stock sample replay |',time.strftime('%FT%T%z'))
    check()
    model=load(threads=1)
    print('torch',torch.__version__, 'CPU',model.embed.device,model.embed.dtype,'threads',torch.get_num_threads(),'interop',torch.get_num_interop_threads(),'nice',os.nice(0))
    assert torch.get_num_threads()==1 and model.embed.dtype == torch.float64 and model.embed.device.type=='cpu'
    print('~ prompt plus 80 draws at temperature 0.85')
    ritual=model.generate('~',80,temperature=0.85,seed=20261225)+'\n'
    Path('poem.txt').write_text(ritual)
    assert ritual==(subject/'poem.txt').read_text()
    print('Outside measurements: 20261225 ritual poem matches',sha(Path('poem.txt')))
    allseeds={}; must=[]
    for name,first,n in [('anchor',1,100),('fresh',737102501,300)]:
        items=[json.loads(row) for row in (subject/(name+'.jsonl')).read_text().splitlines()]
        assert [j['seed'] for j in items] == list(range(first,first+n))
        for j in items:
            text=j['text']; ids=model.encode(text)
            assert len(text)==81 and text.startswith('~') and 1 not in ids and model.decode(ids)==text and j['seed'] not in allseeds
            allseeds[j['seed']]=text
        if name=='anchor': assert items[0]['text'] in (ref/'output.txt').read_text().splitlines()
        print(f'{name}: {first}..{first+n-1} n={n} | IDs, length, prompt, vocabulary OK')
        must+=list(range(first,first+n,10))+[first+n-1]
    order=must+[k for k in allseeds if k not in must]
    assert len(set(order))==len(allseeds)==len(order)
    for i,s in enumerate(order,1):
        g=model.generate('~',80,temperature=0.85,seed=s)
        assert g==allseeds[s], (s,g,allseeds[s])
        if i%50==0 or i==len(must): print(f'Regenerated {i}/{len(order)} exactly, {time.monotonic()-t0:.1f}s')
    print('All stock calls matched, including first anchor against original output.',len(allseeds),'unique seeds,',len(set(allseeds.values())),'distinct texts')
    check()
    print('Stock regeneration PASS')
    sys.stdout=sys.__stdout__
print('Replay finished. See replay.txt')
