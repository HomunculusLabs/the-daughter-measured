"""Only after lock. With dpy: anchor.py. CPU generate() check, no custom model or on-disk edits."""
import sys
sys.dont_write_bytecode=True
from pathlib import Path
import json
from blind import sha, digest, asbytes, TARGET, WEIGHT, SRC, COR, ARMS, first, now

FORK=Path('~/Projects/daughter-furnished/model.safetensors')
EXPECT='87d96e8032d4b12513b4e3afd1cfc7fa24f6a91d6b877406f6c3ca0081c59fff'

def inputs():
    return {str(p):sha(p) for p in [WEIGHT, FORK, WEIGHT.with_name('config.json'), FORK.with_name('config.json'), WEIGHT.parents[2]/'daughter.py', SRC/'design.json', *COR,'blind.py','anchor.py','lock.json','construction.json']}

def regenerate():
    log={'start':now(), 'inputs':inputs()}
    assert sha(WEIGHT)==TARGET and sha(FORK)==EXPECT and EXPECT in (SRC/'fork.sha256').read_text()
    assert sha('ratings.json')==json.loads(Path('lock.json').read_text())['marks']
    sys.path.insert(0,str(Path('../../tools').resolve()))
    from common import load, Daughter
    import torch
    torch.set_num_threads(1);torch.set_grad_enabled(False)
    m=load(threads=1); f=Daughter.load(str(FORK.parent))
    assert torch.get_num_threads()==1 and m.vocab==f.vocab and m.c==f.c
    assert m.W.keys()==f.W.keys() and [k for k in m.W if not torch.equal(m.W[k],f.W[k])]==['bias']
    edit=json.loads((SRC/'design.json').read_text())['edit']
    cols=(m.W['bias']!=f.W['bias']).nonzero().tolist()
    assert cols==[[r,i] for r in range(128) for i in sorted(e['id'] for e in edit)]
    for e in edit:
        i=e['id']; assert m.vocab[i]==e['char']
        assert (m.W['bias'][:,i]==e['old']).all() and (f.W['bias'][:,i]==e['new']).all()
    log['edit']=''.join(e['char'] for e in edit)
    assert len(set(log['edit']))==16
    log['torch']=torch.__version__; log['threads']=torch.get_num_threads()
    eligible=first()
    print('GATES OK. Comparing both poems on every chosen seed to generate().',now(),flush=True)
    rows=[]
    for k,(seed,ts) in enumerate(eligible,1):
        for arm,model,target in zip(ARMS,[m,f],ts,strict=True):
            text=model.generate('~',80,temperature=0.85,seed=seed)
            if text!=target: raise AssertionError((arm,seed,'generate() mismatch'))
            rows.append(f'{seed}\t{arm}\t{digest(text.encode())}\n')
        if k%60==0: print(k,now(),flush=True)
    Path('regenerated.tsv').write_text(''.join(rows))
    log['replay']=sha('regenerated.tsv');log['matched']=len(rows)
    ritual=m.generate('~',80,temperature=0.85,seed=20261225)
    Path('poem.txt').write_text('Stock | seed 20261225 | ~ | T=0.85 | 80 draws\n'+ritual+'\n')
    log['ritual']=sha('poem.txt')
    log['end']=now(); assert inputs()==log['inputs']
    Path('anchor.json').write_bytes(asbytes(log))
    print('PASS',log['matched'],log['replay'],flush=True)

if __name__=='__main__': regenerate()
