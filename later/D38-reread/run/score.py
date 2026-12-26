"""Stock confidence on each re-read stanza; call via dpy only."""
import sys
sys.dont_write_bytecode=True
from unblind import checked,HERE,WEIGHT,EXPECTED,sha,Path,json,REGHASH,KEYHASH
sys.path.insert(0,str(HERE.parent.parent))
from tools.common import load,poem
import torch

def model_scores(key):
    h=sha(WEIGHT)
    assert h==EXPECTED
    m=load(threads=1)
    assert torch.get_num_threads()==1 and m.embed.device.type=='cpu'
    scores={}
    with torch.no_grad():
        for r in key:
            if r['sheet']==1: continue
            t='~'+r['text'].replace('⏎','\n')
            ids=torch.tensor(m.encode(t))
            assert 1 not in ids and m.decode(ids.tolist())==t
            lp=m.forward(ids[None,:-1])[0]
            assert torch.allclose(lp.exp().sum(-1),torch.ones(len(t)-1,dtype=lp.dtype))
            scores[r['id']]=float(lp[torch.arange(len(ids)-1),ids[1:]].mean().exp())
    art=poem(m,20261225)
    assert sha(WEIGHT)==h and len(scores)==721
    doc=dict(prereg=REGHASH,seal=sha('marks-locked.sha256'),key=KEYHASH,weights_start=h,weights_end=sha(WEIGHT),cpu_threads=torch.get_num_threads(),score_py=sha('score.py'),scores=scores,ritual=art)
    for p,s in [('poem.txt',art+'\n'),('confidence.json',json.dumps(doc,indent=1,ensure_ascii=False)+'\n')]:
        if Path(p).exists(): assert Path(p).read_text()==s
        else: Path(p).write_text(s)
    print('PASS model read only, stanza probabilities normalized, CPU threads=1')
    print('confidence.json',sha('confidence.json'),'poem.txt',sha('poem.txt'))
    return doc
if __name__=='__main__': model_scores(checked())
