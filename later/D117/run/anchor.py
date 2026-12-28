"""Read-only provenance check via campaign dpy anchor.py. No reader outputs accessed."""
import sys
sys.dont_write_bytecode=True
from prepare import P,ST,FK,COR,D,K,read,sha,now,js,write,display,verify_pins,data

def main():
    assert not P('anchor.json').exists()
    start=now(); verify_pins()
    inputs=[ST,FK,*COR,ST.with_name('config.json'),FK.with_name('config.json'),ST.parents[2]/'daughter.py',D/'design.json','anchor.py','key.json','draw.json']
    hashes={str(x):sha(x) for x in inputs}
    draw=read('draw.json'); assert hashes['key.json']==draw['files']['key.json']
    edits,control,eligible,info=data()
    key=read('key.json')
    sys.path.insert(0,str(P('../../tools').resolve()))
    from common import load,Daughter
    import torch
    torch.set_grad_enabled(False);torch.set_num_threads(1)
    s=load(threads=1); f=Daughter.load(str(FK.parent))
    assert torch.get_num_threads()==1 and s.vocab==f.vocab and s.c==f.c and s.W.keys()==f.W.keys()
    assert all(v.device.type=='cpu' for v in list(s.W.values())+list(f.W.values()))
    assert [k for k in s.W if not torch.equal(s.W[k],f.W[k])]==['bias']
    ids=sorted(e['id'] for e in edits)
    assert (s.W['bias']!=f.W['bias']).nonzero().tolist()==[[r,i] for r in range(128) for i in ids]
    for e in edits:
        i=e['id']; assert s.vocab[i]==e['char'] and (s.W['bias'][:,i]==e['old']).all() and (f.W['bias'][:,i]==e['new']).all()
    assert {s.vocab[i] for i in ids}==set(key['lists']['true'])
    for g in 'RVL':
        for c in key['lists'][g]:
            i=s.id[c];assert c in control and torch.equal(s.W['bias'][:,i],f.W['bias'][:,i])
    replay=[]
    for x in key['rows'][::K]:
        seed=x['seed']
        for m,lab,target in zip((s,f),('stock','fork'),eligible[seed],strict=True):
            t=m.generate('~',80,temperature=.85,seed=seed)
            assert t==target and (x['arm']!=lab[0].upper() or display(t)==x['text'])
            replay.append([seed,lab])
    ritual=s.generate('~',80,temperature=.85,seed=20261227)
    write('poem.txt','Stock | seed 20261227 | ~ | T=0.85 | 80 draws\n'+ritual+'\n')
    assert hashes=={str(x):sha(x) for x in inputs}
    result=dict(start=start,end=now(),inputs=hashes,torch=str(torch.__version__),threads=torch.get_num_threads(),count=len(s.W),columns=ids,bias_shape=list(s.W['bias'].shape),direct=replay,ritual=sha('poem.txt'))
    write('anchor.json',js(result))
    print('PASS both model SHA256 and corpus pins; edited columns',len(ids),'direct generation matches',len(replay),start,now())
if __name__=='__main__':main()
