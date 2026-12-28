"""Diagnostics only. Can an unrelated page's forecast clear the original point margins?"""
import sys
sys.dont_write_bytecode=True
from sample import torch as t,log,digest,expected,weights,json,Path,src

log('D194-v verifier-only unrelated-input check (not a new registered bar), code SHA256',digest(__file__))
assert digest('replay.pt') in Path('output.txt').read_text()
f,o=t.load('replay.pt',weights_only=True)
main=[i for i,w in enumerate(json.loads(Path('templates.json').read_text())) if w[1]=='main']
x=f['d'][main,0]; y=o['y'][main]; n=len(x); off=~t.eye(n,dtype=t.bool)
assert len(main)==768
log('Every off-diagonal main forecast x actual pair:',int(off.sum()),'point checks only, not independent trials. Mean forecast and actual unchanged by construction.')
for name,pred,true in [('balanced',x.mean(1),y.mean(1)),('A',x[:,0],y[:,0]),('B',x[:,1],y[:,1])]:
    sign=(pred[:,None]*true[None,:]>0).double()*100
    ae=abs(pred[:,None]-true[None,:]); zero=abs(true).mean()
    log(f'{name} correctly paired MAE {ae.diagonal().mean():.6f} pp, unrelated MAE {ae[off].mean():.6f} pp, zero {zero:.6f} pp; paired signs {sign.diagonal().mean():.6f}%, unrelated {sign[off].mean():.6f}%')
    assert ae[off].mean()>ae.diagonal().mean()
    if name!='balanced':assert sign[off].mean()<65 and ae[off].mean()>.8*zero
log('Worker snapshot and original weights still match',digest(weights))
assert json.loads(Path('snapshot.json').read_text())=={p.name:digest(p) for p in src.iterdir()}
assert digest(weights)==expected
