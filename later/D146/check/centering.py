"""Resolve reduction-order roundoff in D146-v. dpy centering.py after replay.py."""
import sys
sys.dont_write_bytecode=True
from pathlib import Path
import torch as t, copy, gzip, hashlib, ast, re
here=Path.cwd(); assert here==Path(__file__).resolve().parent
src=here.with_name('20261227-burn-D146'); sys.path.insert(0,str(here.parents[1]/'tools'))
from common import WDIR,load
stockfile=Path(WDIR)/'model.safetensors'
def digest(p): return hashlib.sha256(p.read_bytes()).hexdigest()
replay=Path('replay.log').read_text(); rec=(src/'output.txt').read_text()
assert digest(stockfile) in replay and digest(src/'analyze.py') in replay and digest(src/'poems.txt.gz') in replay
m=load(threads=1); w=m.W; D=w['descriptors']; eye=t.eye(D.size(0),dtype=D.dtype)
ids=m.encode('~。\n？！'); Q=t.linalg.qr(D.T,mode='reduced').Q; Pi=Q@Q.T
pages=t.tensor([m.encode(x.replace('⏎','\n').replace('␣',' ')) for x in gzip.decompress((src/'poems.txt.gz').read_bytes()).decode().splitlines()])
assert pages.shape==(1536,81)
with open('centering.log','w',buffering=1) as f, t.inference_mode():
    def report(*args):print(*args,file=f);print(*args,flush=True)
    report('D146-v center reference reduction layout diagnosis; stock parity established in replay.log')
    models={r:copy.copy(m) for r in ['source','transposed','R','N','P']}
    for side,field in [('input','embed'),('output','unembed')]:
        T=getattr(m,field).T; original=T.clone(); ordinary=T.clone()
        original[:,ids]=T[:,ids].mean(dim=1,keepdim=True)
        ordinary.T[ids]=T.T[ids].mean(dim=0)
        report(side,'changed mean layout: table entries different',int((ordinary!=original).sum()),'max',float((ordinary-original).abs().max()))
        setattr(models['source'],field,original.T);setattr(models['transposed'],field,ordinary.T)
        for r,K in [('R',w[side+'.meaning']@D),('N',t.linalg.solve(eye+D@D.T,D@T.T).T.contiguous()@D),('P',T@Pi)]:
            S=w[side+'.word'] if r=='R' else T-K
            alt=T.clone(); alt[:,ids]=S[:,ids].mean(1,keepdim=True)+K[:,ids]
            setattr(models[r],field,alt.T)
    maxima={kind:{r:0. for r in 'RNP'} for kind in ['source','transposed']}; changed=0.
    for block in pages.split(64):
        Y={name:reader.forward(block[:,:-1]) for name,reader in models.items()}
        changed=max(changed,(Y['source']-Y['transposed']).abs().max().item())
        for a,table in maxima.items():
            for r in 'RNP': table[r]=max(table[r],float((Y[a]-Y[r]).abs().max()))
    report('same sign-mean edit: forward max |ΔlnP| solely changing reference reduction order',changed)
    for method,v in maxima.items():report(method,'reference error',v)
    assert maxima['transposed']==ast.literal_eval(re.search(r'center independent source-order roundoff max (\{[^}]+\})',replay)[1])
    for k,x in maxima['source'].items():assert ('center.'+k+' independent max error %.5g'%x) in rec
    assert digest(stockfile) in replay and digest(src/'analyze.py') in replay and changed<1.e-9
    report('source-order exact receipt max %.5g'%max(maxima['source'].values()), 'weights unchanged',digest(stockfile))
