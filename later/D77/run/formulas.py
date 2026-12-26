"""D77: predeclared distance-law search, split by lag; no offset-specific fit."""
import sys
sys.dont_write_bytecode = True
import os
from pathlib import Path
HERE = Path(__file__).resolve().parent
assert Path.cwd() == HERE
os.environ['TMPDIR'] = str(HERE)
sys.path.insert(0, str(HERE.parents[1]))
import hashlib, math, struct, ctypes
import torch
from tools.common import load, WDIR
from safetensors import safe_open

EXPECTED = '7a1e5c2a1074104870392f6f1f6995eb4e647aa276b9835d286857a66c36ba90'
WEIGHTS = Path(WDIR) / 'model.safetensors'
SPECS = [(0., 2.5), (0., .7), (.7, .45)] # intercept, slope

def digest(f): return hashlib.sha256(Path(f).read_bytes()).hexdigest()
def tensorhash(v): return hashlib.sha256(bytes(v.contiguous().view(torch.uint8).flatten().tolist())).hexdigest()
def sha():
    value = digest(WEIGHTS)
    print('weights.sha256',value,flush=True)
    assert value == EXPECTED
    return value

def f(x): return struct.unpack('f',struct.pack('f',x))[0]
def lib(name):
    g = getattr(ctypes.CDLL(None),name)
    g.argtypes = [ctypes.c_float]
    g.restype = ctypes.c_float
    return g

def candidates(b, a):
    # k = t-j, inner quantity d=1+|k-1|. Store one value per legal diagonal.
    d = [1+abs(k-1) for k in range(128)]
    m32 = torch.tensor(d,dtype=torch.float32)
    logs = {
        'math.log64': [math.log(x) for x in d],
        'math.log1p64': [math.log1p(x-1) for x in d],
        'f(log64)': [f(math.log(x)) for x in d],
        'libm.logf': list(map(lib('logf'),d)),
        'libm.log1pf': [lib('log1pf')(x-1) for x in d],
        'torch.log32': m32.log().tolist(),
        'torch.log1p32': (m32-1).log1p().tolist(),
    }
    for which,L in logs.items():
        for mode in ['64','32','params32','product32']:
            aa,bb = (f(a),f(b)) if mode in ['32','params32'] else (a,b)
            mid = f if mode in ['32','product32'] else float
            for neg in [False,True] if b==0 else [False]:
                vals = [-mid(aa*l) if neg else bb-mid(aa*l) for l in L]
                key = which+':'+mode+(':neg' if neg else ':sub')
                yield key,torch.tensor(vals,dtype=torch.float32)

def recover(m):
    print('\n[F] stored-bit test; t=row query, j=column key, k=t-j, d=1+|k-1|. j>t sentinel -100000')
    print('D09 / D15 approximate hypothesis b - a*ln(d); D77 tests exact bits, sign of zero included')
    print('64=double products/sums; 32=float32 params, rounded product and result; params32=only params rounded before double math; product32=only product rounded before last subtraction. All results float32. neg=negate product; sub=intercept minus product.')
    k = torch.arange(128)[:,None]-torch.arange(128)[None,:]
    train=(k>=0)&(k<64); test=(k>=64); masked=(k<0)
    print('split k=0..63 / k=64..127 cells per table:', int(train.sum()),int(test.sum()), 'masked',int(masked.sum()),'legal',int((k>=0).sum()),'shape 128x128')
    raw = {}
    with safe_open(str(WEIGHTS), framework='pt',device='cpu') as s:
        for i in range(3): raw[i]=s.get_tensor(f'position.{i}')
    rec = {}; exact = True; total = 0; mismatch = 0; portable_wrong=0
    for i,(b,a) in enumerate(SPECS):
        y=raw[i]; name=f'position.{i}'
        assert y.dtype == torch.float32 and y.shape == (128,128) and torch.equal(y.double(),m.W[name])
        print(f'{name}: b={b:.2f} a={a:.2f} stored={y.dtype} peak={float(y[1,0]):.10f} future unique={y[masked].unique().tolist()}')
        print('  offsets 0..5:', ' '.join(f'{float(y[u,0]):+.10f}' for u in range(6)))
        fits=[]
        for method,ds in candidates(b,a):
            yhat = torch.where(masked, -100000., ds[k.clamp_min(0)])
            ne = (yhat.view(torch.int32) != y.view(torch.int32))
            fits.append((int(ne[train].sum()),method,yhat,ne))
        # Candidate order, then split performance, not holdout fit, breaks ties.
        best,method,pred,ne=min(fits,key=lambda r:r[0])
        same = [key for n,key,_,_ in fits if n==best]
        print('  candidates',len(fits),'best-on-train',len(same),'selected',method)
        print('  train ties (holdout mismatches):',' '.join(f'{key}({int(err[test].sum())})' for n,key,_,err in fits if n==best))
        for n,key,_,err in fits:
            if key in ('math.log64:64:sub','torch.log32:32:sub','libm.logf:32:sub'):
                print('  contrast',key,'wrong total',int(err.sum()))
        print(f'  selected wrong train {best}, heldout {int(ne[test].sum())}, masked {int(ne[masked].sum())}; bit-exact {int((~ne).sum())}/{ne.numel()} max_abs {float((pred-y).abs().max()):.9g}')
        if ne.any():
            bad = k[ne].unique().tolist()
            print('  bad offsets',bad)
            print('  examples (k, observed, predicted)',[(u,y[u,0].item(),pred[u,0].item()) for u in bad[:10] if u>=0])
            exact=False
        total+=ne.numel(); mismatch+=int(ne.sum())
        print('  stored.sha256',tensorhash(y),'recreated.sha256',tensorhash(pred))
        # A single readable recipe valid on all arms, separate from tie-breaking.
        def scalar(u):
            if u<0: return -100000.
            L=f(math.log(1+abs(u-1)))
            prod=f(f(a)*L)
            return -prod if i!=2 else f(f(b)-prod)
        uniform=torch.tensor([[scalar(t-j) for j in range(128)] for t in range(128)],dtype=torch.float32)
        portable_wrong+=int((uniform.view(torch.int32)!=y.view(torch.int32)).sum())
        rec[name]=pred.double()
    print(f'F exact={exact} bits matching entries={total-mismatch}/{total} mismatches={mismatch} (including future and signed zeros)')
    print(f'Common scalar recipe: f=IEEE binary32 round; L=f(ln(1+abs(k-1))) from double; P0=-f(f(2.50)*L), P1=-f(f(0.70)*L), P2=f(f(0.70)-f(f(0.45)*L)); k<0 use -100000. Wrong {portable_wrong}/{total}')
    assert not exact or portable_wrong==0
    if exact:
        from copy import copy
        q=copy(m); q.W={**m.W,**rec}
        ids=torch.randint(0,m.c['vocab'],(3,128),generator=torch.Generator().manual_seed(77))
        c={}; d={}; ref=m.forward(ids,c); alt=q.forward(ids,d)
        err=max([float((ref-alt).abs().max())]+[float((c[key]-d[key]).abs().max()) for key in c])
        print('  all tables recreated: forward/cache max_abs',err,'at length 128')
        assert err==0.
    return exact

if __name__ == '__main__':
    sha()
    with torch.inference_mode(): recover(load(threads=1))
    sha()
