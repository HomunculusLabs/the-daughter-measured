"""Freeze the independently inferred port before reading reference source."""
import sys
sys.dont_write_bytecode=True
from np_env import np
from tables import ROOT, digest
from numpy_port import NumpyDaughter
from datetime import datetime
print('D87 B before stock source inspection', datetime.now().astimezone().isoformat())
for path in ('PREREG.md','blind.py','numpy_port.py','tables.py','freeze.txt','diagnostic.txt','grid.txt','odds.txt','lag.txt',ROOT/'model.safetensors'):
    print(str(path),digest(path))
from blind import DIAG
for dtype in (np.float64,np.float32):
    g=NumpyDaughter.load(dtype=dtype)
    for text in DIAG:
        y=g.forward(g.encode(text))
        assert np.isfinite(y).all() and np.allclose(np.exp(y).sum(-1),1)
print('B ran without torch or daughter?', not any(k in sys.modules for k in ('torch','daughter')))
from infer import fixtures
for dtype in (np.float64,np.float32):
    g=NumpyDaughter.load(dtype=dtype)
    dev=[]
    for ids,y,c in fixtures():
        cc={}; logp=g.forward(ids,cc)
        assert cc.keys()==c.keys()
        dev.append([np.abs(logp-y).max(),(np.abs(np.exp(logp)-np.exp(y)).sum(axis=1)/2).max(),max(abs(cc[k]-c[k]).max() for k in c)])
    print('B diagnostic',dtype,'max |logp| error, max TV, max cache error',np.max(dev,axis=0))
print('weights after',digest(ROOT/'model.safetensors'))
