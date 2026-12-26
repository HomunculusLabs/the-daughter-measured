"""Post-A black box only. Inventory the public output/cache, no source read."""
import sys
sys.dont_write_bytecode=True
from stock_api import Daughter, torch, ROOT, digest
from np_env import np
from blind import Blind, DIAG
from tables import load
import inspect


def get_stock(dtype=torch.float64):
    torch.set_num_threads(1)
    kwargs={'threads':1} if 'threads' in inspect.signature(Daughter.load).parameters else {}
    m = Daughter.load(str(ROOT), dtype=dtype, **kwargs)
    torch.set_num_threads(1)
    assert torch.get_num_threads() == 1
    return m


def describe(a,path=''):
    if isinstance(a,dict):
        for k,v in a.items(): describe(v,path+'/'+str(k))
    elif isinstance(a,(list,tuple)):
        for i,v in enumerate(a): describe(v,path+'/'+str(i))
    elif torch.is_tensor(a):
        print(path,tuple(a.shape),a.dtype,'lo hi mean std',*(f'{x:.8g}' for x in (a.min(),a.max(),a.mean(),a.std())))
    else: print(path, type(a))


if __name__ == '__main__':
    from datetime import datetime
    print('B before source inspection',datetime.now().astimezone().isoformat(), 'frozen',digest('freeze.txt'))
    m=get_stock()
    guess=Blind(*load(), dtype=np.float64)
    with torch.no_grad():
        for s in DIAG:
            ids=m.encode(s)
            c={}
            try:
                y=m.forward(torch.tensor([ids],dtype=torch.long),cache=c)
            except Exception as err:
                raise SystemExit(f'{type(err).__name__}: {err}') from None
            tr={}
            p=guess.forward(ids,tr)
            print('prompt',repr(s),'type(ids)',type(ids))
            if s == DIAG[-1]:
                describe(y,'output'); describe(c,'cache')
            if torch.is_tensor(y):
                vals=y.reshape(-1,384)[-1]
                print('raw y', vals.min().item(),vals.max().item(), 'sum',vals.sum().item(),'logsumexp', vals.logsumexp(0).item())
                prob=vals if abs(vals.sum().item()-1)<1e-5 and vals.min()>=0 else vals.softmax(0)
                print('best',repr(m.decode([prob.argmax().item()])),prob.max().item(),'A TV last (inferred contract)',abs(prob.numpy()-p[-1]).sum()/2)
    print('B probe complete',digest(ROOT/'model.safetensors'))
