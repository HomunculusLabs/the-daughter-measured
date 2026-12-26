"""D87 diagnostic comparison, after freezing A. No stock implementation inspected.
Only signatures, exception about the required rank, result and public cache.
"""
import sys
sys.dont_write_bytecode=True
from np_env import np
import blind
from diagnose import get_stock
from stock_api import torch, ROOT
from tables import load, digest
from datetime import datetime
import itertools


def fixtures():
    stock = get_stock()
    data=[]
    with torch.no_grad():
        for text in blind.DIAG:
            ids=stock.encode(text)
            cache={}
            y=stock.forward(torch.tensor([ids]), cache)[0].numpy()
            data.append((ids,y,{k:t[0].numpy() for k,t in cache.items()}))
    return data


def norm(center,eps):
    def f(x):
        z = x - x.mean(axis=1, keepdims=True) if center else x
        return z/np.sqrt((z*z).mean(axis=1, keepdims=True)+eps)
    return f


def errors(g,data):
    errors=[]
    for ids,y,c in data:
        tr={}
        p=g.forward(ids,tr)
        a=[abs(c[f'layers.{i}.heads.{j}']-tr[f'layers.{i}.heads.{j}']).max() for i in (0,1) for j in (0,1)]
        h=[abs(c[f'layers.{i}.mlp']-tr[f'layers.{i}.relu']).max() for i in (0,1)]
        d=abs(c['copy']-tr['joint'][:,384:]).max()
        errors.append([*a,*h,d,abs(np.log(p)-y).max(),(abs(p-np.exp(y)).sum(axis=1)/2).max()])
    return np.max(errors,axis=0)


def grid(data):
    model=blind.Blind(*load(),dtype=np.float64)
    print('on diagnostic calls only; max abs by component, last column worst row TV')
    print('norm eps score multiplier | A00 A01 A10 A11 ReLU0 ReLU1 copy logP TV')
    for center,eps,mult in itertools.product((False,True),(1e-5,1e-6,1e-8,0.0),(128**-0.5,1.0)):
        blind.unit=norm(center,eps)
        model.scale=mult
        print('LN' if center else 'RMS',eps,f'{mult:.5f}',*(f'{a:.5g}' for a in errors(model,data)))


if __name__=='__main__':
    print('Black box B',datetime.now().astimezone().isoformat(),digest('blind.py'))
    data=fixtures()
    grid(data)
    print('copy budget first few steps', [c['copy'].sum(axis=1)[:3] for _,_,c in data])
    print('weights',digest(ROOT/'model.safetensors'))
