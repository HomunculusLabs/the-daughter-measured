"""Paired Monte Carlo summaries, at poem level. All tests use linear contrasts."""
import sys
sys.dont_write_bytecode=True
from engine import *
Z=2.498

def CI(x,scale=1.):
    x=x.double()*scale
    assert x.ndim==1 and t.isfinite(x).all()
    a=x.mean().item(); se=x.std().item()/math.sqrt(len(x))
    return a,se,a-Z*se,a+Z*se

def fmt(r):
    a,s,l,h=r
    return f'{a:.6f} [{l:.6f}, {h:.6f}] SE {s:.6f}'

def row(name,x,scale=1.):
    r=CI(x,scale); print(f'{name:43s}',fmt(r)); return r

def ratio(name,x,d):
    d=d.double(); x=x.double(); a=x.mean()/d.mean()
    influence=(x-a*d)/d.mean()
    print(f'{name:43s}',fmt(CI(a+influence)),'percent',fmt(CI(a+influence,100)))

def call(label,x,sign,enabled=True):
    a,s,l,h=row(label,x)
    if not enabled: decision='UNRESOLVED denominator'
    elif min(sign*l,sign*h)>0: decision='SUPPORTED'
    elif max(sign*l,sign*h)<0: decision='REFUTED'
    else: decision='UNRESOLVED'
    print('DECISION',label,decision); return decision

def notes():
    print('Independent poems as units: paired normal intervals 98.75% z=2.498; fraction of means by delta method. Four preregistered linear contrasts; supporting intervals descriptive.')
    print('N planning from D74 page SD approx 1.02; n=4096 SE approx 0.016; quarter old page bar 0.037015. planning.py')
