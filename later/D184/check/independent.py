"""D184-v: independent utilities. No D184 source imported."""
import sys
sys.dont_write_bytecode=True
from pathlib import Path
import json, math, hashlib, os, csv, re, time
from collections import Counter,defaultdict
from itertools import pairwise, combinations
import torch
sys.path.insert(0, str(Path.cwd().parents[1]))
from tools.common import load, WDIR
assert Path.cwd().name=='20261227-burn-D184-v'
D=Path('../20261227-burn-D184')
W=Path(WDIR)/'model.safetensors'
PIN='7a1e5c2a1074104870392f6f1f6995eb4e647aa276b9835d286857a66c36ba90'
FROZEN='f2067409176f8bc5de76bab70ff00794e8df70337ab257699025bdeada6c02cd'
N=16384; FIRST=184280001; CAL=184270001; NC=4096; STEPS=80; TEMP=.85
M='月兒'; BR='。？！ ，\n~'; ARMS='SGTR'
B=4000; RSEED=184550184
torch.set_num_threads(1); torch.set_grad_enabled(False); torch.set_default_dtype(torch.float64)
def sha(x):return hashlib.sha256(Path(x).read_bytes()).hexdigest()
def checkpins():
    assert sha(W)==PIN and sha(D/'PREREG.md')==FROZEN
    return f'weights {sha(W)} PREREG {FROZEN}'
def logto(filename):
    f=open(filename,'w')
    def logger(*args):
        print(*args,file=f,flush=True); print(*args,flush=True)
    return logger
def jsonlines(fn):
    with open(D/(fn+'.jsonl')) as f: yield from map(json.loads,f)
def tab(fn):
    with open(D/(fn+'.tsv'),newline='') as f: yield from csv.DictReader(f,delimiter='\t')
def readj(fn):return json.loads((D/(fn+'.json')).read_text())
def chunks(rows,n):
    for j in range(0,len(rows),n):yield rows[j:j+n]
def split(text):
    assert text[0]=='~'
    return [(i,j,text[i+1:j]) for i,j in pairwise(k for k,c in enumerate(text) if c in BR)]
def risk(text,allowed):
    # A stanza occupies [left_tilde, right_tilde]; a right tilde closes the previous line but can't be a trigger.
    out=defaultdict(list); last=-1
    for stanza in text.split('~'):
        slots=[last]+[last+1+i for i,v in enumerate(stanza) if v in BR]
        starts=defaultdict(list)
        for left,right in pairwise(slots):
            if right>STEPS-3:break
            token=text[left+1:right]
            if token in allowed: starts[token].append(left+1)
            for key,pair in starts.items():
                if len(pair)==2: out[key].append((right,tuple(pair)))
        last+=len(stanza)+1
    return out
def arc(text,mass,x,u):
    # Start inside the word slot selected by u. Walk forward, taking from a slot until full, then wrap.
    slots=[j for j,c in enumerate(text) if c not in BR]
    cap=math.fsum(mass[j] for j in slots)
    amount=math.fsum(mass[j] for j in slots if text[j]==x)
    out=[0.]*len(text)
    if amount:
        before=cap*u; remain=amount
        for j in slots*2:
            if before>=mass[j]:before-=mass[j]; continue
            take=min(remain,mass[j]-before); out[j]+=take
            before=0.; remain-=take
            if remain<=0:break
        assert abs(remain)<1e-10 and all(0<=out[j]<=mass[j]+1e-10 for j in slots)
    taken=math.fsum(out); assert abs(taken-amount)<1e-10
    return amount,math.fsum(p for p,c in zip(out,text) if c==x),out
def u01(seed):return torch.rand(STEPS,dtype=torch.float64,generator=torch.Generator().manual_seed(seed+2000000000)).tolist()
def order(cal):
    f,_,b=cal[M]
    def d(x):
        n,_,p=cal[x];return (math.log2(n/f)**2+((p-b)/.15)**2,x)
    cand=sorted([x for x,(n,k,v) in cal.items() if x!=M and n>=12 and k>=40],key=d)
    return cand,[x for x in cand if .5<=cal[x][0]/f<=2 and abs(cal[x][2]-b)<=.15]
def fmt(x):return f'{float(x):.2%}'
