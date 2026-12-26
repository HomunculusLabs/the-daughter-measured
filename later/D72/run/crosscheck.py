"""D72: slower validation by rerunning each prefix with a single direct Q/K/V intervention.
No token tables, diagonal shortcut, replay caches or imports from analyze.py.
"""
import sys
sys.dont_write_bytecode=True
from pathlib import Path
import gzip, json, hashlib, re, math
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parents[1]))
from tools.common import load, WDIR
from daughter import rms_norm
import torch
from torch.nn.functional import pad

torch.set_grad_enabled(False)
file=Path(WDIR)/'model.safetensors'
def sha():return hashlib.sha256(file.read_bytes()).hexdigest()
print('sha256 start',sha(),flush=True)
m=load(threads=1);W=m.W
I=m.id;me,you=m.encode('我你'); output=Path('output.txt').read_text()
assert 'DONE' in output and sha() in output
with gzip.open(ROOT.parent/'20261224-wave5-D42/poems-fresh-on.jsonl.gz','rt') as f:
    B=torch.tensor([m.encode(json.loads(next(f)))[:80] for _ in range(2048)])
key=re.search('FROZEN WINNER before B (.{3}) ',output)[1]; a,b,c=m.encode(key)
word=torch.tensor([v not in '。，？！ \n~＊' for v in m.vocab]);H=rms_norm(m.embed)
mean=B[word[B]].bincount(minlength=len(m.vocab)).double(); mean=(mean/mean.sum())@H

def predict(ids,t,mode='ref',head=0):
    # Select one specific query row per example. Modify projected K and V inputs
    # to that one row, then run the rest of the network normally, at every position.
    ix=torch.arange(len(ids)); x=m.embed[ids]; T=ids.size(1)
    for layer in range(2):
        h=rms_norm(x);addition=0
        for idx in range(2):
            name=f'layers.{layer}.heads.{idx}'
            P=m._scores(h,name,idx).softmax(-1); val=h@W[name+'.v'].T
            y=P@val
            if layer==0 and idx==head and mode!='ref':
                q=h[ix,t]@W[name+'.q'].T;alt=h.clone()
                if mode in ('KV','K','V'):alt[ix,t-1]=(H[me]+H[you])/2
                if mode=='mean':alt[ix,t-1]=mean
                if mode=='drop':alt[ix,t-1]=0
                # Reproject entire matrix; substitute only in selected query.
                kp=(alt if mode in ('K','KV') else h)@W[name+'.k'].T
                key=torch.cat((pad(kp[:,:-1,:64],(0,0,1,0)),kp[:,:,64:]),-1)
                scores=(key*q.unsqueeze(1)).sum(-1)/math.sqrt(128)+W[f'position.{idx}'][t,:T]
                scores[torch.arange(T).view(1,-1)>t[:,None]]=-torch.inf
                vv=(h if mode=='K' else alt)@W[name+'.v'].T
                y[ix,t]=(scores.softmax(-1).unsqueeze(-1)*vv).sum(1)
            addition=addition+y@W[name+'.o'].T
        x=x+addition
        x=x+(rms_norm(x)@W[f'layers.{layer}.first'].T).relu()@W[f'layers.{layer}.second'].T
    h=rms_norm(x); logits=h[ix,t]@m.unembed.T+W['bias'][t]
    P=torch.cat((logits,m._scores(h,'pointer',2)[ix,t]),-1).softmax(-1)
    return logits,P[:,:384].scatter_add(1,ids,P[:,384:])

def validate_h3():
    right=torch.tensor([m.encode('我愛'),m.encode('你愛')]).repeat(512,1)
    ids=torch.cat([B[:512,:24].repeat_interleave(2,dim=0),right],1)
    t=torch.full((len(ids),),ids.size(1)-1)
    err=(predict(ids[:8],t[:8])[1]-m.forward(ids[:8])[:,-1].exp()).abs().max().item()
    print('crosscheck direct code vs unmodified stock',err);assert err<1e-9
    for k,idx,name in [('ref',0,'stock'),('KV',0,'H0KV'),('V',0,'H0V'),('K',0,'H0K'),('KV',1,'H1KV')]:
        logits=torch.cat([predict(x,tt,k,idx)[0] for x,tt in zip(ids.split(64),t.split(64))]);mg=logits[:,you]-logits[:,me]
        gap=(mg[::2]-mg[1::2]).mean().item()
        needle=f'愛 {name:6s} G={gap:+.4f} '
        print('G direct',needle,flush=True);assert needle in output

def validate_h4():
    rows,pos=((B[:,:-1]==a)&(B[:,1:]==b)).nonzero(as_tuple=True);t=pos+1
    print('all selected B sites',key,len(t),flush=True)
    assert f'H4 B {key[:2]}→{key[-1]} n={len(t)} ' in output
    for mode,label in [('ref','stock'),('drop','prev'),('mean','mean')]:
        log,p=map(torch.cat,zip(*[predict(B[y,:int(z.max())+1],z,mode) for y,z in zip(rows.split(32),t.split(32))]))
        floor=log.softmax(-1);prop=(floor[:,c],p[:,c],floor[:,c]/floor[:,word].sum(-1))
        needle=label+' '+' '.join(f'{100*v.mean():.4f}%' for v in prop)
        print('direct',needle,flush=True);assert needle in output
validate_h3();validate_h4()
print('sha256 end',sha());assert sha() in output
print('crosscheck PASS')
