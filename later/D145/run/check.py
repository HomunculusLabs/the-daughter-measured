"""Mechanical consistency checks on saved observations; no model load, no new estimates.
Run under dpy after analyze.py (and optionally after the report has been written).
"""
import sys
sys.dont_write_bytecode = True
from hashlib import sha256
from pathlib import Path
import re
import torch

torch.set_num_threads(1)
text = Path('output.txt').read_text(encoding='utf8')
assert 'D145 COMPLETE | integrity gates passed' in text
for name in ['analyze.py','PREREG.md','scores.pt','poem.txt']:
    assert sha256(Path(name).read_bytes()).hexdigest() in text, name
print('PASS run input/output pins')
z = torch.load('scores.pt', map_location='cpu', weights_only=True)
lf = 6

def calls(target, calls, tag):
    # Compute from integer classification table, in TN FP FN TP order.
    tn,fp,fn,tp = torch.bincount((2*target.long()+calls.long()).flatten(),minlength=4).tolist()
    line = text.split('CALL '+tag+' vs S ')[1].splitlines()[1]
    assert f'E predicted={tp+fp} TP={tp} FP={fp} FN={fn} TN={tn}' in line, (tag,line)
    if tp+fp: assert f'precision={100*tp/(tp+fp):.2f}%' in line
    if tp+fn: assert f'recall={100*tp/(tp+fn):.2f}%' in line
    print('PASS',tag,'confusion table and rates')

calls(z['w'][...,0]==lf,z['w'][...,2]==lf,'untouched.ALL')
for prefix in ['c','a']:
    meta,ids,p,w = [z[prefix+k] for k in ('m','x','p','w')]
    if not len(meta): continue
    assert (ids.sort(-1).values==ids[:,0:1].sort(-1).values).all()
    row = torch.arange(len(ids))
    current = ids[row,:,meta[:,1]]
    assert (current==meta[:,2:3]).all()
    lfsite = torch.where(torch.arange(4)[None,:]<2,meta[:,3:4],meta[:,4:5])
    assert (ids.gather(-1,lfsite.unsqueeze(-1))==lf).all()
    follows = ids.gather(-1,(lfsite-1).unsqueeze(-1)).squeeze(-1)
    assert ((follows==current)==((torch.arange(4)%2==0)&(meta[:,5:6]==0))).all()
    assert (((ids[:,0]!=ids[:,1]).sum(-1)==2)&((ids[:,0]!=ids[:,3]).sum(-1)==2)).all()
    if prefix=='c':
        assert (ids[:,0,0:16]==z['poems'][meta[:,0],:16]).all()
        # On the balanced grid the last three break positions must be at n-kP for k=1,2,3 iff R.
        n=ids.shape[-1]
        last = ((ids==lf)*torch.arange(n)).topk(3).values
        exact = ((n-last)==(n-last[:,:,0:1])*torch.arange(1,4)).all(-1)
        assert (exact==(torch.arange(4)<2)).all()
        for r in meta.split(8):
            assert len(r)==8 and r[:,0].unique().numel()==1
            for block in r.split(4):
                assert (block[:,2]==block[0,2]).all()
                assert torch.equal(block[0,3:5],block[2,3:5].flip(0))
    else:
        orig = ids[row,meta[:,6]]
        valid = torch.arange(80)<=meta[:,1:2]
        assert torch.equal(orig[valid],z['poems'][meta[:,0],:80][valid])
        assert torch.equal(meta[::2,3]*2, meta[::2,4]+meta[1::2,4])
    print('PASS',prefix,'quartet invariants',len(meta))
    tests = [('real',meta[:,5]==0),('sham',meta[:,5]==1)] if prefix=='c' else [('native',meta[:,5]==0)]
    for tag,mask in tests:
        # Reconstruct pooled effects from marginal log-odds means, not bootstrap weights.
        means = torch.logit(p[mask]).mean(0)
        A = means[::2].mean(0)-means[1::2].mean(0)
        P = means[:2].mean(0)-means[2:].mean(0)
        C = means[2]-means[1]
        lines = text.split('EFFECT '+tag+'.all ')[1].splitlines()[1:]
        for index in range(len(C)):
            for key,val in [('A',A),('P',P),('C',C)]:
                assert f' {key}={val[index]:+.5f} ' in lines[index]
        print('PASS',tag,'A P C across readers')
        calls(w[mask,:,0]==lf,w[mask,:,2]==lf,tag+'.all')
        calls(w[mask,1:3,0]==lf,w[mask,1:3,2]==lf,tag+'.conflict')

for f in ['brief.md','index_line.txt']:
    if Path(f).exists():
        raw=Path(f).read_text(encoding='utf8')
        if f=='brief.md':
            assert raw.startswith('---\ntags: [daughter-eim1, brief, runner-astra]\n---\n# ')
            assert all(h in raw for h in ['## Verified','## What it means','## Open questions'])
        else:
            assert len(raw.splitlines())==1
        nums=re.findall(r'(?<![a-zA-Z0-9])[+-]?\d+(?:\.\d+)?(?:e[+-]?\d+)?(?:/\d+)?%?',raw)
        missing=[x for x in nums if x not in text]
        assert not missing, (f,missing)
        print('PASS literal numeral check',f,len(nums),'tokens')
print('PASS mechanical checks only')
