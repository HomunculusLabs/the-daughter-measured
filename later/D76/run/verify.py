"""Recompute D76 headlines from the held-out TSV with stock forward, not analyze.py.
Run via dpy verify.py. No changes to research output or weights.
"""
import sys
sys.dont_write_bytecode = True
import csv
import hashlib
import json
from pathlib import Path
import re
import statistics
from predict import estimate

sys.path.insert(0, str(Path.cwd().parents[1]))
from tools.common import WDIR, load
import torch

torch.set_grad_enabled(False)
logfile = open('verify.txt','w',encoding='utf8')


def say(*args):
    print(*args, flush=True)
    print(*args, file=logfile, flush=True)


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


record = Path('output.txt').read_text(encoding='utf8')
weight = Path(WDIR)/'model.safetensors'
expected = '7a1e5c2a1074104870392f6f1f6995eb4e647aa276b9835d286857a66c36ba90'
assert digest(weight)==expected and record.count(expected)==2
assert record.count(digest('PREREG.md'))==2
for p in ('trace.tsv', 'analyze.py','poem.txt',Path(WDIR).parents[1]/'daughter.py'):
    assert digest(p) in record
assert 'GATES PASS | D76 SUPPORTED 3/3 A=True B=True C=True' in record
say('manifest and gates PASS')
brief=Path('brief.md').read_text(encoding='utf8')
assert brief.startswith('---\ntags: [daughter-eim1, brief, runner-astra]\n---\n# D76')
for header in ('## Verified','## What it means','## Open questions'):
    assert brief.count(header)==1
assert len(Path('index_line.txt').read_text().splitlines())==1
extra=json.loads(Path('followups.json').read_text())
assert len(extra)<=2 and all(set(item)=={'title','goal'} for item in extra)
for name in ('brief.md','index_line.txt','followups.json'):
    # Signed decimal/scientific literals, IDs, and standalone integers incl. ranges.
    numbers = re.findall(r'D[0-9]+|[+-]?[0-9]+(?:\.[0-9]+)?(?:e[+-]?[0-9]+)?', Path(name).read_text())
    missing = [s for s in numbers if s not in record]
    say(name, 'numbers',len(numbers),'missing',missing)
    assert not missing

m = load(threads=1)
assert torch.get_num_threads()==1
with open('trace.tsv',encoding='utf8') as source:
    rows=list(csv.DictReader(source,delimiter='\t'))
assert len(rows)==40960
actual = []
H = []
C = []
V = []
deleted = []
controls = []
prior = []
errors={}

def gap(name,raw,rounded):
    errors[name]=max(errors.get(name,0),abs(float(raw)-float(rounded)))


def decode(char):
    return {'⏎':'\n','␣':' '}.get(char,char)

# Observe stock's native pointer scores and final h without substituting any computation.
seen={}
stock_scores=m._scores

def capture(x,name,index):
    score=stock_scores(x,name,index)
    if name=='pointer':
        seen['p']=score
        seen['v']=x@m.unembed.T + m.W['bias'][:x.size(1)]
    return score

m._scores=capture
for i in range(512):
    poem=rows[80*i:80*(i+1)]
    line=''.join(decode(row['current']) for row in poem)
    assert len(line)==80 and line.startswith('~')
    assert ''.join(decode(row['next']) for row in poem[:-1])==line[1:]
    if i in (0,17,255,511):
        assert line+decode(poem[-1]['next'])==m.generate('~',80,.85,76023001+i)
    stockids=m.encode(line)
    assert m.decode(stockids)==line
    cache={}
    m.forward(torch.tensor([stockids]),cache)
    c=seen['p'][0].exp().sum(-1).log().tolist()
    v=seen['v'][0].exp().sum(-1).log().tolist()
    g=cache['copy'][0].sum(-1).tolist()
    for t,row in enumerate(poem):
        assert int(row['t'])==t and int(row['seed'])==76023001+i
        prefix=line[:t+1]
        indices=[j+1 for j in range(t) if line[j]==line[t]]
        assert int(row['n1'])==len(indices)
        longest=max(k for k in range(min(3,t+1)+1) if not k or prefix[-k:] in prefix[:-1])
        assert longest==int(row['suffix'])
        h=estimate(prefix)
        # Directly retain *unmatched* slots and all vocabulary entries in a new softmax.
        retained=[j for j in range(t+1) if j not in indices]
        logits=torch.cat([seen['p'][0,t,retained],seen['v'][0,t]])
        left=float(logits.softmax(-1)[:len(retained)].sum())
        for key,val in [('C',c[t]),('V',v[t]),('g',g[t]),('H',h),('deleted_g',left)]:
            gap(key,val,row[key])
        actual.append(g[t]); H.append(h); deleted.append(left)
        controls.append(float(row['control_g'])); prior.append(bool(indices))
    C.extend(c); V.extend(v)
for k,err in errors.items():
    say(k,'max absolute error vs five-decimal TSV',err)
    assert err<.0000051
assert len(actual)==40960
say('stock replay, rounded coefficients, prefix indices, deletion PASS')


def report(key,x,digits=4):
    text=f'{x:.{digits}f}'
    say(key,text)
    assert text in record

mean=statistics.mean
report('test mean',mean(actual),5)
report('H R2',1-mean((a-h)**2 for a,h in zip(actual,H))/statistics.pvariance(actual))
report('H MAE',mean(abs(a-h) for a,h in zip(actual,H)))
steps=[j for j in range(1,len(C)) if j%80]
dc=[C[j]-C[j-1] for j in steps]
dg=[C[j]-V[j]-C[j-1]+V[j-1] for j in steps]
report('C share',statistics.covariance(dc,dg)/statistics.variance(dg))
select=[j for j,b in enumerate(prior) if b]
assert len(select)==25730
report('matched',mean(actual[j] for j in select))
report('after deletion',mean(deleted[j] for j in select))
report('drop',mean(actual[j]-deleted[j] for j in select))
report('uniform drop from stored controls',mean(actual[j]-controls[j] for j in select))
report('paired excess from stored controls',mean(controls[j]-deleted[j] for j in select))
assert digest(weight)==expected
say('ALL PASS | weights sha256 unchanged',expected)
