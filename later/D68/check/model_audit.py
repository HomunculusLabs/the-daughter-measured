"""D68 independent filing audit, model branch. Run with dpy from this run. No other run code imported."""
import sys, os
sys.dont_write_bytecode = True
from pathlib import Path
HERE=Path.cwd()
assert HERE.name=='20261225-burn-D68-brief-v'
os.environ['TMPDIR']=str(HERE)
import csv, json, hashlib, math, gzip, re, time
sys.stdout.reconfigure(line_buffering=True)
R=HERE.parent/'20261225-xmas-D68'
A=HERE.parent/'20261224-wave4-D36'
P=HERE.parent/'20261225-wave7-D53'
S=Path('~/Projects/daughter-eim1/weights/daughter-eim1')
F=Path('~/Projects/daughter-furnished')
H=['7a1e5c2a1074104870392f6f1f6995eb4e647aa276b9835d286857a66c36ba90','87d96e8032d4b12513b4e3afd1cfc7fa24f6a91d6b877406f6c3ca0081c59fff']
def digest(x): return hashlib.sha256(x.read_bytes()).hexdigest()
def checkfiles(where):
    for path,h in zip([S,F],H):
        v=digest(path/'model.safetensors')
        print(where,path.name,'sha256',v)
        assert v==h and h in (R/'build_fork.txt').read_text() and h in (R/'verify.txt').read_text() and h in (F/'FORK.md').read_text()
checkfiles('START')
assert (S/'config.json').read_bytes()==(F/'config.json').read_bytes()
assert (S.parent.parent/'daughter.py').read_bytes()==(F/'daughter.py').read_bytes()
print('Code and config identical; sha256',digest(F/'daughter.py'),digest(F/'config.json'))
sys.path.insert(0,str(HERE.parent.parent))
from tools.common import load, Daughter
import torch
from safetensors import safe_open
torch.set_num_threads(1)
torch.set_grad_enabled(False)
stock=load(threads=1)
fork=Daughter.load(str(F))  # Daughter.load has no threads argument. Keep global one-thread setting.
assert torch.get_num_threads()==1
print('CPU, threads',torch.get_num_threads(),'torch',torch.__version__)
V=stock.vocab
ID=stock.id
E='妳白她妹姊髮頭老絲兮貓寸燈戲夕幸'
assert V==fork.vocab and len(V)==384 and V[1]=='＊'
cols=[ID[c] for c in E]
with safe_open(str(S/'model.safetensors'),framework='pt',device='cpu') as s,safe_open(str(F/'model.safetensors'),framework='pt',device='cpu') as f:
    assert s.keys()==f.keys() and len(s.keys())==31
    assert f.metadata()['parent_sha256']==H[0] and f.metadata()['label']=='fork'
    for k in s.keys():
        u,v=s.get_tensor(k),f.get_tensor(k)
        assert u.dtype==v.dtype and u.shape==v.shape
        if k!='bias': assert torch.equal(u.view(torch.uint8),v.view(torch.uint8)),k
        else:
            assert u.shape==(128,384) and u.dtype==torch.float32
            ischanged=(u.view(torch.int32)!=v.view(torch.int32))
            assert torch.equal(ischanged,torch.tensor([c in E for c in V]).expand(128,-1))
            assert all(torch.equal(t[0].expand_as(t),t) for t in [u,v])
            print('Exact bit check: 30 of 31 tensors unchanged, bias 128 identical rows,',int(ischanged.sum()),'changed cells in',len(E),'columns. Other',len(V)-len(E),'columns unchanged.')
B=torch.stack([m.W['bias'][0] for m in (stock,fork)])
raw=(B.exp()*(57714/384))-1
C=raw.round().long()
assert (raw-C).abs().max()<1e-3
s,f=C.sum(1).tolist()
print(f'Implied census {s:,} -> {f:,} ({f-s:+,}); max integer residual {float((raw-C).abs().max()):.1e}')
# Derive sample from D36, not from the D68 design file.
rec=[r for r in csv.DictReader((A/'displacement.tsv').open(),delimiter='\t') if r['place_suggests']]
robust=next(x for x in (A/'output.txt').read_text().splitlines() if 'noise variance doubled: too rare' in x).split('(')[1].split(')')[0]
to_edit={}; ctrl=[]
for r in rec:
    c=r['character']; n=int(r['training_count']); pl=int(r['place_suggests']); p=float(r['P_too_rare_here']); q=float(r['P_too_common_here'])
    assert C[0,ID[c]]==n
    if p>=.9 and c in robust and pl-n>=9: to_edit[c]=pl
    if max(p,q)<.5: ctrl.append(ID[c])
assert len(rec)==368 and set(to_edit)==set(E) and len(ctrl)==324
x=(C[0,ctrl].double()+1).log(); y=B[0,ctrl]
a,b=torch.linalg.lstsq(torch.stack([torch.ones_like(x),x],1),y).solution.tolist()
print(f'D36: {len(rec)} judged, {len(ctrl)} controls. Gap ≥9, P≥0.9 under normal and doubled variance: {len(to_edit)}. Refit bias = {a:.7f} + {b:.7f} ln(count + 1).')
pr=(R/'PREREG-as-registered.md').read_text()
for c in E:
    i=ID[c]; n0,n=C[:,i].tolist(); assert n==to_edit[c]
    row=next(l for l in pr.splitlines() if l.startswith('| '+c+' |')).strip('|').split('|'); row=[z.strip() for z in row]
    assert [int(row[k].split()[0]) for k in [1,2,3]]==[i,n0,n]
    assert [f'{k:.7f}' for k in B[:,i]]==row[6:8]
    assert torch.tensor(a+b*math.log1p(n),dtype=torch.float32).item()==float(B[1,i])
    print('read-back',c, n0,'→',n, '|',row[6],'→',row[7], 'float32 exact')
print('16 of 16 landed as designed; 368 of 368 unchanged. No renormalization or other change in numeric tensors.')
# Read earlier records, re-generate every counterexample with official code, not just quoted text.
prior=[]
with gzip.open(P/'poems.jsonl.gz','rt') as g:
    for k,ln in enumerate(g,53000001):
        t=json.loads(ln)
        if '貓兒' in t: prior.append((k,t))
assert k==53290000 and prior
print('D53 prior stock corpus 53000001..53290000, 290,000 poems; 貓兒 occurrences',sum(t.count('貓兒') for k,t in prior),'in',len(prior),'poems')
for k,t in prior:
    assert stock.generate('~',80,temperature=.85,seed=k)==t
    shown=t.replace(' ','␣').replace('\n','⏎')
    assert shown in (P/'cats.tsv').read_text()
    print('D53 prior STOCK generate() exact:',k,'...',t[t.index('貓兒')-3:t.index('貓兒')+3].replace('\n','⏎'),'...')
    if k==53012209:
        line=(P/'output.txt').read_text().splitlines()[308]
        assert str(k) in line and shown in line
        print('D53 output.txt:309, prior example',line.split('~')[1])
assert (P/'output.txt').stat().st_mtime_ns < (R/'prereg-stamp.txt').stat().st_mtime_ns
print('Contradiction of first-reported claim: D53 output already showed 月兒。貓兒。 before D68 registration.')
texts=[]
for arm,m in zip(('stock','fork'),(stock,fork)):
    with gzip.open(R/(arm+'-poems.jsonl.gz'),'rt') as g: poems=[json.loads(l)['text'] for l in g]
    assert len(poems)==40000
    # Same 20 seeds as the primary gate, plus endpoints, rare cases and fresh spot checks.
    original=[1997*j%40000 for j in range(20)]
    extra=sorted({23,271,272,11334,24247,31979,39999,*[k for k,t in enumerate(poems) if '貓' in t][:6],*[k for k,t in enumerate(poems) if '幸' in t][:4]}-set(original))
    for k in original+extra:
        assert m.generate('~',80,temperature=.85,seed=k+68000001)==poems[k],(arm,k)
    print(arm,'generate() matches archive for gate seeds: 20 of 20, plus',len(extra),'additional seeds. prompt ~ length 80 temperature 0.85 ＊ blocked pointer on.')
    texts.append(torch.tensor([m.encode(t) for t in poems[:4000]]))
assert (R/'poem.txt').read_text().endswith(poems[23]+'\n')
print('fork 68000024:',poems[23].split('~')[3])
# Independent readout. Capture normalized hidden state just before pointer; form vocab-only softmax from logits,
# rather than dividing mixed mass by the residual gate. Pre-cat activations do not use the cat input.
cat,de=ID['貓'],ID['的']
tags=(fork.W['descriptors'][:96,cat]>.3).nonzero().flatten().tolist()
assert tags==[88,89]
print('D52 match, 貓 tag rows',tags)
assert torch.equal(stock.embed,fork.embed) and torch.equal(stock.unembed,fork.unembed)
# Only remove the two tag contributions on the cat's output path. Compare to full input+output ablation below.
removed=fork.W['output.meaning'][:,tags]@fork.W['descriptors'][tags,cat]
abl={**fork.W,'descriptors':fork.W['descriptors'].clone()}
abl['descriptors'][tags,cat]=0
cold=Daughter(abl,{'config':fork.c,'vocab':V})
assert torch.allclose(cold.unembed[cat],fork.unembed[cat]-removed,rtol=1e-12,atol=1e-12)
cache={}
for nm,mdl in [('stock',stock),('fork',fork),('stripped',cold)]:
    def hook(x,name,index,fn=mdl._scores,key=nm):
        if name=='pointer': cache[key]=x
        return fn(x,name,index)
    mdl._scores=hook
sums={}; lifts={}
for name,m,dataset in [('stock',stock,0),('fork',fork,0),('fork',fork,1)]:
    total=0.; offsum=torch.zeros(2,2,dtype=torch.float64); periods=torch.zeros(2,dtype=torch.long)
    for j,batch in enumerate(texts[dataset].split(40)):
        x=batch[:,:-1]; lp=m.forward(x)
        lp[...,1]=-torch.inf
        total+=float((lp/.85).softmax(-1)[...,cat].sum())
        if (name=='stock')==bool(dataset): continue
        eligible=(x==cat).cumsum(1)==0
        y=cache[name]
        logits=y@m.unembed.T + m.W['bias'][0]
        cp=logits.softmax(-1)[...,cat]
        assert torch.isfinite(cp).all()
        if name=='fork':
            logits[...,cat]-=y@removed
            no=logits.softmax(-1)[...,cat]
            if j in (0,9,60,99):
                cold.forward(x)
                check=(cache['stripped']@cold.unembed.T+cold.W['bias'][0]).softmax(-1)[...,cat]
                assert torch.allclose(no[eligible],check[eligible],atol=1e-13,rtol=1e-10)
        for k,mask in enumerate([eligible&(x!=de),eligible&(x==de)]):
            offsum[0,k]+=cp[mask].sum(); periods[k]+=mask.sum()
            if name=='fork': offsum[1,k]+=no[mask].sum()
    sums[name,dataset]=total
    print('S4 sampler mass first 4,000 all steps:',name,'on',('stock','fork')[dataset],f'{total:.9f}')
    if (name=='stock')!=bool(dataset):
        for r in range(1+dataset):
            means=offsum[r]/periods; lift=float(means[1]/means[0]); label=name if not r else 'fork-no-tags'
            lifts[label]=f'{lift:.2f}'
            print('S2 before first 貓, vocab probability (not statistical odds),',label,'other/的 eligible steps',periods.tolist(),'means',means.tolist(),f'lift={lift:.2f}')
print('Full in-memory ablation and pre-first-cat output-only calculation agree on checked batches.')
assert list(lifts.values())==['6.25','6.20','1.17']
direct=sums['fork',0]/sums['stock',0]; hist=sums['fork',1]/sums['fork',0]
print(f'S4 direct fork/stock on stock pages {direct:.2f}; fork pages/stock pages under fork {hist:.2f}; together {direct*hist:.2f}.')
assert (f'{direct:.2f}',f'{hist:.2f}')==('31.71','1.19')
checkfiles('END')
print('MODEL AUDIT COMPLETE')
# If still waiting in the shared queue when the statistical script became available,
# keep the two read-only checks in sequence in this single one-thread job.
import runpy, contextlib
if (HERE/'stats_audit.py').exists():
    with (HERE/'stats.txt').open('w',buffering=1) as log, contextlib.redirect_stdout(log):
        runpy.run_path(str(HERE/'stats_audit.py'),run_name='__main__')
    checkfiles('AFTER STATISTICS')
